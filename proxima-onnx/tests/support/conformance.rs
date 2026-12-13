//! Conformance runner over ONNX's backend node tests.
//!
//! One test directory is laid out as `model.onnx` plus
//! `test_data_set_<k>/input_<i>.pb` and `output_<i>.pb`, each file one bare
//! `TensorProto`. [`run_node_test`] composes the pieces this crate already
//! ships and adds no evaluator and no decoder of its own: [`parse_complete`]
//! for the model, [`decode_tensor`] for each `.pb`, [`lower_graph`] to a
//! [`proxima_tensor::Lowered`] and [`proxima_tensor::cpu::evaluate_named`]
//! for the CPU reference, bound the way `examples/bge_eval.rs` binds it.
//!
//! The runner is the instrument, not the fix: an op `lower_graph` lacks is
//! [`Outcome::Unsupported`], an evaluator rejection is [`Outcome::Error`] at
//! [`Stage::Evaluate`] (or [`Outcome::Panic`] if it panicked), and a test whose expected output is not `FLOAT` is
//! [`Outcome::Error`] at [`Stage::Compare`] -- the evaluator carries every
//! buffer as one float width, so a non-float comparison would be a guess, never a pass.
//!
//! Teaching pointer: run it over a whole suite with
//! `cargo run -p proxima-onnx --example onnx_conformance -- <node-dir>`.

// each includer (the example, the runner test) uses a different part
#![allow(dead_code)]

use core::fmt;
use std::any::Any;
use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::panic::{self, AssertUnwindSafe};
use std::path::{Path, PathBuf};

use proxima_numeric::DType;
use proxima_onnx::lower::{
    InputStructure, NamedStrings, NamedStructures, NamedTensors, StringTensor,
    decode_element_payload, decode_initializers, decode_string_tensor, lower_graph_with_strings,
    lower_time_inputs,
};
use proxima_onnx::messages::DimensionValue;
use proxima_onnx::{
    GraphProto, LowerError, Lowered, OnnxError, OptionalProto, TensorProto, TypeValue,
    ValueInfoProto, decode_map, decode_numeric_tensor, decode_optional, decode_sequence,
    decode_tensor, parse_complete,
};
use proxima_tensor::cpu::{Evaluated, TypedBuffer};
use proxima_tensor::op::ConstantLiteral;
use proxima_tensor::{NodeId, Op};

#[path = "evaluator.rs"]
pub mod evaluator;
#[path = "map_feed.rs"]
mod map_feed;

use evaluator::{EvaluateFailure, Evaluator, cpu_reference};

const FLOAT_DATA_TYPE: i32 = 1;
const STRING_DATA_TYPE: i32 = 8;
const DATA_SET_PREFIX: &str = "test_data_set_";

/// The pipeline stage an [`Outcome::Error`] was raised at.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    Read,
    Parse,
    Lower,
    Decode,
    Plan,
    Evaluate,
    Compare,
}

impl Stage {
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Read => "read",
            Self::Parse => "parse",
            Self::Lower => "lower",
            Self::Decode => "decode",
            Self::Plan => "plan",
            Self::Evaluate => "evaluate",
            Self::Compare => "compare",
        }
    }
}

/// What running one node test directory produced.
#[derive(Debug, Clone, PartialEq)]
pub enum Outcome {
    Pass,
    Fail {
        output: usize,
        index: usize,
        got: String,
        want: String,
    },
    ShapeFail {
        output: usize,
        got: Vec<u64>,
        want: Vec<i64>,
    },
    Unsupported {
        op_type: String,
    },
    Error {
        stage: Stage,
        message: String,
    },
    Panic {
        stage: Stage,
        message: String,
    },
}

impl fmt::Display for Outcome {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Pass => write!(formatter, "pass"),
            Self::Fail {
                output,
                index,
                got,
                want,
            } => write!(
                formatter,
                "fail output={output} index={index} got={got} want={want}"
            ),
            Self::ShapeFail { output, got, want } => write!(
                formatter,
                "fail output={output} shape got={got:?} want={want:?}"
            ),
            Self::Unsupported { op_type } => write!(formatter, "unsupported op_type={op_type}"),
            Self::Error { stage, message } => {
                let line = message.replace('\n', " ");
                write!(formatter, "error stage={} message={line}", stage.name())
            }
            Self::Panic { stage, message } => {
                let line = message.replace('\n', " ");
                write!(formatter, "error stage={} panic={line}", stage.name())
            }
        }
    }
}

fn panicked(stage: Stage, message: String) -> Outcome {
    Outcome::Panic { stage, message }
}

fn error(stage: Stage, message: impl fmt::Display) -> Outcome {
    Outcome::Error {
        stage,
        message: message.to_string(),
    }
}

/// Runs one node test directory: every `test_data_set_<k>` in name order,
/// stopping at the first outcome that is not [`Outcome::Pass`].
#[must_use]
pub fn run_node_test(dir: &Path) -> Outcome {
    run_node_test_with(dir, &cpu_reference)
}

/// [`run_node_test`] with the evaluator a parameter.
#[must_use]
pub fn run_node_test_with(dir: &Path, evaluator: Evaluator<'_>) -> Outcome {
    let model_bytes = match fs::read(dir.join("model.onnx")) {
        Ok(bytes) => bytes,
        Err(source) => return error(Stage::Read, source),
    };
    let model = match parse_complete(&model_bytes) {
        Ok(model) => model,
        Err(source) => return error(Stage::Parse, source),
    };
    match model.graph.as_ref() {
        Some(graph) => run_graph(graph, dir, evaluator),
        None => error(Stage::Parse, "model has no graph"),
    }
}

fn run_graph(graph: &GraphProto<'_>, dir: &Path, evaluator: Evaluator<'_>) -> Outcome {
    let fixed = match lower_fixed(graph) {
        Ok(fixed) => fixed,
        Err(outcome) => return outcome,
    };
    let data_sets = match data_set_dirs(dir) {
        Ok(data_sets) if !data_sets.is_empty() => data_sets,
        Ok(_) => return error(Stage::Read, "no test_data_set_* directory"),
        Err(source) => return error(Stage::Read, source),
    };
    data_sets
        .iter()
        .map(|data_set| run_data_set(graph, fixed.as_ref(), data_set, evaluator))
        .find(|outcome| *outcome != Outcome::Pass)
        .unwrap_or(Outcome::Pass)
}

// a graph with no lower-time input lowers once; otherwise each data set lowers its own
fn lower_fixed(graph: &GraphProto<'_>) -> Result<Option<LoweredStrings>, Outcome> {
    let structured = graph.input.iter().any(|input| {
        let value = input
            .r#type
            .as_ref()
            .and_then(|declared| declared.value.as_ref());
        matches!(
            value,
            Some(TypeValue::Sequence(_) | TypeValue::Optional(_) | TypeValue::Map(_))
        ) || is_string_declared(value)
    });
    if structured || !lower_time_inputs(graph).is_empty() || has_symbolic_dim(graph) {
        return Ok(None);
    }
    lower_with(
        graph,
        (&BTreeMap::new(), &BTreeMap::new()),
        &BTreeMap::new(),
    )
    .map(Some)
}

/// A lowered graph and the string tensors it computes.
type LoweredStrings = (Lowered, NamedStrings);

fn is_string_declared(declared: Option<&TypeValue<'_>>) -> bool {
    matches!(declared, Some(TypeValue::Tensor(tensor)) if tensor.elem_type == STRING_DATA_TYPE)
}

fn declared_dims<'a, 'graph>(
    info: &'a ValueInfoProto<'graph>,
) -> &'a [proxima_onnx::messages::Dimension<'graph>] {
    match info
        .r#type
        .as_ref()
        .and_then(|declared| declared.value.as_ref())
    {
        Some(TypeValue::Tensor(tensor)) => tensor.shape.as_ref().map_or(&[], |shape| &shape.dim),
        _ => &[],
    }
}

fn has_symbolic_dim(graph: &GraphProto<'_>) -> bool {
    graph.input.iter().any(|info| {
        declared_dims(info)
            .iter()
            .any(|dim| matches!(dim.value, Some(DimensionValue::Param(_))))
    })
}

// a symbolic dimension takes the extent its data set's tensor has on that axis
fn pin_symbolic_dims(
    info: &ValueInfoProto<'_>,
    tensor: &TensorProto<'_>,
    pins: &mut BTreeMap<String, u64>,
) {
    for (dim, &extent) in declared_dims(info).iter().zip(&tensor.dims) {
        if let Some(DimensionValue::Param(name)) = &dim.value {
            pins.insert((*name).to_string(), extent as u64);
        }
    }
}

/// Runs every subdirectory of `root` that holds a `model.onnx`, in name
/// order, returning `(test name, outcome)` per directory.
///
/// # Errors
///
/// The [`io::Error`] raised listing `root`.
pub fn run_suite(root: &Path) -> io::Result<Vec<(String, Outcome)>> {
    run_suite_with(root, &cpu_reference)
}

/// [`run_suite`] with the evaluator a parameter: any function with the
/// signature of `evaluate_named_exact` whose error converts to an
/// [`EvaluateFailure`] (a [`Display`](fmt::Display) type).
///
/// # Errors
///
/// The [`io::Error`] raised listing `root`.
pub fn run_suite_with<Eval, Failure>(
    root: &Path,
    evaluator: &Eval,
) -> io::Result<Vec<(String, Outcome)>>
where
    Eval: Fn(
        &[Op],
        &[u64],
        &[(&str, &[ConstantLiteral])],
        (&[(&str, &TypedBuffer)], &[NodeId]),
    ) -> Result<Evaluated, Failure>,
    Failure: Into<EvaluateFailure>,
{
    let erased = |program: &[Op],
                  symbols: &[u64],
                  named: &[(&str, &[ConstantLiteral])],
                  fed: (&[(&str, &TypedBuffer)], &[NodeId])|
     -> Result<Evaluated, EvaluateFailure> {
        evaluator(program, symbols, named, fed).map_err(Into::into)
    };
    run_suite_erased(root, &erased)
}

fn run_suite_erased(root: &Path, evaluator: Evaluator<'_>) -> io::Result<Vec<(String, Outcome)>> {
    let mut dirs = fs::read_dir(root)?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.join("model.onnx").is_file())
        .collect::<Vec<PathBuf>>();
    dirs.sort();
    Ok(dirs
        .iter()
        .map(|path| {
            let name = path
                .file_name()
                .map_or_else(String::new, |name| name.to_string_lossy().into_owned());
            (name, run_node_test_with(path, evaluator))
        })
        .collect())
}

/// Prints one `<test> <outcome>` line per result, then the
/// `total= pass= fail= unsupported= error=` line.
pub fn report(results: &[(String, Outcome)]) {
    for (name, outcome) in results {
        println!("{name} {outcome}");
    }
    let count = |wanted: fn(&Outcome) -> bool| {
        results
            .iter()
            .filter(|(_, outcome)| wanted(outcome))
            .count()
    };
    println!(
        "total={} pass={} fail={} unsupported={} error={}",
        results.len(),
        count(|outcome| matches!(outcome, Outcome::Pass)),
        count(|outcome| matches!(outcome, Outcome::Fail { .. } | Outcome::ShapeFail { .. })),
        count(|outcome| matches!(outcome, Outcome::Unsupported { .. })),
        count(|outcome| matches!(outcome, Outcome::Error { .. } | Outcome::Panic { .. })),
    );
}

fn data_set_dirs(dir: &Path) -> io::Result<Vec<PathBuf>> {
    let mut data_sets = fs::read_dir(dir)?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| {
            path.is_dir()
                && path
                    .file_name()
                    .is_some_and(|name| name.to_string_lossy().starts_with(DATA_SET_PREFIX))
        })
        .collect::<Vec<PathBuf>>();
    data_sets.sort();
    Ok(data_sets)
}

fn pb_files(data_set: &Path, prefix: &str) -> io::Result<Vec<Vec<u8>>> {
    let mut paths = fs::read_dir(data_set)?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| {
            path.file_name().is_some_and(|name| {
                let name = name.to_string_lossy();
                name.starts_with(prefix) && name.ends_with(".pb")
            })
        })
        .collect::<Vec<PathBuf>>();
    paths.sort_by_key(|path| pb_index(path));
    paths.iter().map(fs::read).collect()
}

fn pb_index(path: &Path) -> usize {
    path.file_stem()
        .map(|stem| stem.to_string_lossy().into_owned())
        .and_then(|stem| {
            stem.rsplit('_')
                .next()
                .and_then(|digits| digits.parse().ok())
        })
        .unwrap_or(usize::MAX)
}

// each .pb is read by the type its graph input or output declares; a sequence
// contributes one tensor per element and an absent optional contributes none
fn decode_declared<'a>(
    declared: &[&ValueInfoProto<'_>],
    files: &'a [Vec<u8>],
) -> Result<Vec<TensorProto<'a>>, String> {
    let groups = decode_groups(declared, files)?;
    Ok(groups.into_iter().flatten().flatten().collect())
}

// one entry per file: its tensors in element order, or None for an absent optional
fn decode_groups<'a>(
    declared: &[&ValueInfoProto<'_>],
    files: &'a [Vec<u8>],
) -> Result<Vec<Option<Vec<TensorProto<'a>>>>, String> {
    files
        .iter()
        .enumerate()
        .map(|(position, bytes)| {
            let value = declared
                .get(position)
                .and_then(|info| info.r#type.as_ref())
                .and_then(|declared_type| declared_type.value.as_ref());
            group_value(value, bytes).map_err(|source| source.to_string())
        })
        .collect()
}

fn group_value<'a>(
    declared: Option<&TypeValue<'_>>,
    bytes: &'a [u8],
) -> Result<Option<Vec<TensorProto<'a>>>, OnnxError> {
    match declared {
        Some(TypeValue::Sequence(_)) => Ok(Some(decode_sequence(bytes)?.tensor_values)),
        Some(TypeValue::Optional(_)) => Ok(group_optional(decode_optional(bytes)?)),
        Some(TypeValue::Map(_)) => Ok(Some(decode_map(bytes)?.values.tensor_values)),
        _ => Ok(Some(vec![decode_tensor(bytes)?])),
    }
}

fn group_optional(optional: OptionalProto<'_>) -> Option<Vec<TensorProto<'_>>> {
    match (optional.tensor_value, optional.sequence_value) {
        (Some(tensor), _) => Some(vec![tensor]),
        (None, Some(sequence)) => Some(sequence.tensor_values),
        (None, None) => None,
    }
}

// the pinned structure of one sequence or optional input from its decoded value
fn structure_of(
    declared: Option<&TypeValue<'_>>,
    group: &Option<Vec<TensorProto<'_>>>,
) -> InputStructure {
    let shapes = |tensors: &[TensorProto<'_>]| -> Vec<Vec<u64>> {
        tensors
            .iter()
            .map(|tensor| tensor.dims.iter().map(|&dim| dim as u64).collect())
            .collect()
    };
    match (declared, group) {
        (Some(TypeValue::Optional(_)), None) => InputStructure::Optional(None),
        (Some(TypeValue::Optional(inner)), Some(tensors)) => {
            let inner_value = inner.value.as_ref();
            let payload = structure_of(inner_value, &Some(tensors.clone()));
            InputStructure::Optional(Some(Box::new(payload)))
        }
        (Some(TypeValue::Sequence(_)), Some(tensors)) => InputStructure::Sequence(shapes(tensors)),
        (_, Some(tensors)) => {
            InputStructure::Tensor(shapes(tensors).into_iter().next().unwrap_or_default())
        }
        (_, None) => InputStructure::Optional(None),
    }
}

fn declared_inputs<'graph, 'a>(graph: &'a GraphProto<'graph>) -> Vec<&'a ValueInfoProto<'graph>> {
    graph
        .input
        .iter()
        .filter(|input| {
            !graph
                .initializer
                .iter()
                .any(|tensor| tensor.name == input.name)
        })
        .collect()
}

fn feed_names<'graph>(graph: &GraphProto<'graph>) -> Vec<&'graph str> {
    graph
        .input
        .iter()
        .map(|input| input.name)
        .filter(|name| !graph.initializer.iter().any(|tensor| tensor.name == *name))
        .collect()
}

fn lower_with(
    graph: &GraphProto<'_>,
    (pinned, structures): (&NamedTensors, &NamedStructures),
    extents: &BTreeMap<String, u64>,
) -> Result<LoweredStrings, Outcome> {
    let pins = extents
        .iter()
        .map(|(name, &extent)| (name.as_str(), extent))
        .collect();
    let lowering = || {
        let decoded = decode_initializers(graph)?;
        lower_graph_with_strings(graph, &pins, &decoded, (pinned, structures))
    };
    match guarded(lowering) {
        Ok(Ok(lowered)) => Ok(lowered),
        Ok(Err(LowerError::UnsupportedOp { op_type, .. })) => Err(Outcome::Unsupported { op_type }),
        Ok(Err(source)) => Err(error(Stage::Lower, source)),
        Err(message) => Err(panicked(Stage::Lower, message)),
    }
}

fn run_data_set(
    graph: &GraphProto<'_>,
    fixed: Option<&LoweredStrings>,
    data_set: &Path,
    evaluator: Evaluator<'_>,
) -> Outcome {
    let (input_files, output_files) =
        match (pb_files(data_set, "input_"), pb_files(data_set, "output_")) {
            (Ok(inputs), Ok(outputs)) => (inputs, outputs),
            (Err(source), _) | (_, Err(source)) => return error(Stage::Read, source),
        };
    let declared_outputs = graph.output.iter().collect::<Vec<_>>();
    let wants = match decode_declared(&declared_outputs, &output_files) {
        Ok(wants) => wants,
        Err(source) => return error(Stage::Decode, format!("output: {source}")),
    };
    match split_inputs(graph, &input_files) {
        Ok(split) => run_lowered(graph, fixed, (&split, &wants), evaluator),
        Err(outcome) => outcome,
    }
}

/// The inputs of one data set: lower-time values by name, the structure of
/// each sequence or optional input, and the live feeds in graph order.
struct SplitInputs {
    pinned: NamedTensors,
    structures: NamedStructures,
    extents: BTreeMap<String, u64>,
    live: Vec<Vec<ConstantLiteral>>,
    payloads: Vec<Option<Payload>>,
}

/// An element dtype and the little-endian bytes of a tensor's declared elements, kept beside the
/// word decode so an integer input can be fed at its own width.
type Payload = (DType, Vec<u8>);

/// The words and payloads of the live inputs, index for index.
#[derive(Clone, Copy)]
struct LiveFeeds<'a> {
    words: &'a [Vec<ConstantLiteral>],
    payloads: &'a [Option<Payload>],
}

fn payloads_of(group: &Option<Vec<TensorProto<'_>>>) -> Vec<Option<Payload>> {
    group
        .iter()
        .flatten()
        .map(|tensor| decode_element_payload(tensor).ok())
        .collect()
}

fn split_inputs(graph: &GraphProto<'_>, files: &[Vec<u8>]) -> Result<SplitInputs, Outcome> {
    let declared = declared_inputs(graph);
    check_feed_count(declared.len(), files.len())?;
    let groups = decode_groups(&declared, files)
        .map_err(|source| error(Stage::Decode, format!("input: {source}")))?;
    let lower_time = lower_time_inputs(graph);
    let mut split = SplitInputs {
        pinned: NamedTensors::new(),
        structures: NamedStructures::new(),
        extents: BTreeMap::new(),
        live: Vec::new(),
        payloads: Vec::new(),
    };
    for ((info, group), bytes) in declared.iter().zip(&groups).zip(files) {
        if let Some(tensor) = group.iter().flatten().next() {
            pin_symbolic_dims(info, tensor, &mut split.extents);
        }
        let value = info
            .r#type
            .as_ref()
            .and_then(|declared_type| declared_type.value.as_ref());
        if let Some(TypeValue::Map(_)) = value {
            split_map(&mut split, info.name, value, bytes)?;
            continue;
        }
        if is_string_declared(value) {
            let strings = string_input(group).map_err(|source| error(Stage::Decode, source))?;
            split
                .structures
                .insert(info.name.to_string(), InputStructure::Strings(strings));
            continue;
        }
        let words = group
            .iter()
            .flatten()
            .map(decode_numeric_tensor)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|source| error(Stage::Decode, format!("input: {source}")))?;
        match value {
            Some(TypeValue::Sequence(_) | TypeValue::Optional(_)) => {
                split
                    .structures
                    .insert(info.name.to_string(), structure_of(value, group));
                split.live.extend(words);
                split.payloads.extend(payloads_of(group));
            }
            _ if lower_time.contains(info.name) => {
                split.pinned.insert(
                    info.name.to_string(),
                    words.into_iter().next().unwrap_or_default(),
                );
            }
            _ => {
                split.live.extend(words);
                split.payloads.extend(payloads_of(group));
            }
        }
    }
    Ok(split)
}

// a map input pins its keys and feeds its values as one live `<input>.values` leaf
fn split_map(
    split: &mut SplitInputs,
    name: &str,
    declared: Option<&TypeValue<'_>>,
    bytes: &[u8],
) -> Result<(), Outcome> {
    let feed =
        map_feed::map_feed(declared, bytes).map_err(|source| error(Stage::Decode, source))?;
    split.structures.insert(name.to_string(), feed.structure);
    if !feed.words.is_empty() {
        split.live.push(feed.words);
        split.payloads.push(feed.payload);
    }
    Ok(())
}

fn string_input(group: &Option<Vec<TensorProto<'_>>>) -> Result<StringTensor, String> {
    let tensor = group.iter().flatten().next();
    let tensor = tensor.ok_or_else(|| "input: a string input has no tensor".to_string())?;
    decode_string_tensor(tensor).map_err(|source| format!("input: {source}"))
}

fn check_feed_count(graph_inputs: usize, files: usize) -> Result<(), Outcome> {
    if files == graph_inputs {
        return Ok(());
    }
    let message = format!("{files} input files for {graph_inputs} graph inputs");
    Err(error(Stage::Decode, message))
}

fn run_lowered(
    graph: &GraphProto<'_>,
    fixed: Option<&LoweredStrings>,
    (split, wants): (&SplitInputs, &[TensorProto<'_>]),
    evaluator: Evaluator<'_>,
) -> Outcome {
    let live = LiveFeeds {
        words: split.live.as_slice(),
        payloads: split.payloads.as_slice(),
    };
    match fixed {
        Some(lowered) => compare_all(graph, lowered, (live, wants), evaluator),
        None => match lower_with(graph, (&split.pinned, &split.structures), &split.extents) {
            Ok(lowered) => compare_all(graph, &lowered, (live, wants), evaluator),
            Err(outcome) => outcome,
        },
    }
}

fn is_string_want(want: &TensorProto<'_>) -> bool {
    want.data_type == STRING_DATA_TYPE
}

// string outputs have no node: they compare against the lowering's string map, the rest against the evaluator
fn compare_all(
    graph: &GraphProto<'_>,
    (lowered, strings): &LoweredStrings,
    (live, wants): (LiveFeeds<'_>, &[TensorProto<'_>]),
    evaluator: Evaluator<'_>,
) -> Outcome {
    if wants.is_empty() {
        return error(Stage::Compare, "no output files to compare");
    }
    let string_wants = wants.iter().filter(|want| is_string_want(want));
    let numeric_wants = wants
        .iter()
        .filter(|want| !is_string_want(want))
        .cloned()
        .collect::<Vec<_>>();
    match compare_strings(graph, strings, &string_wants.collect::<Vec<_>>()) {
        Outcome::Pass => evaluate_and_compare(lowered, live, &numeric_wants, evaluator),
        failed => failed,
    }
}

fn compare_strings(
    graph: &GraphProto<'_>,
    strings: &NamedStrings,
    wants: &[&TensorProto<'_>],
) -> Outcome {
    let names = graph
        .output
        .iter()
        .map(|output| output.name)
        .filter(|name| strings.contains_key(*name))
        .collect::<Vec<_>>();
    if names.len() != wants.len() {
        let message = format!(
            "{} string outputs lowered, {} string output files",
            names.len(),
            wants.len()
        );
        return error(Stage::Compare, message);
    }
    let compared = names.iter().zip(wants).enumerate();
    compared
        .filter_map(|(output, (name, want))| {
            let got = strings.get(*name)?;
            Some(compare_string_output(output, got, want))
        })
        .find(|outcome| *outcome != Outcome::Pass)
        .unwrap_or(Outcome::Pass)
}

fn compare_string_output(
    output: usize,
    (dims, elements): &StringTensor,
    want: &TensorProto<'_>,
) -> Outcome {
    if !shape_matches(dims, &want.dims) {
        let (got, want) = (dims.clone(), want.dims.clone());
        return Outcome::ShapeFail { output, got, want };
    }
    let mismatch = elements
        .iter()
        .zip(&want.string_data)
        .position(|(got, wanted)| got.as_bytes() != *wanted);
    match mismatch {
        Some(index) => Outcome::Fail {
            output,
            index,
            got: elements[index].clone(),
            want: String::from_utf8_lossy(want.string_data[index]).into_owned(),
        },
        None => Outcome::Pass,
    }
}

fn evaluate_and_compare(
    lowered: &Lowered,
    live: LiveFeeds<'_>,
    wants: &[TensorProto<'_>],
    evaluator: Evaluator<'_>,
) -> Outcome {
    if wants.is_empty() && lowered.graph_outputs.is_empty() {
        return Outcome::Pass;
    }
    // a graph with no numeric output reaches here only after its string outputs compared
    let live_count = live.words.len();
    if live_count != lowered.graph_inputs.len() || wants.len() != lowered.graph_outputs.len() {
        return error(
            Stage::Decode,
            count_mismatch(lowered, live_count, wants.len()),
        );
    }
    match evaluate_lowered(lowered, live, evaluator) {
        Ok(evaluated) => compare_outputs(lowered, &evaluated, wants),
        Err(outcome) => outcome,
    }
}

fn count_mismatch(lowered: &Lowered, live: usize, wants: usize) -> String {
    format!(
        "{live} live input files for {} graph inputs, {wants} output files for {} graph outputs",
        lowered.graph_inputs.len(),
        lowered.graph_outputs.len()
    )
}

// the word feeds: every initializer and every live input that is not fed exactly
fn named_feeds<'a>(
    lowered: &'a Lowered,
    live: LiveFeeds<'a>,
    exact: &[(&str, TypedBuffer)],
) -> Vec<(&'a str, &'a [ConstantLiteral])> {
    let fed = lowered
        .graph_inputs
        .iter()
        .zip(live.words)
        .filter(|(name, _)| exact.iter().all(|(held, _)| *held != name.as_str()));
    lowered
        .initializers
        .iter()
        .map(|(name, data)| (name.as_str(), data.as_slice()))
        .chain(fed.map(|(name, data)| (name.as_str(), data.as_slice())))
        .collect()
}

fn leaf_dtype(lowered: &Lowered, name: &str) -> Option<DType> {
    lowered
        .program
        .iter()
        .find(|node| matches!(node, Op::Input { .. }) && node.name() == Some(name))
        .map(Op::dtype)
}

// whether the word holds every value of `dtype`: true only for a float no wider than the word; an
// integer, a bool and a wider float each have values the word rounds
fn word_holds_every_value(dtype: DType) -> bool {
    dtype.is_float() && dtype.bits() <= core::mem::size_of::<ConstantLiteral>() * 8
}

// a live input whose lowered leaf is of the dtype it was declared at, and the word cannot hold
// every value of that dtype, is fed at that width through its element row; no row that holds its
// bytes is a refusal naming the input
fn exact_feeds<'a>(
    lowered: &'a Lowered,
    live: LiveFeeds<'_>,
) -> Result<Vec<(&'a str, TypedBuffer)>, Outcome> {
    let mut exact = Vec::new();
    for (name, payload) in lowered.graph_inputs.iter().zip(live.payloads) {
        let Some((dtype, bytes)) = payload else {
            continue;
        };
        if leaf_dtype(lowered, name) != Some(*dtype) || word_holds_every_value(*dtype) {
            continue;
        }
        let buffer = TypedBuffer::from_le_bytes(*dtype, bytes).ok_or_else(|| {
            let reason = format!("input {name} of {dtype:?} has no element row that holds it");
            error(Stage::Decode, reason)
        })?;
        exact.push((name.as_str(), buffer));
    }
    Ok(exact)
}

fn evaluate_lowered(
    lowered: &Lowered,
    live: LiveFeeds<'_>,
    evaluator: Evaluator<'_>,
) -> Result<Evaluated, Outcome> {
    let exact = exact_feeds(lowered, live)?;
    let named = named_feeds(lowered, live, &exact);
    let exact_refs = exact
        .iter()
        .map(|(name, buffer)| (*name, buffer))
        .collect::<Vec<_>>();
    let nodes = lowered
        .graph_outputs
        .iter()
        .map(|(_, node)| *node)
        .collect::<Vec<_>>();
    let fed = (exact_refs.as_slice(), nodes.as_slice());
    match guarded(|| evaluator(&lowered.program, &[], &named, fed)) {
        Ok(Ok(evaluated)) => Ok(evaluated),
        Ok(Err(EvaluateFailure::Refused(reason))) => {
            Err(error(Stage::Plan, format!("refused: {reason}")))
        }
        Ok(Err(EvaluateFailure::Failed(reason))) => Err(error(Stage::Evaluate, reason)),
        Err(message) => Err(panicked(Stage::Evaluate, message)),
    }
}

/// The ONNX shape of output `name` from [`Lowered::graph_output_shapes`]. The
/// evaluated buffer keeps the element order but may carry another shape
/// label, so the element counts must agree; a mismatch is a compare error
/// naming both shapes, never a silent reshape.
fn logical_output_shape<'lowered>(
    lowered: &'lowered Lowered,
    name: &str,
    evaluated_len: usize,
    evaluated_shape: &[u64],
) -> Result<&'lowered [u64], Outcome> {
    let Some((_, logical)) = lowered
        .graph_output_shapes
        .iter()
        .find(|(shaped, _)| shaped == name)
    else {
        return Err(error(
            Stage::Compare,
            format!("output {name} has no graph_output_shapes entry"),
        ));
    };
    let logical_len: u64 = logical.iter().product();
    if logical_len != evaluated_len as u64 {
        return Err(error(
            Stage::Compare,
            format!(
                "output {name} logical shape {logical:?} holds {logical_len} elements, evaluated shape {evaluated_shape:?} holds {evaluated_len}"
            ),
        ));
    }
    Ok(logical)
}

fn shape_matches(shape: &[u64], expected: &[i64]) -> bool {
    shape.len() == expected.len()
        && shape
            .iter()
            .zip(expected)
            .all(|(&extent, &dim)| i64::try_from(extent) == Ok(dim))
}

fn compare_outputs(lowered: &Lowered, evaluated: &Evaluated, wants: &[TensorProto<'_>]) -> Outcome {
    for (output, ((name, node), want_tensor)) in lowered.graph_outputs.iter().zip(wants).enumerate()
    {
        let Some(program_node) = lowered.program.get(node.0 as usize) else {
            return error(Stage::Compare, format!("output {name} has no program node"));
        };
        let dtype = program_node.dtype();
        let want = match decode_numeric_tensor(want_tensor) {
            Ok(want) => want,
            Err(source) => return error(Stage::Decode, format!("output: {source}")),
        };
        let Some((typed, got_shape)) = evaluated.get_typed(*node) else {
            return error(Stage::Evaluate, format!("output {name} was not returned"));
        };
        let Some(got) = output_words(typed) else {
            return error(
                Stage::Compare,
                format!("output {name} of {dtype:?} has no word view to compare"),
            );
        };
        let logical = match logical_output_shape(lowered, name, got.len(), got_shape) {
            Ok(logical) => logical,
            Err(outcome) => return outcome,
        };
        if !shape_matches(logical, &want_tensor.dims) {
            return Outcome::ShapeFail {
                output,
                got: logical.to_vec(),
                want: want_tensor.dims.clone(),
            };
        }
        if got.len() != want.len() {
            return error(
                Stage::Compare,
                format!(
                    "output {name} has {} elements, expected {}",
                    got.len(),
                    want.len()
                ),
            );
        }
        if let Some(wanted) = exact_want(typed, want_tensor) {
            if let Some((index, held, expected)) = typed.first_difference(&wanted) {
                return Outcome::Fail {
                    output,
                    index,
                    got: held.bits().to_string(),
                    want: expected.bits().to_string(),
                };
            }
            continue;
        }
        // onnx backend-test tolerance: |got - want| <= atol + rtol * |want|; equal values and NaN pairs are close, as numpy assert_allclose does
        let mismatch = got.iter().zip(&want).position(|(&got_value, &want_value)| {
            let close = got_value == want_value
                || (got_value.is_nan() && want_value.is_nan())
                || (dtype.is_float()
                    && (got_value - want_value).abs() <= 1e-7 + 1e-3 * want_value.abs());
            !close
        });
        if let Some(index) = mismatch {
            return Outcome::Fail {
                output,
                index,
                got: got[index].to_string(),
                want: want[index].to_string(),
            };
        }
    }
    Outcome::Pass
}

// an integer output compares at its own width: the expected tensor read through the element row of
// the output's dtype, never narrowed to a word; None where no row holds the dtype
fn exact_want(typed: &TypedBuffer, want: &TensorProto<'_>) -> Option<TypedBuffer> {
    let dtype = typed.dtype();
    if !dtype.is_integer() {
        return None;
    }
    let (declared, bytes) = decode_element_payload(want).ok()?;
    (declared == dtype)
        .then(|| TypedBuffer::from_le_bytes(dtype, &bytes))
        .flatten()
}

// the words an output compares as: each element of the typed buffer through its own row's exact value
fn output_words(typed: &TypedBuffer) -> Option<Vec<ConstantLiteral>> {
    typed.to_words()
}

// a panic inside the evaluator must cost one test, not the whole suite run
fn guarded<T>(work: impl FnOnce() -> T) -> Result<T, String> {
    panic::catch_unwind(AssertUnwindSafe(work)).map_err(|payload| panic_message(payload.as_ref()))
}

fn panic_message(payload: &(dyn Any + Send)) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|message| (*message).to_owned())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "non-string payload".to_owned())
}

#[cfg(test)]
#[path = "seam_tests.rs"]
mod seam_tests;

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use tempfile::TempDir;

    use super::*;
    use proxima_onnx::lower::lower_graph;
    use proxima_onnx::messages::AttributeProto;
    use proxima_onnx::{
        Dimension, DimensionValue, GraphProto, ModelProto, NodeProto, OperatorSetIdProto,
        TensorShapeProto, TypeProto, TypeProtoTensor, TypeValue, ValueInfoProto, write_model_proto,
    };
    use proxima_tensor::cpu::evaluate_named;
    use proxima_tensor::op::ConstantLiteral;

    const SHAPE: [i64; 2] = [2, 3];
    // element type is inferred from TensorProto::float_data, never spelled here
    pub(super) fn left() -> TensorProto<'static> {
        TensorProto {
            float_data: vec![0.5, -1.25, 2.0, 3.5, -0.75, 10.0],
            ..TensorProto::default()
        }
    }

    pub(super) fn right() -> TensorProto<'static> {
        TensorProto {
            float_data: vec![1.5, 0.25, -2.0, 0.5, 4.75, -6.0],
            ..TensorProto::default()
        }
    }

    pub(super) fn sum() -> TensorProto<'static> {
        TensorProto {
            float_data: vec![2.0, -1.0, 0.0, 4.0, 4.0, 4.0],
            ..TensorProto::default()
        }
    }

    fn float_input(name: &'static str) -> ValueInfoProto<'static> {
        let dim = |extent: i64| Dimension {
            value: Some(DimensionValue::Value(extent)),
            denotation: "",
        };
        ValueInfoProto {
            name,
            r#type: Some(TypeProto {
                value: Some(TypeValue::Tensor(TypeProtoTensor {
                    elem_type: 1,
                    shape: Some(TensorShapeProto {
                        dim: SHAPE.iter().map(|&extent| dim(extent)).collect(),
                    }),
                })),
                denotation: "",
            }),
            doc_string: "",
        }
    }

    fn symbolic_input(name: &'static str, param: &'static str) -> ValueInfoProto<'static> {
        let mut info = float_input(name);
        if let Some(TypeValue::Tensor(tensor)) = info
            .r#type
            .as_mut()
            .and_then(|declared| declared.value.as_mut())
        {
            tensor.shape = Some(TensorShapeProto {
                dim: vec![Dimension {
                    value: Some(DimensionValue::Param(param)),
                    denotation: "",
                }],
            });
        }
        info
    }

    #[test]
    fn a_symbolic_dimension_takes_the_extent_of_its_data_set_tensor() {
        let data = TensorProto {
            dims: vec![4],
            float_data: vec![0.5, 1.5, 2.5, 3.5],
            ..TensorProto::default()
        };
        let mut extents = BTreeMap::new();

        pin_symbolic_dims(&symbolic_input("x1", "N"), &data, &mut extents);

        assert_eq!(extents.get("N"), Some(&4));
        assert_ne!(extents.get("N"), Some(&5));
        assert!(has_symbolic_dim(&GraphProto {
            input: vec![symbolic_input("x1", "N")],
            ..GraphProto::default()
        }));
    }

    pub(super) fn model_bytes(op_type: &'static str, inputs: &[&'static str]) -> Vec<u8> {
        model_bytes_with(op_type, inputs, Vec::new())
    }

    fn model_bytes_with(
        op_type: &'static str,
        inputs: &[&'static str],
        attribute: Vec<AttributeProto<'static>>,
    ) -> Vec<u8> {
        let node = NodeProto {
            input: inputs.to_vec(),
            output: vec!["sum"],
            name: "node_0",
            op_type,
            attribute,
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: vec![node],
            name: "test_graph",
            input: inputs.iter().map(|&name| float_input(name)).collect(),
            output: vec![ValueInfoProto {
                name: "sum",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };
        write_model_proto(&ModelProto {
            ir_version: 8,
            opset_import: vec![OperatorSetIdProto {
                domain: "",
                version: 13,
            }],
            producer_name: "backend-test",
            graph: Some(graph),
            ..ModelProto::default()
        })
    }

    // the TensorProto layout the suite's own input_0.pb files use: unpacked
    // dims (field 1), data_type (2), raw_data (9); every length here is < 128
    fn tensor_bytes(dims: &[i64], tensor: &TensorProto<'_>) -> Vec<u8> {
        let raw = tensor
            .float_data
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<u8>>();
        let mut bytes = dims
            .iter()
            .flat_map(|&extent| [0x08, extent as u8])
            .collect::<Vec<u8>>();
        bytes.extend([0x10, 0x01, 0x4a, raw.len() as u8]);
        bytes.extend(raw);
        bytes
    }

    pub(super) fn write_test_dir(
        model: &[u8],
        inputs: &[TensorProto<'_>],
        outputs: &[TensorProto<'_>],
    ) -> TempDir {
        write_test_dir_with_output_dims(model, inputs, outputs, &SHAPE)
    }

    fn write_test_dir_with_output_dims(
        model: &[u8],
        inputs: &[TensorProto<'_>],
        outputs: &[TensorProto<'_>],
        output_dims: &[i64],
    ) -> TempDir {
        let root = tempfile::tempdir().expect("tempdir");
        fs::write(root.path().join("model.onnx"), model).expect("write model");
        let data_set = root.path().join("test_data_set_0");
        fs::create_dir(&data_set).expect("create data set");
        for (index, values) in inputs.iter().enumerate() {
            let path = data_set.join(format!("input_{index}.pb"));
            fs::write(path, tensor_bytes(&SHAPE, values)).expect("write input");
        }
        for (index, values) in outputs.iter().enumerate() {
            let path = data_set.join(format!("output_{index}.pb"));
            fs::write(path, tensor_bytes(output_dims, values)).expect("write output");
        }
        root
    }

    #[test]
    fn an_add_model_with_its_real_tensor_files_passes() {
        let dir = write_test_dir(
            &model_bytes("Add", &["x", "y"]),
            &[left(), right()],
            &[sum()],
        );

        assert_eq!(run_node_test(dir.path()), Outcome::Pass);
    }

    #[test]
    fn a_wrong_expected_output_reports_the_first_mismatching_index() {
        let mut wrong = sum();
        wrong.float_data[4] = 9.0;
        let dir = write_test_dir(
            &model_bytes("Add", &["x", "y"]),
            &[left(), right()],
            &[wrong],
        );

        assert_eq!(
            run_node_test(dir.path()),
            Outcome::Fail {
                output: 0,
                index: 4,
                got: "4".to_owned(),
                want: "9".to_owned()
            }
        );
    }

    #[test]
    fn matching_values_with_a_different_expected_shape_fail_on_shape() {
        let dir = write_test_dir_with_output_dims(
            &model_bytes("Add", &["x", "y"]),
            &[left(), right()],
            &[sum()],
            &[3, 2],
        );

        assert_eq!(
            run_node_test(dir.path()),
            Outcome::ShapeFail {
                output: 0,
                got: vec![2, 3],
                want: vec![3, 2]
            }
        );
    }

    #[test]
    fn a_panic_renders_as_a_panic_line_never_an_ordinary_error() {
        let outcome = panicked(Stage::Evaluate, "index out of bounds".to_owned());

        assert_eq!(
            outcome.to_string(),
            "error stage=evaluate panic=index out of bounds"
        );
    }

    #[test]
    fn a_guarded_panic_carries_its_message() {
        let result = guarded(|| -> u8 { panic!("boom") });

        assert_eq!(result, Err("boom".to_owned()));
    }

    #[test]
    fn an_op_lower_graph_lacks_is_unsupported_with_its_op_type() {
        let dir = write_test_dir(&model_bytes("InventedOpAlpha", &["x"]), &[left()], &[sum()]);

        assert_eq!(
            run_node_test(dir.path()),
            Outcome::Unsupported {
                op_type: "InventedOpAlpha".to_owned()
            }
        );
    }

    #[test]
    fn a_directory_without_a_model_is_a_read_error() {
        let dir = tempfile::tempdir().expect("tempdir");

        let outcome = run_node_test(dir.path());

        assert!(matches!(
            outcome,
            Outcome::Error {
                stage: Stage::Read,
                ..
            }
        ));
    }

    #[test]
    fn run_suite_names_each_test_directory_and_its_outcome() {
        let suite = tempfile::tempdir().expect("tempdir");
        let passing = write_test_dir(
            &model_bytes("Add", &["x", "y"]),
            &[left(), right()],
            &[sum()],
        );
        fs::rename(passing.path(), suite.path().join("test_add")).expect("move test dir");
        let unsupported =
            write_test_dir(&model_bytes("InventedOpAlpha", &["x"]), &[left()], &[sum()]);
        fs::rename(unsupported.path(), suite.path().join("test_sin")).expect("move test dir");

        let results = run_suite(suite.path()).expect("suite");

        let names = results
            .iter()
            .map(|(name, _)| name.as_str())
            .collect::<Vec<_>>();
        assert_eq!(names, ["test_add", "test_sin"]);
        assert_eq!(results[0].1, Outcome::Pass);
    }

    // Flatten axis 0 of [2, 3]: the evaluated buffer keeps its [2, 3] label, the ONNX shape is [1, 6]
    #[test]
    fn a_flatten_output_is_checked_against_its_onnx_shape() {
        let axis = AttributeProto {
            name: "axis",
            i: 0,
            ..AttributeProto::default()
        };
        let model = model_bytes_with("Flatten", &["x"], vec![axis]);
        let passing = write_test_dir_with_output_dims(&model, &[left()], &[left()], &[1, 6]);
        let altered = write_test_dir_with_output_dims(&model, &[left()], &[left()], &SHAPE);

        assert_eq!(run_node_test(passing.path()), Outcome::Pass);
        assert_eq!(
            run_node_test(altered.path()),
            Outcome::ShapeFail {
                output: 0,
                got: vec![1, 6],
                want: vec![2, 3]
            }
        );
    }

    fn typed_output(name: &'static str, elem_type: i32) -> ValueInfoProto<'static> {
        let dim = |extent: i64| Dimension {
            value: Some(DimensionValue::Value(extent)),
            denotation: "",
        };
        ValueInfoProto {
            name,
            r#type: Some(TypeProto {
                value: Some(TypeValue::Tensor(TypeProtoTensor {
                    elem_type,
                    shape: Some(TensorShapeProto {
                        dim: SHAPE.iter().map(|&extent| dim(extent)).collect(),
                    }),
                })),
                denotation: "",
            }),
            doc_string: "",
        }
    }

    pub(super) fn comparison_model_bytes(op_type: &'static str, output_elem_type: i32) -> Vec<u8> {
        let node = NodeProto {
            input: vec!["x", "y"],
            output: vec!["mask"],
            name: "node_0",
            op_type,
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: vec![node],
            name: "test_graph",
            input: vec![float_input("x"), float_input("y")],
            output: vec![typed_output("mask", output_elem_type)],
            ..GraphProto::default()
        };
        write_model_proto(&ModelProto {
            ir_version: 8,
            opset_import: vec![OperatorSetIdProto {
                domain: "",
                version: 13,
            }],
            producer_name: "backend-test",
            graph: Some(graph),
            ..ModelProto::default()
        })
    }

    // a Bool TensorProto the way the suite stores one: dims, data_type, one raw byte per element
    fn bool_tensor_bytes(dims: &[i64], values: &[bool], data_type: u8) -> Vec<u8> {
        let mut bytes = dims
            .iter()
            .flat_map(|&extent| [0x08, extent as u8])
            .collect::<Vec<u8>>();
        bytes.extend([0x10, data_type, 0x4a, values.len() as u8]);
        bytes.extend(values.iter().map(|&value| u8::from(value)));
        bytes
    }

    pub(super) fn write_bool_test_dir(model: &[u8], expected: &[bool], data_type: u8) -> TempDir {
        let root = tempfile::tempdir().expect("tempdir");
        fs::write(root.path().join("model.onnx"), model).expect("write model");
        let data_set = root.path().join("test_data_set_0");
        fs::create_dir(&data_set).expect("create data set");
        for (index, values) in [left(), right()].iter().enumerate() {
            let path = data_set.join(format!("input_{index}.pb"));
            fs::write(path, tensor_bytes(&SHAPE, values)).expect("write input");
        }
        let path = data_set.join("output_0.pb");
        fs::write(path, bool_tensor_bytes(&SHAPE, expected, data_type)).expect("write output");
        root
    }

    pub(super) const BOOL_ELEM_TYPE: i32 = 9;
    pub(super) const LESS_MASK: [bool; 6] = [true, true, false, false, true, false];

    #[test]
    fn a_less_graph_with_a_bool_output_compares_exactly() {
        let model = comparison_model_bytes("Less", BOOL_ELEM_TYPE);
        let passing = write_bool_test_dir(&model, &LESS_MASK, BOOL_ELEM_TYPE as u8);
        let mut altered_mask = LESS_MASK;
        altered_mask[3] = true;
        let altered = write_bool_test_dir(&model, &altered_mask, BOOL_ELEM_TYPE as u8);

        assert_eq!(run_node_test(passing.path()), Outcome::Pass);
        assert_eq!(
            run_node_test(altered.path()),
            Outcome::Fail {
                output: 0,
                index: 3,
                got: "0".to_owned(),
                want: "1".to_owned()
            }
        );
    }

    #[test]
    fn an_output_whose_element_type_has_no_format_is_refused_by_name_at_lowering() {
        let model = comparison_model_bytes("Less", 8);
        let dir = write_bool_test_dir(&model, &LESS_MASK, BOOL_ELEM_TYPE as u8);

        let outcome = run_node_test(dir.path());

        assert!(
            matches!(
                &outcome,
                Outcome::Error { stage: Stage::Lower, message } if message.contains("element type 8")
            ),
            "{outcome:?}"
        );
    }

    fn add_lowered() -> Lowered {
        let leaf = |name: &'static str, data: &[ConstantLiteral]| TensorProto {
            dims: SHAPE.to_vec(),
            data_type: FLOAT_DATA_TYPE,
            float_data: data.to_vec(),
            name,
            ..TensorProto::default()
        };
        let node = NodeProto {
            input: vec!["x", "y"],
            output: vec!["sum"],
            name: "add_node",
            op_type: "Add",
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: vec![node],
            name: "add_graph",
            initializer: vec![
                leaf("x", &left().float_data),
                leaf("y", &right().float_data),
            ],
            output: vec![ValueInfoProto {
                name: "sum",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };
        lower_graph(&graph).expect("the add graph lowers")
    }

    fn compare_add(lowered: &Lowered) -> Outcome {
        let named = lowered
            .initializers
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .collect::<Vec<_>>();
        let nodes = lowered
            .graph_outputs
            .iter()
            .map(|(_, node)| *node)
            .collect::<Vec<_>>();
        let evaluated =
            evaluate_named(&lowered.program, &[], &named, &nodes).expect("the add graph evaluates");
        let bytes = tensor_bytes(&SHAPE, &sum());
        let wants = [decode_tensor(&bytes).expect("the expected tensor decodes")];
        compare_outputs(lowered, &evaluated, &wants)
    }

    #[test]
    fn a_logical_shape_with_another_element_count_than_the_buffer_is_a_compare_error() {
        let mut lowered = add_lowered();
        assert_eq!(compare_add(&lowered), Outcome::Pass);

        lowered.graph_output_shapes[0].1 = vec![4];

        assert_eq!(
            compare_add(&lowered),
            error(
                Stage::Compare,
                "output sum logical shape [4] holds 4 elements, evaluated shape [2, 3] holds 6"
            )
        );
    }

    #[test]
    fn an_output_without_a_graph_output_shapes_entry_is_a_compare_error() {
        let mut lowered = add_lowered();
        assert_eq!(compare_add(&lowered), Outcome::Pass);

        lowered.graph_output_shapes.clear();

        assert_eq!(
            compare_add(&lowered),
            error(
                Stage::Compare,
                "output sum has no graph_output_shapes entry"
            )
        );
    }
}
