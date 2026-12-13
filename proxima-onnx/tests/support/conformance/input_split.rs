use std::collections::BTreeMap;
use std::path::Path;

use proxima_onnx::lower::{InputStructure, NamedStructures, NamedTensors, lower_time_inputs};
use proxima_onnx::{GraphProto, TensorProto, TypeValue, decode_numeric_tensor};
use proxima_tensor::op::ConstantLiteral;

use super::evaluator::Evaluator;
use super::feed_decode::{
    Payload, declared_inputs, decode_declared, decode_groups, payloads_of, pb_files, string_input,
    structure_of,
};
use super::graph_lowering::{LoweredStrings, is_string_declared, lower_with, pin_symbolic_dims};
use super::map_feed;
use super::outcome_types::{Outcome, Stage, error};
use super::output_comparison::compare_all;

pub(super) fn run_data_set(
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

/// The words and payloads of the live inputs, index for index.
#[derive(Clone, Copy)]
pub(super) struct LiveFeeds<'a> {
    pub(super) words: &'a [Vec<ConstantLiteral>],
    pub(super) payloads: &'a [Option<Payload>],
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
