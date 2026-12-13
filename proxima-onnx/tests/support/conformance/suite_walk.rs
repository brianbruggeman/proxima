use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use proxima_onnx::{GraphProto, parse_complete};
use proxima_tensor::cpu::{Evaluated, TypedBuffer};
use proxima_tensor::op::ConstantLiteral;
use proxima_tensor::{NodeId, Op};

use super::evaluator::{EvaluateFailure, Evaluator, cpu_reference};
use super::graph_lowering::lower_fixed;
use super::input_split::run_data_set;
use super::outcome_types::error;
pub use super::outcome_types::{Outcome, Stage};

const DATA_SET_PREFIX: &str = "test_data_set_";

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
/// [`EvaluateFailure`] (a [`Display`](core::fmt::Display) type).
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
