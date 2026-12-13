use proxima_numeric::DType;
use proxima_onnx::{Lowered, TensorProto};
use proxima_tensor::Op;
use proxima_tensor::cpu::{Evaluated, TypedBuffer};
use proxima_tensor::op::ConstantLiteral;

use super::evaluator::{EvaluateFailure, Evaluator};
use super::input_split::LiveFeeds;
use super::outcome_types::{Outcome, Stage, error, guarded, panicked};
use super::output_comparison::compare_outputs;

pub(super) fn evaluate_and_compare(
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
