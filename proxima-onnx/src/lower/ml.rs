//! The `ai.onnx.ml` ops, each lowered through [`super::function::lower_body`]
//! over ops that already lower. `lower_node` dispatches on the op name and
//! never reads a node's domain, so a name match is enough.
//!
//! `Binarizer(X; threshold = 0)` is the reference's
//! `((x > threshold).astype(x.dtype),)`: a `Greater` against the threshold cast
//! to `X`'s element type, selecting one or zero in that same type.
//!
//! `ArrayFeatureExtractor(data, indices)` is the reference's `data[..., index]`
//! reshaped to `[*data.shape[:-1], add]` (`(1, add)` for a 1-D `data`), where
//! `index` is `indices` flattened and `add` its element count: a `Gather` along
//! the last axis of the flattened indices, with a leading axis added for a
//! vector `data`.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use proxima_tensor::Op;

use super::function::{BodyStep, lower_body};
use super::{FoldState, LowerError, Value, attr_float, lookup};
use crate::messages::NodeProto;

pub(super) fn scope_name(node: &NodeProto<'_>, family: &str, local: &str) -> String {
    let scope = node.output.first().copied().unwrap_or(node.name);
    format!("{scope}/{family}/{local}")
}

pub(super) fn lower_binarizer(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let body = binarizer_steps(node);
    lower_body(program, values, fold, &body)
}

fn binarizer_steps(node: &NodeProto<'_>) -> Vec<BodyStep> {
    let name = |local: &str| scope_name(node, "binarizer", local);
    let input = node.input.first().copied().unwrap_or("");
    let output = node.output.first().copied().unwrap_or("");
    let threshold = attr_float(node, "threshold").unwrap_or_default();
    alloc::vec![
        BodyStep::float_constant(&name("Threshold"), threshold),
        BodyStep::float_constant(&name("Zero"), 0.0),
        BodyStep::float_constant(&name("One"), 1.0),
        BodyStep::new(
            "CastLike",
            &[&name("Threshold"), input],
            &[&name("ThresholdLike")]
        ),
        BodyStep::new("CastLike", &[&name("Zero"), input], &[&name("ZeroLike")]),
        BodyStep::new("CastLike", &[&name("One"), input], &[&name("OneLike")]),
        BodyStep::new(
            "Greater",
            &[input, &name("ThresholdLike")],
            &[&name("Above")]
        ),
        BodyStep::new(
            "Where",
            &[&name("Above"), &name("OneLike"), &name("ZeroLike")],
            &[output]
        ),
    ]
}

pub(super) fn lower_feature_extractor(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let rank = lookup(values, node, 0)?.shape.len();
    let indices = lookup(values, node, 1)?.shape.clone();
    let body = feature_extractor_steps(node, rank, &indices);
    lower_body(program, values, fold, &body)
}

fn feature_extractor_steps(node: &NodeProto<'_>, rank: usize, indices: &[u64]) -> Vec<BodyStep> {
    let name = |local: &str| scope_name(node, "feature_extractor", local);
    let data = node.input.first().copied().unwrap_or("");
    let picks = node.input.get(1).copied().unwrap_or("");
    let output = node.output.first().copied().unwrap_or("");
    let count = indices.iter().product::<u64>() as i64;
    let mut steps = Vec::new();
    let flat = if indices.len() == 1 {
        picks.to_string()
    } else {
        steps.push(BodyStep::ints_constant(&name("Count"), &[count]));
        steps.push(BodyStep::new(
            "Reshape",
            &[picks, &name("Count")],
            &[&name("Flat")],
        ));
        name("Flat")
    };
    let last = rank.saturating_sub(1) as i64;
    let gathered = if rank == 1 {
        name("Row")
    } else {
        output.to_string()
    };
    steps.push(BodyStep::new("Gather", &[data, &flat], &[&gathered]).int("axis", last));
    if rank == 1 {
        steps.push(BodyStep::ints_constant(&name("Lead"), &[0]));
        steps.push(BodyStep::new(
            "Unsqueeze",
            &[&gathered, &name("Lead")],
            &[output],
        ));
    }
    steps
}
