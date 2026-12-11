//! The `ai.onnx.ml` ops, each lowered through [`super::function::lower_body`]
//! over ops that already lower. `lower_node` dispatches on the op name and
//! never reads a node's domain, so a name match is enough.
//!
//! `Binarizer(X; threshold = 0)` is the reference's
//! `((x > threshold).astype(x.dtype),)`: a `Greater` against the threshold cast
//! to `X`'s element type, selecting one or zero in that same type.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use proxima_tensor::Op;

use super::function::{BodyStep, lower_body};
use super::{FoldState, LowerError, Value, attr_float};
use crate::messages::NodeProto;

fn scope_name(node: &NodeProto<'_>, family: &str, local: &str) -> String {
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
