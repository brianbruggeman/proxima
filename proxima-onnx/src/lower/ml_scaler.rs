//! `Scaler` lowered through [`super::function::lower_body`] over ops that
//! already lower. The reference (`op_scaler.py:11-12`) computes
//! `(x - offset) * scale`, and `op_run.py:111` turns each FLOATS attribute into
//! single-width values, so both steps round once in `x`'s own width: a `Sub`
//! then a `Mul`, each against a constant cast to `x`'s element type. A wider `x`
//! widens those constants exactly.
//!
//! Each list is one value or one per feature (the last axis). Integer `x` would
//! need a cast whose target has no compliant source, so it is refused by name.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use proxima_tensor::Op;
use proxima_tensor::op::ConstantLiteral;

use super::function::{BodyStep, lower_body};
use super::ml::scope_name;
use super::string_tensor::refuse;
use super::{FoldState, LowerError, Value, declared_dtype, find_attr, lookup};
use crate::messages::NodeProto;

fn list_of<'node>(
    node: &'node NodeProto<'_>,
    attribute: &str,
    features: u64,
) -> Result<&'node [ConstantLiteral], LowerError> {
    let values = find_attr(node, attribute).map_or(&[][..], |found| found.floats.as_slice());
    let fits = values.len() == 1 || values.len() as u64 == features;
    if fits {
        return Ok(values);
    }
    let reason = format!(
        "attribute {attribute} has {} values, not 1 or the {features} features of the last axis",
        values.len()
    );
    Err(refuse(node, reason))
}

fn refuse_input(
    program: &[Op],
    values: &BTreeMap<String, Value>,
    fold: &FoldState,
    node: &NodeProto<'_>,
) -> Result<u64, LowerError> {
    let input = node.input.first().copied().unwrap_or("");
    let shape = &lookup(values, node, 0)?.shape;
    let Some(features) = shape.last().copied() else {
        return Err(refuse(
            node,
            String::from("input is a scalar, not a tensor"),
        ));
    };
    let dtype = declared_dtype(program, values, fold, (node, input))?;
    if !dtype.is_float() {
        let reason =
            format!("input shape {shape:?} has element {dtype:?}, which is not fractional");
        return Err(refuse(node, reason));
    }
    Ok(features)
}

pub(super) fn lower_scaler(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let features = refuse_input(program, values, fold, node)?;
    let offset = list_of(node, "offset", features)?;
    let scale = list_of(node, "scale", features)?;
    let body = scaler_steps(node, offset, scale);
    lower_body(program, values, fold, &body)
}

fn scaler_steps(
    node: &NodeProto<'_>,
    offset: &[ConstantLiteral],
    scale: &[ConstantLiteral],
) -> Vec<BodyStep> {
    let name = |local: &str| scope_name(node, "scaler", local);
    let input = node.input.first().copied().unwrap_or("");
    let output = node.output.first().copied().unwrap_or("");
    alloc::vec![
        BodyStep::floats_constant(&name("Offset"), offset),
        BodyStep::floats_constant(&name("Scale"), scale),
        BodyStep::new(
            "CastLike",
            &[&name("Offset"), input],
            &[&name("OffsetLike")]
        ),
        BodyStep::new("CastLike", &[&name("Scale"), input], &[&name("ScaleLike")]),
        BodyStep::new("Sub", &[input, &name("OffsetLike")], &[&name("Centered")]),
        BodyStep::new("Mul", &[&name("Centered"), &name("ScaleLike")], &[output]),
    ]
}
