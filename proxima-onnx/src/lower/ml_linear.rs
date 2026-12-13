//! `LinearRegressor` lowered through [`super::function::lower_body`] over ops
//! that already lower. The reference (`op_linear_regressor.py:15-23`) casts
//! `coefficients` and `intercepts` to `X`'s type, reshapes the coefficients to
//! `(targets, n).T` with `n = len(coefficients) // targets`, and returns
//! `x @ coefficients + intercepts`: a `CastLike`, `Reshape`, `Transpose`,
//! `MatMul` and `Add`. Only `post_transform` `NONE` is defined there. Absent
//! `intercepts` add nothing, as onnxruntime does; the reference instead casts
//! `None` (`:16`), which disagrees.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use proxima_tensor::Op;
use proxima_tensor::op::ConstantLiteral;

use super::function::{BodyStep, lower_body};
use super::ml::scope_name;
use super::string_tensor::refuse;
use super::{FoldState, LowerError, Value, attr_int, find_attr, lookup};
use crate::messages::NodeProto;

pub(super) fn floats_of<'node>(node: &'node NodeProto<'_>, name: &str) -> &'node [ConstantLiteral] {
    find_attr(node, name).map_or(&[], |attribute| attribute.floats.as_slice())
}

pub(super) fn refuse_post_transform(node: &NodeProto<'_>) -> Result<(), LowerError> {
    let named = find_attr(node, "post_transform").map_or(&b"NONE"[..], |attribute| attribute.s);
    if named.is_empty() || named == b"NONE" {
        return Ok(());
    }
    let shown = String::from_utf8_lossy(named);
    Err(refuse(
        node,
        format!("post_transform {shown:?} is not defined by the reference; only \"NONE\" lowers"),
    ))
}

fn target_count(node: &NodeProto<'_>) -> Result<usize, LowerError> {
    let declared = attr_int(node, "targets").unwrap_or(1);
    usize::try_from(declared)
        .ok()
        .filter(|count| *count > 0)
        .ok_or_else(|| refuse(node, format!("targets {declared} is not a positive count")))
}

fn feature_count(node: &NodeProto<'_>, targets: usize) -> Result<usize, LowerError> {
    let length = floats_of(node, "coefficients").len();
    if length == 0 || !length.is_multiple_of(targets) {
        return Err(refuse(
            node,
            format!("coefficients length {length} is not a positive multiple of targets {targets}"),
        ));
    }
    Ok(length / targets)
}

fn refuse_intercepts(node: &NodeProto<'_>, targets: usize) -> Result<(), LowerError> {
    let length = floats_of(node, "intercepts").len();
    if length != 0 && length != targets && length != 1 {
        return Err(refuse(
            node,
            format!("intercepts length {length} does not broadcast over targets {targets}"),
        ));
    }
    Ok(())
}

fn refuse_input_shape(
    node: &NodeProto<'_>,
    shape: &[u64],
    features: usize,
) -> Result<(), LowerError> {
    match shape {
        [_, columns] if *columns == features as u64 => Ok(()),
        _ => Err(refuse(
            node,
            format!("input shape {shape:?} is not [N, {features}] for the coefficients"),
        )),
    }
}

pub(super) fn lower_linear_regressor(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    refuse_post_transform(node)?;
    let targets = target_count(node)?;
    let features = feature_count(node, targets)?;
    refuse_intercepts(node, targets)?;
    refuse_input_shape(node, &lookup(values, node, 0)?.shape, features)?;
    let has_intercepts = !floats_of(node, "intercepts").is_empty();
    let mut body = constant_steps(node, targets, features);
    body.extend(compute_steps(node, has_intercepts));
    if has_intercepts {
        body.extend(intercept_steps(node));
    }
    lower_body(program, values, fold, &body)
}

fn constant_steps(node: &NodeProto<'_>, targets: usize, features: usize) -> Vec<BodyStep> {
    let name = |local: &str| scope_name(node, "linear_regressor", local);
    let input = node.input.first().copied().unwrap_or("");
    let dims = [targets as i64, features as i64];
    alloc::vec![
        BodyStep::floats_constant(&name("Coefficients"), floats_of(node, "coefficients")),
        BodyStep::ints_constant(&name("Dims"), &dims),
        BodyStep::new(
            "CastLike",
            &[&name("Coefficients"), input],
            &[&name("CoefficientsLike")]
        ),
    ]
}

fn compute_steps(node: &NodeProto<'_>, has_intercepts: bool) -> Vec<BodyStep> {
    let name = |local: &str| scope_name(node, "linear_regressor", local);
    let input = node.input.first().copied().unwrap_or("");
    let output = node.output.first().copied().unwrap_or("");
    let scores = if has_intercepts {
        name("Scores")
    } else {
        output.into()
    };
    alloc::vec![
        BodyStep::new(
            "Reshape",
            &[&name("CoefficientsLike"), &name("Dims")],
            &[&name("Matrix")]
        ),
        BodyStep::new("Transpose", &[&name("Matrix")], &[&name("Weights")]).ints("perm", &[1, 0]),
        BodyStep::new("MatMul", &[input, &name("Weights")], &[&scores]),
    ]
}

fn intercept_steps(node: &NodeProto<'_>) -> Vec<BodyStep> {
    let name = |local: &str| scope_name(node, "linear_regressor", local);
    let input = node.input.first().copied().unwrap_or("");
    let output = node.output.first().copied().unwrap_or("");
    alloc::vec![
        BodyStep::floats_constant(&name("Intercepts"), floats_of(node, "intercepts")),
        BodyStep::new(
            "CastLike",
            &[&name("Intercepts"), input],
            &[&name("InterceptsLike")]
        ),
        BodyStep::new(
            "Add",
            &[&name("Scores"), &name("InterceptsLike")],
            &[output]
        ),
    ]
}
