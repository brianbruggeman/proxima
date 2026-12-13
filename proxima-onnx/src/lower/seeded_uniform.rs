//! `RandomUniformLike` and `RandomUniform`: `RandomState(seed).rand(*shape)` rounded once to the
//! element type, then `* (high - low) + low`, as the reference ops compute it
//! (`op_random_uniform.py:13-15`). The two ops differ only in where the shape comes from, an input
//! for the like form and the `shape` attribute for the other, so both bind one folded leaf built by
//! [`uniform_leaf`]. Draws and the seed come from [`super::seeded`].

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use proxima_tensor::NodeId;
use proxima_tensor::Op;
use proxima_tensor::op::ConstantLiteral;

use super::seeded::{
    draw_integers, float_seed, output_stem, require_leaf_dtype, require_wire_dtype, wire_id,
};
use super::{
    FoldState, LowerError, Value, attr_float, attr_int, attr_ints, bind_folded_leaf, bind_output,
    extra, lookup,
};
use crate::messages::NodeProto;

pub(super) const UNIT: ConstantLiteral = 1.0 / 9_007_199_254_740_992.0;
const ONNX_FLOAT_TYPE: i64 = 1;

/// `RandomUniformLike`: the output has the input's shape and, unless `dtype` says otherwise, its
/// element type.
pub(super) fn lower_random_uniform_like(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let like = lookup(values, node, 0)?.clone();
    let leaf = uniform_leaf(program, fold, node, &like.shape)?;
    require_leaf_dtype(program, node, &like, leaf)?;
    if let Some(wire) = attr_int(node, "dtype").filter(|wire| *wire != 0) {
        require_wire_dtype(program, node, wire_id(node, wire)?, leaf)?;
    }
    bind_output(values, node, 0, leaf, like.shape);
    Ok(())
}

/// `RandomUniform`: no input; the shape is the `shape` attribute and `dtype` defaults to float.
pub(super) fn lower_random_uniform(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let shape = shape_attribute(node)?;
    let leaf = uniform_leaf(program, fold, node, &shape)?;
    let wire = attr_int(node, "dtype").unwrap_or(ONNX_FLOAT_TYPE);
    require_wire_dtype(program, node, wire_id(node, wire)?, leaf)?;
    bind_output(values, node, 0, leaf, shape);
    Ok(())
}

fn shape_attribute(node: &NodeProto<'_>) -> Result<Vec<u64>, LowerError> {
    let dims = attr_ints(node, "shape")
        .ok_or_else(|| extra::reject(node, "RandomUniform has no shape attribute".to_string()))?;
    if dims.is_empty() {
        let reason = "RandomUniform shape cannot be empty, as the reference raises ValueError";
        return Err(extra::reject(node, reason.to_string()));
    }
    dims.iter()
        .map(|&dim| {
            u64::try_from(dim).map_err(|_| {
                extra::reject(
                    node,
                    format!("RandomUniform shape dimension {dim} is negative"),
                )
            })
        })
        .collect()
}

fn uniform_leaf(
    program: &mut Vec<Op>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
    shape: &[u64],
) -> Result<NodeId, LowerError> {
    let seed = float_seed(node)?;
    let high = attr_float(node, "high").unwrap_or(1.0);
    let low = attr_float(node, "low").unwrap_or(0.0);
    let count = shape.iter().product::<u64>() as usize;
    let span = high - low;
    let drawn: Vec<ConstantLiteral> = draw_integers(seed, count)
        .into_iter()
        .map(|draw| draw as ConstantLiteral * UNIT * span + low)
        .collect();
    let name = format!("{}.uniform", output_stem(node)?);
    Ok(bind_folded_leaf(program, fold, &name, shape, drawn))
}
