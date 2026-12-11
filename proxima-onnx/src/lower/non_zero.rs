//! `NonZero`, folded at lower time.
//!
//! The output extent `[rank, count]` depends on `X`'s values, so `X` is a lower-time constant
//! (`CONSTANT_SLOTS`, `lower_time_inputs`) and the index matrix is computed here and bound as a
//! folded leaf through `bind_folded_leaf`; a graph output retags it to its declared `int64`. No
//! `Op` and no `ScalarOp` is added. This is `np.vstack(np.nonzero(x))` of `op_non_zero.py`.

use alloc::collections::BTreeMap;
use alloc::vec::Vec;

use proxima_tensor::op::ConstantLiteral;

use super::unique::input_constant;
use super::{FoldState, LowerError, Value, bind_folded_leaf};
use crate::messages::NodeProto;

fn hit_positions(data: &[ConstantLiteral]) -> Vec<usize> {
    data.iter()
        .enumerate()
        .filter(|(_, value)| **value != 0.0)
        .map(|(position, _)| position)
        .collect()
}

fn coordinate(position: usize, dims: &[u64], axis: usize) -> ConstantLiteral {
    let inner = dims[axis + 1..].iter().product::<u64>();
    ((position as u64 / inner) % dims[axis]) as ConstantLiteral
}

fn nonzero_indices(data: &[ConstantLiteral], dims: &[u64]) -> (Vec<u64>, Vec<ConstantLiteral>) {
    let hits = hit_positions(data);
    let indices = (0..dims.len())
        .flat_map(|axis| hits.iter().map(move |&position| (position, axis)))
        .map(|(position, axis)| coordinate(position, dims, axis))
        .collect();
    (alloc::vec![dims.len() as u64, hits.len() as u64], indices)
}

/// `NonZero(X)` with `X` a lower-time constant: the row-major coordinates of every non-zero
/// element as an `int64` matrix of shape `[rank, count]`, one row per axis. An `X` that is not a
/// lower-time constant errors naming that NonZero's output shape depends on `X`'s values.
pub(super) fn lower_non_zero(
    program: &mut Vec<proxima_tensor::Op>,
    values: &mut BTreeMap<alloc::string::String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let (data, dims) = input_constant(fold, node)?;
    let (shape, indices) = nonzero_indices(&data, &dims);
    if let Some(name) = node.output.first() {
        let leaf = bind_folded_leaf(program, fold, name, &shape, indices);
        values.insert((*name).into(), Value::leaf(leaf, shape));
    }
    Ok(())
}
