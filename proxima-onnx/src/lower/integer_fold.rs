//! Lower-time folds of integer elementwise ops (`Sub`, `Div`, ...) over operands
//! that exist only in the fold state ([`FoldState`]): the `Shape`-derived
//! arithmetic ONNX function bodies (`CenterCropPad`, ...) use to compute a
//! `Pad`'s pads or a `Slice`'s bounds. Such a node is a constant fold, never a
//! live [`proxima_tensor::Op`], so its result stays readable as a lower-time
//! constant by `Pad`, `Slice`, `Reshape` and the rest.
//!
//! Composes the fold-state readers [`folded_array`] and the dtype record
//! [`FoldState::constant_dtypes`]; no new `Op`.

use alloc::string::ToString;
use alloc::vec::Vec;

use proxima_numeric::DType;
use proxima_tensor::op::ConstantLiteral;

use super::extra::reject;
use super::{FoldState, LowerError, folded_array};
use crate::messages::NodeProto;

type Elements = Vec<ConstantLiteral>;

// None is a division by zero, which has no integer result
type Combine = fn(i64, i64) -> Option<i64>;

fn combine_for(op_type: &str) -> Option<Combine> {
    match op_type {
        "Add" => Some(|lhs, rhs| Some(lhs.wrapping_add(rhs))),
        "Sub" => Some(|lhs, rhs| Some(lhs.wrapping_sub(rhs))),
        "Div" => Some(i64::checked_div),
        "Max" => Some(|lhs, rhs| Some(lhs.max(rhs))),
        _ => None,
    }
}

/// Whether [`fold_integer_elementwise`] has a fold for `op_type`.
pub(super) fn folds(op_type: &str) -> bool {
    combine_for(op_type).is_some()
}

/// Folds `node` when its op has an integer fold and every operand is a
/// lower-time constant of one integer element type. Returns whether it
/// folded; a node that does not fold is left for the live lowering.
pub(super) fn fold_integer_elementwise(
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<bool, LowerError> {
    let Some(combine) = combine_for(node.op_type) else {
        return Ok(false);
    };
    let Some((dtype, arrays)) = integer_operands(fold, node) else {
        return Ok(false);
    };
    let Some(output) = node.output.first() else {
        return Ok(false);
    };
    let Some(folded) = combine_arrays(&arrays, combine) else {
        let reason = alloc::format!(
            "{} cannot fold: a zero divisor or mismatched lengths",
            node.op_type
        );
        return Err(reject(node, reason));
    };
    let shape = broadcast_shape(fold, node, folded.len());
    fold.constant_arrays.insert(output.to_string(), folded);
    fold.constant_dtypes.insert(output.to_string(), dtype);
    if let Some(shape) = shape {
        fold.constant_tensor_shapes
            .insert(output.to_string(), shape);
    }
    Ok(true)
}

// every operand folded, none live, all one integer type
fn integer_operands(fold: &FoldState, node: &NodeProto<'_>) -> Option<(DType, Vec<Elements>)> {
    if node.input.len() < 2 {
        return None;
    }
    let dtype = *fold.constant_dtypes.get(node.input[0])?;
    let same_type = |name: &&str| fold.constant_dtypes.get(*name) == Some(&dtype);
    if !dtype.is_integer() || !node.input.iter().all(same_type) {
        return None;
    }
    let arrays: Option<Vec<Elements>> = node
        .input
        .iter()
        .map(|name| folded_array(fold, name))
        .collect();
    Some((dtype, arrays?))
}

// operands of equal length, or a single element broadcast against the rest
fn combine_arrays(arrays: &[Elements], combine: Combine) -> Option<Elements> {
    let length = arrays.iter().map(Vec::len).max()?;
    let fits = |array: &Elements| array.len() == length || array.len() == 1;
    if length == 0 || !arrays.iter().all(fits) {
        return None;
    }
    let at = |array: &Elements, index: usize| array[index % array.len()] as i64;
    (0..length)
        .map(|index| {
            let first = at(&arrays[0], index);
            let folded = arrays[1..]
                .iter()
                .try_fold(first, |acc, array| combine(acc, at(array, index)));
            folded.map(|value| value as ConstantLiteral)
        })
        .collect()
}

// the declared dims of the operand that sets the output length
fn broadcast_shape(fold: &FoldState, node: &NodeProto<'_>, length: usize) -> Option<Vec<u64>> {
    node.input
        .iter()
        .filter_map(|name| fold.constant_tensor_shapes.get(*name))
        .find(|shape| shape.iter().product::<u64>() == length as u64)
        .cloned()
}
