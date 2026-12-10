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
use super::{FoldState, LowerError, attr_int, decode_numeric_tensor, find_attr, folded_array};
use crate::messages::NodeProto;

type Elements = Vec<ConstantLiteral>;

// None is a division by zero, which has no integer result
type Combine = fn(i64, i64) -> Option<i64>;

// a comparison reduces two integers to a 0 or 1 in their own element type
type Compare = fn(i64, i64) -> bool;

// a boolean logic op over 0/1 values; the arity names how many values it reads
type Logic = fn(&[i64]) -> i64;

fn combine_for(op_type: &str) -> Option<Combine> {
    match op_type {
        "Add" => Some(|lhs, rhs| Some(lhs.wrapping_add(rhs))),
        "Sub" => Some(|lhs, rhs| Some(lhs.wrapping_sub(rhs))),
        "Div" => Some(i64::checked_div),
        "Max" => Some(|lhs, rhs| Some(lhs.max(rhs))),
        "Mod" => Some(remainder_of_divisor_sign),
        _ => None,
    }
}

fn compare_for(op_type: &str) -> Option<Compare> {
    match op_type {
        "Equal" => Some(|lhs, rhs| lhs == rhs),
        "Less" => Some(|lhs, rhs| lhs < rhs),
        "Greater" => Some(|lhs, rhs| lhs > rhs),
        _ => None,
    }
}

fn logic_for(op_type: &str) -> Option<(usize, Logic)> {
    match op_type {
        "Not" => Some((1, |values| i64::from(values[0] == 0))),
        "And" => Some((2, |values| i64::from(values[0] != 0 && values[1] != 0))),
        "Or" => Some((2, |values| i64::from(values[0] != 0 || values[1] != 0))),
        _ => None,
    }
}

/// Whether [`fold_integer_elementwise`] has a fold for `op_type`.
pub(super) fn folds(op_type: &str) -> bool {
    combine_for(op_type).is_some()
        || compare_for(op_type).is_some()
        || logic_for(op_type).is_some()
        || op_type == "Where"
        || op_type == "Cast"
        || op_type == "Identity"
        || op_type == "Neg"
}

// fmod=0 carries the divisor's sign, like Python's `%`, not rem_euclid's
// non-negative result when the divisor is negative
fn remainder_of_divisor_sign(dividend: i64, divisor: i64) -> Option<i64> {
    let remainder = dividend.checked_rem(divisor)?;
    let aligned = remainder == 0 || (remainder < 0) == (divisor < 0);
    Some(if aligned {
        remainder
    } else {
        remainder + divisor
    })
}

/// Folds `node` when its op has a fold and every operand is a lower-time
/// constant of the right element type. Returns whether it folded; a node
/// that does not fold is left for the live lowering.
pub(super) fn fold_integer_elementwise(
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<bool, LowerError> {
    if let Some(combine) = combine_for(node.op_type) {
        // fmod=1 keeps the dividend's sign, the default carries the divisor's
        let combine = match (node.op_type, attr_int(node, "fmod")) {
            ("Mod", Some(1)) => i64::checked_rem,
            _ => combine,
        };
        let Some((dtype, arrays)) = integer_operands(fold, node) else {
            return Ok(false);
        };
        return write_fold(fold, node, &arrays, dtype, move |values| {
            combine(values[0], values[1]).ok_or(Unfoldable::Undefined)
        });
    }
    if let Some(compare) = compare_for(node.op_type) {
        let Some((dtype, arrays)) = integer_operands(fold, node) else {
            return Ok(false);
        };
        return write_fold(fold, node, &arrays, dtype, move |values| {
            Ok(i64::from(compare(values[0], values[1])))
        });
    }
    if let Some((arity, logic)) = logic_for(node.op_type) {
        let Some((dtype, arrays)) = zero_one_operands(fold, node, arity) else {
            return Ok(false);
        };
        return write_fold(fold, node, &arrays, dtype, move |values| Ok(logic(values)));
    }
    if node.op_type == "Neg" {
        return fold_negate(fold, node);
    }
    if node.op_type == "Where" {
        let Some((dtype, arrays)) = where_operands(fold, node) else {
            return Ok(false);
        };
        return write_fold(fold, node, &arrays, dtype, |values| {
            Ok(if values[0] != 0 { values[1] } else { values[2] })
        });
    }
    if node.op_type == "Cast" {
        return fold_cast(fold, node);
    }
    if node.op_type == "Identity" {
        return Ok(fold_identity(fold, node));
    }
    if node.op_type == "ConstantOfShape" {
        return fold_constant_of_shape(fold, node);
    }
    Ok(false)
}

/// Folds a `Range` over folded integer bounds into the fold state, for a
/// caller that knows the output is read only as a lower-time constant (a
/// reduction's axes), so no live typed node is needed. The length is the whole
/// steps from start to limit, rounded up as the spec's ceil does; a zero delta
/// or a bound the literal cannot hold exactly is left to the live lowering.
/// Returns whether it folded.
pub(super) fn fold_range(fold: &mut FoldState, node: &NodeProto<'_>) -> bool {
    let Some((dtype, arrays)) = integer_operands(fold, node) else {
        return false;
    };
    let Some(output) = node.output.first() else {
        return false;
    };
    let [Some(start), Some(limit), Some(delta)] = [0, 1, 2].map(|at| single_integer(&arrays, at))
    else {
        return false;
    };
    let Some(sequence) = integer_sequence(start, limit, delta) else {
        return false;
    };
    let length = sequence.len() as u64;
    fold.constant_arrays.insert(output.to_string(), sequence);
    fold.constant_dtypes.insert(output.to_string(), dtype);
    fold.constant_tensor_shapes
        .insert(output.to_string(), alloc::vec![length]);
    true
}

fn single_integer(arrays: &[Elements], at: usize) -> Option<i64> {
    match arrays.get(at)?.as_slice() {
        &[only] => exact_integer(only).ok(),
        _ => None,
    }
}

fn integer_sequence(start: i64, limit: i64, delta: i64) -> Option<Elements> {
    let span = i128::from(limit) - i128::from(start);
    let step = i128::from(delta);
    if step == 0 {
        return None;
    }
    let count = if (span > 0) == (step > 0) && span != 0 {
        (span.abs() + step.abs() - 1) / step.abs()
    } else {
        0
    };
    (0..count)
        .map(|index| literal_of(i64::try_from(i128::from(start) + index * step).ok()?).ok())
        .collect()
}

// an integer fill over a folded shape is itself a folded array; a float fill
// stays the live constant the generator lowers
fn fold_constant_of_shape(fold: &mut FoldState, node: &NodeProto<'_>) -> Result<bool, LowerError> {
    let (Some(shape_name), Some(output)) = (node.input.first(), node.output.first()) else {
        return Ok(false);
    };
    let Some(tensor) = find_attr(node, "value").and_then(|attribute| attribute.t.as_ref()) else {
        return Ok(false);
    };
    let dtype = super::onnx_dtype_to_op_dtype(tensor.data_type);
    let Some(shape) = folded_array(fold, shape_name) else {
        return Ok(false);
    };
    let Some(&literal) = decode_numeric_tensor(tensor)?.first() else {
        return Ok(false);
    };
    if !dtype.is_integer() || exact_integer(literal).is_err() {
        return Ok(false);
    }
    let Some(dims) = non_negative_extents(node, &shape)? else {
        return Ok(false);
    };
    let Some(count) = dims
        .iter()
        .try_fold(1u64, |total, &dim| total.checked_mul(dim))
    else {
        return Ok(false);
    };
    let Ok(length) = usize::try_from(count) else {
        return Ok(false);
    };
    fold.constant_arrays
        .insert(output.to_string(), alloc::vec![literal; length]);
    fold.constant_dtypes.insert(output.to_string(), dtype);
    fold.constant_tensor_shapes.insert(output.to_string(), dims);
    Ok(true)
}

fn non_negative_extents(
    node: &NodeProto<'_>,
    shape: &[ConstantLiteral],
) -> Result<Option<Vec<u64>>, LowerError> {
    let mut dims = Vec::with_capacity(shape.len());
    for &extent in shape {
        let Ok(whole) = exact_integer(extent) else {
            return Ok(None);
        };
        let dim = u64::try_from(whole)
            .map_err(|_| reject(node, alloc::format!("negative extent {whole} in input 0")))?;
        dims.push(dim);
    }
    Ok(Some(dims))
}

// an identity hands its folded operand on unchanged: values, dtype and declared dims
fn fold_identity(fold: &mut FoldState, node: &NodeProto<'_>) -> bool {
    let (Some(input), Some(output)) = (node.input.first(), node.output.first()) else {
        return false;
    };
    // an initializer stays a live tensor: a branch output must remain bound
    if fold.initializer_data.contains_key(*input) {
        return false;
    }
    let Some(array) = folded_array(fold, input) else {
        return false;
    };
    let dtype = fold.constant_dtypes.get(*input).copied();
    let shape = fold.constant_tensor_shapes.get(*input).cloned();
    fold.constant_arrays.insert(output.to_string(), array);
    if let Some(dtype) = dtype {
        fold.constant_dtypes.insert(output.to_string(), dtype);
    }
    if let Some(shape) = shape {
        fold.constant_tensor_shapes
            .insert(output.to_string(), shape);
    }
    true
}

// write a folded output back to the fold state under its element dtype
fn write_fold<F>(
    fold: &mut FoldState,
    node: &NodeProto<'_>,
    arrays: &[Elements],
    dtype: DType,
    fold_at: F,
) -> Result<bool, LowerError>
where
    F: Fn(&[i64]) -> Result<i64, Unfoldable>,
{
    let Some(output) = node.output.first() else {
        return Ok(false);
    };
    let folded = match fold_positions(arrays, fold_at) {
        Ok(folded) => folded,
        Err(Unfoldable::Inexact) => return Ok(false),
        Err(Unfoldable::Undefined) => {
            let reason = alloc::format!(
                "{} cannot fold: a zero divisor or mismatched lengths",
                node.op_type
            );
            return Err(reject(node, reason));
        }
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

// negation folds wrapping-exact like Sub: the one element it overflows (the
// type's minimum read as i64) stays a live node
fn fold_negate(fold: &mut FoldState, node: &NodeProto<'_>) -> Result<bool, LowerError> {
    let [input] = node.input.as_slice() else {
        return Ok(false);
    };
    let Some(dtype) = fold.constant_dtypes.get(*input).copied() else {
        return Ok(false);
    };
    let Some(array) = folded_array(fold, input) else {
        return Ok(false);
    };
    if !dtype.is_integer() {
        return Ok(false);
    }
    write_fold(fold, node, &[array], dtype, |values| {
        values[0].checked_neg().ok_or(Unfoldable::Inexact)
    })
}

// a cast folds when the identity read is exact: to an integer, or to FLOAT
// (id 1) whose literals are the fold store's own; any other float target needs
// a real conversion the f32 store cannot do, so it stays live. key on `to`,
// not the mapped dtype, since an unknown id falls back to a float.
fn fold_cast(fold: &mut FoldState, node: &NodeProto<'_>) -> Result<bool, LowerError> {
    let Some(to) = attr_int(node, "to").and_then(|value| i32::try_from(value).ok()) else {
        return Ok(false);
    };
    let to_dtype = super::onnx_dtype_to_op_dtype(to);
    if node.input.len() != 1 || (!to_dtype.is_integer() && to != 1) {
        return Ok(false);
    }
    let Some(from_dtype) = fold.constant_dtypes.get(node.input[0]).copied() else {
        return Ok(false);
    };
    if !from_dtype.is_integer() {
        return Ok(false);
    }
    let Some(array) = folded_array(fold, node.input[0]) else {
        return Ok(false);
    };
    write_fold(fold, node, &[array], to_dtype, |values| Ok(values[0]))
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

// `arity` integer operands of one type whose values are all 0 or 1
fn zero_one_operands(
    fold: &FoldState,
    node: &NodeProto<'_>,
    arity: usize,
) -> Option<(DType, Vec<Elements>)> {
    if node.input.len() != arity {
        return None;
    }
    let dtype = *fold.constant_dtypes.get(node.input[0])?;
    let same_type = |name: &&str| fold.constant_dtypes.get(*name) == Some(&dtype);
    if !dtype.is_integer() || !node.input.iter().all(same_type) {
        return None;
    }
    let arrays: Vec<Elements> = node
        .input
        .iter()
        .map(|name| folded_array(fold, name))
        .collect::<Option<_>>()?;
    if arrays
        .iter()
        .flatten()
        .any(|&value| value != 0.0 && value != 1.0)
    {
        return None;
    }
    Some((dtype, arrays))
}

// an integer 0/1 condition and two same-typed branches, all folded
fn where_operands(fold: &FoldState, node: &NodeProto<'_>) -> Option<(DType, [Elements; 3])> {
    if node.input.len() != 3 {
        return None;
    }
    let branch = *fold.constant_dtypes.get(node.input[1])?;
    if !branch.is_integer() || fold.constant_dtypes.get(node.input[2])? != &branch {
        return None;
    }
    let condition = fold.constant_dtypes.get(node.input[0])?;
    if !condition.is_integer() {
        return None;
    }
    let arrays = [
        folded_array(fold, node.input[0])?,
        folded_array(fold, node.input[1])?,
        folded_array(fold, node.input[2])?,
    ];
    if arrays[0].iter().any(|&value| value != 0.0 && value != 1.0) {
        return None;
    }
    Some((branch, arrays))
}

// operands of equal length, or a single element broadcast against the rest
fn fold_positions<F>(arrays: &[Elements], fold_at: F) -> Result<Elements, Unfoldable>
where
    F: Fn(&[i64]) -> Result<i64, Unfoldable>,
{
    let length = arrays.iter().map(Vec::len).max().unwrap_or(0);
    let fits = |array: &Elements| array.len() == length || array.len() == 1;
    if length == 0 || !arrays.iter().all(fits) {
        return Err(Unfoldable::Undefined);
    }
    (0..length)
        .map(|index| {
            let values: Vec<i64> = arrays
                .iter()
                .map(|array| exact_integer(array[index % array.len()]))
                .collect::<Result<_, _>>()?;
            literal_of(fold_at(&values)?)
        })
        .collect()
}

// the integer a literal holds, or none when the literal is not a whole number in i64 range
fn exact_integer(literal: ConstantLiteral) -> Result<i64, Unfoldable> {
    let value = literal as i64;
    let whole = value as ConstantLiteral == literal;
    match whole && i128::from(value) == literal as i128 {
        true => Ok(value),
        false => Err(Unfoldable::Inexact),
    }
}

// the literal for `value`, refused unless it reads back as the same integer
fn literal_of(value: i64) -> Result<ConstantLiteral, Unfoldable> {
    let literal = value as ConstantLiteral;
    match i128::from(value) == literal as i128 {
        true => Ok(literal),
        false => Err(Unfoldable::Inexact),
    }
}

// why a fold is refused: inexact leaves the node live, undefined is a lowering error
enum Unfoldable {
    Inexact,
    Undefined,
}

// the declared dims of the operand that sets the output length
fn broadcast_shape(fold: &FoldState, node: &NodeProto<'_>, length: usize) -> Option<Vec<u64>> {
    node.input
        .iter()
        .filter_map(|name| fold.constant_tensor_shapes.get(*name))
        .find(|shape| shape.iter().product::<u64>() == length as u64)
        .cloned()
}
