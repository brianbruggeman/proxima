//! Lower-time folds of elementwise ops (`Sub`, `Div`, `Ceil`, `Cast`, ...) over
//! operands that exist only in the fold state ([`FoldState`]): the
//! `Shape`-derived arithmetic ONNX function bodies (`CenterCropPad`, ...) use to
//! compute a `Pad`'s pads or a `Slice`'s bounds, and the float arithmetic the
//! `Range` body uses to compute its trip count. Such a node is a constant fold,
//! never a live [`proxima_tensor::Op`], so its result stays readable as a
//! lower-time constant by `Pad`, `Slice`, `Reshape`, `Loop` and the rest.
//!
//! A float fold computes in the fold store's literal, then rounds to the
//! operand's declared element through proxima-numeric's codec
//! ([`round_to_element`]), the way the reference rounds a float16 result.
//!
//! Composes the fold-state readers [`folded_array`] and the dtype record
//! [`FoldState::constant_dtypes`]; no new `Op`.

use alloc::string::ToString;
use alloc::vec::Vec;

use proxima_numeric::{DType, NumericFormat, decode_blocks, encode_blocks};
use proxima_tensor::op::ConstantLiteral;

use super::extra::reject;
use super::{
    FoldState, LowerError, attr_int, decode_numeric_tensor, element_format, exact_integer_limit,
    find_attr, folded_array,
};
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
        || float_unary_for(op_type).is_some()
}

// a float op over one literal; the element is read for the ops whose rounding depends on it
type FloatUnary = fn(ConstantLiteral, DType) -> ConstantLiteral;

type FloatCombine = fn(ConstantLiteral, ConstantLiteral) -> ConstantLiteral;

fn float_combine_for(op_type: &str) -> Option<FloatCombine> {
    match op_type {
        "Add" => Some(|lhs, rhs| lhs + rhs),
        "Sub" => Some(|lhs, rhs| lhs - rhs),
        "Div" => Some(|lhs, rhs| lhs / rhs),
        "Max" => Some(|lhs, rhs| {
            if lhs.is_nan() || rhs.is_nan() {
                ConstantLiteral::NAN
            } else {
                lhs.max(rhs)
            }
        }),
        _ => None,
    }
}

fn float_unary_for(op_type: &str) -> Option<FloatUnary> {
    match op_type {
        "Ceil" => Some(ceiling),
        "Relu" => Some(|value, _| {
            if value.is_nan() {
                value
            } else {
                value.max(0.0)
            }
        }),
        _ => None,
    }
}

// no float intrinsics in core: truncate through i64, which every literal below
// the element's exact-integer limit fits; at or past it a float is already whole
fn ceiling(value: ConstantLiteral, dtype: DType) -> ConstantLiteral {
    let whole_already =
        exact_integer_limit(dtype).is_none_or(|limit| value.abs() >= limit as ConstantLiteral);
    if !value.is_finite() || whole_already {
        return value;
    }
    let truncated = value as i64 as ConstantLiteral;
    if truncated < value {
        truncated + 1.0
    } else {
        truncated
    }
}

/// `value` as `dtype` stores it: encoded into the element and read back, so a
/// float16 or bfloat16 result carries the rounding the declared element gives.
/// `None` for an element with no scalar layout or a value the codec refuses.
fn round_to_element(dtype: DType, value: ConstantLiteral) -> Option<ConstantLiteral> {
    let DType::Layout(layout) = dtype else {
        return None;
    };
    let format = NumericFormat::Scalar(layout);
    let mut bytes = alloc::vec![0u8; usize::from(format.bytes_per_block())];
    encode_blocks(&format, &[value], &mut bytes).ok()?;
    let mut decoded = [ConstantLiteral::default()];
    decode_blocks(&format, &bytes, &mut decoded).ok()?;
    Some(decoded[0])
}

// a float op over folded operands of one float element: Add, Sub, Div, Max, Ceil, Relu
fn fold_float_elementwise(fold: &mut FoldState, node: &NodeProto<'_>) -> bool {
    let unary = float_unary_for(node.op_type);
    let combine = float_combine_for(node.op_type);
    let arity = if unary.is_some() { 1 } else { 2 };
    if (unary.is_none() && combine.is_none()) || node.input.len() != arity {
        return false;
    }
    let Some((dtype, arrays)) = typed_operands(fold, node, DType::is_float) else {
        return false;
    };
    let element = |values: &[ConstantLiteral]| match (unary, combine) {
        (Some(apply), _) => apply(values[0], dtype),
        (_, Some(apply)) => apply(values[0], values[1]),
        _ => values[0],
    };
    let Some(folded) = float_positions(&arrays, dtype, element) else {
        return false;
    };
    store_fold(fold, node, folded, dtype)
}

// operands of equal length, or a single element broadcast against the rest
fn float_positions<F>(arrays: &[Elements], dtype: DType, element: F) -> Option<Elements>
where
    F: Fn(&[ConstantLiteral]) -> ConstantLiteral,
{
    let length = arrays.iter().map(Vec::len).max().unwrap_or(0);
    let fits = |array: &Elements| array.len() == length || array.len() == 1;
    if length == 0 || !arrays.iter().all(fits) {
        return None;
    }
    (0..length)
        .map(|index| {
            let values: Vec<ConstantLiteral> = arrays
                .iter()
                .map(|array| array[index % array.len()])
                .collect();
            round_to_element(dtype, element(&values))
        })
        .collect()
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
    if fold_float_elementwise(fold, node) {
        return Ok(true);
    }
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
    if node.output.is_empty() {
        return Ok(false);
    }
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
    Ok(store_fold(fold, node, folded, dtype))
}

// the folded elements, their element type and the declared dims of the operand that sets the length
fn store_fold(fold: &mut FoldState, node: &NodeProto<'_>, folded: Elements, dtype: DType) -> bool {
    let Some(output) = node.output.first() else {
        return false;
    };
    let shape = broadcast_shape(fold, node, folded.len());
    fold.constant_arrays.insert(output.to_string(), folded);
    fold.constant_dtypes.insert(output.to_string(), dtype);
    if let Some(shape) = shape {
        fold.constant_tensor_shapes
            .insert(output.to_string(), shape);
    }
    true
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

// key on `to`, not the mapped dtype, since an unknown id falls back to a float
fn fold_cast(fold: &mut FoldState, node: &NodeProto<'_>) -> Result<bool, LowerError> {
    let Some(to) = attr_int(node, "to").and_then(|value| i32::try_from(value).ok()) else {
        return Ok(false);
    };
    if node.input.len() != 1 || element_format(to).is_err() {
        return Ok(false);
    }
    fold_cast_to(fold, node, super::onnx_dtype_to_op_dtype(to))
}

/// Folds the cast of `node`'s first input, a lower-time integer or float, to
/// `target`: an integer target truncates toward zero, a bool is non-zero, a
/// float target rounds to its element ([`round_to_element`]). Returns whether
/// it folded; a float8 target, which has its own saturation rules, stays live.
pub(super) fn fold_cast_to(
    fold: &mut FoldState,
    node: &NodeProto<'_>,
    target: DType,
) -> Result<bool, LowerError> {
    let Some(source) = node.input.first().copied() else {
        return Ok(false);
    };
    let Some(from) = fold.constant_dtypes.get(source).copied() else {
        return Ok(false);
    };
    let narrow_float = target
        .format()
        .is_some_and(|format| format.size_bytes() < 2);
    if !(from.is_integer() || from.is_float()) || (target.is_float() && narrow_float) {
        return Ok(false);
    }
    let Some(array) = folded_array(fold, source) else {
        return Ok(false);
    };
    let mut folded = Elements::with_capacity(array.len());
    for value in array {
        match cast_element(node, value, (from, target))? {
            Some(cast) => folded.push(cast),
            None => return Ok(false),
        }
    }
    Ok(store_fold(fold, node, folded, target))
}

// None leaves the node live: a value the target cannot hold exactly in the fold store
fn cast_element(
    node: &NodeProto<'_>,
    value: ConstantLiteral,
    (from, target): (DType, DType),
) -> Result<Option<ConstantLiteral>, LowerError> {
    if target == DType::Bool {
        return Ok(Some(ConstantLiteral::from(value != 0.0)));
    }
    if !target.is_integer() {
        return Ok(round_to_element(target, value));
    }
    let whole = if from.is_integer() {
        exact_integer(value)
            .ok()
            .map(|whole| whole as ConstantLiteral)
    } else {
        truncate_float(node, value, target)?
    };
    // a value the integer element cannot hold wraps in the live cast, so it stays live
    Ok(whole.filter(|&kept| round_to_element(target, kept) == Some(kept)))
}

// a float read as an integer drops its fraction; past the literal's exact range
// the integer would round, so the fold refuses rather than store a neighbour
fn truncate_float(
    node: &NodeProto<'_>,
    value: ConstantLiteral,
    target: DType,
) -> Result<Option<ConstantLiteral>, LowerError> {
    if !value.is_finite() {
        return Ok(None);
    }
    let limit = 2u64.pow(ConstantLiteral::MANTISSA_DIGITS);
    let whole = value as i64;
    if whole.unsigned_abs() > limit {
        let reason = alloc::format!(
            "{} cannot store a value past {limit} in {target:?}: the compute word holds integers exactly only below {limit}",
            node.op_type
        );
        return Err(reject(node, reason));
    }
    Ok(Some(whole as ConstantLiteral))
}

// every operand folded, none live, all one integer type
fn integer_operands(fold: &FoldState, node: &NodeProto<'_>) -> Option<(DType, Vec<Elements>)> {
    if node.input.len() < 2 {
        return None;
    }
    typed_operands(fold, node, DType::is_integer)
}

// every operand folded, none live, all one element type that `accepts`
fn typed_operands(
    fold: &FoldState,
    node: &NodeProto<'_>,
    accepts: fn(DType) -> bool,
) -> Option<(DType, Vec<Elements>)> {
    let dtype = *fold.constant_dtypes.get(*node.input.first()?)?;
    let same_type = |name: &&str| fold.constant_dtypes.get(*name) == Some(&dtype);
    if !accepts(dtype) || !node.input.iter().all(same_type) {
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
    if dtype.is_float() || !node.input.iter().all(same_type) {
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
