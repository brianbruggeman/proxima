//! Scans and generators: `CumSum`, `ConstantOfShape`, `Range`, `Trilu`, `EyeLike`, `Size`, `OneHot` and `CumProd`.
//!
//! `CumSum` and `CumProd` are scans lowered as one [`Op::Reduce`] with [`Keep::Scan`], the
//! form `proxima-tensor/src/op.rs` names "every prefix, preserving the reduced
//! axis". No new `Op` and no `ScalarOp` is introduced (see [`crate`]'s scope
//! note, and `docs/omega/08-the-ir.md`).
//!
//! The scan runs along the innermost iteration axis, so the scanned axis is
//! moved last by the operand's [`IndexPattern`] (a transpose) and a second
//! identity [`Op::Elementwise`] reads the result back in the input's axis
//! order. `reverse` is the reversing affine map (`coeff -1`, `offset
//! extent - 1`) on both reads; `exclusive` pads one identity element on the
//! scan's leading side with [`pad_axis`] and the read-back takes the prefix.

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;

use proxima_numeric::DType;
use proxima_tensor::op::ConstantLiteral;
use proxima_tensor::{
    AxisIndex, AxisTerm, Extent, IndexMap, IndexPattern, Keep, NodeId, Op, Reduce, ReduceInit,
    ScalarOp, append, projection,
};

use super::extra::{
    constant_literals, constant_operand, normalized_axis, pointwise, pointwise_constant,
    pointwise_pair, positive_gate, reject,
};
use super::{
    FoldState, LowerError, Value, attr_int, bind_output, build_elementwise,
    build_elementwise_dtype, constant_scalar, declared_dtype, decode_numeric_tensor,
    dtype_or_error, find_attr, folded_array, identity_pattern, lookup, onnx_dtype_to_op_dtype,
    optional_input, pad_axis, scalar_broadcast_pattern,
};
use crate::messages::NodeProto;
use crate::types::DataType;

/// One cumulative node's resolved attributes and scan body.
struct Cumulative {
    axis: usize,
    reverse: bool,
    exclusive: bool,
    body: ScalarOp,
    init: ReduceInit,
}

fn identity_of(init: ReduceInit) -> ConstantLiteral {
    match init {
        ReduceInit::One => 1.0,
        _ => 0.0,
    }
}

fn scan_order(rank: usize, axis: usize) -> Vec<u16> {
    (0..rank as u16)
        .filter(|&position| usize::from(position) != axis)
        .chain(core::iter::once(axis as u16))
        .collect()
}

fn walk_index(iter_axis: u16, reversed: bool, last: u64, len: Option<u64>) -> AxisIndex {
    let (coefficient, offset) = if reversed { (-1, last as i32) } else { (1, 0) };
    AxisIndex {
        terms: core::iter::once(AxisTerm::scaled(iter_axis, coefficient)).collect(),
        offset,
        len: len.map(|extent| Extent::Static(extent as u32)),
    }
}

fn scan_axis_index(
    order: &[u16],
    plan: &Cumulative,
    scan_len: u64,
    operand_axis: usize,
) -> AxisIndex {
    let position = order
        .iter()
        .position(|&entry| usize::from(entry) == operand_axis)
        .map_or(0, |found| found as u16);
    let flipped = plan.reverse && operand_axis == plan.axis;
    walk_index(position, flipped, scan_len - 1, flipped.then_some(scan_len))
}

fn scan_pattern(order: &[u16], plan: &Cumulative, scan_len: u64) -> IndexPattern {
    IndexPattern {
        iter_rank: order.len() as u16,
        axes: (0..order.len())
            .map(|axis| scan_axis_index(order, plan, scan_len, axis))
            .collect(),
    }
}

fn read_back_pattern(order: &[u16], plan: &Cumulative, extent: u64) -> IndexPattern {
    let axes = order
        .iter()
        .map(|&original| {
            let scanned = usize::from(original) == plan.axis;
            let reversed = plan.reverse && scanned;
            walk_index(original, reversed, extent - 1, scanned.then_some(extent))
        })
        .collect();
    IndexPattern {
        iter_rank: order.len() as u16,
        axes,
    }
}

fn cumulative_axis(
    node: &NodeProto<'_>,
    fold: &FoldState,
    rank: usize,
) -> Result<usize, LowerError> {
    let axis = constant_operand(node, fold, 1)?
        .first()
        .copied()
        .ok_or_else(|| reject(node, alloc::format!("{} axis input is empty", node.op_type)))?;
    normalized_axis(node, axis, rank)
}

fn flag(node: &NodeProto<'_>, name: &str) -> bool {
    attr_int(node, name).unwrap_or(0) != 0
}

fn unscannable(node: &NodeProto<'_>) -> LowerError {
    let what = "of a view or a zero-extent axis is not lowered";
    reject(node, alloc::format!("{} {what}", node.op_type))
}

fn cumulative_plan(
    node: &NodeProto<'_>,
    fold: &FoldState,
    input: &Value,
    (body, init): (ScalarOp, ReduceInit),
) -> Result<Cumulative, LowerError> {
    let axis = cumulative_axis(node, fold, input.shape.len())?;
    if input.view.is_some() || input.shape[axis] == 0 {
        return Err(unscannable(node));
    }
    let reverse = flag(node, "reverse");
    let exclusive = flag(node, "exclusive");
    Ok(Cumulative {
        axis,
        reverse,
        exclusive,
        body,
        init,
    })
}

/// The scan's source: the input, or with `exclusive` the input padded by one
/// identity element on the side the scan starts from.
fn scan_source(program: &mut Vec<Op>, input: &Value, plan: &Cumulative) -> Value {
    if !plan.exclusive {
        return input.clone();
    }
    let (before, after) = (u64::from(!plan.reverse), u64::from(plan.reverse));
    pad_axis(
        program,
        input,
        plan.axis,
        before,
        after,
        identity_of(plan.init),
    )
}

/// What the scan reads: the source through the transposing pattern, or for
/// `reverse` a flipped copy (an identity read that reverses the axis, which
/// carries the declared length a scan's own read cannot) read in place.
fn scan_operand(
    program: &mut Vec<Op>,
    source: &Value,
    order: &[u16],
    plan: &Cumulative,
) -> (NodeId, IndexPattern) {
    let pattern = scan_pattern(order, plan, source.shape[plan.axis]);
    if !plan.reverse {
        return (source.node, pattern);
    }
    let operands = alloc::vec![(source.node, IndexMap::Affine(pattern))];
    let flipped = build_elementwise(program, ScalarOp::Identity, operands);
    (flipped, identity_pattern(order.len()))
}

fn scan_reduce(dtype: DType, operand: NodeId, in_map: IndexPattern, plan: &Cumulative) -> Reduce {
    let out_map = identity_pattern(usize::from(in_map.iter_rank));
    Reduce {
        dtype,
        body: plan.body,
        init: plan.init,
        operand,
        in_map: IndexMap::Affine(in_map),
        out_map: IndexMap::Affine(out_map),
        keep: Keep::Scan,
        name: None,
    }
}

fn scan_node(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    source: &Value,
    order: &[u16],
    plan: &Cumulative,
) -> Result<NodeId, LowerError> {
    let dtype = dtype_or_error(program, source.node, node)?;
    let (operand, in_map) = scan_operand(program, source, order, plan);
    let scan = scan_reduce(dtype, operand, in_map, plan);
    Ok(append(program, Op::Reduce(scan)))
}

fn read_back(
    program: &mut Vec<Op>,
    scan: NodeId,
    order: &[u16],
    plan: &Cumulative,
    extent: u64,
) -> NodeId {
    let pattern = read_back_pattern(order, plan, extent);
    let operands = alloc::vec![(scan, IndexMap::Affine(pattern))];
    build_elementwise(program, ScalarOp::Identity, operands)
}

fn scan_result(
    program: &mut Vec<Op>,
    scan: NodeId,
    input: &Value,
    (order, plan): (&[u16], &Cumulative),
) -> NodeId {
    let straight = !plan.reverse && !plan.exclusive && plan.axis + 1 == input.shape.len();
    if straight {
        return scan;
    }
    read_back(program, scan, order, plan, input.shape[plan.axis])
}

/// `CumSum(x, axis; exclusive = 0, reverse = 0)` and, with another body and
/// identity, `CumProd`: `axis` is input 1, a lower-time constant
/// ([`super::CONSTANT_SLOTS`]), negatives wrapped. Composes
/// [`Op::Reduce`] + [`Keep::Scan`], [`pad_axis`] for the exclusive shift and
/// an identity [`Op::Elementwise`] for the read-back.
pub(super) fn lower_cumulative(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &FoldState,
    node: &NodeProto<'_>,
    scan_body: (ScalarOp, ReduceInit),
) -> Result<(), LowerError> {
    let input = lookup(values, node, 0)?.clone();
    let plan = cumulative_plan(node, fold, &input, scan_body)?;
    let order = scan_order(input.shape.len(), plan.axis);
    let source = scan_source(program, &input, &plan);
    let scan = scan_node(program, node, &source, &order, &plan)?;
    let result = scan_result(program, scan, &input, (&order, &plan));
    bind_output(values, node, 0, result, input.shape);
    Ok(())
}

fn require_real(node: &NodeProto<'_>, data_type: i32, what: &str) -> Result<DType, LowerError> {
    let dtype = onnx_dtype_to_op_dtype(data_type);
    if dtype.is_float() {
        return Ok(dtype);
    }
    let reason = alloc::format!(
        "{} {what} element type {data_type} is not a real-valued element type: waits for PROXIMAONNX-5",
        node.op_type
    );
    Err(reject(node, reason))
}

fn fill_value(node: &NodeProto<'_>) -> Result<(DType, ConstantLiteral), LowerError> {
    let Some(tensor) = find_attr(node, "value").and_then(|attribute| attribute.t.as_ref()) else {
        return Ok((onnx_dtype_to_op_dtype(DataType::Float as i32), 0.0));
    };
    let dtype = require_real(node, tensor.data_type, "value")?;
    let first = decode_numeric_tensor(tensor)?.first().copied();
    first.map(|value| (dtype, value)).ok_or_else(|| {
        let reason = alloc::format!("{} value tensor is empty", node.op_type);
        reject(node, reason)
    })
}

fn extents_of(
    node: &NodeProto<'_>,
    fold: &FoldState,
    index: usize,
) -> Result<Vec<u64>, LowerError> {
    constant_operand(node, fold, index)?
        .into_iter()
        .map(|extent| {
            let reason = alloc::format!("negative extent {extent} in input {index}");
            u64::try_from(extent).map_err(|_| reject(node, reason))
        })
        .collect()
}

pub(super) fn constant_of(
    program: &mut Vec<Op>,
    dtype: DType,
    dims: &[u64],
    value: ConstantLiteral,
) -> NodeId {
    let shape = dims
        .iter()
        .map(|&extent| Extent::Static(extent as u32))
        .collect();
    append(
        program,
        Op::Constant {
            dtype,
            shape,
            value,
        },
    )
}

/// `ConstantOfShape(shape; value = 0)`: `shape` is input 0, a lower-time
/// constant ([`super::CONSTANT_SLOTS`]); the result is one [`Op::Constant`]
/// of that shape holding `value`'s single element, typed by `value`'s own
/// element type. A `value` that is not real-valued waits for PROXIMAONNX-5
/// and errors naming it.
pub(super) fn lower_constant_of_shape(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let dims = extents_of(node, fold, 0)?;
    let (dtype, value) = fill_value(node)?;
    let filled = constant_of(program, dtype, &dims, value);
    bind_output(values, node, 0, filled, dims);
    Ok(())
}

fn range_scalar(
    node: &NodeProto<'_>,
    fold: &FoldState,
    index: usize,
    label: &str,
) -> Result<ConstantLiteral, LowerError> {
    constant_literals(node, fold, index)?
        .first()
        .copied()
        .filter(|scalar| scalar.is_finite())
        .ok_or_else(|| {
            let reason =
                alloc::format!("Range {label} (input {index}) must be a finite lower-time scalar");
            reject(node, reason)
        })
}

/// `ceil` without the std float method: truncate, then step up when the
/// truncation fell short; a negative count is an empty range.
fn steps_to_count(quotient: ConstantLiteral) -> u64 {
    let whole = quotient as i64;
    let count = if (whole as ConstantLiteral) < quotient {
        whole + 1
    } else {
        whole
    };
    count.max(0) as u64
}

fn range_length(
    node: &NodeProto<'_>,
    start: ConstantLiteral,
    limit: ConstantLiteral,
    delta: ConstantLiteral,
) -> Result<u64, LowerError> {
    if delta == 0.0 {
        let reason = String::from("Range delta (input 2) must not be zero");
        return Err(reject(node, reason));
    }
    Ok(steps_to_count((limit - start) / delta))
}

fn empty_range(program: &mut Vec<Op>, dtype: DType) -> NodeId {
    let shape = alloc::vec![Extent::Static(0)];
    let empty = Op::Constant {
        dtype,
        shape,
        value: 0.0,
    };
    append(program, empty)
}

/// The element type [`FoldState::constant_dtypes`] recorded for input
/// `index`, which the spec makes the output type (`Range`'s `start`,
/// `OneHot`'s `values`); an input with none errors naming it.
fn typing_input_dtype(
    node: &NodeProto<'_>,
    fold: &FoldState,
    (index, label): (usize, &str),
) -> Result<DType, LowerError> {
    let name = node.input.get(index).copied().unwrap_or_default();
    fold.constant_dtypes.get(name).copied().ok_or_else(|| {
        let reason = alloc::format!(
            "{} {label} (input {index}) {name:?} has no recorded element type, so the output type is unknown",
            node.op_type
        );
        reject(node, reason)
    })
}

fn scaled_by_constant(
    program: &mut Vec<Op>,
    dtype: DType,
    body: ScalarOp,
    (source, constant): (NodeId, ConstantLiteral),
    rank: usize,
) -> NodeId {
    let scalar = constant_of(program, dtype, &[], constant);
    let operands = alloc::vec![
        (source, IndexMap::Affine(identity_pattern(rank))),
        (scalar, IndexMap::Affine(scalar_broadcast_pattern(rank))),
    ];
    build_elementwise_dtype(program, dtype, body, operands)
}

fn range_node(
    program: &mut Vec<Op>,
    dtype: DType,
    (start, delta): (ConstantLiteral, ConstantLiteral),
    count: u64,
) -> NodeId {
    if count == 0 {
        return empty_range(program, dtype);
    }
    let position = iota(program, dtype, count);
    let scaled = scaled_by_constant(program, dtype, ScalarOp::Multiply, (position, delta), 1);
    scaled_by_constant(program, dtype, ScalarOp::Add, (scaled, start), 1)
}

/// `Range(start, limit, delta)`: all three are lower-time scalars
/// ([`super::CONSTANT_SLOTS`]); `n = max(ceil((limit - start) / delta), 0)` is
/// computed here and the result is `start + delta * Iota(n)`, an empty
/// [`Op::Constant`] when `n` is zero. Every node takes the element type of
/// `start` as [`FoldState::constant_dtypes`] recorded it, per the spec's
/// "same type as start"; a `start` with no recorded type errors naming it.
/// A zero `delta` errors naming input 2.
pub(super) fn lower_range(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let start = range_scalar(node, fold, 0, "start")?;
    let limit = range_scalar(node, fold, 1, "limit")?;
    let delta = range_scalar(node, fold, 2, "delta")?;
    let count = range_length(node, start, limit, delta)?;
    let dtype = typing_input_dtype(node, fold, (0, "start"))?;
    let result = range_node(program, dtype, (start, delta), count);
    bind_output(values, node, 0, result, alloc::vec![count]);
    Ok(())
}

/// One position axis: `0..extent` as an [`Op::Iota`] of `dtype`.
fn iota(program: &mut Vec<Op>, dtype: DType, extent: u64) -> NodeId {
    let extent = Extent::Static(extent as u32);
    append(program, Op::Iota { dtype, extent })
}

/// `column - row` over the trailing matrix, as a rank-2 read of two
/// [`Op::Iota`] axes.
fn band_difference(program: &mut Vec<Op>, dtype: DType, rows: u64, columns: u64) -> NodeId {
    let row = iota(program, dtype, rows);
    let column = iota(program, dtype, columns);
    let operands = alloc::vec![
        (column, IndexMap::Affine(projection(2, &[1]))),
        (row, IndexMap::Affine(projection(2, &[0]))),
    ];
    build_elementwise(program, ScalarOp::Subtract, operands)
}

/// 1 where `column - row` is on the kept side of diagonal `k` (`>= k` upper,
/// `<= k` lower): the integer difference, shifted by one, is positive.
fn band_mask(
    program: &mut Vec<Op>,
    dtype: DType,
    (rows, columns): (u64, u64),
    k: i64,
    upper: bool,
) -> NodeId {
    let difference = band_difference(program, dtype, rows, columns);
    let (signed, offset) = if upper {
        (difference, 1 - k)
    } else {
        (pointwise(program, ScalarOp::Negate, difference, 2), k + 1)
    };
    let shifted = pointwise_constant(program, ScalarOp::Add, signed, offset as ConstantLiteral, 2);
    positive_gate(program, shifted, 2)
}

fn trilu_input(
    values: &BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<Value, LowerError> {
    let input = lookup(values, node, 0)?.clone();
    if input.shape.len() < 2 || input.view.is_some() {
        let reason = String::from("Trilu needs a rank >= 2 input without a virtual axis view");
        return Err(reject(node, reason));
    }
    Ok(input)
}

fn trilu_k(node: &NodeProto<'_>, fold: &FoldState) -> Result<i64, LowerError> {
    if optional_input(node, 1).is_none() {
        return Ok(0);
    }
    Ok(constant_operand(node, fold, 1)?
        .first()
        .copied()
        .unwrap_or(0))
}

/// `Select(mask, x, 0)` with the rank-2 mask read through a projection of the
/// last two iteration axes, so leading axes batch.
fn mask_select(program: &mut Vec<Op>, mask: NodeId, input: &Value) -> NodeId {
    let rank = input.shape.len();
    let matrix = projection(rank as u16, &[rank as u16 - 2, rank as u16 - 1]);
    let zero = constant_scalar(program, 0.0);
    let operands = alloc::vec![
        (mask, IndexMap::Affine(matrix)),
        (input.node, IndexMap::Affine(identity_pattern(rank))),
        (zero, IndexMap::Affine(scalar_broadcast_pattern(rank))),
    ];
    build_elementwise(program, ScalarOp::Select, operands)
}

/// `Trilu(x, k; upper = 1)`: `k` is input 1, a lower-time constant
/// ([`super::CONSTANT_SLOTS`], default 0); the last two axes are the matrix and
/// leading axes batch. The result is `Select(band_mask, x, 0)`.
pub(super) fn lower_trilu(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let input = trilu_input(values, node)?;
    let rank = input.shape.len();
    let dtype = dtype_or_error(program, input.node, node)?;
    let upper = attr_int(node, "upper").unwrap_or(1) != 0;
    let matrix = (input.shape[rank - 2], input.shape[rank - 1]);
    let mask = band_mask(program, dtype, matrix, trilu_k(node, fold)?, upper);
    let result = mask_select(program, mask, &input);
    bind_output(values, node, 0, result, input.shape);
    Ok(())
}

fn eye_like_input(
    values: &BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<Value, LowerError> {
    let input = lookup(values, node, 0)?.clone();
    if input.shape.len() != 2 || input.view.is_some() {
        let reason = String::from("EyeLike needs a rank-2 input without a virtual axis view");
        return Err(reject(node, reason));
    }
    Ok(input)
}

/// The output type: the `dtype` attribute when present, else the input's own.
fn eye_like_dtype(
    program: &[Op],
    values: &BTreeMap<String, Value>,
    fold: &FoldState,
    node: &NodeProto<'_>,
) -> Result<DType, LowerError> {
    match attr_int(node, "dtype") {
        Some(data_type) => require_real(node, data_type as i32, "dtype"),
        None => {
            let name = node.input.first().copied().unwrap_or_default();
            declared_dtype(program, values, fold, (node, name))
        }
    }
}

/// `EyeLike(x; k = 0, dtype)`: 1 where `column == row + k` over `x`'s
/// rank-2 shape, else 0 -- `Equal` of two [`Op::Iota`] axes, the row shifted by
/// `k`. Only `x`'s shape is read. A `dtype` attribute that is not real-valued
/// waits for PROXIMAONNX-5 and errors naming it.
pub(super) fn lower_eye_like(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let input = eye_like_input(values, node)?;
    let dtype = eye_like_dtype(program, values, fold, node)?;
    let shift = attr_int(node, "k").unwrap_or(0) as ConstantLiteral;
    let row = iota(program, dtype, input.shape[0]);
    let column = iota(program, dtype, input.shape[1]);
    let shifted = pointwise_constant(program, ScalarOp::Add, row, shift, 1);
    let operands = alloc::vec![
        (column, IndexMap::Affine(projection(2, &[1]))),
        (shifted, IndexMap::Affine(projection(2, &[0]))),
    ];
    let diagonal = build_elementwise_dtype(program, dtype, ScalarOp::Equal, operands);
    bind_output(values, node, 0, diagonal, input.shape);
    Ok(())
}

/// `Size(x)`: the element count of `x`'s static shape as a rank-0 folded
/// constant, recorded in the fold state the way [`super::lower_shape`] records
/// its result (no live [`Op`]); a consumer that reads it as data gets it
/// materialized by `materialize_folded_operands`, and `constant_tensor_shapes`
/// carries the empty shape so it materializes as a scalar, not a length-1 vector.
pub(super) fn lower_size(
    values: &BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let count = counted_elements(values, fold, node)?;
    if let Some(name) = node.output.first() {
        let counted = alloc::vec![count as ConstantLiteral];
        fold.constant_arrays.insert(String::from(*name), counted);
        fold.constant_dtypes.insert(
            String::from(*name),
            onnx_dtype_to_op_dtype(DataType::Int64 as i32),
        );
        fold.constant_tensor_shapes
            .insert(String::from(*name), Vec::new());
    }
    Ok(())
}

/// A live operand counts its static shape; a lower-time-only one (a `Shape`
/// output) counts its folded array, so the fold stays unmaterialized.
fn counted_elements(
    values: &BTreeMap<String, Value>,
    fold: &FoldState,
    node: &NodeProto<'_>,
) -> Result<u64, LowerError> {
    let folded = node
        .input
        .first()
        .filter(|name| !values.contains_key(**name))
        .and_then(|name| folded_array(fold, name));
    match folded {
        Some(array) => Ok(array.len() as u64),
        None => Ok(lookup(values, node, 0)?.shape.iter().product()),
    }
}

fn one_hot_values(
    node: &NodeProto<'_>,
    fold: &FoldState,
) -> Result<(ConstantLiteral, ConstantLiteral), LowerError> {
    match constant_literals(node, fold, 2)?.as_slice() {
        &[off, on] => Ok((off, on)),
        other => {
            let reason = alloc::format!(
                "OneHot values (input 2) holds {} elements, expected [off, on]",
                other.len()
            );
            Err(reject(node, reason))
        }
    }
}

fn one_hot_depth(node: &NodeProto<'_>, fold: &FoldState) -> Result<u64, LowerError> {
    constant_literals(node, fold, 1)?
        .first()
        .copied()
        .filter(|depth| depth.is_finite() && *depth >= 1.0)
        .map(|depth| depth as u64)
        .ok_or_else(|| {
            let reason = "OneHot depth (input 1) must be a lower-time scalar of at least 1";
            reject(node, String::from(reason))
        })
}

/// Negative indices count from the end: `index + depth` where `index < 0`.
fn wrap_negative(program: &mut Vec<Op>, indices: NodeId, depth: u64, rank: usize) -> NodeId {
    let negated = pointwise(program, ScalarOp::Negate, indices, rank);
    let is_negative = positive_gate(program, negated, rank);
    let depth = depth as ConstantLiteral;
    let correction = pointwise_constant(program, ScalarOp::Multiply, is_negative, depth, rank);
    pointwise_pair(program, ScalarOp::Add, indices, correction, rank)
}

/// `Equal(Iota(depth) on the inserted axis, wrapped)`, both read through
/// projections of the output's iteration space that pick or skip that axis.
fn one_hot_mask(
    program: &mut Vec<Op>,
    (dtype, out_dtype): (DType, DType),
    wrapped: NodeId,
    (depth, axis): (u64, usize),
    rank: usize,
) -> NodeId {
    let width = rank as u16 + 1;
    let position = iota(program, dtype, depth);
    let picked = projection(width, &[axis as u16]);
    let skipped: Vec<u16> = (0..width).filter(|&at| usize::from(at) != axis).collect();
    let operands = alloc::vec![
        (position, IndexMap::Affine(picked)),
        (wrapped, IndexMap::Affine(projection(width, &skipped))),
    ];
    build_elementwise_dtype(program, out_dtype, ScalarOp::Equal, operands)
}

/// `off + (on - off) * mask`: the lower-time `values = [off, on]` applied to
/// the hit mask, typed like `values`.
fn one_hot_select(
    program: &mut Vec<Op>,
    dtype: DType,
    mask: NodeId,
    (off, on): (ConstantLiteral, ConstantLiteral),
    rank: usize,
) -> NodeId {
    let scaled = scaled_by_constant(program, dtype, ScalarOp::Multiply, (mask, on - off), rank);
    scaled_by_constant(program, dtype, ScalarOp::Add, (scaled, off), rank)
}

/// `OneHot(indices, depth, values; axis = -1)`: `depth` (input 1) and
/// `values = [off, on]` (input 2) are lower-time ([`super::CONSTANT_SLOTS`]);
/// the result is `off + (on - off) * Equal(Iota(depth) on the inserted axis,
/// wrapped index)`, negative indices wrapped by `depth` and real-valued
/// indices compared as they are. An index outside `[-depth, depth)` matches no
/// position and yields `off`. The result is typed like `values` (the spec's
/// output type), read from [`FoldState::constant_dtypes`]; a `values` with no
/// recorded type errors naming it.
pub(super) fn lower_one_hot(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let indices = lookup(values, node, 0)?.clone();
    let rank = indices.shape.len();
    let axis = normalized_axis(node, attr_int(node, "axis").unwrap_or(-1), rank + 1)?;
    let depth = one_hot_depth(node, fold)?;
    let dtype = dtype_or_error(program, indices.node, node)?;
    let out_dtype = typing_input_dtype(node, fold, (2, "values"))?;
    let wrapped = wrap_negative(program, indices.node, depth, rank);
    let mask = one_hot_mask(program, (dtype, out_dtype), wrapped, (depth, axis), rank);
    let selected = one_hot_values(node, fold)?;
    let result = one_hot_select(program, out_dtype, mask, selected, rank + 1);
    let mut shape = indices.shape;
    shape.insert(axis, depth);
    bind_output(values, node, 0, result, shape);
    Ok(())
}
