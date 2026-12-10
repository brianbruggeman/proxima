//! `DequantizeLinear`, `QuantizeLinear` and `DynamicQuantizeLinear`.
//!
//! Each is a composition of nodes the lowering already builds: the integer
//! retag [`retag_value`] is `Cast`'s, the per-axis and blocked scale reads are
//! a [`Value::view`] and a [`gather_op`] over an index tensor, and the
//! arithmetic is [`ScalarOp`] bodies over [`physical_read`]'s broadcast. No new
//! `Op` and no new `ScalarOp`; rounding and saturation are explicit bodies,
//! never a property of storage.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use proxima_numeric::{DType, NumericFormat};
use proxima_tensor::op::ConstantLiteral;
use proxima_tensor::{Extent, IndexMap, Op, ScalarOp, append};

use super::extra::{bind_value, normalized_axis, reject};
use super::{
    FoldState, LowerError, Value, as_index, attr_int, attribute_dtype, build_elementwise_dtype,
    constant_scalar_of, declared_dtype, dtype_or_error, exact_integer_limit, gather_covered,
    gather_op, gathered_value, identity_pattern, lookup, materialize_view, onnx_dtype_to_op_dtype,
    optional_input, physical_read, plain_value, retag_value, scalar_broadcast_pattern,
    settle_flattened,
};
use crate::messages::NodeProto;
use crate::types::DataType;

/// One `body` over `inputs` in `dtype`, read through [`physical_read`] like
/// `lower_pointwise`, returned unbound so the caller can compose further nodes.
fn pointwise_in(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    dtype: DType,
    (body, inputs): (ScalarOp, &[&Value]),
) -> Result<Value, LowerError> {
    let settled = settle_flattened(program, node, inputs)?;
    let operands: Vec<&Value> = settled.iter().collect();
    let read = physical_read(node, &operands)?;
    let reads = operands
        .iter()
        .zip(&read.patterns)
        .map(|(value, pattern)| (value.node, IndexMap::Affine(pattern.clone())))
        .collect();
    let id = build_elementwise_dtype(program, dtype, body, reads);
    Ok(read.output(id))
}

/// `param` addressed against `shape`, the shape of the tensor it scales: a
/// one-element tensor as it is (it broadcasts), a rank-1 tensor along `axis` as a view with the other axes
/// virtual, and a `block_size` tensor repeated along `axis` by a gather.
fn align_param(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    shape: &[u64],
    param: &Value,
) -> Result<Value, LowerError> {
    let block = attr_int(node, "block_size").unwrap_or(0);
    if block == 0 && param.shape.iter().product::<u64>() == 1 {
        return Ok(param.clone());
    }
    let axis = normalized_axis(node, attr_int(node, "axis").unwrap_or(1), shape.len())?;
    let param = materialize_view(program, node, param)?;
    match u64::try_from(block) {
        Ok(0) => per_axis(node, shape, &param, axis),
        Ok(size) => blocked(program, node, shape, &param, (axis, size)),
        Err(_) => Err(reject(node, format!("block_size {block} is negative"))),
    }
}

fn per_axis(
    node: &NodeProto<'_>,
    shape: &[u64],
    param: &Value,
    axis: usize,
) -> Result<Value, LowerError> {
    if param.shape != [shape[axis]] {
        let reason = format!(
            "per-axis parameter of shape {:?} does not match axis {axis} of {shape:?}",
            param.shape
        );
        return Err(reject(node, reason));
    }
    let view = (0..shape.len())
        .map(|position| (position == axis).then_some(0))
        .collect();
    let mut widened = alloc::vec![1; shape.len()];
    widened[axis] = param.shape[0];
    Ok(Value {
        node: param.node,
        shape: widened,
        view: Some(view),
        flatten_source: None,
    })
}

fn blocked(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    shape: &[u64],
    param: &Value,
    (axis, size): (usize, u64),
) -> Result<Value, LowerError> {
    let mut expected = shape.to_vec();
    expected[axis] = shape[axis].div_ceil(size);
    if param.shape != expected {
        let reason = format!(
            "blocked parameter of shape {:?} is not {expected:?}: {shape:?} in blocks of {size} along axis {axis}",
            param.shape
        );
        return Err(reject(node, reason));
    }
    let indices = block_indices(program, node, param, (shape[axis], size))?;
    let covered = gather_covered(axis, param.shape.len(), &indices);
    let id = gather_op(program, node, param, &indices, (axis, &covered))?;
    Ok(gathered_value(id, param, &indices, (axis, &covered)))
}

/// `floor(position / size)` for each of `extent` positions, as gather indices:
/// the block each position of the scaled axis falls in. The positions are
/// counted in the parameter's own element type, so an extent that type cannot
/// count exactly is refused.
fn block_indices(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    param: &Value,
    (extent, size): (u64, u64),
) -> Result<Value, LowerError> {
    let dtype = dtype_or_error(program, param.node, node)?;
    let counted = exact_integer_limit(dtype).is_some_and(|limit| extent <= limit);
    let width = u32::try_from(extent).ok().filter(|_| counted);
    let Some(width) = width else {
        let reason = format!("{extent} positions are not exactly countable in {dtype:?}");
        return Err(reject(node, reason));
    };
    let positions = append(
        program,
        Op::Iota {
            dtype,
            extent: Extent::Static(width),
        },
    );
    let divisor = constant_scalar_of(program, dtype, size as ConstantLiteral);
    let rank_one = || IndexMap::Affine(identity_pattern(1));
    let operands = alloc::vec![
        (positions, rank_one()),
        (divisor, IndexMap::Affine(scalar_broadcast_pattern(1)))
    ];
    let quotient = build_elementwise_dtype(program, dtype, ScalarOp::Divide, operands);
    let operands = alloc::vec![(quotient, rank_one())];
    let floored = build_elementwise_dtype(program, dtype, ScalarOp::Floor, operands);
    Ok(plain_value(
        as_index(program, floored, 1),
        alloc::vec![extent],
    ))
}

/// The element type input `index` of `node` declares: a live graph input is
/// tagged with one float type whatever it carries, so the declared type is read
/// first, as `CastLike` reads its `like` input.
fn input_dtype(
    program: &[Op],
    values: &BTreeMap<String, Value>,
    fold: &FoldState,
    (node, index): (&NodeProto<'_>, usize),
) -> Result<DType, LowerError> {
    let name = optional_input(node, index)
        .ok_or_else(|| reject(node, format!("{} has no input {index}", node.op_type)))?;
    declared_dtype(program, values, fold, (node, name))
}

/// The type `DequantizeLinear` produces: `output_dtype` when set, else the
/// scale's own type; a dequantized value is real-valued, so an integer type is
/// refused.
fn dequantized_dtype(
    program: &[Op],
    values: &BTreeMap<String, Value>,
    fold: &FoldState,
    node: &NodeProto<'_>,
) -> Result<DType, LowerError> {
    let dtype = match attr_int(node, "output_dtype") {
        Some(id) => attribute_dtype(node, "output_dtype", id)?,
        None => input_dtype(program, values, fold, (node, 1))?,
    };
    if dtype.is_float() {
        return Ok(dtype);
    }
    Err(reject(
        node,
        format!("DequantizeLinear cannot produce the integer type {dtype:?}"),
    ))
}

/// `x` read in `dtype`, less the zero point (aligned to `x`) when there is one.
fn centered(
    program: &mut Vec<Op>,
    values: &BTreeMap<String, Value>,
    node: &NodeProto<'_>,
    (x, dtype): (&Value, DType),
) -> Result<Value, LowerError> {
    let wide = retag_value(program, node, (x, dtype))?;
    if optional_input(node, 2).is_none() {
        return Ok(wide);
    }
    let zero = lookup(values, node, 2)?;
    let zero = retag_value(program, node, (zero, dtype))?;
    let zero = align_param(program, node, &x.shape, &zero)?;
    pointwise_in(program, node, dtype, (ScalarOp::Subtract, &[&wide, &zero]))
}

/// `DequantizeLinear(x, x_scale, x_zero_point?; axis = 1, block_size = 0,
/// output_dtype?)`: `(x - zero_point) * scale`, per tensor, per axis or per
/// block, in the scale's type (or `output_dtype`).
pub(super) fn lower_dequantize(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let x = lookup(values, node, 0)?.clone();
    let scale = lookup(values, node, 1)?.clone();
    let dtype = dequantized_dtype(program, values, fold, node)?;
    let shifted = centered(program, values, node, (&x, dtype))?;
    let scale = align_param(program, node, &x.shape, &scale)?;
    let product = (ScalarOp::Multiply, &[&shifted, &scale][..]);
    let y = pointwise_in(program, node, dtype, product)?;
    bind_value(values, node, y);
    Ok(())
}

/// The type `QuantizeLinear` produces: `output_dtype` when set, else the zero
/// point's own type, else the type `QuantizeLinear` defaults to (unsigned 8-bit,
/// read from its wire id).
fn quantized_dtype(
    program: &[Op],
    values: &BTreeMap<String, Value>,
    fold: &FoldState,
    node: &NodeProto<'_>,
) -> Result<DType, LowerError> {
    if let Some(id) = attr_int(node, "output_dtype") {
        return attribute_dtype(node, "output_dtype", id);
    }
    if optional_input(node, 2).is_some() {
        return input_dtype(program, values, fold, (node, 2));
    }
    Ok(onnx_dtype_to_op_dtype(DataType::Uint8 as i32))
}

/// The integer range `target` stores, read from its layout, as exact words of
/// `compute`. A target that is not an integer layout (the 8-bit float outputs
/// follow `saturate`, PROXIMAONNX-152) and a range `compute` cannot hold
/// exactly are refused naming both.
fn integer_range(
    node: &NodeProto<'_>,
    target: DType,
    compute: DType,
) -> Result<(ConstantLiteral, ConstantLiteral), LowerError> {
    let Some(NumericFormat::Scalar(layout)) = target.format().filter(NumericFormat::is_integer)
    else {
        let name = target
            .numeric_format()
            .name()
            .unwrap_or("an unnamed format");
        let reason = format!(
            "QuantizeLinear to {name} has no integer range to clamp to; its overflow follows saturate (PROXIMAONNX-152)"
        );
        return Err(reject(node, reason));
    };
    let span = 1u64.checked_shl(u32::from(layout.mantissa_bits));
    let exact = exact_integer_limit(compute);
    let Some(span) = span.filter(|&span| exact.is_some_and(|limit| span <= limit)) else {
        let reason = format!("the range of {target:?} is not exact in {compute:?}");
        return Err(reject(node, reason));
    };
    let low = if layout.is_signed_integer() {
        -(span as ConstantLiteral)
    } else {
        0.0
    };
    Ok((low, (span - 1) as ConstantLiteral))
}

/// `value` held to `low..=high` in `dtype`: `Maximum` then `Minimum`.
fn clamped(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    dtype: DType,
    (value, (low, high)): (&Value, (ConstantLiteral, ConstantLiteral)),
) -> Result<Value, LowerError> {
    let bound = |program: &mut Vec<Op>, literal| {
        plain_value(constant_scalar_of(program, dtype, literal), Vec::new())
    };
    let floor = bound(program, low);
    let raised = pointwise_in(program, node, dtype, (ScalarOp::Maximum, &[value, &floor]))?;
    let ceiling = bound(program, high);
    pointwise_in(
        program,
        node,
        dtype,
        (ScalarOp::Minimum, &[&raised, &ceiling]),
    )
}

/// `x / scale`, rounded half to even and moved by the zero point when there is
/// one, in `x`'s own type.
fn scaled_and_rounded(
    program: &mut Vec<Op>,
    values: &BTreeMap<String, Value>,
    node: &NodeProto<'_>,
    (x, compute): (&Value, DType),
) -> Result<Value, LowerError> {
    let scale = align_param(program, node, &x.shape, lookup(values, node, 1)?)?;
    let quotient = pointwise_in(program, node, compute, (ScalarOp::Divide, &[x, &scale]))?;
    let rounded = pointwise_in(program, node, compute, (ScalarOp::RoundEven, &[&quotient]))?;
    if optional_input(node, 2).is_none() {
        return Ok(rounded);
    }
    let zero = retag_value(program, node, (lookup(values, node, 2)?, compute))?;
    let zero = align_param(program, node, &x.shape, &zero)?;
    pointwise_in(program, node, compute, (ScalarOp::Add, &[&rounded, &zero]))
}

/// `QuantizeLinear(x, y_scale, y_zero_point?; axis = 1, block_size = 0,
/// output_dtype?)` to an integer target: `Clip(RoundEven(x / scale) +
/// zero_point, low, high)`, then the integer retag `Cast` builds. `low` and
/// `high` are the target layout's own range.
pub(super) fn lower_quantize(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let x = lookup(values, node, 0)?.clone();
    let compute = input_dtype(program, values, fold, (node, 0))?;
    let target = quantized_dtype(program, values, fold, node)?;
    let range = integer_range(node, target, compute)?;
    let moved = scaled_and_rounded(program, values, node, (&x, compute))?;
    let held = clamped(program, node, compute, (&moved, range))?;
    let y = retag_value(program, node, (&held, target))?;
    bind_value(values, node, y);
    Ok(())
}
