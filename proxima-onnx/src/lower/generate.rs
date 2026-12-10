//! Scans and generators: `CumSum` and `ConstantOfShape`.
//!
//! `CumSum` is a scan lowered as one [`Op::Reduce`] with [`Keep::Scan`], the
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
    ScalarOp, append,
};

use super::extra::{constant_operand, normalized_axis, reject};
use super::{
    FoldState, LowerError, Value, attr_int, bind_output, build_elementwise, decode_numeric_tensor,
    dtype_or_error, find_attr, identity_pattern, lookup, onnx_dtype_to_op_dtype, pad_axis,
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

fn constant_of(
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
