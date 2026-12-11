//! `LayerNormalization`, `Gelu`, `Squeeze` and `Expand`: the four
//! standard-domain ops BERT-family exporters emit that the first 48
//! [`lower_node`](super) arms lack, plus the eight pointwise activations
//! `Abs`, `Celu`, `Elu`, `HardSigmoid`, `HardSwish`, `LeakyRelu`, `Mish` and
//! `Swish`, and `SwiGLU`, `Selu`, `Softplus`, `Softsign`, `ThresholdedRelu`,
//! `Shrink`, `PRelu` and `Clip`, and the reductions `ReduceL1`,
//! `ReduceL2`, `ReduceSumSquare`,
//! `ReduceLogSum`, `ReduceLogSumExp`, and the variadic `Sum` and `Mean`, and
//! `Hardmax`, and the pooling and normalization ops `GlobalAveragePool`,
//! `GlobalMaxPool`, `GlobalLpPool`, `LpPool`, `LRN`, `InstanceNormalization`,
//! `MeanVarianceNormalization`, `LpNormalization`, `GroupNormalization` and
//! `RMSNormalization`. Each is a
//! composition of the same closed vocabulary the parent module teaches -- `Elementwise`, `Reduce`,
//! `Constant` over [`ScalarOp`] bodies and [`IndexMap`] addressing -- so no
//! new `Op` form or `ScalarOp` is introduced (see [`crate`]'s scope note).
//!
//! The pattern each follows is one an existing arm already uses:
//! `LayerNormalization` is [`super::lower_softmax`]'s reduce-then-broadcast
//! with a mean in place of a max; `Gelu` is [`super::lower_sigmoid`]'s
//! chain of single-purpose elementwise steps; `Squeeze` is
//! [`super::lower_reshape`]'s layout change, materialized when a real axis
//! disappears; `Expand` is [`super::lower_binary`]'s numpy broadcast, pinned
//! to the target shape by a constant operand.

use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::f32::consts::{FRAC_1_SQRT_2, FRAC_2_SQRT_PI, TAU};

use proxima_numeric::DType;
use proxima_tensor::op::ConstantLiteral;
use proxima_tensor::{
    AxisIndex, Extent, IndexMap, IndexPattern, NodeId, Op, ReduceInit, ScalarOp, append, projection,
};

use super::{
    FoldState, LowerError, PhysicalRead, Value, attr_float, attr_int, attr_ints, attr_str,
    attribute_dtype, bind_output, broadcast_shapes, build_elementwise, build_pointwise,
    build_reduce, constant_scalar, declared_dtype, dtype_or_error, exact_integer_limit,
    folded_array, identity_pattern, lookup, lookup_materialized, materialize_view,
    onnx_dtype_to_op_dtype, operand_pattern, optional_input, pad_axis, physical_read, plain_value,
    plan_pool, reduce_windows, require_merged, resolve_constant_array, scalar_broadcast_pattern,
    single_term_axis, window_axis, window_materialize,
};
use crate::messages::NodeProto;

const GELU_CUBIC_COEFFICIENT: f32 = 0.044_715;
const SQRT_TWO_OVER_PI: f32 = FRAC_2_SQRT_PI * FRAC_1_SQRT_2;
const DEFAULT_EPSILON: f32 = 1e-5;

pub(super) fn reject(node: &NodeProto<'_>, reason: String) -> LowerError {
    LowerError::UnsupportedShape {
        name: node.name.to_string(),
        op_type: node.op_type.to_string(),
        reason,
    }
}

pub(super) fn bind_value(
    values: &mut alloc::collections::BTreeMap<String, Value>,
    node: &NodeProto<'_>,
    value: Value,
) {
    if let Some(output_name) = node.output.first() {
        values.insert((*output_name).to_string(), value);
    }
}

pub(super) fn pointwise(
    program: &mut Vec<Op>,
    body: ScalarOp,
    source: NodeId,
    rank: usize,
) -> NodeId {
    pointwise_over(program, body, source, &identity_pattern(rank))
}

fn pointwise_over(
    program: &mut Vec<Op>,
    body: ScalarOp,
    source: NodeId,
    pattern: &IndexPattern,
) -> NodeId {
    let operands = alloc::vec![(source, IndexMap::Affine(pattern.clone()))];
    build_elementwise(program, body, operands)
}

pub(super) fn pointwise_pair(
    program: &mut Vec<Op>,
    body: ScalarOp,
    lhs: NodeId,
    rhs: NodeId,
    rank: usize,
) -> NodeId {
    let operands = alloc::vec![
        (lhs, IndexMap::Affine(identity_pattern(rank))),
        (rhs, IndexMap::Affine(identity_pattern(rank))),
    ];
    build_elementwise(program, body, operands)
}

pub(super) fn pointwise_constant(
    program: &mut Vec<Op>,
    body: ScalarOp,
    source: NodeId,
    constant: f32,
    rank: usize,
) -> NodeId {
    pointwise_constant_over(program, body, source, constant, &identity_pattern(rank))
}

fn pointwise_constant_over(
    program: &mut Vec<Op>,
    body: ScalarOp,
    source: NodeId,
    constant: ConstantLiteral,
    pattern: &IndexPattern,
) -> NodeId {
    let constant_id = constant_scalar(program, constant);
    let scalar = scalar_broadcast_pattern(pattern.iter_rank as usize);
    let operands = alloc::vec![
        (source, IndexMap::Affine(pattern.clone())),
        (constant_id, IndexMap::Affine(scalar)),
    ];
    build_elementwise(program, body, operands)
}

pub(super) fn normalized_axis(
    node: &NodeProto<'_>,
    axis: i64,
    rank: usize,
) -> Result<usize, LowerError> {
    let resolved = if axis < 0 { axis + rank as i64 } else { axis };
    usize::try_from(resolved)
        .ok()
        .filter(|&candidate| candidate < rank)
        .ok_or_else(|| {
            reject(
                node,
                alloc::format!("axis {axis} is out of range for rank {rank}"),
            )
        })
}

fn kept_projection(rank: usize, axis: usize) -> IndexPattern {
    let kept: Vec<u16> = (0..axis as u16).collect();
    projection(rank as u16, &kept)
}

fn mean_over_tail(program: &mut Vec<Op>, source: NodeId, shape: &[u64], axis: usize) -> NodeId {
    let rank = shape.len();
    let sum = build_reduce(
        program,
        ScalarOp::Add,
        ReduceInit::Zero,
        source,
        identity_pattern(rank),
        kept_projection(rank, axis),
        None,
    );
    let count: u64 = shape[axis..].iter().product();
    pointwise_constant(program, ScalarOp::Multiply, sum, 1.0 / count as f32, axis)
}

fn read_with_statistic(
    program: &mut Vec<Op>,
    body: ScalarOp,
    wide: NodeId,
    statistic: NodeId,
    shape: &[u64],
    axis: usize,
) -> NodeId {
    let rank = shape.len();
    let operands = alloc::vec![
        (wide, IndexMap::Affine(identity_pattern(rank))),
        (statistic, IndexMap::Affine(kept_projection(rank, axis))),
    ];
    build_elementwise(program, body, operands)
}

fn tail_variance(program: &mut Vec<Op>, centered: NodeId, shape: &[u64], axis: usize) -> NodeId {
    let squared = pointwise_pair(program, ScalarOp::Multiply, centered, centered, shape.len());
    mean_over_tail(program, squared, shape, axis)
}

struct Standardized {
    normalized: NodeId,
    mean: NodeId,
    deviation: NodeId,
}

fn standardize(
    program: &mut Vec<Op>,
    source: NodeId,
    shape: &[u64],
    axis: usize,
    epsilon: f32,
) -> Standardized {
    let mean = mean_over_tail(program, source, shape, axis);
    let centered = read_with_statistic(program, ScalarOp::Subtract, source, mean, shape, axis);
    let variance = tail_variance(program, centered, shape, axis);
    let stabilized = pointwise_constant(program, ScalarOp::Add, variance, epsilon, axis);
    let deviation = pointwise(program, ScalarOp::SquareRoot, stabilized, axis);
    let normalized =
        read_with_statistic(program, ScalarOp::Divide, centered, deviation, shape, axis);
    Standardized {
        normalized,
        mean,
        deviation,
    }
}

fn bind_statistic(
    values: &mut alloc::collections::BTreeMap<String, Value>,
    node: &NodeProto<'_>,
    index: usize,
    statistic: NodeId,
    shape: &[u64],
    axis: usize,
) {
    let reduced: Vec<usize> = (axis..shape.len()).collect();
    let value = keepdims_value(statistic, shape, &reduced);
    values.insert(node.output[index].to_string(), value);
}

fn bind_statistics(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    node: &NodeProto<'_>,
    standardized: &Standardized,
    shape: &[u64],
    axis: usize,
) {
    let declared = |index: usize| node.output.get(index).is_some_and(|name| !name.is_empty());
    if declared(1) {
        bind_statistic(values, node, 1, standardized.mean, shape, axis);
    }
    if declared(2) {
        let inverse = pointwise(program, ScalarOp::Reciprocal, standardized.deviation, axis);
        bind_statistic(values, node, 2, inverse, shape, axis);
    }
}

fn apply_parameter(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    body: ScalarOp,
    normalized: NodeId,
    parameter: &Value,
    shape: &[u64],
) -> Result<NodeId, LowerError> {
    require_unidirectional(node, shape, &parameter.shape)?;
    let operands = alloc::vec![
        (normalized, IndexMap::Affine(identity_pattern(shape.len()))),
        (
            parameter.node,
            IndexMap::Affine(operand_pattern(parameter, shape))
        ),
    ];
    Ok(build_elementwise(program, body, operands))
}

/// `LayerNormalization(X, Scale, B?; axis, epsilon)`: `(x - mean) /
/// sqrt(variance + epsilon) * scale + bias`, with mean and variance taken
/// over axes `[axis, rank)`. Two `Reduce(+)` steps and eight elementwise
/// steps over bodies the algebra already has; the statistics are read back
/// at full rank through [`kept_projection`], exactly how
/// [`super::lower_softmax`] reads its row maximum. The optional `Mean` and
/// `InvStdDev` outputs bind to the mean and `1 / sqrt(variance + epsilon)`
/// nodes `Y` already reads, as keepdims values (axes `[axis, rank)` of size 1,
/// viewed onto the pruned node through [`keepdims_value`]). Statistics are
/// computed in the input's own format. `stash_type` (default 1) is mapped
/// through [`super::attribute_dtype`]: an id that names no element type refuses
/// naming the id, a stash format that differs from the input's refuses
/// naming PROXIMAONNX-98 (wider statistics are not lowered), and an equal
/// one lowers.
pub(super) fn lower_layer_normalization(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let input = lookup(values, node, 0)?.clone();
    let input = super::materialize_view(program, node, &input)?;
    require_stash_matches(program, node, input.node)?;
    let requested = attr_int(node, "axis").unwrap_or(-1);
    let axis = normalized_axis(node, requested, input.shape.len())?;
    let epsilon = attr_float(node, "epsilon").unwrap_or(DEFAULT_EPSILON);
    let standardized = standardize(program, input.node, &input.shape, axis, epsilon);
    let result = scale_then_shift(program, values, node, standardized.normalized, &input.shape)?;
    bind_output(values, node, 0, result, input.shape.clone());
    bind_statistics(program, values, node, &standardized, &input.shape, axis);
    Ok(())
}

fn require_stash_matches(
    program: &[Op],
    node: &NodeProto<'_>,
    input: NodeId,
) -> Result<(), LowerError> {
    let stash = attribute_dtype(
        node,
        "stash_type",
        attr_int(node, "stash_type").unwrap_or(1),
    )?;
    if stash == super::dtype_or_error(program, input, node)? {
        return Ok(());
    }
    Err(reject(
        node,
        "stash_type differs from the input's element type; statistics in another format are PROXIMAONNX-98"
            .to_string(),
    ))
}

fn scale_then_shift(
    program: &mut Vec<Op>,
    values: &alloc::collections::BTreeMap<String, Value>,
    node: &NodeProto<'_>,
    normalized: NodeId,
    shape: &[u64],
) -> Result<NodeId, LowerError> {
    let scale = lookup(values, node, 1)?.clone();
    let scaled = apply_parameter(program, node, ScalarOp::Multiply, normalized, &scale, shape)?;
    if optional_input(node, 2).is_none() {
        return Ok(scaled);
    }
    let bias = lookup(values, node, 2)?.clone();
    apply_parameter(program, node, ScalarOp::Add, scaled, &bias, shape)
}

fn erf_gate(program: &mut Vec<Op>, source: NodeId, rank: usize) -> NodeId {
    let scaled = pointwise_constant(program, ScalarOp::Multiply, source, FRAC_1_SQRT_2, rank);
    let erf = pointwise(program, ScalarOp::Erf, scaled, rank);
    pointwise_constant(program, ScalarOp::Add, erf, 1.0, rank)
}

fn tanh_gate(program: &mut Vec<Op>, source: NodeId, rank: usize) -> NodeId {
    let squared = pointwise_pair(program, ScalarOp::Multiply, source, source, rank);
    let cubed = pointwise_pair(program, ScalarOp::Multiply, squared, source, rank);
    let cubic = pointwise_constant(
        program,
        ScalarOp::Multiply,
        cubed,
        GELU_CUBIC_COEFFICIENT,
        rank,
    );
    let inner = pointwise_pair(program, ScalarOp::Add, source, cubic, rank);
    let scaled = pointwise_constant(program, ScalarOp::Multiply, inner, SQRT_TWO_OVER_PI, rank);
    let tanh = pointwise(program, ScalarOp::Tanh, scaled, rank);
    pointwise_constant(program, ScalarOp::Add, tanh, 1.0, rank)
}

/// `Gelu(X; approximate)`: `0.5 * x * (1 + erf(x / sqrt(2)))` for
/// `approximate = "none"` (the default), `0.5 * x * (1 + tanh(sqrt(2 / pi) *
/// (x + 0.044715 * x^3)))` for `"tanh"`. Single-operand steps read the input
/// at its real rank and pass `shape` and `view` through, the way
/// [`super::lower_unary`] does.
pub(super) fn lower_gelu(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let input = lookup(values, node, 0)?.clone();
    let read = physical_read(node, &[&input])?;
    let rank = read.extents.len();
    let gate = gelu_gate(program, node, input.node, rank)?;
    let half_input = pointwise_constant(program, ScalarOp::Multiply, input.node, 0.5, rank);
    let result = pointwise_pair(program, ScalarOp::Multiply, half_input, gate, rank);
    bind_value(values, node, read.output(result));
    Ok(())
}

fn gelu_gate(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    source: NodeId,
    rank: usize,
) -> Result<NodeId, LowerError> {
    match attr_str(node, "approximate").unwrap_or(b"none") {
        b"none" | b"" => Ok(erf_gate(program, source, rank)),
        b"tanh" => Ok(tanh_gate(program, source, rank)),
        other => Err(reject(
            node,
            alloc::format!(
                "Gelu approximate {:?} is neither \"none\" nor \"tanh\"",
                String::from_utf8_lossy(other)
            ),
        )),
    }
}

/// The lower-time elements of input `index` as folded literals;
/// [`constant_operand`] is the integer view of the same read (axes, shapes,
/// bounds).
pub(super) fn constant_literals(
    node: &NodeProto<'_>,
    fold: &FoldState,
    index: usize,
) -> Result<Vec<ConstantLiteral>, LowerError> {
    let name = node
        .input
        .get(index)
        .copied()
        .ok_or_else(|| LowerError::MissingInput {
            name: node.name.to_string(),
            op_type: node.op_type.to_string(),
            index,
        })?;
    resolve_constant_array(
        name,
        &fold.initializer_data,
        &fold.constant_values,
        &fold.constant_arrays,
    )
    .ok_or_else(|| {
        reject(
            node,
            alloc::format!(
                "{} input {index} must be a lower-time constant",
                node.op_type
            ),
        )
    })
}

pub(super) fn constant_operand(
    node: &NodeProto<'_>,
    fold: &FoldState,
    index: usize,
) -> Result<Vec<i64>, LowerError> {
    Ok(constant_literals(node, fold, index)?
        .iter()
        .map(|&element| element as i64)
        .collect())
}

fn squeezed_axes(
    node: &NodeProto<'_>,
    fold: &FoldState,
    shape: &[u64],
) -> Result<Vec<usize>, LowerError> {
    let declared = match (optional_input(node, 1), attr_ints(node, "axes")) {
        (Some(_), _) => Some(constant_operand(node, fold, 1)?),
        (None, Some(axes)) => Some(axes.to_vec()),
        (None, None) => None,
    };
    let mut axes: Vec<usize> = match declared {
        Some(declared) => declared
            .iter()
            .map(|&axis| normalized_axis(node, axis, shape.len()))
            .collect::<Result<_, _>>()?,
        None => (0..shape.len()).filter(|&axis| shape[axis] == 1).collect(),
    };
    axes.sort_unstable();
    axes.dedup();
    match axes.iter().find(|&&axis| shape[axis] != 1) {
        Some(&axis) => Err(reject(
            node,
            alloc::format!("Squeeze axis {axis} has extent {}, not 1", shape[axis]),
        )),
        None => Ok(axes),
    }
}

fn drop_virtual_axes(
    input: &Value,
    view: &[Option<u16>],
    kept: &[usize],
    out_shape: Vec<u64>,
) -> Value {
    let kept_view: Vec<Option<u16>> = kept.iter().map(|&axis| view[axis]).collect();
    let still_virtual = kept_view.iter().any(Option::is_none);
    Value {
        node: input.node,
        shape: out_shape,
        view: still_virtual.then_some(kept_view),
        flatten_source: None,
    }
}

pub(super) fn materialize_squeeze(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    input: &Value,
    kept: &[usize],
    out_shape: Vec<u64>,
) -> Result<Value, LowerError> {
    let real_of = |axis: usize| {
        input
            .view
            .as_ref()
            .map_or(Some(axis as u16), |view| view[axis])
    };
    if kept.iter().any(|&axis| real_of(axis).is_none()) {
        return Err(reject(node, "Squeeze of a real axis beside a remaining virtual (Unsqueeze-inserted) axis is not lowered".to_string()));
    }
    let axes: Vec<AxisIndex> = (0..input.shape.len())
        .filter(|&axis| real_of(axis).is_some())
        .map(|axis| {
            kept.iter()
                .position(|&candidate| candidate == axis)
                .map_or_else(AxisIndex::default, |position| {
                    single_term_axis(position as u16)
                })
        })
        .collect();
    let pattern = IndexPattern {
        iter_rank: kept.len() as u16,
        axes,
    };
    let operands = alloc::vec![(input.node, IndexMap::Affine(pattern))];
    let id = build_elementwise(program, ScalarOp::Identity, operands);
    Ok(Value {
        node: id,
        shape: out_shape,
        view: None,
        flatten_source: None,
    })
}

/// `Squeeze` of a merged value: dropping axes that hold no real axis (0 runs)
/// only edits the runs and copies nothing; any other squeezed axis needs the
/// merged value copied to its logical shape first.
fn squeeze_merged(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    input: &Value,
    squeezed: &[usize],
    kept: &[usize],
    out_shape: Vec<u64>,
) -> Result<Value, LowerError> {
    let (real_shape, groups) = require_merged(node, input, "squeeze")?;
    if squeezed.iter().any(|&axis| groups[axis] != 0) {
        let plain = materialize_view(program, node, input)?;
        return materialize_squeeze(program, node, &plain, kept, out_shape);
    }
    let kept_runs = kept.iter().map(|&axis| groups[axis]).collect();
    Ok(Value {
        node: input.node,
        shape: out_shape,
        view: None,
        flatten_source: Some((real_shape.to_vec(), kept_runs)),
    })
}

/// `Squeeze` over an input the fold state holds (a `Constant` scalar index, a
/// `Shape` output, a pinned input): the flat array is unchanged, only the
/// declared dims drop the squeezed axes. The result stays a lower-time
/// constant for `Range`, `Gather` and the other constant readers. Returns
/// whether it folded; a live initializer weight is left to [`lower_squeeze`].
pub(super) fn fold_squeeze(
    values: &alloc::collections::BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<bool, LowerError> {
    let (Some(&name), Some(&output)) = (node.input.first(), node.output.first()) else {
        return Ok(false);
    };
    let weight = values.contains_key(name) && fold.initializer_data.contains_key(name);
    let Some(array) = folded_array(fold, name).filter(|_| !weight) else {
        return Ok(false);
    };
    let declared = fold.constant_tensor_shapes.get(name).cloned();
    let dims = declared.unwrap_or_else(|| alloc::vec![array.len() as u64]);
    if dims.iter().product::<u64>() != array.len() as u64 {
        return Ok(false);
    }
    let squeezed = squeezed_axes(node, fold, &dims)?;
    let kept: Vec<u64> = (0..dims.len())
        .filter(|axis| !squeezed.contains(axis))
        .map(|axis| dims[axis])
        .collect();
    if let Some(dtype) = fold.constant_dtypes.get(name).copied() {
        fold.constant_dtypes.insert(output.to_string(), dtype);
    }
    fold.constant_arrays.insert(output.to_string(), array);
    fold.constant_tensor_shapes.insert(output.to_string(), kept);
    Ok(true)
}

/// `Squeeze(data, axes?)`: removes size-1 axes, `axes` read from the second
/// input (opset 13) or the attribute (earlier), every unit axis when absent.
/// Dropping only virtual axes edits [`Value::view`] and emits no `Op`; once
/// a real axis disappears the view cannot name it, so the result is one
/// `Identity` elementwise whose operand pattern reads the dropped axis at
/// index zero -- the degenerate-axis spelling [`super::broadcast_pattern`]
/// uses for a broadcast unit dimension.
pub(super) fn lower_squeeze(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    fold: &FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let input = lookup(values, node, 0)?.clone();
    let squeezed = squeezed_axes(node, fold, &input.shape)?;
    let kept: Vec<usize> = (0..input.shape.len())
        .filter(|axis| !squeezed.contains(axis))
        .collect();
    let out_shape: Vec<u64> = kept.iter().map(|&axis| input.shape[axis]).collect();
    let value = match &input.view {
        _ if squeezed.is_empty() => input.clone(),
        _ if input.flatten_source.is_some() => {
            squeeze_merged(program, node, &input, &squeezed, &kept, out_shape)?
        }
        Some(view) if squeezed.iter().all(|&axis| view[axis].is_none()) => {
            drop_virtual_axes(&input, view, &kept, out_shape)
        }
        _ => materialize_squeeze(program, node, &input, &kept, out_shape)?,
    };
    bind_value(values, node, value);
    Ok(())
}

fn target_extents(node: &NodeProto<'_>, fold: &FoldState) -> Result<Vec<u64>, LowerError> {
    constant_operand(node, fold, 1)?
        .iter()
        .map(|&extent| u64::try_from(extent).ok().filter(|&positive| positive > 0))
        .collect::<Option<_>>()
        .ok_or_else(|| reject(node, "Expand shape entries must be positive".to_string()))
}

/// `Expand(input, shape)`: numpy bidirectional broadcast of `input` to
/// `shape`, `shape` a lower-time constant. The broadcast read is
/// [`operand_pattern`] -- the one [`super::lower_binary`] builds -- but a
/// lone broadcast operand leaves the widened axes with nothing pinning their
/// extent (`shape::infer` rejects it), so the read is multiplied by an
/// all-ones [`Op::Constant`] of the target shape. `x * 1.0` is bit-exact for
/// every finite `x` and for infinities, and the constant supplies the
/// extents.
pub(super) fn lower_expand(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    fold: &FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let input = lookup(values, node, 0)?.clone();
    let out_shape = broadcast_shapes(node, &input.shape, &target_extents(node, fold)?)?;
    if out_shape == input.shape {
        bind_value(values, node, input);
        return Ok(());
    }
    let id = super::broadcast_materialize(program, node, &input, &out_shape)?;
    bind_output(values, node, 0, id, out_shape);
    Ok(())
}

/// An activation's float attribute that becomes an `Op::Constant` literal: its spec default
/// when absent, an error naming it when not finite.
fn finite_alpha(
    node: &NodeProto<'_>,
    name: &str,
    default: ConstantLiteral,
) -> Result<ConstantLiteral, LowerError> {
    let value = attr_float(node, name).unwrap_or(default);
    if value.is_finite() {
        return Ok(value);
    }
    Err(reject(
        node,
        alloc::format!("{} attribute {name} = {value} is not finite", node.op_type),
    ))
}

fn pointwise_select(
    program: &mut Vec<Op>,
    condition: NodeId,
    if_true: NodeId,
    if_false: NodeId,
    rank: usize,
) -> NodeId {
    let operands = [condition, if_true, if_false]
        .into_iter()
        .map(|source| (source, IndexMap::Affine(identity_pattern(rank))))
        .collect();
    build_elementwise(program, ScalarOp::Select, operands)
}

pub(super) fn positive_gate(program: &mut Vec<Op>, source: NodeId, rank: usize) -> NodeId {
    pointwise_constant(program, ScalarOp::Greater, source, 0.0, rank)
}

fn exponential_minus_one(program: &mut Vec<Op>, source: NodeId, rank: usize) -> NodeId {
    let exponentiated = pointwise(program, ScalarOp::Exponential, source, rank);
    pointwise_constant(program, ScalarOp::Add, exponentiated, -1.0, rank)
}

fn hard_sigmoid_of(
    program: &mut Vec<Op>,
    source: NodeId,
    alpha: ConstantLiteral,
    beta: ConstantLiteral,
    rank: usize,
) -> NodeId {
    let scaled = pointwise_constant(program, ScalarOp::Multiply, source, alpha, rank);
    let shifted = pointwise_constant(program, ScalarOp::Add, scaled, beta, rank);
    let capped = pointwise_constant(program, ScalarOp::Minimum, shifted, 1.0, rank);
    pointwise_constant(program, ScalarOp::Maximum, capped, 0.0, rank)
}

pub(super) fn sigmoid_of(program: &mut Vec<Op>, source: NodeId, pattern: &IndexPattern) -> NodeId {
    let negated = pointwise_over(program, ScalarOp::Negate, source, pattern);
    let exponentiated = pointwise_over(program, ScalarOp::Exponential, negated, pattern);
    let denominator = pointwise_constant_over(program, ScalarOp::Add, exponentiated, 1.0, pattern);
    pointwise_over(program, ScalarOp::Reciprocal, denominator, pattern)
}

pub(super) fn absolute_of(program: &mut Vec<Op>, source: NodeId, rank: usize) -> NodeId {
    let negated = pointwise(program, ScalarOp::Negate, source, rank);
    pointwise_pair(program, ScalarOp::Maximum, source, negated, rank)
}

/// `Abs(x) = max(x, -x)`: [`ScalarOp::Negate`] then [`ScalarOp::Maximum`],
/// the same clamp shape [`super::lower_relu`] uses.
pub(super) fn lower_abs(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let input = lookup(values, node, 0)?.clone();
    let read = physical_read(node, &[&input])?;
    let rank = read.extents.len();
    let result = absolute_of(program, input.node, rank);
    bind_value(values, node, read.output(result));
    Ok(())
}

/// `Celu(x; alpha = 1) = max(0, x) + min(0, alpha * (exp(x / alpha) - 1))`.
/// `alpha = 0` divides by zero and is rejected.
pub(super) fn lower_celu(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let alpha = nonzero_alpha(node)?;
    let input = lookup(values, node, 0)?.clone();
    let read = physical_read(node, &[&input])?;
    let rank = read.extents.len();
    let positive = pointwise_constant(program, ScalarOp::Maximum, input.node, 0.0, rank);
    let divided = pointwise_constant(program, ScalarOp::Divide, input.node, alpha, rank);
    let shifted = exponential_minus_one(program, divided, rank);
    let scaled = pointwise_constant(program, ScalarOp::Multiply, shifted, alpha, rank);
    let negative = pointwise_constant(program, ScalarOp::Minimum, scaled, 0.0, rank);
    let result = pointwise_pair(program, ScalarOp::Add, positive, negative, rank);
    bind_value(values, node, read.output(result));
    Ok(())
}

fn nonzero_alpha(node: &NodeProto<'_>) -> Result<ConstantLiteral, LowerError> {
    let alpha = finite_alpha(node, "alpha", 1.0)?;
    if alpha == 0.0 {
        return Err(reject(
            node,
            "Celu attribute alpha must be nonzero".to_string(),
        ));
    }
    Ok(alpha)
}

/// `Elu(x; alpha = 1) = x` for `x > 0`, `alpha * (exp(x) - 1)` otherwise.
pub(super) fn lower_elu(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let alpha = finite_alpha(node, "alpha", 1.0)?;
    let input = lookup(values, node, 0)?.clone();
    let read = physical_read(node, &[&input])?;
    let rank = read.extents.len();
    let gate = positive_gate(program, input.node, rank);
    let shifted = exponential_minus_one(program, input.node, rank);
    let negative = pointwise_constant(program, ScalarOp::Multiply, shifted, alpha, rank);
    let result = pointwise_select(program, gate, input.node, negative, rank);
    bind_value(values, node, read.output(result));
    Ok(())
}

/// `HardSigmoid(x; alpha = 0.2, beta = 0.5) = max(0, min(1, alpha * x + beta))`.
pub(super) fn lower_hard_sigmoid(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let alpha = finite_alpha(node, "alpha", 0.2)?;
    let beta = finite_alpha(node, "beta", 0.5)?;
    let input = lookup(values, node, 0)?.clone();
    let read = physical_read(node, &[&input])?;
    let rank = read.extents.len();
    let result = hard_sigmoid_of(program, input.node, alpha, beta, rank);
    bind_value(values, node, read.output(result));
    Ok(())
}

/// `HardSwish(x) = x * HardSigmoid<alpha = 1/6, beta = 0.5>(x)`.
pub(super) fn lower_hard_swish(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let input = lookup(values, node, 0)?.clone();
    let read = physical_read(node, &[&input])?;
    let rank = read.extents.len();
    let gate = hard_sigmoid_of(program, input.node, 1.0 / 6.0, 0.5, rank);
    let result = pointwise_pair(program, ScalarOp::Multiply, input.node, gate, rank);
    bind_value(values, node, read.output(result));
    Ok(())
}

/// `LeakyRelu(x; alpha = 0.01) = x` for `x > 0`, `alpha * x` otherwise.
pub(super) fn lower_leaky_relu(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let alpha = finite_alpha(node, "alpha", 0.01)?;
    let input = lookup(values, node, 0)?.clone();
    let read = physical_read(node, &[&input])?;
    let rank = read.extents.len();
    let gate = positive_gate(program, input.node, rank);
    let negative = pointwise_constant(program, ScalarOp::Multiply, input.node, alpha, rank);
    let result = pointwise_select(program, gate, input.node, negative, rank);
    bind_value(values, node, read.output(result));
    Ok(())
}

/// `Mish(x) = x * tanh(ln(1 + exp(x)))`.
pub(super) fn lower_mish(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let input = lookup(values, node, 0)?.clone();
    let read = physical_read(node, &[&input])?;
    let rank = read.extents.len();
    let softplus = softplus_of(program, input.node, rank);
    let gate = pointwise(program, ScalarOp::Tanh, softplus, rank);
    let result = pointwise_pair(program, ScalarOp::Multiply, input.node, gate, rank);
    bind_value(values, node, read.output(result));
    Ok(())
}

/// `Swish(x; alpha = 1) = x * sigmoid(alpha * x)`.
pub(super) fn lower_swish(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let alpha = finite_alpha(node, "alpha", 1.0)?;
    let input = lookup(values, node, 0)?.clone();
    let read = physical_read(node, &[&input])?;
    let rank = read.extents.len();
    let scaled = pointwise_constant(program, ScalarOp::Multiply, input.node, alpha, rank);
    let gate = sigmoid_of(program, scaled, &identity_pattern(rank));
    let result = pointwise_pair(program, ScalarOp::Multiply, input.node, gate, rank);
    bind_value(values, node, read.output(result));
    Ok(())
}

fn require_same_shape(
    node: &NodeProto<'_>,
    gate: &Value,
    linear: &Value,
) -> Result<(), LowerError> {
    if gate.shape == linear.shape {
        return Ok(());
    }
    Err(reject(
        node,
        alloc::format!(
            "SwiGLU inputs must have identical shapes, got {:?} and {:?}",
            gate.shape,
            linear.shape
        ),
    ))
}

/// `SwiGLU(A, B; alpha = 1) = Swish_alpha(A) * B = A * sigmoid(alpha * A) * B`
/// (Operators.md, opset 28): `A` is the gate, `B` the linear value, both of
/// one shape with no broadcasting. The gate is [`lower_swish`]'s body.
pub(super) fn lower_swiglu(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let alpha = finite_alpha(node, "alpha", 1.0)?;
    let gate = lookup(values, node, 0)?.clone();
    let linear = lookup(values, node, 1)?.clone();
    require_same_shape(node, &gate, &linear)?;
    let read = physical_read(node, &[&gate, &linear])?;
    let rank = read.extents.len();
    require_identity_reads(node, &read)?;
    let scaled = pointwise_constant(program, ScalarOp::Multiply, gate.node, alpha, rank);
    let sigmoid = sigmoid_of(program, scaled, &identity_pattern(rank));
    let swish = pointwise_pair(program, ScalarOp::Multiply, gate.node, sigmoid, rank);
    let result = pointwise_pair(program, ScalarOp::Multiply, swish, linear.node, rank);
    bind_value(values, node, read.output(result));
    Ok(())
}

/// `Selu(x; alpha = 1.67326, gamma = 1.0507) = gamma * x` for `x > 0`,
/// `gamma * alpha * (exp(x) - 1)` otherwise: [`lower_elu`]'s select scaled by
/// `gamma`.
pub(super) fn lower_selu(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    // these literals round to the spec constants 1.67326319217681884765625 and 1.05070102214813232421875
    let alpha = finite_alpha(node, "alpha", 1.673_263_2)?;
    let gamma = finite_alpha(node, "gamma", 1.050_701)?;
    let input = lookup(values, node, 0)?.clone();
    let read = physical_read(node, &[&input])?;
    let rank = read.extents.len();
    let gate = positive_gate(program, input.node, rank);
    let shifted = exponential_minus_one(program, input.node, rank);
    let negative = pointwise_constant(program, ScalarOp::Multiply, shifted, alpha, rank);
    let selected = pointwise_select(program, gate, input.node, negative, rank);
    let result = pointwise_constant(program, ScalarOp::Multiply, selected, gamma, rank);
    bind_value(values, node, read.output(result));
    Ok(())
}

fn softplus_of(program: &mut Vec<Op>, source: NodeId, rank: usize) -> NodeId {
    let exponentiated = pointwise(program, ScalarOp::Exponential, source, rank);
    let shifted = pointwise_constant(program, ScalarOp::Add, exponentiated, 1.0, rank);
    pointwise(program, ScalarOp::Logarithm, shifted, rank)
}

/// `Softplus(x) = ln(exp(x) + 1)`.
pub(super) fn lower_softplus(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let input = lookup(values, node, 0)?.clone();
    let read = physical_read(node, &[&input])?;
    let rank = read.extents.len();
    let result = softplus_of(program, input.node, rank);
    bind_value(values, node, read.output(result));
    Ok(())
}

/// `Softsign(x) = x / (1 + |x|)`; `|x|` is [`lower_abs`]'s `max(x, -x)`.
pub(super) fn lower_softsign(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let input = lookup(values, node, 0)?.clone();
    let read = physical_read(node, &[&input])?;
    let rank = read.extents.len();
    let magnitude = absolute_of(program, input.node, rank);
    let denominator = pointwise_constant(program, ScalarOp::Add, magnitude, 1.0, rank);
    let result = pointwise_pair(program, ScalarOp::Divide, input.node, denominator, rank);
    bind_value(values, node, read.output(result));
    Ok(())
}

fn pointwise_select_or_zero(
    program: &mut Vec<Op>,
    condition: NodeId,
    if_true: NodeId,
    rank: usize,
) -> NodeId {
    let zero = constant_scalar(program, 0.0);
    let operands = alloc::vec![
        (condition, IndexMap::Affine(identity_pattern(rank))),
        (if_true, IndexMap::Affine(identity_pattern(rank))),
        (zero, IndexMap::Affine(scalar_broadcast_pattern(rank))),
    ];
    build_elementwise(program, ScalarOp::Select, operands)
}

/// `ThresholdedRelu(x; alpha = 1) = x` for `x > alpha`, `0` otherwise (a value
/// equal to `alpha` maps to `0`).
pub(super) fn lower_thresholded_relu(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let alpha = finite_alpha(node, "alpha", 1.0)?;
    let input = lookup(values, node, 0)?.clone();
    let read = physical_read(node, &[&input])?;
    let rank = read.extents.len();
    let gate = pointwise_constant(program, ScalarOp::Greater, input.node, alpha, rank);
    let result = pointwise_select_or_zero(program, gate, input.node, rank);
    bind_value(values, node, read.output(result));
    Ok(())
}

/// `Shrink(x; lambd = 0.5, bias = 0)`: `x + bias` for `x < -lambd`, `x - bias`
/// for `x > lambd`, `0` between. `x < -lambd` is read as `-x > lambd` so both
/// gates are [`ScalarOp::Greater`] against a constant.
pub(super) fn lower_shrink(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let lambd = finite_alpha(node, "lambd", 0.5)?;
    let bias = finite_alpha(node, "bias", 0.0)?;
    let input = lookup(values, node, 0)?.clone();
    let read = physical_read(node, &[&input])?;
    let rank = read.extents.len();
    let above = pointwise_constant(program, ScalarOp::Greater, input.node, lambd, rank);
    let lowered = pointwise_constant(program, ScalarOp::Add, input.node, -bias, rank);
    let upper = pointwise_select_or_zero(program, above, lowered, rank);
    let negated = pointwise(program, ScalarOp::Negate, input.node, rank);
    let below = pointwise_constant(program, ScalarOp::Greater, negated, lambd, rank);
    let raised = pointwise_constant(program, ScalarOp::Add, input.node, bias, rank);
    let result = pointwise_select(program, below, raised, upper, rank);
    bind_value(values, node, read.output(result));
    Ok(())
}

/// `PRelu(x, slope) = x` for `x > 0`, `slope * x` otherwise. `slope` must
/// broadcast unidirectionally to `x`; both are read through [`physical_read`].
pub(super) fn lower_prelu(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let input = lookup(values, node, 0)?.clone();
    let slope = lookup(values, node, 1)?.clone();
    require_unidirectional(node, &input.shape, &slope.shape)?;
    let read = physical_read(node, &[&input, &slope])?;
    let result = prelu_select(program, &read, input.node, slope.node);
    bind_value(values, node, read.output(result));
    Ok(())
}

fn prelu_select(
    program: &mut Vec<Op>,
    read: &PhysicalRead,
    input: NodeId,
    slope: NodeId,
) -> NodeId {
    let source = &read.patterns[0];
    let gate = pointwise_constant_over(program, ScalarOp::Greater, input, 0.0, source);
    let negative = prelu_negative(program, read, input, slope);
    let identity = identity_pattern(read.extents.len());
    let operands = alloc::vec![
        (gate, IndexMap::Affine(identity.clone())),
        (input, IndexMap::Affine(source.clone())),
        (negative, IndexMap::Affine(identity)),
    ];
    build_elementwise(program, ScalarOp::Select, operands)
}

fn prelu_negative(
    program: &mut Vec<Op>,
    read: &PhysicalRead,
    input: NodeId,
    slope: NodeId,
) -> NodeId {
    super::build_pointwise(program, ScalarOp::Multiply, [input, slope], read)
}

fn require_unidirectional(
    node: &NodeProto<'_>,
    shape: &[u64],
    parameter: &[u64],
) -> Result<(), LowerError> {
    if broadcast_shapes(node, shape, parameter)? == shape {
        return Ok(());
    }
    Err(reject(
        node,
        alloc::format!(
            "parameter shape {parameter:?} does not broadcast unidirectionally to input shape {shape:?}"
        ),
    ))
}

fn optional_finite(
    node: &NodeProto<'_>,
    name: &str,
) -> Result<Option<ConstantLiteral>, LowerError> {
    match attr_float(node, name) {
        Some(value) if !value.is_finite() => Err(reject(
            node,
            alloc::format!("Clip attribute {name} = {value} is not finite"),
        )),
        other => Ok(other),
    }
}

fn clip_bound(
    program: &mut Vec<Op>,
    values: &alloc::collections::BTreeMap<String, Value>,
    node: &NodeProto<'_>,
    index: usize,
    name: &str,
) -> Result<Option<NodeId>, LowerError> {
    if optional_input(node, index).is_none() {
        return Ok(optional_finite(node, name)?.map(|bound| constant_scalar(program, bound)));
    }
    let bound = lookup(values, node, index)?;
    if !bound.shape.is_empty() {
        return Err(reject(
            node,
            alloc::format!(
                "Clip input {index} must be a scalar, got shape {:?}",
                bound.shape
            ),
        ));
    }
    Ok(Some(bound.node))
}

fn clamp_by(
    program: &mut Vec<Op>,
    body: ScalarOp,
    source: NodeId,
    bound: NodeId,
    rank: usize,
) -> NodeId {
    let operands = [
        (source, identity_pattern(rank)),
        (bound, scalar_broadcast_pattern(rank)),
    ];
    nan_propagating(program, body, operands)
}

/// `Clip(x, min?, max?) = Minimum(max, Maximum(x, min))`. The bounds are the
/// optional scalar inputs (opset 11+) or, absent those, the `min` / `max`
/// float attributes (opset 6); a missing bound is no bound. `min > max`
/// yields `max` everywhere, as the spec states. Each clamp is
/// [`nan_propagating`], so a NaN input stays NaN.
pub(super) fn lower_clip(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let input = lookup(values, node, 0)?.clone();
    let read = physical_read(node, &[&input])?;
    let rank = read.extents.len();
    let lower = clip_bound(program, values, node, 1, "min")?;
    let upper = clip_bound(program, values, node, 2, "max")?;
    let mut result = input.node;
    if let Some(bound) = lower {
        result = clamp_by(program, ScalarOp::Maximum, result, bound, rank);
    }
    if let Some(bound) = upper {
        result = clamp_by(program, ScalarOp::Minimum, result, bound, rank);
    }
    bind_value(values, node, read.output(result));
    Ok(())
}

/// `Clip(source, low, high)` over one already-read operand, the two
/// [`nan_propagating`] clamps [`lower_clip`] composes, for a bound known at
/// lower time.
pub(super) fn clip_to_bounds(
    program: &mut Vec<Op>,
    (source, pattern): (NodeId, IndexPattern),
    (low, high): (ConstantLiteral, ConstantLiteral),
) -> NodeId {
    let rank = pattern.iter_rank as usize;
    let scalar = || scalar_broadcast_pattern(rank);
    let low_bound = constant_scalar(program, low);
    let floored = nan_propagating(
        program,
        ScalarOp::Maximum,
        [(source, pattern), (low_bound, scalar())],
    );
    let high_bound = constant_scalar(program, high);
    let operands = [(floored, identity_pattern(rank)), (high_bound, scalar())];
    nan_propagating(program, ScalarOp::Minimum, operands)
}

/// `Select(|source| > bound, NaN, source)` over one already-read operand: a
/// magnitude past `bound` becomes NaN and anything else, NaN included, passes.
pub(super) fn nan_beyond(
    program: &mut Vec<Op>,
    (source, pattern): (NodeId, IndexPattern),
    bound: ConstantLiteral,
) -> NodeId {
    let rank = pattern.iter_rank as usize;
    let negated = build_elementwise(
        program,
        ScalarOp::Negate,
        alloc::vec![(source, IndexMap::Affine(pattern.clone()))],
    );
    let magnitude = build_elementwise(
        program,
        ScalarOp::Maximum,
        alloc::vec![
            (source, IndexMap::Affine(pattern.clone())),
            (negated, IndexMap::Affine(identity_pattern(rank))),
        ],
    );
    let beyond = pointwise_constant(program, ScalarOp::Greater, magnitude, bound, rank);
    let not_a_number = constant_scalar(program, ConstantLiteral::NAN);
    let picks = alloc::vec![
        (beyond, IndexMap::Affine(identity_pattern(rank))),
        (
            not_a_number,
            IndexMap::Affine(scalar_broadcast_pattern(rank))
        ),
        (source, IndexMap::Affine(pattern)),
    ];
    build_elementwise(program, ScalarOp::Select, picks)
}

/// `source - span * Floor((source - low) / span)` over one already-read
/// operand: a whole number lands in `low..low + span`, the wrap a narrow
/// two's-complement or unsigned word applies to an out-of-range integer. Built
/// from [`ScalarOp::Subtract`], [`ScalarOp::Divide`], [`ScalarOp::Floor`] and
/// [`ScalarOp::Multiply`], the same ops `Sub`, `Div`, `Floor` and `Mul` lower
/// to.
pub(super) fn wrap_into(
    program: &mut Vec<Op>,
    (source, pattern): (NodeId, IndexPattern),
    (low, span): (ConstantLiteral, ConstantLiteral),
) -> NodeId {
    let rank = pattern.iter_rank as usize;
    let each = || IndexMap::Affine(identity_pattern(rank));
    let scalar = || IndexMap::Affine(scalar_broadcast_pattern(rank));
    let low_node = constant_scalar(program, low);
    let span_node = constant_scalar(program, span);
    let own = || IndexMap::Affine(pattern.clone());
    let shifted = build_elementwise(
        program,
        ScalarOp::Subtract,
        alloc::vec![(source, own()), (low_node, scalar())],
    );
    let turns = build_elementwise(
        program,
        ScalarOp::Divide,
        alloc::vec![(shifted, each()), (span_node, scalar())],
    );
    let whole = pointwise(program, ScalarOp::Floor, turns, rank);
    let removed = build_elementwise(
        program,
        ScalarOp::Multiply,
        alloc::vec![(whole, each()), (span_node, scalar())],
    );
    build_elementwise(
        program,
        ScalarOp::Subtract,
        alloc::vec![(source, own()), (removed, each())],
    )
}

/// `Select(IsNaN(source), replacement, source)` over one already-read operand:
/// NaN becomes `replacement` and every other value passes.
pub(super) fn nan_replaced(
    program: &mut Vec<Op>,
    (source, pattern): (NodeId, IndexPattern),
    replacement: ConstantLiteral,
) -> NodeId {
    let rank = pattern.iter_rank as usize;
    let own = || IndexMap::Affine(pattern.clone());
    let itself = build_elementwise(
        program,
        ScalarOp::Equal,
        alloc::vec![(source, own()), (source, own())],
    );
    let flag = complement(program, itself, rank);
    let value = constant_scalar(program, replacement);
    let picks = alloc::vec![
        (flag, IndexMap::Affine(identity_pattern(rank))),
        (value, IndexMap::Affine(scalar_broadcast_pattern(rank))),
        (source, own()),
    ];
    build_elementwise(program, ScalarOp::Select, picks)
}

/// ONNX `Cast`'s `round_mode`, the direction a value takes onto a layout whose
/// only values are powers of two (onnx 1.23.2 `defs/tensor/defs.cc:41-47`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PowerRounding {
    Up,
    Down,
    Nearest,
}

impl PowerRounding {
    /// The attribute's text, `up` when absent; any other text is refused by name.
    pub(super) fn parse(node: &NodeProto<'_>, text: Option<&[u8]>) -> Result<Self, LowerError> {
        match text.unwrap_or(b"up") {
            b"up" => Ok(Self::Up),
            b"down" => Ok(Self::Down),
            b"nearest" => Ok(Self::Nearest),
            other => {
                let name = String::from_utf8_lossy(other);
                let reason = alloc::format!("Cast round_mode {name:?} is not up, down or nearest");
                Err(reject(node, reason))
            }
        }
    }
}

/// `Select(|source| - |source| == 0, |source|, NaN)` over one already-read
/// operand: the magnitude a sign-free layout stores, with infinity and NaN
/// both landing on NaN, the code numpy_helper's `to_float8e8m0` gives them.
pub(super) fn finite_magnitude(
    program: &mut Vec<Op>,
    (source, pattern): (NodeId, IndexPattern),
) -> NodeId {
    let rank = pattern.iter_rank as usize;
    let each = || IndexMap::Affine(identity_pattern(rank));
    let scalar = || IndexMap::Affine(scalar_broadcast_pattern(rank));
    let negated = build_elementwise(
        program,
        ScalarOp::Negate,
        alloc::vec![(source, IndexMap::Affine(pattern.clone()))],
    );
    let magnitude = build_elementwise(
        program,
        ScalarOp::Maximum,
        alloc::vec![(source, IndexMap::Affine(pattern)), (negated, each())],
    );
    let gap = build_elementwise(
        program,
        ScalarOp::Subtract,
        alloc::vec![(magnitude, each()), (magnitude, each())],
    );
    let zero = constant_scalar(program, 0.0);
    let finite = build_elementwise(
        program,
        ScalarOp::Equal,
        alloc::vec![(gap, each()), (zero, scalar())],
    );
    let not_a_number = constant_scalar(program, ConstantLiteral::NAN);
    let picks = alloc::vec![
        (finite, each()),
        (magnitude, each()),
        (not_a_number, scalar())
    ];
    build_elementwise(program, ScalarOp::Select, picks)
}

// `left <= right`, true for a NaN operand so a NaN falls into the first branch of its Select
fn not_above(program: &mut Vec<Op>, (left, right): (NodeId, NodeId), rank: usize) -> NodeId {
    let each = || IndexMap::Affine(identity_pattern(rank));
    let above = build_elementwise(
        program,
        ScalarOp::Greater,
        alloc::vec![(left, each()), (right, each())],
    );
    complement(program, above, rank)
}

/// The power of two `mode` picks for `magnitude`, given `stored`, the power of
/// two the target layout's own store narrows it to: within a factor of two of
/// `magnitude`, and exact, so every comparison is exact. `Up` keeps `stored`
/// when it is not below `magnitude` and doubles it otherwise; `Down` keeps it
/// when it is not above and halves it otherwise; `Nearest` takes `Down`'s power
/// and doubles it from `1.5` times that power, a mantissa of one half or more,
/// ties going up. Built from [`ScalarOp::Greater`], [`ScalarOp::Multiply`] and
/// [`ScalarOp::Select`], the ops `Greater`, `Mul` and `Where` lower to.
pub(super) fn power_of_two_rounded(
    program: &mut Vec<Op>,
    (magnitude, stored): (NodeId, NodeId),
    (rank, mode): (usize, PowerRounding),
) -> NodeId {
    match mode {
        PowerRounding::Up => {
            let doubled = pointwise_constant(program, ScalarOp::Multiply, stored, 2.0, rank);
            let keep = not_above(program, (magnitude, stored), rank);
            picked(program, [keep, stored, doubled], rank)
        }
        PowerRounding::Down => power_rounded_down(program, (magnitude, stored), rank),
        PowerRounding::Nearest => {
            let down = power_rounded_down(program, (magnitude, stored), rank);
            let doubled = pointwise_constant(program, ScalarOp::Multiply, down, 2.0, rank);
            let midpoint = pointwise_constant(program, ScalarOp::Multiply, down, 1.5, rank);
            let rises = not_above(program, (midpoint, magnitude), rank);
            picked(program, [rises, doubled, down], rank)
        }
    }
}

fn power_rounded_down(
    program: &mut Vec<Op>,
    (magnitude, stored): (NodeId, NodeId),
    rank: usize,
) -> NodeId {
    let halved = pointwise_constant(program, ScalarOp::Multiply, stored, 0.5, rank);
    let keep = not_above(program, (stored, magnitude), rank);
    picked(program, [keep, stored, halved], rank)
}

// `Select(condition, taken, otherwise)` over three identity reads
fn picked(
    program: &mut Vec<Op>,
    [condition, taken, otherwise]: [NodeId; 3],
    rank: usize,
) -> NodeId {
    let each = || IndexMap::Affine(identity_pattern(rank));
    let operands = alloc::vec![(condition, each()), (taken, each()), (otherwise, each())];
    build_elementwise(program, ScalarOp::Select, operands)
}

/// The axes a `Reduce*` node reduces, resolved once for the whole family:
/// `axes` from the second input (opset 18) or the attribute (earlier),
/// negatives wrapped, an empty set meaning every axis unless
/// `noop_with_empty_axes` is set, in which case `axes` stays empty and
/// [`reduce_over`] passes its source through. `kept` is the complement, the
/// axes the physical [`Op::Reduce`] keeps, the complement of the reduced axes.
struct ReducePlan {
    input: Value,
    axes: Vec<usize>,
    kept: Vec<u16>,
    keepdims: bool,
}

fn reduce_axes(node: &NodeProto<'_>, fold: &FoldState) -> Result<Vec<i64>, LowerError> {
    if optional_input(node, 1).is_some() {
        return constant_operand(node, fold, 1);
    }
    Ok(attr_ints(node, "axes")
        .map(<[i64]>::to_vec)
        .unwrap_or_default())
}

fn reduce_plan(
    program: &mut Vec<Op>,
    values: &alloc::collections::BTreeMap<String, Value>,
    fold: &FoldState,
    node: &NodeProto<'_>,
) -> Result<ReducePlan, LowerError> {
    let input = super::lookup_materialized(program, values, node, 0)?;
    let rank = input.shape.len();
    let mut axes: Vec<usize> = reduce_axes(node, fold)?
        .iter()
        .map(|&axis| normalized_axis(node, axis, rank))
        .collect::<Result<_, _>>()?;
    axes.sort_unstable();
    axes.dedup();
    if axes.is_empty() && attr_int(node, "noop_with_empty_axes").unwrap_or(0) == 0 {
        axes = (0..rank).collect();
    }
    let kept = (0..rank as u16)
        .filter(|axis| !axes.contains(&(*axis as usize)))
        .collect();
    let keepdims = attr_int(node, "keepdims").unwrap_or(1) != 0;
    Ok(ReducePlan {
        input,
        axes,
        kept,
        keepdims,
    })
}

fn reduce_over(
    program: &mut Vec<Op>,
    plan: &ReducePlan,
    body: ScalarOp,
    init: ReduceInit,
    source: NodeId,
) -> NodeId {
    if plan.axes.is_empty() {
        return source;
    }
    let rank = plan.input.shape.len();
    build_reduce(
        program,
        body,
        init,
        source,
        identity_pattern(rank),
        projection(rank as u16, &plan.kept),
        None,
    )
}

/// Binds a reduction's result. `keepdims = 0` binds the kept-axes shape;
/// `keepdims = 1` reinserts the reduced axes as virtual size-1 axes through
/// [`Value::view`], the aliasing [`lower_reduce_mean`] uses too, so the
/// physical node (and a graph output reading it directly) keeps the pruned
/// shape.
fn bind_reduced(
    values: &mut alloc::collections::BTreeMap<String, Value>,
    node: &NodeProto<'_>,
    plan: &ReducePlan,
    result: NodeId,
) {
    let kept_shape: Vec<u64> = plan
        .kept
        .iter()
        .map(|&axis| plan.input.shape[axis as usize])
        .collect();
    if plan.axes.is_empty() || !plan.keepdims {
        bind_output(values, node, 0, result, kept_shape);
        return;
    }
    let value = keepdims_value(result, &plan.input.shape, &plan.axes);
    bind_value(values, node, value);
}

/// The keepdims value of a reduce over `reduced`: size-1 reduced axes are
/// `None` in the view onto the pruned `node`, kept ones are `Some(position)`.
fn keepdims_value(node: NodeId, shape: &[u64], reduced: &[usize]) -> Value {
    let mut kept_index = 0u16;
    let (shape, view): (Vec<u64>, Vec<Option<u16>>) = shape
        .iter()
        .enumerate()
        .map(|(axis, &extent)| {
            if reduced.contains(&axis) {
                return (1, None);
            }
            kept_index += 1;
            (extent, Some(kept_index - 1))
        })
        .unzip();
    Value {
        node,
        shape,
        view: Some(view),
        flatten_source: None,
    }
}

/// A plain `Reduce` of the input under `body`, planned and bound by
/// [`ReducePlan`]: the whole of `ReduceSum`, `ReduceMax`, `ReduceMin` and
/// `ReduceProd`, which differ only in the body and its identity element.
fn reduce_with(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    fold: &FoldState,
    node: &NodeProto<'_>,
    (body, init): (ScalarOp, ReduceInit),
) -> Result<(), LowerError> {
    let plan = reduce_plan(program, values, fold, node)?;
    let result = reduce_over(program, &plan, body, init, plan.input.node);
    bind_reduced(values, node, &plan, result);
    Ok(())
}

/// `ReduceSum(data, axes?; keepdims = 1, noop_with_empty_axes = 0)`:
/// `Reduce(+)` from zero through [`reduce_with`].
pub(super) fn lower_reduce_sum(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    fold: &FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    reduce_with(
        program,
        values,
        fold,
        node,
        (ScalarOp::Add, ReduceInit::Zero),
    )
}

/// `ReduceMax(data, axes?; keepdims = 1, noop_with_empty_axes = 0)`:
/// `Reduce(max)` from negative infinity through [`reduce_with`].
pub(super) fn lower_reduce_max(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    fold: &FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    reduce_with(
        program,
        values,
        fold,
        node,
        (ScalarOp::Maximum, ReduceInit::NegativeInfinity),
    )
}

/// `ReduceMin(data, axes?; keepdims = 1, noop_with_empty_axes = 0)`:
/// `Reduce(min)` from positive infinity through [`reduce_with`].
pub(super) fn lower_reduce_min(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    fold: &FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    reduce_with(
        program,
        values,
        fold,
        node,
        (ScalarOp::Minimum, ReduceInit::PositiveInfinity),
    )
}

/// `ReduceProd(data, axes?; keepdims = 1, noop_with_empty_axes = 0)`:
/// `Reduce(*)` from one through [`reduce_with`].
pub(super) fn lower_reduce_prod(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    fold: &FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    reduce_with(
        program,
        values,
        fold,
        node,
        (ScalarOp::Multiply, ReduceInit::One),
    )
}

/// `ReduceMean(data, axes?; keepdims = 1, noop_with_empty_axes = 0)`:
/// [`mean_of`] over a [`ReducePlan`], the `Reduce(+)` divided by the
/// element count of the reduced axes. An empty axes set with
/// `noop_with_empty_axes` is the identity (a divide by one).
pub(super) fn lower_reduce_mean(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    fold: &FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let plan = reduce_plan(program, values, fold, node)?;
    let mean = mean_of(program, &plan, plan.input.node);
    bind_reduced(values, node, &plan, mean);
    Ok(())
}

/// `ReduceL1(data, axes?; keepdims = 1, noop_with_empty_axes = 0)`:
/// `ReduceSum(abs(x))`, `abs` being [`lower_abs`]'s `max(x, -x)` at the
/// input's rank and the sum the same `Reduce(+)` [`lower_reduce_sum`]
/// builds. With an empty axes set and `noop_with_empty_axes` the reduction
/// is the identity and the result is `abs(x)`, as Operators.md states.
pub(super) fn lower_reduce_l1(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    fold: &FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let plan = reduce_plan(program, values, fold, node)?;
    let rank = plan.input.shape.len();
    let magnitude = absolute_of(program, plan.input.node, rank);
    let total = reduce_over(program, &plan, ScalarOp::Add, ReduceInit::Zero, magnitude);
    bind_reduced(values, node, &plan, total);
    Ok(())
}

fn squared(program: &mut Vec<Op>, source: NodeId, rank: usize) -> NodeId {
    pointwise_pair(program, ScalarOp::Multiply, source, source, rank)
}

fn reduce_sum_squares(program: &mut Vec<Op>, plan: &ReducePlan) -> NodeId {
    let rank = plan.input.shape.len();
    let squares = squared(program, plan.input.node, rank);
    reduce_over(program, plan, ScalarOp::Add, ReduceInit::Zero, squares)
}

/// `ReduceL2(data, axes?; keepdims = 1, noop_with_empty_axes = 0)`:
/// `sqrt(ReduceSum(x * x))`, the sum over squares [`lower_reduce_l1`]'s
/// `Reduce(+)` reads and one [`ScalarOp::SquareRoot`] at the kept rank. With
/// a no-op reduction that is `sqrt(x * x)`, as Operators.md states.
pub(super) fn lower_reduce_l2(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    fold: &FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let plan = reduce_plan(program, values, fold, node)?;
    let total = reduce_sum_squares(program, &plan);
    let norm = pointwise(program, ScalarOp::SquareRoot, total, plan.kept.len());
    bind_reduced(values, node, &plan, norm);
    Ok(())
}

/// `ReduceSumSquare(data, axes?; keepdims = 1, noop_with_empty_axes = 0)`:
/// `ReduceSum(x * x)`, [`lower_reduce_l2`] without its square root. With a
/// no-op reduction that is the square of the input, as Operators.md states.
pub(super) fn lower_reduce_sum_square(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    fold: &FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let plan = reduce_plan(program, values, fold, node)?;
    let total = reduce_sum_squares(program, &plan);
    bind_reduced(values, node, &plan, total);
    Ok(())
}

/// `ReduceLogSum(data, axes?; keepdims = 1, noop_with_empty_axes = 0)`:
/// `ln(ReduceSum(x))`, the `Reduce(+)` [`lower_reduce_sum`] builds and one
/// [`ScalarOp::Logarithm`] at the kept rank. With a no-op reduction that is
/// `ln(x)`, as Operators.md states.
pub(super) fn lower_reduce_log_sum(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    fold: &FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let plan = reduce_plan(program, values, fold, node)?;
    let total = reduce_over(
        program,
        &plan,
        ScalarOp::Add,
        ReduceInit::Zero,
        plan.input.node,
    );
    let logarithm = pointwise(program, ScalarOp::Logarithm, total, plan.kept.len());
    bind_reduced(values, node, &plan, logarithm);
    Ok(())
}

/// `ReduceLogSumExp(data, axes?; keepdims = 1, noop_with_empty_axes = 0)`:
/// the stable form `max + ln(ReduceSum(exp(x - max)))`. The max is a
/// `Reduce(maximum)` read back at full rank through the kept-axes
/// projection, the way [`super::lower_softmax`] reads its row maximum, so
/// `exp` never sees a positive argument and large inputs do not overflow.
/// With a no-op reduction the max is `x` itself and the result is `x`.
pub(super) fn lower_reduce_log_sum_exp(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    fold: &FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let plan = reduce_plan(program, values, fold, node)?;
    let rank = plan.input.shape.len();
    let source = plan.input.node;
    let maximum = reduce_over(
        program,
        &plan,
        ScalarOp::Maximum,
        ReduceInit::NegativeInfinity,
        source,
    );
    let operands = alloc::vec![
        (source, IndexMap::Affine(identity_pattern(rank))),
        (
            maximum,
            IndexMap::Affine(projection(rank as u16, &plan.kept))
        ),
    ];
    let shifted = build_elementwise(program, ScalarOp::Subtract, operands);
    let exponentiated = pointwise(program, ScalarOp::Exponential, shifted, rank);
    let total = reduce_over(
        program,
        &plan,
        ScalarOp::Add,
        ReduceInit::Zero,
        exponentiated,
    );
    let kept_rank = plan.kept.len();
    let logarithm = pointwise(program, ScalarOp::Logarithm, total, kept_rank);
    let result = pointwise_pair(program, ScalarOp::Add, logarithm, maximum, kept_rank);
    bind_reduced(values, node, &plan, result);
    Ok(())
}

fn variadic_operands(
    values: &alloc::collections::BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<Vec<Value>, LowerError> {
    if node.input.is_empty() {
        return Err(LowerError::MissingInput {
            name: node.name.to_string(),
            op_type: node.op_type.to_string(),
            index: 0,
        });
    }
    (0..node.input.len())
        .map(|index| lookup(values, node, index).cloned())
        .collect()
}

fn require_identity_reads(node: &NodeProto<'_>, read: &PhysicalRead) -> Result<(), LowerError> {
    let identity = identity_pattern(read.extents.len());
    if read.patterns.iter().all(|pattern| *pattern == identity) {
        return Ok(());
    }
    Err(reject(
        node,
        alloc::format!(
            "operands of shape {:?} lay their real axes out differently: no shared read",
            read.shape
        ),
    ))
}

/// The left fold behind [`lower_variadic`] and [`lower_mean`]: a left fold of
/// `body`, each step reading the running total and the next
/// operand through [`physical_read`]. One input is returned as is.
fn broadcast_fold(
    program: &mut Vec<Op>,
    values: &alloc::collections::BTreeMap<String, Value>,
    node: &NodeProto<'_>,
    body: ScalarOp,
) -> Result<Value, LowerError> {
    let mut operands = variadic_operands(values, node)?.into_iter();
    let mut total = operands
        .next()
        .ok_or_else(|| reject(node, "no inputs".to_string()))?;
    for next in operands {
        let read = physical_read(node, &[&total, &next])?;
        let id = match body {
            ScalarOp::Maximum | ScalarOp::Minimum => {
                let operands = [
                    (total.node, read.patterns[0].clone()),
                    (next.node, read.patterns[1].clone()),
                ];
                nan_propagating(program, body, operands)
            }
            _ => super::build_pointwise(program, body, [total.node, next.node], &read),
        };
        total = read.output(id);
    }
    Ok(total)
}

/// ONNX Max and Min follow numpy, so a NaN in either operand is the result:
/// `Select(IsNaN(lhs) or IsNaN(rhs), lhs + rhs, body(lhs, rhs))`, where the
/// sum carries the NaN and `body` keeps the IR's maxNum/minNum for the rest.
/// The `or` is two nested selects, each flag read at its own operand's shape
/// through that operand's broadcast pattern so no iteration axis is left free.
fn nan_propagating(
    program: &mut Vec<Op>,
    body: ScalarOp,
    operands: [(NodeId, IndexPattern); 2],
) -> NodeId {
    let rank = operands[0].1.iter_rank as usize;
    let pair = || {
        operands
            .iter()
            .map(|(node, pattern)| (*node, IndexMap::Affine(pattern.clone())))
            .collect::<Vec<_>>()
    };
    let carried = build_elementwise(program, ScalarOp::Add, pair());
    let ordinary = build_elementwise(program, body, pair());
    let identity = || IndexMap::Affine(identity_pattern(rank));
    operands
        .iter()
        .rev()
        .fold(ordinary, |otherwise, (node, pattern)| {
            let flag = nan_flag(program, *node, pattern.axes.len());
            let picks = alloc::vec![
                (flag, IndexMap::Affine(pattern.clone())),
                (carried, identity()),
                (otherwise, identity()),
            ];
            build_elementwise(program, ScalarOp::Select, picks)
        })
}

/// `Sum`, `Max` and `Min` (data_0, ...): the variadic elementwise op with
/// numpy multidirectional broadcast, a left fold of `body` ([`ScalarOp::Add`],
/// [`ScalarOp::Maximum`], [`ScalarOp::Minimum`]) by [`broadcast_fold`]. Max
/// and Min propagate NaN through [`nan_propagating`].
pub(super) fn lower_variadic(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    node: &NodeProto<'_>,
    body: ScalarOp,
) -> Result<(), LowerError> {
    let total = broadcast_fold(program, values, node, body)?;
    bind_value(values, node, total);
    Ok(())
}

/// `Mean(data_0, ...)`: [`lower_variadic`]'s broadcast sum times a rank-0
/// `1 / n` [`Op::Constant`] (`n` the input count), the multiply
/// [`lower_reduce_mean`] uses for its `1 / N`. One input is returned
/// as is.
pub(super) fn lower_mean(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let total = broadcast_fold(program, values, node, ScalarOp::Add)?;
    if node.input.len() == 1 {
        bind_value(values, node, total);
        return Ok(());
    }
    let scale = 1.0 / node.input.len() as ConstantLiteral;
    let factor = plain_value(constant_scalar(program, scale), Vec::new());
    let read = physical_read(node, &[&total, &factor])?;
    let operands = [total.node, factor.node];
    let id = super::build_pointwise(program, ScalarOp::Multiply, operands, &read);
    bind_value(values, node, read.output(id));
    Ok(())
}

/// `Hardmax(input; axis = -1)`: `1` at the first maximum along `axis`, `0`
/// elsewhere, in the input's float dtype (Operators.md, opset 13 semantics).
/// The first-occurrence rule is a composition, no argmax `ScalarOp` needed:
/// `Reduce(maximum)` gives the row maximum, `Equal` against it marks every
/// tie, `Select` keeps the [`Op::Iota`] position of each tie (the axis extent
/// elsewhere), `Reduce(minimum)` keeps the smallest, and `Equal` of the
/// position against that is the one-hot. The max is read back through the
/// kept-axes projection the way [`super::lower_softmax`] does.
pub(super) fn lower_hardmax(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let input = lookup(values, node, 0)?.clone();
    let input = super::materialize_view(program, node, &input)?;
    let rank = input.shape.len();
    let axis = normalized_axis(node, attr_int(node, "axis").unwrap_or(-1), rank)?;
    let kept = kept_axes(rank, axis);
    let maximum = (ScalarOp::Maximum, ReduceInit::NegativeInfinity);
    let (positions, first) = extreme_position(program, node, &input, axis, maximum, false)?;
    let one_hot = build_elementwise(
        program,
        ScalarOp::Equal,
        alloc::vec![
            (
                positions,
                IndexMap::Affine(projection(rank as u16, &[axis as u16]))
            ),
            (first, IndexMap::Affine(projection(rank as u16, &kept))),
        ],
    );
    bind_output(values, node, 0, one_hot, input.shape);
    Ok(())
}

/// `ArgMax(data; axis = 0, keepdims = 1, select_last_index = 0)`: the
/// position of the maximum along `axis` through [`lower_arg_extreme`]. NaN is
/// unspecified by ONNX; here `Equal(NaN, maximum)` is 0, so a NaN is never
/// the position and the result is the first (or last) tie of the maximum
/// the `Reduce` kept.
pub(super) fn lower_argmax(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let maximum = (ScalarOp::Maximum, ReduceInit::NegativeInfinity);
    lower_arg_extreme(program, values, node, maximum)
}

/// `ArgMin(data; axis = 0, keepdims = 1, select_last_index = 0)`: the
/// position of the minimum along `axis`, [`lower_argmax`] with
/// `Reduce(minimum)` from positive infinity as the extreme. A NaN is never
/// the position, for the same reason.
pub(super) fn lower_argmin(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let minimum = (ScalarOp::Minimum, ReduceInit::PositiveInfinity);
    lower_arg_extreme(program, values, node, minimum)
}

/// The shared `ArgMax` / `ArgMin` lowering: [`extreme_position`] of one axis,
/// bound through a [`ReducePlan`] whose only reduced axis is `axis`, so
/// `keepdims` behaves like every `Reduce*`. The index is an exact integer in
/// the input's float dtype until the declared output type converts it.
fn lower_arg_extreme(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    node: &NodeProto<'_>,
    extreme: (ScalarOp, ReduceInit),
) -> Result<(), LowerError> {
    let input = super::lookup_materialized(program, values, node, 0)?;
    let rank = input.shape.len();
    let axis = normalized_axis(node, attr_int(node, "axis").unwrap_or(0), rank)?;
    let last = attr_int(node, "select_last_index").unwrap_or(0) != 0;
    let (_, index) = extreme_position(program, node, &input, axis, extreme, last)?;
    let keepdims = attr_int(node, "keepdims").unwrap_or(1) != 0;
    let kept = kept_axes(rank, axis);
    let plan = ReducePlan {
        input,
        axes: alloc::vec![axis],
        kept,
        keepdims,
    };
    bind_reduced(values, node, &plan, index);
    Ok(())
}

fn kept_axes(rank: usize, axis: usize) -> Vec<u16> {
    (0..rank as u16)
        .filter(|&other| usize::from(other) != axis)
        .collect()
}

/// `Equal` of every element against its row's extreme (`extreme` is the
/// `Reduce` body and its seed, read back through the kept-axes projection).
/// A NaN never equals the extreme, so it is never marked.
fn ties_at_extreme(
    program: &mut Vec<Op>,
    input: &Value,
    axis: usize,
    (body, init): (ScalarOp, ReduceInit),
) -> NodeId {
    let rank = input.shape.len();
    let kept = kept_axes(rank, axis);
    let extreme = build_reduce(
        program,
        body,
        init,
        input.node,
        identity_pattern(rank),
        projection(rank as u16, &kept),
        None,
    );
    build_elementwise(
        program,
        ScalarOp::Equal,
        alloc::vec![
            (input.node, IndexMap::Affine(identity_pattern(rank))),
            (extreme, IndexMap::Affine(projection(rank as u16, &kept))),
        ],
    )
}

/// The position along `axis` of the extreme `body` selects (Maximum or
/// Minimum with its seed), first or `last` among ties, with the
/// [`Op::Iota`] it read, as `(positions, index)`: [`ties_at_extreme`] marks
/// the ties, `Select` keeps each tie's position (the axis extent, or `-1`
/// for `last`, elsewhere) and a `Reduce` of Minimum (or Maximum for `last`)
/// keeps the smallest (largest). The axis must not be empty.
fn extreme_position(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    input: &Value,
    axis: usize,
    extreme: (ScalarOp, ReduceInit),
    last: bool,
) -> Result<(NodeId, NodeId), LowerError> {
    let rank = input.shape.len();
    let extent = input.shape[axis];
    if extent == 0 {
        return Err(reject(
            node,
            alloc::format!("{} axis {axis} has extent 0", node.op_type),
        ));
    }
    let tied = ties_at_extreme(program, input, axis, extreme);
    let positions = append(
        program,
        Op::Iota {
            dtype: super::dtype_or_error(program, input.node, node)?,
            extent: Extent::Static(extent as u32),
        },
    );
    let index = pick_position(program, tied, positions, (rank, axis, extent), last);
    Ok((positions, index))
}

fn pick_position(
    program: &mut Vec<Op>,
    tied: NodeId,
    positions: NodeId,
    (rank, axis, extent): (usize, usize, u64),
    last: bool,
) -> NodeId {
    let (miss, pick) = match last {
        true => (
            -ConstantLiteral::from(1u8),
            (ScalarOp::Maximum, ReduceInit::NegativeInfinity),
        ),
        false => (
            extent as ConstantLiteral,
            (ScalarOp::Minimum, ReduceInit::PositiveInfinity),
        ),
    };
    let beyond = constant_scalar(program, miss);
    let candidates = build_elementwise(
        program,
        ScalarOp::Select,
        alloc::vec![
            (tied, IndexMap::Affine(identity_pattern(rank))),
            (
                positions,
                IndexMap::Affine(projection(rank as u16, &[axis as u16]))
            ),
            (beyond, IndexMap::Affine(scalar_broadcast_pattern(rank))),
        ],
    );
    let kept = kept_axes(rank, axis);
    build_reduce(
        program,
        pick.0,
        pick.1,
        candidates,
        identity_pattern(rank),
        projection(rank as u16, &kept),
        None,
    )
}

fn require_nonempty(node: &NodeProto<'_>, input: &Value, axes: &[usize]) -> Result<(), LowerError> {
    let Some(&axis) = axes.iter().find(|&&axis| input.shape[axis] == 0) else {
        return Ok(());
    };
    Err(reject(
        node,
        alloc::format!(
            "{} over the zero-extent axis {axis} (an empty set) is not lowered",
            node.op_type
        ),
    ))
}

fn plan_over(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    input: Value,
    axes: Vec<usize>,
) -> Result<ReducePlan, LowerError> {
    require_nonempty(node, &input, &axes)?;
    let input = super::materialize_view(program, node, &input)?;
    let kept = (0..input.shape.len() as u16)
        .filter(|axis| !axes.contains(&usize::from(*axis)))
        .collect();
    Ok(ReducePlan {
        input,
        axes,
        kept,
        keepdims: true,
    })
}

fn global_plan(
    program: &mut Vec<Op>,
    values: &alloc::collections::BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<ReducePlan, LowerError> {
    let input = lookup(values, node, 0)?.clone();
    let rank = input.shape.len();
    if rank < 3 {
        return Err(reject(
            node,
            alloc::format!(
                "{} needs rank >= 3 (N, C, spatial axes), got rank {rank}",
                node.op_type
            ),
        ));
    }
    plan_over(program, node, input, (2..rank).collect())
}

fn mean_of(program: &mut Vec<Op>, plan: &ReducePlan, source: NodeId) -> NodeId {
    let total = reduce_over(program, plan, ScalarOp::Add, ReduceInit::Zero, source);
    let count: u64 = plan
        .axes
        .iter()
        .map(|&axis| plan.input.shape[axis])
        .product();
    pointwise_constant(
        program,
        ScalarOp::Divide,
        total,
        count as _,
        plan.kept.len(),
    )
}

/// `GlobalAveragePool(X)`: the mean over every spatial axis `[2, rank)`,
/// kept as size-1 axes. A [`ReducePlan`] over the spatial axes feeds
/// [`reduce_over`]'s `Reduce(+)` and one divide by the constant `count`
/// at the kept rank, the same sum-then-scale [`lower_reduce_mean`]
/// builds; [`bind_reduced`] reinserts the spatial axes as virtual size-1
/// axes. Rank below 3 and a zero-extent spatial axis are typed errors.
pub(super) fn lower_global_average_pool(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let plan = global_plan(program, values, node)?;
    let mean = mean_of(program, &plan, plan.input.node);
    bind_reduced(values, node, &plan, mean);
    Ok(())
}

/// `GlobalMaxPool(X)`: the maximum over every spatial axis `[2, rank)`, kept
/// as size-1 axes. The same [`global_plan`] as [`lower_global_average_pool`]
/// feeding [`reduce_over`]'s `Reduce(maximum)` from negative infinity, the
/// body [`lower_reduce_max`] uses for `ReduceMax`, so an all-negative
/// plane still reports its largest element rather than zero.
pub(super) fn lower_global_max_pool(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let plan = global_plan(program, values, node)?;
    let maximum = reduce_over(
        program,
        &plan,
        ScalarOp::Maximum,
        ReduceInit::NegativeInfinity,
        plan.input.node,
    );
    bind_reduced(values, node, &plan, maximum);
    Ok(())
}

const MAX_NORM_ORDER: u32 = 64;

pub(super) fn integer_power(
    program: &mut Vec<Op>,
    source: NodeId,
    order: u32,
    rank: usize,
) -> NodeId {
    (1..order).fold(source, |accumulator, _| {
        pointwise_pair(program, ScalarOp::Multiply, accumulator, source, rank)
    })
}

pub(super) fn root_of(program: &mut Vec<Op>, source: NodeId, order: u32, rank: usize) -> NodeId {
    match order {
        1 => source,
        2 => pointwise(program, ScalarOp::SquareRoot, source, rank),
        _ => {
            let logarithm = pointwise(program, ScalarOp::Logarithm, source, rank);
            let scaled = pointwise_constant(program, ScalarOp::Divide, logarithm, order as _, rank);
            pointwise(program, ScalarOp::Exponential, scaled, rank)
        }
    }
}

fn norm_order(node: &NodeProto<'_>) -> Result<u32, LowerError> {
    let order = attr_int(node, "p").unwrap_or(2);
    u32::try_from(order)
        .ok()
        .filter(|candidate| (1..=MAX_NORM_ORDER).contains(candidate))
        .ok_or_else(|| {
            reject(
                node,
                alloc::format!(
                    "{} p = {order} is outside the lowered range 1..={MAX_NORM_ORDER}",
                    node.op_type
                ),
            )
        })
}

/// `GlobalLpPool(X; p = 2)`: `(sum |x|^p)^(1/p)` over every spatial axis
/// `[2, rank)`, kept as size-1 axes. `|x|` is [`lower_abs`]'s `max(x, -x)`,
/// the integer power is repeated [`ScalarOp::Multiply`] the way
/// [`super::lower_pow`] desugars a small integer exponent, the sum is
/// [`global_plan`]'s `Reduce(+)`, and the root is [`ScalarOp::SquareRoot`]
/// for `p = 2`, the identity for `p = 1` and `exp(ln(s) / p)` otherwise,
/// again `lower_pow`'s general form. `p` outside `1..=64` is a typed error.
pub(super) fn lower_global_lp_pool(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let plan = global_plan(program, values, node)?;
    let order = norm_order(node)?;
    let rank = plan.input.shape.len();
    let magnitude = absolute_of(program, plan.input.node, rank);
    let powered = integer_power(program, magnitude, order, rank);
    let total = reduce_over(program, &plan, ScalarOp::Add, ReduceInit::Zero, powered);
    let norm = root_of(program, total, order, plan.kept.len());
    bind_reduced(values, node, &plan, norm);
    Ok(())
}

/// `LpPool(X; p = 2, kernel_shape, strides, pads, dilations, ceil_mode,
/// auto_pad)`: `(sum over the window of |x|^p)^(1/p)` over 1, 2 or 3 spatial
/// axes. `|x|^p` is [`lower_global_lp_pool`]'s pointwise `abs` and integer
/// power, computed before [`plan_pool`] pads it with zero so a padded cell
/// adds nothing to the sum; the window is [`window_materialize`] over
/// [`plan_pool`]'s window spec, the sum is [`reduce_windows`]'s `Reduce(+)`
/// over the kernel axes, and the root is [`root_of`]. A spatial rank outside
/// 1 to 3 is [`plan_pool`]'s typed error.
pub(super) fn lower_lp_pool(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let image = lookup_materialized(program, values, node, 0)?;
    let order = norm_order(node)?;
    let powered = powered_magnitude(program, &image, order);
    let plan = plan_pool(program, node, &powered, 0.0)?;
    let windowed = window_materialize(program, &plan.padded, &plan.spec);
    let total = reduce_windows(
        program,
        ScalarOp::Add,
        ReduceInit::Zero,
        windowed.node,
        &plan.spec,
        "lppool",
    );
    let norm = root_of(program, total, order, plan.out_shape.len());
    bind_output(values, node, 0, norm, plan.out_shape);
    Ok(())
}

fn powered_magnitude(program: &mut Vec<Op>, image: &Value, order: u32) -> Value {
    let rank = image.shape.len();
    let magnitude = absolute_of(program, image.node, rank);
    let powered = integer_power(program, magnitude, order, rank);
    Value {
        node: powered,
        shape: image.shape.clone(),
        view: None,
        flatten_source: None,
    }
}

fn pad_channels(program: &mut Vec<Op>, squares: NodeId, shape: &[u64], size: u64) -> Value {
    let before = (size - 1) / 2;
    let image = Value {
        node: squares,
        shape: shape.to_vec(),
        view: None,
        flatten_source: None,
    };
    pad_axis(program, &image, 1, before, size - 1 - before, 0.0)
}

fn window_ones(program: &mut Vec<Op>, dtype: DType, shape: &[u64], size: u64) -> NodeId {
    let extents = alloc::vec![Extent::Static(shape[1] as u32), Extent::Static(size as u32)];
    append(
        program,
        Op::Constant {
            dtype,
            shape: extents,
            value: 1.0,
        },
    )
}

fn channel_window_sum(
    program: &mut Vec<Op>,
    squares: NodeId,
    shape: &[u64],
    size: u64,
    dtype: DType,
) -> NodeId {
    let rank = shape.len() as u16;
    let padded = pad_channels(program, squares, shape, size);
    let leading: Vec<u16> = (0..rank).collect();
    let mut reading = projection(rank + 1, &leading);
    reading.axes[1] = window_axis(1, rank, 1, 1);
    let stamp = window_ones(program, dtype, shape, size);
    let operands = alloc::vec![
        (padded.node, IndexMap::Affine(reading)),
        (stamp, IndexMap::Affine(projection(rank + 1, &[1, rank]))),
    ];
    let windowed = build_elementwise(program, ScalarOp::Multiply, operands);
    sum_windows(program, windowed, rank)
}

fn sum_windows(program: &mut Vec<Op>, windowed: NodeId, rank: u16) -> NodeId {
    let leading: Vec<u16> = (0..rank).collect();
    let space = identity_pattern(usize::from(rank) + 1);
    build_reduce(
        program,
        ScalarOp::Add,
        ReduceInit::Zero,
        windowed,
        space,
        projection(rank + 1, &leading),
        None,
    )
}

fn lrn_size(node: &NodeProto<'_>) -> Result<u64, LowerError> {
    let size = attr_int(node, "size")
        .ok_or_else(|| reject(node, "LRN requires a size attribute".to_string()))?;
    u64::try_from(size)
        .ok()
        .filter(|&candidate| candidate >= 1)
        .ok_or_else(|| {
            reject(
                node,
                alloc::format!("LRN size = {size} is not a positive channel count"),
            )
        })
}

fn lrn_denominator(
    program: &mut Vec<Op>,
    sums: NodeId,
    (alpha, beta, bias): (ConstantLiteral, ConstantLiteral, ConstantLiteral),
    size: u64,
    rank: usize,
) -> NodeId {
    let scaled = pointwise_constant(program, ScalarOp::Multiply, sums, alpha, rank);
    let averaged = pointwise_constant(program, ScalarOp::Divide, scaled, size as _, rank);
    let biased = pointwise_constant(program, ScalarOp::Add, averaged, bias, rank);
    let logarithm = pointwise(program, ScalarOp::Logarithm, biased, rank);
    let exponent = pointwise_constant(program, ScalarOp::Multiply, logarithm, beta, rank);
    pointwise(program, ScalarOp::Exponential, exponent, rank)
}

/// `LRN(X; size, alpha = 1e-4, beta = 0.75, bias = 1)`: `x / (bias + alpha /
/// size * square_sum) ^ beta`, `square_sum` over the channel window
/// `[c - floor((size - 1) / 2), c + ceil((size - 1) / 2)]` clipped to
/// `[0, C)`. The squares are [`pad_axis`]-padded with zero on the channel
/// axis (clipping), read through [`window_axis`]'s two-term `c + k` axis
/// stamped by an all-ones `[C, size]` constant, the same trick
/// [`super::lower_averagepool`]'s [`window_materialize`] uses, then
/// `Reduce(+)` over `k`. The power is [`super::lower_pow`]'s general
/// `exp(beta * ln(s))`; `s` is positive for the spec's non-negative `bias`.
pub(super) fn lower_lrn(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let input = lookup(values, node, 0)?.clone();
    let size = lrn_size(node)?;
    let rank = input.shape.len();
    require_channel_axis(node, &input)?;
    let input = super::materialize_view(program, node, &input)?;
    let constants = lrn_constants(node)?;
    let squares = squared(program, input.node, rank);
    let dtype = super::dtype_or_error(program, squares, node)?;
    let sums = channel_window_sum(program, squares, &input.shape, size, dtype);
    let denominator = lrn_denominator(program, sums, constants, size, rank);
    let result = pointwise_pair(program, ScalarOp::Divide, input.node, denominator, rank);
    bind_output(values, node, 0, result, input.shape);
    Ok(())
}

fn require_channel_axis(node: &NodeProto<'_>, input: &Value) -> Result<(), LowerError> {
    let rank = input.shape.len();
    if rank >= 2 {
        return Ok(());
    }
    Err(reject(
        node,
        alloc::format!("LRN needs a rank >= 2 value, got rank {rank}"),
    ))
}

fn lrn_constants(
    node: &NodeProto<'_>,
) -> Result<(ConstantLiteral, ConstantLiteral, ConstantLiteral), LowerError> {
    Ok((
        finite_alpha(node, "alpha", 1e-4)?,
        finite_alpha(node, "beta", 0.75)?,
        finite_alpha(node, "bias", 1.0)?,
    ))
}

fn channel_parameter(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    body: ScalarOp,
    normalized: NodeId,
    parameter: &Value,
    shape: &[u64],
) -> Result<NodeId, LowerError> {
    require_channel_vector(node, parameter, shape)?;
    let operands = alloc::vec![
        (normalized, IndexMap::Affine(identity_pattern(shape.len()))),
        (
            parameter.node,
            IndexMap::Affine(projection(shape.len() as u16, &[1]))
        ),
    ];
    Ok(build_elementwise(program, body, operands))
}

fn require_channel_vector(
    node: &NodeProto<'_>,
    parameter: &Value,
    shape: &[u64],
) -> Result<(), LowerError> {
    if parameter.view.is_none() && parameter.shape.as_slice() == [shape[1]] {
        return Ok(());
    }
    Err(reject(
        node,
        alloc::format!(
            "{} parameter shape {:?} is not the channel count [{}]",
            node.op_type,
            parameter.shape,
            shape[1]
        ),
    ))
}

fn require_spatial_input(node: &NodeProto<'_>, input: &Value) -> Result<(), LowerError> {
    if input.shape.len() >= 3 {
        return Ok(());
    }
    Err(reject(
        node,
        alloc::format!("{} needs a rank >= 3 value", node.op_type),
    ))
}

fn scale_and_shift(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    normalized: NodeId,
    (scale, bias): (&Value, &Value),
    shape: &[u64],
) -> Result<NodeId, LowerError> {
    let scaled = channel_parameter(program, node, ScalarOp::Multiply, normalized, scale, shape)?;
    channel_parameter(program, node, ScalarOp::Add, scaled, bias, shape)
}

/// `InstanceNormalization(X, scale, B; epsilon = 1e-5)`: `scale[c] * (x -
/// mean) / sqrt(variance + epsilon) + B[c]` with mean and variance over the
/// spatial axes `[2, rank)` of each `(n, c)`. The statistics are
/// [`lower_layer_normalization`]'s [`standardize`] with `axis = 2`, the
/// leading `(n, c)` axes kept; `scale` and `B` are length-`C` vectors read
/// along axis 1 by [`channel_parameter`] (a numpy trailing broadcast, which
/// [`apply_parameter`] does, would align `C` with the last spatial axis).
pub(super) fn lower_instance_normalization(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let input = lookup(values, node, 0)?.clone();
    let scale = lookup(values, node, 1)?.clone();
    let bias = lookup(values, node, 2)?.clone();
    require_spatial_input(node, &input)?;
    let input = super::materialize_view(program, node, &input)?;
    let epsilon = attr_float(node, "epsilon").unwrap_or(DEFAULT_EPSILON);
    let standardized = standardize(program, input.node, &input.shape, 2, epsilon);
    let parameters = (&scale, &bias);
    let normalized = standardized.normalized;
    let result = scale_and_shift(program, node, normalized, parameters, &input.shape)?;
    bind_output(values, node, 0, result, input.shape);
    Ok(())
}

fn read_kept(
    program: &mut Vec<Op>,
    plan: &ReducePlan,
    body: ScalarOp,
    wide: NodeId,
    statistic: NodeId,
) -> NodeId {
    let rank = plan.input.shape.len();
    let operands = alloc::vec![
        (wide, IndexMap::Affine(identity_pattern(rank))),
        (
            statistic,
            IndexMap::Affine(projection(rank as u16, &plan.kept))
        ),
    ];
    build_elementwise(program, body, operands)
}

fn normalized_axes(
    node: &NodeProto<'_>,
    axes: &[i64],
    rank: usize,
) -> Result<Vec<usize>, LowerError> {
    let mut resolved: Vec<usize> = axes
        .iter()
        .map(|&axis| normalized_axis(node, axis, rank))
        .collect::<Result<_, _>>()?;
    resolved.sort_unstable();
    resolved.dedup();
    if resolved.is_empty() {
        return Err(reject(
            node,
            alloc::format!("{} axes is empty", node.op_type),
        ));
    }
    Ok(resolved)
}

/// `MeanVarianceNormalization(X; axes = [0, 2, 3])`: the spec's function
/// body, `(x - ReduceMean(x)) / (sqrt(ReduceMean(x^2) - ReduceMean(x)^2) +
/// 1e-9)`, with the means taken over `axes` by [`mean_of`] (a [`ReducePlan`]
/// of those axes) and read back at full rank by [`read_kept`], the way
/// [`super::lower_softmax`] reads its row maximum. The squares are
/// [`squared`]'s `x * x`, the spec's `Pow(x, 2)`. Out-of-range axes and an
/// empty `axes` list are typed errors; a default `axes` on an input that is
/// not rank 4 fails as an out-of-range axis.
pub(super) fn lower_mean_variance_normalization(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let input = lookup(values, node, 0)?.clone();
    let axes = attr_ints(node, "axes").map_or_else(|| alloc::vec![0, 2, 3], <[i64]>::to_vec);
    let resolved = normalized_axes(node, &axes, input.shape.len())?;
    let plan = plan_over(program, node, input, resolved)?;
    let kept_rank = plan.kept.len();
    let mean = mean_of(program, &plan, plan.input.node);
    let variance = variance_of(program, &plan, mean);
    let deviation = pointwise(program, ScalarOp::SquareRoot, variance, kept_rank);
    let stabilized = pointwise_constant(program, ScalarOp::Add, deviation, 1e-9, kept_rank);
    let centered = read_kept(program, &plan, ScalarOp::Subtract, plan.input.node, mean);
    let result = read_kept(program, &plan, ScalarOp::Divide, centered, stabilized);
    bind_output(values, node, 0, result, plan.input.shape);
    Ok(())
}

fn variance_of(program: &mut Vec<Op>, plan: &ReducePlan, mean: NodeId) -> NodeId {
    let kept_rank = plan.kept.len();
    let squares = squared(program, plan.input.node, plan.input.shape.len());
    let mean_square = mean_of(program, plan, squares);
    let square_mean = squared(program, mean, kept_rank);
    pointwise_pair(
        program,
        ScalarOp::Subtract,
        mean_square,
        square_mean,
        kept_rank,
    )
}

fn replace_zero_with_one(program: &mut Vec<Op>, source: NodeId, rank: usize) -> NodeId {
    let vanishes = pointwise_constant(program, ScalarOp::Equal, source, 0.0, rank);
    let one = constant_scalar(program, 1.0);
    let operands = alloc::vec![
        (vanishes, IndexMap::Affine(identity_pattern(rank))),
        (one, IndexMap::Affine(scalar_broadcast_pattern(rank))),
        (source, IndexMap::Affine(identity_pattern(rank))),
    ];
    build_elementwise(program, ScalarOp::Select, operands)
}

/// `LpNormalization(input; axis = -1, p = 2)`: `x / norm_p(x)` along `axis`,
/// `p` being 1 or 2 as the spec allows. The norm is [`lower_reduce_l1`]'s
/// `Reduce(+)` of `abs` for `p = 1` and [`lower_reduce_l2`]'s `sqrt` of the
/// summed squares for `p = 2`, read back at full rank by [`read_kept`]. A
/// zero norm yields zero, as the spec defines: the divisor is replaced by
/// one where the norm is zero (every element there is zero too), so the
/// quotient is `0 / 1`, never `0 / 0`. Any other `p` is a typed error.
pub(super) fn lower_lp_normalization(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let input = lookup(values, node, 0)?.clone();
    let order = lp_order(node)?;
    let axis = normalized_axis(
        node,
        attr_int(node, "axis").unwrap_or(-1),
        input.shape.len(),
    )?;
    let plan = plan_over(program, node, input, alloc::vec![axis])?;
    let norm = lp_norm(program, &plan, order);
    let divisor = replace_zero_with_one(program, norm, plan.kept.len());
    let result = read_kept(program, &plan, ScalarOp::Divide, plan.input.node, divisor);
    bind_output(values, node, 0, result, plan.input.shape);
    Ok(())
}

fn lp_order(node: &NodeProto<'_>) -> Result<i64, LowerError> {
    let order = attr_int(node, "p").unwrap_or(2);
    if matches!(order, 1 | 2) {
        return Ok(order);
    }
    Err(reject(
        node,
        alloc::format!("LpNormalization p = {order} is neither 1 nor 2"),
    ))
}

fn lp_norm(program: &mut Vec<Op>, plan: &ReducePlan, order: i64) -> NodeId {
    if order == 1 {
        let rank = plan.input.shape.len();
        let magnitude = absolute_of(program, plan.input.node, rank);
        return reduce_over(program, plan, ScalarOp::Add, ReduceInit::Zero, magnitude);
    }
    let total = reduce_sum_squares(program, plan);
    pointwise(program, ScalarOp::SquareRoot, total, plan.kept.len())
}

fn group_identifier(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    input: &Value,
    groups: u64,
) -> Result<NodeId, LowerError> {
    let dtype = super::dtype_or_error(program, input.node, node)?;
    let channels = input.shape[1];
    let size = channels / groups;
    let positions = iota_axis(program, dtype, channels);
    Ok(count_boundaries(program, positions, size, groups))
}

fn count_boundaries(program: &mut Vec<Op>, positions: NodeId, size: u64, groups: u64) -> NodeId {
    let seed = pointwise_constant(program, ScalarOp::Multiply, positions, 0.0, 1);
    (1..groups).fold(seed, |identifier, group| {
        let edge = (group * size - 1) as _;
        let boundary = pointwise_constant(program, ScalarOp::Greater, positions, edge, 1);
        pointwise_pair(program, ScalarOp::Add, identifier, boundary, 1)
    })
}

fn iota_axis(program: &mut Vec<Op>, dtype: DType, extent: u64) -> NodeId {
    append(
        program,
        Op::Iota {
            dtype,
            extent: Extent::Static(extent as u32),
        },
    )
}

fn group_membership(program: &mut Vec<Op>, identifier: NodeId) -> NodeId {
    let operands = alloc::vec![
        (identifier, IndexMap::Affine(projection(2, &[0]))),
        (identifier, IndexMap::Affine(projection(2, &[1]))),
    ];
    build_elementwise(program, ScalarOp::Equal, operands)
}

fn group_average(
    program: &mut Vec<Op>,
    statistic: NodeId,
    membership: NodeId,
    size: u64,
) -> NodeId {
    let operands = alloc::vec![
        (statistic, IndexMap::Affine(projection(3, &[0, 2]))),
        (membership, IndexMap::Affine(projection(3, &[1, 2]))),
    ];
    let weighted = build_elementwise(program, ScalarOp::Multiply, operands);
    let total = sum_members(program, weighted);
    pointwise_constant(program, ScalarOp::Divide, total, size as _, 2)
}

fn sum_members(program: &mut Vec<Op>, weighted: NodeId) -> NodeId {
    build_reduce(
        program,
        ScalarOp::Add,
        ReduceInit::Zero,
        weighted,
        identity_pattern(3),
        projection(3, &[0, 1]),
        None,
    )
}

fn expand_group_parameter(
    program: &mut Vec<Op>,
    dtype: DType,
    parameter: NodeId,
    identifier: NodeId,
    groups: u64,
) -> NodeId {
    let assigned = group_assignment(program, dtype, identifier, groups);
    let weighted = build_elementwise(
        program,
        ScalarOp::Multiply,
        alloc::vec![
            (assigned, IndexMap::Affine(identity_pattern(2))),
            (parameter, IndexMap::Affine(projection(2, &[1]))),
        ],
    );
    sum_groups(program, weighted)
}

fn group_assignment(
    program: &mut Vec<Op>,
    dtype: DType,
    identifier: NodeId,
    groups: u64,
) -> NodeId {
    let ordinals = iota_axis(program, dtype, groups);
    build_elementwise(
        program,
        ScalarOp::Equal,
        alloc::vec![
            (identifier, IndexMap::Affine(projection(2, &[0]))),
            (ordinals, IndexMap::Affine(projection(2, &[1]))),
        ],
    )
}

fn sum_groups(program: &mut Vec<Op>, weighted: NodeId) -> NodeId {
    build_reduce(
        program,
        ScalarOp::Add,
        ReduceInit::Zero,
        weighted,
        identity_pattern(2),
        projection(2, &[0]),
        None,
    )
}

fn group_count(node: &NodeProto<'_>, channels: u64) -> Result<u64, LowerError> {
    let groups = attr_int(node, "num_groups").ok_or_else(|| {
        reject(
            node,
            alloc::format!("{} requires a num_groups attribute", node.op_type),
        )
    })?;
    u64::try_from(groups)
        .ok()
        .filter(|&candidate| candidate >= 1 && channels.is_multiple_of(candidate))
        .ok_or_else(|| {
            reject(
                node,
                alloc::format!(
                    "{} num_groups = {groups} does not divide the {channels} channels",
                    node.op_type
                ),
            )
        })
}

fn require_float_stash(node: &NodeProto<'_>) -> Result<(), LowerError> {
    match attr_int(node, "stash_type").unwrap_or(1) {
        1 => Ok(()),
        other => Err(reject(
            node,
            alloc::format!(
                "{} stash_type = {other}: only stash_type 1 lowers",
                node.op_type
            ),
        )),
    }
}

fn require_group_input(node: &NodeProto<'_>, input: &Value) -> Result<(), LowerError> {
    require_spatial_input(node, input)?;
    require_float_stash(node)
}

fn per_channel_parameter(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    parameter: &Value,
    identifier: NodeId,
    shape: &[u64],
    (groups, dtype): (u64, DType),
) -> Result<Value, LowerError> {
    let channels = shape[1];
    if parameter.shape.as_slice() == [channels] {
        return Ok(parameter.clone());
    }
    require_group_length(node, parameter, channels, groups)?;
    let expanded = expand_group_parameter(program, dtype, parameter.node, identifier, groups);
    Ok(channel_vector(expanded, channels))
}

fn require_group_length(
    node: &NodeProto<'_>,
    parameter: &Value,
    channels: u64,
    groups: u64,
) -> Result<(), LowerError> {
    if parameter.shape.as_slice() == [groups] {
        return Ok(());
    }
    Err(reject(
        node,
        alloc::format!(
            "{} parameter length {:?} is neither the channel count {channels} (per channel) nor num_groups {groups} (per group)",
            node.op_type,
            parameter.shape
        ),
    ))
}

fn channel_vector(node: NodeId, channels: u64) -> Value {
    Value {
        node,
        shape: alloc::vec![channels],
        view: None,
        flatten_source: None,
    }
}

fn group_parameters(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    (scale, bias): (&Value, &Value),
    (identifier, groups): (NodeId, u64),
    input: &Value,
) -> Result<(Value, Value), LowerError> {
    let shape = input.shape.as_slice();
    let dtype = super::dtype_or_error(program, identifier, node)?;
    let grouping = (groups, dtype);
    let mut expand = |parameter: &Value| {
        per_channel_parameter(program, node, parameter, identifier, shape, grouping)
    };
    Ok((expand(scale)?, expand(bias)?))
}

fn group_variance(
    program: &mut Vec<Op>,
    centered: NodeId,
    shape: &[u64],
    (membership, size): (NodeId, u64),
) -> NodeId {
    let squares = squared(program, centered, shape.len());
    let channel_variance = mean_over_tail(program, squares, shape, 2);
    group_average(program, channel_variance, membership, size)
}

fn group_standardize(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    input: &Value,
    identifier: NodeId,
    groups: u64,
) -> NodeId {
    let shape = input.shape.as_slice();
    let grouping = (group_membership(program, identifier), shape[1] / groups);
    let channel_mean = mean_over_tail(program, input.node, shape, 2);
    let mean = group_average(program, channel_mean, grouping.0, grouping.1);
    let centered = read_with_statistic(program, ScalarOp::Subtract, input.node, mean, shape, 2);
    let variance = group_variance(program, centered, shape, grouping);
    let epsilon = attr_float(node, "epsilon").unwrap_or(DEFAULT_EPSILON);
    let stabilized = pointwise_constant(program, ScalarOp::Add, variance, epsilon, 2);
    let deviation = pointwise(program, ScalarOp::SquareRoot, stabilized, 2);
    read_with_statistic(program, ScalarOp::Divide, centered, deviation, shape, 2)
}

/// `GroupNormalization(X, scale, bias; epsilon = 1e-5, num_groups, stash_type
/// = 1)`: `scale * (x - mean) / sqrt(variance + epsilon) + bias`, with mean
/// and variance over the channels of each group and the spatial axes. Opset
/// 18 carries `scale` and `bias` of length `num_groups`, opset 21 of length
/// `C`; with no opset here the rule is the length: `C` is per channel,
/// `num_groups` (when it differs) per group, anything else an error naming
/// both. The group statistic is the per-channel [`mean_over_tail`] averaged
/// over the group's channels by [`group_average`], a `Reduce(+)` against a
/// `[C, C]` [`group_membership`] indicator built from [`ScalarOp::Greater`]
/// steps over an iota (a split of the channel axis needs floor division,
/// which an affine read lacks), then [`lower_instance_normalization`]'s
/// elementwise tail. The variance is the mean of squared deviations, as
/// [`standardize`] computes it. `stash_type` other than 1 is a typed error.
pub(super) fn lower_group_normalization(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let input = lookup(values, node, 0)?.clone();
    let scale = lookup(values, node, 1)?.clone();
    let bias = lookup(values, node, 2)?.clone();
    require_group_input(node, &input)?;
    let input = super::materialize_view(program, node, &input)?;
    let groups = group_count(node, input.shape[1])?;
    let identifier = group_identifier(program, node, &input, groups)?;
    let (scale, bias) =
        group_parameters(program, node, (&scale, &bias), (identifier, groups), &input)?;
    let normalized = group_standardize(program, node, &input, identifier, groups);
    let result = scale_and_shift(program, node, normalized, (&scale, &bias), &input.shape)?;
    bind_output(values, node, 0, result, input.shape);
    Ok(())
}

/// `RMSNormalization(X, scale; axis = -1, epsilon = 1e-5, stash_type = 1)`:
/// `x / sqrt(mean(x * x over axes [axis, rank)) + epsilon) * scale`, `scale`
/// broadcasting unidirectionally to `X`. The mean of squares is
/// [`mean_of`] over a [`ReducePlan`] of the trailing axes, [`squared`]'s
/// `x * x` feeding it, read back at full rank by [`read_kept`] for the
/// divide; the multiply by `scale` is [`apply_parameter`], exactly how
/// [`lower_layer_normalization`] applies its scale. `stash_type` other than
/// 1 is a typed error.
pub(super) fn lower_rms_normalization(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let input = lookup(values, node, 0)?.clone();
    let scale = lookup(values, node, 1)?.clone();
    require_float_stash(node)?;
    let rank = input.shape.len();
    let axis = normalized_axis(node, attr_int(node, "axis").unwrap_or(-1), rank)?;
    let plan = plan_over(program, node, input, (axis..rank).collect())?;
    let result = rms_normalize(program, node, &plan, &scale)?;
    bind_output(values, node, 0, result, plan.input.shape);
    Ok(())
}

fn root_mean_square(program: &mut Vec<Op>, node: &NodeProto<'_>, plan: &ReducePlan) -> NodeId {
    let kept_rank = plan.kept.len();
    let squares = squared(program, plan.input.node, plan.input.shape.len());
    let mean_square = mean_of(program, plan, squares);
    let epsilon = attr_float(node, "epsilon").unwrap_or(DEFAULT_EPSILON);
    let stabilized = pointwise_constant(program, ScalarOp::Add, mean_square, epsilon, kept_rank);
    pointwise(program, ScalarOp::SquareRoot, stabilized, kept_rank)
}

fn rms_normalize(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    plan: &ReducePlan,
    scale: &Value,
) -> Result<NodeId, LowerError> {
    let rms = root_mean_square(program, node, plan);
    let normalized = read_kept(program, plan, ScalarOp::Divide, plan.input.node, rms);
    let shape = &plan.input.shape;
    apply_parameter(program, node, ScalarOp::Multiply, normalized, scale, shape)
}

fn lookup_pair(
    values: &alloc::collections::BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(Value, Value), LowerError> {
    Ok((
        lookup(values, node, 0)?.clone(),
        lookup(values, node, 1)?.clone(),
    ))
}

/// `Less(a, b) = Greater(b, a)`: [`physical_read`]'s numpy broadcast with the
/// operands swapped, so a NaN operand gives 0 as the spec's comparison does
/// (`1 - Greater(a, b)` would give 1).
pub(super) fn lower_less(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let (lhs, rhs) = lookup_pair(values, node)?;
    let read = physical_read(node, &[&rhs, &lhs])?;
    let result = build_pointwise(program, ScalarOp::Greater, [rhs.node, lhs.node], &read);
    bind_value(values, node, read.output(result));
    Ok(())
}

/// `Greater(lhs, rhs) + Equal(lhs, rhs)`: the two outcomes are exclusive, so
/// the sum is the 0/1 result, and a NaN operand makes both 0.
fn greater_or_equal_of(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    lhs: &Value,
    rhs: &Value,
) -> Result<Value, LowerError> {
    let read = physical_read(node, &[lhs, rhs])?;
    let operands = [lhs.node, rhs.node];
    let greater = build_pointwise(program, ScalarOp::Greater, operands, &read);
    let equal = build_pointwise(program, ScalarOp::Equal, operands, &read);
    let rank = read.extents.len();
    let either = pointwise_pair(program, ScalarOp::Add, greater, equal, rank);
    Ok(read.output(either))
}

/// `LessOrEqual(a, b) = Greater(b, a) + Equal(b, a)`: [`greater_or_equal_of`]
/// with the operands swapped.
pub(super) fn lower_less_or_equal(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let (lhs, rhs) = lookup_pair(values, node)?;
    let result = greater_or_equal_of(program, node, &rhs, &lhs)?;
    bind_value(values, node, result);
    Ok(())
}

/// `GreaterOrEqual(a, b) = Greater(a, b) + Equal(a, b)`, by
/// [`greater_or_equal_of`].
pub(super) fn lower_greater_or_equal(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let (lhs, rhs) = lookup_pair(values, node)?;
    let result = greater_or_equal_of(program, node, &lhs, &rhs)?;
    bind_value(values, node, result);
    Ok(())
}

/// `Xor(a, b) = Equal(a + b, 1)`: the inputs are 0/1 by the Bool contract, so
/// the sum is 1 exactly when one is set.
pub(super) fn lower_xor(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let (lhs, rhs) = lookup_pair(values, node)?;
    let read = physical_read(node, &[&lhs, &rhs])?;
    let sum = build_pointwise(program, ScalarOp::Add, [lhs.node, rhs.node], &read);
    let rank = read.extents.len();
    let exactly_one = pointwise_constant(program, ScalarOp::Equal, sum, 1.0, rank);
    bind_value(values, node, read.output(exactly_one));
    Ok(())
}

/// `1 - source` as `-source + 1`; exact for 0/1 inputs.
fn complement(program: &mut Vec<Op>, source: NodeId, rank: usize) -> NodeId {
    let negated = pointwise(program, ScalarOp::Negate, source, rank);
    pointwise_constant(program, ScalarOp::Add, negated, 1.0, rank)
}

/// `Not(x) = 1 - x`: the input is 0/1 by the Bool contract.
pub(super) fn lower_not(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let input = lookup(values, node, 0)?.clone();
    let read = physical_read(node, &[&input])?;
    let rank = read.extents.len();
    let result = complement(program, input.node, rank);
    bind_value(values, node, read.output(result));
    Ok(())
}

/// `IsNaN(x) = 1 - Equal(x, x)`: only NaN differs from itself.
pub(super) fn lower_isnan(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let input = lookup(values, node, 0)?.clone();
    let read = physical_read(node, &[&input])?;
    let rank = read.extents.len();
    let result = nan_flag(program, input.node, rank);
    bind_value(values, node, read.output(result));
    Ok(())
}

fn nan_flag(program: &mut Vec<Op>, source: NodeId, rank: usize) -> NodeId {
    let itself = pointwise_pair(program, ScalarOp::Equal, source, source, rank);
    complement(program, itself, rank)
}

fn equals_infinity(program: &mut Vec<Op>, source: NodeId, negative: bool, rank: usize) -> NodeId {
    let bound = if negative {
        ConstantLiteral::NEG_INFINITY
    } else {
        ConstantLiteral::INFINITY
    };
    pointwise_constant(program, ScalarOp::Equal, source, bound, rank)
}

fn infinity_flags(
    program: &mut Vec<Op>,
    source: NodeId,
    rank: usize,
    (positive, negative): (bool, bool),
) -> NodeId {
    match (positive, negative) {
        (true, true) => {
            let magnitude = absolute_of(program, source, rank);
            equals_infinity(program, magnitude, false, rank)
        }
        (true, false) => equals_infinity(program, source, false, rank),
        (false, true) => equals_infinity(program, source, true, rank),
        (false, false) => beyond_infinity(program, source, rank),
    }
}

fn beyond_infinity(program: &mut Vec<Op>, source: NodeId, rank: usize) -> NodeId {
    pointwise_constant(
        program,
        ScalarOp::Greater,
        source,
        ConstantLiteral::INFINITY,
        rank,
    )
}

/// `IsInf(x; detect_positive = 1, detect_negative = 1)`: both set is
/// `Equal(|x|, +inf)` with [`absolute`]; one set is `Equal` against that
/// infinity alone; neither is `Greater(x, +inf)`, which is 0 for every value
/// including NaN.
pub(super) fn lower_isinf(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let positive = attr_int(node, "detect_positive").unwrap_or(1) != 0;
    let negative = attr_int(node, "detect_negative").unwrap_or(1) != 0;
    let input = lookup(values, node, 0)?.clone();
    let read = physical_read(node, &[&input])?;
    let rank = read.extents.len();
    let result = infinity_flags(program, input.node, rank, (positive, negative));
    bind_value(values, node, read.output(result));
    Ok(())
}

/// `Sign(x) = Greater(x, 0) - Greater(-x, 0)`, then `Select(not NaN, that, x)`
/// so NaN maps to NaN as numpy's sign does (both gates are 0 for NaN, which
/// would otherwise give 0). `-x > 0` is `x < 0` without a constant on the left.
pub(super) fn lower_sign(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let input = lookup(values, node, 0)?.clone();
    let read = physical_read(node, &[&input])?;
    let rank = read.extents.len();
    let negated = pointwise(program, ScalarOp::Negate, input.node, rank);
    let above = positive_gate(program, input.node, rank);
    let below = positive_gate(program, negated, rank);
    let direction = pointwise_pair(program, ScalarOp::Subtract, above, below, rank);
    let comparable = pointwise_pair(program, ScalarOp::Equal, input.node, input.node, rank);
    let result = pointwise_select(program, comparable, direction, input.node, rank);
    bind_value(values, node, read.output(result));
    Ok(())
}

fn lower_unary_primitive(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    node: &NodeProto<'_>,
    body: ScalarOp,
) -> Result<(), LowerError> {
    let input = lookup(values, node, 0)?.clone();
    let read = physical_read(node, &[&input])?;
    let rank = read.extents.len();
    let result = pointwise(program, body, input.node, rank);
    bind_value(values, node, read.output(result));
    Ok(())
}

/// `Floor(x)`: one [`ScalarOp::Floor`] through [`pointwise`].
pub(super) fn lower_floor(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    lower_unary_primitive(program, values, node, ScalarOp::Floor)
}

/// `Ceil(x)`: one [`ScalarOp::Ceil`] through [`pointwise`].
pub(super) fn lower_ceil(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    lower_unary_primitive(program, values, node, ScalarOp::Ceil)
}

/// `Round(x)`, half to even: one [`ScalarOp::RoundEven`] through [`pointwise`], matching the
/// ONNX `Round` definition (`round(2.5) = 2`, `round(-2.5) = -2`).
pub(super) fn lower_round(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    lower_unary_primitive(program, values, node, ScalarOp::RoundEven)
}

/// `Sin(x)`: one [`ScalarOp::Sin`] through [`pointwise`].
pub(super) fn lower_sin(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    lower_unary_primitive(program, values, node, ScalarOp::Sin)
}

/// `Cos(x)`: one [`ScalarOp::Cos`] through [`pointwise`].
pub(super) fn lower_cos(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    lower_unary_primitive(program, values, node, ScalarOp::Cos)
}

/// `Tan(x)`: one [`ScalarOp::Tan`] through [`pointwise`].
pub(super) fn lower_tan(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    lower_unary_primitive(program, values, node, ScalarOp::Tan)
}

/// `Asin(x)`: one [`ScalarOp::Asin`] through [`pointwise`].
pub(super) fn lower_asin(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    lower_unary_primitive(program, values, node, ScalarOp::Asin)
}

/// `Acos(x)`: one [`ScalarOp::Acos`] through [`pointwise`].
pub(super) fn lower_acos(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    lower_unary_primitive(program, values, node, ScalarOp::Acos)
}

/// `Atan(x)`: one [`ScalarOp::Atan`] through [`pointwise`].
pub(super) fn lower_atan(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    lower_unary_primitive(program, values, node, ScalarOp::Atan)
}

/// `Sinh(x)`: one [`ScalarOp::Sinh`] through [`pointwise`].
pub(super) fn lower_sinh(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    lower_unary_primitive(program, values, node, ScalarOp::Sinh)
}

/// `Cosh(x)`: one [`ScalarOp::Cosh`] through [`pointwise`].
pub(super) fn lower_cosh(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    lower_unary_primitive(program, values, node, ScalarOp::Cosh)
}

/// `Asinh(x)`: one [`ScalarOp::Asinh`] through [`pointwise`].
pub(super) fn lower_asinh(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    lower_unary_primitive(program, values, node, ScalarOp::Asinh)
}

/// `Acosh(x)`: one [`ScalarOp::Acosh`] through [`pointwise`].
pub(super) fn lower_acosh(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    lower_unary_primitive(program, values, node, ScalarOp::Acosh)
}

/// `Atanh(x)`: one [`ScalarOp::Atanh`] through [`pointwise`].
pub(super) fn lower_atanh(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    lower_unary_primitive(program, values, node, ScalarOp::Atanh)
}

fn window_size(node: &NodeProto<'_>, fold: &FoldState) -> Result<u64, LowerError> {
    constant_operand(node, fold, 0)?
        .first()
        .copied()
        .filter(|&size| size > 0)
        .map(|size| size as u64)
        .ok_or_else(|| {
            reject(
                node,
                alloc::format!(
                    "{} size (input 0) must be a positive lower-time scalar",
                    node.op_type
                ),
            )
        })
}

fn window_denominator(node: &NodeProto<'_>, size: u64) -> u64 {
    if attr_int(node, "periodic").unwrap_or(1) == 1 {
        size
    } else {
        size - 1
    }
}

fn output_dtype(node: &NodeProto<'_>) -> Result<DType, LowerError> {
    let data_type = attr_int(node, "output_datatype").unwrap_or(1);
    if data_type == 1 {
        return Ok(onnx_dtype_to_op_dtype(data_type as i32));
    }
    Err(reject(
        node,
        alloc::format!(
            "{} output_datatype {data_type} waits for typed evaluation (PROXIMAONNX-98)",
            node.op_type
        ),
    ))
}

/// The cosine-sum window body `a0 - a1 cos(n k) + a2 cos(2 n k)` over
/// `n = Iota([0, size))`, `k = 2 pi / denominator`: the shared shape of
/// Hann, Hamming and Blackman, each spelled by its own `(a0, a1, a2)`.
fn cosine_window(
    program: &mut Vec<Op>,
    dtype: DType,
    size: u64,
    denominator: u64,
    coefficients: (ConstantLiteral, ConstantLiteral, ConstantLiteral),
) -> NodeId {
    let position = append(
        program,
        Op::Iota {
            dtype,
            extent: Extent::Static(size as u32),
        },
    );
    let increment = TAU / denominator as ConstantLiteral;
    let omega = pointwise_constant(program, ScalarOp::Multiply, position, increment, 1);
    let (a0, a1, a2) = coefficients;
    let cos_omega = pointwise(program, ScalarOp::Cos, omega, 1);
    let a1_component = pointwise_constant(program, ScalarOp::Multiply, cos_omega, a1, 1);
    let negated = pointwise(program, ScalarOp::Negate, a1_component, 1);
    let shifted = pointwise_constant(program, ScalarOp::Add, negated, a0, 1);
    let two_omega = pointwise_constant(program, ScalarOp::Multiply, omega, 2.0, 1);
    let cos_two = pointwise(program, ScalarOp::Cos, two_omega, 1);
    let a2_component = pointwise_constant(program, ScalarOp::Multiply, cos_two, a2, 1);
    pointwise_pair(program, ScalarOp::Add, shifted, a2_component, 1)
}

fn lower_cosine_window(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    node: &NodeProto<'_>,
    fold: &FoldState,
    coefficients: (ConstantLiteral, ConstantLiteral, ConstantLiteral),
) -> Result<(), LowerError> {
    let dtype = output_dtype(node)?;
    let size = window_size(node, fold)?;
    let result = cosine_window(
        program,
        dtype,
        size,
        window_denominator(node, size),
        coefficients,
    );
    bind_output(values, node, 0, result, alloc::vec![size]);
    Ok(())
}

/// `HannWindow(size; output_datatype = 1, periodic = 1)`: `0.5 - 0.5 cos(2 pi n / N)`,
/// `N = size` when periodic, else `size - 1`, `n` the `Iota` over `[0, size)`.
pub(super) fn lower_hann_window(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    fold: &FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    lower_cosine_window(program, values, node, fold, (0.5, 0.5, 0.0))
}

/// `HammingWindow(size; output_datatype = 1, periodic = 1)`: `25/46 - 21/46 cos(2 pi n / N)`.
pub(super) fn lower_hamming_window(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    fold: &FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    lower_cosine_window(program, values, node, fold, (25.0 / 46.0, 21.0 / 46.0, 0.0))
}

/// `BlackmanWindow(size; output_datatype = 1, periodic = 1)`:
/// `0.42 - 0.5 cos(2 pi n / N) + 0.08 cos(4 pi n / N)`.
pub(super) fn lower_blackman_window(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    fold: &FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    lower_cosine_window(program, values, node, fold, (0.42, 0.5, 0.08))
}

/// Refuses an integer `node` whose compute type cannot store its integers exactly, or whose
/// initializer holds a value past [`exact_integer_limit`]; the message names the node's op.
pub(super) fn require_exact_integer_operands(
    program: &[Op],
    fold: &FoldState,
    node: &NodeProto<'_>,
    lhs: &Value,
) -> Result<(), LowerError> {
    let op_type = node.op_type;
    let dtype = dtype_or_error(program, lhs.node, node)?;
    let limit = exact_integer_limit(dtype).ok_or_else(|| {
        reject(
            node,
            alloc::format!(
                "integer {op_type} needs an exact-integer compute type, {dtype:?} has none"
            ),
        )
    })?;
    // an initializer is decoded into words, so no initializer holds an integer past the word's
    // significand whatever element it declares
    let limit = limit.min(1_u64 << ConstantLiteral::MANTISSA_DIGITS);
    for name in &node.input {
        let past = fold.initializer_data.get(*name).is_some_and(|data| {
            data.iter()
                .any(|value| value.abs() > limit as ConstantLiteral)
        });
        if past {
            let reason = alloc::format!(
                "integer {op_type} operand {name:?} holds a value above the {limit} its compute type {dtype:?} stores exactly"
            );
            return Err(reject(node, reason));
        }
    }
    Ok(())
}

/// `Div(a, b)`: a plain [`ScalarOp::Divide`] for a float, and for a declared integer type
/// (`declared_dtype`, never the compute dtype) the quotient followed by [`ScalarOp::Trunc`],
/// ONNX's `astype(a.dtype)` toward zero, behind [`require_exact_integer_operands`].
pub(super) fn lower_div(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    fold: &FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let lhs = lookup(values, node, 0)?.clone();
    let rhs = lookup(values, node, 1)?.clone();
    let dividend = node
        .input
        .first()
        .ok_or_else(|| reject(node, "Div has no dividend".to_string()))?;
    if declared_dtype(program, values, fold, (node, dividend))?.is_float() {
        return super::lower_binary(program, values, node, ScalarOp::Divide);
    }
    require_exact_integer_operands(program, fold, node, &lhs)?;
    let out_shape = broadcast_shapes(node, &lhs.shape, &rhs.shape)?;
    let rank = out_shape.len();
    let reads = [&lhs, &rhs].map(|value| {
        (
            value.node,
            IndexMap::Affine(operand_pattern(value, &out_shape)),
        )
    });
    let quotient = build_elementwise(program, ScalarOp::Divide, alloc::vec::Vec::from(reads));
    let whole = pointwise(program, ScalarOp::Trunc, quotient, rank);
    bind_output(values, node, 0, whole, out_shape);
    Ok(())
}

/// The rounding `Mod` applies to the quotient: [`ScalarOp::Trunc`] for `fmod = 1` (the dividend's
/// sign), [`ScalarOp::Floor`] for an integer input at `fmod = 0` (the divisor's sign). The class
/// comes from the declared element type, never the compute dtype an integer is stored in.
fn mod_rounding(
    program: &[Op],
    values: &alloc::collections::BTreeMap<String, Value>,
    fold: &FoldState,
    (node, lhs): (&NodeProto<'_>, &Value),
) -> Result<ScalarOp, LowerError> {
    let dividend = node
        .input
        .first()
        .ok_or_else(|| reject(node, "Mod has no dividend".to_string()))?;
    let declared = declared_dtype(program, values, fold, (node, dividend))?;
    match (!declared.is_float(), attr_int(node, "fmod").unwrap_or(0)) {
        (true, 0) => {
            require_exact_integer_operands(program, fold, node, lhs)?;
            Ok(ScalarOp::Floor)
        }
        (true, _) => {
            require_exact_integer_operands(program, fold, node, lhs)?;
            Ok(ScalarOp::Trunc)
        }
        (false, 1) => Ok(ScalarOp::Trunc),
        (false, _) => Err(reject(
            node,
            "Mod on floating inputs requires the fmod attribute to be 1".to_string(),
        )),
    }
}

/// `Mod(a, b)`: `a - b * round(a / b)`, built from [`ScalarOp::Divide`], [`mod_rounding`]'s
/// op, [`ScalarOp::Multiply`] and [`ScalarOp::Subtract`]; `Trunc` is the C `fmod` sign rule,
/// `Floor` the integer default that takes the divisor's sign.
pub(super) fn lower_mod(
    program: &mut Vec<Op>,
    values: &mut alloc::collections::BTreeMap<String, Value>,
    fold: &FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let lhs = lookup(values, node, 0)?.clone();
    let rhs = lookup(values, node, 1)?.clone();
    let rounding = mod_rounding(program, values, fold, (node, &lhs))?;
    let out_shape = broadcast_shapes(node, &lhs.shape, &rhs.shape)?;
    let rank = out_shape.len();
    let read_lhs = (
        lhs.node,
        IndexMap::Affine(operand_pattern(&lhs, &out_shape)),
    );
    let read_rhs = (
        rhs.node,
        IndexMap::Affine(operand_pattern(&rhs, &out_shape)),
    );
    let quotient = build_elementwise(
        program,
        ScalarOp::Divide,
        alloc::vec![read_lhs.clone(), read_rhs.clone()],
    );
    let whole = pointwise(program, rounding, quotient, rank);
    let whole_read = (whole, IndexMap::Affine(identity_pattern(rank)));
    let product = build_elementwise(
        program,
        ScalarOp::Multiply,
        alloc::vec![whole_read, read_rhs],
    );
    let product_read = (product, IndexMap::Affine(identity_pattern(rank)));
    let result = build_elementwise(
        program,
        ScalarOp::Subtract,
        alloc::vec![read_lhs, product_read],
    );
    bind_output(values, node, 0, result, out_shape);
    Ok(())
}
