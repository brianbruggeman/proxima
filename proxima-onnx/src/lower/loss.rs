//! `NegativeLogLikelihoodLoss`: a class pick over the input's class axis, an
//! optional per-class weight, an `ignore_index` mask and a reduction, all built
//! from the read-side vocabulary the parent module teaches -- two
//! [`IndexMap::Computed`] gathers (the same [`computed_read`] `GatherElements`
//! uses), `Select` over `Equal`, and a `Reduce(+)` -- so no new `Op` form or
//! `ScalarOp` is introduced. `ignore_index` is carried on the weight read, not
//! a second mask consumer: the weight vector gets a trailing zero and the
//! ignored positions clamp to it, so the target stays reachable only through
//! the two index gathers and `cpu::reject_non_float32`'s index-subgraph
//! exemption still covers it.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use super::extra::{pointwise, pointwise_constant, pointwise_pair, reject};
use super::{
    LowerError, Value, as_index, attr_int, attr_str, bind_output, build_elementwise,
    build_elementwise_dtype, build_reduce, computed_read, concat_pair, constant_scalar,
    dtype_or_error, gather_index_operand, identity_pattern, logsoftmax_along, lookup_materialized,
    ones_of_shape, optional_input, plain_value, scalar_broadcast_pattern,
};
use crate::messages::NodeProto;
use proxima_numeric::DType;
use proxima_tensor::op::ConstantLiteral;
use proxima_tensor::{Extent, IndexMap, NodeId, Op, ReduceInit, ScalarOp, append, projection};

#[derive(Clone, Copy, PartialEq)]
enum Reduction {
    None,
    Sum,
    Mean,
}

fn reduction(node: &NodeProto<'_>) -> Result<Reduction, LowerError> {
    match attr_str(node, "reduction").unwrap_or(b"mean") {
        b"none" => Ok(Reduction::None),
        b"sum" => Ok(Reduction::Sum),
        b"mean" => Ok(Reduction::Mean),
        other => {
            let mode = String::from_utf8_lossy(other);
            let reason =
                format!("NegativeLogLikelihoodLoss reduction {mode:?} is not none, sum or mean");
            Err(reject(node, reason))
        }
    }
}

fn check_shapes(
    node: &NodeProto<'_>,
    input: &Value,
    target: &Value,
    weight: Option<&Value>,
) -> Result<(), LowerError> {
    let shape = &input.shape;
    let expected: Vec<u64> = shape
        .iter()
        .enumerate()
        .filter(|&(axis, _)| axis != 1)
        .map(|(_, &extent)| extent)
        .collect();
    if shape.len() < 2 || target.shape != expected {
        let reason = format!(
            "NegativeLogLikelihoodLoss target shape {:?} does not match input shape {shape:?} without its class axis",
            target.shape
        );
        return Err(reject(node, reason));
    }
    match weight {
        Some(found) if found.shape != [shape[1]] => {
            let reason = format!(
                "NegativeLogLikelihoodLoss weight shape {:?} is not [{}]",
                found.shape, shape[1]
            );
            Err(reject(node, reason))
        }
        _ => Ok(()),
    }
}

// `target == ignore_index` as a 0/1 mask, read only by the clamp selects below so the int
// target never feeds arithmetic outside the index subgraph
fn ignored_mask(program: &mut Vec<Op>, target: NodeId, ignore: i64, rank: usize) -> NodeId {
    let sentinel = constant_scalar(program, ignore as ConstantLiteral);
    build_elementwise(
        program,
        ScalarOp::Equal,
        alloc::vec![
            (target, IndexMap::Affine(identity_pattern(rank))),
            (sentinel, IndexMap::Affine(scalar_broadcast_pattern(rank))),
        ],
    )
}

// `Select(mask, clamp, target)` in the target's own dtype: an ignored position reads `clamp`
// (class 0 for the score, one past the last class for the padded weight) and is never read
// as an out-of-range index
fn clamp_index(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    target: &Value,
    mask: NodeId,
    clamp: u64,
) -> Result<NodeId, LowerError> {
    let rank = target.shape.len();
    let dtype = dtype_or_error(program, target.node, node)?;
    let clamped = constant_scalar(program, clamp as ConstantLiteral);
    let operands = alloc::vec![
        (mask, IndexMap::Affine(identity_pattern(rank))),
        (clamped, IndexMap::Affine(scalar_broadcast_pattern(rank))),
        (target.node, IndexMap::Affine(identity_pattern(rank))),
    ];
    Ok(build_elementwise_dtype(
        program,
        dtype,
        ScalarOp::Select,
        operands,
    ))
}

// without `ignore_index` the target is the gather index itself, negative positions wrapped
// like every other gather's indices
fn gathered_index(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    target: &Value,
    class_count: u64,
) -> Result<NodeId, LowerError> {
    let rank = target.shape.len();
    let dtype = dtype_or_error(program, target.node, node)?;
    let wrapped = gather_index_operand(program, target.node, dtype, (rank, class_count));
    Ok(as_index(program, wrapped, rank))
}

// the weight vector with a trailing zero: an ignored position's clamp reads that zero, so it
// contributes no loss and no mean denominator without consuming the mask a second time
fn padded_weight(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    weight: Option<&Value>,
    class_count: u64,
    dtype: DType,
) -> Result<Value, LowerError> {
    let base = match weight {
        Some(found) => found.clone(),
        None => plain_value(
            ones_of_shape(program, dtype, &[class_count]),
            alloc::vec![class_count],
        ),
    };
    let zero = append(
        program,
        Op::Constant {
            dtype,
            shape: alloc::vec![Extent::Static(1)],
            value: 0.0,
        },
    );
    concat_pair(program, node, &base, &plain_value(zero, alloc::vec![1]), 0)
}

fn total(program: &mut Vec<Op>, source: NodeId, rank: usize) -> NodeId {
    build_reduce(
        program,
        ScalarOp::Add,
        ReduceInit::Zero,
        source,
        identity_pattern(rank),
        projection(rank as u16, &[]),
        None,
    )
}

fn mean_of(program: &mut Vec<Op>, loss: NodeId, applied: Option<NodeId>, shape: &[u64]) -> NodeId {
    let rank = shape.len();
    let numerator = total(program, loss, rank);
    match applied {
        Some(weights) => {
            let denominator = total(program, weights, rank);
            pointwise_pair(program, ScalarOp::Divide, numerator, denominator, 0)
        }
        None => {
            let count: u64 = shape.iter().product();
            pointwise_constant(program, ScalarOp::Divide, numerator, count as _, 0)
        }
    }
}

/// `NegativeLogLikelihoodLoss(input, target, weight?; ignore_index?, reduction = mean)`:
/// `loss[n, d..] = -input[n, target[n, d..], d..] * weight[target[n, d..]]`.
/// The class pick is one [`computed_read`] over the class axis, the weight pick another over
/// the class-indexed weight, `ignore_index` positions clamp to class 0 for the score and to
/// the padded weight's trailing zero for the weight, and `sum` / `mean` are `Reduce(+)` to a
/// scalar, `mean` dividing by the sum of the applied weights.
pub(super) fn lower_nllloss(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let input = lookup_materialized(program, values, node, 0)?;
    let target = lookup_materialized(program, values, node, 1)?;
    let weight = match optional_input(node, 2) {
        Some(_) => Some(lookup_materialized(program, values, node, 2)?),
        None => None,
    };
    let (result, shape) = lower_nll_core(program, node, &input, &target, weight.as_ref())?;
    bind_output(values, node, 0, result, shape);
    Ok(())
}

// the NLL body over an already-materialized `input` (log-probabilities for
// SoftmaxCrossEntropyLoss, raw class scores for NegativeLogLikelihoodLoss),
// returning the reduced loss and its shape rather than binding, so both ops share it
fn lower_nll_core(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    input: &Value,
    target: &Value,
    weight: Option<&Value>,
) -> Result<(NodeId, Vec<u64>), LowerError> {
    check_shapes(node, input, target, weight)?;
    let reduce = reduction(node)?;
    let rank = target.shape.len();
    let positions: Vec<u16> = (0..rank as u16).collect();
    let class_count = input.shape[1];

    let (picked, applied) = match attr_int(node, "ignore_index") {
        Some(ignore) => {
            let mask = ignored_mask(program, target.node, ignore, rank);
            let class_index = clamp_index(program, node, target, mask, 0)?;
            let weight_index = clamp_index(program, node, target, mask, class_count)?;
            let picked = computed_read(
                program,
                input.node,
                (rank + 1, 1),
                class_index,
                (&positions, 0),
            );
            let weight_dtype = match weight {
                Some(found) => dtype_or_error(program, found.node, node)?,
                None => dtype_or_error(program, input.node, node)?,
            };
            let padded = padded_weight(program, node, weight, class_count, weight_dtype)?;
            let applied = computed_read(
                program,
                padded.node,
                (1, 0),
                weight_index,
                (&positions, rank),
            );
            (picked, Some(applied))
        }
        None => {
            let index = gathered_index(program, node, target, class_count)?;
            let picked = computed_read(program, input.node, (rank + 1, 1), index, (&positions, 0));
            let applied = weight
                .map(|found| computed_read(program, found.node, (1, 0), index, (&positions, rank)));
            (picked, applied)
        }
    };

    let negated = pointwise(program, ScalarOp::Negate, picked, rank);
    let loss = match applied {
        Some(weights) => pointwise_pair(program, ScalarOp::Multiply, negated, weights, rank),
        None => negated,
    };
    let (result, shape) = match reduce {
        Reduction::None => (loss, target.shape.clone()),
        Reduction::Sum => (total(program, loss, rank), Vec::new()),
        Reduction::Mean => (mean_of(program, loss, applied, &target.shape), Vec::new()),
    };
    Ok((result, shape))
}

/// `SoftmaxCrossEntropyLoss(scores, target, weight?; ignore_index?, reduction = mean)`:
/// `log_prob = LogSoftmax(scores, axis 1)`, then the NLL body over `log_prob` with the
/// same weight, `ignore_index` and reduction; the optional second output is `log_prob`
/// at the scores' shape. It composes the two shared lowerings -- `logsoftmax_along`
/// along axis 1 and `lower_nll_core` -- rather than writing a second NLL.
pub(super) fn lower_sce(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let scores = lookup_materialized(program, values, node, 0)?;
    let target = lookup_materialized(program, values, node, 1)?;
    let weight = match optional_input(node, 2) {
        Some(_) => Some(lookup_materialized(program, values, node, 2)?),
        None => None,
    };
    let log_prob = logsoftmax_along(program, node, &scores, 1)?;
    let log_prob_value = plain_value(log_prob, scores.shape.clone());
    let (result, shape) = lower_nll_core(program, node, &log_prob_value, &target, weight.as_ref())?;
    bind_output(values, node, 0, result, shape);
    bind_output(values, node, 1, log_prob, scores.shape);
    Ok(())
}
