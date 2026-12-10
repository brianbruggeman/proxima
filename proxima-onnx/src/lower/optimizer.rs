//! `Adagrad`, `Momentum` and `Adam`: the three optimizer updates, each a
//! per-group elementwise composition over the closed vocabulary the parent
//! module teaches, so no new `Op` form or `ScalarOp` is introduced. `R` (the
//! learning rate) and `T` (the step count) are scalars; the remaining inputs
//! are tensor groups, and every output follows the input's group order.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::vec::Vec;

use super::extra::{pointwise, pointwise_constant, pointwise_pair, reject};
use super::{
    LowerError, Value, attr_float, bind_output, build_elementwise, identity_pattern,
    lookup_materialized, scalar_broadcast_pattern,
};
use crate::messages::NodeProto;
use proxima_tensor::op::ConstantLiteral;
use proxima_tensor::{IndexMap, NodeId, Op, ScalarOp};

fn constant_attribute(
    node: &NodeProto<'_>,
    name: &str,
    default: ConstantLiteral,
) -> ConstantLiteral {
    attr_float(node, name).unwrap_or(default)
}

fn group_count(node: &NodeProto<'_>, per_group: usize) -> Result<usize, LowerError> {
    let Some(tensor_inputs) = node.input.len().checked_sub(2) else {
        return Err(reject(
            node,
            format!("{} needs R and T before its tensor groups", node.op_type),
        ));
    };
    if tensor_inputs == 0 || tensor_inputs % per_group != 0 {
        return Err(reject(
            node,
            format!(
                "{} has {tensor_inputs} tensor inputs, not whole groups of {per_group}",
                node.op_type
            ),
        ));
    }
    Ok(tensor_inputs / per_group)
}

fn scalar_multiply(program: &mut Vec<Op>, scalar: NodeId, tensor: NodeId, rank: usize) -> NodeId {
    let operands = alloc::vec![
        (scalar, IndexMap::Affine(scalar_broadcast_pattern(rank))),
        (tensor, IndexMap::Affine(identity_pattern(rank))),
    ];
    build_elementwise(program, ScalarOp::Multiply, operands)
}

fn regularized_gradient(
    program: &mut Vec<Op>,
    x: NodeId,
    g: NodeId,
    coefficient: ConstantLiteral,
    rank: usize,
) -> NodeId {
    let scaled = pointwise_constant(program, ScalarOp::Multiply, x, coefficient, rank);
    pointwise_pair(program, ScalarOp::Add, scaled, g, rank)
}

/// `Adagrad(R, T, X.., G.., H..; decay_factor = 0, epsilon = 0, norm_coefficient = 0)`:
/// `r = R / (1 + T * decay_factor)`, `G_reg = norm_coefficient * X + G`,
/// `H_new = H + G_reg^2`, `X_new = X - r * G_reg / (sqrt(H_new) + epsilon)`.
pub(super) fn lower_adagrad(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let learning_rate = lookup_materialized(program, values, node, 0)?;
    let step = lookup_materialized(program, values, node, 1)?;
    let decay = constant_attribute(node, "decay_factor", 0.0);
    let coefficient = constant_attribute(node, "norm_coefficient", 0.0);
    let epsilon = constant_attribute(node, "epsilon", 0.0);

    let decayed_step = pointwise_constant(program, ScalarOp::Multiply, step.node, decay, 0);
    let divisor = pointwise_constant(program, ScalarOp::Add, decayed_step, 1.0, 0);
    let rate = pointwise_pair(program, ScalarOp::Divide, learning_rate.node, divisor, 0);
    let config = AdagradConfig {
        rate,
        coefficient,
        epsilon,
    };

    let groups = group_count(node, 3)?;
    for index in 0..groups {
        let x = lookup_materialized(program, values, node, 2 + index)?;
        let g = lookup_materialized(program, values, node, 2 + groups + index)?;
        let h = lookup_materialized(program, values, node, 2 + 2 * groups + index)?;
        let (x_new, h_new) = adagrad_group(program, &x, &g, &h, config);
        bind_output(values, node, index, x_new, x.shape);
        bind_output(values, node, groups + index, h_new, h.shape);
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct AdagradConfig {
    rate: NodeId,
    coefficient: ConstantLiteral,
    epsilon: ConstantLiteral,
}

fn adagrad_group(
    program: &mut Vec<Op>,
    x: &Value,
    g: &Value,
    h: &Value,
    config: AdagradConfig,
) -> (NodeId, NodeId) {
    let rank = x.shape.len();
    let regularized = regularized_gradient(program, x.node, g.node, config.coefficient, rank);
    let squared = pointwise_pair(program, ScalarOp::Multiply, regularized, regularized, rank);
    let h_new = pointwise_pair(program, ScalarOp::Add, h.node, squared, rank);
    let root = pointwise(program, ScalarOp::SquareRoot, h_new, rank);
    let stabilized = pointwise_constant(program, ScalarOp::Add, root, config.epsilon, rank);
    let scaled = scalar_multiply(program, config.rate, regularized, rank);
    let direction = pointwise_pair(program, ScalarOp::Divide, scaled, stabilized, rank);
    let x_new = pointwise_pair(program, ScalarOp::Subtract, x.node, direction, rank);
    (x_new, h_new)
}
