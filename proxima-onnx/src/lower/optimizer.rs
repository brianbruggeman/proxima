//! `Adagrad`, `Momentum` and `Adam`: the three optimizer updates, each a
//! per-group elementwise composition over the closed vocabulary the parent
//! module teaches, so no new `Op` form or `ScalarOp` is introduced. `R` (the
//! learning rate) and `T` (the step count) are scalars; the remaining inputs
//! are tensor groups, and every output follows the input's group order.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use super::extra::{pointwise, pointwise_constant, pointwise_pair, reject};
use super::{
    LowerError, Value, attr_float, attr_str, bind_output, build_elementwise, constant_scalar,
    identity_pattern, lookup_materialized, scalar_broadcast_pattern,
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

fn beyond_first(program: &mut Vec<Op>, step: NodeId) -> NodeId {
    pointwise_constant(program, ScalarOp::Greater, step, 0.0, 0)
}

fn scalar_select(
    program: &mut Vec<Op>,
    condition: NodeId,
    if_true: NodeId,
    if_false: NodeId,
) -> NodeId {
    let operands = alloc::vec![
        (condition, IndexMap::Affine(identity_pattern(0))),
        (if_true, IndexMap::Affine(identity_pattern(0))),
        (if_false, IndexMap::Affine(identity_pattern(0))),
    ];
    build_elementwise(program, ScalarOp::Select, operands)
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

/// `Momentum(R, T, X.., G.., V..; alpha, beta, mode = "standard", norm_coefficient = 0)`:
/// `G_reg = norm_coefficient * X + G`, `beta` applied only when `T > 0`,
/// `V_new = alpha * V + beta * G_reg`; standard mode `X_new = X - R * V_new`,
/// nesterov mode `X_new = X - R * (G_reg + alpha * V_new)`.
pub(super) fn lower_momentum(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let learning_rate = lookup_materialized(program, values, node, 0)?;
    let step = lookup_materialized(program, values, node, 1)?;
    let coefficient = constant_attribute(node, "norm_coefficient", 0.0);
    let alpha = constant_attribute(node, "alpha", 0.9);
    let beta = constant_attribute(node, "beta", 0.1);
    let nesterov = match attr_str(node, "mode").unwrap_or(b"standard") {
        b"standard" => false,
        b"nesterov" => true,
        other => {
            let mode = String::from_utf8_lossy(other);
            return Err(reject(
                node,
                format!("Momentum mode {mode:?} is neither standard nor nesterov"),
            ));
        }
    };

    let condition = beyond_first(program, step.node);
    let beta_node = constant_scalar(program, beta);
    let one_node = constant_scalar(program, 1.0);
    let beta_effective = scalar_select(program, condition, beta_node, one_node);
    let config = MomentumConfig {
        rate: learning_rate.node,
        beta_effective,
        coefficient,
        alpha,
        nesterov,
    };

    let groups = group_count(node, 3)?;
    for index in 0..groups {
        let x = lookup_materialized(program, values, node, 2 + index)?;
        let g = lookup_materialized(program, values, node, 2 + groups + index)?;
        let v = lookup_materialized(program, values, node, 2 + 2 * groups + index)?;
        let (x_new, v_new) = momentum_group(program, &x, &g, &v, config);
        bind_output(values, node, index, x_new, x.shape);
        bind_output(values, node, groups + index, v_new, v.shape);
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct MomentumConfig {
    rate: NodeId,
    beta_effective: NodeId,
    coefficient: ConstantLiteral,
    alpha: ConstantLiteral,
    nesterov: bool,
}

fn momentum_group(
    program: &mut Vec<Op>,
    x: &Value,
    g: &Value,
    v: &Value,
    config: MomentumConfig,
) -> (NodeId, NodeId) {
    let rank = x.shape.len();
    let regularized = regularized_gradient(program, x.node, g.node, config.coefficient, rank);
    let alpha_v = pointwise_constant(program, ScalarOp::Multiply, v.node, config.alpha, rank);
    let beta_g = scalar_multiply(program, config.beta_effective, regularized, rank);
    let v_new = pointwise_pair(program, ScalarOp::Add, alpha_v, beta_g, rank);
    let x_new = if config.nesterov {
        let alpha_v_new =
            pointwise_constant(program, ScalarOp::Multiply, v_new, config.alpha, rank);
        let combined = pointwise_pair(program, ScalarOp::Add, regularized, alpha_v_new, rank);
        let scaled = scalar_multiply(program, config.rate, combined, rank);
        pointwise_pair(program, ScalarOp::Subtract, x.node, scaled, rank)
    } else {
        let scaled = scalar_multiply(program, config.rate, v_new, rank);
        pointwise_pair(program, ScalarOp::Subtract, x.node, scaled, rank)
    };
    (x_new, v_new)
}

/// `Adam(R, T, X.., G.., V.., H..; alpha = 0.9, beta = 0.999, epsilon = 0,
/// norm_coefficient = 0, norm_coefficient_post = 0)`: `G_reg = norm_coefficient * X + G`,
/// `V_new = alpha * V + (1 - alpha) * G_reg`, `H_new = beta * H + (1 - beta) * G_reg^2`,
/// `R_adjusted = R * sqrt(1 - beta^T) / (1 - alpha^T)` when `T > 0` else `R`, with
/// `alpha^T = exp(T * ln(alpha))` and `ln(alpha)` folded at lower time,
/// `X_new = X - R_adjusted * V_new / (sqrt(H_new) + epsilon)`,
/// `X_final = (1 - norm_coefficient_post) * X_new`.
pub(super) fn lower_adam(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let learning_rate = lookup_materialized(program, values, node, 0)?;
    let step = lookup_materialized(program, values, node, 1)?;
    let coefficient = constant_attribute(node, "norm_coefficient", 0.0);
    let post = constant_attribute(node, "norm_coefficient_post", 0.0);
    let alpha = constant_attribute(node, "alpha", 0.9);
    let beta = constant_attribute(node, "beta", 0.999);
    let epsilon = constant_attribute(node, "epsilon", 0.0);

    let rate = adam_rate(program, learning_rate.node, step.node, alpha, beta);
    let config = AdamConfig {
        rate,
        coefficient,
        alpha,
        beta,
        epsilon,
        post,
    };

    let groups = group_count(node, 4)?;
    for index in 0..groups {
        let x = lookup_materialized(program, values, node, 2 + index)?;
        let g = lookup_materialized(program, values, node, 2 + groups + index)?;
        let v = lookup_materialized(program, values, node, 2 + 2 * groups + index)?;
        let h = lookup_materialized(program, values, node, 2 + 3 * groups + index)?;
        let (x_new, v_new, h_new) = adam_group(program, &x, &g, &v, &h, config);
        bind_output(values, node, index, x_new, x.shape);
        bind_output(values, node, groups + index, v_new, v.shape);
        bind_output(values, node, 2 * groups + index, h_new, h.shape);
    }
    Ok(())
}

fn adam_rate(
    program: &mut Vec<Op>,
    learning_rate: NodeId,
    step: NodeId,
    alpha: ConstantLiteral,
    beta: ConstantLiteral,
) -> NodeId {
    let ln_alpha = constant_scalar(program, alpha.ln());
    let ln_beta = constant_scalar(program, beta.ln());
    let t_ln_alpha = pointwise_pair(program, ScalarOp::Multiply, step, ln_alpha, 0);
    let t_ln_beta = pointwise_pair(program, ScalarOp::Multiply, step, ln_beta, 0);
    let alpha_pow = pointwise(program, ScalarOp::Exponential, t_ln_alpha, 0);
    let beta_pow = pointwise(program, ScalarOp::Exponential, t_ln_beta, 0);
    let one = constant_scalar(program, 1.0);
    let one_minus_alpha = pointwise_pair(program, ScalarOp::Subtract, one, alpha_pow, 0);
    let one_minus_beta = pointwise_pair(program, ScalarOp::Subtract, one, beta_pow, 0);
    let root = pointwise(program, ScalarOp::SquareRoot, one_minus_beta, 0);
    let numerator = pointwise_pair(program, ScalarOp::Multiply, learning_rate, root, 0);
    let corrected = pointwise_pair(program, ScalarOp::Divide, numerator, one_minus_alpha, 0);
    let condition = beyond_first(program, step);
    scalar_select(program, condition, corrected, learning_rate)
}

#[derive(Clone, Copy)]
struct AdamConfig {
    rate: NodeId,
    coefficient: ConstantLiteral,
    alpha: ConstantLiteral,
    beta: ConstantLiteral,
    epsilon: ConstantLiteral,
    post: ConstantLiteral,
}

fn adam_group(
    program: &mut Vec<Op>,
    x: &Value,
    g: &Value,
    v: &Value,
    h: &Value,
    config: AdamConfig,
) -> (NodeId, NodeId, NodeId) {
    let rank = x.shape.len();
    let regularized = regularized_gradient(program, x.node, g.node, config.coefficient, rank);
    let alpha_v = pointwise_constant(program, ScalarOp::Multiply, v.node, config.alpha, rank);
    let alpha_g = pointwise_constant(
        program,
        ScalarOp::Multiply,
        regularized,
        1.0 - config.alpha,
        rank,
    );
    let v_new = pointwise_pair(program, ScalarOp::Add, alpha_v, alpha_g, rank);
    let beta_h = pointwise_constant(program, ScalarOp::Multiply, h.node, config.beta, rank);
    let squared = pointwise_pair(program, ScalarOp::Multiply, regularized, regularized, rank);
    let beta_g2 = pointwise_constant(
        program,
        ScalarOp::Multiply,
        squared,
        1.0 - config.beta,
        rank,
    );
    let h_new = pointwise_pair(program, ScalarOp::Add, beta_h, beta_g2, rank);
    let root = pointwise(program, ScalarOp::SquareRoot, h_new, rank);
    let stabilized = pointwise_constant(program, ScalarOp::Add, root, config.epsilon, rank);
    let direction = pointwise_pair(program, ScalarOp::Divide, v_new, stabilized, rank);
    let scaled = scalar_multiply(program, config.rate, direction, rank);
    let x_new = pointwise_pair(program, ScalarOp::Subtract, x.node, scaled, rank);
    let x_final = pointwise_constant(program, ScalarOp::Multiply, x_new, 1.0 - config.post, rank);
    (x_final, v_new, h_new)
}
