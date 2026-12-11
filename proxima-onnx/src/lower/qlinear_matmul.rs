//! `QLinearMatMul(a, a_scale, a_zero_point, b, b_scale, b_zero_point, y_scale,
//! y_zero_point)` (opset 10) as its function body over
//! [`super::function::lower_body`], in the order of `op_qlinear_matmul.py`: the
//! operands shifted by their zero points and contracted as `MatMulInteger` does,
//! `C * (a_scale * b_scale / y_scale) + y_zero_point` rounded half to even, then
//! saturated to `y_zero_point`'s type ([`super::requantize`]). The bound on `C`
//! is the one `MatMulInteger` refuses past.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use proxima_tensor::Op;

use super::function::{BodyStep, lower_body};
use super::matmul_integer::{Role, require_eight_bit, require_exact_sum, shifted_operand};
use super::requantize::{Saturate, requantize_steps, require_scalar_scale};
use super::{FoldState, LowerError, Value, lookup};
use crate::messages::NodeProto;

/// `QLinearMatMul` into an output of `y_zero_point`'s element type.
pub(super) fn lower_qlinear_matmul(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    for index in [0, 3] {
        require_eight_bit(program, values, fold, (node, index))?;
    }
    for index in [1, 4, 6] {
        require_scalar_scale(values, node, index)?;
    }
    require_exact_sum(node, lookup(values, node, 0)?.shape.last().copied())?;
    let scope = node.output.first().copied().unwrap_or(node.name);
    let output = node.output.first().copied().unwrap_or("");
    let mut steps = shifted_operand(values, node, scope, (Role::Left, 0, 2))?;
    steps.extend(shifted_operand(values, node, scope, (Role::Right, 3, 5))?);
    let (left, right) = (Role::Left.shifted(scope), Role::Right.shifted(scope));
    let product = format!("{scope}/Product");
    steps.push(BodyStep::new("MatMul", &[&left, &right], &[&product]));
    let tail = requantize_steps(
        fold,
        node,
        (scope, &product, output),
        (None, Saturate::AfterRound),
    )?;
    steps.extend(tail);
    lower_body(program, values, fold, &steps)
}
