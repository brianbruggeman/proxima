//! `QLinearConv(x, x_scale, x_zero_point, w, w_scale, w_zero_point, y_scale,
//! y_zero_point, B?)` (opset 10) as its function body over
//! [`super::function::lower_body`], in the order of `op_qlinear_conv.py`: the
//! operands shifted by their zero points and convolved as `ConvInteger` does,
//! the optional int32 bias added to that integer sum, then
//! `res * (x_scale * w_scale / y_scale) + y_zero_point` clipped to the output
//! type's range and rounded half to even ([`super::requantize`]). A
//! per-output-channel `w_scale` is read as `[1, M, 1, 1]`, as the reference
//! expands it. The bound on the sum is the one `ConvInteger` refuses past,
//! widened by the largest magnitude of a lower-time-constant bias; a bias that
//! is not a lower-time constant is refused, its range being unknown.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use proxima_tensor::Op;
use proxima_tensor::op::ConstantLiteral;

use super::conv_integer::{channel_shape, conv_step, require_notset_auto_pad, shifted_operand};
use super::extra::reject;
use super::function::{BodyStep, lower_body};
use super::matmul_integer::{COMPUTE_ELEMENT_ID, require_eight_bit, require_exact_sum_with};
use super::requantize::{Saturate, requantize_steps, require_scalar_scale};
use super::{FoldState, LowerError, Value, folded_array, lookup, optional_input};
use crate::messages::NodeProto;

const WEIGHT_RANK: usize = 4;

/// `QLinearConv` into an output of `y_zero_point`'s element type.
pub(super) fn lower_qlinear_conv(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    require_notset_auto_pad(node)?;
    for index in [0, 3] {
        require_eight_bit(program, values, fold, (node, index))?;
    }
    for index in [1, 6] {
        require_scalar_scale(values, node, index)?;
    }
    let weight_shape = lookup(values, node, 3)?.shape.clone();
    let terms = weight_shape
        .iter()
        .skip(1)
        .try_fold(1u64, |total, &extent| total.checked_mul(extent));
    require_exact_sum_with(node, terms, bias_bound(values, fold, node, &weight_shape)?)?;
    let scale_shape = channel_scale_shape(values, node, &weight_shape)?;
    let steps = body_steps(values, node, &weight_shape, scale_shape.as_deref(), fold)?;
    lower_body(program, values, fold, &steps)
}

// the int32 bias joins the integer sum, so its largest magnitude widens the exact-sum bound; a
// bias that is not a lower-time constant has no range to bound
fn bias_bound(
    values: &BTreeMap<String, Value>,
    fold: &FoldState,
    node: &NodeProto<'_>,
    weight_shape: &[u64],
) -> Result<u64, LowerError> {
    let Some(name) = optional_input(node, 8) else {
        return Ok(0);
    };
    let bias = lookup(values, node, 8)?;
    if weight_shape.first().map(core::slice::from_ref) != Some(bias.shape.as_slice()) {
        let reason = format!(
            "QLinearConv bias shape {:?} is not one per output channel of {weight_shape:?}",
            bias.shape
        );
        return Err(reject(node, reason));
    }
    let elements = folded_array(fold, name).ok_or_else(|| {
        let reason = format!(
            "QLinearConv bias {name:?} is not a lower-time constant, so its range is unknown at lower time"
        );
        reject(node, reason)
    })?;
    let largest = elements
        .iter()
        .map(|element| element.abs())
        .fold(ConstantLiteral::default(), ConstantLiteral::max);
    Ok(largest.ceil() as u64)
}

// `[1, M, 1, 1]` for a per-output-channel `w_scale`, none for a one-element one
fn channel_scale_shape(
    values: &BTreeMap<String, Value>,
    node: &NodeProto<'_>,
    weight_shape: &[u64],
) -> Result<Option<Vec<i64>>, LowerError> {
    let scale = lookup(values, node, 4)?;
    if scale.shape.iter().product::<u64>() == 1 {
        return Ok(None);
    }
    match (scale.shape.as_slice(), weight_shape.len()) {
        (&[channels], WEIGHT_RANK) if weight_shape.first() == Some(&channels) => {
            Ok(Some(alloc::vec![1, channels as i64, 1, 1]))
        }
        (other, rank) => Err(reject(
            node,
            format!(
                "QLinearConv w_scale shape {other:?} is neither one element nor one per output channel of a rank {rank} weight {weight_shape:?}"
            ),
        )),
    }
}

// the name of the integer sum: the convolution, plus the bias read as `[1, M, 1, ..]` when there is one
fn biased_sum(
    name: &dyn Fn(&str) -> String,
    node: &NodeProto<'_>,
    weight_shape: &[u64],
    steps: &mut Vec<BodyStep>,
) -> String {
    let Some(bias) = optional_input(node, 8) else {
        return name("ConvOut");
    };
    let mut shape = alloc::vec![1; weight_shape.len()];
    if let (Some(slot), Some(&channels)) = (shape.get_mut(1), weight_shape.first()) {
        *slot = channels as i64;
    }
    let (cast, shape_name, shaped, sum) = (
        name("BiasCast"),
        name("BiasShape"),
        name("BiasShaped"),
        name("ConvBiased"),
    );
    steps.push(BodyStep::new("Cast", &[bias], &[&cast]).int("to", COMPUTE_ELEMENT_ID));
    steps.push(BodyStep::ints_constant(&shape_name, &shape));
    steps.push(BodyStep::new("Reshape", &[&cast, &shape_name], &[&shaped]));
    steps.push(BodyStep::new("Add", &[&name("ConvOut"), &shaped], &[&sum]));
    sum
}

fn body_steps(
    values: &BTreeMap<String, Value>,
    node: &NodeProto<'_>,
    weight_shape: &[u64],
    scale_shape: Option<&[i64]>,
    fold: &FoldState,
) -> Result<Vec<BodyStep>, LowerError> {
    let scope = node.output.first().copied().unwrap_or(node.name);
    let name = |local: &str| format!("{scope}/{local}");
    let input = |index: usize| node.input.get(index).copied().unwrap_or("");
    let output = node.output.first().copied().unwrap_or("");
    let channel = channel_shape(values, node, weight_shape, 5)?;
    let mut steps = shifted_operand(&name, "Input", input(0), optional_input(node, 2), None);
    steps.extend(shifted_operand(
        &name,
        "Weight",
        input(3),
        optional_input(node, 5),
        Some(channel.as_slice()),
    ));
    let conv_out = name("ConvOut");
    steps.push(conv_step(
        node,
        &name("ShiftedInput"),
        &name("ShiftedWeight"),
        &conv_out,
    ));
    let sum = biased_sum(&name, node, weight_shape, &mut steps);
    let tail = requantize_steps(
        fold,
        node,
        (scope, &sum, output),
        (scale_shape, Saturate::BeforeRound),
    )?;
    steps.extend(tail);
    Ok(steps)
}
