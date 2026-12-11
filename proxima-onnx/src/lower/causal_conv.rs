//! `CausalConvWithState` (opset 27): the schema's own function body, built
//! from the node's inputs and `activation` the way its context-dependent
//! builder does, and lowered through [`super::function::lower_body`] -- left
//! pad with `past_state` (or zeros), a depthwise `Conv`, an optional SiLU, and
//! a `Slice` of the last `k - 1` padded positions as `present_state`.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use proxima_tensor::Op;

use super::extra::reject;
use super::function::{BodyStep, lower_body};
use super::{FoldState, LowerError, Value, attr_str, lookup, optional_input};
use crate::messages::NodeProto;

/// `CausalConvWithState(input, weight, bias?, past_state?)` into
/// `(output, present_state)`.
pub(super) fn lower_causal_conv_with_state(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let channels = lookup(values, node, 1)?.shape.first().copied().unwrap_or(0);
    let body = body_steps(node, channels as i64)?;
    lower_body(program, values, fold, &body)
}

fn body_steps(node: &NodeProto<'_>, channels: i64) -> Result<Vec<BodyStep>, LowerError> {
    let silu = wants_silu(node)?;
    let scope = node.output.first().copied().unwrap_or(node.name);
    let name = |local: &str| format!("{scope}/{local}");
    let output = node.output.first().copied().unwrap_or("").to_string();
    let present = node.output.get(1).copied().unwrap_or("").to_string();
    let mut steps = kernel_steps(node, &name);
    steps.extend(padded_steps(node, &name));
    steps.push(conv_step(node, &name, channels));
    steps.extend(activation_steps(&name, &output, silu));
    steps.extend(present_steps(&name, &present));
    Ok(steps)
}

fn wants_silu(node: &NodeProto<'_>) -> Result<bool, LowerError> {
    match attr_str(node, "activation").unwrap_or(b"none") {
        b"silu" | b"swish" => Ok(true),
        b"none" => Ok(false),
        other => Err(reject(
            node,
            format!(
                "CausalConvWithState activation {:?} must be none, silu or swish",
                String::from_utf8_lossy(other)
            ),
        )),
    }
}

fn kernel_steps(node: &NodeProto<'_>, name: &dyn Fn(&str) -> String) -> Vec<BodyStep> {
    let (one, size, km1) = (name("One1D"), name("KernelSize"), name("Km1"));
    let weight = node.input.get(1).copied().unwrap_or("");
    alloc::vec![
        BodyStep::ints_constant(&one, &[1]),
        BodyStep::new("Shape", &[weight], &[&size])
            .int("start", 2)
            .int("end", 3),
        BodyStep::new("Sub", &[&size, &one], &[&km1]),
    ]
}

fn padded_steps(node: &NodeProto<'_>, name: &dyn Fn(&str) -> String) -> Vec<BodyStep> {
    let input = node.input.first().copied().unwrap_or("");
    let (padded, km1) = (name("PaddedInput"), name("Km1"));
    if let Some(past) = optional_input(node, 3) {
        return alloc::vec![BodyStep::new("Concat", &[past, input], &[&padded]).int("axis", 2)];
    }
    let (batch, channel, shape) = (name("BatchDim"), name("ChannelDim"), name("ZeroPadShape"));
    let (zeros, cast) = (name("ZeroPad"), name("ZeroPadCast"));
    alloc::vec![
        BodyStep::new("Shape", &[input], &[&batch])
            .int("start", 0)
            .int("end", 1),
        BodyStep::new("Shape", &[input], &[&channel])
            .int("start", 1)
            .int("end", 2),
        BodyStep::new("Concat", &[&batch, &channel, &km1], &[&shape]).int("axis", 0),
        BodyStep::new("ConstantOfShape", &[&shape], &[&zeros]),
        BodyStep::new("CastLike", &[&zeros, input], &[&cast]),
        BodyStep::new("Concat", &[&cast, input], &[&padded]).int("axis", 2),
    ]
}

fn conv_step(node: &NodeProto<'_>, name: &dyn Fn(&str) -> String, channels: i64) -> BodyStep {
    let (padded, conv) = (name("PaddedInput"), name("ConvOut"));
    let weight = node.input.get(1).copied().unwrap_or("");
    let mut operands = alloc::vec![padded.as_str(), weight];
    if let Some(bias) = optional_input(node, 2) {
        operands.push(bias);
    }
    BodyStep::new("Conv", &operands, &[&conv]).int("group", channels)
}

// silu runs in the float the reference upcasts to, then casts back to the conv's own type
fn activation_steps(name: &dyn Fn(&str) -> String, output: &str, silu: bool) -> Vec<BodyStep> {
    let conv = name("ConvOut");
    if !silu {
        return alloc::vec![BodyStep::new("Identity", &[&conv], &[output])];
    }
    let (wide, sigmoid, product) = (
        name("ConvOutFloat"),
        name("ConvSigmoid"),
        name("MulOutFloat"),
    );
    alloc::vec![
        BodyStep::new("Cast", &[&conv], &[&wide]).int("to", 1),
        BodyStep::new("Sigmoid", &[&wide], &[&sigmoid]),
        BodyStep::new("Mul", &[&wide, &sigmoid], &[&product]),
        BodyStep::new("CastLike", &[&product, &conv], &[output]),
    ]
}

// PaddedInput[:, :, L : L + (k - 1)]; computed from the padded length so k = 1 gives an empty slice
fn present_steps(name: &dyn Fn(&str) -> String, present: &str) -> Vec<BodyStep> {
    let (padded, length, start, axes) = (
        name("PaddedInput"),
        name("PadLen"),
        name("StartIdx"),
        name("SliceAxes"),
    );
    let present = if present.is_empty() {
        name("present_state")
    } else {
        String::from(present)
    };
    alloc::vec![
        BodyStep::new("Shape", &[&padded], &[&length])
            .int("start", 2)
            .int("end", 3),
        BodyStep::new("Sub", &[&length, &name("Km1")], &[&start]),
        BodyStep::ints_constant(&axes, &[2]),
        BodyStep::new("Slice", &[&padded, &start, &length, &axes], &[&present]),
    ]
}
