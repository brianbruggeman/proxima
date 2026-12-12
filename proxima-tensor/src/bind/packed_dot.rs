use super::*;

/// The CPU packed-dot schedule for `op` under `executes` and `policy`: `Some` only when the
/// device reads packed operands by decoding them on the host and `op` is a two-operand packed
/// `Reduce` fold with exactly one packed operand. `activation` is the format the device's
/// [`Executes::activation_dot_by_layout`] row for the weight's layout quantizes the activation
/// to, written only when `policy` admits [`NumericRewrite::ActivationQuantization`]; the
/// fused-decode choice is the device's [`Form::FusedDecodeDot`] grant, read here once so the
/// evaluator never re-reads it.
#[must_use]
pub fn packed_dot_schedule(
    op: &BoundOp,
    policy: NumericPolicy,
    executes: &Executes,
) -> Option<PackedDotSchedule> {
    if !executes.forms.contains(Form::DecodedOperands) {
        return None;
    }
    let BoundOpKind::Reduce {
        keep: Keep::Reduce, ..
    } = &op.kind
    else {
        return None;
    };
    let mut packed = op.operand_formats().flatten();
    let weight = packed.next()?;
    if packed.next().is_some() || op.operands().len() != 2 {
        return None;
    }
    Some(PackedDotSchedule {
        activation: activation_format(weight, policy, executes),
        fused_decode: executes.forms.contains(Form::FusedDecodeDot),
    })
}

fn activation_format(
    weight: NumericFormat,
    policy: NumericPolicy,
    executes: &Executes,
) -> Option<NumericFormat> {
    admit(policy, NumericRewrite::ActivationQuantization).ok()?;
    let layout = weight.block_layout()?;
    executes
        .activation_dot_by_layout
        .iter()
        .find(|(weight_layout, _)| *weight_layout == layout)
        .map(|(_, activation)| NumericFormat::Block(*activation))
}
