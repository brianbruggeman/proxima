use super::*;

/// The CPU packed-dot schedule for `op` under `executes`: `Some` only when the device
/// reads packed operands by decoding them on the host and `op` is a two-operand packed
/// `Reduce` fold with exactly one packed operand. The activation staging stays
/// undecided (`None`); the fused-decode choice is the device's [`Form::FusedDecodeDot`]
/// grant, read here once so the evaluator never re-reads it.
#[must_use]
pub fn packed_dot_schedule(op: &BoundOp, executes: &Executes) -> Option<PackedDotSchedule> {
    if !executes.forms.contains(Form::DecodedOperands) {
        return None;
    }
    let BoundOpKind::Reduce {
        keep: Keep::Reduce, ..
    } = &op.kind
    else {
        return None;
    };
    let packed_operands = op
        .operand_formats()
        .filter(|format| format.is_some())
        .count();
    (op.operands().len() == 2 && packed_operands == 1).then_some(PackedDotSchedule {
        activation: None,
        fused_decode: executes.forms.contains(Form::FusedDecodeDot),
    })
}
