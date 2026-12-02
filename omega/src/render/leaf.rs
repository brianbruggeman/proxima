//! The leaf kernels every backend spells: one thread per element, no operand buffers.
//!
//! Teaching pointer: [`BoundOpKind::Iota`] writes its own grid coordinate and
//! [`BoundOpKind::Constant`] writes one literal; both are the kernel head
//! [`super::reduce_serial`] spells, a guard, one store and the dialect's end
//! (`docs/omega/08-the-ir.md`, section 6).

use alloc::format;
use alloc::string::String;
use core::fmt::Debug;

use proxima_tensor::{BoundOp, BoundOpKind};

use super::dialect::Dialect;
use super::reduce::kernel_head;
use super::refusal::Refusal;

/// `value`, a float, as a literal in `dialect`: its shortest round-trip decimal when finite, else
/// the dialect's spelling of NaN or of the infinity of its sign. Rust's `Debug` for a float prints
/// exactly `NaN`, `inf` and `-inf` for the three values no decimal spells.
#[must_use]
pub fn float_text<D: Dialect>(dialect: &D, value: impl Debug) -> String {
    let text = format!("{value:?}");
    match text.as_str() {
        "NaN" => dialect.non_finite_literal(true, false),
        "inf" => dialect.non_finite_literal(false, false),
        "-inf" => dialect.non_finite_literal(false, true),
        digits => dialect.float_literal(digits),
    }
}

/// The kernel of an [`BoundOpKind::Iota`] or [`BoundOpKind::Constant`] op from its uniforms struct
/// to its closing brace, in `dialect`, writing elements of `element_type`. Whatever precedes the
/// uniforms (includes, helper functions) is the caller's.
///
/// # Errors
/// [`Refusal::NotALeaf`] for any other op, else [`Refusal::NoSpelling`] naming the first token the
/// dialect does not spell.
pub fn leaf<D: Dialect>(
    dialect: &D,
    resolved: &BoundOp,
    entry: &str,
    element_type: &str,
) -> Result<String, Refusal> {
    let value = match &resolved.kind {
        BoundOpKind::Iota => dialect.cast(element_type, "gid"),
        BoundOpKind::Constant { value } => {
            dialect.fill_value(element_type, &float_text(dialect, *value))
        }
        _ => return Err(Refusal::NotALeaf),
    };
    let index = dialect.index().ok_or(Refusal::NoSpelling("index"))?;
    let total = dialect
        .array(&index, "total_elements", &[])
        .ok_or(Refusal::NoSpelling("array"))?;
    let mut source = kernel_head(dialect, &[total], &[], (&[], element_type), entry, (0, 0))?;
    let guard = dialect
        .guard_return(&format!("{} >= u.total_elements", dialect.as_index("gid")))
        .ok_or(Refusal::NoSpelling("guard return"))?;
    source.push_str(&format!("    {guard}\n"));
    source.push_str(
        &dialect
            .store(&value, element_type)
            .ok_or(Refusal::NoSpelling("store"))?,
    );
    source.push_str(&dialect.end().ok_or(Refusal::NoSpelling("kernel end"))?);
    Ok(source)
}
