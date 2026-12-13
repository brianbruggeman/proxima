//! Lower-time narrowing of a wide code into any layout, the cold twin of [`super::encode_with`].
//!
//! Teaching pointer: [`crate::narrow_fields`] holds the `u64` field arithmetic;
//! [`narrow_code`] is its public entry and [`narrow_supported`] its domain check, as
//! [`super::encode`] and [`super::layout_supported`] are for the binary32 loop.

use crate::convert::{Overflow, Rounding};
use crate::error::NumericError;
use crate::float_layout::FloatLayout;
use crate::narrow_fields;

/// Narrows `code`, a value of the exponent layout `source` of up to 64 bits, into `target`,
/// rounding once under `rounding` and `overflow`; the code is the layout's bits in the low bits of
/// a `u64`. The same layout is an identity copy, and a layout with more mantissa bits than
/// `source` is an exact shift. Lower-time host arithmetic: the binary32 loop of
/// [`super::encode_with`] is the hot path and is unchanged; this is its cold twin with the source
/// as a parameter.
///
/// Unchecked outside [`narrow_supported`], as [`super::encode`] is outside
/// [`super::layout_supported`].
#[must_use]
pub fn narrow_code(
    code: u64,
    source: &FloatLayout,
    target: FloatLayout,
    rounding: Rounding,
    overflow: Overflow,
) -> u64 {
    narrow_fields::narrow(code, source, &target, rounding, overflow)
}

/// Whether [`narrow_code`] can execute the pair exactly.
///
/// # Errors
/// [`NumericError::UnsupportedEncode`] naming the reason when either layout is not a signed
/// layout with an exponent field of at most 64 bits, or the source reserves no infinity.
pub const fn narrow_supported(
    source: &FloatLayout,
    target: &FloatLayout,
) -> Result<(), NumericError> {
    match narrow_fields::pair_refusal(source, target) {
        None => Ok(()),
        Some(reason) => Err(NumericError::UnsupportedEncode {
            format: "wide code",
            reason,
        }),
    }
}
