//! Field access and the single rounding step of [`crate::wide`]: a code unpacks into a significand
//! and a power of two, and `pack` rounds one exact `u128` result back into the layout.

use crate::error::NumericError;
use crate::float_layout::{FloatLayout, SignEncoding, Specials};
use crate::narrow_fields::{exponent_ones, infinity_code, mantissa_mask, quiet_bit, sign_shift};

const MAX_EXPONENT_FIELD_BITS: u32 = 15;
const GUARD_BITS: u32 = 7;

/// Whether the wide arithmetic can execute `layout`.
///
/// # Errors
/// [`NumericError::UnsupportedEncode`] naming the reason when the layout is not a signed layout
/// with an exponent field that reserves infinity and fits a `u64` code with `u128` intermediates
/// and guard bits.
pub const fn wide_supported(layout: &FloatLayout) -> Result<(), NumericError> {
    match refusal(layout) {
        None => Ok(()),
        Some(reason) => Err(NumericError::UnsupportedEncode {
            format: "wide arithmetic",
            reason,
        }),
    }
}

const fn refusal(layout: &FloatLayout) -> Option<&'static str> {
    if !layout.is_float() || !matches!(layout.sign, SignEncoding::Magnitude) {
        return Some("a wide value is a signed layout with an exponent field");
    }
    if !matches!(layout.specials, Specials::InfinityOnOverflow) {
        return Some("a wide value needs a layout whose all-ones exponent is infinity and nan");
    }
    let fits_code = layout.width() as u32 <= u64::BITS;
    let fits_exponent = layout.exponent_bits as u32 <= MAX_EXPONENT_FIELD_BITS;
    let fits_math = 2 * layout.mantissa_bits as u32 + GUARD_BITS < u128::BITS;
    if fits_code && fits_exponent && fits_math {
        None
    } else {
        Some("a wide value must fit a 64-bit code and leave 128-bit intermediates their guard bits")
    }
}

pub(crate) const fn sign_of(layout: &FloatLayout, code: u64) -> u64 {
    (code >> sign_shift(layout)) & 1
}

pub(crate) const fn magnitude(layout: &FloatLayout, code: u64) -> u64 {
    code & ((1u64 << sign_shift(layout)) - 1)
}

pub(crate) const fn is_zero(layout: &FloatLayout, code: u64) -> bool {
    magnitude(layout, code) == 0
}

pub(crate) const fn is_nan(layout: &FloatLayout, code: u64) -> bool {
    let bits = magnitude(layout, code);
    bits >> layout.mantissa_bits == exponent_ones(layout) && bits & mantissa_mask(layout) != 0
}

pub(crate) const fn is_infinite(layout: &FloatLayout, code: u64) -> bool {
    magnitude(layout, code) == infinity_code(layout)
}

pub(crate) const fn infinity(layout: &FloatLayout, sign: u64) -> u64 {
    (sign << sign_shift(layout)) | infinity_code(layout)
}

pub(crate) const fn quiet_nan(layout: &FloatLayout) -> u64 {
    infinity_code(layout) | quiet_bit(layout)
}

pub(crate) const fn signed_zero(layout: &FloatLayout, sign: u64) -> u64 {
    sign << sign_shift(layout)
}

pub(crate) fn unpack(layout: &FloatLayout, code: u64) -> (u64, u128, i64) {
    let bits = magnitude(layout, code);
    let field = (bits >> layout.mantissa_bits) as i64;
    let fraction = u128::from(bits & mantissa_mask(layout));
    let significand = if field == 0 {
        fraction
    } else {
        fraction | (1u128 << layout.mantissa_bits)
    };
    let exponent = field.max(1) - i64::from(layout.bias()) - i64::from(layout.mantissa_bits);
    (sign_of(layout, code), significand, exponent)
}

pub(crate) const fn bit_length(value: u128) -> i64 {
    (u128::BITS - value.leading_zeros()) as i64
}

fn round_to_unit(significand: u128, shift: i64) -> u128 {
    match shift {
        ..=0 => significand << (-shift) as u32,
        1..=127 => {
            let quotient = significand >> shift;
            let remainder = significand & ((1u128 << shift) - 1);
            let middle = 1u128 << (shift - 1);
            let round_up = remainder > middle || (remainder == middle && quotient & 1 == 1);
            quotient + u128::from(round_up)
        }
        _ => 0,
    }
}

/// Rounds `(significand + fraction) * 2^exponent` into `layout` once, ties to even; `sticky` says
/// a nonzero fraction lies below the significand's last bit, and needs the significand to hold at
/// least the layout's mantissa width plus three bits. The significand must stay under `2^127`.
pub(crate) fn pack(
    layout: &FloatLayout,
    sign: u64,
    significand: u128,
    exponent: i64,
    sticky: bool,
) -> u64 {
    if significand == 0 {
        return signed_zero(layout, sign);
    }
    round_folded(
        layout,
        sign,
        (significand << 1) | u128::from(sticky),
        exponent - 1,
    )
}

fn round_folded(layout: &FloatLayout, sign: u64, folded: u128, low: i64) -> u64 {
    let top = low + bit_length(folded) - 1;
    let anchored = top.max(i64::from(layout.lowest_exponent()));
    let field = anchored + i64::from(layout.bias());
    if field >= exponent_ones(layout) as i64 {
        return infinity(layout, sign);
    }
    let unit = anchored - i64::from(layout.mantissa_bits);
    let rounded = round_to_unit(folded, unit - low);
    let code = (((field - 1) as u64) << layout.mantissa_bits) + rounded as u64;
    signed_zero(layout, sign) | code.min(infinity_code(layout))
}
