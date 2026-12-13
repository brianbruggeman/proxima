//! Soft-float arithmetic on a wide code: a `u64` holding the bits of any signed layout of up to 64
//! bits, paired with the `&FloatLayout` that says what the bits mean. There is no wide type; the
//! layout is the parameter, exactly as it is for [`crate::float_layout_codec::narrow_code`].
//!
//! Teaching pointer: every operation computes exactly in `u128` and rounds once, to nearest with
//! ties to even, the way an IEEE unit does, with signed zero, subnormals, infinities and NaN
//! handled as IEEE defines them. [`from_ratio`] is how a decimal literal enters: `1.41421356` is
//! `from_ratio(141_421_356, 100_000_000)`, one rounding, no decimal parser. Lower-time host
//! arithmetic, the cold twin of the binary32 codec; check [`wide_supported`] first, as
//! `narrow_supported` guards `narrow_code`.

mod ln;
mod pack;
mod sum;
mod trig;

use core::cmp::Ordering;

use crate::float_layout::FloatLayout;
use crate::narrow_fields::{quiet_bit, sign_shift};
use pack::{
    bit_length, infinity, is_infinite, is_nan, is_zero, magnitude, pack, quiet_nan, sign_of,
    signed_zero, unpack,
};

pub use ln::ln;
pub use pack::wide_supported;
pub use sum::add;
pub use trig::eighth_turn_cos_sin;

const TRIM_BITS: i64 = 120;
const QUOTIENT_GUARD_BITS: i64 = 4;
const ROOT_GUARD_BITS: i64 = 6;

/// `code` with its sign flipped, including zero and NaN.
#[must_use]
pub const fn neg(layout: &FloatLayout, code: u64) -> u64 {
    code ^ (1u64 << sign_shift(layout))
}

/// The correctly rounded difference `left - right`.
#[must_use]
pub fn sub(layout: &FloatLayout, left: u64, right: u64) -> u64 {
    add(layout, left, neg(layout, right))
}

/// IEEE ordering: `None` when either side is NaN, and `+0` equals `-0`.
#[must_use]
pub fn cmp(layout: &FloatLayout, left: u64, right: u64) -> Option<Ordering> {
    if is_nan(layout, left) || is_nan(layout, right) {
        return None;
    }
    Some(ordered_key(layout, left).cmp(&ordered_key(layout, right)))
}

fn ordered_key(layout: &FloatLayout, code: u64) -> i128 {
    let value = i128::from(magnitude(layout, code));
    if sign_of(layout, code) == 1 {
        -value
    } else {
        value
    }
}

fn nan_operand(layout: &FloatLayout, left: u64, right: u64) -> Option<u64> {
    [left, right]
        .into_iter()
        .find(|code| is_nan(layout, *code))
        .map(|code| code | quiet_bit(layout))
}

fn mul_special(layout: &FloatLayout, left: u64, right: u64, sign: u64) -> Option<u64> {
    if let Some(nan) = nan_operand(layout, left, right) {
        return Some(nan);
    }
    let infinite = is_infinite(layout, left) || is_infinite(layout, right);
    let zero = is_zero(layout, left) || is_zero(layout, right);
    match (infinite, zero) {
        (true, true) => Some(quiet_nan(layout)),
        (true, false) => Some(infinity(layout, sign)),
        (false, true) => Some(signed_zero(layout, sign)),
        (false, false) => None,
    }
}

/// The correctly rounded product.
#[must_use]
pub fn mul(layout: &FloatLayout, left: u64, right: u64) -> u64 {
    let sign = sign_of(layout, left) ^ sign_of(layout, right);
    if let Some(special) = mul_special(layout, left, right, sign) {
        return special;
    }
    let (_, left_sig, left_exp) = unpack(layout, left);
    let (_, right_sig, right_exp) = unpack(layout, right);
    pack(
        layout,
        sign,
        left_sig * right_sig,
        left_exp + right_exp,
        false,
    )
}

fn div_special(layout: &FloatLayout, left: u64, right: u64, sign: u64) -> Option<u64> {
    if let Some(nan) = nan_operand(layout, left, right) {
        return Some(nan);
    }
    let (left_inf, right_inf) = (is_infinite(layout, left), is_infinite(layout, right));
    let (left_zero, right_zero) = (is_zero(layout, left), is_zero(layout, right));
    if (left_inf && right_inf) || (left_zero && right_zero) {
        Some(quiet_nan(layout))
    } else if left_inf || right_zero {
        Some(infinity(layout, sign))
    } else if right_inf || left_zero {
        Some(signed_zero(layout, sign))
    } else {
        None
    }
}

/// The correctly rounded quotient; a finite value over zero is an infinity, zero over zero is NaN.
#[must_use]
pub fn div(layout: &FloatLayout, left: u64, right: u64) -> u64 {
    let sign = sign_of(layout, left) ^ sign_of(layout, right);
    if let Some(special) = div_special(layout, left, right, sign) {
        return special;
    }
    let (_, numerator, numerator_exp) = unpack(layout, left);
    let (_, denominator, denominator_exp) = unpack(layout, right);
    let want = i64::from(layout.mantissa_bits) + QUOTIENT_GUARD_BITS;
    let lift = (want + bit_length(denominator) - bit_length(numerator)).max(0);
    let scaled = numerator << lift as u32;
    let exponent = numerator_exp - denominator_exp - lift;
    pack(
        layout,
        sign,
        scaled / denominator,
        exponent,
        !scaled.is_multiple_of(denominator),
    )
}

fn isqrt(value: u128) -> u128 {
    let (mut remainder, mut root, mut bit) = (value, 0u128, 1u128 << 126);
    while bit > value {
        bit >>= 2;
    }
    while bit != 0 {
        if remainder >= root + bit {
            remainder -= root + bit;
            root = (root >> 1) + bit;
        } else {
            root >>= 1;
        }
        bit >>= 2;
    }
    root
}

fn sqrt_special(layout: &FloatLayout, code: u64) -> Option<u64> {
    if is_nan(layout, code) {
        return Some(code | quiet_bit(layout));
    }
    if is_zero(layout, code) || (is_infinite(layout, code) && sign_of(layout, code) == 0) {
        return Some(code);
    }
    (sign_of(layout, code) == 1).then(|| quiet_nan(layout))
}

/// The correctly rounded square root; a negative nonzero value is NaN and `-0` stays `-0`.
#[must_use]
pub fn sqrt(layout: &FloatLayout, code: u64) -> u64 {
    if let Some(special) = sqrt_special(layout, code) {
        return special;
    }
    let (_, significand, exponent) = unpack(layout, code);
    let odd = exponent & 1;
    let (radicand, even_exp) = (significand << odd as u32, exponent - odd);
    let want = 2 * i64::from(layout.mantissa_bits) + ROOT_GUARD_BITS;
    let lift = (want - bit_length(radicand)).max(0);
    let lift = lift + (lift & 1);
    let scaled = radicand << lift as u32;
    let root = isqrt(scaled);
    pack(
        layout,
        0,
        root,
        (even_exp - lift) / 2,
        root * root != scaled,
    )
}

fn long_divide(layout: &FloatLayout, numerator: u128, denominator: u128) -> (u128, i64, bool) {
    let want = i64::from(layout.mantissa_bits) + QUOTIENT_GUARD_BITS;
    let (mut quotient, mut remainder, mut exponent) =
        (numerator / denominator, numerator % denominator, 0);
    while bit_length(quotient) < want && remainder != 0 {
        let wraps = remainder >= denominator - remainder;
        remainder = if wraps {
            remainder - (denominator - remainder)
        } else {
            remainder * 2
        };
        quotient = quotient * 2 + u128::from(wraps);
        exponent -= 1;
    }
    let dropped = (bit_length(quotient) - TRIM_BITS).max(0);
    let lost = quotient & ((1u128 << dropped) - 1) != 0;
    (
        quotient >> dropped,
        exponent + dropped,
        remainder != 0 || lost,
    )
}

/// The code nearest `numerator / denominator`, rounded once from the exact ratio. A zero
/// denominator gives an infinity, or NaN over a zero numerator. Negative values are `neg` of this.
#[must_use]
pub fn from_ratio(layout: &FloatLayout, numerator: u128, denominator: u128) -> u64 {
    if denominator == 0 {
        return if numerator == 0 {
            quiet_nan(layout)
        } else {
            infinity(layout, 0)
        };
    }
    if numerator == 0 {
        return signed_zero(layout, 0);
    }
    let (significand, exponent, sticky) = long_divide(layout, numerator, denominator);
    pack(layout, 0, significand, exponent, sticky)
}
