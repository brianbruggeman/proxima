//! The natural log of [`crate::wide`]: `e * ln2 + 2 * atanh((m - 1) / (m + 1))` in `u128` fixed
//! point with [`FRACTION_BITS`] fractional bits, rounded once by `pack`. The argument is scaled to
//! `m` in `[sqrt(1/2), sqrt(2))` so the sum never cancels, and `ln2` is `2 * atanh(1/3)` from the same
//! series, so no digit of a constant is spelled here.

use super::pack::{
    bit_length, infinity, is_infinite, is_nan, is_zero, pack, quiet_nan, sign_of, signed_zero,
    unpack,
};
use crate::float_layout::FloatLayout;
use crate::narrow_fields::quiet_bit;

pub(super) const FRACTION_BITS: u32 = 104;
pub(super) const ONE: u128 = 1u128 << FRACTION_BITS;
const TRIM_BITS: i64 = 120;

fn mul_full(left: u128, right: u128) -> (u128, u128) {
    let mask = u128::from(u64::MAX);
    let (left_high, left_low) = (left >> 64, left & mask);
    let (right_high, right_low) = (right >> 64, right & mask);
    let low = left_low * right_low;
    let first = left_high * right_low + (low >> 64);
    let second = left_low * right_high + (first & mask);
    let high = left_high * right_high + (first >> 64) + (second >> 64);
    (high, (second << 64) | (low & mask))
}

fn shift_down(high: u128, low: u128, shift: u32) -> u128 {
    match shift {
        0 => low,
        1..=127 => (low >> shift) | (high << (128 - shift)),
        _ => high >> (shift - 128),
    }
}

pub(super) fn mul_fixed(left: u128, right: u128) -> u128 {
    let (high, low) = mul_full(left, right);
    shift_down(high, low, FRACTION_BITS)
}

fn series_factor(ratio: u128) -> u128 {
    let square = mul_fixed(ratio, ratio);
    let (mut term, mut factor, mut divisor) = (square, ONE, 3u128);
    while term != 0 {
        factor += term / divisor;
        term = mul_fixed(term, square);
        divisor += 2;
    }
    factor
}

fn atanh_fixed(ratio: u128) -> u128 {
    mul_fixed(ratio, series_factor(ratio))
}

fn quotient(numerator: u128, denominator: u128) -> (u128, u32) {
    let (mut result, mut remainder, mut shift) =
        (numerator / denominator, numerator % denominator, 0);
    while bit_length(result) <= i64::from(FRACTION_BITS) {
        remainder <<= 1;
        let carry = remainder >= denominator;
        remainder -= if carry { denominator } else { 0 };
        result = (result << 1) | u128::from(carry);
        shift += 1;
    }
    (result, shift)
}

fn to_fixed(result: u128, shift: u32) -> u128 {
    if shift >= FRACTION_BITS {
        result >> (shift - FRACTION_BITS)
    } else {
        result << (FRACTION_BITS - shift)
    }
}

fn reduce(layout: &FloatLayout, code: u64) -> (bool, u128, u128, i64) {
    let (_, significand, exponent) = unpack(layout, code);
    let top = bit_length(significand) - 1;
    let above = significand * significand >= 1u128 << (2 * top + 1);
    let base_exp = top + i64::from(above);
    let base = 1u128 << base_exp;
    (
        significand < base,
        significand.abs_diff(base),
        significand + base,
        exponent + base_exp,
    )
}

fn near_one(layout: &FloatLayout, below: bool, diff: u128, sum: u128) -> u64 {
    if diff == 0 {
        return signed_zero(layout, 0);
    }
    let (result, shift) = quotient(diff, sum);
    let factor = series_factor(to_fixed(result, shift));
    let (high, low) = mul_full(result, factor);
    let bits = if high == 0 {
        bit_length(low)
    } else {
        128 + bit_length(high)
    };
    let trim = (bits - TRIM_BITS).max(0);
    let significand = shift_down(high, low, trim as u32);
    let exponent = trim + 1 - i64::from(shift) - i64::from(FRACTION_BITS);
    pack(layout, u64::from(below), significand, exponent, true)
}

fn scaled(layout: &FloatLayout, below: bool, diff: u128, sum: u128, exponent: i64) -> u64 {
    let ratio = if diff == 0 {
        0
    } else {
        let (result, shift) = quotient(diff, sum);
        to_fixed(result, shift)
    };
    let ln_two = (2 * atanh_fixed(ONE / 3)) as i128;
    let delta = (2 * atanh_fixed(ratio)) as i128;
    let total = i128::from(exponent) * ln_two + if below { -delta } else { delta };
    let exponent_of_total = -i64::from(FRACTION_BITS);
    pack(
        layout,
        u64::from(total < 0),
        total.unsigned_abs(),
        exponent_of_total,
        true,
    )
}

fn ln_special(layout: &FloatLayout, code: u64) -> Option<u64> {
    if is_nan(layout, code) {
        return Some(code | quiet_bit(layout));
    }
    if is_zero(layout, code) {
        return Some(infinity(layout, 1));
    }
    if sign_of(layout, code) == 1 {
        return Some(quiet_nan(layout));
    }
    is_infinite(layout, code).then_some(code)
}

/// The natural log rounded once from a fixed-point value carrying 104 fractional bits. `ln(1)` is
/// `+0`, `ln(+-0)` is `-infinity`, a negative value and `-infinity` give NaN, `ln(+infinity)` is
/// `+infinity`, and a subnormal argument is scaled exactly like a normal one.
#[must_use]
pub fn ln(layout: &FloatLayout, code: u64) -> u64 {
    if let Some(special) = ln_special(layout, code) {
        return special;
    }
    let (below, diff, sum, exponent) = reduce(layout, code);
    if exponent == 0 {
        near_one(layout, below, diff, sum)
    } else {
        scaled(layout, below, diff, sum, exponent)
    }
}
