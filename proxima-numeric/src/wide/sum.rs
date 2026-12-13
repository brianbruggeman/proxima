//! Addition of two wide values: align on the smaller exponent while the sum is exact, and past the
//! headroom fold what falls off the smaller operand into one sticky bit for the single rounding.

use crate::float_layout::FloatLayout;
use crate::narrow_fields::quiet_bit;
use crate::wide::pack::{is_infinite, is_nan, pack, quiet_nan, sign_of, unpack};

const HEADROOM_BITS: i64 = 124;

type Unpacked = (u64, u128, i64);

fn add_special(layout: &FloatLayout, left: u64, right: u64) -> Option<u64> {
    if is_nan(layout, left) {
        return Some(left | quiet_bit(layout));
    }
    if is_nan(layout, right) {
        return Some(right | quiet_bit(layout));
    }
    match (is_infinite(layout, left), is_infinite(layout, right)) {
        (true, true) if sign_of(layout, left) != sign_of(layout, right) => Some(quiet_nan(layout)),
        (true, _) => Some(left),
        (_, true) => Some(right),
        (false, false) => None,
    }
}

fn signed(sign: u64, significand: u128) -> i128 {
    let value = significand as i128;
    if sign == 1 { -value } else { value }
}

fn exact_sum(high: Unpacked, low: Unpacked, lifted: u128, exponent: i64) -> (u64, u128, i64, bool) {
    let total = signed(high.0, lifted) + signed(low.0, low.1);
    let sign = match total {
        ..0 => 1,
        0 => high.0 & low.0,
        _ => 0,
    };
    (sign, total.unsigned_abs(), exponent, false)
}

fn shift_right_sticky(significand: u128, shift: i64) -> (u128, bool) {
    if shift >= 128 {
        return (0, significand != 0);
    }
    (
        significand >> shift,
        significand & ((1u128 << shift) - 1) != 0,
    )
}

fn inexact_sum(
    high: Unpacked,
    low: Unpacked,
    lifted: u128,
    rest: i64,
    exponent: i64,
) -> (u64, u128, i64, bool) {
    let (small, lost) = shift_right_sticky(low.1, rest);
    if high.0 == low.0 {
        return (high.0, lifted + small, exponent, lost);
    }
    (high.0, lifted - small - u128::from(lost), exponent, lost)
}

fn combine(layout: &FloatLayout, high: Unpacked, low: Unpacked) -> (u64, u128, i64, bool) {
    let room = HEADROOM_BITS - i64::from(layout.mantissa_bits);
    let gap = high.2 - low.2;
    let lift = gap.min(room);
    let lifted = high.1 << lift as u32;
    if gap == lift {
        return exact_sum(high, low, lifted, high.2 - lift);
    }
    inexact_sum(high, low, lifted, gap - lift, high.2 - lift)
}

/// The correctly rounded sum of two codes of `layout`, one rounding, ties to even.
#[must_use]
pub fn add(layout: &FloatLayout, left: u64, right: u64) -> u64 {
    if let Some(special) = add_special(layout, left, right) {
        return special;
    }
    let (first, second) = (unpack(layout, left), unpack(layout, right));
    let (high, low) = if first.2 >= second.2 {
        (first, second)
    } else {
        (second, first)
    };
    let (sign, significand, exponent, sticky) = combine(layout, high, low);
    pack(layout, sign, significand, exponent, sticky)
}
