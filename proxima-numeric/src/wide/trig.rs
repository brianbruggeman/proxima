//! Cosine and sine of a fraction of an eighth of a turn, rounded once: the angle is
//! `reach / span` of `pi / 4`, with `pi / 4 = 4 * atan(1/5) - atan(1/239)` (Machin) and the
//! sine and cosine Taylor series, all in `u128` fixed point with [`FRACTION_BITS`] fractional
//! bits, so no digit of a constant is spelled here and the guard bits dwarf the layout's mantissa.

use super::ln::{FRACTION_BITS, ONE, mul_fixed};
use super::pack::pack;
use crate::float_layout::FloatLayout;

fn arctan_inverse(divisor: u128) -> i128 {
    let square = divisor * divisor;
    let (mut power, mut sum, mut index) = (ONE / divisor, 0i128, 1u128);
    while power != 0 {
        let term = (power / index) as i128;
        sum += if index % 4 == 1 { term } else { -term };
        power /= square;
        index += 2;
    }
    sum
}

fn eighth_turn() -> u128 {
    (4 * arctan_inverse(5) - arctan_inverse(239)) as u128
}

fn angle(reach: u32, span: u32) -> u128 {
    let (turn, reach, span) = (eighth_turn(), u128::from(reach), u128::from(span));
    let (high, low) = (turn >> 64, turn & u128::from(u64::MAX));
    let top = high * reach;
    let (top_quotient, top_rest) = (top / span, top % span);
    let bottom = (top_rest << 64) + low * reach;
    (top_quotient << 64) + bottom / span
}

fn series(angle: u128) -> (u128, u128) {
    let (mut term, mut cosine, mut sine, mut index) = (ONE, 0i128, 0i128, 0u128);
    while term != 0 {
        let signed = if (index / 2) % 2 == 0 {
            term as i128
        } else {
            -(term as i128)
        };
        if index % 2 == 0 {
            cosine += signed;
        } else {
            sine += signed;
        }
        index += 1;
        term = mul_fixed(term, angle) / index;
    }
    (cosine.unsigned_abs(), sine.unsigned_abs())
}

/// `(cos, sin)` of `reach / span` of an eighth of a turn, each rounded once into `layout`. `None`
/// when `span` is zero. Both are nonnegative while `reach <= span`.
#[must_use]
pub fn eighth_turn_cos_sin(layout: &FloatLayout, reach: u32, span: u32) -> Option<(u64, u64)> {
    if span == 0 {
        return None;
    }
    let (cosine, sine) = series(angle(reach, span));
    let exponent = -i64::from(FRACTION_BITS);
    Some((
        pack(layout, 0, cosine, exponent, true),
        pack(layout, 0, sine, exponent, true),
    ))
}
