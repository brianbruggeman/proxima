//! u64 field arithmetic behind [`crate::float_layout_codec::narrow_code`]: one rounding of a code
//! of any exponent layout up to 64 bits into another layout.
//!
//! Teaching pointer: this is the cold twin of the binary32 loop in [`crate::float_layout_codec`].
//! The source is a parameter instead of fixed, every field is a `u64`, and the rounding is the same
//! round-to-nearest-even, truncate or round-away rule applied once to the dropped mantissa bits.
//! It runs at lower time on host constants and has no render in omega.

use crate::convert::{Overflow, Rounding};
use crate::float_layout::{FloatLayout, NanNarrow, SignEncoding, Specials};

pub(crate) const fn exponent_ones(layout: &FloatLayout) -> u64 {
    (1u64 << layout.exponent_bits) - 1
}

pub(crate) const fn mantissa_mask(layout: &FloatLayout) -> u64 {
    (1u64 << layout.mantissa_bits) - 1
}

pub(crate) const fn sign_shift(layout: &FloatLayout) -> u32 {
    layout.exponent_bits as u32 + layout.mantissa_bits as u32
}

pub(crate) const fn infinity_code(layout: &FloatLayout) -> u64 {
    exponent_ones(layout) << layout.mantissa_bits
}

const fn max_normal_code(layout: &FloatLayout) -> u64 {
    let mask = mantissa_mask(layout);
    match layout.specials {
        Specials::None | Specials::FiniteNegZeroNan => infinity_code(layout) | mask,
        Specials::NanOnly if mask == 0 => infinity_code(layout) - 1,
        Specials::NanOnly => infinity_code(layout) | (mask - 1),
        Specials::SaturateOnOverflow | Specials::InfinityOnOverflow => {
            (infinity_code(layout) - (1u64 << layout.mantissa_bits)) | mask
        }
    }
}

const fn overflow_for(layout: &FloatLayout, overflow: Overflow) -> u64 {
    match (overflow, layout.specials) {
        (Overflow::Format, Specials::InfinityOnOverflow) => infinity_code(layout),
        _ => max_normal_code(layout),
    }
}

pub(crate) const fn quiet_bit(layout: &FloatLayout) -> u64 {
    (1u64 << layout.mantissa_bits) >> 1
}

const fn rescale(fraction: u64, from: u8, target_bits: u8) -> u64 {
    if from >= target_bits {
        fraction >> (from - target_bits)
    } else {
        fraction << (target_bits - from)
    }
}

const fn nan_payload(fraction: u64, source: &FloatLayout, target: &FloatLayout) -> u64 {
    match target.nan.narrow {
        NanNarrow::Canonical => quiet_bit(target),
        NanNarrow::Preserve => {
            rescale(fraction, source.mantissa_bits, target.mantissa_bits) | quiet_bit(target)
        }
    }
}

const fn nan_code(fraction: u64, sign: u64, source: &FloatLayout, target: &FloatLayout) -> u64 {
    match target.specials {
        Specials::None => max_normal_code(target),
        Specials::FiniteNegZeroNan => 1u64 << sign_shift(target),
        Specials::NanOnly => sign | infinity_code(target) | mantissa_mask(target),
        Specials::SaturateOnOverflow | Specials::InfinityOnOverflow => {
            sign | infinity_code(target) | nan_payload(fraction, source, target)
        }
    }
}

const fn round_shift_wide(value: u64, shift: u32, rounding: Rounding) -> u64 {
    if shift == 0 {
        return value;
    }
    if shift >= u64::BITS {
        let away = matches!(rounding, Rounding::AwayFromZero) && value != 0;
        return away as u64;
    }
    let quotient = value >> shift;
    let remainder = value & ((1u64 << shift) - 1);
    let halfway = 1u64 << (shift - 1);
    let round_up = match rounding {
        Rounding::NearestTiesEven => {
            remainder > halfway || (remainder == halfway && quotient & 1 == 1)
        }
        Rounding::TowardZero => false,
        Rounding::AwayFromZero => remainder != 0,
    };
    quotient + round_up as u64
}

const fn significand_and_exponent(magnitude: u64, source: &FloatLayout) -> (u64, i64) {
    let field = (magnitude >> source.mantissa_bits) as i64;
    if field == 0 {
        (magnitude, 1)
    } else {
        (
            (magnitude & mantissa_mask(source)) | (1u64 << source.mantissa_bits),
            field,
        )
    }
}

fn finite_magnitude_code(
    magnitude: u64,
    source: &FloatLayout,
    target: &FloatLayout,
    rounding: Rounding,
    overflow: Overflow,
) -> u64 {
    let (significand, source_exponent) = significand_and_exponent(magnitude, source);
    let exponent = source_exponent - source.bias() as i64 + target.bias() as i64;
    if exponent > exponent_ones(target) as i64 {
        return overflow_for(target, overflow);
    }
    let (base, extra) = if exponent < 1 {
        (0, (1 - exponent).min(u64::BITS as i64))
    } else {
        ((exponent - 1) as u64, 0)
    };
    let shift = source.mantissa_bits as i64 - target.mantissa_bits as i64 + extra;
    let rounded = if shift < 0 {
        significand << (-shift) as u32
    } else {
        round_shift_wide(significand, shift as u32, rounding)
    };
    let code = (base << target.mantissa_bits) + rounded;
    let limit = overflow_for(target, overflow);
    if code > limit { limit } else { code }
}

const fn signed_code(sign: u64, magnitude: u64, layout: &FloatLayout) -> u64 {
    match layout.specials {
        Specials::FiniteNegZeroNan if magnitude == 0 => 0,
        _ => sign | magnitude,
    }
}

pub(crate) fn narrow(
    code: u64,
    source: &FloatLayout,
    target: &FloatLayout,
    rounding: Rounding,
    overflow: Overflow,
) -> u64 {
    if source.is_identity_of(target) {
        return code;
    }
    let magnitude = code & ((1u64 << sign_shift(source)) - 1);
    let sign = ((code >> sign_shift(source)) & 1) << sign_shift(target);
    let fraction = magnitude & mantissa_mask(source);
    if magnitude >> source.mantissa_bits != exponent_ones(source) {
        return signed_code(
            sign,
            finite_magnitude_code(magnitude, source, target, rounding, overflow),
            target,
        );
    }
    if fraction == 0 {
        signed_code(sign, overflow_for(target, overflow), target)
    } else {
        nan_code(fraction, sign, source, target)
    }
}

const fn is_ieee_sign_magnitude(layout: &FloatLayout) -> bool {
    layout.is_float()
        && matches!(layout.sign, SignEncoding::Magnitude)
        && (layout.width() as u32) <= u64::BITS
}

/// The reason `narrow` cannot execute this pair exactly, `None` when it can.
pub(crate) const fn pair_refusal(
    source: &FloatLayout,
    target: &FloatLayout,
) -> Option<&'static str> {
    if !is_ieee_sign_magnitude(source) || !is_ieee_sign_magnitude(target) {
        return Some("a wide code is a signed layout with an exponent field of at most 64 bits");
    }
    match source.specials {
        Specials::SaturateOnOverflow | Specials::InfinityOnOverflow => None,
        Specials::None | Specials::NanOnly | Specials::FiniteNegZeroNan => {
            Some("the source layout must reserve its all-ones exponent for infinity and nan")
        }
    }
}

/// Whether `layout` can be the target of a wide encode though the binary32 codec cannot execute it.
pub(crate) const fn is_wide_target(layout: &FloatLayout) -> bool {
    is_ieee_sign_magnitude(layout) && layout.width().is_multiple_of(8)
}
