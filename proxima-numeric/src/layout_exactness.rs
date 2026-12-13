//! Whether every value of one layout is a value of another, derived from the layouts' own fields
//! (sign, integer width, exponent and mantissa widths, bias, special-value policy), never from a
//! table of pairs, so a new named layout needs no row here.
//!
//! Teaching pointer: [`FloatLayout::represents_exactly`] is the question a cast asks before it
//! checks values one by one; [`crate::DType::represents_exactly`] lifts it over `Bool`.

use crate::float_layout::{FloatLayout, SignEncoding, Specials};

#[derive(Clone, Copy)]
enum Kind {
    Integer,
    Float,
    Other,
}

impl FloatLayout {
    /// Whether every value of `self` is a value of `target`: an integer into an integer of at least
    /// its range, an integer into a float with enough significand bits and range, a float into a
    /// float with at least its precision, range, grid, signedness and special values (infinity,
    /// NaN, zero, negative zero), where a layout that saturates infinity to its largest finite
    /// value does not hold an infinity it is converted into. A float into an integer only when every value is a whole number
    /// in range; a float whose largest value is exactly the magnitude of the integer's lowest
    /// value is reported `false`, the conservative side.
    #[must_use]
    pub const fn represents_exactly(&self, target: &Self) -> bool {
        match (self.kind(), target.kind()) {
            (Kind::Integer, Kind::Integer) => self.integer_within_integer(target),
            (Kind::Integer, Kind::Float) => self.integer_within_float(target),
            (Kind::Float, Kind::Integer) => self.float_within_integer(target),
            (Kind::Float, Kind::Float) => self.float_within_float(target),
            _ => self.same_format(target),
        }
    }

    const fn kind(&self) -> Kind {
        if self.is_integer() {
            Kind::Integer
        } else if self.is_float() {
            Kind::Float
        } else {
            Kind::Other
        }
    }

    const fn is_signed(&self) -> bool {
        !matches!(self.sign, SignEncoding::Absent)
    }

    const fn has_mantissa(&self) -> bool {
        self.mantissa_bits.checked_sub(1).is_some()
    }

    const fn has_infinity(&self) -> bool {
        self.is_float()
            && matches!(
                self.specials,
                Specials::SaturateOnOverflow | Specials::InfinityOnOverflow
            )
    }

    const fn has_nan(&self) -> bool {
        self.is_float() && !matches!(self.specials, Specials::None)
    }

    const fn has_zero(&self) -> bool {
        !self.is_float() || self.has_mantissa()
    }

    const fn has_negative_zero(&self) -> bool {
        self.is_float()
            && self.has_zero()
            && matches!(self.sign, SignEncoding::Magnitude)
            && !matches!(self.specials, Specials::FiniteNegZeroNan)
    }

    const fn grid_exponent(&self) -> i32 {
        self.lowest_exponent() - self.mantissa_bits as i32
    }

    const fn top_exponent(&self) -> i32 {
        let codes = (1i64 << self.exponent_bits) - 1;
        let top_code = match self.specials {
            Specials::SaturateOnOverflow | Specials::InfinityOnOverflow => codes - 1,
            Specials::NanOnly if !self.has_mantissa() => codes - 1,
            _ => codes,
        };
        (top_code - self.bias() as i64) as i32
    }

    const fn top_fraction(&self) -> u128 {
        let full = (1u128 << self.mantissa_bits) - 1;
        match self.specials {
            Specials::NanOnly if self.has_mantissa() => full - 1,
            _ => full,
        }
    }

    const fn top_value_within(&self, target: &Self) -> bool {
        let (own, other) = (self.top_exponent(), target.top_exponent());
        if own != other {
            return own < other;
        }
        let (own_bits, other_bits) = (self.mantissa_bits, target.mantissa_bits);
        if own_bits >= other_bits {
            self.top_fraction() <= target.top_fraction() << (own_bits - other_bits)
        } else {
            self.top_fraction() << (other_bits - own_bits) <= target.top_fraction()
        }
    }

    const fn largest_positive(&self) -> u128 {
        if self.has_mantissa() {
            u128::MAX >> (128 - self.mantissa_bits as u32)
        } else {
            0
        }
    }

    /// The largest whole number every integer up to it is represented exactly: an integer
    /// layout's own positive maximum, a float's significand reach (`2^(mantissa_bits + 1)`,
    /// capped by its exponent range). A row past it would round to a neighbour.
    #[must_use]
    pub const fn exact_integer_limit(&self) -> u128 {
        if self.is_integer() {
            return self.largest_positive();
        }
        if !self.is_float() {
            return 0;
        }
        let reach = self.mantissa_bits as u32 + 1;
        let top = self.top_exponent();
        let reach = if top < 0 {
            0
        } else if (top as u32) < reach {
            top as u32
        } else {
            reach
        };
        1u128 << reach
    }

    const fn largest_negative_magnitude(&self) -> u128 {
        match self.sign {
            SignEncoding::Absent => 0,
            SignEncoding::Magnitude => self.largest_positive(),
            SignEncoding::TwosComplement => 1u128 << self.mantissa_bits,
        }
    }

    const fn integer_within_integer(&self, target: &Self) -> bool {
        self.largest_positive() <= target.largest_positive()
            && self.largest_negative_magnitude() <= target.largest_negative_magnitude()
    }

    const fn holds_integer(&self, value: u128) -> bool {
        if value == 0 {
            return self.has_zero();
        }
        let length = 128 - value.leading_zeros();
        let significant = length - value.trailing_zeros();
        let exponent = length as i32 - 1;
        if significant > self.mantissa_bits as u32 + 1 || exponent > self.top_exponent() {
            return false;
        }
        if exponent < self.top_exponent() {
            return true;
        }
        let fraction = value ^ (1u128 << exponent);
        let mantissa = self.mantissa_bits as i32;
        let aligned = if exponent >= mantissa {
            fraction >> (exponent - mantissa)
        } else {
            fraction << (mantissa - exponent)
        };
        aligned <= self.top_fraction()
    }

    const fn integer_within_float(&self, target: &Self) -> bool {
        let positive = self.largest_positive();
        let negative = self.largest_negative_magnitude();
        target.has_zero()
            && target.lowest_exponent() <= 0
            && target.holds_integer(positive)
            && (negative == 0 || (target.is_signed() && target.holds_integer(negative)))
    }

    const fn float_within_integer(&self, target: &Self) -> bool {
        let top_length = self.top_exponent() + 1;
        let negatives_fit = !self.is_signed() || target.largest_negative_magnitude() != 0;
        !self.has_infinity()
            && !self.has_nan()
            && self.grid_exponent() >= 0
            && top_length <= target.mantissa_bits as i32
            && negatives_fit
    }

    const fn encodes_infinity(&self) -> bool {
        self.is_float() && matches!(self.specials, Specials::InfinityOnOverflow)
    }

    const fn float_within_float(&self, target: &Self) -> bool {
        self.is_identity_of(target) || self.float_within_other_float(target)
    }

    const fn float_within_other_float(&self, target: &Self) -> bool {
        (!self.has_infinity() || target.encodes_infinity())
            && (!self.has_nan() || target.has_nan())
            && (!self.has_zero() || target.has_zero())
            && (!self.has_negative_zero() || target.has_negative_zero())
            && (!self.is_signed() || target.is_signed())
            && self.grid_exponent() >= target.grid_exponent()
            && (target.mantissa_bits >= self.mantissa_bits
                || self.top_exponent() < target.lowest_exponent())
            && self.top_value_within(target)
    }
}

#[cfg(test)]
mod tests {
    use crate::float_layout::{FloatLayout, NAMED_LAYOUTS, SignEncoding, Specials};
    use crate::float_layout_codec::{decode, encode};

    const ORACLE_SOURCE_BITS: u8 = 16;
    const ORACLE_TARGET_BITS: u8 = 32;

    fn is_exact_by_codes(source: FloatLayout, target: FloatLayout) -> bool {
        (0..1u32 << source.width()).all(|code| {
            let value = decode(code, source);
            let back = decode(encode(value, target), target);
            let same_sign =
                source.is_integer() || value.is_sign_negative() == back.is_sign_negative();
            (value.is_nan() && back.is_nan()) || (back == value && same_sign)
        })
    }

    type Check = Result<(), &'static str>;

    fn named_layout(matches: impl Fn(&FloatLayout) -> bool) -> Result<FloatLayout, &'static str> {
        NAMED_LAYOUTS
            .iter()
            .map(|(layout, _)| *layout)
            .find(|layout| matches(layout))
            .ok_or("the named table holds no layout with these fields")
    }

    fn integer_layout(width: u8, signed: bool) -> Result<FloatLayout, &'static str> {
        named_layout(|layout| {
            layout.is_integer()
                && layout.width() == width
                && layout.is_signed_integer() == signed
                && !matches!(layout.sign, SignEncoding::Magnitude)
        })
    }

    fn ieee_layout(exponent_bits: u8, mantissa_bits: u8) -> Result<FloatLayout, &'static str> {
        named_layout(|layout| {
            layout.exponent_bits == exponent_bits
                && layout.mantissa_bits == mantissa_bits
                && matches!(layout.specials, Specials::InfinityOnOverflow)
        })
    }

    #[test]
    fn every_ordered_pair_of_named_layouts_agrees_with_the_codec_where_the_codec_can_decide()
    -> Check {
        let mut checked = 0usize;
        let mut decided = 0usize;
        for (source, _) in NAMED_LAYOUTS {
            for (target, name) in NAMED_LAYOUTS {
                checked += 1;
                if source.width() <= ORACLE_SOURCE_BITS && target.width() <= ORACLE_TARGET_BITS {
                    decided += 1;
                    assert_eq!(
                        source.represents_exactly(&target),
                        source.is_identity_of(&target) || is_exact_by_codes(source, target),
                        "{source:?} into {name}"
                    );
                }
            }
        }

        assert_eq!(checked, NAMED_LAYOUTS.len() * NAMED_LAYOUTS.len());
        assert!(decided > 0);
        Ok(())
    }

    #[test]
    fn every_named_layout_represents_itself_and_exactness_composes() -> Check {
        let mut pairs = 0usize;
        for (first, _) in NAMED_LAYOUTS {
            assert!(first.represents_exactly(&first), "{first:?} into itself");
            for (second, _) in NAMED_LAYOUTS {
                pairs += 1;
                for (third, _) in NAMED_LAYOUTS {
                    let chain =
                        first.represents_exactly(&second) && second.represents_exactly(&third);
                    assert!(
                        !chain || first.represents_exactly(&third),
                        "{first:?} {second:?} {third:?}"
                    );
                }
            }
        }

        assert_eq!(pairs, NAMED_LAYOUTS.len() * NAMED_LAYOUTS.len());
        Ok(())
    }

    #[test]
    fn the_hand_checked_pairs_come_out_as_stated() -> Check {
        let (narrow, wide) = (integer_layout(8, true)?, integer_layout(16, true)?);
        let (half, single) = (ieee_layout(5, 10)?, ieee_layout(8, 23)?);
        let cases = [
            (narrow, wide, true),
            (wide, narrow, false),
            (half, single, true),
            (single, half, false),
            (integer_layout(32, true)?, single, false),
            (integer_layout(64, true)?, single, false),
            (integer_layout(32, true)?, ieee_layout(11, 52)?, true),
            (integer_layout(8, false)?, narrow, false),
            (integer_layout(8, false)?, wide, true),
            (single, integer_layout(32, true)?, false),
        ];

        for (source, target, expected) in cases {
            assert_eq!(
                source.represents_exactly(&target),
                expected,
                "{source:?} into {target:?}"
            );
        }
        Ok(())
    }

    #[test]
    fn a_layout_with_infinities_or_negative_zero_is_not_exact_into_a_finite_only_layout() -> Check {
        let finite_only: Vec<FloatLayout> = NAMED_LAYOUTS
            .iter()
            .map(|(layout, _)| *layout)
            .filter(|layout| matches!(layout.specials, Specials::FiniteNegZeroNan))
            .collect();

        assert!(!finite_only.is_empty());
        for (source, name) in NAMED_LAYOUTS {
            let has_either = source.has_infinity() || source.has_negative_zero();
            for target in &finite_only {
                assert!(
                    !(has_either && source.represents_exactly(target)),
                    "{name} has infinity or negative zero"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn every_finite_only_layout_is_exact_into_some_other_named_layout() -> Check {
        for (source, name) in NAMED_LAYOUTS
            .iter()
            .filter(|(layout, _)| matches!(layout.specials, Specials::FiniteNegZeroNan))
        {
            let widened = NAMED_LAYOUTS
                .iter()
                .any(|(target, _)| target != source && source.represents_exactly(target));
            assert!(widened, "{name} fits into a wider named layout");
        }
        Ok(())
    }

    #[test]
    fn a_four_bit_signed_integer_is_exact_into_eight_bits_and_not_into_four_unsigned() -> Check {
        let (signed, unsigned) = (integer_layout(4, true)?, integer_layout(4, false)?);
        let byte = integer_layout(8, true)?;

        assert!(signed.represents_exactly(&byte));
        assert!(!signed.represents_exactly(&unsigned));
        assert!(unsigned.represents_exactly(&byte));
        Ok(())
    }
}
