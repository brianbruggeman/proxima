//! The boolean entropy decoder of libwebp `utils_bit_reader_utils.c` and
//! `utils_bit_reader_inl_utils.h` (RFC 6386 section 7), loading one byte at a time.
//!
//! libwebp loads 56 bits per refill and one byte near the end of the buffer. `value`, `bits` and
//! `range` evolve identically for any refill width, because a refill only appends low bits that a
//! decision does not read until `bits` goes negative again; the end-of-data rule of
//! `VP8LoadFinalBytes` (one zero byte, `eof` set, then `bits = 0`) is ported as written.
//!
//! Names map to libwebp as: `range_minus_one` is `br->range`, `bits` is `br->bits`, `value` is
//! `br->value`, `split` is `split`, `get_flag` is `VP8Get`.

const LOG2_FLOOR_BITS: u32 = 31;

pub struct BoolDecoder<'bytes> {
    data: &'bytes [u8],
    position: usize,
    value: u64,
    range_minus_one: u32,
    bits: i32,
    end_reached: bool,
}

impl<'bytes> BoolDecoder<'bytes> {
    /// `VP8InitBitReader`; `None` when the first byte would break `value <= range`.
    pub fn new(data: &'bytes [u8]) -> Option<Self> {
        let mut decoder = Self {
            data,
            position: 0,
            value: 0,
            range_minus_one: 254,
            bits: -8,
            end_reached: false,
        };
        decoder.refill();
        (decoder.value >> decoder.bits <= u64::from(decoder.range_minus_one)).then_some(decoder)
    }

    /// `br->eof`: a read went past the end of the partition.
    pub fn end_reached(&self) -> bool {
        self.end_reached
    }

    fn refill(&mut self) {
        if let Some(&byte) = self.data.get(self.position) {
            self.bits += 8;
            self.value = u64::from(byte) | (self.value << 8);
            self.position += 1;
        } else if self.end_reached {
            self.bits = 0;
        } else {
            self.value <<= 8;
            self.bits += 8;
            self.end_reached = true;
        }
    }

    /// `VP8GetBit`: one decision with an 8-bit probability of zero.
    pub fn get_bit(&mut self, probability: u8) -> bool {
        let mut range = self.range_minus_one;
        if self.bits < 0 {
            self.refill();
        }
        let position = self.bits as u32;
        let split = (range * u32::from(probability)) >> 8;
        let current = (self.value >> position) as u32;
        let bit = current > split;
        if bit {
            range -= split;
            self.value -= u64::from(split + 1) << position;
        } else {
            range = split + 1;
        }
        let shift = 7 ^ (LOG2_FLOOR_BITS - range.leading_zeros());
        range <<= shift;
        self.bits -= shift as i32;
        self.range_minus_one = range - 1;
        bit
    }

    /// `VP8Get`: one decision at probability 128.
    pub fn get_flag(&mut self) -> bool {
        self.get_bit(0x80)
    }

    /// `VP8GetValue`: `count` bits, most significant first.
    pub fn get_value(&mut self, count: u32) -> u32 {
        (0..count).fold(0, |value, _| (value << 1) | u32::from(self.get_flag()))
    }

    /// `VP8GetSignedValue`: `count` magnitude bits then a sign flag.
    pub fn get_signed_value(&mut self, count: u32) -> i32 {
        let magnitude = self.get_value(count) as i32;
        if self.get_flag() {
            -magnitude
        } else {
            magnitude
        }
    }

    /// `VP8GetSigned`: applies a sign decision at probability one half to `magnitude`.
    pub fn get_signed(&mut self, magnitude: i32) -> i32 {
        if self.bits < 0 {
            self.refill();
        }
        let position = self.bits as u32;
        let split = self.range_minus_one >> 1;
        let current = (self.value >> position) as u32;
        let mask = (split.wrapping_sub(current) as i32) >> 31;
        self.bits -= 1;
        self.range_minus_one = self.range_minus_one.wrapping_add(mask as u32) | 1;
        self.value -= u64::from((split + 1) & mask as u32) << position;
        (magnitude ^ mask) - mask
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_decisions_of_a_short_byte_string_are_one_then_zero() {
        let mut decoder = BoolDecoder::new(&[0x80, 0x00]).expect("0x80 is below the range");
        assert!(decoder.get_bit(128));
        assert!(!decoder.get_bit(128));
    }

    #[test]
    fn altered_expectation_on_the_first_decision_is_wrong() {
        let mut decoder = BoolDecoder::new(&[0x80, 0x00]).expect("0x80 is below the range");
        assert_ne!(u8::from(decoder.get_bit(128)), 0);
    }

    #[test]
    fn a_first_byte_of_0xff_is_refused_at_init() {
        assert!(BoolDecoder::new(&[0xff, 0x00]).is_none());
    }

    #[test]
    fn two_flags_over_a_first_byte_of_0x80_read_back_as_binary_10() {
        let mut decoder = BoolDecoder::new(&[0x80, 0x00, 0x00]).expect("init");
        assert_eq!(decoder.get_value(2), 0b10);
    }
}
