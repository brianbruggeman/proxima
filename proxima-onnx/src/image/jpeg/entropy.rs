//! The baseline Huffman entropy layer: canonical code tables (`jdhuff.c`), the byte-stuffed bit
//! reader, DC prediction, the AC run/size decode, and restart markers.

use alloc::vec::Vec;

use super::{malformed, truncated};
use crate::image::ImageError;

pub const NATURAL_ORDER: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// A canonical Huffman table as `jpeg_make_d_derived_tbl` derives it.
pub struct Huffman {
    mincode: [i32; 17],
    maxcode: [i32; 17],
    valptr: [usize; 17],
    values: Vec<u8>,
}

impl Huffman {
    /// Builds the table from a DHT segment's 16 length counts and its symbol values.
    pub fn new(counts: &[u8], values: &[u8]) -> Self {
        let mut table = Self {
            mincode: [0; 17],
            maxcode: [-1; 17],
            valptr: [0; 17],
            values: values.to_vec(),
        };
        let (mut code, mut next) = (0i32, 0usize);
        for (index, count) in counts.iter().enumerate() {
            let length = index + 1;
            table.mincode[length] = code;
            table.valptr[length] = next;
            code += i32::from(*count);
            next += usize::from(*count);
            table.maxcode[length] = if *count > 0 { code - 1 } else { -1 };
            code <<= 1;
        }
        table
    }
}

/// The entropy-coded segment as a bit stream; `0xff 0x00` is a stuffed `0xff`.
pub struct Bits<'bytes> {
    data: &'bytes [u8],
    cursor: usize,
    buffer: u32,
    count: u32,
}

impl<'bytes> Bits<'bytes> {
    pub fn new(data: &'bytes [u8]) -> Self {
        Self {
            data,
            cursor: 0,
            buffer: 0,
            count: 0,
        }
    }

    fn bit(&mut self) -> Result<i32, ImageError> {
        if self.count == 0 {
            self.fill()?;
        }
        self.count -= 1;
        Ok(((self.buffer >> self.count) & 1) as i32)
    }

    fn fill(&mut self) -> Result<(), ImageError> {
        let byte = *self.data.get(self.cursor).ok_or(truncated("the scan"))?;
        self.cursor += 1;
        if byte == 0xff {
            match self.data.get(self.cursor) {
                Some(0) => self.cursor += 1,
                _ => return Err(malformed("scan data marker")),
            }
        }
        self.buffer = u32::from(byte);
        self.count = 8;
        Ok(())
    }

    fn receive(&mut self, size: u32) -> Result<i32, ImageError> {
        if size > 16 {
            return Err(malformed("coefficient size"));
        }
        (0..size).try_fold(0, |value, _| Ok((value << 1) | self.bit()?))
    }

    fn symbol(&mut self, table: &Huffman) -> Result<u8, ImageError> {
        let mut code = 0i32;
        for length in 1..=16 {
            code = (code << 1) | self.bit()?;
            if code <= table.maxcode[length] {
                let index = table.valptr[length] + (code - table.mincode[length]) as usize;
                return table
                    .values
                    .get(index)
                    .copied()
                    .ok_or(malformed("huffman code"));
            }
        }
        Err(malformed("huffman code"))
    }

    /// Drops the partial byte and consumes the `RSTn` marker the interval ends with.
    pub fn restart(&mut self) -> Result<(), ImageError> {
        self.count = 0;
        match self.data.get(self.cursor..self.cursor + 2) {
            Some([0xff, 0xd0..=0xd7]) => {
                self.cursor += 2;
                Ok(())
            }
            _ => Err(malformed("restart marker")),
        }
    }
}

fn extend(value: i32, size: u32) -> i32 {
    if size > 0 && value < (1 << (size - 1)) {
        value - (1 << size) + 1
    } else {
        value
    }
}

fn decode_ac(
    bits: &mut Bits<'_>,
    table: &Huffman,
    block: &mut [i32; 64],
) -> Result<(), ImageError> {
    let mut index = 1;
    while index < 64 {
        let symbol = bits.symbol(table)?;
        let (run, size) = (usize::from(symbol >> 4), u32::from(symbol & 15));
        if size == 0 {
            if run != 15 {
                break;
            }
            index += 16;
            continue;
        }
        index += run;
        let slot = NATURAL_ORDER
            .get(index)
            .ok_or(malformed("coefficient index"))?;
        block[*slot] = extend(bits.receive(size)?, size);
        index += 1;
    }
    Ok(())
}

/// One block's coefficients in natural order: the DC difference added to `previous`, then the AC
/// run/size pairs until end of block.
pub fn decode_block(
    bits: &mut Bits<'_>,
    tables: (&Huffman, &Huffman),
    previous: &mut i32,
) -> Result<[i32; 64], ImageError> {
    let mut block = [0i32; 64];
    let size = u32::from(bits.symbol(tables.0)?);
    *previous += extend(bits.receive(size)?, size);
    block[0] = *previous;
    decode_ac(bits, tables.1, &mut block)?;
    Ok(block)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn small_table() -> Huffman {
        let mut counts = [0u8; 16];
        counts[1] = 1;
        counts[2] = 1;
        Huffman::new(&counts, &[5, 9])
    }

    #[test]
    fn canonical_codes_assign_shorter_lengths_first() {
        // codes 00 -> 5 and 010 -> 9; the bits are 00 010 000
        let mut bits = Bits::new(&[0b0001_0000]);
        let table = small_table();
        assert_eq!(bits.symbol(&table), Ok(5));
        assert_eq!(bits.symbol(&table), Ok(9));
    }

    #[test]
    fn canonical_codes_altered_expectation_does_not_match() {
        let mut bits = Bits::new(&[0b0001_0000]);
        let table = small_table();
        assert_eq!(bits.symbol(&table), Ok(5));
        assert_ne!(bits.symbol(&table), Ok(8));
    }

    #[test]
    fn stuffed_ff_byte_reads_as_eight_one_bits() {
        let mut bits = Bits::new(&[0xff, 0x00, 0x80]);
        assert_eq!(bits.receive(8), Ok(255));
        assert_eq!(bits.receive(1), Ok(1));
    }

    #[test]
    fn a_marker_inside_the_scan_is_refused() {
        let mut bits = Bits::new(&[0xff, 0xd9]);
        assert_eq!(bits.receive(1), Err(malformed("scan data marker")));
    }

    #[test]
    fn extend_maps_small_values_to_negatives() {
        assert_eq!(extend(0, 1), -1);
        assert_eq!(extend(1, 1), 1);
        assert_eq!(extend(2, 3), -5);
        assert_eq!(extend(5, 3), 5);
    }
}
