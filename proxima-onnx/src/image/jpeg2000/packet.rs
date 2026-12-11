//! Tier-2: packet headers in LRCP order, tag trees and bit-stuffed header bits (`t2.c`, `tgt.c`,
//! `bio.c` of OpenJPEG).

use alloc::vec;
use alloc::vec::Vec;

use super::markers::Frame;
use super::{ImageError, malformed, truncated, unsupported};

/// `opj_bio_t`: `window` is `buf`, `bits_left` is `ct`, `position` is `bp - start`.
pub(super) struct BitReader<'bytes> {
    data: &'bytes [u8],
    pub(super) position: usize,
    window: u32,
    bits_left: u32,
}

impl<'bytes> BitReader<'bytes> {
    pub(super) fn new(data: &'bytes [u8]) -> Self {
        Self {
            data,
            position: 0,
            window: 0,
            bits_left: 0,
        }
    }

    /// `opj_bio_bytein`: the byte after a `0xFF` carries 7 bits, its top bit is stuffed.
    fn byte_in(&mut self) -> Result<(), ImageError> {
        self.window = (self.window << 8) & 0xffff;
        self.bits_left = if self.window == 0xff00 { 7 } else { 8 };
        let next = *self
            .data
            .get(self.position)
            .ok_or(truncated("a packet header"))?;
        self.window |= u32::from(next);
        self.position += 1;
        Ok(())
    }

    /// `opj_bio_getbit`.
    pub(super) fn bit(&mut self) -> Result<u32, ImageError> {
        if self.bits_left == 0 {
            self.byte_in()?;
        }
        self.bits_left -= 1;
        Ok((self.window >> self.bits_left) & 1)
    }

    /// `opj_bio_read`: `count` bits, most significant first.
    pub(super) fn read(&mut self, count: u32) -> Result<u32, ImageError> {
        (0..count).try_fold(0u32, |value, _| Ok(value << 1 | self.bit()?))
    }

    /// `opj_bio_inalign`.
    pub(super) fn align(&mut self) -> Result<(), ImageError> {
        if self.window & 0xff == 0xff {
            self.byte_in()?;
        }
        self.bits_left = 0;
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct TagNode {
    value: u32,
    low: u32,
}

/// `opj_tgt_tree_t`: `levels` holds each level's width and first node, leaves first.
pub(super) struct TagTree {
    nodes: Vec<TagNode>,
    levels: Vec<(usize, usize)>,
}

impl TagTree {
    pub(super) fn new(width: usize, height: usize) -> Self {
        let mut levels = Vec::new();
        let (mut across, mut down, mut total) = (width.max(1), height.max(1), 0);
        loop {
            levels.push((across, total));
            total += across * down;
            if across == 1 && down == 1 {
                break;
            }
            across = across.div_ceil(2);
            down = down.div_ceil(2);
        }
        Self {
            nodes: vec![TagNode { value: 999, low: 0 }; total],
            levels,
        }
    }

    #[cfg(test)]
    pub(super) fn value(&self, column: usize, row: usize) -> u32 {
        let (across, first) = self.levels[0];
        self.nodes[first + row * across + column].value
    }

    /// `opj_tgt_decode`: walks root to leaf, `low` carries down the path.
    pub(super) fn decode(
        &mut self,
        bits: &mut BitReader<'_>,
        column: usize,
        row: usize,
        threshold: u32,
    ) -> Result<bool, ImageError> {
        let mut low = 0;
        let mut leaf = 0;
        for (depth, (across, first)) in self.levels.iter().enumerate().rev() {
            leaf = first + (row >> depth) * across + (column >> depth);
            let node = &mut self.nodes[leaf];
            low = low.max(node.low);
            while low < threshold && low < node.value {
                if bits.bit()? == 1 {
                    node.value = low;
                } else {
                    low += 1;
                }
            }
            node.low = low;
        }
        Ok(self.nodes[leaf].value < threshold)
    }
}

pub(super) struct Block {
    pub(super) numbps: u32,
    pub(super) data: Vec<u8>,
}

/// One subband of one resolution; `orient` is OpenJPEG's band orientation (0 LL, 1 HL, 2 LH, 3 HH)
/// and `numbps` its `band->numbps`. There is one code-block and one precinct per subband.
pub(super) struct Band {
    pub(super) orient: usize,
    pub(super) width: usize,
    pub(super) height: usize,
    numbps: u32,
    inclusion: TagTree,
    zero_planes: TagTree,
    pub(super) block: Option<Block>,
}

/// `opj_t2_getnumpasses`.
fn pass_count(bits: &mut BitReader<'_>) -> Result<u32, ImageError> {
    if bits.bit()? == 0 {
        return Ok(1);
    }
    if bits.bit()? == 0 {
        return Ok(2);
    }
    let two_bits = bits.read(2)?;
    if two_bits != 3 {
        return Ok(3 + two_bits);
    }
    let five_bits = bits.read(5)?;
    if five_bits != 31 {
        return Ok(6 + five_bits);
    }
    Ok(37 + bits.read(7)?)
}

impl Band {
    fn is_empty(&self) -> bool {
        self.width == 0 || self.height == 0
    }

    /// `opj_t2_read_packet_header` for one code-block of the first layer: inclusion, zero bit
    /// planes (`i` there is `skipped`), pass count, `Lblock` increments and the length.
    fn read_header(&mut self, bits: &mut BitReader<'_>) -> Result<Option<usize>, ImageError> {
        if !self.inclusion.decode(bits, 0, 0, 1)? {
            return Ok(None);
        }
        let mut skipped = 0;
        while !self.zero_planes.decode(bits, 0, 0, skipped)? {
            skipped += 1;
        }
        let planes = (self.numbps + 1)
            .checked_sub(skipped)
            .filter(|count| *count > 0);
        let planes = planes.ok_or(malformed("zero bit planes"))?;
        let passes = pass_count(bits)?;
        if passes != 3 * planes - 2 {
            return Err(unsupported("code-block coding passes", u64::from(passes)));
        }
        let mut length_bits = 3 + passes.ilog2();
        while bits.bit()? == 1 {
            length_bits += 1;
        }
        if length_bits > 31 {
            return Err(malformed("code-block length bits"));
        }
        let length = bits.read(length_bits)? as usize;
        self.block = Some(Block {
            numbps: planes,
            data: Vec::new(),
        });
        Ok(Some(length))
    }
}

/// `opj_t2_read_packet_header` then `opj_t2_read_packet_data`: returns the bytes consumed.
pub(super) fn read_packet(data: &[u8], bands: &mut [Band]) -> Result<usize, ImageError> {
    let mut bits = BitReader::new(data);
    if bits.bit()? == 0 {
        bits.align()?;
        return Ok(bits.position);
    }
    let mut lengths = Vec::new();
    for (index, band) in bands.iter_mut().enumerate() {
        if band.is_empty() {
            continue;
        }
        if let Some(length) = band.read_header(&mut bits)? {
            lengths.push((index, length));
        }
    }
    bits.align()?;
    let mut next_byte = bits.position;
    for (index, length) in lengths {
        let body = data
            .get(next_byte..next_byte + length)
            .ok_or(truncated("a packet body"))?;
        if let Some(block) = bands[index].block.as_mut() {
            block.data = body.to_vec();
        }
        next_byte += length;
    }
    Ok(next_byte)
}

/// The subbands of `resolution`: LL alone at resolution 0, else HL, LH and HH. `numbps` is
/// `expn + numgbits - 1` with `expn` taken at band number `3 * (resolution - 1) + position + 1`.
pub(super) fn resolution_bands(frame: &Frame, resolution: usize) -> Result<Vec<Band>, ImageError> {
    let shift = frame.levels - resolution;
    let width = frame.width.div_ceil(1 << shift);
    let height = frame.height.div_ceil(1 << shift);
    let shapes = if resolution == 0 {
        vec![(0, width, height)]
    } else {
        let (low_width, low_height) = (width.div_ceil(2), height.div_ceil(2));
        let (high_width, high_height) = (width / 2, height / 2);
        vec![
            (1, high_width, low_height),
            (2, low_width, high_height),
            (3, high_width, high_height),
        ]
    };
    shapes
        .into_iter()
        .enumerate()
        .map(|(position, (orient, band_width, band_height))| {
            let number = if resolution == 0 {
                0
            } else {
                3 * (resolution - 1) + position + 1
            };
            band_of(frame, number, (orient, band_width, band_height))
        })
        .collect()
}

fn band_of(
    frame: &Frame,
    number: usize,
    (orient, width, height): (usize, usize, usize),
) -> Result<Band, ImageError> {
    let exponent = *frame
        .exponents
        .get(number)
        .ok_or(malformed("QCD subband count"))?;
    let blocks = width.div_ceil(frame.block_width) * height.div_ceil(frame.block_height);
    if blocks > 1 {
        return Err(unsupported("code-blocks per subband", blocks as u64));
    }
    let numbps = (exponent + frame.guard_bits)
        .checked_sub(1)
        .ok_or(malformed("QCD exponent"))?;
    Ok(Band {
        orient,
        width,
        height,
        numbps,
        inclusion: TagTree::new(1, 1),
        zero_planes: TagTree::new(1, 1),
        block: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tag_tree_reads_two_leaves_from_a_hand_written_bit_string() {
        let mut tree = TagTree::new(2, 1);
        let mut bits = BitReader::new(&[0b0110_1000]);
        assert!(tree.decode(&mut bits, 0, 0, 3).expect("leaf 0"));
        assert_eq!(tree.value(0, 0), 1);
        assert!(tree.decode(&mut bits, 1, 0, 3).expect("leaf 1"));
        assert_eq!(tree.value(1, 0), 2);
    }

    #[test]
    fn tag_tree_altered_expectation_does_not_match() {
        let mut tree = TagTree::new(2, 1);
        let mut bits = BitReader::new(&[0b0110_1000]);
        tree.decode(&mut bits, 0, 0, 3).expect("leaf 0");
        tree.decode(&mut bits, 1, 0, 3).expect("leaf 1");
        assert_ne!(tree.value(1, 0), 1);
    }

    #[test]
    fn tag_tree_with_no_bits_left_is_truncated() {
        let mut tree = TagTree::new(1, 1);
        let mut bits = BitReader::new(&[]);
        assert_eq!(
            tree.decode(&mut bits, 0, 0, 1),
            Err(truncated("a packet header"))
        );
    }

    #[test]
    fn bit_reader_takes_seven_bits_after_a_ff_byte() {
        let mut bits = BitReader::new(&[0xff, 0x7f, 0x80]);
        assert_eq!(bits.read(8), Ok(0xff));
        assert_eq!(bits.read(7), Ok(0x7f));
        assert_eq!(bits.read(1), Ok(1));
    }

    #[test]
    fn bit_reader_altered_expectation_does_not_match() {
        let mut bits = BitReader::new(&[0xff, 0x7f]);
        bits.read(8).expect("first byte");
        assert_ne!(bits.read(7), Ok(0xff));
    }

    #[test]
    fn pass_count_decodes_the_codeword_table() {
        let mut bits = BitReader::new(&[0b0101_1100]);
        assert_eq!(pass_count(&mut bits), Ok(1));
        assert_eq!(pass_count(&mut bits), Ok(2));
        assert_eq!(pass_count(&mut bits), Ok(5));
    }
}
