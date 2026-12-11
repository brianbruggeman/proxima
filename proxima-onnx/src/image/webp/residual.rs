//! `ParseResiduals`, `GetCoeffs` and `GetLargeValue` of libwebp `dec_vp8_dec.c:411-691` (RFC 6386
//! section 13): the dequantised DCT tokens of one macroblock from its token partition, with the
//! non-zero context carried to the macroblock below and to the right.
//!
//! Names map to libwebp as: `luma_dc_levels` is `dc`, `non_zero_luma` is `non_zero_y`,
//! `non_zero_chroma` is `non_zero_uv`, `Neighbour` is `VP8MB` (`nz` and `nz_dc`), the return value
//! of `parse_macroblock` is the `skip` that `ParseResiduals` returns.

use alloc::vec::Vec;

use super::bool_decoder::BoolDecoder;
use super::header::Proba;
use super::quant::QuantMatrix;
use super::transform::inverse_walsh_hadamard;

const ZIGZAG: [usize; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];
const BANDS: [usize; 17] = [0, 1, 2, 3, 6, 4, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7, 0];
const CATEGORY_3: [u8; 3] = [173, 148, 140];
const CATEGORY_4: [u8; 4] = [176, 155, 140, 135];
const CATEGORY_5: [u8; 5] = [180, 157, 141, 134, 130];
const CATEGORY_6: [u8; 11] = [254, 254, 243, 230, 196, 177, 153, 140, 133, 130, 129];
const COEFFICIENTS: usize = 384;
const BLOCK: usize = 16;
const CHROMA_START: usize = 16 * BLOCK;
const LUMA_AFTER_DC_TYPE: usize = 0;
const LUMA_DC_TYPE: usize = 1;
const CHROMA_TYPE: usize = 2;
const LUMA_SUBBLOCK_TYPE: usize = 3;

type Bands = [[[u8; 11]; 3]; 8];

/// The tokens of one macroblock: 16 luma blocks, then 4 U and 4 V blocks, 16 coefficients each.
pub struct Residuals {
    pub coefficients: [i16; COEFFICIENTS],
    pub non_zero_luma: u32,
    pub non_zero_chroma: u32,
}

#[derive(Clone, Copy, Default)]
struct Neighbour {
    non_zero: u8,
    non_zero_dc: u8,
}

/// The top context (one per macroblock column) and the left context of the macroblock row.
pub struct TokenContext {
    top: Vec<Neighbour>,
    left: Neighbour,
}

impl Default for Residuals {
    fn default() -> Self {
        Self {
            coefficients: [0; COEFFICIENTS],
            non_zero_luma: 0,
            non_zero_chroma: 0,
        }
    }
}

fn large_value(decoder: &mut BoolDecoder<'_>, probability: &[u8; 11]) -> i32 {
    if !decoder.get_bit(probability[3]) {
        if !decoder.get_bit(probability[4]) {
            2
        } else {
            3 + i32::from(decoder.get_bit(probability[5]))
        }
    } else if !decoder.get_bit(probability[6]) {
        if !decoder.get_bit(probability[7]) {
            5 + i32::from(decoder.get_bit(159))
        } else {
            let high = 2 * i32::from(decoder.get_bit(165));
            7 + high + i32::from(decoder.get_bit(145))
        }
    } else {
        let high = usize::from(decoder.get_bit(probability[8]));
        let low = usize::from(decoder.get_bit(probability[9 + high]));
        let category = 2 * high + low;
        let table: &[u8] = match category {
            0 => &CATEGORY_3,
            1 => &CATEGORY_4,
            2 => &CATEGORY_5,
            _ => &CATEGORY_6,
        };
        let value = table.iter().fold(0, |value, &bit_probability| {
            value + value + i32::from(decoder.get_bit(bit_probability))
        });
        value + 3 + (8 << category)
    }
}

/// `GetCoeffsFast`: the position of the last non-zero coefficient plus one, starting at `start`.
fn read_coefficients(
    decoder: &mut BoolDecoder<'_>,
    bands: &Bands,
    context: usize,
    dequant: &[i32; 2],
    start: usize,
    out: &mut [i16],
) -> usize {
    let mut position = start;
    let mut probability = &bands[BANDS[position]][context];
    while position < 16 {
        if !decoder.get_bit(probability[0]) {
            return position;
        }
        while !decoder.get_bit(probability[1]) {
            position += 1;
            probability = &bands[BANDS[position]][0];
            if position == 16 {
                return 16;
            }
        }
        let next = &bands[BANDS[position + 1]];
        let magnitude = if decoder.get_bit(probability[2]) {
            let value = large_value(decoder, probability);
            probability = &next[2];
            value
        } else {
            probability = &next[1];
            1
        };
        let level = decoder.get_signed(magnitude) * dequant[usize::from(position > 0)];
        out[ZIGZAG[position]] = level as i16;
        position += 1;
    }
    16
}

fn nz_code_bits(coded: u32, non_zero: usize, dc_non_zero: bool) -> u32 {
    let code = match non_zero {
        4.. => 3,
        2..=3 => 2,
        _ => u32::from(dc_non_zero),
    };
    (coded << 2) | code
}

struct LumaOutcome {
    non_zero: u32,
    top: u8,
    left: u8,
}

fn parse_luma(
    decoder: &mut BoolDecoder<'_>,
    bands: &Bands,
    quant: &QuantMatrix,
    first: usize,
    neighbours: (u8, u8),
    out: &mut [i16; COEFFICIENTS],
) -> LumaOutcome {
    let mut top = neighbours.0 & 0x0f;
    let mut left = neighbours.1 & 0x0f;
    let mut non_zero = 0u32;
    for row in 0..4 {
        let mut flag = left & 1;
        let mut coded = 0u32;
        for column in 0..4 {
            let context = usize::from(flag + (top & 1));
            let start = (row * 4 + column) * BLOCK;
            let found = read_coefficients(
                decoder,
                bands,
                context,
                &quant.luma,
                first,
                &mut out[start..start + BLOCK],
            );
            flag = u8::from(found > first);
            top = (top >> 1) | (flag << 7);
            coded = nz_code_bits(coded, found, out[start] != 0);
        }
        top >>= 4;
        left = (left >> 1) | (flag << 7);
        non_zero = (non_zero << 8) | coded;
    }
    LumaOutcome {
        non_zero,
        top,
        left: left >> 4,
    }
}

struct ChromaOutcome {
    non_zero: u32,
    top: u32,
    left: u32,
}

fn parse_chroma(
    decoder: &mut BoolDecoder<'_>,
    bands: &Bands,
    quant: &QuantMatrix,
    neighbours: (u8, u8),
    out: &mut [i16; COEFFICIENTS],
) -> ChromaOutcome {
    let mut outcome = ChromaOutcome {
        non_zero: 0,
        top: 0,
        left: 0,
    };
    for channel in [0usize, 2] {
        let mut coded = 0u32;
        let mut top = neighbours.0 >> (4 + channel);
        let mut left = neighbours.1 >> (4 + channel);
        for row in 0..2 {
            let mut flag = left & 1;
            for column in 0..2 {
                let context = usize::from(flag + (top & 1));
                let start = CHROMA_START + (channel * 2 + row * 2 + column) * BLOCK;
                let found = read_coefficients(
                    decoder,
                    bands,
                    context,
                    &quant.chroma,
                    0,
                    &mut out[start..start + BLOCK],
                );
                flag = u8::from(found > 0);
                top = (top >> 1) | (flag << 3);
                coded = nz_code_bits(coded, found, out[start] != 0);
            }
            top >>= 2;
            left = (left >> 1) | (flag << 5);
        }
        outcome.non_zero |= coded << (4 * channel);
        outcome.top |= (u32::from(top) << 4) << channel;
        outcome.left |= u32::from(left & 0xf0) << channel;
    }
    outcome
}

impl TokenContext {
    pub fn new(macroblock_columns: usize) -> Self {
        Self {
            top: alloc::vec![Neighbour::default(); macroblock_columns],
            left: Neighbour::default(),
        }
    }

    /// `VP8InitScanline`: the left context restarts at the beginning of every macroblock row.
    pub fn start_row(&mut self) {
        self.left = Neighbour::default();
    }

    /// The skipped branch of `VP8DecodeMB`: no tokens, contexts cleared (the luma DC context only
    /// when the macroblock has a 16x16 luma block).
    pub fn skip_macroblock(
        &mut self,
        column: usize,
        predicts_luma_per_subblock: bool,
        out: &mut Residuals,
    ) {
        let top = &mut self.top[column];
        top.non_zero = 0;
        self.left.non_zero = 0;
        if !predicts_luma_per_subblock {
            top.non_zero_dc = 0;
            self.left.non_zero_dc = 0;
        }
        out.coefficients = [0; COEFFICIENTS];
        out.non_zero_luma = 0;
        out.non_zero_chroma = 0;
    }

    fn parse_luma_dc(
        &mut self,
        decoder: &mut BoolDecoder<'_>,
        proba: &Proba,
        quant: &QuantMatrix,
        column: usize,
        out: &mut Residuals,
    ) {
        let mut levels = [0i16; 16];
        let context = usize::from(self.top[column].non_zero_dc + self.left.non_zero_dc);
        let found = read_coefficients(
            decoder,
            &proba.bands[LUMA_DC_TYPE],
            context,
            &quant.luma_dc_transform,
            0,
            &mut levels,
        );
        let flag = u8::from(found > 0);
        self.top[column].non_zero_dc = flag;
        self.left.non_zero_dc = flag;
        if found > 1 {
            inverse_walsh_hadamard(&levels, &mut out.coefficients);
        } else {
            let single = ((i32::from(levels[0]) + 3) >> 3) as i16;
            (0..16).for_each(|block| out.coefficients[block * BLOCK] = single);
        }
    }

    /// `ParseResiduals`: returns true when every block of the macroblock has no coefficient.
    pub fn parse_macroblock(
        &mut self,
        decoder: &mut BoolDecoder<'_>,
        proba: &Proba,
        quant: &QuantMatrix,
        column: usize,
        predicts_luma_per_subblock: bool,
        out: &mut Residuals,
    ) -> bool {
        out.coefficients = [0; COEFFICIENTS];
        let (first, luma_type) = if predicts_luma_per_subblock {
            (0, LUMA_SUBBLOCK_TYPE)
        } else {
            self.parse_luma_dc(decoder, proba, quant, column, out);
            (1, LUMA_AFTER_DC_TYPE)
        };
        let neighbours = (self.top[column].non_zero, self.left.non_zero);
        let luma = parse_luma(
            decoder,
            &proba.bands[luma_type],
            quant,
            first,
            neighbours,
            &mut out.coefficients,
        );
        let chroma = parse_chroma(
            decoder,
            &proba.bands[CHROMA_TYPE],
            quant,
            neighbours,
            &mut out.coefficients,
        );
        self.top[column].non_zero = (u32::from(luma.top) | chroma.top) as u8;
        self.left.non_zero = (u32::from(luma.left) | chroma.left) as u8;
        out.non_zero_luma = luma.non_zero;
        out.non_zero_chroma = chroma.non_zero;
        luma.non_zero | chroma.non_zero == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_decision_of_zero_at_the_first_position_ends_the_block_with_no_coefficients() {
        let mut decoder = BoolDecoder::new(&[0x00, 0x00, 0x00, 0x00]).expect("zero bytes");
        let bands = [[[128u8; 11]; 3]; 8];
        let mut out = [0i16; 16];
        let found = read_coefficients(&mut decoder, &bands, 0, &[4, 4], 0, &mut out);
        assert_eq!(found, 0);
        assert_eq!(out, [0; 16]);
    }

    #[test]
    fn altered_expectation_on_the_empty_block_position_is_wrong() {
        let mut decoder = BoolDecoder::new(&[0x00, 0x00, 0x00, 0x00]).expect("zero bytes");
        let bands = [[[128u8; 11]; 3]; 8];
        let mut out = [0i16; 16];
        assert_ne!(
            read_coefficients(&mut decoder, &bands, 0, &[4, 4], 0, &mut out),
            1
        );
    }

    #[test]
    fn non_zero_codes_follow_the_three_ranges_of_the_last_position() {
        assert_eq!(nz_code_bits(0, 4, false), 3);
        assert_eq!(nz_code_bits(0, 3, false), 2);
        assert_eq!(nz_code_bits(0, 2, true), 2);
        assert_eq!(nz_code_bits(0, 1, true), 1);
        assert_eq!(nz_code_bits(0, 0, false), 0);
        assert_eq!(nz_code_bits(0b11, 1, true), 0b1101);
    }

    #[test]
    fn a_skipped_subblock_macroblock_keeps_the_luma_dc_context() {
        let mut context = TokenContext::new(1);
        context.top[0] = Neighbour {
            non_zero: 0xff,
            non_zero_dc: 1,
        };
        let mut out = Residuals::default();
        context.skip_macroblock(0, true, &mut out);
        assert_eq!(context.top[0].non_zero, 0);
        assert_eq!(context.top[0].non_zero_dc, 1);
        context.skip_macroblock(0, false, &mut out);
        assert_eq!(context.top[0].non_zero_dc, 0);
    }
}
