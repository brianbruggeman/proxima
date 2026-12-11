//! `ParseIntraMode` and `VP8ParseIntraModeRow` of libwebp `dec_tree_dec.c:240-345` (RFC 6386
//! section 11): the per-macroblock segment id, skip flag, luma prediction modes and chroma mode,
//! read from the first partition.
//!
//! libwebp's `is_i4x4` is `predicts_luma_per_subblock` here. The hard-coded trees of the C are
//! ported as written: `VP8GetBit(br, 145)` for the subblock flag, `156/128/163` for the 16x16 luma
//! tree and `142/114/183` for the chroma tree. The 4x4 mode tree is indexed by the modes above and
//! to the left (`kBModesProba`), with `top` and `left` carrying the context across macroblocks.

use alloc::vec::Vec;

use super::CONTAINER;
use super::bmode_proba::BMODES_PROBA;
use super::bool_decoder::BoolDecoder;
use super::header::Header;
use super::predict::{DC_PRED, HE_PRED, TM_PRED, VE_PRED};
use crate::image::ImageError;

const SUBBLOCK_FLAG_PROBABILITY: u8 = 145;

/// The modes of one macroblock. `luma[0]` alone is meaningful unless `predicts_luma_per_subblock`.
#[derive(Debug, Clone, Copy, Default)]
pub struct MacroblockModes {
    pub segment: usize,
    pub skip: bool,
    pub predicts_luma_per_subblock: bool,
    pub luma: [u8; 16],
    pub chroma: u8,
}

/// `intra_t` and `intra_l`: the subblock modes along the top and left edges of the next block.
pub struct ModeContext {
    top: Vec<u8>,
    left: [u8; 4],
}

fn truncated() -> ImageError {
    ImageError::Truncated {
        container: CONTAINER,
        what: "the first partition",
    }
}

fn parse_segment(decoder: &mut BoolDecoder<'_>, probabilities: &[u8; 3]) -> usize {
    if decoder.get_bit(probabilities[0]) {
        usize::from(decoder.get_bit(probabilities[2])) + 2
    } else {
        usize::from(decoder.get_bit(probabilities[1]))
    }
}

fn parse_luma16_mode(decoder: &mut BoolDecoder<'_>) -> u8 {
    if decoder.get_bit(156) {
        if decoder.get_bit(128) {
            TM_PRED
        } else {
            HE_PRED
        }
    } else if decoder.get_bit(163) {
        VE_PRED
    } else {
        DC_PRED
    }
}

fn parse_chroma_mode(decoder: &mut BoolDecoder<'_>) -> u8 {
    if !decoder.get_bit(142) {
        DC_PRED
    } else if !decoder.get_bit(114) {
        VE_PRED
    } else if decoder.get_bit(183) {
        TM_PRED
    } else {
        HE_PRED
    }
}

fn parse_subblock_mode(decoder: &mut BoolDecoder<'_>, probability: &[u8; 9]) -> u8 {
    if !decoder.get_bit(probability[0]) {
        0
    } else if !decoder.get_bit(probability[1]) {
        1
    } else if !decoder.get_bit(probability[2]) {
        2
    } else if !decoder.get_bit(probability[3]) {
        if !decoder.get_bit(probability[4]) {
            3
        } else if !decoder.get_bit(probability[5]) {
            4
        } else {
            5
        }
    } else if !decoder.get_bit(probability[6]) {
        6
    } else if !decoder.get_bit(probability[7]) {
        7
    } else if !decoder.get_bit(probability[8]) {
        8
    } else {
        9
    }
}

impl ModeContext {
    pub fn new(macroblock_columns: usize) -> Self {
        Self {
            top: alloc::vec![DC_PRED; 4 * macroblock_columns],
            left: [DC_PRED; 4],
        }
    }

    fn parse_subblock_modes(&mut self, decoder: &mut BoolDecoder<'_>, column: usize) -> [u8; 16] {
        let mut modes = [0u8; 16];
        for row in 0..4 {
            let mut left_mode = self.left[row];
            for x_index in 0..4 {
                let above = self.top[4 * column + x_index];
                let probability = &BMODES_PROBA[usize::from(above)][usize::from(left_mode)];
                left_mode = parse_subblock_mode(decoder, probability);
                self.top[4 * column + x_index] = left_mode;
                modes[row * 4 + x_index] = left_mode;
            }
            self.left[row] = left_mode;
        }
        modes
    }

    fn parse_macroblock(
        &mut self,
        decoder: &mut BoolDecoder<'_>,
        header: &Header,
        column: usize,
    ) -> MacroblockModes {
        let mut modes = MacroblockModes::default();
        if header.segment.update_map {
            modes.segment = parse_segment(decoder, &header.proba.segments);
        }
        if header.proba.use_skip {
            modes.skip = decoder.get_bit(header.proba.skip_probability);
        }
        modes.predicts_luma_per_subblock = !decoder.get_bit(SUBBLOCK_FLAG_PROBABILITY);
        if modes.predicts_luma_per_subblock {
            modes.luma = self.parse_subblock_modes(decoder, column);
        } else {
            let mode = parse_luma16_mode(decoder);
            modes.luma[0] = mode;
            self.top[4 * column..4 * column + 4].fill(mode);
            self.left = [mode; 4];
        }
        modes.chroma = parse_chroma_mode(decoder);
        modes
    }

    /// `VP8ParseIntraModeRow` plus `VP8InitScanline`'s reset of the left modes: one row of
    /// macroblocks, refused when the first partition ran out.
    pub fn parse_row(
        &mut self,
        decoder: &mut BoolDecoder<'_>,
        header: &Header,
        row: &mut Vec<MacroblockModes>,
    ) -> Result<(), ImageError> {
        self.left = [DC_PRED; 4];
        row.clear();
        for column in 0..self.top.len() / 4 {
            row.push(self.parse_macroblock(decoder, header, column));
        }
        if decoder.end_reached() {
            return Err(truncated());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chroma_tree_reads_dc_when_the_first_decision_is_zero() {
        let mut decoder = BoolDecoder::new(&[0x00, 0x00, 0x00, 0x00]).expect("zero bytes");
        assert_eq!(parse_chroma_mode(&mut decoder), DC_PRED);
    }

    #[test]
    fn altered_expectation_on_the_chroma_tree_is_wrong() {
        let mut decoder = BoolDecoder::new(&[0x00, 0x00, 0x00, 0x00]).expect("zero bytes");
        assert_ne!(parse_chroma_mode(&mut decoder), TM_PRED);
    }

    #[test]
    fn subblock_tree_reads_the_dc_mode_when_the_first_decision_is_zero() {
        let mut decoder = BoolDecoder::new(&[0x00, 0x00, 0x00, 0x00]).expect("zero bytes");
        assert_eq!(parse_subblock_mode(&mut decoder, &BMODES_PROBA[0][0]), 0);
    }

    #[test]
    fn a_new_context_starts_every_edge_at_the_dc_mode() {
        let context = ModeContext::new(3);
        assert_eq!(context.top, [DC_PRED; 12]);
        assert_eq!(context.left, [DC_PRED; 4]);
    }
}
