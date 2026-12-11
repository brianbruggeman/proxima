//! `ReconstructRow` of libwebp `dec_frame_dec.c:85-216` and the frame loop `ParseFrame` of
//! `dec_vp8_dec.c:640-690`: for each macroblock the intra prediction is built in a small work
//! buffer, the residual added, and the result copied to the frame planes.
//!
//! The work buffer is libwebp's `yuv_b`: rows are `STRIDE` apart (`BPS`), the luma block sits at
//! `Y_OFF`, U at `U_OFF`, V at `V_OFF`, with one row above and a few columns to the left holding
//! the neighbouring samples (127 above the frame, 129 left of it). `top` is `yuv_t`, the bottom
//! row of the macroblock row above, kept unfiltered because the loop filter runs after the frame.

use alloc::vec::Vec;

use super::CONTAINER;
use super::bool_decoder::BoolDecoder;
use super::header::{FilterKind, Header, Parsed};
use super::loop_filter::{FilterInfo, strengths};
use super::modes::{MacroblockModes, ModeContext};
use super::predict::{
    Block, CHROMA_SIZE, DC_NO_LEFT, DC_NO_TOP, DC_NO_TOP_LEFT, DC_PRED, LUMA_SIZE, STRIDE,
};
use super::residual::{Residuals, TokenContext};
use super::transform::{
    transform_ac3, transform_chroma, transform_chroma_dc, transform_dc, transform_full,
};
use crate::image::ImageError;

const Y_OFFSET: usize = STRIDE + 8;
const U_OFFSET: usize = Y_OFFSET + STRIDE * 16 + STRIDE;
const V_OFFSET: usize = U_OFFSET + 16;
const WORK_SIZE: usize = STRIDE * 17 + STRIDE * 9;
const MACROBLOCK: usize = 16;
const CHROMA_BLOCK: usize = 8;
const COEFFICIENTS_PER_BLOCK: usize = 16;
const CHROMA_U_COEFFICIENTS: usize = 16 * COEFFICIENTS_PER_BLOCK;
const CHROMA_V_COEFFICIENTS: usize = 20 * COEFFICIENTS_PER_BLOCK;
const TOP_RIGHT_ROWS: [usize; 3] = [3, 7, 11];

/// The three planes of the macroblock-aligned frame; chroma is half size in each direction.
pub struct Planes {
    pub luma: Vec<u8>,
    pub chroma_u: Vec<u8>,
    pub chroma_v: Vec<u8>,
    pub luma_stride: usize,
    pub chroma_stride: usize,
}

/// A reconstructed, not yet loop-filtered frame.
pub struct Frame {
    pub planes: Planes,
    pub width: usize,
    pub height: usize,
    pub macroblock_columns: usize,
    pub filter_info: Vec<FilterInfo>,
}

#[derive(Clone, Copy, Default)]
struct TopSamples {
    luma: [u8; MACROBLOCK],
    chroma_u: [u8; CHROMA_BLOCK],
    chroma_v: [u8; CHROMA_BLOCK],
}

struct Reconstructor {
    work: Vec<u8>,
    top: Vec<TopSamples>,
    columns: usize,
    rows: usize,
}

impl Planes {
    fn new(columns: usize, rows: usize) -> Self {
        let luma_stride = columns * MACROBLOCK;
        let chroma_stride = columns * CHROMA_BLOCK;
        Self {
            luma: alloc::vec![0; luma_stride * rows * MACROBLOCK],
            chroma_u: alloc::vec![0; chroma_stride * rows * CHROMA_BLOCK],
            chroma_v: alloc::vec![0; chroma_stride * rows * CHROMA_BLOCK],
            luma_stride,
            chroma_stride,
        }
    }
}

/// `CheckMode`: the DC predictor is replaced by the variant that ignores the missing edges.
fn check_mode(column: usize, row: usize, mode: u8) -> u8 {
    match (mode, column == 0, row == 0) {
        (DC_PRED, true, true) => DC_NO_TOP_LEFT,
        (DC_PRED, true, false) => DC_NO_LEFT,
        (DC_PRED, false, true) => DC_NO_TOP,
        _ => mode,
    }
}

fn transform_luma_block(residuals: &Residuals, index: usize, work: &mut [u8], origin: usize) {
    let code = (residuals.non_zero_luma << (2 * index)) >> 30;
    let coefficients = &residuals.coefficients[index * COEFFICIENTS_PER_BLOCK..];
    match code {
        3 => transform_full(coefficients, work, origin),
        2 => transform_ac3(coefficients, work, origin),
        1 => transform_dc(coefficients, work, origin),
        _ => {}
    }
}

fn transform_chroma_blocks(bits: u32, coefficients: &[i16], work: &mut [u8], origin: usize) {
    if bits & 0xff == 0 {
        return;
    }
    if bits & 0xaa != 0 {
        transform_chroma(coefficients, work, origin);
    } else {
        transform_chroma_dc(coefficients, work, origin);
    }
}

fn luma_block_origin(index: usize) -> usize {
    Y_OFFSET + (index % 4) * 4 + (index / 4) * 4 * STRIDE
}

impl Reconstructor {
    fn new(columns: usize, rows: usize) -> Self {
        Self {
            work: alloc::vec![0; WORK_SIZE],
            top: alloc::vec![TopSamples::default(); columns],
            columns,
            rows,
        }
    }

    fn start_row(&mut self, row: usize) {
        for line in 0..MACROBLOCK {
            self.work[Y_OFFSET + line * STRIDE - 1] = 129;
        }
        for line in 0..CHROMA_BLOCK {
            self.work[U_OFFSET + line * STRIDE - 1] = 129;
            self.work[V_OFFSET + line * STRIDE - 1] = 129;
        }
        if row > 0 {
            for origin in [Y_OFFSET, U_OFFSET, V_OFFSET] {
                self.work[origin - STRIDE - 1] = 129;
            }
        } else {
            self.work[Y_OFFSET - STRIDE - 1..][..MACROBLOCK + 5].fill(127);
            self.work[U_OFFSET - STRIDE - 1..][..CHROMA_BLOCK + 1].fill(127);
            self.work[V_OFFSET - STRIDE - 1..][..CHROMA_BLOCK + 1].fill(127);
        }
    }

    fn rotate_left_samples(&mut self) {
        for line in 0..=MACROBLOCK {
            let base = Y_OFFSET - STRIDE + line * STRIDE;
            self.work.copy_within(base + 12..base + 16, base - 4);
        }
        for line in 0..=CHROMA_BLOCK {
            for origin in [U_OFFSET, V_OFFSET] {
                let base = origin - STRIDE + line * STRIDE;
                self.work.copy_within(base + 4..base + 8, base - 4);
            }
        }
    }

    fn load_top_samples(&mut self, column: usize) {
        let top = self.top[column];
        self.work[Y_OFFSET - STRIDE..][..MACROBLOCK].copy_from_slice(&top.luma);
        self.work[U_OFFSET - STRIDE..][..CHROMA_BLOCK].copy_from_slice(&top.chroma_u);
        self.work[V_OFFSET - STRIDE..][..CHROMA_BLOCK].copy_from_slice(&top.chroma_v);
    }

    fn load_top_right(&mut self, column: usize, row: usize) {
        let top_right = Y_OFFSET - STRIDE + MACROBLOCK;
        if row > 0 {
            let source = if column + 1 >= self.columns {
                [self.top[column].luma[15]; 4]
            } else {
                let mut next = [0u8; 4];
                next.copy_from_slice(&self.top[column + 1].luma[..4]);
                next
            };
            self.work[top_right..top_right + 4].copy_from_slice(&source);
        }
        let replicated: [u8; 4] = [0, 1, 2, 3].map(|index| self.work[top_right + index]);
        for line in TOP_RIGHT_ROWS {
            self.work[top_right + (line + 1) * STRIDE..][..4].copy_from_slice(&replicated);
        }
    }

    fn predict_luma(
        &mut self,
        position: (usize, usize),
        modes: &MacroblockModes,
        residuals: &Residuals,
    ) {
        if modes.predicts_luma_per_subblock {
            self.load_top_right(position.0, position.1);
            for (index, &mode) in modes.luma.iter().enumerate() {
                let origin = luma_block_origin(index);
                Block::new(&mut self.work, origin).predict_subblock(mode);
                transform_luma_block(residuals, index, &mut self.work, origin);
            }
            return;
        }
        let mode = check_mode(position.0, position.1, modes.luma[0]);
        Block::new(&mut self.work, Y_OFFSET).predict_square(LUMA_SIZE, mode);
        if residuals.non_zero_luma != 0 {
            for index in 0..16 {
                transform_luma_block(residuals, index, &mut self.work, luma_block_origin(index));
            }
        }
    }

    fn predict_chroma(&mut self, position: (usize, usize), mode: u8, residuals: &Residuals) {
        let mode = check_mode(position.0, position.1, mode);
        for origin in [U_OFFSET, V_OFFSET] {
            Block::new(&mut self.work, origin).predict_square(CHROMA_SIZE, mode);
        }
        let bits = residuals.non_zero_chroma;
        let u_coefficients = &residuals.coefficients[CHROMA_U_COEFFICIENTS..];
        transform_chroma_blocks(bits, u_coefficients, &mut self.work, U_OFFSET);
        let v_coefficients = &residuals.coefficients[CHROMA_V_COEFFICIENTS..];
        transform_chroma_blocks(bits >> 8, v_coefficients, &mut self.work, V_OFFSET);
    }

    fn stash_top_samples(&mut self, column: usize) {
        let top = &mut self.top[column];
        top.luma
            .copy_from_slice(&self.work[Y_OFFSET + 15 * STRIDE..][..MACROBLOCK]);
        top.chroma_u
            .copy_from_slice(&self.work[U_OFFSET + 7 * STRIDE..][..CHROMA_BLOCK]);
        top.chroma_v
            .copy_from_slice(&self.work[V_OFFSET + 7 * STRIDE..][..CHROMA_BLOCK]);
    }

    fn export(&self, planes: &mut Planes, column: usize, row: usize) {
        for line in 0..MACROBLOCK {
            let target = (row * MACROBLOCK + line) * planes.luma_stride + column * MACROBLOCK;
            planes.luma[target..target + MACROBLOCK]
                .copy_from_slice(&self.work[Y_OFFSET + line * STRIDE..][..MACROBLOCK]);
        }
        for line in 0..CHROMA_BLOCK {
            let target = (row * CHROMA_BLOCK + line) * planes.chroma_stride + column * CHROMA_BLOCK;
            planes.chroma_u[target..target + CHROMA_BLOCK]
                .copy_from_slice(&self.work[U_OFFSET + line * STRIDE..][..CHROMA_BLOCK]);
            planes.chroma_v[target..target + CHROMA_BLOCK]
                .copy_from_slice(&self.work[V_OFFSET + line * STRIDE..][..CHROMA_BLOCK]);
        }
    }

    fn macroblock(
        &mut self,
        planes: &mut Planes,
        position: (usize, usize),
        modes: &MacroblockModes,
        residuals: &Residuals,
    ) {
        let (column, row) = position;
        if column > 0 {
            self.rotate_left_samples();
        }
        if row > 0 {
            self.load_top_samples(column);
        }
        self.predict_luma(position, modes, residuals);
        self.predict_chroma(position, modes.chroma, residuals);
        if row + 1 < self.rows {
            self.stash_top_samples(column);
        }
        self.export(planes, column, row);
    }
}

fn truncated_tokens() -> ImageError {
    ImageError::Truncated {
        container: CONTAINER,
        what: "a token partition",
    }
}

/// `VP8DecodeMB`: the tokens of one macroblock, or the skipped branch; true when no block has a
/// coefficient (the `skip` that decides the inner-edge filtering).
fn decode_tokens(
    context: &mut TokenContext,
    decoder: &mut BoolDecoder<'_>,
    header: &Header,
    column: usize,
    modes: &MacroblockModes,
    residuals: &mut Residuals,
) -> Result<bool, ImageError> {
    let skipped = if header.proba.use_skip && modes.skip {
        context.skip_macroblock(column, modes.predicts_luma_per_subblock, residuals);
        true
    } else {
        context.parse_macroblock(
            decoder,
            &header.proba,
            &header.quant[modes.segment],
            column,
            modes.predicts_luma_per_subblock,
            residuals,
        )
    };
    if decoder.end_reached() {
        return Err(truncated_tokens());
    }
    Ok(skipped)
}

/// Parses and reconstructs every macroblock of the key frame, row by row.
pub fn decode_frame(parsed: Parsed<'_>) -> Result<Frame, ImageError> {
    let Parsed {
        header,
        mut modes,
        mut tokens,
    } = parsed;
    let columns = header.width.div_ceil(MACROBLOCK);
    let rows = header.height.div_ceil(MACROBLOCK);
    let table = strengths(&header.filter, &header.segment);
    let filtering = header.filter.kind() != FilterKind::Off;
    let mut mode_context = ModeContext::new(columns);
    let mut token_context = TokenContext::new(columns);
    let mut reconstructor = Reconstructor::new(columns, rows);
    let mut planes = Planes::new(columns, rows);
    let mut filter_info = Vec::new();
    let mut row_modes = Vec::with_capacity(columns);
    let mut residuals = Residuals::default();
    let partitions = tokens.len();
    for row in 0..rows {
        mode_context.parse_row(&mut modes, &header, &mut row_modes)?;
        token_context.start_row();
        reconstructor.start_row(row);
        let decoder = &mut tokens[row & (partitions - 1)];
        for (column, macroblock) in row_modes.iter().enumerate() {
            let skipped = decode_tokens(
                &mut token_context,
                decoder,
                &header,
                column,
                macroblock,
                &mut residuals,
            )?;
            if filtering {
                let subblocks = usize::from(macroblock.predicts_luma_per_subblock);
                filter_info.push(table[macroblock.segment][subblocks].or_inner(!skipped));
            }
            reconstructor.macroblock(&mut planes, (column, row), macroblock, &residuals);
        }
    }
    Ok(Frame {
        planes,
        width: header.width,
        height: header.height,
        macroblock_columns: columns,
        filter_info,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dc_prediction_at_the_frame_corner_ignores_both_missing_edges() {
        assert_eq!(check_mode(0, 0, DC_PRED), DC_NO_TOP_LEFT);
        assert_eq!(check_mode(0, 3, DC_PRED), DC_NO_LEFT);
        assert_eq!(check_mode(2, 0, DC_PRED), DC_NO_TOP);
        assert_eq!(check_mode(2, 3, DC_PRED), DC_PRED);
    }

    #[test]
    fn a_lone_macroblock_with_no_residual_is_mid_grey_in_every_plane() {
        let mut reconstructor = Reconstructor::new(1, 1);
        let mut planes = Planes::new(1, 1);
        reconstructor.start_row(0);
        let modes = MacroblockModes::default();
        let residuals = Residuals::default();
        reconstructor.macroblock(&mut planes, (0, 0), &modes, &residuals);
        assert!(planes.luma.iter().all(|&sample| sample == 0x80));
        assert!(planes.chroma_u.iter().all(|&sample| sample == 0x80));
        assert!(planes.chroma_v.iter().all(|&sample| sample == 0x80));
    }

    #[test]
    fn altered_expectation_on_the_grey_level_is_wrong() {
        let mut reconstructor = Reconstructor::new(1, 1);
        let mut planes = Planes::new(1, 1);
        reconstructor.start_row(0);
        let (modes, residuals) = (MacroblockModes::default(), Residuals::default());
        reconstructor.macroblock(&mut planes, (0, 0), &modes, &residuals);
        assert_ne!(planes.luma[0], 127);
    }

    #[test]
    fn the_work_buffer_regions_do_not_overlap() {
        assert_eq!(Y_OFFSET, 40);
        assert_eq!(U_OFFSET, 584);
        assert_eq!(V_OFFSET, 600);
        assert_eq!(V_OFFSET + 7 * STRIDE + CHROMA_BLOCK, WORK_SIZE);
    }
}
