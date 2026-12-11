//! Tier-1: the EBCOT significance, refinement and cleanup passes for code-block style 0
//! (`t1.c`, `t1_luts.h` of OpenJPEG). Flags are per sample in a one-sample border so neighbours
//! need no bounds checks; `OpenJPEG` packs the same state into `flags` words.

use alloc::vec;
use alloc::vec::Vec;

use super::mq::{CONTEXT_RUN, CONTEXT_UNIFORM, Decoder};
use super::packet::Band;

const SIGNIFICANT: u8 = 1;
const NEGATIVE: u8 = 2;
const VISITED: u8 = 4;
const REFINED: u8 = 8;
const CONTEXT_MAGNITUDE: usize = 14;

struct Plane {
    width: usize,
    height: usize,
    stride: usize,
    flags: Vec<u8>,
    magnitude: Vec<u32>,
}

/// Horizontal, vertical and diagonal significant-neighbour counts.
struct Neighbours {
    across: usize,
    down: usize,
    diagonal: usize,
}

impl Plane {
    fn new(width: usize, height: usize) -> Self {
        let stride = width + 2;
        let cells = stride * (height + 2);
        Self {
            width,
            height,
            stride,
            flags: vec![0; cells],
            magnitude: vec![0; cells],
        }
    }

    fn at(&self, column: usize, row: usize) -> usize {
        (row + 1) * self.stride + column + 1
    }

    fn significant(&self, index: usize) -> usize {
        usize::from(self.flags[index] & SIGNIFICANT)
    }

    fn neighbours(&self, index: usize) -> Neighbours {
        let stride = self.stride;
        Neighbours {
            across: self.significant(index - 1) + self.significant(index + 1),
            down: self.significant(index - stride) + self.significant(index + stride),
            diagonal: self.significant(index - stride - 1)
                + self.significant(index - stride + 1)
                + self.significant(index + stride - 1)
                + self.significant(index + stride + 1),
        }
    }

    /// `lut_ctxno_zc`: the zero-coding context; HL swaps the axes, HH keys on the diagonals.
    fn zero_context(&self, index: usize, orient: usize) -> usize {
        let near = self.neighbours(index);
        match orient {
            3 => diagonal_context(near.across + near.down, near.diagonal),
            1 => axis_context(near.down, near.across, near.diagonal),
            _ => axis_context(near.across, near.down, near.diagonal),
        }
    }

    fn contribution(&self, index: usize) -> i32 {
        let flags = self.flags[index];
        match (flags & SIGNIFICANT != 0, flags & NEGATIVE != 0) {
            (false, _) => 0,
            (true, false) => 1,
            (true, true) => -1,
        }
    }

    /// `opj_t1_getctxno_sc` and `opj_t1_getspb`: the sign context and the xor bit.
    fn sign_context(&self, index: usize) -> (usize, u32) {
        let stride = self.stride;
        let across = (self.contribution(index - 1) + self.contribution(index + 1)).clamp(-1, 1);
        let down =
            (self.contribution(index - stride) + self.contribution(index + stride)).clamp(-1, 1);
        match (across, down) {
            (1, 1) => (13, 0),
            (1, 0) => (12, 0),
            (1, -1) => (11, 0),
            (0, 1) => (10, 0),
            (0, 0) => (9, 0),
            (0, -1) => (10, 1),
            (-1, 1) => (11, 1),
            (-1, 0) => (12, 1),
            _ => (13, 1),
        }
    }

    fn become_significant(&mut self, coder: &mut Decoder<'_>, index: usize, plane: u32) {
        let (context, flip) = self.sign_context(index);
        let negative = coder.decode(context) ^ flip == 1;
        self.flags[index] |= SIGNIFICANT | if negative { NEGATIVE } else { 0 };
        self.magnitude[index] = 1 << plane;
    }

    fn isolated(&self, index: usize) -> bool {
        let near = self.neighbours(index);
        self.flags[index] & (SIGNIFICANT | VISITED) == 0
            && near.across + near.down + near.diagonal == 0
    }

    /// Stripes of four rows, columns left to right, rows top to bottom within a stripe.
    fn scan(&self) -> Vec<(usize, usize)> {
        let (width, height) = (self.width, self.height);
        (0..height)
            .step_by(4)
            .flat_map(|top| {
                (0..width).flat_map(move |column| {
                    (top..(top + 4).min(height)).map(move |row| (column, row))
                })
            })
            .collect()
    }

    /// `opj_t1_dec_sigpass_mqc`.
    fn significance_pass(&mut self, coder: &mut Decoder<'_>, orient: usize, plane: u32) {
        for (column, row) in self.scan() {
            let index = self.at(column, row);
            let context = self.zero_context(index, orient);
            if self.flags[index] & SIGNIFICANT == 0 && context != 0 {
                if coder.decode(context) == 1 {
                    self.become_significant(coder, index, plane);
                }
                self.flags[index] |= VISITED;
            }
        }
    }

    /// `opj_t1_dec_refpass_mqc`: context 14, 15 or 16 by first refinement and neighbours.
    fn refinement_pass(&mut self, coder: &mut Decoder<'_>, plane: u32) {
        for (column, row) in self.scan() {
            let index = self.at(column, row);
            if self.flags[index] & (SIGNIFICANT | VISITED) != SIGNIFICANT {
                continue;
            }
            let near = self.neighbours(index);
            let context = match (
                self.flags[index] & REFINED != 0,
                near.across + near.down + near.diagonal,
            ) {
                (true, _) => CONTEXT_MAGNITUDE + 2,
                (false, 0) => CONTEXT_MAGNITUDE,
                (false, _) => CONTEXT_MAGNITUDE + 1,
            };
            self.magnitude[index] += coder.decode(context) << plane;
            self.flags[index] |= REFINED;
        }
    }

    /// `opj_t1_dec_clnpass`, one stripe column, with the run-length mode of `agg`.
    fn cleanup_column(
        &mut self,
        coder: &mut Decoder<'_>,
        orient: usize,
        plane: u32,
        (column, top): (usize, usize),
    ) {
        let bottom = (top + 4).min(self.height);
        let mut start = top;
        let whole = top + 4 <= self.height;
        if whole && (top..top + 4).all(|row| self.isolated(self.at(column, row))) {
            if coder.decode(CONTEXT_RUN) == 0 {
                return;
            }
            let high = coder.decode(CONTEXT_UNIFORM);
            let low = coder.decode(CONTEXT_UNIFORM);
            let run = (high << 1 | low) as usize;
            let index = self.at(column, top + run);
            self.become_significant(coder, index, plane);
            start = top + run + 1;
        }
        for row in start..bottom {
            let index = self.at(column, row);
            let context = self.zero_context(index, orient);
            if self.flags[index] & (SIGNIFICANT | VISITED) == 0 && coder.decode(context) == 1 {
                self.become_significant(coder, index, plane);
            }
        }
    }

    fn cleanup_pass(&mut self, coder: &mut Decoder<'_>, orient: usize, plane: u32) {
        for top in (0..self.height).step_by(4) {
            for column in 0..self.width {
                self.cleanup_column(coder, orient, plane, (column, top));
            }
        }
        self.flags.iter_mut().for_each(|flag| *flag &= !VISITED);
    }

    fn coefficients(&self) -> Vec<i32> {
        (0..self.height)
            .flat_map(|row| (0..self.width).map(move |column| (column, row)))
            .map(|(column, row)| {
                let index = self.at(column, row);
                let value = self.magnitude[index] as i32;
                if self.flags[index] & NEGATIVE != 0 {
                    -value
                } else {
                    value
                }
            })
            .collect()
    }
}

/// Table D.1 of the standard for LL and LH (and HL with the axes swapped).
fn axis_context(primary: usize, secondary: usize, diagonal: usize) -> usize {
    match (primary, secondary, diagonal) {
        (2, _, _) => 8,
        (1, 1.., _) => 7,
        (1, 0, 1..) => 6,
        (1, 0, 0) => 5,
        (0, 2, _) => 4,
        (0, 1, _) => 3,
        (0, 0, 2..) => 2,
        (0, 0, 1) => 1,
        _ => 0,
    }
}

/// Table D.1 of the standard for HH.
fn diagonal_context(axes: usize, diagonal: usize) -> usize {
    match (diagonal, axes) {
        (3.., _) => 8,
        (2, 1..) => 7,
        (2, 0) => 6,
        (1, 2..) => 5,
        (1, 1) => 4,
        (1, 0) => 3,
        (0, 2..) => 2,
        (0, 1) => 1,
        _ => 0,
    }
}

impl Band {
    /// `opj_t1_decode_cblk` for style 0 and a reversible stream: the cleanup pass of the top
    /// plane, then significance, refinement and cleanup for each plane below it. A band without
    /// an included code-block is all zeros.
    pub(super) fn decode_coefficients(&self) -> Vec<i32> {
        let Some(block) = &self.block else {
            return vec![0; self.width * self.height];
        };
        let mut plane = Plane::new(self.width, self.height);
        let mut coder = Decoder::new(&block.data);
        for bitplane in (0..block.numbps).rev() {
            if bitplane + 1 != block.numbps {
                plane.significance_pass(&mut coder, self.orient, bitplane);
                plane.refinement_pass(&mut coder, bitplane);
            }
            plane.cleanup_pass(&mut coder, self.orient, bitplane);
        }
        plane.coefficients()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_context_of_an_isolated_sample_is_zero() {
        let plane = Plane::new(4, 4);
        assert_eq!(plane.zero_context(plane.at(1, 1), 0), 0);
    }

    #[test]
    fn a_significant_left_neighbour_gives_horizontal_context_five_in_ll_and_three_in_hl() {
        let mut plane = Plane::new(4, 4);
        let left = plane.at(0, 1);
        plane.flags[left] |= SIGNIFICANT;
        let sample = plane.at(1, 1);
        assert_eq!(plane.zero_context(sample, 0), 5);
        assert_eq!(plane.zero_context(sample, 1), 3);
    }

    #[test]
    fn altered_orientation_gives_a_different_context() {
        let mut plane = Plane::new(4, 4);
        let left = plane.at(0, 1);
        plane.flags[left] |= SIGNIFICANT;
        let sample = plane.at(1, 1);
        assert_ne!(plane.zero_context(sample, 0), plane.zero_context(sample, 1));
    }

    #[test]
    fn two_negative_horizontal_neighbours_give_sign_context_twelve_with_a_flip() {
        let mut plane = Plane::new(4, 4);
        for column in [0, 2] {
            let neighbour = plane.at(column, 1);
            plane.flags[neighbour] |= SIGNIFICANT | NEGATIVE;
        }
        assert_eq!(plane.sign_context(plane.at(1, 1)), (12, 1));
    }
}
