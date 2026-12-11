//! The intra predictors of libwebp `dsp_dec.c:182-488`: whole-macroblock luma, chroma and the ten
//! subblock luma modes, each writing into the work buffer from the samples above and to the left of
//! the block (`dst[-1]`, `dst[-BPS]`, `dst[-1 - BPS]`).
//!
//! Names map to libwebp as: `STRIDE` is `BPS`; the subblock samples `A` to `H` are `top(0)` to
//! `top(7)`, `I` to `L` are `left(0)` to `left(3)` and `X` is `top_left`; `DST(x, y)` is
//! `set(x, y, ..)`. The square modes use libwebp's mode numbers, where 4, 5 and 6 are the DC
//! variants with the top, the left or both missing (`B_DC_PRED_NOTOP` and friends,
//! `dec_common_dec.h:40-42`).

pub const STRIDE: usize = 32;
pub const DC_PRED: u8 = 0;
pub const TM_PRED: u8 = 1;
pub const VE_PRED: u8 = 2;
pub const HE_PRED: u8 = 3;
pub const DC_NO_TOP: u8 = 4;
pub const DC_NO_LEFT: u8 = 5;
pub const DC_NO_TOP_LEFT: u8 = 6;
pub const LUMA_SIZE: usize = 16;
pub const CHROMA_SIZE: usize = 8;
const SUBBLOCK_SIZE: usize = 4;

/// The block a predictor fills: its top-left sample sits at `origin` in `buf`.
pub struct Block<'buf> {
    buf: &'buf mut [u8],
    origin: usize,
}

fn average3(first: i32, second: i32, third: i32) -> i32 {
    (first + 2 * second + third + 2) >> 2
}

fn average2(first: i32, second: i32) -> i32 {
    (first + second + 1) >> 1
}

impl<'buf> Block<'buf> {
    pub fn new(buf: &'buf mut [u8], origin: usize) -> Self {
        Self { buf, origin }
    }

    fn top(&self, x_offset: usize) -> i32 {
        i32::from(self.buf[self.origin - STRIDE + x_offset])
    }

    fn left(&self, y_offset: usize) -> i32 {
        i32::from(self.buf[self.origin + y_offset * STRIDE - 1])
    }

    fn top_left(&self) -> i32 {
        i32::from(self.buf[self.origin - STRIDE - 1])
    }

    fn set(&mut self, x_offset: usize, y_offset: usize, value: i32) {
        self.buf[self.origin + x_offset + y_offset * STRIDE] = value as u8;
    }

    fn fill_cells(&mut self, cells: &[(usize, usize)], value: i32) {
        for &(x_offset, y_offset) in cells {
            self.set(x_offset, y_offset, value);
        }
    }

    fn fill_square(&mut self, size: usize, value: i32) {
        for row in 0..size {
            let start = self.origin + row * STRIDE;
            self.buf[start..start + size].fill(value as u8);
        }
    }

    fn true_motion(&mut self, size: usize) {
        let corner = self.top_left();
        for row in 0..size {
            let left = self.left(row);
            for column in 0..size {
                let value = (self.top(column) + left - corner).clamp(0, 255);
                self.set(column, row, value);
            }
        }
    }

    fn vertical(&mut self, size: usize) {
        for row in 0..size {
            for column in 0..size {
                self.set(column, row, self.top(column));
            }
        }
    }

    fn horizontal(&mut self, size: usize) {
        for row in 0..size {
            let left = self.left(row);
            (0..size).for_each(|column| self.set(column, row, left));
        }
    }

    fn average_dc(&mut self, size: usize, mode: u8) {
        let top_sum: i32 = (0..size).map(|column| self.top(column)).sum();
        let left_sum: i32 = (0..size).map(|row| self.left(row)).sum();
        let rounder = size as i32;
        let shift = size.trailing_zeros();
        let value = match mode {
            DC_NO_TOP => (left_sum + rounder / 2) >> shift,
            DC_NO_LEFT => (top_sum + rounder / 2) >> shift,
            DC_NO_TOP_LEFT => 0x80,
            _ => (top_sum + left_sum + rounder) >> (shift + 1),
        };
        self.fill_square(size, value);
    }

    /// `VP8PredLuma16` and `VP8PredChroma8`: `size` is `LUMA_SIZE` or `CHROMA_SIZE`.
    pub fn predict_square(&mut self, size: usize, mode: u8) {
        match mode {
            TM_PRED => self.true_motion(size),
            VE_PRED => self.vertical(size),
            HE_PRED => self.horizontal(size),
            _ => self.average_dc(size, mode),
        }
    }

    fn subblock_vertical(&mut self) {
        let values = [
            average3(self.top_left(), self.top(0), self.top(1)),
            average3(self.top(0), self.top(1), self.top(2)),
            average3(self.top(1), self.top(2), self.top(3)),
            average3(self.top(2), self.top(3), self.top(4)),
        ];
        for row in 0..SUBBLOCK_SIZE {
            for (column, &value) in values.iter().enumerate() {
                self.set(column, row, value);
            }
        }
    }

    fn subblock_horizontal(&mut self) {
        let (corner, first, second) = (self.top_left(), self.left(0), self.left(1));
        let (third, fourth) = (self.left(2), self.left(3));
        let rows = [
            average3(corner, first, second),
            average3(first, second, third),
            average3(second, third, fourth),
            average3(third, fourth, fourth),
        ];
        for (row, &value) in rows.iter().enumerate() {
            (0..SUBBLOCK_SIZE).for_each(|column| self.set(column, row, value));
        }
    }

    fn subblock_dc(&mut self) {
        let sum: i32 = (0..SUBBLOCK_SIZE)
            .map(|index| self.top(index) + self.left(index))
            .sum();
        self.fill_square(SUBBLOCK_SIZE, (sum + 4) >> 3);
    }

    fn subblock_down_right(&mut self) {
        let (i_left, j_left, k_left, l_left) =
            (self.left(0), self.left(1), self.left(2), self.left(3));
        let (corner, a_top, b_top, c_top, d_top) = (
            self.top_left(),
            self.top(0),
            self.top(1),
            self.top(2),
            self.top(3),
        );
        self.set(0, 3, average3(j_left, k_left, l_left));
        self.fill_cells(&[(1, 3), (0, 2)], average3(i_left, j_left, k_left));
        self.fill_cells(&[(2, 3), (1, 2), (0, 1)], average3(corner, i_left, j_left));
        self.fill_cells(
            &[(3, 3), (2, 2), (1, 1), (0, 0)],
            average3(a_top, corner, i_left),
        );
        self.fill_cells(&[(3, 2), (2, 1), (1, 0)], average3(b_top, a_top, corner));
        self.fill_cells(&[(3, 1), (2, 0)], average3(c_top, b_top, a_top));
        self.set(3, 0, average3(d_top, c_top, b_top));
    }

    fn subblock_down_left(&mut self) {
        let top = [0, 1, 2, 3, 4, 5, 6, 7].map(|index| self.top(index));
        self.set(0, 0, average3(top[0], top[1], top[2]));
        self.fill_cells(&[(1, 0), (0, 1)], average3(top[1], top[2], top[3]));
        self.fill_cells(&[(2, 0), (1, 1), (0, 2)], average3(top[2], top[3], top[4]));
        self.fill_cells(
            &[(3, 0), (2, 1), (1, 2), (0, 3)],
            average3(top[3], top[4], top[5]),
        );
        self.fill_cells(&[(3, 1), (2, 2), (1, 3)], average3(top[4], top[5], top[6]));
        self.fill_cells(&[(3, 2), (2, 3)], average3(top[5], top[6], top[7]));
        self.set(3, 3, average3(top[6], top[7], top[7]));
    }

    fn subblock_vertical_right(&mut self) {
        let (i_left, j_left, k_left) = (self.left(0), self.left(1), self.left(2));
        let (corner, a_top, b_top, c_top, d_top) = (
            self.top_left(),
            self.top(0),
            self.top(1),
            self.top(2),
            self.top(3),
        );
        self.fill_cells(&[(0, 0), (1, 2)], average2(corner, a_top));
        self.fill_cells(&[(1, 0), (2, 2)], average2(a_top, b_top));
        self.fill_cells(&[(2, 0), (3, 2)], average2(b_top, c_top));
        self.set(3, 0, average2(c_top, d_top));
        self.set(0, 3, average3(k_left, j_left, i_left));
        self.set(0, 2, average3(j_left, i_left, corner));
        self.fill_cells(&[(0, 1), (1, 3)], average3(i_left, corner, a_top));
        self.fill_cells(&[(1, 1), (2, 3)], average3(corner, a_top, b_top));
        self.fill_cells(&[(2, 1), (3, 3)], average3(a_top, b_top, c_top));
        self.set(3, 1, average3(b_top, c_top, d_top));
    }

    fn subblock_vertical_left(&mut self) {
        let top = [0, 1, 2, 3, 4, 5, 6, 7].map(|index| self.top(index));
        self.set(0, 0, average2(top[0], top[1]));
        self.fill_cells(&[(1, 0), (0, 2)], average2(top[1], top[2]));
        self.fill_cells(&[(2, 0), (1, 2)], average2(top[2], top[3]));
        self.fill_cells(&[(3, 0), (2, 2)], average2(top[3], top[4]));
        self.set(0, 1, average3(top[0], top[1], top[2]));
        self.fill_cells(&[(1, 1), (0, 3)], average3(top[1], top[2], top[3]));
        self.fill_cells(&[(2, 1), (1, 3)], average3(top[2], top[3], top[4]));
        self.fill_cells(&[(3, 1), (2, 3)], average3(top[3], top[4], top[5]));
        self.set(3, 2, average3(top[4], top[5], top[6]));
        self.set(3, 3, average3(top[5], top[6], top[7]));
    }

    fn subblock_horizontal_up(&mut self) {
        let (i_left, j_left, k_left, l_left) =
            (self.left(0), self.left(1), self.left(2), self.left(3));
        self.set(0, 0, average2(i_left, j_left));
        self.fill_cells(&[(2, 0), (0, 1)], average2(j_left, k_left));
        self.fill_cells(&[(2, 1), (0, 2)], average2(k_left, l_left));
        self.set(1, 0, average3(i_left, j_left, k_left));
        self.fill_cells(&[(3, 0), (1, 1)], average3(j_left, k_left, l_left));
        self.fill_cells(&[(3, 1), (1, 2)], average3(k_left, l_left, l_left));
        self.fill_cells(&[(3, 2), (2, 2), (0, 3), (1, 3), (2, 3), (3, 3)], l_left);
    }

    fn subblock_horizontal_down(&mut self) {
        let (i_left, j_left, k_left, l_left) =
            (self.left(0), self.left(1), self.left(2), self.left(3));
        let (corner, a_top, b_top, c_top) =
            (self.top_left(), self.top(0), self.top(1), self.top(2));
        self.fill_cells(&[(0, 0), (2, 1)], average2(i_left, corner));
        self.fill_cells(&[(0, 1), (2, 2)], average2(j_left, i_left));
        self.fill_cells(&[(0, 2), (2, 3)], average2(k_left, j_left));
        self.set(0, 3, average2(l_left, k_left));
        self.set(3, 0, average3(a_top, b_top, c_top));
        self.set(2, 0, average3(corner, a_top, b_top));
        self.fill_cells(&[(1, 0), (3, 1)], average3(i_left, corner, a_top));
        self.fill_cells(&[(1, 1), (3, 2)], average3(j_left, i_left, corner));
        self.fill_cells(&[(1, 2), (3, 3)], average3(k_left, j_left, i_left));
        self.set(1, 3, average3(l_left, k_left, j_left));
    }

    /// `VP8PredLuma4`: the subblock mode numbers of `dec_common_dec.h:19-28`.
    pub fn predict_subblock(&mut self, mode: u8) {
        match mode {
            0 => self.subblock_dc(),
            1 => self.true_motion(SUBBLOCK_SIZE),
            2 => self.subblock_vertical(),
            3 => self.subblock_horizontal(),
            4 => self.subblock_down_right(),
            5 => self.subblock_vertical_right(),
            6 => self.subblock_down_left(),
            7 => self.subblock_vertical_left(),
            8 => self.subblock_horizontal_down(),
            _ => self.subblock_horizontal_up(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ORIGIN: usize = STRIDE + 8;

    fn context_buffer() -> [u8; 8 * STRIDE] {
        let mut buf = [0u8; 8 * STRIDE];
        buf[ORIGIN - STRIDE - 1] = 40;
        for index in 0..8u8 {
            buf[ORIGIN - STRIDE + usize::from(index)] = 10 + 10 * index;
        }
        for row in 0..4u8 {
            buf[ORIGIN + usize::from(row) * STRIDE - 1] = 100 + 10 * row;
        }
        buf
    }

    #[test]
    fn horizontal_up_fills_the_last_row_with_the_bottom_left_sample() {
        let mut buf = context_buffer();
        Block::new(&mut buf, ORIGIN).predict_subblock(9);
        assert_eq!(&buf[ORIGIN + 3 * STRIDE..][..4], [130; 4]);
        assert_eq!(buf[ORIGIN], ((100 + 110 + 1) >> 1) as u8);
    }

    #[test]
    fn altered_expectation_on_the_horizontal_up_corner_is_wrong() {
        let mut buf = context_buffer();
        Block::new(&mut buf, ORIGIN).predict_subblock(9);
        assert_ne!(buf[ORIGIN], 100);
    }

    #[test]
    fn subblock_dc_averages_the_four_top_and_four_left_samples() {
        let mut buf = context_buffer();
        Block::new(&mut buf, ORIGIN).predict_subblock(0);
        let sum: i32 = 10 + 20 + 30 + 40 + 100 + 110 + 120 + 130;
        assert_eq!(buf[ORIGIN], ((sum + 4) >> 3) as u8);
        assert_eq!(buf[ORIGIN + 3 * STRIDE + 3], ((sum + 4) >> 3) as u8);
    }

    #[test]
    fn down_right_corner_averages_the_top_left_with_its_neighbours() {
        let mut buf = context_buffer();
        Block::new(&mut buf, ORIGIN).predict_subblock(4);
        assert_eq!(buf[ORIGIN], ((10 + 2 * 40 + 100 + 2) >> 2) as u8);
        assert_eq!(
            buf[ORIGIN + 3 * STRIDE],
            ((110 + 2 * 120 + 130 + 2) >> 2) as u8
        );
    }

    #[test]
    fn the_luma_dc_with_no_neighbours_is_mid_grey() {
        let mut buf = [0u8; 20 * STRIDE];
        Block::new(&mut buf, ORIGIN).predict_square(LUMA_SIZE, DC_NO_TOP_LEFT);
        assert_eq!(buf[ORIGIN], 0x80);
        assert_eq!(buf[ORIGIN + 15 * STRIDE + 15], 0x80);
    }

    #[test]
    fn chroma_true_motion_clamps_at_the_top_of_the_byte_range() {
        let mut buf = [0u8; 12 * STRIDE];
        buf[ORIGIN - STRIDE - 1] = 5;
        buf[ORIGIN - STRIDE] = 250;
        buf[ORIGIN - 1] = 200;
        Block::new(&mut buf, ORIGIN).predict_square(CHROMA_SIZE, TM_PRED);
        assert_eq!(buf[ORIGIN], 255);
    }
}
