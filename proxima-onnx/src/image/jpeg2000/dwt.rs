//! The reversible 5/3 inverse wavelet transform: `dwt.c` of OpenJPEG, integer arithmetic only,
//! for a tile whose origin is 0 so every line starts on a low-pass sample.

use alloc::vec;
use alloc::vec::Vec;

/// Whole-sample symmetric extension about both ends of a line.
fn mirror(index: isize, length: usize) -> usize {
    let last = length as isize - 1;
    let folded = index.abs();
    (if folded > last {
        2 * last - folded
    } else {
        folded
    }) as usize
}

/// `opj_dwt_decode_1` with `cas` 0: the update step on even samples, then the predict step on
/// odd samples. `line` is interleaved, low-pass at even positions.
pub(super) fn inverse_53(line: &mut [i32]) {
    let length = line.len();
    if length < 2 {
        return;
    }
    for even in (0..length).step_by(2) {
        let before = line[mirror(even as isize - 1, length)];
        let after = line[mirror(even as isize + 1, length)];
        line[even] -= (before + after + 2) >> 2;
    }
    for odd in (1..length).step_by(2) {
        let before = line[odd - 1];
        let after = line[mirror(odd as isize + 1, length)];
        line[odd] += (before + after) >> 1;
    }
}

/// `opj_dwt_interleave_h` and `opj_dwt_interleave_v` for one subband: sample `(column, row)` of
/// the band lands at `(2 * column + offset.0, 2 * row + offset.1)`.
fn place(
    out: &mut [i32],
    out_width: usize,
    source: &[i32],
    band_width: usize,
    offset: (usize, usize),
) {
    for (row, samples) in source.chunks(band_width.max(1)).enumerate() {
        for (column, sample) in samples.iter().enumerate() {
            out[(2 * row + offset.1) * out_width + 2 * column + offset.0] = *sample;
        }
    }
}

/// One resolution step, `opj_dwt_decode_tile`: interleave LL with HL, LH and HH, then the
/// horizontal pass over every row and the vertical pass over every column.
pub(super) fn synthesize(low: &[i32], high: [&[i32]; 3], width: usize, height: usize) -> Vec<i32> {
    let (low_width, high_width) = (width.div_ceil(2), width / 2);
    let mut out = vec![0; width * height];
    place(&mut out, width, low, low_width, (0, 0));
    place(&mut out, width, high[0], high_width, (1, 0));
    place(&mut out, width, high[1], low_width, (0, 1));
    place(&mut out, width, high[2], high_width, (1, 1));
    out.chunks_mut(width).for_each(inverse_53);
    for column in 0..width {
        let mut line: Vec<i32> = (0..height).map(|row| out[row * width + column]).collect();
        inverse_53(&mut line);
        for (row, sample) in line.into_iter().enumerate() {
            out[row * width + column] = sample;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn even_length_vector_restores_the_source() {
        let mut line = [10, 0, 33, 10];
        inverse_53(&mut line);
        assert_eq!(line, [10, 20, 30, 40]);
    }

    #[test]
    fn odd_length_vector_mirrors_the_last_high_pass_sample() {
        let mut line = [3, -5, 6];
        inverse_53(&mut line);
        assert_eq!(line, [5, 1, 8]);
    }

    #[test]
    fn altered_vector_is_not_the_source() {
        let mut line = [10, 0, 34, 10];
        inverse_53(&mut line);
        assert_ne!(line, [10, 20, 30, 40]);
    }

    #[test]
    fn a_two_by_two_image_interleaves_its_four_subbands() {
        let image = synthesize(&[10], [&[0], &[0], &[0]], 2, 2);
        assert_eq!(image, [10, 10, 10, 10]);
    }
}
