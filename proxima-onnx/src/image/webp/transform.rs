//! The inverse transforms of libwebp `dsp_dec.c:34-175` (RFC 6386 section 14): `TransformOne`,
//! `TransformAC3`, `TransformDC`, `TransformUV`, `TransformDCUV` and `TransformWHT`.
//!
//! A block is added in place to the prediction already in the work buffer: `origin` is the index
//! of the block's top-left sample and rows are `STRIDE` apart, as `dst[x + y * BPS]` in the C.
//! Names map to libwebp as: `MUL1` and `MUL2` are `WEBP_TRANSFORM_AC3_MUL1` and `_MUL2`
//! (`dsp_dsp.h:244-251`, constants 20091 and 35468).

use super::predict::STRIDE;

const CONSTANT_ONE: i32 = 20091;
const CONSTANT_TWO: i32 = 35468;
const CHROMA_BLOCK_STEP: usize = 16;

fn multiply_one(value: i32) -> i32 {
    (value.wrapping_mul(CONSTANT_ONE) >> 16).wrapping_add(value)
}

fn multiply_two(value: i32) -> i32 {
    value.wrapping_mul(CONSTANT_TWO) >> 16
}

fn store(buf: &mut [u8], index: usize, delta: i32) {
    buf[index] = (i32::from(buf[index]) + (delta >> 3)).clamp(0, 255) as u8;
}

/// `TransformOne_C`: the full 4x4 inverse DCT added to the prediction.
pub fn transform_full(input: &[i16], buf: &mut [u8], origin: usize) {
    let mut columns = [0i32; 16];
    for column in 0..4 {
        let (first, second) = (i32::from(input[column]), i32::from(input[8 + column]));
        let (third, fourth) = (i32::from(input[4 + column]), i32::from(input[12 + column]));
        let sum = first + second;
        let difference = first - second;
        let low = multiply_two(third) - multiply_one(fourth);
        let high = multiply_one(third) + multiply_two(fourth);
        columns[4 * column..4 * column + 4].copy_from_slice(&[
            sum + high,
            difference + low,
            difference - low,
            sum - high,
        ]);
    }
    for row in 0..4 {
        let rounded = columns[row] + 4;
        let sum = rounded + columns[8 + row];
        let difference = rounded - columns[8 + row];
        let low = multiply_two(columns[4 + row]) - multiply_one(columns[12 + row]);
        let high = multiply_one(columns[4 + row]) + multiply_two(columns[12 + row]);
        let start = origin + row * STRIDE;
        store(buf, start, sum + high);
        store(buf, start + 1, difference + low);
        store(buf, start + 2, difference - low);
        store(buf, start + 3, sum - high);
    }
}

fn store_row(buf: &mut [u8], start: usize, base: i32, high: i32, low: i32) {
    store(buf, start, base + high);
    store(buf, start + 1, base + low);
    store(buf, start + 2, base - low);
    store(buf, start + 3, base - high);
}

/// `TransformAC3_C`: only `input[0]`, `input[1]` and `input[4]` are non-zero.
pub fn transform_ac3(input: &[i16], buf: &mut [u8], origin: usize) {
    let base = i32::from(input[0]) + 4;
    let (vertical_low, vertical_high) = (
        multiply_two(i32::from(input[4])),
        multiply_one(i32::from(input[4])),
    );
    let (horizontal_low, horizontal_high) = (
        multiply_two(i32::from(input[1])),
        multiply_one(i32::from(input[1])),
    );
    let rows = [
        base + vertical_high,
        base + vertical_low,
        base - vertical_low,
        base - vertical_high,
    ];
    for (row, &row_base) in rows.iter().enumerate() {
        store_row(
            buf,
            origin + row * STRIDE,
            row_base,
            horizontal_high,
            horizontal_low,
        );
    }
}

/// `TransformDC_C`: only `input[0]` is non-zero.
pub fn transform_dc(input: &[i16], buf: &mut [u8], origin: usize) {
    let base = i32::from(input[0]) + 4;
    for row in 0..4 {
        for column in 0..4 {
            store(buf, origin + row * STRIDE + column, base);
        }
    }
}

/// `TransformUV_C`: the four 4x4 blocks of an 8x8 chroma block, full transform each.
pub fn transform_chroma(input: &[i16], buf: &mut [u8], origin: usize) {
    transform_full(input, buf, origin);
    transform_full(&input[CHROMA_BLOCK_STEP..], buf, origin + 4);
    transform_full(&input[2 * CHROMA_BLOCK_STEP..], buf, origin + 4 * STRIDE);
    transform_full(
        &input[3 * CHROMA_BLOCK_STEP..],
        buf,
        origin + 4 * STRIDE + 4,
    );
}

/// `TransformDCUV_C`: the four blocks, each only when its DC is non-zero.
pub fn transform_chroma_dc(input: &[i16], buf: &mut [u8], origin: usize) {
    let offsets = [0, 4, 4 * STRIDE, 4 * STRIDE + 4];
    for (block, offset) in offsets.into_iter().enumerate() {
        if input[block * CHROMA_BLOCK_STEP] != 0 {
            transform_dc(&input[block * CHROMA_BLOCK_STEP..], buf, origin + offset);
        }
    }
}

/// `TransformWHT_C`: spreads the 16 luma DC levels to the first coefficient of each luma block.
pub fn inverse_walsh_hadamard(input: &[i16; 16], out: &mut [i16]) {
    let mut columns = [0i32; 16];
    for index in 0..4 {
        let first = i32::from(input[index]) + i32::from(input[12 + index]);
        let second = i32::from(input[4 + index]) + i32::from(input[8 + index]);
        let third = i32::from(input[4 + index]) - i32::from(input[8 + index]);
        let fourth = i32::from(input[index]) - i32::from(input[12 + index]);
        columns[index] = first + second;
        columns[8 + index] = first - second;
        columns[4 + index] = fourth + third;
        columns[12 + index] = fourth - third;
    }
    for index in 0..4 {
        let rounded = columns[index * 4] + 3;
        let first = rounded + columns[3 + index * 4];
        let second = columns[1 + index * 4] + columns[2 + index * 4];
        let third = columns[1 + index * 4] - columns[2 + index * 4];
        let fourth = rounded - columns[3 + index * 4];
        let base = index * 64;
        out[base] = ((first + second) >> 3) as i16;
        out[base + 16] = ((fourth + third) >> 3) as i16;
        out[base + 32] = ((first - second) >> 3) as i16;
        out[base + 48] = ((fourth - third) >> 3) as i16;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat_block(value: u8) -> [u8; 4 * STRIDE] {
        [value; 4 * STRIDE]
    }

    #[test]
    fn a_dc_only_block_adds_the_rounded_dc_over_eight_to_every_sample() {
        let mut dc_only = [0i16; 16];
        dc_only[0] = 8;
        let mut buf = flat_block(100);
        transform_dc(&dc_only, &mut buf, 0);
        assert_eq!(buf[0], 101);
        assert_eq!(buf[3 * STRIDE + 3], 101);
        assert_eq!(buf[4], 100);
    }

    #[test]
    fn the_full_transform_of_a_dc_only_block_equals_the_dc_shortcut() {
        let mut dc_only = [0i16; 16];
        dc_only[0] = 8;
        let mut full = flat_block(100);
        let mut shortcut = flat_block(100);
        transform_full(&dc_only, &mut full, 0);
        transform_dc(&dc_only, &mut shortcut, 0);
        assert_eq!(full, shortcut);
    }

    #[test]
    fn altered_expectation_on_the_dc_only_sample_is_wrong() {
        let mut dc_only = [0i16; 16];
        dc_only[0] = 8;
        let mut buf = flat_block(100);
        transform_dc(&dc_only, &mut buf, 0);
        assert_ne!(buf[0], 102);
    }

    #[test]
    fn the_ac3_shortcut_matches_the_full_transform_for_a_dc_only_block() {
        let mut dc_only = [0i16; 16];
        dc_only[0] = -40;
        let mut shortcut = flat_block(128);
        let mut full = flat_block(128);
        transform_ac3(&dc_only, &mut shortcut, 0);
        transform_full(&dc_only, &mut full, 0);
        assert_eq!(shortcut, full);
    }

    #[test]
    fn a_sample_saturates_at_the_top_of_the_byte_range() {
        let mut dc_only = [0i16; 16];
        dc_only[0] = 2000;
        let mut buf = flat_block(250);
        transform_dc(&dc_only, &mut buf, 0);
        assert_eq!(buf[0], 255);
    }

    #[test]
    fn the_walsh_hadamard_transform_of_one_dc_level_fills_every_block_dc() {
        let mut levels = [0i16; 16];
        levels[0] = 80;
        let mut out = [0i16; 256];
        inverse_walsh_hadamard(&levels, &mut out);
        for block in 0..16 {
            assert_eq!(out[block * 16], (80 + 3) >> 3);
        }
    }
}
