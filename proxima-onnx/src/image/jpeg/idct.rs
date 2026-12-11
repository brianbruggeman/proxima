//! `_jpeg_idct_islow`, `jidctint.c:195`: the 8x8 integer slow inverse DCT, `CONST_BITS` 13,
//! `PASS1_BITS` 2, `DESCALE(x, n) = (x + (1 << (n - 1))) >> n`, and the post-IDCT range limit table of
//! `prepare_range_limit_table`, `jdmaster.c:418`, indexed by `value & RANGE_MASK` (1023).
//!
//! The all-zero-AC column and row shortcuts of the C give the same values as the general path
//! (`(dc << 15 + 2^17) >> 18` equals `(dc + 16) >> 5`), so they are not ported.

use super::BLOCK;

const CONST_BITS: u32 = 13;
const PASS1_BITS: u32 = 2;
const RANGE_MASK: i32 = 1023;

fn descale(value: i32, bits: u32) -> i32 {
    (value + (1 << (bits - 1))) >> bits
}

fn range_limit(value: i32) -> u8 {
    match value & RANGE_MASK {
        low @ 0..=127 => (low + 128) as u8,
        128..=511 => 255,
        512..=895 => 0,
        high => (high - 896) as u8,
    }
}

fn scale(value: i32, factor: i32) -> i32 {
    value * factor
}

/// The even part of one line. `rotator` is `z1`, `rotated_minus` is `tmp2`, `rotated_plus` is
/// `tmp3`, `sum_term` is `tmp0`, `difference_term` is `tmp1`. Returns `tmp10`, `tmp11`, `tmp12`, `tmp13`.
fn even_part(line: &[i32; 8]) -> [i32; 4] {
    let rotator = scale(line[2] + line[6], 4433);
    let rotated_minus = rotator + scale(line[6], -15137);
    let rotated_plus = rotator + scale(line[2], 6270);
    let sum_term = (line[0] + line[4]) << CONST_BITS;
    let difference_term = (line[0] - line[4]) << CONST_BITS;
    [
        sum_term + rotated_plus,
        difference_term + rotated_minus,
        difference_term - rotated_minus,
        sum_term - rotated_plus,
    ]
}

/// The odd part of one line. `coef7`, `coef5`, `coef3`, `coef1` are `tmp0` to `tmp3` on entry;
/// `pair_71`, `pair_53`, `pair_73`, `pair_51` are `z1`, `z2`, `z3`, `z4`; `shared` is `z5`; the
/// `weighted_*` values are `z1` to `z4` after their multiply (`z3` and `z4` with `z5` added).
/// Returns `tmp3`, `tmp2`, `tmp1`, `tmp0` after their accumulation.
fn odd_part(line: &[i32; 8]) -> [i32; 4] {
    let (coef7, coef5, coef3, coef1) = (line[7], line[5], line[3], line[1]);
    let (pair_71, pair_53) = (coef7 + coef1, coef5 + coef3);
    let (pair_73, pair_51) = (coef7 + coef3, coef5 + coef1);
    let shared = scale(pair_73 + pair_51, 9633);
    let weighted_71 = scale(pair_71, -7373);
    let weighted_53 = scale(pair_53, -20995);
    let weighted_73 = scale(pair_73, -16069) + shared;
    let weighted_51 = scale(pair_51, -3196) + shared;
    [
        scale(coef1, 12299) + weighted_71 + weighted_51,
        scale(coef3, 25172) + weighted_53 + weighted_73,
        scale(coef5, 16819) + weighted_53 + weighted_51,
        scale(coef7, 2446) + weighted_71 + weighted_73,
    ]
}

/// The final output stage of one line: `even[n] + odd[n]` for outputs 0 to 3, `even[3 - n] - odd[3 - n]`
/// for outputs 4 to 7, each descaled by `shift`.
fn butterfly(line: &[i32; 8], shift: u32) -> [i32; 8] {
    let (even, odd) = (even_part(line), odd_part(line));
    let pair = |index: usize, sign: i32| descale(even[index] + sign * odd[index], shift);
    [
        pair(0, 1),
        pair(1, 1),
        pair(2, 1),
        pair(3, 1),
        pair(3, -1),
        pair(2, -1),
        pair(1, -1),
        pair(0, -1),
    ]
}

fn column_pass(coefs: &[i32; 64], quant: &[i32; 64]) -> [i32; 64] {
    let mut work = [0i32; 64];
    for column in 0..BLOCK {
        let line =
            core::array::from_fn(|row| coefs[row * BLOCK + column] * quant[row * BLOCK + column]);
        let done = butterfly(&line, CONST_BITS - PASS1_BITS);
        (0..BLOCK).for_each(|row| work[row * BLOCK + column] = done[row]);
    }
    work
}

fn row_pass(work: &[i32; 64]) -> [u8; 64] {
    let mut samples = [0u8; 64];
    for row in 0..BLOCK {
        let line = core::array::from_fn(|column| work[row * BLOCK + column]);
        let done = butterfly(&line, CONST_BITS + PASS1_BITS + 3);
        (0..BLOCK).for_each(|column| samples[row * BLOCK + column] = range_limit(done[column]));
    }
    samples
}

/// `_jpeg_idct_islow`: dequantizes `coefs` by `quant` (both in natural row-major order) and returns
/// the 8x8 samples, row-major. Pass 1 is the column loop, pass 2 the row loop.
pub fn idct_islow(coefs: &[i32; 64], quant: &[i32; 64]) -> [u8; 64] {
    row_pass(&column_pass(coefs, quant))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit_quant(value: i32) -> [i32; 64] {
        [value; 64]
    }

    #[test]
    fn dc_only_block_dequantizes_and_descales_to_a_flat_block() {
        // dc 5 * quant 16 = 80; pass 1 gives 80 << 2, pass 2 gives (80 + 4) >> 3 = 10; plus 128
        let mut coefs = [0i32; 64];
        coefs[0] = 5;
        assert_eq!(idct_islow(&coefs, &unit_quant(16)), [138u8; 64]);
    }

    #[test]
    fn dc_only_block_below_zero_rounds_toward_negative_infinity() {
        // dc -125 * quant 8 = -1000; (-1000 + 4) >> 3 = -125 (floor of -124.5); -125 + 128 = 3
        let mut coefs = [0i32; 64];
        coefs[0] = -125;
        assert_eq!(idct_islow(&coefs, &unit_quant(8)), [3u8; 64]);
    }

    #[test]
    fn dc_only_block_altered_expectation_does_not_match() {
        let mut coefs = [0i32; 64];
        coefs[0] = 5;
        assert_ne!(idct_islow(&coefs, &unit_quant(16)), [139u8; 64]);
    }

    #[test]
    fn range_limit_saturates_both_ends() {
        assert_eq!(range_limit(300), 255);
        assert_eq!(range_limit(-300), 0);
        assert_eq!(range_limit(-128), 0);
        assert_eq!(range_limit(127), 255);
    }
}
