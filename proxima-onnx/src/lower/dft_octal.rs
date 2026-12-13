//! pocketfft's `pass8` (pocketfft_hdronly.h:1180-1262) with its `ROTX45` and `ROTX135`
//! (1163-1178). The header's `i == 0` and `i > 0` branches order the same operations
//! differently but compute identical values, so one chain serves both; the twiddle mask keeps
//! the `i == 0` column untouched.

use alloc::vec::Vec;

use super::LowerError;
use super::dft_pass::{Complex, Operand, Pass, Stage};
use super::dft_radix::{pair_add, pair_sub};
use super::dft_twiddle::root_codes;

const RADIX: usize = 8;

/// `ROTX45<fwd>`: `hsqt2 * (a.r + a.i)` and `hsqt2 * (a.i - a.r)` forward, `(a.r - a.i)` and
/// `(a.i + a.r)` backward.
fn rotate_eighth(stage: &mut Stage<'_, '_>, root_half: &Operand, value: &Complex) -> Complex {
    let (real, imag) = value;
    let (first, second) = match stage.forward {
        true => (stage.add(real, imag), stage.sub(imag, real)),
        false => (stage.sub(real, imag), stage.add(imag, real)),
    };
    (stage.mul(root_half, &first), stage.mul(root_half, &second))
}

/// `ROTX135<fwd>`: `hsqt2 * (a.i - a.r)` and `hsqt2 * (-a.r - a.i)` forward, `(-a.r - a.i)` and
/// `(a.r - a.i)` backward.
fn rotate_three_eighths(
    stage: &mut Stage<'_, '_>,
    root_half: &Operand,
    value: &Complex,
) -> Complex {
    let (real, imag) = value;
    let negated = stage.negate(real);
    let (first, second) = match stage.forward {
        true => (stage.sub(imag, real), stage.sub(&negated, imag)),
        false => (stage.sub(&negated, imag), stage.sub(real, imag)),
    };
    (stage.mul(root_half, &first), stage.mul(root_half, &second))
}

/// `PMINPLACE(a, b)`: `a = a + b`, `b = a_old - b`.
fn in_place(stage: &mut Stage<'_, '_>, first: &Complex, second: &Complex) -> (Complex, Complex) {
    (
        pair_add(stage, first, second),
        pair_sub(stage, first, second),
    )
}

pub(super) fn pass8(stage: &mut Stage<'_, '_>, pass: &Pass) -> Result<Vec<Complex>, LowerError> {
    let (half, _) = root_codes(stage, 1, RADIX)?;
    let root_half = stage.scalar_code(half)?;
    let taps: Vec<Complex> = (0..RADIX).map(|leg| stage.read(pass, leg)).collect();
    let (odd_one, odd_five) = (
        pair_add(stage, &taps[1], &taps[5]),
        pair_sub(stage, &taps[1], &taps[5]),
    );
    let (odd_three, odd_seven) = (
        pair_add(stage, &taps[3], &taps[7]),
        pair_sub(stage, &taps[3], &taps[7]),
    );
    let seven = stage.quarter_turn(&odd_seven);
    let (one, three) = in_place(stage, &odd_one, &odd_three);
    let three = stage.quarter_turn(&three);
    let (five, seven) = in_place(stage, &odd_five, &seven);
    let five = rotate_eighth(stage, &root_half, &five);
    let seven = rotate_three_eighths(stage, &root_half, &seven);
    let (zero_sum, four) = (
        pair_add(stage, &taps[0], &taps[4]),
        pair_sub(stage, &taps[0], &taps[4]),
    );
    let (two_sum, six) = (
        pair_add(stage, &taps[2], &taps[6]),
        pair_sub(stage, &taps[2], &taps[6]),
    );
    let (zero, two) = in_place(stage, &zero_sum, &two_sum);
    let six = stage.quarter_turn(&six);
    let (four, six) = in_place(stage, &four, &six);
    let outputs = [
        pair_add(stage, &zero, &one),
        pair_add(stage, &four, &five),
        pair_add(stage, &two, &three),
        pair_add(stage, &six, &seven),
        pair_sub(stage, &zero, &one),
        pair_sub(stage, &four, &five),
        pair_sub(stage, &two, &three),
        pair_sub(stage, &six, &seven),
    ];
    Ok(outputs
        .into_iter()
        .enumerate()
        .map(|(leg, value)| match leg {
            0 => value,
            _ => stage.twiddled(pass, leg, value),
        })
        .collect())
}
