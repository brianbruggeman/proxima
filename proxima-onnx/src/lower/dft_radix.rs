//! The small butterflies of pocketfft's `pass2` (pocketfft_hdronly.h:894), `pass3` (924-974) and
//! `pass4` (976-1024), and the dispatch over every radix with a pass. Each expression is written
//! in the header's order: `a+b*c` is one `Multiply` then one `Add`, left to right, and the real
//! and imaginary parts are separate chains.

use alloc::vec::Vec;

use super::LowerError;
use super::dft_octal::pass8;
use super::dft_pass::{Complex, Pass, Stage};
use super::dft_star::star;
use super::dft_twiddle::root;
use super::extra::reject;

const RADIX_TWO: usize = 2;
const RADIX_THREE: usize = 3;
const RADIX_FOUR: usize = 4;
const RADIX_EIGHT: usize = 8;

pub(super) fn has_pass(factor: usize) -> bool {
    matches!(factor, 2 | 3 | 4 | 5 | 7 | 8 | 11)
}

/// The output legs `CH(i, k, 0..radix)` of the pass, twiddled where the header twiddles.
pub(super) fn legs(stage: &mut Stage<'_, '_>, pass: &Pass) -> Result<Vec<Complex>, LowerError> {
    match stage.factors[pass.step] {
        RADIX_TWO => Ok(pass2(stage, pass)),
        RADIX_THREE => pass3(stage, pass),
        RADIX_FOUR => Ok(pass4(stage, pass)),
        RADIX_EIGHT => pass8(stage, pass),
        radix @ (5 | 7 | 11) => star(stage, pass, radix),
        other => Err(reject(
            stage.node,
            alloc::format!("DFT radix {other} has no pass yet"),
        )),
    }
}

pub(super) fn pair_add(stage: &mut Stage<'_, '_>, lhs: &Complex, rhs: &Complex) -> Complex {
    (stage.add(&lhs.0, &rhs.0), stage.add(&lhs.1, &rhs.1))
}

pub(super) fn pair_sub(stage: &mut Stage<'_, '_>, lhs: &Complex, rhs: &Complex) -> Complex {
    (stage.sub(&lhs.0, &rhs.0), stage.sub(&lhs.1, &rhs.1))
}

fn pass2(stage: &mut Stage<'_, '_>, pass: &Pass) -> Vec<Complex> {
    let (first, second) = (stage.read(pass, 0), stage.read(pass, 1));
    let sum = pair_add(stage, &first, &second);
    let difference = pair_sub(stage, &first, &second);
    let rotated = stage.twiddled(pass, 1, difference);
    alloc::vec![sum, rotated]
}

/// `POCKETFFT_PREP3` and `PARTSTEP3`: `ca = t0 + t1*tw1r`, `cb = {-t2.i*tw1i, t2.r*tw1i}`.
fn pass3(stage: &mut Stage<'_, '_>, pass: &Pass) -> Result<Vec<Complex>, LowerError> {
    let (cosine, sine) = root(stage.node, 1, RADIX_THREE)?;
    let directed = stage.directed(sine);
    let (twr, twi) = (stage.scalar(cosine), stage.scalar(directed));
    let base = stage.read(pass, 0);
    let (first, second) = (stage.read(pass, 1), stage.read(pass, 2));
    let (sum, difference) = (
        pair_add(stage, &first, &second),
        pair_sub(stage, &first, &second),
    );
    let zero = pair_add(stage, &base, &sum);
    let scaled = (stage.mul(&sum.0, &twr), stage.mul(&sum.1, &twr));
    let above = pair_add(stage, &base, &scaled);
    let negated = stage.negate(&difference.1);
    let beside = (stage.mul(&negated, &twi), stage.mul(&difference.0, &twi));
    let plus = pair_add(stage, &above, &beside);
    let minus = pair_sub(stage, &above, &beside);
    Ok(alloc::vec![
        zero,
        stage.twiddled(pass, 1, plus),
        stage.twiddled(pass, 2, minus),
    ])
}

/// `pass4`: `t2,t1 = PM(cc0,cc2)`, `t3,t4 = PM(cc1,cc3)`, `t4` quarter-turned.
fn pass4(stage: &mut Stage<'_, '_>, pass: &Pass) -> Vec<Complex> {
    let taps: Vec<Complex> = (0..4).map(|leg| stage.read(pass, leg)).collect();
    let (even_sum, even_diff) = (
        pair_add(stage, &taps[0], &taps[2]),
        pair_sub(stage, &taps[0], &taps[2]),
    );
    let (odd_sum, odd_diff) = (
        pair_add(stage, &taps[1], &taps[3]),
        pair_sub(stage, &taps[1], &taps[3]),
    );
    let turned = stage.quarter_turn(&odd_diff);
    let zero = pair_add(stage, &even_sum, &odd_sum);
    let one = pair_add(stage, &even_diff, &turned);
    let two = pair_sub(stage, &even_sum, &odd_sum);
    let three = pair_sub(stage, &even_diff, &turned);
    alloc::vec![
        zero,
        stage.twiddled(pass, 1, one),
        stage.twiddled(pass, 2, two),
        stage.twiddled(pass, 3, three),
    ]
}
