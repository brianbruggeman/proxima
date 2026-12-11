//! The butterflies of pocketfft's `pass2` (pocketfft_hdronly.h:894) and `pass5` (1027-1092).
//! Each expression is written in the header's order: `a+b*c` is one `Multiply` then one `Add`,
//! left to right, and the real and imaginary parts are separate chains.

use alloc::vec::Vec;

use proxima_tensor::op::ConstantLiteral;

use super::LowerError;
use super::dft_pass::{Complex, Operand, Pass, Stage};
use super::dft_twiddle::root;
use super::extra::reject;

const RADIX_TWO: usize = 2;
const RADIX_FIVE: usize = 5;

pub(super) fn has_pass(factor: usize) -> bool {
    matches!(factor, RADIX_TWO | RADIX_FIVE)
}

/// The output legs `CH(i, k, 0..radix)` of the pass, twiddled where the header twiddles.
pub(super) fn legs(stage: &mut Stage<'_, '_>, pass: &Pass) -> Result<Vec<Complex>, LowerError> {
    match stage.factors[pass.step] {
        RADIX_TWO => Ok(pass2(stage, pass)),
        RADIX_FIVE => pass5(stage, pass),
        other => Err(reject(
            stage.node,
            alloc::format!("DFT radix {other} has no pass yet"),
        )),
    }
}

fn pair_add(stage: &mut Stage<'_, '_>, lhs: &Complex, rhs: &Complex) -> Complex {
    (stage.add(&lhs.0, &rhs.0), stage.add(&lhs.1, &rhs.1))
}

fn pair_sub(stage: &mut Stage<'_, '_>, lhs: &Complex, rhs: &Complex) -> Complex {
    (stage.sub(&lhs.0, &rhs.0), stage.sub(&lhs.1, &rhs.1))
}

fn pass2(stage: &mut Stage<'_, '_>, pass: &Pass) -> Vec<Complex> {
    let (first, second) = (stage.read(pass, 0), stage.read(pass, 1));
    let sum = pair_add(stage, &first, &second);
    let difference = pair_sub(stage, &first, &second);
    let rotated = stage.twiddled(pass, 1, difference);
    alloc::vec![sum, rotated]
}

/// The four pass-5 constants as scalar operands: `tw1r`, `tw1i`, `tw2r`, `tw2i`, with the
/// imaginary parts signed by direction (header 1058-1061).
fn constants(stage: &mut Stage<'_, '_>) -> Result<[Operand; 4], LowerError> {
    let (first_real, first_imag) = root(stage.node, 1, RADIX_FIVE)?;
    let (second_real, second_imag) = root(stage.node, 2, RADIX_FIVE)?;
    let signed = |value: ConstantLiteral| if stage.forward { -value } else { value };
    let words = [
        first_real,
        signed(first_imag),
        second_real,
        signed(second_imag),
    ];
    Ok(words.map(|word| stage.scalar(word)))
}

/// The pass-5 partial sums: `base = cc0`, `outer_*` from `cc1, cc4` and `inner_*` from
/// `cc2, cc3` (the header's `t0`, `t1`/`t4` and `t2`/`t3`).
struct Taps {
    base: Complex,
    outer_sum: Complex,
    inner_sum: Complex,
    inner_diff: Complex,
    outer_diff: Complex,
}

/// `POCKETFFT_PREP5` (1027) minus the leg-0 sum: `PM(t1,t4,cc1,cc4)` and `PM(t2,t3,cc2,cc3)`.
fn taps(stage: &mut Stage<'_, '_>, pass: &Pass) -> Taps {
    let base = stage.read(pass, 0);
    let (first, fourth) = (stage.read(pass, 1), stage.read(pass, 4));
    let (second, third) = (stage.read(pass, 2), stage.read(pass, 3));
    Taps {
        base,
        outer_sum: pair_add(stage, &first, &fourth),
        outer_diff: pair_sub(stage, &first, &fourth),
        inner_sum: pair_add(stage, &second, &third),
        inner_diff: pair_sub(stage, &second, &third),
    }
}

/// `CH(idx,k,0) = t0 + t1 + t2`, left to right per part.
fn leg_zero(stage: &mut Stage<'_, '_>, taps: &Taps) -> Complex {
    let real = stage.add(&taps.base.0, &taps.outer_sum.0);
    let imag = stage.add(&taps.base.1, &taps.outer_sum.1);
    (
        stage.add(&real, &taps.inner_sum.0),
        stage.add(&imag, &taps.inner_sum.1),
    )
}

/// The header's `ca = t0 + twar*t1 + twbr*t2` per part.
fn cosine_terms(
    stage: &mut Stage<'_, '_>,
    taps: &Taps,
    (twar, twbr): (&Operand, &Operand),
) -> Complex {
    let mut part = |base: &Operand, outer: &Operand, inner: &Operand| {
        let first = stage.mul(twar, outer);
        let second = stage.mul(twbr, inner);
        let head = stage.add(base, &first);
        stage.add(&head, &second)
    };
    (
        part(&taps.base.0, &taps.outer_sum.0, &taps.inner_sum.0),
        part(&taps.base.1, &taps.outer_sum.1, &taps.inner_sum.1),
    )
}

/// The header's `cb.i = twai*t4.r +- twbi*t3.r` and `cb.r = -(twai*t4.i +- twbi*t3.i)`;
/// `subtract` is the `-tw1i` spelling in the second call.
fn sine_terms(
    stage: &mut Stage<'_, '_>,
    taps: &Taps,
    (twai, twbi): (&Operand, &Operand),
    subtract: bool,
) -> Complex {
    let mut chain = |lhs: &Operand, rhs: &Operand| {
        let first = stage.mul(twai, lhs);
        let second = stage.mul(twbi, rhs);
        match subtract {
            true => stage.sub(&first, &second),
            false => stage.add(&first, &second),
        }
    };
    let imag = chain(&taps.outer_diff.0, &taps.inner_diff.0);
    let inner = chain(&taps.outer_diff.1, &taps.inner_diff.1);
    (stage.negate(&inner), imag)
}

fn pass5(stage: &mut Stage<'_, '_>, pass: &Pass) -> Result<Vec<Complex>, LowerError> {
    let [tw1r, tw1i, tw2r, tw2i] = constants(stage)?;
    let taps = taps(stage, pass);
    let zero = leg_zero(stage, &taps);
    let mut ordered: [Option<Complex>; 5] = [Some(zero), None, None, None, None];
    let steps = [
        ((1, 4), (&tw1r, &tw2r), (&tw1i, &tw2i), false),
        ((2, 3), (&tw2r, &tw1r), (&tw2i, &tw1i), true),
    ];
    for ((low, high), reals, imags, subtract) in steps {
        let above = cosine_terms(stage, &taps, reals);
        let beside = sine_terms(stage, &taps, imags, subtract);
        let plus = pair_add(stage, &above, &beside);
        let minus = pair_sub(stage, &above, &beside);
        ordered[low] = Some(stage.twiddled(pass, low, plus));
        ordered[high] = Some(stage.twiddled(pass, high, minus));
    }
    Ok(ordered.into_iter().flatten().collect())
}
