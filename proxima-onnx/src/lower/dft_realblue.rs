//! pocketfft's `fftblue::exec_r` (pocketfft_hdronly.h:2485-2511): the real plan of a Bluestein
//! length runs the complex Bluestein plan. Forward, the real signal gets a zero imaginary part and
//! the spectrum is read back as the halfcomplex array `[r0, r1, i1, ...]` (its first `n` cells);
//! backward, the halfcomplex array is unpacked to bins `0..n` with the upper half the conjugate
//! mirror of the lower, the unnormalized-then-scaled inverse runs, and the real parts are kept.

use alloc::vec::Vec;

use super::dft_blue::bluestein;
use super::dft_irfft::{part_of, pick};
use super::dft_pass::Stage;
use super::{LowerError, Value, concat_pair, plain_value};

/// Cell `cell` of the halfcomplex array in `[real of bins.., imag of bins..]` of `length` bins.
fn forward_positions(length: usize) -> Vec<usize> {
    let source = |cell: usize| match cell {
        0 => 0,
        _ => cell.div_ceil(2) + length * ((cell + 1) % 2),
    };
    (0..length).map(source).collect()
}

/// The halfcomplex transform of the real signal `input` (`[pre.., n, post.., 1]`), unnormalized.
pub(super) fn blue_forward(
    stage: &mut Stage<'_, '_>,
    input: &Value,
    length: usize,
) -> Result<Value, LowerError> {
    let (axis, last) = (stage.pre.len(), input.shape.len() - 1);
    let zeros = stage.zero_leaf("Imag", input.shape.clone())?;
    let rows = concat_pair(stage.program, stage.node, input, &zeros, last)?;
    let spectrum = bluestein(stage, &rows, (axis, length))?;
    let real = part_of(&spectrum, 0, stage);
    let imag = part_of(&spectrum, 1, stage);
    let both = concat_pair(stage.program, stage.node, &real, &imag, axis)?;
    Ok(pick(
        stage,
        &both,
        ("Halfcomplex", &forward_positions(length)),
    ))
}

/// `[h.., -h.., 0]`: where bin `bin` of the unpacked spectrum reads its real and imaginary part.
fn unpacked_positions(length: usize) -> (Vec<usize>, Vec<usize>) {
    let (negated, zero) = (length, 2 * length);
    let mut real = alloc::vec![0];
    let mut imag = alloc::vec![zero];
    for bin in 1..length {
        let folded = bin.min(length - bin);
        let mirrored = 2 * bin > length;
        let nyquist = 2 * bin == length;
        real.push(2 * folded - 1);
        imag.push(match (nyquist, mirrored) {
            (true, _) => zero,
            (false, true) => negated + 2 * folded,
            (false, false) => 2 * folded,
        });
    }
    (real, imag)
}

/// The real signal of the halfcomplex array `half` (`[pre.., n, post.., 1]`), scaled by the stage.
pub(super) fn blue_backward(
    stage: &mut Stage<'_, '_>,
    half: &Value,
    length: usize,
) -> Result<Value, LowerError> {
    let (axis, last) = (stage.pre.len(), half.shape.len() - 1);
    let operand = stage.ident(half.node);
    let flipped = stage.negate(&operand);
    let negated = plain_value(flipped.0, half.shape.clone());
    let mut cell = half.shape.clone();
    cell[axis] = 1;
    let zero = stage.zero_leaf("Unused", cell)?;
    let signed = concat_pair(stage.program, stage.node, half, &negated, axis)?;
    let buffer = concat_pair(stage.program, stage.node, &signed, &zero, axis)?;
    let (real_cells, imag_cells) = unpacked_positions(length);
    let real = pick(stage, &buffer, ("UnpackReal", &real_cells));
    let imag = pick(stage, &buffer, ("UnpackImag", &imag_cells));
    let spectrum = concat_pair(stage.program, stage.node, &real, &imag, last)?;
    let signal = bluestein(stage, &spectrum, (axis, length))?;
    Ok(part_of(&signal, 0, stage))
}
