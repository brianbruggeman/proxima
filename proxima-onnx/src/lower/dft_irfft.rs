//! numpy's `irfft_loop` (`_pocketfft_umath.cpp:228-290`) on top of the real plan: the half
//! spectrum of `n / 2 + 1` bins, cropped or zero padded to that count, becomes the halfcomplex
//! array `[r0, r1, i1, r2, i2, ...]` (the imaginary parts of DC and of an even length's Nyquist
//! bin are dropped), and `pocketfft::c2r` runs the backward real plan over it with `fct = 1/n`.

use alloc::vec::Vec;

use proxima_tensor::ScalarOp;

use super::dft_pass::{Stage, fixed_axis, pattern, plain_axis};
use super::dft_plan::{self, Engine};
use super::dft_real::{index_node, real_signal};
use super::dft_realblue::blue_backward;
use super::{LowerError, Value, build_elementwise, concat_pair, gather_along, plain_value};

/// Part `part` (0 real, 1 imaginary) of the complex `source` as a real value.
pub(super) fn part_of(source: &Value, part: usize, stage: &mut Stage<'_, '_>) -> Value {
    let rank = source.shape.len();
    let mut axes: Vec<_> = (0..rank - 1).map(plain_axis).collect();
    axes.push(fixed_axis(rank - 1, part));
    let operands = alloc::vec![(source.node, pattern(rank, axes))];
    let node = build_elementwise(stage.program, ScalarOp::Identity, operands);
    let mut shape = source.shape.clone();
    shape[rank - 1] = 1;
    plain_value(node, shape)
}

/// `source` along the signal axis at `positions`: element `i` of the result is `positions[i]`.
pub(super) fn pick(
    stage: &mut Stage<'_, '_>,
    source: &Value,
    (name, positions): (&str, &[usize]),
) -> Value {
    let axis = stage.pre.len();
    let index = index_node(stage, name, positions);
    gather_along(stage.program, source, axis, index, positions.len() as u64)
}

/// Where each halfcomplex cell comes from in `[real of bins.., imag of bins..]`.
fn pack_positions(length: usize) -> Vec<usize> {
    let bins = length / 2 + 1;
    let mut positions = alloc::vec![0];
    for bin in 1..=(length - 1) / 2 {
        positions.extend([bin, bins + bin]);
    }
    if length > 1 && length.is_multiple_of(2) {
        positions.push(length / 2);
    }
    positions
}

fn packed(stage: &mut Stage<'_, '_>, spectrum: &Value, length: usize) -> Result<Value, LowerError> {
    let axis = stage.pre.len();
    let real = part_of(spectrum, 0, stage);
    let imag = part_of(spectrum, 1, stage);
    let both = concat_pair(stage.program, stage.node, &real, &imag, axis)?;
    Ok(pick(stage, &both, ("Half", &pack_positions(length))))
}

/// The real signal of the half spectrum `input` (`[pre.., e, post.., 2]`), normalized by `1/n`.
pub(super) fn real_inverse(
    stage: &mut Stage<'_, '_>,
    input: &Value,
    length: usize,
) -> Result<Value, LowerError> {
    stage.factors = alloc::vec![length];
    let axis = stage.pre.len();
    let bins = (length / 2 + 1) as u64;
    let spectrum = stage.resize(input, axis, bins)?;
    let half = packed(stage, &spectrum, length)?;
    match dft_plan::real_engine(length) {
        Engine::Packed => real_signal(stage, &half),
        Engine::Bluestein => blue_backward(stage, &half, length),
    }
}
