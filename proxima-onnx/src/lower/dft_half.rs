//! numpy's `rfft_impl` (`_pocketfft_umath.cpp:142-190`) on top of the real plan: the halfcomplex
//! result `[r0, r1, i1, r2, i2, ...]` becomes complex bins `0..=n/2` with exact-zero imaginary
//! parts at DC and, for an even length, at Nyquist; a full-length output appends the conjugate
//! mirror of bins `m..=1`, as numpy's copy loop fills the upper half of `fft` of a real signal.

use alloc::string::String;
use alloc::vec::Vec;

use proxima_tensor::{AxisIndex, AxisTerm, Extent, ScalarOp};

use super::dft_pass::{Stage, pattern, plain_axis};
use super::dft_plan::{self, Engine};
use super::dft_real::halfcomplex;
use super::dft_realblue::blue_forward;
use super::extra::reject;
use super::{LowerError, Value, build_elementwise, concat_pair, plain_value};

/// A strided read of `source` along `axis`: index `coeff * i + offset` for `i < length`.
fn strided(
    stage: &mut Stage<'_, '_>,
    source: &Value,
    (axis, coeff, offset): (usize, i32, i32),
    length: usize,
) -> Value {
    let rank = source.shape.len();
    let mut axes: Vec<AxisIndex> = (0..rank).map(plain_axis).collect();
    axes[axis] = AxisIndex {
        terms: [AxisTerm::scaled(axis as u16, coeff)].into_iter().collect(),
        offset,
        len: Some(Extent::Static(length as u32)),
    };
    let operands = alloc::vec![(source.node, pattern(rank, axes))];
    let node = build_elementwise(stage.program, ScalarOp::Identity, operands);
    let mut shape = source.shape.clone();
    shape[axis] = length as u64;
    plain_value(node, shape)
}

fn complex_pair(
    stage: &mut Stage<'_, '_>,
    (real, imag): (&Value, &Value),
) -> Result<Value, LowerError> {
    let last = real.shape.len() - 1;
    concat_pair(stage.program, stage.node, real, imag, last)
}

/// `[DC, bins 1..=m, Nyquist?]` as complex rows with exact-zero DC and Nyquist imaginary parts.
fn half_rows(
    stage: &mut Stage<'_, '_>,
    halfcomplex: &Value,
    length: usize,
) -> Result<Vec<Value>, LowerError> {
    let axis = stage.pre.len();
    let pairs = (length - 1) / 2;
    let single = |offset: usize| (axis, 1, offset as i32);
    let first = strided(stage, halfcomplex, single(0), 1);
    let zero = stage.zero_leaf("ZeroEnd", first.shape.clone())?;
    let mut rows = alloc::vec![complex_pair(stage, (&first, &zero))?];
    if pairs > 0 {
        let real = strided(stage, halfcomplex, (axis, 2, 1), pairs);
        let imag = strided(stage, halfcomplex, (axis, 2, 2), pairs);
        rows.push(complex_pair(stage, (&real, &imag))?);
    }
    if length.is_multiple_of(2) {
        let nyquist = strided(stage, halfcomplex, single(length - 1), 1);
        rows.push(complex_pair(stage, (&nyquist, &zero))?);
    }
    Ok(rows)
}

/// `conj(bin k)` for `k = m, ..., 1`: the upper half of a full-length spectrum.
fn mirror(
    stage: &mut Stage<'_, '_>,
    halfcomplex: &Value,
    length: usize,
) -> Result<Option<Value>, LowerError> {
    let axis = stage.pre.len();
    let pairs = (length - 1) / 2;
    if pairs == 0 {
        return Ok(None);
    }
    let top = 2 * pairs as i32;
    let real = strided(stage, halfcomplex, (axis, -2, top - 1), pairs);
    let imag = strided(stage, halfcomplex, (axis, -2, top), pairs);
    let operand = stage.ident(imag.node);
    let negated = stage.negate(&operand);
    let flipped = plain_value(negated.0, imag.shape.clone());
    Ok(Some(complex_pair(stage, (&real, &flipped))?))
}

/// The complex spectrum of the real signal `input` (`[pre.., n, post.., 1]`) under numpy's
/// `rfft_impl`: bins `0..=n/2` when `onesided`, else all `n` with the conjugate mirror.
pub(super) fn real_spectrum(
    stage: &mut Stage<'_, '_>,
    input: &Value,
    onesided: bool,
) -> Result<Value, LowerError> {
    let length = input.shape[stage.pre.len()] as usize;
    stage.factors = alloc::vec![length];
    let packed = match dft_plan::real_engine(length) {
        Engine::Packed => halfcomplex(stage, input)?,
        Engine::Bluestein => blue_forward(stage, input, length)?,
    };
    let axis = stage.pre.len();
    let mut rows = half_rows(stage, &packed, length)?;
    if !onesided && let Some(upper) = mirror(stage, &packed, length)? {
        rows.push(upper);
    }
    let mut rows = rows.into_iter();
    let first = rows.next();
    let mut whole =
        first.ok_or_else(|| reject(stage.node, String::from("DFT spectrum has no rows")))?;
    for next in rows {
        whole = concat_pair(stage.program, stage.node, &whole, &next, axis)?;
    }
    Ok(whole)
}
