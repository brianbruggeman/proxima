//! pocketfft's odd-radix butterflies `pass5` (1027-1092), `pass7` (1098-1160) and `pass11`
//! (1272-1334) as one function: every `PARTSTEP` is the same chain over `x_m = tw(u*m)r` and
//! `y_m = +-tw(u*m)i`, where `u*m` is folded into `1..=radix/2` and the sign of `y_m` follows the
//! fold. The header spells the same tables out per radix (`+tw2i, -tw3i, -tw1i`).

use alloc::string::String;
use alloc::vec::Vec;

use super::LowerError;
use super::dft_pass::{Complex, Operand, Pass, Stage};
use super::dft_radix::{pair_add, pair_sub};
use super::dft_twiddle::root_codes;
use super::extra::reject;

/// `tw1r..twHr` and the direction-signed `tw1i..twHi` for `H = radix / 2` as scalar operands.
fn constants(
    stage: &mut Stage<'_, '_>,
    radix: usize,
) -> Result<Vec<(Operand, Operand)>, LowerError> {
    let mut found = Vec::new();
    for index in 1..=radix / 2 {
        let (cosine, sine) = root_codes(stage, index, radix)?;
        let directed = stage.directed_code(sine);
        found.push((stage.scalar_code(cosine)?, stage.scalar_code(directed)?));
    }
    Ok(found)
}

/// The folded table index of `u*m` and whether it fell in the upper half (a `-tw..i` term).
fn fold(radix: usize, product: usize) -> (usize, bool) {
    let residue = product % radix;
    match residue > radix / 2 {
        true => (radix - residue, true),
        false => (residue, false),
    }
}

fn pick(value: &Complex, imag: bool) -> &Operand {
    if imag { &value.1 } else { &value.0 }
}

/// `t1 + x1*s1 + x2*s2 + ...` over one part, left to right.
fn cosine_chain(
    stage: &mut Stage<'_, '_>,
    base: &Operand,
    terms: &[(&Operand, &Operand)],
) -> Operand {
    let mut total = base.clone();
    for (weight, sum) in terms {
        let product = stage.mul(weight, sum);
        total = stage.add(&total, &product);
    }
    total
}

/// `y1*d1 +- y2*d2 +- ...` over one part, left to right; the first term always adds.
fn sine_chain(stage: &mut Stage<'_, '_>, terms: &[(&Operand, &Operand, bool)]) -> Option<Operand> {
    let (first, rest) = terms.split_first()?;
    let mut total = stage.mul(first.0, first.1);
    for (weight, diff, subtract) in rest {
        let product = stage.mul(weight, diff);
        total = match subtract {
            true => stage.sub(&total, &product),
            false => stage.add(&total, &product),
        };
    }
    Some(total)
}

/// The sums, differences and constants one radix shares across its output pairs.
struct Taps {
    base: Complex,
    sums: Vec<Complex>,
    diffs: Vec<Complex>,
    table: Vec<(Operand, Operand)>,
}

fn part_chains(
    stage: &mut Stage<'_, '_>,
    taps: &Taps,
    weights: &[(usize, bool)],
    imag: bool,
) -> Option<(Operand, Operand)> {
    let cosine: Vec<(&Operand, &Operand)> = weights
        .iter()
        .zip(&taps.sums)
        .map(|(&(index, _), sum)| (&taps.table[index - 1].0, pick(sum, imag)))
        .collect();
    let sine: Vec<(&Operand, &Operand, bool)> = weights
        .iter()
        .zip(&taps.diffs)
        .map(|(&(index, lower), diff)| (&taps.table[index - 1].1, pick(diff, imag), lower))
        .collect();
    let above = cosine_chain(stage, pick(&taps.base, imag), &cosine);
    Some((above, sine_chain(stage, &sine)?))
}

/// `PARTSTEP(u, radix - u)`: the `(ca + cb, ca - cb)` pair before twiddling.
fn output_pair(
    stage: &mut Stage<'_, '_>,
    taps: &Taps,
    (radix, output): (usize, usize),
) -> Option<(Complex, Complex)> {
    let weights: Vec<(usize, bool)> = (1..=radix / 2)
        .map(|index| fold(radix, output * index))
        .collect();
    let (above_real, sine_real) = part_chains(stage, taps, &weights, false)?;
    let (above_imag, sine_imag) = part_chains(stage, taps, &weights, true)?;
    let beside = (stage.negate(&sine_imag), sine_real);
    let above = (above_real, above_imag);
    Some((
        pair_add(stage, &above, &beside),
        pair_sub(stage, &above, &beside),
    ))
}

/// The output legs of a pass over an odd radix of 5, 7 or 11.
pub(super) fn star(
    stage: &mut Stage<'_, '_>,
    pass: &Pass,
    radix: usize,
) -> Result<Vec<Complex>, LowerError> {
    let table = constants(stage, radix)?;
    let base = stage.read(pass, 0);
    let (mut sums, mut diffs) = (Vec::new(), Vec::new());
    for index in 1..=radix / 2 {
        let (low, high) = (stage.read(pass, index), stage.read(pass, radix - index));
        sums.push(pair_add(stage, &low, &high));
        diffs.push(pair_sub(stage, &low, &high));
    }
    let mut zero = base.clone();
    for sum in &sums {
        zero = pair_add(stage, &zero, sum);
    }
    let taps = Taps {
        base,
        sums,
        diffs,
        table,
    };
    let mut ordered: Vec<Option<Complex>> = alloc::vec![None; radix];
    ordered[0] = Some(zero);
    for output in 1..=radix / 2 {
        let pair = output_pair(stage, &taps, (radix, output))
            .ok_or_else(|| reject(stage.node, String::from("DFT radix has no sine terms")))?;
        ordered[output] = Some(stage.twiddled(pass, output, pair.0));
        ordered[radix - output] = Some(stage.twiddled(pass, radix - output, pair.1));
    }
    Ok(ordered.into_iter().flatten().collect())
}
