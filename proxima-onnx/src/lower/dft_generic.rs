//! pocketfft's `passg` (pocketfft_hdronly.h:1365-1459), the generic butterfly for a prime radix
//! above 11. `CH` holds the sums and differences of leg pairs, each output pair `(l, ip - l)`
//! accumulates the weighted taps two at a time in the header's order, and the pair is split by
//! `PM` and twiddled exactly as the small passes do.

use alloc::vec::Vec;

use super::LowerError;
use super::dft_pass::{Complex, Operand, Pass, Stage};
use super::dft_radix::{pair_add, pair_sub};
use super::dft_twiddle::root_codes;
use proxima_numeric::wide::neg;

/// `wal[index]`: the direction-signed table root of one index, and its negated imaginary part.
struct Weight {
    cosine: Operand,
    sine: Operand,
    minus_sine: Operand,
}

fn weights(
    stage: &mut Stage<'_, '_>,
    pass: &Pass,
    radix: usize,
) -> Result<Vec<Weight>, LowerError> {
    let blocks: usize = stage.factors[..pass.step].iter().product();
    let ido: usize = stage.factors[pass.step + 1..].iter().product();
    let length: usize = stage.factors.iter().product();
    let mut table = Vec::new();
    for index in 1..radix {
        let (cosine, sine) = root_codes(stage, index * blocks * ido, length)?;
        let directed = stage.directed_code(sine);
        let minus_directed = neg(&stage.layout, directed);
        table.push(Weight {
            cosine: stage.scalar_code(cosine)?,
            sine: stage.scalar_code(directed)?,
            minus_sine: stage.scalar_code(minus_directed)?,
        });
    }
    Ok(table)
}

fn pick(value: &Complex, imag: bool) -> &Operand {
    if imag { &value.1 } else { &value.0 }
}

/// `CH(.., 0)` is leg 0; `CH(.., j)` and `CH(.., ip - j)` are `PM` of legs `j` and `ip - j`.
fn butterflies(stage: &mut Stage<'_, '_>, pass: &Pass, radix: usize) -> Vec<Complex> {
    let mut taps = alloc::vec![stage.read(pass, 0); radix];
    for index in 1..radix.div_ceil(2) {
        let (low, high) = (stage.read(pass, index), stage.read(pass, radix - index));
        taps[index] = pair_add(stage, &low, &high);
        taps[radix - index] = pair_sub(stage, &low, &high);
    }
    taps
}

/// The `(tap index, weight index)` groups after the first two taps: pairs, then a single tail.
fn schedule(radix: usize, output: usize) -> Vec<Vec<(usize, usize)>> {
    let half = radix.div_ceil(2);
    let mut weight = 2 * output;
    let mut next = || {
        weight += output;
        if weight > radix {
            weight -= radix;
        }
        weight
    };
    let mut groups = Vec::new();
    let mut tap = 3;
    while tap + 1 < half {
        groups.push(alloc::vec![(tap, next()), (tap + 1, next())]);
        tap += 2;
    }
    while tap < half {
        groups.push(alloc::vec![(tap, next())]);
        tap += 1;
    }
    groups
}

/// `sum of tap * weight` over a group, the first product first.
fn group_sum(stage: &mut Stage<'_, '_>, terms: &[(&Operand, &Operand)]) -> Operand {
    let mut total = stage.mul(terms[0].0, terms[0].1);
    for (tap, weight) in &terms[1..] {
        let product = stage.mul(tap, weight);
        total = stage.add(&total, &product);
    }
    total
}

/// `CX2(ik, l)`: `CH0 + w[l] CH1 + w[2l] CH2`, then the grouped taps added in order.
fn cosine_side(
    stage: &mut Stage<'_, '_>,
    taps: &[Complex],
    table: &[Weight],
    (radix, output, imag): (usize, usize, bool),
) -> Operand {
    let first = stage.mul(&table[output - 1].cosine, pick(&taps[1], imag));
    let second = stage.mul(&table[2 * output - 1].cosine, pick(&taps[2], imag));
    let leading = stage.add(pick(&taps[0], imag), &first);
    let mut total = stage.add(&leading, &second);
    for group in schedule(radix, output) {
        let terms: Vec<_> = group
            .iter()
            .map(|&(tap, weight)| (pick(&taps[tap], imag), &table[weight - 1].cosine))
            .collect();
        let grouped = group_sum(stage, &terms);
        total = stage.add(&total, &grouped);
    }
    total
}

/// `CX2(ik, ip - l)`: the other part of the taps against the sines, subtracted for the real part
/// and added for the imaginary.
fn sine_side(
    stage: &mut Stage<'_, '_>,
    taps: &[Complex],
    table: &[Weight],
    (radix, output, imag): (usize, usize, bool),
) -> Operand {
    let (one, two) = (&table[output - 1], &table[2 * output - 1]);
    let lead = if imag { &one.sine } else { &one.minus_sine };
    let first = stage.mul(lead, pick(&taps[radix - 1], !imag));
    let second = stage.mul(&two.sine, pick(&taps[radix - 2], !imag));
    let mut total = if imag {
        stage.add(&first, &second)
    } else {
        stage.sub(&first, &second)
    };
    for group in schedule(radix, output) {
        let terms: Vec<_> = group
            .iter()
            .map(|&(tap, weight)| (pick(&taps[radix - tap], !imag), &table[weight - 1].sine))
            .collect();
        let grouped = group_sum(stage, &terms);
        total = if imag {
            stage.add(&total, &grouped)
        } else {
            stage.sub(&total, &grouped)
        };
    }
    total
}

/// The output legs of a pass over a prime radix above 11.
pub(super) fn generic(
    stage: &mut Stage<'_, '_>,
    pass: &Pass,
    radix: usize,
) -> Result<Vec<Complex>, LowerError> {
    let table = weights(stage, pass, radix)?;
    let taps = butterflies(stage, pass, radix);
    let mut zero = taps[0].clone();
    for tap in &taps[1..radix.div_ceil(2)] {
        zero = pair_add(stage, &zero, tap);
    }
    let mut ordered = alloc::vec![zero; radix];
    for output in 1..radix.div_ceil(2) {
        let real = (radix, output, false);
        let imag = (radix, output, true);
        let plain = (
            cosine_side(stage, &taps, &table, real),
            cosine_side(stage, &taps, &table, imag),
        );
        let mirror = (
            sine_side(stage, &taps, &table, real),
            sine_side(stage, &taps, &table, imag),
        );
        let plus = pair_add(stage, &plain, &mirror);
        let minus = pair_sub(stage, &plain, &mirror);
        ordered[output] = stage.twiddled(pass, output, plus);
        ordered[radix - output] = stage.twiddled(pass, radix - output, minus);
    }
    Ok(ordered)
}
