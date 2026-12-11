//! pocketfft's `radfg` (pocketfft_hdronly.h:1804-1945), the generic real forward pass for a prime
//! radix above 5. Its `ido` is always odd (the generic factors are processed first), so the cells
//! of a leg are one head and `(ido - 1) / 2` pairs. The legs are rotated and combined as whole
//! lanes of `ido * l1` cells, `CH2(ik, l)` accumulates the weighted legs in the header's grouping
//! of four, two and one, and the result is written back through the same cell targets as `radf`.

use alloc::format;
use alloc::vec::Vec;

use super::LowerError;
use super::dft_pass::{Complex, Operand, Stage};
use super::dft_radf::{mulpm, plus_minus};
use super::dft_real::{Lanes, Shape};
use super::dft_twiddle::root;
use super::extra::reject;

/// `csarr`: `(cos, sin)` of `2 pi m / ip` as scalars, the upper half mirrored (header 2379-2389).
pub(super) fn table(lanes: &mut Lanes<'_, '_, '_>) -> Result<Vec<Complex>, LowerError> {
    let Shape { radix, length, .. } = lanes.shape;
    let mut entries = Vec::new();
    for index in 0..radix {
        let folded = index.min(radix - index);
        let (cosine, sine) = root(lanes.stage.node, folded * (length / radix), length)?;
        let signed = if index > radix - index { -sine } else { sine };
        entries.push((lanes.stage.scalar(cosine), lanes.stage.scalar(signed)));
    }
    Ok(entries)
}

pub(super) fn pair_targets(shape: Shape, part: usize) -> Vec<usize> {
    let Shape { blocks, ido, .. } = shape;
    (0..blocks)
        .flat_map(|block| (0..shape.pairs()).map(move |pair| ido * block + 2 * pair + 1 + part))
        .collect()
}

/// The `ik` of each block's head cell `(0, k)`.
pub(super) fn head_targets(shape: Shape) -> Vec<usize> {
    (0..shape.blocks).map(|block| shape.ido * block).collect()
}

/// `CH2(ik, 0) = C2(ik, 0) + C2(ik, 1) + ...` over the first `ipph` legs, left to right.
pub(super) fn leg_sum(stage: &mut Stage<'_, '_>, legs: &[Operand]) -> Operand {
    let mut total = legs[0].clone();
    for leg in &legs[1..legs.len().div_ceil(2)] {
        total = stage.add(&total, leg);
    }
    total
}

/// Legs `leg` and `radix - leg` after the twiddle rotation and `MPINPLACE` (header 1824-1853).
fn rotate_pair(
    lanes: &mut Lanes<'_, '_, '_>,
    (leg, mirror): (usize, usize),
) -> Result<(Operand, Operand), LowerError> {
    let shape = lanes.shape;
    let (low_head, high_head) = (lanes.head(leg), lanes.head(mirror));
    let new_high = lanes.stage.sub(&high_head, &low_head);
    let new_low = lanes.stage.add(&high_head, &low_head);
    let mut low_parts = alloc::vec![(new_low, head_targets(shape))];
    let mut high_parts = alloc::vec![(new_high, head_targets(shape))];
    if shape.ido > 1 {
        let (low_weight, high_weight) = (lanes.twiddle(leg)?, lanes.twiddle(mirror)?);
        let (low_cells, high_cells) = (lanes.pair(leg), lanes.pair(mirror));
        let (low_first, low_second) = mulpm(lanes.stage, &low_weight, &low_cells);
        let (high_first, high_second) = mulpm(lanes.stage, &high_weight, &high_cells);
        let stage = &mut *lanes.stage;
        let (low_real, high_imag) = plus_minus(stage, &high_first, &low_first);
        let (low_imag, high_real) = plus_minus(stage, &low_second, &high_second);
        low_parts.push((low_real, pair_targets(shape, 0)));
        low_parts.push((low_imag, pair_targets(shape, 1)));
        high_parts.push((high_real, pair_targets(shape, 0)));
        high_parts.push((high_imag, pair_targets(shape, 1)));
    }
    let low = lanes.assemble_leg(low_parts, &format!("G{leg}"))?;
    let high = lanes.assemble_leg(high_parts, &format!("G{mirror}"))?;
    Ok((low, high))
}

fn rotated_legs(lanes: &mut Lanes<'_, '_, '_>) -> Result<Vec<Operand>, LowerError> {
    let radix = lanes.shape.radix;
    let mut legs: Vec<Option<Operand>> = alloc::vec![None; radix];
    legs[0] = Some(lanes.leg_lane(0));
    for leg in 1..radix.div_ceil(2) {
        let (low, high) = rotate_pair(lanes, (leg, radix - leg))?;
        legs[leg] = Some(low);
        legs[radix - leg] = Some(high);
    }
    let cells = legs.into_iter().flatten();
    Ok(cells.collect())
}

/// The `(tap, table index)` groups of `CH2(ik, l)` after the first two taps: four, two, one.
pub(super) fn groups(radix: usize, output: usize) -> Vec<Vec<(usize, usize)>> {
    let half = radix.div_ceil(2);
    let mut angle = 2 * output;
    let mut next = || {
        angle += output;
        if angle >= radix {
            angle -= radix;
        }
        angle
    };
    let mut found = Vec::new();
    let mut tap = 3;
    while tap + 3 < half {
        found.push((0..4).map(|offset| (tap + offset, next())).collect());
        tap += 4;
    }
    while tap + 1 < half {
        found.push((0..2).map(|offset| (tap + offset, next())).collect());
        tap += 2;
    }
    while tap < half {
        found.push(alloc::vec![(tap, next())]);
        tap += 1;
    }
    found
}

/// `a0*b0 + a1*b1 + ...` left to right.
pub(super) fn sum_products(stage: &mut Stage<'_, '_>, terms: &[(&Operand, &Operand)]) -> Operand {
    let mut total = stage.mul(terms[0].0, terms[0].1);
    for (weight, leg) in &terms[1..] {
        let product = stage.mul(weight, leg);
        total = stage.add(&total, &product);
    }
    total
}

/// `(CH2(ik, l), CH2(ik, ip - l))` for one output (header 1857-1900).
pub(super) fn accumulate(
    lanes: &mut Lanes<'_, '_, '_>,
    (legs, entries): (&[Operand], &[Complex]),
    output: usize,
) -> (Operand, Operand) {
    let radix = lanes.shape.radix;
    let stage = &mut *lanes.stage;
    let (one, two) = (&entries[output], &entries[2 * output]);
    let first = stage.mul(&one.0, &legs[1]);
    let second = stage.mul(&two.0, &legs[2]);
    let leading = stage.add(&legs[0], &first);
    let mut lower = stage.add(&leading, &second);
    let mut upper = sum_products(
        stage,
        &[(&one.1, &legs[radix - 1]), (&two.1, &legs[radix - 2])],
    );
    for group in groups(radix, output) {
        let cosines: Vec<_> = group
            .iter()
            .map(|&(tap, angle)| (&entries[angle].0, &legs[tap]))
            .collect();
        let sines: Vec<_> = group
            .iter()
            .map(|&(tap, angle)| (&entries[angle].1, &legs[radix - tap]))
            .collect();
        let (above, beside) = (sum_products(stage, &cosines), sum_products(stage, &sines));
        lower = stage.add(&lower, &above);
        upper = stage.add(&upper, &beside);
    }
    (lower, upper)
}

/// The generic real forward pass over a prime radix above 5.
pub(super) fn radfg(lanes: &mut Lanes<'_, '_, '_>) -> Result<(), LowerError> {
    let shape = lanes.shape;
    let Shape {
        radix, blocks, ido, ..
    } = shape;
    if ido.is_multiple_of(2) {
        let reason = format!("DFT real generic pass needs an odd ido, found {ido}");
        return Err(reject(lanes.stage.node, reason));
    }
    let entries = table(lanes)?;
    let legs = rotated_legs(lanes)?;
    let half = radix.div_ceil(2);
    let zero = leg_sum(lanes.stage, &legs);
    let mut combined: Vec<Option<Operand>> = alloc::vec![None; radix];
    for output in 1..half {
        let (lower, upper) = accumulate(lanes, (&legs[..], &entries[..]), output);
        combined[output] = Some(lower);
        combined[radix - output] = Some(upper);
    }
    let count = ido * blocks;
    let targets = (0..count)
        .map(|cell| cell % ido + ido * radix * (cell / ido))
        .collect();
    lanes.put_targets(targets, &zero);
    for output in 1..half {
        let (low, high) = (combined[output].clone(), combined[radix - output].clone());
        if let (Some(low), Some(high)) = (low, high) {
            write_pair(lanes, (&low, &high), output);
        }
    }
    Ok(())
}

/// `CC(., 2j - 1, k)` and `CC(., 2j, k)` from legs `j` and `ip - j` (header 1902-1944).
fn write_pair(lanes: &mut Lanes<'_, '_, '_>, (low, high): (&Operand, &Operand), output: usize) {
    let shape = lanes.shape;
    let (count, leg) = (shape.ido * shape.blocks, 2 * output - 1);
    let low_head = lanes.sub_lane(low, count, head_targets(shape));
    let high_head = lanes.sub_lane(high, count, head_targets(shape));
    lanes.put_cell((leg, shape.ido - 1), &low_head);
    lanes.put_cell((leg + 1, 0), &high_head);
    if shape.ido == 1 {
        return;
    }
    let low_real = lanes.sub_lane(low, count, pair_targets(shape, 0));
    let low_imag = lanes.sub_lane(low, count, pair_targets(shape, 1));
    let high_real = lanes.sub_lane(high, count, pair_targets(shape, 0));
    let high_imag = lanes.sub_lane(high, count, pair_targets(shape, 1));
    let stage = &mut *lanes.stage;
    let sum_real = stage.add(&low_real, &high_real);
    let diff_real = stage.sub(&low_real, &high_real);
    let sum_imag = stage.add(&low_imag, &high_imag);
    let diff_imag = stage.sub(&high_imag, &low_imag);
    lanes.put_pair(leg + 1, &sum_real, (false, false));
    lanes.put_pair(leg, &diff_real, (true, false));
    lanes.put_pair(leg + 1, &sum_imag, (false, true));
    lanes.put_pair(leg, &diff_imag, (true, true));
}
