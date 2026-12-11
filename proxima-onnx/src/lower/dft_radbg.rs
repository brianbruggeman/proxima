//! pocketfft's `radbg` (pocketfft_hdronly.h:2126-2260), the generic real backward pass for a prime
//! radix above 5. Its `ido` is always odd (the generic factors run last), so a leg is one head and
//! `(ido - 1) / 2` pairs. The paired input legs spread into `CH2` lanes, the weighted sums of
//! `radfg` run over them, the results split into head and pair cells again, and the pair cells
//! are rotated by their twiddles before the pass writes them.

use alloc::format;
use alloc::vec::Vec;

use proxima_tensor::op::ConstantLiteral;

use super::LowerError;
use super::dft_pass::{Complex, Operand, Stage};
use super::dft_radf::plus_minus;
use super::dft_radfg::{accumulate, head_targets, leg_sum, pair_targets, table};
use super::dft_real::{Lanes, Shape};
use super::extra::reject;

/// `CH(., k, j)` and `CH(., k, ip - j)` from the input legs `2j - 1` and `2j` (header 2144-2169).
fn spread_pair(
    lanes: &mut Lanes<'_, '_, '_>,
    (leg, mirror): (usize, usize),
) -> Result<(Operand, Operand), LowerError> {
    let (shape, source) = (lanes.shape, 2 * leg - 1);
    let (tail, head) = (lanes.tail(source), lanes.head(source + 1));
    let two = lanes.stage.scalar(ConstantLiteral::from(2u8));
    let low_head = lanes.stage.mul(&two, &tail);
    let high_head = lanes.stage.mul(&two, &head);
    let mut low_parts = alloc::vec![(low_head, head_targets(shape))];
    let mut high_parts = alloc::vec![(high_head, head_targets(shape))];
    if shape.ido > 1 {
        let (above, below) = (lanes.pair(source + 1), lanes.mirrored_pair(source));
        let stage = &mut *lanes.stage;
        let (low_real, high_real) = plus_minus(stage, &above.0, &below.0);
        let (high_imag, low_imag) = plus_minus(stage, &above.1, &below.1);
        low_parts.push((low_real, pair_targets(shape, 0)));
        low_parts.push((low_imag, pair_targets(shape, 1)));
        high_parts.push((high_real, pair_targets(shape, 0)));
        high_parts.push((high_imag, pair_targets(shape, 1)));
    }
    let low = lanes.assemble_leg(low_parts, &format!("C{leg}"))?;
    let high = lanes.assemble_leg(high_parts, &format!("C{mirror}"))?;
    Ok((low, high))
}

fn spread_legs(lanes: &mut Lanes<'_, '_, '_>) -> Result<Vec<Operand>, LowerError> {
    let radix = lanes.shape.radix;
    let mut legs: Vec<Option<Operand>> = alloc::vec![None; radix];
    legs[0] = Some(lanes.leg_lane(0));
    for leg in 1..radix.div_ceil(2) {
        let (low, high) = spread_pair(lanes, (leg, radix - leg))?;
        legs[leg] = Some(low);
        legs[radix - leg] = Some(high);
    }
    Ok(legs.into_iter().flatten().collect())
}

/// `value * w` for the twiddle `w = (wr, wi)`: `wr*re - wi*im`, `wr*im + wi*re`.
fn rotate(stage: &mut Stage<'_, '_>, weight: &Complex, value: &Complex) -> Complex {
    let ((weight_real, weight_imag), (real, imag)) = (weight, value);
    let (real_real, imag_imag) = (stage.mul(weight_real, real), stage.mul(weight_imag, imag));
    let (real_imag, imag_real) = (stage.mul(weight_real, imag), stage.mul(weight_imag, real));
    (
        stage.sub(&real_real, &imag_imag),
        stage.add(&real_imag, &imag_real),
    )
}

fn put_rotated(
    lanes: &mut Lanes<'_, '_, '_>,
    leg: usize,
    value: &Complex,
) -> Result<(), LowerError> {
    let weight = lanes.twiddle(leg)?;
    let (real, imag) = rotate(lanes.stage, &weight, value);
    lanes.put_pair(leg, &real, (false, false));
    lanes.put_pair(leg, &imag, (false, true));
    Ok(())
}

/// The heads and pairs of `CH(., k, j)` and `CH(., k, ip - j)` from `C1` (header 2230-2260).
fn write_pair(
    lanes: &mut Lanes<'_, '_, '_>,
    (lower, upper): (&Operand, &Operand),
    output: usize,
) -> Result<(), LowerError> {
    let shape = lanes.shape;
    let (count, mirror) = (shape.ido * shape.blocks, shape.radix - output);
    let low_head = lanes.sub_lane(lower, count, head_targets(shape));
    let high_head = lanes.sub_lane(upper, count, head_targets(shape));
    let (sum, diff) = plus_minus(lanes.stage, &low_head, &high_head);
    lanes.put_cell((mirror, 0), &sum);
    lanes.put_cell((output, 0), &diff);
    if shape.ido == 1 {
        return Ok(());
    }
    let low_real = lanes.sub_lane(lower, count, pair_targets(shape, 0));
    let low_imag = lanes.sub_lane(lower, count, pair_targets(shape, 1));
    let high_real = lanes.sub_lane(upper, count, pair_targets(shape, 0));
    let high_imag = lanes.sub_lane(upper, count, pair_targets(shape, 1));
    let stage = &mut *lanes.stage;
    let (mirror_real, output_real) = plus_minus(stage, &low_real, &high_imag);
    let (output_imag, mirror_imag) = plus_minus(stage, &low_imag, &high_real);
    put_rotated(lanes, output, &(output_real, output_imag))?;
    put_rotated(lanes, mirror, &(mirror_real, mirror_imag))
}

/// The generic real backward pass over a prime radix above 5.
pub(super) fn radbg(lanes: &mut Lanes<'_, '_, '_>) -> Result<(), LowerError> {
    let Shape {
        radix, blocks, ido, ..
    } = lanes.shape;
    if ido.is_multiple_of(2) {
        let reason = format!("DFT real generic pass needs an odd ido, found {ido}");
        return Err(reject(lanes.stage.node, reason));
    }
    let entries = table(lanes)?;
    let legs = spread_legs(lanes)?;
    let zero = leg_sum(lanes.stage, &legs);
    lanes.put_targets((0..ido * blocks).collect(), &zero);
    for output in 1..radix.div_ceil(2) {
        let pair = accumulate(lanes, (&legs[..], &entries[..]), output);
        write_pair(lanes, (&pair.0, &pair.1), output)?;
    }
    Ok(())
}
