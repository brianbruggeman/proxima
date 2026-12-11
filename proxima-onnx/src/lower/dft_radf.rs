//! pocketfft's `radf2`, `radf3`, `radf4` and `radf5` (pocketfft_hdronly.h:1625-1802). Each takes
//! the head and tail cells (`CC(0, k, j)` and `CC(ido - 1, k, j)`) and then the `(i - 1, i)` cell
//! pairs, every expression in the header's order: `MULPM(a, b, c, d, e, f)` is `a = c*e + d*f`,
//! `b = c*f - d*e`, and `PM(a, b, c, d)` is `a = c + d`, `b = c - d`.

use alloc::format;
use alloc::vec::Vec;

use super::LowerError;
use super::dft_pass::{Complex, Operand, Stage};
use super::dft_real::Lanes;
use super::dft_twiddle::root;
use super::extra::reject;

pub(super) fn has_radf(factor: usize) -> bool {
    matches!(factor, 2..=5)
}

pub(super) fn radf(lanes: &mut Lanes<'_, '_, '_>) -> Result<(), LowerError> {
    match lanes.shape.radix {
        2 => radf2(lanes),
        3 => radf3(lanes),
        4 => radf4(lanes),
        5 => radf5(lanes),
        other => Err(reject(
            lanes.stage.node,
            format!("DFT real radix {other} has no pass yet"),
        )),
    }
}

fn plus_minus(stage: &mut Stage<'_, '_>, lhs: &Operand, rhs: &Operand) -> (Operand, Operand) {
    (stage.add(lhs, rhs), stage.sub(lhs, rhs))
}

/// `(a, b) = conj(w) * (re + i im)` with `w = (wr, wi)`.
fn mulpm(stage: &mut Stage<'_, '_>, weight: &Complex, value: &Complex) -> Complex {
    let (weight_real, weight_imag) = weight;
    let (real, imag) = value;
    let (wr_real, wi_imag) = (stage.mul(weight_real, real), stage.mul(weight_imag, imag));
    let (wr_imag, wi_real) = (stage.mul(weight_real, imag), stage.mul(weight_imag, real));
    (stage.add(&wr_real, &wi_imag), stage.sub(&wr_imag, &wi_real))
}

/// The legs `1..ip` after `MULPM` by their twiddles.
fn rotated(lanes: &mut Lanes<'_, '_, '_>) -> Result<Vec<Complex>, LowerError> {
    let mut legs = Vec::new();
    for leg in 1..lanes.shape.radix {
        let weight = lanes.twiddle(leg)?;
        let value = lanes.pair(leg);
        legs.push(mulpm(lanes.stage, &weight, &value));
    }
    Ok(legs)
}

/// `POCKETFFT_REARRANGE(rx, ix, ry, iy)`: `rx = rx + ry`, `ix = ix + iy`, `ry = ix - iy`,
/// `iy = ry - rx`, all from the inputs.
fn rearrange(stage: &mut Stage<'_, '_>, low: &Complex, high: &Complex) -> (Complex, Complex) {
    let (low_real, low_imag) = low;
    let (high_real, high_imag) = high;
    let (sum_real, diff_real) = (
        stage.add(low_real, high_real),
        stage.sub(high_real, low_real),
    );
    let (sum_imag, diff_imag) = (
        stage.add(low_imag, high_imag),
        stage.sub(low_imag, high_imag),
    );
    ((sum_real, sum_imag), (diff_imag, diff_real))
}

fn radf2(lanes: &mut Lanes<'_, '_, '_>) -> Result<(), LowerError> {
    let ido = lanes.shape.ido;
    let (first, second) = (lanes.head(0), lanes.head(1));
    let (sum, diff) = plus_minus(lanes.stage, &first, &second);
    lanes.put_cell((0, 0), &sum);
    lanes.put_cell((1, ido - 1), &diff);
    if ido.is_multiple_of(2) {
        let (tail_first, tail_second) = (lanes.tail(0), lanes.tail(1));
        let negated = lanes.stage.negate(&tail_second);
        lanes.put_cell((1, 0), &negated);
        lanes.put_cell((0, ido - 1), &tail_first);
    }
    if ido <= 2 {
        return Ok(());
    }
    let weight = lanes.twiddle(1)?;
    let value = lanes.pair(1);
    let rotated = mulpm(lanes.stage, &weight, &value);
    let base = lanes.pair(0);
    let (low_real, high_real) = plus_minus(lanes.stage, &base.0, &rotated.0);
    let (low_imag, high_imag) = plus_minus(lanes.stage, &rotated.1, &base.1);
    lanes.put_pair(0, &low_real, (false, false));
    lanes.put_pair(1, &high_real, (true, false));
    lanes.put_pair(0, &low_imag, (false, true));
    lanes.put_pair(1, &high_imag, (true, true));
    Ok(())
}

fn radf3(lanes: &mut Lanes<'_, '_, '_>) -> Result<(), LowerError> {
    let ido = lanes.shape.ido;
    let (taur, taui) = root(lanes.stage.node, 1, 3)?;
    let (taur, taui) = (lanes.stage.scalar(taur), lanes.stage.scalar(taui));
    let (zero, one, two) = (lanes.head(0), lanes.head(1), lanes.head(2));
    let cr2 = lanes.stage.add(&one, &two);
    let spread = lanes.stage.sub(&two, &one);
    let leading = lanes.stage.mul(&taur, &cr2);
    let centre = lanes.stage.add(&zero, &cr2);
    let side = lanes.stage.mul(&taui, &spread);
    let lower = lanes.stage.add(&zero, &leading);
    lanes.put_cell((0, 0), &centre);
    lanes.put_cell((2, 0), &side);
    lanes.put_cell((1, ido - 1), &lower);
    if ido == 1 {
        return Ok(());
    }
    radf3_pairs(lanes, (&taur, &taui))
}

fn radf3_pairs(
    lanes: &mut Lanes<'_, '_, '_>,
    (taur, taui): (&Operand, &Operand),
) -> Result<(), LowerError> {
    let legs = rotated(lanes)?;
    let (low, high) = rearrange(lanes.stage, &legs[0], &legs[1]);
    let base = lanes.pair(0);
    let first = (
        lanes.stage.add(&base.0, &low.0),
        lanes.stage.add(&base.1, &low.1),
    );
    let weighted = (lanes.stage.mul(taur, &low.0), lanes.stage.mul(taur, &low.1));
    let (tr2, ti2) = (
        lanes.stage.add(&base.0, &weighted.0),
        lanes.stage.add(&base.1, &weighted.1),
    );
    let (tr3, ti3) = (
        lanes.stage.mul(taui, &high.0),
        lanes.stage.mul(taui, &high.1),
    );
    let (upper_real, lower_real) = plus_minus(lanes.stage, &tr2, &tr3);
    let (upper_imag, lower_imag) = plus_minus(lanes.stage, &ti3, &ti2);
    lanes.put_pair(0, &first.0, (false, false));
    lanes.put_pair(0, &first.1, (false, true));
    lanes.put_pair(2, &upper_real, (false, false));
    lanes.put_pair(1, &lower_real, (true, false));
    lanes.put_pair(2, &upper_imag, (false, true));
    lanes.put_pair(1, &lower_imag, (true, true));
    Ok(())
}

fn radf4(lanes: &mut Lanes<'_, '_, '_>) -> Result<(), LowerError> {
    let ido = lanes.shape.ido;
    let heads = [lanes.head(0), lanes.head(1), lanes.head(2), lanes.head(3)];
    let (tr1, spread) = plus_minus(lanes.stage, &heads[3], &heads[1]);
    let (tr2, lower) = plus_minus(lanes.stage, &heads[0], &heads[2]);
    let (centre, top) = plus_minus(lanes.stage, &tr2, &tr1);
    lanes.put_cell((2, 0), &spread);
    lanes.put_cell((1, ido - 1), &lower);
    lanes.put_cell((0, 0), &centre);
    lanes.put_cell((3, ido - 1), &top);
    if ido.is_multiple_of(2) {
        radf4_tail(lanes)?;
    }
    if ido <= 2 {
        return Ok(());
    }
    radf4_pairs(lanes)
}

/// The `ido` even block of `radf4`: `ti1 = -hsqt2*(c1 + c3)`, `tr1 = hsqt2*(c1 - c3)`.
fn radf4_tail(lanes: &mut Lanes<'_, '_, '_>) -> Result<(), LowerError> {
    let ido = lanes.shape.ido;
    let (hsqt2, _) = root(lanes.stage.node, 1, 8)?;
    let (plus, minus) = (lanes.stage.scalar(hsqt2), lanes.stage.scalar(-hsqt2));
    let tails = [lanes.tail(0), lanes.tail(1), lanes.tail(2), lanes.tail(3)];
    let sum = lanes.stage.add(&tails[1], &tails[3]);
    let diff = lanes.stage.sub(&tails[1], &tails[3]);
    let ti1 = lanes.stage.mul(&minus, &sum);
    let tr1 = lanes.stage.mul(&plus, &diff);
    let (outer, inner) = plus_minus(lanes.stage, &tails[0], &tr1);
    let (upper, lower) = plus_minus(lanes.stage, &ti1, &tails[2]);
    lanes.put_cell((0, ido - 1), &outer);
    lanes.put_cell((2, ido - 1), &inner);
    lanes.put_cell((3, 0), &upper);
    lanes.put_cell((1, 0), &lower);
    Ok(())
}

fn radf4_pairs(lanes: &mut Lanes<'_, '_, '_>) -> Result<(), LowerError> {
    let legs = rotated(lanes)?;
    let ((cr2, ci2), (cr3, ci3), (cr4, ci4)) = (&legs[0], &legs[1], &legs[2]);
    let (tr1, tr4) = plus_minus(lanes.stage, cr4, cr2);
    let (ti1, ti4) = plus_minus(lanes.stage, ci2, ci4);
    let base = lanes.pair(0);
    let (tr2, tr3) = plus_minus(lanes.stage, &base.0, cr3);
    let (ti2, ti3) = plus_minus(lanes.stage, &base.1, ci3);
    let (zero_real, three_real) = plus_minus(lanes.stage, &tr2, &tr1);
    let (zero_imag, three_imag) = plus_minus(lanes.stage, &ti1, &ti2);
    let (two_real, one_real) = plus_minus(lanes.stage, &tr3, &ti4);
    let (two_imag, one_imag) = plus_minus(lanes.stage, &tr4, &ti3);
    let placed = [
        (0, &zero_real, (false, false)),
        (3, &three_real, (true, false)),
        (0, &zero_imag, (false, true)),
        (3, &three_imag, (true, true)),
        (2, &two_real, (false, false)),
        (1, &one_real, (true, false)),
        (2, &two_imag, (false, true)),
        (1, &one_imag, (true, true)),
    ];
    for (leg, lane, flags) in placed {
        lanes.put_pair(leg, lane, flags);
    }
    Ok(())
}

/// `base + a*x + b*y` left to right.
fn chain3(
    stage: &mut Stage<'_, '_>,
    base: &Operand,
    first: (&Operand, &Operand),
    second: (&Operand, &Operand),
) -> Operand {
    let leading = stage.mul(first.0, first.1);
    let partial = stage.add(base, &leading);
    let trailing = stage.mul(second.0, second.1);
    stage.add(&partial, &trailing)
}

struct Weights {
    tr11: Operand,
    ti11: Operand,
    tr12: Operand,
    ti12: Operand,
}

fn weights(stage: &mut Stage<'_, '_>) -> Result<Weights, LowerError> {
    let (tr11, ti11) = root(stage.node, 1, 5)?;
    let (tr12, ti12) = root(stage.node, 2, 5)?;
    Ok(Weights {
        tr11: stage.scalar(tr11),
        ti11: stage.scalar(ti11),
        tr12: stage.scalar(tr12),
        ti12: stage.scalar(ti12),
    })
}

/// `a*x + b*y` or `a*x - b*y`.
fn combine(
    stage: &mut Stage<'_, '_>,
    first: (&Operand, &Operand),
    second: (&Operand, &Operand),
    subtract: bool,
) -> Operand {
    let (lead, trail) = (stage.mul(first.0, first.1), stage.mul(second.0, second.1));
    match subtract {
        true => stage.sub(&lead, &trail),
        false => stage.add(&lead, &trail),
    }
}

fn radf5(lanes: &mut Lanes<'_, '_, '_>) -> Result<(), LowerError> {
    let ido = lanes.shape.ido;
    let weight = weights(lanes.stage)?;
    let heads = [
        lanes.head(0),
        lanes.head(1),
        lanes.head(2),
        lanes.head(3),
        lanes.head(4),
    ];
    let (cr2, ci5) = plus_minus(lanes.stage, &heads[4], &heads[1]);
    let (cr3, ci4) = plus_minus(lanes.stage, &heads[3], &heads[2]);
    let partial = lanes.stage.add(&heads[0], &cr2);
    let zero = lanes.stage.add(&partial, &cr3);
    let stage = &mut *lanes.stage;
    let one = chain3(stage, &heads[0], (&weight.tr11, &cr2), (&weight.tr12, &cr3));
    let two = combine(stage, (&weight.ti11, &ci5), (&weight.ti12, &ci4), false);
    let three = chain3(stage, &heads[0], (&weight.tr12, &cr2), (&weight.tr11, &cr3));
    let four = combine(stage, (&weight.ti12, &ci5), (&weight.ti11, &ci4), true);
    lanes.put_cell((0, 0), &zero);
    lanes.put_cell((1, ido - 1), &one);
    lanes.put_cell((2, 0), &two);
    lanes.put_cell((3, ido - 1), &three);
    lanes.put_cell((4, 0), &four);
    if ido == 1 {
        return Ok(());
    }
    radf5_pairs(lanes, &weight)
}

fn radf5_pairs(lanes: &mut Lanes<'_, '_, '_>, weight: &Weights) -> Result<(), LowerError> {
    let legs = rotated(lanes)?;
    let (low_a, high_a) = rearrange(lanes.stage, &legs[0], &legs[3]);
    let (low_b, high_b) = rearrange(lanes.stage, &legs[1], &legs[2]);
    let base = lanes.pair(0);
    let stage = &mut *lanes.stage;
    let (dr2, di2, dr3, di3) = (&low_a.0, &low_a.1, &low_b.0, &low_b.1);
    let partial_real = stage.add(&base.0, dr2);
    let zero_real = stage.add(&partial_real, dr3);
    let partial_imag = stage.add(&base.1, di2);
    let zero_imag = stage.add(&partial_imag, di3);
    let tr2 = chain3(stage, &base.0, (&weight.tr11, dr2), (&weight.tr12, dr3));
    let ti2 = chain3(stage, &base.1, (&weight.tr11, di2), (&weight.tr12, di3));
    let tr3 = chain3(stage, &base.0, (&weight.tr12, dr2), (&weight.tr11, dr3));
    let ti3 = chain3(stage, &base.1, (&weight.tr12, di2), (&weight.tr11, di3));
    let (dr5, di5, dr4, di4) = (&high_a.0, &high_a.1, &high_b.0, &high_b.1);
    let tr5 = combine(stage, (&weight.ti11, dr5), (&weight.ti12, dr4), false);
    let ti5 = combine(stage, (&weight.ti11, di5), (&weight.ti12, di4), false);
    let tr4 = combine(stage, (&weight.ti12, dr5), (&weight.ti11, dr4), true);
    let ti4 = combine(stage, (&weight.ti12, di5), (&weight.ti11, di4), true);
    let (two_real, one_real) = plus_minus(stage, &tr2, &tr5);
    let (two_imag, one_imag) = plus_minus(stage, &ti5, &ti2);
    let (four_real, three_real) = plus_minus(stage, &tr3, &tr4);
    let (four_imag, three_imag) = plus_minus(stage, &ti4, &ti3);
    let placed = [
        (0, &zero_real, (false, false)),
        (0, &zero_imag, (false, true)),
        (2, &two_real, (false, false)),
        (1, &one_real, (true, false)),
        (2, &two_imag, (false, true)),
        (1, &one_imag, (true, true)),
        (4, &four_real, (false, false)),
        (3, &three_real, (true, false)),
        (4, &four_imag, (false, true)),
        (3, &three_imag, (true, true)),
    ];
    for (leg, lane, flags) in placed {
        lanes.put_pair(leg, lane, flags);
    }
    Ok(())
}
