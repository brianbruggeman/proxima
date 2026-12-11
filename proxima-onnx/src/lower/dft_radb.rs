//! pocketfft's `radb2`, `radb3`, `radb4` and `radb5` (pocketfft_hdronly.h:1946-2125). Each takes
//! the head and tail cells (`CC(0, leg, k)` and `CC(ido - 1, leg, k)`), then the `(i - 1, i)` cell
//! pairs with their mirrored `(ic - 1, ic)` partners, every expression in the header's order.
//! `MULPM(a, b, c, d, e, f)` is `a = c*e + d*f`, `b = c*f - d*e`, so a twiddled output pair is the
//! `mulpm` of the weight with `(imag, real)` read back as `(CH(i), CH(i - 1))`.

use proxima_tensor::op::ConstantLiteral;

use super::LowerError;
use super::dft_pass::{Complex, Operand, Stage};
use super::dft_radbg::radbg;
use super::dft_radf::{Weights, chain3, combine, mulpm, plus_minus, weights};
use super::dft_real::Lanes;
use super::dft_twiddle::root;

pub(super) fn radb(lanes: &mut Lanes<'_, '_, '_>) -> Result<(), LowerError> {
    match lanes.shape.radix {
        2 => radb2(lanes),
        3 => radb3(lanes),
        4 => radb4(lanes),
        5 => radb5(lanes),
        _ => radbg(lanes),
    }
}

/// `factor * lane` for a small whole factor.
fn scaled(stage: &mut Stage<'_, '_>, factor: i8, lane: &Operand) -> Operand {
    let weight = stage.scalar(ConstantLiteral::from(factor));
    stage.mul(&weight, lane)
}

/// `MULPM(CH(i, k, leg), CH(i - 1, k, leg), WA(leg - 1, i - 2), WA(leg - 1, i - 1), imag, real)`.
fn emit(
    lanes: &mut Lanes<'_, '_, '_>,
    leg: usize,
    (imag, real): (Operand, Operand),
) -> Result<(), LowerError> {
    let weight = lanes.twiddle(leg)?;
    let (rotated_imag, rotated_real) = mulpm(lanes.stage, &weight, &(imag, real));
    lanes.put_pair(leg, &rotated_real, (false, false));
    lanes.put_pair(leg, &rotated_imag, (false, true));
    Ok(())
}

fn radb2(lanes: &mut Lanes<'_, '_, '_>) -> Result<(), LowerError> {
    let ido = lanes.shape.ido;
    let (first, second) = (lanes.head(0), lanes.tail(1));
    let (sum, diff) = plus_minus(lanes.stage, &first, &second);
    lanes.put_cell((0, 0), &sum);
    lanes.put_cell((1, 0), &diff);
    if ido.is_multiple_of(2) {
        let (outer, inner) = (lanes.tail(0), lanes.head(1));
        let (low, high) = (
            scaled(lanes.stage, 2, &outer),
            scaled(lanes.stage, -2, &inner),
        );
        lanes.put_cell((0, ido - 1), &low);
        lanes.put_cell((1, ido - 1), &high);
    }
    if ido <= 2 {
        return Ok(());
    }
    let weight = lanes.twiddle(1)?;
    let (base, mirror) = (lanes.pair(0), lanes.mirrored_pair(1));
    let (low_real, tr2) = plus_minus(lanes.stage, &base.0, &mirror.0);
    let (ti2, low_imag) = plus_minus(lanes.stage, &base.1, &mirror.1);
    let (high_imag, high_real) = mulpm(lanes.stage, &weight, &(ti2, tr2));
    lanes.put_pair(0, &low_real, (false, false));
    lanes.put_pair(0, &low_imag, (false, true));
    lanes.put_pair(1, &high_real, (false, false));
    lanes.put_pair(1, &high_imag, (false, true));
    Ok(())
}

fn radb3(lanes: &mut Lanes<'_, '_, '_>) -> Result<(), LowerError> {
    let ido = lanes.shape.ido;
    let (taur, taui) = root(lanes.stage.node, 1, 3)?;
    let (zero, side, tail) = (lanes.head(0), lanes.head(2), lanes.tail(1));
    let stage = &mut *lanes.stage;
    let (taur, double_taui) = (stage.scalar(taur), stage.scalar(taui + taui));
    let tr2 = scaled(stage, 2, &tail);
    let weighted = stage.mul(&taur, &tr2);
    let cr2 = stage.add(&zero, &weighted);
    let centre = stage.add(&zero, &tr2);
    let ci3 = stage.mul(&double_taui, &side);
    let (upper, lower) = plus_minus(stage, &cr2, &ci3);
    lanes.put_cell((0, 0), &centre);
    lanes.put_cell((2, 0), &upper);
    lanes.put_cell((1, 0), &lower);
    if ido == 1 {
        return Ok(());
    }
    let taui = lanes.stage.scalar(taui);
    radb3_pairs(lanes, (&taur, &taui))
}

fn radb3_pairs(
    lanes: &mut Lanes<'_, '_, '_>,
    (taur, taui): (&Operand, &Operand),
) -> Result<(), LowerError> {
    let (base, side, mirror) = (lanes.pair(0), lanes.pair(2), lanes.mirrored_pair(1));
    let stage = &mut *lanes.stage;
    let tr2 = stage.add(&side.0, &mirror.0);
    let ti2 = stage.sub(&side.1, &mirror.1);
    let (weighted_real, weighted_imag) = (stage.mul(taur, &tr2), stage.mul(taur, &ti2));
    let cr2 = stage.add(&base.0, &weighted_real);
    let ci2 = stage.add(&base.1, &weighted_imag);
    let centre_real = stage.add(&base.0, &tr2);
    let centre_imag = stage.add(&base.1, &ti2);
    let (cross_real, cross_imag) = (stage.sub(&side.0, &mirror.0), stage.add(&side.1, &mirror.1));
    let (cr3, ci3) = (stage.mul(taui, &cross_real), stage.mul(taui, &cross_imag));
    let (dr3, dr2) = plus_minus(stage, &cr2, &ci3);
    let (di2, di3) = plus_minus(stage, &ci2, &cr3);
    lanes.put_pair(0, &centre_real, (false, false));
    lanes.put_pair(0, &centre_imag, (false, true));
    emit(lanes, 1, (di2, dr2))?;
    emit(lanes, 2, (di3, dr3))
}

fn radb4(lanes: &mut Lanes<'_, '_, '_>) -> Result<(), LowerError> {
    let ido = lanes.shape.ido;
    let (head_zero, head_two) = (lanes.head(0), lanes.head(2));
    let (tail_one, tail_three) = (lanes.tail(1), lanes.tail(3));
    let stage = &mut *lanes.stage;
    let (tr2, tr1) = plus_minus(stage, &head_zero, &tail_three);
    let (tr3, tr4) = (scaled(stage, 2, &tail_one), scaled(stage, 2, &head_two));
    let (zero, two) = plus_minus(stage, &tr2, &tr3);
    let (three, one) = plus_minus(stage, &tr1, &tr4);
    lanes.put_cell((0, 0), &zero);
    lanes.put_cell((2, 0), &two);
    lanes.put_cell((3, 0), &three);
    lanes.put_cell((1, 0), &one);
    if ido.is_multiple_of(2) {
        radb4_tail(lanes)?;
    }
    if ido <= 2 {
        return Ok(());
    }
    radb4_pairs(lanes)
}

/// The `ido` even block of `radb4`, `sqrt2 = 2 * hsqt2`.
fn radb4_tail(lanes: &mut Lanes<'_, '_, '_>) -> Result<(), LowerError> {
    let ido = lanes.shape.ido;
    let (hsqt2, _) = root(lanes.stage.node, 1, 8)?;
    let sqrt2 = hsqt2 + hsqt2;
    let (plus, minus) = (lanes.stage.scalar(sqrt2), lanes.stage.scalar(-sqrt2));
    let (head_one, head_three) = (lanes.head(1), lanes.head(3));
    let (tail_zero, tail_two) = (lanes.tail(0), lanes.tail(2));
    let stage = &mut *lanes.stage;
    let (ti1, ti2) = plus_minus(stage, &head_three, &head_one);
    let (tr2, tr1) = plus_minus(stage, &tail_zero, &tail_two);
    let zero = stage.add(&tr2, &tr2);
    let (spread, total) = (stage.sub(&tr1, &ti1), stage.add(&tr1, &ti1));
    let one = stage.mul(&plus, &spread);
    let two = stage.add(&ti2, &ti2);
    let three = stage.mul(&minus, &total);
    lanes.put_cell((0, ido - 1), &zero);
    lanes.put_cell((1, ido - 1), &one);
    lanes.put_cell((2, ido - 1), &two);
    lanes.put_cell((3, ido - 1), &three);
    Ok(())
}

fn radb4_pairs(lanes: &mut Lanes<'_, '_, '_>) -> Result<(), LowerError> {
    let (base, side) = (lanes.pair(0), lanes.pair(2));
    let (mirror_three, mirror_one) = (lanes.mirrored_pair(3), lanes.mirrored_pair(1));
    let stage = &mut *lanes.stage;
    let (tr2, tr1) = plus_minus(stage, &base.0, &mirror_three.0);
    let (ti1, ti2) = plus_minus(stage, &base.1, &mirror_three.1);
    let (tr4, ti3) = plus_minus(stage, &side.1, &mirror_one.1);
    let (tr3, ti4) = plus_minus(stage, &side.0, &mirror_one.0);
    let (zero_real, cr3) = plus_minus(stage, &tr2, &tr3);
    let (zero_imag, ci3) = plus_minus(stage, &ti2, &ti3);
    let (cr4, cr2) = plus_minus(stage, &tr1, &tr4);
    let (ci2, ci4) = plus_minus(stage, &ti1, &ti4);
    lanes.put_pair(0, &zero_real, (false, false));
    lanes.put_pair(0, &zero_imag, (false, true));
    emit(lanes, 1, (ci2, cr2))?;
    emit(lanes, 2, (ci3, cr3))?;
    emit(lanes, 3, (ci4, cr4))
}

fn radb5(lanes: &mut Lanes<'_, '_, '_>) -> Result<(), LowerError> {
    let ido = lanes.shape.ido;
    let weight = weights(lanes.stage)?;
    let heads = [lanes.head(0), lanes.head(2), lanes.head(4)];
    let tails = [lanes.tail(1), lanes.tail(3)];
    let stage = &mut *lanes.stage;
    let (ti5, ti4) = (
        stage.add(&heads[1], &heads[1]),
        stage.add(&heads[2], &heads[2]),
    );
    let (tr2, tr3) = (
        stage.add(&tails[0], &tails[0]),
        stage.add(&tails[1], &tails[1]),
    );
    let partial = stage.add(&heads[0], &tr2);
    let zero = stage.add(&partial, &tr3);
    let cr2 = chain3(stage, &heads[0], (&weight.tr11, &tr2), (&weight.tr12, &tr3));
    let cr3 = chain3(stage, &heads[0], (&weight.tr12, &tr2), (&weight.tr11, &tr3));
    let ci5 = combine(stage, (&weight.ti11, &ti5), (&weight.ti12, &ti4), false);
    let ci4 = combine(stage, (&weight.ti12, &ti5), (&weight.ti11, &ti4), true);
    let (four, one) = plus_minus(stage, &cr2, &ci5);
    let (three, two) = plus_minus(stage, &cr3, &ci4);
    lanes.put_cell((0, 0), &zero);
    lanes.put_cell((4, 0), &four);
    lanes.put_cell((1, 0), &one);
    lanes.put_cell((3, 0), &three);
    lanes.put_cell((2, 0), &two);
    if ido == 1 {
        return Ok(());
    }
    radb5_pairs(lanes, &weight)
}

/// `(tr, ti)` of `PM` over a leg and its mirrored partner leg.
fn split(stage: &mut Stage<'_, '_>, (leg, partner): (&Complex, &Complex)) -> (Complex, Complex) {
    let (real_sum, real_diff) = plus_minus(stage, &leg.0, &partner.0);
    let (imag_sum, imag_diff) = plus_minus(stage, &leg.1, &partner.1);
    ((real_sum, real_diff), (imag_sum, imag_diff))
}

fn radb5_pairs(lanes: &mut Lanes<'_, '_, '_>, weight: &Weights) -> Result<(), LowerError> {
    let (base, two, four) = (lanes.pair(0), lanes.pair(2), lanes.pair(4));
    let (mirror_one, mirror_three) = (lanes.mirrored_pair(1), lanes.mirrored_pair(3));
    let stage = &mut *lanes.stage;
    let ((tr2, tr5), (ti5, ti2)) = split(stage, (&two, &mirror_one));
    let ((tr3, tr4), (ti4, ti3)) = split(stage, (&four, &mirror_three));
    let partial_real = stage.add(&base.0, &tr2);
    let zero_real = stage.add(&partial_real, &tr3);
    let partial_imag = stage.add(&base.1, &ti2);
    let zero_imag = stage.add(&partial_imag, &ti3);
    let cr2 = chain3(stage, &base.0, (&weight.tr11, &tr2), (&weight.tr12, &tr3));
    let ci2 = chain3(stage, &base.1, (&weight.tr11, &ti2), (&weight.tr12, &ti3));
    let cr3 = chain3(stage, &base.0, (&weight.tr12, &tr2), (&weight.tr11, &tr3));
    let ci3 = chain3(stage, &base.1, (&weight.tr12, &ti2), (&weight.tr11, &ti3));
    let cr5 = combine(stage, (&weight.ti11, &tr5), (&weight.ti12, &tr4), false);
    let cr4 = combine(stage, (&weight.ti12, &tr5), (&weight.ti11, &tr4), true);
    let ci5 = combine(stage, (&weight.ti11, &ti5), (&weight.ti12, &ti4), false);
    let ci4 = combine(stage, (&weight.ti12, &ti5), (&weight.ti11, &ti4), true);
    let (dr4, dr3) = plus_minus(stage, &cr3, &ci4);
    let (di3, di4) = plus_minus(stage, &ci3, &cr4);
    let (dr5, dr2) = plus_minus(stage, &cr2, &ci5);
    let (di2, di5) = plus_minus(stage, &ci2, &cr5);
    lanes.put_pair(0, &zero_real, (false, false));
    lanes.put_pair(0, &zero_imag, (false, true));
    emit(lanes, 1, (di2, dr2))?;
    emit(lanes, 2, (di3, dr3))?;
    emit(lanes, 3, (di4, dr4))?;
    emit(lanes, 4, (di5, dr5))
}
