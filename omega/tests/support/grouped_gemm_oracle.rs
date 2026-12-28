//! The CPU side of the expert-grouped GEMM parity tests: the same stage formats as the kernel
//! ([`omega::msl::GroupedGemmFormats`]), applied through `proxima_numeric`'s float codec.
//!
//! The kernel rounds the weight to `weight_tile` after decode and the activation to
//! `activation_tile` on staging (round to nearest even, no scale), multiplies the two exactly
//! (a product of two 11-bit significands fits binary32), and accumulates in `accumulator`. So the
//! oracle rounds both operands through their layouts and lets the f32 evaluator multiply and
//! accumulate.

#![allow(dead_code)]

use omega::msl::GroupedGemmFormats;
use proxima_numeric::decode::HostElement;
use proxima_numeric::float_layout::FloatLayout;
use proxima_numeric::float_layout_codec::{decode, encode};
use proxima_numeric::{NumericFormat, NumericPolicy, NumericRewrite, admit};

/// The formats a weight stages at under the Metal device's granted input rounding: every weight
/// stage at the device's MMA operand, which is what `lower` writes for the weights it narrows.
pub fn production_formats() -> GroupedGemmFormats {
    GroupedGemmFormats::granted_by(&omega::msl::executes())
        .expect("the metal executes name a scalar mma operand")
}

/// The layout a weight in `format` stages at under `policy` on the Metal device: what `lower`
/// writes to `BoundOp::contraction_weight_stage`, so an oracle models the kernel under test and not
/// the production stage. The decoded element, or the device's MMA operand when the policy grants
/// input rounding and the operand narrows it.
pub fn kernel_weight_stage(policy: NumericPolicy, format: Option<NumericFormat>) -> FloatLayout {
    let operand = NumericFormat::Scalar(production_formats().weight_tile);
    let decoded = format
        .unwrap_or_else(NumericFormat::host_element)
        .decoded_element();
    let rounds =
        admit(policy, NumericRewrite::InputRounding).is_ok() && decoded.narrows_to(&operand);
    match if rounds { operand } else { decoded } {
        NumericFormat::Scalar(layout) => layout,
        _ => unreachable!("a decoded element is a scalar"),
    }
}

/// `values` rounded to `layout` (nearest, ties to even; overflow per the layout's specials) and
/// widened back to `f32`.
pub fn rounded_through(values: &[f32], layout: FloatLayout) -> Vec<f32> {
    values
        .iter()
        .map(|value| decode(encode(*value, layout), layout))
        .collect()
}

/// The weight and activation an f32 evaluator must see to match a kernel staged in `formats`.
pub fn staged_operands(
    formats: &GroupedGemmFormats,
    weight: &[f32],
    activation: &[f32],
) -> (Vec<f32>, Vec<f32>) {
    (
        rounded_through(weight, formats.weight_tile),
        rounded_through(activation, formats.activation_tile),
    )
}

/// Worst relative difference over a row, treating a non-finite element as equal only when the
/// other side is the same kind of non-finite (same-signed infinity, or NaN); a mismatch is
/// `f32::INFINITY`.
pub fn worst_relative_row_error_with_specials(
    oracle: &[f32],
    metal: &[f32],
    row_width: usize,
) -> f32 {
    assert_eq!(oracle.len(), metal.len());
    assert!(!oracle.is_empty() && oracle.len().is_multiple_of(row_width));
    oracle
        .chunks_exact(row_width)
        .zip(metal.chunks_exact(row_width))
        .map(|(want_row, got_row)| {
            let norm = want_row
                .iter()
                .filter(|value| value.is_finite())
                .map(|value| value * value)
                .sum::<f32>()
                .sqrt();
            let worst = want_row
                .iter()
                .zip(got_row)
                .map(|(want, got)| element_difference(*want, *got))
                .fold(0.0f32, f32::max);
            worst / norm.max(1.0e-6)
        })
        .fold(0.0f32, f32::max)
}

fn element_difference(want: f32, got: f32) -> f32 {
    if want.is_finite() && got.is_finite() {
        (want - got).abs()
    } else if (want.is_nan() && got.is_nan()) || want == got {
        0.0
    } else {
        f32::INFINITY
    }
}

/// Ordinary fixtures require finite results. A maximum reduction alone discards NaNs.
pub fn worst_relative_row_error(
    oracle: &[HostElement],
    metal: &[HostElement],
    row_width: usize,
) -> HostElement {
    if oracle.iter().chain(metal).any(|x| !x.is_finite()) {
        return HostElement::INFINITY;
    }
    worst_relative_row_error_with_specials(oracle, metal, row_width)
}

#[test]
fn a_single_nan_cannot_hide_in_a_passing_row() {
    let expected = [1.0, 2.0];
    let actual = [1.0, HostElement::NAN];
    assert_eq!(
        worst_relative_row_error(&expected, &actual, expected.len()),
        HostElement::INFINITY
    );
    assert_eq!(
        worst_relative_row_error(&actual, &actual, actual.len()),
        HostElement::INFINITY
    );
}
