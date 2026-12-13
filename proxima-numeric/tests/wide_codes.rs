#![allow(clippy::expect_used)]

//! A wide code narrows into any layout with one rounding. Every layout is read from
//! `fixtures/wide_layouts.json` as data, the way a bound tensor would hand it over; the codes are
//! the correctly rounded IEEE values of well-known constants (1/3 is 0x3FD5555555555555 and 0.1 is
//! 0x3FB999999999999A in the 64-bit layout, 0x3EAAAAAB and 0x3DCCCCCD in the 32-bit one).

use std::collections::BTreeMap;

use proxima_numeric::convert::{Overflow, Rounding};
use proxima_numeric::error::NumericError;
use proxima_numeric::float_layout::FloatLayout;
use proxima_numeric::float_layout_codec::{narrow_code, narrow_supported};
use proxima_numeric::format::NumericFormat;
use proxima_numeric::format_codec::FormatCodec;

fn layout(name: &str) -> FloatLayout {
    let table: BTreeMap<String, FloatLayout> =
        serde_json::from_str(include_str!("fixtures/wide_layouts.json"))
            .expect("the fixture is valid json");
    *table.get(name).expect("the fixture names this layout")
}

fn narrowed_with(code: u64, target: &str, rounding: Rounding, overflow: Overflow) -> u64 {
    narrow_code(code, &layout("wide"), layout(target), rounding, overflow)
}

fn narrowed(code: u64, target: &str) -> u64 {
    narrowed_with(code, target, Rounding::NearestTiesEven, Overflow::Format)
}

fn expect_word(actual: u64, expected: u64) {
    assert_eq!(actual, expected, "got {actual:#x}, expected {expected:#x}");
    assert_ne!(
        actual,
        expected ^ 1,
        "an altered expected word must not match"
    );
}

#[test]
fn one_third_narrows_to_its_correctly_rounded_32_bit_word() {
    expect_word(narrowed(0x3FD5_5555_5555_5555, "narrow"), 0x3EAA_AAAB);
}

#[test]
fn one_tenth_narrows_to_its_correctly_rounded_32_bit_word() {
    expect_word(narrowed(0x3FB9_9999_9999_999A, "narrow"), 0x3DCC_CCCD);
}

#[test]
fn one_tenth_narrows_into_a_16_bit_layout() {
    expect_word(narrowed(0x3FB9_9999_9999_999A, "short"), 0x2E66);
}

#[test]
fn negative_one_third_keeps_its_sign() {
    expect_word(narrowed(0xBFD5_5555_5555_5555, "narrow"), 0xBEAA_AAAB);
}

#[test]
fn a_tie_below_an_even_code_rounds_down() {
    expect_word(narrowed(0x3FF0_0000_1000_0000, "narrow"), 0x3F80_0000);
}

#[test]
fn a_tie_below_an_odd_code_rounds_up_to_even() {
    expect_word(narrowed(0x3FF0_0000_3000_0000, "narrow"), 0x3F80_0002);
}

#[test]
fn one_bit_past_a_tie_rounds_up() {
    expect_word(narrowed(0x3FF0_0000_1000_0001, "narrow"), 0x3F80_0001);
}

#[test]
fn a_value_in_the_subnormal_range_lands_on_its_step() {
    expect_word(narrowed(0x3730_0000_0000_0000, "narrow"), 0x0000_0200);
}

#[test]
fn a_subnormal_tie_rounds_to_the_even_step() {
    expect_word(narrowed(0x36A8_0000_0000_0000, "narrow"), 0x0000_0002);
}

#[test]
fn a_value_below_half_the_smallest_step_flushes_to_zero() {
    expect_word(narrowed(0x3680_0000_0000_0000, "narrow"), 0);
}

#[test]
fn a_value_past_the_range_becomes_infinity() {
    expect_word(narrowed(0x47F0_0000_0000_0000, "narrow"), 0x7F80_0000);
}

#[test]
fn the_largest_finite_word_of_the_target_is_exact() {
    expect_word(narrowed(0x47EF_FFFF_E000_0000, "narrow"), 0x7F7F_FFFF);
}

#[test]
fn saturate_clamps_overflow_to_the_largest_finite_word() {
    let saturated = narrowed_with(
        0x47F0_0000_0000_0000,
        "narrow",
        Rounding::NearestTiesEven,
        Overflow::Saturate,
    );
    expect_word(saturated, 0x7F7F_FFFF);
}

#[test]
fn toward_zero_drops_the_discarded_bits() {
    let truncated = narrowed_with(
        0x3FD5_5555_5555_5555,
        "narrow",
        Rounding::TowardZero,
        Overflow::Format,
    );
    expect_word(truncated, 0x3EAA_AAAA);
}

#[test]
fn away_from_zero_rounds_up_any_discarded_bit() {
    let away = narrowed_with(
        0x3FF0_0000_0000_0001,
        "narrow",
        Rounding::AwayFromZero,
        Overflow::Format,
    );
    expect_word(away, 0x3F80_0001);
}

#[test]
fn nan_keeps_its_sign_and_top_payload_with_the_quiet_bit() {
    expect_word(narrowed(0x7FF8_0000_2000_0000, "narrow"), 0x7FC0_0001);
    expect_word(narrowed(0xFFF8_0000_0000_0000, "narrow"), 0xFFC0_0000);
}

#[test]
fn infinity_input_becomes_infinity() {
    expect_word(narrowed(0x7FF0_0000_0000_0000, "narrow"), 0x7F80_0000);
    expect_word(narrowed(0xFFF0_0000_0000_0000, "narrow"), 0xFF80_0000);
}

#[test]
fn signed_zero_keeps_its_sign() {
    expect_word(narrowed(0x8000_0000_0000_0000, "narrow"), 0x8000_0000);
    expect_word(narrowed(0, "narrow"), 0);
}

#[test]
fn the_same_layout_is_an_identity_copy() {
    expect_word(
        narrowed(0x3FD5_5555_5555_5555, "wide"),
        0x3FD5_5555_5555_5555,
    );
}

#[test]
fn a_narrow_code_widens_exactly_into_the_wide_layout() {
    let widened = narrow_code(
        0x3EAA_AAAB,
        &layout("narrow"),
        layout("wide"),
        Rounding::NearestTiesEven,
        Overflow::Format,
    );
    expect_word(widened, 0x3FD5_5555_6000_0000);
}

#[test]
fn a_layout_with_one_nan_code_takes_the_format_policy() {
    expect_word(narrowed(0x3FF0_0000_0000_0000, "nan_only"), 0x38);
    expect_word(narrowed(0x7FF8_0000_0000_0000, "nan_only"), 0x7F);
}

fn codec_for(target: &str) -> FormatCodec {
    FormatCodec::for_format(&NumericFormat::Scalar(layout(target))).expect("the layout resolves")
}

#[test]
fn encode_wide_writes_little_endian_codes_of_the_target_layout() {
    let codes = [0x3FD5_5555_5555_5555, 0x3FB9_9999_9999_999A];
    let mut out = [0u8; 8];
    let written = codec_for("narrow")
        .encode_wide(&codes, &layout("wide"), &mut out)
        .expect("the window holds both codes");
    assert_eq!(written, 8);
    assert_eq!(out, [0xAB, 0xAA, 0xAA, 0x3E, 0xCD, 0xCC, 0xCC, 0x3D]);
    assert_ne!(
        out,
        [0xAB, 0xAA, 0xAA, 0x3E, 0xCD, 0xCC, 0xCC, 0x3C],
        "an altered word must not match"
    );
}

#[test]
fn encode_wide_into_the_wide_layout_writes_eight_bytes_each() {
    let mut out = [0u8; 8];
    let written = codec_for("wide")
        .encode_wide(&[0x3EAA_AAAB], &layout("narrow"), &mut out)
        .expect("a wide target resolves");
    assert_eq!(written, 8);
    assert_eq!(u64::from_le_bytes(out), 0x3FD5_5555_6000_0000);
}

#[test]
fn encode_wide_into_a_one_byte_layout() {
    let mut out = [0u8; 1];
    codec_for("nan_only")
        .encode_wide(&[0x3FF0_0000_0000_0000], &layout("wide"), &mut out)
        .expect("one byte fits");
    assert_eq!(out, [0x38]);
}

#[test]
fn the_wide_layout_has_no_value_route() {
    let codec = codec_for("wide");
    assert!(
        !codec.can_encode(),
        "can_encode stays the truth of the value route"
    );
    let refusal = codec
        .encode(&[1.0], &mut [0u8; 8])
        .expect_err("the value route is refused");
    assert!(
        matches!(refusal, NumericError::UnsupportedEncode { .. }),
        "got {refusal:?}"
    );
    assert!(
        codec_for("narrow").can_encode(),
        "a layout the value route executes still encodes"
    );
}

#[test]
fn a_short_window_is_refused_with_the_sizes() {
    let refusal = codec_for("narrow")
        .encode_wide(&[0, 0], &layout("wide"), &mut [0u8; 7])
        .expect_err("seven bytes cannot hold eight");
    assert_eq!(
        refusal,
        NumericError::OutputSizeMismatch {
            found: 7,
            expected: 8
        }
    );
}

#[test]
fn an_integer_source_is_refused_by_name() {
    let refusal = codec_for("narrow")
        .encode_wide(&[1], &layout("integer"), &mut [0u8; 4])
        .expect_err("an integer has no exponent");
    assert_eq!(
        refusal.to_string(),
        "wide code cannot be encoded: a wide code is a signed layout with an exponent field of at most 64 bits"
    );
}

#[test]
fn a_source_without_an_infinity_is_refused_by_name() {
    let refusal =
        narrow_supported(&layout("nan_only"), &layout("narrow")).expect_err("no reserved exponent");
    assert_eq!(
        refusal.to_string(),
        "wide code cannot be encoded: the source layout must reserve its all-ones exponent for infinity and nan"
    );
}

#[test]
fn an_integer_target_is_refused_and_a_float_target_is_accepted() {
    assert!(narrow_supported(&layout("wide"), &layout("integer")).is_err());
    assert!(narrow_supported(&layout("wide"), &layout("narrow")).is_ok());
}
