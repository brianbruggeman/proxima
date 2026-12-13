#![allow(clippy::expect_used)]

//! Soft-float arithmetic on wide codes rounds once. Layouts come from `fixtures/wide_layouts.json`
//! as data, the way a bound tensor would hand them over. The expected words are the correctly
//! rounded IEEE values of well-known sums and constants: 0.1 + 0.2 is 0x3FD3333333333334 (the
//! classic 0.30000000000000004), 0.3 - 0.1 is 0x3FC9999999999999 (0.19999999999999998), the square
//! root of 2 is 0x3FF6A09E667F3BCD, 2/3 is 0x3FE5555555555555.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use proxima_numeric::float_layout::FloatLayout;
use proxima_numeric::wide::{
    add, cmp, div, eighth_turn_cos_sin, from_ratio, ln, mul, neg, sqrt, sub, wide_supported,
};

fn layout(name: &str) -> FloatLayout {
    let table: BTreeMap<String, FloatLayout> =
        serde_json::from_str(include_str!("fixtures/wide_layouts.json"))
            .expect("the fixture is valid json");
    *table.get(name).expect("the fixture names this layout")
}

fn expect_word(actual: u64, expected: u64) {
    assert_eq!(actual, expected, "got {actual:#x}, expected {expected:#x}");
    assert_ne!(
        actual,
        expected ^ 1,
        "an altered expected word must not match"
    );
}

fn wide_ratio(numerator: u128, denominator: u128) -> u64 {
    from_ratio(&layout("wide"), numerator, denominator)
}

#[test]
fn one_tenth_and_one_third_are_their_correctly_rounded_words() {
    expect_word(wide_ratio(1, 10), 0x3FB9_9999_9999_999A);
    expect_word(wide_ratio(1, 3), 0x3FD5_5555_5555_5555);
}

#[test]
fn a_ratio_rounds_into_a_narrower_layout_too() {
    expect_word(from_ratio(&layout("narrow"), 1, 10), 0x3DCC_CCCD);
    expect_word(from_ratio(&layout("short"), 1, 10), 0x2E66);
}

#[test]
fn a_ratio_with_a_zero_denominator_is_infinity_or_nan() {
    expect_word(wide_ratio(1, 0), 0x7FF0_0000_0000_0000);
    expect_word(wide_ratio(0, 0), 0x7FF8_0000_0000_0000);
    expect_word(wide_ratio(0, 7), 0);
}

#[test]
fn a_ratio_far_from_one_is_rounded_once_from_the_exact_value() {
    expect_word(wide_ratio(1, 10_000_000_000), 0x3DDB_7CDF_D9D7_BDBB);
}

#[test]
fn point_one_plus_point_two_is_the_classic_sum() {
    let sum = add(&layout("wide"), wide_ratio(1, 10), wide_ratio(1, 5));
    expect_word(sum, 0x3FD3_3333_3333_3334);
}

#[test]
fn the_same_sum_in_the_narrow_layout() {
    let narrow = layout("narrow");
    let sum = add(
        &narrow,
        from_ratio(&narrow, 1, 10),
        from_ratio(&narrow, 1, 5),
    );
    expect_word(sum, 0x3E99_999A);
}

#[test]
fn point_three_minus_point_one_is_one_step_under_point_two() {
    let wide = layout("wide");
    let difference = sub(&wide, wide_ratio(3, 10), wide_ratio(1, 10));
    expect_word(difference, 0x3FC9_9999_9999_9999);
}

#[test]
fn a_tie_between_two_neighbours_rounds_to_the_even_one() {
    let wide = layout("wide");
    let one = wide_ratio(1, 1);
    expect_word(add(&wide, one, 0x3CA0_0000_0000_0000), one);
    expect_word(
        add(&wide, one, 0x3CA0_0000_0000_0001),
        0x3FF0_0000_0000_0001,
    );
}

#[test]
fn a_subtraction_just_past_the_midpoint_rounds_down_a_step() {
    let wide = layout("wide");
    let one = wide_ratio(1, 1);
    expect_word(sub(&wide, one, 0x3C90_0000_0000_0000), one);
    expect_word(
        sub(&wide, one, 0x3C90_0000_0000_0001),
        0x3FEF_FFFF_FFFF_FFFF,
    );
}

#[test]
fn an_operand_far_below_the_last_place_changes_nothing() {
    let wide = layout("wide");
    let one = wide_ratio(1, 1);
    expect_word(add(&wide, one, 1), one);
    expect_word(sub(&wide, one, 1), one);
}

#[test]
fn equal_operands_cancel_to_positive_zero_and_negative_zeros_stay_negative() {
    let wide = layout("wide");
    let tenth = wide_ratio(1, 10);
    expect_word(sub(&wide, tenth, tenth), 0);
    let negative_zero = neg(&wide, 0);
    expect_word(
        add(&wide, negative_zero, negative_zero),
        0x8000_0000_0000_0000,
    );
    expect_word(add(&wide, negative_zero, 0), 0);
}

#[test]
fn point_one_times_three_is_the_classic_product() {
    let wide = layout("wide");
    expect_word(
        mul(&wide, wide_ratio(1, 10), wide_ratio(3, 1)),
        0x3FD3_3333_3333_3334,
    );
}

#[test]
fn a_product_in_the_subnormal_range_is_exact_or_rounded_to_even() {
    let wide = layout("wide");
    let half = wide_ratio(1, 2);
    expect_word(
        mul(&wide, 0x0010_0000_0000_0000, half),
        0x0008_0000_0000_0000,
    );
    expect_word(mul(&wide, 3, half), 2);
    expect_word(mul(&wide, 1, half), 0);
    expect_word(mul(&wide, 5, half), 2);
}

#[test]
fn a_product_past_the_range_is_infinity_with_the_product_sign() {
    let wide = layout("wide");
    let two = wide_ratio(2, 1);
    expect_word(
        mul(&wide, 0x7FEF_FFFF_FFFF_FFFF, two),
        0x7FF0_0000_0000_0000,
    );
    expect_word(
        mul(&wide, neg(&wide, 0x7FEF_FFFF_FFFF_FFFF), two),
        0xFFF0_0000_0000_0000,
    );
}

#[test]
fn two_over_three_and_one_over_three_are_correctly_rounded() {
    let wide = layout("wide");
    expect_word(
        div(&wide, wide_ratio(2, 1), wide_ratio(3, 1)),
        0x3FE5_5555_5555_5555,
    );
    expect_word(
        div(&wide, wide_ratio(1, 1), wide_ratio(3, 1)),
        0x3FD5_5555_5555_5555,
    );
}

#[test]
fn a_quotient_in_the_subnormal_range_rounds_to_even() {
    let wide = layout("wide");
    let four = wide_ratio(4, 1);
    expect_word(div(&wide, 3, four), 1);
    expect_word(div(&wide, 5, four), 1);
    expect_word(div(&wide, 6, four), 2);
}

#[test]
fn the_square_root_of_two_is_its_correctly_rounded_word() {
    let wide = layout("wide");
    expect_word(sqrt(&wide, wide_ratio(2, 1)), 0x3FF6_A09E_667F_3BCD);
    expect_word(sqrt(&wide, wide_ratio(4, 1)), 0x4000_0000_0000_0000);
    expect_word(sqrt(&wide, wide_ratio(1, 4)), 0x3FE0_0000_0000_0000);
}

#[test]
fn the_square_root_of_two_in_the_narrow_layout() {
    let narrow = layout("narrow");
    expect_word(sqrt(&narrow, from_ratio(&narrow, 2, 1)), 0x3FB5_04F3);
}

#[test]
fn the_square_root_of_a_subnormal_is_exact_where_it_can_be() {
    expect_word(sqrt(&layout("wide"), 4), 0x1E70_0000_0000_0000);
}

#[test]
fn special_values_follow_ieee() {
    let wide = layout("wide");
    let infinity = wide_ratio(1, 0);
    let nan = wide_ratio(0, 0);
    assert!(cmp(&wide, sub(&wide, infinity, infinity), 0).is_none());
    assert!(cmp(&wide, mul(&wide, 0, infinity), 0).is_none());
    assert!(cmp(&wide, add(&wide, nan, 0), 0).is_none());
    expect_word(div(&wide, wide_ratio(1, 1), infinity), 0);
    expect_word(div(&wide, wide_ratio(1, 1), 0), infinity);
    assert!(cmp(&wide, div(&wide, 0, 0), 0).is_none());
    assert!(cmp(&wide, sqrt(&wide, neg(&wide, wide_ratio(1, 1))), 0).is_none());
    expect_word(sqrt(&wide, neg(&wide, 0)), 0x8000_0000_0000_0000);
}

#[test]
fn ordering_is_total_except_that_nan_is_unordered() {
    let wide = layout("wide");
    let (tenth, fifth) = (wide_ratio(1, 10), wide_ratio(1, 5));
    assert_eq!(cmp(&wide, tenth, fifth), Some(Ordering::Less));
    assert_ne!(cmp(&wide, tenth, fifth), Some(Ordering::Greater));
    assert_eq!(cmp(&wide, fifth, tenth), Some(Ordering::Greater));
    assert_eq!(cmp(&wide, neg(&wide, tenth), tenth), Some(Ordering::Less));
    assert_eq!(cmp(&wide, neg(&wide, 0), 0), Some(Ordering::Equal));
    assert_eq!(
        cmp(&wide, wide_ratio(1, 0), 0x7FEF_FFFF_FFFF_FFFF),
        Some(Ordering::Greater)
    );
    assert_eq!(cmp(&wide, wide_ratio(0, 0), tenth), None);
    assert_eq!(cmp(&wide, tenth, wide_ratio(0, 0)), None);
}

#[test]
fn negation_flips_only_the_sign_bit() {
    let wide = layout("wide");
    expect_word(neg(&wide, 0x3FB9_9999_9999_999A), 0xBFB9_9999_9999_999A);
    expect_word(neg(&wide, 0), 0x8000_0000_0000_0000);
}

#[test]
fn a_layout_the_arithmetic_cannot_run_is_refused_by_name() {
    let refusal = wide_supported(&layout("integer")).expect_err("an integer has no exponent");
    assert_eq!(
        refusal.to_string(),
        "wide arithmetic cannot be encoded: a wide value is a signed layout with an exponent field"
    );
    let reserved = wide_supported(&layout("nan_only")).expect_err("no infinity to overflow into");
    assert_eq!(
        reserved.to_string(),
        "wide arithmetic cannot be encoded: a wide value needs a layout whose all-ones exponent is infinity and nan"
    );
    assert!(wide_supported(&layout("wide")).is_ok());
    assert!(wide_supported(&layout("narrow")).is_ok());
}

#[test]
fn the_log_of_well_known_values_is_their_correctly_rounded_word() {
    let wide = layout("wide");
    expect_word(ln(&wide, wide_ratio(2, 1)), 0x3FE6_2E42_FEFA_39EF);
    expect_word(ln(&wide, wide_ratio(10, 1)), 0x4002_6BB1_BBB5_5516);
    expect_word(ln(&wide, wide_ratio(1, 2)), 0xBFE6_2E42_FEFA_39EF);
    expect_word(ln(&wide, wide_ratio(3, 1)), 0x3FF1_93EA_7AAD_030B);
}

#[test]
fn the_log_of_two_in_the_narrow_layout() {
    let narrow = layout("narrow");
    expect_word(ln(&narrow, from_ratio(&narrow, 2, 1)), 0x3F31_7218);
}

#[test]
fn the_log_of_one_is_positive_zero() {
    expect_word(ln(&layout("wide"), wide_ratio(1, 1)), 0);
}

#[test]
fn the_log_next_to_one_keeps_every_significant_bit() {
    let wide = layout("wide");
    expect_word(ln(&wide, 0x3FF0_0000_0000_0001), 0x3CAF_FFFF_FFFF_FFFF);
    expect_word(ln(&wide, 0x3FEF_FFFF_FFFF_FFFF), 0xBCA0_0000_0000_0000);
}

#[test]
fn the_log_of_a_subnormal_matches_the_shortest_decimal_of_its_word() {
    let wide = layout("wide");
    let lowest = neg(&wide, wide_ratio(7_444_400_719_213_812, 10_000_000_000_000));
    expect_word(ln(&wide, 1), lowest);
    let smallest_normal = neg(&wide, wide_ratio(7_083_964_185_322_641, 10_000_000_000_000));
    expect_word(ln(&wide, 0x0010_0000_0000_0000), smallest_normal);
}

#[test]
fn the_log_of_the_specials_follows_ieee() {
    let wide = layout("wide");
    let infinity = wide_ratio(1, 0);
    expect_word(ln(&wide, 0), 0xFFF0_0000_0000_0000);
    expect_word(ln(&wide, neg(&wide, 0)), 0xFFF0_0000_0000_0000);
    expect_word(ln(&wide, infinity), infinity);
    assert!(cmp(&wide, ln(&wide, neg(&wide, wide_ratio(1, 1))), 0).is_none());
    assert!(cmp(&wide, ln(&wide, neg(&wide, infinity)), 0).is_none());
    assert!(cmp(&wide, ln(&wide, wide_ratio(0, 0)), 0).is_none());
}

#[test]
fn an_eighth_of_a_turn_has_the_correctly_rounded_root_half_for_both_cosine_and_sine() {
    let found = eighth_turn_cos_sin(&layout("wide"), 1, 1).expect("the span is nonzero");

    expect_word(found.0, 0x3FE6_A09E_667F_3BCD);
    expect_word(found.1, 0x3FE6_A09E_667F_3BCD);
}

#[test]
fn half_an_eighth_of_a_turn_is_pi_over_eight_in_both_layouts() {
    let wide = eighth_turn_cos_sin(&layout("wide"), 1, 2).expect("the span is nonzero");
    let narrow = eighth_turn_cos_sin(&layout("narrow"), 1, 2).expect("the span is nonzero");

    expect_word(wide.0, 0x3FED_906B_CF32_8D46);
    expect_word(wide.1, 0x3FD8_7DE2_A6AE_A963);
    expect_word(narrow.0, 0x3F6C_835E);
    expect_word(narrow.1, 0x3EC3_EF15);
}

#[test]
fn a_zero_reach_is_exactly_one_and_zero_and_a_zero_span_has_no_angle() {
    let found = eighth_turn_cos_sin(&layout("wide"), 0, 5).expect("the span is nonzero");

    expect_word(found.0, 0x3FF0_0000_0000_0000);
    expect_word(found.1, 0);
    assert_eq!(eighth_turn_cos_sin(&layout("wide"), 1, 0), None);
}
