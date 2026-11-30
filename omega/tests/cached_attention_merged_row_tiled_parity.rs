//! Metal-vs-CPU parity for the merged single-range cached attention op taking the row-tiled form
//! (`CachedAttentionForm::TwoRangeRowTiled { merged_range: true, .. }`): the nine-operand op whose
//! one key and value range holds the cached rows and then the new rows, so the kernel reads its
//! new range from merged row `cached_len`. The program is the real-shape single-range forward
//! (g4, d128, 8 kv heads, `support/row_376_fixture.rs`) at fresh-prompt and continued-chat row
//! counts that are not whole 8-row tiles, with the key extent bucketed past the merged length.
//!
//! A multi-row merged op no MMA form admits is refused at plan time, so a plan that builds is the
//! row-tiled form; the comparison is the cpu oracle (`evaluate_gpu_oracle`).

#![cfg(all(
    feature = "metal",
    feature = "metal-attn-split-rows",
    feature = "cached-attention-streaming",
    target_os = "macos"
))]
#![allow(clippy::unwrap_used, clippy::expect_used)]

mod support;

use support::{
    RealForwardFixture, as_named_blocks, evaluate_gpu_oracle, production_numeric_policy,
    real_forward_fixture_with_rows, single_range_forward_fixture_with_padding,
};

const REAL_SHAPE: [u32; 7] = [64, 4096, 256, 32, 8, 128, 1];

fn assert_parity(cached_len: u64, new_count: u64, padding: u64) {
    assert_fixture_parity(
        single_range_forward_fixture_with_padding(REAL_SHAPE, cached_len, new_count, padding),
        &format!("cached_len={cached_len} new_count={new_count} padding={padding}"),
    );
}

fn assert_fixture_parity(fixture: RealForwardFixture, cell: &str) {
    let (program, symbols, roots, owned) = fixture;
    let named = as_named_blocks(&owned);

    let cpu = evaluate_gpu_oracle(&program, &symbols, &named, &roots);
    let plan = omega::plan_named(&program, &symbols, &named, &roots, production_numeric_policy())
        .expect("a multi-row merged range plans: a refusal here is a missing MMA fit");
    let metal = omega::execute_plan_named(&plan, &named).expect("metal runs the merged row-tiled plan");

    let expected = cpu.root();
    let actual = metal.root();
    assert!(!expected.is_empty(), "an empty root compares nothing");
    assert_eq!(actual.len(), expected.len(), "{cell}");
    let magnitude = expected
        .iter()
        .map(|value| value.abs())
        .reduce(|left, right| left.max(right))
        .expect("a non-empty root has a magnitude");
    assert!(magnitude > 0.0, "an all-zero root compares nothing");
    let difference = expected
        .iter()
        .zip(actual.iter())
        .map(|(want, got)| (want - got).abs())
        .reduce(|left, right| left.max(right))
        .expect("a non-empty root has a difference");
    let relative = difference / magnitude;
    assert!(relative < 1e-4, "{cell}: relative={relative}");
}

#[test]
fn an_eight_operand_uncached_prefill_holds_parity_with_a_constant_live_count() {
    assert_fixture_parity(real_forward_fixture_with_rows(37, 0), "eight operands, 37 rows, no cache");
}

#[test]
fn a_fresh_prompt_merged_range_holds_parity_with_the_new_range_at_row_zero() {
    assert_parity(0, 40, 0);
}

#[test]
fn a_fresh_prompt_merged_range_holds_parity_under_a_bucketed_key_extent() {
    assert_parity(0, 40, 24);
}

#[test]
fn a_continued_chat_merged_range_holds_parity_with_the_new_range_based_at_the_live_count() {
    assert_parity(77, 101, 10);
}
