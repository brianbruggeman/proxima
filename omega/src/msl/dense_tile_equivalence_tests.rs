//! The dense batched classifier against `lower`'s dense contraction tile: over every unpacked
//! float format, grid size, numeric policy and dense switch setting, `lower` writes a plain-weight
//! tile exactly when the classifier admits and the packed admission does not, on the same weight
//! slot. A scalar float weight the packed admission also takes keeps the packed tile, the order
//! the renderer already tries them in.

use alloc::vec::Vec;

use proxima_tensor::ContractionForm;

use super::emit_and_classify::{classify_dense_batched_gemm, lowered};
use super::tests::{
    TILED_ADMITTED_BATCH, TILED_ADMITTED_TOKENS, dense_batched_score_shaped_op, tiled_gemm_op,
};
use super::*;
use crate::fixture_format::reading_packed;
use crate::lowering::tiled_tile::{dense_batched_contraction_tile_for, tiled_contraction_tile_for};

const FEATURES: u32 = 32;
const REDUCTION: u32 = 128;

fn cells() -> Vec<(&'static str, BoundOp)> {
    let batched =
        |tokens: u32, batch: u32| dense_batched_score_shaped_op(tokens, FEATURES, batch, REDUCTION);
    alloc::vec![
        (
            "batched_below_grid_minimum",
            batched(TILED_ADMITTED_TOKENS, TILED_ADMITTED_BATCH - 1)
        ),
        (
            "batched_at_grid_minimum",
            batched(TILED_ADMITTED_TOKENS, TILED_ADMITTED_BATCH)
        ),
        (
            "batched_many_tokens",
            batched(TILED_ADMITTED_TOKENS * 8, TILED_ADMITTED_BATCH)
        ),
        (
            "single_below_token_minimum",
            tiled_gemm_op(TILED_ADMITTED_TOKENS - 1, REDUCTION, FEATURES)
        ),
        (
            "single_at_token_minimum",
            tiled_gemm_op(TILED_ADMITTED_TOKENS, REDUCTION, FEATURES)
        ),
        (
            "single_many_tokens",
            tiled_gemm_op(TILED_ADMITTED_TOKENS * 64, REDUCTION, FEATURES)
        ),
    ]
}

fn output_axes(bound: &BoundOp) -> Vec<u16> {
    match &bound.kind {
        BoundOpKind::Reduce { output_axes, .. } => output_axes.to_vec(),
        _ => Vec::new(),
    }
}

fn weight_formats() -> Vec<Option<Codec>> {
    let floats = Codec::every().filter(|format| format.one_element_float_layout().is_some());
    core::iter::once(None).chain(floats.map(Some)).collect()
}

fn policies() -> [(&'static str, NumericPolicy); 2] {
    [
        ("default", NumericPolicy::default()),
        ("llama_relaxed", NumericPolicy::llama_relaxed()),
    ]
}

fn switches() -> [(&'static str, EmitKnobs); 2] {
    [
        ("dense_on", EmitKnobs::default().with_tiled_gemm_dense(true)),
        (
            "dense_off",
            EmitKnobs::default().with_tiled_gemm_dense(false),
        ),
    ]
}

#[test]
fn lower_writes_a_plain_weight_tile_exactly_when_the_dense_classifier_admits_and_packed_does_not() {
    let (mut compared, mut admitted, mut declined, mut shadowed) =
        (0_usize, 0_usize, 0_usize, 0_usize);
    for format in weight_formats() {
        for (cell, base) in cells() {
            let weight = base.operands()[0].0;
            let bound = match format {
                Some(format) => reading_packed(base, weight, format),
                None => base,
            };
            let codecs: Vec<Option<Codec>> = bound.operand_formats().collect();
            let axes = output_axes(&bound);
            for (policy_label, policy) in policies() {
                for (label, knobs) in switches() {
                    let low = lowered(&bound, policy, &knobs);
                    let grant = executes_for(&knobs);
                    let classified =
                        classify_dense_batched_gemm(&low, &codecs, policy, &axes, &knobs);
                    let packed = tiled_contraction_tile_for(&low, &grant).is_ok();
                    let shared = dense_batched_contraction_tile_for(&low, policy, &grant);
                    let tile = low.contraction_tile.filter(|tile| tile.plain_weight);
                    let context = format!("{cell} {format:?} {policy_label} {label}");
                    assert_eq!(
                        classified.is_ok(),
                        shared.is_ok(),
                        "{context}: classifier {:?} against admission {shared:?}",
                        classified.as_ref().map(drop)
                    );
                    assert_eq!(
                        tile.is_some(),
                        shared.is_ok() && !packed,
                        "{context}: lowered tile {:?}",
                        low.contraction_tile
                    );
                    if let (Ok(block), Some(tile)) = (&classified, tile) {
                        assert_eq!(tile.weight_slot, block.weight, "{context}");
                        assert_eq!(tile.form, ContractionForm::Tiled, "{context}");
                        admitted += 1;
                    } else {
                        declined += 1;
                    }
                    shadowed += usize::from(shared.is_ok() && packed);
                    compared += 1;
                }
            }
        }
    }
    assert!(compared > 0, "ops are compared");
    assert!(admitted > 0, "some ops are admitted by both");
    assert!(declined > 0, "some ops are declined by both");
    assert!(shadowed > 0, "some ops keep the packed tile");
    assert_eq!(
        (compared, admitted, declined, shadowed),
        (144, 23, 121, 1),
        "compared, admitted, declined, shadowed"
    );
}
