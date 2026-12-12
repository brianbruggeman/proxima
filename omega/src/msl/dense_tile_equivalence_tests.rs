//! The dense batched reader against `lower`'s dense contraction tile: over every unpacked float
//! format, grid size, numeric policy and dense switch setting, `lower` writes a plain-weight tile
//! exactly when the reader admits, on the same weight slot, and the shared admission agrees. A
//! scalar float weight the packed admission also takes keeps the packed tile, the order the
//! renderer already tries them in; the reader refuses it, and the launch it then gets is the
//! dense launch it replaces.

use alloc::vec::Vec;

use proxima_tensor::{ContractionForm, dense_batched_contraction};

#[cfg(all(feature = "metal", target_os = "macos"))]
use super::emit_and_classify::has_dense_widening_mma_candidate;
use super::emit_and_classify::{kernel_dispatch_shape, lowered, lowered_dense_batched_block};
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

/// `(threads, threadgroup width, depth)` the renderer dispatches `bound` with.
fn launch(bound: &BoundOp, policy: NumericPolicy, knobs: &EmitKnobs) -> (u64, Option<u64>, u64) {
    let (_, grid) = kernel_dispatch_shape(bound, policy, knobs).expect("the op has a dispatch");
    (grid.threads, grid.threadgroup_width, grid.depth)
}

/// The launch the dense batched kernel would take for `low`: one threadgroup per tile of the
/// feature and token axes, the batch axes as depth.
fn dense_launch(low: &BoundOp) -> (u64, Option<u64>, u64) {
    let (_, contraction) = dense_batched_contraction(low).expect("a dense batched product");
    let axes = output_axes(low);
    let feature = axes[contraction.tile_feature().expect("a feature axis")];
    let token = axes[contraction.tile_token().expect("a token axis")];
    let tiles = low.extents[feature as usize].div_ceil(crate::sized::TILED_GEMM_BLOCK_M)
        * low.extents[token as usize].div_ceil(crate::sized::TILED_GEMM_BLOCK_N);
    let width = (TILED_GEMM_NSG as u64) * SIMD_WIDTH;
    let depth = contraction
        .depth_positions(&axes)
        .iter()
        .map(|&position| low.extents[axes[position] as usize])
        .product();
    (tiles * width, Some(width), depth)
}

#[test]
fn lower_writes_a_plain_weight_tile_exactly_when_the_dense_reader_admits_and_packed_does_not() {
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
                    let classified = lowered_dense_batched_block(&low, &codecs, &axes);
                    let packed = tiled_contraction_tile_for(&low, &grant).is_ok();
                    let shared = dense_batched_contraction_tile_for(&low, policy, &grant);
                    let tile = low.contraction_tile.filter(|tile| tile.plain_weight);
                    let context = format!("{cell} {format:?} {policy_label} {label}");
                    assert_eq!(
                        classified.is_ok(),
                        tile.is_some(),
                        "{context}: reader {:?} against lowered tile {tile:?}",
                        classified.as_ref().map(drop)
                    );
                    if shared.is_ok() && packed {
                        assert_eq!(
                            classified.as_ref().err(),
                            Some(&DenseBatchedGemmRejection::NotLowered),
                            "{context}: the reader refuses a shadowed op"
                        );
                        assert_eq!(
                            launch(&low, policy, &knobs),
                            dense_launch(&low),
                            "{context}: the tiled launch equals the dense launch it replaces"
                        );
                    }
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

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
fn the_widening_candidate_answers_the_admission_under_input_rounding_not_the_lowered_tile() {
    let (mut compared, mut candidates) = (0_usize, 0_usize);
    for format in weight_formats().into_iter().flatten() {
        let (mut admitted_cells, mut candidate_cells) = (0_usize, 0_usize);
        for (_, base) in cells() {
            let weight = base.operands()[0].0;
            let bound = reading_packed(base, weight, format);
            for (_, policy) in policies() {
                for (_, knobs) in switches() {
                    let low = lowered(&bound, policy, &knobs);
                    let counterfactual = dense_batched_contraction_tile_for(
                        &low,
                        policy.with_input_rounding(true),
                        &executes_for(&knobs),
                    )
                    .is_ok();
                    let candidate = has_dense_widening_mma_candidate(&low, policy, &knobs);
                    assert!(
                        !candidate || counterfactual,
                        "{format:?}: a candidate the admission refuses"
                    );
                    admitted_cells += usize::from(counterfactual);
                    candidate_cells += usize::from(candidate);
                    compared += 1;
                }
            }
        }
        assert!(
            candidate_cells == 0 || candidate_cells == admitted_cells,
            "{format:?}: {candidate_cells} candidates of {admitted_cells} admitted cells"
        );
        candidates += candidate_cells;
    }
    assert!(compared > 0, "ops are compared");
    assert!(
        candidates > 0,
        "some ops are candidates under input rounding"
    );
    assert_eq!((compared, candidates), (120, 4), "compared, candidates");
}
