//! The cooperative reduce dispatch `lower` writes against Metal's own decision: over the dense,
//! packed, tiled, gathered, broadcast, plain, scan, reach, round and mixed-expert ops, under both
//! numeric policies and the knob cells that move a tile, `BoundOp::cooperative_dispatch` equals
//! `reduce_is_cooperative_dispatch` on the same lowered op. The module compiles with and without
//! `metal-tiled-gemm`: without it neither tile exists and the two agree on the remaining cells.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use super::cooperative_fold_tests::sum_of_squares_op;
use super::emit_and_classify::{
    expert_source_described, lowered, lowered_tiled_block, reduce_is_cooperative_dispatch,
};
use super::reduce_golden_tests::OVER_REACH_VOCAB;
use super::serial_fold_index32_tests::{PREFILL_COMBINE_EXTENTS, product_fold_op};
use super::tests::{
    cumsum_op, embedding_lookup_op, gathered_matmul_op, matmul_op_with_reduce,
    packed_row_multi_token_op, tiled_gemm_op,
};
use super::*;
use crate::fixture_format::reading_packed;
use crate::reduce_golden_cases_tests::{
    ROWS, WIDE_FOLD, dense_product_reduce, gathered_row_sum, last_axis_reduce, middle_axis_sum,
    row_sum_with_bias_epilogue, single_output_sum,
};

#[cfg(feature = "metal")]
use super::cooperative_fold_tests::normalization_rows::rmsnorm_over_row;
#[cfg(feature = "metal")]
use super::tests::two_reduce_dim_permuted_weight_op;
#[cfg(feature = "metal-tiled-gemm")]
use super::tests::{TILED_ADMITTED_BATCH, dense_batched_score_shaped_op};

const REDUCTION: u32 = 256;
const FEATURES: u32 = 4;
const GATHERED_EXPERTS: u32 = 8;
const GATHERED_ROWS: u32 = 8;
const SHORT_FOLD: u32 = 8;

#[cfg(feature = "metal-tiled-gemm")]
fn token_minimum() -> u32 {
    crate::sized::TILED_GEMM_MIN_TOKENS as u32
}

/// without the tiled feature no tile exists, so any token count above the packed-row fixtures' own
/// reads the same
#[cfg(not(feature = "metal-tiled-gemm"))]
fn token_minimum() -> u32 {
    SHORT_FOLD * 4
}

#[derive(Default)]
struct Tally {
    compared: usize,
    cooperative: usize,
    serial: usize,
    absent: usize,
    differs_from_folds_as_tree: usize,
    tiled_late_failures: usize,
}

impl Tally {
    fn record(&mut self, context: &str, low: &BoundOp, oracle: bool) {
        let field = low.cooperative_dispatch;
        let expected = matches!(low.kind, BoundOpKind::Reduce { .. }).then_some(oracle);
        assert_eq!(
            field, expected,
            "{context}: lowered field against reduce_is_cooperative_dispatch"
        );
        self.compared += 1;
        match field {
            Some(true) => self.cooperative += 1,
            Some(false) => self.serial += 1,
            None => self.absent += 1,
        }
        if field.is_some_and(|bit| bit != low.reduce_folds_as_tree) {
            self.differs_from_folds_as_tree += 1;
        }
    }
}

fn output_axes(bound: &BoundOp) -> Vec<u16> {
    match &bound.kind {
        BoundOpKind::Reduce { output_axes, .. } => output_axes.to_vec(),
        _ => Vec::new(),
    }
}

fn with_broadcast_epilogue(mut bound: BoundOp) -> BoundOp {
    if let BoundOpKind::Reduce {
        output_axes,
        epilogue_broadcast_axes,
        ..
    } = &mut bound.kind
    {
        *epilogue_broadcast_axes = output_axes.clone();
    }
    bound
}

fn with_weight(bound: BoundOp, codec: Codec) -> BoundOp {
    let weight = bound.operands()[0].0;
    reading_packed(bound, weight, codec)
}

fn with_activation_pair(bound: BoundOp, weight: Codec, activation: Codec) -> BoundOp {
    let other = bound.operands()[1].0;
    reading_packed(with_weight(bound, weight), other, activation)
}

fn policies() -> [(&'static str, NumericPolicy); 2] {
    [
        ("bit_exact", NumericPolicy::bit_exact()),
        ("llama_relaxed", NumericPolicy::llama_relaxed()),
    ]
}

/// Every knob cell that moves a tile, plus one `grouped_gemm_dequant_out` cell per scalar layout a
/// codec stores: the layouts with no hardware row are the tiled reader's late failures.
fn knob_grid() -> Vec<(String, EmitKnobs)> {
    let mut cells = alloc::vec![
        (String::from("default"), EmitKnobs::default()),
        (
            String::from("dense_off"),
            EmitKnobs::default().with_tiled_gemm_dense(false)
        ),
        (
            String::from("dense_on"),
            EmitKnobs::default().with_tiled_gemm_dense(true)
        ),
        (
            String::from("unsafe_expert"),
            EmitKnobs::default().with_enable_unsafe_metal_expert_sources(true)
        ),
    ];
    for codec in Codec::every() {
        if let Some(layout) = codec.one_element_float_layout() {
            cells.push((
                format!("dequant_out_{codec:?}"),
                EmitKnobs::default().with_grouped_gemm_dequant_out(Some(layout)),
            ));
        }
    }
    cells
}

fn compare(tally: &mut Tally, cell: &str, bound: &BoundOp, mode: bool) {
    for (policy_label, policy) in policies() {
        for (knob_label, knobs) in knob_grid() {
            let low = lowered(bound, policy, &knobs);
            let codecs: Vec<Option<Codec>> = low.operand_formats().collect();
            let oracle = reduce_is_cooperative_dispatch(&low, &codecs, mode, &knobs);
            let context = format!("{cell} {policy_label} {knob_label}");
            let tiled = low.contraction_tile.is_some_and(|tile| !tile.plain_weight);
            if tiled && lowered_tiled_block(&low, &codecs, &output_axes(&low), &knobs).is_err() {
                tally.tiled_late_failures += 1;
            }
            tally.record(&context, &low, oracle);
        }
    }
}

fn dense_cells() -> Vec<(String, BoundOp)> {
    let minimum = token_minimum();
    let mut cells = Vec::new();
    for tokens in [minimum - 1, minimum, minimum * 64] {
        cells.push((
            format!("tiled_gemm_{tokens}"),
            tiled_gemm_op(tokens, REDUCTION, FEATURES),
        ));
    }
    #[cfg(feature = "metal-tiled-gemm")]
    for (label, tokens, batch, reduction) in [
        ("below_grid", minimum, TILED_ADMITTED_BATCH - 1, 128),
        ("at_grid", minimum, TILED_ADMITTED_BATCH, 128),
        ("many_tokens", minimum * 8, TILED_ADMITTED_BATCH, 128),
        ("short_reduction", minimum, TILED_ADMITTED_BATCH, 4),
    ] {
        cells.push((
            format!("dense_batched_{label}"),
            dense_batched_score_shaped_op(tokens, 32, batch, reduction),
        ));
    }
    cells
}

#[test]
fn lower_writes_the_dispatch_metal_decides_for_dense_and_tiled_cells_per_format() {
    let mut tally = Tally::default();
    let gathered =
        |tokens: u32| gathered_matmul_op(tokens, GATHERED_EXPERTS, GATHERED_ROWS, REDUCTION);
    let floats = Codec::every().filter(|codec| codec.one_element_float_layout().is_some());
    let weights: Vec<Option<Codec>> = core::iter::once(None).chain(floats.map(Some)).collect();
    for format in weights {
        for (cell, base) in dense_cells() {
            let bound = format.map_or(base.clone(), |codec| with_weight(base, codec));
            compare(&mut tally, &format!("{cell} {format:?}"), &bound, false);
        }
    }
    for codec in Codec::every().filter(|codec| codec.packed_len(REDUCTION as usize).is_some()) {
        for tokens in [8, 64] {
            let bound = with_weight(gathered(tokens), codec);
            compare(
                &mut tally,
                &format!("gathered_{tokens} {codec:?}"),
                &bound,
                false,
            );
        }
        for tokens in [token_minimum() - 1, token_minimum()] {
            let bound = with_weight(tiled_gemm_op(tokens, REDUCTION, FEATURES), codec);
            compare(
                &mut tally,
                &format!("tiled_{tokens} {codec:?}"),
                &bound,
                false,
            );
        }
    }
    report(
        &tally,
        "dense_and_tiled",
        (3492, 2152, 1340, 0, 460, 116),
        (3060, 1658, 1402, 0, 128, 0),
    );
}

#[test]
fn lower_writes_the_dispatch_metal_decides_for_packed_broadcast_and_plain_cells() {
    let mut tally = Tally::default();
    let dtype = matmul_op_with_reduce(8, REDUCTION, 8, ScalarOp::Add).dtype;
    let activation = Codec::every().find(|candidate| candidate.is_quantized_activation());
    for codec in Codec::every() {
        for (label, op) in [
            ("row_1_256", packed_row_multi_token_op(1, 256, 64)),
            ("row_1_2048", packed_row_multi_token_op(1, 2048, 64)),
            ("row_8_2048", packed_row_multi_token_op(8, 2048, 64)),
            ("row_1_288", packed_row_multi_token_op(1, 288, 64)),
            (
                "matmul",
                matmul_op_with_reduce(8, REDUCTION, 8, ScalarOp::Add),
            ),
        ] {
            let bound = with_weight(op, codec);
            compare(&mut tally, &format!("{label} {codec:?}"), &bound, false);
        }
        if let Some(activation) = activation {
            let pair = packed_row_multi_token_op(8, 2048, 64);
            let bound = with_activation_pair(pair, codec, activation);
            compare(
                &mut tally,
                &format!("activation_pair {codec:?}"),
                &bound,
                false,
            );
        }
        let packed = with_weight(packed_row_multi_token_op(1, 2048, 64), codec);
        let tiled = with_weight(tiled_gemm_op(token_minimum(), REDUCTION, FEATURES), codec);
        for (label, op) in [
            ("broadcast_packed", with_broadcast_epilogue(packed)),
            ("broadcast_tiled", with_broadcast_epilogue(tiled)),
        ] {
            compare(&mut tally, &format!("{label} {codec:?}"), &op, false);
        }
    }
    let dense = tiled_gemm_op(token_minimum(), REDUCTION, FEATURES);
    for (label, op) in [
        ("broadcast_dense", with_broadcast_epilogue(dense)),
        (
            "bias_epilogue",
            row_sum_with_bias_epilogue(dtype, ROWS, SHORT_FOLD),
        ),
        (
            "last_axis_short",
            last_axis_reduce(dtype, ROWS, SHORT_FOLD, ScalarOp::Add),
        ),
        (
            "last_axis_wide",
            last_axis_reduce(dtype, ROWS, WIDE_FOLD, ScalarOp::Add),
        ),
        (
            "last_axis_max",
            last_axis_reduce(dtype, ROWS, WIDE_FOLD, ScalarOp::Maximum),
        ),
        ("middle_axis", middle_axis_sum(dtype, ROWS, SHORT_FOLD, 3)),
        ("single_output", single_output_sum(dtype, WIDE_FOLD)),
        (
            "dense_product",
            dense_product_reduce(dtype, ROWS, WIDE_FOLD, 4),
        ),
        ("gathered_row_sum", gathered_row_sum(dtype, 64, 2048, 8)),
        (
            "gathered_over_reach",
            gathered_row_sum(dtype, OVER_REACH_VOCAB, 2048, 8),
        ),
        ("sum_of_squares", sum_of_squares_op(256)),
        ("scan", cumsum_op(8)),
        ("embedding", embedding_lookup_op(64, 8, 4)),
        (
            "fold_prefill",
            product_fold_op(&PREFILL_COMBINE_EXTENTS, &[1]),
        ),
        (
            "fold_over_reach",
            product_fold_op(&[70_000, 8, 70_000], &[1]),
        ),
    ] {
        compare(&mut tally, label, &op, false);
    }
    report(
        &tally,
        "packed_broadcast_plain",
        (5742, 3992, 1732, 18, 1157, 4),
        (5742, 3944, 1780, 18, 1109, 0),
    );
}

#[cfg(feature = "metal")]
#[test]
fn lower_writes_the_dispatch_metal_decides_for_permuted_and_normalization_cells() {
    let mut tally = Tally::default();
    for codec in Codec::every() {
        let bound = with_weight(two_reduce_dim_permuted_weight_op(8, 16, 16), codec);
        compare(&mut tally, &format!("permuted {codec:?}"), &bound, false);
    }
    for (label, op) in [
        ("rmsnorm_256", rmsnorm_over_row(256)),
        ("rmsnorm_4096", rmsnorm_over_row(4096)),
    ] {
        compare(&mut tally, label, &op, false);
    }
    let pinned = (720, 378, 342, 0, 18, 0);
    report(&tally, "permuted_and_normalization", pinned, pinned);
}

#[test]
fn lower_writes_the_mixed_expert_marker_so_metal_needs_no_expert_source_mode() {
    let mut tally = Tally::default();
    for codec in Codec::every().filter(|codec| codec.packed_len(REDUCTION as usize).is_some()) {
        let base = gathered_matmul_op(8, GATHERED_EXPERTS, GATHERED_ROWS, REDUCTION);
        let bound = with_weight(base, codec);
        let weight = bound.operands()[0].0;
        for (policy_label, policy) in policies() {
            for (knob_label, knobs) in knob_grid() {
                for (uniform, mode) in [(Some(codec), false), (None, true)] {
                    let described =
                        expert_source_described(&bound, weight, uniform, policy, &knobs);
                    let codecs: Vec<Option<Codec>> = described.operand_formats().collect();
                    let oracle = reduce_is_cooperative_dispatch(&described, &codecs, mode, &knobs);
                    assert_eq!(described.mixed_expert_source, mode, "{codec:?} marker");
                    let context =
                        format!("expert {codec:?} {policy_label} {knob_label} uniform={uniform:?}");
                    tally.record(&context, &described, oracle);
                }
            }
        }
    }
    report(
        &tally,
        "mixed_expert",
        (1368, 1146, 222, 0, 462, 0),
        (1368, 1026, 342, 0, 342, 0),
    );
}

#[cfg(feature = "metal-moe-mul-mat-id")]
#[test]
fn the_round_zero_rebuild_carries_the_dispatch_metal_decides() {
    use super::emit_and_classify::round_zero_reduce_bound;
    use super::tests::round_batched_matmul_op;

    let mut tally = Tally::default();
    for rounds in [2, 4] {
        for (policy_label, policy) in policies() {
            for (knob_label, knobs) in knob_grid() {
                let low = lowered(&round_batched_matmul_op(rounds), policy, &knobs);
                let round = round_zero_reduce_bound(&low);
                let codecs: Vec<Option<Codec>> = round.operand_formats().collect();
                let oracle = reduce_is_cooperative_dispatch(&round, &codecs, false, &knobs);
                let context = format!("round {rounds} {policy_label} {knob_label}");
                tally.record(&context, &round, oracle);
            }
        }
    }
    let pinned = (36, 18, 18, 0, 0, 0);
    report(&tally, "round", pinned, pinned);
}

type Counts = (usize, usize, usize, usize, usize, usize);

fn report(tally: &Tally, family: &str, with_metal: Counts, without_metal: Counts) {
    let pinned = if cfg!(feature = "metal") {
        with_metal
    } else {
        without_metal
    };
    assert!(tally.compared > 0, "{family}: ops are compared");
    assert!(tally.cooperative > 0, "{family}: some ops are cooperative");
    assert!(tally.serial > 0, "{family}: some ops are serial");
    assert_eq!(
        (
            tally.compared,
            tally.cooperative,
            tally.serial,
            tally.absent,
            tally.differs_from_folds_as_tree,
            tally.tiled_late_failures
        ),
        pinned,
        "{family}: compared, cooperative, serial, absent, differs from folds_as_tree, tiled late failures"
    );
}
