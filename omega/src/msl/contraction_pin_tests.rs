//! The incumbent behaviour of both Metal contraction classifiers and of `lower`'s contraction
//! form, pinned per cell, codec and knob before the classifiers' gates are deleted: the emitted
//! source digest, the kernel cache key or its refusal, both diagnose seams, both classifiers under
//! the row's knobs, and the two forms `lower` writes. Set `PROXIMA_WRITE_CONTRACTION_PIN_GOLDEN`
//! to re-record `contraction_pin_golden.txt`.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use sha2::{Digest, Sha256};

use super::emit_and_classify::{
    classify_dense_batched_gemm, diagnose_dense_batched_gemm_block, diagnose_tiled_gemm_block,
    lowered,
};
use super::tests::{
    TILED_ADMITTED_BATCH, TILED_ADMITTED_TOKENS, dense_batched_score_shaped_op, gathered_matmul_op,
    tiled_block_with_reason, tiled_gemm_op,
};
use super::tiled_key_golden_tests::{knob_cells, switched_off_label};
use super::*;
use crate::fixture_format::reading_packed;

const GOLDEN: &str = include_str!("contraction_pin_golden.txt");
const WRITE_VAR: &str = "PROXIMA_WRITE_CONTRACTION_PIN_GOLDEN";
const REDUCTION: u32 = 256;
const FEATURES: u32 = 4;
const GATHERED_EXPERTS: u32 = 8;
const GATHERED_ROWS: u32 = 8;
const CELLS: [&str; 9] = [
    "dense_below_minimum",
    "dense_at_minimum",
    "gathered_8_tokens",
    "gathered_64_tokens",
    "unit_batch",
    "broadcast_epilogue",
    "packed_pair",
    "dense_batched_below_grid_minimum",
    "dense_batched_at_grid_minimum",
];

/// `stamped` with the weight stage a lowering after the stamp writes under the production policy
/// and nothing else, so every other recorded column keeps reading the op as the cell built it.
fn with_stage_lowered_after_the_stamp(mut stamped: BoundOp) -> BoundOp {
    let mut relowered = [stamped.clone()];
    lower(
        &mut relowered,
        NumericPolicy::bit_exact().with_input_rounding(true),
        &executes(),
    );
    stamped.contraction_weight_stage = relowered[0].contraction_weight_stage;
    stamped
}

fn with_weight(bound: BoundOp, codec: Codec) -> BoundOp {
    let weight = bound.operands()[0].0;
    with_stage_lowered_after_the_stamp(reading_packed(bound, weight, codec))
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

fn with_activation_pair(bound: BoundOp, weight: Codec, activation: Codec) -> BoundOp {
    let other = bound.operands()[1].0;
    with_stage_lowered_after_the_stamp(reading_packed(
        with_weight(bound, weight),
        other,
        activation,
    ))
}

fn packed_cells(codec: Codec, activation: Codec) -> Vec<(&'static str, BoundOp)> {
    let minimum = TILED_ADMITTED_TOKENS;
    let dense = |tokens: u32| tiled_gemm_op(tokens, REDUCTION, FEATURES);
    let gathered =
        |tokens: u32| gathered_matmul_op(tokens, GATHERED_EXPERTS, GATHERED_ROWS, REDUCTION);
    alloc::vec![
        (
            "dense_below_minimum",
            with_weight(dense(minimum - 1), codec)
        ),
        ("dense_at_minimum", with_weight(dense(minimum), codec)),
        ("gathered_8_tokens", with_weight(gathered(8), codec)),
        ("gathered_64_tokens", with_weight(gathered(64), codec)),
        ("unit_batch", with_weight(dense(1), codec)),
        (
            "broadcast_epilogue",
            with_broadcast_epilogue(with_weight(dense(minimum), codec)),
        ),
        (
            "packed_pair",
            with_activation_pair(dense(minimum), codec, activation),
        ),
    ]
}

fn dense_batched_cells() -> Vec<(&'static str, BoundOp)> {
    let batched = |batch: u32| dense_batched_score_shaped_op(TILED_ADMITTED_TOKENS, 32, batch, 128);
    alloc::vec![
        (
            "dense_batched_below_grid_minimum",
            batched(TILED_ADMITTED_BATCH - 1)
        ),
        (
            "dense_batched_at_grid_minimum",
            batched(TILED_ADMITTED_BATCH)
        ),
    ]
}

fn reduce_fields(bound: &BoundOp) -> (ScalarOp, ReduceInit, Vec<u16>) {
    match &bound.kind {
        BoundOpKind::Reduce {
            reduce_op,
            init,
            output_axes,
            ..
        } => (*reduce_op, *init, output_axes.to_vec()),
        _ => (ScalarOp::Add, ReduceInit::Zero, Vec::new()),
    }
}

fn source_digest(bound: &BoundOp, policy: NumericPolicy, knobs: &EmitKnobs) -> String {
    match emit_with_knobs(bound, policy, knobs) {
        Ok(kernel) => format!("{:x}", Sha256::digest(kernel.source.as_bytes())),
        Err(reason) => format!("refused {reason:?}"),
    }
}

fn cache_key(bound: &BoundOp, policy: NumericPolicy, knobs: &EmitKnobs) -> String {
    match kernel_cache_key_with_knobs(bound, policy, knobs) {
        Ok(key) => key,
        Err(reason) => format!("refused {reason:?}"),
    }
}

fn render_row(
    cell: &str,
    codec: &str,
    bound: &BoundOp,
    policy: (&str, NumericPolicy),
    knob: (&str, &EmitKnobs),
) -> String {
    let (policy_label, numeric) = policy;
    let (knob_label, knobs) = knob;
    let codecs = bound.operand_formats().collect::<Vec<_>>();
    let (_, _, axes) = reduce_fields(bound);
    let diagnose_tiled = diagnose_tiled_gemm_block(bound, &codecs, &axes);
    let diagnose_dense = diagnose_dense_batched_gemm_block(bound, &codecs, numeric, &axes);
    let low = lowered(bound, numeric, knobs);
    let class_tiled = tiled_block_with_reason(&low, &codecs, &axes, knobs).map(drop);
    let class_dense = classify_dense_batched_gemm(&low, &codecs, numeric, &axes, knobs).map(drop);
    format!(
        "{cell} codec={codec} policy={policy_label} knobs={knob_label} \
         form={:?} batched_form={:?} diagnose_tiled={diagnose_tiled:?} \
         diagnose_dense={diagnose_dense:?} classify_tiled={class_tiled:?} \
         classify_dense={class_dense:?} digest={} key={}\n",
        low.contraction_form,
        low.batched_contraction_form,
        source_digest(bound, numeric, knobs),
        cache_key(bound, numeric, knobs),
    )
}

fn policies() -> [(&'static str, NumericPolicy); 2] {
    [
        ("default", NumericPolicy::default()),
        ("llama_relaxed", NumericPolicy::llama_relaxed()),
    ]
}

fn render_all() -> Option<String> {
    let switched = switched_off_label()?;
    let activation = Codec::every().find(|codec| codec.is_quantized_activation())?;
    let mut text = String::new();
    let mut emit_cells = |cells: Vec<(&'static str, BoundOp)>, codec: Codec, label: &str| {
        let knob_set = knob_cells(codec, &switched);
        for (cell, bound) in &cells {
            for policy in policies() {
                for (knob_label, knobs) in &knob_set {
                    text.push_str(&render_row(
                        cell,
                        label,
                        bound,
                        policy,
                        (knob_label.as_str(), knobs),
                    ));
                }
            }
        }
    };
    emit_cells(dense_batched_cells(), activation, "unpacked");
    for codec in Codec::every()
        .filter(|codec| !codec.is_quantized_activation())
        .filter(|codec| codec.packed_len(REDUCTION as usize).is_some())
    {
        emit_cells(
            packed_cells(codec, activation),
            codec,
            &format!("{codec:?}"),
        );
    }
    Some(text)
}

#[test]
fn contraction_pin_rows_of_every_cell_codec_policy_and_knob_equal_the_recorded_text() {
    let Some(rendered) = render_all() else {
        panic!(
            "the tiled switch turns one format off and the codec table holds a quantized activation format"
        );
    };
    if std::env::var_os(WRITE_VAR).is_some() {
        std::fs::write(
            concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/src/msl/contraction_pin_golden.txt"
            ),
            &rendered,
        )
        .expect("write golden");
        return;
    }
    let first = rendered
        .lines()
        .zip(GOLDEN.lines())
        .position(|(left, right)| left != right);
    assert_eq!(
        first,
        None,
        "first differing line (0-based); rendered {} lines, golden {}",
        rendered.lines().count(),
        GOLDEN.lines().count()
    );
    assert!(rendered == GOLDEN, "the texts differ past the shared lines");
}

#[test]
fn contraction_pin_golden_holds_every_cell_with_admissions_refusals_and_both_forms() {
    assert!(GOLDEN.lines().count() > 0, "the golden has rows");
    for cell in CELLS {
        let prefix = format!("{cell} ");
        assert!(
            GOLDEN.lines().any(|line| line.starts_with(&prefix)),
            "the golden has a row for {cell}"
        );
    }
    for needle in [
        "diagnose_tiled=Ok(())",
        "diagnose_tiled=Err(",
        "diagnose_dense=Ok(())",
        "diagnose_dense=Err(",
        "form=Some(Tiled)",
        "form=Some(Grouped)",
        "form=Some(Rowwise)",
        "digest=refused",
        "_tgq0",
    ] {
        assert!(GOLDEN.contains(needle), "the golden pins {needle}");
    }
    assert!(
        GOLDEN
            .lines()
            .all(|line| line.contains(" digest=") && line.contains(" key=")),
        "every row carries a source digest and a cache key or refusal"
    );
}
