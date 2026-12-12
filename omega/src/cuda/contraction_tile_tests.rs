//! The contraction tile `lower` writes agrees with the tensor-core plans the CUDA emitter
//! still decides by: the tiled and grouped plans, and the entry token they select.

use proxima_numeric::NumericPolicy;
use proxima_tensor::{BoundOp, BoundOpKind, ContractionForm, Form};

use super::block_dot::block_dot_i8;
use super::tests::{dense_expert_free_op, llama_scale_policy, stacked_expert_op};
use super::*;
use crate::bind_plan::binding_policy;
use crate::fixture_format::reading_packed;

#[derive(Default)]
struct Counts {
    compared: usize,
    admitted: usize,
    declined: usize,
}

fn policies() -> Vec<(&'static str, NumericPolicy)> {
    vec![
        ("llama_relaxed", NumericPolicy::llama_relaxed()),
        ("bit_exact", NumericPolicy::bit_exact()),
        (
            "activation_quantization",
            NumericPolicy::llama_relaxed().with_activation_quantization(true),
        ),
        (
            "input_rounding",
            NumericPolicy::llama_relaxed().with_input_rounding(true),
        ),
        ("llama_scale", llama_scale_policy()),
        (
            "llama_scale_input_rounding",
            llama_scale_policy().with_input_rounding(true),
        ),
        (
            "llama_scale_activation_quantization",
            llama_scale_policy().with_activation_quantization(true),
        ),
    ]
}

fn grants() -> Vec<(&'static str, Executes)> {
    let cuda = executes(&Target::CUDA);
    vec![
        ("cuda", cuda),
        ("cuda_without_tiled", cuda.without(Form::TiledContraction)),
        (
            "cuda_without_position_tiled_packed",
            cuda.without(Form::PositionTiledPacked),
        ),
        ("cuda_without_int8_dot", cuda.without(Form::Int8DotReduce)),
        ("cuda_without_grouped", cuda.without(Form::GroupedContraction)),
        ("hip", executes(&Target::HIP)),
    ]
}

fn misaligned(mut bound: BoundOp, slot: usize) -> BoundOp {
    if let BoundOpKind::Reduce { operands, .. } = &mut bound.kind {
        operands[slot].1.base = 1;
    }
    bound
}

fn check_case(
    counts: &mut Counts,
    label: &str,
    bound: &BoundOp,
    policy: NumericPolicy,
    grant: &Executes,
) {
    counts.compared += 1;
    let quantized: Vec<Option<Codec>> = bound.operand_formats().collect();
    let lowered_op = lowered(bound, binding_policy(policy, grant), grant);
    let tile = lowered_op.contraction_tile;
    let old_tiled = mma_gemm_plan(Target::CUDA, &lowered_op, &quantized, policy, grant);
    let old_grouped = grouped_gemm_plan(Target::CUDA, &lowered_op, &quantized, policy, grant);
    let token = text_plan_token(Target::CUDA, &lowered_op, &quantized, policy, grant);
    match (&old_tiled, &old_grouped, tile) {
        (Some(plan), None, Some(tile)) => {
            assert_eq!(tile.form, ContractionForm::Tiled, "{label}");
            assert_eq!(tile.weight_slot, plan.weight, "{label} weight slot");
            assert_eq!(tile.weight_format, plan.codec, "{label} weight format");
            assert_eq!(tile.staging, plan.staging, "{label} staging");
            assert_eq!(tile.plain_weight, plan.plain_weight, "{label} plain weight");
            assert_eq!(
                tile.single_activation, plan.single_activation,
                "{label} single activation"
            );
            assert_eq!(
                tile.int8_slab_chunks,
                plan.int8
                    .as_ref()
                    .map(|int8| u32::try_from(int8.chunks).unwrap_or(0)),
                "{label} int8 slab chunks"
            );
            if staged_matvec_plan(Target::CUDA, &lowered_op, &quantized).is_none() {
                let int8_expected = tile
                    .int8_slab_chunks
                    .map(|chunks| format!("s8c{chunks}"));
                let expected = match (tile.int8_slab_chunks, tile.single_activation, tile.plain_weight) {
                    (Some(_), _, _) => int8_expected.as_deref().unwrap_or_default(),
                    (None, true, true) => "8hp",
                    (None, true, false) => "8h",
                    (None, false, true) => "8p",
                    (None, false, false) => "8_gid64c9",
                };
                assert!(
                    token.contains(expected),
                    "{label}: token {token} lacks {expected}"
                );
            }
            counts.admitted += 1;
        }
        (None, Some(plan), Some(tile)) => {
            let gemm = &plan.gemm;
            assert_eq!(tile.form, ContractionForm::Grouped, "{label}");
            assert_eq!(tile.weight_slot, gemm.weight, "{label} weight slot");
            assert_eq!(tile.weight_format, gemm.codec, "{label} weight format");
            assert_eq!(tile.staging, gemm.staging, "{label} staging");
            assert_eq!(tile.plain_weight, gemm.plain_weight, "{label} plain weight");
            assert_eq!(
                tile.single_activation, gemm.single_activation,
                "{label} single activation"
            );
            assert_eq!(
                tile.int8_slab_chunks,
                gemm.int8
                    .as_ref()
                    .map(|int8| u32::try_from(int8.chunks).unwrap_or(0)),
                "{label} int8 slab chunks"
            );
            assert!(!token.contains("_mma"), "{label}: token {token}");
            counts.admitted += 1;
        }
        (None, None, None) => {
            assert!(!token.contains("_mma"), "{label}: token {token}");
            counts.declined += 1;
        }
        _ => panic!(
            "{label}: tiled={} grouped={} tile={tile:?} token={token}",
            old_tiled.is_some(),
            old_grouped.is_some()
        ),
    }
}

#[test]
fn contraction_tile_agrees_with_the_plans_over_codecs_slots_shapes_policies_and_grants() {
    let mut counts = Counts::default();
    let cuda = executes(&Target::CUDA);
    let relaxed = NumericPolicy::llama_relaxed();
    let shapes: [(&str, u32, u32, u32); 6] = [
        ("128x512x200", 128, 512, 200),
        ("201x400x3000", 201, 400, 3000),
        ("1024x1024x512", 1024, 1024, 512),
        ("256x512x3", 256, 512, 3),
        ("256x512x1", 256, 512, 1),
        ("reduction_not_multiple_of_8", 128, 201, 200),
    ];
    for (shape_label, rows, width, tokens) in shapes {
        let base = dense_expert_free_op(rows, width, tokens);
        for codec in Codec::ALL {
            let bound = reading_packed(base.clone(), base.operands()[0].0, codec);
            check_case(
                &mut counts,
                &format!("dense {shape_label} slot0 {codec:?} relaxed cuda"),
                &bound,
                relaxed,
                &cuda,
            );
        }
    }
    let base = dense_expert_free_op(128, 512, 200);
    for codec in Codec::ALL {
        let bound = reading_packed(base.clone(), base.operands()[1].0, codec);
        check_case(
            &mut counts,
            &format!("dense 128x512x200 slot1 {codec:?} relaxed cuda"),
            &bound,
            relaxed,
            &cuda,
        );
        let skewed = misaligned(base.clone(), 0);
        let bound = reading_packed(skewed, base.operands()[0].0, codec);
        check_case(
            &mut counts,
            &format!("dense 128x512x200 misaligned slot0 {codec:?} relaxed cuda"),
            &bound,
            relaxed,
            &cuda,
        );
    }
    for (shape_label, rows, width, tokens) in shapes {
        let plain = dense_expert_free_op(rows, width, tokens);
        for (policy_label, policy) in policies() {
            for (grant_label, grant) in grants() {
                check_case(
                    &mut counts,
                    &format!("plain {shape_label} {policy_label} {grant_label}"),
                    &plain,
                    policy,
                    &grant,
                );
            }
        }
    }
    for codec in Codec::ALL {
        let bound = reading_packed(base.clone(), base.operands()[0].0, codec);
        for (policy_label, policy) in policies() {
            for (grant_label, grant) in grants() {
                check_case(
                    &mut counts,
                    &format!(
                        "dense 128x512x200 slot0 {codec:?} {policy_label} {grant_label}"
                    ),
                    &bound,
                    policy,
                    &grant,
                );
            }
        }
    }
    let activation_codec = Codec::ALL
        .into_iter()
        .find(|codec| codec.is_quantized_activation())
        .expect("a quantized activation codec exists");
    let prequant_policies: [(&str, NumericPolicy); 3] = [
        (
            "activation_quantization",
            relaxed.with_activation_quantization(true),
        ),
        ("relaxed", relaxed),
        ("input_rounding", relaxed.with_input_rounding(true)),
    ];
    for codec in Codec::ALL {
        for (policy_label, policy) in prequant_policies {
            let bound = reading_packed(
                reading_packed(base.clone(), base.operands()[0].0, codec),
                base.operands()[1].0,
                activation_codec,
            );
            check_case(
                &mut counts,
                &format!("prequantized slot0 weight {codec:?} {policy_label} cuda"),
                &bound,
                policy,
                &cuda,
            );
            let bound = reading_packed(
                reading_packed(base.clone(), base.operands()[1].0, codec),
                base.operands()[0].0,
                activation_codec,
            );
            check_case(
                &mut counts,
                &format!("prequantized slot1 weight {codec:?} {policy_label} cuda"),
                &bound,
                policy,
                &cuda,
            );
        }
    }
    for tokens in [3_u32, 1] {
        let base_small = dense_expert_free_op(256, 512, tokens);
        for codec in Codec::ALL {
            let bound = reading_packed(
                reading_packed(base_small.clone(), base_small.operands()[0].0, codec),
                base_small.operands()[1].0,
                activation_codec,
            );
            check_case(
                &mut counts,
                &format!("prequantized 256x512x{tokens} {codec:?} activation_quantization cuda"),
                &bound,
                relaxed.with_activation_quantization(true),
                &cuda,
            );
        }
    }
    let experts: u32 = 8;
    let minimum =
        u32::try_from(crate::sized::CUDA_GROUPED_CONTRACTION_MIN_TOKENS).expect("minimum fits");
    assert!(minimum > 1, "grouped minimum above one");
    let grouped_grants: [(&str, Executes); 3] = [
        ("cuda", cuda),
        ("cuda_without_grouped", cuda.without(Form::GroupedContraction)),
        ("hip", executes(&Target::HIP)),
    ];
    for (slots_label, slots) in [
        ("below_grouped_minimum", (minimum - 1) * experts),
        ("at_grouped_minimum", minimum * experts),
        ("above_grouped_minimum", minimum * experts + 8),
    ] {
        let grouped_base = stacked_expert_op(experts, 128, 512, slots);
        for codec in Codec::ALL {
            let bound =
                reading_packed(grouped_base.clone(), grouped_base.operands()[0].0, codec);
            for (policy_label, policy) in [
                ("relaxed", relaxed),
                ("input_rounding", relaxed.with_input_rounding(true)),
            ] {
                for (grant_label, grant) in &grouped_grants {
                    check_case(
                        &mut counts,
                        &format!(
                            "grouped {slots_label} slot0 {codec:?} {policy_label} {grant_label}"
                        ),
                        &bound,
                        policy,
                        grant,
                    );
                }
            }
            let bound = reading_packed(
                reading_packed(grouped_base.clone(), grouped_base.operands()[0].0, codec),
                grouped_base.operands()[1].0,
                activation_codec,
            );
            check_case(
                &mut counts,
                &format!("grouped {slots_label} prequantized {codec:?} activation_quantization cuda"),
                &bound,
                relaxed.with_activation_quantization(true),
                &cuda,
            );
        }
    }
    println!(
        "contraction_tile compared={} admitted={} declined={}",
        counts.compared, counts.admitted, counts.declined
    );
    assert!(counts.compared > 0, "no cases compared");
    assert!(counts.admitted > 0, "no tile admitted");
    assert!(counts.declined > 0, "no case declined");
}

#[test]
fn contraction_tile_int8_admission_implies_a_block_lowering() {
    let grant = executes(&Target::CUDA);
    let activation_codec = Codec::ALL
        .into_iter()
        .find(|codec| codec.is_quantized_activation())
        .expect("a quantized activation codec exists");
    let mut compared = 0_usize;
    let mut admitted = 0_usize;
    for (rows, width, tokens) in [(128_u32, 512_u32, 200_u32), (256, 512, 3)] {
        let base = dense_expert_free_op(rows, width, tokens);
        for codec in Codec::ALL {
            let bound = reading_packed(
                reading_packed(base.clone(), base.operands()[0].0, codec),
                base.operands()[1].0,
                activation_codec,
            );
            for policy in [
                NumericPolicy::llama_relaxed().with_activation_quantization(true),
                llama_scale_policy().with_activation_quantization(true),
            ] {
                compared += 1;
                let lowered_op = lowered(&bound, binding_policy(policy, &grant), &grant);
                let Some(tile) = lowered_op.contraction_tile else {
                    continue;
                };
                if tile.int8_slab_chunks.is_none() {
                    continue;
                }
                admitted += 1;
                let layout = tile
                    .weight_format
                    .block_layout()
                    .expect("an int8 tile weight is a block format");
                assert!(
                    block_dot_i8(Target::CUDA, &layout).is_some(),
                    "{codec:?}: lower admitted int8 chunks {:?} with no block dot",
                    tile.int8_slab_chunks
                );
            }
        }
    }
    println!("contraction_tile_int8 compared={compared} admitted={admitted}");
    assert!(compared > 0, "no cases compared");
    assert!(admitted > 0, "no int8 tile admitted");
}
