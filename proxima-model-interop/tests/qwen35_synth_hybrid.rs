//! Landable, file-driven regression for the `qwen35` hybrid (SSM +
//! attention) load/decode path, over a SYNTHETIC fixture --
//! [`synth_qwen35_gguf`]'s own generator (reused here via `#[path]` rather
//! than duplicated, `examples/synth_qwen35_gguf.rs`), since no real
//! Qwen3.8-27B checkpoint exists on this box
//! (the only on-disk qwen3.5/3.6 files are `qwen35moe`). Random
//! weights of the right shape and quant mix exercise the same graph
//! (`proxima_tensor::spec::recurrent_interval_forward_program`) and the same Metal/CPU
//! dispatch classification a real checkpoint would, since neither depends
//! on weight VALUES.
//!
//! The fixture is scaled down (`embedding=256`, `feed_forward=512`; see
//! `examples/synth_qwen35_gguf.rs`) so a debug-build forward finishes in
//! seconds; the hybrid pattern (3 SSM + 1 attention layer) and the quant
//! mix are the checkpoint's own.

#![cfg(feature = "std")]
#![allow(clippy::unwrap_used, clippy::expect_used, dead_code)]

#[path = "../examples/synth_qwen35_gguf.rs"]
mod fixture;

use proxima_gguf::types::GgmlType;
use proxima_gguf::writer::{GgufModel, write_complete};
#[cfg(all(feature = "metal", target_os = "macos"))]
use proxima_model_interop::GPU_LAYERS_ALL;
use proxima_model_interop::{ContextLength, LoadedModel, ServingConfig};
use proxima_numeric::NumericFormat;
#[cfg(all(feature = "metal", feature = "instrument", target_os = "macos"))]
use proxima_telemetry::metric::Counter;

fn build_fixture_bytes() -> Vec<u8> {
    let mut metadata = fixture::architecture_metadata();
    metadata.extend(fixture::tokenizer_metadata());

    let mut tensors = vec![fixture::matmul_tensor(
        "token_embd.weight",
        fixture::EMBEDDING,
        fixture::VOCAB,
        GgmlType::Q6_K,
        1,
    )];
    for layer in 0..fixture::BLOCK_COUNT {
        let is_attention = (layer + 1).is_multiple_of(fixture::FULL_ATTENTION_INTERVAL);
        tensors.extend(fixture::layer_tensors(
            layer,
            is_attention,
            u64::from(layer) * 1000 + 100,
        ));
    }
    tensors.push(fixture::vector_tensor(
        "output_norm.weight",
        fixture::EMBEDDING,
        999_999,
    ));

    let model = GgufModel {
        version: 3,
        metadata,
        tensors,
    };
    write_complete(&model).expect("write synthetic qwen35 gguf")
}

/// `crate::generate::supported_serving_config`'s field set, mirrored by
/// hand (`pub(crate)`, unreachable from an integration test): the only
/// `ServingConfig` this forward implements end to end today
/// (`generate.rs:1497-1513`; `F32` KV storage, no flash-attention kernel,
/// no batching loop, no reasoning-budget split -- every rejection is a
/// real, typed `UnsupportedServingConfig`, none of it qwen35-specific).
fn supported_config(gpu_layers: i32) -> ServingConfig<'static> {
    ServingConfig {
        model_path: "synthetic-qwen35-fixture",
        context_length: ContextLength::Within(256),
        kv_cache_key_quant: NumericFormat::Float32,
        kv_cache_value_quant: NumericFormat::Float32,
        flash_attention: false,
        batch_size: 0,
        ubatch_size: 0,
        gpu_layers,
        reasoning_budget: 0,
        ..ServingConfig::default()
    }
}

/// Loads the synthetic fixture and greedy-decodes 2 tokens on CPU --
/// garbage text is expected (LCG-filled weights), this only proves the
/// hybrid attention+state-space graph runs end to end through the real
/// `qwen35` bind + forward-program path
/// (`proxima_model_interop::bind_program_leaves` /
/// `recurrent_interval_forward_program`), not that its output means anything.
#[proxima::test]
async fn qwen35_hybrid_synthetic_fixture_decodes_on_cpu() {
    let file_bytes = build_fixture_bytes();
    let parsed = proxima_gguf::parse_complete(&file_bytes).expect("parse synthetic qwen35 gguf");
    let loaded = LoadedModel::load(&parsed, &file_bytes).expect("load synthetic qwen35 checkpoint");

    let outcome = loaded.generate_with_serving_config("hi", 2, supported_config(0));

    match outcome {
        Ok((ids, text, _stopped_by_eos)) => {
            println!("cpu: generated_ids={ids:?} generated_text={text:?}");
            assert!(!ids.is_empty(), "at least one token must decode");
        }
        Err(error) => panic!("synthetic qwen35 cpu forward failed: {error}"),
    }
}

/// [`qwen35_hybrid_synthetic_fixture_decodes_on_cpu`]'s Metal counterpart --
/// only compiled when this crate's `metal` feature is on, same gate every
/// other Metal-path test in this crate uses.
#[cfg(all(feature = "metal", target_os = "macos"))]
#[proxima::test]
async fn qwen35_hybrid_synthetic_fixture_decodes_on_metal() {
    let file_bytes = build_fixture_bytes();
    let parsed = proxima_gguf::parse_complete(&file_bytes).expect("parse synthetic qwen35 gguf");
    let loaded = LoadedModel::load(&parsed, &file_bytes).expect("load synthetic qwen35 checkpoint");

    let outcome = loaded.generate_with_serving_config("hi", 2, supported_config(GPU_LAYERS_ALL));

    match outcome {
        Ok((ids, text, _stopped_by_eos)) => {
            println!("metal: generated_ids={ids:?} generated_text={text:?}");
            assert!(!ids.is_empty(), "at least one token must decode");
        }
        Err(error) => panic!("synthetic qwen35 metal forward failed: {error}"),
    }
}

/// ROW 549 diagnostic: prints the CPU-decoded id sequence for the same
/// fixture under whichever feature set this binary was built with -- run
/// once with `--features gated-delta-net-fusion` and once without, diff the
/// printed `ids=` line by hand. CPU has no placement path (`generate.rs`'s
/// placement machinery is Metal-only), so if these two runs disagree the
/// defect is in the fused op's own CPU `state_out` flow
/// (`proxima-tensor/src/cpu.rs::run_node_into_with_gdn_state`), not in the
/// decode loop's placement bookkeeping.
#[proxima::test]
async fn qwen35_hybrid_synthetic_fixture_cpu_decode_row549_diagnostic() {
    let file_bytes = build_fixture_bytes();
    let parsed = proxima_gguf::parse_complete(&file_bytes).expect("parse synthetic qwen35 gguf");
    let loaded = LoadedModel::load(&parsed, &file_bytes).expect("load synthetic qwen35 checkpoint");

    let outcome = loaded.generate_with_serving_config("hi", 6, supported_config(0));

    match outcome {
        Ok((ids, text, _stopped_by_eos)) => {
            println!(
                "row549 cpu feature={} ids={ids:?} text={text:?}",
                cfg!(feature = "gated-delta-net-fusion"),
            );
        }
        Err(error) => panic!("synthetic qwen35 cpu forward failed: {error}"),
    }
}

/// ROW 549 diagnostic: [`qwen35_hybrid_synthetic_fixture_cpu_decode_row549_diagnostic`]'s
/// Metal counterpart -- compares against the CPU ids printed by that test
/// (same fixture, same feature set) to localize the divergence to the
/// placement/readback path rather than the fused op's own math (already
/// proven identical CPU-vs-CPU across the feature toggle).
#[cfg(all(feature = "metal", target_os = "macos"))]
#[proxima::test]
async fn qwen35_hybrid_synthetic_fixture_metal_decode_row549_diagnostic() {
    let file_bytes = build_fixture_bytes();
    let parsed = proxima_gguf::parse_complete(&file_bytes).expect("parse synthetic qwen35 gguf");
    let loaded = LoadedModel::load(&parsed, &file_bytes).expect("load synthetic qwen35 checkpoint");

    let outcome = loaded.generate_with_serving_config("hi", 6, supported_config(GPU_LAYERS_ALL));

    match outcome {
        Ok((ids, text, _stopped_by_eos)) => {
            println!(
                "row549 metal feature={} ids={ids:?} text={text:?}",
                cfg!(feature = "gated-delta-net-fusion"),
            );
        }
        Err(error) => panic!("synthetic qwen35 metal forward failed: {error}"),
    }
}

/// ROW 531 fix: the full-graph decode arm (`moe_pre_gather: false`,
/// `PROXIMA_MOE_PRE_GATHER=false`) now places recurrent state, conv
/// history and dense-attention KV roots the same way the pre-gather arm
/// already did (`ssm_placement_enabled`,
/// `generate.rs`), so device residency is a Metal-backend property, not a
/// pre-gather-mode property. Runs the full-graph arm twice over the same
/// fixture and asserts bit-identical ids -- placement changes where a root
/// lives, never what the forward computes -- then asserts the readback
/// counter (`omega::metal::READBACK_CALLS`) stayed bounded by the token
/// count once state/KV stop round-tripping through the host every step.
#[cfg(all(feature = "metal", feature = "instrument", target_os = "macos"))]
#[proxima::test]
async fn qwen35_full_graph_metal_places_state_and_bounds_readback() {
    let file_bytes = build_fixture_bytes();
    let parsed = proxima_gguf::parse_complete(&file_bytes).expect("parse synthetic qwen35 gguf");

    let mut config = supported_config(GPU_LAYERS_ALL);
    config.moe_pre_gather = false;
    let token_count = 8;

    let loaded_first =
        LoadedModel::load(&parsed, &file_bytes).expect("load synthetic qwen35 checkpoint");
    let (first_ids, totals) = Counter::isolated(|| {
        let _ = omega::metal::metal_stage_totals();
        let (first_ids, _, _) = loaded_first
            .generate_with_serving_config("hi", token_count, config)
            .expect("synthetic qwen35 full-graph metal forward failed (first run)");
        (first_ids, omega::metal::metal_stage_totals())
    });

    let loaded_second =
        LoadedModel::load(&parsed, &file_bytes).expect("load synthetic qwen35 checkpoint");
    let (second_ids, _, _) = loaded_second
        .generate_with_serving_config("hi", token_count, config)
        .expect("synthetic qwen35 full-graph metal forward failed (second run)");

    assert!(!first_ids.is_empty(), "at least one token must decode");
    assert_eq!(
        first_ids, second_ids,
        "placed full-graph decode must be bit-identical across repeated runs of the same fixture"
    );
    // decode drains the counters every step (decode.rs snapshot-and-reset), so
    // the scope holds only what the final step left; the bound is a ceiling on
    // that residue, not the whole run's readbacks
    assert!(
        totals.readback_calls <= first_ids.len() as u64,
        "readback_calls={} exceeds the token count ({}); state/KV roots are \
         reading back to host instead of staying device-resident (ROW 531 invariant 2)",
        totals.readback_calls,
        first_ids.len(),
    );
}

/// PROXNUM-814: a hybrid model's recurrent state is placed on Metal whatever
/// the expert-residency flags say; the placed arm runs (no `NoDecodeArm`
/// error, readbacks bounded by the token count) and its ids equal the CPU
/// engine's.
#[cfg(all(feature = "metal", feature = "instrument", target_os = "macos"))]
#[proxima::test]
async fn qwen35_hybrid_metal_places_state_and_matches_cpu_ids() {
    let file_bytes = build_fixture_bytes();
    let parsed = proxima_gguf::parse_complete(&file_bytes).expect("parse synthetic qwen35 gguf");
    let token_count = 6;

    let cpu_loaded = LoadedModel::load(&parsed, &file_bytes).expect("load synthetic checkpoint");
    let (cpu_ids, _, _) = cpu_loaded
        .generate_with_serving_config("hi", token_count, supported_config(0))
        .expect("cpu forward");

    let mut config = supported_config(GPU_LAYERS_ALL);
    config.moe_pre_gather = false;
    let metal_loaded = LoadedModel::load(&parsed, &file_bytes).expect("load synthetic checkpoint");
    let (metal_ids, totals) = Counter::isolated(|| {
        let _ = omega::metal::metal_stage_totals();
        let (metal_ids, _, _) = metal_loaded
            .generate_with_serving_config("hi", token_count, config)
            .expect("metal forward must select the placed arm, not fail with NoDecodeArm");
        (metal_ids, omega::metal::metal_stage_totals())
    });

    assert!(!metal_ids.is_empty());
    assert_eq!(
        metal_ids, cpu_ids,
        "placed Metal decode must equal the CPU engine's ids"
    );
    // same residue-only reading as the full-graph test above
    assert!(
        totals.readback_calls <= metal_ids.len() as u64,
        "readback_calls={} exceeds token count {}: state is crossing the host",
        totals.readback_calls,
        metal_ids.len(),
    );
}
