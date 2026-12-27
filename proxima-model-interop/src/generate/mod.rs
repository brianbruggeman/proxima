//! Reachable text generation: bind a checkpoint's weights once, then
//! generate text repeatedly against the bound weights without re-paying
//! the load cost.
//!
//! [`LoadedModel`] is the transform pipe (`In = (String, usize), Out =
//! (Vec<u32>, String, bool)` -- `proxima_primitives::pipe::Pipe`,
//! `proxima-primitives/src/pipe/primitives.rs:91-102`'s general form,
//! since neither `In` nor `Out` is `()`). [`LoadedModel::load`] is a plain
//! constructor, not a pipe: it pays the expensive one-time cost (mmap +
//! parse + bind 226 tensors, ~4 GB / ~120 ms prefault on the real
//! openchat-3.5 checkpoint -- `crate::bind_leaves::bind_program_leaves`'s own doc)
//! and hands back a value that [`Pipe::call`] is then cheap to invoke many
//! times against, one call per generation request, without rebinding.
//! That two-step shape is the direct answer to "load once, generate
//! repeatedly": a caller holds one `LoadedModel` and calls it as many
//! times as it wants, exactly the way a caller holds one bound
//! `TcpListener` and accepts many connections from it.
//!
//! `call`'s body is synchronous CPU work wrapped in `async move { .. }`
//! with no internal `.await` -- the same shape `Pipe`'s own doc's
//! `Double`/`Always`/`Discard`/`Echo` examples use. It is still the right
//! trait: the algebra's whole point is that combinators (retry, tee,
//! rate-limit, ...) compose over `Pipe` regardless of whether a given
//! impl happens to yield control anywhere inside.
//!
//! # Stopping: the model's own signal, not just the caller's budget
//!
//! `Out`'s third field is `true` exactly when decoding stopped because the
//! model emitted its own end-of-sequence token, `false` when it stopped
//! because `max_tokens` ran out first -- the two are otherwise
//! indistinguishable to a caller (`generated_ids.len() < max_tokens` is
//! not proof of an early stop if `max_tokens` itself was small). A plain
//! `bool` earns this over a new enum because this checkpoint's own
//! metadata defines exactly one stopping condition to check, confirmed by
//! reading it rather than assumed: on the real openchat-3.5-1210 fixture
//! (`~/.lmstudio/models/TheBloke/openchat-3.5-1210-GGUF/openchat-3.5-1210.Q4_K_S.gguf`),
//! `tokenizer.ggml.eos_token_id = 32000`, which is *not* the SentencePiece
//! `</s>` (id 2) -- it is `<|end_of_turn|>`, a [`proxima_tokenizer::vocab::TokenType::Control`]
//! entry, and the same id OpenChat's own `tokenizer.chat_template` emits
//! between turns. There is no separate `tokenizer.ggml.eot_token_id` (or
//! similar) key on this fixture; the GGUF writer already folded the
//! turn-boundary marker into the one `eos_token_id` slot
//! [`proxima_tokenizer::Vocab::eos_token_id`] reads. The stop test is
//! [`Vocab::is_eog`] (llama.cpp's end-of-generation set: the eos id plus
//! its eot/eom ids and curated token texts, e.g. gemma4's `<turn|>`); either
//! way the outcome is one yes/no -- a `bool` carries it exactly.
//!
//! The stop token itself is excluded from both the returned ids and the
//! returned text (never pushed onto `generated_ids` before the loop
//! breaks) -- symmetric exclusion, not just from decoded text, because a
//! caller who re-feeds `generated_ids` as a future prompt's tokens should
//! never see a turn-boundary marker reappear as if it were generated
//! content.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::string::String;
use alloc::vec::Vec;
use core::marker::PhantomData;
use core::ops::Range;

#[cfg(unix)]
use memmap2::Advice;
use memmap2::Mmap;
use proxima_gguf::pipe::ParsedGguf;
use proxima_numeric::{NumericFormat, PackedRows, decode::HostElement};
use proxima_primitives::pipe::Pipe;
use proxima_primitives::sync::blocking::Mutex;

#[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
use proxima_primitives::sync::AsyncMutex;
#[cfg(all(feature = "instrument", feature = "metal", target_os = "macos"))]
use proxima_tensor::cpu::evaluate_quantized_named_with_scratch_and_experts_with_binder;
use proxima_tensor::cpu::{
    Evaluated, ExpertSource, QuantizedBlock,
    evaluate_quantized_named_exact_with_scratch_and_experts_with_binder,
};
use proxima_tensor::op::{Extent, NodeId, Op};
#[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
use proxima_tensor::spec::CachedLayerRoots;
use proxima_tensor::spec::{
    ForwardProgram, LayerCacheRoots, ModelDescriptor, ScheduleSource,
    gqa_descriptor_from_shape,
};
use crate::weight_store::graph::build_forward;
use proxima_tokenizer::{SamplingConfig, TokenType, Vocab, sample_next_token};
#[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
use serving_context::ServingContext;
use std::cell::RefCell;
use std::fs::File;
use std::sync::Arc;

#[cfg(all(
    feature = "instrument",
    feature = "metal",
    target_os = "macos",
    not(feature = "metal-output-placement")
))]
use omega::backend::execute_plan_named;
#[cfg(all(
    feature = "instrument",
    feature = "metal",
    target_os = "macos",
    not(feature = "metal-output-placement")
))]
use omega::backend::execute_plan_named_metal_op_timed;
#[cfg(all(feature = "instrument", feature = "metal", target_os = "macos"))]
use omega::backend::execute_plan_named_metal_op_timed_with_expert_sources;
#[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
use omega::backend::mark_plan_time_constants_resident;
#[cfg(feature = "gpu")]
use omega::backend::{
    Engine, Plan, clear_expert_source_cache, execute_plan_named_with_expert_sources, mark_resident,
    plan_named_exact_submitted, plan_named_submitted,
};
// only the metal-gated `SharedWeights` drop calls these; ungated, they are unused on cuda-only builds.
#[cfg(feature = "cuda")]
use omega::backend::release_resident_ranges;
#[cfg(all(
    feature = "metal",
    not(all(feature = "metal-output-placement", target_os = "macos"))
))]
use omega::backend::{release_resident_names, unregister_checkpoint_mapping};
// `set_math_mode` (unlike `mark_resident` above) takes `metal::MathMode` in
// its own signature, so unlike the ungated import above it needs the same
// `metal`+macos gate that type itself lives behind.
#[cfg(all(
    feature = "instrument",
    any(feature = "cuda", all(feature = "metal", target_os = "macos"))
))]
use omega::OpGpuTiming;
#[cfg(all(feature = "metal", target_os = "macos"))]
use omega::backend::refit_symbols;
#[cfg(all(feature = "metal", target_os = "macos"))]
use omega::backend::set_math_mode;
#[cfg(all(feature = "instrument", feature = "metal", target_os = "macos"))]
use omega::metal::metal_stage_totals;
// Persistent device-resident KV: `PlacedBuffer`/`allocate_placed_buffer`/
// `execute_plan_named_with_placements` are `omega`'s own default-off
// `metal-output-placement` surface (`omega/src/metal.rs`'s own doc on
// `execute_plan_with_placements`) -- this crate's identically-named,
// identically default-off feature is a straight passthrough
// (`Cargo.toml`'s `metal-output-placement` entry), never a second gate.
// `plan_named` here is `omega::metal`'s own (the Metal-`Plan`-typed one,
// aliased to avoid colliding with `omega::backend::plan_named` above,
// which returns the backend-polymorphic `omega::backend::Plan` enum
// `PlacedBuffer` placement has no arm for) --
// `gqa_single_range_cached_forward_program` is this call's program
// builder, `proxima-tensor/src/spec.rs`'s own single-range counterpart to
// `gqa_cached_forward_program_with_experts`.
#[cfg(all(
    feature = "metal-output-placement",
    feature = "instrument",
    target_os = "macos"
))]
use omega::execute_plan_named_with_placements_dispatch_timed;
#[cfg(all(
    feature = "metal-output-placement",
    feature = "instrument",
    target_os = "macos"
))]
use omega::execute_plan_named_with_placements_op_timed;
#[cfg(all(
    feature = "metal-output-placement",
    feature = "instrument",
    target_os = "macos"
))]
use omega::try_read_placed_buffer_f32;
#[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
use omega::{
    PlacedBuffer, allocate_placed_buffer, execute_plan_named_with_placements_and_expert_sources,
    execute_plan_named_with_placements_overlapping, plan_named_with_placed_inputs_laid_out,
};
// this module is only compiled under `feature = "std"` (lib.rs's own
// `#[cfg(feature = "std")] mod generate;`), and `std` pulls in
// `proxima-telemetry/emit` unconditionally (Cargo.toml's own doc) because
// `decode.rs`/`pregather.rs` call these macros outside any `instrument`/
// `metal` gate. `info` is unconditional alongside them: `decode.rs`'s
// per-request `draft_n`/`draft_n_accepted` event (the spec) is a
// business-meaningful workflow fact, not an `instrument`-gated diagnostic,
// so it must compile and fire under plain `--features std`.
#[cfg(any(
    feature = "instrument",
    feature = "gpu",
    all(feature = "metal", target_os = "macos")
))]
use proxima_telemetry::emit::{Coord, global::decide};
#[cfg(any(
    feature = "instrument",
    feature = "gpu",
    all(feature = "metal", target_os = "macos")
))]
use proxima_telemetry::level::Level;
use proxima_telemetry::{debug, info, trace, warn};
#[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
use proxima_tensor::TensorError;
#[cfg(feature = "instrument")]
use proxima_tensor::instrument::{elapsed_ticks, read_ticks, ticks_to_nanos};
#[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
use proxima_tensor::spec::{DuplicateHeadPosition, gqa_single_range_cached_forward_program};

use crate::bind::{BoundWeights, Codec, ModelHparams, metadata_str};
use crate::error::InteropError;
use crate::hf_bind::{HfShard, bind_all_weights_from_safetensors};
#[cfg(any(test, all(feature = "metal-output-placement", target_os = "macos")))]
use crate::lowering::KvCacheShape;
use crate::lowering::{KvLayout, StepInput, bind_symbols, rope_freq_factors, sliding_rope_inputs};
use crate::recurrent_config::RecurrentConfig;
use crate::rope_scaling::{RopeScaling, host_from_u32};
#[cfg(feature = "gpu")]
use crate::serving::GPU_LAYERS_ALL;
use crate::serving::apply_serving_config;
use crate::serving::{
    GdnPrefillBackend, PromptCacheConfig, ServingConfig, SpeculativeConfig, resolve_context_length,
};
use crate::serving_defaults::measured_serving_defaults;
#[cfg(all(feature = "metal", target_os = "macos"))]
use crate::serving_settings::DispatchTypeName;

#[cfg(any(
    feature = "instrument",
    feature = "gpu",
    all(feature = "metal", target_os = "macos")
))]
pub(crate) fn event_enabled(target: &str, level: Level) -> bool {
    decide(target, Coord::from(level)).is_keep()
}

#[macro_use]
mod load_model;
#[cfg(feature = "std")]
mod weight_source;
pub use weight_source::DirectoryLayout;
use weight_source::WeightSource;
#[macro_use]
mod pregather;
#[cfg(feature = "cuda")]
mod plan_class;
#[cfg(all(feature = "cuda", not(all(feature = "metal-output-placement", target_os = "macos"))))]
mod cuda_resident_plans;
mod residency_caches;
#[cfg(feature = "gpu")]
mod warm_up;
#[macro_use]
mod decode;
#[cfg(test)]
mod alloc_probe;
mod arena;
mod block_bloom;
#[cfg(all(test, feature = "metal", target_os = "macos"))]
mod block_index_real_model_tests;
mod chunk_shift;
#[cfg(test)]
mod chunked_prefill_tests;
#[cfg(all(test, feature = "metal", target_os = "macos"))]
mod cpu_forward_tests;
#[cfg(all(feature = "cuda", feature = "interop-bgpool"))]
mod cuda_serving_pipe;
#[cfg(all(test, feature = "cuda", feature = "interop-bgpool"))]
mod cuda_serving_pipe_tests;
#[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
mod device_kv;
#[cfg(test)]
mod disk_tier_tests;
mod draft_model;
mod prediction;
mod segment_rows;
#[cfg(test)]
mod draft_simple_tests;
mod drafter;
#[cfg(all(test, feature = "metal", target_os = "macos"))]
mod epilogue_sources_real_model_tests;
#[cfg(test)]
mod flint_bind_tests;
#[cfg(test)]
mod flint_greedy_parity_tests;
#[cfg(all(test, feature = "metal", target_os = "macos"))]
mod follow_up_conditioning_tests;
#[cfg(test)]
mod forward_from_ids_tests;
#[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
mod greedy_device;
pub(crate) mod hashed_ngram_rows;
mod kv_ring;
#[cfg(test)]
mod kv_seal_tests;
#[cfg(test)]
mod ouro_fixture;
#[cfg(all(test, feature = "metal", target_os = "macos"))]
mod prefix_resume_long_prompt_tests;
mod prefix_state_file;
mod prefix_trie;
mod prewarm;
mod prewarm_follow_up;
mod prewarm_gate;
mod prewarm_queue;
#[cfg(all(test, feature = "metal", target_os = "macos"))]
mod prewarm_real_model_tests;
#[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
mod program_cache;
mod prompt_cache;
#[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
mod serving_context;
#[cfg(feature = "test-support")]
pub(crate) use prompt_cache::probes as prompt_cache_probes;
#[cfg(all(test, feature = "metal", feature = "instrument", target_os = "macos"))]
mod fused_recurrent_attention_tests;
#[cfg(test)]
mod hobbit_expert_tests;
#[cfg(all(test, feature = "metal", target_os = "macos"))]
mod prompt_cache_chunk_shift_real_model_tests;
mod prompt_cache_key;
#[cfg(all(test, feature = "metal", target_os = "macos"))]
mod prompt_cache_real_model_tests;
#[cfg(test)]
mod recurrent_checkpoint_fixture;
#[cfg(test)]
mod recurrent_header_profile_tests;
#[cfg(test)]
mod recurrent_hf_tests;
#[cfg(test)]
mod recurrent_mainline_tests;
#[cfg(all(test, feature = "metal", target_os = "macos"))]
mod recurrent_metal_tests;
#[cfg(test)]
mod recurrent_verify_tests;
#[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
mod resident_plans;
#[cfg(all(test, feature = "metal-output-placement", target_os = "macos"))]
mod resident_plans_real_model_tests;
#[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
mod resident_slot;
#[cfg(all(test, feature = "cuda"))]
mod resident_weights_tests;
mod ring_checkpoint;
mod pooled_cache;
pub use pooled_cache::IndexedWindow;
#[cfg(all(test, feature = "cuda"))]
mod row_refit_oracle_tests;
#[cfg(all(test, feature = "cuda"))]
mod row_repack_tests;
mod serving_backend;
#[cfg(all(test, feature = "metal", target_os = "macos"))]
mod speculative_default_on_tests;
#[cfg(test)]
mod speculative_telemetry_tests;
mod tests_all;
#[cfg(all(test, feature = "metal", target_os = "macos"))]
mod thread_index_census_tests;
#[cfg(test)]
mod verify_bound_tests;
#[cfg(any(test, all(feature = "metal-output-placement", target_os = "macos")))]
mod verified_rows;
mod warm_buffers;
mod warm_load;
#[cfg(test)]
mod warm_load_tests;
mod warm_prefill;
#[cfg(all(test, feature = "metal", target_os = "macos"))]
mod warm_prefill_tests;
#[cfg(all(feature = "cuda", feature = "interop-bgpool"))]
pub use cuda_serving_pipe::CudaServingPipe;
use decode::*;
#[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
use device_kv::{DeviceKv, KvLeafNodes, RewindOutcome, device_step_rows, kv_leaf_nodes};
use draft_model::ModelProposer;
/// The device's pick, only when the row held `vocab` clean entries and the
/// index is one the vocabulary has. `None` sends the caller to the host path
/// over the placed logits.
pub(super) fn device_token(
    evaluated: &Evaluated,
    token: NodeId,
    finite: NodeId,
    vocab: usize,
) -> Option<u32> {
    device_token_at(evaluated, token, finite, vocab, 0)
}

pub(super) fn device_token_at(
    evaluated: &Evaluated,
    token: NodeId,
    finite: NodeId,
    vocab: usize,
    row: usize,
) -> Option<u32> {
    let (picked, _) = evaluated.get(token)?;
    let (clean, _) = evaluated.get(finite)?;
    let index = *picked.get(row)?;
    let clean_entries = *clean.get(row)?;
    let in_vocabulary = index >= 0.0 && index < vocab as HostElement;
    (clean_entries == vocab as HostElement && in_vocabulary).then_some(index as u32)
}
#[cfg(all(test, feature = "metal-output-placement", target_os = "macos"))]
use kv_ring::test_attention_cache;
use kv_ring::{
    KvRing, attention_cache, ring_slack_rows, rings_cover_speculation, sliding_cached_len_scalar,
    sliding_ring_geometry, speculative_draft_limit,
};
pub use load_model::*;
pub(crate) use pregather::*;
pub use prewarm::{PrewarmReport, PrewarmSkip};
use prewarm_gate::PrewarmGate;
use prewarm_queue::PrewarmQueue;
use prompt_cache::PromptCache;
pub use prompt_cache::{CachePath, CacheReport, ColdTier, EvictionRule, MissReason};
use prompt_cache_key::CacheKey;
pub use residency_caches::*;
#[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
use resident_slot::{ResidentAsk, ResidentRefusal, ResidentSlot, ResidentSlots, SlotTake};
use ring_checkpoint::{RingCheckpoint, planned_positions, retain_checkpoints};
pub use warm_load::LoadWarm;
