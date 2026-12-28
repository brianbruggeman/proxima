use core::future::Future;
use core::ops::ControlFlow;
use core::task::{Context, Poll, Waker};
use std::borrow::Cow;
#[cfg(all(feature = "instrument", feature = "metal", target_os = "macos"))]
use std::thread;

use proxima_core::accept_rule::AcceptRule;
use proxima_core::kv_carry::{KvCarry, KvCommand};
use proxima_core::{ServingFsmError, ServingState};
#[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
use proxima_numeric::{NumericFormat, PackedRows};

use super::drafter::{DrafterSet, draft_limit_for_step};
#[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
use super::program_cache::{GreedyKey, GreedyProgram};
use super::*;
use crate::host_rows;
use crate::kv_cache_format;
use crate::memory_reclaim::monotonic_now;
use crate::serving::{admit_selection_bound, clamp_native_to_selection_bound};
use proxima_tensor::partition::Hoisted;
use proxima_tensor::Executes;

pub(super) type LayerCacheLayout = (Vec<LayerCacheNames>, Vec<LayerPadRowWidths>);

/// Return only the allocation to the next evaluation. In particular no
/// borrow of a KV plane can cross its next append or resize.
pub(super) fn recycle_bindings(
    mut bindings: Vec<(&str, QuantizedBlock<'_>)>,
) -> Vec<(&'static str, QuantizedBlock<'static>)> {
    bindings.clear();
    let (ptr, len, capacity) = bindings.into_raw_parts();
    // SAFETY: clear dropped every entry, so no reference is extended.
    // The element type differs only in lifetimes, hence layout and
    // allocator are identical. Transfer the original capacity exactly once.
    unsafe { Vec::from_raw_parts(ptr.cast(), len, capacity) }
}

#[test]
fn binding_scratch_retains_storage_and_releases_step_borrows() {
    let mut scratch = Vec::new();
    let mut ids = vec![1_i32];
    let mut storage = None;
    for token in [2, 3, 4] {
        let mut step = core::mem::take(&mut scratch);
        assert!(step.is_empty());
        step.push(("ids", QuantizedBlock::Int32(&ids)));
        scratch = recycle_bindings(step);
        assert_eq!(*storage.get_or_insert(scratch.as_ptr()), scratch.as_ptr());
        ids.push(token);
    }
}

#[cfg(all(feature = "cuda", feature = "interop-bgpool"))]
use crate::cuda_async::CudaGpuService;
#[cfg(all(feature = "cuda", feature = "interop-bgpool"))]
use crate::generate::CudaGraphRequest;
use crate::host_rows::HostRewrite;
#[cfg(all(feature = "cuda", feature = "interop-bgpool"))]
use proxima_core::ProximaError;

pub(super) type VerificationGraph = (ForwardProgram, u64);

/// Keep the learned verifier, its shorter tail and both byte-copy shapes
/// with the model. Only the learned shape is built eagerly. The immutable
/// graphs contain no prompt state. Other widths stay request-local.
pub(super) struct PreparedVerification {
    width: usize,
    graph: VerificationGraph,
    tail: proxima_primitives::sync::OnceCell<VerificationGraph>,
    copy: proxima_primitives::sync::OnceCell<VerificationGraph>,
    configured_width: usize,
    configured: proxima_primitives::sync::OnceCell<VerificationGraph>,
}

impl PreparedVerification {
    pub(super) fn compile(
        descriptor: &ModelDescriptor,
        width: usize,
        configured_width: usize,
    ) -> Result<Self, InteropError> {
        Ok(Self {
            width,
            configured_width,
            configured: Default::default(),
            graph: Self::build(descriptor, width)?,
            tail: Default::default(),
            copy: Default::default(),
        })
    }

    fn build(
        descriptor: &ModelDescriptor,
        width: usize,
    ) -> Result<VerificationGraph, InteropError> {
        let verify = u32::try_from(width)
            .ok()
            .and_then(|width| descriptor.verify_at_width(width))
            .ok_or_else(|| {
                InteropError::UnsupportedServingConfig(alloc::format!(
                    "the recurrent descriptor stopped arming verify at width {}",
                    width
                ))
            })?;
        let forward = build_forward(&verify)?;
        let hash = program_hash(&forward.program);
        Ok((forward, hash))
    }
}

struct VerifyWidth<'a> {
    descriptor: &'a ModelDescriptor,
    width: usize,
    prepared: Option<&'a PreparedVerification>,
}

impl<'a> Pipe for VerifyWidth<'a> {
    type In = &'a mut BTreeMap<usize, VerificationGraph>;
    type Out = &'a VerificationGraph;
    type Err = InteropError;

    async fn call(&self, graphs: Self::In) -> Result<Self::Out, Self::Err> {
        use alloc::collections::btree_map::Entry;
        if let Some(prepared) = self.prepared {
            if self.width == prepared.width {
                return Ok(&prepared.graph);
            }
            let retained = if prepared.width.checked_sub(1) == Some(self.width) {
                Some(&prepared.tail)
            } else if self.width == prediction::COPY_ROWS + 1 {
                Some(&prepared.copy)
            } else if self.width == prepared.configured_width {
                Some(&prepared.configured)
            } else {
                None
            };
            if let Some(slot) = retained {
                return slot.get_or_try_init(|| async {
                    PreparedVerification::build(self.descriptor, self.width)
                }).await;
            }
        }
        match graphs.entry(self.width) {
            Entry::Occupied(entry) => Ok(entry.into_mut()),
            Entry::Vacant(entry) => {
                let graph = PreparedVerification::build(self.descriptor, self.width)?;
                Ok(entry.insert(graph))
            }
        }
    }
}

#[test]
#[allow(clippy::expect_used)]
fn prepared_verification_reuses_full_and_lazy_tail_across_requests() {
    use super::recurrent_checkpoint_fixture::recurrent_checkpoint;
    use crate::lowering::{KvLayout, header_descriptor};
    use proxima_primitives::driver::block_on;

    let bytes = recurrent_checkpoint(true);
    let parsed = proxima_gguf::pipe::parse_complete(&bytes).expect("valid recurrent checkpoint");
    let mut descriptor = header_descriptor(&parsed, KvLayout::Full).expect("recurrent descriptor");
    descriptor.speculative_verify = true;
    let configured_width = 2 * prediction::COPY_ROWS + 1;
    let prepared =
        PreparedVerification::compile(&descriptor, 3, configured_width).expect("prepared full verification");
    let mut previous = None;
    let mut previous_copy = None;
    let mut previous_configured = None;
    for _ in 0..2 {
        let mut graphs = BTreeMap::new();
        let lookup = |width| VerifyWidth {
            descriptor: &descriptor,
            width,
            prepared: Some(&prepared),
        };
        let full = block_on(lookup(3).call(&mut graphs)).expect("full lookup");
        assert!(core::ptr::eq(full, &prepared.graph));
        assert!(graphs.is_empty());
        let tail = block_on(lookup(2).call(&mut graphs)).expect("short tail lookup");
        assert_ne!(tail.1, prepared.graph.1);
        let address = core::ptr::from_ref(tail);
        if let Some(first) = previous.replace(address) {
            assert_eq!(first, address);
        }
        assert!(graphs.is_empty());
        let copy = block_on(lookup(prediction::COPY_ROWS + 1).call(&mut graphs))
            .expect("wide copy lookup");
        assert_ne!(copy.1, prepared.graph.1);
        let copy_hash = copy.1;
        let address = core::ptr::from_ref(copy);
        if let Some(first) = previous_copy.replace(address) {
            assert_eq!(first, address);
        }
        assert!(graphs.is_empty());
        let configured = block_on(lookup(configured_width).call(&mut graphs))
            .expect("configured copy lookup");
        assert_ne!(configured.1, copy_hash);
        let address = core::ptr::from_ref(configured);
        if let Some(first) = previous_configured.replace(address) {
            assert_eq!(first, address);
        }
        assert!(graphs.is_empty());
        let other = block_on(lookup(4).call(&mut graphs)).expect("unrelated draft width");
        assert_ne!(other.1, prepared.graph.1);
        assert_eq!(graphs.len(), 1);
    }
}

// Uniform chunks need at most one additional program for the short tail.
const PREFILL_WIDTHS: usize = 2;

fn repeats_prefill_width(total: usize, width: usize) -> bool {
    width > 0 && total.saturating_sub(width) >= width
}

#[test]
fn prefill_layout_reuses_only_complete_tiles() {
    assert!(!repeats_prefill_width(0, 0));
    assert!(!repeats_prefill_width(7, 4));
    assert!(repeats_prefill_width(8, 4));
    assert!(repeats_prefill_width(9, 4));
    assert!(!repeats_prefill_width(usize::MAX, usize::MAX));
}

fn prefill_chunk_widths(len: usize, width: usize) -> impl Iterator<Item = usize> {
    let full = width.min(len);
    let tail = len % full.max(1);
    [full, tail].into_iter().filter(|&n| n != 0)
}

#[test]
fn prefill_chunk_widths_cover_only_distinct_shapes() {
    assert_eq!(prefill_chunk_widths(0, 1).next(), None);
    assert!(prefill_chunk_widths(4, 8).eq([4]));
    assert!(prefill_chunk_widths(16, 8).eq([8]));
    assert!(prefill_chunk_widths(87, 8).eq([8, 7]));
    assert!(prefill_chunk_widths(usize::MAX, 1).eq([1]));
}

/// One chunk width's program with its logits root, cache roots and content hash.
pub(super) type ChunkWidthProgram = (
    usize,
    Vec<Op>,
    NodeId,
    Vec<LayerCacheRoots>,
    u64,
    Vec<crate::recurrent_routed_interval::MoeLayerDiagnostics>,
);

/// The model fixes the descriptor. Only the chunk width varies. Retain at
/// most a full chunk and a tail, never prompt contents or backend buffers.
pub(super) type PrefillGraphs =
    [proxima_primitives::sync::OnceCell<ChunkWidthProgram>; PREFILL_WIDTHS];

struct PrefillWidth<'a> {
    graphs: &'a PrefillGraphs,
    hparams: &'a crate::recurrent_routed_interval::hparams::RecurrentRoutedIntervalHparams,
}

impl<'a> Pipe for PrefillWidth<'a> {
    type In = usize;
    type Out = Cow<'a, ChunkWidthProgram>;
    type Err = InteropError;

    async fn call(&self, width: usize) -> Result<Self::Out, Self::Err> {
        let compile = || {
            let count = u32::try_from(width).ok().filter(|&n| n != 0)
                .ok_or(InteropError::InvalidRecurrentConfig {
                    reason: "prefill width outside graph extent",
                })?;
            let (program, roots, layer_roots, _, diagnostics) =
                crate::recurrent_routed_interval::recurrent_routed_interval_forward_program_at_width(
                    self.hparams,
                    Some(count),
                )
                .map_err(|error| InteropError::PreGatherExecutionUnsupported {
                    architecture: String::from(self.hparams.family.as_str()),
                    reason: alloc::format!(
                        "one-evaluation prefill program at width {width} failed to build: {error}"
                    ),
                })?;
            let hash = program_hash(&program);
            Ok::<_, InteropError>((
                width,
                program,
                roots.logits,
                layer_roots,
                hash,
                diagnostics,
            ))
        };
        for slot in self.graphs {
            // A concurrent first caller may publish a different width.
            let graph = slot.get_or_try_init(|| async { compile() }).await?;
            if graph.0 == width {
                return Ok(Cow::Borrowed(graph));
            }
        }
        compile().map(Cow::Owned)
    }
}

#[test]
#[allow(clippy::expect_used)]
fn prefill_graphs_reuse_exact_widths_and_bound_retention() {
    use proxima_primitives::driver::block_on;
    let bytes = super::recurrent_checkpoint_fixture::recurrent_checkpoint(true);
    let parsed = proxima_gguf::pipe::parse_complete(&bytes).expect("header");
    let hparams = crate::recurrent_routed_interval::hparams::from_metadata(&parsed)
        .expect("recurrent parameters");
    let graphs = PrefillGraphs::default();
    let stage = PrefillWidth { graphs: &graphs, hparams: &hparams };
    assert!(block_on(stage.call(0)).is_err());
    assert!(graphs.iter().all(|slot| slot.get().is_none()));
    let full = block_on(stage.call(4)).expect("full");
    let tail = block_on(stage.call(3)).expect("tail");
    let other = block_on(stage.call(2)).expect("overflow");
    assert!(matches!(other, Cow::Owned(_)));
    for graph in [full, tail] {
        let reused = block_on(stage.call(graph.0)).expect("reuse");
        assert!(core::ptr::eq(graph.as_ref(), reused.as_ref()));
        assert_eq!(reused.4, program_hash(&reused.1));
    }
}

/// Whether the step must build a per-step expert table. A GPU accepts one
/// only when a per-expert plan installed slab copies; a per-layer contiguous
/// low stack is already the ordinary block under the checkpoint name, and a
/// high table beside it would re-upload the full stack past the staging guard.
pub(super) fn needs_expert_source_table(uses_gpu: bool, per_expert_plan: bool) -> bool {
    !uses_gpu || per_expert_plan
}

/// one attention layer's leaf name and padded row widths: what [`LoadedModel::attention_layer_cache`] sizes the cache from.
#[derive(Clone, Copy)]
struct AttentionCacheRows<'name> {
    k_even_name: &'name str,
    even_odd_row: usize,
    v_row: usize,
}

struct DecodeStepEvaluation<'step, 'name, 'block> {
    program: &'step [Op],
    program_hash: u64,
    symbols: &'step [u64],
    named: &'step [(&'name str, QuantizedBlock<'block>)],
    outputs: &'step [NodeId],
    resident_names: &'step BTreeSet<&'name str>,
}

trait DecodeStepEvaluator {
    async fn evaluate_step(
        &mut self,
        runtime: &mut BackendRuntime,
        step: DecodeStepEvaluation<'_, '_, '_>,
    ) -> Result<Evaluated, InteropError>;

    fn carries_recurrent_state(&self) -> bool {
        false
    }

    /// Whether this backend can run the expert pre-gather protocol. A model
    /// with experts on a backend that cannot evaluates them through the graph.
    fn runs_expert_protocol(&self) -> bool {
        true
    }
}

struct SyncDecodeTokenProducer<'callback> {
    callback: &'callback mut dyn FnMut(TokenEvent<'_>) -> ControlFlow<(), ()>,
}

impl AsyncTokenProducer for SyncDecodeTokenProducer<'_> {
    async fn produce(&mut self, event: TokenEvent<'_>) -> ControlFlow<(), ()> {
        (self.callback)(event)
    }
}

#[cfg(all(feature = "cuda", feature = "interop-bgpool"))]
struct ContinueDecodeTokenProducer;

#[cfg(all(feature = "cuda", feature = "interop-bgpool"))]
impl AsyncTokenProducer for ContinueDecodeTokenProducer {
    async fn produce(&mut self, _event: TokenEvent<'_>) -> ControlFlow<(), ()> {
        ControlFlow::Continue(())
    }
}

struct SyncDecodeStepEvaluator;

impl DecodeStepEvaluator for SyncDecodeStepEvaluator {
    fn carries_recurrent_state(&self) -> bool {
        true
    }

    async fn evaluate_step(
        &mut self,
        runtime: &mut BackendRuntime,
        step: DecodeStepEvaluation<'_, '_, '_>,
    ) -> Result<Evaluated, InteropError> {
        runtime.evaluate(
            (step.program, step.program_hash),
            step.symbols,
            step.named,
            step.outputs,
            step.resident_names,
            None,
        )
    }
}

fn poll_ready_decode<Output>(
    future: impl Future<Output = Result<Output, InteropError>>,
) -> Result<Output, InteropError> {
    let mut future = core::pin::pin!(future);
    let mut context = Context::from_waker(Waker::noop());
    match future.as_mut().poll(&mut context) {
        Poll::Ready(result) => result,
        Poll::Pending => Err(InteropError::SyncDecodePending),
    }
}

#[cfg(all(feature = "cuda", feature = "interop-bgpool"))]
struct AsyncCudaDecodeStepEvaluator<'service, Owner> {
    service: &'service CudaGpuService<Owner>,
    resident_owner: Arc<()>,
}

#[cfg(all(feature = "cuda", feature = "interop-bgpool"))]
impl<Owner> DecodeStepEvaluator for AsyncCudaDecodeStepEvaluator<'_, Owner>
where
    Owner: Future<Output = Result<(), ProximaError>> + Send,
{
    fn runs_expert_protocol(&self) -> bool {
        false
    }

    async fn evaluate_step(
        &mut self,
        runtime: &mut BackendRuntime,
        step: DecodeStepEvaluation<'_, '_, '_>,
    ) -> Result<Evaluated, InteropError> {
        runtime
            .evaluate_async_with_resident_owner(
                self.service,
                CudaGraphRequest {
                    program: step.program,
                    program_hash: step.program_hash,
                    symbols: step.symbols,
                    named: step.named,
                    outputs: step.outputs,
                },
                step.resident_names,
                None,
                Some(&self.resident_owner),
            )
            .await
    }
}

/// Commit only the recurrent rows actually delivered. Until delivery stops,
/// the original histories remain in place and the evaluation owns every candidate.
struct CommitVerified<'a, F> {
    backend: core::marker::PhantomData<F>,
    roots: &'a [LayerCacheRoots],
    widths: &'a [LayerPadRowWidths],
    positions: usize,
    delivered: usize,
}

impl<'a, F> Pipe for CommitVerified<'a, F>
where
    F: FnMut(usize, usize) -> Option<bool>,
{
    type In = (Evaluated, &'a mut [LayerCacheState], F);
    type Out = ();
    type Err = InteropError;

    async fn call(
        &self,
        (mut eval, caches, mut commit_placed): Self::In,
    ) -> Result<(), InteropError> {
        for (layer, ((width, roots), cache)) in
            self.widths.iter().zip(self.roots).zip(caches).enumerate()
        {
            let (
                LayerPadRowWidths::Ssm {
                    conv_history_len,
                    stage_history_len,
                    stage_history_row,
                    ..
                },
                LayerCacheRoots::Ssm {
                    qkv_mixed,
                    per_position_state_out,
                    stage_conv_input,
                    ..
                },
                LayerCacheState::Ssm(cache),
            ) = (width, roots, cache)
            else {
                continue;
            };
            let read = |node| {
                eval.get(node)
                    .map(|(data, _)| data)
                    .ok_or(InteropError::MissingEvaluatedNode { node })
            };
            let qkv = read(*qkv_mixed)?;
            let invalid = InteropError::SpeculativeStateShape {
                layer,
                positions: self.positions,
                state_roots: per_position_state_out.len(),
                qkv_elements: qkv.len(),
            };
            if self.positions == 0
                || !(1..=self.positions).contains(&self.delivered)
                || per_position_state_out.len() != self.positions
                || !qkv.len().is_multiple_of(self.positions)
            {
                return Err(invalid);
            }
            cache.advance_conv_history(
                &qkv[..self.delivered * (qkv.len() / self.positions)],
                *conv_history_len,
            );
            if let Some(stage) = stage_conv_input
                && *stage_history_len != 0
            {
                let data = read(*stage)?;
                let Some(rows) = data.get(..self.delivered.saturating_mul(*stage_history_row))
                else {
                    return Err(invalid);
                };
                cache.advance_stage_history(rows, *stage_history_len);
            }
            if commit_placed(layer, self.delivered - 1).ok_or(invalid)? {
                continue;
            }
            let node = per_position_state_out[self.delivered - 1];
            cache.state = eval
                .take_host(node)
                .ok_or(InteropError::MissingEvaluatedNode { node })?;
        }
        Ok(())
    }
}

/// The request-level `draft_n`/`draft_n_accepted` event: llama-server's own
/// per-request field names (`tools/server/server-common.cpp:96-101`'s
/// `if (n_draft_tokens > 0) { base["draft_n"] = ...; }`) plus each
/// proposer family's drafted/accepted split. `request` is one request's own
/// counts ([`SpeculativeDecodeStats::since`]); a request that drafted nothing
/// emits nothing, matching llama-server's gate. Every public `generate*`
/// funnels through [`LoadedModel::drive_serving_loop`], which calls this
/// once on success.
fn host_timing_mark(label: &str) {
    if std::env::var_os("PROXIMA_CUDA_HOST_TIMING").is_none() {
        return;
    }
    let micros = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_micros());
    eprintln!("cuda_host_timing: mark={label} unix_us={micros}");
}

fn emit_request_speculative_stats(request: &SpeculativeDecodeStats) {
    if request.drafted_total == 0 {
        return;
    }
    info!(
        draft_n = request.drafted_total,
        draft_n_accepted = request.accepted_total,
        ngram_simple_drafted = request.per_type[0].drafted,
        ngram_simple_accepted = request.per_type[0].accepted,
        ngram_map_k_drafted = request.per_type[1].drafted,
        ngram_map_k_accepted = request.per_type[1].accepted,
        ngram_map_k4v_drafted = request.per_type[2].drafted,
        ngram_map_k4v_accepted = request.per_type[2].accepted,
        ngram_mod_drafted = request.per_type[3].drafted,
        ngram_mod_accepted = request.per_type[3].accepted,
        ngram_cache_drafted = request.per_type[4].drafted,
        ngram_cache_accepted = request.per_type[4].accepted,
        draft_simple_drafted = request.draft_simple.drafted,
        draft_simple_accepted = request.draft_simple.accepted,
        draft_mtp_drafted = request.draft_mtp.drafted,
        draft_mtp_accepted = request.draft_mtp.accepted,
        mtp_bytes_drafted = request.mtp_bytes.drafted,
        mtp_bytes_accepted = request.mtp_bytes.accepted,
        "draft_n_accepted: request-level speculative decode draft/accept totals"
    );
}

/// Measurement-only edge switch: mirrors `ServingConfig`'s three fusion
/// bools into the process env vars `proxima_tensor::bind::bind_with_fusion`
/// already reads (`PROXIMA_DISABLE_CACHED_ATTENTION_FUSION` pre-existing;
/// `PROXIMA_DISABLE_GATED_DELTA_NET_FUSION`/`PROXIMA_DISABLE_MOE_TOPK_FUSION`
/// new), so a caller can flip a compiled-in fusion off per invocation
/// through `ServingConfig` rather than only via process env directly.
#[cfg(feature = "std")]
fn apply_fusion_env_switches(serving_config: &ServingConfig) {
    set_fusion_disable_env_var(
        "PROXIMA_DISABLE_CACHED_ATTENTION_FUSION",
        !serving_config.cached_attention_fusion,
    );
    set_fusion_disable_env_var(
        "PROXIMA_DISABLE_GATED_DELTA_NET_FUSION",
        !serving_config.gated_delta_net_fusion,
    );
    set_fusion_disable_env_var(
        "PROXIMA_DISABLE_MOE_TOPK_FUSION",
        !serving_config.moe_topk_fusion,
    );
}

#[cfg(feature = "std")]
fn set_fusion_disable_env_var(name: &str, disable: bool) {
    // single-threaded CLI/bench call sites only; no concurrent env reader.
    unsafe {
        if disable {
            std::env::set_var(name, "1");
        } else {
            std::env::remove_var(name);
        }
    }
}

/// `fnv1a64` of `logits`' raw bit patterns -- lets a fused plan and an unfused
/// plan be compared step-for-step on the same prompt without diffing the
/// full f32 buffer by hand.
///
/// `None` for an empty slice: the greedy device-token path leaves the logits on
/// the device, and the fold over zero bytes is the FNV offset basis, which says
/// nothing about the step.
#[cfg(feature = "gpu")]
fn logits_bits_hash(logits: &[f32]) -> Option<u64> {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    if logits.is_empty() {
        return None;
    }
    Some(
        logits
            .iter()
            .flat_map(|value| value.to_bits().to_le_bytes())
            .fold(OFFSET_BASIS, |hash, byte| {
                (hash ^ u64::from(byte)).wrapping_mul(PRIME)
            }),
    )
}

#[cfg(all(test, feature = "gpu"))]
mod logits_hash_tests {
    use super::logits_bits_hash;

    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;

    #[test]
    fn logits_hash_of_real_logits_is_not_the_offset_basis() {
        let logits = [0.5_f32, 11.25, -3.0, 10.75, 2.0];
        let hash = logits_bits_hash(&logits).expect("non-empty logits hash");
        assert_ne!(hash, OFFSET_BASIS);
    }

    #[test]
    fn logits_hash_differs_between_two_logit_vectors() {
        let first = [0.5_f32, 11.25, -3.0, 10.75, 2.0];
        let second = [0.5_f32, 11.25, -3.0, 10.75, 2.5];
        assert_ne!(logits_bits_hash(&first), logits_bits_hash(&second));
    }

    #[test]
    fn logits_hash_of_empty_logits_is_absent_not_the_offset_basis() {
        assert_eq!(logits_bits_hash(&[]), None);
    }
}

/// One-pass top-two scan: `(argmax_index, argmax_logit, second_index,
/// second_logit)`. The argmax follows `proxima_tokenizer::greedy_pick`'s exact
/// rule (ties keep the lowest index; a NaN is displaced by the next value),
/// so the reported argmax is the token greedy sampling picks. An exact tie
/// reports the later equal index as second. Empty input yields index 0 and
/// `NEG_INFINITY` for both logits, as the old `unwrap_or` scan did.
#[cfg(feature = "instrument")]
fn top_two(logits: &[f32]) -> (usize, f32, usize, f32) {
    let mut best: Option<(usize, f32)> = None;
    let mut second: Option<(usize, f32)> = None;
    for (index, &value) in logits.iter().enumerate() {
        match (best, second) {
            (Some((_, best_value)), _) if value <= best_value => {
                if !matches!(second, Some((_, second_value)) if value <= second_value) {
                    second = Some((index, value));
                }
            }
            _ => {
                second = best;
                best = Some((index, value));
            }
        }
    }
    let (best_index, best_logit) = best.unwrap_or((0, f32::NEG_INFINITY));
    let (second_index, second_logit) = second.unwrap_or((0, f32::NEG_INFINITY));
    (best_index, best_logit, second_index, second_logit)
}

#[cfg(all(test, feature = "instrument"))]
mod top_two_tests {
    use super::top_two;

    const VOCAB: usize = 201_088;

    #[test]
    fn top_two_strict_winner_reports_runner_up() {
        let logits = [0.5_f32, 11.25, -3.0, 10.75, 2.0];
        assert_eq!(top_two(&logits), (1, 11.25, 3, 10.75));
    }

    #[test]
    fn top_two_exact_tie_keeps_lowest_index_as_argmax() {
        let logits = [1.0_f32, 14.5, 3.0, 14.5, 14.5];
        let (best, best_logit, second, second_logit) = top_two(&logits);
        assert_eq!(best, 1);
        assert_eq!(best_logit, 14.5);
        assert_eq!(second, 3);
        assert_eq!(second_logit - best_logit, 0.0);
    }

    #[test]
    fn top_two_agrees_with_greedy_pick_on_nan_inputs() {
        let cases: [&[f32]; 4] = [
            &[f32::NAN, 2.0, 1.0],
            &[1.0, f32::NAN, 2.0],
            &[3.0, 2.0, f32::NAN],
            &[f32::NAN, f32::NAN],
        ];
        for logits in cases {
            let expected = proxima_tokenizer::greedy_pick(logits).map(|index| index as usize);
            assert_eq!(Some(top_two(logits).0), expected, "logits {logits:?}");
        }
    }

    #[test]
    fn top_two_empty_and_single_slices_use_neg_infinity() {
        assert_eq!(top_two(&[]), (0, f32::NEG_INFINITY, 0, f32::NEG_INFINITY));
        assert_eq!(top_two(&[4.5]), (0, 4.5, 0, f32::NEG_INFINITY));
    }

    #[test]
    fn top_two_finds_planted_pair_in_vocab_sized_slice() {
        let mut logits: Vec<f32> = (0..VOCAB)
            .map(|index| ((index % 977) as f32) * 0.01 - 6.0)
            .collect();
        logits[150_001] = 21.5;
        logits[7] = 21.25;
        assert_eq!(top_two(&logits), (150_001, 21.5, 7, 21.25));
    }
}

/// Resolves the `PROXIMA_PREFILL_ONE_EVALUATION`/`PROXIMA_PREFILL_SEQUENTIAL`
/// escape hatches (`ServingConfig::prefill_one_evaluation`'s own doc) into
/// the same effective mode for prompt-cache lookup and prefill execution.
/// Both overrides use presence, with sequential execution taking precedence.
pub(super) fn prefill_one_evaluation_requested(serving_config: &ServingConfig) -> bool {
    (serving_config.prefill_one_evaluation
        || std::env::var_os("PROXIMA_PREFILL_ONE_EVALUATION").is_some())
        && std::env::var_os("PROXIMA_PREFILL_SEQUENTIAL").is_none()
}

/// One step's own token selection, shared by the ordinary single-row decode
/// branch and speculative decode's verify batch
/// ([`LoadedModel::speculative_verify_program`]'s own doc): `token_override`'s
/// forced value at `step` when present, otherwise
/// [`proxima_tokenizer::sample_next_token`] over `logits_row` and the
/// `repeat_window`-sized tail of `token_history`. Both call sites feed this
/// the identical inputs a plain one-token-at-a-time decode step would have
/// at that `step` -- same override lookup, same recency window, same shared
/// `rng` draw in the same order -- so a speculative batch that accepts `n`
/// drafts consumes `rng` exactly `n` times, in exactly the order plain
/// decode would have. That is what makes speculative decode bit-identical to
/// plain decode for any [`SamplingConfig`], not only plain argmax.
pub(super) fn select_decoded_token(
    step: usize,
    logits_row: &[f32],
    token_history: &[u32],
    repeat_window: usize,
    token_override: Option<&[u32]>,
    sample_config: SamplingConfig,
    rng: &mut fastrand::Rng,
) -> Result<u32, InteropError> {
    match token_override.and_then(|forced| forced.get(step)) {
        Some(&forced_token) => Ok(forced_token),
        None => {
            let recent_window_start = token_history.len().saturating_sub(repeat_window);
            let recent_tokens = &token_history[recent_window_start..];
            sample_next_token(logits_row, recent_tokens, sample_config, rng)
                .ok_or(InteropError::EmptyLogits)
        }
    }
}

/// llama.cpp's `ignore_eos` as a logit bias of `-inf` on every id the vocab
/// marks end-of-generation (`common/common.cpp:1306-1318`), applied before any
/// selection so the pick is the best non-eog id. Borrows the row untouched
/// when nothing is suppressed; copies it (one vocab-sized row) only when the
/// serving config asked for `ignore_eos`.
pub(super) fn logits_without_suppressed<'row>(
    logits_row: &'row [f32],
    suppressed_ids: &[u32],
) -> Cow<'row, [f32]> {
    if suppressed_ids.is_empty() {
        return Cow::Borrowed(logits_row);
    }
    let mut masked = logits_row.to_vec();
    for &suppressed_id in suppressed_ids {
        if let Some(logit) = masked.get_mut(suppressed_id as usize) {
            *logit = f32::NEG_INFINITY;
        }
    }
    Cow::Owned(masked)
}

pub(super) fn suppressed_eog_ids(vocab: &Vocab, ignore_eos: bool) -> &[u32] {
    if ignore_eos {
        vocab.eog_token_ids()
    } else {
        &[]
    }
}

/// Resolves `PROXIMA_DISPATCH` (`serial`|`concurrent`, case-insensitive)
/// against `configured` (`ServingConfig::dispatch_type`'s own doc), read
/// exactly once at [`LoadedModel::generate_with_serving_config`]'s own entry
/// -- same one-call-site shape as [`prefill_one_evaluation_requested`]
/// immediately above. Unset keeps `configured` (today's `Serial` default for
/// the sliding-pattern family's MoE graph, `docs/model-interop/discipline.md` C3: `Concurrent`'s
/// `HazardTracker` schedule is proven only for the placed single-range
/// program, not the recurrent/MoE graph). An unrecognized value is a
/// misconfiguration surfaced as [`InteropError::InvalidDispatchTypeOverride`]
/// rather than a silent fallback to `configured`.
///
/// Distinct from `crate::test_support::dispatch_type_from_env`'s
/// `PROXIMA_DISPATCH`: that helper is test-harness-only (`pub(crate)`,
/// `panic!`s on an unrecognized value) and selects a bake-off `Plan`'s
/// dispatch type directly, never through `ServingConfig`. This function is
/// the production, non-panicking edge for the decode runtime config.
#[cfg(all(feature = "metal", target_os = "macos"))]
fn resolve_dispatch_type_override(
    configured: omega::metal::DispatchType,
) -> Result<omega::metal::DispatchType, InteropError> {
    match std::env::var("PROXIMA_DISPATCH") {
        Err(std::env::VarError::NotPresent) => Ok(configured),
        Ok(value) if value.eq_ignore_ascii_case("serial") => Ok(omega::metal::DispatchType::Serial),
        Ok(value) if value.eq_ignore_ascii_case("concurrent") => {
            Ok(omega::metal::DispatchType::Concurrent)
        }
        Ok(other) => Err(InteropError::InvalidDispatchTypeOverride { value: other }),
        Err(std::env::VarError::NotUnicode(raw)) => {
            Err(InteropError::InvalidDispatchTypeOverride {
                value: raw.to_string_lossy().into_owned(),
            })
        }
    }
}

/// Resolves `PROXIMA_WAVEFRONT` (`1`|`0`) against `configured`, read at the same
/// point as [`resolve_dispatch_type_override`]. Unset keeps `configured`; any
/// other value is [`InteropError::InvalidWavefrontOverride`], never a silent
/// fallback.
#[cfg(all(feature = "metal", target_os = "macos"))]
pub(super) fn resolve_wavefront_override(configured: bool) -> Result<bool, InteropError> {
    match std::env::var("PROXIMA_WAVEFRONT") {
        Err(std::env::VarError::NotPresent) => Ok(configured),
        Ok(value) if value == "1" => Ok(true),
        Ok(value) if value == "0" => Ok(false),
        Ok(other) => Err(InteropError::InvalidWavefrontOverride { value: other }),
        Err(std::env::VarError::NotUnicode(raw)) => Err(InteropError::InvalidWavefrontOverride {
            value: raw.to_string_lossy().into_owned(),
        }),
    }
}

impl<'file> LoadedModel<'file> {
    /// [`Self::generate_with_serving_config`] against
    /// [`supported_serving_config`] -- the reachable path every existing
    /// caller and test uses, unchanged: `gpu_layers: 0` always selects the
    /// CPU backend, so this runs exactly the forward it always has, on
    /// CPU, regardless of whether this build was compiled with the
    /// `metal` feature.
    pub(super) fn generate(
        &self,
        prompt: &str,
        max_tokens: usize,
    ) -> Result<(Vec<u32>, String, bool), InteropError> {
        self.generate_with_serving_config(
            prompt,
            max_tokens,
            supported_serving_config(
                0,
                #[cfg(all(feature = "metal", target_os = "macos"))]
                omega::MathMode::default(),
            ),
        )
    }

    /// Hands `visit` the program, symbols, output roots and weight blocks the CUDA serving
    /// decode loop binds for a step of `new_count` rows (`run_decode_loop_observed_seeded`):
    /// the row-cut program when a multi-row call has one, else the model's own, rewritten
    /// for separate device memory exactly as that loop does, at symbols
    /// `[new_count, kv, kv]` with `kv = kv_capacity.max(1)`, the roots
    /// `kv_padding_probe_roots` names, and the weights minus the hoisted tables
    /// (`push_weight_blocks`). Nothing is evaluated: a caller binds the graph with
    /// `omega::cuda_driver::probe_bound_graph`.
    ///
    /// # Errors
    /// The host-rows rewrite or a weight block cannot be built.
    #[cfg(feature = "cuda")]
    pub fn with_cuda_bind_inputs<Output>(
        &self,
        new_count: usize,
        kv_capacity: usize,
        visit: impl FnOnce(&[Op], &[u64], &[NodeId], &[(&str, QuantizedBlock<'_>)]) -> Output,
    ) -> Result<Output, InteropError> {
        let (program, logits_root, layer_roots) = match self
            .prefill_row_cut_program
            .as_ref()
            .filter(|_| new_count > 1)
        {
            Some((program, logits_root, layer_roots)) => (program, *logits_root, layer_roots),
            None => (&self.program, self.logits_root, &self.layer_roots),
        };
        let executes = Executes::BASE.with_memory(proxima_tensor::DeviceMemory::Separate);
        let rewrite = self.host_rewrite_for(&executes, program, new_count as u64)?;
        let (device_program, hoisted): (&[Op], &[Hoisted]) = match &rewrite {
            Some((device, _hash, hoisted)) => (device.as_slice(), hoisted.as_slice()),
            None => (program.as_slice(), &[]),
        };
        let mut named_blocks: Vec<(&str, QuantizedBlock)> = Vec::new();
        self.push_weight_blocks(&mut named_blocks, hoisted)?;
        let extent = kv_capacity.max(1) as u64;
        let outputs = kv_padding_probe_roots(logits_root, layer_roots);
        Ok(visit(
            device_program,
            &[new_count as u64, extent, extent],
            &outputs,
            &named_blocks,
        ))
    }

    /// This checkpoint's own static weight names -- `mark_resident`'s own
    /// caller-supplied classification (`BackendRuntime::evaluate`'s doc),
    /// bound once at [`Self::load`] time and never mutated again. Shared by
    /// every decode-loop variant that calls `mark_resident` and by `Drop`,
    /// which hands this SAME name set to
    /// `omega::backend::release_resident_names` so a dropped model evicts
    /// exactly the device buffers it caused and nothing another model's
    /// own names might collide with.
    pub(super) fn resident_names(&self) -> BTreeSet<&str> {
        self.resident_names_except(&[])
    }

    /// [`Self::resident_names`] minus the tables `hoisted` keeps on the host
    /// (`crate::host_rows`): a name never uploaded must not be marked resident.
    pub(super) fn resident_names_except(&self, hoisted: &[Hoisted]) -> BTreeSet<&str> {
        let mut names = self.all_weight_names();
        names.retain(|name| {
            !hoisted
                .iter()
                .any(|rows| host_rows::table_name(rows) == *name)
        });
        names
    }

    /// Pushes every bound weight as a named block except the tables
    /// `hoisted` keeps on the host. The one weight loop the decode paths
    /// share, so a hoisted table is skipped in exactly one place.
    pub(super) fn push_weight_blocks<'call>(
        &'call self,
        named_blocks: &mut Vec<(&'call str, QuantizedBlock<'call>)>,
        hoisted: &[Hoisted],
    ) -> Result<(), InteropError> {
        let kept = |name: &str| {
            !hoisted
                .iter()
                .any(|rows| host_rows::table_name(rows) == name)
        };
        let bindings = self.weights.iter_blocks();
        named_blocks.reserve(bindings.size_hint().0);
        for binding in bindings {
            let (name, block) = binding?;
            if !kept(name) {
                continue;
            }
            let block = match self.hobbit_low_stacks.get(name) {
                Some((low_bytes, low_kind)) => crate::bind::as_block(*low_kind, low_bytes).ok_or(
                    InteropError::UnsupportedCodec {
                        codec: crate::error::codec_name(*low_kind),
                    },
                )?,
                None => block,
            };
            named_blocks.push((name, block));
        }
        Ok(())
    }

    /// `program` rewritten for a separate-memory backend, with its recomputed
    /// hash and the producers that gather the hoisted rows; `None` when no
    /// table moves ([`host_rows::host_rows`]).
    fn host_rewrite_for(
        &self,
        executes: &Executes,
        program: &[Op],
        max_new_count: u64,
    ) -> Result<Option<HostRewrite>, InteropError> {
        Ok(
            host_rows::host_rows(program, executes, &self.weights, max_new_count,
                self.affine_rows.as_ref().map(|(name, _)| *name))?.map(|rows| {
                let hash = program_hash(&rows.device_program);
                (rows.device_program, hash, rows.hoisted)
            }),
        )
    }

    fn host_rows_unsupported(&self, reason: &str) -> InteropError {
        InteropError::PreGatherExecutionUnsupported {
            architecture: String::from(self.family()),
            reason: String::from(reason),
        }
    }

    /// Runs one hoisted producer on the CPU runtime: gathers this step's rows
    /// of the table from the host's own bytes, reading the producer's index
    /// leaf out of the step's `named_blocks` (the `ids` the device also reads).
    async fn evaluate_host_rows(
        &self,
        host: &mut BackendRuntime,
        hoisted: &Hoisted,
        symbols: &[u64],
        named_blocks: &[(&str, QuantizedBlock<'_>)],
        scratch: &mut Vec<proxima_numeric::decode::HostElement>,
        packed: &mut Vec<u8>,
    ) -> Result<Option<Evaluated>, InteropError> {
        let table = host_rows::table_name(hoisted);
        let ids_name = hoisted.producer.first().and_then(Op::name).ok_or_else(|| {
            self.host_rows_unsupported("the host producer has no named index leaf")
        })?;
        let ids_block = named_blocks
            .iter()
            .find(|(name, _)| *name == ids_name)
            .map(|(_, block)| *block)
            .ok_or_else(|| {
                self.host_rows_unsupported("the step feeds no block for the producer's index leaf")
            })?;
        if let Some((source, rows)) = &self.affine_rows && *source == table {
            use proxima_primitives::pipe::Pipe;
            let QuantizedBlock::Int32(ids) = ids_block else {
                return Err(self.host_rows_unsupported("expected integer indices"));
            };
            if hoisted.packed_row_shape(symbols, ids.len()) != Some(rows.dimensions()) {
                return Err(self.host_rows_unsupported("unsupported affine row map"));
            }
            let size = |width| ids.len().checked_mul(width)
                .ok_or_else(|| self.host_rows_unsupported("row size overflow"));
            packed.resize(size(rows.row_bytes())?, 0);
            scratch.resize(size(rows.dimensions().1)?, 0.0);
            let gather = rows.gather();
            let block = gather.call((ids, packed.as_mut_slice())).await?;
            let unsupported = || self.host_rows_unsupported("expected packed affine rows");
            block.dequantize(block.packed_bytes().ok_or_else(unsupported)?, scratch)
                .ok_or_else(unsupported)?
                .map_err(|_| self.host_rows_unsupported("could not decode affine rows"))?;
            if !hoisted.finish_packed_rows(scratch) {
                return Err(self.host_rows_unsupported("unsupported gathered scalar layout"));
            }
            return Ok(None);
        }
        let table_block = host_rows::weight_block(&self.weights, table)?
            .ok_or_else(|| self.host_rows_unsupported("a hoisted table is not a bound weight"))?;
        if hoisted.try_packed_rows(symbols, ids_block, table_block, scratch)? {
            return Ok(None);
        }
        host.evaluate_segment(
            &hoisted.producer,
            symbols,
            &[(ids_name, ids_block), (table, table_block)],
            &[hoisted.output],
            &BTreeSet::new(),
            None,
        ).map(Some)
    }

    /// Every bound weight name, hoisted or not.
    fn all_weight_names(&self) -> BTreeSet<&str> {
        self.weights.names()
    }

    /// This checkpoint's own declared KV/SSM cache leaf names, derived from
    /// the compiled program's `Op::Input` set, plus each layer's own pad-row
    /// widths -- the SINGLE source of truth both
    /// [`Self::run_decode_loop_observed_seeded`] and
    /// [`Self::forward_node_values_on_backend`] read to learn which leaf
    /// names a step must feed. Before this method existed, the decode loop
    /// derived these from the program (correct) while the one-shot forward
    /// path hard-coded `kv_cache.{layer}.{k_even,k_odd,v}` (wrong for any
    /// architecture, such as a partial-rotary attention layer, whose cache
    /// leaves are named differently). Never trusts
    /// `self.layer_roots[layer]`'s own hand-kept discriminant over what the
    /// program actually declared (`DeclaredCacheKind`'s own doc).
    ///
    /// # Errors
    ///
    /// [`InteropError::LayerCacheKindMismatch`] when a layer's declared
    /// program leaves disagree with `self.layer_roots`' own tag for it.
    /// `self`, checked against [`Self::declared_layer_cache_names_and_widths`]
    /// and discarded if that check errors -- every production
    /// [`Self::load`]/[`Self::load_with_descriptor`]/[`Self::load_from_safetensors`]
    /// construction site runs through this before it ever reaches the
    /// decode loop, so a layer whose `layer_roots` say it is stateful but
    /// whose program bakes that state as constants fails here, at load,
    /// instead of silently decoding from zero state
    /// ([`InteropError::LayerCacheLeavesMissing`]'s own doc).
    pub(super) fn validated(mut self) -> Result<Self, InteropError> {
        self.cache_layout = self.declared_layer_cache_names_and_widths()?;
        Ok(self)
    }

    /// All production constructors validate before exposing the model. Only
    /// the cache contents vary across requests, never the graph leaf layout.
    pub(super) fn layer_cache_layout(&self) -> (&[LayerCacheNames], &[LayerPadRowWidths]) {
        (&self.cache_layout.0, &self.cache_layout.1)
    }

    pub(super) fn declared_layer_cache_names_and_widths(
        &self,
    ) -> Result<LayerCacheLayout, InteropError> {
        let program_input_names: BTreeSet<&str> = self
            .program
            .iter()
            .filter_map(|op| match op {
                Op::Input {
                    name: Some(name), ..
                } => Some(name.as_str()),
                _ => None,
            })
            .collect();
        // Stays FULL LENGTH, one entry per `self.layer_roots` index --
        // [`LayerCacheRoots`]'s own doc: the decode loop's growth step
        // (`LoadedModel::run_decode_loop_observed_seeded`'s own
        // `active_layer_roots.iter().enumerate()` / `layer_caches[layer]`)
        // indexes `layer_caches` by the REAL architecture layer number, in
        // lockstep with `self.layer_roots` -- filtering a shared-KV layer
        // out of this vec would desync every later layer's index. A
        // shared-KV layer's own `DeclaredCacheKind::SharedFromLayer` entry
        // carries no leaf names and costs nothing at fill/grow time
        // ([`LayerCacheNames::SharedFromLayer`]'s own doc).
        let mut layer_cache_kinds: Vec<DeclaredCacheKind> =
            Vec::with_capacity(self.layer_roots.len());
        let mut stage_histories: Vec<Option<String>> =
            Vec::with_capacity(self.layer_roots.len());
        for (layer, roots) in self.layer_roots.iter().enumerate() {
            let bound = bound_cache_kind(roots);
            let declared = declared_cache_kind(&program_input_names, layer);
            stage_histories.push(stage_history_leaf(&program_input_names, roots, layer)?);
            match (bound, declared) {
                (DeclaredCacheKind::SharedFromLayer, None) => {
                    // by design: this layer reads a donor layer's own
                    // already-declared leaves in-graph, never its own.
                    layer_cache_kinds.push(DeclaredCacheKind::SharedFromLayer);
                }
                (_, None) => {
                    return Err(InteropError::LayerCacheLeavesMissing {
                        layer,
                        kind: bound.label(),
                        expected: bound.expected_leaf_templates(),
                    });
                }
                (_, Some(declared)) if declared != bound => {
                    return Err(InteropError::LayerCacheKindMismatch {
                        layer,
                        declared: declared.label(),
                        bound: bound.label(),
                    });
                }
                (_, Some(declared)) => layer_cache_kinds.push(declared),
            }
        }
        let cache_names: Vec<LayerCacheNames> = layer_cache_kinds
            .iter()
            .enumerate()
            .map(|(layer, kind)| match kind {
                DeclaredCacheKind::Attention => LayerCacheNames::Attention {
                    k_even: alloc::format!("kv_cache.{layer}.k_even"),
                    k_odd: alloc::format!("kv_cache.{layer}.k_odd"),
                    v: alloc::format!("kv_cache.{layer}.v"),
                },
                DeclaredCacheKind::DenseAttention => LayerCacheNames::DenseAttention {
                    k_first: alloc::format!("kv_cache.{layer}.k_first"),
                    k_second: alloc::format!("kv_cache.{layer}.k_second"),
                    k_pass: alloc::format!("kv_cache.{layer}.k_pass"),
                    v: alloc::format!("kv_cache.{layer}.v"),
                },
                DeclaredCacheKind::ShortConv => LayerCacheNames::ShortConv {
                    history: alloc::format!("shortconv_cache.{layer}.history"),
                    roll_indices: alloc::format!("shortconv_cache.{layer}.roll_indices"),
                },
                DeclaredCacheKind::Ssm => LayerCacheNames::Ssm {
                    conv_history: alloc::format!("ssm_cache.{layer}.conv_history"),
                    state: alloc::format!("ssm_cache.{layer}.state"),
                    stage_history: stage_histories[layer].clone(),
                },
                DeclaredCacheKind::SharedFromLayer => LayerCacheNames::SharedFromLayer,
            })
            .collect();
        let layer_row_widths: Vec<LayerPadRowWidths> = cache_names
            .iter()
            .map(|names| layer_pad_row_widths(&self.program, names))
            .collect();
        Ok((cache_names, layer_row_widths))
    }

    /// A fresh, empty [`LayerCacheState`] per layer, shaped off
    /// [`Self::declared_layer_cache_names_and_widths`]'s own `cache_names`/
    /// `layer_row_widths` pair -- the decode loop's own prefill-step state
    /// (absent a `seed`) and [`Self::forward_node_values_on_backend`]'s own
    /// always-fresh state (every one-shot forward starts from an empty
    /// cache, that method's own doc), unified so neither caller hand-picks
    /// which [`LayerCacheState`] variant a layer gets, or how big it starts,
    /// independently of what
    /// [`declared_layer_cache_names_and_widths`](Self::declared_layer_cache_names_and_widths)
    /// already decided. `layer_row_widths` (not
    /// [`crate::lowering::step_state`]) is the `Ssm` arm's
    /// own size source -- see [`cache_leaf_total_elements`]'s own doc for
    /// why: a family whose `step_state` is `None` still declares its
    /// `ssm_cache.{layer}.*` leaves as `Op::Input` ops, so the program
    /// itself, not a per-family hook, is what every layer's initial
    /// cache is sized from.
    pub(super) fn fresh_layer_caches(
        &self,
        formats: &KvFormats,
        cache_names: &[LayerCacheNames],
        layer_row_widths: &[LayerPadRowWidths],
        positions_needed: usize,
        draft_slack: usize,
    ) -> Result<Vec<LayerCacheState>, InteropError> {
        cache_names
            .iter()
            .zip(layer_row_widths)
            .enumerate()
            .map(|(layer, (names, widths))| match (names, widths) {
                (
                    LayerCacheNames::Attention { k_even, .. },
                    LayerPadRowWidths::Attention {
                        even_odd_row,
                        v_row,
                    },
                ) => self
                    .attention_layer_cache(
                        formats,
                        layer,
                        AttentionCacheRows {
                            k_even_name: k_even,
                            even_odd_row: *even_odd_row,
                            v_row: *v_row,
                        },
                        positions_needed,
                        draft_slack,
                    )
                    .map(LayerCacheState::Attention),
                (LayerCacheNames::Attention { .. }, _) => {
                    LayerCache::new(formats).map(LayerCacheState::Attention)
                }
                (LayerCacheNames::DenseAttention { .. }, _) => {
                    DenseAttentionCache::new(formats).map(LayerCacheState::DenseAttention)
                }
                (
                    LayerCacheNames::ShortConv { history, .. },
                    LayerPadRowWidths::ShortConv {
                        history_len,
                        roll_indices_len,
                    },
                ) => {
                    #[cfg(feature = "instrument")]
                    debug!(
                        history_name = %history,
                        history_len = *history_len,
                        roll_indices_len = *roll_indices_len,
                        "shortconv cache seeded at its program-declared shape"
                    );
                    #[cfg(not(feature = "instrument"))]
                    let _ = history;
                    Ok(LayerCacheState::ShortConv(ShortConvLayerCache::new(
                        *history_len,
                        *roll_indices_len,
                    )))
                }
                (
                    LayerCacheNames::Ssm {
                        conv_history,
                        state,
                        stage_history,
                    },
                    LayerPadRowWidths::Ssm {
                        conv_history_len,
                        state_len,
                        stage_history_len,
                        ..
                    },
                ) => {
                    #[cfg(feature = "instrument")]
                    debug!(
                        conv_history_name = %conv_history,
                        state_name = %state,
                        stage_history_name = ?stage_history,
                        conv_history_len = *conv_history_len,
                        state_len = *state_len,
                        stage_history_len = *stage_history_len,
                        "ssm cache seeded at its program-declared shape"
                    );
                    #[cfg(not(feature = "instrument"))]
                    let _ = (conv_history, state, stage_history);
                    Ok(LayerCacheState::Ssm(SsmLayerCache::new(
                        *conv_history_len,
                        *state_len,
                        *stage_history_len,
                    )))
                }
                (LayerCacheNames::SharedFromLayer, LayerPadRowWidths::SharedFromLayer) => {
                    Ok(LayerCacheState::SharedFromLayer)
                }
                _ => unreachable!(
                    "cache_names/layer_row_widths built from the same layer_roots, in lockstep"
                ),
            })
            .collect()
    }

    /// One attention layer's cache: a ring when the program bounds this
    /// layer's `kv_cache.{layer}.*` leaves by the sliding slot
    /// ([`proxima_tensor::spec::SLIDING_KV_SYMBOL`]), a growing cache
    /// otherwise. The program decides whether; [`Self::kv_layers`]' window
    /// (the checkpoint's own `attention.sliding_window`) decides how wide, and
    /// [`crate::memory_fit`] prices the same window, so what is allocated is
    /// what is budgeted.
    ///
    /// # Errors
    ///
    /// [`InteropError::SlidingRingWindowMissing`] when the program declares a
    /// ring leaf for a layer the checkpoint gives no window.
    fn attention_layer_cache(
        &self,
        formats: &KvFormats,
        layer: usize,
        rows: AttentionCacheRows<'_>,
        positions_needed: usize,
        draft_slack: usize,
    ) -> Result<LayerCache, InteropError> {
        let bound_slot = cache_leaf_bound_slot(&self.program, rows.k_even_name);
        if bound_slot != Some(proxima_tensor::spec::SLIDING_KV_SYMBOL) {
            return LayerCache::new(formats);
        }
        let window = self
            .kv_layers
            .get(layer)
            .and_then(|(_, _, window)| *window)
            .ok_or(InteropError::SlidingRingWindowMissing { layer })?;
        attention_cache(
            formats,
            Some(window as usize),
            draft_slack,
            rows.even_odd_row,
            rows.v_row,
            self.ring_write_offset,
            positions_needed,
        )
    }

    /// Pushes one step's position/RoPE inputs, `cached_len`/`lm_head_row`
    /// scalars, [`sliding_rope_inputs`]' per-step leaves, and
    /// every KV/SSM cache leaf ([`push_kv_named_blocks`]) into `named_blocks`
    /// -- the ONE assembly both
    /// [`Self::run_decode_loop_observed_seeded`] and
    /// [`Self::forward_node_values_on_backend`] call, so the
    /// sliding-rope leaves and the cache leaf names are fed identically whether the caller is decoding
    /// token-by-token or tapping one interior node from a single forward
    /// pass. `position_inputs`/`cached_len_scalar`/`lm_head_row_scalar` are
    /// owned by the CALLER (not this method) so the `QuantizedBlock`s this
    /// method pushes can borrow them for `named_blocks`' own `'call`
    /// lifetime without a self-referential return type. Returns the
    /// [`bind_symbols`] result (this step's own `Extent::Symbolic` binding)
    /// rather than leaving the caller to re-borrow `step_input_scratch`
    /// afterward -- `named_blocks` already holds borrows into it once this
    /// method returns, so a second, independent borrow to compute symbols
    /// would conflict with the one `named_blocks` is holding.
    ///
    /// # Errors
    ///
    /// [`InteropError::UnknownStepInput`] if [`sliding_rope_inputs`]
    /// names a leaf this checkpoint's program never declared, plus whatever
    /// [`push_kv_named_blocks`]/[`bind_symbols`] can fail with.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn push_step_named_blocks<'call>(
        &'call self,
        position_inputs: &'call PositionInputs,
        cached_len_scalar: &'call [f32; 1],
        sliding_len_scalar: &'call [f32; 1],
        lm_head_row_scalar: &'call [f32; 1],
        new_start: usize,
        new_count: usize,
        cache_names: &'call [LayerCacheNames],
        layer_caches: &'call mut [LayerCacheState],
        layer_row_widths: &[LayerPadRowWidths],
        kv_bound_extent: usize,
        kv_pad_scratch: &'call mut [KvPadScratch],
        dense_attention_pad_scratch: &'call mut [DenseAttentionPadScratch],
        step_input_scratch: &'call mut Vec<StepInput>,
        token_history: &[u32],
        draft: &[u32],
        ple_rows_scratch: &'call mut Vec<i32>,
        needs_ple_rows: bool,
        device_resident: &[bool],
        device_codec: (Option<Codec>, Option<Codec>),
        named_blocks: &mut Vec<(&'call str, QuantizedBlock<'call>)>,
        single_position_step: bool,
        index: Option<&'call super::pooled_cache::IndexBatch>,
    ) -> Result<crate::lowering::StepSymbols, InteropError> {
        named_blocks.push((
            "ids",
            QuantizedBlock::Int32(position_inputs.ids_i32.as_slice()),
        ));
        if needs_ple_rows {
            let hashed =
                self.ple_rows
                    .as_ref()
                    .ok_or_else(|| InteropError::MissingMetadataKey {
                        key: alloc::format!("{}.ple.ngram_size", self.architecture.family),
                    })?;
            hashed.rows(
                token_history,
                draft,
                new_start..new_start + new_count,
                ple_rows_scratch,
            )?;
            named_blocks.push((
                "ple_rows",
                QuantizedBlock::Int32(ple_rows_scratch.as_slice()),
            ));
        }
        named_blocks.push((
            "eps",
            QuantizedBlock::Float32(position_inputs.epsilon.as_slice()),
        ));
        named_blocks.push((
            "rope_cos",
            QuantizedBlock::Float32(position_inputs.cos.as_slice()),
        ));
        named_blocks.push((
            "rope_sin",
            QuantizedBlock::Float32(position_inputs.sin.as_slice()),
        ));
        named_blocks.push((
            "cached_len",
            QuantizedBlock::Float32(cached_len_scalar.as_slice()),
        ));
        named_blocks.push((
            "lm_head_row",
            QuantizedBlock::Float32(lm_head_row_scalar.as_slice()),
        ));

        // This scratch belongs to a single generation. Only the positions
        // change after the first step has validated both graph inputs.
        let mut validate_inputs = true;
        if let (Some(rope), [cos, sin]) =
            (self.architecture.sliding_rope, step_input_scratch.as_mut_slice())
        {
            validate_inputs = false;
            crate::sliding_pattern::program::fill_sliding_rope_rows(
                new_start..new_start + new_count,
                rope.freq_base,
                rope.dimension_count,
                &mut cos.values,
                &mut sin.values,
            );
        } else {
            step_input_scratch.clear();
            sliding_rope_inputs(&self.architecture, new_start, new_count, step_input_scratch);
        }
        for step_input in step_input_scratch.iter() {
            if validate_inputs && !self
                .program
                .iter()
                .any(|op| op.name() == Some(step_input.name))
            {
                return Err(InteropError::UnknownStepInput {
                    name: String::from(step_input.name),
                });
            }
            named_blocks.push(step_input.as_named_block());
        }
        use crate::lowering::{StepSymbols, symbols};
        let mut symbols = if (!single_position_step || new_count == 1)
            && step_input_scratch.iter().all(|input| input.symbol.is_none())
        {
            StepSymbols::Reserved(symbols::reserved(new_count, kv_bound_extent))
        } else {
            StepSymbols::Extended(bind_symbols(
                new_count,
                kv_bound_extent,
                step_input_scratch,
                single_position_step,
            )?)
        };
        if let Some(ring) = sliding_ring_geometry(layer_caches) {
            named_blocks.push((
                proxima_tensor::spec::SLIDING_CACHED_LEN_INPUT,
                QuantizedBlock::Float32(sliding_len_scalar.as_slice()),
            ));
            symbols[usize::from(crate::lowering::symbols::SLIDING_KV_BOUND)] =
                ring.bound_extent(kv_bound_extent) as u64;
        }

        push_kv_named_blocks(
            cache_names,
            layer_caches,
            layer_row_widths,
            KvStep {
                cached_len: new_start,
                bound_extent: kv_bound_extent,
                device_resident,
                device_codec,
            },
            kv_pad_scratch,
            dense_attention_pad_scratch,
            index,
            named_blocks,
        )?;
        Ok(symbols)
    }

    /// Pages `bytes` in as expert `expert`'s new weight for layer `layer` --
    /// a thin forward onto [`crate::expert_slab::ExpertSlab::page_expert`],
    /// the primitive this method composes (P2 teaching surface: read that
    /// method's own doc for the aliasing/ownership contract this call
    /// changes). `layer` is the `crate::bind::build_expert_slab` SITE
    /// index (one slot per `blk.{n}.{ffn_gate,ffn_up,ffn_down}_exps.weight`
    /// tensor this checkpoint's own forward program bound, in that order),
    /// not necessarily the checkpoint's transformer layer number when more
    /// than one projection is routed per layer.
    ///
    /// # Errors
    /// [`InteropError::ExpertSwapDuringStep`] if called while a decode step
    /// is running; [`InteropError::ExpertSlabIndexOutOfRange`] if `layer` or
    /// `expert` is out of range for this checkpoint's slab.
    pub fn page_expert(
        &self,
        layer: usize,
        expert: usize,
        codec: crate::bind::Codec,
        bytes: &[u8],
        out_dim: u32,
        in_dim: u32,
    ) -> Result<u64, InteropError> {
        self.expert_slab
            .lock()
            .page_expert(layer, expert, codec, bytes, out_dim, in_dim)
    }

    /// Pages a HOBBIT high-precision expert from one range of a live mmap,
    /// without copying its payload into a `Vec<u8>`. This composes
    /// [`crate::expert_slab::ExpertSlab::page_expert_mapped`]; that method
    /// retains the [`Arc<Mmap>`] through every per-step
    /// [`proxima_tensor::cpu::ExpertSource`] snapshot, so callers may drop
    /// their own mapping handle after this returns.
    ///
    /// `layer` is the same gathered-reduce site index as [`Self::page_expert`],
    /// while `range` selects exactly one encoded expert inside the source
    /// mapping. The slab's [`crate::expert_slab::ExpertSlab::memory`] report
    /// records this range as `mapped_bytes` and leaves `owned_bytes` unchanged.
    ///
    /// # Errors
    /// [`InteropError::ExpertMappedRangeOutOfBounds`] when `range` falls
    /// outside `mapping`, plus the same step/index errors as
    /// [`Self::page_expert`].
    pub fn page_expert_mapped(
        &self,
        layer: usize,
        expert: usize,
        codec: crate::bind::Codec,
        mapping: Arc<Mmap>,
        range: Range<usize>,
        dims: crate::expert_slab::WeightDims,
    ) -> Result<u64, InteropError> {
        self.expert_slab
            .lock()
            .page_expert_mapped(layer, expert, codec, mapping, range, dims)
    }

    /// Attaches HOBBIT's mmap-backed low-codec expert store to this model.
    ///
    /// The mapping is parsed and indexed once, then every gate/up/down expert
    /// entry is replaced by its low-codec mapped view. The original checkpoint
    /// offsets retained by the sidecar become the high-codec promotion source.
    /// No expert payload is copied or heap-allocated by this operation.
    pub fn attach_expert_sidecar(&mut self, mapping: Arc<Mmap>) -> Result<(), InteropError> {
        #[cfg(unix)]
        mapping.advise(Advice::Random)?;
        let sidecar = crate::expert_sidecar::MappedExpertSidecar::new(mapping)?;
        self.attach_indexed_expert_sidecar(sidecar)
    }

    /// Attaches a mmap-backed sidecar and retains a checkpoint file for
    /// bounded high-codec reads during Metal expert staging.
    pub fn attach_expert_sidecar_with_checkpoint_file(
        &mut self,
        mapping: Arc<Mmap>,
        checkpoint_file: File,
    ) -> Result<(), InteropError> {
        #[cfg(unix)]
        mapping.advise(Advice::Random)?;
        let sidecar = crate::expert_sidecar::MappedExpertSidecar::new(mapping)?
            .with_checkpoint_file(checkpoint_file);
        self.attach_indexed_expert_sidecar(sidecar)
    }

    /// Attaches a sidecar that preads only the expert ranges selected per layer.
    pub fn attach_expert_sidecar_file(&mut self, file: File) -> Result<(), InteropError> {
        let sidecar = crate::expert_sidecar::MappedExpertSidecar::from_file(file)?;
        self.attach_indexed_expert_sidecar(sidecar)
    }

    /// Attaches a pread sidecar and a checkpoint file for bounded high-codec
    /// reads during Metal expert staging.
    pub fn attach_expert_sidecar_file_with_checkpoint_file(
        &mut self,
        sidecar_file: File,
        checkpoint_file: File,
    ) -> Result<(), InteropError> {
        let sidecar = crate::expert_sidecar::MappedExpertSidecar::from_file(sidecar_file)?
            .with_checkpoint_file(checkpoint_file);
        self.attach_indexed_expert_sidecar(sidecar)
    }

    pub(super) fn attach_indexed_expert_sidecar(
        &mut self,
        sidecar: crate::expert_sidecar::MappedExpertSidecar,
    ) -> Result<(), InteropError> {
        if !self.has_experts {
            return Err(InteropError::PreGatherExecutionUnsupported {
                architecture: self.architecture.family.clone(),
                reason: String::from("expert sidecars require a routed-expert graph"),
            });
        }
        sidecar.install_low_copies(
            &mut self.expert_slab.lock(),
            self.architecture.block_count as usize,
            self.architecture.expert_count as usize,
        )?;
        {
            let owned_bytes = self
                .weights
                .owned
                .iter()
                .map(|(_, values)| values.len() * core::mem::size_of::<f32>())
                .sum::<usize>();
            let packed_bytes = self
                .weights
                .packed
                .iter()
                .map(|(_, block)| block.packed_bytes().map_or(0, <[u8]>::len))
                .sum::<usize>();
            let packed_owned_bytes = self
                .weights
                .packed_owned
                .iter()
                .map(|(_, bytes, _)| bytes.len())
                .sum::<usize>();
            let slab_memory = self.expert_slab.lock().memory();
            debug!(
                checkpoint_bytes = self.checkpoint_bytes,
                owned_bytes = owned_bytes as u64,
                packed_bytes = packed_bytes as u64,
                packed_owned_bytes = packed_owned_bytes as u64,
                sidecar_mapped_bytes = slab_memory.mapped_bytes,
                sidecar_owned_bytes = slab_memory.owned_bytes,
                sidecar_descriptors = sidecar.descriptor_count(),
                "moe_memory_owners"
            );
        }
        // The whole-checkpoint Metal buffer is a convenient zero-copy fast
        // path for ordinary GGUF serving, but it makes the driver account for
        // the entire mmap even when HOBBIT substitutes every expert.  Once a
        // sidecar owns the expert bytes, drop that device-wide mapping so the
        // remaining tensors bind independently and the residency budget is
        // reflected by actual device buffers.
        #[cfg(all(feature = "metal", target_os = "macos"))]
        {
            sidecar.discard_checkpoint_expert_pages(self.checkpoint_mapping)?;
            #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
            proxima_primitives::driver::block_on(self.serving.lock())
                .unregister_checkpoint_mapping(self.checkpoint_mapping);
            #[cfg(not(all(feature = "metal-output-placement", target_os = "macos")))]
            omega::backend::unregister_checkpoint_mapping(self.checkpoint_mapping);
        }
        if let Some(residency) = &self.residency {
            residency.register_sidecar(Arc::clone(sidecar.mapping()), monotonic_now());
        }
        self.expert_sidecar = Some(sidecar);
        #[cfg(all(feature = "cuda", not(all(feature = "metal-output-placement", target_os = "macos"))))]
        self.cuda_resident.clear();
        self.clear_prompt_cache();
        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
        {
            // resident decode plans were built against the whole-checkpoint
            // mapping unregistered just above
            proxima_primitives::driver::block_on(self.serving.lock()).clear_plans();
        }
        Ok(())
    }

    /// Number of sidecar expert-projection records owned by this model.
    #[must_use]
    pub fn expert_sidecar_descriptor_count(&self) -> usize {
        self.expert_sidecar.as_ref().map_or(
            0,
            crate::expert_sidecar::MappedExpertSidecar::descriptor_count,
        )
    }

    /// Applies one DynaExq/HOBBIT resident-set transition between decode
    /// steps.  The caller owns the policy and the high-precision source; this
    /// method only joins that policy to this model's slab, which is the table
    /// the next decode step snapshots as [`ExpertSource`] entries.  Keeping
    /// the page callback generic preserves the zero-allocation boundary and
    /// lets a caller return bytes from an mmap or LSM segment without a
    /// trait-object allocation.
    ///
    /// The method deliberately does not apply actions while a step is active:
    /// `ExpertSlab` returns its typed boundary error, preventing a policy
    /// update from invalidating the borrowed sources of the current step.
    pub fn apply_expert_residency<Page>(
        &self,
        policy: &mut crate::residency::ExpertResidency,
        page: Page,
    ) -> Result<(), InteropError>
    where
        Page: FnMut(
            crate::residency::ExpertAddress,
        ) -> Result<crate::residency::ExpertPage<'file>, InteropError>,
    {
        let mut slab = self.expert_slab.lock();
        policy.apply_at_boundary(&mut slab, page)
    }

    /// Applies the DynaExq actions staged by `reconcile` to the attached HOBBIT sidecar.
    /// A page promotes all three projections from their original checkpoint
    /// ranges; an eviction restores all three low-codec mapped ranges.
    pub fn apply_attached_expert_residency(
        &self,
        policy: &mut crate::residency::ExpertResidency,
    ) -> Result<(), InteropError> {
        let sidecar = self.expert_sidecar.as_ref().ok_or_else(|| {
            InteropError::PreGatherExecutionUnsupported {
                architecture: String::from(self.family()),
                reason: String::from("no expert sidecar is attached"),
            }
        })?;
        let mut slab = self.expert_slab.lock();
        policy.apply_actions_at_boundary(&mut slab, |slab, action| {
            sidecar.apply_action(slab, self.checkpoint_mapping, action)
        })
    }

    pub(super) fn reconcile_attached_moe_residency(
        &self,
        policy: &mut crate::residency::ExpertResidency,
    ) -> Result<(), InteropError> {
        policy.reconcile();
        self.apply_attached_expert_residency(policy)
    }

    /// Runs the explicit router -> residency -> gather protocol for a
    /// recurrent-routed runtime integration.  The current forward graph exposes the
    /// router and routed gather as one graph evaluation, so this seam accepts
    /// a caller-owned router prepass and source transition rather than
    /// pretending that the existing graph has been partitioned.  A caller
    /// that has not built that prepass gets a typed error from its router
    /// callback; the gather callback is never invoked before the boundary.
    ///
    /// The callbacks are consuming and return their storage to the caller;
    /// no trait object, boxed future, or runtime allocation is introduced by
    /// this phase boundary.  `Routes` may be a fixed-capacity route array or
    /// a `Vec` owned by the caller, and `Source` may be an expert slab view or
    /// an mmap-backed table.
    pub fn execute_moe_pre_gather<Routes, Source, Output, Router, Boundary, Gather>(
        &self,
        router: Router,
        boundary: Boundary,
        gather: Gather,
    ) -> Result<Output, InteropError>
    where
        Routes: AsRef<[crate::residency::ServeDecision]>,
        Router: FnOnce() -> Result<Routes, InteropError>,
        Boundary: FnOnce(
            crate::recurrent_routed_interval::execution::RouterResult<'_>,
        ) -> Result<Source, InteropError>,
        Gather: FnOnce(
            crate::recurrent_routed_interval::execution::GatherPhase<'_, Source>,
        ) -> Result<Output, InteropError>,
    {
        let architecture = self.architecture.family.as_str();
        if !self.has_experts {
            return Err(InteropError::PreGatherExecutionUnsupported {
                architecture: String::from(architecture),
                reason: String::from("the bound model is not a routed-expert graph"),
            });
        }
        if self.router_roots.is_empty() {
            return Err(InteropError::PreGatherExecutionUnsupported {
                architecture: String::from(architecture),
                reason: String::from("the bound routed-expert graph exposes no router roots"),
            });
        }
        crate::recurrent_routed_interval::execution::execute_pre_gather(router, boundary, gather)
    }

    /// Reports the active expert payloads retained by this model's slab.
    /// `owned_bytes` is the actual copied-payload footprint; `mapped_bytes`
    /// is the address-space range served directly from mmap. See
    /// [`crate::expert_slab::ExpertSlabMemory`] for why the latter is not an
    /// RSS claim.
    #[must_use]
    pub fn expert_slab_memory(&self) -> crate::expert_slab::ExpertSlabMemory {
        self.expert_slab.lock().memory()
    }

    /// Removes expert `expert` of layer `layer`'s currently-bound bytes --
    /// see [`Self::page_expert`]'s own doc for what `layer` indexes, and
    /// [`crate::expert_slab::ExpertSlab::evict_expert`] for the primitive
    /// this composes.
    ///
    /// # Errors
    /// Same as [`Self::page_expert`].
    pub fn evict_expert(&self, layer: usize, expert: usize) -> Result<(), InteropError> {
        self.expert_slab.lock().evict_expert(layer, expert)
    }

    /// `expert`'s current epoch for `layer`, or `None` if either index is
    /// out of range or the expert is currently evicted -- see
    /// [`crate::expert_slab::ExpertSlab::expert_epoch`].
    #[must_use]
    pub fn expert_epoch(&self, layer: usize, expert: usize) -> Option<u64> {
        self.expert_slab.lock().expert_epoch(layer, expert)
    }

    /// The greedy decode loop itself: `max_tokens` steps, each one call
    /// into `BackendRuntime::evaluate` against `new_positions == 1` after
    /// the first step (`new_positions == prompt_length` on the first),
    /// growing `LayerCache` by one call's worth of positions every step
    /// instead of re-running the whole sequence from scratch -- stopping
    /// early the moment the model emits its own end-of-sequence id (see
    /// this module's doc for what that id is on the real checkpoint),
    /// never running past `max_tokens` regardless.
    ///
    /// `serving_config` is a caller-supplied override of
    /// `supported_serving_config`'s default -- the same [`ServingConfig`]
    /// [`apply_serving_config`] already gates, never a second selection
    /// mechanism. Setting `gpu_layers` to `GPU_LAYERS_ALL` (`-ngl all`) on
    /// a build compiled with this crate's `metal` feature runs this same
    /// loop against the Metal backend instead of the CPU one; every other
    /// field must already satisfy [`apply_serving_config`]'s gate the same
    /// way `supported_serving_config`'s does.
    pub fn generate_with_serving_config(
        &self,
        prompt: &str,
        max_tokens: usize,
        serving_config: ServingConfig,
    ) -> Result<(Vec<u32>, String, bool), InteropError> {
        let serving_config = {
            let mut serving_config = serving_config;
            self.apply_command_buffer_chunks_default(&mut serving_config);
            #[cfg(all(feature = "metal", target_os = "macos"))]
            self.apply_memory_fit_gate(&mut serving_config)?;
            #[cfg(all(feature = "metal", target_os = "macos"))]
            self.apply_dispatch_type_override(&mut serving_config)?;
            serving_config
        };
        #[cfg(feature = "std")]
        apply_fusion_env_switches(&serving_config);
        let mut runtime = self.backend_runtime(&serving_config);
        self.run_decode_loop(prompt, max_tokens, &serving_config, &mut runtime)
    }

    /// Generate through the caller's shared CUDA owner, awaiting each forward
    /// evaluation so this request yields while the device work is pending.
    #[cfg(all(feature = "cuda", feature = "interop-bgpool"))]
    pub async fn generate_async_with_serving_config<Owner>(
        &self,
        prompt: &str,
        max_tokens: usize,
        serving_config: ServingConfig<'_>,
        service: &CudaGpuService<Owner>,
    ) -> Result<(Vec<u32>, String, bool), InteropError>
    where
        Owner: Future<Output = Result<(), ProximaError>> + Send,
    {
        let mut token_producer = ContinueDecodeTokenProducer;
        self.generate_async_with_token_producer(
            prompt,
            max_tokens,
            serving_config,
            service,
            &mut token_producer,
        )
        .await
    }

    /// Generate while awaiting a statically dispatched async producer for
    /// each prefill/token event. Returning `Break(())` stops after that event.
    #[cfg(all(feature = "cuda", feature = "interop-bgpool"))]
    pub async fn generate_async_streaming_with_serving_config<Owner, Producer>(
        &self,
        prompt: &str,
        max_tokens: usize,
        serving_config: ServingConfig<'_>,
        service: &CudaGpuService<Owner>,
        token_producer: &mut Producer,
    ) -> Result<(Vec<u32>, String, bool), InteropError>
    where
        Owner: Future<Output = Result<(), ProximaError>> + Send,
        Producer: AsyncTokenProducer,
    {
        self.generate_async_with_token_producer(
            prompt,
            max_tokens,
            serving_config,
            service,
            token_producer,
        )
        .await
    }

    #[cfg(all(feature = "cuda", feature = "interop-bgpool"))]
    async fn generate_async_with_token_producer<Owner, Producer>(
        &self,
        prompt: &str,
        max_tokens: usize,
        mut serving_config: ServingConfig<'_>,
        service: &CudaGpuService<Owner>,
        token_producer: &mut Producer,
    ) -> Result<(Vec<u32>, String, bool), InteropError>
    where
        Owner: Future<Output = Result<(), ProximaError>> + Send,
        Producer: AsyncTokenProducer,
    {
        if serving_config.gpu_layers != GPU_LAYERS_ALL {
            return Err(InteropError::AsyncCudaRequiresGpu);
        }
        if serving_config.prompt_cache.is_enabled() {
            return Err(InteropError::AsyncCudaGenerationUnsupported {
                mode: "prompt cache",
            });
        }
        if !serving_config.speculative.speculative_types.is_empty() {
            return Err(InteropError::AsyncCudaGenerationUnsupported {
                mode: "speculative decoding",
            });
        }
        if serving_config.moe_pre_gather {
            return Err(InteropError::AsyncCudaGenerationUnsupported {
                mode: "routed expert evaluation",
            });
        }
        if !serving_config.cached_attention_fusion
            || !serving_config.gated_delta_net_fusion
            || !serving_config.moe_topk_fusion
        {
            return Err(InteropError::AsyncCudaGenerationUnsupported {
                mode: "per-request fusion environment overrides",
            });
        }
        #[cfg(feature = "gpu")]
        if serving_config.omega_runtime.is_some() {
            return Err(InteropError::AsyncCudaGenerationUnsupported {
                mode: "configured omega runtime",
            });
        }

        self.apply_command_buffer_chunks_default(&mut serving_config);
        let ids = proxima_tokenizer::encode_with_bos_eos(
            prompt,
            &self.vocab,
            wants_bos(&self.vocab),
            self.vocab.add_eos_token().unwrap_or(false),
        )?;
        let (mut runtime, _pinned) = self.pinned_runtime(&serving_config);
        let mut logits_sink = LogitsSink::Discard;
        let mut node_values_sink = NodeValuesSink::Discard;
        let mut evaluator = AsyncCudaDecodeStepEvaluator {
            service,
            resident_owner: self.weights.resident_identity(),
        };
        let (generated_ids, text, stopped_by_eos, _) = self
            .drive_serving_loop(
                ids,
                max_tokens,
                &serving_config,
                &mut runtime,
                None,
                &mut logits_sink,
                &mut node_values_sink,
                token_producer,
                None,
                true,
                None,
                None,
                None,
                &mut evaluator,
                None,
            )
            .await?;
        Ok((generated_ids, text, stopped_by_eos))
    }

    /// The [`BackendRuntime`] a generation on this model runs with. On Metal
    /// it resumes the decode plans an earlier generation on this thread left
    /// resident ([`super::resident_plans`]); anywhere else it is
    /// [`BackendRuntime::new`]. Build a runtime with [`BackendRuntime::new`]
    /// instead when the call must start from empty plans.
    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
    pub(super) fn backend_runtime(&self, serving_config: &ServingConfig) -> BackendRuntime {
        BackendRuntime::resuming(serving_config)
    }

    #[cfg(all(
        feature = "cuda",
        not(all(feature = "metal-output-placement", target_os = "macos"))
    ))]
    pub(super) fn backend_runtime(&self, serving_config: &ServingConfig) -> BackendRuntime {
        BackendRuntime::resuming_cuda(&self.cuda_resident, serving_config)
    }

    #[cfg(all(
        not(feature = "cuda"),
        not(all(feature = "metal-output-placement", target_os = "macos"))
    ))]
    pub(super) fn backend_runtime(&self, serving_config: &ServingConfig) -> BackendRuntime {
        BackendRuntime::new(serving_config)
    }

    /// Runs one forward pass over `prompt`'s own tokens and returns the
    /// [`PrefixState`] it leaves behind, WITHOUT decoding anything past it
    /// -- `Self::run_decode_loop_observed_seeded` with `seed: None` and
    /// `max_tokens: 1`: step 0 of that loop always forwards the whole
    /// `next_ids` range against `cached_len == 0` before ever sampling, so
    /// asking for exactly one step is asking for exactly the prefill this
    /// primitive needs and nothing past it. The one token step 0 happens to
    /// sample (this loop's own next-token prediction) is discarded -- it is
    /// never forward-passed itself, so it is not part of the cache
    /// [`PrefixState`] reports; a caller after real generated text wants
    /// [`Self::generate_from_prefix`], not this method's own return.
    ///
    /// The returned [`PrefixState`] is independent of `self` and of this
    /// call's own `runtime` -- reusable across as many
    /// [`Self::generate_from_prefix`] calls as the caller likes, against
    /// this SAME `LoadedModel`, without re-running this forward pass.
    ///
    /// # Errors
    ///
    /// Same as [`Self::generate_with_serving_config`].
    pub fn prefill_prefix(
        &self,
        prompt: &str,
        serving_config: &ServingConfig,
    ) -> Result<PrefixState, InteropError> {
        let effective_serving_config = {
            let mut effective_serving_config = *serving_config;
            self.apply_command_buffer_chunks_default(&mut effective_serving_config);
            #[cfg(all(feature = "metal", target_os = "macos"))]
            self.apply_memory_fit_gate(&mut effective_serving_config)?;
            #[cfg(all(feature = "metal", target_os = "macos"))]
            self.apply_dispatch_type_override(&mut effective_serving_config)?;
            // the caller keeps this state, so the cache must not take it
            effective_serving_config.prompt_cache = PromptCacheConfig::off();
            effective_serving_config
        };
        let mut runtime = self.backend_runtime(&effective_serving_config);
        let (_generated_ids, _text, _stopped_by_eos, prefix_state) = self
            .run_decode_loop_observed_seeded(
                prompt,
                1,
                &effective_serving_config,
                &mut runtime,
                None,
                &mut LogitsSink::Discard,
                &mut NodeValuesSink::Discard,
                &mut |_event| ControlFlow::Continue(()),
                None,
                true,
                None,
                None,
            )?;
        Ok(prefix_state)
    }

    /// Resumes decoding from `prefix` -- `Self::run_decode_loop_observed_seeded`
    /// with `seed: Some(prefix.clone())`, `prompt` now the SUFFIX text only,
    /// so this call's own two-range forward starts from `prefix`'s cached
    /// `cached_len` rows instead of `0`, and prefills ONLY the suffix's own
    /// tokens as the new range -- the multi-row prefill
    /// [`Self::prefill_prefix`] already ran for `prefix`'s own tokens is
    /// never repeated. `prefix` is cloned, never consumed: a second call
    /// against a different suffix, or a second `LoadedModel` call entirely,
    /// sees `prefix` exactly as this call received it.
    ///
    /// `suffix` is tokenized with neither BOS nor EOS added -- it continues
    /// the sequence `prefix` already opened, so the tokenizer must see it as
    /// a continuation, not a fresh prompt. If the two texts' own token
    /// boundary does not fall on a token the tokenizer would also choose
    /// when encoding `prefix_text + suffix_text` as one string (a
    /// unigram/BPE tokenizer can merge a trailing/leading fragment across a
    /// naive substring split), the caller owns splitting the prompt on a
    /// boundary the tokenizer already treats as a hard break -- a newline is
    /// the reliable one for this crate's own vocabularies.
    ///
    /// # Errors
    ///
    /// Same as [`Self::generate_with_serving_config`].
    pub fn generate_from_prefix(
        &self,
        prefix: &PrefixState,
        suffix: &str,
        max_tokens: usize,
        serving_config: &ServingConfig,
        on_token: &mut dyn FnMut(TokenEvent<'_>) -> ControlFlow<(), ()>,
    ) -> Result<(Vec<u32>, String, bool), InteropError> {
        let effective_serving_config = {
            let mut effective_serving_config = *serving_config;
            self.apply_command_buffer_chunks_default(&mut effective_serving_config);
            // Prefix-resume reaches the same device allocator as ordinary
            // generation. Apply the identical load-time budget before the
            // resumed step, otherwise a caller can bypass the hard memory
            // ceiling simply by supplying a PrefixState.
            #[cfg(all(feature = "metal", target_os = "macos"))]
            self.apply_memory_fit_gate(&mut effective_serving_config)?;
            #[cfg(all(feature = "metal", target_os = "macos"))]
            self.apply_dispatch_type_override(&mut effective_serving_config)?;
            effective_serving_config
        };
        let mut runtime = self.backend_runtime(&effective_serving_config);
        let seed = PrefixState {
            ids: prefix.ids.clone(),
            layer_caches: prefix.layer_caches.clone(),
            cached_len: prefix.cached_len,
        };
        let (generated_ids, text, stopped_by_eos, _final_state) = self
            .run_decode_loop_observed_seeded(
                suffix,
                max_tokens,
                &effective_serving_config,
                &mut runtime,
                None,
                &mut LogitsSink::Discard,
                &mut NodeValuesSink::Discard,
                on_token,
                Some(seed),
                true,
                None,
                None,
            )?;
        Ok((generated_ids, text, stopped_by_eos))
    }

    /// Generates from the full prompt token ids `prompt_ids` (BOS and chat
    /// template already applied by the caller), reusing whatever the prompt
    /// cache holds for their longest common prefix -- see
    /// [`crate::ServingConfig::prompt_cache`] and [`CacheReport`]. With the
    /// cache off this is a plain full-prompt generate over the same ids.
    /// Matching is on ids, so the caller tokenizes once and the same ids reach
    /// both the cache and the model.
    ///
    /// # Errors
    ///
    /// Same as [`Self::generate_with_serving_config`].
    pub fn generate_from_ids(
        &self,
        prompt_ids: &[u32],
        max_tokens: usize,
        serving_config: &ServingConfig,
        on_token: &mut dyn FnMut(TokenEvent<'_>) -> ControlFlow<(), ()>,
    ) -> Result<(Vec<u32>, String, bool), InteropError> {
        self.generate_from_ids_with_turn_ends(prompt_ids, &[], max_tokens, serving_config, on_token)
    }

    /// [`Self::generate_from_ids`], plus `speculative_stats` and
    /// `forced_draft_width` -- the same pair
    /// [`Self::generate_streaming_with_speculative_stats`] adds onto
    /// [`Self::generate_streaming`], for a caller that holds the prompt as
    /// token ids (a recorded oracle capture) and needs the verify program
    /// to actually run: it always takes the two-range path, which is the one
    /// that owns the verify branch, where the text entry points hand a dense
    /// Metal decode to the placed-KV loop.
    ///
    /// # Errors
    ///
    /// Same as [`Self::generate_with_serving_config`].
    pub fn generate_from_ids_with_speculative_stats(
        &self,
        prompt_ids: &[u32],
        max_tokens: usize,
        serving_config: &ServingConfig,
        on_token: &mut dyn FnMut(TokenEvent<'_>) -> ControlFlow<(), ()>,
        speculative_stats: &mut SpeculativeDecodeStats,
        forced_draft_width: Option<u16>,
    ) -> Result<(Vec<u32>, String, bool), InteropError> {
        let effective_serving_config = self.effective_serving_config(serving_config)?;
        let mut runtime = self.backend_runtime(&effective_serving_config);
        let (generated_ids, text, stopped_by_eos, _final_state) = self
            .run_decode_loop_through_cache(
                prompt_ids.to_vec(),
                &[],
                max_tokens,
                &effective_serving_config,
                &mut runtime,
                None,
                &mut LogitsSink::Discard,
                &mut NodeValuesSink::Discard,
                on_token,
                None,
                true,
                Some(speculative_stats),
                forced_draft_width,
            )?;
        Ok((generated_ids, text, stopped_by_eos))
    }

    /// Teacher-forced logits over recorded token ids: the same cached decode loop
    /// [`Self::generate_from_ids`] runs, with every step's token forced to
    /// `forced_ids[step]` and every step's last-position logits collected. Row `step` is the
    /// vocabulary-logit row that chooses `forced_ids[step]` after `prompt_ids` and
    /// `forced_ids[..step]`, so two models given the same ids are compared on identical
    /// inputs at every position. Composes `run_decode_loop_through_cache` with
    /// `token_override` and `LogitsSink::Collect`, the pair `quality_report` already uses.
    ///
    /// # Errors
    ///
    /// Same as [`Self::generate_with_serving_config`]; [`InteropError::LogitsShapeMismatch`]
    /// when the loop stopped before it produced one row per forced id.
    pub fn teacher_forced_logits_from_ids(
        &self,
        prompt_ids: &[u32],
        forced_ids: &[u32],
        serving_config: &ServingConfig,
    ) -> Result<Vec<Vec<f32>>, InteropError> {
        // a speculative verify batch settles accepted drafts without a per-step row
        let unspeculated = serving_config.with_speculative(SpeculativeConfig::none());
        let effective_serving_config = self.effective_serving_config(&unspeculated)?;
        let mut runtime = self.backend_runtime(&effective_serving_config);
        let mut rows: Vec<Vec<f32>> = Vec::with_capacity(forced_ids.len());
        self.run_decode_loop_through_cache(
            prompt_ids.to_vec(),
            &[],
            forced_ids.len(),
            &effective_serving_config,
            &mut runtime,
            Some(forced_ids),
            &mut LogitsSink::Collect(&mut rows),
            &mut NodeValuesSink::Discard,
            &mut |_event| ControlFlow::Continue(()),
            None,
            true,
            None,
            None,
        )?;
        rows.truncate(forced_ids.len());
        if rows.len() == forced_ids.len() {
            return Ok(rows);
        }
        Err(InteropError::LogitsShapeMismatch {
            expected_rows: forced_ids.len(),
            found_rows: rows.len(),
            vocab: self.architecture.vocab as usize,
        })
    }

    /// [`Self::generate_from_ids`], with the caller marking where turns end.
    /// `turn_ends` are token counts into `prompt_ids` -- the index just past an
    /// end-of-turn token -- and the prefill stops at each to snapshot the
    /// sliding-window layers ([`PromptCacheConfig::max_checkpoints`] bounds how
    /// many are kept). A later request that rewrites the conversation from one
    /// of those turns on restores the snapshot and prefills only from there,
    /// where without it a rewrite past the ring's slack prefills everything.
    /// Marks at or past the end of the prompt, and with the cache off, are
    /// ignored.
    ///
    /// # Errors
    ///
    /// Same as [`Self::generate_with_serving_config`].
    pub fn generate_from_ids_with_turn_ends(
        &self,
        prompt_ids: &[u32],
        turn_ends: &[usize],
        max_tokens: usize,
        serving_config: &ServingConfig,
        on_token: &mut dyn FnMut(TokenEvent<'_>) -> ControlFlow<(), ()>,
    ) -> Result<(Vec<u32>, String, bool), InteropError> {
        let effective_serving_config = self.effective_serving_config(serving_config)?;
        let mut runtime = self.backend_runtime(&effective_serving_config);
        let (generated_ids, text, stopped_by_eos, _final_state) = self
            .run_decode_loop_through_cache(
                prompt_ids.to_vec(),
                turn_ends,
                max_tokens,
                &effective_serving_config,
                &mut runtime,
                None,
                &mut LogitsSink::Discard,
                &mut NodeValuesSink::Discard,
                on_token,
                None,
                true,
                None,
                None,
            )?;
        Ok((generated_ids, text, stopped_by_eos))
    }

    /// [`Self::generate_from_prefix`], plus `speculative_stats` and
    /// `forced_draft_width` -- the same pair
    /// [`Self::generate_streaming_with_speculative_stats`] adds onto
    /// [`Self::generate_streaming`], mirrored onto the prefix-resume
    /// primitive so a caller can prefill a prompt once via
    /// [`Self::prefill_prefix`] and decode multiple arms (e.g. speculation
    /// off vs on) from the SAME cached [`PrefixState`] instead of
    /// re-prefilling per arm. Threads straight through to the same
    /// `Self::run_decode_loop_observed_seeded` call
    /// [`Self::generate_from_prefix`] itself makes -- no decode loop is
    /// duplicated here.
    ///
    /// # Errors
    ///
    /// Same as [`Self::generate_with_serving_config`].
    #[allow(clippy::too_many_arguments)]
    pub fn generate_from_prefix_with_speculative_stats(
        &self,
        prefix: &PrefixState,
        suffix: &str,
        max_tokens: usize,
        serving_config: ServingConfig,
        on_token: &mut dyn FnMut(TokenEvent<'_>) -> ControlFlow<(), ()>,
        speculative_stats: &mut SpeculativeDecodeStats,
        forced_draft_width: Option<u16>,
    ) -> Result<(Vec<u32>, String, bool), InteropError> {
        let effective_serving_config = {
            let mut effective_serving_config = serving_config;
            self.apply_command_buffer_chunks_default(&mut effective_serving_config);
            #[cfg(all(feature = "metal", target_os = "macos"))]
            self.apply_memory_fit_gate(&mut effective_serving_config)?;
            #[cfg(all(feature = "metal", target_os = "macos"))]
            self.apply_dispatch_type_override(&mut effective_serving_config)?;
            effective_serving_config
        };
        let mut runtime = self.backend_runtime(&effective_serving_config);
        let seed = PrefixState {
            ids: prefix.ids.clone(),
            layer_caches: prefix.layer_caches.clone(),
            cached_len: prefix.cached_len,
        };
        let (generated_ids, text, stopped_by_eos, _final_state) = self
            .run_decode_loop_observed_seeded(
                suffix,
                max_tokens,
                &effective_serving_config,
                &mut runtime,
                None,
                &mut LogitsSink::Discard,
                &mut NodeValuesSink::Discard,
                on_token,
                Some(seed),
                true,
                Some(speculative_stats),
                forced_draft_width,
            )?;
        Ok((generated_ids, text, stopped_by_eos))
    }

    /// `serving_config` with the model-dependent defaults every request entry
    /// point applies before it builds a runtime: the command-buffer chunk
    /// default, and on Metal the memory-fit gate and the dispatch-type
    /// override.
    pub(super) fn effective_serving_config<'config>(
        &self,
        serving_config: &ServingConfig<'config>,
    ) -> Result<ServingConfig<'config>, InteropError> {
        #[cfg(feature = "gpu")]
        validate_omega_runtime_config(serving_config)?;
        let mut effective_serving_config = *serving_config;
        self.apply_command_buffer_chunks_default(&mut effective_serving_config);
        #[cfg(all(feature = "metal", target_os = "macos"))]
        self.apply_memory_fit_gate(&mut effective_serving_config)?;
        #[cfg(all(feature = "metal", target_os = "macos"))]
        self.apply_dispatch_type_override(&mut effective_serving_config)?;
        Ok(effective_serving_config)
    }

    /// Applies this checkpoint's architecture-measured
    /// [`crate::serving_defaults::MeasuredServingDefaults::command_buffer_chunks`] as
    /// `serving_config.command_buffer_chunks`'s default -- only when the
    /// caller left that field at [`ServingConfig`]'s own type default of
    /// `1`, never overriding an explicit non-default caller value. A load
    /// that resolves no architecture carries `1`, which leaves this a
    /// no-op: every field this method could write is already `1`.
    pub(super) fn apply_command_buffer_chunks_default(&self, serving_config: &mut ServingConfig) {
        if serving_config.command_buffer_chunks != 1 {
            return;
        }
        serving_config.command_buffer_chunks = self.command_buffer_chunks;
    }

    /// The rope scaling this call runs: `serving_config.rope_scaling` when
    /// the caller set one, else the checkpoint's own `{arch}.rope.scaling.*`.
    /// The one place a scaling is chosen; [`build_position_inputs`] takes
    /// the result, never the raw field.
    pub(super) fn effective_rope_scaling(&self, serving_config: &ServingConfig) -> RopeScaling {
        serving_config.rope_scaling.unwrap_or(self.rope_scaling)
    }

    /// Whether a prefill step can run against a device KV cache of this call's formats: a pair the
    /// row-tiled kernel reads is adopted before the first evaluation like f32; only a pair it rejects
    /// waits for the decode step. One reader for the decode loop's adoption and for a caller deciding
    /// whether a resident slot can serve a prefill tail.
    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
    pub(super) fn device_kv_early_adopt(&self, serving_config: &ServingConfig) -> bool {
        !kv_cache_format::is_narrow(&serving_config.kv_cache_key_quant)
            || kv_cache_format::row_tiled_reads(
                &serving_config.kv_cache_key_quant,
                &serving_config.kv_cache_value_quant,
                u64::from(self.architecture.head_dim),
            )
    }

    /// Whether this call keeps its attention KV on the device from the first evaluation: a Metal
    /// runtime, no ring offset, no expert pre-gather, and layers that are all attention (or share
    /// one's cache) with at least one attention layer. One reader for the decode loop's adoption and
    /// for [`Self::admit_resident`], so a resident slot is never installed into a loop that would
    /// not adopt it. `expert_protocol` is `has_experts` on a backend that runs the expert protocol;
    /// the Metal evaluator always does, so a caller before the loop passes `self.has_experts`.
    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
    pub(super) fn device_kv_eligible(
        &self,
        runtime: &BackendRuntime,
        serving_config: &ServingConfig,
        expert_protocol: bool,
        layer_caches: &[LayerCacheState],
    ) -> bool {
        runtime.is_metal()
            && self.ring_write_offset == 0
            && !moe_pre_gather_enabled(serving_config.moe_pre_gather, expert_protocol)
            && layer_caches
                .iter()
                .any(|state| matches!(state, LayerCacheState::Attention(_)))
            && layer_caches.iter().all(|state| {
                matches!(
                    state,
                    LayerCacheState::Attention(_) | LayerCacheState::SharedFromLayer
                )
            })
    }

    /// The context length this call serves at, before the memory fit clamps
    /// it: [`resolve_context_length`] over the checkpoint's trained context
    /// and [`Self::effective_rope_scaling`]. Every reader of
    /// `serving_config.context_length` goes through here, so a `Native` (the
    /// limit) or an explicit length past the limit is resolved or rejected
    /// the same way whichever entry point reached it. A checkpoint that
    /// declares no `context_length` has no limit to resolve to, so the
    /// memory fit is the only bound -- except the key-selection bound below.
    ///
    /// A header with a pooled top-k indexer states
    /// [`crate::recurrent_routed_interval::hparams::RecurrentRoutedIntervalHparams::selection_bound`].
    /// Dense reads clamp native context to this bound and reject explicit
    /// lengths beyond it. Operand reads execute the checkpoint's key selector.
    /// Explicit full causal reads retain all keys. Both remain subject to the
    /// same trained position and memory limits.
    ///
    /// # Errors
    ///
    /// [`InteropError::ContextExceedsTrained`] when an explicit length is
    /// above the limit and `context_length` is `ContextLength::Within`;
    /// [`InteropError::UnsupportedServingConfig`] when an explicit length is
    /// past the key-selection bound.
    pub(super) fn serving_context_length(
        &self,
        serving_config: &ServingConfig,
    ) -> Result<u32, InteropError> {
        let context_length = resolve_context_length(
            serving_config.context_length,
            self.trained_context_length.unwrap_or(u32::MAX),
            self.effective_rope_scaling(serving_config),
        )?;
        let bound = self
            .recurrent_routed_interval_hparams
            .as_ref()
            .and_then(|hparams| hparams.selection_bound());
        let bound = if self.indexed_architecture(serving_config).is_some() {
            None
        } else {
            serving_config.attention.selection_limit(bound)
        };
        let context_length =
            clamp_native_to_selection_bound(serving_config.context_length, context_length, bound);
        admit_selection_bound(context_length, bound)?;
        Ok(context_length)
    }

    fn indexed_architecture(
        &self,
        config: &ServingConfig,
    ) -> Option<&crate::recurrent_routed_interval::RecurrentRoutedIntervalHparams> {
        self.recurrent_routed_interval_hparams.as_ref().filter(|h| {
            matches!(config.attention.read, crate::ReadSpec::Operand | crate::ReadSpec::IndexedRecent) && h.indexer.is_some()
        })
    }

    /// Writes [`Self::serving_context_length`] and
    /// [`Self::effective_rope_scaling`] back into `serving_config`, so what
    /// the memory fit and the decode loop read is the resolved value, on every
    /// build (unlike [`Self::apply_memory_fit_gate`], which is `metal`-only
    /// and skipped when `gpu_memory_fit` is off).
    ///
    /// # Errors
    ///
    /// Same as [`Self::serving_context_length`].
    pub(super) fn apply_context_resolution(
        &self,
        serving_config: &mut ServingConfig,
    ) -> Result<(), InteropError> {
        serving_config.context_length = serving_config
            .context_length
            .resolved(self.serving_context_length(serving_config)?);
        serving_config.rope_scaling = Some(self.effective_rope_scaling(serving_config));
        Ok(())
    }

    /// The first auto-tune step (`crate::memory_fit`'s own module doc):
    /// derives this checkpoint's device-memory budget from its own shape at
    /// `serving_config.context_length`, probes the host's own device facts
    /// ([`omega::metal::system_memory_facts`]), and either leaves
    /// `serving_config.context_length` unchanged, reduces it to the
    /// largest value that fits (emitting a `context_length_reduced` warn
    /// event under `feature = "instrument"` -- callers that need the
    /// reduced value read it back off `serving_config` after this call
    /// returns, since it takes `&mut`), or refuses with
    /// [`InteropError::MemoryBudgetExceeded`] -- always
    /// before [`Self::generate_with_serving_config`]'s own next line
    /// ([`BackendRuntime::new`]) asks a device for a single buffer.
    ///
    /// A no-op when `serving_config.gpu_memory_fit` is `false` (the
    /// caller's explicit override, matching every other opt-out knob
    /// [`ServingConfig`]'s own doc already has) or when this host has no
    /// Metal device at all ([`omega::metal::system_memory_facts`] returning
    /// `Err`) -- a probe failure means this method has nothing to gate
    /// against, not that the load itself is unsafe, so it fails OPEN
    /// (proceeds unchanged) rather than refusing a load this crate cannot
    /// actually evaluate.
    ///
    /// # Errors
    ///
    /// [`InteropError::MemoryBudgetExceeded`] when even a context length of
    /// `1` cannot fit this checkpoint's own weights plus the fixed arena
    /// allowance inside the host's own reported limit.
    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(super) fn apply_memory_fit_gate(
        &self,
        serving_config: &mut ServingConfig,
    ) -> Result<(), InteropError> {
        self.fit_request_memory(serving_config, usize::MAX)
    }

    /// Keep context admission and class limits at the configured ceiling.
    /// Only the prompt cache may borrow space beyond this request's reachable
    /// KV rows, matching the device allocation in the decode loop.
    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(super) fn fit_request_memory(
        &self,
        serving_config: &mut ServingConfig,
        reachable: usize,
    ) -> Result<(), InteropError> {
        if !serving_config.gpu_memory_fit {
            return Ok(());
        }
        let Ok(facts) = omega::metal::system_memory_facts() else {
            return Ok(());
        };
        let detected_limit = crate::memory_fit::HostMemoryLimit {
            limit_bytes: facts
                .recommended_max_working_set_size
                .min(facts.physical_memory_bytes),
            os_headroom_bytes: omega::sized::LOAD_TIME_FIT_OS_HEADROOM_BYTES,
        };
        let limit = serving_config
            .gpu_memory_limit_bytes
            .map_or(detected_limit, |configured| {
                crate::memory_fit::HostMemoryLimit {
                    limit_bytes: configured.min(detected_limit.available_bytes()),
                    os_headroom_bytes: 0,
                }
            });
        // Page-rounded on the dense class only: the checkpoint's whole
        // mmap is ONE no-copy `MTLBuffer`
        // (`omega::metal::checkpoint_mapping_offset`'s own doc), so the
        // real device allocation is `file_bytes.len()` rounded up to a
        // page, not the plain sum of per-tensor byte counts (which excludes
        // the GGUF header/metadata region) -- rounding the dense class
        // absorbs that difference without inventing a fourth bucket for a
        // few-KB header.
        let weights = crate::memory_fit::WeightClassBytes {
            dense_bytes: self
                .checkpoint_weight_bytes
                .dense_bytes
                .next_multiple_of(omega::metal::page_size() as u64),
            ..self.checkpoint_weight_bytes
        };
        let requested_context_length = self.serving_context_length(serving_config)?;
        let draft_slack = speculative_draft_limit(serving_config, None)
            .map_or(0, |limit| limit as u32)
            .max(serving_config.prompt_cache.rewind_slack_rows() as u32);
        let arena_allowance_bytes = crate::memory_fit::prefill_arena_allowance_bytes(
            omega::sized::LOAD_TIME_FIT_ARENA_ALLOWANCE_BYTES,
            omega::sized::LOAD_TIME_FIT_ARENA_BYTES_PER_PREFILL_ROW,
            serving_config.ubatch_size,
        );
        let (context_length, outcome) = crate::memory_fit::fit_context_length(
            weights,
            &self.kv_layers,
            requested_context_length,
            draft_slack,
            arena_allowance_bytes,
            limit,
        )?;
        // does the caller's live memory state (e.g. another process holding
        // GPU-resident weights) push this gate to actually shrink
        // context_length, versus a static reading of the isolated numbers.
        #[cfg(feature = "instrument")]
        debug!(
            requested_context_length,
            fit_context_length = context_length,
            available_bytes = limit.available_bytes(),
            outcome = ?outcome,
            "apply_memory_fit_gate: live fit decision"
        );
        let per_class_budget = crate::memory_fit::MemoryBudget::derive(
            weights,
            &self.kv_layers,
            context_length,
            draft_slack,
            arena_allowance_bytes,
        );
        crate::memory_fit::fit_per_class_budgets(
            per_class_budget,
            crate::memory_fit::PerClassBudgets {
                dense_weights_budget_bytes: serving_config.dense_weights_budget_bytes,
                expert_weights_budget_bytes: serving_config.expert_weights_budget_bytes,
                activations_budget_bytes: serving_config.activations_budget_bytes,
                kv_cache_budget_bytes: serving_config.kv_cache_budget_bytes,
            },
        )?;
        let rows = u32::try_from(reachable).unwrap_or(u32::MAX);
        let live = if rows < context_length {
            crate::memory_fit::MemoryBudget::derive(
                weights,
                &self.kv_layers,
                rows,
                draft_slack,
                arena_allowance_bytes,
            )
        } else {
            per_class_budget
        };
        let budget = &mut serving_config.prompt_cache.byte_budget;
        let available = limit.headroom_after(&live);
        if available < *budget {
            *budget = available;
            self.prompt_cache.lock().trim_to_budget(available);
        }
        #[cfg(feature = "instrument")]
        {
            let budget = per_class_budget;
            info!(
                dense_weights_bytes = budget.dense_weights_bytes,
                expert_weights_bytes = budget.expert_weights_bytes,
                table_weights_bytes = budget.table_weights_bytes,
                kv_cache_bytes = budget.kv_cache_bytes,
                ssm_state_bytes = budget.ssm_state_bytes,
                arena_allowance_bytes = budget.arena_allowance_bytes,
                total_bytes = budget.total_bytes(),
                limit_bytes = limit.limit_bytes,
                os_headroom_bytes = limit.os_headroom_bytes,
                "memory_budget: load-time device-memory budget derived from checkpoint shape, by class"
            );
        }
        if matches!(
            outcome,
            crate::memory_fit::FitOutcome::ReducedContext { .. }
        ) {
            #[cfg(feature = "instrument")]
            if let crate::memory_fit::FitOutcome::ReducedContext { from, to } = outcome {
                proxima_telemetry::warn!(
                    from = from,
                    to = to,
                    "context_length_reduced: requested context length did not fit, reduced \
                     to the largest value that does"
                );
            }
            serving_config.context_length = serving_config.context_length.resolved(context_length);
        }
        Ok(())
    }

    /// The single resolution point for `serving_config.dispatch_type`
    /// (`ServingConfig::dispatch_type`'s own doc): applies
    /// [`resolve_dispatch_type_override`] and logs the resolved value once.
    /// Every production caller that reaches [`BackendRuntime::new`] --
    /// [`Self::generate_with_serving_config`], [`Self::generate_streaming`],
    /// [`Self::prefill_prefix`], [`Self::generate_from_prefix`] -- calls this
    /// first, mirroring [`Self::apply_memory_fit_gate`]'s own shape
    /// immediately above.
    ///
    /// # Errors
    ///
    /// [`InteropError::InvalidDispatchTypeOverride`] when `PROXIMA_DISPATCH`
    /// is set to a value other than `serial`/`concurrent`.
    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(super) fn apply_dispatch_type_override(
        &self,
        serving_config: &mut ServingConfig,
    ) -> Result<(), InteropError> {
        let requested = DispatchTypeName::from_dispatch_type(serving_config.dispatch_type);
        let supplied = requested.or_measured(self.dispatch);
        debug!(
            arch = ?self.architecture.family,
            requested = ?requested,
            dispatch = ?supplied,
            "measured serving default fills a dispatch type left at the default"
        );
        serving_config.dispatch_type = supplied.as_dispatch_type();
        serving_config.dispatch_type =
            resolve_dispatch_type_override(serving_config.dispatch_type)?;
        debug!(
            dispatch_type = ?serving_config.dispatch_type,
            "resolved_dispatch_type"
        );
        self.apply_wavefront_override(serving_config)
    }

    /// [`Self::apply_dispatch_type_override`]'s sibling for
    /// `serving_config.wavefront_schedule`: a measured architecture default fills
    /// a `false`, then `PROXIMA_WAVEFRONT` wins over both. Called from that
    /// function so every caller that resolves the dispatch type resolves this too.
    ///
    /// # Errors
    ///
    /// [`InteropError::InvalidWavefrontOverride`] when `PROXIMA_WAVEFRONT` is set to
    /// a value other than `1`/`0`.
    #[cfg(all(feature = "metal", target_os = "macos"))]
    fn apply_wavefront_override(
        &self,
        serving_config: &mut ServingConfig,
    ) -> Result<(), InteropError> {
        let supplied =
            serving_config.wavefront_schedule || self.wavefront_schedule.unwrap_or(false);
        serving_config.wavefront_schedule = resolve_wavefront_override(supplied)?;
        debug!(
            wavefront_schedule = serving_config.wavefront_schedule,
            "resolved_wavefront_schedule"
        );
        Ok(())
    }

    /// Shared by [`Self::generate_with_serving_config`] and this crate's
    /// own metal-path tests, which need to read `runtime`'s plan-cache
    /// hit/miss counters after the loop finishes -- a caller reachable
    /// only through the public method above never sees `runtime` at all.
    /// Thin delegation to [`Self::run_decode_loop_observed`] with no forced
    /// continuation and a no-op logits sink, so every existing call site
    /// keeps its exact pre-existing behavior.
    pub(crate) fn run_decode_loop(
        &self,
        prompt: &str,
        max_tokens: usize,
        serving_config: &ServingConfig,
        runtime: &mut BackendRuntime,
    ) -> Result<(Vec<u32>, String, bool), InteropError> {
        self.run_decode_loop_observed(
            prompt,
            max_tokens,
            serving_config,
            runtime,
            None,
            &mut LogitsSink::Discard,
            &mut |_event| ControlFlow::Continue(()),
        )
    }

    /// [`Self::generate_with_serving_config`], plus a `TokenEvent` for
    /// every step `decode_until_stop_or_budget` already produces --
    /// `Self::run_decode_loop_observed`'s own loop, unchanged, given a
    /// real `on_token` instead of `run_decode_loop`'s `&mut |_| Continue`.
    /// There is one decode loop in this crate; this and
    /// [`Self::generate_with_serving_config`] are the same call with
    /// different callbacks, never two implementations of the loop itself.
    ///
    /// `on_token` sees exactly what [`TokenEvent`]'s own field docs promise:
    /// one [`Phase::Prefill`] event at step `0` (prompt token count, that
    /// step's own forward-pass latency), then one [`Phase::Token`] event
    /// per generated token, `text_piece`s concatenating to this call's
    /// returned `String` on the same ids as its returned `Vec<u32>`.
    /// Returning [`ControlFlow::Break`] from any call ends decoding after
    /// that token, same as `decode_until_stop_or_budget`'s own doc: this
    /// call then returns `finished = false`, exactly like running out of
    /// `max_tokens`, never mistaken for the model's own eos.
    ///
    /// # Errors
    ///
    /// Same as [`Self::generate_with_serving_config`].
    pub fn generate_streaming(
        &self,
        prompt: &str,
        max_tokens: usize,
        serving_config: ServingConfig,
        on_token: &mut dyn FnMut(TokenEvent<'_>) -> ControlFlow<(), ()>,
    ) -> Result<(Vec<u32>, String, bool), InteropError> {
        host_timing_mark("generate_streaming_entry");
        let serving_config = {
            let mut serving_config = serving_config;
            self.apply_command_buffer_chunks_default(&mut serving_config);
            #[cfg(all(feature = "metal", target_os = "macos"))]
            self.apply_memory_fit_gate(&mut serving_config)?;
            #[cfg(all(feature = "metal", target_os = "macos"))]
            self.apply_dispatch_type_override(&mut serving_config)?;
            serving_config
        };
        let mut runtime = self.backend_runtime(&serving_config);
        #[cfg(feature = "gpu")]
        if std::env::var_os("PROXIMA_WARMUP_BEFORE_GENERATE").is_some() {
            let mut warmup_callback = |_event: TokenEvent<'_>| ControlFlow::Continue(());
            runtime.retain_monolithic_prefill_sources = true;
            let warmup_result = self.run_decode_loop_observed(
                prompt,
                1,
                &serving_config,
                &mut runtime,
                None,
                &mut LogitsSink::Discard,
                &mut warmup_callback,
            );
            runtime.retain_monolithic_prefill_sources = false;
            if let Err(error) = warmup_result {
                clear_expert_source_cache();
                return Err(error);
            }
        }
        self.run_decode_loop_observed(
            prompt,
            max_tokens,
            &serving_config,
            &mut runtime,
            None,
            &mut LogitsSink::Discard,
            on_token,
        )
    }

    /// [`Self::generate_streaming`], plus `speculative_stats` (out
    /// parameter, zeroed by the caller before this call): every speculative
    /// verify step this decode makes accumulates into it via
    /// `Self::generate_streaming_from_prompt_ids`, so `examples/
    /// speculative_bench.rs` reads verify-step/drafted/accepted counts off
    /// this call's own return path instead of the telemetry ring
    /// (`speculative_decode_parity.rs`'s own doc on that ring dropping
    /// events under metal's per-dispatch `debug!` volume). Omits
    /// [`Self::generate_streaming`]'s own `PROXIMA_WARMUP_BEFORE_GENERATE`
    /// pipeline-warmup branch -- the bench harness always runs its own
    /// discarded warmup pairs first, so a second warmup step here would be
    /// redundant, not incorrect. Every other caller keeps
    /// [`Self::generate_streaming`] itself, unchanged.
    ///
    /// `forced_draft_width`, when `Some(k)`, bypasses every real drafter and
    /// forces `k`-wide verify steps for this call's whole decode -- see
    /// `Self::run_decode_loop_observed_seeded`'s own doc on the parameter.
    /// `None` for every caller except `examples/speculative_bench.rs`'s
    /// verify-width sweep, which measures the verify program's own per-width
    /// cost directly (SPEC's architecture paragraph, "ms per verify forward
    /// at width k+1... via the verify program with forced drafts") without a
    /// real n-gram match happening to land at that width. Deliberately a
    /// call-site argument, not a `ServingConfig`/`SpeculativeConfig`
    /// field: it is a measurement knob for this one harness, not a servable
    /// setting -- keeping it out of the config surface means no builder
    /// setter, TOML key, or env var ever reaches it.
    ///
    /// Like every public `generate*` entry point, a request that drafted
    /// anything emits exactly one request-level `info!` event from the
    /// serving loop (`Self::drive_serving_loop`); `speculative_stats` may
    /// be reused across requests, the event carries only this request's own
    /// counts (`SpeculativeDecodeStats::since`).
    pub fn generate_streaming_with_speculative_stats(
        &self,
        prompt: &str,
        max_tokens: usize,
        serving_config: ServingConfig,
        on_token: &mut dyn FnMut(TokenEvent<'_>) -> ControlFlow<(), ()>,
        speculative_stats: &mut SpeculativeDecodeStats,
        forced_draft_width: Option<u16>,
    ) -> Result<(Vec<u32>, String, bool), InteropError> {
        let ids = self.encode_stream_prompt(prompt, false)?;
        self.generate_streaming_from_prompt_ids(
            ids, max_tokens, serving_config, on_token, speculative_stats, forced_draft_width,
        )
    }

    /// Consume a complete prompt encoded with this checkpoint's BOS/EOS policy.
    /// This is the same streaming route as [`Self::generate_streaming_with_speculative_stats`].
    /// A scheduler may prepare the IDs before acquiring the resident model.
    ///
    /// # Errors
    /// Rejects an empty prompt and propagates serving and generation errors.
    pub fn generate_streaming_from_prompt_ids(
        &self,
        ids: Vec<u32>,
        max_tokens: usize,
        serving_config: ServingConfig,
        on_token: &mut dyn FnMut(TokenEvent<'_>) -> ControlFlow<(), ()>,
        speculative_stats: &mut SpeculativeDecodeStats,
        forced_draft_width: Option<u16>,
    ) -> Result<(Vec<u32>, String, bool), InteropError> {
        if ids.is_empty() {
            return Err(InteropError::EmptyForwardTokens);
        }
        let serving_config = {
            let mut serving_config = serving_config;
            self.apply_command_buffer_chunks_default(&mut serving_config);
            #[cfg(all(feature = "metal", target_os = "macos"))]
            self.fit_request_memory(&mut serving_config, ids.len().saturating_add(max_tokens))?;
            #[cfg(all(feature = "metal", target_os = "macos"))]
            self.apply_dispatch_type_override(&mut serving_config)?;
            serving_config
        };
        let mut runtime = self.backend_runtime(&serving_config);
        runtime.prefix_retention = PrefixRetention::for_discarding_caller(&serving_config);
        let (generated, text, stopped, _) = self.run_decode_loop_through_cache(
            ids,
            &[],
            max_tokens,
            &serving_config,
            &mut runtime,
            None,
            &mut LogitsSink::Discard,
            &mut NodeValuesSink::Discard,
            on_token,
            None,
            false,
            Some(speculative_stats),
            forced_draft_width,
        )?;
        Ok((generated, text, stopped))
    }

    /// [`Self::run_decode_loop`]'s own body, plus the two hooks
    /// [`crate::quality::quality_report`] needs to score a variant against
    /// a reference through this SAME cached decode loop rather than a
    /// second, uncached one: `token_override` -- when `Some`, step
    /// `_step`'s emitted token is `token_override[_step]` instead of this
    /// call's own greedy sample, so a second [`LoadedModel`] can be driven
    /// through the identical token trajectory a first one already decided
    /// on (teacher forcing) -- and `logits_sink`, called every step with
    /// that step's own last-position logits (the same slice this loop
    /// already slices out of `evaluated` to sample from), so a caller can
    /// read off per-step logits without a parallel, uncached forward pass.
    /// Both are no-ops for [`Self::run_decode_loop`]'s own callers.
    /// `on_token` is [`decode_until_stop_or_budget`]'s own per-step callback,
    /// threaded straight through -- `&mut |_| ControlFlow::Continue(())` for
    /// every caller that does not need it, [`Self::generate_streaming`]'s
    /// real one for the one that does.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_decode_loop_observed(
        &self,
        prompt: &str,
        max_tokens: usize,
        serving_config: &ServingConfig,
        runtime: &mut BackendRuntime,
        token_override: Option<&[u32]>,
        logits_sink: &mut LogitsSink,
        on_token: &mut dyn FnMut(TokenEvent<'_>) -> ControlFlow<(), ()>,
    ) -> Result<(Vec<u32>, String, bool), InteropError> {
        let retention = core::mem::replace(
            &mut runtime.prefix_retention,
            PrefixRetention::for_discarding_caller(serving_config),
        );
        let outcome = self.run_decode_loop_observed_seeded(
            prompt,
            max_tokens,
            serving_config,
            runtime,
            token_override,
            logits_sink,
            &mut NodeValuesSink::Discard,
            on_token,
            None,
            false,
            None,
            None,
        );
        runtime.prefix_retention = retention;
        let (generated_ids, text, stopped_by_eos, _prefix_state) = outcome?;
        Ok((generated_ids, text, stopped_by_eos))
    }

    fn encode_stream_prompt(&self, prompt: &str, seeded: bool) -> Result<Vec<u32>, InteropError> {
        #[cfg(feature = "instrument")]
        let tokenize_started = read_ticks();
        let ids = if seeded {
            proxima_tokenizer::encode_with_bos_eos(prompt, &self.vocab, false, false)?
        } else {
            proxima_tokenizer::encode_with_bos_eos(
                prompt,
                &self.vocab,
                wants_bos(&self.vocab),
                self.vocab.add_eos_token().unwrap_or(false),
            )?
        };
        #[cfg(feature = "instrument")]
        debug!(
            chars = prompt.len() as u64,
            tokens = ids.len() as u64,
            ms = ticks_to_nanos(elapsed_ticks(tokenize_started)) as f64 / 1e6,
            "tokenize_ms"
        );
        Ok(ids)
    }

    /// [`Self::run_decode_loop_observed`]'s own body, plus a `seed`: `None`
    /// reproduces that method exactly (fresh [`LayerCacheState`] per layer,
    /// `cached_len` starting at 0, `prompt` tokenized WITH this vocab's own
    /// BOS/EOS policy); `Some(state)` resumes from a [`PrefixState`] a prior
    /// call returned instead -- `prompt` is then the SUFFIX text only,
    /// tokenized with NEITHER BOS nor EOS added (continuing the same
    /// sequence [`PrefixState::ids`] already opened), `layer_caches` starts
    /// from `state`'s own per-layer cache instead of [`LayerCache::new`],
    /// and `cached_len` starts from `state.cached_len` instead of `0`. The
    /// two-range decode loop below is BYTE-FOR-BYTE unchanged either way --
    /// this is the same primitive [`Self::generate_with_serving_config`]'s
    /// first step already runs (a multi-row forward over `next_ids` against
    /// `cached_len` rows of history), just given a nonzero `cached_len` and
    /// a non-full-prompt `next_ids` to start from -- so [`PrefixState`]
    /// itself is exactly the `(ids, layer_caches, cached_len)` triple this
    /// loop already threads through every step, exposed across calls rather
    /// than dropped at this function's own return.
    ///
    /// Always returns the FINAL [`PrefixState`] this call's own decoding
    /// left the cache in, alongside the usual generated-token triple --
    /// [`Self::run_decode_loop_observed`] discards it (nothing needs cross-
    /// call reuse there), [`Self::prefill_prefix`] is the one caller that
    /// keeps it.
    ///
    /// `forced_draft_width`, when `Some(k)`, bypasses every real drafter and
    /// fills the draft buffer with `k` copies of the just-sampled token
    /// instead, so `examples/speculative_bench.rs`'s verify-width sweep can
    /// measure [`Self::speculative_verify_program`]'s own per-width cost at
    /// an EXACT width rather than whatever an n-gram match happens to find.
    /// Deliberately not a [`ServingConfig`]/[`SpeculativeConfig`] field: it
    /// is not a servable setting, only this one harness's own measurement
    /// knob, so every other caller threads `None`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_decode_loop_observed_seeded(
        &self,
        prompt: &str,
        max_tokens: usize,
        serving_config: &ServingConfig,
        runtime: &mut BackendRuntime,
        token_override: Option<&[u32]>,
        logits_sink: &mut LogitsSink,
        node_values_sink: &mut NodeValuesSink,
        on_token: &mut dyn FnMut(TokenEvent<'_>) -> ControlFlow<(), ()>,
        seed: Option<PrefixState>,
        force_two_range: bool,
        speculative_stats: Option<&mut SpeculativeDecodeStats>,
        forced_draft_width: Option<u16>,
    ) -> Result<(Vec<u32>, String, bool, PrefixState), InteropError> {
        let ids = self.encode_stream_prompt(prompt, seed.is_some())?;
        if ids.is_empty() && seed.is_none() {
            return Err(InteropError::EmptyForwardTokens);
        }
        self.run_decode_loop_through_cache(
            ids,
            &[],
            max_tokens,
            serving_config,
            runtime,
            token_override,
            logits_sink,
            node_values_sink,
            on_token,
            seed,
            force_two_range,
            speculative_stats,
            forced_draft_width,
        )
    }

    /// [`Self::run_decode_loop_observed_seeded`]'s body from the tokenized
    /// `ids` on: `ids` are the tokens to prefill, continuing `seed`'s
    /// sequence when there is one.
    ///
    /// [`Self::drive_serving_loop`], then the monolithic expert-source
    /// release a recurrent-routed all-low run owes on every exit, the error ones
    /// included: the serving loop's `?` returns leave no point after the loop
    /// where the release could run.
    #[allow(clippy::too_many_arguments)] // the seeded loop's own parameter list, split at the tokenization
    pub(super) fn run_decode_loop_from_ids(
        &self,
        ids: Vec<u32>,
        max_tokens: usize,
        serving_config: &ServingConfig,
        runtime: &mut BackendRuntime,
        token_override: Option<&[u32]>,
        logits_sink: &mut LogitsSink,
        node_values_sink: &mut NodeValuesSink,
        on_token: &mut dyn FnMut(TokenEvent<'_>) -> ControlFlow<(), ()>,
        seed: Option<PrefixState>,
        force_two_range: bool,
        speculative_stats: Option<&mut SpeculativeDecodeStats>,
        forced_draft_width: Option<u16>,
    ) -> Result<(Vec<u32>, String, bool, PrefixState), InteropError> {
        self.run_with_prediction_prefix(
            ids, max_tokens, serving_config, runtime, token_override, logits_sink,
            node_values_sink, on_token, seed, force_two_range, speculative_stats,
            forced_draft_width, None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_with_prediction_prefix(
        &self,
        ids: Vec<u32>,
        max_tokens: usize,
        serving_config: &ServingConfig,
        runtime: &mut BackendRuntime,
        token_override: Option<&[u32]>,
        logits_sink: &mut LogitsSink,
        node_values_sink: &mut NodeValuesSink,
        on_token: &mut dyn FnMut(TokenEvent<'_>) -> ControlFlow<(), ()>,
        seed: Option<PrefixState>,
        force_two_range: bool,
        speculative_stats: Option<&mut SpeculativeDecodeStats>,
        forced_draft_width: Option<u16>,
        replay: Option<prediction::Replay<'_>>,
    ) -> Result<(Vec<u32>, String, bool, PrefixState), InteropError> {
        let _pinned = self.pin_evaluation();
        let mut token_producer = SyncDecodeTokenProducer { callback: on_token };
        let outcome = self.with_draft_model(serving_config, |model_proposer| {
            poll_ready_decode(self.drive_serving_loop(
                ids,
                max_tokens,
                serving_config,
                runtime,
                token_override,
                logits_sink,
                node_values_sink,
                &mut token_producer,
                seed,
                force_two_range,
                speculative_stats,
                forced_draft_width,
                model_proposer,
                &mut SyncDecodeStepEvaluator,
                replay,
            ))
        });
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if should_release_monolithic_sources(
            self.monolithic_all_low_requested(serving_config, runtime),
            runtime.retain_monolithic_prefill_sources,
        ) {
            clear_expert_source_cache();
        }
        outcome
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    fn monolithic_all_low_requested(
        &self,
        serving_config: &ServingConfig,
        runtime: &BackendRuntime,
    ) -> bool {
        moe_monolithic_all_low_enabled(
            moe_pre_gather_enabled(serving_config.moe_pre_gather, self.has_experts),
            runtime.uses_gpu(),
            serving_config.moe_monolithic_all_low,
            0,
        )
    }

    /// The serving loop: one [`ServingState`] driven step by step, each step's
    /// evaluation settled into the state and each settled token delivered
    /// through [`deliver_token`].
    #[allow(clippy::too_many_arguments)] // the seeded loop's own parameter list, split at the tokenization
    async fn drive_serving_loop<Evaluator: DecodeStepEvaluator, Producer: AsyncTokenProducer>(
        &self,
        ids: Vec<u32>,
        max_tokens: usize,
        serving_config: &ServingConfig<'_>,
        runtime: &mut BackendRuntime,
        token_override: Option<&[u32]>,
        logits_sink: &mut LogitsSink<'_>,
        node_values_sink: &mut NodeValuesSink<'_>,
        token_producer: &mut Producer,
        seed: Option<PrefixState>,
        force_two_range: bool,
        speculative_stats: Option<&mut SpeculativeDecodeStats>,
        forced_draft_width: Option<u16>,
        mut model_proposer: Option<&mut ModelProposer<'_>>,
        evaluator: &mut Evaluator,
        replay: Option<prediction::Replay<'_>>,
    ) -> Result<(Vec<u32>, String, bool, PrefixState), InteropError> {
        let expert_protocol = self.has_experts && evaluator.runs_expert_protocol();
        let mut local_speculative_stats = SpeculativeDecodeStats::default();
        let speculative_stats = speculative_stats.unwrap_or(&mut local_speculative_stats);
        let initial_speculative_stats = *speculative_stats;
        #[cfg(feature = "gpu")]
        validate_omega_runtime_config(serving_config)?;
        let mut resolved_serving_config = *serving_config;
        self.apply_context_resolution(&mut resolved_serving_config)?;
        let serving_config = &resolved_serving_config;
        // Read unconditionally: the ONLY reader lives behind
        // `#[cfg(all(feature = "metal-output-placement", target_os =
        // "macos"))]` below, so a build without that cfg combination never
        // reads this parameter otherwise, and would warn on it as unused.
        let _ = force_two_range;
        let seed_cached_len = seed.as_ref().map_or(0, PrefixState::len);
        // Validate the complete prompt before allocating caches or dispatching
        // the first chunk. Generated rows are still checked as they arrive.
        apply_serving_config(serving_config, seed_cached_len + ids.len())?;
        // Use the unresolved suffix only. Fresh mappings and shared slots
        // have no release marker, and short decode turns stay demand-paged.
        #[cfg(all(unix, feature = "gpu"))]
        if self.has_experts && runtime.uses_gpu() && max_tokens != 0
            && serving_config.prefill.expert_read_ahead_min != 0
            && ids.len() >= serving_config.prefill.expert_read_ahead_min
        {
            let queued: usize = self.weights.packed_owned().iter()
                .map(|(_, bytes, _)| bytes.prefetch_released())
                .sum();
            speculative_stats.expert_prefetch_bytes += queued as u64;
        }
        // Reuse the owned prefix buffer for history and eventual handoff.
        let mut seed = seed;
        // The repetition-penalty filter's own window: prompt tokens included,
        // matching upstream (`tools/main/main.cpp:725` feeds prompt tokens
        // through the same `common_sampler_accept` generated tokens use), grown
        // by one id every decode step below. `sample_config`/`rng` are built
        // once and threaded through every step -- the same seeded
        // `fastrand::Rng` this workspace already uses for every other
        // deterministic-by-seed pipe, drawn from progressively rather than
        // reseeded per token, mirroring upstream's own one-`std::mt19937`-per-
        // sampler-chain lifetime (`proxima_tokenizer::sample`'s own doc).
        let mut token_history = seed
            .as_mut()
            .map_or_else(Vec::new, |state| core::mem::take(&mut state.ids));
        token_history.extend_from_slice(&ids);
        let initial_history_len = token_history.len();
        let repeat_window = serving_config.repeat_last_n.max(0) as usize;
        let sample_config = SamplingConfig {
            temperature: serving_config.temperature,
            top_k: serving_config.top_k,
            top_p: serving_config.top_p,
            min_p: serving_config.min_p,
            repeat_penalty: serving_config.repeat_penalty,
            frequency_penalty: serving_config.frequency_penalty,
            presence_penalty: serving_config.presence_penalty,
        };
        let mut rng = fastrand::Rng::with_seed(serving_config.seed);
        let suppressed_ids = suppressed_eog_ids(&self.vocab, serving_config.ignore_eos);

        // Persistent device-resident KV: only reachable when this build was
        // compiled with `metal-output-placement`, this checkpoint built a
        // single-range program (`LoadedModel::single_range`'s own doc --
        // `None` for any mixture-of-experts or recurrent-interval checkpoint), this
        // call's own `ServingConfig` selected the Metal backend
        // (`runtime.is_metal()`), AND the caller did not ask to force the
        // two-range path (`force_two_range`). [`Self::prefill_prefix`]/
        // [`Self::generate_from_prefix`] always set `force_two_range: true`
        // -- the placed-kv path's own [`SingleRangeProgram`] never leaves a
        // host-side [`LayerCacheState`] to report as a [`PrefixState`], so
        // it is not eligible for either primitive regardless of whether
        // this checkpoint would otherwise take it. Every other caller
        // (ordinary `generate`/`generate_streaming`, `seed: None`) is
        // unaffected: CPU decode, any MoE checkpoint, and the recurrent-interval hybrid
        // path always fall through to the two-range `layer_roots` path
        // below, byte-for-byte unchanged.
        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
        {
            let key_stores_graph_output =
                kv_cache_format::stores_graph_output(&serving_config.kv_cache_key_quant);
            let reason = if force_two_range {
                "force_two_range"
            } else if !runtime.is_metal() {
                "backend_not_metal"
            } else if !key_stores_graph_output {
                "key_cache_not_graph_output"
            } else if self.single_range.is_none() {
                "no_single_range_program"
            } else {
                "all_gates_passed"
            };
            debug!(
                key_format = ?serving_config.kv_cache_key_quant,
                value_format = ?serving_config.kv_cache_value_quant,
                key_stores_graph_output,
                has_single_range_program = self.single_range.is_some(),
                chosen = reason == "all_gates_passed",
                reason,
                "single_range_decision: the placed-kv single-range path runs only when every gate passes"
            );
        }
        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
        if !force_two_range
            && runtime.is_metal()
            && kv_cache_format::stores_graph_output(&serving_config.kv_cache_key_quant)
            && let Some(single_range) = &self.single_range
        {
            let mut placed_token_error: Option<InteropError> = None;
            let mut placed_on_token = |event: TokenEvent<'_>| match poll_ready_decode(async {
                Ok(token_producer.produce(event).await)
            }) {
                Ok(flow) => flow,
                Err(error) => {
                    placed_token_error = Some(error);
                    ControlFlow::Break(())
                }
            };
            let (generated_ids, text, stopped_by_eos) = self.run_decode_loop_placed_kv(
                single_range,
                ids,
                token_history,
                repeat_window,
                sample_config,
                rng,
                max_tokens,
                serving_config,
                runtime,
                token_override,
                logits_sink,
                &mut placed_on_token,
            )?;
            if let Some(error) = placed_token_error {
                return Err(error);
            }
            // No host-side `LayerCacheState` exists on this path -- the
            // KV cache never left the device (`SingleRangeProgram`'s own
            // doc) -- so there is nothing real to report here. Callers
            // that need a real [`PrefixState`] set `force_two_range: true`
            // and never reach this branch at all.
            return Ok((
                generated_ids,
                text,
                stopped_by_eos,
                PrefixState {
                    ids: Vec::new(),
                    layer_caches: Vec::new(),
                    cached_len: 0,
                },
            ));
        }

        // I11 scheduling level 2: phase scheduling, independent of the
        // admission and residency levels (`ServingConfig::phase_schedule`'s
        // own doc names this as the one site that consults it). Checked
        // here, at this driver's own entry, before any of the decode-loop
        // state below is built, rather than after -- a config this call
        // cannot serve fails before paying for cache-name derivation, SSM
        // buffer allocation, or sidecar scratch construction, not partway
        // through it.
        if !serving_config.phase_schedule.prefill_before_decode {
            return Err(InteropError::UnsupportedServingConfig(
                "phase_schedule.prefill_before_decode=false: interleaving prefill and decode \
                 steps across sequences is not implemented yet"
                    .into(),
            ));
        }
        let one_evaluation_prefill_requested = prefill_one_evaluation_requested(serving_config);

        // The program's own declared `Op::Input` leaves are the single
        // source of truth for which cache shape each layer needs fed --
        // never `self.layer_roots[layer]`'s own discriminant, which a
        // config-edited descriptor can tag inconsistently with the ops it
        // actually emitted (see `DeclaredCacheKind`'s own doc). The SAME
        // derivation [`Self::forward_node_values_on_backend`] calls, so
        // cache leaf names are never hard-coded twice.
        let (cache_names, layer_row_widths) = self.layer_cache_layout();
        #[cfg(feature = "gpu")]
        let moe_pre_gather_requested =
            moe_pre_gather_enabled(serving_config.moe_pre_gather, expert_protocol);
        #[cfg(feature = "gpu")]
        let monolithic_high_mmap_requested = moe_pre_gather_requested
            && runtime.uses_gpu()
            && serving_config.moe_monolithic_high_mmap;
        #[cfg(not(feature = "gpu"))]
        let monolithic_high_mmap_requested = false;
        #[cfg(feature = "gpu")]
        if moe_pre_gather_requested && !monolithic_high_mmap_requested {
            // A whole-checkpoint MTLBuffer makes mmap look cheap while still
            // charging every expert byte to Metal's working set.  Routed
            // execution supplies only selected experts through the typed
            // source table, so dense tensors must use bounded per-tensor
            // buffers instead of retaining the 24 GB checkpoint mapping.
            omega::backend::unregister_checkpoint_mapping(self.checkpoint_mapping);
        }
        let positions_needed = seed_cached_len + ids.len() + max_tokens;
        let draft_limit =
            speculative_draft_limit(serving_config, forced_draft_width).unwrap_or(0);
        let ring_slack = ring_slack_rows(serving_config, forced_draft_width);
        // a step starts with fewer than max_tokens emitted, so its merged length
        // is at most positions_needed - 1 + draft_limit; one more row of slack
        // would push a prompt that ends on a bucket edge into the next bucket
        let kv_capacity = kv_extent(
            positions_needed + draft_limit,
            self.serving_context_length(serving_config)? as usize,
            serving_config.kv_bucket_tokens,
        );
        let mut layer_caches: Vec<LayerCacheState> = match seed {
            Some(state) => state.layer_caches,
            None => self.fresh_layer_caches(
                &KvFormats::of(serving_config),
                cache_names,
                layer_row_widths,
                positions_needed,
                ring_slack,
            )?,
        };
        // a resident start's host rows are never read, so a ring is not grown to hold rows the device has
        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
        let resident_start = runtime.resident_start.take();
        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
        let hollow_host_caches = resident_start.is_some();
        #[cfg(not(all(feature = "metal-output-placement", target_os = "macos")))]
        let hollow_host_caches = false;
        if !hollow_host_caches {
            for state in &mut layer_caches {
                if let LayerCacheState::Attention(cache) = state {
                    cache.reserve_ring_rows(positions_needed)?;
                }
            }
        }
        // One [`KvPadScratch`] per layer, reused across every step of this
        // call -- only ever filled for a [`LayerCacheState::Attention`]
        // layer (the only cache shape `gqa_cached_forward_program_with_experts`
        // produces, `LayerCacheRoots`'s own doc), left empty and unread for
        // every `DenseAttention`/`Ssm` layer a recurrent-interval checkpoint carries.
        let mut kv_pad_scratch: Vec<KvPadScratch> = self
            .layer_roots
            .iter()
            .map(|_| KvPadScratch::new(&KvFormats::of(serving_config)))
            .collect::<Result<_, _>>()?;
        // [`DenseAttentionPadScratch`]'s own doc: the `Attention` arm's
        // padding above is not enough on its own -- a `DenseAttention` layer
        // shares the identical `Extent::Symbolic(1)` slot, so it needs the
        // same treatment or a bucketed `symbols[1]` reads past a shorter,
        // unpadded buffer on every recurrent-interval checkpoint.
        let mut dense_attention_pad_scratch: Vec<DenseAttentionPadScratch> = self
            .layer_roots
            .iter()
            .map(|_| DenseAttentionPadScratch::new())
            .collect();

        // I11 scheduling level 3: per-layer expert residency, independent
        // of the pool-wide budget below (`ServingConfig::
        // expert_residency_schedule`'s own doc names this as the one site
        // that consults it).
        let per_layer_residency_budget = serving_config
            .expert_residency_schedule
            .per_layer_budget_bytes;
        if per_layer_residency_budget != 0 {
            return Err(InteropError::UnsupportedServingConfig(format!(
                "expert_residency_schedule.per_layer_budget_bytes={per_layer_residency_budget}: \
                 a per-layer residency pool separate from moe_residency_budget_bytes is \
                 not implemented yet"
            )));
        }

        // DynaExq observes the real routed expert ids produced by the graph.
        // The fixed matrix keeps policy state bounded and is enabled only
        // when the model owns a low-codec sidecar and the caller supplies a
        // high-precision residency budget.
        let residency_budget = serving_config.moe_residency_budget_bytes;
        let mut moe_residency =
            if expert_protocol && self.expert_sidecar.is_some() && residency_budget > 0 {
                Some(crate::residency::ExpertResidency::new(
                    crate::residency::ResidencyConfig {
                        budget_bytes: residency_budget,
                        high_bytes_per_expert: self.expert_sidecar.as_ref().map_or(
                            0,
                            crate::expert_sidecar::MappedExpertSidecar::high_bytes_per_expert,
                        ),
                        high_threshold: serving_config.moe_high_precision_threshold,
                        ..crate::residency::ResidencyConfig::default()
                    },
                    self.architecture.block_count as usize,
                    self.architecture.expert_count as usize,
                ))
            } else {
                None
            };

        let program_has_recurrent_state = cache_names
            .iter()
            .any(|names| matches!(names, LayerCacheNames::Ssm { .. }));
        // recurrent state is device-resident on every placing backend; the only
        // inputs are the backend and (per layer) whether the layer owns state.
        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
        let ssm_placement_enabled = runtime.is_metal()
            && !(prediction::requested(serving_config) && moe_pre_gather_requested);
        // The alternate state stores candidate zero. Retain only additional
        // rows needed at the largest verification width seen in this request.
        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
        let mut verify_buffers = Vec::new();
        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
        let ssm_placement_max_layer = None;
        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
        let mut ssm_state_input_nodes = vec![None; cache_names.len()];
        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
        let mut bound_program = None;
        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
        let mut second_is_input = false;
        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
        let mut ssm_state_buffers: Vec<Option<(PlacedBuffer, PlacedBuffer)>> = layer_row_widths
            .iter()
            .map(
                |widths| -> Result<Option<(PlacedBuffer, PlacedBuffer)>, InteropError> {
                    if !ssm_placement_enabled {
                        return Ok(None);
                    }
                    match widths {
                        LayerPadRowWidths::Ssm { state_len, .. } => {
                            let byte_length = state_len * core::mem::size_of::<f32>();
                            let input = allocate_placed_buffer(byte_length)?;
                            let output = allocate_placed_buffer(byte_length)?;
                            Ok(Some((input, output)))
                        }
                        _ => Ok(None),
                    }
                },
            )
            .collect::<Result<_, _>>()?;
        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
        for ((buffer, widths), layer) in ssm_state_buffers
            .iter()
            .zip(layer_row_widths)
            .zip(&layer_caches)
        {
            if let (Some((input, output)), LayerPadRowWidths::Ssm { state_len, .. }) =
                (buffer, widths)
            {
                let byte_length = state_len * core::mem::size_of::<f32>();
                if seed_cached_len == 0 {
                    omega::metal::zero_placed_buffer(input, byte_length)?;
                } else if let LayerCacheState::Ssm(cache) = layer
                    && cache.state.len() == *state_len
                {
                    omega::try_write_placed_buffer_host(input, 0, &cache.state)?;
                } else {
                    return Err(InteropError::UnsupportedServingConfig(
                        String::from("missing recurrent state for the supplied prefix"),
                    ));
                }
                omega::metal::zero_placed_buffer(output, byte_length)?;
            }
        }

        // The caller's own knowledge of which named blocks are STATIC --
        // bound once in `LoadedModel::load` and never mutated again -- fixed
        // for this whole call, unlike `ids`/`eps`/`rope_cos`/`rope_sin` and
        // the KV cache's own blocks below, which change every step. This is
        // exactly the distinction `BackendRuntime::evaluate` hands to
        // `mark_resident` so the Metal driver's device-buffer cache can tell
        // "same name, same bytes" apart from "same name, new bytes" without
        // ever keying on name itself (`omega::metal::Plan::mark_resident`'s
        // own doc). Computed once, not per token: these names never change.
        // Ask the target for its index range and memory policy. Only start
        // the host producer when a step actually needs selected rows.
        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
        let host_rows_executes = runtime.uses_gpu().then(omega::msl::executes);
        #[cfg(not(all(feature = "metal-output-placement", target_os = "macos")))]
        let host_rows_executes = (cfg!(feature = "cuda") && runtime.uses_gpu())
            .then(|| Executes::BASE.with_memory(proxima_tensor::DeviceMemory::Separate));
        let host_rows_executes = host_rows_executes.or_else(|| self.affine_rows.as_ref().map(|_| Executes::BASE));
        let host_rows_max_new = ids.len() as u64;
        // keyed by the source program's `program_hash` (load_model.rs:1675),
        // its content: an address can be reused by a different program
        let mut host_rewrites: BTreeMap<u64, Option<HostRewrite>> = BTreeMap::new();
        let mut host_runtime = None;
        // Each host producer owns one reusable row buffer for this request.
        let mut host_row_results: Vec<(Vec<proxima_numeric::decode::HostElement>, Option<Evaluated>)> = Vec::new();
        let mut packed_row_scratch = Vec::<u8>::new();
        if let Some(executes) = &host_rows_executes {
            host_rows::rewrite_cached(&mut host_rewrites, self.program_hash, || {
                self.host_rewrite_for(executes, &self.program, host_rows_max_new)
            })?;
        }
        let main_hoisted: &[Hoisted] = host_rewrites
            .get(&self.program_hash)
            .and_then(Option::as_ref)
            .map_or(&[], |(_, _, hoisted)| hoisted.as_slice());
        #[cfg(feature = "gpu")]
        if runtime.uses_gpu() {
            let prefix = host_rows::device_prefix(
                self.checkpoint_mapping, &self.weights, main_hoisted, omega::backend::no_copy_alignment(),
            );
            if omega::backend::set_checkpoint_prefix(self.checkpoint_mapping, prefix) {
                #[cfg(all(feature = "metal", target_os = "macos"))]
                crate::mapping_residency::advise_partition(self.checkpoint_mapping, prefix);
            }
        }
        let resident_names: BTreeSet<&str> = self.resident_names_except(main_hoisted);

        let prompt_token_count = ids.len();
        let mut serving: Option<ServingState<u32, usize>> =
            Some(ServingState::start(ids, seed_cached_len));
        let vocab_size = self.architecture.vocab as usize;
        // Reused across every step ([`sliding_rope_inputs`]'s
        // output) -- cleared, never reallocated from scratch, at the top of
        // each closure invocation below.
        let mut step_input_scratch: Vec<StepInput> = Vec::new();
        let mut ple_rows_scratch: Vec<i32> = Vec::new();
        let needs_ple_rows = has_hashed_rows(&self.program);
        #[cfg(all(feature = "gpu", feature = "proxima-storage", unix))]
        let mut row_hints = (Vec::<i32>::new(), Vec::<usize>::new());
        // A rewrite can hoist different tables. Keep only the current graph's
        // borrowed descriptors, never the step-local KV or activation views.
        let mut weight_program = None;
        let mut weight_blocks = Vec::new();
        let mut binding_scratch = Vec::new();
        let mut roots: Vec<NodeId> = Vec::new();
        let mut delta_program = None;
        let mut delta_symbols = None;
        let mut delta_nodes = Vec::new();
        let mut gdn_prefill_zero_scratch: Vec<f32> = Vec::new();
        let mut moe_pre_gather_plan: Option<PreGatherPlan> = None;
        #[cfg(feature = "moe-expert-prefetch")]
        let mut moe_route_history =
            vec![MoeRouteHistory::default(); self.architecture.block_count as usize];
        #[cfg(feature = "moe-expert-prefetch")]
        let moe_expert_prefetch_enabled =
            moe_expert_prefetch_requested(serving_config.moe_expert_prefetch);
        #[cfg(feature = "moe-expert-prefetch")]
        let mut moe_prefetch_prediction_count = 0usize;
        #[cfg(feature = "moe-expert-prefetch")]
        let mut moe_prefetch_hit_count = 0usize;
        #[cfg(feature = "moe-expert-prefetch")]
        let mut moe_prefetch_overfetch_count = 0usize;
        #[cfg(feature = "moe-expert-prefetch")]
        let mut moe_prefetch_advice_events = 0usize;
        #[cfg(feature = "moe-expert-prefetch")]
        let mut moe_prefetch_advised_bytes = 0u64;
        let mapped_window_capacity = self.expert_sidecar.as_ref().map_or([0; 3], |sidecar| {
            sidecar.mapped_window_capacity(self.architecture.expert_used_count as usize)
        });
        let mut sidecar_read_scratch =
            crate::expert_sidecar::ExpertSidecarReadScratch::with_high_cache_limit_and_window_capacity(
                usize::try_from(residency_budget).unwrap_or(0),
                mapped_window_capacity,
            )?;
        // ROW 427 named the reason a `single_position_step` architecture's
        // `new_count > 1` prefill used to split into `prompt_token_count`
        // one-position evaluations: the compiled decode program's own `s`
        // axis is `Extent::Symbolic(0)`, and
        // `proxima_tensor::spec::append_delta_net_mixer_with_taps_and_layout`'s
        // squeeze-reduce silently sums across positions for anything but a
        // literal `Extent::Static` axis. `self.recurrent_routed_interval_hparams`
        // (`Self::load`'s bind site) is the seam meant to fix it:
        // `recurrent_routed_interval_forward_program_at_width` builds a SECOND program with
        // `s` pinned to `Extent::Static(prompt_token_count)`, which reaches
        // that same builder's M>1 branch instead. That branch is proven
        // correct in isolation (`spec.rs`'s own oracle,
        // `qwen35_ssm_mixer_one_evaluation_matches_repeated_single_position_steps`,
        // exact agreement at a synthetic shape) but NOT YET on the real
        // `qwen3.6:35b-a3b` checkpoint at real GQA width: the real-checkpoint
        // oracle (`qwen35moe_one_evaluation_prefill_real_model`, this
        // module, below) currently measures the decoded text diverging and
        // the first GDN layer's own `block_output` already off by ~5x
        // relative to its own row norm -- a real numeric defect, not yet
        // root-caused. `PROXIMA_PREFILL_ONE_EVALUATION=1` is therefore the
        // OPT-IN escape hatch (default OFF, so every existing caller keeps
        // the proven split-loop behavior): built once here, never per step,
        // since `prompt_token_count > 1` is only ever true on the prompt's
        // own first step. `one_evaluation_prefill_requested` itself is
        // resolved once, at this call's own driver entry, above.
        // Sarathi/chunked-prefill (I9): split the prompt into
        // `serving_config.prefill_chunk_positions`-sized windows instead of
        // one whole-prompt evaluation, so peak activation memory is bounded
        // by the chunk width rather than `prompt_token_count`. `0` (the
        // field's own default) keeps the single whole-prompt chunk, byte-
        // for-byte the prior behavior. `cached_len` (below) already carries
        // KV state across these chunks the same way it carries it across
        // the one-position split loop.
        use super::pooled_cache::IndexBatch;
        let indexed = self.indexed_architecture(serving_config);
        let recent = serving_config.attention.read == crate::ReadSpec::IndexedRecent;
        let chunk_width = match serving_config.prefill_chunk_positions {
            0 => prompt_token_count.max(1),
            width => width,
        };
        let mut one_evaluation_prefill_programs =
            arrayvec::ArrayVec::<Cow<'_, ChunkWidthProgram>, PREFILL_WIDTHS>::new();
        if indexed.is_none() && self.single_position_step
            && prompt_token_count > 1
            && one_evaluation_prefill_requested
            && let Some(hparams) = self.recurrent_routed_interval_hparams.as_ref()
        {
            let stage = PrefillWidth { graphs: &self.prefill_graphs, hparams };
            for width in prefill_chunk_widths(prompt_token_count, chunk_width) {
                one_evaluation_prefill_programs.push(
                    proxima_primitives::driver::block_on(stage.call(width))?,
                );
            }
        }

        // Default-on speculative decode (ngram-simple; `SpeculativeConfig::none()`
        // turns it off) (sliding-pattern-only -- see
        // [`Self::speculative_verify_program`]'s own doc): built once, here,
        // outside the decode loop, matching [`prefill_one_evaluation_requested`]'s
        // own config-gate shape. `DrafterSet` drives every enabled n-gram type in llama.cpp's own
        // priority order (`drafter.rs`'s own doc); `model_proposer` is the draft
        // model's rows when `with_draft_model` loaded one. `begin` trains `ngram-map`/`ngram-mod`'s own index over
        // the full prompt seen so far (`token_history` already holds
        // `seed_ids` + `ids` at this point in the function).
        let drafter_context_length = self.serving_context_length(serving_config)?;
        let mut drafter_set =
            DrafterSet::build(&serving_config.speculative, drafter_context_length as usize);
        drafter_set.begin(&token_history);
        // A ring cache carried in from a call that ran without speculation
        // has no slack to rewind into ([`rings_cover_speculation`]), so
        // speculation stays off for that call rather than rewinding inexactly.
        // Pre-gather schedules have no per-position placement contract.
        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
        let unsupported_placement =
            moe_pre_gather_requested && ssm_state_buffers.iter().any(Option::is_some);
        #[cfg(not(all(feature = "metal-output-placement", target_os = "macos")))]
        let unsupported_placement = false;
        // The target retains the full prefix. Only the proposal head starts
        // a fresh KV segment at the first newly evaluated residual.
        // Both checkpoint forms stop at the cache boundary. Preparing the
        // shifted proposal rows needs target residuals, but no vocabulary
        // projection or sampled token. Cacheless graphs still run the FSM.
        let checkpoint_only = !self.layer_roots.is_empty()
            && matches!(replay, Some(prediction::Replay::Checkpoint | prediction::Replay::Prepare(_)));
        let needs_prediction = !checkpoint_only || matches!(replay, Some(prediction::Replay::Prepare(_)));
        let mut prediction = if needs_prediction
            && prediction::requested(serving_config)
            && prompt_token_count != 0
        {
            let head = self
                .prediction
                .as_ref()
                .ok_or(InteropError::InvalidRecurrentConfig {
                    reason: "load with prediction enabled before requesting drafts",
                })?;
            let origin = prediction::replay_origin(
                seed_cached_len,
                prompt_token_count,
                serving_config.speculative.mtp_prefill_rows,
            );
            Some(prediction::Session::new(head, &self.weights, origin))
        } else {
            None
        };
        let prepare_prefix = match replay {
            Some(prediction::Replay::Resume(seed)) => {
                if let Some(session) = prediction.as_mut() {
                    session.resume(seed, seed_cached_len, serving_config.speculative.mtp_prefill_rows);
                }
                None
            }
            Some(prediction::Replay::Prepare(slot)) => Some(slot),
            Some(prediction::Replay::Checkpoint) | None => None,
        };
        let speculative_enabled = (!drafter_set.is_empty()
            || model_proposer.is_some()
            || forced_draft_width.is_some()
            || prediction.is_some())
            && rings_cover_speculation(&layer_caches, draft_limit)
            && !(self.recurrent_speculative_verify.is_some() && unsupported_placement);
        if speculative_enabled
            && !kv_cache_format::row_tiled_reads(
                &serving_config.kv_cache_key_quant,
                &serving_config.kv_cache_value_quant,
                u64::from(self.architecture.head_dim),
            )
        {
            return Err(InteropError::UnsupportedServingConfig(alloc::format!(
                "kv_cache_key_quant={:?} kv_cache_value_quant={:?} with speculative decoding: a verify \
step attends several query rows against the cached range through the row-tiled kernel, which does \
not read this cache format; only the single-row decode kernel reads it from the device cache",
                serving_config.kv_cache_key_quant,
                serving_config.kv_cache_value_quant
            )));
        }
        // One draft buffer, reused every step -- every drafter's own
        // `draft()` clears and refills it, never allocates, and never
        // appends onto a stale draft (the "else" branch below clears it
        // explicitly for the steps drafting is not attempted at all, e.g.
        // prefill's `_step == 0`); the caller (this loop) owns the
        // allocation across the whole decode, per each drafter's own doc on
        // the reuse contract.
        let mut speculative_draft: Vec<u32> = Vec::new();
        let history_limit = super::kv_ring::history_limit(serving_config);
        let mut copy_window = prediction::CopyWindow::new(&serving_config.speculative);
        let position_plan = PositionPlan::new(
            self.architecture.head_dim,
            self.architecture.rope_freq_base,
            self.architecture.rms_epsilon,
            self.effective_rope_scaling(serving_config),
        );
        let mut inputs = PositionInputs::default();
        let mut recurrent_verify_programs = BTreeMap::new();

        let mut validated_programs: BTreeSet<u64> = BTreeSet::new();
        // the two-layer cache checksum walks whole caches every step; only an enabled debug level pays for it
        #[cfg(feature = "instrument")]
        let cache_checksum_diag = event_enabled(module_path!(), Level::DEBUG);
        // the sliding-pattern family's attention layers keep their KV on the device from the call's first
        // evaluation (`DeviceKv`'s own doc); every other architecture keeps the host path
        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
        let device_kv_eligible =
            self.device_kv_eligible(runtime, serving_config, expert_protocol, &layer_caches);
        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
        debug!(
            key_format = ?serving_config.kv_cache_key_quant,
            value_format = ?serving_config.kv_cache_value_quant,
            device_kv_eligible,
            backend_metal = runtime.is_metal(),
            ring_write_offset = self.ring_write_offset as u64,
            experts = expert_protocol,
            greedy_on_device_candidate = device_kv_eligible && max_tokens > 1,
            "device_kv_eligibility: attention layers keep kv on device only for a metal, ring-free, non-moe, attention-or-shared layer set"
        );
        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
        let device_kv_decode_rows = draft_limit + 1;
        // the widest evaluation of the call, a prefill batch included: the first evaluation
        // places its K and V rows straight into the device buffers instead of reading them back
        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
        let device_kv_step_rows = device_step_rows(serving_config, draft_limit, prompt_token_count);
        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
        let device_kv_early_adopt = self.device_kv_early_adopt(serving_config);
        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
        let mut device_kv: Option<DeviceKv> = None;
        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
        let mut device_kv_leaves_decode: Option<Vec<Option<KvLeafNodes>>> = None;
        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
        let mut device_kv_leaves_verify: Option<Vec<Option<KvLeafNodes>>> = None;
        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
        let mut device_kv_leaves_prefill: Option<Vec<Option<KvLeafNodes>>> = None;
        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
        let mut device_resident_flags: Vec<bool> = Vec::new();
        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
        let mut device_kv_attempted = false;
        // the caller's resident slot stands in for the adoption below: its rows are the first `keep`
        // positions, which the hollow host caches of the seed never held, so no host read of those
        // layers can see rows the device has not (every reader already skips a device-resident layer)
        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
        if let Some((device, keep)) = resident_start {
            // `admit_resident` already checked eligibility through `device_kv_eligible`, so only the
            // seed's length can still disagree with the slot
            if keep != seed_cached_len {
                return Err(InteropError::UnsupportedServingConfig(alloc::format!(
                    "a resident start keeping {keep} positions reached a loop seeded with {seed_cached_len}"
                )));
            }
            device_resident_flags = device.resident_layers();
            device_kv = Some(device);
            device_kv_attempted = true;
        }
        // keyed by the source program hash: the program with its K and V roots cast to the layout the cache stores
        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
        let mut direct_kv_rows = runtime.programs.take_direct_kv((
            serving_config.kv_cache_key_quant,
            serving_config.kv_cache_value_quant,
        ));
        // plain greedy ends on the device: the pick is the last ops of the program and the
        // host reads one index (`greedy_device.rs`); everything that needs the row keeps the host path
        // a one-token call never repays it: the greedy program is its own plan, and a prefill restore
        // landing between sampled drafts would evict their cached plan and rebuild it for nothing
        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
        let greedy_on_device = (device_kv_eligible
            || (program_has_recurrent_state
                && ssm_placement_enabled
                && !moe_pre_gather_enabled(serving_config.moe_pre_gather, expert_protocol)))
            && max_tokens > 1
            && matches!(logits_sink, LogitsSink::Discard)
            && sample_config.temperature <= 0.0
            && sample_config.min_p <= 1.0
            && sample_config.repeat_penalty == 1.0
            && sample_config.frequency_penalty == 0.0
            && sample_config.presence_penalty == 0.0
            && std::env::var_os("PROXIMA_LOGITS_DIAG").is_none();
        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
        let mut greedy_program: Option<GreedyProgram> = None;
        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
        let mut greedy_declined = false;

        let block_tokens = serving_config.prompt_cache.block_tokens as usize;
        let seal_horizon_rows = serving_config.prompt_cache.seal_horizon_rows as usize;
        let summarizer = self.block_summarizer;
        let mut generated_ids: Vec<u32> = Vec::with_capacity(max_tokens);
        let mut stopped_by_eos = false;
        let mut pending_bytes: Vec<u8> = Vec::new();
        let mut unigram_leading_space_trimmed = false;
        let mut settled_tokens: Vec<u32> = Vec::with_capacity(draft_limit + 1);
        let mut undelivered = 0usize;
        let host_timing = std::env::var_os("PROXIMA_CUDA_HOST_TIMING").is_some();
        let dense_digest = std::env::var_os("PROXIMA_DEBUG_DENSE_DIGEST").is_some();
        let dense_graph = dense_digest && std::env::var_os("PROXIMA_DEBUG_DENSE_GRAPH").is_some();
        let loop_started = std::time::Instant::now();
        let mut previous_eval_done: Option<std::time::Instant> = None;
        host_timing_mark("decode_loop_start");
        let mut step = 0usize;
        let mut carried_layers: Vec<(usize, NodeId)> = Vec::new();
        let mut carried_program = 0u64;
        let kv_carry_eligible = kv_cache_format::carry_admitted(
            &serving_config.kv_cache_key_quant,
            &serving_config.kv_cache_value_quant,
        ) && layer_caches.iter().all(|state| match state {
            LayerCacheState::Attention(cache) => cache.ring.is_none(),
            _ => true,
        });
        debug!(
            key_format = ?serving_config.kv_cache_key_quant,
            value_format = ?serving_config.kv_cache_value_quant,
            key_stores_graph_output = kv_cache_format::stores_graph_output(&serving_config.kv_cache_key_quant),
            no_ring_attention = layer_caches.iter().all(|state| match state {
                LayerCacheState::Attention(cache) => cache.ring.is_none(),
                _ => true,
            }),
            kv_carry_eligible,
            runtime_carries_state_on_device = runtime.carries_state_on_device(),
            experts = expert_protocol,
            "kv_carry_decision: kv carry needs a binary32 cache, no ring and a device-carrying runtime, and is skipped per step when that step runs the segmented pre-gather path"
        );
        let mut kv_carried: Vec<KvCarryLeaf> = Vec::new();
        let mut kv_carried_layers: Vec<bool> = vec![false; layer_caches.len()];
        let mut kv_carry_program = 0u64;
        let mut kv_carry_step_reported: Option<bool> = None;
        let mut kv_live = false;
        'decode: while step < max_tokens {
            let mut pending_verify = None;
            let indexed_verify;
            settled_tokens.clear();
            'evaluate: {
                #[cfg(all(feature = "instrument", feature = "metal", target_os = "macos"))]
                omega::set_capture_step(step as u64);
                let mut state = serving.take().ok_or(ServingFsmError::IllegalTransition {
                    attempted: "evaluate_without_state",
                })?;
                let mut cached_len = match &state {
                    ServingState::Prefill { cache, .. } | ServingState::Decode { cache, .. } => {
                        *cache
                    }
                    _ => {
                        return Err(ServingFsmError::IllegalTransition {
                            attempted: "evaluate_from_settled_state",
                        }
                        .into());
                    }
                };
                let decoding_from = match &state {
                    ServingState::Decode { last, .. } => Some(*last),
                    _ => None,
                };
                let mut model_drafted = false;
                let mut predicted = false;
                let mut byte_tail = 0usize;
                // Speculative decode's draft half (`drafter.rs`'s
                // `DrafterSet`, a faithful port of llama.cpp's own
                // `common_speculative_draft` priority walk, then the draft
                // model's proposer when no n-gram type drafted): only attempted on a
                // genuine one-token decode step (`ServingState::Decode`,
                // never the prompt's own `Prefill`) with a
                // real cache to draft against (`cached_len > 0`) and a
                // sliding-pattern-only verify program bound at load time
                // (`Self::speculative_verify_program`'s own doc). Every
                // `ServingConfig` is eligible now -- the verify branch below
                // selects each row through `select_decoded_token`, the SAME
                // per-step selection the non-speculative branch uses, so a
                // draft only ever survives when it equals what plain decode
                // would have produced at that step; a config that makes
                // speculation rarely pay off (a forced `token_override`, a
                // high temperature) still emits the correct token, just via
                // the correction/bonus row instead of an accepted draft.
                // `next_ids[0]` is `sampled` in the C++ signature. It is
                // ALREADY the last element of `token_history` here: the
                // producing step pushed it the moment it was selected
                // (`token_history.push(token_id)` below, or the verify
                // readout's own per-row push), one full step before this
                // step ever runs, so it is available to feed forward as
                // `next_ids`. Every drafter's own contract is that `history`
                // excludes `sampled` (`ngram_simple_draft`'s own module doc:
                // "every token generated so far, NOT including the token
                // just sampled") -- passing `token_history` unsliced
                // duplicates that tail token into the trailing pattern,
                // which can never match a real earlier occurrence and
                // silently drafted nothing on every real decode step (a real
                // the E2B checkpoint run measured `speculative_verify_steps == 0`
                // end to end before this was fixed). `saturating_sub(1)`
                // degrades to an empty slice rather than panicking on the
                // (unreached, guarded by `cached_len > 0` above)
                // empty-history edge.
                if let Some(sampled) = decoding_from
                    && speculative_enabled
                    && cached_len > 0
                    && (self.speculative_verify_program.is_some()
                        || self.recurrent_speculative_verify.is_some())
                {
                    // `forced_draft_width` (this function's own doc)
                    // bypasses every real drafter: `speculative_bench`'s
                    // verify-width sweep needs an EXACT width k+1, which a
                    // real n-gram match can only approximate. The value
                    // repeated is irrelevant to what this measures (only the
                    // verify program's own shape at that width), so the
                    // just-sampled token is reused -- a real vocab id,
                    // avoiding an out-of-range lookup.
                    let step_draft_limit = draft_limit_for_step(
                        drafter_context_length as usize,
                        cached_len,
                        max_tokens,
                        step,
                    );
                    let step_draft_limit = if indexed.is_some() {
                        step_draft_limit.min(IndexBatch::MAX_DRAFT)
                    } else {
                        step_draft_limit
                    };
                    if let Some(forced_width) = forced_draft_width {
                        speculative_draft.clear();
                        speculative_draft
                            .resize(usize::from(forced_width).min(step_draft_limit), sampled);
                    } else {
                        let history_len = token_history.len().saturating_sub(1);
                        drafter_set.draft(
                            &token_history[..history_len],
                            sampled,
                            step_draft_limit.min(history_limit).min(
                                super::kv_ring::history_verify_batch(&serving_config.speculative),
                            ),
                            &mut speculative_draft,
                        );
                        if speculative_draft.is_empty()
                            && let Some(propose) = model_proposer.as_deref_mut()
                        {
                            propose(&token_history, step_draft_limit, &mut speculative_draft)?;
                            model_drafted = !speculative_draft.is_empty();
                        }
                        if speculative_draft.is_empty()
                            && step_draft_limit > 0
                            && let Some(session) = prediction.as_mut()
                        {
                            let settings = &serving_config.speculative;
                            let pair = prediction::paired(settings)
                                && step_draft_limit.min(history_limit) > 1;
                            let available = step_draft_limit.min(history_limit);
                            let span = copy_window.span(available);
                            if span > 2 && span != prediction::COPY_ROWS && available >= span
                                && prediction::long_copy(
                                    &mut session.index, &self.vocab, &token_history,
                                    settings.mtp_byte_suffix, span, &mut speculative_draft,
                                ).await?
                            {
                                byte_tail = span;
                            } else if available >= prediction::COPY_ROWS
                                && span >= prediction::COPY_ROWS
                                && let Some(ids) = prediction::byte_span::<{ prediction::COPY_ROWS }>(
                                    &mut session.index, &self.vocab, &token_history,
                                    settings.mtp_byte_suffix,
                                ).await?
                            {
                                byte_tail = ids.len();
                                speculative_draft.extend_from_slice(&ids);
                            } else if pair && let Some(ids) = prediction::byte_span::<2>(
                                &mut session.index, &self.vocab, &token_history,
                                settings.mtp_byte_suffix,
                            ).await? {
                                byte_tail = ids.len();
                                speculative_draft.extend_from_slice(&ids);
                            } else {
                                let mut proposal = prediction::Proposal {
                                    pass: if pair {
                                        prediction::Pass::First
                                    } else {
                                        prediction::Pass::Single
                                    },
                                    session: core::marker::PhantomData,
                                    positions: &position_plan,
                                    history: &token_history,
                                    capacity: kv_capacity.saturating_sub(session.origin),
                                    bucket: serving_config.kv_bucket_tokens,
                                    factors: rope_freq_factors(&self.weights),
                                };
                                let missing = || InteropError::InvalidRecurrentConfig {
                                    reason: "missing prediction token",
                                };
                                let first = proposal.call((session, runtime)).await?.ok_or_else(missing)?;
                                speculative_draft.push(first);
                                if pair {
                                    let continuation = prediction::byte_continuation(
                                        &mut session.index,
                                        &self.vocab,
                                        &token_history,
                                        &speculative_draft,
                                        settings.mtp_byte_suffix,
                                    )
                                    .await?;
                                    let second = if let Some(id) = continuation {
                                        byte_tail = 1;
                                        session.discard_tentative();
                                        id
                                    } else {
                                        proposal.pass = prediction::Pass::Last(first);
                                        proposal.call((session, runtime)).await?.ok_or_else(missing)?
                                    };
                                    speculative_draft.push(second);
                                }
                            }
                            predicted = true;
                        }
                    }
                } else {
                    speculative_draft.clear();
                }
                let speculative_step = !speculative_draft.is_empty();
                let verify_width = if speculative_step {
                    1 + speculative_draft.len()
                } else {
                    0
                };
                indexed_verify = indexed.filter(|_| speculative_step).map(|h| {
                    IndexBatch::compile(h, cached_len, verify_width, self.effective_rope_scaling(serving_config),
                        rope_freq_factors(&self.weights), true, recent)
                }).transpose()?;
                let verification = if !speculative_step || indexed_verify.is_some() {
                    None
                } else if let Some(descriptor) = self.recurrent_speculative_verify.as_ref() {
                    let lookup = VerifyWidth {
                        descriptor,
                        width: verify_width,
                        prepared: self.prediction.as_ref().map(|head| &head.verification),
                    };
                    Some(lookup.call(&mut recurrent_verify_programs).await?)
                } else {
                    None
                };
                let (recurrent_verify, recurrent_verify_hash) =
                    if let Some(batch) = &indexed_verify {
                        let graph = batch.graph();
                        (Some(graph), program_hash(&graph.program))
                    } else {
                        verification.map_or((None, 0), |(forward, hash)| (Some(forward), *hash))
                    };
                if speculative_step {
                    state = state.enter_verify(core::mem::take(&mut speculative_draft))?;
                }
                let verified_draft: &[u32] = match &state {
                    ServingState::Verify { draft, .. } => draft,
                    _ => &[],
                };
                speculative_stats.record_state(&state);
                let next_ids: &[u32] = match &state {
                    ServingState::Prefill { positions, .. } => positions,
                    ServingState::Decode { last, .. } => core::slice::from_ref(last),
                    _ => &[],
                };
                // ROW 130's own fix, built: every counter this step's
                // `evaluate_ms` decomposition reads is zeroed HERE, at step
                // start, and read back after `evaluate_ticks` below is computed
                // -- a single step's own cost, measured directly inside one
                // process, never inferred by differencing two independent
                // launches' cumulative-since-start counters (that differencing
                // is exact for the integer counts ROW 129 used it for, and NOT
                // for timings -- ROW 130's own postmortem on why it produced a
                // sub-bucket larger than its parent and a negative duration).
                // ROW 427 named the reason a `single_position_step`
                // architecture's `new_count > 1` prefill used to split into
                // `next_ids.len()` one-position evaluations: the compiled
                // decode program's own `s` axis is `Extent::Symbolic(0)`,
                // and `proxima_tensor::spec::append_delta_net_mixer_with_taps_and_layout`'s
                // squeeze-reduce silently sums across positions for
                // anything but a literal `Extent::Static` axis. `self.recurrent_routed_interval_hparams`
                // (`Self::load`'s bind site) is the seam that
                // fixes it: `recurrent_routed_interval_forward_program_at_width` builds a
                // SECOND program with `s` pinned to `Extent::Static(new_count)`,
                // which reaches that same builder's M>1 branch instead
                // (`spec.rs`'s own oracle,
                // `qwen35_ssm_mixer_one_evaluation_matches_repeated_single_position_steps`).
                // Default OFF (this module's own doc, above, on why): only
                // active when `PROXIMA_PREFILL_ONE_EVALUATION=1` was set
                // AND the alt program actually built.
                let one_evaluation_prefill = self.single_position_step
                    && next_ids.len() > 1
                    && one_evaluation_prefill_requested
                    && !one_evaluation_prefill_programs.is_empty();
                let ubatch_chunks =
                    if self.single_position_step || speculative_step || self.layer_roots.is_empty()
                    {
                        1
                    } else {
                        ubatch_prefill_chunks(serving_config.ubatch_size, next_ids.len())
                    };
                let chunked_prefill = ubatch_chunks > 1;
                #[cfg(feature = "metal")]
                if chunked_prefill
                    && ubatch_forgoes_row_kernel(
                        serving_config.ubatch_size,
                        next_ids.len(),
                        omega::sized::TILED_GEMM_MIN_TOKENS as usize,
                    )
                {
                    debug!(
                        step = step as u64,
                        prompt_rows = next_ids.len() as u64,
                        ubatch_size = serving_config.ubatch_size,
                        tiled_gemm_min_tokens = omega::sized::TILED_GEMM_MIN_TOKENS,
                        "ubatch_below_tiled_threshold: every prefill chunk lowers to the matvec path"
                    );
                }
                let indexed_chunk = if one_evaluation_prefill_requested { chunk_width } else { 1 };
                let mut tiles = IndexBatch::tiles(
                    next_ids.len(), indexed_chunk, cached_len,
                    indexed.and_then(|h| h.selection_bound()).unwrap_or_default(),
                );
                let batch_count = if indexed.is_some() && !speculative_step {
                    tiles.clone().count()
                } else if one_evaluation_prefill {
                    next_ids.len().div_ceil(chunk_width)
                } else if chunked_prefill {
                    ubatch_chunks
                } else if self.single_position_step && next_ids.len() > 1 {
                    next_ids.len()
                } else {
                    1
                };
                // Intermediate batches advance the cache and draft state.
                // Only the last batch supplies logits, regardless of how
                // the prompt was partitioned.
                let split_prefill = batch_count > 1;
                let last_batch_index = batch_count - 1;

                let mut token_id: u32 = 0;
                let mut index_plan: Option<(IndexBatch, u64)> = None;
                for batch_index in 0..batch_count {
                    let ids_for_step: &[u32] = if speculative_step {
                        decoding_from.as_slice()
                    } else if indexed.is_some() {
                        &next_ids[tiles.next().expect("counted index tile")]
                    } else if one_evaluation_prefill {
                        let offset = batch_index * chunk_width;
                        &next_ids[offset..offset.saturating_add(chunk_width).min(next_ids.len())]
                    } else if chunked_prefill {
                        let chunk_start = batch_index * serving_config.ubatch_size as usize;
                        let chunk_end =
                            (chunk_start + serving_config.ubatch_size as usize).min(next_ids.len());
                        &next_ids[chunk_start..chunk_end]
                    } else if split_prefill {
                        core::slice::from_ref(&next_ids[batch_index])
                    } else {
                        next_ids
                    };
                    let new_count = ids_for_step.len() + verified_draft.len();
                    #[cfg(all(feature = "gpu", feature = "proxima-storage", unix))]
                    let mut hint_rows = |start: usize, width: usize, index: usize| {
                        let workers = serving_config.prefill.row_workers;
                        let end = start.saturating_add(width).min(token_history.len());
                        if workers != 0 && needs_ple_rows && !speculative_step && start < end
                            && let (Some((_, table)), Some(hashed)) = (&self.affine_rows, &self.ple_rows)
                            && hashed.rows(&token_history, &[], start..end, &mut row_hints.0).is_ok()
                        {
                            let queued = table.prefetch_rows(&row_hints.0, workers, &mut row_hints.1, index);
                            speculative_stats.affine_pages_queued += queued as u64;
                            speculative_stats.affine_lookaheads += u64::from(index > 0);
                        }
                    };
                    #[cfg(all(feature = "gpu", feature = "proxima-storage", unix))]
                    if batch_index == 0 && new_count > 1 {
                        hint_rows(cached_len, new_count, batch_index);
                    }
                    if let Some(h) = indexed.filter(|_| !speculative_step) {
                        let scaling = self.effective_rope_scaling(serving_config);
                        let factors = rope_freq_factors(&self.weights);
                        if !index_plan.as_mut().is_some_and(|(batch, _)| {
                            batch.advance_dense(h, cached_len, new_count, scaling, factors)
                        }) {
                            let batch = IndexBatch::compile(h, cached_len, new_count, scaling, factors, false, recent)?;
                            let hash = program_hash(&batch.graph().program);
                            index_plan = Some((batch, hash));
                        }
                    }
                    let indexed_step = index_plan.as_ref().map(|(batch, _)| batch);
                    let index_batch = indexed_step.or(indexed_verify.as_ref());
                    let indexed_graph = indexed_step.map(IndexBatch::graph);
                    // A SHARED borrow of the precomputed alt program(s)
                    // (`one_evaluation_prefill_programs`, built once before
                    // this closure, one per distinct chunk width -- never
                    // per step, since `next_ids.len() > 1` is only ever true
                    // on `step == 0`) rather than a swap into `self`'s own
                    // fields: this closure only holds `&self`, and
                    // `self.resident_names()`'s own borrowed `BTreeSet<&str>`
                    // (computed once, above) is already live across every
                    // step, so nothing here may take `&mut self`.
                    // `speculative_step`'s own swap: identical shape to the
                    // `one_evaluation_prefill` swap above, into
                    // `self.speculative_verify_program` instead of a
                    // precomputed chunk-width program -- same weights, same
                    // per-layer cache leaves, only `logits_root` differs
                    // (every new position's own row, not just the last).
                    #[allow(clippy::expect_used)]
                    let (
                        active_program,
                        active_layer_roots,
                        active_single_position_step,
                        active_program_hash,
                    ) = if let Some((batch, hash)) = &index_plan {
                        let graph = batch.graph();
                        (&graph.program, &graph.layer_roots, false, *hash)
                    } else if let Some(forward) = recurrent_verify {
                        (
                            &forward.program,
                            &forward.layer_roots,
                            false,
                            recurrent_verify_hash,
                        )
                    } else if speculative_step {
                        let (program, _logits_root, layer_roots) = self
                            .speculative_verify_program
                            .as_ref()
                            .expect("speculative_step only set true when this is Some");
                        (
                            program,
                            layer_roots,
                            false,
                            self.speculative_verify_program_hash,
                        )
                    } else if one_evaluation_prefill {
                        let width = ids_for_step.len();
                        let (_, program, _logits_root, layer_roots, prefill_hash, _) =
                            one_evaluation_prefill_programs
                                .iter()
                                .map(Cow::as_ref)
                                .find(|(built_width, ..)| *built_width == width)
                                .expect("chunk width program built above for every chunk width");
                        (program, layer_roots, false, *prefill_hash)
                    } else if let Some((program, _logits_root, layer_roots)) = self
                        .prefill_row_cut_program
                        .as_ref()
                        .filter(|_| new_count > 1)
                    {
                        // a multi-row call computes one row after the last
                        // cache-writing layer; decode (one row) never takes
                        // this arm, so its program is the uncut `self.program`.
                        (
                            program,
                            layer_roots,
                            false,
                            self.prefill_row_cut_program_hash,
                        )
                    } else {
                        (
                            &self.program,
                            &self.layer_roots,
                            self.single_position_step,
                            self.program_hash,
                        )
                    };
                    // NodeIds are stable under the hoist, so the roots chosen
                    // below and the kv carry keep addressing the device program.
                    let source_hash = active_program_hash;
                    let rewrite = match &host_rows_executes {
                        Some(executes) => {
                            host_rows::rewrite_cached(&mut host_rewrites, source_hash, || {
                                self.host_rewrite_for(executes, active_program, host_rows_max_new)
                            })?
                        }
                        None => None,
                    };
                    let (active_program, active_program_hash, step_hoisted): (
                        &[Op],
                        u64,
                        &[Hoisted],
                    ) = match rewrite {
                        Some((device, hash, hoisted)) => {
                            (device.as_slice(), *hash, hoisted.as_slice())
                        }
                        None => (active_program, active_program_hash, &[]),
                    };
                    let active_layer_roots: &[LayerCacheRoots] = active_layer_roots;
                    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
                    let (active_program, active_program_hash, active_layer_roots): (
                        &[Op],
                        u64,
                        &[LayerCacheRoots],
                    ) = if device_kv_eligible {
                        let direct = direct_kv_rows.rows_for(
                            active_program,
                            active_program_hash,
                            active_layer_roots,
                        )?;
                        match direct {
                            Some((hash, rows)) => (&rows.program, hash, &rows.layer_roots),
                            None => (active_program, active_program_hash, active_layer_roots),
                        }
                    } else {
                        (active_program, active_program_hash, active_layer_roots)
                    };
                    #[allow(clippy::expect_used)]
                    let active_logits_root = if let Some(forward) = indexed_graph.or(recurrent_verify) {
                        forward.logits
                    } else if speculative_step {
                        self.speculative_verify_program
                            .as_ref()
                            .expect("speculative_step only set true when this is Some")
                            .1
                    } else if one_evaluation_prefill {
                        let width = ids_for_step.len();
                        one_evaluation_prefill_programs
                            .iter()
                            .map(Cow::as_ref)
                            .find(|(built_width, ..)| *built_width == width)
                            .expect("chunk width program built above for every chunk width")
                            .2
                    } else if let Some((_program, logits_root, _layer_roots)) = self
                        .prefill_row_cut_program
                        .as_ref()
                        .filter(|_| new_count > 1)
                    {
                        *logits_root
                    } else {
                        self.logits_root
                    };
                    let is_last_step_batch = batch_index == last_batch_index;
                    let needs_logits = !checkpoint_only
                        && step_batch_needs_logits(split_prefill, is_last_step_batch);
                    #[cfg(feature = "instrument")]
                    proxima_tensor::instrument::reset_step();
                    #[cfg(feature = "instrument")]
                    let step_started = read_ticks();

                    let step_prep_started = std::time::Instant::now();
                    let post_eval_gap_ms = previous_eval_done.map_or(0.0, |done| {
                        step_prep_started.duration_since(done).as_secs_f64() * 1e3
                    });
                    #[cfg(feature = "instrument")]
                    let apply_serving_config_started = read_ticks();
                    apply_serving_config(serving_config, cached_len + new_count)?;
                    #[cfg(feature = "instrument")]
                    let apply_serving_config_ticks = elapsed_ticks(apply_serving_config_started);

                    #[cfg(feature = "instrument")]
                    let build_position_inputs_started = read_ticks();
                    let Ok(()) = position_plan
                        .batch(
                            ids_for_step,
                            verified_draft,
                            cached_len,
                            rope_freq_factors(&self.weights),
                        )
                        .call(&mut inputs)
                        .await;
                    #[cfg(feature = "instrument")]
                    let build_position_inputs_ticks = elapsed_ticks(build_position_inputs_started);

                    // the one pre-gather decision per step: the carry decisions
                    // below and the evaluation branch further down both read it.
                    let pre_gather =
                        moe_pre_gather_enabled(serving_config.moe_pre_gather, expert_protocol)
                            && !monolithic_high_mmap_requested
                            && !one_evaluation_prefill
                            && (indexed_step.is_none() || new_count == 1)
                            && recurrent_verify.is_none();
                    let carry_state_this_step = carries_on_device_this_step(
                        evaluator.carries_recurrent_state() && new_count == 1 && !speculative_step,
                        runtime.carries_state_on_device(),
                        pre_gather,
                    );
                    if !carry_state_this_step && !carried_layers.is_empty() {
                        flush_carried_state(runtime, &mut layer_caches, &carried_layers)?;
                        carried_layers.clear();
                        carried_program = 0;
                    }
                    if carry_state_this_step && carried_program != active_program_hash
                    {
                        flush_carried_state(runtime, &mut layer_caches, &carried_layers)?;
                        let layers =
                            ssm_carry_layers(active_program, cache_names, active_layer_roots);
                        runtime.set_state_carry(
                            layers
                                .iter()
                                .map(|(_, input, output)| (*input, *output))
                                .collect(),
                        );
                        carried_layers = layers
                            .iter()
                            .map(|(layer, _, output)| (*layer, *output))
                            .collect();
                        carried_program = active_program_hash;
                    }
                    let carry_kv_this_step = carries_on_device_this_step(
                        kv_carry_eligible,
                        runtime.carries_state_on_device(),
                        pre_gather,
                    );
                    if kv_carry_step_reported != Some(carry_kv_this_step) {
                        kv_carry_step_reported = Some(carry_kv_this_step);
                        debug!(
                            step = step as u64,
                            carry_kv_this_step,
                            kv_carry_eligible,
                            runtime_carries_state_on_device = runtime.carries_state_on_device(),
                            experts = expert_protocol,
                            pre_gather,
                            "kv_carry_step_decision: logged when the per-step answer changes, not every token"
                        );
                    }
                    // A width change can renumber either end of any cache edge.
                    // Validate the effective graph, including rewritten roots.
                    let changed = kv_carry_program != active_program_hash;
                    let step_leaves = (carry_kv_this_step
                        && (kv_carried.is_empty()
                            || (changed && !kv_bindings_match(
                                &kv_carried, active_program, cache_names, active_layer_roots,
                            ))))
                        .then(|| kv_carry_leaves(active_program, cache_names, active_layer_roots));
                    if !kv_carried.is_empty()
                        && (!carry_kv_this_step || step_leaves.as_deref().is_some_and(
                            |next| !kv_leaves_share_inputs(&kv_carried, next),
                        ))
                    {
                        flush_carried_kv(runtime, &mut layer_caches, &kv_carried)?;
                        kv_carried.clear();
                        kv_carried_layers.fill(false);
                        kv_carry_program = 0;
                        kv_live = false;
                    }
                    if let Some(leaves) = step_leaves {
                        kv_carried = leaves;
                        for leaf in &kv_carried {
                            kv_carried_layers[leaf.layer] = true;
                        }
                        runtime.set_kv_carry(
                            kv_carried
                                .iter()
                                .filter_map(|leaf| {
                                    let format =
                                        kv_field_format(&layer_caches[leaf.layer], leaf.field)?;
                                    Some((leaf.input, leaf.output, format))
                                })
                                .collect(),
                            cached_len as u64,
                        );
                        kv_carry_program = active_program_hash;
                    } else if carry_kv_this_step {
                        kv_carry_program = active_program_hash;
                        runtime.set_kv_cached_rows(cached_len as u64);
                    }
                    let prep_carry_done = std::time::Instant::now();
                    let mut named_blocks = core::mem::take(&mut binding_scratch);
                    #[cfg(feature = "instrument")]
                    let named_blocks_weights_started = read_ticks();
                    if weight_program != Some(active_program_hash) {
                        weight_blocks.clear();
                        self.push_weight_blocks(&mut weight_blocks, step_hoisted)?;
                        weight_program = Some(active_program_hash);
                    }
                    // IDs, epsilon, rotary pair, cached length and output row.
                    const STEP_INPUTS: usize = 6;
                    const SPLIT_KEY_AND_VALUE: usize = 3;
                    named_blocks.reserve(
                        weight_blocks.len() + STEP_INPUTS + layer_caches.len() * SPLIT_KEY_AND_VALUE,
                    );
                    named_blocks.extend_from_slice(&weight_blocks);
                    #[cfg(feature = "instrument")]
                    debug!(
                        step = step as u64,
                        phase = "weights_loop",
                        ms = ticks_to_nanos(elapsed_ticks(named_blocks_weights_started)) as f64
                            / 1e6,
                        "named_blocks_phase"
                    );
                    // A padded plan binds the call's whole KV capacity: the fused
                    // `CachedAttention` bound reads the live length at runtime, so
                    // the symbol is constant for the call and the plan never refits.
                    let probe_extent = kv_capacity.max(1) as u64;
                    runtime.settle_kv_padding(
                        active_program,
                        active_program_hash,
                        &[new_count as u64, probe_extent, probe_extent],
                        || kv_padding_probe_roots(active_logits_root, active_layer_roots),
                    );
                    // Repeated tiles can share a single program. Binding a
                    // zero-length prefix on the first tile would change its
                    // layout on the very next call. Only an unroll with no
                    // repeated width can bind the exact empty prefix.
                    let empty_unrolled = cached_len == 0 && new_count > 1
                        && (indexed_graph.is_some() || one_evaluation_prefill)
                        && !repeats_prefill_width(next_ids.len(), new_count);
                    let kv_bound_extent = cached_kv_extent(
                        !empty_unrolled && runtime.pads_cached_kv(active_program_hash, new_count),
                        cached_len,
                        new_count,
                        serving_config.kv_bucket_tokens,
                        kv_capacity,
                    );
                    debug!(
                        step = step as u64,
                        cached_len = cached_len as u64,
                        new_count = new_count as u64,
                        positions_needed = positions_needed as u64,
                        draft_limit = draft_limit as u64,
                        kv_capacity = kv_capacity as u64,
                        kv_bound_extent = kv_bound_extent as u64,
                        "decode_kv_bound: the plan's kv symbol is the call capacity, so every step of a call shares one plan"
                    );
                    // `gqa_cached_forward_program_with_experts`'s own
                    // `cached_len` `Op::Input` -- always present regardless of
                    // `ServingConfig::kv_bucket_tokens` (`proxima_tensor::bind::
                    // cached_attention_candidates`'s own doc on the runtime bound
                    // that reads it), so this scalar is fed on every step,
                    // bucketed or not.
                    let cached_len_scalar = [cached_len as f32];
                    // `gqa_cached_forward_program_with_experts_and_layer_taps`'s
                    // own `lm_head_row` `Op::Input` -- the last row of THIS
                    // step's `new_count` freshly-computed rows, host-supplied
                    // because the gather it feeds is a data-dependent index
                    // (`spec.rs`'s own doc on that leaf: an in-graph-computed
                    // index is a named `NotLowerable` gap on the typed
                    // evaluator, not a silently-guessed execution path).
                    let lm_head_row = new_count
                        .checked_sub(1)
                        .ok_or(InteropError::EmptyForwardTokens)?;
                    let lm_head_row_scalar = [lm_head_row as f32];

                    // KV-cache HOST -> DEVICE traffic: every named block below is the
                    // FULL accumulated history (`LayerCache::append` only grows these,
                    // never truncates), so this is the full `cached_len`-sized array
                    // re-bound as a model input every single step -- not the
                    // `new_count`-sized increment. Measured directly as element
                    // counts read off the `Vec`s themselves (a size, not a timing),
                    // so it is exact and needs no instrumentation to be turned on.
                    #[cfg(feature = "instrument")]
                    let ssm_state_transfer_bytes: u64 = layer_caches
                        .iter()
                        .filter_map(|cache| match cache {
                            LayerCacheState::Ssm(cache) => {
                                Some((cache.state.len() * core::mem::size_of::<f32>()) as u64)
                            }
                            _ => None,
                        })
                        .sum();
                    #[cfg(feature = "instrument")]
                    let named_blocks_kv_started = read_ticks();
                    // Only hashed rows need the tentative tail alongside committed history.
                    // The SAME assembly [`Self::forward_node_values_on_backend`]
                    // calls -- position/RoPE inputs, `cached_len`/`lm_head_row`,
                    // `sliding_rope_inputs`' leaves, and every KV/SSM
                    // cache leaf -- so the leaf names are fed identically whether decoding or tapping one node.
                    // a pair the row-tiled kernel reads is adopted before the first evaluation like f32; only a pair it rejects waits for the decode step
                    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
                    if !device_kv_attempted
                        && device_kv_eligible
                        && (device_kv_early_adopt || (cached_len > 0 && is_last_step_batch))
                        && new_count <= device_kv_step_rows
                    {
                        device_kv_attempted = true;
                        #[cfg(feature = "instrument")]
                        let device_kv_adopt_started = read_ticks();
                        #[cfg(feature = "instrument")]
                        let mut buffers_bound = 0u64;
                        #[cfg(feature = "instrument")]
                        let mut buffers_allocated = 0u64;
                        #[cfg(all(feature = "instrument", feature = "metal"))]
                        emit_gpu_phase("before_adopt", step);
                        // a late-adopted narrow cache stages only this step and the decode steps after it
                        let adopted_step_rows = if !device_kv_early_adopt
                            && kv_cache_format::is_narrow(&serving_config.kv_cache_key_quant)
                        {
                            device_kv_decode_rows.max(new_count)
                        } else {
                            device_kv_step_rows
                        };
                        device_kv = DeviceKv::adopt_pair(
                            &mut layer_caches,
                            layer_row_widths,
                            cached_len,
                            (
                                positions_needed + device_kv_decode_rows,
                                serving_config.kv_bucket_tokens,
                            ),
                            (
                                device_kv_step_rows,
                                adopted_step_rows,
                                omega::sized::KV_WINDOW_COMPACTION_GRANULE_ROWS as usize,
                            ),
                            |bytes| {
                                let kept = self
                                    .kv_buffer_source
                                    .map_or_else(|| runtime.take_kv_buffer(bytes), |_| None);
                                #[cfg(feature = "instrument")]
                                if kept.is_some() {
                                    buffers_bound += 1;
                                } else {
                                    buffers_allocated += 1;
                                }
                                kept.map_or_else(
                                    || {
                                        self.kv_buffer_source.unwrap_or(allocate_placed_buffer)(
                                            bytes,
                                        )
                                    },
                                    Ok,
                                )
                            },
                            (
                                serving_config.kv_cache_key_quant,
                                serving_config.kv_cache_value_quant,
                            ),
                        )?;
                        #[cfg(all(feature = "instrument", feature = "metal"))]
                        emit_gpu_phase("after_adopt", step);
                        #[cfg(feature = "instrument")]
                        debug!(
                            step = step as u64,
                            phase = "device_kv_adopt",
                            buffers_bound,
                            buffers_allocated,
                            ms =
                                ticks_to_nanos(elapsed_ticks(device_kv_adopt_started)) as f64 / 1e6,
                            "named_blocks_phase"
                        );
                        if let Some(device) = &device_kv {
                            device_resident_flags = device.resident_layers();
                            debug!(
                                step = step as u64,
                                cached_len = cached_len as u64,
                                key_format = ?serving_config.kv_cache_key_quant,
                                value_format = ?serving_config.kv_cache_value_quant,
                                resident_layers =
                                    device_resident_flags.iter().filter(|flag| **flag).count()
                                        as u64,
                                "device_kv_adopted: attention layers keep their KV on the device from here"
                            );
                        } else {
                            debug!(
                                step = step as u64,
                                cached_len = cached_len as u64,
                                key_format = ?serving_config.kv_cache_key_quant,
                                value_format = ?serving_config.kv_cache_value_quant,
                                "device_kv_declined: a host cache did not hold exactly the cached positions"
                            );
                        }
                    }
                    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
                    if let Some(sized_rows) = device_kv
                        .as_ref()
                        .map(DeviceKv::max_step_rows)
                        .filter(|sized_rows| new_count > *sized_rows)
                    {
                        return Err(InteropError::UnsupportedServingConfig(alloc::format!(
                            "device-resident KV step of {new_count} rows exceeds the {sized_rows} rows it was sized for"
                        )));
                    }
                    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
                    let device_resident_view: &[bool] = &device_resident_flags;
                    #[cfg(not(all(feature = "metal-output-placement", target_os = "macos")))]
                    let device_resident_view: &[bool] =
                        if kv_live { &kv_carried_layers } else { &[] };
                    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
                    let device_cache_codec = match device_kv.as_ref() {
                        Some(device) => (device.cache_codec()?, device.value_cache_codec()?),
                        None => (None, None),
                    };
                    #[cfg(not(all(feature = "metal-output-placement", target_os = "macos")))]
                    let device_cache_codec: (Option<Codec>, Option<Codec>) = (None, None);
                    // counted after adoption: a device-resident layer binds its device buffers, so none of its
                    // host cache is uploaded (push_kv_named_blocks skips it)
                    #[cfg(feature = "instrument")]
                    let kv_cache_upload_bytes: u64 = layer_caches
                        .iter()
                        .enumerate()
                        .filter(|(layer, _)| {
                            !device_resident_view.get(*layer).copied().unwrap_or(false)
                        })
                        .map(|(_, cache)| match cache {
                            LayerCacheState::Attention(cache) => {
                                packed_rows_bytes(&cache.k_even)
                                    + packed_rows_bytes(&cache.k_odd)
                                    + packed_rows_bytes(&cache.v)
                            }
                            LayerCacheState::DenseAttention(cache) => {
                                packed_rows_bytes(&cache.k_first)
                                    + packed_rows_bytes(&cache.k_second)
                                    + packed_rows_bytes(&cache.k_pass)
                                    + packed_rows_bytes(&cache.v)
                            }
                            LayerCacheState::ShortConv(cache) => {
                                host_slice_bytes(&cache.history)
                                    + host_slice_bytes(&cache.roll_indices)
                            }
                            LayerCacheState::Ssm(cache) => {
                                host_slice_bytes(cache.conv_history.as_slice())
                                    + host_slice_bytes(&cache.state)
                                    + host_slice_bytes(cache.stage_history.as_slice())
                            }
                            LayerCacheState::SharedFromLayer => 0,
                        })
                        .sum();
                    let sliding_len_scalar = sliding_cached_len_scalar(&layer_caches, cached_len);
                    #[cfg(feature = "instrument")]
                    let push_named_blocks_started = read_ticks();
                    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
                    let sliding_bound = sliding_ring_geometry(&layer_caches)
                        .map_or(0, |ring| ring.bound_extent(kv_bound_extent));
                    let symbols = self.push_step_named_blocks(
                        &inputs,
                        &cached_len_scalar,
                        &sliding_len_scalar,
                        &lm_head_row_scalar,
                        cached_len,
                        new_count,
                        cache_names,
                        &mut layer_caches,
                        layer_row_widths,
                        kv_bound_extent,
                        &mut kv_pad_scratch,
                        &mut dense_attention_pad_scratch,
                        &mut step_input_scratch,
                        &token_history,
                        verified_draft,
                        &mut ple_rows_scratch,
                        needs_ple_rows,
                        device_resident_view,
                        device_cache_codec,
                        &mut named_blocks,
                        active_single_position_step,
                        index_batch,
                    )?;
                    #[cfg(feature = "instrument")]
                    debug!(
                        step = step as u64,
                        phase = "push_step_named_blocks",
                        ms = ticks_to_nanos(elapsed_ticks(push_named_blocks_started)) as f64 / 1e6,
                        "named_blocks_phase"
                    );
                    #[cfg(all(feature = "gpu", feature = "proxima-storage", unix))]
                    if batch_index > 0 && serving_config.prefill.row_workers != 0 && needs_ple_rows
                        && let Some((_, table)) = &self.affine_rows
                    {
                        speculative_stats.affine_ready += u64::from(table.reads_idle(batch_index));
                    }
                    if !step_hoisted.is_empty() {
                        let host = host_runtime.get_or_insert_with(|| {
                            BackendRuntime::new(&ServingConfig {
                                gpu_layers: 0,
                                ..*serving_config
                            })
                        });
                        if host_row_results.len() < step_hoisted.len() {
                            host_row_results.resize_with(step_hoisted.len(), Default::default);
                        }
                        for (hoisted, (scratch, evaluated)) in step_hoisted.iter().zip(&mut host_row_results) {
                            *evaluated = self.evaluate_host_rows(
                                host,
                                hoisted,
                                &symbols,
                                &named_blocks,
                                scratch,
                                &mut packed_row_scratch,
                            ).await?;
                        }
                        for (hoisted, (scratch, evaluated)) in step_hoisted.iter().zip(&host_row_results) {
                            let rows = match evaluated {
                                None => scratch.as_slice(),
                                Some(result) => result.get(hoisted.output).ok_or_else(|| {
                                    self.host_rows_unsupported("the host producer returned no rows")
                                })?.0,
                            };
                            named_blocks
                                .push((hoisted.leaf.as_str(), QuantizedBlock::Float32(rows)));
                        }
                    }
                    #[cfg(all(feature = "gpu", feature = "proxima-storage", unix))]
                    if batch_index < last_batch_index && serving_config.prefill.row_workers != 0 {
                        let width = if indexed.is_some() {
                            tiles.clone().next().map_or(0, |tile| tile.len())
                        } else if one_evaluation_prefill {
                            chunk_width
                        } else if chunked_prefill {
                            serving_config.ubatch_size as usize
                        } else {
                            1
                        };
                        hint_rows(cached_len + new_count, width, batch_index + 1);
                    }
                    #[cfg(feature = "instrument")]
                    let greedy_build_started = read_ticks();
                    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
                    let on_prefill_cut = self.prefill_row_cut_program.is_some()
                        && self.prefill_row_cut_program_hash == source_hash;
                    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
                    let greedy_rows = if speculative_step { new_count } else { 1 };
                    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
                    let matches_graph = |held: &GreedyProgram| {
                        held.key().matches_graph(
                            active_program_hash,
                            active_logits_root,
                            on_prefill_cut,
                            greedy_rows,
                        )
                    };
                    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
                    let greedy_shape = if speculative_step {
                        recurrent_verify.is_some() && token_override.is_none()
                    } else {
                        device_kv_eligible || new_count == 1
                    };
                    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
                    if greedy_on_device
                        && greedy_shape
                        && greedy_program
                            .as_ref()
                            .is_none_or(|held| !matches_graph(held))
                        && !greedy_declined
                        && needs_logits
                    {
                        if let Some(replaced) = greedy_program.take() {
                            runtime.programs.keep_greedy(replaced);
                        }
                        let key = GreedyKey::new(
                            active_program_hash,
                            active_logits_root,
                            vocab_size as u32,
                            suppressed_ids,
                            on_prefill_cut,
                        )
                        .with_rows(greedy_rows);
                        match runtime.programs.greedy_for(key, active_program, &symbols)? {
                            Some(program) => greedy_program = Some(program),
                            None => {
                                greedy_declined = true;
                                debug!(
                                    step = step as u64,
                                    "greedy_device_declined: the logits root does not take the argmax ops"
                                );
                            }
                        }
                    }
                    #[cfg(feature = "instrument")]
                    debug!(
                        step = step as u64,
                        phase = "greedy_program",
                        ms = ticks_to_nanos(elapsed_ticks(greedy_build_started)) as f64 / 1e6,
                        "named_blocks_phase"
                    );
                    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
                    let greedy_step = greedy_program.as_ref().is_some_and(matches_graph)
                        && greedy_shape
                        && needs_logits
                        && token_override.is_none_or(|forced| forced.get(step).is_none());
                    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
                    let active_program: &[Op] = match &greedy_program {
                        Some(held) if greedy_step => &held.program,
                        _ => active_program,
                    };
                    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
                    let active_program_hash = match &greedy_program {
                        Some(held) if greedy_step => held.hash,
                        _ => active_program_hash,
                    };
                    // Node indices are graph-local. Rebind only on a graph
                    // change, including prefill, verification and greedy cuts.
                    if delta_program != Some(active_program_hash) {
                        delta_nodes.clear();
                        delta_nodes.extend(active_program.iter().enumerate().filter_map(|(i, op)| {
                            match op {
                                Op::Input { name: Some(name), .. } if is_delta_input(name.as_bytes()) => Some((i, 0usize)),
                                _ => None,
                            }
                        }));
                        delta_program = Some(active_program_hash);
                        delta_symbols = None;
                    }
                    // Repeated verifier batches bind the same reserved slots.
                    // Stream extended bindings instead of copying their vector.
                    let reserved = match &symbols {
                        crate::lowering::StepSymbols::Reserved(slots) => Some(*slots),
                        crate::lowering::StepSymbols::Extended(_) => None,
                    };
                    if reserved.is_none() || delta_symbols != reserved {
                        let mut longest = 0;
                        for (node, length) in &mut delta_nodes {
                            let Op::Input { shape, .. } = &active_program[*node] else {
                                continue;
                            };
                            *length = proxima_tensor::shape::resolve_leaf_elements(
                                NodeId(*node as u32), shape, &symbols,
                            )
                            .map_err(|error| InteropError::PreGatherExecutionUnsupported {
                                architecture: String::from(self.family()),
                                reason: alloc::format!("gdn prefill zero input shape: {error}"),
                            })?;
                            longest = longest.max(*length);
                        }
                        if gdn_prefill_zero_scratch.len() < longest {
                            gdn_prefill_zero_scratch.resize(longest, 0.0);
                        }
                        delta_symbols = reserved;
                    }
                    for &(node, element_count) in &delta_nodes {
                        let Op::Input { name: Some(name), .. } = &active_program[node] else {
                            continue;
                        };
                        named_blocks.push((
                            name.as_str(),
                            QuantizedBlock::from(&gdn_prefill_zero_scratch[..element_count]),
                        ));
                    }
                    #[cfg(feature = "instrument")]
                    let named_blocks_weights_ticks = elapsed_ticks(named_blocks_weights_started);
                    #[cfg(feature = "instrument")]
                    let named_blocks_kv_ticks = elapsed_ticks(named_blocks_kv_started);
                    // attribution slice (2026-09-22, OWNER_BRIEF_dominant_cost):
                    // roots vector build + program/logits-root selection between
                    // named_blocks_kv ending here and evaluate_started below --
                    // previously unattributed against wall_ms, see the followon
                    // attribution report.
                    #[cfg(feature = "instrument")]
                    let root_select_started = read_ticks();

                    roots.clear();
                    roots.reserve(1 + active_layer_roots.len() * 3);
                    let monolithic_prefill_requested =
                        moe_pre_gather_enabled(serving_config.moe_pre_gather, expert_protocol)
                            && runtime.uses_gpu()
                            && step == 0
                            && serving_config.moe_monolithic_all_low;
                    if needs_logits {
                        roots.push(active_logits_root);
                    }
                    // attn_parity followon (2026-09-22, OWNER_BRIEF_gemma_head):
                    // `PROXIMA_HEAD_REPEATS=1|2|3` head-cost measurement knob.
                    // `scheduled_two_range_cached_forward_program_with_experts`
                    // (the builder the sliding-pattern family's `CacheMask::Padded` production
                    // path calls) appends its `repeats - 1` duplicate head
                    // chains when the same env var is set at build time
                    // (`append_head`'s own doc), and returns their real
                    // `NodeId`s as `duplicate_head_roots`
                    // (`crate::lowering::BoundProgram::duplicate_head_roots`),
                    // threaded through `self.duplicate_head_roots` at load time --
                    // `NodeId(program.len() - offset)` is wrong for a chain (each
                    // duplicate head appends multiple ops, not one), so this reads
                    // the builder's own roots instead of reconstructing them.
                    // `prune_dead` only keeps a node reachable from a requested
                    // root, so pushing them here is what keeps the duplicate
                    // dispatches alive on the bound plan at all. Unconditional --
                    // this keeps `PROXIMA_HEAD_REPEATS` duplicate-head chains
                    // reachable from `prune_dead` on every build, not only one
                    // compiled with the unrelated `instrument` telemetry
                    // feature; `duplicate_head_roots` is `Vec::new()` (a no-op
                    // extend) on every checkpoint that never sets that env var.
                    if needs_logits {
                        roots.extend(self.duplicate_head_roots.iter().copied());
                    }
                    // IDs are local to a graph. In particular a partial prefill tail
                    // cannot reuse node IDs resolved on the full-width program.
                    let diagnostics = || {
                        if let Some(graph) = indexed_graph.or(recurrent_verify) {
                            Some(graph.layer_diagnostics.as_slice())
                        } else if one_evaluation_prefill {
                            one_evaluation_prefill_programs
                                .iter()
                                .find(|p| p.0 == new_count)
                                .map(|p| p.5.as_slice())
                        } else {
                            Some(self.moe_layer_diagnostics.as_slice())
                        }
                    };
                    if let NodeValuesSink::Layers { layers, nodes, select, .. } = node_values_sink {
                        let active = diagnostics().unwrap_or_default();
                        for (&layer, node) in layers.iter().zip(nodes.iter_mut()) {
                            *node = select(active.get(layer).ok_or(InteropError::InvalidRecurrentConfig {
                                reason: "requested layer outside active graph",
                            })?);
                        }
                    }
                    roots.extend_from_slice(node_values_sink.nodes());
                    let residual = if prediction.as_ref()
                        .is_some_and(|session| cached_len + new_count > session.origin)
                    {
                        let node = diagnostics().and_then(|layers| layers.last())
                            .map(|layer| layer.stream_residual)
                            .ok_or(InteropError::InvalidRecurrentConfig {
                                reason: "missing trunk residual",
                            })?;
                        roots.push(node);
                        Some(node)
                    } else {
                        None
                    };
                    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
                    if let (true, Some(held)) = (greedy_step, &greedy_program) {
                        roots.push(held.token);
                        roots.push(held.finite);
                    }
                    if monolithic_prefill_requested {
                        roots.extend(self.router_roots.iter().copied());
                    }
                    // `_layer` is read inside `#[cfg(all(feature =
                    // "metal-output-placement", target_os = "macos"))]`
                    // arms below -- genuinely unused under a plain `std`
                    // build, so both clippy's unused-enumerate-index lint
                    // and rustc's unused-variables lint fire on a config
                    // this loop body does not compile under.
                    #[allow(clippy::unused_enumerate_index)]
                    for (_layer, roots_for_layer) in active_layer_roots.iter().enumerate() {
                        match roots_for_layer {
                            LayerCacheRoots::Attention((even, odd, value)) => {
                                roots.push(*even);
                                roots.push(*odd);
                                roots.push(*value);
                            }
                            LayerCacheRoots::DenseAttention((first, second, pass, value)) => {
                                roots.push(*first);
                                roots.push(*second);
                                roots.push(*pass);
                                roots.push(*value);
                            }
                            LayerCacheRoots::ShortConv { state_out } => roots.push(*state_out),
                            LayerCacheRoots::Ssm {
                                qkv_mixed,
                                state_out,
                                per_position_state_out,
                                stage_conv_input,
                            } => {
                                roots.push(*qkv_mixed);
                                if let Some(stage_root) = stage_conv_input {
                                    roots.push(*stage_root);
                                }
                                if speculative_step {
                                    roots.extend(
                                        per_position_state_out
                                            .iter()
                                            .filter(|node| *node != state_out)
                                            .copied(),
                                    );
                                }
                                #[cfg(all(
                                    feature = "metal-output-placement",
                                    target_os = "macos"
                                ))]
                                let state_is_placed = ssm_placement_enabled
                                    && ssm_placement_max_layer
                                        .is_none_or(|maximum| _layer <= maximum)
                                    && ssm_state_buffers[_layer].is_some();
                                #[cfg(not(all(
                                    feature = "metal-output-placement",
                                    target_os = "macos"
                                )))]
                                let state_is_placed = false;
                                // A placed state still has to be a requested
                                // graph output: otherwise `prune_dead` drops
                                // its producer before the output-placement
                                // binding can write the caller-owned buffer.
                                // The host readback path below remains gated
                                // by `state_is_placed`, so this requests the
                                // device write without restoring the copy.
                                let _ = state_is_placed;
                                roots.push(*state_out);
                            }
                            // the E2B checkpoint's cross-layer shared-KV layer: no
                            // `K`/`V` root of its own to request -- its
                            // attention op already reads the donor layer's
                            // own already-requested nodes in-graph
                            // (`LayerCacheRoots::SharedFromLayer`'s own
                            // doc), so nothing is pushed here.
                            LayerCacheRoots::SharedFromLayer(_) => {}
                        }
                    }
                    if let Some(batch) = index_batch {
                        batch.roots(&mut roots, speculative_step);
                    }
                    if dense_digest {
                        for (layer, diagnostic) in self.moe_layer_diagnostics.iter().enumerate() {
                            if let Some(taps) = diagnostic.dense_attention_taps {
                                if let Some(operation) = active_program.get(taps.q_split.0 as usize)
                                {
                                    trace!(
                                        layer = layer as u64,
                                        normed = taps.normed.0,
                                        q_split = taps.q_split.0,
                                        q_op = ?operation,
                                        "dense_nodes"
                                    );
                                    if let proxima_tensor::Op::Reduce(reduce) = operation
                                        && let Some(product) =
                                            active_program.get(reduce.operand.0 as usize)
                                    {
                                        trace!(
                                            layer = layer as u64,
                                            node = reduce.operand.0,
                                            op = ?product,
                                            "dense_nodes_q_product"
                                        );
                                        if layer == 3 && dense_graph
                                            && let Some(Op::Elementwise { operands, .. }) =
                                                active_program.get(reduce.operand.0 as usize)
                                            && let Some((q_product, _)) = operands.first()
                                        {
                                            roots.push(*q_product);
                                            if let Some(Op::Reduce(qg_reduce)) =
                                                active_program.get(q_product.0 as usize)
                                            {
                                                roots.push(qg_reduce.operand);
                                                if let Some(Op::Elementwise { operands, .. }) =
                                                    active_program.get(qg_reduce.operand.0 as usize)
                                                {
                                                    for (operand, _) in operands {
                                                        roots.push(*operand);
                                                        if let Some(Op::Elementwise {
                                                            operands: weight_operands,
                                                            ..
                                                        }) =
                                                            active_program.get(operand.0 as usize)
                                                        {
                                                            roots.extend(
                                                                weight_operands
                                                                    .iter()
                                                                    .map(|(node, _)| *node),
                                                            );
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                                roots.extend([
                                    diagnostic.block_input,
                                    taps.normed,
                                    taps.q_split,
                                    taps.k_normed,
                                    taps.v_new,
                                    taps.score_new,
                                    taps.attended,
                                    taps.gated_attended,
                                    taps.o_proj_out,
                                ]);
                            }
                        }
                    }
                    roots.sort_unstable_by_key(|node| node.0);
                    // Check for another consumer before deduplication erases it.
                    let residual_owned = residual.is_some_and(|node| {
                        let first = roots.partition_point(|other| other.0 < node.0);
                        roots.get(first + 1) != Some(&node)
                    });
                    roots.dedup();
                    // Only requested when a routing observer is actually
                    // registered (`instrument::expert_observer`'s own doc): the
                    // CPU evaluator keeps every requested output's full lifetime
                    // alive, so a program with no observer never pays to hold
                    // these nodes live. `proxima_tensor::instrument` itself is
                    // `instrument`-feature-gated (`proxima-tensor/src/lib.rs`),
                    // so a build with `std` but not `instrument` never observes
                    // routing at all -- `observe_routing` is a compile-time
                    // `false` there, not a call into a module that does not
                    // exist.
                    #[cfg(feature = "instrument")]
                    let observe_routing = proxima_tensor::instrument::expert_observer().is_some()
                        && !self.moe_sites.0.is_empty();
                    #[cfg(not(feature = "instrument"))]
                    let observe_routing = false;
                    if observe_routing {
                        for site in &self.moe_sites.0 {
                            roots.extend(site.selected.iter().copied());
                            roots.extend(site.weights.iter().copied());
                        }
                    }

                    // a program's input names and the step's named blocks are the same set
                    // every step, so one check per program per call proves them all
                    if validated_programs.insert(active_program_hash)
                        && let Some(name) = missing_program_input(active_program, &named_blocks)
                            .filter(|name| {
                                !(moe_pre_gather_enabled(
                                    serving_config.moe_pre_gather,
                                    expert_protocol,
                                ) && (name.contains("_exps.weight")
                                    || name.starts_with("gdn_prefill.")))
                            })
                    {
                        return Err(InteropError::MissingStepInput { name });
                    }

                    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
                    if ssm_placement_enabled && bound_program != Some(active_program_hash) {
                        let inputs = program_input_nodes(active_program);
                        for (node, names) in ssm_state_input_nodes.iter_mut().zip(cache_names) {
                            if let LayerCacheNames::Ssm { state, .. } = names {
                                *node = inputs.get(state.as_bytes()).copied();
                            }
                        }
                        bound_program = Some(active_program_hash);
                    }
                    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
                    let mut placements = super::device_kv::KvPlacements::default();
                    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
                    if speculative_step && ssm_placement_enabled {
                        verify_buffers.resize_with(
                            active_layer_roots.len(),
                            super::verified_rows::VerifiedRows::new,
                        );
                    }
                    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
                    let mut candidates_by_layer = verify_buffers.iter_mut();
                    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
                    for (layer, roots_for_layer) in active_layer_roots.iter().enumerate() {
                        let candidates = candidates_by_layer.next();
                        if ssm_placement_enabled
                            && ssm_placement_max_layer.is_none_or(|maximum| layer <= maximum)
                            && let (
                                LayerCacheRoots::Ssm {
                                    state_out,
                                    per_position_state_out,
                                    ..
                                },
                                Some(state_input),
                                Some((input_buffer, output_buffer)),
                            ) = (
                                roots_for_layer,
                                ssm_state_input_nodes[layer],
                                ssm_state_buffers[layer].as_ref(),
                            )
                        {
                            let (input_buffer, output_buffer) = if !second_is_input {
                                (input_buffer, output_buffer)
                            } else {
                                (output_buffer, input_buffer)
                            };
                            placements.inputs.push((state_input, input_buffer, 0));
                            if speculative_step {
                                let invalid =
                                    || InteropError::MissingEvaluatedNode { node: *state_out };
                                if per_position_state_out.len() != new_count {
                                    return Err(invalid());
                                }
                                let outputs = candidates.ok_or_else(invalid)?.outputs(
                                    output_buffer,
                                    per_position_state_out,
                                    |spare| allocate_placed_buffer(omega::placed_buffer_len(spare)),
                                )?;
                                placements.outputs
                                    .extend(outputs.map(|(&node, buffer)| (node, buffer, 0)));
                            } else {
                                placements.outputs.push((*state_out, output_buffer, 0));
                            }
                            #[cfg(feature = "instrument")]
                            if layer == 0 {
                                debug!(
                                    step = (cached_len + batch_index) as u64,
                                    layer = layer as u64,
                                    state_in_node = state_input.0,
                                    state_out_node = state_out.0,
                                    state_in_placed_ptr =
                                        omega::placed_buffer_identity(input_buffer) as u64,
                                    state_out_placed_ptr =
                                        omega::placed_buffer_identity(output_buffer) as u64,
                                    state_in_first4 = ?try_read_placed_buffer_f32(input_buffer, 0, 4),
                                    "row 555: interop layer-0 ssm placement pre-dispatch"
                                );
                            }
                        }
                    }

                    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
                    debug!(
                        step = (cached_len + batch_index) as u64,
                        roots = ?roots,
                        sink_nodes = ?node_values_sink.nodes(),
                        ssm_inputs = ?placements.inputs
                            .iter()
                            .map(|(node, _, _)| *node)
                            .collect::<Vec<_>>(),
                        ssm_outputs = ?placements.outputs
                            .iter()
                            .map(|(node, _, _)| *node)
                            .collect::<Vec<_>>(),
                        "evaluator_roots"
                    );

                    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
                    if let Some(device) = device_kv.as_mut() {
                        device.ready_step(cached_len, new_count, sliding_bound)?;
                    }
                    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
                    if let Some(device) = device_kv.as_ref() {
                        let leaves = if speculative_step {
                            &mut device_kv_leaves_verify
                        } else if on_prefill_cut {
                            &mut device_kv_leaves_prefill
                        } else {
                            &mut device_kv_leaves_decode
                        };
                        let leaves = leaves
                            .get_or_insert_with(|| kv_leaf_nodes(active_program, cache_names));
                        device.append_placements(cached_len, leaves, active_layer_roots, &mut placements);
                        runtime.set_encoded_outputs(&placements.encoded);
                    }
                    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
                    if let (true, Some(held)) = (greedy_step, &greedy_program) {
                        placements.outputs.push((active_logits_root, &held.logits, 0));
                    }
                    // The `StepGuard` (`step_guard`, below) closes this
                    // step on every exit -- normal return and an early `?`
                    // error alike -- so the source-snapshot boundary cannot
                    // remain open after a failed evaluation.
                    // the routed segment plan `moe_pre_gather_plan` builds
                    // is sliced from `self.program`'s own node ids
                    // (`self.moe_layer_diagnostics`, `self.logits_root`);
                    // `active_program` is a DIFFERENT graph during the
                    // one-evaluation prefill batch, so those node ids do not
                    // resolve against it -- ROW 591/592's `NodeId(6540)`
                    // "operand buffer missing" (a real weight input leaf
                    // reachable only in `active_program`'s own numbering).
                    #[cfg(feature = "gpu")]
                    let monolithic_all_low = moe_monolithic_all_low_enabled(
                        pre_gather,
                        runtime.uses_gpu(),
                        serving_config.moe_monolithic_all_low,
                        step,
                    );
                    #[cfg(not(feature = "gpu"))]
                    let monolithic_all_low = false;
                    #[cfg(feature = "instrument")]
                    let root_select_ticks;
                    #[cfg(feature = "instrument")]
                    let evaluate_started;
                    // ROW 329: this step's encoder-split result, if
                    // `dispatch_profile_target` below actually takes it --
                    // declared here (not inside the match arm) so the
                    // post-match `metal_stage` snapshot a few lines down can
                    // read it out, same convention as
                    // `run_decode_loop_placed_kv`'s own `encoder_split_ns`.
                    #[cfg(all(feature = "instrument", feature = "metal", target_os = "macos"))]
                    let mut encoder_split_ns: Option<(u64, u64)> = None;
                    let evaluated_in_step: Option<Evaluated> = {
                        let mut slab_lock = self.expert_slab.lock();
                        let mut step_guard = slab_lock.begin_step();
                        if pre_gather {
                            step_guard.clear_selected_experts_for_step();
                        }

                        // This gather's own [`proxima_tensor::cpu::ExpertSource`]
                        // snapshot -- built after the residency boundary and read by
                        // `run_reduce_with_quantized_weights` under the SAME weight
                        // `NodeId` [`crate::bind::build_expert_slab`] bound it under,
                        // so a dense checkpoint's empty slab costs one `BTreeMap`
                        // miss per gathered reduce and changes nothing else.
                        let mut expert_entries_scratch: Vec<(
                            NodeId,
                            Vec<proxima_tensor::cpu::ExpertEntry<'_>>,
                        )> = Vec::new();
                        // a GPU engine never substitutes these sources (see the
                        // `expert_source_substitutions` arm below), so skip the
                        // build unless a per-expert plan installed slab copies;
                        // a per-layer contiguous low stack is already the
                        // ordinary block under the checkpoint name, and a high
                        // table beside it would re-upload the full stack past
                        // the staging reduction guard
                        let per_expert_plan =
                            self.hobbit_plan_active() && self.hobbit_low_stacks.is_empty();
                        let expert_sources =
                            if needs_expert_source_table(runtime.uses_gpu(), per_expert_plan) {
                                let expert_sources =
                                    step_guard.sources_for_step(&mut expert_entries_scratch)?;
                                // the slab keys its sources by the decode program's nodes; a
                                // verify program numbers the same weight leaves differently
                                Some(if recurrent_verify.is_some() {
                                    expert_sources
                                        .into_iter()
                                        .map(|(node, source)| {
                                            let name = self
                                                .program
                                                .get(node.0 as usize)
                                                .and_then(Op::name)
                                                .ok_or(InteropError::MissingEvaluatedNode {
                                                    node,
                                                })?;
                                            Ok((find_input_node(active_program, name)?, source))
                                        })
                                        .collect::<Result<BTreeMap<_, _>, InteropError>>()?
                                } else {
                                    expert_sources
                                })
                            } else {
                                None
                            };
                        #[cfg(feature = "gpu")]
                        let mut all_low_expert_scratch = Vec::new();
                        #[cfg(feature = "gpu")]
                        let mut layer_window_expert_scratch = Vec::new();
                        #[cfg(feature = "gpu")]
                        let all_low_expert_sources = if monolithic_all_low {
                            let sidecar = self.expert_sidecar.as_ref().ok_or_else(|| {
                                InteropError::PreGatherExecutionUnsupported {
                                    architecture: String::from(self.family()),
                                    reason: String::from(
                                        "monolithic all-low execution requires an expert sidecar",
                                    ),
                                }
                            })?;
                            if !sidecar.preserves_source_codecs() {
                                return Err(InteropError::PreGatherExecutionUnsupported {
                                    architecture: String::from(self.family()),
                                    reason: String::from(
                                        "monolithic all-low execution requires a byte-preserving sidecar",
                                    ),
                                });
                            }
                            if let Some(memory_limit) = serving_config.gpu_memory_limit_bytes {
                                let all_low_bytes = sidecar.all_low_bytes();
                                if all_low_bytes > memory_limit {
                                    return Err(InteropError::PreGatherExecutionUnsupported {
                                        architecture: String::from(self.family()),
                                        reason: alloc::format!(
                                            "monolithic all-low source table is {all_low_bytes} bytes, above the configured memory limit {memory_limit}"
                                        ),
                                    });
                                }
                            }
                            Some(
                                step_guard.all_low_sources_for_step(
                                    sidecar,
                                    &mut all_low_expert_scratch,
                                )?,
                            )
                        } else {
                            None
                        };
                        // The packed checkpoint views carry the expert input's
                        // shape and codec through plan resolution. They remain
                        // borrowed mmap ranges: Metal's expert-source executor
                        // excludes every substituted node from ordinary uploads,
                        // then binds only the routed payload and descriptor tables.
                        debug!(
                            pre_gather,
                            sidecar = self.expert_sidecar.is_some(),
                            gpu = runtime.uses_gpu(),
                            "moe_pre_gather_enabled"
                        );
                        if pre_gather
                            && !monolithic_all_low
                            && moe_pre_gather_plan.as_ref().is_none_or(|plan| {
                                plan.symbols.as_slice() != &*symbols
                                    || plan.gdn_backend != serving_config.gdn_prefill_backend
                                    || plan.persistent_cuts != serving_config.moe_persistent_cuts
                            })
                        {
                            moe_pre_gather_plan = Some(self.moe_pre_gather_plan(
                                &symbols,
                                serving_config.gdn_prefill_backend,
                                serving_config.moe_persistent_cuts,
                            )?);
                        }
                        // Ordinary Metal full-graph execution keeps the named
                        // checkpoint stack. The explicit monolithic all-low arm
                        // is the only exception, and its byte-preserving and
                        // memory-limit guards run immediately above.
                        #[cfg(feature = "gpu")]
                        let expert_source_substitutions = if monolithic_all_low {
                            all_low_expert_sources.as_ref()
                        } else {
                            expert_sources.as_ref()
                        };
                        #[cfg(not(feature = "gpu"))]
                        let expert_source_substitutions = expert_sources.as_ref();
                        let expert_sources_present = expert_source_substitutions.is_some();

                        let current_sources = RefCell::new(CurrentExpertSources::new());
                        // Own the Arc-backed sidecar handle inside the callback so
                        // its borrow is not tied to the short `&self` call.
                        #[cfg(feature = "moe-expert-prefetch")]
                        let expert_sidecar_for_gather = self.expert_sidecar.clone();
                        let mut before_moe_gather =
                            |layer: usize,
                             position: u64,
                             routes: &[crate::residency::RoutedExpert],
                             expert_slab: &mut crate::expert_slab::ExpertSlab<'file>|
                             -> Result<(), InteropError> {
                                current_sources.borrow_mut().clear();
                                let mut selected_experts = [0_u32; 16];
                                if routes.len() > selected_experts.len() {
                                    return Err(InteropError::PreGatherExecutionUnsupported {
                                        architecture: String::from(self.family()),
                                        reason: String::from(
                                            "router selected more experts than the fixed staging bound",
                                        ),
                                    });
                                }
                                for (index, route) in routes.iter().enumerate() {
                                    selected_experts[index] = route.expert as u32;
                                }
                                trace!(
                                    layer = layer as u64,
                                    position,
                                    experts = ?&selected_experts[..routes.len()],
                                    "moe_route"
                                );
                                #[cfg(feature = "moe-expert-prefetch")]
                                if moe_expert_prefetch_enabled {
                                    if let Some(previous_history) = moe_route_history.get(layer) {
                                        for predicted in
                                            &previous_history.routes[..previous_history.len]
                                        {
                                            moe_prefetch_prediction_count += 1;
                                            if routes
                                                .iter()
                                                .any(|route| route.expert == predicted.expert)
                                            {
                                                moe_prefetch_hit_count += 1;
                                            } else {
                                                moe_prefetch_overfetch_count += 1;
                                            }
                                        }
                                    }
                                    if let (Some(policy), Some(sidecar)) =
                                        (moe_residency.as_ref(), expert_sidecar_for_gather.as_ref())
                                        && let Some(next_history) =
                                            moe_route_history.get(layer.saturating_add(1))
                                    {
                                        let candidates = policy
                                            .prefetch_candidates::<16>(
                                                layer.saturating_add(1),
                                                &next_history.routes[..next_history.len],
                                                f32::NEG_INFINITY,
                                            )
                                            .map_err(|error| {
                                                InteropError::PreGatherExecutionUnsupported {
                                                    architecture: String::from(self.family()),
                                                    reason: error.to_string(),
                                                }
                                            })?;
                                        let mut advised_bytes = 0_u64;
                                        for candidate in candidates.as_slice().iter().flatten() {
                                            let candidate_bytes =
                                                sidecar.advise_expert_low(candidate.address)?;
                                            advised_bytes =
                                                advised_bytes.saturating_add(candidate_bytes);
                                            moe_prefetch_advised_bytes = moe_prefetch_advised_bytes
                                                .saturating_add(candidate_bytes);
                                        }
                                        moe_prefetch_advice_events += 1;
                                        if advised_bytes > 0 {
                                            trace!(
                                                layer = layer as u64,
                                                next_layer = layer.saturating_add(1) as u64,
                                                candidates = candidates.as_slice().len() as u64,
                                                advised_bytes,
                                                "moe_expert_prefetch"
                                            );
                                        }
                                    }
                                }
                                expert_slab
                                    .add_selected_experts(layer, &selected_experts[..routes.len()]);
                                #[cfg(feature = "moe-expert-prefetch")]
                                if moe_expert_prefetch_enabled
                                    && let Some(history) = moe_route_history.get_mut(layer)
                                {
                                    history.len = routes.len();
                                    history.routes[..routes.len()].copy_from_slice(routes);
                                }
                                if let Some(policy) = moe_residency.as_mut() {
                                    // Capture the precision decision before the
                                    // gather. Retained-set reconciliation happens
                                    // once after the whole token, never between
                                    // layers of this token.
                                    let mut decisions =
                                        [crate::residency::ServeDecision::default(); 16];
                                    policy
                                        .observe_routes_into(
                                            position,
                                            layer,
                                            routes,
                                            &mut decisions,
                                        )
                                        .map_err(|error| {
                                            InteropError::PreGatherExecutionUnsupported {
                                                architecture: String::from(self.family()),
                                                reason: error.to_string(),
                                            }
                                        })?;
                                    for decision in &decisions[..routes.len()] {
                                        current_sources
                                            .borrow_mut()
                                            .push(self.family(), *decision)?;
                                    }
                                }
                                Ok(())
                            };

                        #[cfg(feature = "instrument")]
                        {
                            root_select_ticks = elapsed_ticks(root_select_started);
                            evaluate_started = read_ticks();
                        }
                        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
                        #[cfg(feature = "instrument")]
                        let monolithic_profile_target =
                            std::env::var("PROXIMA_METAL_OP_PROFILE_STEP")
                                .ok()
                                .and_then(|value| value.parse::<usize>().ok())
                                == Some(step);
                        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
                        #[cfg(not(feature = "instrument"))]
                        let monolithic_profile_target = false;
                        // `PROXIMA_METAL_DISPATCH_PROFILE_STEP`'s own reader for
                        // THIS step's two-range/non-placed-KV shape -- the E2B checkpoint's
                        // real forward (`KvCacheShape::Custom` excludes it from
                        // `LoadedModel::single_range`, so it never reaches the
                        // placed-KV branch above, and it is not recurrent-routed so it
                        // never reaches `monolithic_profile_target` either) falls
                        // through every arm above to plain `runtime.evaluate`
                        // below. Same default-off, one-env-var-per-step
                        // convention as `monolithic_profile_target` and the
                        // single-range path's own `PROXIMA_METAL_DISPATCH_PROFILE_STEP`
                        // reader (`Self::run_decode_loop_placed_kv`, this file
                        // around line 4134).
                        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
                        #[cfg(feature = "instrument")]
                        let dispatch_profile_target =
                            std::env::var("PROXIMA_METAL_DISPATCH_PROFILE_STEP")
                                .ok()
                                .and_then(|value| value.parse::<usize>().ok())
                                == Some(step);
                        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
                        #[cfg(not(feature = "instrument"))]
                        let dispatch_profile_target = false;
                        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
                        #[cfg(feature = "instrument")]
                        debug!(
                            step = step as u64,
                            greedy_step,
                            monolithic_profile_target,
                            dispatch_profile_target,
                            pre_gather,
                            use_placements = use_metal_output_placements(
                                !placements.inputs.is_empty()
                                    || !placements.outputs.is_empty(),
                                monolithic_all_low,
                            ),
                            ssm_input_placements = placements.inputs.len() as u64,
                            ssm_output_placements = placements.outputs.len() as u64,
                            "evaluate_arm_inputs: which executor arm this step selects"
                        );
                        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
                        let evaluated_in_step: Option<Evaluated> = if monolithic_profile_target {
                            #[cfg(feature = "instrument")]
                            {
                                let (evaluated, timings) =
                                    if let Some(expert_sources) = expert_source_substitutions {
                                        runtime.evaluate_op_timed_with_expert_sources(
                                            active_program,
                                            &symbols,
                                            &named_blocks,
                                            &roots,
                                            &resident_names,
                                            expert_sources,
                                        )
                                    } else {
                                        // The per-op executor checks each output before the next op can overwrite it.
                                        runtime.evaluate_op_timed_with_placements(
                                            active_program,
                                            &symbols,
                                            &named_blocks,
                                            &roots,
                                            &resident_names,
                                            &placements.inputs,
                                            &placements.outputs,
                                            device_cache_codec,
                                        )
                                    }?;
                                report_op_timings(step, &timings, active_program);
                                Some(evaluated)
                            }
                            #[cfg(not(feature = "instrument"))]
                            unreachable!("the profiler is compiled out without instrumentation")
                        } else if pre_gather && !monolithic_all_low {
                            let pre_gather_plan =
                                moe_pre_gather_plan.as_ref().ok_or_else(|| {
                                    InteropError::PreGatherExecutionUnsupported {
                                        architecture: String::from(self.family()),
                                        reason: String::from(
                                            "the routed segment plan was not prepared",
                                        ),
                                    }
                                })?;
                            Some(self.evaluate_moe_pre_gather(
                                runtime,
                                pre_gather_plan,
                                &symbols,
                                // planning still needs the original expert input
                                // metadata; execution replaces those bindings
                                // with the selected source table before staging.
                                PreGatherContext {
                                    named: &named_blocks,
                                    outputs: &roots,
                                    resident_names: &resident_names,
                                    expert_slab: step_guard.as_slab_mut(),
                                    sidecar_read_scratch: &mut sidecar_read_scratch,
                                    current_sources: &current_sources,
                                    position_offset: cached_len,
                                    layer_window: serving_config.moe_layer_window,
                                    marker: PhantomData,
                                    #[cfg(feature = "gpu")]
                                    sidecar: self.expert_sidecar.as_ref(),
                                    #[cfg(feature = "gpu")]
                                    all_low_expert_scratch: &mut layer_window_expert_scratch,
                                    #[cfg(all(
                                        feature = "metal-output-placement",
                                        target_os = "macos"
                                    ))]
                                    ssm_placement: Some(&SsmPlacement {
                                        input_nodes: &ssm_state_input_nodes,
                                        buffers: &ssm_state_buffers,
                                        maximum_layer: ssm_placement_max_layer,
                                        use_second_as_input: second_is_input,
                                    }),
                                },
                                &mut before_moe_gather,
                            )?)
                        } else if use_metal_output_placements(
                            !placements.inputs.is_empty() || !placements.outputs.is_empty(),
                            monolithic_all_low,
                        ) {
                            // the greedy step places its logits buffer, so it lands here before
                            // the unplaced profile arm below; the timed executor takes the same
                            // placements and returns the same `Evaluated`. routed-expert
                            // sources have no timed twin here (the monolithic arm owns that).
                            #[cfg(feature = "instrument")]
                            let timed_evaluated = if dispatch_profile_target
                                && expert_source_substitutions.is_none()
                            {
                                let (evaluated, timings, sampling_mode, split_ns) = runtime
                                    .evaluate_dispatch_timed_with_placements(
                                        active_program,
                                        &symbols,
                                        &named_blocks,
                                        &roots,
                                        &resident_names,
                                        &placements.inputs,
                                        &placements.outputs,
                                        device_cache_codec,
                                    )?;
                                info!(
                                    step = step as u64,
                                    sampling_mode, "dispatch_profile: placed full graph"
                                );
                                report_op_timings(step, &timings, active_program);
                                encoder_split_ns = split_ns;
                                Some(evaluated)
                            } else {
                                None
                            };
                            #[cfg(not(feature = "instrument"))]
                            let timed_evaluated: Option<Evaluated> = None;
                            match timed_evaluated {
                                Some(evaluated) => Some(evaluated),
                                None => Some(runtime.evaluate_with_placements(
                                    active_program_hash,
                                    active_program,
                                    &symbols,
                                    &named_blocks,
                                    &roots,
                                    &resident_names,
                                    &placements.inputs,
                                    &placements.outputs,
                                    expert_source_substitutions,
                                    device_cache_codec,
                                    speculative_step,
                                )?),
                            }
                        } else if dispatch_profile_target {
                            #[cfg(feature = "instrument")]
                            {
                                // Empty placement slices: `plan_named_with_placed_inputs`
                                // with `placed_input_nodes: &[]` is byte-identical to
                                // `plan_named` (`omega/src/metal/placements_execute_named.rs:594`
                                // literally delegates to it with `&[]`), and
                                // `execute_plan_with_placements_dispatch_timed` with
                                // empty `input_placed`/`output_placed` maps takes the
                                // same `upload_block` path every node takes in
                                // `runtime.evaluate` below -- so this arm reuses the
                                // placed-KV timed executor to time the SAME unplaced
                                // shape the sliding-pattern family's two-range path actually runs, never a
                                // fabricated placement.
                                let (evaluated, timings, sampling_mode, split_ns) = runtime
                                    .evaluate_dispatch_timed_with_placements(
                                        active_program,
                                        &symbols,
                                        &named_blocks,
                                        &roots,
                                        &resident_names,
                                        &[],
                                        &[],
                                        (None, None),
                                    )?;
                                info!(
                                    step = step as u64,
                                    sampling_mode, "dispatch_profile: two-range full graph"
                                );
                                report_op_timings(step, &timings, active_program);
                                encoder_split_ns = split_ns;
                                Some(evaluated)
                            }
                            #[cfg(not(feature = "instrument"))]
                            unreachable!("the profiler is compiled out without instrumentation")
                        } else if let Some(sources) = expert_source_substitutions {
                            Some(runtime.evaluate(
                                (active_program, active_program_hash),
                                &symbols,
                                &named_blocks,
                                &roots,
                                &resident_names,
                                Some(sources),
                            )?)
                        } else {
                            None
                        };
                        #[cfg(all(
                            feature = "metal-output-placement",
                            feature = "instrument",
                            target_os = "macos"
                        ))]
                        if let Some((_, output_buffer, _)) = placements.outputs.first() {
                            debug!(
                                step = (cached_len + batch_index) as u64,
                                layer = 0_u64,
                                state_out_placed_ptr =
                                    omega::placed_buffer_identity(output_buffer) as u64,
                                state_out_first4 = ?try_read_placed_buffer_f32(output_buffer, 0, 4),
                                "row 555: interop layer-0 ssm placement post-dispatch"
                            );
                        }
                        #[cfg(not(all(feature = "metal-output-placement", target_os = "macos")))]
                        let evaluated_in_step: Option<Evaluated> =
                            if pre_gather && !monolithic_all_low {
                                let pre_gather_plan =
                                    moe_pre_gather_plan.as_ref().ok_or_else(|| {
                                        InteropError::PreGatherExecutionUnsupported {
                                            architecture: String::from(self.family()),
                                            reason: String::from(
                                                "the routed segment plan was not prepared",
                                            ),
                                        }
                                    })?;
                                Some(self.evaluate_moe_pre_gather(
                                    runtime,
                                    pre_gather_plan,
                                    &symbols,
                                    // planning needs the original expert descriptors;
                                    // execution substitutes the selected source table.
                                    PreGatherContext {
                                        named: &named_blocks,
                                        outputs: &roots,
                                        resident_names: &resident_names,
                                        expert_slab: step_guard.as_slab_mut(),
                                        sidecar_read_scratch: &mut sidecar_read_scratch,
                                        current_sources: &current_sources,
                                        position_offset: cached_len,
                                        layer_window: serving_config.moe_layer_window,
                                        marker: PhantomData,
                                        #[cfg(feature = "gpu")]
                                        sidecar: self.expert_sidecar.as_ref(),
                                        #[cfg(feature = "gpu")]
                                        all_low_expert_scratch: &mut layer_window_expert_scratch,
                                    },
                                    &mut before_moe_gather,
                                )?)
                            } else if let Some(sources) = expert_source_substitutions {
                                Some(runtime.evaluate(
                                    (active_program, active_program_hash),
                                    &symbols,
                                    &named_blocks,
                                    &roots,
                                    &resident_names,
                                    Some(sources),
                                )?)
                            } else {
                                None
                            };
                        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
                        let (ssm_input_count, ssm_output_count) =
                            (placements.inputs.len(), placements.outputs.len());
                        #[cfg(not(all(feature = "metal-output-placement", target_os = "macos")))]
                        let (ssm_input_count, ssm_output_count) = (0, 0);
                        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
                        let device_places_state = ssm_placement_enabled;
                        #[cfg(not(all(feature = "metal-output-placement", target_os = "macos")))]
                        let device_places_state = false;
                        if evaluated_in_step.is_none() {
                            select_unplaced_arm(&DecodeArmInputs {
                                has_recurrent_state: program_has_recurrent_state,
                                device_places_state,
                                pre_gather,
                                monolithic_all_low,
                                ssm_input_placements: ssm_input_count,
                                ssm_output_placements: ssm_output_count,
                                expert_sources: expert_sources_present,
                            })?;
                        }
                        drop(step_guard);
                        drop(slab_lock);
                        evaluated_in_step
                    };
                    let step_eval_started = std::time::Instant::now();
                    let mut evaluated = match evaluated_in_step {
                        Some(value) => value,
                        None => {
                            evaluator
                                .evaluate_step(
                                    runtime,
                                    DecodeStepEvaluation {
                                        program: active_program,
                                        program_hash: active_program_hash,
                                        symbols: &symbols,
                                        named: &named_blocks,
                                        outputs: &roots,
                                        resident_names: &resident_names,
                                    },
                                )
                                .await?
                        }
                    };
                    binding_scratch = recycle_bindings(named_blocks);
                    if host_timing {
                        eprintln!(
                            "cuda_host_timing: step={step} new_count={new_count} since_loop_ms={:.3} prep_ms={:.3} prep_carry_ms={:.3} eval_ms={:.3} post_eval_gap_ms={post_eval_gap_ms:.3}",
                            loop_started.elapsed().as_secs_f64() * 1e3,
                            step_eval_started
                                .duration_since(step_prep_started)
                                .as_secs_f64()
                                * 1e3,
                            prep_carry_done
                                .duration_since(step_prep_started)
                                .as_secs_f64()
                                * 1e3,
                            step_eval_started.elapsed().as_secs_f64() * 1e3,
                        );
                    }
                    previous_eval_done = Some(std::time::Instant::now());
                    if dense_digest && step == 0 {
                        for (layer, diagnostic) in self.moe_layer_diagnostics.iter().enumerate() {
                            let Some(taps) = diagnostic.dense_attention_taps else {
                                continue;
                            };
                            if let Some(Op::Reduce(reduce)) =
                                active_program.get(taps.q_split.0 as usize)
                                && let Some(Op::Elementwise { operands, .. }) =
                                    active_program.get(reduce.operand.0 as usize)
                                && let Some((q_product, _)) = operands.first()
                                && let Some((values, shape)) = evaluated.get(*q_product)
                            {
                                trace!(
                                    mode = if new_count > 1 { "scan" } else { "cached" },
                                    layer = layer as u64,
                                    label = "qg_matmul",
                                    shape = ?shape,
                                    first4 = ?values.iter().take(4).copied().collect::<Vec<_>>(),
                                    "dense_digest"
                                );
                            }
                            for (label, node) in [
                                ("block_input", diagnostic.block_input),
                                ("normed", taps.normed),
                                ("q_split", taps.q_split),
                                ("k_normed", taps.k_normed),
                                ("v_new", taps.v_new),
                                ("score_new", taps.score_new),
                                ("attended", taps.attended),
                                ("gated_attended", taps.gated_attended),
                                ("o_proj_out", taps.o_proj_out),
                            ] {
                                let Some((values, shape)) = evaluated.get(node) else {
                                    continue;
                                };
                                trace!(
                                    mode = if new_count > 1 { "scan" } else { "cached" },
                                    layer = layer as u64,
                                    label,
                                    shape = ?shape,
                                    first4 = ?values.iter().take(4).copied().collect::<Vec<_>>(),
                                    "dense_digest"
                                );
                            }
                            if layer == 3 {
                                for (label, node) in [
                                    ("qg_activation", NodeId(1256)),
                                    ("qg_product", NodeId(1257)),
                                    ("qg_weight_product", NodeId(1233)),
                                    ("qg_weight", NodeId(1231)),
                                    ("qg_weight_scale", NodeId(1232)),
                                ] {
                                    if let Some((values, shape)) = evaluated.get(node) {
                                        trace!(
                                            mode = if new_count > 1 { "scan" } else { "cached" },
                                            layer = 3,
                                            label,
                                            shape = ?shape,
                                            first4 = ?values.iter().take(4).copied().collect::<Vec<_>>(),
                                            "dense_digest"
                                        );
                                    }
                                }
                            }
                        }
                    }
                    #[cfg(feature = "instrument")]
                    let evaluate_ticks = elapsed_ticks(evaluate_started);
                    #[cfg(all(feature = "instrument", feature = "metal", target_os = "macos"))]
                    let metal_stage = metal_stage_totals();
                    #[cfg(all(feature = "instrument", feature = "metal", target_os = "macos"))]
                    {
                        runtime.plan_handoff_reuses += metal_stage.plan_handoff_reuses;
                    }
                    #[cfg(all(
                        feature = "instrument",
                        not(all(feature = "metal-output-placement", target_os = "macos"))
                    ))]
                    let device_kv_step_write_bytes = 0u64;
                    #[cfg(all(
                        feature = "instrument",
                        feature = "metal-output-placement",
                        target_os = "macos"
                    ))]
                    let mut device_kv_step_write_bytes = 0u64;
                    #[cfg(all(
                        feature = "instrument",
                        feature = "metal-output-placement",
                        target_os = "macos"
                    ))]
                    if let Some(device) = device_kv.as_ref() {
                        device_kv_step_write_bytes = device.step_write_bytes(new_count);
                    }
                    // attribution slice (2026-09-22, OWNER_BRIEF_dominant_cost):
                    // brackets everything between evaluate() returning and the
                    // KV-append host memcpy starting -- expert-routing telemetry
                    // notify plus bookkeeping, previously folded into wall's
                    // unattributed remainder.
                    #[cfg(feature = "instrument")]
                    let post_evaluate_started = read_ticks();
                    // ROW 329's own two-range twin: the dispatch_profile_target
                    // arm above stores its `execute_plan_with_placements_dispatch_timed`
                    // split into `encoder_split_ns` instead of dropping it, so
                    // this step's `report_encoder_split` fires here exactly like
                    // `run_decode_loop_placed_kv`'s single-range arm does, using
                    // this same post-match `metal_stage` snapshot for `gpu_exec_ms`.
                    #[cfg(all(feature = "instrument", feature = "metal", target_os = "macos"))]
                    if let Some(split_ns) = encoder_split_ns {
                        report_encoder_split(
                            step,
                            split_ns,
                            ticks_to_nanos(metal_stage.gpu_exec_ticks),
                        );
                    }
                    if step == 0 && split_prefill {
                        #[cfg(all(feature = "instrument", feature = "metal", target_os = "macos"))]
                        debug!(
                            batch_index = batch_index as u64,
                            cached_len = cached_len as u64,
                            evaluate_ms = ticks_to_nanos(evaluate_ticks) as f64 / 1e6,
                            gpu_exec_calls = metal_stage.gpu_exec_calls,
                            gpu_exec_ms = ticks_to_nanos(metal_stage.gpu_exec_ticks) as f64 / 1e6,
                            "prefill_batch"
                        );
                        #[cfg(all(feature = "instrument", feature = "metal", target_os = "macos"))]
                        debug!(
                            batch_index = batch_index as u64,
                            thread = ?thread::current().id(),
                            prepare_ms = ticks_to_nanos(metal_stage.prepare_ticks) as f64 / 1e6,
                            emit_ms = ticks_to_nanos(metal_stage.emit_ticks) as f64 / 1e6,
                            pipeline_lookup_ms =
                                ticks_to_nanos(metal_stage.pipeline_lookup_ticks) as f64 / 1e6,
                            pipeline_misses = metal_stage.pipeline_misses,
                            pipeline_compile_ms =
                                ticks_to_nanos(metal_stage.pipeline_compile_ticks) as f64 / 1e6,
                            op_setup_ms = ticks_to_nanos(metal_stage.op_setup_ticks) as f64 / 1e6,
                            block_upload_ms =
                                ticks_to_nanos(metal_stage.block_upload_ticks) as f64 / 1e6,
                            readback_ms = ticks_to_nanos(metal_stage.readback_ticks) as f64 / 1e6,
                            "prefill_batch_stages"
                        );
                        #[cfg(not(all(
                            feature = "instrument",
                            feature = "metal",
                            target_os = "macos"
                        )))]
                        debug!(
                            batch_index = batch_index as u64,
                            cached_len = cached_len as u64,
                            evaluate_ms = "unavailable",
                            "prefill_batch"
                        );
                    }
                    if !(step == 0 && split_prefill) {
                        #[cfg(all(feature = "instrument", feature = "metal", target_os = "macos"))]
                        debug!(
                            step = step as u64,
                            cached_len = cached_len as u64,
                            thread = ?thread::current().id(),
                            evaluate_ms = ticks_to_nanos(evaluate_ticks) as f64 / 1e6,
                            evaluate_start_raw_s =
                                ticks_to_nanos(evaluate_started.as_raw()) as f64 / 1e9,
                            evaluate_end_raw_s = ticks_to_nanos(
                                evaluate_started.as_raw().wrapping_add(evaluate_ticks)
                            ) as f64
                                / 1e9,
                            gpu_exec_ms = ticks_to_nanos(metal_stage.gpu_exec_ticks) as f64 / 1e6,
                            prepare_ms = ticks_to_nanos(metal_stage.prepare_ticks) as f64 / 1e6,
                            pipeline_misses = metal_stage.pipeline_misses,
                            pipeline_compile_ms =
                                ticks_to_nanos(metal_stage.pipeline_compile_ticks) as f64 / 1e6,
                            op_setup_ms = ticks_to_nanos(metal_stage.op_setup_ticks) as f64 / 1e6,
                            block_upload_ms =
                                ticks_to_nanos(metal_stage.block_upload_ticks) as f64 / 1e6,
                            readback_ms = ticks_to_nanos(metal_stage.readback_ticks) as f64 / 1e6,
                            "token_stages"
                        );
                        #[cfg(not(all(
                            feature = "instrument",
                            feature = "metal",
                            target_os = "macos"
                        )))]
                        debug!(
                            step = step as u64,
                            cached_len = cached_len as u64,
                            evaluate_ms = "unavailable",
                            "token_stages"
                        );
                    }

                    node_values_sink.observe(&evaluated)?;
                    if let (Some(session), Some(node)) = (prediction.as_mut(), residual) {
                        session.residual(cached_len, node, residual_owned && !observe_routing)
                            .call((&mut session.hidden, &mut evaluated)).await?;
                    }

                    if monolithic_all_low {
                        let mut router_scratch =
                            Vec::with_capacity(self.architecture.expert_used_count as usize);
                        for (layer, router_root) in self.router_roots.iter().copied().enumerate() {
                            let Some((logits, shape)) = evaluated.get(router_root) else {
                                continue;
                            };
                            visit_moe_router_selections(
                                layer,
                                cached_len,
                                RouterLogits {
                                    values: logits,
                                    shape,
                                },
                                RouterExpertCounts {
                                    family: self.family(),
                                    expert_count: self.architecture.expert_count as usize,
                                    expert_used_count: self.architecture.expert_used_count as usize,
                                },
                                &mut router_scratch,
                                &mut |layer, position, routes| {
                                    if let Some(policy) = moe_residency.as_mut() {
                                        let mut decisions =
                                            [crate::residency::ServeDecision::default(); 16];
                                        policy
                                            .observe_routes_into(
                                                position,
                                                layer,
                                                routes,
                                                &mut decisions,
                                            )
                                            .map_err(|error| {
                                                InteropError::PreGatherExecutionUnsupported {
                                                    architecture: String::from(self.family()),
                                                    reason: error.to_string(),
                                                }
                                            })?;
                                        let _ = &decisions[..routes.len()];
                                    }
                                    Ok(())
                                },
                            )?;
                        }
                    }

                    // One `ExpertRouting` event per layer per new position --
                    // `proxima_tensor::instrument::ExpertObserver`'s own doc on
                    // why this is the decode loop's job, not the kernel's:
                    // `evaluated.get` reads back exactly the extra outputs
                    // `observe_routing` requested above, never the kernel's own
                    // per-position gather.
                    #[cfg(feature = "instrument")]
                    if observe_routing {
                        for site in &self.moe_sites.0 {
                            let weight_total_node =
                                site.weights.last().copied().unwrap_or(active_logits_root);
                            let Some((weight_total, _)) = evaluated.get(weight_total_node) else {
                                continue;
                            };
                            for local in 0..new_count {
                                let experts: Vec<u32> = site
                                    .selected
                                    .iter()
                                    .filter_map(|node| evaluated.get(*node))
                                    .filter_map(|(values, _)| values.get(local).copied())
                                    .map(|value| value as u32)
                                    .collect();
                                let Some(&total) = weight_total.get(local) else {
                                    continue;
                                };
                                let weights: Vec<f32> = site
                                    .weights
                                    .iter()
                                    .take(site.weights.len().saturating_sub(1))
                                    .filter_map(|node| evaluated.get(*node))
                                    .filter_map(|(values, _)| values.get(local).copied())
                                    .map(|value| value / total)
                                    .collect();
                                if experts.len() != weights.len() {
                                    continue;
                                }
                                let event = proxima_tensor::instrument::ExpertRouting {
                                    layer: site.layer,
                                    position: (cached_len + local) as u64,
                                    experts: &experts,
                                    weights: &weights,
                                };
                                proxima_tensor::instrument::notify_expert_routed(&event);
                            }
                        }
                    }

                    // KV-cache DEVICE -> HOST readback + host append: unlike the
                    // upload above, `evaluated.get(*even)` etc. is this step's own
                    // `new_count`-sized OUTPUT increment (what the forward computed
                    // for the newly-added positions), which `LayerCache::append`
                    // then extends onto the growing history -- so this side is
                    // expected to stay FLAT across tokens where the upload side
                    // grows. `layer_cache_append` ticks/bytes below are the pure
                    // host `extend_from_slice` memcpy cost, distinct from the GPU
                    // readback `metal_stage_totals` already reports.
                    #[cfg(feature = "instrument")]
                    let post_evaluate_ticks = elapsed_ticks(post_evaluate_started);
                    #[cfg(feature = "instrument")]
                    let layer_cache_append_started = read_ticks();
                    #[cfg(feature = "instrument")]
                    let mut layer_cache_append_host_bytes = 0u64;
                    // History-carry bisection step 3 (the routed history-carry diagnostic):
                    // before-state for layers 0 (GDN) and 3 (this checkpoint's
                    // first attention layer, 3-GDN-to-1-attention interleave) --
                    // paired with the AFTER checksum below to prove whether this
                    // step's cache append actually mutated either layer's state.
                    // `.get` rather than a literal index: a program
                    // with an empty `layer_roots` (no cache leaves at all) has an
                    // empty `layer_caches` too, and this diagnostic must degrade
                    // to "nothing to report" rather than index out of bounds.
                    #[cfg(feature = "instrument")]
                    let (layer0_before_len, layer0_before_checksum) = layer_caches
                        .first()
                        .filter(|_| cache_checksum_diag)
                        .map_or((0, 0.0), layer_cache_checksum);
                    #[cfg(feature = "instrument")]
                    let (layer3_before_len, layer3_before_checksum) = layer_caches
                        .get(3)
                        .filter(|_| cache_checksum_diag)
                        .map_or((0, 0.0), layer_cache_checksum);
                    let kv_on_device = carry_kv_this_step && runtime.kv_carry_accepted();
                    if kv_live && !kv_on_device {
                        return Err(InteropError::UnsupportedServingConfig(String::from(
                            "device-carried attention kv: a step the host cache missed was not carried",
                        )));
                    }
                    kv_live = kv_on_device;
                    let kv_appended_view: &[bool] = if kv_on_device {
                        &kv_carried_layers
                    } else {
                        &[]
                    };
                    for (layer, roots_for_layer) in active_layer_roots.iter().enumerate() {
                        let appended_on_device =
                            kv_appended_view.get(layer).copied().unwrap_or(false);
                        match (roots_for_layer, &mut layer_caches[layer]) {
                            (
                                LayerCacheRoots::Attention((even, odd, value)),
                                LayerCacheState::Attention(cache),
                            ) => {
                                if appended_on_device
                                    || device_resident_view.get(layer).copied().unwrap_or(false)
                                {
                                    continue;
                                }
                                let (even_data, _) = evaluated
                                    .get(*even)
                                    .ok_or(InteropError::MissingEvaluatedNode { node: *even })?;
                                let (odd_data, _) = evaluated
                                    .get(*odd)
                                    .ok_or(InteropError::MissingEvaluatedNode { node: *odd })?;
                                let (value_data, _) = evaluated
                                    .get(*value)
                                    .ok_or(InteropError::MissingEvaluatedNode { node: *value })?;
                                #[cfg(feature = "instrument")]
                                {
                                    layer_cache_append_host_bytes += host_slice_bytes(even_data)
                                        + host_slice_bytes(odd_data)
                                        + host_slice_bytes(value_data);
                                }
                                cache.append_at(cached_len, even_data, odd_data, value_data)?;
                            }
                            (
                                LayerCacheRoots::DenseAttention((first, second, pass, value)),
                                LayerCacheState::DenseAttention(cache),
                            ) => {
                                if appended_on_device {
                                    continue;
                                }
                                let (first_data, _) = evaluated
                                    .get(*first)
                                    .ok_or(InteropError::MissingEvaluatedNode { node: *first })?;
                                let (second_data, _) = evaluated
                                    .get(*second)
                                    .ok_or(InteropError::MissingEvaluatedNode { node: *second })?;
                                let (pass_data, _) = evaluated
                                    .get(*pass)
                                    .ok_or(InteropError::MissingEvaluatedNode { node: *pass })?;
                                let (value_data, _) = evaluated
                                    .get(*value)
                                    .ok_or(InteropError::MissingEvaluatedNode { node: *value })?;
                                #[cfg(feature = "instrument")]
                                {
                                    layer_cache_append_host_bytes += host_slice_bytes(first_data)
                                        + host_slice_bytes(second_data)
                                        + host_slice_bytes(pass_data)
                                        + host_slice_bytes(value_data);
                                }
                                cache.append(first_data, second_data, pass_data, value_data)?;
                            }
                            (
                                LayerCacheRoots::Ssm {
                                    qkv_mixed,
                                    state_out,
                                    stage_conv_input,
                                    ..
                                },
                                LayerCacheState::Ssm(cache),
                            ) => {
                                // a verify step advances the recurrent state only
                                // once the accepted row is known, from its readout
                                if speculative_step {
                                    continue;
                                }
                                let (qkv_mixed_data, _) = evaluated.get(*qkv_mixed).ok_or(
                                    InteropError::MissingEvaluatedNode { node: *qkv_mixed },
                                )?;
                                #[cfg(all(
                                    feature = "metal-output-placement",
                                    target_os = "macos"
                                ))]
                                let state_is_placed = placements.outputs
                                    .iter()
                                    .any(|(node, _, _)| node == state_out);
                                #[cfg(not(all(
                                    feature = "metal-output-placement",
                                    target_os = "macos"
                                )))]
                                let state_is_placed = false;
                                let state_is_carried =
                                    carried_layers.iter().any(|(carried, _)| *carried == layer)
                                        && evaluated.get(*state_out).is_none();
                                let state_out_data = if state_is_placed || state_is_carried {
                                    None
                                } else {
                                    Some(
                                        evaluated
                                            .get(*state_out)
                                            .ok_or(InteropError::MissingEvaluatedNode {
                                                node: *state_out,
                                            })?
                                            .0,
                                    )
                                };
                                #[cfg(feature = "instrument")]
                                {
                                    layer_cache_append_host_bytes +=
                                        host_slice_bytes(qkv_mixed_data)
                                            + state_out_data.map_or(0, host_slice_bytes);
                                    debug!(
                                        layer = layer as u64,
                                        qkv_mixed_elements = qkv_mixed_data.len() as u64,
                                        state_elements =
                                            state_out_data.map_or(0, |data| data.len() as u64),
                                        state_bytes = state_out_data
                                            .map_or(0, |data| core::mem::size_of_val(data) as u64),
                                        state_is_placed,
                                        "ssm_state_host_transfer: recurrent output placement"
                                    );
                                }
                                // `layer_row_widths[layer]`'s own `Ssm` arm --
                                // the program's own declared
                                // `ssm_cache.{layer}.conv_history` shape, the
                                // SAME source [`fresh_layer_caches`] sized this
                                // cache's initial window from, never
                                // `step_state` (whose `None` is exactly the
                                // real-world defect this read used to
                                // reproduce).
                                let conv_history_len = match &layer_row_widths[layer] {
                                    LayerPadRowWidths::Ssm {
                                        conv_history_len, ..
                                    } => *conv_history_len,
                                    _ => unreachable!(
                                        "layer_row_widths built from the same layer_roots, in lockstep"
                                    ),
                                };
                                if let Some(state_out_data) = state_out_data {
                                    cache.advance(qkv_mixed_data, state_out_data, conv_history_len);
                                } else {
                                    cache.advance_conv_history(qkv_mixed_data, conv_history_len);
                                }
                                let (stage_history_len, _) =
                                    layer_row_widths[layer].stage_history_shape();
                                if let Some(stage_root) = stage_conv_input
                                    && stage_history_len != 0
                                {
                                    let (stage_data, _) = evaluated.get(*stage_root).ok_or(
                                        InteropError::MissingEvaluatedNode { node: *stage_root },
                                    )?;
                                    cache.advance_stage_history(stage_data, stage_history_len);
                                }
                            }
                            (
                                LayerCacheRoots::ShortConv { state_out },
                                LayerCacheState::ShortConv(cache),
                            ) => {
                                let (history, _) = evaluated.get(*state_out).ok_or(
                                    InteropError::MissingEvaluatedNode { node: *state_out },
                                )?;
                                #[cfg(feature = "instrument")]
                                {
                                    layer_cache_append_host_bytes += host_slice_bytes(history);
                                }
                                cache.replace_history(history, layer)?;
                            }
                            // the E2B checkpoint's cross-layer shared-KV layer: no
                            // state of its own to append to -- its `K`/`V`
                            // were never requested as separate roots for
                            // this layer index (the earlier
                            // `roots.extend` loop's own `SharedFromLayer`
                            // no-op arm), so there is nothing here to fold
                            // in either.
                            (
                                LayerCacheRoots::SharedFromLayer(_),
                                LayerCacheState::SharedFromLayer,
                            ) => {}
                            _ => unreachable!(
                                "layer_roots/layer_caches built from the same layer_roots, in lockstep"
                            ),
                        }
                    }
                    if host_timing {
                        eprintln!(
                            "cuda_host_timing: step={step} new_count={new_count} since_eval_done_ms={:.3} phase=layer_cache_append_done",
                            previous_eval_done
                                .map_or(0.0, |done| done.elapsed().as_secs_f64() * 1e3),
                        );
                    }
                    #[cfg(feature = "instrument")]
                    let layer_cache_append_ticks = elapsed_ticks(layer_cache_append_started);
                    // attribution slice (2026-09-22, OWNER_BRIEF_dominant_cost):
                    // brackets the readout-branch selection + eager debug! field
                    // evaluation (non_finite_count scans vocab_size unconditionally
                    // -- tracing macros evaluate field expressions before the
                    // level check) between append ending and logits_hash starting.
                    #[cfg(feature = "instrument")]
                    let pre_logits_started = read_ticks();
                    let cached_len_before_step = cached_len;
                    // attribution (2026-09-22):
                    // splits pre_logits into the cache-checksum debug! block,
                    // the logits-fetch + shape-check debug! block, and the
                    // unconditional argmax debug! block, to find which
                    // sub-interval carries the 1.26ms the scan-disabled race
                    // left unattributed.
                    #[cfg(feature = "instrument")]
                    let checksum_started = read_ticks();
                    #[cfg(feature = "instrument")]
                    if cache_checksum_diag {
                        let (layer0_after_len, layer0_after_checksum) =
                            layer_caches.first().map_or((0, 0.0), layer_cache_checksum);
                        let (layer3_after_len, layer3_after_checksum) =
                            layer_caches.get(3).map_or((0, 0.0), layer_cache_checksum);
                        debug!(
                            step = step as u64,
                            batch_index = batch_index as u64,
                            token_fed = ids_for_step[0],
                            cached_len_before = cached_len_before_step as u64,
                            layer0_len_before = layer0_before_len as u64,
                            layer0_len_after = layer0_after_len as u64,
                            layer0_checksum_before = layer0_before_checksum,
                            layer0_checksum_after = layer0_after_checksum,
                            layer3_len_before = layer3_before_len as u64,
                            layer3_len_after = layer3_after_len as u64,
                            layer3_checksum_before = layer3_before_checksum,
                            layer3_checksum_after = layer3_after_checksum,
                            "decode_loop_step_trace: layer 0/3 cache state before/after this step's append"
                        );
                    }
                    #[cfg(feature = "instrument")]
                    let checksum_ticks = elapsed_ticks(checksum_started);
                    // Cacheless (`active_layer_roots.is_empty()`) architectures have
                    // no `LayerCache` to advance -- `cached_len` stays 0 so next
                    // step's `build_position_inputs`/`apply_serving_config` above
                    // compute positions against the FULL re-fed sequence starting
                    // at 0, matching the cacheless re-prefill below, rather than
                    // an offset into a cache that was never populated.
                    // Speculative decode's own verify batch appended K+1
                    // positions' worth of K/V above, but only `verified.
                    // accepted + 1` of them survive (`LayerCache::truncate`'s
                    // own doc) -- the readout branch below computes that
                    // count and both advances `cached_len` and rewinds the
                    // cache to match it, so this generic advance is skipped
                    // here rather than corrected twice.
                    if !active_layer_roots.is_empty() && !speculative_step {
                        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
                        {
                            // Even-width chunks still produce one new recurrent state.
                            second_is_input = !second_is_input;
                        }
                        if let Some(batch) = indexed_step {
                            batch.settle(&mut layer_caches, new_count, &evaluated)?;
                        }
                        cached_len += new_count;
                        seal_attention_layers(
                            &mut layer_caches,
                            layer_row_widths,
                            block_tokens,
                            seal_horizon_rows,
                            summarizer,
                        )?;
                    }

                    // Everything below samples a token off THIS batch's logits.
                    // For a `single_position_step` architecture's expanded
                    // prefill (`step_batches` above), every batch except the
                    // last is a known prompt token, not a sampled one -- only
                    // the cache-append above needs to run for it. Running this
                    // tail on every batch would draw from `rng` once per prompt
                    // position instead of once per generated token, diverging
                    // from the sequential single-position oracle the ROW 427
                    // tests compare against (`RE-VERIFY: rng` in that doc's own
                    // row). Skipping it here is what makes `next_ids`'s LAST
                    // batch's logits the ones `decode_until_stop_or_budget`
                    // actually samples, exactly like a `new_count == 1` decode
                    // step always has.
                    // Speculative decode's own readout, parallel to the
                    // ordinary single-row branch below: `active_logits_root`
                    // here is `speculative_verify_program`'s all-positions
                    // gather (`new_count` rows of `vocab_size`, not one), so
                    // the single-row guard just below does not apply -- this
                    // branch verifies the whole drafted span in one pass and
                    // returns before reaching it.
                    //
                    // Sample-and-match (llama.cpp's own
                    // `common_sampler_sample_and_accept_n`): row `r`'s own
                    // token comes from `select_decoded_token` at step `step
                    // + r` -- the exact same selection the non-speculative
                    // branch below makes for one step, over `token_history`
                    // grown by every already-accepted draft earlier in this
                    // same loop and the same shared `rng`. A draft only
                    // survives when it equals that real selection, so the
                    // emitted stream is byte-identical to plain
                    // one-token-at-a-time decode for any `ServingConfig`
                    // (temperature, penalties, seed, `token_override`), not
                    // only plain argmax.
                    if speculative_step {
                        // Read just the winning index per verified position. Only an
                        // invalid pick needs its full placed row for host sampling.
                        // The step clears this buffer before evaluation. Write the
                        // verified prefix directly into the delivery queue.
                        let emitted = &mut settled_tokens;
                        for row_index in 0..new_count {
                            #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
                            let device = greedy_program.as_ref().filter(|_| greedy_step);
                            #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
                            let picked = device.and_then(|held| {
                                super::device_token_at(
                                    &evaluated,
                                    held.token,
                                    held.finite,
                                    vocab_size,
                                    row_index,
                                )
                            });
                            #[cfg(not(all(
                                feature = "metal-output-placement",
                                target_os = "macos"
                            )))]
                            let picked: Option<u32> = None;
                            let selected = if let Some(token) = picked {
                                token
                            } else {
                                let start = row_index * vocab_size;
                                #[cfg(all(
                                    feature = "metal-output-placement",
                                    target_os = "macos"
                                ))]
                                let placed = device
                                    .map(|held| {
                                        omega::try_read_placed_buffer_host(
                                            &held.logits,
                                            start * core::mem::size_of::<proxima_numeric::decode::HostElement>(),
                                            vocab_size,
                                        )
                                    })
                                    .transpose()?;
                                #[cfg(not(all(
                                    feature = "metal-output-placement",
                                    target_os = "macos"
                                )))]
                                let placed: Option<Vec<proxima_numeric::decode::HostElement>> = None;
                                let row = if let Some(row) = placed.as_deref() {
                                    row
                                } else {
                                    let (logits, _) = evaluated.get(active_logits_root).ok_or(
                                        InteropError::MissingEvaluatedNode {
                                            node: active_logits_root,
                                        },
                                    )?;
                                    if logits.len() != new_count * vocab_size {
                                        return Err(InteropError::LogitsShapeMismatch {
                                            expected_rows: new_count,
                                            found_rows: logits.len() / vocab_size,
                                            vocab: vocab_size,
                                        });
                                    }
                                    &logits[start..start + vocab_size]
                                };
                                select_decoded_token(
                                    step + row_index,
                                    &logits_without_suppressed(row, suppressed_ids),
                                    &token_history,
                                    repeat_window,
                                    token_override,
                                    sample_config,
                                    &mut rng,
                                )?
                            };
                            emitted.push(selected);
                            token_history.push(selected);
                            if verified_draft.get(row_index) != Some(&selected) {
                                break;
                            }
                        }
                        // Every row this loop runs pushes exactly one token
                        // onto `emitted` before it can possibly break, so
                        // `emitted` is never empty -- `accepted` is the
                        // count of leading drafts that matched their own
                        // selection, `emitted`'s own last element the
                        // correction (a mismatch) or the bonus token (every
                        // draft matched).
                        let accept_rule = AcceptRule {
                            max_rows: u16::try_from(verified_draft.len()).unwrap_or(u16::MAX),
                            ..AcceptRule::default()
                        };
                        let accepted = accept_rule.accepted_rows(
                            verified_draft,
                            emitted.as_slice(),
                            |drafted, chosen| if drafted == chosen { 1.0 } else { 0.0 },
                        );
                        let drafting_type = drafter_set.active_type().or_else(|| {
                            if predicted {
                                Some(crate::SpeculativeType::DraftMtp)
                            } else {
                                model_drafted.then_some(crate::SpeculativeType::DraftSimple)
                            }
                        });
                        debug!(
                            step = step as u64,
                            draft_len = verified_draft.len() as u64,
                            accepted = accepted as u64,
                            emitted = emitted.len() as u64,
                            drafter = ?drafting_type,
                            "speculative_verify"
                        );
                        speculative_stats.record_verify_step(verified_draft.len(), accepted);
                        copy_window.observe(byte_tail, accepted.saturating_sub(verified_draft.len() - byte_tail));
                        if byte_tail != 0 {
                            let learned = verified_draft.len() - byte_tail;
                            speculative_stats.mtp_bytes.drafted += byte_tail as u64;
                            speculative_stats.mtp_bytes.accepted +=
                                accepted.saturating_sub(learned) as u64;
                        }
                        if let Some(type_id) = drafting_type {
                            speculative_stats.record_per_type(
                                type_id,
                                verified_draft.len(),
                                accepted,
                            );
                        }
                        // `common_speculative_accept`'s own bookkeeping
                        // update for the drafting impl -- see `drafter.rs`'s
                        // own doc for why "notify the other enabled impls"
                        // never needs a second call for any type this crate
                        // ports today.
                        drafter_set.accept(accepted as u16);

                        let draft_rows = verified_draft.len();
                        let (settled, storage) = state.accept_rows_reuse(
                            accepted,
                            &emitted[..emitted.len().min(draft_rows)],
                            (0..draft_rows).map(|offset| cached_len_before_step + offset + 1),
                        )?;
                        speculative_draft = storage;
                        speculative_stats.record_state(&settled);
                        // A recurrent target's caches advanced by exactly the
                        // forwarded rows (`emitted.len()`: the sampled token and
                        // every accepted draft). A dense-attention layer keeps
                        // the rows its append wrote up to there; a recurrent
                        // layer, left untouched until now, takes that many
                        // `qkv_mixed` rows and the state its program kept after
                        // the last of them.
                        if let Some(verify) = recurrent_verify {
                            // KV store casts only rewrite attention roots.
                            pending_verify =
                                Some((evaluated, verify.layer_roots.as_slice(), new_count));
                        }
                        // The append loop above wrote `new_count` positions'
                        // worth of K/V for every layer; a rollback keeps only
                        // the rows its snapshot names (`LayerCache::truncate`'s
                        // own doc -- proved against an incrementally-appended
                        // prefix in `layer_cache_truncate_tests`).
                        if kv_on_device {
                            runtime.accept_kv_rows(emitted.len() as u64)?;
                        }
                        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
                        if let Some(device) = device_kv.as_ref() {
                            let resident = device_resident_view
                                .iter()
                                .enumerate()
                                .filter_map(|(layer, &live)| live.then_some(layer));
                            for command in KvCarry::accept_uniform(
                                resident,
                                cached_len_before_step as u64,
                                new_count as u64,
                                emitted.len() as u64,
                            )? {
                                device.apply(&command)?;
                            }
                        }
                        let host_layers = layer_row_widths.iter().enumerate().filter_map(
                            |(layer, widths)| match widths {
                                LayerPadRowWidths::Attention { .. }
                                    if !device_resident_view.get(layer).copied().unwrap_or(false) =>
                                {
                                    Some(layer)
                                }
                                LayerPadRowWidths::DenseAttention { .. } if recurrent_verify.is_some() => {
                                    Some(layer)
                                }
                                _ => None,
                            },
                        );
                        for command in KvCarry::accept_uniform(
                            host_layers,
                            cached_len_before_step as u64,
                            new_count as u64,
                            emitted.len() as u64,
                        )? {
                            let KvCommand::Truncate { input: layer, to_rows } = command else {
                                continue;
                            };
                            let rows = to_rows as usize;
                            match (&layer_row_widths[layer], &mut layer_caches[layer]) {
                                (
                                    LayerPadRowWidths::Attention { even_odd_row, v_row },
                                    LayerCacheState::Attention(cache),
                                ) => cache.try_truncate(rows, *even_odd_row, *v_row)?,
                                (
                                    LayerPadRowWidths::DenseAttention { even_odd_row, pass_row, v_row },
                                    LayerCacheState::DenseAttention(cache),
                                ) => {
                                    cache.k_first.truncate(rows * even_odd_row)?;
                                    cache.k_second.truncate(rows * even_odd_row)?;
                                    cache.k_pass.truncate(rows * pass_row)?;
                                    cache.v.truncate(rows * v_row)?;
                                }
                                _ => {}
                            }
                        }
                        // The verify batch evaluated one row past the last
                        // draft; when every draft matched that row is the next
                        // single-row decode step, already computed.
                        let resumed = match settled {
                            accepted_all @ ServingState::Accept { .. } => {
                                accepted_all.resume()?.advance_decode(
                                    emitted[draft_rows],
                                    cached_len_before_step + draft_rows + 1,
                                )?
                            }
                            rejected @ ServingState::Rollback { .. } => rejected.rollback()?,
                            _ => {
                                return Err(ServingFsmError::IllegalTransition {
                                    attempted: "settle_verify",
                                }
                                .into());
                            }
                        };
                        seal_attention_layers(
                            &mut layer_caches,
                            layer_row_widths,
                            block_tokens,
                            seal_horizon_rows,
                            summarizer,
                        )?;
                        serving = Some(resumed);
                        break 'evaluate;
                    }
                    if is_last_step_batch && !checkpoint_only {
                        // the debug level being enabled gates both the O(vocab_size)
                        // non-finite scan below and the logits_hash FNV fold --
                        // neither feeds sample_next_token (it reads `last_position`
                        // directly).
                        #[cfg(feature = "instrument")]
                        let fetch_started = read_ticks();
                        #[cfg(any(feature = "instrument", feature = "gpu"))]
                        let logits_diag_enabled = event_enabled(module_path!(), Level::DEBUG);
                        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
                        let greedy_device_token: Option<u32> = match (greedy_step, &greedy_program)
                        {
                            (true, Some(held)) => {
                                device_token(&evaluated, held.token, held.finite, vocab_size)
                            }
                            _ => None,
                        };
                        #[cfg(not(all(feature = "metal-output-placement", target_os = "macos")))]
                        let greedy_device_token: Option<u32> = None;
                        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
                        let placed_logits: Vec<f32>;
                        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
                        let logits: &[f32] =
                            match (greedy_step, &greedy_program, greedy_device_token) {
                                (true, _, Some(_)) => &[],
                                (true, Some(held), None) => {
                                    placed_logits = omega::try_read_placed_buffer_host(
                                        &held.logits,
                                        0,
                                        vocab_size,
                                    )?;
                                    &placed_logits
                                }
                                _ => {
                                    evaluated
                                        .get(active_logits_root)
                                        .ok_or(InteropError::MissingEvaluatedNode {
                                            node: active_logits_root,
                                        })?
                                        .0
                                }
                            };
                        #[cfg(not(all(feature = "metal-output-placement", target_os = "macos")))]
                        let (logits, _shape) = evaluated.get(active_logits_root).ok_or(
                            InteropError::MissingEvaluatedNode {
                                node: active_logits_root,
                            },
                        )?;
                        // `logits_root` must be the `lm_head_row`-gathered LAST row
                        // only (`crate::lowering`'s doc on `BoundProgram::logits_root`)
                        // -- exactly one row of `vocab_size`. A program that
                        // hands back the full `[new_count, vocab]` buffer is
                        // rejected here rather than silently sampled at row 0.
                        #[cfg(feature = "instrument")]
                        let non_finite_count = if logits_diag_enabled {
                            logits.iter().filter(|value| !value.is_finite()).count() as u64
                        } else {
                            0
                        };
                        #[cfg(feature = "instrument")]
                        debug!(
                            step = step as u64,
                            batch_index = batch_index as u64,
                            new_count = new_count as u64,
                            logits_len = logits.len() as u64,
                            vocab_size = vocab_size as u64,
                            non_finite_count,
                            first_five = ?&logits[..logits.len().min(5)],
                            "one_evaluation_prefill_batch: logits shape before sampling"
                        );
                        if greedy_device_token.is_none() && logits.len() != vocab_size {
                            return Err(InteropError::LogitsShapeMismatch {
                                expected_rows: 1,
                                found_rows: logits.len() / vocab_size,
                                vocab: vocab_size,
                            });
                        }
                        let last_position = &logits[..vocab_size.min(logits.len())];
                        // attn_parity followon (2026-09-22, OWNER_BRIEF_gemma_head):
                        // per-step bytes verification for the
                        // `PROXIMA_HEAD_REPEATS` duplicate head dispatches --
                        // every duplicate must read back identical bytes to the
                        // production head, since both read the same operands,
                        // same `output.weight` range, same epilogue. Gated on
                        // `PROXIMA_HEAD_REPEATS_VERIFY` (separate from the
                        // repeats knob itself) so the memcmp cost never lands
                        // on a measurement run that only wants timing.
                        #[cfg(feature = "instrument")]
                        if std::env::var_os("PROXIMA_HEAD_REPEATS_VERIFY").is_some() {
                            debug!(
                                step = step as u64,
                                production_node = active_logits_root.0,
                                "head_repeats_verify"
                            );
                            for (offset, duplicate_node) in
                                self.duplicate_head_roots.iter().copied().enumerate()
                            {
                                let offset = offset + 1;
                                match evaluated.get(duplicate_node) {
                                    Some((duplicate_logits, _duplicate_shape)) => {
                                        let matches = duplicate_logits.len() == last_position.len()
                                            && duplicate_logits
                                                .iter()
                                                .zip(last_position.iter())
                                                .all(|(left, right)| {
                                                    left.to_bits() == right.to_bits()
                                                });
                                        const SENTINEL_BITS: u32 = 0x7fc0_0000;
                                        let sentinel_survived = duplicate_logits
                                            .iter()
                                            .any(|value| value.to_bits() == SENTINEL_BITS);
                                        let max_abs_diff = duplicate_logits
                                            .iter()
                                            .zip(last_position.iter())
                                            .map(|(left, right)| (left - right).abs())
                                            .fold(0.0_f32, f32::max);
                                        let nan_count = duplicate_logits
                                            .iter()
                                            .filter(|value| value.is_nan())
                                            .count();
                                        debug!(
                                            step = step as u64,
                                            duplicate_offset = offset as u64,
                                            node = duplicate_node.0,
                                            bytes_match = matches,
                                            sentinel_survived,
                                            max_abs_diff,
                                            nan_count = nan_count as u64,
                                            dup_first_three = ?&duplicate_logits[..duplicate_logits.len().min(3)],
                                            prod_first_three = ?&last_position[..last_position.len().min(3)],
                                            "head_repeats_verify"
                                        );
                                    }
                                    None => {
                                        debug!(
                                            step = step as u64,
                                            duplicate_offset = offset as u64,
                                            node = duplicate_node.0,
                                            missing_from_evaluated = true,
                                            "head_repeats_verify"
                                        );
                                    }
                                }
                            }
                        }
                        #[cfg(feature = "instrument")]
                        let fetch_ticks = elapsed_ticks(fetch_started);
                        #[cfg(feature = "instrument")]
                        let argmax_started = read_ticks();
                        // intervention 2 (2026-09-22, OWNER_BRIEF_dominant_cost):
                        // the O(vocab_size) argmax scan and its `debug!` line feed
                        // no consumer other than this diagnostic -- `sample_next_token`
                        // below reads `last_position` directly. Gate both on the same
                        // `logits_diag_enabled` check that already gates the logits_hash
                        // fold, so a disabled debug level pays neither cost.
                        #[cfg(feature = "instrument")]
                        let (scan_ticks, debug_ticks) = if logits_diag_enabled {
                            let (argmax_token, argmax_logit, second_token, second_logit) =
                                top_two(last_position);
                            let margin = argmax_logit - second_logit;
                            let scan_ticks = elapsed_ticks(argmax_started);
                            let debug_started = read_ticks();
                            debug!(
                                step = step as u64,
                                batch_index = batch_index as u64,
                                cached_len = cached_len as u64,
                                argmax_token = argmax_token as u64,
                                argmax_logit,
                                second_token = second_token as u64,
                                second_logit,
                                margin,
                                "decode_loop_step_trace: logits before sampling"
                            );
                            let debug_ticks = elapsed_ticks(debug_started);
                            (scan_ticks, debug_ticks)
                        } else {
                            (0_u64, 0_u64)
                        };
                        #[cfg(feature = "instrument")]
                        {
                            let ms = |ticks: u64| {
                                proxima_tensor::instrument::ticks_to_nanos(ticks) as f64 / 1e6
                            };
                            debug!(
                                step = step as u64,
                                scan_ms = ms(scan_ticks),
                                debug_ms = ms(debug_ticks),
                                "token_breakdown_argmax_split"
                            );
                        }
                        #[cfg(feature = "instrument")]
                        let argmax_ticks = elapsed_ticks(argmax_started);
                        #[cfg(all(feature = "instrument", feature = "metal", target_os = "macos"))]
                        let barriers_step = metal_stage.barriers_emitted;
                        #[cfg(not(all(
                            feature = "instrument",
                            feature = "metal",
                            target_os = "macos"
                        )))]
                        let barriers_step = 0_u64;
                        logits_sink.observe(last_position, barriers_step);
                        // the hash folds the whole vocab every step, so it is gated on the debug level
                        #[cfg(feature = "instrument")]
                        let pre_logits_ticks = elapsed_ticks(pre_logits_started);
                        #[cfg(feature = "instrument")]
                        let logits_hash_started = read_ticks();
                        #[cfg(feature = "gpu")]
                        if logits_diag_enabled {
                            match logits_bits_hash(last_position) {
                                Some(hash) => debug!(
                                    step = step as u64,
                                    hash = %format!("0x{hash:016x}"),
                                    "logits_hash"
                                ),
                                None => debug!(
                                    step = step as u64,
                                    "logits_hash skipped: logits stay on the device"
                                ),
                            }
                        }
                        #[cfg(feature = "instrument")]
                        let logits_hash_ticks = elapsed_ticks(logits_hash_started);
                        #[cfg(feature = "instrument")]
                        {
                            let ms = |ticks: u64| {
                                proxima_tensor::instrument::ticks_to_nanos(ticks) as f64 / 1e6
                            };
                            debug!(
                                step = step as u64,
                                root_select_ms = ms(root_select_ticks),
                                post_evaluate_ms = ms(post_evaluate_ticks),
                                pre_logits_ms = ms(pre_logits_ticks),
                                checksum_ms = ms(checksum_ticks),
                                fetch_ms = ms(fetch_ticks),
                                argmax_ms = ms(argmax_ticks),
                                logits_hash_ms = ms(logits_hash_ticks),
                                "token_breakdown_gaps"
                            );
                        }

                        #[cfg(feature = "instrument")]
                        let greedy_pick_started = read_ticks();
                        let select_started = std::time::Instant::now();
                        token_id = match greedy_device_token {
                            Some(picked) => picked,
                            None => select_decoded_token(
                                step,
                                &logits_without_suppressed(last_position, suppressed_ids),
                                &token_history,
                                repeat_window,
                                token_override,
                                sample_config,
                                &mut rng,
                            )?,
                        };
                        if host_timing {
                            eprintln!(
                                "cuda_host_timing: step={step} new_count={new_count} select_token_ms={:.3} since_eval_done_ms={:.3}",
                                select_started.elapsed().as_secs_f64() * 1e3,
                                previous_eval_done
                                    .map_or(0.0, |done| done.elapsed().as_secs_f64() * 1e3),
                            );
                        }
                        token_history.push(token_id);
                        #[cfg(feature = "instrument")]
                        let greedy_pick_ticks = elapsed_ticks(greedy_pick_started);
                        #[cfg(feature = "instrument")]
                        debug!(
                            step = step as u64,
                            cached_len_after = (cached_len_before_step + new_count) as u64,
                            token_sampled = token_id,
                            "decode_loop_step_trace: sampled token fed forward as next step's next_ids"
                        );
                        #[cfg(feature = "instrument")]
                        {
                            emit_token_breakdown(&TokenBreakdown {
                                step,
                                new_count,
                                cached_len_before: cached_len_before_step,
                                step_wall_ticks: elapsed_ticks(step_started),
                                apply_serving_config_ticks,
                                build_position_inputs_ticks,
                                named_blocks_weights_ticks,
                                named_blocks_kv_ticks,
                                kv_cache_upload_bytes,
                                ssm_state_transfer_bytes,
                                evaluate_ticks,
                                layer_cache_append_ticks,
                                layer_cache_append_bytes: layer_cache_append_host_bytes
                                    + device_kv_step_write_bytes,
                                greedy_pick_ticks,
                            });
                            // ROW 130's per-step-reset attribution: kernel / dispatch+
                            // setup / park+spin+wake, all on the CALLING thread's own
                            // wall clock (never summed across the cohort's other worker
                            // threads, which run concurrently with it, not serially
                            // inside it -- see `CohortLeaderAttribution`'s own doc).
                            // `evaluate_ns` is this step's own tick-based total, already
                            // reset per step by `reset_step`; `residual_ns` is
                            // everything `evaluate_ms` paid for that these three terms
                            // do not name -- non-matmul ops (elementwise/reduce/scan),
                            // quantize/transpose bookkeeping, and staged-batch setup
                            // outside the cohort round itself. `saturating_sub` so a
                            // negative residual is impossible to construct by
                            // arithmetic; reported as 0 with `residual_underflow=true`
                            // if the three named terms would have exceeded the parent,
                            // which is itself a sanity-gate failure worth seeing rather
                            // than silently wrapping.
                            let attribution =
                                proxima_tensor::instrument::cohort_leader_attribution();
                            let evaluate_ns = ticks_to_nanos(evaluate_ticks);
                            let named_ns = attribution.kernel_nanos
                                + attribution.dispatch_nanos
                                + attribution.park_spin_wake_nanos;
                            let residual_underflow = named_ns > evaluate_ns;
                            let residual_ns = evaluate_ns.saturating_sub(named_ns);
                            info!(
                                step = step as u64,
                                evaluate_ms = evaluate_ns as f64 / 1e6,
                                kernel_ms = attribution.kernel_nanos as f64 / 1e6,
                                dispatch_ms = attribution.dispatch_nanos as f64 / 1e6,
                                park_spin_wake_ms = attribution.park_spin_wake_nanos as f64 / 1e6,
                                residual_ms = residual_ns as f64 / 1e6,
                                residual_underflow,
                                named_plus_residual_ms = (named_ns + residual_ns) as f64 / 1e6,
                                cached_attention_ops = proxima_tensor::instrument::path_totals()
                                    .op_kind_cached_attention,
                                "token_attribution: per-step kernel/dispatch/park-spin-wake split"
                            );
                            // ROW 140's own redundant-activation-quantize hypothesis
                            // check: `total_calls` vs `distinct_nodes` across every
                            // matmul reduce node this step evaluated. 1:1 kills the
                            // hypothesis; a ratio near the QKV/gate-up fan-out (2-3x)
                            // confirms it.
                            let (quantize_total_calls, quantize_distinct_nodes) =
                                proxima_tensor::instrument::quantize_activation_call_stats();
                            let quantize_cache_hits =
                                proxima_tensor::instrument::QUANTIZE_ACTIVATION_CACHE_HITS.get();
                            info!(
                                step = step as u64,
                                total_calls = quantize_total_calls,
                                distinct_nodes = quantize_distinct_nodes,
                                cache_hits = quantize_cache_hits,
                                "token_quantize_calls: redundant-activation-quantize hypothesis check"
                            );
                            #[cfg(all(feature = "metal", target_os = "macos"))]
                            emit_token_breakdown_metal(
                                step,
                                &metal_stage,
                                RESOLVE_PLAN_TICKS.snapshot_and_reset(),
                                runtime.plans_len(),
                                runtime.plan_hits,
                                runtime.plan_misses,
                                runtime.plan_refits,
                                runtime.arena_allocated_bytes(),
                            );
                            // This arm's `kv_cache.{layer}.*` blocks are ordinary
                            // named blocks folded into `metal_stage`'s weight
                            // counters above (`emit_device_memory_by_class`'s own
                            // doc), never a separately sized device allocation --
                            // `None` here is honest, not a placeholder.
                            #[cfg(all(feature = "metal", target_os = "macos"))]
                            if step == 0 {
                                emit_device_memory_by_class(
                                    step,
                                    metal_stage.block_nocopy_bound_bytes,
                                    metal_stage.block_copied_bytes,
                                    metal_stage.block_offset_bound_bytes,
                                    None,
                                    omega::metal::current_allocated_size().unwrap_or(0),
                                    phys_footprint_bytes(),
                                );
                            }
                        }
                    }
                }

                let residency_boundary_requested = moe_residency.is_some()
                    && moe_pre_gather_enabled(serving_config.moe_pre_gather, expert_protocol)
                    && runtime.uses_gpu()
                    && !monolithic_high_mmap_requested;
                if residency_boundary_requested && let Some(policy) = moe_residency.as_mut() {
                    // Current routes were served from fixed decisions captured
                    // before each gather. Reconcile once after the whole token,
                    // so retained residency actions cannot churn later layers
                    // of the same token.
                    self.reconcile_attached_moe_residency(policy)?;
                    debug!(position = cached_len as u64, "moe_residency_boundary");
                }
                if let Some(policy) = moe_residency.as_ref() {
                    let (high, low, _) = policy.precision_counts();
                    self.moe_high_decisions
                        .store(high, core::sync::atomic::Ordering::Relaxed);
                    self.moe_low_decisions
                        .store(low, core::sync::atomic::Ordering::Relaxed);
                }

                if checkpoint_only {
                    serving = Some(ServingState::Done { cache: cached_len });
                    break 'decode;
                }

                // a cacheless architecture carries no KV between steps, so each
                // step re-enters Prefill over the whole sequence so far
                let settled = if self.layer_roots.is_empty() {
                    match state {
                        ServingState::Prefill { mut positions, .. } => {
                            positions.push(token_id);
                            ServingState::start(positions, cached_len)
                        }
                        _ => {
                            return Err(ServingFsmError::IllegalTransition {
                                attempted: "re_prefill_cacheless",
                            }
                            .into());
                        }
                    }
                } else if matches!(state, ServingState::Prefill { .. }) {
                    state.advance_prefill(token_id, cached_len)?
                } else {
                    state.advance_decode(token_id, cached_len)?
                };
                serving = Some(settled);
                settled_tokens.push(token_id);
            }

            let mut stop = false;
            for (offset, &token_id) in settled_tokens.iter().enumerate() {
                if step >= max_tokens {
                    undelivered = settled_tokens.len() - offset;
                    stop = true;
                    break;
                }
                if offset > 0 {
                    #[cfg(all(feature = "instrument", feature = "metal", target_os = "macos"))]
                    omega::set_capture_step(step as u64);
                    debug!(step = step as u64, "speculative_settled_token");
                }
                let elapsed_ns =
                    u64::try_from(loop_started.elapsed().as_nanos()).unwrap_or(u64::MAX);
                let delivery = deliver_token_async(
                    &self.vocab,
                    token_id,
                    step,
                    prompt_token_count,
                    elapsed_ns,
                    &mut pending_bytes,
                    &mut unigram_leading_space_trimmed,
                    &mut generated_ids,
                    token_producer,
                )
                .await?;
                if step == 0 {
                    host_timing_mark("first_token_delivered");
                }
                if let ControlFlow::Break(by_eos) = delivery {
                    stopped_by_eos = by_eos;
                    undelivered = settled_tokens.len() - offset - 1;
                    stop = true;
                    break;
                }
                step += 1;
            }
            if let Some((eval, roots, positions)) = pending_verify
                && (!stop || runtime.prefix_retention != PrefixRetention::Discard)
            {
                #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
                let commit = |layer: usize, row: usize| {
                    let Some(pair) = ssm_state_buffers.get_mut(layer)? else {
                        return Some(false);
                    };
                    verify_buffers
                        .get_mut(layer)?
                        .commit(pair, second_is_input, row)?;
                    Some(true)
                };
                #[cfg(not(all(feature = "metal-output-placement", target_os = "macos")))]
                let commit = |_: usize, _: usize| Some(false);
                if let Some(batch) = &indexed_verify {
                    batch.settle(&mut layer_caches, settled_tokens.len() - undelivered, &eval)?;
                }
                CommitVerified {
                    backend: core::marker::PhantomData,
                    roots,
                    widths: layer_row_widths,
                    positions,
                    delivered: settled_tokens.len() - undelivered,
                }
                .call((eval, &mut layer_caches, commit))
                .await?;
            }
            if stop {
                break;
            }
        }

        let Some(ServingState::Done { cache: settled_len }) =
            serving.take().map(ServingState::finish)
        else {
            return Err(ServingFsmError::IllegalTransition {
                attempted: "finish_without_state",
            }
            .into());
        };
        // a stop inside an accepted span leaves forwarded rows the caller never received
        flush_carried_state(runtime, &mut layer_caches, &carried_layers)?;
        if !kv_carried.is_empty() {
            let drained = flush_carried_kv(runtime, &mut layer_caches, &kv_carried)?;
            if drained {
                seal_attention_layers(
                    &mut layer_caches,
                    layer_row_widths,
                    block_tokens,
                    seal_horizon_rows,
                    summarizer,
                )?;
            }
        }
        #[cfg(feature = "cuda")]
        debug!(
            carried_host_bytes = runtime.state_carry_host_bytes(),
            "recurrent state pcie bytes after device carry flush"
        );
        let cached_len = settled_len - undelivered;
        if let Some(slot) = prepare_prefix
            && let Some(mut session) = prediction
            && cached_len == initial_history_len
            && cached_len.saturating_sub(session.origin) > 1
        {
            prediction::Proposal {
                pass: prediction::Pass::Prepare,
                session: core::marker::PhantomData,
                positions: &position_plan,
                history: &token_history[..cached_len],
                capacity: cached_len - session.origin,
                bucket: serving_config.kv_bucket_tokens,
                factors: rope_freq_factors(&self.weights),
            }.call((&mut session, runtime)).await?;
            *slot = Some(session.into_prefix());
        }
        if undelivered > 0 {
            for (widths, state) in layer_row_widths.iter().zip(&mut layer_caches) {
                match (widths, state) {
                    (
                        LayerPadRowWidths::Attention {
                            even_odd_row,
                            v_row,
                        },
                        LayerCacheState::Attention(cache),
                    ) => cache.try_truncate(cached_len, *even_odd_row, *v_row)?,
                    (
                        LayerPadRowWidths::DenseAttention {
                            even_odd_row,
                            pass_row,
                            v_row,
                        },
                        LayerCacheState::DenseAttention(cache),
                    ) => {
                        cache.k_first.truncate(cached_len * even_odd_row)?;
                        cache.k_second.truncate(cached_len * even_odd_row)?;
                        cache.k_pass.truncate(cached_len * pass_row)?;
                        cache.v.truncate(cached_len * v_row)?;
                    }
                    _ => {}
                }
            }

        }
        // Exactly the tokens `cached_len` now covers: `seed_ids ++ ids`
        // (this call's own new range) plus however many of its OWN
        // generated tokens have themselves been forward-passed since --
        // every generated token except the last is (the last is only
        // just-sampled, never yet fed back through `evaluate`). Derived
        // from `cached_len` itself rather than re-counting loop iterations,
        // so it is correct on every exit path `decode_until_stop_or_budget`
        // has (`max_tokens` exhaustion, model EOS, `ControlFlow::Break(())`
        // from either phase) without special-casing any of them.
        // Verification may have selected more tokens than the consumer took.
        // Reconstruct only the forwarded tail from the delivered sequence.
        let mut final_ids = token_history;
        final_ids.truncate(initial_history_len);
        let forwarded_generated = cached_len
            .saturating_sub(final_ids.len())
            .min(generated_ids.len());
        final_ids.extend_from_slice(&generated_ids[..forwarded_generated]);
        // a lease needs a device cache whose rows are exactly `final_ids`; anything else flushes as `Keep` does
        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
        let leased = runtime.prefix_retention == PrefixRetention::Lease
            && device_kv.is_some()
            && final_ids.len() == cached_len;
        #[cfg(not(all(feature = "metal-output-placement", target_os = "macos")))]
        let leased = false;
        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
        if let Some(device) = device_kv
            .as_ref()
            .filter(|_| match runtime.prefix_retention {
                PrefixRetention::Keep => true,
                PrefixRetention::Discard => false,
                PrefixRetention::Lease => !leased,
            })
        {
            device.flush(&mut layer_caches, cached_len, positions_needed)?;
            seal_attention_layers(
                &mut layer_caches,
                layer_row_widths,
                block_tokens,
                seal_horizon_rows,
                summarizer,
            )?;
        }
        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
        {
            if runtime.prefix_retention != PrefixRetention::Discard {
                for (buffers, layer) in ssm_state_buffers.iter().zip(&mut layer_caches) {
                    if let (Some((first, second)), LayerCacheState::Ssm(cache)) = (buffers, layer) {
                        let current = if second_is_input { second } else { first };
                        omega::read_placed_buffer_host_into(current, 0, &mut cache.state)?;
                    }
                }
            }
            if let Some(held) = greedy_program.take() {
                runtime.programs.keep_greedy(held);
            }
            runtime.programs.keep_direct_kv(direct_kv_rows);
        }
        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
        if let Some(device) = device_kv.take() {
            #[cfg(all(feature = "instrument", feature = "metal"))]
            emit_gpu_phase("before_release", step);
            runtime.release_placed_buffers();
            if leased {
                let key = self.cache_key(serving_config, runtime, forced_draft_width);
                // this loop holds no checkpoints; the caller owns the request's and attaches them
                runtime.leased_slot =
                    Some(device.into_slot(core::mem::take(&mut final_ids), key, Vec::new()));
            } else if self.kv_buffer_source.is_none() {
                runtime.keep_kv_buffers(device.into_buffers());
            }
            #[cfg(all(feature = "instrument", feature = "metal"))]
            emit_gpu_phase("after_release", step);
        }

        #[cfg(feature = "moe-expert-prefetch")]
        if moe_expert_prefetch_enabled {
            debug!(
                predictions = moe_prefetch_prediction_count,
                hits = moe_prefetch_hit_count,
                overfetch = moe_prefetch_overfetch_count,
                advice_events = moe_prefetch_advice_events,
                advised_bytes = moe_prefetch_advised_bytes,
                "moe_expert_prefetch_stats"
            );
        }

        let text = proxima_tokenizer::decode(&generated_ids, &self.vocab)?;
        // a discarding caller got no flush, so the host rows are stale: hand back the hollow state the single-range path returns; a lease moved the rows out whole
        let final_state = match runtime.prefix_retention {
            PrefixRetention::Discard => PrefixState {
                ids: Vec::new(),
                layer_caches: Vec::new(),
                cached_len: 0,
            },
            PrefixRetention::Lease if leased => PrefixState {
                ids: Vec::new(),
                layer_caches: Vec::new(),
                cached_len: 0,
            },
            PrefixRetention::Keep | PrefixRetention::Lease => PrefixState {
                ids: final_ids,
                layer_caches,
                cached_len,
            },
        };
        #[cfg(feature = "gpu")]
        if max_tokens != 0 && self.has_experts && runtime.uses_gpu()
            && let Some(keep) = serving_config.expert_keep_bytes
        {
            // The forward graph and codec stay unchanged. Only completed
            // requests may retire device references to immutable weights.
            let owned = self.weights.packed_owned().iter().map(|(name, bytes, _)| {
                (name.as_str(), bytes.len(), Some(bytes))
            });
            let borrowed = self.weights.packed.iter().filter_map(|(name, block)| {
                Some((name.as_str(), block.packed_bytes()?.len(), None))
            });
            // Replay the same borrowed selection after the driver has released
            // its buffers. Invalidating a file while the plan still pins it
            // cannot reclaim the pages.
            let selected = || {
                let mut remaining = keep;
                owned.clone().chain(borrowed.clone()).filter(move |(name, len, _)| {
                    if !crate::bind::is_expert_stack(name) {
                        return false;
                    }
                    if let Some(left) = remaining.checked_sub(*len as u64) {
                        remaining = left;
                        return false;
                    }
                    true
                })
            };
            if selected().next().is_some() {
                runtime.drop_weight_plans();
                omega::backend::release_resident_names(selected().map(|(name, _, _)| name));
                let mut released = 0u64;
                for (_, len, payload) in selected() {
                    released = released.saturating_add(len as u64);
                    if let Some(bytes) = payload && let Err(error) = bytes.release_pages() {
                        warn!(release_error = %error, "mapped expert page release failed");
                    }
                }
                speculative_stats.expert_release_bytes += released;
            }
        }
        emit_request_speculative_stats(&speculative_stats.since(&initial_speculative_stats));
        Ok((generated_ids, text, stopped_by_eos, final_state))
    }

    /// [`Self::run_decode_loop`]'s persistent-device-resident-KV arm:
    /// [`SingleRangeProgram`] in place of the two-range `program`, one
    /// [`PlacedBuffer`] triple per layer (`k_even`/`k_odd`/`v`) allocated
    /// ONCE, at `(prompt_len + max_tokens).min(context_length)` capacity
    /// (this call's actual reachable position count, never
    /// `context_length` itself -- see the sizing comment in the body) and
    /// held for this whole call, in place of `LayerCache`'s per-step
    /// `extend_from_slice` growth. Each step places this step's own
    /// freshly rotated key/value (`single_range.cache_roots[layer]`, the
    /// OUTPUT side) into the buffer's tail at `cached_len * row_bytes`, and
    /// reads the SAME buffer back as this step's `kv_cache.{layer}.*`
    /// input (`single_range.cache_input_nodes[layer]`) covering `[0,
    /// cached_len + new_count)` -- one program, one command buffer, the
    /// write visible to the later read through Metal's own whole-resource
    /// hazard tracking (`omega::metal::execute_plan_with_placements`'s own
    /// doc, "Within-call aliasing"). No host round trip either direction:
    /// the cache never leaves the device, and the per-layer cache roots
    /// are not requested as `Evaluated` outputs at all (only
    /// `single_range.logits_root` is).
    ///
    /// `ids`/`token_history`/`sample_config`/`rng` arrive already built by
    /// [`Self::run_decode_loop`]'s shared prefix -- this method's own body
    /// starts exactly where that function's two-range arm does.
    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_decode_loop_placed_kv(
        &self,
        single_range: &SingleRangeProgram,
        ids: Vec<u32>,
        mut token_history: Vec<u32>,
        repeat_window: usize,
        sample_config: SamplingConfig,
        mut rng: fastrand::Rng,
        max_tokens: usize,
        serving_config: &ServingConfig,
        runtime: &mut BackendRuntime,
        token_override: Option<&[u32]>,
        logits_sink: &mut LogitsSink,
        on_token: &mut dyn FnMut(TokenEvent<'_>) -> ControlFlow<(), ()>,
    ) -> Result<(Vec<u32>, String, bool), InteropError> {
        let prompt_token_count = ids.len();
        let block_count = self.architecture.block_count as usize;
        let kv_heads = self.architecture.kv_heads as usize;
        let head_dim = self.architecture.head_dim as usize;
        let pairs = head_dim / 2;
        let context_length = self.serving_context_length(serving_config)? as usize;

        // Sized from what THIS call can actually reach (`prompt_len +
        // max_tokens`), not `context_length` (default 131_072). Capping the
        // allocation at `positions_needed` (never more than
        // `context_length`) cannot admit a step this call could not already
        // reach -- `apply_serving_config` below still rejects any step whose
        // `merged_len` would exceed `context_length`.
        let reachable_positions = (ids.len() + max_tokens).min(context_length);
        let positions_needed = kv_extent(
            reachable_positions,
            context_length,
            serving_config.kv_bucket_tokens,
        );

        let placed_format = NumericFormat::Float32;
        let row_bytes_even_odd = kv_heads * pairs * placed_format.size_bytes();
        let row_bytes_v = kv_heads * head_dim * placed_format.size_bytes();
        let capacity_even_odd = positions_needed * row_bytes_even_odd;
        let capacity_v = positions_needed * row_bytes_v;

        let mut k_even_buffers = Vec::with_capacity(block_count);
        let mut k_odd_buffers = Vec::with_capacity(block_count);
        let mut v_buffers = Vec::with_capacity(block_count);
        for _ in 0..block_count {
            k_even_buffers.push(allocate_placed_buffer(capacity_even_odd)?);
            k_odd_buffers.push(allocate_placed_buffer(capacity_even_odd)?);
            v_buffers.push(allocate_placed_buffer(capacity_v)?);
        }
        // `kv_extent` (unconditional, keyed off
        // `ServingConfig::kv_bucket_tokens`, see that field's own doc)
        // reads `bucket` rows per step whenever `bucket_tokens > 1`,
        // `bucket > merged_len` -- the tail `[merged_len, bucket)` was
        // never written by this call yet. A freshly allocated
        // `MTLBuffer`'s contents are undefined
        // (`omega::metal::zero_placed_buffer`'s own doc), so that tail is
        // zeroed ONCE here, at allocation, rather than paying a per-step
        // re-zero: any row a later step reads was either zeroed here or
        // overwritten by a real rotated key/value this same call already
        // wrote, since `cached_len` only grows. Unconditional (not gated
        // on the `kv-capacity-bucket` cargo feature, which only pulls in
        // `proxima-tensor`'s CPU-side correctness proof and no longer
        // controls this runtime behaviour) because
        // `ServingConfig::default`'s `kv_bucket_tokens: 32` buckets on
        // every build regardless of which cargo features are enabled.
        for layer in 0..block_count {
            omega::metal::zero_placed_buffer(&k_even_buffers[layer], capacity_even_odd)?;
            omega::metal::zero_placed_buffer(&k_odd_buffers[layer], capacity_even_odd)?;
            omega::metal::zero_placed_buffer(&v_buffers[layer], capacity_v)?;
        }

        let kv_cache_names: Vec<(String, String, String)> = (0..block_count)
            .map(|layer| {
                (
                    alloc::format!("kv_cache.{layer}.k_even"),
                    alloc::format!("kv_cache.{layer}.k_odd"),
                    alloc::format!("kv_cache.{layer}.v"),
                )
            })
            .collect();

        // `prepare`'s own element-count check (`omega::metal::prepare`,
        // `found != expected`) runs against EVERY named block, placed or
        // not -- these three names are always input-placed below, so their
        // data is never read, only their LENGTH, which must match this
        // step's `merged_len * elements_per_position`. `resize` only grows
        // when `merged_len` grows past the previous step's value, the same
        // amortized cost `LayerCache::append`'s `extend_from_slice` paid,
        // minus the real data this scratch never holds and the device
        // upload `execute_plan_with_placements` skips for a placed input.
        let mut cache_length_scratch_even_odd: Vec<f32> = Vec::new();
        let mut cache_length_scratch_v: Vec<f32> = Vec::new();

        let resident_names: BTreeSet<&str> = self.resident_names();

        let single_range_hash = program_hash(&single_range.program);
        let mut cached_len = 0usize;
        let mut next_ids = ids;
        let vocab_size = self.architecture.vocab as usize;

        let (generated_ids, stopped_by_eos) = decode_until_stop_or_budget(
            &self.vocab,
            max_tokens,
            prompt_token_count,
            |_step| {
                #[cfg(feature = "instrument")]
                proxima_tensor::instrument::reset_step();
                #[cfg(all(feature = "instrument", feature = "metal", target_os = "macos"))]
                omega::set_capture_step(_step as u64);
                #[cfg(feature = "instrument")]
                let step_started = read_ticks();

                let new_count = next_ids.len();
                let merged_len = cached_len + new_count;
                #[cfg(feature = "instrument")]
                let apply_serving_config_started = read_ticks();
                apply_serving_config(serving_config, merged_len)?;
                #[cfg(feature = "instrument")]
                let apply_serving_config_ticks = elapsed_ticks(apply_serving_config_started);

                #[cfg(feature = "instrument")]
                let build_position_inputs_started = read_ticks();
                let inputs = build_position_inputs(
                    &next_ids,
                    cached_len,
                    self.architecture.head_dim,
                    self.architecture.rope_freq_base,
                    self.architecture.rms_epsilon,
                    rope_freq_factors(&self.weights),
                    self.effective_rope_scaling(serving_config),
                );
                #[cfg(feature = "instrument")]
                let build_position_inputs_ticks = elapsed_ticks(build_position_inputs_started);

                let mut named_blocks: Vec<(&str, QuantizedBlock)> = Vec::with_capacity(
                    self.weights.owned.len()
                        + self.weights.packed.len()
                        + self.weights.packed_owned.len()
                        + 4
                        + block_count * 3,
                );
                named_blocks.push(("ids", QuantizedBlock::Int32(inputs.ids_i32.as_slice())));
                #[cfg(feature = "instrument")]
                let named_blocks_weights_started = read_ticks();
                self.push_weight_blocks(&mut named_blocks, &[])?;
                named_blocks.push(("eps", QuantizedBlock::Float32(inputs.epsilon.as_slice())));
                named_blocks.push(("rope_cos", QuantizedBlock::Float32(inputs.cos.as_slice())));
                named_blocks.push(("rope_sin", QuantizedBlock::Float32(inputs.sin.as_slice())));
                let cached_len_scalar = [cached_len as f32];
                named_blocks.push(("cached_len", QuantizedBlock::Float32(&cached_len_scalar)));
                // See the sibling decode loop's own comment on
                // `lm_head_row` above -- same leaf, same host-supplied
                // reason, this step's own last new row.
                let lm_head_row = new_count
                    .checked_sub(1)
                    .ok_or(InteropError::EmptyForwardTokens)?;
                let lm_head_row_scalar = [lm_head_row as f32];
                named_blocks.push(("lm_head_row", QuantizedBlock::Float32(&lm_head_row_scalar)));
                #[cfg(feature = "instrument")]
                let named_blocks_weights_ticks = elapsed_ticks(named_blocks_weights_started);

                // This step's `kv_cache.{layer}.*` `named_blocks` entries are
                // placeholder scratch, not the real KV cache -- see this
                // arm's own doc on why `execute_plan_with_placements` never
                // uploads them.
                #[cfg(feature = "instrument")]
                let named_blocks_kv_started = read_ticks();
                // `serving_config.kv_bucket_tokens == 1`: `kv_bound_extent
                // == merged_len`, unchanged from the pre-bucketing shape.
                // Otherwise rounded up to that many tokens and capped at
                // `positions_needed` (this call's own per-layer buffer row
                // count) -- see `kv_extent`'s own doc. This is BOTH the
                // scratch named-block length below (the strict
                // `found == expected` validator checks it against the
                // SAME extent the KV `Op::Input` leaves bind to) and
                // `symbols[1]` a few lines down, so the two can never
                // disagree.
                let kv_bound_extent = kv_extent(
                    merged_len,
                    positions_needed,
                    serving_config.kv_bucket_tokens,
                );
                let even_odd_len = kv_bound_extent * kv_heads * pairs;
                let v_len = kv_bound_extent * kv_heads * head_dim;
                if cache_length_scratch_even_odd.len() < even_odd_len {
                    cache_length_scratch_even_odd.resize(even_odd_len, 0.0);
                }
                if cache_length_scratch_v.len() < v_len {
                    cache_length_scratch_v.resize(v_len, 0.0);
                }
                for names in &kv_cache_names {
                    named_blocks.push((
                        names.0.as_str(),
                        QuantizedBlock::Float32(&cache_length_scratch_even_odd[..even_odd_len]),
                    ));
                    named_blocks.push((
                        names.1.as_str(),
                        QuantizedBlock::Float32(&cache_length_scratch_even_odd[..even_odd_len]),
                    ));
                    named_blocks.push((
                        names.2.as_str(),
                        QuantizedBlock::Float32(&cache_length_scratch_v[..v_len]),
                    ));
                }
                #[cfg(feature = "instrument")]
                let named_blocks_kv_ticks = elapsed_ticks(named_blocks_kv_started);

                let mut input_placements: Vec<(NodeId, &PlacedBuffer, usize)> =
                    Vec::with_capacity(block_count * 3);
                let mut output_placements: Vec<(NodeId, &PlacedBuffer, usize)> =
                    Vec::with_capacity(block_count * 3);
                for layer in 0..block_count {
                    let (even_input, odd_input, value_input) =
                        single_range.cache_input_nodes[layer];
                    let (even_output, odd_output, value_output) = single_range.cache_roots[layer];
                    input_placements.push((even_input, &k_even_buffers[layer], 0));
                    input_placements.push((odd_input, &k_odd_buffers[layer], 0));
                    input_placements.push((value_input, &v_buffers[layer], 0));
                    output_placements.push((
                        even_output,
                        &k_even_buffers[layer],
                        cached_len * row_bytes_even_odd,
                    ));
                    output_placements.push((
                        odd_output,
                        &k_odd_buffers[layer],
                        cached_len * row_bytes_even_odd,
                    ));
                    output_placements.push((
                        value_output,
                        &v_buffers[layer],
                        cached_len * row_bytes_v,
                    ));
                }

                let symbols = [new_count as u64, kv_bound_extent as u64];
                // Every placed-output node must also be a `roots` entry, or
                // `prepare`'s `BoundOpBuilder::finish` (`proxima-tensor`'s
                // `bind.rs`) never force-materializes it and its write lands
                // wherever `held`'s end-of-walk flush happens to fall --
                // AFTER every layer's score already read the buffer, and
                // `omega::metal::prepare`'s own `prune_dead` pass drops it
                // from `resolved` entirely (see
                // `omega::metal::execute_plan_with_placements`'s own doc).
                // The two-range path above (`roots.push` for each
                // `cache_roots` entry) already relies on this; this arm was
                // missing it.
                let mut roots: Vec<NodeId> =
                    Vec::with_capacity(2 + single_range.cache_roots.len() * 3);
                roots.push(single_range.logits_root);
                if let Some(scratch) = single_range.duplicate_head_scratch {
                    roots.push(scratch);
                }
                for (even, odd, value) in &single_range.cache_roots {
                    roots.push(*even);
                    roots.push(*odd);
                    roots.push(*value);
                }
                #[cfg(feature = "instrument")]
                let evaluate_started = read_ticks();
                // ROW 329: this step's `execute_plan_with_placements_dispatch_timed`
                // encoder-split result, if the branch below actually took it
                // -- read out here (not inside the match arm) because
                // `report_encoder_split`'s own `gpu_exec_ms` needs
                // `metal_stage_totals`'s post-match snapshot, the same
                // snapshot-and-reset value `emit_token_breakdown_metal`
                // reads a few lines below, never a second counter read.
                #[cfg(all(feature = "instrument", feature = "metal", target_os = "macos"))]
                let mut encoder_split_ns: Option<(u64, u64)> = None;
                // `PROXIMA_METAL_OP_PROFILE_STEP` -- same diagnostic-only,
                // `instrument`-gated, default-off convention as
                // `run_decode_loop`'s own branch above (that one's doc has
                // the full rationale): unset in every production run, so
                // `evaluate_with_placements` is the only path a caller
                // without this env var ever takes on the default decode
                // path too. When set to this step's own index, this ONE
                // step instead runs `evaluate_op_timed_with_placements`
                // (per-op command buffers against the SAME placed-KV
                // shape) and prints the per-op GPU attribution through the
                // identical `report_op_timings` the two-range path already
                // uses.
                #[cfg(all(feature = "instrument", feature = "metal", target_os = "macos"))]
                let evaluated = match std::env::var("PROXIMA_METAL_OP_PROFILE_STEP")
                    .ok()
                    .and_then(|value| value.parse::<usize>().ok())
                {
                    Some(target) if target == _step => {
                        let (evaluated, timings) = runtime.evaluate_op_timed_with_placements(
                            &single_range.program,
                            &symbols,
                            &named_blocks,
                            &roots,
                            &resident_names,
                            &input_placements,
                            &output_placements,
                            (None, None),
                        )?;
                        report_op_timings(_step, &timings, &single_range.program);
                        evaluated
                    }
                    // `PROXIMA_METAL_DISPATCH_PROFILE_STEP` -- this branch's
                    // own per-dispatch-in-the-batched-buffer twin: same
                    // default-off, `instrument`-gated, one-env-var-per-step
                    // convention as `PROXIMA_METAL_OP_PROFILE_STEP` above,
                    // reusing `report_op_timings` unchanged since
                    // `evaluate_dispatch_timed_with_placements` returns the
                    // same `Vec<OpGpuTiming>` shape.
                    _ if std::env::var("PROXIMA_METAL_DISPATCH_PROFILE_STEP")
                        .ok()
                        .and_then(|value| value.parse::<usize>().ok())
                        == Some(_step) =>
                    {
                        let (evaluated, timings, sampling_mode, split_ns) = runtime
                            .evaluate_dispatch_timed_with_placements(
                                &single_range.program,
                                &symbols,
                                &named_blocks,
                                &roots,
                                &resident_names,
                                &input_placements,
                                &output_placements,
                                (None, None),
                            )?;
                        info!(
                            step = _step as u64,
                            sampling_mode,
                            "dispatch_profile: per-dispatch gpu-timestamp sampling mode"
                        );
                        report_op_timings(_step, &timings, &single_range.program);
                        encoder_split_ns = split_ns;
                        evaluated
                    }
                    _ => runtime.evaluate_with_placements(
                        single_range_hash,
                        &single_range.program,
                        &symbols,
                        &named_blocks,
                        &roots,
                        &resident_names,
                        &input_placements,
                        &output_placements,
                        None,
                        (None, None),
                        false,
                    )?,
                };
                #[cfg(not(all(feature = "instrument", feature = "metal", target_os = "macos")))]
                let evaluated = runtime.evaluate_with_placements(
                    single_range_hash,
                    &single_range.program,
                    &symbols,
                    &named_blocks,
                    &roots,
                    &resident_names,
                    &input_placements,
                    &output_placements,
                    None,
                    (None, None),
                    false,
                )?;
                #[cfg(feature = "instrument")]
                let evaluate_ticks = elapsed_ticks(evaluate_started);
                // Snapshot-and-reset (`metal_stage_totals`'s own doc), so this
                // read must happen exactly once per step, immediately after
                // this step's own `evaluate_with_placements` call --
                // `block_offered_bytes` below is this step's REAL device
                // upload byte count: the three `kv_cache.{layer}.*` scratch
                // blocks pushed above never actually upload (they are
                // `input_placements` entries, which `execute_plan_with_placements`
                // binds directly to the caller's own device buffer instead of
                // staging through `upload_block` -- see that function's own
                // doc, "skipping the per-call `upload_block`/
                // `upload_packed_bytes` host round trip entirely"), so this
                // count legitimately falls to just the resident weights'
                // one-time cost after step 0, never a hardcoded zero.
                #[cfg(all(feature = "instrument", feature = "metal", target_os = "macos"))]
                let metal_stage = metal_stage_totals();
                #[cfg(all(feature = "instrument", feature = "metal", target_os = "macos"))]
                {
                    runtime.plan_handoff_reuses += metal_stage.plan_handoff_reuses;
                }
                // `max_command_buffers_per_token == 0` (the default) leaves this
                // step's command-buffer count unmeasured -- ROW invariant 1 is a
                // caller-opted-in ceiling, not an unconditional assertion.
                #[cfg(all(feature = "instrument", feature = "metal", target_os = "macos"))]
                if serving_config.max_command_buffers_per_token > 0
                    && metal_stage.gpu_exec_calls
                        > serving_config.max_command_buffers_per_token as u64
                {
                    return Err(InteropError::TooManyCommandBuffers {
                        step: _step,
                        committed: metal_stage.gpu_exec_calls,
                        limit: serving_config.max_command_buffers_per_token,
                    });
                }
                #[cfg(all(feature = "instrument", feature = "metal", target_os = "macos"))]
                debug!(
                    step = _step as u64,
                    cached_len = cached_len as u64,
                    evaluate_ms = ticks_to_nanos(evaluate_ticks) as f64 / 1e6,
                    evaluate_start_raw_s = ticks_to_nanos(evaluate_started.as_raw()) as f64 / 1e9,
                    evaluate_end_raw_s =
                        ticks_to_nanos(evaluate_started.as_raw().wrapping_add(evaluate_ticks))
                            as f64
                            / 1e9,
                    gpu_exec_ms = ticks_to_nanos(metal_stage.gpu_exec_ticks) as f64 / 1e6,
                    prepare_ms = ticks_to_nanos(metal_stage.prepare_ticks) as f64 / 1e6,
                    pipeline_misses = metal_stage.pipeline_misses,
                    pipeline_compile_ms =
                        ticks_to_nanos(metal_stage.pipeline_compile_ticks) as f64 / 1e6,
                    op_setup_ms = ticks_to_nanos(metal_stage.op_setup_ticks) as f64 / 1e6,
                    block_upload_ms = ticks_to_nanos(metal_stage.block_upload_ticks) as f64 / 1e6,
                    readback_ms = ticks_to_nanos(metal_stage.readback_ticks) as f64 / 1e6,
                    "token_stages"
                );
                #[cfg(all(feature = "instrument", feature = "metal", target_os = "macos"))]
                if let Some(split_ns) = encoder_split_ns {
                    report_encoder_split(
                        _step,
                        split_ns,
                        ticks_to_nanos(metal_stage.gpu_exec_ticks),
                    );
                }
                #[cfg(feature = "instrument")]
                let cached_len_before_step = cached_len;
                cached_len = merged_len;

                let (logits, _shape) = evaluated.get(single_range.logits_root).ok_or(
                    InteropError::MissingEvaluatedNode {
                        node: single_range.logits_root,
                    },
                )?;
                // `logits_root` must be the `lm_head_row`-gathered LAST row
                // only (`crate::lowering`'s doc on `BoundProgram::logits_root`)
                // -- exactly one row of `vocab_size`. A program that
                // hands back the full `[new_count, vocab]` buffer is
                // rejected here rather than silently sampled at row 0.
                if logits.len() != vocab_size {
                    return Err(InteropError::LogitsShapeMismatch {
                        expected_rows: 1,
                        found_rows: logits.len() / vocab_size,
                        vocab: vocab_size,
                    });
                }
                let last_position = &logits[..vocab_size];
                #[cfg(all(feature = "instrument", feature = "metal", target_os = "macos"))]
                let barriers_step = metal_stage.barriers_emitted;
                #[cfg(not(all(feature = "instrument", feature = "metal", target_os = "macos")))]
                let barriers_step = 0_u64;
                logits_sink.observe(last_position, barriers_step);
                // same debug-level gate as the batch decode path's logits_hash.
                #[cfg(feature = "gpu")]
                if event_enabled(module_path!(), Level::DEBUG)
                    && let Some(hash) = logits_bits_hash(last_position)
                {
                    debug!(
                        step = _step as u64,
                        hash = %format!("0x{hash:016x}"),
                        "logits_hash"
                    );
                }

                #[cfg(feature = "instrument")]
                let greedy_pick_started = read_ticks();
                let token_id = match token_override.and_then(|forced| forced.get(_step)) {
                    Some(&forced_token) => forced_token,
                    None => {
                        let recent_window_start = token_history.len().saturating_sub(repeat_window);
                        let recent_tokens = &token_history[recent_window_start..];
                        let logits = logits_without_suppressed(
                            last_position,
                            suppressed_eog_ids(&self.vocab, serving_config.ignore_eos),
                        );
                        sample_next_token(&logits, recent_tokens, sample_config, &mut rng)
                            .ok_or(InteropError::EmptyLogits)?
                    }
                };
                token_history.push(token_id);
                #[cfg(feature = "instrument")]
                let greedy_pick_ticks = elapsed_ticks(greedy_pick_started);
                next_ids = alloc::vec![token_id];

                #[cfg(feature = "instrument")]
                {
                    emit_token_breakdown(&TokenBreakdown {
                        step: _step,
                        new_count,
                        cached_len_before: cached_len_before_step,
                        step_wall_ticks: elapsed_ticks(step_started),
                        apply_serving_config_ticks,
                        build_position_inputs_ticks,
                        named_blocks_weights_ticks,
                        named_blocks_kv_ticks,
                        // No host-side KV cache exists on this arm (the cache
                        // lives entirely in `k_even_buffers`/`k_odd_buffers`/
                        // `v_buffers`, device-resident for the whole call), so
                        // there is no real host-upload byte count to report
                        // here. `metal_stage.block_offered_bytes` used to fill
                        // this field instead (ROW 369) -- that is the whole
                        // bound program's residency census, weights included,
                        // not a KV-cache-specific count, and it is already
                        // reported honestly under its own name by
                        // `emit_token_breakdown_metal`'s `block_offered_bytes`
                        // field below.
                        kv_cache_upload_bytes: 0,
                        ssm_state_transfer_bytes: 0,
                        evaluate_ticks,
                        // No separate host layer-cache append step on this
                        // arm -- `output_placements` above writes each
                        // layer's freshly rotated key/value straight into its
                        // `PlacedBuffer` as part of the SAME evaluate call
                        // `evaluate_ticks` already timed, so there is no
                        // second cost to attribute here.
                        layer_cache_append_ticks: 0,
                        layer_cache_append_bytes: kv_cache_format::step_write_bytes(
                            (&placed_format, &placed_format),
                            new_count as u64,
                            (0..block_count)
                                .map(|_| ((kv_heads * pairs) as u64, (kv_heads * head_dim) as u64)),
                        ),
                        greedy_pick_ticks,
                    });
                    #[cfg(all(feature = "metal", target_os = "macos"))]
                    emit_token_breakdown_metal(
                        _step,
                        &metal_stage,
                        RESOLVE_PLAN_TICKS.snapshot_and_reset(),
                        runtime.placed_plans_len(),
                        runtime.plan_hits,
                        runtime.plan_misses,
                        runtime.plan_refits,
                        runtime.arena_allocated_bytes(),
                    );
                    #[cfg(all(feature = "metal", target_os = "macos"))]
                    if _step == 0 {
                        let kv_cache_device_bytes =
                            (block_count * (2 * capacity_even_odd + capacity_v)) as u64;
                        emit_device_memory_by_class(
                            _step,
                            metal_stage.block_nocopy_bound_bytes,
                            metal_stage.block_copied_bytes,
                            metal_stage.block_offset_bound_bytes,
                            Some(kv_cache_device_bytes),
                            omega::metal::current_allocated_size().unwrap_or(0),
                            phys_footprint_bytes(),
                        );
                    }
                }

                Ok(token_id)
            },
            on_token,
        )?;

        let text = proxima_tokenizer::decode(&generated_ids, &self.vocab)?;
        Ok((generated_ids, text, stopped_by_eos))
    }

    /// A one-shot forward pass over `prompt` (BOS forced, fresh KV state,
    /// same input-binding shape as `Self::run_decode_loop`'s own first
    /// step) that returns the raw values for each requested `NodeId`
    /// instead of sampling a token from the final logits.
    ///
    /// Exists as this crate's cross-oracle diagnostic surface: a decoded
    /// token is an argmax, and an argmax destroys exactly the information
    /// that tells a near-tied bf16-vs-f16 rounding gap apart from a gross
    /// defect. [`Self::forward_logits`] is the `node_ids == [logits_root]`
    /// convenience most callers want; this general form additionally lets a
    /// caller bisect a numeric divergence by depth: build
    /// [`proxima_tensor::spec::gqa_cached_forward_program_with_experts`]
    /// again at a shorter `block_count` against this same architecture and
    /// read off the last shared `NodeId` (`proxima_tensor::op::append`'s
    /// id-is-index invariant guarantees the two programs agree on every
    /// `NodeId` up to the point they diverge) -- that id is the residual
    /// stream's value right after that layer, comparable directly against
    /// an oracle's own per-layer tensor dump.
    /// `examples/smollm2_logit_oracle_diff.rs` is the worked tool.
    ///
    /// # Errors
    ///
    /// Whatever tokenizing `prompt` against this checkpoint's own
    /// [`Vocab`] or evaluating its forward program can fail with, plus
    /// [`InteropError::MissingEvaluatedNode`] if any `node_ids` entry was
    /// never computed by this checkpoint's own forward program (a caller
    /// passed a `NodeId` from a differently-shaped program).
    pub fn forward_node_values(
        &self,
        prompt: &str,
        node_ids: &[NodeId],
    ) -> Result<Vec<Vec<f32>>, InteropError> {
        self.forward_node_values_on_backend(prompt, node_ids, 0)
    }

    /// Stream selected graph outputs in the requested zero-based layer order
    /// for each prefill chunk. The visitor borrows each flat row-major slab
    /// until it returns. The selector resolves a diagnostic field on the active graph.
    /// Supply one scratch node per layer. Its contents are specific to the last graph.
    pub fn visit_prefill_layers(
        &self,
        prompt: &str,
        layers: &[usize],
        select: fn(&proxima_tensor::spec::MoeLayerDiagnostics) -> NodeId,
        nodes: &mut [NodeId],
        serving_config: &ServingConfig,
        mut visit: impl FnMut(usize, &[HostElement]) -> Result<(), InteropError> + Send,
    ) -> Result<(), InteropError> {
        if layers.is_empty() || layers.len() != nodes.len() || layers.iter().any(|&i| i >= self.moe_layer_diagnostics.len()) {
            return Err(InteropError::InvalidRecurrentConfig {
                reason: "expected at least one available output layer",
            });
        }
        let mut sink = NodeValuesSink::Layers { layers, select, nodes, visit: &mut visit };
        let (mut runtime, _pinned) = self.pinned_runtime(serving_config);
        self.run_decode_loop_observed_seeded(
            prompt, 1, serving_config, &mut runtime, None,
            &mut LogitsSink::Discard, &mut sink, &mut |_event| ControlFlow::Continue(()),
            None, true, None, None,
        )?;
        Ok(())
    }


    /// Captures `node_ids` after every stateful prompt-position evaluation
    /// through the ordinary cached decode loop, under the caller's whole
    /// [`ServingConfig`] (backend via `gpu_layers`, `exact_activations`, cache
    /// quantization) so a diagnostic sees the same numerics a decode uses. This
    /// is the causal companion to [`Self::forward_node_values_on_backend`], whose
    /// cache is always empty.
    ///
    /// # Errors
    ///
    /// Whatever the cached decode loop fails with for `prompt` under `serving_config`.
    pub fn forward_cached_node_values_on_backend(
        &self,
        prompt: &str,
        node_ids: &[NodeId],
        serving_config: &ServingConfig,
    ) -> Result<Vec<Vec<Vec<f32>>>, InteropError> {
        let (mut runtime, _pinned) = self.pinned_runtime(serving_config);
        let mut steps = Vec::new();
        let mut node_values_sink = NodeValuesSink::Collect {
            nodes: node_ids,
            steps: &mut steps,
        };
        let _ = self.run_decode_loop_observed_seeded(
            prompt,
            1,
            serving_config,
            &mut runtime,
            None,
            &mut LogitsSink::Discard,
            &mut node_values_sink,
            &mut |_event| ControlFlow::Continue(()),
            None,
            true,
            None,
            None,
        )?;
        Ok(steps)
    }

    /// [`Self::forward_node_values`] with the backend left open --
    /// `gpu_layers` reaches `BackendRuntime::new`/`select_backend` the
    /// same way [`Self::generate_with_serving_config`]'s own
    /// `serving_config.gpu_layers` already does, so this one-shot forward
    /// can be pinned to CPU (`0`) or Metal ([`crate::serving::GPU_LAYERS_ALL`],
    /// `metal`-featured builds only) instead of always running CPU the way
    /// [`Self::forward_node_values`] does today. `crate::quality`'s
    /// reference-vs-variant harness is the reason this exists: comparing
    /// Metal's own decode path against the CPU reference needs the SAME
    /// one-shot forward run on each backend in turn, not two different
    /// programs.
    ///
    /// # Errors
    ///
    /// Whatever [`Self::forward_node_values`] can fail with, plus
    /// [`InteropError::UnsupportedServingConfig`] if `gpu_layers` requests a
    /// backend [`apply_serving_config`] does not accept (`0` and
    /// [`crate::serving::GPU_LAYERS_ALL`] on a `metal`-featured build are the
    /// only two).
    pub fn forward_node_values_on_backend(
        &self,
        prompt: &str,
        node_ids: &[NodeId],
        gpu_layers: i32,
    ) -> Result<Vec<Vec<f32>>, InteropError> {
        let mut serving_config = supported_serving_config(
            gpu_layers,
            #[cfg(all(feature = "metal", target_os = "macos"))]
            omega::MathMode::default(),
        );
        serving_config.recurrent = self.recurrent;
        let ids = proxima_tokenizer::encode_with_bos_eos(
            prompt,
            &self.vocab,
            wants_bos(&self.vocab),
            self.vocab.add_eos_token().unwrap_or(false),
        )?;
        self.forward_node_values_from_ids(&ids, node_ids, &serving_config)
    }

    /// [`Self::forward_node_values_on_backend`] over caller-chosen token ids
    /// and the caller's whole [`ServingConfig`]: one forward from an empty
    /// cache over exactly `ids`, no BOS or EOS added, reading back `node_ids`.
    /// The ids are the ones a frozen prefix names, so a diagnostic compares
    /// token for token; the config carries the backend, the numeric policy and
    /// the recurrent policy the graph must have been lowered under
    /// (`Self::admit_recurrent`).
    ///
    /// # Errors
    ///
    /// [`InteropError::EmptyForwardTokens`] for no ids,
    /// [`InteropError::InvalidForwardToken`] for an id outside the vocabulary,
    /// the recurrent admission errors, and whatever
    /// [`Self::forward_node_values_on_backend`] can fail with.
    pub fn forward_node_values_from_ids(
        &self,
        ids: &[u32],
        node_ids: &[NodeId],
        serving_config: &ServingConfig,
    ) -> Result<Vec<Vec<f32>>, InteropError> {
        self.admit_recurrent(serving_config)?;
        if ids.is_empty() {
            return Err(InteropError::EmptyForwardTokens);
        }
        let vocab = self.architecture.vocab as usize;
        if let Some((position, token)) = ids
            .iter()
            .copied()
            .enumerate()
            .find(|(_, token)| *token as usize >= vocab)
        {
            return Err(InteropError::InvalidForwardToken {
                position,
                token,
                vocab,
            });
        }
        let mut serving_config = *serving_config;
        #[cfg(feature = "gpu")]
        validate_omega_runtime_config(&serving_config)?;
        self.apply_context_resolution(&mut serving_config)?;
        // same gate and activation as `run_decode_loop_through_cache`: without it this evaluation fills the thread's ambient resident cache, which no model owns once it drops
        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
        let mut serving = proxima_primitives::driver::block_on(self.serving.lock());
        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
        let _active = serving.activate();
        let (mut runtime, _pinned) = self.pinned_runtime(&serving_config);
        apply_serving_config(&serving_config, ids.len())?;
        let inputs = build_position_inputs(
            ids,
            0,
            self.architecture.head_dim,
            self.architecture.rope_freq_base,
            self.architecture.rms_epsilon,
            rope_freq_factors(&self.weights),
            self.effective_rope_scaling(&serving_config),
        );

        // The SAME program-derived cache-leaf-name/step_inputs assembly
        // `Self::run_decode_loop_observed_seeded` calls -- before this,
        // this method hard-coded `kv_cache.{layer}.{k_even,k_odd,v}` and
        // never ran `sliding_rope_inputs` at all, so a program with
        // differently-named cache leaves (or a leaf only
        // `sliding_rope_inputs` feeds) surfaced `InteropError::UnboundInputName`
        // the moment a caller tapped an interior node here instead of
        // decoding. `cached_len: 0`, `new_start: 0`, `new_count:
        // ids.len()` -- this is always a one-shot forward from an empty
        // cache over the WHOLE prompt (this method's own doc).
        let (cache_names, layer_row_widths) = self.layer_cache_layout();
        let mut layer_caches = self.fresh_layer_caches(
            &KvFormats::of(&serving_config),
            cache_names,
            layer_row_widths,
            ids.len(),
            0,
        )?;
        let mut kv_pad_scratch: Vec<KvPadScratch> = self
            .layer_roots
            .iter()
            .map(|_| KvPadScratch::new(&KvFormats::of(&serving_config)))
            .collect::<Result<_, _>>()?;
        let mut dense_attention_pad_scratch: Vec<DenseAttentionPadScratch> = self
            .layer_roots
            .iter()
            .map(|_| DenseAttentionPadScratch::new())
            .collect();
        let mut step_input_scratch: Vec<StepInput> = Vec::new();
        let mut ple_rows_scratch: Vec<i32> = Vec::new();

        let mut named_blocks: Vec<(&str, QuantizedBlock)> = Vec::with_capacity(
            self.weights.owned.len()
                + self.weights.packed.len()
                + self.weights.packed_owned.len()
                + 6
                + cache_names.len() * 4,
        );
        self.push_weight_blocks(&mut named_blocks, &[])?;
        // `gqa_cached_forward_program_with_experts`'s own `cached_len`
        // `Op::Input` (ROW 404/405's runtime bound the fused Metal
        // `CachedAttention` kernel reads) is present on every program this
        // method evaluates, fresh-KV or not -- this is always a one-shot
        // forward from an empty cache (this method's own doc), so `0.0` is
        // the only correct value.
        let cached_len_scalar = [0.0f32];
        // Same `lm_head_row` leaf the decode loop feeds -- this one-shot
        // forward's own `ids` IS the whole prompt, so `ids.len() - 1` is
        // its last row, matching `Self::forward_logits_on_backend`'s own
        // "last prompt position" doc. A caller of
        // `Self::forward_node_values_on_backend` wanting the FULL
        // per-position logits (not just the last row) has no opt-in path
        // yet -- residual, not fixed here.
        let lm_head_row_scalar = [(ids.len() - 1) as f32];
        let kv_bound_extent = cached_kv_extent(
            runtime.pads_cached_kv(self.program_hash, ids.len()),
            0,
            ids.len(),
            serving_config.kv_bucket_tokens,
            0,
        );

        let sliding_len_scalar = sliding_cached_len_scalar(&layer_caches, 0);
        let symbols = self.push_step_named_blocks(
            &inputs,
            &cached_len_scalar,
            &sliding_len_scalar,
            &lm_head_row_scalar,
            0,
            ids.len(),
            cache_names,
            &mut layer_caches,
            layer_row_widths,
            kv_bound_extent,
            &mut kv_pad_scratch,
            &mut dense_attention_pad_scratch,
            &mut step_input_scratch,
            ids,
            &[],
            &mut ple_rows_scratch,
            has_hashed_rows(&self.program),
            &[],
            (None, None),
            &mut named_blocks,
            self.single_position_step,
            None,
        )?;

        let resident_names: BTreeSet<&str> = self.resident_names();

        // A one-shot diagnostic forward, not a decode step -- no
        // `ExpertSlab::begin_step` `StepGuard` scopes this call, so it
        // reads whatever is currently paged (this checkpoint's own aliased
        // stack, absent a caller ever paging one) exactly as
        // `run_reduce_with_quantized_weights` always has: `None` here is
        // not "experts disabled", it is "no per-step snapshot applies to a
        // call outside the decode loop".
        // The recurrent-routed diagnostic can request an interior routed node, so
        // keep it on the partition-isolated seam. Other one-shot forwards
        // retain the ordinary evaluator and its normal cache bookkeeping.
        let evaluated = if self.has_experts {
            runtime.evaluate_segment(
                &self.program,
                &symbols,
                &named_blocks,
                node_ids,
                &resident_names,
                None,
            )?
        } else {
            runtime.evaluate(
                (&self.program, self.program_hash),
                &symbols,
                &named_blocks,
                node_ids,
                &resident_names,
                None,
            )?
        };

        node_ids
            .iter()
            .map(|node| {
                evaluated
                    .get(*node)
                    .map(|(data, _shape)| data.to_vec())
                    .ok_or(InteropError::MissingEvaluatedNode { node: *node })
            })
            .collect()
    }

    /// [`Self::forward_node_values`] against `[Self::logits_root]`, sliced
    /// to just the LAST prompt position -- the convenience a caller
    /// cross-checking a decoded token's own logits (not an intermediate
    /// layer) wants. See that method's own doc for why a raw logit vector,
    /// not a sampled token, is what this crate's cross-oracle diagnostics
    /// need.
    ///
    /// # Errors
    ///
    /// Whatever [`Self::forward_node_values`] can fail with.
    pub fn forward_logits(&self, prompt: &str) -> Result<Vec<f32>, InteropError> {
        self.forward_logits_on_backend(prompt, 0)
    }

    /// [`Self::forward_logits`] with the backend left open, same
    /// [`Self::forward_node_values_on_backend`]-vs-[`Self::forward_node_values`]
    /// relationship: [`Self::forward_logits`] always pins `gpu_layers: 0`
    /// (CPU), this lets a caller ask for the Metal backend's own one-shot
    /// logits instead.
    ///
    /// # Errors
    ///
    /// Whatever [`Self::forward_node_values_on_backend`] can fail with.
    pub fn forward_logits_on_backend(
        &self,
        prompt: &str,
        gpu_layers: i32,
    ) -> Result<Vec<f32>, InteropError> {
        let prompt_ids = proxima_tokenizer::encode_with_bos_eos(
            prompt,
            &self.vocab,
            wants_bos(&self.vocab),
            self.vocab.add_eos_token().unwrap_or(false),
        )?;
        if self.single_position_step && prompt_ids.len() > 1 {
            let serving_config = supported_serving_config(
                gpu_layers,
                #[cfg(all(feature = "metal", target_os = "macos"))]
                omega::MathMode::default(),
            );
            let (mut runtime, _pinned) = self.pinned_runtime(&serving_config);
            let mut captured = Vec::new();
            let mut logits_sink = LogitsSink::Collect(&mut captured);
            let mut on_token = |_event: TokenEvent<'_>| ControlFlow::Continue(());
            self.run_decode_loop_observed(
                prompt,
                1,
                &serving_config,
                &mut runtime,
                None,
                &mut logits_sink,
                &mut on_token,
            )?;
            return captured.pop().ok_or(InteropError::EmptyLogits);
        }
        // `forward_node_values_on_backend` re-tokenizes `prompt` itself;
        // this binding survives only for the `instrument`-gated debug
        // event below (`prompt_tokens`) now that the last-row slice no
        // longer needs a token count to index with.
        #[cfg(feature = "instrument")]
        let ids = proxima_tokenizer::encode_with_bos_eos(
            prompt,
            &self.vocab,
            wants_bos(&self.vocab),
            self.vocab.add_eos_token().unwrap_or(false),
        )?;
        let mut values =
            self.forward_node_values_on_backend(prompt, &[self.logits_root], gpu_layers)?;
        let logits = values.remove(0);
        let vocab_size = self.architecture.vocab as usize;
        // `logits_root` must be the `lm_head_row`-gathered LAST row only
        // (`crate::lowering`'s doc on `BoundProgram::logits_root`) --
        // exactly one row of `vocab_size`. A program that
        // hands back the full `[new_count, vocab]` buffer is rejected here
        // rather than silently sampled at row 0.
        if logits.len() != vocab_size {
            return Err(InteropError::LogitsShapeMismatch {
                expected_rows: 1,
                found_rows: logits.len() / vocab_size,
                vocab: vocab_size,
            });
        }
        let last_position = logits[..vocab_size].to_vec();

        #[cfg(feature = "instrument")]
        {
            let mut ranked: Vec<usize> = (0..last_position.len()).collect();
            ranked.sort_by(|left, right| {
                last_position[*right]
                    .total_cmp(&last_position[*left])
                    .then_with(|| left.cmp(right))
            });
            let top1_token = ranked[0] as u64;
            let top1_logit = f64::from(last_position[ranked[0]]);
            debug!(
                prompt_tokens = ids.len() as u64,
                top1_token,
                top1_logit,
                "computed one-shot forward logits for cross-oracle comparison"
            );
        }

        Ok(last_position)
    }
}

#[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
pub(super) fn use_metal_output_placements(
    has_recurrent_state: bool,
    monolithic_all_low: bool,
) -> bool {
    // `evaluate_with_placements` has carried `expert_sources` since it grew
    // `execute_plan_named_with_placements_and_expert_sources` -- excluding
    // routed-expert steps here (ROW 549) used to send every recurrent-routed
    // (MoE + GDN) decode step through the unplaced `runtime.evaluate`
    // fallback, so the fused `GatedDeltaNet` state_out
    // (`omega::metal::encode_op`) never found its caller-owned buffer in
    // `device_buffers` and silently discarded the recurrent state every
    // step.
    monolithic_all_low || has_recurrent_state
}

/// every input the decode loop's arm chain reads, so a step no arm matches
/// reports why instead of silently taking a host-state path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct DecodeArmInputs {
    pub(super) has_recurrent_state: bool,
    pub(super) device_places_state: bool,
    pub(super) pre_gather: bool,
    pub(super) monolithic_all_low: bool,
    pub(super) ssm_input_placements: usize,
    pub(super) ssm_output_placements: usize,
    pub(super) expert_sources: bool,
}

/// the arm reached when no placed or pre-gather arm ran. A program without
/// recurrent state, or a backend that does not place state (the CPU and CUDA
/// engines carry state through the evaluator), runs the evaluator arm; a
/// placing backend with recurrent state that reaches here has no arm.
pub(super) fn select_unplaced_arm(inputs: &DecodeArmInputs) -> Result<(), InteropError> {
    if inputs.has_recurrent_state && inputs.device_places_state {
        return Err(InteropError::NoDecodeArm {
            has_recurrent_state: inputs.has_recurrent_state,
            device_places_state: inputs.device_places_state,
            pre_gather: inputs.pre_gather,
            monolithic_all_low: inputs.monolithic_all_low,
            ssm_input_placements: inputs.ssm_input_placements,
            ssm_output_placements: inputs.ssm_output_placements,
            expert_sources: inputs.expert_sources,
        });
    }
    Ok(())
}

pub(super) fn moe_pre_gather_enabled(configured: bool, routed_experts: bool) -> bool {
    configured && routed_experts
}

/// device kv/state carry exists only on the whole-graph `runtime.evaluate`;
/// the segmented pre-gather path (`evaluate_segment`) never carries, so a step
/// carries iff it is eligible, the runtime carries, and it is not pre-gather.
pub(super) fn carries_on_device_this_step(
    eligible: bool,
    runtime_carries_state_on_device: bool,
    pre_gather_this_step: bool,
) -> bool {
    eligible && runtime_carries_state_on_device && !pre_gather_this_step
}

pub(super) fn moe_admit_low_copy(source: Codec, target: Codec) -> bool {
    source == target
}

#[cfg(any(test, feature = "gpu"))]
pub(super) fn moe_monolithic_all_low_enabled(
    pre_gather: bool,
    uses_gpu: bool,
    requested: bool,
    _step: usize,
) -> bool {
    pre_gather && uses_gpu && requested
}

#[cfg(any(test, all(feature = "metal", target_os = "macos")))]
pub(super) fn should_release_monolithic_sources(
    monolithic_all_low: bool,
    retain_for_warmup: bool,
) -> bool {
    monolithic_all_low && !retain_for_warmup
}

pub(super) fn map_expert_sources_to_segment<'source>(
    family: &str,
    layer: usize,
    source_program: &[Op],
    segment_program: &[Op],
    expert_sources: &BTreeMap<NodeId, ExpertSource<'source>>,
) -> Result<BTreeMap<NodeId, ExpertSource<'source>>, InteropError> {
    let mut mapped = BTreeMap::new();
    for (source_node, source) in expert_sources {
        let source_name = source_program
            .get(source_node.0 as usize)
            .map(Op::name)
            .ok_or_else(|| InteropError::PreGatherExecutionUnsupported {
                architecture: String::from(family),
                reason: alloc::format!(
                    "layer {layer} expert source node {} is outside the source program",
                    source_node.0
                ),
            })?;
        let mut found = false;
        for (position, operation) in segment_program.iter().enumerate() {
            if operation.name() == source_name {
                mapped.insert(NodeId(position as u32), *source);
                found = true;
            }
        }
        if !found {
            return Err(InteropError::PreGatherExecutionUnsupported {
                architecture: String::from(family),
                reason: alloc::format!(
                    "layer {layer} expert source node {} named {source_name:?} is absent from the gather segment",
                    source_node.0
                ),
            });
        }
    }
    Ok(mapped)
}

#[derive(Clone)]
struct KvCarryLeaf {
    input: NodeId,
    output: NodeId,
    layer: usize,
    field: usize,
}

fn has_hashed_rows(program: &[Op]) -> bool {
    program.iter().any(|op| op.name().is_some_and(|name| name.as_bytes() == b"ple_rows"))
}

fn is_delta_input(name: &[u8]) -> bool {
    name.strip_prefix(b"gdn_prefill.")
        .and_then(|suffix| suffix.strip_suffix(b".delta_out"))
        .is_some_and(|index| !index.is_empty() && index.iter().all(u8::is_ascii_digit))
}

fn program_input_nodes(program: &[Op]) -> BTreeMap<&[u8], NodeId> {
    program
        .iter()
        .enumerate()
        .filter_map(|(index, operation)| match operation {
            Op::Input {
                name: Some(name), ..
            } => Some((name.as_bytes(), NodeId(index as u32))),
            _ => None,
        })
        .collect()
}

fn ssm_carry_layers(
    program: &[Op],
    cache_names: &[LayerCacheNames],
    layer_roots: &[LayerCacheRoots],
) -> Vec<(usize, NodeId, NodeId)> {
    let inputs = program_input_nodes(program);
    layer_roots
        .iter()
        .zip(cache_names)
        .enumerate()
        .filter_map(|(layer, (roots, names))| match (roots, names) {
            (LayerCacheRoots::Ssm { state_out, .. }, LayerCacheNames::Ssm { state, .. }) => inputs
                .get(state.as_bytes())
                .map(|input| (layer, *input, *state_out)),
            _ => None,
        })
        .collect()
}

/// At most three key planes and one value plane. Keep the layer and
/// field indices even when another layer has no KV inputs.
fn kv_bindings<'a>(
    names: &'a [LayerCacheNames],
    roots: &'a [LayerCacheRoots],
) -> impl Iterator<Item = (usize, usize, &'a [u8], NodeId)> {
    const MAX_PLANES: usize = 4;
    names.iter().zip(roots).enumerate().flat_map(|(layer, pair)| {
        let mut planes = arrayvec::ArrayVec::<(&[u8], NodeId), MAX_PLANES>::new();
        match pair {
            (
                LayerCacheNames::Attention { k_even, k_odd, v },
                LayerCacheRoots::Attention((even, odd, value)),
            ) => {
                planes.push((k_even.as_bytes(), *even));
                planes.push((k_odd.as_bytes(), *odd));
                planes.push((v.as_bytes(), *value));
            }
            (
                LayerCacheNames::DenseAttention { k_first, k_second, k_pass, v },
                LayerCacheRoots::DenseAttention((first, second, pass, value)),
            ) => {
                planes.push((k_first.as_bytes(), *first));
                planes.push((k_second.as_bytes(), *second));
                planes.push((k_pass.as_bytes(), *pass));
                planes.push((v.as_bytes(), *value));
            }
            _ => {}
        }
        planes.into_iter().enumerate().map(move |(field, (name, output))| {
            (layer, field, name, output)
        })
    })
}

/// Reuse compatible bindings without indexing the whole graph or allocating.
fn kv_bindings_match(
    carried: &[KvCarryLeaf],
    program: &[Op],
    names: &[LayerCacheNames],
    roots: &[LayerCacheRoots],
) -> bool {
    let mut prior = carried.iter();
    kv_bindings(names, roots).all(|(layer, field, name, output)| {
        prior.next().is_some_and(|leaf| {
            (leaf.layer, leaf.field, leaf.output) == (layer, field, output)
                && matches!(program.get(leaf.input.0 as usize),
                    Some(Op::Input { name: Some(input), .. }) if input.as_bytes() == name)
        })
    }) && prior.next().is_none()
}

/// The output set a padding probe binds against: the logits root and every layer's
/// cache roots, which is what an ordinary step requests. A probe that binds a different
/// set than the plan does is caught when the plan answers (`PaddedKvReadUnfused`).
fn kv_padding_probe_roots(logits_root: NodeId, layer_roots: &[LayerCacheRoots]) -> Vec<NodeId> {
    let cache_roots = layer_roots.iter().flat_map(|roots| match roots {
        LayerCacheRoots::Attention((even, odd, value)) => vec![*even, *odd, *value],
        LayerCacheRoots::DenseAttention((first, second, pass, value)) => {
            vec![*first, *second, *pass, *value]
        }
        LayerCacheRoots::ShortConv { state_out } => vec![*state_out],
        LayerCacheRoots::Ssm {
            qkv_mixed,
            state_out,
            stage_conv_input,
            ..
        } => core::iter::once(*qkv_mixed)
            .chain(*stage_conv_input)
            .chain(core::iter::once(*state_out))
            .collect(),
        LayerCacheRoots::SharedFromLayer(_) => Vec::new(),
    });
    core::iter::once(logits_root).chain(cache_roots).collect()
}

fn kv_carry_leaves(
    program: &[Op],
    cache_names: &[LayerCacheNames],
    layer_roots: &[LayerCacheRoots],
) -> Vec<KvCarryLeaf> {
    let inputs = program_input_nodes(program);
    kv_bindings(cache_names, layer_roots)
        .filter_map(|(layer, field, name, output)| {
            inputs.get(name).map(|&input| KvCarryLeaf { input, output, layer, field })
        })
        .collect()
}

#[test]
fn kv_transition_distinguishes_reuse_rebind_and_drain() -> Result<(), &'static str> {
    let dtype = NumericFormat::host_element().to_dtype().ok_or("missing host dtype")?;
    let names = [LayerCacheNames::DenseAttention {
        k_first: "a".into(), k_second: "b".into(), k_pass: "c".into(), v: "v".into(),
    }];
    let roots = |v| [LayerCacheRoots::DenseAttention((NodeId(4), NodeId(5), NodeId(6), NodeId(v)))];
    let mut program = ["a", "b", "c", "v"].map(|name| Op::Input {
        dtype,
        shape: Default::default(),
        name: Some(name.into()),
    });
    let prior = kv_carry_leaves(&program, &names, &roots(7));
    assert_eq!(prior.len(), 4);
    assert!(kv_bindings_match(&prior, &program, &names, &roots(7)));
    assert!(!kv_bindings_match(&prior, &program, &names, &roots(8)));
    assert!(kv_leaves_share_inputs(&prior, &kv_carry_leaves(&program, &names, &roots(8))));
    assert!(!kv_bindings_match(&prior, &program[..3], &names, &roots(7)));
    assert!(!kv_bindings_match(&prior, &program, &names, &[]));
    program.swap(2, 3);
    assert!(!kv_bindings_match(&prior, &program, &names, &roots(7)));
    assert!(!kv_leaves_share_inputs(&prior, &kv_carry_leaves(&program, &names, &roots(7))));
    Ok(())
}

fn kv_leaves_share_inputs(carried: &[KvCarryLeaf], next: &[KvCarryLeaf]) -> bool {
    carried.len() == next.len()
        && carried.iter().zip(next).all(|(left, right)| {
            (left.input, left.layer, left.field) == (right.input, right.layer, right.field)
        })
}

fn kv_field_format(state: &LayerCacheState, field: usize) -> Option<NumericFormat> {
    let plane = match (state, field) {
        (LayerCacheState::Attention(cache), 0) => &cache.k_even,
        (LayerCacheState::Attention(cache), 1) => &cache.k_odd,
        (LayerCacheState::Attention(cache), 2) => &cache.v,
        (LayerCacheState::DenseAttention(cache), 0) => &cache.k_first,
        (LayerCacheState::DenseAttention(cache), 1) => &cache.k_second,
        (LayerCacheState::DenseAttention(cache), 2) => &cache.k_pass,
        (LayerCacheState::DenseAttention(cache), 3) => &cache.v,
        _ => return None,
    };
    Some(*plane.format())
}

fn write_kv_field(
    state: &mut LayerCacheState,
    field: usize,
    values: &[f32],
) -> Result<(), InteropError> {
    let plane = match (state, field) {
        (LayerCacheState::Attention(cache), 0) => &mut cache.k_even,
        (LayerCacheState::Attention(cache), 1) => &mut cache.k_odd,
        (LayerCacheState::Attention(cache), 2) => &mut cache.v,
        (LayerCacheState::DenseAttention(cache), 0) => &mut cache.k_first,
        (LayerCacheState::DenseAttention(cache), 1) => &mut cache.k_second,
        (LayerCacheState::DenseAttention(cache), 2) => &mut cache.k_pass,
        (LayerCacheState::DenseAttention(cache), 3) => &mut cache.v,
        _ => return Ok(()),
    };
    *plane = PackedRows::from_values(plane.format(), values)?;
    Ok(())
}

fn flush_carried_kv(
    runtime: &mut BackendRuntime,
    layer_caches: &mut [LayerCacheState],
    carried: &[KvCarryLeaf],
) -> Result<bool, InteropError> {
    let drained = runtime.drain_kv_carry()?;
    let any_drained = !drained.is_empty();
    for (input, values) in drained {
        let leaf = carried
            .iter()
            .find(|leaf| leaf.input == input)
            .ok_or(InteropError::MissingEvaluatedNode { node: input })?;
        write_kv_field(&mut layer_caches[leaf.layer], leaf.field, &values)?;
    }
    runtime.set_kv_carry(Vec::new(), 0);
    Ok(any_drained)
}

fn flush_carried_state(
    runtime: &mut BackendRuntime,
    layer_caches: &mut [LayerCacheState],
    carried_layers: &[(usize, NodeId)],
) -> Result<(), InteropError> {
    for (output, values) in runtime.drain_state_carry()? {
        let (layer, _) = carried_layers
            .iter()
            .find(|(_, node)| *node == output)
            .ok_or(InteropError::MissingEvaluatedNode { node: output })?;
        if let LayerCacheState::Ssm(cache) = &mut layer_caches[*layer] {
            cache.state = values;
        }
    }
    runtime.set_state_carry(Vec::new());
    Ok(())
}

#[cfg(test)]
mod step_leaf_tests {
    use super::is_delta_input;

    #[test]
    fn delta_residual_requires_a_complete_layer_index() {
        assert!(is_delta_input(b"gdn_prefill.0.delta_out"));
        assert!(is_delta_input(b"gdn_prefill.107.delta_out"));
        assert!(!is_delta_input(b"gdn_prefill..delta_out"));
        assert!(!is_delta_input(b"gdn_prefill.1x.delta_out"));
        assert!(!is_delta_input(b"gdn_prefill.1.delta_out.weight"));
        assert!(!is_delta_input(b"block.gdn_prefill.1.delta_out"));
    }
}

#[test]
#[allow(clippy::expect_used)]
fn validated_model_reuses_layer_layout_across_requests() {
    let bytes = super::recurrent_checkpoint_fixture::recurrent_checkpoint(true);
    let header = proxima_gguf::pipe::parse_complete(&bytes).expect("valid checkpoint");
    let model = LoadedModel::load(&header, &bytes).expect("load recurrent model");
    let (names, widths) = model.layer_cache_layout();
    assert!(!names.is_empty());
    assert_eq!(names.len(), model.layer_roots.len());
    assert_eq!(widths.len(), names.len());
    let (next_names, next_widths) = model.layer_cache_layout();
    assert!(core::ptr::eq(names, next_names));
    assert!(core::ptr::eq(widths, next_widths));
}

#[test]
#[allow(clippy::expect_used)]
fn layer_stream_uses_active_graph_and_preserves_requested_order() {
    let bytes = super::recurrent_checkpoint_fixture::recurrent_checkpoint(true);
    let header = proxima_gguf::pipe::parse_complete(&bytes).expect("valid checkpoint");
    let model = LoadedModel::load(&header, &bytes).expect("load recurrent model");
    let layers = [2, 0];
    let mut scratch = [NodeId(0); 2];
    let mut config = ServingConfig {
        gpu_layers: 0,
        speculative: crate::SpeculativeConfig::none(),
        prefill_chunk_positions: 1,
        ..Default::default()
    };
    let prompt = "abcdefg";
    let reference = model.forward_cached_node_values_on_backend(
        prompt, &layers.map(|i| model.moe_layer_diagnostics[i].block_input), &config,
    ).expect("single row reference");
    let mut actual = [Vec::new(), Vec::new()];
    let mut visits = 0;
    config.prefill_one_evaluation = true;
    config.prefill_chunk_positions = 3;
    model.visit_prefill_layers(prompt, &layers, |d| d.block_input, &mut scratch, &config, |layer, values| {
        let slot = visits % layers.len();
        assert_eq!(layer, layers[slot]);
        actual[slot].extend_from_slice(values);
        visits += 1;
        Ok(())
    }).expect("layer stream");
    assert!(visits > layers.len());
    for (slot, rows) in actual.iter().enumerate() {
        let expected: Vec<_> = reference.iter().flat_map(|step| &step[slot]).copied().collect();
        assert!(!expected.is_empty());
        assert_eq!(rows.len(), expected.len());
        assert!(rows.iter().zip(expected).all(|(a, b)| (a - b).abs() < 1e-4));
    }
    assert!(model.visit_prefill_layers(prompt, &[usize::MAX], |d| d.block_input, &mut scratch[..1], &config,
        |_, _| unreachable!()).is_err());
    assert!(model.visit_prefill_layers(prompt, &layers, |d| d.block_input, &mut scratch[..1], &config,
        |_, _| unreachable!()).is_err());
}
