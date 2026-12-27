//! A checkpoint lowered from config: the family profile a checkpoint's own
//! `general.architecture` string keys ([`crate::profiles::family_profile`])
//! names the header reader that fills its [`ModelDescriptor`]
//! ([`proxima_tensor::spec::ScheduleSource`]), [`build_forward`] lowers that
//! descriptor, and [`crate::bind_leaves::bind_program_leaves`] binds the
//! weights its `Input` leaves name. There is no per-family type and no
//! registry: adding a family whose header reads as one of the existing
//! layouts is a profile file, and a different layout is a new reader behind
//! one more enum arm.
//!
//! Composes [`crate::bind`]'s public bind toolkit (`BoundWeights`,
//! `find_tensor`, `metadata_*`) and `proxima_tensor::spec`'s `build_forward`.
//! Teaching pointer: [`bind_checkpoint`] is the whole load-time pipeline in
//! one call; [`BoundProgram::lowered_from`] is the same pipeline starting from
//! an edited config.

use alloc::vec;
use alloc::vec::Vec;

use proxima_gguf::pipe::ParsedGguf;
use proxima_tensor::cpu::QuantizedBlock;
use proxima_tensor::op::{NodeId, Op};
use proxima_tensor::spec::{
    CacheStrategy, ForwardProgram, LayerCacheRoots, LayerKind, LoopCdConfig, ModelDescriptor, RecurrenceConfig,
    RecurrentReadoutRoots, ScheduleSource,
};

use crate::weight_store::graph::{build_forward, build_forward_with_row_cut};
use crate::bind::{BoundWeights, ModelHparams, bind_native_f32, metadata_str};
use crate::bind_leaves::{bind_census, bind_missing_leaves, bind_program_leaves};
use crate::error::InteropError;
use crate::hf_bind::{HfShard, shards::bind_configured_shards};
use crate::inferred_profile::resolved_profile;
use crate::key_inference::with_inferred_keys;
use crate::profiles::{BindingProfile, binding_profile};
use crate::recurrent_config::RecurrentConfig;
use crate::recurrent_routed_interval::MoeLayerDiagnostics;

/// Names for every `Extent::Symbolic` slot the decode loop itself binds
/// before it evaluates a step -- `crate::generate::LoadedModel`'s own
/// `symbols = [new_count as u64, kv_bound_extent as u64]` array, positions
/// fixed by convention. A [`StepInput`] whose leaf has a symbolic extent claims
/// a slot starting at [`symbols::FIRST_FREE`]; naming
/// [`symbols::NEW_COUNT`]/[`symbols::KV_BOUND`] as reserved is what lets
/// [`bind_symbols`] reject a slot that collides with one of these instead of
/// silently overwriting it.
pub mod symbols {
    /// `next_ids.len()` this step -- the whole prompt on the prefill step,
    /// one token every step after.
    pub const NEW_COUNT: u16 = 0;
    /// `kv_extent`'s bucketed cache capacity for this step
    /// (`crate::generate`'s own `kv_bound_extent`) -- NOT the rows a
    /// per-step leaf carries.
    pub const KV_BOUND: u16 = 1;
    /// The rows a sliding-window layer's ring cache hands the program this
    /// step ([`super::KvLayout::SlidingRing`]): at most the window, and never
    /// more than [`KV_BOUND`]. Bound by the decode loop itself, so it is
    /// reserved from a [`super::StepInput`] slot too.
    pub const SLIDING_KV_BOUND: u16 = proxima_tensor::spec::SLIDING_KV_SYMBOL;
    /// The first slot number free for a [`super::StepInput`] to claim.
    pub const FIRST_FREE: u16 = 3;

    /// Reserved extents for a step with no additional symbolic inputs.
    /// The sliding window is empty until the caller binds a ring.
    pub(crate) const fn reserved(new_count: usize, kv_bound: usize) -> [u64; FIRST_FREE as usize] {
        let mut slots = [0; FIRST_FREE as usize];
        slots[NEW_COUNT as usize] = new_count as u64;
        slots[KV_BOUND as usize] = kv_bound as u64;
        slots
    }
}

/// A step normally binds just the compiler-reserved slots. Only a leaf
/// with an extra symbolic extent needs a dynamically sized binding.
#[cfg(feature = "std")]
pub(crate) enum StepSymbols {
    Reserved([u64; symbols::FIRST_FREE as usize]),
    Extended(Vec<u64>),
}

#[cfg(feature = "std")]
impl core::ops::Deref for StepSymbols {
    type Target = [u64];

    fn deref(&self) -> &Self::Target {
        match self {
            Self::Reserved(slots) => slots,
            Self::Extended(slots) => slots,
        }
    }
}

#[cfg(feature = "std")]
impl core::ops::DerefMut for StepSymbols {
    fn deref_mut(&mut self) -> &mut Self::Target {
        match self {
            Self::Reserved(slots) => slots,
            Self::Extended(slots) => slots,
        }
    }
}

/// Assembles the `symbols` slice [`proxima_tensor::infer`] and every
/// evaluator resolve a `proxima_tensor::op::Extent::Symbolic` extent
/// against, binding the decode loop's own [`symbols::NEW_COUNT`]/
/// [`symbols::KV_BOUND`] slots plus whatever slot each `step_inputs` entry
/// names via [`StepInput::symbol`]. Composes no pipe: this is plain
/// data assembly ahead of a pipe stage (`BackendRuntime::evaluate`), not a
/// step in the pipe itself.
///
/// # Errors
///
/// [`InteropError::ReservedSymbolSlot`] when a `step_input` names
/// [`symbols::NEW_COUNT`] or [`symbols::KV_BOUND`]; [`InteropError::MultiPositionStepUnsupported`]
/// when `single_position_step` is set and `new_count != 1` -- see
/// [`BoundProgram::single_position_step`]'s own doc for which architectures
/// set it and why.
pub fn bind_symbols(
    new_count: usize,
    kv_bound_extent: usize,
    step_inputs: &[StepInput],
    single_position_step: bool,
) -> Result<Vec<u64>, InteropError> {
    if single_position_step && new_count != 1 {
        return Err(InteropError::MultiPositionStepUnsupported { new_count });
    }
    let mut highest = symbols::FIRST_FREE.saturating_sub(1) as usize;
    for step_input in step_inputs {
        if let Some((slot, _)) = step_input.symbol {
            if slot == symbols::NEW_COUNT
                || slot == symbols::KV_BOUND
                || slot == symbols::SLIDING_KV_BOUND
            {
                return Err(InteropError::ReservedSymbolSlot { slot });
            }
            highest = highest.max(slot as usize);
        }
    }
    let mut bound = vec![0u64; highest + 1];
    bound[..symbols::FIRST_FREE as usize]
        .copy_from_slice(&symbols::reserved(new_count, kv_bound_extent));
    for step_input in step_inputs {
        if let Some((slot, extent)) = step_input.symbol {
            bound[slot as usize] = extent as u64;
        }
    }
    Ok(bound)
}

/// Every weight tensor bound plus the compiled forward program, in the one
/// shape [`bind_checkpoint`] assembles for every family: `logits_root` is the
/// single terminal node every decode step reads
/// ([`crate::generate::LoadedModel`]'s own `logits_root` field), and
/// `layer_roots` is one entry per forward-program layer in layer order --
/// [`LayerCacheRoots::Attention`] for an attention layer and
/// [`LayerCacheRoots::Ssm`] for a recurrent one, exactly as `layer_roots`'s
/// own field doc in `generate.rs` describes. Every root is the one
/// [`proxima_tensor::spec::ForwardProgram`] names; a root the lowering engine
/// does not produce is the empty value of its type.
pub struct BoundProgram<'file> {
    pub weights: BoundWeights<'file>,
    pub architecture: ModelHparams,
    pub program: Vec<Op>,
    /// Evaluates to exactly ONE row of `vocab` logits -- `[1, vocab]` or a bare
    /// `[vocab]` -- the last new position, never the full `[new_count, vocab]`
    /// buffer: the program gathers on its own `lm_head_row` leaf (see
    /// `generate.rs`'s decode loop, which feeds that leaf `new_count - 1` every
    /// step). A program whose root leaves the ungathered `[new_count, vocab]`
    /// shape is rejected -- at decode time with
    /// [`crate::error::InteropError::LogitsShapeMismatch`], and at load time
    /// wherever the program's own output shape for this node is statically
    /// known -- rather than silently sampled at row 0 (position 0's logits)
    /// instead of the last token.
    pub logits_root: NodeId,
    /// [`proxima_tensor::spec::ForwardProgram::hidden`]: the last-norm
    /// activation `logits_root` projects from, which a pooled embedding reads.
    /// `None` for an engine that exposes no hidden node. See
    /// [`crate::generate::LoadedModel::hidden_root`].
    pub hidden_root: Option<NodeId>,
    /// One post-layer residual root per layer, when the lowering engine
    /// exposes them. This is a correctness seam for comparing CPU/CUDA/wgpu
    /// at the first divergent layer without guessing NodeId arithmetic.
    pub residual_roots: Vec<NodeId>,
    pub layer_roots: Vec<LayerCacheRoots>,
    /// One graph-level diagnostic boundary per routed recurrent layer, in layer
    /// order. Empty for every other lowering.
    pub moe_layer_diagnostics: Vec<MoeLayerDiagnostics>,
    /// Per-layer router-logit roots for a program that can expose a router
    /// prepass. Empty means the program has no routed layers or has not
    /// implemented the pre-gather execution contract.
    pub router_roots: Vec<NodeId>,
    /// One [`proxima_tensor::spec::MoeSite`] per MoE layer the lowering
    /// produced -- empty on a dense checkpoint. `crate::generate`'s decode loop
    /// reads this to know which extra nodes to request as step outputs when a
    /// routing observer (`proxima_tensor::instrument::ExpertObserver`,
    /// `instrument`-gated, hence not a doc link here -- it does not exist under
    /// a non-`instrument` build this crate still documents) is registered; see
    /// that module's own doc for why the loop, not this kernel-building step,
    /// decides whether to evaluate them.
    pub moe_sites: proxima_tensor::spec::MoeSites,
    /// `PROXIMA_HEAD_REPEATS`'s own scratch output
    /// ([`proxima_tensor::spec::ForwardProgram::duplicate_head_roots`]) -- the
    /// extra head-chain roots the lowering appends under
    /// `PROXIMA_HEAD_REPEATS=2|3` (`instrument`-gated, empty otherwise).
    /// Threaded through so the decode loop can request/verify these nodes by
    /// their real [`NodeId`]s instead of reconstructing them from
    /// `program.len()`.
    pub duplicate_head_roots: Vec<NodeId>,
    /// `true` when the forward program is only correct one position per
    /// evaluation: a layer is [`LayerKind::Gdn`], whose gated-DeltaNet mixer
    /// (`proxima_tensor::spec::append_delta_net_mixer`) `s`-axis reduce sums
    /// across positions rather than stepping through them (see
    /// `proxima_tensor::error::TensorError::SingleTokenStepOnly`'s own doc for
    /// the mechanism, and [`bind_symbols`] for where this flag is enforced).
    /// `false` for a schedule of attention layers, which batches an arbitrary
    /// `new_count` of positions into one evaluation. A chunked causal scan
    /// would let a `true` program batch its own prefill too; until one exists,
    /// `bind_symbols` refuses `new_count > 1` here rather than silently
    /// returning a wrong forward pass.
    pub single_position_step: bool,
    /// [`proxima_tensor::spec::ForwardProgram::readouts`]: the completed-pass
    /// roots of a recurrent program, `None` for every program without
    /// [`ModelDescriptor::recurrence`]. Ordinary serving never reads them; a
    /// caller that contrasts or inspects completed passes asks for them as
    /// extra outputs.
    pub readouts: Option<RecurrentReadoutRoots>,
    /// The recurrence and LoopCD policy this program was lowered under,
    /// resolved: iterations are `Some` exactly when the descriptor recurs.
    /// Neutral for an ordinary program. A serving call is admitted against it.
    pub recurrent: RecurrentConfig,
}

/// [`crate::recurrent_interval::SsmShape`]'s own fixed sizes -- see that type's
/// doc for what each field measures. Lives here (not `generate.rs`) because
/// [`step_state`] is the seam that hands it out; `generate.rs` re-exports it
/// under its old name for the decode loop's own `SsmLayerCache::new` caller,
/// unchanged.
pub use crate::recurrent_interval::SsmShape;

/// Per-decode-step scratch shape only a schedule with recurrent layers needs
/// to size ahead of the first decode step --
/// [`crate::generate::LoadedModel`]'s own `recurrent_interval_ssm_shape`/
/// `gated_attention_head_dim`/`ssm_state_bytes` fields. [`step_state`] returns
/// `None` for a schedule of attention layers, so "not applicable" is stated
/// once, there, and `load_inner` does not special-case it.
#[derive(Debug, Clone, Copy)]
pub struct StepState {
    pub ssm_shape: SsmShape,
    pub attn_head_dim: u32,
    /// `crate::recurrent_interval::recurrent_interval_ssm_state_bytes`'s own resident-bytes
    /// total across every layer -- computed once, from the same header read
    /// that derived `ssm_shape`.
    pub ssm_state_bytes: u64,
}

pub use proxima_tensor::spec::KvCacheShape;

/// How a bound program lays out the KV cache of its sliding-window layers.
/// [`Self::Full`] stores every position and lets the window mask hide the
/// evicted ones, the layout [`bind_checkpoint`] binds;
/// [`Self::SlidingRing`] stores only the most recent `window` rows per
/// sliding layer ([`proxima_tensor::spec::SLIDING_KV_SYMBOL`]). The two are
/// numerically identical, because the mask already hides every row the ring
/// drops; the ring only changes how many rows are held.
///
/// [`crate::generate::LoadedModel::load`] asks for [`Self::SlidingRing`].
/// A schedule with no sliding layers ignores the choice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KvLayout {
    Full,
    #[default]
    SlidingRing,
}

/// One named leaf [`sliding_rope_inputs`] hands the decode loop for this step --
/// the value representation matches the decode loop's own builtin blocks
/// exactly ([`QuantizedBlock::Float32`], the same shape `ids`/`eps`/
/// `rope_cos`/`rope_sin` already bind as), so `run_decode_loop_observed_seeded`
/// pushes this straight into its `named_blocks` with no conversion.
/// `values` is owned (not borrowed) since it is derived fresh from token
/// ids each step, not read out of a resident buffer the way a weight
/// tensor is.
pub struct StepInput {
    pub name: &'static str,
    pub values: Vec<f32>,
    /// This leaf's own `Extent::Symbolic` slot and the extent to bind it
    /// to, when the forward program declares [`Self::name`] with a
    /// symbolic (not `Static`) shape -- `(slot, values.len())` for a
    /// leaf shaped `[Extent::Symbolic(slot)]`. `None` for a leaf whose
    /// shape is entirely `Static` (nothing to bind). Read by
    /// [`bind_symbols`], never by the runtime directly. Slot MUST be
    /// `>= symbols::FIRST_FREE`; [`bind_symbols`] returns
    /// [`InteropError::ReservedSymbolSlot`] otherwise.
    pub symbol: Option<(u16, usize)>,
}

impl StepInput {
    /// Borrows [`Self::values`] as the [`QuantizedBlock::Float32`] shape a
    /// `named_blocks` entry needs -- the one call site
    /// `crate::generate::LoadedModel`'s own decode loop makes per returned
    /// [`StepInput`], pulled out so that call site reads as "push this
    /// leaf" rather than reaching into the enum itself.
    #[must_use]
    pub fn as_named_block(&self) -> (&str, QuantizedBlock<'_>) {
        (self.name, QuantizedBlock::Float32(self.values.as_slice()))
    }
}

/// One header reader's output: the descriptor [`build_forward`] lowers and the
/// hyperparameters the decode loop sizes its caches and tables from.
type Header = (ModelDescriptor, ModelHparams);

/// `general.architecture`, the key every family profile is looked up by.
fn family(parsed: &ParsedGguf) -> Result<&str, InteropError> {
    metadata_str(parsed, "general.architecture")
}

/// The schedule source the resolved profile names, for the callers that route before a header reader runs.
fn schedule_source(parsed: &ParsedGguf) -> Result<ScheduleSource, InteropError> {
    let family = family(parsed)?;
    let profile = with_inferred_keys(resolved_profile(parsed, family)?, parsed, family)?;
    Ok(profile.schedule_source)
}

/// The header reader the key shape selects, run over `parsed`. The family profile is
/// resolved once here ([`resolved_profile`]) and handed to the reader, so a family with
/// no facts and no row is refused by name before any reader touches the header.
fn header(parsed: &ParsedGguf, layout: KvLayout) -> Result<Header, InteropError> {
    let family = family(parsed)?;
    let profile = resolved_profile(parsed, family)?;
    match with_inferred_keys(profile, parsed, family)?.schedule_source {
        ScheduleSource::Uniform => crate::dense::header(parsed, &profile),
        ScheduleSource::SlidingPattern => crate::sliding_pattern::header(parsed, layout, &profile),
        ScheduleSource::RecurrentInterval => crate::recurrent_interval::header(parsed, &profile),
        ScheduleSource::RecurrentRoutedInterval => {
            crate::recurrent_routed_interval::header(parsed, &profile)
        }
    }
}

/// The checkpoint's own descriptor: what the family profile's header reader
/// derives from `parsed`, before any config layer edits it. Serialize it, edit
/// it, and hand it to `LoadedModel::load_with_descriptor`.
///
/// # Errors
///
/// The family has no profile, or its header reader refuses the header.
pub fn header_descriptor(
    parsed: &ParsedGguf,
    layout: KvLayout,
) -> Result<ModelDescriptor, InteropError> {
    header(parsed, layout).map(|(descriptor, _)| descriptor)
}

/// [`header_descriptor`] with its recurrence and LoopCD edited to `config`,
/// resolved against the checkpoint's own pass count: the descriptor a model is
/// loaded with when the caller wants a different depth or guidance than the
/// header's. A family with no recurrence accepts only the neutral policy.
///
/// # Errors
///
/// The header reader refuses the header; [`InteropError::InvalidRecurrentConfig`]
/// when `config` is unusable against the checkpoint's depth;
/// [`InteropError::UnsupportedRecurrentConfig`] when the family does not recur
/// and `config` asks for something.
pub fn recurrent_descriptor(
    parsed: &ParsedGguf,
    layout: KvLayout,
    config: RecurrentConfig,
) -> Result<ModelDescriptor, InteropError> {
    let (descriptor, architecture) = header(parsed, layout)?;
    let Some(recurrence) = descriptor.recurrence else {
        return if config.is_neutral() {
            Ok(descriptor)
        } else {
            Err(InteropError::UnsupportedRecurrentConfig {
                family: architecture.family,
            })
        };
    };
    let resolved = config.resolve(recurrence.iterations)?;
    Ok(ModelDescriptor {
        recurrence: Some(RecurrenceConfig {
            iterations: resolved.iterations.unwrap_or(recurrence.iterations),
            ..recurrence
        }),
        loopcd: LoopCdConfig {
            mode: resolved.mode,
            strength: resolved.strength,
            reference_iteration: resolved.reference_iteration,
        },
        ..descriptor
    })
}

/// Binds every weight tensor and lowers the forward program in one pass,
/// borrowing from `file_bytes` -- the checkpoint's own mmap, never copied.
/// [`bind_checkpoint_with_kv_layout`] with the full-cache layout, which every
/// caller that drives its own `kv_cache.*` leaves expects.
///
/// # Errors
///
/// Whatever the family's header reader, the lowering or the weight bind can
/// fail with.
pub fn bind_checkpoint<'file>(
    parsed: &ParsedGguf,
    file_bytes: &'file [u8],
) -> Result<BoundProgram<'file>, InteropError> {
    bind_checkpoint_with_kv_layout(parsed, file_bytes, KvLayout::Full)
}

/// [`bind_checkpoint`] with an explicit sliding-layer KV layout
/// ([`KvLayout`]); [`crate::generate::LoadedModel::load`] binds
/// [`KvLayout::SlidingRing`]. A family with no sliding layers ignores it.
///
/// # Errors
///
/// Whatever the family's header reader, the lowering or the weight bind can
/// fail with.
pub fn bind_checkpoint_with_kv_layout<'file>(
    parsed: &ParsedGguf,
    file_bytes: &'file [u8],
    layout: KvLayout,
) -> Result<BoundProgram<'file>, InteropError> {
    bind_checkpoint_with_kv_layout_and_precision(parsed, file_bytes, layout, &[])
}

/// [`bind_checkpoint_with_kv_layout`] with the configured per-tensor recode
/// rules ([`crate::serving::ServingConfig::weight_precision`]) reaching the
/// bind: a matched tensor binds at the rule's target under
/// `<name>@<codec>` and the lowered program's `Op::Input` leaf is retargeted
/// to that name, so the forward pass reads the recoded bytes.
///
/// # Errors
///
/// Whatever [`bind_checkpoint_with_kv_layout`] can fail with, plus
/// [`InteropError::UnsupportedWeightPrecisionTarget`] when a rule's target
/// has no encoder.
pub fn bind_checkpoint_with_kv_layout_and_precision<'file>(
    parsed: &ParsedGguf,
    file_bytes: &'file [u8],
    layout: KvLayout,
    weight_precision: &[crate::serving::WeightPrecisionRule<'_>],
) -> Result<BoundProgram<'file>, InteropError> {
    let (descriptor, architecture) = header(parsed, layout)?;
    bind_descriptor(
        parsed,
        file_bytes,
        architecture,
        &descriptor,
        false,
        weight_precision,
    )
}

/// Lowers `descriptor` and binds the weights its `Input` leaves name: the one
/// pipeline every family takes after its header reader has run, and the one a
/// verify program takes after [`ModelDescriptor::verify`] has edited the decode
/// descriptor. `row_cut` lowers the prefill form that computes one row after
/// the last cache-writing layer ([`build_forward_with_row_cut`]).
fn bind_descriptor<'file>(
    parsed: &ParsedGguf,
    file_bytes: &'file [u8],
    architecture: ModelHparams,
    descriptor: &ModelDescriptor,
    row_cut: bool,
    weight_precision: &[crate::serving::WeightPrecisionRule<'_>],
) -> Result<BoundProgram<'file>, InteropError> {
    let mut forward = build_forward_with_row_cut(descriptor, row_cut)?;
    let binding = binding_profile(&architecture.family)?;
    let graph_end = forward.program.len();
    if descriptor.selection_bound.is_some() {
        crate::recurrent_routed_interval::from_metadata(parsed)?
            .append_index_weights(&mut forward.program, |name| {
                parsed.tensors.iter().any(|tensor| tensor.name == name)
            })?;
    }
    let weights = bind_program_leaves(
        parsed,
        file_bytes,
        &forward.program,
        &binding,
        weight_precision,
    )?;
    refuse_incomplete_bind(parsed, &forward.program, &binding, descriptor)?;
    forward.program.truncate(graph_end);
    crate::bind::retarget_recoded_leaves(&mut forward.program, &weights);
    Ok(bound_program(weights, architecture, forward, descriptor))
}

/// Refuses a program whose weight leaves and whose checkpoint directory do not
/// name the same set. Both entry points that lower a program call this -- the
/// header's own descriptor ([`bind_descriptor`]) and a caller's edited one
/// ([`BoundProgram::lowered_from`]) -- because the config seam is exactly where
/// a leaf gets *added*, and `bind_missing_leaves` binds nothing for a leaf the
/// directory does not name.
fn refuse_incomplete_bind(
    parsed: &ParsedGguf,
    program: &[Op],
    binding: &BindingProfile,
    descriptor: &ModelDescriptor,
) -> Result<(), InteropError> {
    let census = bind_census(
        parsed,
        program,
        binding,
        &step_input_names(descriptor, program),
        descriptor.block_count,
        descriptor.selection_bound,
    );
    match census.first_problem() {
        Some(problem) => Err(problem),
        None => Ok(()),
    }
}

/// Every program leaf the decode step feeds rather than the checkpoint
/// storing: the step's own builtin blocks (`ids`, `eps`, the RoPE tables, the
/// row selectors), each layer's cache rows, and the routed prefill scratch.
///
/// [`bind_census`] needs this set to tell a runtime leaf from a weight the
/// directory dropped, which is why it is derived from the descriptor's own
/// layer data (the RoPE table names, the cache rows) rather than a literal
/// list: a family whose `RopeTableSel` names its tables differently is still
/// classified correctly.
pub(crate) fn step_input_names(descriptor: &ModelDescriptor, program: &[Op]) -> Vec<String> {
    program
        .iter()
        .filter_map(|op| match op {
            Op::Input {
                name: Some(name), ..
            } => Some(name),
            _ => None,
        })
        .filter(|name| {
            matches!(
                name.as_str(),
                "ids"
                    | "eps"
                    | "cached_len"
                    | "lm_head_row"
                    | "ple_rows"
                    | proxima_tensor::op::SLIDING_CACHED_LEN_INPUT
            ) || name.starts_with("kv_cache.")
                || name.as_bytes().starts_with(b"attention_index.")
                || name.starts_with("ssm_cache.")
                || name.starts_with("shortconv_cache.")
                || name.starts_with("ple_cache.")
                || name.starts_with("gdn_prefill.")
                || descriptor.layers.iter().any(|layer| {
                    layer.attention.rope_table.cos_name == **name
                        || layer.attention.rope_table.sin_name == **name
                })
        })
        .cloned()
        .collect()
}

/// The policy `descriptor` lowers under, in the shape serving admission
/// compares: neutral when the descriptor does not recur.
pub(crate) fn resolved_recurrence(descriptor: &ModelDescriptor) -> RecurrentConfig {
    RecurrentConfig {
        iterations: descriptor
            .recurrence
            .map(|recurrence| recurrence.iterations),
        mode: descriptor.loopcd.mode,
        strength: descriptor.loopcd.strength,
        reference_iteration: descriptor.loopcd.reference_iteration,
    }
}

fn bound_program<'file>(
    weights: BoundWeights<'file>,
    architecture: ModelHparams,
    forward: ForwardProgram,
    descriptor: &ModelDescriptor,
) -> BoundProgram<'file> {
    BoundProgram {
        weights,
        architecture: architecture.logical(descriptor.recurrence),
        program: forward.program,
        logits_root: forward.logits,
        hidden_root: forward.hidden,
        residual_roots: forward.layer_residuals,
        layer_roots: forward.layer_roots,
        router_roots: forward
            .layer_diagnostics
            .iter()
            .map(|diagnostic| diagnostic.router_logits)
            .collect(),
        moe_layer_diagnostics: forward.layer_diagnostics,
        moe_sites: forward.moe_sites,
        duplicate_head_roots: forward.duplicate_head_roots,
        single_position_step: descriptor.layers.iter().any(|layer| match layer.kind {
            LayerKind::Gdn => true,
            // the cached short-conv builder is a one-token step whose `s`-axis
            // reduce sums positions; only the cacheless builder batches a prompt
            LayerKind::ShortConv => descriptor.cache_strategy == CacheStrategy::Cached,
            LayerKind::Attention => false,
        }),
        readouts: forward.readouts,
        recurrent: resolved_recurrence(descriptor),
    }
}

/// [`bind_checkpoint_with_kv_layout`] for a Hugging Face directory: the
/// descriptor and hyperparameters come from `header_source`'s metadata (the
/// family profile's header reader), the program is lowered from them, and the
/// weights its `Input` leaves name are bound out of `shards`
/// ([`crate::bind_safetensors_shards`]) under the family's binding profile.
///
/// Teaching pointer: the GGUF `header_source` stands in for the header that a
/// `config.json` alone does not yet carry for every family
/// ([`crate::architecture_from_hf_config`] reads the uniform dense shape
/// only); the tensors are the directory's, not the GGUF's, except the
/// binding profile's `extra` tables (`rope_freqs.weight`), which a Hugging Face
/// directory does not hold and which bind from `header_bytes`.
///
/// # Errors
///
/// Whatever the family's header reader, the lowering or the shard bind can
/// fail with.
pub fn bind_hf_checkpoint<'file>(
    header_source: &ParsedGguf,
    header_bytes: &'file [u8],
    layout: KvLayout,
    shards: &[HfShard<'file>],
) -> Result<BoundProgram<'file>, InteropError> {
    bind_hf_configured(header_source, header_bytes, layout, shards, None, &[], (None, None, &[]))
}

pub(crate) fn bind_hf_configured<'file>(
    header_source: &ParsedGguf,
    header_bytes: &'file [u8],
    layout: KvLayout,
    shards: &[HfShard<'file>],
    config: Option<&ModelDescriptor>,
    precision: &[crate::serving::WeightPrecisionRule<'_>],
    (profile, table, mappings): (
        Option<&crate::profiles::BindingProfile>,
        Option<&(&str, crate::AffineRows<'file>)>,
        &[crate::CheckpointMapping],
    ),
) -> Result<BoundProgram<'file>, InteropError> {
    let (default, architecture) = header(header_source, layout)?;
    let descriptor = config.unwrap_or(&default);
    let mut forward = build_forward(descriptor)?;
    let default_binding;
    let binding = match profile {
        Some(binding) => binding,
        None => {
            default_binding = binding_profile(&architecture.family)?;
            &default_binding
        }
    };
    #[cfg(all(feature = "metal", target_os = "macos"))]
    let advise = crate::mapping_residency::advise_will_need;
    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    let advise = |_: &[u8]| {};
    // A deferred gather is a runtime input during binding. Keep its original
    // name and node ID for the shared partition pass on every verifier width.
    let deferred = if let Some((leaf, rows)) = table {
        let invalid = || InteropError::SafetensorsBindingUnsupported {
            leaf: (*leaf).into(), feature: "expected one matching affine row gather".into(),
        };
        let mut found = proxima_tensor::partition::row_gathers(&forward.program).into_iter()
            .filter(|g| forward.program[g.table.0 as usize].name() == Some(*leaf));
        let index = found.next().ok_or_else(invalid)?.table.0 as usize;
        if found.next().is_some()
            || shards.iter().any(|s| crate::hf_bind::shards::stores(&s.0, binding, leaf))
        {
            return Err(invalid());
        }
        let Op::Input { name, shape, .. } = &mut forward.program[index] else { return Err(invalid()) };
        if !matches!(shape.as_slice(), [proxima_tensor::Extent::Static(h), proxima_tensor::Extent::Static(w)]
            if (*h as usize, *w as usize) == rows.dimensions()) {
            return Err(invalid());
        }
        Some((index, name.take()))
    } else {
        None
    };
    let graph_end = forward.program.len();
    if descriptor.selection_bound.is_some() {
        crate::recurrent_routed_interval::from_metadata(header_source)?
            .append_index_weights(&mut forward.program, |name| {
                shards.iter().any(|shard| crate::hf_bind::shards::stores(&shard.0, binding, name))
            })?;
    }
    let mut weights = bind_configured_shards(
        shards, &forward.program, binding, precision, None, mappings, advise,
    )?;
    forward.program.truncate(graph_end);
    if let Some((leaf, _)) = table
        && weights.precision.iter().any(|rule| rule.matches(leaf))
    {
        return Err(InteropError::SafetensorsBindingUnsupported {
            leaf: (*leaf).into(), feature: "explicit recode of deferred affine rows".into(),
        });
    }
    if let Some((index, saved)) = deferred
        && let Op::Input { name, .. } = &mut forward.program[index]
    {
        *name = saved;
    }
    crate::retarget_recoded_leaves(&mut forward.program, &weights);
    let carried_optional = binding.optional.iter().filter(|name| {
        header_source
            .tensors
            .iter()
            .any(|tensor| &tensor.name == *name)
    });
    for name in binding.extra.iter().chain(carried_optional) {
        if weights.owned().iter().all(|(bound, _)| bound != name) {
            bind_native_f32(
                header_source,
                header_bytes,
                name,
                name.clone(),
                &mut weights,
            )?;
        }
    }
    Ok(bound_program(weights, architecture, forward, descriptor))
}

/// The all-positions counterpart of [`bind_checkpoint_with_kv_layout`] for
/// speculative decode's verify step, lowered from the same descriptor with
/// every new position's logits row kept ([`ModelDescriptor::verify`]): its
/// `logits_root` gathers one row per drafted token. `config` is the descriptor
/// in force, or the header's own when `None`. `None` out when the descriptor
/// does not arm verify (`speculative_verify` is off, or a layer cannot rewind),
/// so the verify step stays off without a name comparison at the load site.
///
/// # Errors
///
/// The header reader refuses the header, or the verify descriptor does not
/// lower or bind.
pub fn bind_speculative_verify<'file>(
    parsed: &ParsedGguf,
    file_bytes: &'file [u8],
    layout: KvLayout,
    config: Option<&ModelDescriptor>,
) -> Result<Option<BoundProgram<'file>>, InteropError> {
    bind_speculative_verify_with_precision(parsed, file_bytes, layout, config, &[])
}

/// [`bind_speculative_verify`] with the configured recode rules reaching the
/// verify program's own bind, so both programs read the same recoded bytes.
///
/// # Errors
///
/// Same as [`bind_speculative_verify`].
pub fn bind_speculative_verify_with_precision<'file>(
    parsed: &ParsedGguf,
    file_bytes: &'file [u8],
    layout: KvLayout,
    config: Option<&ModelDescriptor>,
    weight_precision: &[crate::serving::WeightPrecisionRule<'_>],
) -> Result<Option<BoundProgram<'file>>, InteropError> {
    let (header_descriptor, architecture) = header(parsed, layout)?;
    config
        .unwrap_or(&header_descriptor)
        .verify()
        .map(|verify| {
            bind_descriptor(
                parsed,
                file_bytes,
                architecture,
                &verify,
                false,
                weight_precision,
            )
        })
        .transpose()
}

/// The prefill counterpart of [`bind_checkpoint_with_kv_layout`]: the decode
/// descriptor in force (`config`, or the header's own when `None`) lowered with
/// the row cut ([`ModelDescriptor::has_prefill_row_cut`]), so a multi-row call
/// computes only the output row after the last layer that writes cache state.
/// `None` when the descriptor has no such tail, so the decode program serves
/// prefill unchanged. Decode itself never uses this program: one new row has
/// nothing to cut.
///
/// # Errors
///
/// The header reader refuses the header, or the prefill descriptor does not
/// lower or bind.
pub fn bind_prefill_row_cut<'file>(
    parsed: &ParsedGguf,
    file_bytes: &'file [u8],
    layout: KvLayout,
    config: Option<&ModelDescriptor>,
) -> Result<Option<BoundProgram<'file>>, InteropError> {
    bind_prefill_row_cut_with_precision(parsed, file_bytes, layout, config, &[])
}

/// [`bind_prefill_row_cut`] with the configured recode rules reaching the
/// prefill program's own bind, so both programs read the same recoded bytes.
///
/// # Errors
///
/// Same as [`bind_prefill_row_cut`].
pub fn bind_prefill_row_cut_with_precision<'file>(
    parsed: &ParsedGguf,
    file_bytes: &'file [u8],
    layout: KvLayout,
    config: Option<&ModelDescriptor>,
    weight_precision: &[crate::serving::WeightPrecisionRule<'_>],
) -> Result<Option<BoundProgram<'file>>, InteropError> {
    let (header_descriptor, architecture) = header(parsed, layout)?;
    let descriptor = config.unwrap_or(&header_descriptor);
    descriptor
        .has_prefill_row_cut()
        .then(|| {
            bind_descriptor(
                parsed,
                file_bytes,
                architecture,
                descriptor,
                true,
                weight_precision,
            )
        })
        .transpose()
}

/// The recurrent counterpart of [`bind_speculative_verify`]: the decode
/// descriptor in force (`config`, or the header's own when `None`) when it
/// holds a recurrent layer and arms verify ([`ModelDescriptor::verify_at_width`]).
/// A recurrent layer's verify program is lowered per drafted width, so what the
/// load site keeps is the descriptor itself and the decode loop lowers
/// `verify_at_width(draft + 1)` once per width it meets; the weights are the
/// decode program's own, since only the position extents differ. `None` for an
/// all-attention descriptor, whose single program [`bind_speculative_verify`]
/// binds.
///
/// # Errors
///
/// The header reader refuses the header.
pub fn recurrent_speculative_verify(
    parsed: &ParsedGguf,
    layout: KvLayout,
    config: Option<&ModelDescriptor>,
) -> Result<Option<ModelDescriptor>, InteropError> {
    let header_descriptor;
    let decode = match config {
        Some(config) => config,
        None => {
            header_descriptor = self::header_descriptor(parsed, layout)?;
            &header_descriptor
        }
    };
    let recurrent = decode
        .layers
        .iter()
        .any(|layer| layer.kind == LayerKind::Gdn);
    Ok((recurrent && decode.can_verify()).then(|| decode.clone()))
}

/// The per-decode-step scratch shape a recurrent layer needs sized ahead of
/// the first step, re-derived off `parsed`'s own header (the same source the
/// header reader reads) rather than threaded through [`BoundProgram`]. `None`
/// for a family whose layers are all attention: nothing to size.
///
/// # Errors
///
/// Whatever the family's header reader can fail with.
pub fn step_state(parsed: &ParsedGguf) -> Result<Option<StepState>, InteropError> {
    match schedule_source(parsed)? {
        ScheduleSource::RecurrentInterval => {
            crate::recurrent_interval::step_state(parsed).map(Some)
        }
        _ => Ok(None),
    }
}

/// The KV layout `crate::memory_fit::MemoryBudget::derive` prices: one
/// `(kv_heads, head_dim, window)` entry per layer that owns a KV cache,
/// `window` being `Some(rows)` for a sliding-window layer.
///
/// # Errors
///
/// Whatever the family's metadata reads can fail with.
pub fn kv_layers(parsed: &ParsedGguf) -> Result<Vec<(u32, u32, Option<u32>)>, InteropError> {
    match schedule_source(parsed)? {
        ScheduleSource::SlidingPattern => {
            crate::sliding_pattern::hparams::kv_layers_from_metadata(parsed)
        }
        ScheduleSource::RecurrentRoutedInterval => {
            crate::recurrent_routed_interval::hparams::kv_layers_from_metadata(parsed)
        }
        ScheduleSource::Uniform | ScheduleSource::RecurrentInterval => {
            crate::bind::kv_layers_from_metadata(parsed)
        }
    }
}

/// `{general.architecture}.context_length` -- the context the checkpoint was
/// trained at. `None` when the key is absent or is not a `u32`.
#[must_use]
pub fn trained_context_length(parsed: &ParsedGguf) -> Option<u32> {
    let family = family(parsed).ok()?;
    crate::bind::metadata_u32(parsed, &alloc::format!("{family}.context_length")).ok()
}

/// The checkpoint's own per-pair RoPE frequency-scaling factor (GGUF
/// `ROPE_FREQS`, `rope_freqs.weight`) for the builtin `rope_cos`/`rope_sin`
/// table's `head_dim / 2` frequency pairs, when the binder bound one into
/// `weights`: `crate::generate::build_position_inputs` divides each pair's
/// angle by `factors[pair]` before taking `cos`/`sin`. `None` rotates every
/// pair undivided. The tensor's presence in the bound weights is the whole
/// condition: the binding profile names it for the family that carries it
/// (`1e30` on a pair collapses its angle to `cos=1, sin=0`, HF's `inv_freq=0`
/// convention for a partial-rotary model, with no separate identity path).
#[must_use]
pub fn rope_freq_factors<'weights>(weights: &'weights BoundWeights<'_>) -> Option<&'weights [f32]> {
    weights
        .owned
        .iter()
        .find(|(name, _)| name == "rope_freqs.weight")
        .map(|(_, values)| values.as_slice())
}

/// Feeds the sliding-window RoPE table the `rope_cos_swa`/`rope_sin_swa`
/// leaves declare (`LayerAttentionConfig::rope_table`): the decode loop's
/// builtin `rope_cos`/`rope_sin` blocks carry the full-layer table, so a model
/// whose [`ModelHparams::sliding_rope`] is set needs these two extra
/// leaves, one row per position `new_start..new_start + new_count`. Pushes
/// nothing when the header carries no sliding table.
pub fn sliding_rope_inputs(
    architecture: &ModelHparams,
    new_start: usize,
    new_count: usize,
    out: &mut Vec<StepInput>,
) {
    let Some(rope) = architecture.sliding_rope else {
        return;
    };
    let (cos, sin) = crate::sliding_pattern::program::sliding_rope_rows(
        new_start..new_start + new_count,
        rope.freq_base,
        rope.dimension_count,
    );
    out.push(StepInput {
        name: "rope_cos_swa",
        values: cos,
        symbol: None,
    });
    out.push(StepInput {
        name: "rope_sin_swa",
        values: sin,
        symbol: None,
    });
}

impl<'file> BoundProgram<'file> {
    /// This bound program with its forward program lowered from `descriptor`
    /// instead of the descriptor the binder derived: the op graph and every
    /// root into it come from [`proxima_tensor::spec::build_forward`] over the
    /// config, and the weights gain whatever leaves that program names which the
    /// binder's own program did not (`crate::bind_leaves::bind_missing_leaves`). A root the
    /// binder chose not to expose (`hidden_root`, `residual_roots`) stays
    /// unexposed, so a decode loop reads the same outputs it always did.
    ///
    /// Teaching pointer: this is the config seam. Serialize a descriptor,
    /// edit it, and hand it back here (or through
    /// `LoadedModel::load_with_descriptor`) and the lowering follows the
    /// config with no per-family Rust.
    ///
    /// # Errors
    ///
    /// [`proxima_tensor::spec::build_forward`] refuses the config, or the
    /// engine returns a cache-root count that disagrees with the schedule.
    pub fn lowered_from(
        mut self,
        descriptor: &ModelDescriptor,
        parsed: &ParsedGguf,
        file_bytes: &'file [u8],
    ) -> Result<Self, InteropError> {
        let ForwardProgram {
            mut program,
            logits,
            layer_roots,
            moe_sites,
            layer_residuals,
            hidden,
            duplicate_head_roots,
            layer_diagnostics,
            readouts,
        } = build_forward(descriptor)?;
        let binding = binding_profile(&self.architecture.family)?;
        bind_missing_leaves(parsed, file_bytes, &program, &binding, &mut self.weights)?;
        refuse_incomplete_bind(parsed, &program, &binding, descriptor)?;
        crate::bind::retarget_recoded_leaves(&mut program, &self.weights);
        Ok(Self {
            architecture: self
                .architecture
                .reshaped_by(descriptor)
                .logical(descriptor.recurrence),
            program,
            logits_root: logits,
            hidden_root: self.hidden_root.and(hidden),
            residual_roots: if self.residual_roots.is_empty() {
                Vec::new()
            } else {
                layer_residuals
            },
            layer_roots,
            moe_sites,
            duplicate_head_roots,
            router_roots: if self.router_roots.is_empty() {
                Vec::new()
            } else {
                layer_diagnostics
                    .iter()
                    .map(|diagnostic| diagnostic.router_logits)
                    .collect()
            },
            moe_layer_diagnostics: layer_diagnostics,
            readouts,
            recurrent: resolved_recurrence(descriptor),
            ..self
        })
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests;
