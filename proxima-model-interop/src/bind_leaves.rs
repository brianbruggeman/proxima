//! Weights bound by walking a lowered program's `Op::Input` leaves against a
//! GGUF tensor directory: lowering is a pure function of the config, binding
//! is a pure function of (program, directory), and no table of tensor names
//! exists anywhere in between.
//!
//! [`bind_program_leaves`] composes the per-tensor binders this crate already
//! ships ([`bind_dense_as`], [`bind_matmul_weight_as`],
//! [`bind_moe_expert_weights`], the paired and triple joins) and chooses among
//! them from the program, never from a name:
//!
//! - a leaf a `Multiply` feeds into an `Add` reduce is a matmul weight when its
//!   contracted axes lead its kept axes (the program declares `[in, out]`, the
//!   file stores `[out, in]`), and binds in file order otherwise;
//! - a leaf a gather indexes with a computed map and that is a rank-3 stack is
//!   an expert stack;
//! - every other leaf binds as stored.
//!
//! A leaf the directory does not name resolves through the family's
//! [`BindingProfile`] (a tied output, a fused tensor the program splits, a
//! tensor stored under another name). A leaf nothing resolves is a runtime
//! input (token ids, RoPE tables, cache rows) and is left for the step to
//! feed; such a leaf that was really a weight surfaces as an unbound input
//! naming it at the first step.
//!
//! Teaching pointer: to run a new model through this, lower its descriptor
//! with [`proxima_tensor::spec::build_forward`] and hand the program here. A
//! family whose files name tensors differently adds a file under
//! `profiles/binding/`, not a branch.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use proxima_gguf::pipe::ParsedGguf;
use proxima_gguf::quant::QuantError;
use proxima_gguf::quant::dispatch;
use proxima_gguf::tensor::TensorInfo;
use proxima_gguf::types::GgmlType;

#[cfg(feature = "std")]
use proxima_telemetry::debug;
use proxima_tensor::IndexPattern;
use proxima_tensor::cpu::QuantizedBlock;
use proxima_tensor::op::{Extent, Op, Reduce, ScalarOp};

use crate::bind::{
    BoundWeights, aligned_host_view, as_block, bind_dense_as, bind_gathered_as,
    bind_matmul_weight_as, bind_matmul_weight_paired, bind_matmul_weight_transposed_f32,
    bind_matmul_weight_triple, bind_moe_expert_weights, bind_moe_stacked_experts, bind_native_f32,
    codec_from_ggml_type, metadata_str, metadata_u32_optional_or, reinterpret_f32,
};

use crate::error::InteropError;
use crate::prism_hadamard::{PrismHadamard, prism_hadamard_from_metadata};
use crate::profiles::{BindingProfile, TensorAlias};
use crate::serving::WeightPrecisionRule;

/// Lower the declared next-token layer and bind its graph to the same
/// checkpoint mapping and precision rules as the trunk. No device selection.
pub struct BindPrediction<'a, 'file> {
    pub header: &'a ParsedGguf,
    pub trunk: &'a proxima_tensor::spec::ModelDescriptor,
    pub precision: &'a [WeightPrecisionRule<'a>],
    pub bytes: &'file [u8],
}

impl<'file> proxima_primitives::pipe::Pipe for BindPrediction<'_, 'file> {
    type In = ();
    type Out = (proxima_tensor::spec::ForwardProgram, BoundWeights<'file>);
    type Err = InteropError;

    async fn call(&self, (): ()) -> Result<Self::Out, Self::Err> {
        let (graph, weights, _) = PredictionRows(self, None, None).call(self.trunk.vocab).await?;
        Ok((graph, weights))
    }
}

pub(crate) struct PredictionRows<'a, 'file>(
    pub(crate) &'a BindPrediction<'a, 'file>,
    pub(crate) Option<(
        &'a [crate::HfShard<'file>],
        Option<&'a crate::profiles::BindingProfile>,
        &'a [crate::CheckpointMapping],
    )>,
    pub(crate) Option<(&'a [Op], &'a BoundWeights<'file>)>,
);

impl<'file> proxima_primitives::pipe::Pipe for PredictionRows<'_, 'file> {
    type In = u32;
    type Out = (proxima_tensor::spec::ForwardProgram, BoundWeights<'file>, Vec<usize>);
    type Err = InteropError;

    async fn call(&self, rows: u32) -> Result<Self::Out, Self::Err> {
        let bind = self.0;
        if !matches!(draft_layer_range(bind.header, bind.trunk.block_count),
            Some((start, end)) if end - start == 1)
        {
            return Err(InteropError::InvalidRecurrentConfig {
                reason: "prediction requires one declared layer after the trunk",
            });
        }
        let mut draft = proxima_tensor::spec::prediction_prefix_forward(bind.trunk, rows)?;
        // Identical inputs from the same directory already have a validated
        // packed allocation. Bind only the remaining leaves, then restore the
        // graph names. A narrowed vocabulary must keep its own view.
        let mut reused = Vec::new();
        if let (Some(_), Some((program, weights))) = (self.1, self.2) {
            for (node, op) in draft.program.iter_mut().enumerate() {
                let Op::Input { name: Some(name), .. } = op else { continue };
                let Some(slot) = weights.packed_owned.iter().position(|(key, _, _)| key == name)
                    else { continue };
                if program.iter().any(|input| input == op)
                    && let Op::Input { name, .. } = op
                {
                    reused.push((node, slot, name.take()));
                }
            }
        }
        let family = metadata_str(bind.header, "general.architecture")?;
        let profile = crate::profiles::binding_profile(family)?;
        let weights = match self.1 {
            Some((shards, directory, mappings)) => crate::hf_bind::shards::bind_configured_shards(
                shards, &draft.program, directory.unwrap_or(&profile), bind.precision,
                self.2.map(|(_, weights)| weights), mappings, |_| {},
            ),
            None => bind_program_leaves(
                bind.header, bind.bytes, &draft.program, &profile, bind.precision,
            ),
        }?;
        let mut slots = Vec::with_capacity(reused.len());
        for (node, slot, original) in reused {
            if let Op::Input { name, .. } = &mut draft.program[node] {
                *name = original;
                slots.push(slot);
            }
        }
        crate::retarget_recoded_leaves(&mut draft.program, &weights);
        Ok((draft, weights, slots))
    }
}

/// How the program reads a leaf, decided from the ops that consume it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Role {
    /// The leaf is a matmul weight contracted over its last axis, in the order
    /// the file stores it.
    Native,
    /// The leaf is read with no contraction: a scale, bias or table.
    Pointwise,
    /// The leaf is a matmul weight the program declares `[in, out]` over a file
    /// that stores `[out, in]`.
    InOut,
    /// The leaf is indexed by a computed map: a stack of per-expert matrices.
    Gathered,
}

/// What satisfies a leaf in the tensor directory.
enum Source<'directory> {
    Direct(&'directory TensorInfo),
    Part {
        tensor: &'directory TensorInfo,
        groups: crate::profiles::RowGroups,
    },
    Join(Vec<String>),
}

/// Binds every weight `program`'s `Op::Input` leaves name, from `parsed`'s
/// tensor directory, and returns them as one [`BoundWeights`].
///
/// `binding` supplies the names the directory uses that the program does not
/// ([`BindingProfile`]); `weight_precision` is
/// [`crate::serving::ServingConfig::weight_precision`]'s recode rule set,
/// consulted by the per-tensor binders exactly as before.
///
/// # Errors
///
/// [`InteropError::LeafShapeMismatch`] when a leaf and its tensor disagree on
/// element count; [`InteropError::LeafAxesInterleaved`] when the program
/// contracts and keeps a leaf's axes interleaved; [`InteropError::TensorPartInvalid`]
/// for a `part` alias that cannot cut its tensor into whole-block row slices;
/// whatever the per-tensor binders can fail with.
pub fn bind_program_leaves<'file>(
    parsed: &ParsedGguf,
    file_bytes: &'file [u8],
    program: &[Op],
    binding: &BindingProfile,
    weight_precision: &[WeightPrecisionRule<'_>],
) -> Result<BoundWeights<'file>, InteropError> {
    let mut state = BoundWeights::new(weight_precision);
    state.resident_bytes = file_bytes.len();
    bind_missing_leaves(parsed, file_bytes, program, binding, &mut state)?;
    Ok(state)
}

/// [`bind_program_leaves`] into weights that already hold some of them: a
/// leaf (or `extra` tensor) `state` already names is left as bound, so
/// re-lowering a checkpoint under a config binds only what the new program
/// adds, and a config that keeps the same leaves binds nothing.
///
/// # Errors
///
/// As [`bind_program_leaves`].
pub(crate) fn bind_missing_leaves<'file>(
    parsed: &ParsedGguf,
    file_bytes: &'file [u8],
    program: &[Op],
    binding: &BindingProfile,
    state: &mut BoundWeights<'file>,
) -> Result<(), InteropError> {
    let directory: BTreeMap<&str, &TensorInfo> = parsed
        .tensors
        .iter()
        .map(|tensor| (tensor.name.as_str(), tensor))
        .collect();
    let consumers = consumers_of(program);
    let prism = prism_hadamard_from_metadata(parsed)?;
    let mut bound: BTreeSet<String> = state
        .owned()
        .iter()
        .map(|(name, _)| name.clone())
        .chain(state.packed().iter().map(|(name, _)| name.clone()))
        .chain(state.packed_owned().iter().map(|(name, _, _)| name.clone()))
        .chain(
            state
                .expert_ranges()
                .iter()
                .map(|(name, _, _)| name.clone()),
        )
        .collect();

    for (index, op) in program.iter().enumerate() {
        let Op::Input {
            shape,
            name: Some(leaf),
            ..
        } = op
        else {
            continue;
        };
        if !bound.insert(leaf.clone()) {
            continue;
        }
        if state.recoded_name_for(leaf).is_some() {
            continue;
        }
        if let Some(data) = prism.as_ref().and_then(|prism| prism.leaf(leaf)) {
            state.resident_bytes += data.len() * core::mem::size_of::<f32>();
            state.owned.push((leaf.clone(), data));
            continue;
        }
        let leaf = Leaf {
            name: leaf,
            shape,
            role: role_of(program, &consumers, index, leaf, shape)?,
            gathered: is_gathered_table(program, &consumers, index),
        };
        match resolve(&directory, binding, leaf.name) {
            Some(source) => bind_leaf(parsed, file_bytes, binding, &leaf, &source, state)?,
            None => bind_per_expert_stack(parsed, file_bytes, &leaf, state)?,
        }
    }

    for name in &binding.extra {
        if bound.insert(name.clone()) {
            bind_native_f32(parsed, file_bytes, name, name.clone(), state)?;
        }
    }
    for name in &binding.optional {
        let carried = directory.contains_key(name.as_str());
        if carried && bound.insert(name.clone()) {
            bind_native_f32(parsed, file_bytes, name, name.clone(), state)?;
        }
    }
    Ok(())
}

/// What a lowered program and a checkpoint's tensor directory disagree
/// about: every list is empty for a directory that stores exactly the weights
/// the program reads, and each entry names the leaf or tensor responsible.
///
/// [`bind_census`] computes this from names alone -- no tensor bytes are read
/// -- so the load path can prove the leaf set against a directory before (or
/// without) mapping the checkpoint, which is what makes the comparison usable
/// as a load-time gate and as a test over a captured directory.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct BindCensus {
    /// Program leaves the directory names neither directly nor through a
    /// [`BindingProfile`] alias, and that no step input feeds: a weight the
    /// lowered program would ask for at the first decode step.
    pub unbound_leaves: Vec<String>,
    /// Directory tensors no program leaf, alias, per-expert stack or
    /// [`BindingProfile::extra`] entry claims: a weight the checkpoint carries
    /// that the lowered program never reads.
    pub unclaimed_tensors: Vec<String>,
    /// `blk.{layer}.*` tensors of the draft blocks a header declares beyond
    /// the trunk (`nextn_predict_layers`), which the trunk program does not
    /// read: claimed from metadata, never dropped. Empty unless the header
    /// states the count and trunk plus it is exactly the header's block count.
    pub draft_layer_tensors: Vec<String>,
    /// `blk.{layer}.indexer.*` tensors of trunk attention layers, claimed as
    /// unread under the descriptor's key-selection bound
    /// ([`proxima_tensor::spec::ModelDescriptor::selection_bound`]): the
    /// pooled indexer is part of the checkpoint's own attention, read only by
    /// a selection stage proxima does not run yet, so it is neither bound nor
    /// dropped. Empty unless the descriptor states a bound.
    pub bounded_selection_tensors: Vec<String>,
}

impl BindCensus {
    /// The first disagreement, as the typed refusal a load path returns.
    #[must_use]
    pub(crate) fn first_problem(&self) -> Option<InteropError> {
        if let Some(leaf) = self.unbound_leaves.first() {
            return Some(InteropError::UnboundWeightLeaf { leaf: leaf.clone() });
        }
        self.unclaimed_tensors
            .first()
            .map(|tensor| InteropError::UnclaimedTensor {
                tensor: tensor.clone(),
            })
    }
}

/// Compares `program`'s weight leaves against `parsed`'s tensor directory.
///
/// `runtime_inputs` names the leaves the decode step feeds instead of the
/// checkpoint storing them (`ids`, `rope_cos`, every `kv_cache.*` row, ...);
/// without it a runtime leaf and a dropped weight are indistinguishable, which
/// is the silent-drop class this census exists to close. [`crate::lowering`]'s
/// own step-input rule is the caller a load path uses.
///
/// A gathered rank-3 leaf the directory does not name whole is claimed by its
/// per-expert rows (`blk.{layer}.{projection}.{expert}.weight`), the same
/// convention [`bind_per_expert_stack`] binds.
///
/// `trunk_layers` is the count of blocks the lowered program actually reads
/// (`ModelDescriptor::block_count`): a header that declares more blocks than
/// that is claiming its remaining ones as draft layers, and their tensors are
/// reported in [`BindCensus::draft_layer_tensors`] instead of as unclaimed.
/// `selection_bound` is the descriptor's own
/// [`ModelDescriptor::selection_bound`]: when it is `Some`, trunk attention
/// layers' `indexer.*` tensors are reported in
/// [`BindCensus::bounded_selection_tensors`] rather than as unclaimed.
#[must_use]
pub(crate) fn bind_census(
    parsed: &ParsedGguf,
    program: &[Op],
    binding: &BindingProfile,
    runtime_inputs: &[String],
    trunk_layers: u32,
    selection_bound: Option<usize>,
) -> BindCensus {
    let directory = tensor_directory(parsed);
    let runtime: BTreeSet<&str> = runtime_inputs.iter().map(String::as_str).collect();
    let prism = prism_hadamard_from_metadata(parsed).ok().flatten();
    let (mut claimed, unbound_leaves) =
        claim_program_leaves(&directory, program, binding, &runtime, prism.as_ref());
    let (draft_layer_tensors, bounded_selection_tensors, unclaimed_tensors) = split_claims(
        parsed,
        &directory,
        binding,
        &mut claimed,
        trunk_layers,
        selection_bound,
    );
    BindCensus {
        unbound_leaves,
        unclaimed_tensors,
        draft_layer_tensors,
        bounded_selection_tensors,
    }
}

/// The tensor directory keyed by name, the form every claim reads.
fn tensor_directory(parsed: &ParsedGguf) -> BTreeMap<&str, &TensorInfo> {
    parsed
        .tensors
        .iter()
        .map(|tensor| (tensor.name.as_str(), tensor))
        .collect()
}

/// The leaf an op declares and no earlier op declared, unless the step feeds
/// it or the checkpoint's metadata supplies it.
fn leaf_to_claim<'op>(
    op: &'op Op,
    runtime: &BTreeSet<&str>,
    declared: &mut BTreeSet<&'op str>,
    prism: Option<&PrismHadamard>,
) -> Option<(&'op String, &'op [Extent])> {
    let Op::Input { shape, name, .. } = op else {
        return None;
    };
    let leaf = name.as_ref()?;
    if !declared.insert(leaf.as_str()) || runtime.contains(leaf.as_str()) {
        return None;
    }
    if prism.is_some_and(|prism| prism.leaf(leaf).is_some()) {
        return None;
    }
    Some((leaf, shape))
}

fn claim_program_leaves<'parsed>(
    directory: &BTreeMap<&'parsed str, &'parsed TensorInfo>,
    program: &[Op],
    binding: &BindingProfile,
    runtime: &BTreeSet<&str>,
    prism: Option<&PrismHadamard>,
) -> (BTreeSet<&'parsed str>, Vec<String>) {
    let mut claimed = BTreeSet::new();
    let mut declared = BTreeSet::new();
    let mut unbound = Vec::new();
    for op in program {
        let Some((leaf, shape)) = leaf_to_claim(op, runtime, &mut declared, prism) else {
            continue;
        };
        if !claim_leaf(directory, binding, &mut claimed, leaf, shape) {
            unbound.push(leaf.clone());
        }
    }
    (claimed, unbound)
}

/// Claims the directory tensors one leaf resolves to; false when nothing does.
fn claim_leaf<'parsed>(
    directory: &BTreeMap<&'parsed str, &'parsed TensorInfo>,
    binding: &BindingProfile,
    claimed: &mut BTreeSet<&'parsed str>,
    leaf: &str,
    shape: &[Extent],
) -> bool {
    match resolve(directory, binding, leaf) {
        Some(Source::Direct(tensor) | Source::Part { tensor, .. }) => {
            claimed.insert(tensor.name.as_str());
            true
        }
        Some(Source::Join(names)) => {
            claim_join(directory, claimed, &names);
            true
        }
        None => claim_expert_stack(directory, claimed, leaf, shape),
    }
}

/// Claims every stored row of a joined leaf.
fn claim_join<'parsed>(
    directory: &BTreeMap<&'parsed str, &'parsed TensorInfo>,
    claimed: &mut BTreeSet<&'parsed str>,
    names: &[String],
) {
    for name in names {
        if let Some((stored, _)) = directory.get_key_value(name.as_str()) {
            claimed.insert(stored);
        }
    }
}

/// Claims a gathered stack's per-expert rows; true when the directory holds
/// exactly the extent the leaf declares.
fn claim_expert_stack<'parsed>(
    directory: &BTreeMap<&'parsed str, &'parsed TensorInfo>,
    claimed: &mut BTreeSet<&'parsed str>,
    leaf: &str,
    shape: &[Extent],
) -> bool {
    let Some((layer, projection)) = expert_stack_parts(leaf) else {
        return false;
    };
    let found = claim_per_expert_rows(directory, claimed, layer, projection);
    expert_extent(shape) == Some(found)
}

/// Claims the tensors the binding profile declares beyond the program.
fn claim_configured_tensors<'parsed>(
    directory: &BTreeMap<&'parsed str, &'parsed TensorInfo>,
    binding: &BindingProfile,
    claimed: &mut BTreeSet<&'parsed str>,
) {
    for name in binding.extra.iter().chain(&binding.optional) {
        if let Some((stored, _)) = directory.get_key_value(name.as_str()) {
            claimed.insert(stored);
        }
    }
}

/// Claims the profile's extra tensors, then splits what nothing claimed into
/// draft-layer, bounded-selection and unclaimed names.
fn split_claims<'parsed>(
    parsed: &ParsedGguf,
    directory: &BTreeMap<&'parsed str, &'parsed TensorInfo>,
    binding: &BindingProfile,
    claimed: &mut BTreeSet<&'parsed str>,
    trunk_layers: u32,
    selection_bound: Option<usize>,
) -> (Vec<String>, Vec<String>, Vec<String>) {
    claim_configured_tensors(directory, binding, claimed);
    let draft = draft_layer_range(parsed, trunk_layers);
    let (draft, unclaimed) = split_draft_tensors(directory, claimed, binding, draft);
    let (bounded, unclaimed) =
        split_bounded_selection(directory, unclaimed, trunk_layers, selection_bound);
    (draft, bounded, unclaimed)
}

/// The half-open block range `[trunk_layers, block_count)` a header declares as
/// draft layers, or `None` when it declares none: `nextn_predict_layers` must be
/// stated positive and trunk plus it must equal the header's own block count.
/// A disagreement is not guessed past -- the tensors stay unclaimed and the load
/// refuses them by name.
fn draft_layer_range(parsed: &ParsedGguf, trunk_layers: u32) -> Option<(u32, u32)> {
    let family = metadata_str(parsed, "general.architecture").ok()?;
    let prefix = |name: &str| format!("{family}.{name}");
    let block_count = metadata_u32_optional_or(parsed, &prefix("block_count"), 0);
    let nextn = metadata_u32_optional_or(parsed, &prefix("nextn_predict_layers"), 0);
    (nextn > 0 && trunk_layers.checked_add(nextn) == Some(block_count))
        .then_some((trunk_layers, block_count))
}

/// The block index `blk.{layer}.{rest}` names.
fn block_layer(name: &str) -> Option<u32> {
    name.strip_prefix("blk.")
        .and_then(|rest| rest.split_once('.'))
        .and_then(|(layer, _)| layer.parse().ok())
}

/// Splits the directory tensors nothing claims into `(draft, unclaimed)`:
/// a `blk.{layer}.*` name inside `draft` is a draft-layer tensor, and every
/// other one stays unclaimed.
fn split_draft_tensors<'parsed>(
    directory: &BTreeMap<&'parsed str, &'parsed TensorInfo>,
    claimed: &BTreeSet<&'parsed str>,
    binding: &BindingProfile,
    draft: Option<(u32, u32)>,
) -> (Vec<String>, Vec<String>) {
    directory
        .keys()
        .filter(|name| !claimed.contains(*name) && !binding.is_unread(name))
        .map(|name| String::from(*name))
        .partition(|name| {
            draft.is_some_and(|(first, last)| {
                block_layer(name).is_some_and(|layer| (first..last).contains(&layer))
            })
        })
}

/// Splits the tensors nothing else claims into `(bounded, unclaimed)`: under a
/// stated key-selection bound, a trunk attention layer's `indexer.*` tensor is
/// claimed as unread, and every other name stays unclaimed. Without a bound
/// the indexer stays unclaimed like any other weight the program does not read.
fn split_bounded_selection<'parsed>(
    directory: &BTreeMap<&'parsed str, &'parsed TensorInfo>,
    unclaimed: Vec<String>,
    trunk_layers: u32,
    selection_bound: Option<usize>,
) -> (Vec<String>, Vec<String>) {
    if selection_bound.is_none() {
        return (Vec::new(), unclaimed);
    }
    unclaimed
        .into_iter()
        .partition(|name| is_trunk_attention_indexer(directory, name, trunk_layers))
}

/// Whether `name` is a trunk attention layer's `blk.{layer}.indexer.*` tensor:
/// below the trunk, and on a layer whose directory entry carries
/// `attn_q.weight` -- the same rule the hparams reader uses to call a layer
/// attention.
fn is_trunk_attention_indexer(
    directory: &BTreeMap<&str, &TensorInfo>,
    name: &str,
    trunk_layers: u32,
) -> bool {
    let Some(layer) = indexer_layer(name) else {
        return false;
    };
    layer < trunk_layers && directory.contains_key(format!("blk.{layer}.attn_q.weight").as_str())
}

/// The block index of a `blk.{layer}.indexer.*` tensor name.
fn indexer_layer(name: &str) -> Option<u32> {
    let (layer, suffix) = name.strip_prefix("blk.")?.split_once('.')?;
    if !suffix.starts_with("indexer.") {
        return None;
    }
    layer.parse().ok()
}

/// The expert count a gathered leaf declares, or `None` when its first extent
/// is symbolic: a stack the program cannot size is not one a directory can be
/// compared against.
fn expert_extent(shape: &[Extent]) -> Option<usize> {
    match shape.first() {
        Some(Extent::Static(experts)) => Some(*experts as usize),
        _ => None,
    }
}

/// Claims every `blk.{layer}.{projection}.{expert}.weight` row a gathered leaf
/// would be restacked from, and reports how many exist.
fn claim_per_expert_rows<'parsed>(
    directory: &BTreeMap<&'parsed str, &'parsed TensorInfo>,
    claimed: &mut BTreeSet<&'parsed str>,
    layer: u32,
    projection: &str,
) -> usize {
    let prefix = format!("blk.{layer}.{projection}.");
    let rows: Vec<&'parsed str> = directory
        .keys()
        .copied()
        .filter(|name| {
            name.strip_prefix(prefix.as_str())
                .and_then(|rest| rest.strip_suffix(".weight"))
                .is_some_and(|expert| expert.parse::<u32>().is_ok())
        })
        .collect();
    let found = rows.len();
    claimed.extend(rows);
    found
}

struct Leaf<'program> {
    name: &'program str,
    shape: &'program [Extent],
    role: Role,
    /// Read one row per token id through a data-dependent map (the embedding).
    gathered: bool,
}

impl Leaf<'_> {
    fn elements(&self) -> Option<u64> {
        self.shape
            .iter()
            .map(|extent| match extent {
                Extent::Static(width) => Some(u64::from(*width)),
                Extent::Symbolic(_) => None,
            })
            .product()
    }
}

fn resolve<'directory>(
    directory: &BTreeMap<&str, &'directory TensorInfo>,
    binding: &BindingProfile,
    leaf: &str,
) -> Option<Source<'directory>> {
    if let Some(tensor) = directory.get(leaf) {
        return Some(Source::Direct(tensor));
    }
    binding
        .aliases_for(leaf)
        .find_map(|(alias, prefix)| match alias {
            TensorAlias::UnitOffset { .. } | TensorAlias::NegativeExp { .. }
            | TensorAlias::Columns { .. } => None,
            TensorAlias::Rename { from, .. } => directory
                .get(format!("{prefix}{from}").as_str())
                .map(|tensor| Source::Direct(tensor)),
            TensorAlias::Part { from, .. } | TensorAlias::Parts { from, .. } => {
                let groups = alias.row_groups()?;
                directory.get(format!("{prefix}{from}").as_str())
                    .map(|tensor| Source::Part { tensor, groups })
            }
            TensorAlias::Join { from, .. } => {
                let names: Vec<String> =
                    from.iter().map(|part| format!("{prefix}{part}")).collect();
                names
                    .iter()
                    .all(|name| directory.contains_key(name.as_str()))
                    .then_some(Source::Join(names))
            }
        })
}

fn bind_leaf<'file>(
    parsed: &ParsedGguf,
    file_bytes: &'file [u8],
    binding: &BindingProfile,
    leaf: &Leaf<'_>,
    source: &Source<'_>,
    state: &mut BoundWeights<'file>,
) -> Result<(), InteropError> {
    match source {
        Source::Direct(tensor) => {
            check_elements(leaf, tensor, tensor.element_count())?;
            bind_direct(parsed, file_bytes, binding, leaf, tensor, state)
        }
        Source::Part { tensor, groups } => {
            bind_part(parsed, file_bytes, leaf, tensor, *groups, state)
        }
        Source::Join(names) => bind_join(parsed, file_bytes, leaf.name, names, state),
    }
}

fn check_elements(leaf: &Leaf<'_>, tensor: &TensorInfo, expected: u64) -> Result<(), InteropError> {
    match leaf.elements() {
        Some(declared) if declared != expected => Err(InteropError::LeafShapeMismatch {
            leaf: leaf.name.into(),
            leaf_elements: declared,
            tensor: tensor.name.clone(),
            tensor_elements: expected,
        }),
        _ => Ok(()),
    }
}

fn bind_direct<'file>(
    parsed: &ParsedGguf,
    file_bytes: &'file [u8],
    binding: &BindingProfile,
    leaf: &Leaf<'_>,
    tensor: &TensorInfo,
    state: &mut BoundWeights<'file>,
) -> Result<(), InteropError> {
    let dims = tensor.dims.as_slice();
    let input_width = dims.first().copied().unwrap_or(1) as usize;
    let output_width = dims.iter().skip(1).product::<u64>() as usize;
    let decode_f32 = binding.decodes_to_f32(leaf.name);

    match (leaf.role, decode_f32) {
        (Role::Gathered, _) if dims.len() >= 3 => bind_moe_stacked_experts(
            parsed,
            file_bytes,
            tensor.name.clone(),
            leaf.name.into(),
            dims[2..].iter().product::<u64>() as usize,
            dims[1] as usize,
            input_width,
            state,
        ),
        (Role::InOut, true) => bind_matmul_weight_transposed_f32(
            parsed,
            file_bytes,
            &tensor.name,
            leaf.name.into(),
            output_width,
            input_width,
            state,
        ),
        (Role::InOut, false) => bind_matmul_weight_as(
            parsed,
            file_bytes,
            &tensor.name,
            leaf.name.into(),
            output_width,
            input_width,
            state,
        ),
        (_, true) => bind_native_f32(parsed, file_bytes, &tensor.name, leaf.name.into(), state),
        (Role::Native | Role::Pointwise, false) if leaf.gathered => {
            bind_gathered_as(parsed, file_bytes, &tensor.name, leaf.name.into(), state)
        }
        (_, false) => bind_dense_as(parsed, file_bytes, &tensor.name, leaf.name.into(), state),
    }
}

fn bind_join<'file>(
    parsed: &ParsedGguf,
    file_bytes: &'file [u8],
    leaf: &str,
    names: &[String],
    state: &mut BoundWeights<'file>,
) -> Result<(), InteropError> {
    match names {
        [first, second] => {
            bind_matmul_weight_paired(parsed, file_bytes, first, second, leaf.into(), state)
        }
        [first, second, third] => {
            bind_matmul_weight_triple(parsed, file_bytes, first, second, third, leaf.into(), state)
        }
        _ => Err(InteropError::UnknownTensor { name: leaf.into() }),
    }
}

/// Bind consecutive groups of rows within every outer
/// index past its row axis. One outer index borrows the slice out of the
/// mapping; several outer indices are not contiguous, so the part
/// binds as a strided view over the mapping (`QuantizedBlock::PackedStrided`),
/// with no copy.
fn bind_part<'file>(
    parsed: &ParsedGguf,
    file_bytes: &'file [u8],
    leaf: &Leaf<'_>,
    tensor: &TensorInfo,
    groups: crate::profiles::RowGroups,
    state: &mut BoundWeights<'file>,
) -> Result<(), InteropError> {
    let crate::profiles::RowGroups { first: part, count, of } = groups;
    let dims = tensor.dims.as_slice();
    let (row_length, rows) = match dims {
        [row_length, rows, ..] => (*row_length, *rows),
        _ => (0, 0),
    };
    let layout = tensor.ggml_type.wire_shape();
    let invalid = || InteropError::TensorPartInvalid {
        tensor: tensor.name.clone(),
        rows,
        of,
    };
    if dims.len() < 2
        || !groups.fits(rows)
        || layout.block_elements == 0
        || !row_length.is_multiple_of(layout.block_elements)
    {
        return Err(invalid());
    }
    check_elements(leaf, tensor, tensor.element_count() / u64::from(of) * u64::from(count))?;
    let row_bytes = row_length / layout.block_elements * layout.block_bytes;
    let group_bytes = rows / u64::from(of) * row_bytes;
    let part_bytes = group_bytes * u64::from(count);
    let outer_bytes = rows * row_bytes;
    let outer: u64 = dims[2..].iter().product();

    let range = parsed.tensor_data_range(tensor, file_bytes.len() as u64)?;
    let source = &file_bytes[range.start as usize..range.end as usize];
    let slice_of = |outer_index: u64| {
        let start = (outer_index * outer_bytes + u64::from(part) * group_bytes) as usize;
        &source[start..start + part_bytes as usize]
    };

    if outer == 1 {
        return push_borrowed_part(leaf.name, tensor, slice_of(0), state);
    }
    let codec = codec_from_ggml_type(tensor.ggml_type).ok_or_else(|| {
        InteropError::UnrepresentableGgmlType {
            tensor: tensor.name.clone(),
            ggml_type: tensor.ggml_type,
        }
    })?;
    let first = (u64::from(part) * group_bytes) as usize;
    let span_bytes = ((outer - 1) * outer_bytes + part_bytes) as usize;
    #[cfg(feature = "std")]
    debug!(
        leaf = %leaf.name,
        tensor = %tensor.name,
        part,
        of,
        experts = outer,
        expert_bytes = part_bytes,
        stride_bytes = outer_bytes,
        span_bytes = span_bytes as u64,
        half_offset = first as u64,
        mapping_offset = (source.as_ptr() as usize - file_bytes.as_ptr() as usize + first) as u64,
        pointer = (source.as_ptr() as usize + first) as u64,
        "strided half bound over the mapping"
    );
    state.packed.push((
        leaf.name.into(),
        QuantizedBlock::PackedStrided {
            codec,
            bytes: &source[first..first + span_bytes],
            expert_bytes: part_bytes as usize,
            stride_bytes: outer_bytes as usize,
        },
    ));
    Ok(())
}

fn push_borrowed_part<'file>(
    leaf: &str,
    tensor: &TensorInfo,
    slice: &'file [u8],
    state: &mut BoundWeights<'file>,
) -> Result<(), InteropError> {
    if tensor.ggml_type == GgmlType::F32 {
        match aligned_host_view(slice) {
            Some(view) => state
                .packed
                .push((leaf.into(), QuantizedBlock::Float32(view))),
            None => {
                let owned = reinterpret_f32(slice);
                state.resident_bytes += owned.len() * core::mem::size_of::<f32>();
                state.owned.push((leaf.into(), owned));
            }
        }
        return Ok(());
    }
    if let Some(block) =
        codec_from_ggml_type(tensor.ggml_type).and_then(|codec| as_block(codec, slice))
    {
        state.packed.push((leaf.into(), block));
        return Ok(());
    }
    // No packed CPU kernel for this format, but the one format-keyed decoder
    // may still know it. Ask the decoder rather than keep a second per-codec
    // list here; a format with no decoder keeps the refusal.
    let layout = tensor.ggml_type.wire_shape();
    if layout.block_bytes == 0 || layout.block_elements == 0 {
        return Err(InteropError::UnrepresentableGgmlType {
            tensor: tensor.name.clone(),
            ggml_type: tensor.ggml_type,
        });
    }
    let elements = slice.len() / layout.block_bytes as usize * layout.block_elements as usize;
    let mut decoded = alloc::vec![0.0f32; elements];
    dispatch::dequantize(tensor.ggml_type, slice, &mut decoded).map_err(|error| match error {
        QuantError::UnsupportedCodec { .. } => InteropError::UnrepresentableGgmlType {
            tensor: tensor.name.clone(),
            ggml_type: tensor.ggml_type,
        },
        other => InteropError::Quant(other),
    })?;
    state.resident_bytes += decoded.len() * core::mem::size_of::<f32>();
    state.owned.push((leaf.into(), decoded));
    Ok(())
}

/// A gathered rank-3 leaf the directory does not name whole: the per-expert
/// tensors (`blk.{layer}.{projection}.{expert}.weight`) restacked into one.
/// Any other unresolved leaf is a runtime input and binds nothing.
fn bind_per_expert_stack<'file>(
    parsed: &ParsedGguf,
    file_bytes: &'file [u8],
    leaf: &Leaf<'_>,
    state: &mut BoundWeights<'file>,
) -> Result<(), InteropError> {
    let (
        Role::Gathered,
        [
            Extent::Static(experts),
            Extent::Static(input),
            Extent::Static(output),
        ],
    ) = (leaf.role, leaf.shape)
    else {
        return Ok(());
    };
    let Some((layer, projection)) = expert_stack_parts(leaf.name) else {
        return Ok(());
    };
    bind_moe_expert_weights(
        parsed,
        file_bytes,
        layer,
        projection,
        *experts,
        *output as usize,
        *input as usize,
        state,
    )
}

fn expert_stack_parts(leaf: &str) -> Option<(u32, &str)> {
    let (layer, tail) = leaf.strip_prefix("blk.")?.split_once('.')?;
    Some((layer.parse().ok()?, tail.strip_suffix("_exps.weight")?))
}

/// One adjacency table per program. Reserve an upper bound from operand
/// counts, then record each consumer once, even for nonadjacent repeats.
pub(crate) struct Consumers<'a> {
    pub(crate) program: &'a [Op],
    spans: Vec<core::ops::Range<usize>>,
    readers: Vec<usize>,
}

impl core::ops::Index<usize> for Consumers<'_> {
    type Output = [usize];

    fn index(&self, node: usize) -> &Self::Output {
        let span = &self.spans[node];
        &self.readers[span.start..span.end]
    }
}

pub(crate) fn consumers_of(program: &[Op]) -> Consumers<'_> {
    let mut spans = alloc::vec![0..0usize; program.len()];
    for dependency in program.iter().flat_map(Op::iter_dependencies) {
        spans[dependency.0 as usize].end += 1;
    }
    let mut total = 0;
    for span in &mut spans {
        let count = span.end;
        *span = total..total;
        total += count;
    }
    let mut readers = alloc::vec![0; total];
    for (index, op) in program.iter().enumerate() {
        for dependency in op.iter_dependencies() {
            let span = &mut spans[dependency.0 as usize];
            if span.start == span.end || readers[span.end - 1] != index {
                readers[span.end] = index;
                span.end += 1;
            }
        }
    }
    Consumers { program, spans, readers }
}

/// Whether any op reads `leaf_index` through a data-dependent map under a
/// non-`Multiply` body, e.g. the `embedding_lookup` `Identity` gather. `role_of`
/// reads only `Multiply` consumers, so it reports those leaves as `Pointwise`.
pub(crate) fn is_gathered_table(
    program: &[Op],
    consumers: &Consumers<'_>,
    leaf_index: usize,
) -> bool {
    consumers[leaf_index]
        .iter()
        .any(|&consumer| match &program[consumer] {
            Op::Elementwise { operands, .. } => operands
                .iter()
                .any(|(node, map)| node.0 as usize == leaf_index && map.is_data_dependent()),
            _ => false,
        })
}

pub(crate) fn role_of(
    program: &[Op],
    consumers: &Consumers<'_>,
    leaf_index: usize,
    leaf: &str,
    shape: &[Extent],
) -> Result<Role, InteropError> {
    let mut order_seen = None;
    let mut conflicting = false;
    for &consumer in &consumers[leaf_index] {
        let Op::Elementwise {
            body: ScalarOp::Multiply,
            operands,
            ..
        } = &program[consumer]
        else {
            continue;
        };
        let Some((_, map)) = operands
            .iter()
            .find(|(node, _)| node.0 as usize == leaf_index)
        else {
            continue;
        };
        if map.is_data_dependent() {
            return Ok(Role::Gathered);
        }
        for &reducer in &consumers[consumer] {
            if let Op::Reduce(reduce) = &program[reducer]
                && reduce.body == ScalarOp::Add
                && reduce.operand.0 as usize == consumer
                && let Some(order) = contraction_order(leaf, map.affine(), None, reduce, shape)?
            {
                // Keep looking: a later gathered consumer takes precedence.
                conflicting |= order_seen.is_some_and(|prior| prior != order);
                order_seen = Some(order);
            }
            // A broadcast of one can supply extents for a flattened axis.
            // Follow that identity view to the contraction without expanding
            // its weight or composing a second owned index pattern.
            if let Op::Elementwise { body: ScalarOp::Multiply, operands: product, .. } = &program[reducer]
                && operands.len() == 2
                && operands.iter().any(|(node, _)| matches!(program[node.0 as usize],
                    Op::Constant { value: 1.0, .. }))
                && let Some((_, via)) = product.iter().find(|(id, _)| id.0 as usize == consumer)
                && !via.is_data_dependent()
            {
                for &sum in &consumers[reducer] {
                    if let Op::Reduce(reduce) = &program[sum]
                        && reduce.body == ScalarOp::Add
                        && reduce.operand.0 as usize == reducer
                        && let Some(order) = contraction_order(
                            leaf, map.affine(), Some(via.affine()), reduce, shape,
                        )?
                    {
                        conflicting |= order_seen.is_some_and(|prior| prior != order);
                        order_seen = Some(order);
                    }
                }
            }
        }
    }
    if conflicting {
        Err(InteropError::LeafAxesInterleaved { leaf: leaf.into() })
    } else {
        Ok(order_seen.unwrap_or(Role::Pointwise))
    }
}

/// How the reduce orders the leaf's contracted axes against its kept ones, or
/// `None` when the reduce contracts none of them.
fn contraction_order(
    leaf: &str,
    pattern: &IndexPattern,
    via: Option<&IndexPattern>,
    reduce: &Reduce,
    shape: &[Extent],
) -> Result<Option<Role>, InteropError> {
    let kept_iteration_axes: BTreeSet<u16> = reduce
        .out_map
        .affine()
        .axes
        .iter()
        .flat_map(|axis| axis.terms.iter().map(|term| term.axis))
        .collect();
    let contracted_operand_axes: BTreeSet<u16> = reduce
        .in_map
        .affine()
        .axes
        .iter()
        .enumerate()
        .filter(|(_, axis)| {
            !axis.terms.is_empty()
                && axis
                    .terms
                    .iter()
                    .all(|term| !kept_iteration_axes.contains(&term.axis))
        })
        .map(|(position, _)| position as u16)
        .collect();

    let mut contracted = Vec::new();
    let mut kept = Vec::new();
    for (position, axis) in pattern.axes.iter().enumerate() {
        let unit = matches!(shape.get(position), Some(Extent::Static(1)));
        if axis.terms.is_empty() || unit {
            continue;
        }
        if axis
            .terms
            .iter()
            .all(|term| match via {
                None => contracted_operand_axes.contains(&term.axis),
                Some(view) => view.axes.get(term.axis as usize).is_some_and(|axis| {
                    !axis.terms.is_empty() && axis.terms.iter()
                        .all(|mapped| contracted_operand_axes.contains(&mapped.axis))
                }),
            })
        {
            contracted.push(position);
        } else {
            kept.push(position);
        }
    }

    let (Some(&first_contracted), Some(&last_contracted)) = (contracted.first(), contracted.last())
    else {
        return Ok(None);
    };
    let (Some(&first_kept), Some(&last_kept)) = (kept.first(), kept.last()) else {
        return Ok(Some(Role::Native));
    };
    if last_contracted < first_kept {
        Ok(Some(Role::InOut))
    } else if last_kept < first_contracted {
        Ok(Some(Role::Native))
    } else {
        Err(InteropError::LeafAxesInterleaved { leaf: leaf.into() })
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use arrayvec::ArrayVec;
    use proxima_gguf::quant::q4_k;
    use proxima_gguf::value::{MetadataArray, MetadataValue};
    use proxima_gguf::{GgufModel, TensorPayload, parse_complete, write_complete};
    use proxima_numeric::{DType, NumericFormat, decode_blocks, encode_blocks};
    use proxima_tensor::{IndexMap, Keep, NodeId, ReduceInit, append, map};

    use super::*;
    use crate::Codec;
    use crate::profiles::binding_profile;
    use crate::test_support::parsed_header_with_extra_tensors;

    #[test]
    #[ignore = "requires PROXIMA_SERVING_MODEL_PATH with a declared prediction layer"]
    fn prediction_binds_the_mapped_checkpoint() {
        use proxima_primitives::pipe::Pipe;
        let (source, header) = crate::test_support::prediction_checkpoint();
        let bytes = &source[..];
        let trunk = crate::header_descriptor(&header, crate::KvLayout::Full).expect("trunk");
        let stage = BindPrediction {
            header: &header,
            trunk: &trunk,
            precision: &[],
            bytes,
        };
        let (draft, weights) =
            proxima_primitives::driver::block_on(stage.call(())).expect("bind draft");
        let bound = weights.names();
        for op in &draft.program {
            if let Op::Input {
                name: Some(name), ..
            } = op
                && name.as_bytes().ends_with(b".weight")
            {
                assert!(bound.contains(name.as_str()), "missing {name}");
            }
        }
        assert_eq!(draft.layer_roots.len(), 1);
        assert!(bound.contains("output.weight"));
        assert!(bound.contains("token_embd.weight"));
        eprintln!(
            "prediction weights={} nodes={}",
            bound.len(),
            draft.program.len()
        );
        #[cfg(all(feature = "metal", target_os = "macos"))]
        {
            let symbols = crate::lowering::symbols::reserved(1, 1);
            let config = crate::ServingConfig {
                gpu_layers: crate::GPU_LAYERS_ALL,
                ..Default::default()
            };
            let model = crate::LoadedModel::load_with_serving(&header, bytes, &config)
                .expect("load trunk");
            let residual = model
                .moe_layer_diagnostics()
                .last()
                .expect("trunk layer")
                .stream_residual;
            let steps = model
                .forward_cached_node_values_on_backend(
                    "1",
                    &[model.logits_root(), residual],
                    &config,
                )
                .expect("run trunk");
            let rows = steps.last().expect("trunk step");
            let next = rows[0]
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .expect("sample")
                .0;
            let ids = [i32::try_from(next).expect("token")];
            let family = metadata_str(&header, "general.architecture").expect("family");
            let eps = crate::bind::metadata_host_optional(
                &header,
                &format!("{family}.attention.layer_norm_rms_epsilon"),
                proxima_numeric::decode::HostElement::NAN,
            );
            assert!(eps.is_finite());
            let mut runtime = crate::generate::BackendRuntime::new(&config);
            assert!(runtime.uses_gpu());
            let mut planes = Vec::new();
            for op in &draft.program {
                let Op::Input {
                    name: Some(name),
                    shape,
                    ..
                } = op
                else {
                    continue;
                };
                if bound.contains(name.as_str()) || name.as_bytes() == b"ids" {
                    continue;
                }
                let size = proxima_tensor::shape::resolve_leaf_shape(shape, &symbols)
                    .expect("input shape")
                    .iter()
                    .product::<u64>() as usize;
                let value = match name.as_bytes() {
                    b"prediction_hidden" => {
                        assert_eq!(rows[1].len(), size);
                        continue;
                    }
                    b"rope_cos" => 1.0,
                    b"eps" => eps,
                    b"cached_len" | b"lm_head_row" | b"rope_sin" => 0.0,
                    n if n.starts_with(b"kv_cache.") => 0.0,
                    _ => panic!("unexpected input {name}"),
                };
                planes.push((name.as_str(), alloc::vec![value; size]));
            }
            let mut inputs = weights
                .iter_blocks()
                .collect::<Result<Vec<_>, _>>()
                .expect("weights");
            inputs.push(("ids", QuantizedBlock::Int32(&ids)));
            inputs.push(("prediction_hidden", QuantizedBlock::from(&rows[1][..])));
            inputs.extend(
                planes
                    .iter()
                    .map(|(name, data)| (*name, QuantizedBlock::from(&data[..]))),
            );
            let result = runtime
                .evaluate_segment(
                    &draft.program,
                    &symbols,
                    &inputs,
                    &[draft.logits],
                    &bound,
                    None,
                )
                .expect("prediction graph runs on device");
            let (scores, _) = result.get(draft.logits).expect("logits");
            assert_eq!(scores.len(), trunk.vocab as usize);
            assert!(scores.iter().all(|x| x.is_finite()));
            assert!(scores.windows(2).any(|pair| pair[0] != pair[1]));
            eprintln!(
                "VERIFY-PASS: mapped prediction layer produced {} finite, nonconstant Metal logits",
                scores.len()
            );
        }
    }

    fn dims(values: &[u64]) -> ArrayVec<u64, { proxima_gguf::tensor::MAX_DIMS }> {
        values.iter().copied().collect()
    }

    fn gguf(tensors: &[(&str, &[u64], GgmlType, &[u8])]) -> Vec<u8> {
        gguf_with_metadata(&[], tensors)
    }

    fn gguf_with_metadata(
        metadata: &[(&str, MetadataValue)],
        tensors: &[(&str, &[u64], GgmlType, &[u8])],
    ) -> Vec<u8> {
        let model = GgufModel {
            version: 3,
            metadata: metadata
                .iter()
                .map(|(key, value)| ((*key).to_string(), value.clone()))
                .collect(),
            tensors: tensors
                .iter()
                .map(|(name, extents, ggml_type, data)| TensorPayload {
                    name: (*name).to_string(),
                    dims: dims(extents),
                    ggml_type: *ggml_type,
                    data,
                })
                .collect(),
        };
        write_complete(&model).expect("writes a real gguf file")
    }

    fn f32_bytes(values: &[f32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect()
    }

    fn input(program: &mut Vec<Op>, name: &str, extents: &[u32]) -> NodeId {
        append(
            program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: extents.iter().map(|width| Extent::Static(*width)).collect(),
                name: Some(name.into()),
            },
        )
    }

    /// `activations[i, k] * weight[..] summed over k`, the contraction every
    /// matmul in a lowered program is: the iteration space is `(i, j, k)` and
    /// `weight_axes` says which of those the weight leaf's two axes read.
    fn contraction(weight: &str, weight_shape: &[u32], weight_axes: [u16; 2]) -> Vec<Op> {
        let mut program = Vec::new();
        let activations = input(&mut program, "activations", &[1, 3]);
        let leaf = input(&mut program, weight, weight_shape);
        let product = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Multiply,
                operands: vec![
                    (activations, IndexMap::Affine(map::projection(3, &[0, 2]))),
                    (leaf, IndexMap::Affine(map::projection(3, &weight_axes))),
                ],
                name: None,
            },
        );
        append(
            &mut program,
            Op::Reduce(Reduce {
                dtype: DType::FLOAT32,
                body: ScalarOp::Add,
                init: ReduceInit::Zero,
                operand: product,
                in_map: IndexMap::Affine(map::projection(3, &[0, 1, 2])),
                out_map: IndexMap::Affine(map::projection(3, &[0, 1])),
                keep: Keep::Reduce,
                name: None,
            }),
        );
        program
    }

    fn defaults() -> BindingProfile {
        binding_profile("no-family-file").expect("defaults parse")
    }

    fn fused_thirds() -> BindingProfile {
        let part = |suffix: &str, index: u32| TensorAlias::Part {
            leaf: format!("shortconv.in_proj.weight.{suffix}"),
            from: "shortconv.in_proj.weight".into(),
            part: index,
            of: 3,
        };
        BindingProfile {
            aliases: vec![part("b", 0), part("c", 1), part("x", 2)],
            ..defaults()
        }
    }

    fn bind<'file>(
        bytes: &'file [u8],
        program: &[Op],
        binding: &BindingProfile,
    ) -> Result<BoundWeights<'file>, InteropError> {
        let parsed = parse_complete(bytes).expect("parses the gguf the encoder just wrote");
        bind_program_leaves(&parsed, bytes, program, binding, &[])
    }

    #[test]
    fn a_qk_norm_on_a_later_attention_block_counts_as_the_checkpoint_carrying_one() {
        let norm: Vec<f32> = (0..4).map(|value| value as f32).collect();
        let bytes = gguf(&[
            (
                "blk.0.shortconv.conv.weight",
                &[3, 4],
                GgmlType::F32,
                &f32_bytes(&[0.0; 12]),
            ),
            (
                "blk.2.attn_q_norm.weight",
                &[4],
                GgmlType::F32,
                &f32_bytes(&norm),
            ),
        ]);
        let parsed = parse_complete(&bytes).expect("parses the gguf the encoder just wrote");

        assert!(crate::bind::checkpoint_has_qk_norm(&parsed));
    }

    #[test]
    fn a_checkpoint_without_any_attention_qk_norm_reports_none() {
        let bytes = gguf(&[(
            "blk.0.attn_q.weight",
            &[4, 4],
            GgmlType::F32,
            &f32_bytes(&[0.0; 16]),
        )]);
        let parsed = parse_complete(&bytes).expect("parses the gguf the encoder just wrote");

        assert!(!crate::bind::checkpoint_has_qk_norm(&parsed));
    }

    #[test]
    fn a_matmul_weight_the_program_declares_in_out_binds_transposed_f32() {
        let stored: Vec<f32> = (0..6).map(|value| value as f32).collect();
        let bytes = gguf(&[(
            "blk.0.ffn_down.weight",
            &[3, 2],
            GgmlType::F32,
            &f32_bytes(&stored),
        )]);
        let program = contraction("blk.0.ffn_down.weight", &[3, 2], [2, 1]);

        let weights = bind(&bytes, &program, &defaults()).expect("binds");

        let [(name, bound)] = weights.owned() else {
            panic!("one owned weight, got {:?}", weights.owned().len());
        };
        assert_eq!(name, "blk.0.ffn_down.weight");
        assert_eq!(bound, &[0.0, 3.0, 1.0, 4.0, 2.0, 5.0]);
    }

    #[test]
    fn a_leaf_the_program_declares_out_in_binds_as_stored() {
        let program = contraction("blk.0.ffn_down.weight", &[2, 3], [1, 2]);

        assert_eq!(
            role_of_leaf(&program, "blk.0.ffn_down.weight", &[2, 3]),
            Role::Native
        );
        assert_binds_the_stored_ramp_borrowed(&program);
    }

    #[test]
    fn a_leaf_read_with_no_contraction_is_pointwise_and_binds_the_block_it_did_as_native() {
        let mut program = contraction("blk.0.ffn_down.weight", &[2, 3], [1, 2]);
        program.pop();

        assert_eq!(
            role_of_leaf(&program, "blk.0.ffn_down.weight", &[2, 3]),
            Role::Pointwise
        );
        assert_binds_the_stored_ramp_borrowed(&program);
    }

    #[test]
    fn a_unit_broadcast_preserves_the_following_contraction_order() {
        let mut program = contraction("w", &[3, 2], [2, 1]);
        let sum = program.pop().unwrap();
        let mut product = program.pop().unwrap();
        let ones = append(&mut program, Op::Constant {
            dtype: proxima_numeric::NumericFormat::host_element().to_dtype().unwrap(), shape: vec![Extent::Static(3)], value: 1.0,
        });
        let Op::Elementwise { operands, .. } = &mut product else { panic!() };
        let leaf = operands[1].0;
        operands[1].0 = append(&mut program, Op::Elementwise {
            dtype: proxima_numeric::NumericFormat::host_element().to_dtype().unwrap(), body: ScalarOp::Multiply, name: None,
            operands: vec![
                (leaf, IndexMap::Affine(map::projection(2, &[0, 1]))),
                (ones, IndexMap::Affine(map::projection(2, &[0]))),
            ],
        });
        let id = append(&mut program, product);
        let Op::Reduce(mut reduce) = sum else { panic!() };
        reduce.operand = id;
        program.push(Op::Reduce(reduce));
        assert_eq!(role_of_leaf(&program, "w", &[3, 2]), Role::InOut);
        let Op::Constant { value, .. } = &mut program[ones.0 as usize] else { panic!() };
        *value = 2.0;
        assert_eq!(role_of_leaf(&program, "w", &[3, 2]), Role::Pointwise);
    }

    #[test]
    fn consumer_spans_preserve_order_and_deduplicate_nonadjacent_operands() {
        let mut program = contraction("weight", &[2, 3], [1, 2]);
        let Op::Elementwise { operands, .. } = &mut program[2] else { panic!() };
        operands.push(operands[0].clone());
        program.push(program[2].clone());
        let readers = consumers_of(&program);
        assert_eq!(&readers[0], &[2, 4]);
        assert_eq!(&readers[1], &[2, 4]);
        assert_eq!(&readers[2], &[3]);
        assert!(readers[3].is_empty());
        assert!(readers[4].is_empty());
    }

    fn role_of_leaf(program: &[Op], leaf: &str, shape: &[u32]) -> Role {
        let consumers = consumers_of(program);
        let extents: Vec<Extent> = shape.iter().map(|width| Extent::Static(*width)).collect();
        role_of(program, &consumers, 1, leaf, &extents).expect("the leaf has one role")
    }

    fn assert_binds_the_stored_ramp_borrowed(program: &[Op]) {
        let stored: Vec<f32> = (0..6).map(|value| value as f32).collect();
        let bytes = gguf(&[(
            "blk.0.ffn_down.weight",
            &[3, 2],
            GgmlType::F32,
            &f32_bytes(&stored),
        )]);

        let weights = bind(&bytes, program, &defaults()).expect("binds");

        let [(name, QuantizedBlock::Float32(bound))] = weights.packed() else {
            panic!("one borrowed f32 weight, got {:?}", weights.packed().len());
        };
        assert_eq!(name, "blk.0.ffn_down.weight");
        assert_eq!(*bound, stored.as_slice());
    }

    #[test]
    fn a_leaf_multiplied_with_no_reduce_is_pointwise_and_an_out_in_matrix_is_native() {
        let mut scale = contraction("blk.0.attn_norm.weight", &[1, 3], [0, 2]);
        scale.pop();
        let matmul = contraction("blk.0.ffn_down.weight", &[2, 3], [1, 2]);

        assert_eq!(
            role_of_leaf(&scale, "blk.0.attn_norm.weight", &[1, 3]),
            Role::Pointwise
        );
        assert_eq!(
            role_of_leaf(&matmul, "blk.0.ffn_down.weight", &[2, 3]),
            Role::Native
        );
    }

    #[test]
    fn a_leaf_no_tensor_names_is_a_runtime_input_and_binds_nothing() {
        let bytes = gguf(&[(
            "blk.0.ffn_down.weight",
            &[3, 2],
            GgmlType::F32,
            &f32_bytes(&[0.0; 6]),
        )]);
        let program = contraction("blk.0.ffn_down.weight", &[3, 2], [2, 1]);

        let weights = bind(&bytes, &program, &defaults()).expect("binds");

        let bound: Vec<&str> = weights
            .owned()
            .iter()
            .map(|(name, _)| name.as_str())
            .chain(weights.packed().iter().map(|(name, _)| name.as_str()))
            .collect();
        assert_eq!(
            bound,
            ["blk.0.ffn_down.weight"],
            "`activations` is fed per step, never bound"
        );
    }

    #[test]
    fn a_tied_output_reads_the_embedding_table_through_the_default_alias() {
        let stored: Vec<f32> = (0..6).map(|value| value as f32).collect();
        let bytes = gguf(&[(
            "token_embd.weight",
            &[3, 2],
            GgmlType::F32,
            &f32_bytes(&stored),
        )]);
        let program = contraction("output.weight", &[3, 2], [2, 1]);

        let weights = bind(&bytes, &program, &defaults()).expect("binds");

        let [(name, bound)] = weights.owned() else {
            panic!("one owned weight, got {:?}", weights.owned().len());
        };
        assert_eq!(name, "output.weight");
        assert_eq!(bound, &[0.0, 3.0, 1.0, 4.0, 2.0, 5.0]);
    }

    #[test]
    fn binding_into_existing_weights_adds_only_the_leaves_they_lack() {
        let stored = f32_bytes(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
        let bytes = gguf(&[
            ("blk.0.ffn_down.weight", &[3, 2], GgmlType::F32, &stored),
            ("blk.0.ffn_up.weight", &[3, 2], GgmlType::F32, &stored),
        ]);
        let parsed = parse_complete(&bytes).expect("parses");
        let profile = defaults();
        let down = contraction("blk.0.ffn_down.weight", &[3, 2], [2, 1]);
        let up = contraction("blk.0.ffn_up.weight", &[3, 2], [2, 1]);
        let mut weights =
            bind_program_leaves(&parsed, &bytes, &down, &profile, &[]).expect("binds");

        bind_missing_leaves(&parsed, &bytes, &up, &profile, &mut weights)
            .expect("adds the new leaf");
        bind_missing_leaves(&parsed, &bytes, &down, &profile, &mut weights)
            .expect("leaves the bound one");

        let names: Vec<&str> = weights
            .owned()
            .iter()
            .map(|(name, _)| name.as_str())
            .collect();
        assert_eq!(names, ["blk.0.ffn_down.weight", "blk.0.ffn_up.weight"]);
    }

    #[test]
    fn a_leaf_whose_element_count_disagrees_with_its_tensor_is_refused() {
        let bytes = gguf(&[(
            "blk.0.ffn_down.weight",
            &[3, 2],
            GgmlType::F32,
            &f32_bytes(&[0.0; 6]),
        )]);
        let program = contraction("blk.0.ffn_down.weight", &[3, 3], [2, 1]);

        let refused = bind(&bytes, &program, &defaults());

        assert!(
            matches!(
                refused,
                Err(InteropError::LeafShapeMismatch {
                    leaf_elements: 9,
                    tensor_elements: 6,
                    ..
                })
            ),
            "got {:?}",
            refused.err()
        );
    }

    #[test]
    fn contracted_and_kept_axes_that_interleave_are_refused() {
        let mut program = Vec::new();
        let activations = input(&mut program, "activations", &[1, 3]);
        let leaf = input(&mut program, "blk.0.ffn_down.weight", &[2, 3, 2]);
        let product = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Multiply,
                operands: vec![
                    (activations, IndexMap::Affine(map::projection(4, &[0, 2]))),
                    (leaf, IndexMap::Affine(map::projection(4, &[1, 2, 3]))),
                ],
                name: None,
            },
        );
        append(
            &mut program,
            Op::Reduce(Reduce {
                dtype: DType::FLOAT32,
                body: ScalarOp::Add,
                init: ReduceInit::Zero,
                operand: product,
                in_map: IndexMap::Affine(map::projection(4, &[0, 1, 2, 3])),
                out_map: IndexMap::Affine(map::projection(4, &[0, 1, 3])),
                keep: Keep::Reduce,
                name: None,
            }),
        );
        let bytes = gguf(&[(
            "blk.0.ffn_down.weight",
            &[3, 2, 2],
            GgmlType::F32,
            &f32_bytes(&[0.0; 12]),
        )]);

        let refused = bind(&bytes, &program, &defaults());

        assert!(
            matches!(refused, Err(InteropError::LeafAxesInterleaved { .. })),
            "got {:?}",
            refused.err()
        );
    }

    fn quantized_rows(rows: usize, row_value: impl Fn(usize) -> f32) -> Vec<u8> {
        let mut flat = vec![0.0f32; rows * q4_k::QK_K];
        for row in 0..rows {
            flat[row * q4_k::QK_K..(row + 1) * q4_k::QK_K].fill(row_value(row));
        }
        let mut quantized = vec![0u8; rows * q4_k::BLOCK_BYTES];
        q4_k::quantize(&flat, &mut quantized).expect("quantize a real constant-per-row matrix");
        quantized
    }

    fn dequantized_row_values(bytes: &[u8], rows: usize) -> Vec<f32> {
        let mut output = vec![0.0f32; rows * q4_k::QK_K];
        q4_k::dequantize(bytes, &mut output).expect("dequantize a bound slice");
        output.chunks(q4_k::QK_K).map(|row| row[0]).collect()
    }

    /// A payload of `ggml_type` built by the one proxima-numeric encoder: the
    /// format is the type's own and the values come from the numeric crate,
    /// never a per-codec fixture.
    fn encoded_rows(
        ggml_type: GgmlType,
        rows: usize,
        row_len: usize,
        row_value: impl Fn(usize) -> f32,
    ) -> Vec<u8> {
        let mut flat = vec![0.0f32; rows * row_len];
        for row in 0..rows {
            flat[row * row_len..(row + 1) * row_len].fill(row_value(row));
        }
        let format = ggml_type.numeric_format().expect("a type with a numeric format");
        let mut encoded = vec![0u8; format.packed_len(flat.len()).expect("whole blocks")];
        encode_blocks(&format, &flat, &mut encoded).expect("encodes the format");
        encoded
    }

    #[test]
    fn a_codec_without_a_packed_kernel_binds_through_the_numeric_decoder() {
        let (row_len, rows) = (256_usize, 768_usize);
        let fused = encoded_rows(GgmlType::Q4_1, rows, row_len, |row| (row % 17) as f32 - 8.0);
        let bytes = gguf(&[(
            "blk.0.shortconv.in_proj.weight",
            &[row_len as u64, rows as u64],
            GgmlType::Q4_1,
            &fused,
        )]);
        let mut program = Vec::new();
        for suffix in ["b", "c", "x"] {
            input(
                &mut program,
                &format!("blk.0.shortconv.in_proj.weight.{suffix}"),
                &[256, 256],
            );
        }

        let weights = bind(&bytes, &program, &fused_thirds())
            .expect("a decodable codec without a packed kernel binds");

        assert!(weights.packed().is_empty(), "no packed kernel exists");
        let owned = weights.owned();
        assert_eq!(owned.len(), 3, "one owned buffer per part");
        let row_bytes = row_len / usize::from(NumericFormat::Q4_1.elements_per_block())
            * usize::from(NumericFormat::Q4_1.bytes_per_block());
        let part_bytes = rows / 3 * row_bytes;
        for (index, ((name, decoded), suffix)) in owned.iter().zip(["b", "c", "x"]).enumerate() {
            assert_eq!(name, &format!("blk.0.shortconv.in_proj.weight.{suffix}"));
            let start = index * part_bytes;
            let mut expected = vec![0.0f32; rows / 3 * row_len];
            decode_blocks(
                &NumericFormat::Q4_1,
                &fused[start..start + part_bytes],
                &mut expected,
            )
            .expect("the numeric crate's own walker reads the same bytes");
            assert_eq!(decoded, &expected, "{suffix}");
        }
        assert!(
            weights.resident_bytes() >= 3 * (rows / 3) * row_len * core::mem::size_of::<f32>(),
            "the widened parts are counted resident"
        );
    }

    #[test]
    fn a_format_the_model_admits_binds_through_the_numeric_decoder_whatever_its_block_shape() {
        let payload = encoded_rows(GgmlType::Mxfp4, 3, 32, |row| (row + 1) as _);
        let bytes = gguf(&[(
            "blk.0.shortconv.in_proj.weight",
            &[32, 3],
            GgmlType::Mxfp4,
            &payload,
        )]);
        let mut program = Vec::new();
        input(&mut program, "blk.0.shortconv.in_proj.weight.b", &[32]);
        let profile = BindingProfile {
            aliases: vec![TensorAlias::Part {
                leaf: "shortconv.in_proj.weight.b".into(),
                from: "shortconv.in_proj.weight".into(),
                part: 0,
                of: 3,
            }],
            ..BindingProfile::default()
        };

        let weights = bind(&bytes, &program, &profile).expect("every admitted format decodes");

        let format = GgmlType::Mxfp4.numeric_format().expect("Mxfp4 has a numeric format");
        let (name, decoded) = &weights.owned()[0];
        let mut expected = vec![Default::default(); decoded.len()];
        decode_blocks(&format, &payload[..payload.len() / 3], &mut expected)
            .expect("the numeric crate's own walker reads the same bytes");
        assert_eq!(name, "blk.0.shortconv.in_proj.weight.b");
        assert_eq!(decoded, &expected);
    }

    #[test]
    fn an_integer_index_tensor_has_no_numeric_format_and_is_refused() {
        let payload: Vec<u8> = (0..3i32).flat_map(i32::to_le_bytes).collect();
        let bytes = gguf(&[(
            "blk.0.shortconv.in_proj.weight",
            &[3, 1],
            GgmlType::I32,
            &payload,
        )]);
        let mut program = Vec::new();
        input(&mut program, "blk.0.shortconv.in_proj.weight.b", &[3]);
        let profile = BindingProfile {
            aliases: vec![TensorAlias::Part {
                leaf: "shortconv.in_proj.weight.b".into(),
                from: "shortconv.in_proj.weight".into(),
                part: 0,
                of: 1,
            }],
            ..BindingProfile::default()
        };

        let refused = bind(&bytes, &program, &profile);

        match refused {
            Err(InteropError::UnrepresentableGgmlType { tensor, ggml_type }) => {
                assert_eq!(tensor, "blk.0.shortconv.in_proj.weight");
                assert_eq!(ggml_type, GgmlType::I32);
            }
            other => panic!("expected the refusal to survive, got {:?}", other.err()),
        }
    }

    #[test]
    fn a_part_alias_borrows_each_third_of_a_fused_projection_in_row_order() {
        let fused = quantized_rows(768, |row| row as f32);
        let bytes = gguf(&[(
            "blk.0.shortconv.in_proj.weight",
            &[256, 768],
            GgmlType::Q4_K,
            &fused,
        )]);
        let mut program = Vec::new();
        for suffix in ["b", "c", "x"] {
            input(
                &mut program,
                &format!("blk.0.shortconv.in_proj.weight.{suffix}"),
                &[256, 256],
            );
        }

        let weights = bind(&bytes, &program, &fused_thirds()).expect("binds");

        assert_eq!(
            weights.packed().len(),
            3,
            "each third borrows from the mapping"
        );
        for ((name, block), (suffix, first_row)) in
            weights
                .packed()
                .iter()
                .zip([("b", 0usize), ("c", 256), ("x", 512)])
        {
            assert_eq!(name, &format!("blk.0.shortconv.in_proj.weight.{suffix}"));
            let QuantizedBlock::Packed {
                codec: Codec::Q4K,
                bytes,
            } = block
            else {
                panic!("expected a Q4K slice, got {block:?}");
            };
            let rows = dequantized_row_values(bytes, 256);
            for (offset, value) in rows.iter().enumerate() {
                let expected = (first_row + offset) as f32;
                assert!(
                    (value - expected).abs() < 0.5,
                    "{suffix} row {offset}: {value} vs {expected}"
                );
            }
        }
    }

    #[test]
    fn unequal_groups_borrow_exact_row_ranges_without_repacking() {
        let fused = quantized_rows(10, |row| row as proxima_numeric::decode::HostElement);
        let bytes = gguf(&[("fused.weight", &[256, 10], GgmlType::Q4_K, &fused)]);
        let mut program = Vec::new();
        input(&mut program, "middle.weight", &[256, 6]);
        let profile = |first, count| BindingProfile {
            aliases: vec![TensorAlias::Parts {
                leaf: "middle.weight".into(), from: "fused.weight".into(),
                first, count, of: 5,
            }],
            ..defaults()
        };
        let weights = bind(&bytes, &program, &profile(1, 3)).unwrap();
        let [(_, QuantizedBlock::Packed { bytes: view, .. })] = weights.packed() else {
            panic!("expected one borrowed matrix")
        };
        assert!(bytes.as_ptr_range().contains(&view.as_ptr()));
        let stride = fused.len() / 5;
        assert_eq!(*view, &fused[stride..4 * stride]);
        for (start, count) in [(1, 0), (3, 3), (1, u32::MAX), (0, 2)] {
            assert!(bind(&bytes, &program, &profile(start, count)).is_err());
        }
    }

    #[test]
    fn a_part_alias_over_a_stack_binds_each_experts_half_as_a_strided_view_of_the_mapping() {
        let fused = quantized_rows(8, |row| (row / 4 * 10 + row % 4) as f32);
        let bytes = gguf(&[(
            "blk.0.ffn_gate_up_exps.weight",
            &[256, 4, 2],
            GgmlType::Q4_K,
            &fused,
        )]);
        let mut program = Vec::new();
        input(&mut program, "blk.0.ffn_gate_exps.weight", &[2, 256, 2]);
        input(&mut program, "blk.0.ffn_up_exps.weight", &[2, 256, 2]);

        let weights = bind(&bytes, &program, &defaults()).expect("binds");

        assert!(
            weights.packed_owned().is_empty(),
            "no half is copied into an anonymous buffer"
        );
        let [(gate_name, gate), (up_name, up)] = weights.packed() else {
            panic!("two strided halves, got {}", weights.packed().len());
        };
        assert_eq!(
            (gate_name.as_str(), up_name.as_str()),
            ("blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight")
        );
        let mapping = bytes.as_ptr_range();
        let expert_bytes = fused.len() / 4;
        for (half, block) in [gate, up].into_iter().enumerate() {
            let QuantizedBlock::PackedStrided {
                codec: Codec::Q4K,
                bytes: view,
                expert_bytes: run,
                stride_bytes: stride,
            } = block
            else {
                panic!("expected a strided Q4K view, got {block:?}");
            };
            assert!(
                mapping.contains(&view.as_ptr()) && view.as_ptr_range().end <= mapping.end,
                "half {half} lies inside the source mapping"
            );
            assert_eq!((*run, *stride), (expert_bytes, 2 * expert_bytes));
            for expert in 0..2usize {
                let old_copy_start = expert * 2 * expert_bytes + half * expert_bytes;
                assert_eq!(
                    &view[expert * stride..expert * stride + run],
                    &fused[old_copy_start..old_copy_start + expert_bytes],
                    "half {half} expert {expert}"
                );
            }
        }
        let near = |block: &QuantizedBlock<'_>, expert: usize, expected: [f32; 2]| {
            let QuantizedBlock::PackedStrided {
                bytes: view,
                expert_bytes: run,
                stride_bytes: stride,
                ..
            } = block
            else {
                panic!("expected a strided view");
            };
            let actual = dequantized_row_values(&view[expert * stride..expert * stride + run], 2);
            assert!(
                actual
                    .iter()
                    .zip(expected)
                    .all(|(left, right)| (left - right).abs() < 0.5),
                "{actual:?} vs {expected:?}"
            );
        };
        near(gate, 0, [0.0, 1.0]);
        near(gate, 1, [10.0, 11.0]);
        near(up, 0, [2.0, 3.0]);
        near(up, 1, [12.0, 13.0]);
    }

    #[test]
    fn a_part_alias_that_cannot_cut_whole_rows_is_refused() {
        let fused = quantized_rows(3, |row| row as f32);
        let bytes = gguf(&[(
            "blk.0.shortconv.in_proj.weight",
            &[256, 3],
            GgmlType::Q4_K,
            &fused,
        )]);
        let mut program = Vec::new();
        input(&mut program, "blk.0.shortconv.in_proj.weight.b", &[384]);

        let parsed = parse_complete(&bytes).expect("parses");
        let profile = BindingProfile {
            aliases: vec![TensorAlias::Part {
                leaf: "shortconv.in_proj.weight.b".into(),
                from: "shortconv.in_proj.weight".into(),
                part: 0,
                of: 2,
            }],
            ..BindingProfile::default()
        };

        let refused = bind_program_leaves(&parsed, &bytes, &program, &profile, &[]);

        assert!(matches!(
            refused,
            Err(InteropError::TensorPartInvalid { rows: 3, of: 2, .. })
        ));
    }

    #[test]
    fn a_family_extra_binds_a_tensor_no_leaf_reads() {
        let bytes = gguf(&[(
            "rope_freqs.weight",
            &[4],
            GgmlType::F32,
            &f32_bytes(&[1.0, 1.0, 1.0e30, 1.0e30]),
        )]);

        let weights = bind(
            &bytes,
            &[],
            &BindingProfile {
                extra: vec!["rope_freqs.weight".into()],
                ..defaults()
            },
        )
        .expect("binds");

        let [(name, values)] = weights.owned() else {
            panic!("one owned table, got {}", weights.owned().len());
        };
        assert_eq!(name, "rope_freqs.weight");
        assert_eq!(values, &[1.0, 1.0, 1.0e30, 1.0e30]);
    }

    /// Llama-3.2-1B-Instruct's `rope_freqs.weight`: `head_dim 64 / 2` pairs, the
    /// llama3 scaling law's `1.0` for the high-frequency pairs ramping to `32.0`
    /// (`rope.scaling.factor`) for the low-frequency ones.
    fn rope_freqs_factors() -> Vec<f32> {
        let mut factors = alloc::vec![1.0_f32; 8];
        factors.extend([1.0, 1.5, 2.5, 4.0, 6.0, 8.5, 12.0, 17.0, 23.0, 28.0]);
        factors.resize(32, 32.0);
        factors
    }

    #[test]
    fn a_checkpoint_binds_the_rope_freqs_tensor_its_directory_carries() {
        let factors = rope_freqs_factors();
        let bytes = gguf(&[("rope_freqs.weight", &[32], GgmlType::F32, &f32_bytes(&factors))]);
        let parsed = parse_complete(&bytes).expect("parses");
        let profile = binding_profile("llama").expect("llama binds with the defaults");

        let weights = bind(&bytes, &[], &profile).expect("binds");
        let census = bind_census(&parsed, &[], &profile, &[], 0, None);

        let [(name, values)] = weights.owned() else {
            panic!("one owned table, got {}", weights.owned().len());
        };
        assert_eq!(name, "rope_freqs.weight");
        assert_eq!(values, &factors);
        assert_eq!(census, BindCensus::default(), "the tensor is claimed");
    }

    /// A header stating its block count and draft-layer count, carrying one
    /// attention tensor and one nextn tensor in block 2.
    fn draft_header(block_count: u32, nextn: u32) -> ParsedGguf {
        parsed_header_with_extra_tensors(
            vec![
                (
                    "general.architecture",
                    MetadataValue::String("qwen35moe".into()),
                ),
                ("qwen35moe.block_count", MetadataValue::U32(block_count)),
                ("qwen35moe.nextn_predict_layers", MetadataValue::U32(nextn)),
            ],
            2,
            2,
            &[
                ("blk.2.attn_q.weight", 4),
                ("blk.2.nextn.eh_proj.weight", 4),
            ],
        )
    }

    #[test]
    fn draft_layer_tensors_are_claimed_by_the_header_not_left_unclaimed() {
        let parsed = draft_header(3, 1);
        let mut program = Vec::new();
        input(&mut program, "token_embd.weight", &[4]);

        let census = bind_census(&parsed, &program, &defaults(), &[], 2, None);

        assert_eq!(
            census.draft_layer_tensors,
            vec![
                String::from("blk.2.attn_q.weight"),
                String::from("blk.2.nextn.eh_proj.weight"),
            ]
        );
        assert!(
            census.unclaimed_tensors.is_empty(),
            "the draft layer is claimed, got {:?}",
            census.unclaimed_tensors
        );
        assert!(
            census.first_problem().is_none(),
            "a draft layer is not a problem"
        );
    }

    #[test]
    fn draft_layer_tensors_stay_unclaimed_without_a_draft_count() {
        let parsed = draft_header(3, 0);
        let mut program = Vec::new();
        input(&mut program, "token_embd.weight", &[4]);

        let census = bind_census(&parsed, &program, &defaults(), &[], 2, None);

        assert!(
            census.draft_layer_tensors.is_empty(),
            "no nextn count, no draft layer"
        );
        assert_eq!(
            census.unclaimed_tensors.len(),
            2,
            "both block-2 tensors stay unclaimed, got {:?}",
            census.unclaimed_tensors
        );
    }

    #[test]
    fn a_draft_count_that_disagrees_with_the_block_count_claims_nothing() {
        let parsed = draft_header(4, 1);
        let mut program = Vec::new();
        input(&mut program, "token_embd.weight", &[4]);

        let census = bind_census(&parsed, &program, &defaults(), &[], 2, None);

        assert!(
            census.draft_layer_tensors.is_empty(),
            "2 trunk + 1 draft is not the header's 4 blocks"
        );
        assert_eq!(
            census.unclaimed_tensors.len(),
            2,
            "the disagreement leaves them unclaimed, got {:?}",
            census.unclaimed_tensors
        );
    }

    #[test]
    fn a_draft_head_and_a_vision_tower_pass_the_census_and_are_never_bound() {
        let weight = f32_bytes(&[1.0, 2.0, 3.0, 4.0]);
        let bytes = gguf(&[
            ("token_embd.weight", &[4], GgmlType::F32, &weight),
            ("mtp.fc.weight", &[4], GgmlType::F32, &weight),
            ("v.blk.0.attn_k.bias", &[4], GgmlType::F32, &weight),
        ]);
        let parsed = parse_complete(&bytes).expect("parses");
        let profile = binding_profile("qwen35").expect("qwen35 binds");
        let mut program = Vec::new();
        input(&mut program, "token_embd.weight", &[4]);

        let census = bind_census(&parsed, &program, &profile, &[], 0, None);
        let weights = bind(&bytes, &program, &profile).expect("binds");

        assert_eq!(census, BindCensus::default(), "the census accepts both");
        assert!(
            weights.owned().iter().all(|(name, _)| !name.starts_with("mtp.") && !name.starts_with("v.")),
            "neither extra is decoded, got {:?}",
            weights.owned().iter().map(|(name, _)| name).collect::<Vec<_>>()
        );
    }

    #[test]
    fn a_checkpoint_without_rope_freqs_binds_without_one() {
        let bytes = gguf(&[("token_embd.weight", &[4], GgmlType::F32, &f32_bytes(&[0.0; 4]))]);
        let profile = binding_profile("llama").expect("llama binds with the defaults");
        let mut program = Vec::new();
        input(&mut program, "token_embd.weight", &[4]);

        let weights = bind(&bytes, &program, &profile).expect("binds");

        assert!(
            weights.owned().iter().all(|(name, _)| name != "rope_freqs.weight"),
            "an absent optional tensor is not bound, and not an error"
        );
    }

    #[test]
    fn a_family_decode_rule_binds_a_quantized_matmul_weight_as_transposed_f32() {
        let rows = quantized_rows(2, |row| row as f32 + 1.0);
        let bytes = gguf(&[("blk.0.ssm_alpha.weight", &[256, 2], GgmlType::Q4_K, &rows)]);
        let program = {
            let mut program = Vec::new();
            let activations = input(&mut program, "activations", &[1, 256]);
            let leaf = input(&mut program, "blk.0.ssm_alpha.weight", &[256, 2]);
            let product = append(
                &mut program,
                Op::Elementwise {
                    dtype: DType::FLOAT32,
                    body: ScalarOp::Multiply,
                    operands: vec![
                        (activations, IndexMap::Affine(map::projection(3, &[0, 2]))),
                        (leaf, IndexMap::Affine(map::projection(3, &[2, 1]))),
                    ],
                    name: None,
                },
            );
            append(
                &mut program,
                Op::Reduce(Reduce {
                    dtype: DType::FLOAT32,
                    body: ScalarOp::Add,
                    init: ReduceInit::Zero,
                    operand: product,
                    in_map: IndexMap::Affine(map::projection(3, &[0, 1, 2])),
                    out_map: IndexMap::Affine(map::projection(3, &[0, 1])),
                    keep: Keep::Reduce,
                    name: None,
                }),
            );
            program
        };

        let packed = bind(&bytes, &program, &defaults()).expect("binds without a rule");
        let decoded = bind(
            &bytes,
            &program,
            &BindingProfile {
                decode_f32: vec!["ssm_alpha.weight".into()],
                ..defaults()
            },
        )
        .expect("binds with the family rule");

        assert!(matches!(
            packed.packed(),
            [(
                _,
                QuantizedBlock::Packed {
                    codec: Codec::Q4K,
                    ..
                }
            )]
        ));
        let [(_, values)] = decoded.owned() else {
            panic!("one owned weight, got {}", decoded.owned().len());
        };
        assert_eq!(values.len(), 512);
        assert!(
            (values[0] - 1.0).abs() < 0.5 && (values[1] - 2.0).abs() < 0.5,
            "input row 0, both outputs: {:?}",
            &values[..2]
        );
    }

    fn hadamard_metadata() -> Vec<(&'static str, MetadataValue)> {
        alloc::vec![
            ("prism.hadamard.version", MetadataValue::U32(1)),
            ("prism.hadamard.block_size", MetadataValue::U32(8)),
            (
                "prism.hadamard.sign_widths",
                MetadataValue::Array(MetadataArray::I32(alloc::vec![8])),
            ),
            (
                "prism.hadamard.sign_values",
                MetadataValue::Array(MetadataArray::I32(alloc::vec![1, 1, 1, -1, 1, 1, -1, 1])),
            ),
        ]
    }

    /// A checkpoint that stores one tensor per expert
    /// (`blk.{layer}.{projection}.{expert}.weight`, the Mixtral convention)
    /// satisfies a gathered `_exps.weight` leaf the directory does not name
    /// whole, exactly as `bind_per_expert_stack` restacks it. Without this the
    /// census would refuse every per-expert-tensor checkpoint as missing the
    /// stack it can build.
    #[test]
    fn a_gathered_leaf_is_claimed_by_the_per_expert_rows_it_restacks() {
        let stored = f32_bytes(&[0.0; 2 * 4]);
        let rows: [(&str, &[u64], GgmlType, &[u8]); 2] = [
            ("blk.0.ffn_gate.0.weight", &[4, 2], GgmlType::F32, &stored),
            ("blk.0.ffn_gate.1.weight", &[4, 2], GgmlType::F32, &stored),
        ];
        let mut program = Vec::new();
        input(&mut program, "blk.0.ffn_gate_exps.weight", &[2, 4, 2]);

        let bytes = gguf(&rows);
        let parsed = parse_complete(&bytes).expect("parses");
        let census = bind_census(&parsed, &program, &defaults(), &[], 0, None);
        assert_eq!(
            census,
            BindCensus::default(),
            "the two per-expert rows are what the stack leaf is built from"
        );

        // one expert short: the leaf declares two, so the stack cannot be built
        let short = gguf(&rows[..1]);
        let parsed = parse_complete(&short).expect("parses");
        let census = bind_census(&parsed, &program, &defaults(), &[], 0, None);
        assert_eq!(
            census.unbound_leaves,
            alloc::vec![String::from("blk.0.ffn_gate_exps.weight")],
            "a stack the directory cannot complete is the unbound weight, not a claimed one"
        );
        assert!(
            census.unclaimed_tensors.is_empty(),
            "the row it does carry belongs to the incomplete stack, got {:?}",
            census.unclaimed_tensors
        );
    }

    /// A Hadamard-folded checkpoint states its rotation and sign leaves as
    /// metadata, not as tensors, so the census must read the same source the
    /// binder does -- a directory-only comparison would refuse every such
    /// checkpoint as missing its own weight.
    #[test]
    fn a_hadamard_leaf_the_metadata_supplies_is_not_an_unbound_weight() {
        let mut program = Vec::new();
        input(&mut program, "prism.hadamard.signs.8", &[8]);
        let profile = defaults();

        let plain = gguf(&[]);
        let parsed = parse_complete(&plain).expect("parses");
        let census = bind_census(&parsed, &program, &profile, &[], 0, None);
        assert_eq!(
            census.unbound_leaves,
            alloc::vec![String::from("prism.hadamard.signs.8")],
            "without the metadata the leaf has no source at all"
        );

        let folded = gguf_with_metadata(&hadamard_metadata(), &[]);
        let parsed = parse_complete(&folded).expect("parses");
        let census = bind_census(&parsed, &program, &profile, &[], 0, None);
        assert_eq!(
            census,
            BindCensus::default(),
            "the metadata states the leaf, so the directory need not"
        );
    }

    /// A header whose block 0 is attention (`attn_q.weight` in the directory)
    /// and block 1 is not, each carrying indexer tensors.
    fn indexer_header() -> ParsedGguf {
        parsed_header_with_extra_tensors(
            vec![(
                "general.architecture",
                MetadataValue::String("qwen35moe".into()),
            )],
            2,
            2,
            &[
                ("blk.0.attn_q.weight", 4),
                ("blk.0.indexer.k_proj.weight", 4),
                ("blk.0.indexer.q_proj.weight", 4),
                ("blk.1.indexer.q_proj.weight", 4),
            ],
        )
    }

    /// The bounded census claims exactly the attention layer's indexer, and
    /// its `first_problem` still reports the unclaimed non-attention one.
    fn assert_bounded_indexer_claim(bounded: &BindCensus) {
        assert_eq!(
            bounded.bounded_selection_tensors,
            vec![
                String::from("blk.0.indexer.k_proj.weight"),
                String::from("blk.0.indexer.q_proj.weight"),
            ],
            "only the attention layer's indexer is claimed"
        );
        assert!(
            matches!(
                bounded.first_problem(),
                Some(InteropError::UnclaimedTensor { tensor })
                    if tensor == "blk.1.indexer.q_proj.weight"
            ),
            "the bounded indexer is not a problem; got {:?}",
            bounded.first_problem()
        );
    }

    /// Without a bound nothing is claimed and all three indexer tensors stay
    /// unclaimed.
    fn assert_unbounded_indexer_claim(unbounded: &BindCensus) {
        assert!(
            unbounded.bounded_selection_tensors.is_empty(),
            "no bound, nothing claimed"
        );
        assert_eq!(
            unbounded.unclaimed_tensors.len(),
            3,
            "all three indexer tensors stay unclaimed without a bound"
        );
    }

    #[test]
    fn indexer_tensors_of_trunk_attention_layers_are_bounded_not_unclaimed() {
        let parsed = indexer_header();
        let mut program = Vec::new();
        input(&mut program, "token_embd.weight", &[2, 2]);
        input(&mut program, "blk.0.attn_q.weight", &[4]);

        let bounded = bind_census(&parsed, &program, &defaults(), &[], 2, Some(2051));
        let unbounded = bind_census(&parsed, &program, &defaults(), &[], 2, None);

        assert_bounded_indexer_claim(&bounded);
        assert_eq!(
            bounded.unclaimed_tensors,
            vec![String::from("blk.1.indexer.q_proj.weight")],
            "a non-attention layer's indexer stays unclaimed"
        );
        assert_unbounded_indexer_claim(&unbounded);
    }
}
