//! the 8B-A1B short-conv checkpoint's hybrid checkpoint as data: [`ShortConvHparams`] reads this
//! architecture's own metadata shape -- a per-layer `head_count_kv` array whose
//! zero entries mark short-convolution layers ([`crate::bind::architecture_from_metadata`]
//! reads the array; the dense descriptor builder
//! ([`crate::dense::descriptor_from_gguf`]) turns the zero entries into
//! [`proxima_tensor::spec::LayerKind::ShortConv`] layers from the tensor
//! directory). [`short_conv_descriptor`] is that whole pre-lowering program as one
//! config, and [`proxima_tensor::spec::build_forward`] over it is the entire
//! lowering: `LoadedModel::load` runs this family through the same decode loop
//! every other checkpoint takes (a cacheless program, one re-prefill per
//! token), and [`short_conv_forward_values`] evaluates the same lowering once for the
//! cross-oracle diff tools.

use alloc::collections::BTreeSet;
use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use omega::cpu_step::cpu_step_binder;
use proxima_gguf::pipe::ParsedGguf;
use proxima_gguf::value::{MetadataArray, MetadataValue};
use proxima_tensor::cpu::{QuantizedBlock, evaluate_quantized_named_with_scratch_with_binder};
use proxima_tensor::op::{NodeId, Op};
use proxima_tensor::spec::{LayerSchedule, ModelDescriptor};

use crate::bind::{
    BoundWeights, architecture_from_metadata, metadata_f32_optional, metadata_str, metadata_u32,
    metadata_u32_optional, metadata_u32_optional_or, vocab_from_token_embedding,
};
use crate::dense::descriptor_from_gguf;
use crate::error::InteropError;
use crate::generate::build_position_inputs;
use crate::lowering::bind_checkpoint;
use crate::rope_scaling::{RopeScaling, host_from_u32};

/// Every hparam [`proxima_tensor::spec::build_forward`] needs, derived from a
/// real `lfm2moe`-architecture checkpoint's own metadata --
/// [`crate::bind::ModelHparams`]'s hybrid-checkpoint counterpart, not
/// a variant of it: that struct's single `kv_heads: u32` and lack of a
/// `layer_kinds`/`leading_dense_block_count`/`l_cache` field mean it cannot
/// describe this architecture at all, not even partially.
#[derive(Debug, Clone)]
pub struct ShortConvHparams {
    pub vocab: u32,
    pub embedding: u32,
    pub feed_forward: u32,
    pub expert_feed_forward: u32,
    pub query_heads: u32,
    /// The real per-attention-layer kv head count -- every convolution
    /// layer's own `0` placeholder entry in the real checkpoint's
    /// `head_count_kv` array is skipped, not averaged in; see
    /// `metadata_u32_array_nonzero_uniform`'s own doc.
    pub kv_heads: u32,
    pub head_dim: u32,
    pub block_count: u32,
    pub expert_count: u32,
    pub expert_used_count: u32,
    pub leading_dense_block_count: u32,
    pub l_cache: u32,
    pub rope_freq_base: f32,
    /// The checkpoint's own `{architecture}.rope.scaling.*`
    /// ([`RopeScaling::from_gguf`]); [`RopeScaling::None`] when it declares
    /// none. This program takes no `ServingConfig`, so there is no per-call
    /// override here.
    pub rope_scaling: RopeScaling,
    pub rms_epsilon: f32,
    /// One entry per block, read off the same [`ModelDescriptor`] every
    /// dense-family load lowers: the kind each block runs, its attention shape
    /// and its FFN knobs.
    pub layers: Vec<LayerSchedule>,
}

/// [`transformers/models/lfm2_moe/modeling_lfm2_moe.py`]'s own RMSNorm
/// epsilon default, used only when the real checkpoint's own
/// `{architecture}.attention.layer_norm_rms_epsilon` key is absent -- on
/// the one real checkpoint this module has been run against, the key IS
/// present (`0.00001`), so this fallback is unexercised there.
const SHORT_CONV_RMS_EPSILON_DEFAULT: f32 = 1e-5;

/// Derives [`ShortConvHparams`] from `parsed`'s own metadata --
/// [`crate::bind::architecture_from_metadata`]'s hybrid-checkpoint
/// counterpart. Reads `general.architecture` itself (`lfm2moe` on the real
/// checkpoint, not `short-conv`) rather than assuming it, the same "read the
/// wire, don't hard-code the string" shape every other key here already
/// uses.
///
/// # Errors
///
/// [`InteropError::MissingMetadataKey`] if a required key is absent;
/// [`InteropError::HeterogeneousNonzeroMetadataArray`] if
/// `{architecture}.attention.head_count_kv`'s nonzero (attention-layer)
/// entries disagree with each other; whatever
/// [`proxima_tensor::spec::LayerKind::from_tensor_names`] fails with if a
/// layer's tensor directory carries neither an attention nor a
/// short-convolution marker.
pub fn short_conv_architecture_from_metadata(
    parsed: &ParsedGguf,
) -> Result<ShortConvHparams, InteropError> {
    let architecture = metadata_str(parsed, "general.architecture")?;
    let embedding = metadata_u32(parsed, &format!("{architecture}.embedding_length"))?;
    let feed_forward = metadata_u32(parsed, &format!("{architecture}.feed_forward_length"))?;
    let expert_feed_forward = metadata_u32_optional(
        parsed,
        &format!("{architecture}.expert_feed_forward_length"),
    );
    let query_heads = metadata_u32(parsed, &format!("{architecture}.attention.head_count"))?;
    let kv_heads = metadata_u32_array_nonzero_uniform(
        parsed,
        &format!("{architecture}.attention.head_count_kv"),
    )?;
    let block_count = metadata_u32(parsed, &format!("{architecture}.block_count"))?;
    let head_dim = metadata_u32_optional_or(
        parsed,
        &format!("{architecture}.rope.dimension_count"),
        embedding / query_heads.max(1),
    );
    let vocab = vocab_from_token_embedding(parsed, embedding)?;
    let expert_count = metadata_u32_optional(parsed, &format!("{architecture}.expert_count"));
    let expert_used_count =
        metadata_u32_optional(parsed, &format!("{architecture}.expert_used_count"));
    let leading_dense_block_count =
        metadata_u32_optional(parsed, &format!("{architecture}.leading_dense_block_count"));
    let l_cache = metadata_u32(parsed, &format!("{architecture}.shortconv.l_cache"))?;
    let rope_freq_base = metadata_f32_optional(
        parsed,
        &format!("{architecture}.rope.freq_base"),
        proxima_tensor::sized::ROPE_FREQ_BASE_DEFAULT,
    );
    let rms_epsilon = metadata_f32_optional(
        parsed,
        &format!("{architecture}.attention.layer_norm_rms_epsilon"),
        SHORT_CONV_RMS_EPSILON_DEFAULT,
    );

    let layers = short_conv_descriptor(parsed)?.layers;

    Ok(ShortConvHparams {
        vocab,
        embedding,
        feed_forward,
        expert_feed_forward,
        query_heads,
        kv_heads,
        head_dim,
        block_count,
        expert_count,
        expert_used_count,
        leading_dense_block_count,
        l_cache,
        rope_freq_base,
        rope_scaling: RopeScaling::from_gguf(parsed)?,
        rms_epsilon,
        layers,
    })
}

/// [`crate::bind::metadata_u32_or_uniform_array`]'s hybrid-architecture
/// counterpart: every ZERO entry is a short-convolution layer's own
/// placeholder and is skipped rather than folded into the uniformity
/// check, but every NONZERO entry (a real attention layer's kv head count)
/// must still agree -- a checkpoint with two different real kv head
/// counts across its attention layers is not a shape this module (or
/// [`proxima_tensor::spec::build_forward`], which takes one `kv_heads: u32`)
/// can represent, so that case is refused, not averaged or first-picked.
fn metadata_u32_array_nonzero_uniform(parsed: &ParsedGguf, key: &str) -> Result<u32, InteropError> {
    match parsed.metadata_value(key) {
        Some(MetadataValue::U32(value)) => Ok(*value),
        Some(MetadataValue::I32(value)) => {
            u32::try_from(*value).map_err(|_| InteropError::MissingMetadataKey { key: key.into() })
        }
        Some(MetadataValue::Array(MetadataArray::U32(values))) => {
            nonzero_uniform_u32_array(key, values.iter().copied())
        }
        Some(MetadataValue::Array(MetadataArray::I32(values))) => nonzero_uniform_u32_array(
            key,
            values
                .iter()
                .map(|value| u32::try_from(*value).unwrap_or(u32::MAX)),
        ),
        _ => Err(InteropError::MissingMetadataKey { key: key.into() }),
    }
}

fn nonzero_uniform_u32_array(
    key: &str,
    values: impl Iterator<Item = u32>,
) -> Result<u32, InteropError> {
    let mut distinct: BTreeSet<u32> = BTreeSet::new();
    for value in values {
        if value != 0 {
            distinct.insert(value);
        }
    }
    match distinct.len() {
        0 => Err(InteropError::MissingMetadataKey { key: key.into() }),
        1 => Ok(distinct.into_iter().next().unwrap_or(0)),
        distinct_values => Err(InteropError::HeterogeneousNonzeroMetadataArray {
            key: key.into(),
            distinct_values,
        }),
    }
}

/// One call's worth of position-dependent `Input`s
/// [`proxima_tensor::spec::build_forward`] needs beyond the model weights --
/// [`crate::generate::PositionInputs`]'s prefill-only, always-starts-at-0
/// counterpart: this program has no key/value cache to offset positions
/// against, so every call re-derives RoPE angles for absolute positions
/// `0..ids.len()`, never a `start_position` offset.
struct ShortConvPositionInputs {
    ids_f32: Vec<f32>,
    epsilon: Vec<f32>,
    cos: Vec<f32>,
    sin: Vec<f32>,
}

fn build_short_conv_position_inputs(
    ids: &[u32],
    head_dim: u32,
    rope_freq_base: f32,
    rms_epsilon: f32,
    rope_scaling: RopeScaling,
) -> ShortConvPositionInputs {
    let shared = build_position_inputs(
        ids,
        0,
        head_dim,
        rope_freq_base,
        rms_epsilon,
        None,
        rope_scaling,
    );
    ShortConvPositionInputs {
        ids_f32: ids.iter().map(|&id| host_from_u32(id)).collect(),
        epsilon: shared.epsilon,
        cos: shared.cos,
        sin: shared.sin,
    }
}

/// The checkpoint's whole pre-lowering program as one config, with every new
/// row's logits kept (this module's runners read the last row of a full
/// re-prefill): the dense-family descriptor builder over the header, which
/// reads the zero-KV layers as short-convolution layers and lowers the stack
/// without a cache.
///
/// # Errors
///
/// Whatever [`architecture_from_metadata`] and
/// [`crate::dense::descriptor_from_gguf`] can fail with.
pub fn short_conv_descriptor(parsed: &ParsedGguf) -> Result<ModelDescriptor, InteropError> {
    let architecture = architecture_from_metadata(parsed)?;
    Ok(ModelDescriptor {
        last_row_only: false,
        ..descriptor_from_gguf(parsed, &architecture)?
    })
}

/// [`short_conv_descriptor`] lowered and bound through the shared bind
/// (`crate::lowering::bind_checkpoint`, then `BoundProgram::lowered_from`),
/// which runs the census over the checkpoint's tensor directory.
fn lower_and_bind<'file>(
    parsed: &ParsedGguf,
    file_bytes: &'file [u8],
) -> Result<(Vec<Op>, NodeId, BoundWeights<'file>), InteropError> {
    let bound = bind_checkpoint(parsed, file_bytes)?.lowered_from(
        &short_conv_descriptor(parsed)?,
        parsed,
        file_bytes,
    )?;
    Ok((bound.program, bound.logits_root, bound.weights))
}

/// One forward pass over `ids` (no generation loop), mirroring [`crate::generate::LoadedModel::forward_logits`]/
/// [`crate::generate::LoadedModel::forward_node_values`]'s dense-checkpoint
/// shape for this hybrid checkpoint's own GGUF bind + program build. Returns
/// the LAST position's full-vocab logits, plus one raw evaluated buffer per
/// entry in `extra_node_ids`, in the same order.
///
/// `extra_node_ids` are typically derived by building
/// [`proxima_tensor::spec::build_forward`] at two adjacent `block_count`s and
/// diffing their `Op` sequences (`smollm2_layer_oracle_diff.rs`'s own
/// technique) -- the id-is-index invariant that relies on holds here
/// identically, since a shallower build only ever appends nodes to the
/// deeper one's own prefix.
///
/// # Errors
///
/// Whatever `lower_and_bind`/[`proxima_tensor::spec::build_forward`]/
/// evaluating the program can fail with, plus
/// [`InteropError::MissingEvaluatedNode`] if the evaluator's output is
/// missing the logits root or one of `extra_node_ids` -- an
/// interpreter/program-construction invariant violation, never a caller
/// mistake.
pub fn short_conv_forward_values(
    parsed: &ParsedGguf,
    file_bytes: &[u8],
    architecture: &ShortConvHparams,
    ids: &[u32],
    extra_node_ids: &[NodeId],
) -> Result<(Vec<f32>, Vec<Vec<f32>>), InteropError> {
    let (program, logits_root, weights) = lower_and_bind(parsed, file_bytes)?;

    let inputs = build_short_conv_position_inputs(
        ids,
        architecture.head_dim,
        architecture.rope_freq_base,
        architecture.rms_epsilon,
        architecture.rope_scaling,
    );
    let vocab_size = architecture.vocab as usize;

    let mut named_blocks: Vec<(&str, QuantizedBlock)> =
        Vec::with_capacity(weights.owned.len() + weights.packed.len() + 3);
    named_blocks.push(("ids", QuantizedBlock::Float32(inputs.ids_f32.as_slice())));
    for (name, data) in &weights.owned {
        named_blocks.push((name.as_str(), QuantizedBlock::Float32(data.as_slice())));
    }
    for (name, block) in &weights.packed {
        named_blocks.push((name.as_str(), *block));
    }
    named_blocks.push(("eps", QuantizedBlock::Float32(inputs.epsilon.as_slice())));
    named_blocks.push(("rope_cos", QuantizedBlock::Float32(inputs.cos.as_slice())));
    named_blocks.push(("rope_sin", QuantizedBlock::Float32(inputs.sin.as_slice())));

    let symbols = [ids.len() as u64];
    let mut free_buffers = proxima_tensor::cpu::BufferPools::default();
    let mut validated_weight_nodes: Option<BTreeSet<NodeId>> = None;

    let mut outputs: Vec<NodeId> = vec![logits_root];
    outputs.extend_from_slice(extra_node_ids);

    let evaluated = evaluate_quantized_named_with_scratch_with_binder(
        &program,
        &symbols,
        &named_blocks,
        &outputs,
        &mut free_buffers,
        &mut validated_weight_nodes,
        cpu_step_binder,
    )?;

    let (logits, _shape) = evaluated
        .get(logits_root)
        .ok_or(InteropError::MissingEvaluatedNode { node: logits_root })?;
    let last_position = logits[(ids.len() - 1) * vocab_size..ids.len() * vocab_size].to_vec();

    let mut extras = Vec::with_capacity(extra_node_ids.len());
    for &node in extra_node_ids {
        let (values, _shape) = evaluated
            .get(node)
            .ok_or(InteropError::MissingEvaluatedNode { node })?;
        extras.push(values.to_vec());
    }

    Ok((last_position, extras))
}

#[cfg(all(test, feature = "std"))]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::collections::BTreeMap;
    use std::hash::{DefaultHasher, Hasher};

    use proxima_gguf::{GgufModel, TensorInfo, TensorPayload, parse_complete, write_complete};
    use proxima_tensor::spec::{ForwardProgram, build_forward};

    use super::*;
    use crate::bind_leaves::bind_program_leaves;
    use crate::error::InteropError;
    use crate::profiles::binding_profile;
    use crate::test_support::require_fixture;

    /// [`nonzero_uniform_u32_array`]'s own contract, proved directly: zero
    /// entries (convolution layers) are skipped, and every real, nonzero
    /// entry (attention layers) must agree -- the real checkpoint's own
    /// `[0, 0, 8, 0, 0, 0, 8, ...]` shape.
    #[test]
    fn nonzero_uniform_array_skips_zeros_and_requires_nonzero_agreement() {
        let uniform = nonzero_uniform_u32_array("key", [0, 0, 8, 0, 0, 0, 8].into_iter());
        assert_eq!(uniform.expect("uniform nonzero entries agree"), 8);

        let disagreeing = nonzero_uniform_u32_array("key", [0, 8, 0, 16].into_iter());
        assert!(matches!(
            disagreeing,
            Err(InteropError::HeterogeneousNonzeroMetadataArray {
                distinct_values: 2,
                ..
            })
        ));

        let all_zero = nonzero_uniform_u32_array("key", [0, 0, 0].into_iter());
        assert!(matches!(
            all_zero,
            Err(InteropError::MissingMetadataKey { .. })
        ));
    }

    fn host_checkpoint_path() -> String {
        std::env::var("PROXIMA_SHORT_CONV_GGUF").unwrap_or_default()
    }

    struct HashSink {
        hasher: DefaultHasher,
    }

    impl std::fmt::Write for HashSink {
        fn write_str(&mut self, text: &str) -> std::fmt::Result {
            self.hasher.write(text.as_bytes());
            Ok(())
        }
    }

    fn block_debug_digest(block: &QuantizedBlock<'_>) -> u64 {
        let mut sink = HashSink {
            hasher: DefaultHasher::new(),
        };
        std::fmt::Write::write_fmt(&mut sink, format_args!("{block:?}"))
            .expect("hash sink accepts block debug text");
        sink.hasher.finish()
    }

    fn first_difference<T: PartialEq>(shared_values: &[T], direct_values: &[T]) -> usize {
        let common_len = shared_values.len().min(direct_values.len());
        (0..common_len)
            .find(|&index| shared_values[index] != direct_values[index])
            .unwrap_or(common_len)
    }

    fn panic_owned_difference<T>(name: &str, shared_values: &[T], direct_values: &[T]) -> !
    where
        T: core::fmt::Debug + PartialEq,
    {
        let differing_index = first_difference(shared_values, direct_values);
        panic!(
            "owned {name} differs: shared length={} first differing index={differing_index} shared value={:?} direct length={} direct value={:?}",
            shared_values.len(),
            shared_values.get(differing_index),
            direct_values.len(),
            direct_values.get(differing_index),
        );
    }

    fn panic_packed_difference(
        name: &str,
        shared_block: &QuantizedBlock<'_>,
        direct_block: &QuantizedBlock<'_>,
    ) -> ! {
        panic!(
            "packed {name} differs: shared format={:?} packed length={:?} digest={} direct format={:?} packed length={:?} digest={}",
            shared_block.format(),
            shared_block.packed_bytes().map(|bytes| bytes.len()),
            block_debug_digest(shared_block),
            direct_block.format(),
            direct_block.packed_bytes().map(|bytes| bytes.len()),
            block_debug_digest(direct_block),
        );
    }

    fn read_host_checkpoint(fixture_path: &str) -> (Vec<u8>, ParsedGguf) {
        let file_bytes = std::fs::read(fixture_path)
            .expect("host checkpoint named by PROXIMA_SHORT_CONV_GGUF must read");
        let parsed = parse_complete(&file_bytes)
            .expect("host checkpoint named by PROXIMA_SHORT_CONV_GGUF must parse");
        (file_bytes, parsed)
    }

    fn host_tensor_payload<'file>(
        parsed: &ParsedGguf,
        file_bytes: &'file [u8],
        tensor: &TensorInfo,
    ) -> TensorPayload<'file> {
        let range = parsed
            .tensor_data_range(tensor, file_bytes.len() as u64)
            .expect("host tensor range must lie in the host checkpoint");
        TensorPayload {
            name: tensor.name.clone(),
            dims: tensor.dims.clone(),
            ggml_type: tensor.ggml_type,
            data: &file_bytes[range.start as usize..range.end as usize],
        }
    }

    fn probe_tensor_payload<'file>(
        parsed: &ParsedGguf,
        file_bytes: &'file [u8],
    ) -> TensorPayload<'file> {
        let first_tensor = &parsed.tensors[0];
        let first_range = parsed
            .tensor_data_range(first_tensor, file_bytes.len() as u64)
            .expect("first host tensor range must lie in the host checkpoint");
        let first_bytes = &file_bytes[first_range.start as usize..first_range.end as usize];
        TensorPayload {
            name: "blk.0.unread_probe.weight".to_string(),
            dims: first_tensor.dims.clone(),
            ggml_type: first_tensor.ggml_type,
            data: first_bytes,
        }
    }

    fn probe_payloads<'file>(
        parsed: &ParsedGguf,
        file_bytes: &'file [u8],
    ) -> Vec<TensorPayload<'file>> {
        let mut payloads: Vec<TensorPayload<'_>> = parsed
            .tensors
            .iter()
            .map(|tensor| host_tensor_payload(parsed, file_bytes, tensor))
            .collect();
        payloads.push(probe_tensor_payload(parsed, file_bytes));
        payloads
    }

    fn encode_probe_checkpoint(parsed: &ParsedGguf, file_bytes: &[u8]) -> Vec<u8> {
        write_complete(&GgufModel {
            version: parsed.version,
            metadata: parsed.metadata.clone(),
            tensors: probe_payloads(parsed, file_bytes),
        })
        .expect("host checkpoint plus probe tensor must re-encode")
    }

    fn expect_unread_probe_refused(probed_parsed: &ParsedGguf, encoded_bytes: &[u8]) {
        match lower_and_bind(probed_parsed, encoded_bytes) {
            Err(InteropError::UnclaimedTensor { tensor })
                if tensor == "blk.0.unread_probe.weight" => {}
            Err(InteropError::UnclaimedTensor { tensor }) => panic!(
                "expected UnclaimedTensor blk.0.unread_probe.weight at bind, got UnclaimedTensor {tensor}"
            ),
            Err(error) => panic!(
                "expected UnclaimedTensor blk.0.unread_probe.weight at bind, got Err({error:?})"
            ),
            Ok((program, logits, weights)) => panic!(
                "expected Err(UnclaimedTensor blk.0.unread_probe.weight) at bind, got Ok((program length={}, logits root={logits:?}, owned length={}, packed length={}))",
                program.len(),
                weights.owned().len(),
                weights.packed().len(),
            ),
        }
    }

    fn shared_bind<'file>(
        parsed: &ParsedGguf,
        file_bytes: &'file [u8],
    ) -> (Vec<Op>, NodeId, BoundWeights<'file>) {
        match lower_and_bind(parsed, file_bytes) {
            Ok(bound) => bound,
            Err(error) => {
                panic!("shared bind of the host checkpoint must succeed, got Err({error:?})")
            }
        }
    }

    fn direct_bind<'file>(
        parsed: &ParsedGguf,
        file_bytes: &'file [u8],
    ) -> (ForwardProgram, BoundWeights<'file>) {
        let descriptor = short_conv_descriptor(parsed)
            .expect("short-conv descriptor must build from the host checkpoint");
        let forward = build_forward(&descriptor)
            .expect("direct forward build must succeed for the host descriptor");
        let binding = binding_profile(
            metadata_str(parsed, "general.architecture")
                .expect("host checkpoint must name general.architecture"),
        )
        .expect("binding profile must resolve for the host architecture");
        let direct_weights =
            bind_program_leaves(parsed, file_bytes, &forward.program, &binding, &[])
                .expect("direct bind must succeed for the host checkpoint");
        (forward, direct_weights)
    }

    fn compare_program(shared_program: &[Op], shared_logits: NodeId, forward: &ForwardProgram) {
        if shared_program != forward.program.as_slice() {
            let differing_index = first_difference(shared_program, &forward.program);
            panic!(
                "program differs: shared length={} first differing index={differing_index} shared op={:?} direct length={} direct op={:?}",
                shared_program.len(),
                shared_program.get(differing_index),
                forward.program.len(),
                forward.program.get(differing_index),
            );
        }
        if shared_logits != forward.logits {
            panic!(
                "logits root differs: shared={shared_logits:?} direct={:?}",
                forward.logits
            );
        }
    }

    fn assert_shared_weights_empty(shared_weights: &BoundWeights<'_>) {
        assert!(
            shared_weights.packed_owned().is_empty(),
            "shared packed_owned must be empty, got {} entries",
            shared_weights.packed_owned().len()
        );
        assert!(
            shared_weights.expert_ranges().is_empty(),
            "shared expert_ranges must be empty, got {} entries",
            shared_weights.expert_ranges().len()
        );
    }

    fn assert_direct_weights_empty(direct_weights: &BoundWeights<'_>) {
        assert!(
            direct_weights.packed_owned().is_empty(),
            "direct packed_owned must be empty, got {} entries",
            direct_weights.packed_owned().len()
        );
        assert!(
            direct_weights.expert_ranges().is_empty(),
            "direct expert_ranges must be empty, got {} entries",
            direct_weights.expert_ranges().len()
        );
    }

    fn assert_bind_counts(shared_weights: &BoundWeights<'_>, direct_weights: &BoundWeights<'_>) {
        assert_shared_weights_empty(shared_weights);
        assert_direct_weights_empty(direct_weights);
        assert_eq!(
            shared_weights.resident_bytes(),
            direct_weights.resident_bytes(),
            "resident bytes differ between shared and direct binds"
        );
    }

    fn named_map<V>(entries: &[(String, V)]) -> BTreeMap<&str, &V> {
        entries
            .iter()
            .map(|(name, value)| (name.as_str(), value))
            .collect()
    }

    fn panic_if_owned_names_differ(shared_owned_names: &[&str], direct_owned_names: &[&str]) {
        if shared_owned_names != direct_owned_names {
            let differing_index = first_difference(shared_owned_names, direct_owned_names);
            panic!(
                "owned names differ: shared length={} first differing index={differing_index} shared name={:?} direct length={} direct name={:?}",
                shared_owned_names.len(),
                shared_owned_names.get(differing_index),
                direct_owned_names.len(),
                direct_owned_names.get(differing_index),
            );
        }
    }

    fn panic_if_packed_names_differ(shared_packed_names: &[&str], direct_packed_names: &[&str]) {
        if shared_packed_names != direct_packed_names {
            let differing_index = first_difference(shared_packed_names, direct_packed_names);
            panic!(
                "packed names differ: shared length={} first differing index={differing_index} shared name={:?} direct length={} direct name={:?}",
                shared_packed_names.len(),
                shared_packed_names.get(differing_index),
                direct_packed_names.len(),
                direct_packed_names.get(differing_index),
            );
        }
    }

    fn compare_owned_values<T: core::fmt::Debug + PartialEq>(
        shared_owned: &BTreeMap<&str, &Vec<T>>,
        direct_owned: &BTreeMap<&str, &Vec<T>>,
    ) {
        for (name, shared_values) in shared_owned {
            let direct_values = direct_owned
                .get(*name)
                .expect("owned name sets already compared equal");
            if shared_values.as_slice() != direct_values.as_slice() {
                panic_owned_difference(name, shared_values.as_slice(), direct_values.as_slice());
            }
        }
    }

    fn compare_owned(shared_weights: &BoundWeights<'_>, direct_weights: &BoundWeights<'_>) {
        let shared_owned = named_map(shared_weights.owned());
        let direct_owned = named_map(direct_weights.owned());
        let shared_owned_names: Vec<&str> = shared_owned.keys().copied().collect();
        let direct_owned_names: Vec<&str> = direct_owned.keys().copied().collect();
        panic_if_owned_names_differ(&shared_owned_names, &direct_owned_names);
        compare_owned_values(&shared_owned, &direct_owned);
    }

    fn assert_packed_pair(
        name: &str,
        shared_block: &QuantizedBlock<'_>,
        direct_block: &QuantizedBlock<'_>,
    ) {
        if shared_block.format() != direct_block.format()
            || shared_block.packed_bytes() != direct_block.packed_bytes()
        {
            panic_packed_difference(name, shared_block, direct_block);
        }
        if shared_block.packed_bytes().is_none()
            && direct_block.packed_bytes().is_none()
            && block_debug_digest(shared_block) != block_debug_digest(direct_block)
        {
            panic_packed_difference(name, shared_block, direct_block);
        }
    }

    fn compare_packed_values(
        shared: &BTreeMap<&str, &QuantizedBlock<'_>>,
        direct: &BTreeMap<&str, &QuantizedBlock<'_>>,
    ) {
        for (name, shared_block) in shared {
            let direct_block = direct
                .get(*name)
                .expect("packed name sets already compared equal");
            assert_packed_pair(name, shared_block, direct_block);
        }
    }

    fn compare_packed(shared_weights: &BoundWeights<'_>, direct_weights: &BoundWeights<'_>) {
        let shared_packed = named_map(shared_weights.packed());
        let direct_packed = named_map(direct_weights.packed());
        let shared_packed_names: Vec<&str> = shared_packed.keys().copied().collect();
        let direct_packed_names: Vec<&str> = direct_packed.keys().copied().collect();
        panic_if_packed_names_differ(&shared_packed_names, &direct_packed_names);
        compare_packed_values(&shared_packed, &direct_packed);
    }

    #[test]
    #[ignore = "requires the host checkpoint named by PROXIMA_SHORT_CONV_GGUF"]
    fn an_unread_tensor_in_a_host_checkpoint_is_refused_at_bind() {
        let fixture_path = host_checkpoint_path();
        require_fixture(&fixture_path, Some("PROXIMA_SHORT_CONV_GGUF"));
        temp_env::with_vars([("PROXIMA_FAMILY_PROFILE_INFERRED", Some("false"))], || {
            let (file_bytes, parsed) = read_host_checkpoint(&fixture_path);
            let encoded_bytes = encode_probe_checkpoint(&parsed, &file_bytes);
            let probed_parsed = parse_complete(&encoded_bytes)
                .expect("re-encoded host checkpoint plus probe tensor must parse");
            expect_unread_probe_refused(&probed_parsed, &encoded_bytes);
        });
    }

    #[test]
    #[ignore = "requires the host checkpoint named by PROXIMA_SHORT_CONV_GGUF"]
    fn the_shared_bind_matches_the_direct_binds_program_and_weights() {
        let fixture_path = host_checkpoint_path();
        require_fixture(&fixture_path, Some("PROXIMA_SHORT_CONV_GGUF"));
        temp_env::with_vars([("PROXIMA_FAMILY_PROFILE_INFERRED", Some("false"))], || {
            let (file_bytes, parsed) = read_host_checkpoint(&fixture_path);
            let (shared_program, shared_logits, shared_weights) = shared_bind(&parsed, &file_bytes);
            let (forward, direct_weights) = direct_bind(&parsed, &file_bytes);
            compare_program(&shared_program, shared_logits, &forward);
            assert_bind_counts(&shared_weights, &direct_weights);
            compare_owned(&shared_weights, &direct_weights);
            compare_packed(&shared_weights, &direct_weights);
        });
    }
}
