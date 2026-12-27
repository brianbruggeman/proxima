//! `recurrent-routed`'s forward program, lowered by
//! [`proxima_tensor::spec::build_forward`] from one [`ModelDescriptor`]: the
//! hybrid stack of gated-DeltaNet and gated attention layers over a routed FFN
//! plus a sigmoid-gated shared expert is the recurrent-hybrid engine's routed
//! arm, so this file holds no graph construction -- only the map from the
//! checkpoint's header ([`RecurrentRoutedIntervalHparams`]) and the family profile to that
//! descriptor.
//!
//! The real checkpoint also carries `{architecture}.rope.dimension_sections`/
//! `rope.mrope_section` (`[11, 11, 10]`, summing to `rope_dims / 2` pairs)
//! and `rope.mrope_interleaved` -- vision-language-style multi-axis
//! (text/height/width) RoPE. The lowered program still applies one uniform
//! split-half rotation across the `rope_dims` width; the multi-axis position
//! table is a step input the decode loop builds, not part of the lowering.
//!
//! # Teaching pointer
//!
//! A new variant of this family is a config file: serialize
//! [`descriptor_from_architecture`]'s result, edit the layer schedule or the
//! expert counts, and hand it to [`proxima_tensor::spec::build_forward`] (or
//! `LoadedModel::load_with_descriptor`) with no Rust change.

use proxima_tensor::spec::{
    CacheMask, CacheStrategy, Dialect, ForwardProgram, ForwardRoots, KeySourceKind, LayerAttentionConfig,
    LayerCacheRoots, LayerKind, LayerSchedule, LoopCdConfig, ModelDescriptor, MoeSites,
    RopeTableSel, ValueSourceKind, build_forward,
};
use proxima_tensor::{Op, TensorError};

pub use proxima_tensor::spec::MoeLayerDiagnostics;

use super::hparams::{LayerKind as HeaderLayerKind, RecurrentRoutedIntervalHparams};
use crate::error::InteropError;
use crate::serving_defaults::measured_serving_defaults;

/// [`recurrent_routed_interval_forward_program`]'s own return shape: the built `Vec<Op>`,
/// its logits/hidden roots, each layer's production cache-root tag, every
/// routed site, and each layer's own [`MoeLayerDiagnostics`] side table.
pub type MoeForwardProgram = (
    Vec<Op>,
    ForwardRoots,
    Vec<LayerCacheRoots>,
    MoeSites,
    Vec<MoeLayerDiagnostics>,
);

/// The checkpoint's whole pre-lowering program as one config: the header's
/// layer kinds, per-layer KV heads and recurrence and expert shapes over the
/// family profile's FFN, score scale and rope pairing. `width` pins the
/// position axis ([`ModelDescriptor::prefill_width`]).
///
/// # Errors
///
/// The family has no embedded profile.
pub fn descriptor_from_architecture(
    architecture: &RecurrentRoutedIntervalHparams,
    width: Option<u32>,
) -> Result<ModelDescriptor, InteropError> {
    let profile = architecture.profile;
    let measured = measured_serving_defaults(&architecture.family)?;
    let attention = LayerAttentionConfig {
        head_dim: architecture.attn_head_dim,
        kv_heads: 0,
        mask_window: None,
        value_source_kind: ValueSourceKind::ProjectedV,
        key_source_kind: KeySourceKind::ProjectedK,
        rope_table: RopeTableSel {
            cos_name: "rope_cos".into(),
            sin_name: "rope_sin".into(),
        },
        rope_pairing: profile.rope_pairing(architecture.rope_dims),
        score_scale: profile.score_scale(architecture.attn_head_dim),
        value_norm: profile.value_norm,
        qk_norm: profile.qk_norm,
        attention_sinks: false,
        rope: true,
    };
    let ffn = profile.layer_ffn(architecture.expert_count);
    let layers = architecture
        .layer_kinds
        .iter()
        .zip(&architecture.kv_heads_by_layer)
        .map(|(kind, &kv_heads)| LayerSchedule {
            kind: match kind {
                HeaderLayerKind::Attention => LayerKind::Attention,
                HeaderLayerKind::Gdn => LayerKind::Gdn,
            },
            attention: LayerAttentionConfig {
                kv_heads,
                ..attention.clone()
            },
            ffn,
        })
        .collect();
    Ok(ModelDescriptor {
        network: None,
        activation: measured.activation,
        vocab: architecture.vocab,
        embedding: architecture.embedding,
        feed_forward: 0,
        expert_feed_forward: architecture.expert_feed_forward,
        query_heads: architecture.query_heads,
        block_count: architecture.block_count,
        expert_count: architecture.expert_count,
        expert_used_count: architecture.expert_used_count,
        leading_dense_block_count: 0,
        l_cache: 0,
        embedding_scale: profile.embedding_scale,
        logit_softcap: None,
        logit_scale: None,
        residual_scale: None,
        layers,
        cache_strategy: CacheStrategy::Cached,
        cache_mask: CacheMask::Bounded,
        ple_dim: None,
        sliding_kv_ring: false,
        qk_norm: false,
        qkv_biases: false,
        paired_gate_up_reduce: false,
        fused_qkv_reduce: false,
        head_repeats: 1,
        last_row_only: true,
        speculative_verify: measured.speculative_verify,
        ssm_conv_kernel: architecture.ssm_conv_kernel,
        ssm_state_size: architecture.ssm_state_size,
        ssm_group_count: architecture.ssm_group_count,
        ssm_time_step_rank: architecture.ssm_time_step_rank,
        ssm_inner_size: architecture.ssm_inner_size,
        ssm_epsilon: architecture.rms_epsilon,
        v_head_reordered: architecture.v_head_reordered,
        ssm_out_head_major: architecture.ssm_out_head_major,
        recurrent_output_gate: profile.recurrent_output_gate,
        hadamard_block: 0,
        routed_hadamard_block: architecture.routed_hadamard_block,
        shared_gate_up_basis: architecture.shared_gate_up_basis,
        hadamard_gdn_v_grouped: false,
        hadamard_latent_embedding: false,
        expert_shared_feed_forward: architecture.expert_shared_feed_forward,
        prefill_width: width,
        selection_bound: architecture.selection_bound(),
        fused_recurrent_projections: architecture.fused_recurrent_projections,
        hyper_connection: architecture.hyper_connection,
        ngram_stage: architecture.ngram_stage.clone(),
        gated_attention: true,
        recurrence: None,
        loopcd: LoopCdConfig::default(),
        dialect: Dialect::gguf(),
    })
}

/// Builds `recurrent-routed`'s whole-model forward program.
///
/// # Errors
///
/// [`InteropError::Tensor`] if the descriptor does not lower.
pub fn recurrent_routed_interval_forward_program(
    architecture: &RecurrentRoutedIntervalHparams,
) -> Result<MoeForwardProgram, InteropError> {
    recurrent_routed_interval_forward_program_at_width(architecture, None)
}

/// [`recurrent_routed_interval_forward_program`], with the prompt-position axis pinned to a
/// literal `Extent::Static(width)` instead of the ordinary
/// `Extent::Symbolic(0)` (`crate::generate::symbols::NEW_COUNT`) every
/// per-step decode call resolves dynamically. A caller that already knows
/// the whole prompt's width up front builds THIS variant once for that
/// width instead: the gated-DeltaNet mixer's M > 1 branch only ever fires for
/// a literal `Extent::Static` leading axis (its recurrence is unrolled in
/// Rust, so its length has to be known when the program is lowered), so this
/// is the ONE seam that reaches it.
pub fn recurrent_routed_interval_forward_program_at_width(
    architecture: &RecurrentRoutedIntervalHparams,
    width: Option<u32>,
) -> Result<MoeForwardProgram, InteropError> {
    let ForwardProgram {
        program,
        logits,
        hidden,
        layer_roots,
        moe_sites,
        layer_diagnostics,
        ..
    } = build_forward(&descriptor_from_architecture(architecture, width)?)?;
    let hidden = hidden.ok_or(TensorError::UnsupportedInBuilder {
        builder: "recurrent_routed_interval_forward_program_at_width",
        feature: "a program with no hidden root",
    })?;
    Ok((
        program,
        ForwardRoots { logits, hidden },
        layer_roots,
        moe_sites,
        layer_diagnostics,
    ))
}

/// Runtime operands recorded as node IDs during lowering, so binding a
/// different prefix at the same position requires no input-name search.
#[derive(Clone, Copy)]
pub(crate) struct IndexPorts {
    pub common: [proxima_tensor::NodeId; 6],
    pub partner: Option<proxima_tensor::NodeId>,
    pub keys: Option<proxima_tensor::NodeId>,
    pub sum: Option<proxima_tensor::NodeId>,
}

impl RecurrentRoutedIntervalHparams {
    // Index leaves have identical names, shapes and order at every query
    // width. Declare them once for both the source binder and graph builder.
    fn index_leaves(
        &self,
        program: &mut Vec<Op>,
        layer: u32,
        dtype: proxima_numeric::DType,
        heads: u32,
        channels: u32,
    ) -> [proxima_tensor::NodeId; 4] {
        use proxima_tensor::Extent::Static;
        let mut leaf = |role, shape| proxima_tensor::append(program, Op::Input {
            name: Some(format!("blk.{layer}.indexer.{role}.weight")),
            dtype,
            shape,
        });
        let d = Static(channels);
        let input = Static(self.embedding);
        [
            leaf("k_proj", vec![d, input]),
            leaf("k_norm", vec![d]),
            leaf("q_proj", vec![Static(heads), d, input]),
            leaf("q_norm", vec![d]),
        ]
    }

    /// Extend the load-time leaf inventory only when the source exposes
    /// index weights. Once any is present the regular binder checks all of
    /// them, including later layers. Legacy dense-only sources stay usable.
    pub(crate) fn append_index_weights(
        &self,
        program: &mut Vec<Op>,
        mut stores: impl FnMut(&str) -> bool,
    ) -> Result<(), InteropError> {
        let Some(index) = self.indexer else { return Ok(()) };
        let (Some(heads), Some(channels)) = (index.heads, index.channels) else { return Ok(()) };
        let dtype = proxima_numeric::NumericFormat::host_element().to_dtype()
            .ok_or(InteropError::InvalidRecurrentConfig { reason: "index weight type unavailable" })?;
        let start = program.len();
        for (layer, kind) in self.layer_kinds.iter().enumerate() {
            if *kind == HeaderLayerKind::Attention {
                self.index_leaves(program, layer as u32, dtype, heads, channels);
            }
        }
        if !program[start..].iter().any(|op| {
            matches!(op, Op::Input { name: Some(name), .. } if stores(name))
        }) {
            program.truncate(start);
        }
        Ok(())
    }

    /// Lower an indexed window against the checkpoint's ordinary weight
    /// directory. The step supplies pooled history and rotary tables as KV
    /// inputs. Only accepted rows of the staged roots may persist.
    pub fn indexed_window<const ROWS: usize>(
        &self,
        past: usize,
        dtype: proxima_numeric::DType,
        index_dtype: proxima_numeric::DType,
        stage: impl FnMut(u32, proxima_tensor::spec::IndexUpdates<ROWS>),
    ) -> Result<ForwardProgram, InteropError> {
        self.indexed_with_ports(past, false, false, dtype, index_dtype, |_, _| {}, stage)
    }

    pub(crate) fn indexed_with_ports<const ROWS: usize>(
        &self,
        past: usize,
        verify: bool,
        recent: bool,
        dtype: proxima_numeric::DType,
        index_dtype: proxima_numeric::DType,
        mut ports: impl FnMut(u32, IndexPorts),
        stage: impl FnMut(u32, proxima_tensor::spec::IndexUpdates<ROWS>),
    ) -> Result<ForwardProgram, InteropError> {
        use proxima_tensor::spec::{IndexProjection, PooledIndex, count_constant, input_leaf, slice_rows};
        use proxima_tensor::Extent::Static;

        let index = self.indexer.ok_or(InteropError::InvalidRecurrentConfig {
            reason: "indexed attention requires a checkpoint key pool",
        })?;
        let pool = if recent { index.pool.with_recent_window() } else { index.pool };
        let invalid = || InteropError::InvalidRecurrentConfig {
            reason: "index projection or window exceeds the graph axis range",
        };
        let width = u32::try_from(ROWS).map_err(|_| invalid())?;
        let selects = past.checked_add(ROWS).ok_or_else(invalid)? > pool.dense_limit();
        let complete = u32::try_from(past / pool.width()).map_err(|_| invalid())?;
        let (Some(heads), Some(channels)) = (index.heads, index.channels) else {
            return Err(InteropError::InvalidRecurrentConfig {
                reason: "index projections require head count and key length",
            });
        };
        if heads == 0 || channels == 0 || heads.checked_mul(width).is_none() {
            return Err(invalid());
        }
        let mut descriptor = descriptor_from_architecture(self, (ROWS > 1).then_some(width))?;
        descriptor.last_row_only = !verify;
        let mut common = None;
        let bind = |p: &mut Vec<Op>, layer| {
            let d = Static(channels);
            let one = Static(1);
            let (dimension, epsilon, scale, partner, cosine, signed_sine, cos, sin) =
                *common.get_or_insert_with(|| {
                    let dimension = count_constant(p, channels);
                    let mut leaf = |name, shape, format| input_leaf(p, format, shape, name);
                    (
                        dimension,
                        leaf("attention_index.epsilon", vec![], dtype),
                        leaf("attention_index.scale", vec![], dtype),
                        if ROWS >= pool.width() - past % pool.width()
                            || selects
                        {
                            Some(leaf("attention_index.partner", vec![d], index_dtype))
                        } else {
                            // Only a partial sum is staged. No rotary gather
                            // reads an integer input on this segment.
                            None
                        },
                        leaf("attention_index.key_cos", vec![one, d], dtype),
                        leaf("attention_index.key_sin", vec![one, d], dtype),
                        leaf("attention_index.query_cos", vec![Static(width * heads), d], dtype),
                        leaf("attention_index.query_sin", vec![Static(width * heads), d], dtype),
                    )
                });
            let [k, k_norm, q, q_norm] = self.index_leaves(p, layer, dtype, heads, channels);
            let key = IndexProjection {
                weight: k, gamma: k_norm, dimension, epsilon, partner: partner.unwrap_or(dimension), cosine, signed_sine,
            };
            let query = IndexProjection { weight: q, gamma: q_norm, ..key };
            let mut queries = [query; ROWS];
            for (row, projection) in queries.iter_mut().enumerate() {
                let offset = row as u32 * heads;
                projection.cosine = slice_rows(p, cos, offset, heads)?;
                projection.signed_sine = slice_rows(p, sin, offset, heads)?;
            }
            let mut cache = |name, rows| input_leaf(p, dtype, vec![Static(rows), d], &format!("attention_index.{layer}.{name}"));
            // In the dense region the trunk stages new keys but never
            // consumes completed history. Do not specialize its plan on
            // an unused input whose extent changes at every pool boundary.
            let keys = selects.then(|| cache("keys", complete));
            let partial = (!past.is_multiple_of(pool.width())).then(|| cache("sum", 1));
            ports(layer, IndexPorts {
                common: [epsilon, scale, cosine, signed_sine, cos, sin],
                partner,
                keys,
                sum: partial,
            });
            // The dense branch of hybrid_with_pooled_history only reads
            // key, partial and rotary positions. No key stack is required.
            Ok(PooledIndex { completed: keys.unwrap_or(k), partial, key, queries, scale })
        };
        Ok(proxima_tensor::spec::hybrid_with_pooled_history(&descriptor, pool, past, bind, stage)?)
    }
}
