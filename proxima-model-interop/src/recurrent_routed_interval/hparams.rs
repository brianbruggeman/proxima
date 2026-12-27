use alloc::format;
use alloc::vec::Vec;

use proxima_gguf::pipe::ParsedGguf;
use proxima_gguf::value::{MetadataArray, MetadataValue};
use proxima_tensor::spec::{FamilyProfile, HyperConnection, KeyPool, NgramStage};

use crate::bind::{
    find_tensor, metadata_f32_optional, metadata_str, metadata_u32, metadata_u32_optional_or,
};
use crate::error::InteropError;
use crate::generate::hashed_ngram_rows::{HashedNgramRows, ple_key};
use crate::inferred_profile::resolved_profile;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    Gdn,
    Attention,
}

impl LayerKind {
    #[must_use]
    pub fn from_kv_heads(kv_heads: u32) -> Self {
        if kv_heads == 0 {
            Self::Gdn
        } else {
            Self::Attention
        }
    }

    #[must_use]
    pub fn from_interval(layer: u32, interval: u32) -> Self {
        if interval != 0 && (layer + 1).is_multiple_of(interval) {
            Self::Attention
        } else {
            Self::Gdn
        }
    }
}

/// Geometry retained at detection. Older headers can state the dense
/// limit without providing enough information to build projections.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndexGeometry {
    /// Token budget and number of rows per complete key.
    pub pool: KeyPool,
    /// Number of independent query heads.
    pub heads: Option<u32>,
    /// Channels in each query head and the shared key.
    pub channels: Option<u32>,
}

impl RecurrentRoutedIntervalHparams {
    /// Last visible length with no dropped cache rows.
    pub fn selection_bound(&self) -> Option<usize> {
        self.indexer.map(|index| index.pool.dense_limit())
    }
}

#[derive(Debug, Clone)]
pub struct RecurrentRoutedIntervalHparams {
    /// `general.architecture` as the file declares it, the key the family and binding profiles resolve through.
    pub family: String,
    /// The family profile resolved once for this load.
    pub profile: FamilyProfile,
    pub vocab: u32,
    pub embedding: u32,
    pub query_heads: u32,
    pub kv_heads_by_layer: Vec<u32>,
    pub attn_head_dim: u32,
    pub rope_dims: u32,
    pub rope_dimension_sections: Vec<u32>,
    pub rope_mrope_interleaved: bool,
    pub block_count: u32,
    pub full_attention_interval: u32,
    pub rope_freq_base: f32,
    pub rms_epsilon: f32,
    pub ssm_conv_kernel: u32,
    pub ssm_state_size: u32,
    pub ssm_group_count: u32,
    pub ssm_time_step_rank: u32,
    pub ssm_inner_size: u32,
    pub v_head_reordered: bool,
    /// Physical output order can differ from the recurrent input order.
    pub ssm_out_head_major: bool,
    /// Signed rotation width of the routed weights, zero for plain rows.
    pub routed_hadamard_block: u32,
    pub shared_gate_up_basis: bool,
    pub expert_count: u32,
    pub expert_used_count: u32,
    pub expert_feed_forward: u32,
    pub expert_shared_feed_forward: u32,
    pub layer_kinds: Vec<LayerKind>,
    /// Retain both the selection budget and the pool width for lowering.
    /// The dense attention limit alone cannot recover either value.
    pub indexer: Option<IndexGeometry>,
    /// Whether every GDN layer stores its projections fused: one
    /// `attn_qkv_gate` (q/k/v then gate) and one `ssm_beta_alpha` (beta then
    /// alpha) instead of four separate leaves.
    pub fused_recurrent_projections: bool,
    /// `{family}.hyper_connection.count` and `.low_rank` as one value; `None`
    /// when the header states neither. `Some` means the residual is carried as
    /// parallel streams no engine lowers yet.
    pub hyper_connection: Option<HyperConnection>,
    /// `{family}.ple.*` as one value; `None` when the header declares no
    /// `ple.ngram_size`. The routed engine lowers it in part 2.
    pub ngram_stage: Option<NgramStage>,
}

fn per_layer_kv(
    parsed: &ParsedGguf,
    key: &str,
    block_count: u32,
) -> Result<Vec<u32>, InteropError> {
    match parsed.metadata_value(key) {
        Some(MetadataValue::U32(value)) => Ok(vec![*value; block_count as usize]),
        Some(MetadataValue::I32(value)) => Ok(vec![*value as u32; block_count as usize]),
        Some(MetadataValue::Array(MetadataArray::U32(values))) => (values.len()
            == block_count as usize)
            .then_some(values.clone())
            .ok_or_else(|| InteropError::MetadataArrayLengthMismatch {
                key: key.to_owned(),
                expected: block_count as usize,
                found: values.len(),
            }),
        Some(MetadataValue::Array(MetadataArray::I32(values))) => (values.len()
            == block_count as usize)
            .then_some(values.iter().map(|value| *value as u32).collect())
            .ok_or_else(|| InteropError::MetadataArrayLengthMismatch {
                key: key.to_owned(),
                expected: block_count as usize,
                found: values.len(),
            }),
        _ => Err(InteropError::MissingMetadataKey {
            key: key.to_owned(),
        }),
    }
}

/// `{family}.nextn_predict_layers` as the draft block count: absent means 0,
/// and a count that leaves no trunk layer is refused rather than run.
fn draft_layer_count(
    parsed: &ParsedGguf,
    key: &str,
    block_count: u32,
) -> Result<u32, InteropError> {
    let draft_layers = metadata_u32_optional_or(parsed, key, 0);
    if draft_layers >= block_count {
        return Err(InteropError::DraftLayersCoverTrunk {
            key: key.to_owned(),
            draft_layers,
            block_count,
        });
    }
    Ok(draft_layers)
}

/// Read the shared nonzero ratio without copying per-layer metadata.
fn pool_ratio(
    parsed: &ParsedGguf,
    prefix: &impl Fn(&str) -> String,
) -> Result<Option<u32>, InteropError> {
    let key = prefix("attention.compress_ratios");
    let mut first = None;
    let mut observe = |value: i64| {
        let ratio = u32::try_from(value).map_err(|_| InteropError::InvalidRecurrentConfig {
            reason: "negative key pool width",
        })?;
        if ratio != 0 {
            let previous = *first.get_or_insert(ratio);
            if previous != ratio {
                return Err(InteropError::ConflictingPoolRatios {
                    key: key.to_owned(),
                    first: previous,
                    second: ratio,
                });
            }
        }
        Ok(())
    };
    match parsed.metadata_value(&key) {
        Some(MetadataValue::U32(value)) => observe(i64::from(*value))?,
        Some(MetadataValue::I32(value)) => observe(i64::from(*value))?,
        Some(MetadataValue::Array(MetadataArray::U32(values))) => {
            values.iter().copied().map(i64::from).try_for_each(observe)?;
        }
        Some(MetadataValue::Array(MetadataArray::I32(values))) => {
            values.iter().copied().map(i64::from).try_for_each(observe)?;
        }
        _ => {}
    }
    Ok(first)
}

/// Read the checkpoint's complete-pool selection policy once.
fn index_geometry(
    parsed: &ParsedGguf,
    prefix: &impl Fn(&str) -> String,
) -> Result<Option<IndexGeometry>, InteropError> {
    let top_key = prefix("attention.indexer.top_k");
    let Some(top_k) = parsed
        .metadata_value(&top_key)
        .and_then(MetadataValue::as_u32)
    else {
        return Ok(None);
    };
    let Some(kpool) = pool_ratio(parsed, prefix)? else {
        return Err(InteropError::IndexerTopKWithoutPoolRatio {
            top_key,
            top_k,
            ratios_key: prefix("attention.compress_ratios"),
        });
    };
    let pool = proxima_tensor::spec::KeyPool::new(top_k as usize, kpool as usize)
        .ok_or(InteropError::InvalidRecurrentConfig {
            reason: "key pool width must exceed one and divide a positive indexer budget",
        })?;
    let dimension = |key| parsed.metadata_value(&prefix(key)).and_then(MetadataValue::as_u32);
    Ok(Some(IndexGeometry {
        pool,
        heads: dimension("attention.indexer.head_count"),
        channels: dimension("attention.indexer.key_length"),
    }))
}

/// The recurrent projection form `layer` declares: `Some(true)` fused,
/// `Some(false)` split, `None` when it holds both forms or neither.
fn recurrent_projection_form(parsed: &ParsedGguf, layer: usize) -> Option<bool> {
    let holds = |name: &str| find_tensor(parsed, &format!("blk.{layer}.{name}.weight")).is_ok();
    let fused = ["attn_qkv_gate", "ssm_beta_alpha"]
        .iter()
        .all(|name| holds(name));
    let split = ["attn_qkv", "attn_gate", "ssm_beta", "ssm_alpha"]
        .iter()
        .all(|name| holds(name));
    match (fused, split) {
        (true, false) => Some(true),
        (false, true) => Some(false),
        _ => None,
    }
}

fn projection_form(fused: bool) -> &'static str {
    if fused { "fused" } else { "split" }
}

/// The refusal for a layer holding both projection forms or neither.
fn no_single_projection_form(layer: usize) -> InteropError {
    InteropError::UnsupportedServingConfig(format!(
        "blk.{layer} must hold either the fused recurrent projections (attn_qkv_gate, ssm_beta_alpha) or the split set (attn_qkv, attn_gate, ssm_beta, ssm_alpha), not both or neither"
    ))
}

/// The refusal for `layer`, holding `form`, beside `first`, holding the other.
fn disagreeing_projection_forms(layer: usize, form: bool, first: usize) -> InteropError {
    InteropError::UnsupportedServingConfig(format!(
        "blk.{layer} holds the {} recurrent projections but blk.{first} holds the {}: every GDN layer must agree",
        projection_form(form),
        projection_form(!form),
    ))
}

/// Adds `layer`'s form to `declared`, refusing a layer that disagrees with
/// the first one.
fn declare_projection_form(
    parsed: &ParsedGguf,
    layer: usize,
    declared: Option<(bool, usize)>,
) -> Result<Option<(bool, usize)>, InteropError> {
    let form =
        recurrent_projection_form(parsed, layer).ok_or_else(|| no_single_projection_form(layer))?;
    match declared {
        Some((expected, first)) if expected != form => {
            Err(disagreeing_projection_forms(layer, form, first))
        }
        Some(_) => Ok(declared),
        None => Ok(Some((form, layer))),
    }
}

/// Whether every GDN layer stores its projections fused. A layer holding both
/// forms or neither, or two layers disagreeing, is refused: the engine
/// declares one form for all of them.
fn fused_recurrent_projections(
    parsed: &ParsedGguf,
    layer_kinds: &[LayerKind],
) -> Result<bool, InteropError> {
    let mut declared: Option<(bool, usize)> = None;
    for (layer, kind) in layer_kinds.iter().enumerate() {
        if *kind == LayerKind::Gdn {
            declared = declare_projection_form(parsed, layer, declared)?;
        }
    }
    Ok(declared.is_some_and(|(fused, _)| fused))
}

/// One hyper-connection key: absent is `None`, and a present value that is not
/// an unsigned integer is refused instead of read as one.
fn hyper_connection_value(parsed: &ParsedGguf, key: &str) -> Result<Option<u32>, InteropError> {
    match parsed.metadata_value(key) {
        Some(value) => value.as_u32().map(Some).ok_or_else(|| {
            InteropError::UnsupportedServingConfig(format!("{key} must be an unsigned integer"))
        }),
        None => Ok(None),
    }
}

/// `blk.0.hc_attn_up.weight`, when the header states it, holds
/// `count * embedding` columns: the second ggml axis is the stream-major width
/// the builders declare (`hyper_connection_layout_tests::REAL_HEADER`). A
/// mismatch means the descriptor's stream count and the weights disagree.
fn cross_check_hc_attn_up(
    parsed: &ParsedGguf,
    count: u32,
    embedding: u32,
) -> Result<(), InteropError> {
    const NAME: &str = "blk.0.hc_attn_up.weight";
    let Ok(tensor) = find_tensor(parsed, NAME) else {
        return Ok(());
    };
    let expected = u64::from(count) * u64::from(embedding);
    let columns = tensor.dims.get(1).copied().unwrap_or_default();
    if columns != expected {
        return Err(InteropError::UnsupportedServingConfig(format!(
            "{NAME} dims {:?} do not hold {expected} columns ({count} streams of {embedding})",
            tensor.dims
        )));
    }
    Ok(())
}

/// The two optional hyper-connection values as one pair: both absent is `None`,
/// and one without the other names the missing key.
fn pair_hyper_connection(
    count: Option<u32>,
    count_key: &str,
    rank: Option<u32>,
    rank_key: &str,
) -> Result<Option<(u32, u32)>, InteropError> {
    match (count, rank) {
        (None, None) => Ok(None),
        (Some(count), Some(rank)) => Ok(Some((count, rank))),
        (Some(_), None) => Err(InteropError::MissingMetadataKey {
            key: rank_key.to_owned(),
        }),
        (None, Some(_)) => Err(InteropError::MissingMetadataKey {
            key: count_key.to_owned(),
        }),
    }
}

/// A hyper connection needs more than one stream and a nonzero low rank.
fn validate_hyper_connection(
    count: u32,
    count_key: &str,
    rank: u32,
    rank_key: &str,
) -> Result<(), InteropError> {
    if count <= 1 {
        return Err(InteropError::UnsupportedServingConfig(format!(
            "{count_key} = {count}: a hyper connection needs more than one stream"
        )));
    }
    if rank == 0 {
        return Err(InteropError::UnsupportedServingConfig(format!(
            "{rank_key} = 0: a hyper connection needs a nonzero low rank"
        )));
    }
    Ok(())
}

/// `{family}.hyper_connection.count` and `.low_rank` as one value: both absent
/// is `None`, one without the other names the missing key, and a count <= 1 or
/// a rank of 0 is refused as the incumbent does.
fn hyper_connection(
    parsed: &ParsedGguf,
    prefix: &impl Fn(&str) -> String,
    embedding: u32,
) -> Result<Option<HyperConnection>, InteropError> {
    let count_key = prefix("hyper_connection.count");
    let rank_key = prefix("hyper_connection.low_rank");
    let count = hyper_connection_value(parsed, &count_key)?;
    let rank = hyper_connection_value(parsed, &rank_key)?;
    let Some((count, rank)) = pair_hyper_connection(count, &count_key, rank, &rank_key)? else {
        return Ok(None);
    };
    validate_hyper_connection(count, &count_key, rank, &rank_key)?;
    cross_check_hc_attn_up(parsed, count, embedding)?;
    Ok(Some(HyperConnection {
        streams: count as usize,
        rank: rank as usize,
    }))
}

/// `{family}.ple.layers` as layer indices; a negative index is refused.
fn ngram_stage_layers(parsed: &ParsedGguf, key: &str) -> Result<Vec<u32>, InteropError> {
    match parsed.metadata_value(key) {
        Some(MetadataValue::Array(MetadataArray::I32(values))) => values
            .iter()
            .map(|value| {
                u32::try_from(*value).map_err(|_| {
                    InteropError::UnsupportedServingConfig(format!(
                        "{key} = {value}: a layer index must be nonnegative"
                    ))
                })
            })
            .collect(),
        Some(MetadataValue::Array(MetadataArray::U32(values))) => Ok(values.clone()),
        _ => Err(InteropError::MissingMetadataKey {
            key: key.to_owned(),
        }),
    }
}

/// Every stage layer is below `block_count` and recurrent: the stage's conv
/// history lives in that layer's recurrent cache row, as the oracle requires.
fn validate_ngram_layers(
    layers: &[u32],
    block_count: u32,
    layer_kinds: &[LayerKind],
    key: &str,
) -> Result<(), InteropError> {
    for layer in layers {
        if *layer >= block_count {
            return Err(InteropError::UnsupportedServingConfig(format!(
                "{key} = {layer}: the layer is at or past block_count {block_count}"
            )));
        }
        if layer_kinds.get(*layer as usize) != Some(&LayerKind::Gdn) {
            return Err(InteropError::UnsupportedServingConfig(format!(
                "{key} = {layer}: the stage's conv history is a recurrent cache row, and this is an attention layer"
            )));
        }
    }
    Ok(())
}

/// `per_layer_token_embd.weight`'s ggml dim 0 is one per-layer row's width,
/// and dim 1 the hashed table's row count: the gather picks `heads` rows per
/// position, so the width key must agree and every row the producer can emit
/// must be a table row.
fn cross_check_ngram_table(
    parsed: &ParsedGguf,
    width: u32,
    row_bound: u64,
    key: &str,
) -> Result<u64, InteropError> {
    const NAME: &str = "per_layer_token_embd.weight";
    let tensor = find_tensor(parsed, NAME)?;
    let row = tensor.dims.first().copied().unwrap_or_default();
    if row != u64::from(width) {
        return Err(InteropError::UnsupportedServingConfig(format!(
            "{NAME} dims {:?} do not hold rows of {width} ({key} = {width})",
            tensor.dims
        )));
    }
    ngram_table_rows(NAME, &tensor.dims, row_bound)
}

/// The hashed table's row count (`per_layer_token_embd.weight`'s ggml dim 1),
/// refused when it cannot hold every row the producer can emit.
fn ngram_table_rows(name: &str, dims: &[u64], row_bound: u64) -> Result<u64, InteropError> {
    let table_rows = dims.get(1).copied().unwrap_or_default();
    if table_rows < row_bound {
        return Err(InteropError::UnsupportedServingConfig(format!(
            "{name} has {table_rows} rows; the row producer emits rows below {row_bound}"
        )));
    }
    Ok(table_rows)
}

/// The stage's declared layers, row width and convolution kernel.
fn ngram_stage_shape(
    parsed: &ParsedGguf,
    family: &str,
) -> Result<(Vec<u32>, u32, u32), InteropError> {
    let layers = ngram_stage_layers(parsed, &ple_key(family, "layers"))?;
    let width = metadata_u32(
        parsed,
        &format!("{family}.embedding_length_per_layer_input"),
    )?;
    let conv_kernel = metadata_u32(parsed, &ple_key(family, "conv_kernel"))?;
    Ok((layers, width, conv_kernel))
}

/// The stage's declared shape as the descriptor value: `heads` and the
/// dilation come from the row producer's own n-gram reads.
fn ngram_stage_value(
    hashed: &HashedNgramRows,
    layers: Vec<u32>,
    width: u32,
    table_rows: u64,
    conv_kernel: u32,
) -> NgramStage {
    NgramStage {
        layers,
        heads: (hashed.ngram_size as usize - 1) * hashed.heads_per_ngram as usize,
        width: width as usize,
        table_rows: table_rows as usize,
        conv_kernel,
        dilation: hashed.ngram_size,
    }
}

/// `{family}.ple.*` as one value: `None` when the header declares no
/// `ple.ngram_size`, and every other key read only then.
fn ngram_stage(
    parsed: &ParsedGguf,
    family: &str,
    block_count: u32,
    layer_kinds: &[LayerKind],
) -> Result<Option<NgramStage>, InteropError> {
    let Some(hashed) = HashedNgramRows::from_header(parsed)? else {
        return Ok(None);
    };
    let (layers, width, conv_kernel) = ngram_stage_shape(parsed, family)?;
    let layers_key = ple_key(family, "layers");
    validate_ngram_layers(&layers, block_count, layer_kinds, &layers_key)?;
    let table_key = format!("{family}.embedding_length_per_layer_input");
    let table_rows = cross_check_ngram_table(parsed, width, hashed.row_bound(), &table_key)?;
    let stage = ngram_stage_value(&hashed, layers, width, table_rows, conv_kernel);
    Ok(Some(stage))
}

pub fn from_metadata(parsed: &ParsedGguf) -> Result<RecurrentRoutedIntervalHparams, InteropError> {
    let family = metadata_str(parsed, "general.architecture")?;
    hparams_with_profile(parsed, resolved_profile(parsed, family)?)
}

/// [`from_metadata`] over a profile the caller already resolved.
pub(crate) fn hparams_with_profile(
    parsed: &ParsedGguf,
    profile: FamilyProfile,
) -> Result<RecurrentRoutedIntervalHparams, InteropError> {
    let family = metadata_str(parsed, "general.architecture")?;
    let prefix = |name: &str| format!("{family}.{name}");
    let embedding = metadata_u32(parsed, &prefix("embedding_length"))?;
    let block_count = metadata_u32(parsed, &prefix("block_count"))?;
    let draft_layers = draft_layer_count(parsed, &prefix("nextn_predict_layers"), block_count)?;
    let trunk_count = block_count - draft_layers;
    let interval = metadata_u32(parsed, &prefix("full_attention_interval"))?;
    let mut kv_heads_by_layer =
        per_layer_kv(parsed, &prefix("attention.head_count_kv"), block_count)?;
    kv_heads_by_layer.truncate(trunk_count as usize);
    // The tensor directory is the authoritative layer-kind declaration over
    // the trunk: a draft block is not a trunk layer, and the interval is only
    // a hint even within it.  `attn_q.weight` is present only on attention
    // layers; GDN layers instead carry `attn_qkv.weight`, so this remains
    // correct for future schedules without baking another architecture
    // exception into the parser.
    let layer_kinds: Vec<LayerKind> = (0..trunk_count)
        .map(|layer| {
            let attention_name = format!("blk.{layer}.attn_q.weight");
            if find_tensor(parsed, &attention_name).is_ok() {
                LayerKind::Attention
            } else {
                LayerKind::Gdn
            }
        })
        .collect();
    let v_head_reordered = match parsed.metadata_value(&prefix("ssm.v_head_reordered")) {
        Some(MetadataValue::Bool(value)) => *value,
        None => profile.ssm_v_head_reordered,
        _ => {
            return Err(InteropError::UnsupportedServingConfig(format!(
                "{family}.ssm.v_head_reordered must be bool"
            )));
        }
    };
    let rope_dimension_sections = match parsed.metadata_value(&prefix("rope.dimension_sections")) {
        Some(MetadataValue::Array(MetadataArray::I32(values))) => {
            values.iter().map(|value| *value as u32).collect()
        }
        Some(MetadataValue::Array(MetadataArray::U32(values))) => values.clone(),
        _ => Vec::new(),
    };
    let rope_mrope_interleaved = matches!(
        parsed.metadata_value(&prefix("rope.mrope_interleaved")),
        Some(MetadataValue::Bool(true))
    );
    let indexer = index_geometry(parsed, &prefix)?;
    let recurrent_projections_fused = fused_recurrent_projections(parsed, &layer_kinds)?;
    let hyper_connection = hyper_connection(parsed, &prefix, embedding)?;
    let ngram_stage = ngram_stage(parsed, family, trunk_count, &layer_kinds)?;
    Ok(RecurrentRoutedIntervalHparams {
        family: family.to_owned(),
        profile,
        vocab: crate::bind::vocab_from_token_embedding(parsed, embedding)?,
        embedding,
        query_heads: metadata_u32(parsed, &prefix("attention.head_count"))?,
        kv_heads_by_layer,
        attn_head_dim: metadata_u32(parsed, &prefix("attention.key_length"))?,
        rope_dims: metadata_u32_optional_or(
            parsed,
            &prefix("rope.dimension_count"),
            metadata_u32(parsed, &prefix("attention.key_length"))?,
        ),
        rope_dimension_sections,
        rope_mrope_interleaved,
        block_count: trunk_count,
        full_attention_interval: interval,
        rope_freq_base: metadata_f32_optional(
            parsed,
            &prefix("rope.freq_base"),
            proxima_tensor::sized::ROPE_FREQ_BASE_DEFAULT,
        ),
        rms_epsilon: metadata_f32_optional(
            parsed,
            &prefix("attention.layer_norm_rms_epsilon"),
            1e-6,
        ),
        ssm_conv_kernel: metadata_u32(parsed, &prefix("ssm.conv_kernel"))?,
        ssm_state_size: metadata_u32(parsed, &prefix("ssm.state_size"))?,
        ssm_group_count: metadata_u32(parsed, &prefix("ssm.group_count"))?,
        ssm_time_step_rank: metadata_u32(parsed, &prefix("ssm.time_step_rank"))?,
        ssm_inner_size: metadata_u32(parsed, &prefix("ssm.inner_size"))?,
        v_head_reordered,
        ssm_out_head_major: v_head_reordered,
        routed_hadamard_block: 0,
        shared_gate_up_basis: false,
        expert_count: metadata_u32(parsed, &prefix("expert_count"))?,
        expert_used_count: metadata_u32(parsed, &prefix("expert_used_count"))?,
        expert_feed_forward: metadata_u32(parsed, &prefix("expert_feed_forward_length"))?,
        expert_shared_feed_forward: metadata_u32(
            parsed,
            &prefix("expert_shared_feed_forward_length"),
        )?,
        layer_kinds,
        indexer,
        fused_recurrent_projections: recurrent_projections_fused,
        hyper_connection,
        ngram_stage,
    })
}

/// One `(kv_heads, attn_head_dim, None)` entry per layer whose
/// `head_count_kv` is nonzero: the GDN layers (`head_count_kv == 0`) keep a
/// recurrent state, not a KV cache, and are charged nothing here.
///
/// # Errors
///
/// [`InteropError::MissingMetadataKey`] or
/// [`InteropError::MetadataArrayLengthMismatch`] from the underlying reads.
pub fn kv_layers_from_metadata(
    parsed: &ParsedGguf,
) -> Result<Vec<(u32, u32, Option<u32>)>, InteropError> {
    let family = metadata_str(parsed, "general.architecture")?;
    let prefix = |name: &str| format!("{family}.{name}");

    let block_count = metadata_u32(parsed, &prefix("block_count"))?;
    let kv_heads_by_layer = per_layer_kv(parsed, &prefix("attention.head_count_kv"), block_count)?;
    let head_dim = metadata_u32(parsed, &prefix("attention.key_length"))?;

    Ok(kv_heads_by_layer
        .into_iter()
        .filter(|&kv_heads| kv_heads != 0)
        .map(|kv_heads| (kv_heads, head_dim, None))
        .collect())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests;
