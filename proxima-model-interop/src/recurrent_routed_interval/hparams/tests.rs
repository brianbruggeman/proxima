use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;

use proxima_gguf::pipe::ParsedGguf;
use proxima_gguf::value::{MetadataArray, MetadataValue as Value};

use crate::bind::metadata_str;
use crate::bind_leaves::{BindCensus, bind_census};
use crate::lowering::step_input_names;
use crate::memory_fit::{MemoryBudget, WeightClassBytes};
use crate::profiles::{BindingProfile, binding_profile, family_profile};
use crate::test_support::{
    hyper_connection_gguf_path, parsed_gguf_header, parsed_header, parsed_header_with_extra_tensors,
};
use proxima_tensor::spec::{FamilyProfile, HyperConnection};

// blk.40 left the trunk: its 30 tensors are claimed as draft-layer tensors now,
// so they no longer count as unclaimed, and layer 40's leaves no longer exist.
// The 40 indexer tensors of the trunk attention layers are claimed under the
// key-selection bound, so they leave unclaimed too.
// The fused recurrent projections claim attn_qkv_gate and ssm_beta_alpha on
// every GDN layer (60 unclaimed fewer) and replace the four split leaves (120
// unbound fewer).
const CENSUS_UNCLAIMED: usize = 250;
const CENSUS_UNBOUND: usize = 81;
const CENSUS_DRAFT: usize = 30;
const CENSUS_BOUNDED: usize = 40;

/// `qwen3.6:35b-a3b`'s KV-relevant header (`ollama /api/show`,
/// 2026-09-29): 40 blocks, `head_count_kv` of 2 on every fourth layer
/// and 0 on the 30 GDN layers, key length 256, `full_attention_interval` 4 and
/// `expert_count` 256. Those two keys are what select this reader: a header
/// carrying neither is read as a uniform dense checkpoint.
#[test]
fn memory_budget_qwen35moe() {
    let parsed = parsed_header(vec![
        (
            "general.architecture",
            Value::String("qwen35moe".to_string()),
        ),
        ("qwen35moe.block_count", Value::U32(40)),
        ("qwen35moe.full_attention_interval", Value::U32(4)),
        ("qwen35moe.expert_count", Value::U32(256)),
        (
            "qwen35moe.attention.head_count_kv",
            Value::Array(MetadataArray::U32(
                (0..40u32)
                    .map(|layer| if (layer + 1) % 4 == 0 { 2 } else { 0 })
                    .collect(),
            )),
        ),
        ("qwen35moe.attention.key_length", Value::U32(256)),
    ]);

    let layers =
        crate::lowering::kv_layers(&parsed).expect("the header carries every key kv_layers reads");
    let budget = MemoryBudget::derive(WeightClassBytes::default(), &layers, 262_144, 0, 0);
    let every_layer = vec![(2u32, 256u32, None); 40];
    let today = MemoryBudget::derive(WeightClassBytes::default(), &every_layer, 262_144, 0, 0);

    assert_eq!(layers.len(), 10, "only layers with head_count_kv != 0");
    assert_eq!(budget.kv_cache_bytes, 10_737_418_240);
    assert_eq!(today.kv_cache_bytes, 42_949_672_960);
}

/// A routed recurrence header's metadata (4 blocks, attention every 4th),
/// small enough to encode.
fn routed_recurrent_metadata() -> Vec<(&'static str, Value)> {
    vec![
        ("general.architecture", Value::String("qwen35moe".to_string())),
        ("qwen35moe.embedding_length", Value::U32(8)),
        ("qwen35moe.block_count", Value::U32(4)),
        ("qwen35moe.full_attention_interval", Value::U32(4)),
        ("qwen35moe.attention.head_count", Value::U32(2)),
        ("qwen35moe.attention.head_count_kv", Value::U32(1)),
        ("qwen35moe.attention.key_length", Value::U32(4)),
        ("qwen35moe.ssm.conv_kernel", Value::U32(4)),
        ("qwen35moe.ssm.state_size", Value::U32(4)),
        ("qwen35moe.ssm.group_count", Value::U32(1)),
        ("qwen35moe.ssm.time_step_rank", Value::U32(2)),
        ("qwen35moe.ssm.inner_size", Value::U32(8)),
        ("qwen35moe.expert_count", Value::U32(4)),
        ("qwen35moe.expert_used_count", Value::U32(2)),
        ("qwen35moe.expert_feed_forward_length", Value::U32(4)),
        ("qwen35moe.expert_shared_feed_forward_length", Value::U32(4)),
    ]
}

/// The fused projection rows of one layer: qkv-and-gate, beta-and-alpha.
fn fused_projection_tensors(layer: u32) -> [(String, u64); 2] {
    [
        (format!("blk.{layer}.attn_qkv_gate.weight"), 4),
        (format!("blk.{layer}.ssm_beta_alpha.weight"), 4),
    ]
}

/// The split projection rows of one layer: qkv, gate, beta, alpha.
fn split_projection_tensors(layer: u32) -> [(String, u64); 4] {
    [
        (format!("blk.{layer}.attn_qkv.weight"), 4),
        (format!("blk.{layer}.attn_gate.weight"), 4),
        (format!("blk.{layer}.ssm_beta.weight"), 4),
        (format!("blk.{layer}.ssm_alpha.weight"), 4),
    ]
}

/// One tensor-directory row per projection leaf: fused for `fused_layers`,
/// split for `split_layers`.
fn projection_tensors(fused_layers: &[u32], split_layers: &[u32]) -> Vec<(String, u64)> {
    fused_layers
        .iter()
        .flat_map(|layer| fused_projection_tensors(*layer))
        .chain(
            split_layers
                .iter()
                .flat_map(|layer| split_projection_tensors(*layer)),
        )
        .collect()
}

/// [`parsed_header_with_extra_tensors`] over `metadata`, `projections` and
/// `extra`, all as tensor-directory rows.
fn parsed_routed_header(
    metadata: Vec<(&'static str, Value)>,
    projections: &[(String, u64)],
    extra: &[(&str, u64)],
) -> ParsedGguf {
    let mut tensors: Vec<(&str, u64)> = projections
        .iter()
        .map(|(name, length)| (name.as_str(), *length))
        .collect();
    tensors.extend_from_slice(extra);
    parsed_header_with_extra_tensors(metadata, 8, 16, &tensors)
}

/// The recurrence header; `reorder` is the `ssm.v_head_reordered` key the
/// converter may or may not write.
fn routed_recurrent_header(reorder: Option<bool>) -> ParsedGguf {
    let mut metadata = routed_recurrent_metadata();
    if let Some(value) = reorder {
        metadata.push(("qwen35moe.ssm.v_head_reordered", Value::Bool(value)));
    }
    parsed_routed_header(metadata, &projection_tensors(&[], &[0, 1, 2, 3]), &[])
}

/// The recurrence header plus a draft-layer count, and `blk.3.attn_q.weight`
/// so the last block declares itself attention through its tensor directory.
fn routed_recurrent_header_with_draft(nextn: Option<u32>) -> ParsedGguf {
    let mut metadata = routed_recurrent_metadata();
    if let Some(value) = nextn {
        metadata.push(("qwen35moe.nextn_predict_layers", Value::U32(value)));
    }
    parsed_routed_header(
        metadata,
        &projection_tensors(&[], &[0, 1, 2]),
        &[("blk.3.attn_q.weight", 16)],
    )
}

fn routed_descriptor(parsed: &ParsedGguf) -> proxima_tensor::spec::ModelDescriptor {
    let profile = family_profile("qwen35moe").expect("the family row exists");
    let hparams = super::hparams_with_profile(parsed, profile).expect("the header reads");
    crate::recurrent_routed_interval::descriptor_from_architecture(&hparams, None)
        .expect("the descriptor builds")
}

#[test]
fn draft_layers_stay_out_of_the_trunk() {
    let parsed = routed_recurrent_header_with_draft(Some(1));
    let descriptor = routed_descriptor(&parsed);
    assert_eq!(descriptor.layers.len(), 3);
}

#[test]
fn a_header_without_draft_layers_keeps_its_count() {
    let parsed = routed_recurrent_header_with_draft(None);
    let descriptor = routed_descriptor(&parsed);
    assert_eq!(descriptor.layers.len(), 4);
}

#[test]
fn a_draft_count_at_or_above_the_block_count_is_refused() {
    let parsed = routed_recurrent_header_with_draft(Some(5));
    let profile = family_profile("qwen35moe").expect("the family row exists");
    let error = super::hparams_with_profile(&parsed, profile)
        .expect_err("5 draft layers over 4 blocks leaves no trunk");
    let message = error.to_string();
    assert!(message.contains("nextn_predict_layers"), "{message}");
    assert!(message.contains('5'), "{message}");
    assert!(message.contains('4'), "{message}");
}

/// The recurrence header plus a pooled-indexer `top_k` and `compress_ratios`,
/// the two keys the key-selection bound derives from.
fn routed_recurrent_header_with_indexer(top_k: Option<u32>, ratios: &[i32]) -> ParsedGguf {
    let mut metadata = routed_recurrent_metadata();
    if let Some(top_k) = top_k {
        metadata.push(("qwen35moe.attention.indexer.top_k", Value::U32(top_k)));
    }
    if !ratios.is_empty() {
        metadata.push((
            "qwen35moe.attention.compress_ratios",
            Value::Array(MetadataArray::I32(ratios.to_vec())),
        ));
    }
    parsed_routed_header(metadata, &projection_tensors(&[], &[0, 1, 2, 3]), &[])
}

fn routed_hparams(parsed: &ParsedGguf) -> super::RecurrentRoutedIntervalHparams {
    let profile = family_profile("qwen35moe").expect("the family row exists");
    super::hparams_with_profile(parsed, profile).expect("the routed header reads")
}

fn routed_hparams_err(parsed: &ParsedGguf) -> crate::error::InteropError {
    let profile = family_profile("qwen35moe").expect("the family row exists");
    super::hparams_with_profile(parsed, profile).expect_err("the header is refused")
}

#[test]
fn an_indexer_top_k_and_one_pool_ratio_bound_selection() {
    let parsed = routed_recurrent_header_with_indexer(Some(8), &[0, 4, 0, 4]);

    let hparams = routed_hparams(&parsed);
    let descriptor = routed_descriptor(&parsed);

    assert_eq!(hparams.selection_bound, Some(11), "top_k 8 + kpool 4 - 1");
    assert_eq!(
        descriptor.selection_bound,
        Some(11),
        "the descriptor carries the header's bound"
    );
}

#[test]
fn two_different_nonzero_pool_ratios_are_refused() {
    let parsed = routed_recurrent_header_with_indexer(Some(8), &[0, 4, 0, 2]);

    let error = routed_hparams_err(&parsed);

    let message = error.to_string();
    assert!(message.contains('4'), "{message}");
    assert!(message.contains('2'), "{message}");
}

#[test]
fn an_indexer_top_k_without_a_pool_ratio_is_refused() {
    let parsed = routed_recurrent_header_with_indexer(Some(8), &[0, 0]);

    let error = routed_hparams_err(&parsed);

    assert!(error.to_string().contains("compress_ratios"), "{error}");
}

#[test]
fn no_indexer_keys_reads_no_selection_bound() {
    let parsed = routed_recurrent_header_with_indexer(None, &[]);

    assert_eq!(routed_hparams(&parsed).selection_bound, None);
}

/// The recurrence header with each GDN layer's projection tensors: fused for
/// `fused_layers`, split for `split_layers`.
fn routed_recurrent_header_with_projections(
    fused_layers: &[u32],
    split_layers: &[u32],
) -> ParsedGguf {
    parsed_routed_header(
        routed_recurrent_metadata(),
        &projection_tensors(fused_layers, split_layers),
        &[],
    )
}

#[test]
fn every_gdn_layer_fused_reads_fused_recurrent_projections() {
    let parsed = routed_recurrent_header_with_projections(&[0, 1, 2, 3], &[]);

    let hparams = routed_hparams(&parsed);

    assert!(hparams.fused_recurrent_projections);
    assert!(routed_descriptor(&parsed).fused_recurrent_projections);
}

#[test]
fn every_gdn_layer_split_reads_split_recurrent_projections() {
    let parsed = routed_recurrent_header_with_projections(&[], &[0, 1, 2, 3]);

    let hparams = routed_hparams(&parsed);

    assert!(!hparams.fused_recurrent_projections);
    assert!(!routed_descriptor(&parsed).fused_recurrent_projections);
}

#[test]
fn a_fused_layer_beside_a_split_layer_is_refused() {
    let parsed = routed_recurrent_header_with_projections(&[0], &[1, 2, 3]);
    let profile = family_profile("qwen35moe").expect("the family row exists");

    let error = super::hparams_with_profile(&parsed, profile)
        .expect_err("a header mixing the two projection forms is refused");

    let message = error.to_string();
    assert!(message.contains("blk.1"), "{message}");
    assert!(message.contains("split"), "{message}");
}

/// The recurrence header plus whichever hyper-connection keys are given.
fn routed_recurrent_header_with_hyper_connection(
    count: Option<u32>,
    rank: Option<u32>,
) -> ParsedGguf {
    let mut metadata = routed_recurrent_metadata();
    if let Some(count) = count {
        metadata.push(("qwen35moe.hyper_connection.count", Value::U32(count)));
    }
    if let Some(rank) = rank {
        metadata.push(("qwen35moe.hyper_connection.low_rank", Value::U32(rank)));
    }
    parsed_routed_header(metadata, &projection_tensors(&[], &[0, 1, 2, 3]), &[])
}

#[test]
fn hyper_connection_count_and_low_rank_read_as_streams_and_rank() {
    let parsed = routed_recurrent_header_with_hyper_connection(Some(4), Some(8));

    assert_eq!(
        routed_hparams(&parsed).hyper_connection,
        Some(HyperConnection {
            streams: 4,
            rank: 8
        })
    );
    assert_eq!(
        routed_descriptor(&parsed).hyper_connection,
        Some(HyperConnection {
            streams: 4,
            rank: 8
        })
    );
}

#[test]
fn a_hyper_connection_count_of_one_is_refused_naming_the_key() {
    let parsed = routed_recurrent_header_with_hyper_connection(Some(1), Some(8));

    let message = routed_hparams_err(&parsed).to_string();

    assert!(message.contains("hyper_connection.count = 1"), "{message}");
}

#[test]
fn a_hyper_connection_count_without_a_low_rank_is_refused() {
    let parsed = routed_recurrent_header_with_hyper_connection(Some(4), None);

    let message = routed_hparams_err(&parsed).to_string();

    assert!(message.contains("hyper_connection.low_rank"), "{message}");
}

#[test]
fn no_hyper_connection_keys_reads_none() {
    let parsed = routed_recurrent_header_with_hyper_connection(None, None);

    assert_eq!(routed_hparams(&parsed).hyper_connection, None);
    assert_eq!(routed_descriptor(&parsed).hyper_connection, None);
}

/// both profile sources: the facts-inferred one when the tensor-less header
/// matches a template, and always the per-family row.
fn qwen35moe_profiles(
    parsed: &proxima_gguf::pipe::ParsedGguf,
) -> Vec<(&'static str, FamilyProfile)> {
    let settings = crate::inferred_profile::ProfileSourceSettings::default();
    let mut profiles = vec![(
        "row",
        crate::profiles::family_profile("qwen35moe").expect("qwen35moe has a row"),
    )];
    // an explicit key that contradicts the facts refuses the inferred profile; the load then serves the row
    if let Ok(Some(inferred)) = crate::inferred_profile::inferred_profile(parsed, "qwen35moe", &settings) {
        profiles.push(("inferred", inferred));
    }
    profiles
}

fn assert_head_order(reorder: Option<bool>, expected: bool) {
    let parsed = routed_recurrent_header(reorder);
    let profiles = qwen35moe_profiles(&parsed);
    assert!(!profiles.is_empty(), "at least the row profile is read");
    for (source, profile) in profiles {
        let hparams = super::hparams_with_profile(&parsed, profile).expect("header reads");
        let descriptor = crate::recurrent_routed_interval::descriptor_from_architecture(&hparams, None)
            .expect("descriptor builds");
        assert_eq!(hparams.v_head_reordered, expected, "{source} v_head_reordered");
        assert_eq!(descriptor.ssm_out_head_major, expected, "{source} ssm_out_head_major");
    }
}

#[test]
fn qwen35moe_header_without_v_head_key_reads_tiled_value_heads_for_both_profile_sources() {
    assert_head_order(None, true);
}

#[test]
fn qwen35moe_header_with_v_head_reordered_false_keeps_ssm_out_grouped() {
    assert_head_order(Some(false), false);
}

#[test]
fn qwen35moe_header_with_v_head_reordered_true_makes_ssm_out_head_major() {
    assert_head_order(Some(true), true);
}

fn routed_census(parsed: &ParsedGguf, binding: &BindingProfile) -> BindCensus {
    let profile = family_profile("qwen35moe").expect("the family row exists");
    let hparams = super::hparams_with_profile(parsed, profile).expect("the routed header reads");
    let mut descriptor =
        crate::recurrent_routed_interval::descriptor_from_architecture(&hparams, None)
            .expect("the routed descriptor builds");
    // the census measures leaf binding; the stream-mixing lowering is a later card
    descriptor.hyper_connection = None;
    let forward =
        proxima_tensor::spec::build_forward(&descriptor).expect("the routed forward builds");
    bind_census(
        parsed,
        &forward.program,
        binding,
        &step_input_names(&descriptor, &forward.program),
        descriptor.block_count,
        descriptor.selection_bound,
    )
}

fn folded_suffix(name: &str) -> String {
    match name
        .strip_prefix("blk.")
        .and_then(|rest| rest.split_once('.'))
    {
        Some((_layer, suffix)) => format!("blk.N.{suffix}"),
        None => name.to_string(),
    }
}

fn folded_counts(label: &str, names: &[String]) -> Vec<String> {
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for name in names {
        *counts.entry(folded_suffix(name)).or_default() += 1;
    }
    counts
        .into_iter()
        .map(|(suffix, count)| format!("{label} {suffix} {count}"))
        .collect()
}

#[test]
#[ignore = "needs PROXIMA_HYPER_CONNECTION_GGUF"]
fn a_hyper_connection_header_bind_census_is_measured() {
    let parsed = parsed_gguf_header(&hyper_connection_gguf_path());
    let architecture =
        metadata_str(&parsed, "general.architecture").expect("the header names its architecture");
    let binding = binding_profile(architecture).expect("the binding profile parses");
    let census = routed_census(&parsed, &binding);
    let mut lines = vec![format!(
        "CENSUS unclaimed={} unbound={} draft={} bounded={}",
        census.unclaimed_tensors.len(),
        census.unbound_leaves.len(),
        census.draft_layer_tensors.len(),
        census.bounded_selection_tensors.len()
    )];
    lines.extend(folded_counts("UNCLAIMED", &census.unclaimed_tensors));
    lines.extend(folded_counts("UNBOUND", &census.unbound_leaves));
    lines.extend(folded_counts("DRAFT", &census.draft_layer_tensors));
    lines.extend(folded_counts("BOUNDED", &census.bounded_selection_tensors));
    assert_eq!(
        (
            census.unclaimed_tensors.len(),
            census.unbound_leaves.len(),
            census.draft_layer_tensors.len(),
            census.bounded_selection_tensors.len()
        ),
        (
            CENSUS_UNCLAIMED,
            CENSUS_UNBOUND,
            CENSUS_DRAFT,
            CENSUS_BOUNDED
        ),
        "{}",
        lines.join("\n")
    );
    let profile = family_profile("qwen35moe").expect("the family row exists");
    let hparams = super::hparams_with_profile(&parsed, profile).expect("the routed header reads");
    assert_eq!(
        hparams.selection_bound,
        Some(2051),
        "top_k 2048 + kpool 4 - 1"
    );
    let layers = hparams.layer_kinds;
    assert_eq!(layers.len(), 40);
    assert_eq!(layers[39], super::LayerKind::Attention);
}

/// The real header states 4 streams at rank 256, and its `blk.0.hc_attn_up`
/// columns are `4 * embedding`, so the reader accepts it; `build_forward`
/// then refuses the descriptor by name because no engine lowers streams yet.
#[test]
#[ignore = "needs PROXIMA_HYPER_CONNECTION_GGUF"]
fn a_hyper_connection_header_reads_streams_and_build_refuses_them() {
    let parsed = parsed_gguf_header(&hyper_connection_gguf_path());

    assert_eq!(
        routed_hparams(&parsed).hyper_connection,
        Some(HyperConnection {
            streams: 4,
            rank: 256
        })
    );
    let error = proxima_tensor::spec::build_forward(&routed_descriptor(&parsed))
        .expect_err("no engine lowers hyper-connection streams yet");
    assert!(error.to_string().contains("hyper-connection"), "{error}");
}

/// Every block of the routed recurrence header reads as a GDN layer: it
/// carries no attention tensors, so each block carries the dt bias.
const GDN_DT_BIAS_TENSORS: [(&str, u64); 4] = [
    ("blk.0.ssm_dt.bias", 2),
    ("blk.1.ssm_dt.bias", 2),
    ("blk.2.ssm_dt.bias", 2),
    ("blk.3.ssm_dt.bias", 2),
];

#[test]
fn a_recurrent_dt_bias_tensor_binds_without_a_rename() {
    let parsed = parsed_routed_header(
        routed_recurrent_metadata(),
        &projection_tensors(&[], &[0, 1, 2, 3]),
        &GDN_DT_BIAS_TENSORS,
    );
    let census = routed_census(&parsed, &BindingProfile::default());
    for name in census
        .unclaimed_tensors
        .iter()
        .chain(&census.unbound_leaves)
    {
        assert!(!name.contains("ssm_dt"), "{name}");
    }
}
