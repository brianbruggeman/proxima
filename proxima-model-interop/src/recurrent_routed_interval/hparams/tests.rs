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
use proxima_tensor::spec::FamilyProfile;

const CENSUS_UNCLAIMED: usize = 366;
const CENSUS_UNBOUND: usize = 203;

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

/// The recurrence header; `reorder` is the `ssm.v_head_reordered` key the
/// converter may or may not write.
fn routed_recurrent_header(reorder: Option<bool>) -> ParsedGguf {
    let mut metadata = routed_recurrent_metadata();
    if let Some(value) = reorder {
        metadata.push(("qwen35moe.ssm.v_head_reordered", Value::Bool(value)));
    }
    parsed_header_with_extra_tensors(metadata, 8, 16, &[])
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
    let descriptor = crate::recurrent_routed_interval::descriptor_from_architecture(&hparams, None)
        .expect("the routed descriptor builds");
    let forward =
        proxima_tensor::spec::build_forward(&descriptor).expect("the routed forward builds");
    bind_census(
        parsed,
        &forward.program,
        binding,
        &step_input_names(&descriptor, &forward.program),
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
        "CENSUS unclaimed={} unbound={}",
        census.unclaimed_tensors.len(),
        census.unbound_leaves.len()
    )];
    lines.extend(folded_counts("UNCLAIMED", &census.unclaimed_tensors));
    lines.extend(folded_counts("UNBOUND", &census.unbound_leaves));
    assert_eq!(
        (census.unclaimed_tensors.len(), census.unbound_leaves.len()),
        (CENSUS_UNCLAIMED, CENSUS_UNBOUND),
        "{}",
        lines.join("\n")
    );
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
    let parsed =
        parsed_header_with_extra_tensors(routed_recurrent_metadata(), 8, 16, &GDN_DT_BIAS_TENSORS);
    let census = routed_census(&parsed, &BindingProfile::default());
    for name in census
        .unclaimed_tensors
        .iter()
        .chain(&census.unbound_leaves)
    {
        assert!(!name.contains("ssm_dt"), "{name}");
    }
}
