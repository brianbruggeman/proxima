use alloc::string::ToString;
use alloc::vec;

use proxima_gguf::value::{MetadataArray, MetadataValue as Value};

use proxima_tensor::spec::FamilyProfile;
use crate::memory_fit::{MemoryBudget, WeightClassBytes};
use crate::test_support::parsed_header;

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

/// `qwen3.6:35b-a3b`'s recurrence header (40 blocks, interval 4), small
/// enough to encode; `reorder` is the `qwen35moe.ssm.v_head_reordered` key
/// the converter may or may not write.
fn qwen35moe_recurrent_header(reorder: Option<bool>) -> proxima_gguf::pipe::ParsedGguf {
    let mut metadata = vec![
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
    ];
    if let Some(value) = reorder {
        metadata.push(("qwen35moe.ssm.v_head_reordered", Value::Bool(value)));
    }
    crate::test_support::parsed_header_with_extra_tensors(metadata, 8, 16, &[])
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
    let parsed = qwen35moe_recurrent_header(reorder);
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
