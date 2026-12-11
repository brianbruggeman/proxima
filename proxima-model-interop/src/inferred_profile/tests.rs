use proxima_gguf::value::MetadataValue;

use super::{ProfileSourceSettings, inferred_profile};
use crate::error::InteropError;
use crate::families::FactsError;
use crate::test_support::{
    hyper_connection_gguf_path, parsed_gguf_header, parsed_header_with_extra_tensors,
    require_fixture,
};

#[test]
#[ignore = "requires a real, local checkpoint GGUF; set PROXIMA_HYPER_CONNECTION_GGUF"]
fn hyper_connection_checkpoint_profile_names_its_open_fields() {
    let path = hyper_connection_gguf_path();
    require_fixture(&path, Some("PROXIMA_HYPER_CONNECTION_GGUF"));
    let parsed = parsed_gguf_header(&path);

    match inferred_profile(&parsed, "qwen4exp", &ProfileSourceSettings::default()) {
        Err(InteropError::FamilyFacts(FactsError::Unresolved {
            architecture,
            fields,
        })) => {
            assert_eq!(architecture, "qwen4exp");
            assert_eq!(
                fields,
                "embedding_scale, routed_gating, activation, score_scale_inverse_sqrt_head_dim, value_norm, rope_layout, ssm_v_head_reordered"
            );
        }
        other => panic!("expected the Unresolved facts refusal, got {other:?}"),
    }
}

#[test]
fn a_routed_header_with_no_facts_section_and_an_unknown_gating_code_is_refused() {
    let architecture = "routed_shape";
    let gating_key = format!("{architecture}.expert_gating_func");
    let metadata = vec![
        (
            "general.architecture",
            MetadataValue::String(architecture.to_string()),
        ),
        (gating_key.as_str(), MetadataValue::U32(99)),
    ];
    let parsed = parsed_header_with_extra_tensors(
        metadata,
        4,
        4,
        &[("blk.0.attn_q.weight", 1), ("blk.0.ffn_gate_inp.weight", 1)],
    );

    match inferred_profile(&parsed, architecture, &ProfileSourceSettings::default()) {
        Err(InteropError::InvalidFamilyProfile { message, .. }) => {
            assert!(
                message.contains("expert_gating_func 99"),
                "expected the gating code named, got {message}"
            );
        }
        other => panic!("expected InvalidFamilyProfile, got {other:?}"),
    }
}
