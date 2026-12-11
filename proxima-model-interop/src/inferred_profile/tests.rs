use std::fs;

use proxima_gguf::value::MetadataValue;
use proxima_tensor::spec::{Activation, RopeLayout};

use super::{ProfileSourceSettings, inferred_profile, resolved_profile};
use crate::error::InteropError;
use crate::families::FactsError;
use crate::profiles::family_profile;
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

#[test]
#[ignore = "requires a real, local checkpoint GGUF; set PROXIMA_HYPER_CONNECTION_GGUF"]
fn a_hyper_connection_checkpoint_with_no_row_reports_its_open_fields() {
    let path = hyper_connection_gguf_path();
    require_fixture(&path, Some("PROXIMA_HYPER_CONNECTION_GGUF"));
    let parsed = parsed_gguf_header(&path);
    let directory = tempfile::tempdir().expect("empty arch config directory");
    let directory_text = directory.path().to_str().expect("tempdir path is utf-8");

    temp_env::with_vars(
        [
            ("PROXIMA_FAMILY_PROFILE_INFERRED", None),
            ("PROXIMA_FAMILY_PROFILE_FACTS_FILE", None),
            ("PROXIMA_ARCH_CONFIG_DIR", Some(directory_text)),
        ],
        || match resolved_profile(&parsed, "qwen4exp") {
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
        },
    );
}

#[test]
fn a_sectioned_architecture_whose_facts_leave_a_field_open_and_no_row_reports_it() {
    let architecture = "gemma3";
    let metadata = vec![(
        "general.architecture",
        MetadataValue::String(architecture.to_string()),
    )];
    let parsed = parsed_header_with_extra_tensors(
        metadata,
        4,
        4,
        &[("blk.0.attn_q.weight", 1), ("blk.0.ffn_gate_inp.weight", 1)],
    );
    let directory = tempfile::tempdir().expect("empty arch config directory");
    let directory_text = directory.path().to_str().expect("tempdir path is utf-8");

    temp_env::with_vars(
        [
            ("PROXIMA_FAMILY_PROFILE_INFERRED", None),
            ("PROXIMA_FAMILY_PROFILE_FACTS_FILE", None),
            ("PROXIMA_ARCH_CONFIG_DIR", Some(directory_text)),
        ],
        || match resolved_profile(&parsed, architecture) {
            Err(InteropError::FamilyFacts(FactsError::Unresolved {
                architecture,
                fields,
            })) => {
                assert_eq!(architecture, "gemma3");
                assert_eq!(fields, "routed_gating");
            }
            other => panic!("expected the Unresolved facts refusal, got {other:?}"),
        },
    );
}

#[test]
fn an_architecture_with_no_section_and_an_arch_config_row_serves_the_row() {
    let architecture = "routed_shape";
    let metadata = vec![(
        "general.architecture",
        MetadataValue::String(architecture.to_string()),
    )];
    let parsed = parsed_header_with_extra_tensors(
        metadata,
        4,
        4,
        &[("blk.0.attn_q.weight", 1), ("blk.0.ffn_gate_inp.weight", 1)],
    );
    let directory = tempfile::tempdir().expect("arch config directory");
    fs::write(
        directory.path().join(format!("{architecture}.toml")),
        "rope_layout = \"adjacent\"\nffn_activation = \"Silu\"\nvalue_norm = false\n",
    )
    .expect("arch config file must write");
    let directory_text = directory.path().to_str().expect("tempdir path is utf-8");

    temp_env::with_vars(
        [
            ("PROXIMA_FAMILY_PROFILE_INFERRED", None),
            ("PROXIMA_FAMILY_PROFILE_FACTS_FILE", None),
            ("PROXIMA_ARCH_CONFIG_DIR", Some(directory_text)),
        ],
        || {
            let inferred =
                inferred_profile(&parsed, architecture, &ProfileSourceSettings::default());
            assert!(
                matches!(
                    inferred,
                    Err(InteropError::FamilyFacts(FactsError::Unresolved { .. }))
                ),
                "expected the Unresolved facts refusal, got {inferred:?}"
            );
            match resolved_profile(&parsed, architecture) {
                Ok(profile) => {
                    assert_eq!(profile.rope_layout, RopeLayout::Adjacent);
                    assert_eq!(profile.ffn.activation, Activation::Silu);
                }
                other => panic!("expected the arch config row profile, got {other:?}"),
            }
        },
    );
}

#[test]
fn a_family_with_a_row_whose_facts_leave_a_field_open_serves_its_row() {
    let architecture = "granitemoe";
    let metadata = vec![(
        "general.architecture",
        MetadataValue::String(architecture.to_string()),
    )];
    let parsed = parsed_header_with_extra_tensors(
        metadata,
        4,
        4,
        &[("blk.0.attn_q.weight", 1), ("blk.0.ffn_gate_inp.weight", 1)],
    );
    let directory = tempfile::tempdir().expect("empty arch config directory");
    let directory_text = directory.path().to_str().expect("tempdir path is utf-8");

    temp_env::with_vars(
        [
            ("PROXIMA_FAMILY_PROFILE_INFERRED", None),
            ("PROXIMA_FAMILY_PROFILE_FACTS_FILE", None),
            ("PROXIMA_ARCH_CONFIG_DIR", Some(directory_text)),
        ],
        || {
            let inferred =
                inferred_profile(&parsed, architecture, &ProfileSourceSettings::default());
            assert!(
                matches!(
                    inferred,
                    Err(InteropError::FamilyFacts(FactsError::Unresolved { .. }))
                ),
                "expected the Unresolved facts refusal, got {inferred:?}"
            );
            match resolved_profile(&parsed, architecture) {
                Ok(profile) => {
                    let expected = family_profile("granitemoe").expect("embedded row must parse");
                    assert_eq!(profile, expected);
                }
                other => panic!("expected the embedded row profile, got {other:?}"),
            }
        },
    );
}

#[test]
fn a_name_that_is_not_a_plain_file_stem_is_refused_as_before() {
    let architecture = "routed/shape";
    let metadata = vec![(
        "general.architecture",
        MetadataValue::String(architecture.to_string()),
    )];
    let parsed = parsed_header_with_extra_tensors(
        metadata,
        4,
        4,
        &[("blk.0.attn_q.weight", 1), ("blk.0.ffn_gate_inp.weight", 1)],
    );
    let directory = tempfile::tempdir().expect("empty arch config directory");
    let directory_text = directory.path().to_str().expect("tempdir path is utf-8");

    temp_env::with_vars(
        [
            ("PROXIMA_FAMILY_PROFILE_INFERRED", None),
            ("PROXIMA_FAMILY_PROFILE_FACTS_FILE", None),
            ("PROXIMA_ARCH_CONFIG_DIR", Some(directory_text)),
        ],
        || {
            let inferred =
                inferred_profile(&parsed, architecture, &ProfileSourceSettings::default());
            assert!(
                matches!(
                    inferred,
                    Err(InteropError::FamilyFacts(FactsError::Unresolved { .. }))
                ),
                "expected the Unresolved facts refusal, got {inferred:?}"
            );
            match resolved_profile(&parsed, architecture) {
                Err(InteropError::InvalidFamilyProfile { .. }) => {}
                other => panic!("expected InvalidFamilyProfile, got {other:?}"),
            }
        },
    );
}
