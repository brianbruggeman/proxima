// a failed open or parse is the test failure; expect names it
#![allow(clippy::expect_used)]

use std::collections::BTreeSet;
use std::fs::File;

use memmap2::Mmap;
use proxima_gguf::parse_complete;
use serde_json::Value as Json;

use super::*;
use crate::test_support::{hyper_connection_gguf_path, require_fixture};

const ROLE_KEYS: [&str; 22] = [
    "attn_qkv_gate",
    "ssm_beta_alpha",
    "ssm_conv1d",
    "ssm_dt_bias",
    "ssm_norm",
    "ssm_out",
    "indexer_q_proj",
    "indexer_k_proj",
    "indexer_q_norm",
    "indexer_k_norm",
    "ple_conv1d",
    "ple_key",
    "ple_value",
    "ple_norm_conv",
    "ple_norm_key",
    "ple_norm_query",
    "nextn_eh_proj",
    "nextn_enorm",
    "nextn_hnorm",
    "nextn_hc_head_down",
    "nextn_hc_head_norm",
    "nextn_hc_head_up",
];

fn directory_of(path: &str) -> (Vec<TensorShape>, Json) {
    let file = File::open(path).expect("the checkpoint opens");
    let mapping = unsafe { Mmap::map(&file) }.expect("the checkpoint maps");
    let parsed = parse_complete(&mapping).expect("the gguf header and tensor directory parse");
    let tensors = parsed.tensors.iter().map(|tensor| TensorShape {
        name: tensor.name.clone(),
        shape: tensor.dims.to_vec(),
    });
    (tensors.collect(), gguf_config(&parsed))
}

fn unnamed<'name>(dialect: &Dialect, tensors: &'name [TensorShape]) -> BTreeSet<&'name str> {
    let roles = dialect.roles.values().flat_map(|spelling| spelling.all());
    let layered: BTreeSet<&str> = roles
        .chain(dialect.leaves.values())
        .map(String::as_str)
        .collect();
    // whole-model names are not counted: the caller's infer Ok assertion proves each is claimed
    let census = |name: &'name str| {
        let prefix = dialect.layer.render(dialect.layer.claims(name)?);
        match name.strip_prefix(prefix.as_str()) {
            Some(suffix) => (!layered.contains(suffix)).then_some(suffix),
            None => Some(name),
        }
    };
    let names = tensors.iter().map(|tensor| tensor.name.as_str());
    names.filter_map(census).collect()
}

#[test]
#[ignore = "requires a real, local checkpoint GGUF; set PROXIMA_HYPER_CONNECTION_GGUF"]
fn hyper_connection_checkpoint_infers_with_every_tensor_named() {
    let path = hyper_connection_gguf_path();
    require_fixture(&path, Some("PROXIMA_HYPER_CONNECTION_GGUF"));
    let (tensors, config) = directory_of(&path);
    let family = DecoderFamily::builtin().expect("embedded family parses");
    let templates = family.templates().expect("templates expand");
    let sha = CheckpointSha::parse(&"0".repeat(64)).expect("64 hex digits");

    let inferred = infer(&tensors, &config, &templates, sha);

    assert!(inferred.is_ok(), "infer refused: {inferred:?}");
    let inferred = inferred.expect("infer is Ok, asserted above");
    let census = unnamed(&family.dialects["gguf"], &tensors);
    assert_eq!(census, BTreeSet::new());
    for key in ROLE_KEYS {
        assert_eq!(
            inferred.facts.get(key).map(|fact| &fact.value),
            Some(&Value::Flag(true)),
            "{key}"
        );
    }
}
