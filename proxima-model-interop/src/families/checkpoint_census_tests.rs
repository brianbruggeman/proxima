// a failed open or parse is the test failure; expect names it
#![allow(clippy::expect_used)]

use std::collections::BTreeSet;
use std::fs::File;

use memmap2::Mmap;
use proxima_gguf::parse_complete;
use serde_json::Value as Json;

use super::*;
use crate::test_support::{hyper_connection_gguf_path, require_fixture};

const UNNAMED_SUFFIXES: [&str; 22] = [
    "attn_qkv_gate.weight",
    "indexer.k_norm.weight",
    "indexer.k_proj.weight",
    "indexer.q_norm.weight",
    "indexer.q_proj.weight",
    "nextn.eh_proj.weight",
    "nextn.enorm.weight",
    "nextn.hc_head_down.weight",
    "nextn.hc_head_norm.weight",
    "nextn.hc_head_up.weight",
    "nextn.hnorm.weight",
    "ple_conv1d.weight",
    "ple_key.weight",
    "ple_norm_conv.weight",
    "ple_norm_key.weight",
    "ple_norm_query.weight",
    "ple_value.weight",
    "ssm_beta_alpha.weight",
    "ssm_conv1d.weight",
    "ssm_dt.bias",
    "ssm_norm.weight",
    "ssm_out.weight",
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
fn hyper_connection_checkpoint_infers_and_unnamed_suffixes_are_pinned() {
    let path = hyper_connection_gguf_path();
    require_fixture(&path, Some("PROXIMA_HYPER_CONNECTION_GGUF"));
    let (tensors, config) = directory_of(&path);
    let family = DecoderFamily::builtin().expect("embedded family parses");
    let templates = family.templates().expect("templates expand");
    let sha = CheckpointSha::parse(&"0".repeat(64)).expect("64 hex digits");

    let inferred = infer(&tensors, &config, &templates, sha);

    assert!(inferred.is_ok(), "infer refused: {inferred:?}");
    let census = unnamed(&family.dialects["gguf"], &tensors);
    assert_eq!(census, BTreeSet::from(UNNAMED_SUFFIXES));
}
