//! Test-only helpers shared across this crate's own `#[cfg(test)]` modules
//! (`bind.rs`'s `real_openchat_file` and `quality.rs`'s own
//! `real_openchat_file`) -- kept as ONE definition here rather than a
//! private copy per module, per guiding-principle 1 (reuse first).

use std::env;
use std::fs::File;

use arrayvec::ArrayVec;
use memmap2::Mmap;
use proxima_gguf::pipe::ParsedGguf;
use proxima_gguf::value::{MetadataArray, MetadataValue};
use proxima_gguf::{GgmlType, GgufModel, TensorPayload, parse_complete, write_complete};

use crate::checkpoint_resolver::resolve_checkpoint;
use crate::oracle_fixtures::{
    HeaderEntry, header_scalar, parse_header, parse_layer_patterns, parse_tensor_rows, read_fixture,
};

pub(crate) use crate::checkpoint_resolver as fixtures;

/// `PROXIMA_MATH_MODE` read the same way every real-checkpoint decode test
/// in this crate reads it: `"safe"` selects [`omega::MathMode::Safe`],
/// `"fast"` selects [`omega::MathMode::Fast`], unset or `"relaxed"` selects
/// [`omega::MathMode::Relaxed`] (`ServingConfig::default`'s own `Relaxed`
/// remains the default so a test that never sets this env var keeps
/// behaving exactly as it did before this knob existed), and any other
/// value panics naming what it saw rather than silently falling back to a
/// mode the caller did not ask for.
#[cfg(all(feature = "metal", target_os = "macos"))]
pub(crate) fn math_mode_from_env() -> omega::MathMode {
    match std::env::var("PROXIMA_MATH_MODE").as_deref() {
        Ok("safe") => omega::MathMode::Safe,
        Ok("fast") => omega::MathMode::Fast,
        Ok("relaxed") | Err(_) => omega::MathMode::Relaxed,
        Ok(other) => panic!("PROXIMA_MATH_MODE={other}: expected `safe`, `relaxed`, or `fast`"),
    }
}

/// `PROXIMA_DISPATCH` read the same way [`math_mode_from_env`] reads
/// `PROXIMA_MATH_MODE`: `"serial"` selects [`omega::DispatchType::Serial`],
/// unset or `"concurrent"` selects [`omega::DispatchType::Concurrent`].
/// `ServingConfig::default`'s own `dispatch_type` flipped to `Serial` at
/// 3afb3db37 (a recurrent-routed residency-boundary side effect, not a per-model
/// measurement); this function's own unset-is-`Concurrent` default predates
/// that flip and was not updated to match, so a caller of this function
/// still gets `Concurrent` unless it opts into `serial` explicitly, and any
/// other value panics naming what it saw rather than silently falling back
/// to a mode the caller did not ask for.
#[cfg(all(feature = "metal", target_os = "macos"))]
pub(crate) fn dispatch_type_from_env() -> omega::DispatchType {
    match std::env::var("PROXIMA_DISPATCH").as_deref() {
        Ok("serial") => omega::DispatchType::Serial,
        Ok("concurrent") | Err(_) => omega::DispatchType::Concurrent,
        Ok(other) => panic!("PROXIMA_DISPATCH={other}: expected `serial` or `concurrent`"),
    }
}

/// `PROXIMA_OPENCHAT_GGUF` read the same way `omega/examples/device_streaming_ceiling.rs@86351f7bc`
/// already reads it: unset panics naming the variable; set names the
/// host-local gguf checkout.
/// `PROXIMA_GEMMA4_E2B_GGUF` read the way [`openchat_gguf_path`] reads
/// `PROXIMA_OPENCHAT_GGUF`: unset panics naming the variable.
#[cfg(all(feature = "metal", target_os = "macos"))]
pub(crate) fn gemma4_e2b_gguf_path() -> String {
    std::env::var("PROXIMA_GEMMA4_E2B_GGUF").unwrap_or_else(|_| {
        panic!("PROXIMA_GEMMA4_E2B_GGUF is not set: export it as the gemma4 e2b gguf path")
    })
}

const GRANITE_MOE_BLOB: &str =
    "sha256-cd60b3e8bb445d4c05e0b0b99b1bb41e8bb77211b161e783c71931168131df80";
const GEMMA4_E2B_BLOB: &str =
    "sha256-3646b4c147cd235a44d91df1546d3b7d8e29b547dbe4e1f80856419aa455e6fd";

/// `PROXIMA_ARCH_GRANITE_MOE_GGUF` names the granite-3.1-1b-a400m-moe checkpoint
/// (sha256 cd60b3e8...df80); unset keeps the ollama blob on the author's host.
pub(crate) fn granite_moe_gguf_path() -> String {
    resolve_checkpoint(
        "PROXIMA_ARCH_GRANITE_MOE_GGUF",
        GRANITE_MOE_BLOB,
        1_422_239_776,
    )
    .to_string_lossy()
    .into_owned()
}

/// `PROXIMA_GEMMA4_E2B_GGUF` names the gemma4 e2b checkpoint (sha256
/// 3646b4c1...e6fd); unset keeps the ollama blob on the author's host.
pub(crate) fn gemma4_e2b_arch_gguf_path() -> String {
    resolve_checkpoint("PROXIMA_GEMMA4_E2B_GGUF", GEMMA4_E2B_BLOB, 3_349_514_112)
        .to_string_lossy()
        .into_owned()
}

#[cfg(unix)]
pub(crate) fn openchat_gguf_path() -> String {
    std::env::var("PROXIMA_OPENCHAT_GGUF").unwrap_or_else(|_| {
        panic!("PROXIMA_OPENCHAT_GGUF is not set: export it as the openchat gguf path")
    })
}

/// `PROXIMA_QWEN3_GGUF` read the same way [`openchat_gguf_path`] reads
/// `PROXIMA_OPENCHAT_GGUF`: unset keeps every caller pointed at this
/// host-local Qwen3-1.7B `Q4_K_M` checkpoint (dense `qwen3` architecture,
/// `attn_q_norm`/`attn_k_norm` present at every layer, so it routes through
/// `RopePairing::SplitHalf` -- `proxima-tensor/src/spec.rs:660`). No
/// `ServingConfig` default exists for a second model family the way
/// openchat has one, so this constant path is the closest analog.
#[cfg(all(feature = "metal", target_os = "macos"))]
pub(crate) fn qwen3_gguf_path() -> String {
    std::env::var("PROXIMA_QWEN3_GGUF").unwrap_or_else(|_| {
        panic!("PROXIMA_QWEN3_GGUF is not set: export it as the checkpoint gguf path")
    })
}

/// `PROXIMA_QWEN3MOE_GGUF` read the same way [`qwen3_gguf_path`] reads
/// `PROXIMA_QWEN3_GGUF`: unset keeps `real_qwen3moe_file` pointed at this
/// host-local Qwen3-30B-A3B `Q4_K`/`Q6_K` checkpoint -- the real 30B-A3B
/// mixture-of-experts checkpoint `InteropError::MoeExpertShapeMismatch` was
/// first root-caused against (`qwen3moe.feed_forward_length=6144` vs.
/// `qwen3moe.expert_feed_forward_length=768`; `blk.0.ffn_gate_exps.weight`
/// GGUF `dims=[2048, 768, 128]`).
#[cfg(unix)]
pub(crate) fn qwen3moe_30b_gguf_path() -> String {
    std::env::var("PROXIMA_QWEN3MOE_GGUF").unwrap_or_else(|_| {
        panic!("PROXIMA_QWEN3MOE_GGUF is not set: export it as the checkpoint gguf path")
    })
}

/// `PROXIMA_QWEN35MOE_GGUF` read the same way [`qwen3moe_30b_gguf_path`]
/// reads `PROXIMA_QWEN3MOE_GGUF`: unset keeps a recurrent-routed fixture test
/// pointed at this host-local `qwen3.6:35b-a3b` (`general.architecture =
/// recurrent-routed`) checkpoint -- the one `real_qwen35moe_registry_probe.rs`'s
/// own doc already names as the real blob every recurrent-routed-specific
/// diagnostic in this crate resolves against.
#[cfg(all(test, feature = "metal-output-placement", target_os = "macos"))]
pub(crate) fn qwen35moe_gguf_path() -> String {
    std::env::var("PROXIMA_QWEN35MOE_GGUF").unwrap_or_else(|_| {
        panic!("PROXIMA_QWEN35MOE_GGUF is not set: export it as the checkpoint gguf path")
    })
}

pub(crate) fn hyper_connection_gguf_path() -> String {
    env::var("PROXIMA_HYPER_CONNECTION_GGUF").unwrap_or_else(|_| {
        panic!("PROXIMA_HYPER_CONNECTION_GGUF is not set: export it as the checkpoint gguf path")
    })
}

pub(crate) fn parsed_gguf_header(path: &str) -> ParsedGguf {
    let file = match File::open(path) {
        Ok(file) => file,
        Err(error) => panic!("the gguf at {path} must open: {error}"),
    };
    let mapping = match unsafe { Mmap::map(&file) } {
        Ok(mapping) => mapping,
        Err(error) => panic!("the gguf at {path} must map: {error}"),
    };
    match parse_complete(&mapping) {
        Ok(parsed) => parsed,
        Err(error) => panic!("the gguf at {path} must parse: {error}"),
    }
}

/// Fails the calling `#[ignore]`d fixture test loudly, naming `env_var`
/// (when the caller resolves `path` through one) and `path` itself, when
/// the host-local checkpoint the test needs is absent -- an `#[ignore]`d
/// test only runs when a caller explicitly asks for it (`cargo test --
/// --ignored`), so silently returning success having executed nothing is
/// indistinguishable, from the caller's own exit code, from having proved
/// the thing the test's name claims. `env_var` is [`None`] for the handful
/// of fixtures (`real_mixtral_file`, `real_lfm2_hybrid_file`) that resolve
/// a hardcoded path with no environment override.
pub(crate) fn require_fixture(path: &str, env_var: Option<&str>) {
    if std::path::Path::new(path).exists() {
        return;
    }
    match env_var {
        Some(name) => {
            panic!("no host-local gguf fixture at {path}: set {name} to a valid checkpoint path")
        }
        None => panic!(
            "no host-local gguf fixture at {path}: stage one at this hardcoded path (no environment override exists)"
        ),
    }
}

/// `e2b-it-qat`'s KV-relevant header (`ollama /api/show`, 2026-09-29):
/// 35 blocks, one kv head everywhere, every fifth layer full attention (key
/// length 512) and the rest sliding (key length 256, window 512), the last 20
/// layers sharing an earlier layer's KV.
pub(crate) fn gemma4_e2b_header() -> ParsedGguf {
    parsed_header(vec![
        (
            "general.architecture",
            MetadataValue::String("gemma4".to_string()),
        ),
        ("gemma4.block_count", MetadataValue::U32(35)),
        (
            "gemma4.attention.head_count_kv",
            MetadataValue::Array(MetadataArray::U32(vec![1; 35])),
        ),
        (
            "gemma4.attention.sliding_window_pattern",
            MetadataValue::Array(MetadataArray::Bool(
                (0..35u32).map(|index| (index + 1) % 5 != 0).collect(),
            )),
        ),
        ("gemma4.attention.shared_kv_layers", MetadataValue::U32(20)),
        ("gemma4.attention.key_length", MetadataValue::U32(512)),
        ("gemma4.attention.key_length_swa", MetadataValue::U32(256)),
        ("gemma4.attention.sliding_window", MetadataValue::U32(512)),
    ])
}

/// [`parsed_header`] plus one `token_embd.weight` row (the vocabulary is
/// sized off that tensor's directory entry) and one 1-D `F32` row per
/// `(name, length)`, so a header-only fixture can carry the tensor *names* a
/// reader probes -- a per-layer sink leaf is the one fact a checkpoint states
/// through its tensor directory rather than a metadata key. The bytes are never
/// read; only the directory entry is.
pub(crate) fn parsed_header_with_extra_tensors(
    metadata: Vec<(&str, MetadataValue)>,
    embedding: u32,
    vocab: u32,
    extra: &[(&str, u64)],
) -> ParsedGguf {
    let dims: Vec<Vec<u64>> = extra.iter().map(|(_, length)| vec![*length]).collect();
    let shaped: Vec<(&str, &[u64])> = extra
        .iter()
        .zip(&dims)
        .map(|((name, _), dims)| (*name, dims.as_slice()))
        .collect();
    parsed_header_with_shaped_tensors(metadata, embedding, vocab, &shaped)
}

/// [`parsed_header_with_extra_tensors`] where each extra tensor keeps its own
/// dims, in ggml order (dim 0 first).
pub(crate) fn parsed_header_with_shaped_tensors(
    metadata: Vec<(&str, MetadataValue)>,
    embedding: u32,
    vocab: u32,
    extra: &[(&str, &[u64])],
) -> ParsedGguf {
    let mut tensors = Vec::with_capacity(extra.len() + 1);
    tensors.push(tensor_payload(
        "token_embd.weight",
        &[u64::from(embedding), u64::from(vocab)],
    ));
    tensors.extend(extra.iter().map(|(name, dims)| tensor_payload(name, dims)));
    encode_and_parse(
        GgufModel {
            version: 3,
            metadata: metadata
                .into_iter()
                .map(|(key, value)| (key.to_string(), value))
                .collect(),
            tensors,
        },
        "a header plus its probed tensor rows",
    )
}

/// One tensor-directory row of `dims`; the bytes are leaked because the parsed
/// view borrows them, and this is a test fixture, not a hot path.
fn tensor_payload(name: &str, dims: &[u64]) -> TensorPayload<'static> {
    let elements = dims.iter().product::<u64>();
    let bytes: Vec<u8> = (0..elements * 4)
        .map(|offset| (offset % 251) as u8)
        .collect();
    let leaked: &'static [u8] = Vec::leak(bytes);
    TensorPayload {
        name: name.to_string(),
        dims: dims.iter().copied().collect::<ArrayVec<u64, 4>>(),
        ggml_type: GgmlType::F32,
        data: leaked,
    }
}

/// The flint capture's own header, as every reader of a sliding-pattern
/// checkpoint sees it: the loader's scalars, the full per-layer arrays from
/// `layer_patterns.txt`, and the sink leaves the tensor directory states.
///
/// `attention.key_length_swa`, `attention.value_length_swa`,
/// `rope.dimension_count` and `rope.dimension_count_swa` are absent because the
/// real header carries none of them, which is the fallback chain R2 pins.
pub(crate) fn flint_metadata() -> Vec<(&'static str, MetadataValue)> {
    let entries = flint_capture();
    let u32_of = |key| MetadataValue::U32(captured_u32(&entries, key));
    let f32_of = |key| MetadataValue::F32(captured_f32(&entries, key));
    vec![
        (
            "general.architecture",
            MetadataValue::String(String::from(captured_scalar(
                &entries,
                "general.architecture",
            ))),
        ),
        ("flint.block_count", u32_of("flint.block_count")),
        ("flint.context_length", u32_of("flint.context_length")),
        ("flint.embedding_length", u32_of("flint.embedding_length")),
        (
            "flint.feed_forward_length",
            u32_of("flint.feed_forward_length"),
        ),
        (
            "flint.attention.head_count",
            u32_of("flint.attention.head_count"),
        ),
        (
            "flint.attention.head_count_kv",
            u32_of("flint.attention.head_count_kv"),
        ),
        ("flint.rope.freq_base", f32_of("flint.rope.freq_base")),
        (
            "flint.attention.layer_norm_rms_epsilon",
            f32_of("flint.attention.layer_norm_rms_epsilon"),
        ),
        ("flint.expert_count", u32_of("flint.expert_count")),
        ("flint.expert_used_count", u32_of("flint.expert_used_count")),
        (
            "flint.expert_gating_func",
            u32_of("flint.expert_gating_func"),
        ),
        (
            "flint.attention.key_length",
            u32_of("flint.attention.key_length"),
        ),
        (
            "flint.attention.value_length",
            u32_of("flint.attention.value_length"),
        ),
        (
            "flint.expert_feed_forward_length",
            u32_of("flint.expert_feed_forward_length"),
        ),
        (
            "flint.expert_shared_feed_forward_length",
            u32_of("flint.expert_shared_feed_forward_length"),
        ),
        (
            "flint.leading_dense_block_count",
            u32_of("flint.leading_dense_block_count"),
        ),
        (
            "flint.expert_shared_count",
            u32_of("flint.expert_shared_count"),
        ),
        (
            "flint.expert_weights_scale",
            f32_of("flint.expert_weights_scale"),
        ),
        (
            "flint.attention.sliding_window",
            u32_of("flint.attention.sliding_window"),
        ),
        (
            "flint.attention.sliding_window_pattern",
            MetadataValue::Array(MetadataArray::Bool(flint_layer_pattern(
                "flint.attention.sliding_window_pattern",
            ))),
        ),
        (
            "flint.attention.rope_pattern",
            MetadataValue::Array(MetadataArray::Bool(flint_layer_pattern(
                "flint.attention.rope_pattern",
            ))),
        ),
    ]
}

/// Only `token_embd.weight`'s shape is read off the table, so a small vocabulary
/// keeps the fixture at 64 KB instead of the capture's 1.2 GB table.
pub(crate) const FLINT_VOCAB: u32 = 8;

/// The capture's own scalars, read out of the committed fixture rather than
/// retyped, so a changed capture cannot leave a test passing against stale
/// literals.
fn flint_capture() -> Vec<HeaderEntry> {
    parse_header(&read_fixture("gguf_kv_loader.txt"))
}

fn captured_scalar<'a>(entries: &'a [HeaderEntry], key: &str) -> &'a str {
    header_scalar(entries, key)
}

fn captured_u32(entries: &[HeaderEntry], key: &str) -> u32 {
    let text = captured_scalar(entries, key);
    text.parse()
        .unwrap_or_else(|error| panic!("{key} = {text}: {error}"))
}

fn captured_f32(entries: &[HeaderEntry], key: &str) -> f32 {
    let text = captured_scalar(entries, key);
    text.parse()
        .unwrap_or_else(|error| panic!("{key} = {text}: {error}"))
}

/// One per-layer boolean array out of the committed capture: the loader
/// truncates every value at 40 characters, so the full arrays live in
/// `layer_patterns.txt`.
pub(crate) fn flint_layer_pattern(key: &str) -> Vec<bool> {
    parse_layer_patterns(&read_fixture("layer_patterns.txt"))
        .remove(key)
        .unwrap_or_else(|| panic!("layer_patterns.txt carries no {key}"))
}

/// The capture's own rows whose name ends in `suffix`, so a name or pattern
/// disagreement between a reader and the real checkpoint is visible.
pub(crate) fn flint_tensor_rows(suffix: &str) -> Vec<(String, u64)> {
    parse_tensor_rows(&read_fixture("tensor_dir.txt"))
        .into_iter()
        .filter(|row| row.name.ends_with(suffix))
        .map(|row| {
            let width = *row
                .dimensions
                .first()
                .unwrap_or_else(|| panic!("{} has no dimensions", row.name));
            (row.name, width)
        })
        .collect()
}

pub(crate) fn flint_parsed(metadata: Vec<(&'static str, MetadataValue)>) -> ParsedGguf {
    flint_parsed_with(metadata, &[])
}

pub(crate) fn flint_parsed_with(
    metadata: Vec<(&'static str, MetadataValue)>,
    extra: &[(&str, u64)],
) -> ParsedGguf {
    let embedding = captured_u32(&flint_capture(), "flint.embedding_length");
    parsed_header_with_extra_tensors(metadata, embedding, FLINT_VOCAB, extra)
}

/// A header-only GGUF (no tensors) whose metadata is exactly `metadata`,
/// written by the real encoder and parsed back by the real decoder -- the
/// bytes a checkpoint's own header would hand `crate::lowering::kv_layers` and
/// friends.
pub(crate) fn parsed_header(metadata: Vec<(&str, MetadataValue)>) -> ParsedGguf {
    encode_and_parse(
        GgufModel {
            version: 3,
            metadata: metadata
                .into_iter()
                .map(|(key, value)| (key.to_string(), value))
                .collect(),
            tensors: Vec::new(),
        },
        "a tensor-less gguf model",
    )
}

/// The buffer is leaked because the parsed view borrows it; a test fixture, not
/// a hot path.
fn encode_and_parse(model: GgufModel<'_>, what: &str) -> ParsedGguf {
    let bytes = match write_complete(&model) {
        Ok(bytes) => bytes,
        Err(error) => panic!("{what} must encode: {error:?}"),
    };
    let leaked: &'static [u8] = Vec::leak(bytes);
    match parse_complete(leaked) {
        Ok(parsed) => parsed,
        Err(error) => panic!("bytes the gguf encoder just wrote must parse: {error:?}"),
    }
}

#[cfg(test)]
mod tests {
    use super::require_fixture;

    /// The one shape this module gates on: a missing checkpoint must fail
    /// loudly, not return quietly having done nothing (an `#[ignore]`d
    /// fixture test that returns `Ok` on an absent checkpoint is
    /// indistinguishable, from its exit code, from one that actually ran).
    /// This proves the failure, never that some real fixture exists on the
    /// running host -- a passing fixture-present path is exactly what the
    /// `#[ignore]`d tests above already exercise on a host that has one.
    #[test]
    #[should_panic(expected = "no host-local gguf fixture at")]
    fn require_fixture_panics_when_the_path_is_absent() {
        require_fixture(
            "/nonexistent/path/held/out/for/this/test/proxima-model-interop.gguf",
            Some("PROXIMA_QWEN3_GGUF"),
        );
    }

    /// Same failure shape with no environment override to name -- the
    /// `real_mixtral_file`/`real_lfm2_hybrid_file` fixtures resolve a
    /// hardcoded path, so their panic message names only the path.
    #[test]
    #[should_panic(expected = "no environment override exists")]
    fn require_fixture_panics_naming_no_override_when_env_var_is_none() {
        require_fixture(
            "/nonexistent/path/held/out/for/this/test/proxima-model-interop.gguf",
            None,
        );
    }
}

#[cfg(unix)]
pub(crate) mod split;

/// Map the configured prediction fixture once and borrow both graphs from it.
#[allow(clippy::expect_used)]
pub(crate) fn prediction_checkpoint() -> (Mmap, ParsedGguf) {
    let path = env::var_os("PROXIMA_SERVING_MODEL_PATH").expect("model path");
    #[cfg(unix)]
    if let Some(rest) = env::var_os("PROXIMA_GGUF_SHARDS") {
        return split::open(&path, &rest).expect("shard mapping");
    }
    let mapping = match crate::CheckpointMapping::open_file(path.as_ref()).expect("mapping") {
        crate::CheckpointMapping::File { mapping, .. } => mapping,
        #[cfg(target_os = "linux")]
        crate::CheckpointMapping::Pmem(_) => unreachable!("open_file maps a regular file"),
    };
    let header = parse_complete(&mapping).expect("header");
    (mapping, header)
}
