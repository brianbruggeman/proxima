use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use super::*;

#[test]
fn missing_tokens_key_is_an_error() {
    let metadata = ParsedGguf {
        version: 3,
        tensor_count: 0,
        kv_count: 0,
        metadata: Vec::new(),
        tensors: Vec::new(),
        data_offset: 0,
        alignment: 32,
    };
    let error = vocab_from_metadata(&metadata).expect_err("no tokens key");
    assert!(matches!(
        error,
        TokenizerError::MissingMetadataKey { key: TOKENS_KEY }
    ));
}

/// A synthetic vocab whose `tokenizer.ggml.add_bos_token` is present but
/// the wrong GGUF value type (`U32`, not `Bool`) is a typed error, not a
/// panic or a silent `None`. Proves [`bool_scalar`] rejects a
/// present-but-wrong-shaped key rather than treating it as absent.
#[test]
fn wrong_typed_add_bos_token_key_is_an_error() {
    let mut tokens: Vec<String> = (0..=255u8)
        .map(|byte| String::from(crate::byte_level::byte_to_char(byte)))
        .collect();
    let metadata = ParsedGguf {
        version: 3,
        tensor_count: 0,
        kv_count: 0,
        metadata: alloc::vec![
            (
                String::from(TOKENS_KEY),
                MetadataValue::Array(MetadataArray::String(core::mem::take(&mut tokens)))
            ),
            (
                String::from(MODEL_KEY),
                MetadataValue::String(String::from("gpt2"))
            ),
            (
                String::from(MERGES_KEY),
                MetadataValue::Array(MetadataArray::String(Vec::new()))
            ),
            (String::from(ADD_BOS_KEY), MetadataValue::U32(1)),
        ],
        tensors: Vec::new(),
        data_offset: 0,
        alignment: 32,
    };
    let error =
        vocab_from_metadata(&metadata).expect_err("add_bos_token present with the wrong type");
    assert!(matches!(
        error,
        TokenizerError::WrongMetadataType { key: ADD_BOS_KEY }
    ));
}

/// A synthetic vocab whose `tokenizer.ggml.add_bos_token`/`add_eos_token`
/// are correctly typed carries them through to [`Vocab::add_bos_token`]/
/// [`Vocab::add_eos_token`] -- proves the fast, no-real-file path end to
/// end (the real-fixture tests below prove the same thing against
/// genuine on-disk GGUF metadata).
#[test]
fn bool_add_bos_and_add_eos_keys_thread_through_to_the_vocab() {
    let tokens: Vec<String> = (0..=255u8)
        .map(|byte| String::from(crate::byte_level::byte_to_char(byte)))
        .collect();
    let metadata = ParsedGguf {
        version: 3,
        tensor_count: 0,
        kv_count: 0,
        metadata: alloc::vec![
            (
                String::from(TOKENS_KEY),
                MetadataValue::Array(MetadataArray::String(tokens))
            ),
            (
                String::from(MODEL_KEY),
                MetadataValue::String(String::from("gpt2"))
            ),
            (
                String::from(MERGES_KEY),
                MetadataValue::Array(MetadataArray::String(Vec::new()))
            ),
            (
                String::from(PRE_KEY),
                MetadataValue::String(String::from("llama-bpe"))
            ),
            (String::from(ADD_BOS_KEY), MetadataValue::Bool(true)),
            (String::from(ADD_EOS_KEY), MetadataValue::Bool(false)),
        ],
        tensors: Vec::new(),
        data_offset: 0,
        alignment: 32,
    };
    let vocab = vocab_from_metadata(&metadata).expect("well-typed metadata builds a vocab");
    assert_eq!(vocab.add_bos_token(), Some(true));
    assert_eq!(vocab.add_eos_token(), Some(false));
}

fn byte_level_metadata(pre: Option<&str>) -> ParsedGguf {
    let tokens: Vec<String> = (0..=255u8)
        .map(|byte| String::from(crate::byte_level::byte_to_char(byte)))
        .collect();
    let mut metadata = alloc::vec![
        (
            String::from(TOKENS_KEY),
            MetadataValue::Array(MetadataArray::String(tokens))
        ),
        (
            String::from(MODEL_KEY),
            MetadataValue::String(String::from("gpt2"))
        ),
        (
            String::from(MERGES_KEY),
            MetadataValue::Array(MetadataArray::String(Vec::new()))
        ),
    ];
    if let Some(pre) = pre {
        metadata.push((
            String::from(PRE_KEY),
            MetadataValue::String(String::from(pre)),
        ));
    }
    ParsedGguf {
        version: 3,
        tensor_count: 0,
        kv_count: 0,
        metadata,
        tensors: Vec::new(),
        data_offset: 0,
        alignment: 32,
    }
}

#[test]
fn pre_value_selects_the_pre_split_the_way_llama_cpp_maps_it() {
    for (pre, expected) in [
        ("llama-bpe", PreType::GroupedDigits),
        ("lfm2", PreType::GroupedDigits),
        ("qwen2", PreType::SingleDigit),
        ("deepseek-r1-qwen", PreType::SingleDigit),
        ("qwen35", PreType::SingleDigitMarks),
        ("qwen4", PreType::SingleDigitMarks),
        ("default", PreType::Default),
        ("flint", PreType::Flint),
        ("minicpm5", PreType::MiniCpm5),
    ] {
        let vocab = vocab_from_metadata(&byte_level_metadata(Some(pre)))
            .expect("a mapped pre value builds a vocab");
        assert_eq!(vocab.pre_type(), expected, "pre value {pre:?}");
    }
}

#[test]
fn gguf_name_ignores_merges_matches_the_upstream_branches() {
    for name in [
        "llama3",
        "llama-v3",
        "llama-bpe",
        "falcon3",
        "falcon-h1",
        "pixtral",
        "midm-2.0",
        "lfm2",
        "jina-v5-nano",
        "minicpm5",
        "qwen4",
    ] {
        assert!(
            crate::gguf_names::gguf_name_ignores_merges(name),
            "pre value {name:?} sets ignore_merges upstream"
        );
    }
    for name in ["qwen35", "qwen2", "glm4", "gpt-2", "default"] {
        assert!(
            !crate::gguf_names::gguf_name_ignores_merges(name),
            "pre value {name:?} leaves ignore_merges unset upstream"
        );
    }
}

#[test]
fn unmapped_pre_value_is_an_error_carrying_the_value() {
    for pre in [
        "deepseek-coder",
        "jina-v1-en",
        "hunyuan-dense",
        "qwen3-unreleased",
    ] {
        let error = vocab_from_metadata(&byte_level_metadata(Some(pre)))
            .expect_err("an unmapped pre value is rejected");
        assert_eq!(
            error,
            TokenizerError::UnsupportedPreTokenizer {
                pre: String::from(pre)
            }
        );
    }
}

#[test]
fn missing_pre_key_selects_the_default_pre_split_like_llama_cpp() {
    let vocab = vocab_from_metadata(&byte_level_metadata(None))
        .expect("a byte-level vocab with no pre key builds, as in llama.cpp");
    assert_eq!(vocab.pre_type(), PreType::Default);
}

fn char_level_metadata(model: &str, pre: Option<&str>) -> ParsedGguf {
    let mut tokens: Vec<String> = (0..=255u8)
        .map(|byte| alloc::format!("<0x{byte:02X}>"))
        .collect();
    tokens.push(String::from("\u{2581}"));
    tokens.push(String::from("hi"));
    tokens.push(String::from("\u{2581}hi"));
    let merges = alloc::vec![String::from("\u{2581} hi")];
    let mut metadata = alloc::vec![
        (
            String::from(TOKENS_KEY),
            MetadataValue::Array(MetadataArray::String(tokens))
        ),
        (
            String::from(MODEL_KEY),
            MetadataValue::String(String::from(model))
        ),
        (
            String::from(MERGES_KEY),
            MetadataValue::Array(MetadataArray::String(merges))
        ),
    ];
    if let Some(pre) = pre {
        metadata.push((
            String::from(PRE_KEY),
            MetadataValue::String(String::from(pre)),
        ));
    }
    ParsedGguf {
        version: 3,
        tensor_count: 0,
        kv_count: 0,
        metadata,
        tensors: Vec::new(),
        data_offset: 0,
        alignment: 32,
    }
}

#[test]
fn char_level_vocab_builds_with_no_pre_key_whatever_its_model_string() {
    for model in ["gemma4", "gpt2", "some-future-char-level-model"] {
        let vocab = vocab_from_metadata(&char_level_metadata(model, None))
            .expect("a char-level merges vocab builds without a pre key");
        assert!(vocab.is_char_level_bpe(), "model {model:?}");
    }
}

#[test]
fn char_level_vocab_does_not_consult_the_pre_key() {
    let vocab = vocab_from_metadata(&char_level_metadata("gemma4", Some("qwen3-unreleased")))
        .expect("a char-level vocab carries its own splitting");
    assert!(vocab.is_char_level_bpe());
}

#[test]
fn unknown_model_without_merges_or_scores_is_unsupported() {
    let mut metadata = char_level_metadata("bert", None);
    metadata.metadata.retain(|(key, _)| key != MERGES_KEY);
    let error = vocab_from_metadata(&metadata).expect_err("no engine to select");
    assert_eq!(
        error,
        TokenizerError::UnsupportedTokenizerModel {
            model: String::from("bert")
        }
    );
}

#[test]
fn empty_pre_value_is_treated_as_missing() {
    let vocab = vocab_from_metadata(&byte_level_metadata(Some("")))
        .expect("an empty pre value builds, as in llama.cpp");
    assert_eq!(vocab.pre_type(), PreType::Default);
}

/// Loads the real llama-bpe vocab fixture and confirms the exact
/// metadata keys/types documented in this module's doc comment are
/// what actually round-trips through `proxima-gguf`.
#[test]
fn versailles_builds_a_vocab_from_the_real_llama_bpe_fixture() {
    let candidate = proxima_gguf::checkpoint_resolver::require_checkpoint(
        "PROXIMA_LLAMA_BPE_VOCAB_GGUF",
        "ggml-vocab-llama-bpe.gguf",
        7_818_140,
    );
    let (parsed, _bytes) = proxima_gguf::edge::read_file(&candidate).expect("parse real gguf file");
    let vocab = vocab_from_metadata(&parsed).expect("builds vocab from real metadata");
    assert_eq!(vocab.len(), 128_256);
    assert_eq!(vocab.bos_token_id(), Some(128_000));
    assert_eq!(vocab.eos_token_id(), Some(128_001));
    println!("real fixture vocab: {} tokens", vocab.len());
}

/// The decode path end to end at the real openchat-3.5-1210 vocab
/// scale (32002 tokens): a synthetic logits vector with a known peak
/// runs through [`crate::sample::greedy_pick`], and the resulting id
/// decodes ([`crate::decode`]) back to the exact expected string --
/// including a multi-byte UTF-8 token, so the byte-level decode path
/// is exercised, not just the id lookup. Only the metadata region is
/// read (growing-buffer `parse_complete` loop, matching
/// `proxima-gguf/src/restack.rs`'s `real_mixtral_file` module) -- the
/// 3.9 GB tensor payload is never touched. `#[ignore]`d: depends on a
/// host-local model cache outside this repo.
const OPENCHAT_GGUF_PATH: &str = "openchat-3.5-1210.Q4_K_S.gguf";

/// Length-agnostic `require_checkpoint`: panics with the missing path when the file is absent.
fn host_checkpoint(env_name: &str, recorded: &str) -> std::path::PathBuf {
    proxima_gguf::checkpoint_resolver::require_checkpoint(env_name, recorded, 0)
}

/// Reads only the metadata region of the real openchat-3.5-1210 GGUF
/// (growing-buffer `parse_complete` loop, matching
/// `proxima-gguf/src/restack.rs`'s `real_mixtral_file` module) and
/// builds a [`Vocab`] from it -- the 3.9 GB tensor payload is never
/// touched. Panics naming the path when the host-local model cache this
/// crate's real-vocab tests depend on is absent.
fn load_real_openchat_vocab() -> Vocab {
    use std::io::{Read, Seek, SeekFrom};

    let candidate = host_checkpoint("PROXIMA_OPENCHAT_GGUF", OPENCHAT_GGUF_PATH);

    let mut file = std::fs::File::open(candidate).expect("open host-local openchat gguf fixture");
    let mut header_buf = Vec::new();
    let parsed = 'grow: {
        for cap in [4usize << 20, 16 << 20, 64 << 20] {
            header_buf.resize(cap, 0);
            file.seek(SeekFrom::Start(0)).expect("seek to file start");
            let read = file.read(&mut header_buf).expect("read gguf header region");
            header_buf.truncate(read);
            if let Ok(parsed) = proxima_gguf::pipe::parse_complete(&header_buf) {
                break 'grow parsed;
            }
        }
        panic!("gguf metadata region did not fit in 64 MiB");
    };
    vocab_from_metadata(&parsed).expect("builds vocab from real openchat metadata")
}

/// Confirms the real value [`gguf.rs`]'s own module doc names for
/// openchat-3.5-1210: `tokenizer.ggml.add_bos_token = true`,
/// `tokenizer.ggml.add_eos_token = false`, both genuinely present on
/// this checkpoint's own GGUF metadata (not this crate's default).
#[test]
fn versailles_real_openchat_vocab_carries_add_bos_true_add_eos_false() {
    let vocab = load_real_openchat_vocab();
    assert_eq!(
        vocab.add_bos_token(),
        Some(true),
        "openchat-3.5-1210's real gguf metadata says add_bos_token = true"
    );
    assert_eq!(
        vocab.add_eos_token(),
        Some(false),
        "openchat-3.5-1210's real gguf metadata says add_eos_token = false"
    );
}

/// The real deepseek-coder-33b-instruct fixture's own metadata carries
/// no `tokenizer.ggml.add_bos_token`/`add_eos_token` key at all -- the
/// genuine absence case this module's `Option<bool>` shape exists for,
/// distinct from the explicit `Some(false)` a checkpoint like
/// openchat-3.5-1210 carries. `#[ignore]`d: depends on a host-local
/// model cache outside this repo.
#[test]
fn versailles_real_deepseek_coder_vocab_has_no_add_bos_eos_metadata_at_all() {
    use std::io::{Read, Seek, SeekFrom};

    let candidate = host_checkpoint(
        "PROXIMA_DEEPSEEK_CODER_GGUF",
        "deepseek-coder-33b-instruct.Q4_K_S.gguf",
    );
    let mut file =
        std::fs::File::open(candidate).expect("open host-local deepseek-coder gguf fixture");
    let mut header_buf = Vec::new();
    let parsed = 'grow: {
        for cap in [4usize << 20, 16 << 20, 64 << 20, 128 << 20] {
            header_buf.resize(cap, 0);
            file.seek(SeekFrom::Start(0)).expect("seek to file start");
            let read = file.read(&mut header_buf).expect("read gguf header region");
            header_buf.truncate(read);
            if let Ok(parsed) = proxima_gguf::pipe::parse_complete(&header_buf) {
                break 'grow parsed;
            }
        }
        panic!("deepseek-coder gguf metadata region did not fit in 128 MiB");
    };
    assert!(
        parsed.metadata_value(ADD_BOS_KEY).is_none(),
        "deepseek-coder's real gguf metadata carries no add_bos_token key"
    );
    assert!(
        parsed.metadata_value(ADD_EOS_KEY).is_none(),
        "deepseek-coder's real gguf metadata carries no add_eos_token key"
    );
    let vocab =
        vocab_from_metadata(&parsed).expect("builds vocab from real deepseek-coder metadata");
    assert_eq!(
        vocab.pre_type(),
        PreType::Default,
        "this deepseek-coder gguf predates tokenizer.ggml.pre"
    );
}

#[test]
fn versailles_greedy_decode_at_real_openchat_vocab_scale() {
    use crate::sample::greedy_pick;

    let vocab = load_real_openchat_vocab();
    assert_eq!(
        vocab.len(),
        32_002,
        "real openchat-3.5-1210 vocab must have exactly 32002 tokens"
    );

    // three distinct tokens, picked by inspecting the real vocab
    // (`tokenizer.ggml.model = "llama"`, a SentencePiece/unigram
    // vocab, confirmed via `tokenizer.ggml.scores` present and
    // `tokenizer.ggml.merges` absent): the BOS control token, a
    // plain ASCII subword, and a multi-byte UTF-8 katakana token.
    let cases: [(u32, &str); 3] = [(1, ""), (450, "de"), (30_000, "ァ")];

    for (token_id, expected_text) in cases {
        let mut logits = alloc::vec![0.0f32; vocab.len()];
        logits[token_id as usize] = 100.0;

        let picked = greedy_pick(&logits).expect("logits are non-empty");
        assert_eq!(
            picked, token_id,
            "greedy pick must recover the peaked token id"
        );

        let decoded = decode_ids_for_test(&vocab, &[picked]);
        assert_eq!(
            decoded, expected_text,
            "decode must recover the exact expected text"
        );
    }

    // degenerate control: a flat, constant logits vector carries no
    // signal. it must NOT resolve to any of the peaked ids above --
    // otherwise a broken argmax (e.g. one that always returns a fixed
    // index) could pass the assertions above by coincidence.
    let flat_logits = alloc::vec![1.0f32; vocab.len()];
    let flat_pick = greedy_pick(&flat_logits).expect("flat logits are non-empty");
    assert_eq!(
        flat_pick, 0,
        "ties resolve deterministically to the lowest id"
    );
    for (token_id, _) in cases {
        assert_ne!(
            flat_pick, token_id,
            "a flat vector must not coincidentally hit a real peak's id"
        );
    }
}

#[cfg(test)]
fn decode_ids_for_test(vocab: &Vocab, ids: &[u32]) -> String {
    crate::decode(ids, vocab).expect("decodes real vocab ids")
}

/// The measured gap this module exists to close: the openchat-3.5-1210
/// checkpoint (`tokenizer.ggml.model = "llama"`) declares no
/// `tokenizer.ggml.merges`, so `crate::bpe::encode_pretoken`'s
/// merges-driven path degenerated to one token per byte (25 tokens for
/// a 24-char prompt). Asserts the exact id sequence -- ground truth
/// obtained by looking up the real vocab's own scores/token-id table
/// for each expected piece (`"\u{2581}The"`, `"\u{2581}capital"`, ...),
/// dumped directly from this fixture, not guessed or taken from a
/// second tokenizer implementation.
#[test]
fn versailles_unigram_encode_the_capital_of_france_is_not_one_token_per_byte() {
    let vocab = load_real_openchat_vocab();
    assert!(
        vocab.is_unigram(),
        "openchat-3.5-1210 declares tokenizer.ggml.model = \"llama\""
    );

    let prompt = "The capital of France is";
    let ids = crate::encode(prompt, &vocab).expect("encodes against real vocab");
    assert!(
        ids.len() < 10,
        "expected a handful of subword pieces, got {} ids (one-token-per-byte regression): {ids:?}",
        ids.len()
    );

    let expected_piece_ids = [
        "\u{2581}The",
        "\u{2581}capital",
        "\u{2581}of",
        "\u{2581}France",
        "\u{2581}is",
    ]
    .map(|piece| {
        vocab
            .token_id(piece)
            .unwrap_or_else(|| panic!("{piece:?} must be in the real vocab"))
    });
    assert_eq!(
        ids, expected_piece_ids,
        "must segment into exactly the real vocab's subword pieces for this prompt"
    );
    assert_eq!(
        ids.len(),
        5,
        "the sequence=25 bug produced one id per byte; this must be ~5, not 25"
    );

    let with_bos =
        crate::encode_with_bos_eos(prompt, &vocab, true, false).expect("encodes with bos");
    assert_eq!(
        with_bos.len(),
        6,
        "add_bos_token = true on this checkpoint, so 5 pieces + 1 bos"
    );
    assert_eq!(with_bos.first().copied(), vocab.bos_token_id());

    let decoded = crate::decode(&ids, &vocab).expect("decodes against real vocab");
    assert_eq!(decoded, prompt, "round trip must recover the exact prompt");
}

/// Round-trip is the hard correctness gate (matching this crate's
/// existing philosophy for the llama-bpe fixture,
/// `round_trips_against_the_real_vocab` above): multi-byte UTF-8, and a
/// raw byte with no multi-char vocab piece (only its `<0xXX>`
/// byte-fallback token), both must survive encode-then-decode exactly.
#[test]
fn versailles_unigram_round_trips_multibyte_utf8_and_byte_fallback() {
    let vocab = load_real_openchat_vocab();
    for text in [
        "The capital of France is Paris",
        "нещо на Български",
        "\u{1F680} (normal) \u{2705}",
        " this is \u{1F999}.cpp",
        "Cửa Việt",
        "\u{0007}", // BEL control char: no multi-char piece, must fall back to <0x07>
        "",
    ] {
        let ids = crate::encode(text, &vocab).expect("encodes against real vocab");
        let decoded = crate::decode(&ids, &vocab).expect("decodes against real vocab");
        assert_eq!(
            decoded, text,
            "round trip failed for {text:?} (ids: {ids:?})"
        );
    }
}

/// Degenerate control for the exact regression this module fixes: a
/// merges-driven vocab's byte-level BPE encoder, run over a scores-only
/// vocab's tokens by mistake, would produce one id per byte. Confirms
/// the real fix path never does that for an ordinary ASCII sentence --
/// this must be impossible to regress silently back to `sequence=25`.
#[test]
fn versailles_unigram_encode_never_degenerates_to_one_token_per_byte() {
    let vocab = load_real_openchat_vocab();
    let sentence = "The quick brown fox jumps over the lazy dog";
    let ids = crate::encode(sentence, &vocab).expect("encodes against real vocab");
    assert!(
        ids.len() < sentence.len(),
        "one-token-per-byte regression: {} ids for a {}-char sentence",
        ids.len(),
        sentence.len()
    );
    assert!(
        ids.len() < 15,
        "expected roughly word-scale segmentation, got {} ids: {ids:?}",
        ids.len()
    );
}

include!("../../tests/fixtures/llama_cpp_oracle_openchat.rs");

/// The measurement this fixture exists to make possible: for every one
/// of the 10 real-world prompts llama.cpp's own tokenizer + greedy
/// decoder were run against (see `llama_cpp_oracle_openchat.rs` for the
/// exact commands and provenance), `crate::encode_with_bos_eos` must
/// reproduce llama.cpp's own prompt token ids exactly. This is a
/// measurement, not a belief -- the parity debugging this fixture
/// replaces was asserting a target token from intuition, and it was
/// wrong.
///
/// Only `prompt_ids` is checked here. `generated_ids`/`generated_pieces`
/// on each case are the target for a later forward-pass parity test
/// (this crate's own logits-driven decode vs. llama.cpp's), not
/// exercised by this test.
#[test]
fn versailles_encode_with_bos_eos_matches_llama_cpp_oracle_prompt_ids() {
    let vocab = load_real_openchat_vocab();

    for case in ORACLE_CASES {
        let ids = crate::encode_with_bos_eos(case.prompt, &vocab, true, false)
            .unwrap_or_else(|error| panic!("{}: encode_with_bos_eos failed: {error}", case.name));
        assert_eq!(
            ids.as_slice(),
            case.prompt_ids,
            "{}: our encoder's ids for {:?} must match llama.cpp's own tokenization (got {ids:?})",
            case.name,
            case.prompt
        );
        // not asserted against our own decode yet (that is the
        // forward-pass parity test this fixture exists to enable) --
        // only shape-checked here, so the capture itself is internally
        // consistent.
        assert_eq!(
            case.generated_ids.len(),
            case.generated_pieces.len(),
            "{}: captured generated_ids/generated_pieces must be parallel arrays",
            case.name
        );
    }
}

/// The root-cause regression this module's added-token pre-pass fixes:
/// the OpenChat-3.5 chat template embeds `<|end_of_turn|>` literally,
/// a `tokenizer.ggml.token_type = 3` (`TokenType::Control`) entry at id
/// 32000 in this fixture. Before the pre-pass, `crate::encode` shredded
/// the marker into ordinary BPE pieces (38 ids instead of 31) because
/// nothing consulted `token_type` -- see `vocab.rs`'s
/// `Vocab::with_token_types`/`Vocab::longest_added_token_match`.
///
/// Reference ids captured directly from llama.cpp's own tokenizer
/// (`llama-tokenize -m <fixture> -p '<prompt>'`, same provenance as
/// `llama_cpp_oracle_openchat.rs`): BOS first, `<|end_of_turn|>`
/// resolving to the single id 32000 mid-sequence, not eight text
/// pieces.
#[test]
fn versailles_encode_with_bos_eos_matches_llama_cpp_oracle_end_of_turn_marker() {
    let vocab = load_real_openchat_vocab();

    let prompt = "GPT4 Correct User: Write a Python function that returns the nth Fibonacci number.<|end_of_turn|>GPT4 Correct Assistant:";
    let expected_ids: [u32; 31] = [
        1, 420, 6316, 28781, 3198, 3123, 1247, 28747, 12018, 264, 21366, 908, 369, 5723, 272, 307,
        362, 401, 593, 266, 28127, 1474, 28723, 32000, 420, 6316, 28781, 3198, 3123, 21631, 28747,
    ];

    let ids = crate::encode_with_bos_eos(prompt, &vocab, true, false)
        .unwrap_or_else(|error| panic!("encode_with_bos_eos failed: {error}"));
    assert_eq!(
        ids.as_slice(),
        expected_ids.as_slice(),
        "our ids for the chat-template prompt must match llama.cpp's own tokenization exactly (got {ids:?})"
    );
    assert_eq!(
        ids.iter().filter(|&&id| id == 32000).count(),
        1,
        "the literal <|end_of_turn|> marker must resolve to its own id (32000) exactly once, not be shredded into text pieces"
    );
}

/// Regression for the phantom-separator bug: gemma4's real 262144-token
/// vocab carries a literal `"Ġ"` (GPT-2's own space marker, U+0120) as
/// an ordinary -- if merge-orphaned -- entry (id 245237), unrelated to
/// space. Before the `Vocab::assemble` space-marker fix, every space
/// byte in the input was seeded with that entry instead of the
/// SentencePiece marker (`"▁"`, U+2581) gemma4's own merges are keyed
/// on, so it could never merge into the following word and survived
/// standalone between every pretoken: `"The capital of France is"` came
/// out `[818, 245237, 41626, 245237, 1340, 245237, 31756, 245237,
/// 511]` -- 9 ids for 5 words -- instead of one id per space-prefixed
/// word. `#[ignore]`d: depends on a host-local gemma4 gguf checkout.
#[test]
fn versailles_real_gemma4_vocab_merges_space_into_the_following_word() {
    use std::io::{Read, Seek, SeekFrom};

    let candidate = host_checkpoint(
        "PROXIMA_GEMMA4_GGUF",
        "sha256-ea549b7688d4c95019754880c21e3f29c58c985a7a1c3b37b9eebd0a95224129",
    );
    let mut file = std::fs::File::open(candidate).expect("open host-local gemma4 fixture");
    let mut header_buf = Vec::new();
    let parsed = 'grow: {
        for cap in [4usize << 20, 16 << 20, 64 << 20] {
            header_buf.resize(cap, 0);
            file.seek(SeekFrom::Start(0)).expect("seek to file start");
            let read = file.read(&mut header_buf).expect("read gguf header region");
            header_buf.truncate(read);
            if let Ok(parsed) = proxima_gguf::pipe::parse_complete(&header_buf) {
                break 'grow parsed;
            }
        }
        panic!("gguf metadata region did not fit in 64 MiB");
    };
    let vocab = vocab_from_metadata(&parsed).expect("builds vocab from real gemma4 metadata");

    let prompt = "The capital of France is";
    let ids = crate::encode(prompt, &vocab).expect("encode prompt");

    let phantom_separator_id = vocab
        .token_id("\u{0120}")
        .expect("gemma4's real vocab carries a literal Ġ entry");
    assert!(
        !ids.contains(&phantom_separator_id),
        "no phantom Ġ separator (id {phantom_separator_id}) between words, got {ids:?}"
    );

    let expected_words = [
        "The",
        "\u{2581}capital",
        "\u{2581}of",
        "\u{2581}France",
        "\u{2581}is",
    ];
    let expected_ids: Vec<u32> = expected_words
        .iter()
        .map(|word| {
            vocab
                .token_id(word)
                .unwrap_or_else(|| panic!("{word:?} must be a real gemma4 vocab entry"))
        })
        .collect();
    assert_eq!(
        ids, expected_ids,
        "space must merge into the following word as its ▁ prefix, one id per word"
    );
}

/// The flint checkpoint this spec serves (`general.architecture = flint`,
/// sha256 63c2ecc4…): the tokenizer oracle was captured from it with
/// llama.cpp b12110/cd959bae9, so the vocab under test is the same one the
/// captured ids came from.
const FLINT_GGUF: &str = "flint-UD-Q4_K_XL.gguf";
const FLINT_GGUF_BYTES: u64 = 25_054_688_704;
const FLINT_TOKENIZER_IDS: &str =
    "../proxima-model-interop/tests/fixtures/flint/tokenizer_ids.json";

/// reads only the metadata region of a real gguf (the growing-buffer
/// `parse_complete` loop the openchat loader above uses), so a 25 GB checkpoint
/// costs a few MiB of reads and never touches its tensor payload
fn load_vocab_from_header_region(path: &Path) -> Vocab {
    let mut file =
        File::open(path).unwrap_or_else(|error| panic!("open real gguf fixture {path:?}: {error}"));
    let mut header = Vec::new();
    for capacity in [4usize << 20, 16 << 20, 64 << 20, 256 << 20] {
        header.resize(capacity, 0);
        file.seek(SeekFrom::Start(0)).expect("seek to gguf start");
        let read = file.read(&mut header).expect("read gguf header region");
        header.truncate(read);
        if let Ok(parsed) = proxima_gguf::pipe::parse_complete(&header) {
            return vocab_from_metadata(&parsed).expect("builds a vocab from real metadata");
        }
    }
    panic!("gguf metadata region did not fit in 256 MiB of {path:?}");
}

/// The first position where the two id runs disagree, or `None` when they are
/// identical -- the same comparison `proxima-model-interop`'s greedy-parity
/// test applies to the committed llama.cpp ids (R10), restated here because a
/// length difference must diverge at the shorter run rather than read as a
/// match. A workspace dependency the other way would be a cycle: that crate
/// depends on this one.
fn first_id_divergence(expected: &[u32], actual: &[u32]) -> Option<usize> {
    let shared = expected.len().min(actual.len());
    (0..shared)
        .find(|&index| expected[index] != actual[index])
        .or_else(|| (expected.len() != actual.len()).then_some(shared))
}

/// The captured tokenizer record: the sample text llama.cpp tokenized and the
/// ids it produced, with the build and command that produced them.
fn flint_tokenizer_capture() -> (String, Vec<u32>) {
    let text = std::fs::read_to_string(FLINT_TOKENIZER_IDS)
        .unwrap_or_else(|error| panic!("read {FLINT_TOKENIZER_IDS}: {error}"));
    let records: serde_json::Value = serde_json::from_str(&text)
        .unwrap_or_else(|error| panic!("{FLINT_TOKENIZER_IDS} is not json: {error}"));
    let record = records
        .as_array()
        .and_then(|records| records.first())
        .unwrap_or_else(|| panic!("{FLINT_TOKENIZER_IDS} holds no capture record"));
    let sample = record["text"]
        .as_str()
        .unwrap_or_else(|| panic!("{FLINT_TOKENIZER_IDS}: the record has no text"))
        .to_owned();
    let ids = record["ids"]
        .as_array()
        .unwrap_or_else(|| panic!("{FLINT_TOKENIZER_IDS}: the record has no ids array"))
        .iter()
        .map(|raw| {
            u32::try_from(
                raw.as_u64()
                    .unwrap_or_else(|| panic!("{FLINT_TOKENIZER_IDS}: an id is not an integer")),
            )
            .unwrap_or_else(|error| panic!("{FLINT_TOKENIZER_IDS}: {error}"))
        })
        .collect();
    (sample, ids)
}

/// the ids llama.cpp b12110 produced for the shared contraction text, captured
/// with the same command as the rest of `llama-pre-tokenize`; the split under
/// test and the llama3 one disagree on it, the captured sample sentence alone
/// they do not
const FLINT_CONTRACTIONS_TEXT: &str =
    include_str!("../../tests/fixtures/llama-pre-tokenize/texts/arithmetic_with_contractions.txt");
const FLINT_CONTRACTIONS_IDS: &str =
    include_str!("../../tests/fixtures/llama-pre-tokenize/flint/arithmetic_with_contractions.ids");

fn flint_contractions_ids() -> Vec<u32> {
    serde_json::from_str(FLINT_CONTRACTIONS_IDS)
        .unwrap_or_else(|error| panic!("flint contractions ids are not json: {error}"))
}

/// R9/AC11: `tokenizer.ggml.pre = "flint"` resolves to the flint pre-split,
/// encoding that checkpoint's own sample text reproduces llama.cpp b12110's ids
/// exactly and decodes back to the same text, and so does a text the flint and
/// llama3 splits tokenize differently -- the sample sentence alone is
/// reproduced by the llama3 split too, so it cannot show which rule ran.
#[test]
fn versailles_flint_pre_reads_the_gguf_and_reproduces_the_llama_cpp_ids() {
    let path = proxima_gguf::checkpoint_resolver::require_checkpoint(
        "PROXIMA_FLINT_GGUF",
        FLINT_GGUF,
        FLINT_GGUF_BYTES,
    );
    let vocab = load_vocab_from_header_region(&path);
    assert_eq!(
        vocab.pre_type(),
        PreType::Flint,
        "tokenizer.ggml.pre = \"flint\" on this checkpoint"
    );
    assert_eq!(vocab.len(), 150_144, "the captured token array length");

    let (sample, captured_ids) = flint_tokenizer_capture();
    assert_eq!(captured_ids.len(), 22, "the capture is a 22-id run");

    let ids = crate::encode(&sample, &vocab).expect("encodes the captured sample text");
    if let Some(index) = first_id_divergence(&captured_ids, &ids) {
        panic!("id {index} differs: llama.cpp {captured_ids:?}, ours {ids:?} for {sample:?}");
    }

    let decoded = crate::decode(&ids, &vocab).expect("decodes the captured sample text");
    assert_eq!(decoded, sample, "decode must recover the exact sample text");

    let contractions_ids = flint_contractions_ids();
    let contractions = crate::encode(FLINT_CONTRACTIONS_TEXT, &vocab)
        .expect("encodes the captured contraction text");
    if let Some(index) = first_id_divergence(&contractions_ids, &contractions) {
        panic!(
            "contraction text id {index} differs: llama.cpp {contractions_ids:?}, ours \
             {contractions:?} for {FLINT_CONTRACTIONS_TEXT:?}"
        );
    }
}

/// AC17, the control AC11 is measured against: the captured ids pass that same
/// comparison as their own reference, it reports a single planted id and a
/// truncated run, and the same comparison rejects the llama3 split on a text
/// the two rules disagree about -- so a mapping onto that rule cannot pass.
#[test]
fn versailles_control_flint_tokenizer_rejects_a_perturbed_id_run() {
    let (_, captured_ids) = flint_tokenizer_capture();
    assert!(
        captured_ids.len() > 7,
        "the capture is {} ids, too short to plant one at index 7",
        captured_ids.len()
    );

    assert_eq!(
        first_id_divergence(&captured_ids, &captured_ids),
        None,
        "the captured ids pass the comparison as their own reference"
    );

    let mut planted = captured_ids.clone();
    planted[7] ^= 1;
    assert_eq!(
        first_id_divergence(&captured_ids, &planted),
        Some(7),
        "a comparison that cannot name a planted divergence proves nothing"
    );
    assert_eq!(
        first_id_divergence(&captured_ids, &captured_ids[..captured_ids.len() - 1]),
        Some(captured_ids.len() - 1),
        "a truncated run diverges at the shorter length, not at a false match"
    );

    let path = proxima_gguf::checkpoint_resolver::require_checkpoint(
        "PROXIMA_FLINT_GGUF",
        FLINT_GGUF,
        FLINT_GGUF_BYTES,
    );
    let vocab = load_vocab_from_header_region(&path);
    let contractions_ids = flint_contractions_ids();
    let under_the_llama3_rule = crate::encode(
        FLINT_CONTRACTIONS_TEXT,
        &vocab.with_pre_type(PreType::GroupedDigits),
    )
    .expect("encodes the contraction text under the llama3 split");
    assert!(
        first_id_divergence(&contractions_ids, &under_the_llama3_rule).is_some(),
        "the llama3 split must not reproduce these ids, or the comparison proves nothing about \
         the flint rule"
    );

    // the two splits differ on the attached possessive, not on case: llama.cpp
    // collapses every letter category to one byte before matching, so a case
    // change is never a boundary
    assert_eq!(
        crate::pretokenize::pretokenize("AbcDef", PreType::Flint),
        crate::pretokenize::pretokenize("AbcDef", PreType::GroupedDigits),
        "the collapsed class means case changes are not boundaries in this rule"
    );
    assert_ne!(
        crate::pretokenize::pretokenize("don't", PreType::Flint),
        crate::pretokenize::pretokenize("don't", PreType::GroupedDigits),
        "but a possessive stays on its word, where llama3 splits it off"
    );
}

/// The ollama `gemma4:e2b-it-qat` model blob (manifest
/// `~/.ollama/models/manifests/registry.ollama.ai/library/gemma4/e2b-it-qat`),
/// the same file and env var `tests/versailles_gemma4_oracle.rs` resolves.
const GEMMA4_E2B_BLOB_SHA256: &str =
    "3646b4c147cd235a44d91df1546d3b7d8e29b547dbe4e1f80856419aa455e6fd";

/// The real gemma4-E2B checkpoint, resolved exactly as the gemma4 oracle test
/// does (`PROXIMA_GEMMA4_ORACLE_GGUF`, else the ollama blob). Fails loudly
/// when the file is missing: this fixture is host-local and a silent skip
/// would read as a pass.
fn real_gemma4_parsed() -> ParsedGguf {
    let home = std::env::var("HOME").expect("HOME is set");
    let path = host_checkpoint(
        "PROXIMA_GEMMA4_ORACLE_GGUF",
        &format!("{home}/.ollama/models/blobs/sha256-{GEMMA4_E2B_BLOB_SHA256}"),
    );
    let mut file = File::open(&path).expect("gemma4 E2B blob must exist");
    let mut header_buf = Vec::new();
    for cap in [4usize << 20, 16 << 20, 64 << 20] {
        header_buf.resize(cap, 0);
        file.seek(SeekFrom::Start(0)).expect("seek to file start");
        let read = file.read(&mut header_buf).expect("read gguf header region");
        header_buf.truncate(read);
        if let Ok(parsed) = proxima_gguf::pipe::parse_complete(&header_buf) {
            return parsed;
        }
    }
    panic!("gguf metadata region did not fit in 64 MiB");
}

#[test]
fn versailles_real_gemma4_blob_declares_itself_the_e2b_checkpoint() {
    let parsed = real_gemma4_parsed();
    let name = match parsed.metadata_value("general.name") {
        Some(MetadataValue::String(name)) => name.clone(),
        other => panic!("general.name is not a string: {other:?}"),
    };
    assert!(name.contains("2B"), "general.name is {name:?}, not a 2B model");
    assert_eq!(
        parsed.metadata_value("general.architecture"),
        Some(&MetadataValue::String(String::from("gemma4"))),
    );
    let home = std::env::var("HOME").expect("HOME is set");
    let manifest = std::fs::read_to_string(format!(
        "{home}/.ollama/models/manifests/registry.ollama.ai/library/gemma4/e2b-it-qat"
    ))
    .expect("ollama gemma4:e2b-it-qat manifest names the blob");
    assert!(manifest.contains(GEMMA4_E2B_BLOB_SHA256));
}

/// llama.cpp ba3c05f71 loads this file with EOG = {1 `<eos>`, 50
/// `<|tool_response>`, 106 `<turn|>`} (verbose log, "printing all EOG
/// tokens"). Here 1 comes from `tokenizer.ggml.eos_token_id` and 50/106 from
/// the tail of the file's own chat template; no built-in list is consulted.
#[test]
fn versailles_real_gemma4_eog_set_is_inferred_from_keys_and_chat_template() {
    let parsed = real_gemma4_parsed();
    let vocab = vocab_from_metadata(&parsed).expect("builds vocab from real gemma4 metadata");

    assert_eq!(vocab.eog_token_ids(), &[1, 50, 106]);
    assert!(!vocab.is_eog(212), "</s> is not in the template tail");
    assert_eq!(
        [1, 50, 106].map(|token_id| vocab.token_str(token_id)),
        [Some("<eos>"), Some("<|tool_response>"), Some("<turn|>")]
    );
    assert_eq!(
        [1, 50, 106].map(|token_id| vocab.token_type(token_id)),
        [
            Some(TokenType::Control),
            Some(TokenType::UserDefined),
            Some(TokenType::Control)
        ],
        "token type is not the signal: 50 is user-defined and 105 `<|turn>` is control yet not an eog id"
    );
}

#[test]
fn versailles_real_gemma4_config_remove_overrides_the_inferred_tool_response_marker() {
    let parsed = real_gemma4_parsed();
    let config = TokenizerConfig::builder()
        .eog_remove(vec![String::from("<|tool_response>")])
        .build();
    let vocab = vocab_from_metadata_with(&parsed, &config).expect("builds vocab with override");

    assert_eq!(vocab.eog_token_ids(), &[1, 106]);
}

#[test]
fn versailles_real_gemma4_config_add_extends_the_set_beyond_inference() {
    let parsed = real_gemma4_parsed();
    let config = TokenizerConfig::builder()
        .eog_add(vec![String::from("<|turn>")])
        .build();
    let vocab = vocab_from_metadata_with(&parsed, &config).expect("builds vocab with override");

    assert_eq!(vocab.eog_token_ids(), &[1, 50, 105, 106]);
}
