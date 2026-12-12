//! Pre-tokenizer parity against llama.cpp (commit f1ea20621) token ids for
//! digit-heavy real text, vendored under `tests/fixtures/llama-pre-tokenize/`
//! (see its README for the exact `llama-tokenize` command). llama.cpp is the
//! oracle for the fixtures only; it is never a runtime dependency. Each test
//! loads a real GGUF vocab from the Ollama store (or llama.cpp's vocab-only
//! fixture) and panics when it is absent: a test that cannot load its vocab
//! has asserted nothing.

#![cfg(feature = "gguf")]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::PathBuf;

use proxima_tokenizer::pretokenize::PreType;
use proxima_tokenizer::{Vocab, encode, gguf::vocab_from_metadata};

const LLAMA_BPE_VOCAB: &str =
    "ggml-vocab-llama-bpe.gguf";
// HF TheBloke/deepseek-coder-33B-instruct-GGUF x-linked-size 18891923456, x-linked-etag (sha256) 85805281d0431bb3d1dcd41b4b4811a17a09c5e0289a364d8d1a1b9ee2f6dd10
const DEEPSEEK_CODER_33B_NO_PRE: &str = "/mnt/data5/models/deepseek-coder-33b-instruct.Q4_K_S.gguf";
const DEEPSEEK_CODER_33B_BYTES: u64 = 18_891_923_456;
const QWEN2_BLOB_SHA256: &str = "c5396e06af294bd101b30dce59131a76d2b773e76950acc870eda801d3ab0515";
const QWEN3_BLOB_SHA256: &str = "a3de86cd1c132c822487ededd47a324c50491393e6565cd14bafa40d0b8e686f";
// afb707b6 is gone from the registry; checkpoints.toml re-pinned qwen35 to this blob, and the llama oracle ids are asserted against it
const QWEN35_BLOB_SHA256: &str = "889ea3b9143cdc32146c7d530ce5f3d452ec18069086f6f4167ce9ae72a9691f";
const QWEN35MOE_BLOB_SHA256: &str =
    "f5ee307a2982106a6eb82b62b2c00b575c9072145a759ae4660378acda8dcf2d";
const GRANITE_MOE_BLOB_SHA256: &str =
    "cd60b3e8bb445d4c05e0b0b99b1bb41e8bb77211b161e783c71931168131df80";

fn ollama_blob(sha256: &str) -> PathBuf {
    proxima_gguf::checkpoint_resolver::require_checkpoint(
        &format!("PROXIMA_GGUF_{}", &sha256[..8]),
        &format!("/mnt/data5/ollama/blobs/sha256-{sha256}"),
        0,
    )
}

fn load_vocab(path: &PathBuf) -> Vocab {
    let mut file = File::open(path).unwrap_or_else(|error| panic!("open {path:?}: {error}"));
    let mut header = Vec::new();
    for capacity in [4usize << 20, 16 << 20, 64 << 20] {
        header.resize(capacity, 0);
        file.seek(SeekFrom::Start(0)).expect("seek to gguf start");
        let read = file.read(&mut header).expect("read gguf header region");
        header.truncate(read);
        if let Ok(parsed) = proxima_gguf::pipe::parse_complete(&header) {
            return vocab_from_metadata(&parsed).expect("vocab from real gguf metadata");
        }
    }
    panic!("gguf metadata region did not fit in 64 MiB of {path:?}");
}

fn parse_ids(text: &str) -> Vec<u32> {
    text.trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .split(',')
        .map(|id| id.trim().parse().expect("fixture id parses"))
        .collect()
}

macro_rules! family_cases {
    ($family:literal) => {
        [
            case!($family, "arithmetic_with_contractions"),
            case!($family, "code_with_numbers"),
            case!($family, "combining_marks_with_digits"),
            case!($family, "csv_rows"),
            case!($family, "dates_times"),
            case!($family, "digit_run_lengths"),
            case!($family, "indic_thai_arabic_with_marks"),
            case!($family, "large_and_decimal_numbers"),
            case!($family, "non_ascii_digits"),
            case!($family, "phone_numbers"),
            case!($family, "prices_invoice"),
            case!($family, "roman_numerals_and_circled_symbols"),
            case!($family, "version_strings"),
        ]
    };
}

macro_rules! case {
    ($family:literal, $name:literal) => {
        (
            $name,
            include_str!(concat!("fixtures/llama-pre-tokenize/texts/", $name, ".txt")),
            include_str!(concat!(
                "fixtures/llama-pre-tokenize/",
                $family,
                "/",
                $name,
                ".ids"
            )),
        )
    };
}

fn assert_family_matches_llama(vocab: &Vocab, expected_pre: PreType, cases: &[(&str, &str, &str)]) {
    assert_eq!(cases.len(), 13, "every vendored text is exercised");
    let mismatched: Vec<&str> = cases
        .iter()
        .filter(|(_, text, expected_ids)| {
            encode(text, vocab).expect("encodes") != parse_ids(expected_ids)
        })
        .map(|(name, _, _)| *name)
        .collect();
    assert!(
        mismatched.is_empty(),
        "ids differ from llama.cpp on {mismatched:?}"
    );
    assert_eq!(
        vocab.pre_type(),
        expected_pre,
        "pre type read from the gguf"
    );
}

#[test]
fn llama3_digits_group_in_threes_like_llama() {
    let vocab = load_vocab(&proxima_gguf::checkpoint_resolver::require_checkpoint(
        "PROXIMA_LLAMA_BPE_VOCAB_GGUF",
        LLAMA_BPE_VOCAB,
        7_818_140,
    ));
    assert_family_matches_llama(&vocab, PreType::GroupedDigits, &family_cases!("llama3"));
}

#[test]
fn qwen2_digits_split_one_per_token_like_llama() {
    let vocab = load_vocab(&ollama_blob(QWEN2_BLOB_SHA256));
    assert_family_matches_llama(&vocab, PreType::SingleDigit, &family_cases!("qwen2"));
}

#[test]
fn qwen3_digits_split_one_per_token_like_llama() {
    let vocab = load_vocab(&ollama_blob(QWEN3_BLOB_SHA256));
    assert_family_matches_llama(&vocab, PreType::SingleDigit, &family_cases!("qwen3"));
}

#[test]
fn qwen35_digits_split_one_per_token_and_marks_join_words_like_llama() {
    let vocab = load_vocab(&ollama_blob(QWEN35_BLOB_SHA256));
    assert_family_matches_llama(&vocab, PreType::SingleDigitMarks, &family_cases!("qwen35"));
}

#[test]
fn qwen35moe_digits_split_one_per_token_and_marks_join_words_like_llama() {
    let vocab = load_vocab(&ollama_blob(QWEN35MOE_BLOB_SHA256));
    assert_family_matches_llama(
        &vocab,
        PreType::SingleDigitMarks,
        &family_cases!("qwen35moe"),
    );
}

#[test]
fn granite_refact_vocabulary_isolates_digits_like_llama() {
    let vocab = load_vocab(&ollama_blob(GRANITE_MOE_BLOB_SHA256));
    assert_family_matches_llama(
        &vocab,
        PreType::DigitIsolatedGpt2,
        &family_cases!("granite_moe"),
    );
}

#[test]
fn deepseek_coder_without_a_pre_key_uses_the_default_split_like_llama() {
    let path = proxima_gguf::checkpoint_resolver::require_checkpoint(
        "PROXIMA_DEEPSEEK_CODER_33B_GGUF",
        DEEPSEEK_CODER_33B_NO_PRE,
        DEEPSEEK_CODER_33B_BYTES,
    );
    let vocab = load_vocab(&path);
    assert_family_matches_llama(
        &vocab,
        PreType::Default,
        &family_cases!("deepseek_coder_33b_no_pre"),
    );
}

fn host_local_vector_vocab(name: &str) -> PathBuf {
    proxima_gguf::checkpoint_resolver::require_checkpoint(
        &format!("PROXIMA_VOCAB_{}_GGUF", name.to_uppercase()),
        &format!("ggml-vocab-{name}.gguf"),
        0,
    )
}

#[test]
fn digit_isolated_gpt2_splits_every_digit_like_llama_starcoder() {
    let vocab = load_vocab(&host_local_vector_vocab("starcoder"));
    assert_family_matches_llama(
        &vocab,
        PreType::DigitIsolatedGpt2,
        &family_cases!("starcoder"),
    );
}

#[test]
fn digit_isolated_gpt2_splits_every_digit_like_llama_refact() {
    let vocab = load_vocab(&host_local_vector_vocab("refact"));
    assert_family_matches_llama(&vocab, PreType::DigitIsolatedGpt2, &family_cases!("refact"));
}

macro_rules! non_ascii_digit_cases {
    ($family:literal) => {
        [
            non_ascii_digit_case!($family, "arabic_indic_digit_runs"),
            non_ascii_digit_case!($family, "ascii_beside_non_ascii_digits"),
            non_ascii_digit_case!($family, "devanagari_digit_runs"),
            non_ascii_digit_case!($family, "fullwidth_digit_runs"),
            non_ascii_digit_case!($family, "superscript_fraction_runs"),
        ]
    };
}

macro_rules! non_ascii_digit_case {
    ($family:literal, $name:literal) => {
        (
            $name,
            include_str!(concat!(
                "fixtures/llama-pre-tokenize/texts_non_ascii_digits/",
                $name,
                ".txt"
            )),
            include_str!(concat!(
                "fixtures/llama-pre-tokenize/",
                $family,
                "/",
                $name,
                ".ids"
            )),
        )
    };
}

fn assert_non_ascii_digit_runs_match_llama(vocab: &Vocab, cases: &[(&str, &str, &str)]) {
    assert_eq!(cases.len(), 5, "every non-ASCII digit text is exercised");
    let mismatched: Vec<&str> = cases
        .iter()
        .filter(|(_, text, expected_ids)| {
            encode(text, vocab).expect("encodes") != parse_ids(expected_ids)
        })
        .map(|(name, _, _)| *name)
        .collect();
    assert!(
        mismatched.is_empty(),
        "ids differ from llama.cpp on {mismatched:?}"
    );
}

#[test]
fn digit_isolated_gpt2_splits_non_ascii_digit_runs_like_llama_starcoder() {
    let vocab = load_vocab(&host_local_vector_vocab("starcoder"));
    assert_non_ascii_digit_runs_match_llama(&vocab, &non_ascii_digit_cases!("starcoder"));
}

#[test]
fn digit_isolated_gpt2_splits_non_ascii_digit_runs_like_llama_refact() {
    let vocab = load_vocab(&host_local_vector_vocab("refact"));
    assert_non_ascii_digit_runs_match_llama(&vocab, &non_ascii_digit_cases!("refact"));
}

/// `LLAMA_VOCAB_PRE_TYPE_FLINT` (`tokenizer.ggml.pre = "flint"`, oracle
/// llama.cpp b12110/cd959bae9 -- the pre type does not exist at f1ea20621):
/// digit runs of three, CJK runs, then letter-or-mark words that keep their
/// possessive suffix attached. The contractions and the mark-bearing cases are
/// where this rule and the llama3 one part company, which is why the shared
/// text set has both.
#[test]
fn flint_keeps_possessives_and_marks_on_the_word_like_llama() {
    let path = proxima_gguf::checkpoint_resolver::require_checkpoint(
        "PROXIMA_FLINT_GGUF",
        "flint-UD-Q4_K_XL.gguf",
        25_054_688_704,
    );
    let vocab = load_vocab(&path);
    assert_family_matches_llama(&vocab, PreType::Flint, &family_cases!("flint"));
}

macro_rules! bench_case {
    ($family:literal, $name:literal) => {
        (
            $name,
            include_str!(concat!(
                "fixtures/llama-pre-tokenize/texts_bench_prompts/",
                $name,
                ".txt"
            )),
            include_str!(concat!(
                "fixtures/llama-pre-tokenize/",
                $family,
                "/",
                $name,
                ".ids"
            )),
        )
    };
}

macro_rules! bench_cases {
    ($family:literal) => {
        [
            bench_case!($family, "bench_short"),
            bench_case!($family, "bench_long"),
        ]
    };
}

macro_rules! whole_token_case {
    ($family:literal, $name:literal) => {
        (
            $name,
            include_str!(concat!(
                "fixtures/llama-pre-tokenize/texts_whole_tokens/",
                $name,
                ".txt"
            )),
            include_str!(concat!(
                "fixtures/llama-pre-tokenize/",
                $family,
                "/",
                $name,
                ".ids"
            )),
        )
    };
}

fn assert_ignore_merges_cases(vocab: &Vocab, cases: &[(&str, &str, &str)]) {
    assert_eq!(cases.len(), 16, "every vendored text is exercised");
    let mismatched: Vec<&str> = cases
        .iter()
        .filter(|(_, text, expected_ids)| {
            encode(text, vocab).expect("encodes") != parse_ids(expected_ids)
        })
        .map(|(name, _, _)| *name)
        .collect();
    assert!(mismatched.is_empty(), "ids differ on {mismatched:?}");
    assert_eq!(
        vocab.pre_type(),
        PreType::SingleDigitMarks,
        "pre type read from the gguf"
    );
    assert!(
        vocab.ignores_merges(),
        "ignore_merges read from the gguf pre value"
    );
}

#[test]
#[ignore = "needs PROXIMA_HYPER_CONNECTION_GGUF: a 35 GB checkpoint not vendored"]
fn whole_vocabulary_pretokens_skip_merges_like_llama() {
    let named = std::env::var_os("PROXIMA_HYPER_CONNECTION_GGUF")
        .expect("PROXIMA_HYPER_CONNECTION_GGUF names the checkpoint to load");
    let vocab = load_vocab(&PathBuf::from(named));
    let mut cases = family_cases!("single_digit_marks_ignore_merges").to_vec();
    cases.extend(bench_cases!("single_digit_marks_ignore_merges"));
    cases.push(whole_token_case!(
        "single_digit_marks_ignore_merges",
        "merges_unreachable"
    ));
    assert_ignore_merges_cases(&vocab, &cases);
}

#[test]
#[ignore = "needs PROXIMA_HYPER_CONNECTION_GGUF: a 35 GB checkpoint not vendored"]
fn whole_tokens_differ_from_llama_without_ignore_merges() {
    let named = std::env::var_os("PROXIMA_HYPER_CONNECTION_GGUF")
        .expect("PROXIMA_HYPER_CONNECTION_GGUF names the checkpoint to load");
    let vocab = load_vocab(&PathBuf::from(named)).with_ignore_merges(false);
    let text =
        include_str!("fixtures/llama-pre-tokenize/texts_whole_tokens/merges_unreachable.txt");
    let expected_ids = include_str!(
        "fixtures/llama-pre-tokenize/single_digit_marks_ignore_merges/merges_unreachable.ids"
    );
    assert_ne!(
        encode(text, &vocab).expect("encodes"),
        parse_ids(expected_ids),
        "without ignore_merges the ids differ from llama.cpp: the flag is necessary"
    );
}

const MERGES_UNREACHABLE_WHOLE_TOKENS: usize = 201;

fn single_piece_token(vocab: &Vocab, token_id: u32) -> Option<(&[u8], &str)> {
    let bytes = vocab.token_bytes(token_id)?;
    let text = std::str::from_utf8(bytes).ok()?;
    let pieces = proxima_tokenizer::pretokenize::pretokenize(text, vocab.pre_type());
    (pieces.len() == 1).then_some((bytes, text))
}

fn merge_unreachable_tokens(vocab: &Vocab, merge_only: &Vocab) -> Vec<(u32, String, Vec<u32>)> {
    (0..vocab.len() as u32)
        .filter_map(|token_id| {
            let (bytes, text) = single_piece_token(vocab, token_id)?;
            let flagged = proxima_tokenizer::bpe::encode_pretoken(bytes, vocab).expect("encodes");
            let unflagged =
                proxima_tokenizer::bpe::encode_pretoken(bytes, merge_only).expect("encodes");
            (flagged != unflagged).then(|| (token_id, text.to_owned(), unflagged))
        })
        .collect()
}

#[test]
#[ignore = "needs PROXIMA_HYPER_CONNECTION_GGUF: a 35 GB checkpoint not vendored"]
fn vocabulary_tokens_merges_cannot_reach_are_counted() {
    let named = std::env::var_os("PROXIMA_HYPER_CONNECTION_GGUF")
        .expect("PROXIMA_HYPER_CONNECTION_GGUF names the checkpoint to load");
    let vocab = load_vocab(&PathBuf::from(named));
    let merge_only = vocab.clone().with_ignore_merges(false);
    let differing = merge_unreachable_tokens(&vocab, &merge_only);
    println!("merges-unreachable whole tokens: {}", differing.len());
    for (token_id, text, ids) in differing.iter().take(40) {
        println!("{token_id}\t{}\t{ids:?}", text.escape_debug());
    }
    assert_eq!(
        differing.len(),
        MERGES_UNREACHABLE_WHOLE_TOKENS,
        "whole tokens whose ids the merges cannot reach"
    );
}
