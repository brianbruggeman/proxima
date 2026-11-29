//! MiniCPM5 ids against Hugging Face `tokenizers` (fancy-regex) run on
//! openbmb/MiniCPM5-2B's `tokenizer.json`, sha256
//! 3e065a558a034185fe299917b398685c1facd0169a9eea1e629eb30c171fed81
//! (log: versailles `~/.cache/proxnum782/logs/783-tokref.log`), encoded with
//! no special tokens added.
//!
//! The file is read from the path named by `MINICPM5_TOKENIZER_JSON` and the
//! test stays ignored; it panics with the missing path when run without it.
//! The tokenizer is not vendored.

#![cfg(feature = "hf")]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::fs;
use std::path::PathBuf;

use proxima_tokenizer::hf::vocab_from_tokenizer_json;
use proxima_tokenizer::pretokenize::PreType;
use proxima_tokenizer::{Vocab, encode};

const TOKENIZER_JSON_ENV: &str = "MINICPM5_TOKENIZER_JSON";
const TOKENIZER_JSON_ABSENT: &str = "openbmb/MiniCPM5-2B's tokenizer.json";

const HF_CASES: [(&str, &[u32]); 7] = [
    ("a  12", &[86, 282, 627]),
    ("12345678 apples", &[5645, 12740, 1877, 34145]),
    ("I'll've they're", &[62, 2305, 2668, 699, 2093]),
    ("你好，世界", &[75828, 68572]),
    (
        "line one\n\n  line two",
        &[1424, 678, 130063, 242, 1792, 947],
    ),
    ("!!! ... ???", &[48548, 3392, 7168, 23572]),
    (" leading space word", &[5855, 2735, 3464]),
];

fn host_local_tokenizer_json() -> PathBuf {
    let path = std::env::var(TOKENIZER_JSON_ENV)
        .unwrap_or_else(|_| panic!("set {TOKENIZER_JSON_ENV} to {TOKENIZER_JSON_ABSENT}"));
    let path = PathBuf::from(path);
    assert!(
        path.exists(),
        "{path:?} is absent; {TOKENIZER_JSON_ENV} must name {TOKENIZER_JSON_ABSENT}"
    );
    path
}

fn minicpm5_vocab() -> Vocab {
    let path = host_local_tokenizer_json();
    let bytes = fs::read(&path).unwrap_or_else(|error| panic!("read {path:?}: {error}"));
    vocab_from_tokenizer_json(&bytes, None, None, None)
        .expect("vocab from minicpm5 tokenizer.json")
        .with_pre_type(PreType::MiniCpm5)
}

#[test]
#[ignore = "needs MINICPM5_TOKENIZER_JSON: openbmb/MiniCPM5-2B tokenizer.json is not vendored"]
fn minicpm5_pre_split_tokenizes_hf_reference_ids_exactly() {
    let vocab = minicpm5_vocab();
    assert_eq!(HF_CASES.len(), 7, "hf reference case count");
    let mismatched: Vec<(&str, Vec<u32>)> = HF_CASES
        .iter()
        .map(|(input, expected)| (*input, *expected, encode(input, &vocab).expect("encodes")))
        .filter(|(_, expected, actual)| expected != &actual.as_slice())
        .map(|(input, _, actual)| (input, actual))
        .collect();
    assert!(
        mismatched.is_empty(),
        "ids differ from Hugging Face tokenizers on {mismatched:?}"
    );
    eprintln!("VECTORS minicpm5: {} cases asserted", HF_CASES.len());
}
