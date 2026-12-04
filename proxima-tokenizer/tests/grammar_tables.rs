//! Design gate for 840.3b: the compiled automaton of each vendored grammar over
//! the flint vocabulary (150144 tokens), at the stack depth llama.cpp b11671's
//! own constrained output needed, against the counts measured and recorded in
//! `specs/proxnum-840-grammar-constrained-decoding/cards/840.md`. The numbers
//! are pinned, not bounded: a change to the engine that moves one fails here
//! and the table has to be re-measured (`examples/grammar_measure.rs`).
//!
//! Needs `~/models/llm/flint-gguf/flint-UD-Q4_K_XL.gguf` and fails loudly
//! without it. json at depth 12 interns 100686 states and is the slow one:
//! the four tests take 322 s wall in a release build (`cargo val --release`,
//! log `t-tables.log`), nearly all of it json, so this binary is run with
//! `--release` and only behind the `gguf` feature.

#![cfg(feature = "gguf")]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::PathBuf;

use proxima_tokenizer::{Limits, Vocab, compile, gguf::vocab_from_metadata, lower_gbnf};

const JSON: &str = include_str!("fixtures/grammars/json.gbnf");
const ARITHMETIC: &str = include_str!("fixtures/grammars/arithmetic.gbnf");
const LIST: &str = include_str!("fixtures/grammars/list.gbnf");
const CHESS: &str = include_str!("fixtures/grammars/chess.gbnf");

fn flint_vocab() -> Vocab {
    let home = std::env::var("HOME").expect("HOME is set");
    let path = PathBuf::from(home).join("models/llm/flint-gguf/flint-UD-Q4_K_XL.gguf");
    let mut file = File::open(&path).unwrap_or_else(|error| panic!("open {path:?}: {error}"));
    let mut header = Vec::new();
    for capacity in [4usize << 20, 16 << 20, 64 << 20] {
        header.resize(capacity, 0);
        file.seek(SeekFrom::Start(0)).expect("seek to gguf start");
        let read = file.read(&mut header).expect("read gguf header region");
        header.truncate(read);
        if let Ok(parsed) = proxima_gguf::pipe::parse_complete(&header) {
            return vocab_from_metadata(&parsed).expect("vocab from flint metadata");
        }
    }
    panic!("gguf metadata region did not fit in 64 MiB of {path:?}");
}

// (states, classes, rows) at `max_depth`; the caps are set far above every
// measured count so a trip here is a real regression, not a sizing choice
fn counts(gbnf: &str, max_depth: usize) -> (usize, usize, usize) {
    let grammar = lower_gbnf(gbnf, &[]).unwrap();
    let limits = Limits { max_depth, state_cap: 1 << 22, table_budget: usize::MAX };
    let automaton = compile(&grammar, &flint_vocab(), &limits).unwrap();
    (automaton.state_count(), automaton.class_count(), automaton.row_count())
}

#[test]
fn list_at_the_depth_llama_cpp_needs_takes_26_states_31_classes_10_rows() {
    assert_eq!(counts(LIST, 3), (26, 31, 10));
}

#[test]
fn chess_at_the_depth_llama_cpp_needs_takes_119_states_35_classes_25_rows() {
    assert_eq!(counts(CHESS, 5), (119, 35, 25));
}

#[test]
fn arithmetic_at_the_depth_llama_cpp_needs_takes_97_states_40_classes_22_rows() {
    assert_eq!(counts(ARITHMETIC, 7), (97, 40, 22));
}

#[test]
fn json_at_the_depth_llama_cpp_needs_takes_100686_states_393_classes_1752_rows() {
    assert_eq!(counts(JSON, 12), (100_686, 393, 1752));
}
