//! Typed failures. Every malformed-input or malformed-vocab path returns
//! one of these — never a panic, never a silent drop.

use alloc::string::String;

use thiserror::Error;

/// Everything that can go wrong building a [`crate::vocab::Vocab`] or
/// running encode/decode over one.
#[derive(Debug, Error, PartialEq, Eq, Clone)]
pub enum TokenizerError {
    #[error("vocab is missing the base byte token for byte {byte} (display char {display:?})")]
    MissingBaseByteToken { byte: u8, display: char },

    #[error("merge rule {index} ('{left} {right}') references a token not in the vocab")]
    UnresolvedMerge {
        index: usize,
        left: String,
        right: String,
    },

    #[error("merge rule {index} produces token '{merged}', which is not in the vocab")]
    UnresolvedMergeResult { index: usize, merged: String },

    #[error("merge rule {index} ('{merge}') is not a single space-separated pair")]
    MalformedMergeRule { index: usize, merge: String },

    #[error("token id {token_id} is out of range for a vocab of size {vocab_len}")]
    TokenIdOutOfRange { token_id: u32, vocab_len: usize },

    #[error("decoded bytes are not valid utf-8")]
    InvalidUtf8,

    #[error("input is {len} bytes, which exceeds this tokenizer's configured limit of {limit}")]
    InputTooLarge { len: usize, limit: usize },

    #[error("gguf metadata is missing required tokenizer key '{key}'")]
    MissingMetadataKey { key: &'static str },

    #[error("gguf metadata key '{key}' has the wrong type for a tokenizer field")]
    WrongMetadataType { key: &'static str },

    #[error(
        "gguf metadata arrays 'tokenizer.ggml.tokens' (len {tokens_len}) and 'tokenizer.ggml.token_type' (len {token_type_len}) disagree in length"
    )]
    TokenArrayLengthMismatch {
        tokens_len: usize,
        token_type_len: usize,
    },

    #[error(
        "gguf metadata arrays 'tokenizer.ggml.tokens' (len {tokens_len}) and 'tokenizer.ggml.scores' (len {scores_len}) disagree in length"
    )]
    ScoreArrayLengthMismatch {
        tokens_len: usize,
        scores_len: usize,
    },

    #[error("gguf tokenizer.ggml.model '{model}' is not a tokenizer family this crate supports")]
    UnsupportedTokenizerModel { model: String },

    #[error("gguf tokenizer.ggml.pre '{pre}' is not a pre-tokenizer this crate expresses exactly")]
    UnsupportedPreTokenizer { pre: String },

    #[error(
        "hf tokenizer.json is not valid json, or is missing model.vocab/model.merges: {reason}"
    )]
    MalformedHfTokenizerJson { reason: String },

    #[error("hf tokenizer.json cannot be written from this vocab: {reason}")]
    HfTokenizerJsonWrite { reason: String },

    #[error("hf tokenizer.json pre_tokenizer is not one this crate expresses exactly: {kind}")]
    UnsupportedHfPreTokenizer { kind: String },

    #[error("gbnf syntax error at byte {offset}: expecting {expected}")]
    Syntax {
        offset: usize,
        expected: &'static str,
    },

    #[error("gbnf grammar references rule '{name}', which is never defined")]
    UndefinedRule { name: String },

    #[error("gbnf grammar has no 'root' rule")]
    MissingRootRule,

    #[error("gbnf rule '{rule}' is left-recursive, which a token-level automaton cannot express")]
    LeftRecursion { rule: String },

    #[error("gbnf repetition of {count} exceeds the limit of {limit}")]
    RepetitionTooLarge { count: u64, limit: usize },

    #[error(
        "gbnf token terminal at byte {offset} needs a vocabulary, which the rule ir does not carry"
    )]
    TokenTerminal { offset: usize },

    #[error(
        "lazy grammar with {triggers} trigger pattern(s) is not supported: constraint is applied from the first token"
    )]
    LazyGrammar { triggers: usize },

    #[error("grammar automaton needs more than the {cap} states it is capped at")]
    StateCap { cap: usize },

    #[error("grammar automaton tables need {bytes} bytes, over the budget of {budget}")]
    TableBudget { bytes: usize, budget: usize },
}
