//! Build-time constants -- the no_std+alloc floor's only configuration
//! surface (mirrors `proxima-gguf/src/sized.rs`'s tier-2 pattern: constants
//! ARE the config below `std`). `proxima-tokenizer.toml` is the single source;
//! `build.rs` resolves each `[section].key` against a
//! `PROXIMA_TOKENIZER_<SECTION>_<KEY>` environment override and emits the
//! constants below, so a target is retuned by a rebuild, never a fork. At
//! `std`, [`crate::config::TokenizerConfig`] seeds its runtime default from
//! this, never re-declaring the value, so the two can never drift apart
//! (`default_tracks_the_sized_floor` in `config.rs` pins the invariant).
//!
//! Generated constants and the key each reads:
//!
//! - `MAX_INPUT_BYTES`: `[encode].max_input_bytes`
//! - `MAX_RECENT_TOKENS`: `[sample].max_recent_tokens`
//! - `MAX_GRAMMAR_REPETITION`: `[grammar].max_repetition`
//! - `GRAMMAR_MAX_DEPTH`, `GRAMMAR_STATE_CAP`, `GRAMMAR_TABLE_BUDGET`: the
//!   [`crate::Limits`] defaults, `[grammar].max_depth`, `state_cap`,
//!   `table_budget`
//!
//! Each key's meaning and the cost of moving it is documented beside it in the
//! TOML.

include!(concat!(env!("OUT_DIR"), "/proxima_tokenizer_sized.rs"));
