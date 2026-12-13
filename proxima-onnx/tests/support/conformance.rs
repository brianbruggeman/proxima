//! Conformance runner over ONNX's backend node tests.
//!
//! One test directory is laid out as `model.onnx` plus
//! `test_data_set_<k>/input_<i>.pb` and `output_<i>.pb`, each file one bare
//! `TensorProto`. [`run_node_test`] composes the pieces this crate already
//! ships and adds no evaluator and no decoder of its own: [`parse_complete`]
//! for the model, [`decode_tensor`] for each `.pb`, [`lower_graph`] to a
//! [`proxima_tensor::Lowered`] and [`proxima_tensor::cpu::evaluate_named`]
//! for the CPU reference, bound the way `examples/bge_eval.rs` binds it.
//!
//! The runner is the instrument, not the fix: an op `lower_graph` lacks is
//! [`Outcome::Unsupported`], an evaluator rejection is [`Outcome::Error`] at
//! [`Stage::Evaluate`] (or [`Outcome::Panic`] if it panicked), and a test whose expected output is not `FLOAT` is
//! [`Outcome::Error`] at [`Stage::Compare`] -- the evaluator carries every
//! buffer as one float width, so a non-float comparison would be a guess, never a pass.
//!
//! Teaching pointer: run it over a whole suite with
//! `cargo run -p proxima-onnx --example onnx_conformance -- <node-dir>`.
//!
//! The concerns sit in `conformance/`: the outcome types, the suite walk, the
//! `.pb` decode, the per-data-set input split, graph lowering, evaluation and
//! output comparison.

// each includer (the example, the runner test) uses a different part
#![allow(dead_code)]

#[path = "conformance/evaluation.rs"]
mod evaluation;
#[path = "evaluator.rs"]
pub mod evaluator;
#[path = "conformance/feed_decode.rs"]
mod feed_decode;
#[path = "conformance/graph_lowering.rs"]
mod graph_lowering;
#[path = "conformance/input_split.rs"]
mod input_split;
#[path = "map_feed.rs"]
mod map_feed;
#[path = "conformance/outcome_types.rs"]
mod outcome_types;
#[path = "conformance/output_comparison.rs"]
mod output_comparison;
#[path = "conformance/suite_walk.rs"]
mod suite_walk;

pub use suite_walk::*;

#[cfg(test)]
#[path = "conformance/test_fixtures.rs"]
mod test_fixtures;

#[cfg(test)]
#[path = "conformance/runner_tests.rs"]
mod runner_tests;

#[cfg(test)]
#[path = "seam_tests.rs"]
mod seam_tests;
