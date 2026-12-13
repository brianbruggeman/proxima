//! The arena's bind (`bind::bind` at bit-exact) and the CPU step's bind
//! (`bind_step_ops` at the arena's options, no packed leaf) produce the same
//! `Vec<BoundOp>` on the real BGE-small-en-v1.5 graph, so the arena can bind
//! through the step front without changing one bound op.
//!
//! `#[ignore]`d like this crate's other real-model tests (it depends on a
//! checkout outside this repo), but never a silent pass: once run with
//! `--ignored`, an unset or missing `BGE_MODEL_PATH` fails loudly, and zero
//! bound ops compared is a failure.

#![cfg(feature = "std")]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::Path;

use proxima_numeric::NumericPolicy;
use proxima_tensor::bind::{self, LeafFormats};
use proxima_tensor::cpu::{StepOptions, bind_step_ops};
use proxima_tensor::shape;

const MODEL_PATH_ENV: &str = "BGE_MODEL_PATH";

const SEQUENCE_LENGTHS: [usize; 3] = [8, 9, 7];

#[test]
#[ignore = "depends on a real BGE-small-en-v1.5 model.onnx checkout outside this repo"]
fn the_arena_binds_exactly_as_the_step_path_on_real_bge() {
    let model_path = env::var(MODEL_PATH_ENV)
        .unwrap_or_else(|_| panic!("set {MODEL_PATH_ENV} to a local BGE-small-en-v1.5 model.onnx"));
    assert!(
        Path::new(&model_path).exists(),
        "{MODEL_PATH_ENV}={model_path:?} does not exist"
    );
    let bytes = fs::read(&model_path).expect("read bge model.onnx");
    let model = proxima_onnx::pipe::parse_complete(&bytes).expect("parse");
    let graph = model.graph.as_ref().expect("graph");
    let options = StepOptions {
        fuse_cached_attention: true,
        allow_fusion: true,
        numeric_policy: NumericPolicy::bit_exact(),
    };

    let mut ops_compared = 0usize;
    for sequence_length in SEQUENCE_LENGTHS {
        let mut pins = BTreeMap::new();
        pins.insert("batch_size", 1u64);
        pins.insert("sequence_length", sequence_length as u64);
        let lowered = proxima_onnx::lower::lower_graph_pinned(graph, &pins)
            .expect("lower BGE-small with pinned symbolic axes");
        let output = lowered
            .graph_outputs
            .first()
            .expect("last_hidden_state output")
            .1;
        let shapes = shape::infer(&lowered.program, &[]).expect("bge shapes infer");

        let arena = bind::bind(
            &lowered.program,
            &shapes,
            &[output],
            NumericPolicy::bit_exact(),
        )
        .expect("the arena's bind accepts bge");
        let (step, _) = bind_step_ops(
            &lowered.program,
            &[],
            &[output],
            options,
            &LeafFormats::none(),
            None,
        )
        .expect("the step bind accepts bge");

        assert_eq!(
            arena, step,
            "sequence {sequence_length}: the arena's bound ops differ from the step's"
        );
        ops_compared += arena.len();
    }

    assert!(
        ops_compared > 0,
        "N==0 is RED: no bound op of the real BGE graph was compared"
    );
}
