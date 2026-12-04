//! Synthetic graphs through the shared path: a two-layer MLP against hand-computed softmax values, an
//! affine-then-relu graph over a symbolic batch pinned at three extents, and a graph naming a value that
//! does not exist, which the lowering must refuse by that value's name.
//!
//! Models are built as `proxima_onnx` message structs and encoded with `write_model_proto`, so the
//! shared path parses real wire bytes.

#![cfg(feature = "onnx-door")]
// every expect below runs against a model this file builds itself; a failure
// there IS the test failing, not a case to recover.
#![allow(clippy::unwrap_used, clippy::expect_used)]

#[path = "support/mlp.rs"]
mod mlp;
#[path = "support/shared_path.rs"]
mod shared_path;

use mlp::{
    MLP_INPUT, encode, fixed, float_bytes, float_input, node, symbolic, two_layer_mlp_bytes,
    untyped_output, weights,
};
use proxima_onnx::messages::GraphProto;
use shared_path::{SharedBatch, SharedPath, Target};

const MLP_SOFTMAX: [f32; 4] = [0.599_888_4, 0.400_111_6, 0.434_749_25, 0.565_250_74];
const TOLERANCE: f32 = 1e-3;

const AFFINE_WEIGHTS: [f32; 12] = [
    1.0, 0.0, -1.0, 2.0, 0.0, 1.0, 1.0, -1.0, 2.0, -1.0, 0.0, 1.0,
];
const AFFINE_BIAS: [f32; 4] = [0.5, -0.5, 0.0, 1.0];
const AFFINE_ROWS: [[f32; 3]; 2] = [[1.0, 2.0, 3.0], [0.0, 1.0, -1.0]];
const AFFINE_RELU: [[f32; 4]; 2] = [[7.5, 0.0, 1.0, 4.0], [0.0, 1.5, 1.0, 0.0]];

fn within(actual: &[f32], expected: &[f32], tolerance: f32) -> bool {
    actual.len() == expected.len()
        && actual
            .iter()
            .zip(expected)
            .all(|(left, right)| (left - right).abs() < tolerance)
}

fn read_y(output: &shared_path::SharedOutput) -> (&[f32], &[u64]) {
    let node = output.node("y").expect("y is a declared graph output");
    output.evaluated.get(node).expect("y was evaluated")
}

fn mlp_batch() -> SharedBatch<Vec<f32>> {
    SharedBatch {
        pins: Default::default(),
        inputs: vec![("x".to_owned(), MLP_INPUT.to_vec())],
    }
}

fn affine_relu_over_symbolic_batch_bytes() -> Vec<u8> {
    let weight_bytes = float_bytes(&AFFINE_WEIGHTS);
    let bias_bytes = float_bytes(&AFFINE_BIAS);
    encode(GraphProto {
        node: vec![
            node("Gemm", &["x", "W", "b"], "h"),
            node("Relu", &["h"], "y"),
        ],
        name: "affine_relu",
        initializer: vec![
            weights("W", &[3, 4], &weight_bytes),
            weights("b", &[4], &bias_bytes),
        ],
        input: vec![float_input("x", vec![symbolic("batch_size"), fixed(3)])],
        output: vec![untyped_output("y")],
        ..GraphProto::default()
    })
}

fn affine_batch(rows: usize) -> SharedBatch<Vec<f32>> {
    let inputs = (0..rows).flat_map(|row| AFFINE_ROWS[row % 2]).collect();
    SharedBatch {
        pins: [("batch_size".to_owned(), rows as u64)].into(),
        inputs: vec![("x".to_owned(), inputs)],
    }
}

fn affine_expected(rows: usize) -> Vec<f32> {
    (0..rows).flat_map(|row| AFFINE_RELU[row % 2]).collect()
}

#[proxima::test]
async fn onnx_mlp_parity_mlp_matches_hand_computed_softmax_values() {
    let path = SharedPath::from_bytes(two_layer_mlp_bytes(), Target::CPU);

    let output = path.call(mlp_batch()).await.expect("the mlp runs on cpu");

    let (values, shape) = read_y(&output);
    assert_eq!(shape, &[2, 2]);
    assert!(
        within(values, &MLP_SOFTMAX, TOLERANCE),
        "{values:?} vs {MLP_SOFTMAX:?}"
    );
}

#[proxima::test]
async fn onnx_mlp_parity_mlp_control_altered_expected_value_fails() {
    let path = SharedPath::from_bytes(two_layer_mlp_bytes(), Target::CPU);
    let mut altered = MLP_SOFTMAX;
    altered[0] += 0.1;

    let output = path.call(mlp_batch()).await.expect("the mlp runs on cpu");

    let (values, _) = read_y(&output);
    assert!(!within(values, &altered, TOLERANCE));
}

#[proxima::test]
async fn onnx_mlp_parity_symbolic_batch_runs_at_three_pinned_extents() {
    let path = SharedPath::from_bytes(affine_relu_over_symbolic_batch_bytes(), Target::CPU);

    for rows in [1_usize, 2, 3] {
        let output = path
            .call(affine_batch(rows))
            .await
            .expect("the affine graph runs at this batch size");

        let (values, shape) = read_y(&output);
        assert_eq!(shape, &[rows as u64, 4]);
        assert_eq!(values, affine_expected(rows).as_slice());
    }
}

#[proxima::test]
async fn onnx_mlp_parity_a_dangling_value_is_refused_by_name() {
    let bytes = encode(GraphProto {
        node: vec![node("Add", &["x", "ghost"], "y")],
        name: "dangling",
        input: vec![float_input("x", vec![fixed(2), fixed(3)])],
        output: vec![untyped_output("y")],
        ..GraphProto::default()
    });
    let path = SharedPath::from_bytes(bytes, Target::CPU);

    let error = path
        .call(mlp_batch())
        .await
        .expect_err("a graph naming an unknown value must not lower");

    let message = error.to_string();
    assert!(message.starts_with("lower:"), "{message}");
    assert!(message.contains("ghost"), "{message}");
}
