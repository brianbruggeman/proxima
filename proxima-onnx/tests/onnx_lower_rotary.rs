//! `RotaryEmbedding` lowered through [`proxima_onnx::lower::lower_graph`] and
//! evaluated on the CPU backend, on the ONNX node-test tensors: full rotation,
//! interleaved pairs and a partial rotary width. Each value check goes through
//! the shared `assert_close!`, whose control alters the expectation and must fail.

// the harness asserts on a successful lowering and evaluation, so a failure there is the test failure
#![allow(clippy::expect_used)]

use proxima_onnx::lower::lower_graph;
use proxima_onnx::messages::{AttributeProto, GraphProto, NodeProto, TensorProto, ValueInfoProto};
use proxima_onnx::{decode_numeric_tensor, decode_tensor};
use proxima_tensor::cpu::evaluate_named;
use proxima_tensor::op::ConstantLiteral;

#[macro_use]
#[path = "support/compare.rs"]
mod compare;

type Fixture = (Vec<i64>, Vec<ConstantLiteral>);

macro_rules! node_values {
    ($name:literal, $file:literal) => {{
        let bytes: &[u8] =
            include_bytes!(concat!("fixtures/node_tensors/", $name, ".", $file, ".pb"));
        let tensor = decode_tensor(bytes).expect("fixture is a TensorProto");
        let values = decode_numeric_tensor(&tensor).expect("fixture decodes");
        (tensor.dims.clone(), values)
    }};
}

macro_rules! node_case {
    ($name:literal) => {{
        [
            node_values!($name, "input_0"),
            node_values!($name, "input_1"),
            node_values!($name, "input_2"),
            node_values!($name, "input_3"),
            node_values!($name, "output_0"),
        ]
    }};
}

fn float_tensor<'a>(name: &'a str, fixture: &Fixture) -> TensorProto<'a> {
    TensorProto {
        dims: fixture.0.clone(),
        data_type: 1,
        float_data: fixture.1.clone(),
        name,
        ..TensorProto::default()
    }
}

fn position_tensor<'a>(name: &'a str, fixture: &Fixture) -> TensorProto<'a> {
    TensorProto {
        dims: fixture.0.clone(),
        data_type: 7,
        int64_data: fixture.1.iter().map(|&value| value as i64).collect(),
        name,
        ..TensorProto::default()
    }
}

fn int_attribute(name: &str, value: i64) -> AttributeProto<'_> {
    AttributeProto {
        name,
        i: value,
        ..AttributeProto::default()
    }
}

fn graph<'a>(case: &[Fixture; 5], attribute: Vec<AttributeProto<'a>>) -> GraphProto<'a> {
    let node = NodeProto {
        input: vec!["input", "cos_cache", "sin_cache", "position_ids"],
        output: vec!["output"],
        op_type: "RotaryEmbedding",
        name: "rotary",
        attribute,
        ..NodeProto::default()
    };
    GraphProto {
        node: vec![node],
        name: "rotary_graph",
        initializer: vec![
            float_tensor("input", &case[0]),
            float_tensor("cos_cache", &case[1]),
            float_tensor("sin_cache", &case[2]),
            position_tensor("position_ids", &case[3]),
        ],
        output: vec![ValueInfoProto {
            name: "output",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    }
}

fn run(
    case: &[Fixture; 5],
    attribute: Vec<AttributeProto<'_>>,
) -> (Vec<ConstantLiteral>, Vec<u64>) {
    let lowered = lower_graph(&graph(case, attribute)).expect("the node lowers");
    let named: Vec<(&str, &[ConstantLiteral])> = lowered
        .initializers
        .iter()
        .map(|(name, data)| (name.as_str(), data.as_slice()))
        .collect();
    let id = lowered.graph_outputs[0].1;
    let evaluated = evaluate_named(&lowered.program, &[], &named, &[id])
        .expect("the lowered program evaluates on the cpu backend");
    let data = evaluated
        .get(id)
        .expect("the rotary output is present")
        .0
        .to_vec();
    (data, lowered.graph_output_shapes[0].1.clone())
}

fn dims(fixture: &Fixture) -> Vec<u64> {
    fixture.0.iter().map(|&dim| dim as u64).collect()
}

#[test]
fn rotation_by_position_ids_matches_the_node_suite_output() {
    let case = node_case!("test_rotary_embedding");
    let out = run(&case, Vec::new());
    assert_close!("rotary", out, case[4].1.clone(), dims(&case[4]));
}

#[test]
fn interleaved_pairs_rotate_even_and_odd_lanes() {
    let case = node_case!("test_rotary_embedding_interleaved");
    let out = run(&case, vec![int_attribute("interleaved", 1)]);
    assert_close!("rotary interleaved", out, case[4].1.clone(), dims(&case[4]));
}

#[test]
fn rotary_embedding_dim_rotates_only_the_leading_lanes() {
    let case = node_case!("test_rotary_embedding_with_rotary_dim");
    let out = run(&case, vec![int_attribute("rotary_embedding_dim", 4)]);
    assert_close!("rotary dim", out, case[4].1.clone(), dims(&case[4]));
}

#[test]
fn a_cache_whose_last_axis_is_not_half_the_rotary_width_is_a_named_refusal() {
    let mut case = node_case!("test_rotary_embedding");
    case[1].0 = vec![100, 2];
    let message = lower_graph(&graph(&case, Vec::new()))
        .expect_err("a mismatched cache must not lower")
        .to_string();
    assert!(message.contains("[100, 2]"), "{message}");
    assert!(message.contains("= 4"), "{message}");
}

#[test]
fn rank3_input_without_num_heads_is_a_named_refusal() {
    let mut case = node_case!("test_rotary_embedding");
    case[0].0 = vec![2, 12, 8];
    let message = lower_graph(&graph(&case, Vec::new()))
        .expect_err("a rank-3 input without num_heads must not lower")
        .to_string();
    assert!(message.contains("num_heads"), "{message}");
    assert!(message.contains("hidden size 8"), "{message}");
}

#[test]
fn an_odd_rotary_width_is_a_named_refusal() {
    let case = node_case!("test_rotary_embedding");
    let attribute = vec![int_attribute("rotary_embedding_dim", 3)];
    let message = lower_graph(&graph(&case, attribute))
        .expect_err("an odd rotary width must not lower")
        .to_string();
    assert!(message.contains("rotary_embedding_dim 3"), "{message}");
    assert!(message.contains("head size 8"), "{message}");
}
