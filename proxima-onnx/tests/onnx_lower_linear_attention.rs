//! `LinearAttention` lowered through its function body and evaluated on the
//! CPU backend, on the ONNX node-test tensors (the same values its `_expanded`
//! sibling produces). Each check goes through the shared `assert_close!`, whose
//! control alters the expectation and must fail.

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

macro_rules! gated_delta_inputs {
    ($name:literal) => {
        [
            ("query", node_values!($name, "input_0")),
            ("key", node_values!($name, "input_1")),
            ("value", node_values!($name, "input_2")),
            ("decay", node_values!($name, "input_3")),
            ("beta", node_values!($name, "input_4")),
        ]
    };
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

fn int_attribute(name: &'static str, value: i64) -> AttributeProto<'static> {
    AttributeProto {
        name,
        i: value,
        ..AttributeProto::default()
    }
}

fn node_with<'a>(attribute: Vec<AttributeProto<'a>>) -> NodeProto<'a> {
    NodeProto {
        input: vec!["query", "key", "value", "", "decay", "beta"],
        output: vec!["output", "present_state"],
        op_type: "LinearAttention",
        name: "linear_attention",
        attribute,
        ..NodeProto::default()
    }
}

fn run(
    inputs: &[(&'static str, Fixture)],
    attribute: Vec<AttributeProto<'static>>,
) -> Vec<(Vec<ConstantLiteral>, Vec<u64>)> {
    let output = |name| ValueInfoProto {
        name,
        ..ValueInfoProto::default()
    };
    let graph = GraphProto {
        node: vec![node_with(attribute)],
        name: "linear_attention_graph",
        initializer: inputs
            .iter()
            .map(|(name, fixture)| float_tensor(name, fixture))
            .collect(),
        output: vec![output("output"), output("present_state")],
        ..GraphProto::default()
    };
    let lowered = lower_graph(&graph).expect("the node lowers");
    let named: Vec<(&str, &[ConstantLiteral])> = lowered
        .initializers
        .iter()
        .map(|(name, data)| (name.as_str(), data.as_slice()))
        .collect();
    let ids = [lowered.graph_outputs[0].1, lowered.graph_outputs[1].1];
    let evaluated = evaluate_named(&lowered.program, &[], &named, &ids)
        .expect("the lowered program evaluates on the cpu backend");
    ids.iter()
        .zip(&lowered.graph_output_shapes)
        .map(|(output_node, shape)| {
            let data = evaluated
                .get(*output_node)
                .expect("the output is present")
                .0
                .to_vec();
            (data, shape.1.clone())
        })
        .collect()
}

fn dims(fixture: &Fixture) -> Vec<u64> {
    fixture.0.iter().map(|&dim| dim as u64).collect()
}

#[test]
fn gated_delta_recurrence_matches_the_node_suite_outputs() {
    let inputs = gated_delta_inputs!("test_linear_attention_gated_delta");
    let attribute = vec![
        int_attribute("q_num_heads", 4),
        int_attribute("kv_num_heads", 4),
    ];
    let expected = [
        node_values!("test_linear_attention_gated_delta", "output_0"),
        node_values!("test_linear_attention_gated_delta", "output_1"),
    ];
    let mut out = run(&inputs, attribute);
    let state = out.remove(1);
    assert_close!(
        "output",
        out.remove(0),
        expected[0].1.clone(),
        dims(&expected[0])
    );
    assert_close!("present", state, expected[1].1.clone(), dims(&expected[1]));
}

#[test]
fn grouped_query_heads_share_each_kv_state() {
    let inputs = gated_delta_inputs!("test_linear_attention_gated_delta_gqa");
    let attribute = vec![
        int_attribute("q_num_heads", 8),
        int_attribute("kv_num_heads", 4),
    ];
    let expected = [
        node_values!("test_linear_attention_gated_delta_gqa", "output_0"),
        node_values!("test_linear_attention_gated_delta_gqa", "output_1"),
    ];
    let mut out = run(&inputs, attribute);
    let state = out.remove(1);
    assert_close!(
        "output",
        out.remove(0),
        expected[0].1.clone(),
        dims(&expected[0])
    );
    assert_close!("present", state, expected[1].1.clone(), dims(&expected[1]));
}

fn refusal(attribute: Vec<AttributeProto<'static>>) -> String {
    let graph = GraphProto {
        node: vec![node_with(attribute)],
        ..GraphProto::default()
    };
    lower_graph(&graph)
        .expect_err("the node must not lower")
        .to_string()
}

#[test]
fn an_unknown_update_rule_is_a_named_refusal() {
    let rule = AttributeProto {
        name: "update_rule",
        s: b"softmax",
        ..AttributeProto::default()
    };
    let attribute = vec![
        int_attribute("q_num_heads", 4),
        int_attribute("kv_num_heads", 4),
        rule,
    ];
    assert!(refusal(attribute).contains("softmax"));
}

#[test]
fn query_heads_must_be_a_multiple_of_kv_heads() {
    let attribute = vec![
        int_attribute("q_num_heads", 6),
        int_attribute("kv_num_heads", 4),
    ];
    assert!(refusal(attribute).contains("multiple"));
}
