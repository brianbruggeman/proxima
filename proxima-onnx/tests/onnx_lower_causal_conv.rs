//! `CausalConvWithState` lowered through its function body and evaluated on the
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

fn float_tensor<'a>(name: &'a str, fixture: &Fixture) -> TensorProto<'a> {
    TensorProto {
        dims: fixture.0.clone(),
        data_type: 1,
        float_data: fixture.1.clone(),
        name,
        ..TensorProto::default()
    }
}

fn run(
    inputs: &[(&'static str, Fixture)],
    names: Vec<&'static str>,
    attribute: Vec<AttributeProto<'static>>,
) -> Vec<(Vec<ConstantLiteral>, Vec<u64>)> {
    let node = NodeProto {
        input: names,
        output: vec!["output", "present_state"],
        op_type: "CausalConvWithState",
        name: "causal_conv",
        attribute,
        ..NodeProto::default()
    };
    let output = |name| ValueInfoProto {
        name,
        ..ValueInfoProto::default()
    };
    let graph = GraphProto {
        node: vec![node],
        name: "causal_conv_graph",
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
        .map(|(id, shape)| {
            let data = evaluated
                .get(*id)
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
fn zero_padded_convolution_matches_the_node_suite_outputs() {
    let inputs = [
        (
            "input",
            node_values!("test_causal_conv_with_state_basic", "input_0"),
        ),
        (
            "weight",
            node_values!("test_causal_conv_with_state_basic", "input_1"),
        ),
    ];
    let expected = [
        node_values!("test_causal_conv_with_state_basic", "output_0"),
        node_values!("test_causal_conv_with_state_basic", "output_1"),
    ];
    let mut out = run(&inputs, vec!["input", "weight"], Vec::new());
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
fn bias_and_past_state_join_the_padded_convolution() {
    let inputs = [
        (
            "input",
            node_values!(
                "test_causal_conv_with_state_with_bias_and_past_state",
                "input_0"
            ),
        ),
        (
            "weight",
            node_values!(
                "test_causal_conv_with_state_with_bias_and_past_state",
                "input_1"
            ),
        ),
        (
            "bias",
            node_values!(
                "test_causal_conv_with_state_with_bias_and_past_state",
                "input_2"
            ),
        ),
        (
            "past_state",
            node_values!(
                "test_causal_conv_with_state_with_bias_and_past_state",
                "input_3"
            ),
        ),
    ];
    let expected = [
        node_values!(
            "test_causal_conv_with_state_with_bias_and_past_state",
            "output_0"
        ),
        node_values!(
            "test_causal_conv_with_state_with_bias_and_past_state",
            "output_1"
        ),
    ];
    let mut out = run(
        &inputs,
        vec!["input", "weight", "bias", "past_state"],
        Vec::new(),
    );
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
fn silu_activation_is_fused_after_the_convolution() {
    let inputs = [
        (
            "input",
            node_values!("test_causal_conv_with_state_silu", "input_0"),
        ),
        (
            "weight",
            node_values!("test_causal_conv_with_state_silu", "input_1"),
        ),
    ];
    let expected = node_values!("test_causal_conv_with_state_silu", "output_0");
    let activation = AttributeProto {
        name: "activation",
        s: b"silu",
        ..AttributeProto::default()
    };
    let mut out = run(&inputs, vec!["input", "weight"], vec![activation]);
    out.truncate(1);
    assert_close!("silu", out.remove(0), expected.1.clone(), dims(&expected));
}

#[test]
fn an_unknown_activation_is_a_named_refusal() {
    let activation = AttributeProto {
        name: "activation",
        s: b"gelu",
        ..AttributeProto::default()
    };
    let node = NodeProto {
        input: vec!["input", "weight"],
        output: vec!["output", "present_state"],
        op_type: "CausalConvWithState",
        attribute: vec![activation],
        ..NodeProto::default()
    };
    let fixture = node_values!("test_causal_conv_with_state_basic", "input_0");
    let weight = node_values!("test_causal_conv_with_state_basic", "input_1");
    let graph = GraphProto {
        node: vec![node],
        initializer: vec![
            float_tensor("input", &fixture),
            float_tensor("weight", &weight),
        ],
        ..GraphProto::default()
    };
    let message = lower_graph(&graph)
        .expect_err("gelu must not lower")
        .to_string();
    assert!(message.contains("gelu"), "{message}");
}
