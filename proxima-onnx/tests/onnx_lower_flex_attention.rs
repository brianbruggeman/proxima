//! `FlexAttention` lowered through its function body and evaluated on the CPU
//! backend, on the ONNX node-test tensors (the same values its `_expanded`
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

fn float_tensor<'a>(
    name: &'a str,
    dims: Vec<i64>,
    values: Vec<ConstantLiteral>,
) -> TensorProto<'a> {
    TensorProto {
        dims,
        data_type: 1,
        float_data: values,
        name,
        ..TensorProto::default()
    }
}

fn info(name: &'static str) -> ValueInfoProto<'static> {
    ValueInfoProto {
        name,
        ..ValueInfoProto::default()
    }
}

fn run(prefix: &str, attribute: Vec<AttributeProto<'static>>) -> (Vec<ConstantLiteral>, Vec<u64>) {
    let fixtures: Vec<Fixture> = match prefix {
        "plain" => vec![
            node_values!("test_flexattention", "input_0"),
            node_values!("test_flexattention", "input_1"),
            node_values!("test_flexattention", "input_2"),
        ],
        _ => vec![
            node_values!("test_flexattention_score_mod", "input_0"),
            node_values!("test_flexattention_score_mod", "input_1"),
            node_values!("test_flexattention_score_mod", "input_2"),
        ],
    };
    let node = NodeProto {
        input: vec!["Q", "K", "V"],
        output: vec!["Y"],
        op_type: "FlexAttention",
        name: "flex",
        attribute,
        ..NodeProto::default()
    };
    let graph = GraphProto {
        node: vec![node],
        name: "flex_graph",
        initializer: ["Q", "K", "V"]
            .into_iter()
            .zip(fixtures)
            .map(|(name, fixture)| float_tensor(name, fixture.0, fixture.1))
            .collect(),
        output: vec![info("Y")],
        ..GraphProto::default()
    };
    let lowered = lower_graph(&graph).expect("the node lowers");
    let named: Vec<(&str, &[ConstantLiteral])> = lowered
        .initializers
        .iter()
        .map(|(name, data)| (name.as_str(), data.as_slice()))
        .collect();
    let id = lowered.graph_outputs[0].1;
    let evaluated = evaluate_named(&lowered.program, &[], &named, &[id])
        .expect("the lowered program evaluates on the cpu backend");
    let data = evaluated.get(id).expect("the output is present").0.to_vec();
    (data, lowered.graph_output_shapes[0].1.clone())
}

fn dims(fixture: &Fixture) -> Vec<u64> {
    fixture.0.iter().map(|&dim| dim as u64).collect()
}

fn bias_modifier() -> AttributeProto<'static> {
    let add = NodeProto {
        input: vec!["scores", "bias"],
        output: vec!["scores_out"],
        op_type: "Add",
        name: "score_mod_bias",
        ..NodeProto::default()
    };
    let modifier = GraphProto {
        node: vec![add],
        name: "score_mod",
        initializer: vec![float_tensor("bias", Vec::new(), vec![0.5])],
        input: vec![info("scores")],
        output: vec![info("scores_out")],
        ..GraphProto::default()
    };
    AttributeProto {
        name: "score_mod",
        g: Some(modifier),
        ..AttributeProto::default()
    }
}

#[test]
fn attention_without_modifiers_matches_the_node_suite_output() {
    let expected = node_values!("test_flexattention", "output_0");
    let out = run("plain", Vec::new());
    assert_close!("flex", out, expected.1.clone(), dims(&expected));
}

#[test]
fn score_mod_subgraph_with_its_own_initializer_is_lowered_in_place() {
    let expected = node_values!("test_flexattention_score_mod", "output_0");
    let out = run("score_mod", vec![bias_modifier()]);
    assert_close!("score_mod", out, expected.1.clone(), dims(&expected));
}

#[test]
fn a_modifier_naming_a_bound_value_is_refused_by_name() {
    let clash = AttributeProto {
        name: "prob_mod",
        g: Some(GraphProto {
            input: vec![info("Q")],
            output: vec![info("Q")],
            node: vec![NodeProto {
                input: vec!["Q"],
                output: vec!["Q"],
                op_type: "Identity",
                ..NodeProto::default()
            }],
            ..GraphProto::default()
        }),
        ..AttributeProto::default()
    };
    let node = NodeProto {
        input: vec!["Q", "K", "V"],
        output: vec!["Y"],
        op_type: "FlexAttention",
        attribute: vec![clash],
        ..NodeProto::default()
    };
    let (q, k, v) = (
        node_values!("test_flexattention", "input_0"),
        node_values!("test_flexattention", "input_1"),
        node_values!("test_flexattention", "input_2"),
    );
    let graph = GraphProto {
        node: vec![node],
        initializer: ["Q", "K", "V"]
            .into_iter()
            .zip([q, k, v])
            .map(|(name, fixture)| float_tensor(name, fixture.0, fixture.1))
            .collect(),
        output: vec![info("Y")],
        ..GraphProto::default()
    };
    let error = lower_graph(&graph).expect_err("the clash is refused");
    assert!(error.to_string().contains("already bound"), "{error}");
}
