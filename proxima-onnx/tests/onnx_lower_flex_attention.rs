//! `FlexAttention` lowered through its function body and evaluated on the CPU
//! backend, on the ONNX node-test tensors (the same values its `_expanded`
//! sibling produces). Each check goes through the shared `assert_close!`, whose
//! control alters the expectation and must fail.

// the harness asserts on a successful lowering and evaluation, so a failure there is the test failure
#![allow(clippy::expect_used)]

use proxima_onnx::lower::lower_graph;
use proxima_onnx::messages::{
    AttributeProto, Dimension, DimensionValue, GraphProto, NodeProto, TensorProto,
    TensorShapeProto, TypeProto, TypeProtoTensor, TypeValue, ValueInfoProto,
};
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

// declares each input as a graph input typed by the stored tensor, so the element type is the fixture's, never this file's
fn stored_inputs(graph: GraphProto<'static>) -> GraphProto<'static> {
    let stored: [&'static [u8]; 3] = [
        include_bytes!("fixtures/node_tensors/flex_attention_wide_scale.input_0.pb"),
        include_bytes!("fixtures/node_tensors/flex_attention_wide_scale.input_1.pb"),
        include_bytes!("fixtures/node_tensors/flex_attention_wide_scale.input_2.pb"),
    ];
    let input = ["Q", "K", "V"]
        .into_iter()
        .zip(stored)
        .map(|(name, bytes)| {
            let tensor = decode_tensor(bytes).expect("fixture is a TensorProto");
            let dim = |size: &i64| Dimension {
                value: Some(DimensionValue::Value(*size)),
                denotation: "",
            };
            let shape = TensorShapeProto {
                dim: tensor.dims.iter().map(dim).collect(),
            };
            let tensor_type = TypeProtoTensor {
                elem_type: tensor.data_type,
                shape: Some(shape),
            };
            ValueInfoProto {
                r#type: Some(TypeProto {
                    value: Some(TypeValue::Tensor(tensor_type)),
                    denotation: "",
                }),
                ..info(name)
            }
        })
        .collect();
    GraphProto {
        initializer: Vec::new(),
        input,
        ..graph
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
        "wide_scale" => vec![
            node_values!("flex_attention_wide_scale", "input_0"),
            node_values!("flex_attention_wide_scale", "input_1"),
            node_values!("flex_attention_wide_scale", "input_2"),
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
    let live: Vec<Vec<ConstantLiteral>> =
        fixtures.iter().map(|fixture| fixture.1.clone()).collect();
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
    let graph = if prefix == "wide_scale" {
        stored_inputs(graph)
    } else {
        graph
    };
    let lowered = lower_graph(&graph).expect("the node lowers");
    let fed = lowered.graph_inputs.iter().zip(&live);
    let named: Vec<(&str, &[ConstantLiteral])> = lowered
        .initializers
        .iter()
        .map(|(name, data)| (name.as_str(), data.as_slice()))
        .chain(fed.map(|(name, data)| (name.as_str(), data.as_slice())))
        .collect();
    let id = lowered.graph_outputs[0].1;
    let evaluated = evaluate_named(&lowered.program, &[], &named, &[id])
        .expect("the lowered program evaluates on the cpu backend");
    let (typed, _) = evaluated.get_typed(id).expect("the output is present");
    let data = typed.to_words().expect("the output has a word view");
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
fn attention_over_wide_inputs_runs_the_scale_chain() {
    let expected = node_values!("flex_attention_wide_scale", "output_0");
    let out = run("wide_scale", Vec::new());
    assert_close!("wide_scale", out, expected.1.clone(), dims(&expected));
}

#[test]
#[should_panic(expected = "wide_scale")]
fn attention_over_wide_inputs_rejects_an_altered_expectation() {
    let expected = node_values!("flex_attention_wide_scale", "output_0");
    let out = run("wide_scale", Vec::new());
    assert_close!(
        "wide_scale",
        out,
        compare::altered(&expected.1),
        dims(&expected)
    );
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
