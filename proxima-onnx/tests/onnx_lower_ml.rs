//! The `ai.onnx.ml` ops lower through function bodies over ops that already lower. Each test
//! feeds the ONNX node test's input tensors as graph inputs and checks the output's element
//! type and values against the node test's output tensor, with an altered expectation that must
//! not match.

// the harness asserts on a successful lowering and evaluation, so a failure there is the test failure
#![allow(clippy::expect_used)]

use proxima_onnx::lower::{element_format, lower_graph};
use proxima_onnx::messages::{
    AttributeProto, Dimension, DimensionValue, GraphProto, NodeProto, TensorProto,
    TensorShapeProto, TypeProto, TypeProtoTensor, TypeValue, ValueInfoProto,
};
use proxima_onnx::{decode_model_proto, decode_numeric_tensor, decode_tensor};
use proxima_tensor::cpu::{TypedBuffer, evaluate_named};
use proxima_tensor::op::ConstantLiteral;

macro_rules! node_tensor {
    ($name:literal, $file:literal) => {{
        let bytes: &[u8] =
            include_bytes!(concat!("fixtures/node_tensors/", $name, ".", $file, ".pb"));
        decode_tensor(bytes).expect("fixture is a TensorProto")
    }};
}

fn value_info<'a>(name: &'a str, tensor: &TensorProto<'_>) -> ValueInfoProto<'a> {
    let dim = tensor
        .dims
        .iter()
        .map(|extent| Dimension {
            value: Some(DimensionValue::Value(*extent)),
            denotation: "",
        })
        .collect();
    ValueInfoProto {
        name,
        r#type: Some(TypeProto {
            value: Some(TypeValue::Tensor(TypeProtoTensor {
                elem_type: tensor.data_type,
                shape: Some(TensorShapeProto { dim }),
            })),
            ..TypeProto::default()
        }),
        ..ValueInfoProto::default()
    }
}

fn threshold_of_one() -> AttributeProto<'static> {
    AttributeProto {
        name: "threshold",
        f: 1.0,
        ..AttributeProto::default()
    }
}

fn run_ml(
    op_type: &'static str,
    attribute: Vec<AttributeProto<'_>>,
    inputs: &[(&str, &TensorProto<'_>)],
    want: &TensorProto<'_>,
) -> (TypedBuffer, Vec<ConstantLiteral>) {
    let node = NodeProto {
        input: inputs.iter().map(|(name, _)| *name).collect(),
        output: vec!["y"],
        op_type,
        name: "ml",
        domain: "ai.onnx.ml",
        attribute,
        ..NodeProto::default()
    };
    let graph = GraphProto {
        node: vec![node],
        name: "ml_graph",
        input: inputs
            .iter()
            .map(|(name, tensor)| value_info(name, tensor))
            .collect(),
        output: vec![value_info("y", want)],
        ..GraphProto::default()
    };
    run_graph(&graph, inputs)
}

fn run_graph(
    graph: &GraphProto<'_>,
    inputs: &[(&str, &TensorProto<'_>)],
) -> (TypedBuffer, Vec<ConstantLiteral>) {
    let lowered = lower_graph(graph).expect("the op lowers");
    let decoded: Vec<Vec<ConstantLiteral>> = inputs
        .iter()
        .map(|(_, tensor)| decode_numeric_tensor(tensor).expect("fixture decodes"))
        .collect();
    let mut named: Vec<(&str, &[ConstantLiteral])> = lowered
        .initializers
        .iter()
        .map(|(name, data)| (name.as_str(), data.as_slice()))
        .collect();
    named.extend(
        inputs
            .iter()
            .zip(&decoded)
            .map(|((name, _), data)| (*name, data.as_slice())),
    );
    let ids: Vec<_> = lowered
        .graph_outputs
        .iter()
        .map(|(_, output_id)| *output_id)
        .collect();
    let evaluated =
        evaluate_named(&lowered.program, &[], &named, &ids).expect("the program evaluates");
    let (typed, _) = evaluated.get_typed(ids[0]).expect("the output is present");
    let words = typed.to_words().expect("the output has a word view");
    (typed.clone(), words)
}

fn assert_output(want: &TensorProto<'_>, got: &(TypedBuffer, Vec<ConstantLiteral>)) {
    let declared = element_format(want.data_type)
        .expect("the fixture's element type is known")
        .to_dtype()
        .expect("the fixture's element type has a dtype");
    assert_eq!(got.0.dtype(), declared, "output element type");
    let expected = decode_numeric_tensor(want).expect("fixture decodes");
    assert_eq!(got.1, expected, "output values");
    let mut altered = expected;
    if let Some(first) = altered.first_mut() {
        *first += 1.0;
    }
    assert_ne!(got.1, altered, "an altered expectation must not match");
}

macro_rules! node_model {
    ($name:literal) => {{
        let bytes: &[u8] = include_bytes!(concat!("fixtures/node_tensors/", $name, ".model.onnx"));
        decode_model_proto(bytes)
            .expect("fixture is a ModelProto")
            .graph
            .expect("the model has a graph")
    }};
}

#[test]
fn tree_ensemble_sums_a_single_tree_over_two_targets() {
    let graph = node_model!("test_ai_onnx_ml_tree_ensemble_single_tree");
    let x = node_tensor!("test_ai_onnx_ml_tree_ensemble_single_tree", "input_0");
    let want = node_tensor!("test_ai_onnx_ml_tree_ensemble_single_tree", "output_0");
    assert_output(&want, &run_graph(&graph, &[("X", &x)]));
}

#[test]
fn tree_ensemble_routes_set_membership_nodes_to_four_targets() {
    let graph = node_model!("test_ai_onnx_ml_tree_ensemble_set_membership");
    let x = node_tensor!("test_ai_onnx_ml_tree_ensemble_set_membership", "input_0");
    let want = node_tensor!("test_ai_onnx_ml_tree_ensemble_set_membership", "output_0");
    assert_output(&want, &run_graph(&graph, &[("X", &x)]));
}

#[test]
fn tree_ensemble_with_an_unknown_aggregate_is_refused_by_name() {
    let mut graph = node_model!("test_ai_onnx_ml_tree_ensemble_single_tree");
    for attribute in &mut graph.node[0].attribute {
        if attribute.name == "aggregate_function" {
            attribute.i = 7;
        }
    }
    let error = lower_graph(&graph).expect_err("an unknown aggregate is not lowered");
    assert!(
        error.to_string().contains("aggregate_function 7"),
        "refusal names the aggregate: {error}"
    );
}

#[test]
fn binarizer_marks_every_element_above_the_threshold_of_one() {
    let x = node_tensor!("test_ai_onnx_ml_binarizer", "input_0");
    let want = node_tensor!("test_ai_onnx_ml_binarizer", "output_0");
    let got = run_ml("Binarizer", vec![threshold_of_one()], &[("x", &x)], &want);
    assert_output(&want, &got);
}

#[test]
fn feature_extractor_picks_columns_zero_and_one_of_a_three_by_four_matrix() {
    let data = node_tensor!("test_ai_onnx_ml_array_feature_extractor", "input_0");
    let picks = node_tensor!("test_ai_onnx_ml_array_feature_extractor", "input_1");
    let want = node_tensor!("test_ai_onnx_ml_array_feature_extractor", "output_0");
    let got = run_ml(
        "ArrayFeatureExtractor",
        Vec::new(),
        &[("x", &data), ("y", &picks)],
        &want,
    );
    assert_output(&want, &got);
}

#[test]
fn feature_extractor_over_other_columns_differs_from_the_node_test_output() {
    let data = node_tensor!("test_ai_onnx_ml_array_feature_extractor", "input_0");
    let want = node_tensor!("test_ai_onnx_ml_array_feature_extractor", "output_0");
    let picks = node_tensor!("test_ai_onnx_ml_array_feature_extractor", "input_1");
    let shifted = TensorProto {
        raw_data: Some(&[1, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0]),
        ..picks
    };
    let got = run_ml(
        "ArrayFeatureExtractor",
        Vec::new(),
        &[("x", &data), ("y", &shifted)],
        &want,
    );
    let expected = decode_numeric_tensor(&want).expect("fixture decodes");
    assert_ne!(
        got.1, expected,
        "columns one and three are not zero and one"
    );
}

#[test]
fn binarizer_with_the_default_threshold_of_zero_differs_from_one() {
    let x = node_tensor!("test_ai_onnx_ml_binarizer", "input_0");
    let want = node_tensor!("test_ai_onnx_ml_binarizer", "output_0");
    let got = run_ml("Binarizer", Vec::new(), &[("x", &x)], &want);
    let expected = decode_numeric_tensor(&want).expect("fixture decodes");
    assert_ne!(
        got.1, expected,
        "a threshold of zero keeps elements in (0, 1] that a threshold of one drops"
    );
}
