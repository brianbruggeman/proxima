//! `LinearRegressor` lowers through a function body. Each worked example is computed by hand
//! from `op_linear_regressor.py:15-23` (`x @ coefficients.reshape(targets, n).T + intercepts`)
//! with dyadic values so every product and sum is exact in any accumulation order, and each
//! carries an altered expectation that must not match.

// the harness asserts on a successful lowering and evaluation, so a failure there is the test failure
#![allow(clippy::expect_used)]

use proxima_onnx::lower::{LowerError, lower_graph};
use proxima_onnx::messages::{
    AttributeProto, Dimension, DimensionValue, GraphProto, NodeProto, TensorProto,
    TensorShapeProto, TypeProto, TypeProtoTensor, TypeValue, ValueInfoProto,
};
use proxima_tensor::cpu::evaluate_named;
use proxima_tensor::op::ConstantLiteral;

const FLOAT_ELEMENT: i32 = 1;

fn tensor(dims: &[i64], data: &[ConstantLiteral]) -> TensorProto<'static> {
    TensorProto {
        dims: dims.to_vec(),
        data_type: FLOAT_ELEMENT,
        float_data: data.to_vec(),
        ..TensorProto::default()
    }
}

fn value_info<'a>(name: &'a str, dims: &[i64]) -> ValueInfoProto<'a> {
    let dim = dims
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
                elem_type: FLOAT_ELEMENT,
                shape: Some(TensorShapeProto { dim }),
            })),
            ..TypeProto::default()
        }),
        ..ValueInfoProto::default()
    }
}

fn floats(name: &'static str, values: &[ConstantLiteral]) -> AttributeProto<'static> {
    AttributeProto {
        name,
        floats: values.to_vec(),
        ..AttributeProto::default()
    }
}

fn targets(count: i64) -> AttributeProto<'static> {
    AttributeProto {
        name: "targets",
        i: count,
        ..AttributeProto::default()
    }
}

fn post_transform(named: &'static str) -> AttributeProto<'static> {
    AttributeProto {
        name: "post_transform",
        s: named.as_bytes(),
        ..AttributeProto::default()
    }
}

fn regressor_graph<'a>(
    attribute: Vec<AttributeProto<'a>>,
    x_dims: &[i64],
    y_dims: &[i64],
) -> GraphProto<'a> {
    let node = NodeProto {
        input: vec!["x"],
        output: vec!["y"],
        op_type: "LinearRegressor",
        name: "regressor",
        domain: "ai.onnx.ml",
        attribute,
        ..NodeProto::default()
    };
    GraphProto {
        node: vec![node],
        name: "regressor_graph",
        input: vec![value_info("x", x_dims)],
        output: vec![value_info("y", y_dims)],
        ..GraphProto::default()
    }
}

fn evaluate(graph: &GraphProto<'_>, x_data: &[ConstantLiteral]) -> Vec<ConstantLiteral> {
    let lowered = lower_graph(graph).expect("the regressor lowers");
    let mut named: Vec<(&str, &[ConstantLiteral])> = lowered
        .initializers
        .iter()
        .map(|(name, data)| (name.as_str(), data.as_slice()))
        .collect();
    named.push(("x", x_data));
    let output_ids: Vec<_> = lowered
        .graph_outputs
        .iter()
        .map(|(_, output_id)| *output_id)
        .collect();
    let evaluated =
        evaluate_named(&lowered.program, &[], &named, &output_ids).expect("the program evaluates");
    let (typed, _) = evaluated
        .get_typed(output_ids[0])
        .expect("the output is present");
    typed.to_words().expect("the output has a word view")
}

fn assert_scores(attribute: Vec<AttributeProto<'_>>, y_dims: &[i64], expected: &[ConstantLiteral]) {
    let input = tensor(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 0.0, -2.0]);
    let graph = regressor_graph(attribute, &input.dims, y_dims);
    let got = evaluate(&graph, &input.float_data);
    assert_eq!(got, expected, "scores");
    let mut altered = expected.to_vec();
    altered[0] += 1.0;
    assert_ne!(got, altered, "an altered expectation must not match");
}

fn refusal(attribute: Vec<AttributeProto<'_>>) -> String {
    let graph = regressor_graph(attribute, &[2, 3], &[2, 1]);
    let error: LowerError = lower_graph(&graph).expect_err("the regressor is refused");
    error.to_string()
}

#[test]
fn one_target_scores_each_row_plus_the_intercept() {
    // row 0: 0.5*1 - 1*2 + 2*3 = 4.5, plus 0.25; row 1: 0.5*4 + 0 - 2*2 = -2, plus 0.25
    let attribute = vec![
        floats("coefficients", &[0.5, -1.0, 2.0]),
        floats("intercepts", &[0.25]),
        targets(1),
    ];
    assert_scores(attribute, &[2, 1], &[4.75, -1.75]);
}

#[test]
fn two_targets_reshape_coefficients_as_targets_by_features_then_transpose() {
    // op_linear_regressor.py:18 reshape(targets, n).T: target 0 owns [0.5, -1, 2], target 1 owns [1, 1, 0.5]
    let attribute = vec![
        floats("coefficients", &[0.5, -1.0, 2.0, 1.0, 1.0, 0.5]),
        floats("intercepts", &[0.25, -0.5]),
        targets(2),
    ];
    assert_scores(attribute, &[2, 2], &[4.75, 4.0, -1.75, 2.5]);
}

#[test]
fn two_targets_with_one_intercept_broadcast_it_over_both() {
    let attribute = vec![
        floats("coefficients", &[0.5, -1.0, 2.0, 1.0, 1.0, 0.5]),
        floats("intercepts", &[0.25]),
        targets(2),
    ];
    assert_scores(attribute, &[2, 2], &[4.75, 4.75, -1.75, 3.25]);
}

#[test]
fn an_explicit_none_post_transform_matches_the_default() {
    let attribute = vec![
        floats("coefficients", &[0.5, -1.0, 2.0]),
        floats("intercepts", &[0.25]),
        post_transform("NONE"),
    ];
    assert_scores(attribute, &[2, 1], &[4.75, -1.75]);
}

#[test]
fn two_targets_read_as_features_by_targets_would_not_match() {
    let input = tensor(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 0.0, -2.0]);
    let attribute = vec![
        floats("coefficients", &[0.5, -1.0, 2.0, 1.0, 1.0, 0.5]),
        floats("intercepts", &[0.25, -0.5]),
        targets(2),
    ];
    let graph = regressor_graph(attribute, &input.dims, &[2, 2]);
    let got = evaluate(&graph, &input.float_data);
    // reading the coefficients as (n, targets) rows gives weights [[0.5, -1], [2, 1], [1, 0.5]]
    let wrong_layout = [7.75, 2.0, 0.25, -5.5];
    assert_ne!(got, wrong_layout, "coefficients are laid out per target");
}

#[test]
fn logistic_post_transform_is_refused_by_name() {
    let message = refusal(vec![
        floats("coefficients", &[0.5, -1.0, 2.0]),
        floats("intercepts", &[0.25]),
        post_transform("LOGISTIC"),
    ]);
    assert!(
        message.contains("LOGISTIC"),
        "names the transform: {message}"
    );
}

#[test]
fn absent_intercepts_add_nothing_where_the_reference_would_cast_none() {
    // op_linear_regressor.py:16 casts None for intercepts (the reference disagrees with
    // onnxruntime, which adds nothing); the ruling follows onnxruntime: scores are x @ weights
    // row 0: 0.5*1 - 1*2 + 2*3 = 4.5; row 1: 0.5*4 + 0 - 2*2 = -2
    assert_scores(
        vec![floats("coefficients", &[0.5, -1.0, 2.0])],
        &[2, 1],
        &[4.5, -2.0],
    );
}

#[test]
fn coefficients_not_divisible_by_targets_are_refused_with_both_counts() {
    let message = refusal(vec![
        floats("coefficients", &[0.5, -1.0, 2.0, 1.0, 1.0]),
        floats("intercepts", &[0.25, -0.5]),
        targets(2),
    ]);
    assert!(
        message.contains("length 5") && message.contains("targets 2"),
        "names both counts: {message}"
    );
}

#[test]
fn an_input_whose_columns_differ_from_the_coefficients_is_refused_with_its_shape() {
    let message = refusal(vec![
        floats("coefficients", &[0.5, -1.0]),
        floats("intercepts", &[0.25]),
    ]);
    assert!(
        message.contains("[2, 3]"),
        "names the input shape: {message}"
    );
}
