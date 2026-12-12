//! `Normalizer` lowers through a function body. Each worked example is computed by hand from
//! `op_normalizer.py:13-29` (`x / np.maximum(norm, 1e-30)` per row) with inputs whose row norms
//! are powers of two, so every quotient is exact, and carries an altered expectation that must
//! not match. `Scaler` follows the same shape from `op_scaler.py:11-12`.

// the harness asserts on a successful lowering and evaluation, so a failure there is the test failure
#![allow(clippy::expect_used)]

use proxima_onnx::lower::{LowerError, lower_graph};
use proxima_onnx::messages::{
    AttributeProto, Dimension, DimensionValue, GraphProto, NodeProto, TensorShapeProto, TypeProto,
    TypeProtoTensor, TypeValue, ValueInfoProto,
};
use proxima_tensor::cpu::evaluate_named;
use proxima_tensor::op::ConstantLiteral;

const NARROW_ELEMENT: i32 = 1;
const INTEGER_ELEMENT: i32 = 6;
const WIDE_ELEMENT: i32 = 11;

fn value_info<'a>(name: &'a str, dims: &[i64], element: i32) -> ValueInfoProto<'a> {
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
                elem_type: element,
                shape: Some(TensorShapeProto { dim }),
            })),
            ..TypeProto::default()
        }),
        ..ValueInfoProto::default()
    }
}

fn norm(named: &'static str) -> AttributeProto<'static> {
    AttributeProto {
        name: "norm",
        s: named.as_bytes(),
        ..AttributeProto::default()
    }
}

fn normalizer_graph<'a>(
    attribute: Vec<AttributeProto<'a>>,
    dims: &[i64],
    element: i32,
) -> GraphProto<'a> {
    let node = NodeProto {
        input: vec!["x"],
        output: vec!["y"],
        op_type: "Normalizer",
        name: "normalizer",
        domain: "ai.onnx.ml",
        attribute,
        ..NodeProto::default()
    };
    GraphProto {
        node: vec![node],
        name: "normalizer_graph",
        input: vec![value_info("x", dims, element)],
        output: vec![value_info("y", dims, element)],
        ..GraphProto::default()
    }
}

fn evaluate(graph: &GraphProto<'_>, x_data: &[ConstantLiteral]) -> Vec<ConstantLiteral> {
    let lowered = lower_graph(graph).expect("the normalizer lowers");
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

fn assert_normalized(
    attribute: Vec<AttributeProto<'_>>,
    input: &[ConstantLiteral],
    expected: &[ConstantLiteral],
) {
    let graph = normalizer_graph(attribute, &[3, 4], NARROW_ELEMENT);
    let got = evaluate(&graph, input);
    assert_eq!(got, expected, "normalized rows");
    let mut altered = expected.to_vec();
    altered[0] += 1.0;
    assert_ne!(got, altered, "an altered expectation must not match");
}

fn refusal(dims: &[i64], element: i32, attribute: Vec<AttributeProto<'_>>) -> String {
    let graph = normalizer_graph(attribute, dims, element);
    let error: LowerError = lower_graph(&graph).expect_err("the normalizer is refused");
    error.to_string()
}

const MAX_INPUT: [ConstantLiteral; 12] = [
    1.0, -2.0, 4.0, -0.5, -0.5, 0.25, 0.125, 0.5, 0.0, 0.0, 0.0, 0.0,
];

#[test]
fn max_norm_divides_each_row_by_its_largest_magnitude() {
    // op_normalizer.py:15 row maxima 4 and 0.5; the all-zero row divides by the 1e-30 floor to 0
    let expected = [
        0.25, -0.5, 1.0, -0.125, -1.0, 0.5, 0.25, 1.0, 0.0, 0.0, 0.0, 0.0,
    ];
    assert_normalized(vec![norm("MAX")], &MAX_INPUT, &expected);
}

#[test]
fn an_absent_norm_attribute_is_max() {
    let expected = [
        0.25, -0.5, 1.0, -0.125, -1.0, 0.5, 0.25, 1.0, 0.0, 0.0, 0.0, 0.0,
    ];
    assert_normalized(Vec::new(), &MAX_INPUT, &expected);
}

#[test]
fn l1_norm_divides_each_row_by_its_sum_of_magnitudes() {
    // op_normalizer.py:22 row sums of abs: 1+2+4+1 = 8 and 0.5+0.25+0.125+0.125 = 1
    let input = [
        1.0, -2.0, 4.0, 1.0, 0.5, -0.25, 0.125, 0.125, 0.0, 0.0, 0.0, 0.0,
    ];
    let expected = [
        0.125, -0.25, 0.5, 0.125, 0.5, -0.25, 0.125, 0.125, 0.0, 0.0, 0.0, 0.0,
    ];
    assert_normalized(vec![norm("L1")], &input, &expected);
}

#[test]
fn l2_norm_divides_each_row_by_the_root_of_its_sum_of_squares() {
    // op_normalizer.py:27-29 row roots: sqrt(16) = 4 and sqrt(4) = 2
    let input = [
        2.0, 2.0, 2.0, 2.0, -1.0, -1.0, -1.0, -1.0, 0.0, 0.0, 0.0, 0.0,
    ];
    let expected = [
        0.5, 0.5, 0.5, 0.5, -0.5, -0.5, -0.5, -0.5, 0.0, 0.0, 0.0, 0.0,
    ];
    assert_normalized(vec![norm("L2")], &input, &expected);
}

#[test]
fn the_all_zero_row_hits_the_floor_and_stays_zero_not_nan() {
    let graph = normalizer_graph(vec![norm("L1")], &[1, 4], NARROW_ELEMENT);
    let got = evaluate(&graph, &[0.0, 0.0, 0.0, 0.0]);
    assert!(got.iter().all(|word| *word == 0.0), "zero row: {got:?}");
}

#[test]
fn l1_read_as_max_would_not_match() {
    let input = [
        1.0, -2.0, 4.0, 1.0, 0.5, -0.25, 0.125, 0.125, 0.0, 0.0, 0.0, 0.0,
    ];
    let graph = normalizer_graph(vec![norm("L1")], &[3, 4], NARROW_ELEMENT);
    let got = evaluate(&graph, &input);
    let max_reading = [
        0.25, -0.5, 1.0, 0.25, 1.0, -0.5, 0.25, 0.25, 0.0, 0.0, 0.0, 0.0,
    ];
    assert_ne!(got, max_reading, "L1 divides by the sum, not the maximum");
}

#[test]
fn an_unknown_norm_is_refused_by_name() {
    let message = refusal(&[3, 4], NARROW_ELEMENT, vec![norm("L3")]);
    assert!(message.contains("L3"), "names the norm: {message}");
}

#[test]
fn a_rank_three_input_is_refused_naming_shape_and_rank() {
    let message = refusal(&[2, 3, 4], NARROW_ELEMENT, vec![norm("L2")]);
    assert!(
        message.contains("[2, 3, 4]") && message.contains("rank 3"),
        "names the shape: {message}"
    );
}

#[test]
fn a_rank_one_input_is_refused_naming_shape_and_rank() {
    let message = refusal(&[4], NARROW_ELEMENT, vec![norm("L2")]);
    assert!(
        message.contains("[4]") && message.contains("rank 1"),
        "names the shape: {message}"
    );
}

#[test]
fn an_integer_input_is_refused_naming_shape() {
    let message = refusal(&[3, 4], INTEGER_ELEMENT, vec![norm("MAX")]);
    assert!(
        message.contains("[3, 4]") && message.contains("not fractional"),
        "names the shape: {message}"
    );
}

#[test]
fn a_wide_input_is_refused_naming_shape_and_floor() {
    let message = refusal(&[3, 4], WIDE_ELEMENT, vec![norm("MAX")]);
    assert!(
        message.contains("[3, 4]") && message.contains("1e-30 floor"),
        "names the shape: {message}"
    );
}

fn listed(name: &'static str, values: &[ConstantLiteral]) -> AttributeProto<'static> {
    AttributeProto {
        name,
        floats: values.to_vec(),
        ..AttributeProto::default()
    }
}

fn scaler_graph<'a>(
    attribute: Vec<AttributeProto<'a>>,
    dims: &[i64],
    element: i32,
) -> GraphProto<'a> {
    let mut graph = normalizer_graph(attribute, dims, element);
    graph.node[0].op_type = "Scaler";
    graph.node[0].name = "scaler";
    graph
}

const SCALER_INPUT: [ConstantLiteral; 6] = [3.0, 5.0, 9.0, 1.0, -1.0, 0.5];

fn assert_scaled(attribute: Vec<AttributeProto<'_>>, element: i32, expected: &[ConstantLiteral]) {
    let graph = scaler_graph(attribute, &[2, 3], element);
    let got = evaluate(&graph, &SCALER_INPUT);
    assert_eq!(got, expected, "scaled rows");
    let mut altered = expected.to_vec();
    altered[0] += 1.0;
    assert_ne!(got, altered, "an altered expectation must not match");
}

fn scaler_refusal(attribute: Vec<AttributeProto<'_>>, element: i32) -> String {
    let graph = scaler_graph(attribute, &[2, 3], element);
    let error: LowerError = lower_graph(&graph).expect_err("the scaler is refused");
    error.to_string()
}

#[test]
fn scaler_subtracts_each_feature_offset_then_multiplies_by_its_scale() {
    // op_scaler.py:11-12 row 0: (3-1)*0.5, (5-2)*0.25, (9-4)*2; row 1: (1-1)*0.5, (-1-2)*0.25, (0.5-4)*2
    let attribute = vec![
        listed("offset", &[1.0, 2.0, 4.0]),
        listed("scale", &[0.5, 0.25, 2.0]),
    ];
    assert_scaled(
        attribute,
        NARROW_ELEMENT,
        &[1.0, 0.75, 10.0, 0.0, -0.75, -7.0],
    );
}

#[test]
fn scaler_broadcasts_one_offset_and_one_scale_over_every_feature() {
    // op_scaler.py:11-12 with offset 1 and scale 2: (x-1)*2 per word
    let attribute = vec![listed("offset", &[1.0]), listed("scale", &[2.0])];
    assert_scaled(
        attribute,
        NARROW_ELEMENT,
        &[4.0, 8.0, 16.0, 0.0, -4.0, -1.0],
    );
}

#[test]
fn scaler_mixes_per_feature_offsets_with_one_scale() {
    // op_scaler.py:11-12 with offsets 1,2,4 and scale 2: row 0 is 4, 6, 10; row 1 is 0, -6, -7
    let attribute = vec![listed("offset", &[1.0, 2.0, 4.0]), listed("scale", &[2.0])];
    assert_scaled(
        attribute,
        NARROW_ELEMENT,
        &[4.0, 6.0, 10.0, 0.0, -6.0, -7.0],
    );
}

#[test]
fn scaler_wide_input_widens_the_constants_and_gives_the_same_words() {
    // op_run.py:111 makes the lists single-width; a wider x widens them exactly
    let attribute = vec![
        listed("offset", &[1.0, 2.0, 4.0]),
        listed("scale", &[0.5, 0.25, 2.0]),
    ];
    assert_scaled(
        attribute,
        WIDE_ELEMENT,
        &[1.0, 0.75, 10.0, 0.0, -0.75, -7.0],
    );
}

#[test]
fn scaling_before_offsetting_would_not_match() {
    let attribute = vec![
        listed("offset", &[1.0, 2.0, 4.0]),
        listed("scale", &[0.5, 0.25, 2.0]),
    ];
    let got = evaluate(
        &scaler_graph(attribute, &[2, 3], NARROW_ELEMENT),
        &SCALER_INPUT,
    );
    let swapped = [0.5, -0.75, 14.0, -0.5, -2.25, -3.0];
    assert_ne!(
        got, swapped,
        "the offset comes off before the scale applies"
    );
}

#[test]
fn scaler_integer_input_is_refused_naming_shape_and_element() {
    let attribute = vec![listed("offset", &[1.0]), listed("scale", &[2.0])];
    let message = scaler_refusal(attribute, INTEGER_ELEMENT);
    assert!(
        message.contains("[2, 3]") && message.contains("not fractional"),
        "names the shape: {message}"
    );
}

#[test]
fn scaler_offset_of_the_wrong_length_is_refused_naming_counts() {
    let attribute = vec![listed("offset", &[1.0, 2.0]), listed("scale", &[2.0])];
    let message = scaler_refusal(attribute, NARROW_ELEMENT);
    assert!(
        message.contains("offset")
            && message.contains("2 values")
            && message.contains("3 features"),
        "names the attribute: {message}"
    );
}

#[test]
fn scaler_absent_scale_is_refused_naming_the_attribute() {
    let attribute = vec![listed("offset", &[1.0])];
    let message = scaler_refusal(attribute, NARROW_ELEMENT);
    assert!(
        message.contains("scale") && message.contains("0 values"),
        "names the attribute: {message}"
    );
}
