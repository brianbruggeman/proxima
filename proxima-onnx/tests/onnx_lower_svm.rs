//! `SVMRegressor` lowers through a function body. Each worked example is computed by hand from
//! `op_svm_helper.py:70-97` with small integers and dyadic fractions, so every product and sum is
//! exact in any accumulation order, and each carries an altered word that must not match.

// the harness asserts on a successful lowering and evaluation, so a failure there is the test failure
#![allow(clippy::expect_used)]

use proxima_onnx::lower::lower_graph;
use proxima_onnx::messages::{
    AttributeProto, Dimension, DimensionValue, GraphProto, NodeProto, TensorShapeProto, TypeProto,
    TypeProtoTensor, TypeValue, ValueInfoProto,
};
use proxima_tensor::cpu::evaluate_named;
use proxima_tensor::op::ConstantLiteral;

const FLOAT_ELEMENT: i32 = 1;
const INT64_ELEMENT: i32 = 7;

type Attributes = Vec<AttributeProto<'static>>;

fn value_info<'a>(name: &'a str, element: i32, dims: &[i64]) -> ValueInfoProto<'a> {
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

fn floats(name: &'static str, values: &[ConstantLiteral]) -> AttributeProto<'static> {
    AttributeProto {
        name,
        floats: values.to_vec(),
        ..AttributeProto::default()
    }
}

fn count(name: &'static str, value: i64) -> AttributeProto<'static> {
    AttributeProto {
        name,
        i: value,
        ..AttributeProto::default()
    }
}

fn text(name: &'static str, value: &'static str) -> AttributeProto<'static> {
    AttributeProto {
        name,
        s: value.as_bytes(),
        ..AttributeProto::default()
    }
}

fn replace(attribute: &mut Attributes, entry: AttributeProto<'static>) {
    attribute.retain(|held| held.name != entry.name);
    attribute.push(entry);
}

fn graph<'a>(attribute: &Attributes, input: &'a ValueInfoProto<'a>, rows: i64) -> GraphProto<'a> {
    let node = NodeProto {
        input: vec!["x"],
        output: vec!["y"],
        op_type: "SVMRegressor",
        name: "regressor",
        domain: "ai.onnx.ml",
        attribute: attribute.clone(),
        ..NodeProto::default()
    };
    GraphProto {
        node: vec![node],
        name: "regressor_graph",
        input: vec![input.clone()],
        output: vec![value_info("y", FLOAT_ELEMENT, &[rows, 1])],
        ..GraphProto::default()
    }
}

fn run(attribute: &Attributes, data: &[ConstantLiteral], features: i64) -> Vec<u32> {
    let rows = data.len() as i64 / features;
    let input = value_info("x", FLOAT_ELEMENT, &[rows, features]);
    let lowered = lower_graph(&graph(attribute, &input, rows)).expect("the regressor lowers");
    let mut named: Vec<(&str, &[ConstantLiteral])> = lowered
        .initializers
        .iter()
        .map(|(name, words)| (name.as_str(), words.as_slice()))
        .collect();
    named.push(("x", data));
    let outputs: Vec<_> = lowered
        .graph_outputs
        .iter()
        .map(|(_, output_id)| *output_id)
        .collect();
    let evaluated =
        evaluate_named(&lowered.program, &[], &named, &outputs).expect("the program evaluates");
    let (typed, _) = evaluated.get_typed(outputs[0]).expect("output present");
    let words = typed.to_words().expect("the output has a word view");
    words.iter().map(|word| word.to_bits()).collect()
}

fn assert_words(attribute: &Attributes, data: &[ConstantLiteral], features: i64, expected: &[u32]) {
    let got = run(attribute, data, features);
    assert_eq!(got, expected, "output words");
    let mut altered = expected.to_vec();
    altered[0] ^= 1;
    assert_ne!(got, altered, "an altered word must not match");
}

fn refusal(attribute: &Attributes, element: i32, features: i64) -> String {
    let input = value_info("x", element, &[1, features]);
    lower_graph(&graph(attribute, &input, 1))
        .expect_err("the regressor is refused")
        .to_string()
}

fn assert_names(message: &str, words: &[&str]) {
    for word in words {
        assert!(message.contains(word), "{word:?} missing from: {message}");
    }
}

fn coefficient_attributes() -> Attributes {
    vec![
        count("n_targets", 1),
        count("n_supports", 0),
        text("post_transform", "NONE"),
        text("kernel_type", "LINEAR"),
        floats("coefficients", &[0.5, -1.0, 0.25]),
        floats("rho", &[0.75]),
    ]
}

fn support_attributes(kernel: &'static str, params: &[ConstantLiteral]) -> Attributes {
    vec![
        count("n_targets", 1),
        text("post_transform", "NONE"),
        text("kernel_type", kernel),
        floats("kernel_params", params),
    ]
}

fn poly_pair(params: &[ConstantLiteral]) -> Attributes {
    let mut attribute = support_attributes("POLY", params);
    attribute.extend([
        count("n_supports", 2),
        floats("support_vectors", &[1.0, 1.0, 2.0, 0.0]),
        floats("coefficients", &[1.0, -0.5]),
        floats("rho", &[-1.0]),
    ]);
    attribute
}

fn rbf_attributes(params: &[ConstantLiteral]) -> Attributes {
    let mut attribute = support_attributes("RBF", params);
    attribute.extend([
        count("n_supports", 1),
        floats("support_vectors", &[1.0, 2.0]),
        floats("coefficients", &[3.0]),
        floats("rho", &[0.5]),
    ]);
    attribute
}

const COEFFICIENT_ROWS: [ConstantLiteral; 6] = [1.0, 2.0, 3.0, -1.0, 0.5, 5.0];
const RBF_ROWS: [ConstantLiteral; 4] = [1.0, 2.0, 12.0, 2.0];

#[test]
fn no_supports_scores_the_coefficients_plus_rho() {
    // op_svm_helper.py:90-91: row 0 is (0.5 - 2 + 0.75) + 0.75 = +0.0, row 1 is (-0.5 - 0.5 + 1.25) + 0.75 = 1.0
    let expected = [0x0000_0000, 0x3F80_0000];
    assert_words(&coefficient_attributes(), &COEFFICIENT_ROWS, 3, &expected);
}

#[test]
fn no_supports_ignores_the_kernel_attributes() {
    // op_svm_helper.py:76-78 forces the plain kernel when n_supports is 0, so a negative POLY degree is never read
    let mut attribute = coefficient_attributes();
    replace(&mut attribute, text("kernel_type", "POLY"));
    attribute.push(floats("kernel_params", &[0.5, 1.0, -2.0]));
    let expected = [0x0000_0000, 0x3F80_0000];
    assert_words(&attribute, &COEFFICIENT_ROWS, 3, &expected);
}

#[test]
fn one_class_maps_a_zero_score_to_minus_one() {
    // op_svm_helper.py:94: 1 if s > 0 else -1, and row 0 scores exactly +0.0
    let mut attribute = coefficient_attributes();
    attribute.push(count("one_class", 1));
    let expected = [0xBF80_0000, 0x3F80_0000];
    assert_words(&attribute, &COEFFICIENT_ROWS, 3, &expected);
}

#[test]
fn a_support_chain_sums_coefficient_times_kernel_value() {
    // op_svm_helper.py:85-88: 2*3 + (-0.5*8) + 0.25 = 2.25
    let mut attribute = support_attributes("LINEAR", &[0.0, 0.0, 0.0]);
    attribute.extend([
        count("n_supports", 2),
        floats("support_vectors", &[1.0, 0.0, 0.0, 2.0]),
        floats("coefficients", &[2.0, -0.5]),
        floats("rho", &[0.25]),
    ]);
    assert_words(&attribute, &[3.0, 4.0], 2, &[0x4010_0000]);
}

#[test]
fn a_negative_zero_first_term_reads_as_positive_zero() {
    // the chain starts at +0.0 (op_svm_helper.py:82), so 0.0 + (-1 * 0) is +0.0
    let mut attribute = support_attributes("LINEAR", &[]);
    attribute.extend([
        count("n_supports", 1),
        floats("support_vectors", &[0.0, 0.0]),
        floats("coefficients", &[-1.0]),
        floats("rho", &[0.0]),
    ]);
    let got = run(&attribute, &[1.0, 1.0], 2);
    assert_eq!(got, [0x0000_0000]);
    assert_ne!(got, [0x8000_0000], "a chain without the seed gives -0.0");
}

#[test]
fn poly_kernel_squares_the_shifted_sum() {
    // op_svm_helper.py:54-57: (4*0.5+1)^2 = 9, (2*0.5+1)^2 = 4, so 9 - 2 - 1 = 6
    assert_words(&poly_pair(&[0.5, 1.0, 2.0]), &[1.0, 3.0], 2, &[0x40C0_0000]);
}

#[test]
fn poly_degree_truncates_toward_zero() {
    // op_svm_helper.py:42: int(2.75) is 2, so the output equals the degree 2 case
    assert_words(
        &poly_pair(&[0.5, 1.0, 2.75]),
        &[1.0, 3.0],
        2,
        &[0x40C0_0000],
    );
}

#[test]
fn poly_degree_zero_makes_every_kernel_one() {
    // s**0 is 1: 1 + (-0.5 * 1) + (-1) = -0.5
    assert_words(&poly_pair(&[0.5, 1.0, 0.0]), &[1.0, 3.0], 2, &[0xBF00_0000]);
}

#[test]
fn poly_degree_one_keeps_the_shifted_value() {
    // 1*3 + (-0.5 * 2) + (-1) = 1
    assert_words(&poly_pair(&[0.5, 1.0, 1.0]), &[1.0, 3.0], 2, &[0x3F80_0000]);
}

#[test]
fn rbf_kernel_decays_with_squared_distance() {
    // op_svm_helper.py:62-65: distance 0 gives exp(-0) = 1 so 3.5; distance^2 121 underflows to +0 so 0.5
    let expected = [0x4060_0000, 0x3F00_0000];
    assert_words(&rbf_attributes(&[1.0, 0.0, 0.0]), &RBF_ROWS, 2, &expected);
}

#[test]
fn rbf_kernel_never_reads_the_degree() {
    let expected = [0x4060_0000, 0x3F00_0000];
    assert_words(&rbf_attributes(&[1.0, 0.0, -2.0]), &RBF_ROWS, 2, &expected);
}

#[test]
fn sigmoid_kernel_saturates_to_plus_and_minus_one() {
    // op_svm_helper.py:58-61: tanh(20) and tanh(-20) round to 1 and -1, so 2 - 0.5 + 0.25 = 1.75
    let mut attribute = support_attributes("SIGMOID", &[1.0, 0.0, 0.0]);
    attribute.extend([
        count("n_supports", 2),
        floats("support_vectors", &[1.0, 0.0, -1.0, 0.0]),
        floats("coefficients", &[2.0, 0.5]),
        floats("rho", &[0.25]),
    ]);
    assert_words(&attribute, &[20.0, 0.0], 2, &[0x3FE0_0000]);
}

#[test]
fn a_negative_poly_degree_is_refused_naming_it() {
    let message = refusal(&poly_pair(&[0.5, 1.0, -2.0]), FLOAT_ELEMENT, 2);
    assert_names(&message, &["SVMRegressor", "POLY", "negative", "degree -2"]);
}

#[test]
fn a_poly_degree_above_two_is_refused_naming_it() {
    let message = refusal(&poly_pair(&[0.5, 1.0, 3.0]), FLOAT_ELEMENT, 2);
    let names = ["SVMRegressor", "POLY", "degree 3", "wide-precision"];
    assert_names(&message, &names);
}

#[test]
fn an_integer_input_is_refused_naming_its_type() {
    let message = refusal(&poly_pair(&[0.5, 1.0, 2.0]), INT64_ELEMENT, 2);
    assert_names(&message, &["SVMRegressor", "X", "int64", "floating"]);
}

#[test]
fn a_post_transform_other_than_none_is_refused_naming_it() {
    let mut attribute = coefficient_attributes();
    replace(&mut attribute, text("post_transform", "SOFTMAX"));
    let message = refusal(&attribute, FLOAT_ELEMENT, 3);
    assert_names(&message, &["post_transform", "SOFTMAX"]);
}

#[test]
fn an_unknown_kernel_is_refused_naming_it() {
    let mut attribute = poly_pair(&[0.5, 1.0, 2.0]);
    replace(&mut attribute, text("kernel_type", "CHI2"));
    let message = refusal(&attribute, FLOAT_ELEMENT, 2);
    assert_names(&message, &["kernel_type", "CHI2"]);
}

#[test]
fn support_vectors_of_the_wrong_length_are_refused_naming_the_attribute() {
    let mut attribute = poly_pair(&[0.5, 1.0, 2.0]);
    replace(&mut attribute, floats("support_vectors", &[1.0, 1.0, 2.0]));
    let message = refusal(&attribute, FLOAT_ELEMENT, 2);
    assert_names(&message, &["support_vectors", "3 entries", "4"]);
}
