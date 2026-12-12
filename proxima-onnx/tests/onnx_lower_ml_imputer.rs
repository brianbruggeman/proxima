//! `Imputer` lowers through a function body. Each worked example is computed by hand from
//! `op_imputer.py:37-45`: per column, an entry that is NaN (a NaN replaced value) or equal to the
//! replaced value becomes `values[min(column, len - 1)]`. Each carries an altered expectation
//! that must not match.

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
const INTEGER_ELEMENT: i32 = 7;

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

fn floats(values: &[ConstantLiteral]) -> AttributeProto<'static> {
    AttributeProto {
        name: "imputed_value_floats",
        floats: values.to_vec(),
        ..AttributeProto::default()
    }
}

fn integers(values: &[i64]) -> AttributeProto<'static> {
    AttributeProto {
        name: "imputed_value_int64s",
        ints: values.to_vec(),
        ..AttributeProto::default()
    }
}

fn replaced_float(value: ConstantLiteral) -> AttributeProto<'static> {
    AttributeProto {
        name: "replaced_value_float",
        f: value,
        ..AttributeProto::default()
    }
}

fn replaced_integer(value: i64) -> AttributeProto<'static> {
    AttributeProto {
        name: "replaced_value_int64",
        i: value,
        ..AttributeProto::default()
    }
}

fn imputer_graph<'a>(
    attribute: Vec<AttributeProto<'a>>,
    dims: &[i64],
    element: i32,
) -> GraphProto<'a> {
    let node = NodeProto {
        input: vec!["x"],
        output: vec!["y"],
        op_type: "Imputer",
        name: "imputer",
        domain: "ai.onnx.ml",
        attribute,
        ..NodeProto::default()
    };
    GraphProto {
        node: vec![node],
        name: "imputer_graph",
        input: vec![value_info("x", dims, element)],
        output: vec![value_info("y", dims, element)],
        ..GraphProto::default()
    }
}

fn evaluate(graph: &GraphProto<'_>, x_data: &[ConstantLiteral]) -> Vec<ConstantLiteral> {
    let lowered = lower_graph(graph).expect("the imputer lowers");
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

fn assert_imputed(
    attribute: Vec<AttributeProto<'_>>,
    element: i32,
    input: &[ConstantLiteral],
    expected: &[ConstantLiteral],
) {
    let graph = imputer_graph(attribute, &[2, 3], element);
    let got = evaluate(&graph, input);
    assert_eq!(got, expected, "imputed rows");
    let mut altered = expected.to_vec();
    altered[0] += 1.0;
    assert_ne!(got, altered, "an altered expectation must not match");
}

fn refusal(dims: &[i64], attribute: Vec<AttributeProto<'_>>) -> String {
    let graph = imputer_graph(attribute, dims, NARROW_ELEMENT);
    let error: LowerError = lower_graph(&graph).expect_err("the imputer is refused");
    error.to_string()
}

const NAN: ConstantLiteral = ConstantLiteral::NAN;
const NAN_INPUT: [ConstantLiteral; 6] = [NAN, 2.0, 3.0, 4.0, NAN, 6.0];
const MARKED_INPUT: [ConstantLiteral; 6] = [-1.0, 2.0, 3.0, 4.0, -1.0, 6.0];

#[test]
fn a_nan_replaced_value_fills_each_nan_from_its_own_column() {
    // op_imputer.py:38-41 column 0 and 1 take values[0]=10 and values[1]=20
    let attribute = vec![floats(&[10.0, 20.0, 30.0]), replaced_float(NAN)];
    assert_imputed(
        attribute,
        NARROW_ELEMENT,
        &NAN_INPUT,
        &[10.0, 2.0, 3.0, 4.0, 20.0, 6.0],
    );
}

#[test]
fn one_value_fills_every_column_through_min_of_column_and_last() {
    // op_imputer.py:40 min(i, 0) is 0 for every column
    let attribute = vec![floats(&[7.0]), replaced_float(NAN)];
    assert_imputed(
        attribute,
        NARROW_ELEMENT,
        &NAN_INPUT,
        &[7.0, 2.0, 3.0, 4.0, 7.0, 6.0],
    );
}

#[test]
fn a_numeric_replaced_value_fills_each_equal_entry() {
    // op_imputer.py:43-45 entries equal to -1 become the column's value
    let attribute = vec![floats(&[10.0, 20.0, 30.0]), replaced_float(-1.0)];
    assert_imputed(
        attribute,
        NARROW_ELEMENT,
        &MARKED_INPUT,
        &[10.0, 2.0, 3.0, 4.0, 20.0, 6.0],
    );
}

#[test]
fn an_absent_replaced_value_is_zero() {
    let attribute = vec![floats(&[10.0, 20.0, 30.0])];
    let input = [0.0, 2.0, 3.0, 4.0, 0.0, 6.0];
    assert_imputed(
        attribute,
        NARROW_ELEMENT,
        &input,
        &[10.0, 2.0, 3.0, 4.0, 20.0, 6.0],
    );
}

#[test]
fn a_numeric_replaced_value_leaves_nan_entries_alone() {
    let attribute = vec![floats(&[10.0, 20.0, 30.0]), replaced_float(-1.0)];
    let graph = imputer_graph(attribute, &[2, 3], NARROW_ELEMENT);
    let got = evaluate(&graph, &[NAN, 2.0, 3.0, 4.0, 5.0, 6.0]);
    assert!(
        got[0].is_nan(),
        "op_imputer.py:45 compares with == so NaN stays: {got:?}"
    );
}

#[test]
fn int64_values_fill_an_int64_input() {
    // op_imputer.py:23-25 the int64 list and replaced_value_int64 apply when the float list is empty
    let attribute = vec![integers(&[10, 20, 30]), replaced_integer(-1)];
    assert_imputed(
        attribute,
        INTEGER_ELEMENT,
        &MARKED_INPUT,
        &[10.0, 2.0, 3.0, 4.0, 20.0, 6.0],
    );
}

#[test]
fn one_int64_value_fills_every_column() {
    let attribute = vec![integers(&[9]), replaced_integer(-1)];
    assert_imputed(
        attribute,
        INTEGER_ELEMENT,
        &MARKED_INPUT,
        &[9.0, 2.0, 3.0, 4.0, 9.0, 6.0],
    );
}

#[test]
fn filling_every_column_with_the_first_value_would_not_match() {
    let attribute = vec![floats(&[10.0, 20.0, 30.0]), replaced_float(NAN)];
    let got = evaluate(
        &imputer_graph(attribute, &[2, 3], NARROW_ELEMENT),
        &NAN_INPUT,
    );
    let first_only = [10.0, 2.0, 3.0, 4.0, 10.0, 6.0];
    assert_ne!(got, first_only, "each column takes its own value");
}

#[test]
fn a_rank_three_input_is_refused_naming_shape_and_rank() {
    let message = refusal(&[2, 3, 4], vec![floats(&[1.0]), replaced_float(NAN)]);
    assert!(
        message.contains("[2, 3, 4]") && message.contains("rank 3"),
        "names the shape: {message}"
    );
}

#[test]
fn a_rank_one_input_is_refused_naming_shape_and_rank() {
    let message = refusal(&[3], vec![floats(&[1.0]), replaced_float(NAN)]);
    assert!(
        message.contains("[3]") && message.contains("rank 1"),
        "names the shape: {message}"
    );
}

#[test]
fn a_value_list_of_the_wrong_length_is_refused_naming_counts() {
    let message = refusal(&[2, 3], vec![floats(&[1.0, 2.0]), replaced_float(NAN)]);
    assert!(
        message.contains("2 imputed values") && message.contains("3 columns"),
        "names the counts: {message}"
    );
}

#[test]
fn no_values_at_all_is_refused_naming_both_attributes() {
    let message = refusal(&[2, 3], vec![replaced_float(NAN)]);
    assert!(
        message.contains("imputed_value_floats") && message.contains("imputed_value_int64s"),
        "names the attributes: {message}"
    );
}

#[test]
fn an_int64_value_beyond_the_exact_limit_is_refused_naming_it() {
    let message = refusal(&[2, 3], vec![integers(&[16_777_217]), replaced_integer(0)]);
    assert!(message.contains("16777217"), "names the value: {message}");
}
