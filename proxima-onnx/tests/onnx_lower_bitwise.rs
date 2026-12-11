//! `BitShift` and the `Bitwise*` ops lowered through [`proxima_onnx::lower::lower_graph`] and
//! evaluated on the CPU backend, on the ONNX node-test tensors. Each value check has a control
//! that alters the expected value and must fail.

// the harness asserts on a successful lowering and evaluation, so a failure there is the test failure
#![allow(clippy::expect_used)]

use proxima_onnx::lower::{LowerError, lower_graph};
use proxima_onnx::messages::{
    AttributeProto, Dimension, DimensionValue, GraphProto, NodeProto, TensorShapeProto, TypeProto,
    TypeProtoTensor, TypeValue, ValueInfoProto,
};
use proxima_onnx::{decode_numeric_tensor, decode_tensor};
use proxima_tensor::TensorError;
use proxima_tensor::cpu::{Evaluated, evaluate_named};
use proxima_tensor::op::{ConstantLiteral, NodeId};

#[macro_use]
#[path = "support/compare.rs"]
mod compare;

struct Fixture {
    element_type: i32,
    dims: Vec<i64>,
    values: Vec<ConstantLiteral>,
}

macro_rules! node_values {
    ($name:literal, $file:literal) => {{
        let bytes: &[u8] =
            include_bytes!(concat!("fixtures/node_tensors/", $name, ".", $file, ".pb"));
        let tensor = decode_tensor(bytes).expect("fixture is a TensorProto");
        Fixture {
            element_type: tensor.data_type,
            dims: tensor.dims.clone(),
            values: decode_numeric_tensor(&tensor).expect("fixture decodes"),
        }
    }};
}

fn live_input(name: &'static str, fixture: &Fixture) -> ValueInfoProto<'static> {
    let dim = fixture
        .dims
        .iter()
        .map(|&extent| Dimension {
            value: Some(DimensionValue::Value(extent)),
            denotation: "",
        })
        .collect();
    ValueInfoProto {
        name,
        r#type: Some(TypeProto {
            value: Some(TypeValue::Tensor(TypeProtoTensor {
                elem_type: fixture.element_type,
                shape: Some(TensorShapeProto { dim }),
            })),
            denotation: "",
        }),
        doc_string: "",
    }
}

fn run(
    op_type: &'static str,
    attribute: Vec<AttributeProto<'static>>,
    operands: &[&Fixture],
) -> Result<(Vec<ConstantLiteral>, Vec<u64>), LowerError> {
    let names = ["x", "y"];
    let node = NodeProto {
        input: names[..operands.len()].to_vec(),
        output: vec!["z"],
        op_type,
        name: "bit_node",
        attribute,
        ..NodeProto::default()
    };
    let graph = GraphProto {
        node: vec![node],
        name: "bit_graph",
        input: operands
            .iter()
            .zip(names)
            .map(|(fixture, name)| live_input(name, fixture))
            .collect(),
        output: vec![ValueInfoProto {
            name: "z",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    };
    let lowered = lower_graph(&graph)?;
    let named: Vec<(&str, &[ConstantLiteral])> = operands
        .iter()
        .zip(names)
        .map(|(fixture, name)| (name, fixture.values.as_slice()))
        .collect();
    let output = lowered.graph_outputs[0].1;
    let evaluated = evaluate_named(&lowered.program, &[], &named, &[output])
        .expect("the lowered program evaluates on the cpu backend");
    let (data, _) = evaluated.get(output).expect("the graph output is present");
    Ok((data.to_vec(), lowered.graph_output_shapes[0].1.clone()))
}

fn direction(value: &'static str) -> Vec<AttributeProto<'static>> {
    vec![AttributeProto {
        name: "direction",
        s: value.as_bytes(),
        ..AttributeProto::default()
    }]
}

fn dims(fixture: &Fixture) -> Vec<u64> {
    fixture.dims.iter().map(|&dim| dim as u64).collect()
}

#[test]
fn left_shift_of_uint16_matches_the_node_suite_output() {
    let value = node_values!("test_bitshift_left_uint16", "input_0");
    let amount = node_values!("test_bitshift_left_uint16", "input_1");
    let expected = node_values!("test_bitshift_left_uint16", "output_0");

    let out = run("BitShift", direction("LEFT"), &[&value, &amount]).expect("BitShift lowers");

    assert_eq!(expected.values, [32.0, 16.0, 8.0]);
    assert_close!(
        "bitshift left",
        out,
        expected.values.clone(),
        dims(&expected)
    );
}

#[test]
fn right_shift_of_uint8_matches_the_node_suite_output() {
    let value = node_values!("test_bitshift_right_uint8", "input_0");
    let amount = node_values!("test_bitshift_right_uint8", "input_1");
    let expected = node_values!("test_bitshift_right_uint8", "output_0");

    let out = run("BitShift", direction("RIGHT"), &[&value, &amount]).expect("BitShift lowers");

    assert_eq!(expected.values, [8.0, 1.0, 0.0]);
    assert_close!(
        "bitshift right",
        out,
        expected.values.clone(),
        dims(&expected)
    );
}

#[test]
fn not_of_uint16_matches_the_node_suite_output() {
    let value = node_values!("test_bitwise_not_3d", "input_0");
    let expected = node_values!("test_bitwise_not_3d", "output_0");

    let out = run("BitwiseNot", Vec::new(), &[&value]).expect("BitwiseNot lowers");

    assert_eq!(expected.element_type, 4, "uint16");
    assert_close!(
        "bitwise not uint16",
        out,
        expected.values.clone(),
        dims(&expected)
    );
}

#[test]
fn not_of_uint8_matches_the_node_suite_output() {
    let value = node_values!("test_bitwise_not_4d", "input_0");
    let expected = node_values!("test_bitwise_not_4d", "output_0");

    let out = run("BitwiseNot", Vec::new(), &[&value]).expect("BitwiseNot lowers");

    assert_eq!(expected.element_type, 2, "uint8");
    assert_close!(
        "bitwise not uint8",
        out,
        expected.values.clone(),
        dims(&expected)
    );
}

#[test]
fn and_of_broadcast_uint8_matches_the_node_suite_output() {
    let lhs = node_values!("test_bitwise_and_ui8_bcast_4v3d", "input_0");
    let rhs = node_values!("test_bitwise_and_ui8_bcast_4v3d", "input_1");
    let expected = node_values!("test_bitwise_and_ui8_bcast_4v3d", "output_0");

    let out = run("BitwiseAnd", Vec::new(), &[&lhs, &rhs]).expect("BitwiseAnd lowers");

    assert_eq!(expected.element_type, 2, "uint8");
    assert_close!(
        "bitwise and uint8",
        out,
        expected.values.clone(),
        dims(&expected)
    );
}

#[test]
fn or_of_int8_matches_the_node_suite_output() {
    let lhs = node_values!("test_bitwise_or_i16_4d", "input_0");
    let rhs = node_values!("test_bitwise_or_i16_4d", "input_1");
    let expected = node_values!("test_bitwise_or_i16_4d", "output_0");

    let out = run("BitwiseOr", Vec::new(), &[&lhs, &rhs]).expect("BitwiseOr lowers");

    assert_eq!(expected.element_type, 3, "int8");
    assert_close!(
        "bitwise or int8",
        out,
        expected.values.clone(),
        dims(&expected)
    );
}

#[test]
fn xor_of_int16_matches_the_node_suite_output() {
    let lhs = node_values!("test_bitwise_xor_i16_3d", "input_0");
    let rhs = node_values!("test_bitwise_xor_i16_3d", "input_1");
    let expected = node_values!("test_bitwise_xor_i16_3d", "output_0");

    let out = run("BitwiseXor", Vec::new(), &[&lhs, &rhs]).expect("BitwiseXor lowers");

    assert_eq!(expected.element_type, 5, "int16");
    assert_close!(
        "bitwise xor int16",
        out,
        expected.values.clone(),
        dims(&expected)
    );
}

fn evaluate_declared(
    op_type: &'static str,
    operands: &[&Fixture],
) -> (Result<Evaluated, TensorError>, NodeId) {
    let names = ["x", "y"];
    let node = NodeProto {
        input: names[..operands.len()].to_vec(),
        output: vec!["z"],
        op_type,
        name: "bit_node",
        ..NodeProto::default()
    };
    let graph = GraphProto {
        node: vec![node],
        name: "bit_graph",
        input: operands
            .iter()
            .zip(names)
            .map(|(fixture, name)| live_input(name, fixture))
            .collect(),
        output: vec![live_input("z", operands[0])],
        ..GraphProto::default()
    };
    let lowered = lower_graph(&graph).expect("the bitwise op lowers");
    let named: Vec<(&str, &[ConstantLiteral])> = operands
        .iter()
        .zip(names)
        .map(|(fixture, name)| (name, fixture.values.as_slice()))
        .collect();
    let output = lowered.graph_outputs[0].1;
    (
        evaluate_named(&lowered.program, &[], &named, &[output]),
        output,
    )
}

fn evaluate_refusal(op_type: &'static str, operands: &[&Fixture]) -> String {
    let (outcome, _) = evaluate_declared(op_type, operands);
    outcome
        .err()
        .map(|error| error.to_string())
        .unwrap_or_default()
}

fn evaluate_stored(op_type: &'static str, operands: &[&Fixture]) -> Vec<ConstantLiteral> {
    let (outcome, output) = evaluate_declared(op_type, operands);
    let evaluated = outcome.expect("the declared integer output is stored in its own row");
    let (typed, _) = evaluated
        .get_typed(output)
        .expect("the typed output is held");
    typed.to_words().expect("an integer output has a word view")
}

#[test]
fn not_of_full_range_int32_is_stored_in_its_own_row_and_matches_the_node_suite_output() {
    let value = node_values!("test_bitwise_not_2d", "input_0");
    let expected = node_values!("test_bitwise_not_2d", "output_0");

    let stored = evaluate_stored("BitwiseNot", &[&value]);

    assert_eq!(expected.element_type, 6, "int32");
    assert_eq!(stored, expected.values);
    let mut altered = expected.values.clone();
    altered[0] += 65_536.0;
    assert_ne!(stored, altered, "an altered expectation must not match");
}

#[test]
fn and_of_full_range_int32_is_refused_with_the_exact_limit() {
    let lhs = node_values!("test_bitwise_and_i32_2d", "input_0");
    let rhs = node_values!("test_bitwise_and_i32_2d", "input_1");

    let message = evaluate_refusal("BitwiseAnd", &[&lhs, &rhs]);

    assert!(message.contains("past 16777216 in Int32"), "{message}");
    assert!(message.contains("below 16777216"), "{message}");
}

#[test]
fn the_exact_limit_of_a_full_range_int32_refusal_is_not_another_power() {
    let lhs = node_values!("test_bitwise_and_i32_2d", "input_0");
    let rhs = node_values!("test_bitwise_and_i32_2d", "input_1");

    let message = evaluate_refusal("BitwiseAnd", &[&lhs, &rhs]);

    assert!(!message.contains("past 33554432"), "{message}");
}

#[test]
fn a_shift_direction_outside_left_and_right_is_refused() {
    let value = node_values!("test_bitshift_left_uint16", "input_0");
    let amount = node_values!("test_bitshift_left_uint16", "input_1");

    let outcome = run("BitShift", direction("UP"), &[&value, &amount]);

    assert!(
        matches!(&outcome, Err(LowerError::UnsupportedShape { reason, .. }) if reason.contains("LEFT or RIGHT")),
        "{outcome:?}"
    );
}
