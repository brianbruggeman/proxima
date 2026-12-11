//! `BitCast` lowered through [`proxima_onnx::lower::lower_graph`] and evaluated on the CPU
//! backend, on the ONNX node-test tensors. Every value is compared as the bits its element row
//! stores, never as a word, and each check has a control that alters the expected bits and must
//! fail.

// the harness asserts on a successful lowering and evaluation, so a failure there is the test failure
#![allow(clippy::expect_used)]

use proxima_numeric::DType;
use proxima_onnx::decode_tensor;
use proxima_onnx::lower::{decode_element_payload, lower_graph};
use proxima_onnx::messages::{
    AttributeProto, Dimension, DimensionValue, GraphProto, NodeProto, TensorShapeProto, TypeProto,
    TypeProtoTensor, TypeValue, ValueInfoProto,
};
use proxima_tensor::TensorError;
use proxima_tensor::cpu::{TypedBuffer, evaluate_named_exact};
use proxima_tensor::op::ConstantLiteral;

struct Fixture {
    element_type: i32,
    dims: Vec<i64>,
    payload: (DType, Vec<u8>),
}

macro_rules! node_values {
    ($name:literal, $file:literal) => {{
        let bytes: &[u8] =
            include_bytes!(concat!("fixtures/node_tensors/", $name, ".", $file, ".pb"));
        let tensor = decode_tensor(bytes).expect("fixture is a TensorProto");
        Fixture {
            element_type: tensor.data_type,
            dims: tensor.dims.clone(),
            payload: decode_element_payload(&tensor).expect("fixture has element bytes"),
        }
    }};
}

fn typed(name: &'static str, element_type: i32, dims: &[i64]) -> ValueInfoProto<'static> {
    let dim = dims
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
                elem_type: element_type,
                shape: Some(TensorShapeProto { dim }),
            })),
            denotation: "",
        }),
        doc_string: "",
    }
}

fn bitcast_graph(source: &Fixture, target: i64, produced: &Fixture) -> GraphProto<'static> {
    let node = NodeProto {
        input: vec!["x"],
        output: vec!["z"],
        op_type: "BitCast",
        name: "bit_node",
        attribute: vec![AttributeProto {
            name: "to",
            i: target,
            ..AttributeProto::default()
        }],
        ..NodeProto::default()
    };
    GraphProto {
        node: vec![node],
        name: "bit_graph",
        input: vec![typed("x", source.element_type, &source.dims)],
        output: vec![typed("z", produced.element_type, &produced.dims)],
        ..GraphProto::default()
    }
}

// an integer, a bool and a float wider than the word each hold values the word rounds, so each is
// fed at its own width; a float no wider than the word is fed as the word it is
fn fed_as_word(dtype: DType) -> bool {
    dtype.is_float() && dtype.bits() <= core::mem::size_of::<ConstantLiteral>() * 8
}

fn evaluate(
    source: &Fixture,
    target: i64,
    produced: &Fixture,
) -> Result<(TypedBuffer, Vec<u64>), TensorError> {
    let lowered = lower_graph(&bitcast_graph(source, target, produced)).expect("BitCast lowers");
    let (dtype, bytes) = &source.payload;
    let buffer = TypedBuffer::from_le_bytes(*dtype, bytes).expect("the source has an element row");
    let words = buffer.to_words().expect("the source has a word view");
    let word_feed: Vec<(&str, &[ConstantLiteral])> = vec![("x", words.as_slice())];
    let exact_feed: Vec<(&str, &TypedBuffer)> = vec![("x", &buffer)];
    let output = lowered.graph_outputs[0].1;
    let evaluated = match fed_as_word(*dtype) {
        true => evaluate_named_exact(&lowered.program, &[], &word_feed, (&[], &[output]))?,
        false => evaluate_named_exact(&lowered.program, &[], &[], (&exact_feed, &[output]))?,
    };
    let (held, shape) = evaluated
        .get_typed(output)
        .expect("the graph output is held in its own row");
    Ok((held.clone(), shape.to_vec()))
}

fn bits_of(buffer: &TypedBuffer) -> Vec<u64> {
    buffer
        .bit_values()
        .expect("the output has an element row")
        .iter()
        .map(|value| value.bits())
        .collect()
}

fn assert_bitcast(source: &Fixture, target: i64, expected: &Fixture) {
    let (dtype, bytes) = &expected.payload;
    let want = TypedBuffer::from_le_bytes(*dtype, bytes).expect("the output has an element row");

    let (got, shape) = evaluate(source, target, expected).expect("the bitcast evaluates");

    assert_eq!(got.dtype(), *dtype);
    assert_eq!(bits_of(&got), bits_of(&want));
    let logical: Vec<u64> = expected.dims.iter().map(|&dim| dim as u64).collect();
    assert_eq!(
        shape.iter().product::<u64>(),
        logical.iter().product::<u64>()
    );
    let mut altered = bytes.clone();
    altered[0] ^= 1;
    let altered = TypedBuffer::from_le_bytes(*dtype, &altered).expect("altered bytes read");
    assert_ne!(
        bits_of(&got),
        bits_of(&altered),
        "an altered expectation must not match"
    );
}

#[test]
fn int8_to_uint8_matches_the_node_suite_output() {
    let value = node_values!("test_bitcast_int8_to_uint8", "input_0");
    let expected = node_values!("test_bitcast_int8_to_uint8", "output_0");

    assert_bitcast(&value, 2, &expected);
}

#[test]
fn uint16_to_int16_matches_the_node_suite_output() {
    let value = node_values!("test_bitcast_uint16_to_int16", "input_0");
    let expected = node_values!("test_bitcast_uint16_to_int16", "output_0");

    assert_bitcast(&value, 5, &expected);
}

#[test]
fn uint32_to_int32_matches_the_node_suite_output() {
    let value = node_values!("test_bitcast_uint32_to_int32", "input_0");
    let expected = node_values!("test_bitcast_uint32_to_int32", "output_0");

    assert_bitcast(&value, 6, &expected);
}

#[test]
fn bool_to_uint8_matches_the_node_suite_output() {
    let value = node_values!("test_bitcast_bool_to_uint8", "input_0");
    let expected = node_values!("test_bitcast_bool_to_uint8", "output_0");

    assert_eq!(value.element_type, 9, "bool");
    assert_bitcast(&value, 2, &expected);
}

#[test]
fn a_bitcast_between_unequal_widths_is_refused_naming_both_formats() {
    let value = node_values!("test_bitcast_int8_to_uint8", "input_0");
    let wider = node_values!("test_bitcast_uint32_to_int32", "output_0");

    let outcome = evaluate(&value, 6, &wider);

    assert!(
        matches!(
            &outcome,
            Err(TensorError::BitCastWidth {
                from_bytes: 1,
                target_bytes: 4,
                ..
            })
        ),
        "{outcome:?}"
    );
}

#[test]
fn a_bitcast_without_a_to_attribute_is_refused() {
    let value = node_values!("test_bitcast_int8_to_uint8", "input_0");
    let expected = node_values!("test_bitcast_int8_to_uint8", "output_0");
    let mut graph = bitcast_graph(&value, 2, &expected);
    graph.node[0].attribute.clear();

    let outcome = lower_graph(&graph);

    assert!(
        matches!(&outcome, Err(error) if error.to_string().contains("`to`")),
        "{outcome:?}"
    );
}
