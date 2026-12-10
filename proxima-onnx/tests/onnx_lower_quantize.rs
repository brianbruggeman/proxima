//! `DequantizeLinear` lowered through [`proxima_onnx::lower::lower_graph`] and
//! evaluated on the CPU backend. Expected values are the node tests'
//! (`test_dequantizelinear*`, decoded from their .pb files) written as
//! literals; every comparison goes through the shared `assert_close!`, which
//! also asserts that an altered expectation does not match. Each tensor is a
//! live graph input that names its ONNX element type id on the wire, the form
//! the node tests feed; no scalar type is spelled.

// the harness asserts on a successful lowering and evaluation, so a failure there is the test failure
#![allow(clippy::expect_used)]

use proxima_onnx::lower::{LowerError, lower_graph};
use proxima_onnx::messages::{
    AttributeProto, Dimension, DimensionValue, GraphProto, NodeProto, TensorShapeProto, TypeProto,
    TypeProtoTensor, TypeValue, ValueInfoProto,
};
use proxima_tensor::cpu::evaluate_named;
use proxima_tensor::op::ConstantLiteral;

#[macro_use]
#[path = "support/compare.rs"]
mod compare;

const WIRE_FLOAT: i32 = 1;
const WIRE_UINT8: i32 = 2;
const WIRE_UINT16: i32 = 4;
const WIRE_INT16: i32 = 5;

/// One live graph input: its name, dims, ONNX element type id and elements.
struct Feed {
    name: &'static str,
    dims: Vec<i64>,
    wire: i32,
    words: Vec<ConstantLiteral>,
}

fn feed(name: &'static str, dims: &[i64], wire: i32, words: &[ConstantLiteral]) -> Feed {
    Feed {
        name,
        dims: dims.to_vec(),
        wire,
        words: words.to_vec(),
    }
}

fn input_info(feed: &Feed) -> ValueInfoProto<'static> {
    let dim = |extent: i64| Dimension {
        value: Some(DimensionValue::Value(extent)),
        denotation: "",
    };
    ValueInfoProto {
        name: feed.name,
        r#type: Some(TypeProto {
            value: Some(TypeValue::Tensor(TypeProtoTensor {
                elem_type: feed.wire,
                shape: Some(TensorShapeProto {
                    dim: feed.dims.iter().map(|&extent| dim(extent)).collect(),
                }),
            })),
            denotation: "",
        }),
        doc_string: "",
    }
}

fn int_attribute(name: &'static str, value: i64) -> AttributeProto<'static> {
    AttributeProto {
        name,
        i: value,
        ..AttributeProto::default()
    }
}

fn run(
    op_type: &'static str,
    attribute: Vec<AttributeProto<'static>>,
    feeds: &[Feed],
) -> Result<(Vec<ConstantLiteral>, Vec<u64>), LowerError> {
    let graph = GraphProto {
        node: vec![NodeProto {
            input: feeds.iter().map(|each| each.name).collect(),
            output: vec!["y"],
            op_type,
            name: op_type,
            attribute,
            ..NodeProto::default()
        }],
        name: "quantize_graph",
        input: feeds.iter().map(input_info).collect(),
        output: vec![ValueInfoProto {
            name: "y",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    };
    let lowered = lower_graph(&graph)?;
    let named: Vec<(&str, &[ConstantLiteral])> = lowered
        .graph_inputs
        .iter()
        .zip(feeds)
        .map(|(name, each)| (name.as_str(), each.words.as_slice()))
        .collect();
    let output = lowered.graph_outputs[0].1;
    let evaluated = evaluate_named(&lowered.program, &[], &named, &[output])
        .expect("the lowered program evaluates on the cpu backend");
    let (data, _) = evaluated.get(output).expect("the graph output is present");
    Ok((data.to_vec(), lowered.graph_output_shapes[0].1.clone()))
}

#[test]
fn dequantize_per_tensor_uint8_matches_the_node_test() {
    let actual = run(
        "DequantizeLinear",
        vec![],
        &[
            feed("x", &[4], WIRE_UINT8, &[0.0, 3.0, 128.0, 255.0]),
            feed("x_scale", &[], WIRE_FLOAT, &[2.0]),
            feed("x_zero_point", &[], WIRE_UINT8, &[128.0]),
        ],
    )
    .expect("DequantizeLinear lowers");

    assert_close!(
        "test_dequantizelinear",
        actual,
        [-256.0, -250.0, 0.0, 254.0],
        vec![4]
    );
}

#[test]
fn dequantize_per_axis_uint8_matches_the_node_test() {
    let actual = run(
        "DequantizeLinear",
        vec![],
        &[
            feed(
                "x",
                &[1, 3, 3, 2],
                WIRE_UINT8,
                &[
                    3.0, 89.0, 34.0, 200.0, 74.0, 59.0, 5.0, 24.0, 24.0, 87.0, 32.0, 13.0, 245.0,
                    99.0, 4.0, 142.0, 121.0, 102.0,
                ],
            ),
            feed("x_scale", &[3], WIRE_FLOAT, &[2.0, 4.0, 5.0]),
            feed("x_zero_point", &[3], WIRE_UINT8, &[84.0, 24.0, 196.0]),
        ],
    )
    .expect("DequantizeLinear lowers");

    assert_close!(
        "test_dequantizelinear_axis",
        actual,
        [
            -162.0, 10.0, -100.0, 232.0, -20.0, -50.0, -76.0, 0.0, 0.0, 252.0, 32.0, -44.0, 245.0,
            -485.0, -960.0, -270.0, -375.0, -470.0
        ],
        vec![1, 3, 3, 2]
    );
}

#[test]
fn dequantize_blocked_uint8_repeats_each_scale_over_its_block() {
    let actual = run(
        "DequantizeLinear",
        vec![int_attribute("axis", 1), int_attribute("block_size", 2)],
        &[
            feed(
                "x",
                &[1, 4, 3, 2],
                WIRE_UINT8,
                &[
                    3.0, 89.0, 34.0, 200.0, 74.0, 59.0, 5.0, 24.0, 24.0, 87.0, 32.0, 13.0, 5.0,
                    12.0, 12.0, 33.0, 65.0, 42.0, 245.0, 99.0, 4.0, 142.0, 121.0, 102.0,
                ],
            ),
            feed(
                "x_scale",
                &[1, 2, 3, 2],
                WIRE_FLOAT,
                &[3.0, 2.0, 4.0, 1.0, 2.0, 2.0, 5.0, 2.0, 4.0, 3.0, 5.0, 2.0],
            ),
            feed(
                "x_zero_point",
                &[1, 2, 3, 2],
                WIRE_UINT8,
                &[1.0, 0.0, 0.0, 1.0, 2.0, 20.0, 3.0, 2.0, 4.0, 3.0, 15.0, 2.0],
            ),
        ],
    )
    .expect("blocked DequantizeLinear lowers");

    assert_close!(
        "test_dequantizelinear_blocked",
        actual,
        [
            6.0, 178.0, 136.0, 199.0, 144.0, 78.0, 12.0, 48.0, 96.0, 86.0, 60.0, -14.0, 10.0, 20.0,
            32.0, 90.0, 250.0, 80.0, 1210.0, 194.0, 0.0, 417.0, 530.0, 200.0
        ],
        vec![1, 4, 3, 2]
    );
}

#[test]
fn dequantize_int16_reads_a_negative_zero_point() {
    let actual = run(
        "DequantizeLinear",
        vec![],
        &[
            feed("x", &[4], WIRE_INT16, &[-300.0, -30.0, -1025.0, 1270.0]),
            feed("x_scale", &[], WIRE_FLOAT, &[2.0]),
            feed("x_zero_point", &[], WIRE_INT16, &[-1024.0]),
        ],
    )
    .expect("DequantizeLinear lowers");

    assert_close!(
        "test_dequantizelinear_int16",
        actual,
        [1448.0, 1988.0, -2.0, 4588.0],
        vec![4]
    );
}

#[test]
fn dequantize_uint16_reads_a_zero_point_above_the_signed_range() {
    let actual = run(
        "DequantizeLinear",
        vec![],
        &[
            feed(
                "x",
                &[4],
                WIRE_UINT16,
                &[30000.0, 31000.0, 32768.0, 33000.0],
            ),
            feed("x_scale", &[], WIRE_FLOAT, &[2.0]),
            feed("x_zero_point", &[], WIRE_UINT16, &[32767.0]),
        ],
    )
    .expect("DequantizeLinear lowers");

    assert_close!(
        "test_dequantizelinear_uint16",
        actual,
        [-5534.0, -3534.0, 2.0, 466.0],
        vec![4]
    );
}

#[test]
fn dequantize_without_a_zero_point_scales_the_integers() {
    let actual = run(
        "DequantizeLinear",
        vec![],
        &[
            feed("x", &[3], WIRE_UINT8, &[0.0, 1.0, 255.0]),
            feed("x_scale", &[], WIRE_FLOAT, &[0.5]),
        ],
    )
    .expect("DequantizeLinear lowers");

    assert_close!("no zero point", actual, [0.0, 0.5, 127.5], vec![3]);
}

#[test]
fn dequantize_refuses_a_per_axis_scale_of_the_wrong_length() {
    let refusal = run(
        "DequantizeLinear",
        vec![],
        &[
            feed("x", &[1, 3, 1], WIRE_UINT8, &[1.0, 2.0, 3.0]),
            feed("x_scale", &[2], WIRE_FLOAT, &[1.0, 2.0]),
            feed("x_zero_point", &[2], WIRE_UINT8, &[0.0, 0.0]),
        ],
    )
    .expect_err("a two-long scale cannot scale a three-long axis");

    assert!(
        refusal
            .to_string()
            .contains("per-axis parameter of shape [2]"),
        "{refusal}"
    );
}
