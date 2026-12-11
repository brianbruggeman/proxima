//! `Compress` lowered to a `Gather` of the true positions of a lower-time
//! condition and evaluated on the CPU backend, on the ONNX node-test tensors
//! `test_compress_0`, `test_compress_1`, `test_compress_default_axis` and
//! `test_compress_negative_axis`. Each check goes through the shared
//! `assert_close!`, whose control alters the expectation and must fail.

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

const FLOAT_ELEMENT: i32 = 1;

macro_rules! node_bytes {
    ($name:literal, $file:literal) => {
        include_bytes!(concat!("fixtures/node_tensors/", $name, ".", $file, ".pb")) as &[u8]
    };
}

macro_rules! node_values {
    ($name:literal, $file:literal) => {{
        let tensor = decode_tensor(node_bytes!($name, $file)).expect("fixture is a TensorProto");
        decode_numeric_tensor(&tensor).expect("fixture decodes")
    }};
}

fn live_input(dims: &[i64]) -> ValueInfoProto<'static> {
    ValueInfoProto {
        name: "input",
        r#type: Some(TypeProto {
            value: Some(TypeValue::Tensor(TypeProtoTensor {
                elem_type: FLOAT_ELEMENT,
                shape: Some(TensorShapeProto {
                    dim: dims
                        .iter()
                        .map(|&extent| Dimension {
                            value: Some(DimensionValue::Value(extent)),
                            ..Dimension::default()
                        })
                        .collect(),
                }),
            })),
            ..TypeProto::default()
        }),
        ..ValueInfoProto::default()
    }
}

fn run(
    data: (&[u8], &[u8]),
    attribute: Vec<AttributeProto<'static>>,
) -> Result<Vec<ConstantLiteral>, proxima_onnx::lower::LowerError> {
    let input = decode_tensor(data.0).expect("input is a TensorProto");
    let values = decode_numeric_tensor(&input).expect("input decodes");
    let mut condition = decode_tensor(data.1).expect("condition is a TensorProto");
    condition.name = "condition";
    let node = NodeProto {
        input: vec!["input", "condition"],
        output: vec!["output"],
        op_type: "Compress",
        name: "compress",
        attribute,
        ..NodeProto::default()
    };
    let graph = GraphProto {
        node: vec![node],
        name: "compress_graph",
        initializer: vec![TensorProto { ..condition }],
        input: vec![live_input(&input.dims)],
        output: vec![ValueInfoProto {
            name: "output",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    };
    let lowered = lower_graph(&graph)?;
    let named: Vec<(&str, &[ConstantLiteral])> = lowered
        .initializers
        .iter()
        .map(|(name, data)| (name.as_str(), data.as_slice()))
        .chain([("input", values.as_slice())])
        .collect();
    let ids = [lowered.graph_outputs[0].1];
    let evaluated = evaluate_named(&lowered.program, &[], &named, &ids)
        .expect("the lowered program evaluates on the cpu backend");
    let (buffer, _) = evaluated.get_typed(ids[0]).expect("the output is present");
    Ok(buffer.to_words().expect("the output holds numeric words"))
}

fn axis(value: i64) -> AttributeProto<'static> {
    AttributeProto {
        name: "axis",
        i: value,
        ..AttributeProto::default()
    }
}

#[test]
fn rows_two_and_three_are_kept_along_axis_zero() {
    let out = run(
        (
            node_bytes!("test_compress_0", "input_0"),
            node_bytes!("test_compress_0", "input_1"),
        ),
        vec![axis(0)],
    )
    .expect("the node lowers");
    assert_close!("output", out, node_values!("test_compress_0", "output_0"));
}

#[test]
fn the_second_column_is_kept_along_axis_one() {
    let out = run(
        (
            node_bytes!("test_compress_1", "input_0"),
            node_bytes!("test_compress_1", "input_1"),
        ),
        vec![axis(1)],
    )
    .expect("the node lowers");
    assert_close!("output", out, node_values!("test_compress_1", "output_0"));
}

#[test]
fn no_axis_compresses_the_flattened_input() {
    let out = run(
        (
            node_bytes!("test_compress_default_axis", "input_0"),
            node_bytes!("test_compress_default_axis", "input_1"),
        ),
        vec![],
    )
    .expect("the node lowers");
    assert_close!(
        "output",
        out,
        node_values!("test_compress_default_axis", "output_0")
    );
}

#[test]
fn a_negative_axis_counts_from_the_last_dimension() {
    let out = run(
        (
            node_bytes!("test_compress_negative_axis", "input_0"),
            node_bytes!("test_compress_negative_axis", "input_1"),
        ),
        vec![axis(-1)],
    )
    .expect("the node lowers");
    assert_close!(
        "output",
        out,
        node_values!("test_compress_negative_axis", "output_0")
    );
}

#[test]
fn an_axis_outside_the_rank_is_refused_by_name() {
    let error = run(
        (
            node_bytes!("test_compress_0", "input_0"),
            node_bytes!("test_compress_0", "input_1"),
        ),
        vec![axis(2)],
    )
    .expect_err("axis 2 is outside rank 2");
    assert!(error.to_string().contains("Compress axis 2"), "{error}");
}
