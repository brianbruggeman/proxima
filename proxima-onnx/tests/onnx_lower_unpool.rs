//! `MaxUnpool` lowered through its flatten-scatter-reshape body and evaluated on
//! the CPU backend, on the ONNX node-test tensors: `test_maxunpool_export_without_output_shape`
//! (the inferred 4x4 plane) and `test_maxunpool_export_with_output_shape` (a 5x5
//! `output_shape` that pads the inferred plane on its high side). `indices` are
//! `[5, 7, 13, 15]` into the flattened output. Each check goes through the shared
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

type Fixture = (Vec<i64>, Vec<ConstantLiteral>);

const FLOAT_ELEMENT: i32 = 1;
const INT64_ELEMENT: i32 = 7;

macro_rules! node_values {
    ($name:literal, $file:literal) => {{
        let bytes: &[u8] =
            include_bytes!(concat!("fixtures/node_tensors/", $name, ".", $file, ".pb"));
        let tensor = decode_tensor(bytes).expect("fixture is a TensorProto");
        let values = decode_numeric_tensor(&tensor).expect("fixture decodes");
        (tensor.dims.clone(), values)
    }};
}

fn live<'a>(name: &'a str, fixture: &Fixture, element: i32) -> ValueInfoProto<'a> {
    ValueInfoProto {
        name,
        r#type: Some(TypeProto {
            value: Some(TypeValue::Tensor(TypeProtoTensor {
                elem_type: element,
                shape: Some(TensorShapeProto {
                    dim: fixture
                        .0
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

fn ints(name: &'static str, values: &[i64]) -> AttributeProto<'static> {
    AttributeProto {
        name,
        ints: values.to_vec(),
        ..AttributeProto::default()
    }
}

fn run(
    source: &Fixture,
    indices: &Fixture,
    output_shape: Option<&Fixture>,
) -> Vec<ConstantLiteral> {
    let mut inputs = vec!["x", "indices"];
    let initializer = output_shape.map(|shape| TensorProto {
        dims: shape.0.clone(),
        data_type: INT64_ELEMENT,
        name: "output_shape",
        int64_data: shape.1.iter().map(|&value| value as i64).collect(),
        ..TensorProto::default()
    });
    if initializer.is_some() {
        inputs.push("output_shape");
    }
    let node = NodeProto {
        input: inputs,
        output: vec!["y"],
        op_type: "MaxUnpool",
        name: "max_unpool",
        attribute: vec![ints("kernel_shape", &[2, 2]), ints("strides", &[2, 2])],
        ..NodeProto::default()
    };
    let graph = GraphProto {
        node: vec![node],
        name: "max_unpool_graph",
        initializer: initializer.into_iter().collect(),
        input: vec![
            live("x", source, FLOAT_ELEMENT),
            live("indices", indices, INT64_ELEMENT),
        ],
        output: vec![ValueInfoProto {
            name: "y",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    };
    let lowered = lower_graph(&graph).expect("the node lowers");
    let named: Vec<(&str, &[ConstantLiteral])> = lowered
        .initializers
        .iter()
        .map(|(name, data)| (name.as_str(), data.as_slice()))
        .chain([
            ("x", source.1.as_slice()),
            ("indices", indices.1.as_slice()),
        ])
        .collect();
    let id = lowered.graph_outputs[0].1;
    let evaluated = evaluate_named(&lowered.program, &[], &named, &[id])
        .expect("the lowered program evaluates on the cpu backend");
    let (buffer, _) = evaluated.get_typed(id).expect("the output is present");
    buffer.to_words().expect("the output holds numeric words")
}

#[test]
fn indices_address_the_inferred_plane_when_no_output_shape_is_given() {
    let source = node_values!("test_maxunpool_export_without_output_shape", "input_0");
    let indices = node_values!("test_maxunpool_export_without_output_shape", "input_1");
    let out = run(&source, &indices, None);
    let expected = node_values!("test_maxunpool_export_without_output_shape", "output_0");
    assert_close!("y", out, expected.1);
}

#[test]
fn a_larger_output_shape_pads_the_inferred_plane_with_zeros() {
    let source = node_values!("test_maxunpool_export_with_output_shape", "input_0");
    let indices = node_values!("test_maxunpool_export_with_output_shape", "input_1");
    let shape = node_values!("test_maxunpool_export_with_output_shape", "input_2");
    let out = run(&source, &indices, Some(&shape));
    let expected = node_values!("test_maxunpool_export_with_output_shape", "output_0");
    assert_close!("y", out, expected.1);
}
