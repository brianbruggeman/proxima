//! `Col2Im` lowered as a constant scatter and evaluated on the CPU backend,
//! on the ONNX node-test tensors `test_col2im`, `test_col2im_5d`,
//! `test_col2im_dilations`, `test_col2im_pads` and `test_col2im_strides`.
//! Each check goes through the shared `assert_close!`, whose control alters
//! the expectation and must fail.

// the harness asserts on a successful lowering and evaluation, so a failure there is the test failure
#![allow(clippy::expect_used)]

use proxima_onnx::lower::{LowerError, lower_graph};
use proxima_onnx::messages::{
    AttributeProto, Dimension, DimensionValue, GraphProto, NodeProto, TensorShapeProto, TypeProto,
    TypeProtoTensor, TypeValue, ValueInfoProto,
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

macro_rules! node_inputs {
    ($name:literal) => {
        [
            node_bytes!($name, "input_0"),
            node_bytes!($name, "input_1"),
            node_bytes!($name, "input_2"),
        ]
    };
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
    data: [&[u8]; 3],
    attribute: Vec<AttributeProto<'static>>,
) -> Result<Vec<ConstantLiteral>, LowerError> {
    let input = decode_tensor(data[0]).expect("input is a TensorProto");
    let values = decode_numeric_tensor(&input).expect("input decodes");
    let mut image = decode_tensor(data[1]).expect("image_shape is a TensorProto");
    image.name = "image_shape";
    let mut block = decode_tensor(data[2]).expect("block_shape is a TensorProto");
    block.name = "block_shape";
    let node = NodeProto {
        input: vec!["input", "image_shape", "block_shape"],
        output: vec!["output"],
        op_type: "Col2Im",
        name: "col2im",
        attribute,
        ..NodeProto::default()
    };
    let graph = GraphProto {
        node: vec![node],
        name: "col2im_graph",
        initializer: vec![image, block],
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

fn ints(name: &'static str, values: &[i64]) -> AttributeProto<'static> {
    AttributeProto {
        name,
        ints: values.to_vec(),
        ..AttributeProto::default()
    }
}

#[test]
fn a_one_by_five_block_sums_overlapping_columns_into_a_five_by_five_image() {
    let out = run(node_inputs!("test_col2im"), vec![]).expect("the node lowers");
    assert_close!("output", out, node_values!("test_col2im", "output_0"));
}

#[test]
fn three_spatial_axes_scatter_with_the_same_rule() {
    let out = run(node_inputs!("test_col2im_5d"), vec![]).expect("the node lowers");
    assert_close!("output", out, node_values!("test_col2im_5d", "output_0"));
}

#[test]
fn dilations_space_the_kernel_taps_apart() {
    let out = run(
        node_inputs!("test_col2im_dilations"),
        vec![ints("dilations", &[1, 5])],
    )
    .expect("the node lowers");
    assert_close!(
        "output",
        out,
        node_values!("test_col2im_dilations", "output_0")
    );
}

#[test]
fn entries_that_land_in_padding_are_dropped() {
    let out = run(
        node_inputs!("test_col2im_pads"),
        vec![ints("pads", &[0, 1, 0, 1])],
    )
    .expect("the node lowers");
    assert_close!("output", out, node_values!("test_col2im_pads", "output_0"));
}

#[test]
fn strides_step_the_blocks_across_the_image() {
    let out = run(
        node_inputs!("test_col2im_strides"),
        vec![ints("strides", &[2, 2])],
    )
    .expect("the node lowers");
    assert_close!(
        "output",
        out,
        node_values!("test_col2im_strides", "output_0")
    );
}

#[test]
fn a_pads_attribute_of_the_wrong_length_is_refused_by_name() {
    let error = run(
        node_inputs!("test_col2im_pads"),
        vec![ints("pads", &[0, 1])],
    )
    .expect_err("two pads entries do not fit two spatial axes");
    assert!(
        error.to_string().contains("Col2Im pads has 2 entries"),
        "{error}"
    );
}
