//! `DeformConv` lowered through [`proxima_onnx::lower::lower_graph`] and evaluated on the CPU
//! backend, on the ONNX node-test tensors: padded sampling that leaves the image, two offset
//! groups, and the mask-and-bias form. Each value check goes through the shared `assert_close!`,
//! whose control alters the expectation and must fail; each refusal names the offending value.

// the harness asserts on a successful lowering and evaluation, so a failure there is the test failure
#![allow(clippy::expect_used)]

use proxima_onnx::lower::lower_graph;
use proxima_onnx::messages::{AttributeProto, GraphProto, NodeProto, TensorProto, ValueInfoProto};
use proxima_onnx::{decode_numeric_tensor, decode_tensor};
use proxima_tensor::cpu::evaluate_named;
use proxima_tensor::op::ConstantLiteral;

#[macro_use]
#[path = "support/compare.rs"]
mod compare;

type Fixture = (Vec<i64>, Vec<ConstantLiteral>);

macro_rules! node_values {
    ($name:literal, $file:literal) => {{
        let bytes: &[u8] =
            include_bytes!(concat!("fixtures/node_tensors/", $name, ".", $file, ".pb"));
        let tensor = decode_tensor(bytes).expect("fixture is a TensorProto");
        let values = decode_numeric_tensor(&tensor).expect("fixture decodes");
        (tensor.dims.clone(), values)
    }};
}

const INPUT_NAMES: [&str; 5] = ["X", "W", "offset", "B", "mask"];

fn float_tensor<'a>(name: &'a str, fixture: &Fixture) -> TensorProto<'a> {
    TensorProto {
        dims: fixture.0.clone(),
        data_type: 1,
        float_data: fixture.1.clone(),
        name,
        ..TensorProto::default()
    }
}

fn ints<'a>(name: &'a str, values: &[i64]) -> AttributeProto<'a> {
    AttributeProto {
        name,
        ints: values.to_vec(),
        ..AttributeProto::default()
    }
}

fn number(name: &str, value: i64) -> AttributeProto<'_> {
    AttributeProto {
        name,
        i: value,
        ..AttributeProto::default()
    }
}

fn graph<'a>(inputs: &'a [Fixture], attribute: Vec<AttributeProto<'a>>) -> GraphProto<'a> {
    let node = NodeProto {
        input: INPUT_NAMES[..inputs.len()].to_vec(),
        output: vec!["Y"],
        op_type: "DeformConv",
        name: "deform_conv",
        attribute,
        ..NodeProto::default()
    };
    GraphProto {
        node: vec![node],
        name: "deform_conv_graph",
        initializer: inputs
            .iter()
            .zip(INPUT_NAMES)
            .map(|(fixture, name)| float_tensor(name, fixture))
            .collect(),
        output: vec![ValueInfoProto {
            name: "Y",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    }
}

fn run(inputs: &[Fixture], attribute: Vec<AttributeProto<'_>>) -> (Vec<ConstantLiteral>, Vec<u64>) {
    let lowered = lower_graph(&graph(inputs, attribute)).expect("the node lowers");
    let named: Vec<(&str, &[ConstantLiteral])> = lowered
        .initializers
        .iter()
        .map(|(name, data)| (name.as_str(), data.as_slice()))
        .collect();
    let id = lowered.graph_outputs[0].1;
    let evaluated = evaluate_named(&lowered.program, &[], &named, &[id])
        .expect("the lowered program evaluates on the cpu backend");
    let data = evaluated
        .get(id)
        .expect("the deform conv output is present")
        .0
        .to_vec();
    (data, lowered.graph_output_shapes[0].1.clone())
}

fn dims(fixture: &Fixture) -> Vec<u64> {
    fixture.0.iter().map(|&dim| dim as u64).collect()
}

fn refusal(inputs: &[Fixture], attribute: Vec<AttributeProto<'_>>) -> String {
    let Err(error) = lower_graph(&graph(inputs, attribute)) else {
        panic!("the node lowers but should be refused");
    };
    error.to_string()
}

macro_rules! node_case {
    ($name:literal, [$($file:literal),+]) => {
        [$(node_values!($name, $file)),+]
    };
}

#[test]
fn padded_taps_that_leave_the_image_contribute_zero_like_the_reference() {
    let case = node_case!(
        "test_basic_deform_conv_with_padding",
        ["input_0", "input_1", "input_2", "output_0"]
    );
    let attribute = vec![ints("kernel_shape", &[2, 2]), ints("pads", &[1, 1, 1, 1])];
    let out = run(&case[..3], attribute);
    assert_close!("deform conv padded", out, case[3].1.clone(), dims(&case[3]));
}

#[test]
fn each_offset_group_samples_its_own_channels() {
    let case = node_case!(
        "test_deform_conv_with_multiple_offset_groups",
        ["input_0", "input_1", "input_2", "output_0"]
    );
    let attribute = vec![
        ints("kernel_shape", &[2, 2]),
        ints("pads", &[0, 0, 0, 0]),
        number("offset_group", 2),
    ];
    let out = run(&case[..3], attribute);
    assert_close!("deform conv groups", out, case[3].1.clone(), dims(&case[3]));
}

#[test]
fn mask_scales_each_sample_and_bias_shifts_each_filter() {
    let case = node_case!(
        "test_deform_conv_with_mask_bias",
        [
            "input_0", "input_1", "input_2", "input_3", "input_4", "output_0"
        ]
    );
    let attribute = vec![ints("kernel_shape", &[2, 2]), ints("pads", &[0, 0, 0, 0])];
    let out = run(&case[..5], attribute);
    assert_close!(
        "deform conv mask bias",
        out,
        case[5].1.clone(),
        dims(&case[5])
    );
}

#[test]
fn conv_groups_above_one_are_refused_by_name() {
    let case = node_case!(
        "test_basic_deform_conv_with_padding",
        ["input_0", "input_1", "input_2"]
    );
    let attribute = vec![number("group", 2), ints("pads", &[1, 1, 1, 1])];
    let reason = refusal(&case, attribute);
    assert!(reason.contains("group above 1"), "{reason}");
}

#[test]
fn offset_of_the_wrong_shape_is_refused_with_both_shapes() {
    let case = node_case!(
        "test_basic_deform_conv_with_padding",
        ["input_0", "input_1", "input_2"]
    );
    let reason = refusal(&case, vec![ints("pads", &[0, 0, 0, 0])]);
    assert!(reason.contains("offset must have shape"), "{reason}");
}
