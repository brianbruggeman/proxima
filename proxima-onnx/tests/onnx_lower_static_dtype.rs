//! Outputs computed from constants alone (`Dropout`'s mask, `EyeLike`, `Range`) keep the
//! element type their node declares when evaluated on the CPU backend, checked on the ONNX
//! node-test tensors. Each case also runs an altered expectation that must not match.

// the harness asserts on a successful lowering and evaluation, so a failure there is the test failure
#![allow(clippy::expect_used)]

use proxima_onnx::lower::{element_format, lower_graph};
use proxima_onnx::messages::{AttributeProto, GraphProto, NodeProto, TensorProto, ValueInfoProto};
use proxima_onnx::{decode_numeric_tensor, decode_tensor};
use proxima_tensor::cpu::evaluate_named;
use proxima_tensor::op::ConstantLiteral;

macro_rules! node_tensor {
    ($name:literal, $file:literal) => {{
        let bytes: &[u8] =
            include_bytes!(concat!("fixtures/node_tensors/", $name, ".", $file, ".pb"));
        decode_tensor(bytes).expect("fixture is a TensorProto")
    }};
}

fn initializer<'a>(name: &'a str, tensor: &TensorProto<'a>) -> TensorProto<'a> {
    TensorProto {
        name,
        ..tensor.clone()
    }
}

fn run_output(
    op_type: &'static str,
    inputs: &[(&'static str, &TensorProto<'_>)],
    outputs: &[&'static str],
) -> Vec<(proxima_tensor::cpu::TypedBuffer, Vec<ConstantLiteral>)> {
    run_output_with(op_type, Vec::new(), inputs, outputs)
}

fn run_output_with(
    op_type: &'static str,
    attribute: Vec<AttributeProto<'static>>,
    inputs: &[(&'static str, &TensorProto<'_>)],
    outputs: &[&'static str],
) -> Vec<(proxima_tensor::cpu::TypedBuffer, Vec<ConstantLiteral>)> {
    let node = NodeProto {
        input: inputs.iter().map(|(name, _)| *name).collect(),
        output: outputs.to_vec(),
        op_type,
        name: "node",
        attribute,
        ..NodeProto::default()
    };
    let graph = GraphProto {
        node: vec![node],
        name: "static_dtype_graph",
        initializer: inputs
            .iter()
            .map(|(name, tensor)| initializer(name, tensor))
            .collect(),
        output: outputs
            .iter()
            .map(|name| ValueInfoProto {
                name,
                ..ValueInfoProto::default()
            })
            .collect(),
        ..GraphProto::default()
    };
    let lowered = lower_graph(&graph).expect("the node lowers");
    let named: Vec<(&str, &[ConstantLiteral])> = lowered
        .initializers
        .iter()
        .map(|(name, data)| (name.as_str(), data.as_slice()))
        .collect();
    let ids: Vec<_> = lowered
        .graph_outputs
        .iter()
        .map(|(_, output_id)| *output_id)
        .collect();
    let evaluated =
        evaluate_named(&lowered.program, &[], &named, &ids).expect("the program evaluates");
    ids.iter()
        .map(|output_id| {
            let (typed, _) = evaluated
                .get_typed(*output_id)
                .expect("the output is present");
            let words = typed.to_words().expect("the output has a word view");
            (typed.clone(), words)
        })
        .collect()
}

fn assert_declared_type(want: &TensorProto<'_>, got: &proxima_tensor::cpu::TypedBuffer) {
    let declared = element_format(want.data_type)
        .expect("the fixture's element type is known")
        .to_dtype()
        .expect("the fixture's element type has a dtype");
    assert_eq!(got.dtype(), declared, "output element type");
}

fn assert_values_and_control(want: &TensorProto<'_>, got: &[ConstantLiteral]) {
    let expected = decode_numeric_tensor(want).expect("fixture decodes");
    assert_eq!(got, expected.as_slice(), "output values");
    let mut altered = expected;
    if let Some(first) = altered.first_mut() {
        *first += 1.0;
    }
    assert_ne!(
        got,
        altered.as_slice(),
        "an altered expectation must not match"
    );
}

#[test]
fn dropout_default_mask_is_a_bool_of_all_ones() {
    let data = node_tensor!("test_dropout_default_mask", "input_0");
    let want = node_tensor!("test_dropout_default_mask", "output_1");
    let outputs = run_output("Dropout", &[("x", &data)], &["y", "z"]);
    assert_declared_type(&want, &outputs[1].0);
    assert_values_and_control(&want, &outputs[1].1);
}

#[test]
fn range_over_int32_with_negative_delta_stays_int32() {
    let start = node_tensor!("test_range_int32_type_negative_delta", "input_0");
    let limit = node_tensor!("test_range_int32_type_negative_delta", "input_1");
    let delta = node_tensor!("test_range_int32_type_negative_delta", "input_2");
    let want = node_tensor!("test_range_int32_type_negative_delta", "output_0");
    let inputs = [("start", &start), ("limit", &limit), ("delta", &delta)];
    let outputs = run_output("Range", &inputs, &["output"]);
    assert_declared_type(&want, &outputs[0].0);
    assert_values_and_control(&want, &outputs[0].1);
}

#[test]
fn eyelike_without_dtype_takes_the_input_element_type() {
    let data = node_tensor!("test_eyelike_without_dtype", "input_0");
    let want = node_tensor!("test_eyelike_without_dtype", "output_0");
    let outputs = run_output("EyeLike", &[("x", &data)], &["y"]);
    assert_declared_type(&want, &outputs[0].0);
    assert_values_and_control(&want, &outputs[0].1);
}

#[test]
fn eyelike_with_dtype_evaluates_in_the_declared_wide_element_type() {
    let data = node_tensor!("test_eyelike_with_dtype", "input_0");
    let want = node_tensor!("test_eyelike_with_dtype", "output_0");
    let dtype = AttributeProto {
        name: "dtype",
        i: i64::from(want.data_type),
        ..AttributeProto::default()
    };
    let outputs = run_output_with("EyeLike", vec![dtype], &[("x", &data)], &["y"]);
    assert_declared_type(&want, &outputs[0].0);
    assert_values_and_control(&want, &outputs[0].1);
}
