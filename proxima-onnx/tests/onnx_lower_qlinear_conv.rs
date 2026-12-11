//! `QLinearConv` lowered through its function body (shift, `Conv`, rescale, add
//! the output zero point, clip, round half to even, cast) and evaluated on the
//! CPU backend, on the ONNX node-test tensors, on a tie and on a per-channel
//! weight scale. Each node-test check goes through the shared `assert_close!`,
//! whose control alters the expectation and must fail.

// the harness asserts on a successful lowering and evaluation, so a failure there is the test failure
#![allow(clippy::expect_used)]

use proxima_onnx::decode_tensor;
use proxima_onnx::lower::{LowerError, element_format, lower_graph};
use proxima_onnx::messages::{
    Dimension, DimensionValue, GraphProto, NodeProto, TensorProto, TensorShapeProto, TypeProto,
    TypeProtoTensor, TypeValue, ValueInfoProto,
};
use proxima_tensor::cpu::{TypedBuffer, evaluate_named};
use proxima_tensor::op::ConstantLiteral;

#[macro_use]
#[path = "support/compare.rs"]
mod compare;

const INPUT_NAMES: [&str; 9] = [
    "x",
    "x_scale",
    "x_zero_point",
    "w",
    "w_scale",
    "w_zero_point",
    "y_scale",
    "y_zero_point",
    "b",
];
const UINT8: i32 = 2;
const SINGLE: i32 = 1;
const HALF_BYTES: [u8; 4] = [0x00, 0x00, 0x00, 0x3f];
const ONE_BYTES: [u8; 4] = [0x00, 0x00, 0x80, 0x3f];
const TWO_BYTES: [u8; 4] = [0x00, 0x00, 0x00, 0x40];

macro_rules! node_tensor {
    ($file:literal, $input:expr) => {{
        let bytes: &[u8] = include_bytes!(concat!(
            "fixtures/node_tensors/test_qlinearconv.",
            $file,
            ".pb"
        ));
        let mut tensor = decode_tensor(bytes).expect("fixture is a TensorProto");
        tensor.name = $input;
        tensor
    }};
}

fn qlinear_conv_graph(initializer: Vec<TensorProto<'_>>) -> GraphProto<'_> {
    let input = initializer.iter().map(|tensor| tensor.name).collect();
    GraphProto {
        node: vec![NodeProto {
            input,
            output: vec!["y"],
            op_type: "QLinearConv",
            name: "qlinear_conv",
            ..NodeProto::default()
        }],
        name: "qlinear_conv_graph",
        initializer,
        output: vec![ValueInfoProto {
            name: "y",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    }
}

fn evaluate(graph: &GraphProto<'_>) -> (TypedBuffer, Vec<u64>) {
    let lowered = lower_graph(graph).expect("the node lowers");
    let named: Vec<(&str, &[ConstantLiteral])> = lowered
        .initializers
        .iter()
        .map(|(name, data)| (name.as_str(), data.as_slice()))
        .collect();
    let output_node = lowered.graph_outputs[0].1;
    let evaluated = evaluate_named(&lowered.program, &[], &named, &[output_node])
        .expect("the lowered program evaluates on the cpu backend");
    let (typed, _) = evaluated
        .get_typed(output_node)
        .expect("the output is present");
    (typed.clone(), lowered.graph_output_shapes[0].1.clone())
}

fn raw<'a>(name: &'a str, data_type: i32, dims: &[i64], bytes: &'a [u8]) -> TensorProto<'a> {
    TensorProto {
        dims: dims.to_vec(),
        data_type,
        name,
        raw_data: Some(bytes),
        ..TensorProto::default()
    }
}

struct Unit<'a> {
    x: (&'a [u8], &'a [i64]),
    w: (&'a [u8], &'a [i64]),
    x_scale: &'a [u8],
    w_scale: (&'a [u8], &'a [i64]),
    y_zero_point: &'a [u8],
}

fn unit_inputs<'a>(unit: &Unit<'a>) -> Vec<TensorProto<'a>> {
    static ZERO: [u8; 1] = [0];
    vec![
        raw(INPUT_NAMES[0], UINT8, unit.x.1, unit.x.0),
        raw(INPUT_NAMES[1], SINGLE, &[1], unit.x_scale),
        raw(INPUT_NAMES[2], UINT8, &[1], &ZERO),
        raw(INPUT_NAMES[3], UINT8, unit.w.1, unit.w.0),
        raw(INPUT_NAMES[4], SINGLE, unit.w_scale.1, unit.w_scale.0),
        raw(INPUT_NAMES[5], UINT8, &[1], &ZERO),
        raw(INPUT_NAMES[6], SINGLE, &[1], &ONE_BYTES),
        raw(INPUT_NAMES[7], UINT8, &[1], unit.y_zero_point),
    ]
}

fn one_by_one<'a>(x_scale: &'a [u8], y_zero_point: &'a [u8]) -> Unit<'a> {
    static ONE: [u8; 1] = [1];
    Unit {
        x: (&ONE, &[1, 1, 1, 1]),
        w: (&ONE, &[1, 1, 1, 1]),
        x_scale,
        w_scale: (&ONE_BYTES, &[1]),
        y_zero_point,
    }
}

#[test]
fn node_test_convolution_requantizes_to_the_expected_bytes() {
    let inputs = vec![
        node_tensor!("input_0", INPUT_NAMES[0]),
        node_tensor!("input_1", INPUT_NAMES[1]),
        node_tensor!("input_2", INPUT_NAMES[2]),
        node_tensor!("input_3", INPUT_NAMES[3]),
        node_tensor!("input_4", INPUT_NAMES[4]),
        node_tensor!("input_5", INPUT_NAMES[5]),
        node_tensor!("input_6", INPUT_NAMES[6]),
        node_tensor!("input_7", INPUT_NAMES[7]),
    ];
    let output = node_tensor!("output_0", "y");
    let (typed, shape) = evaluate(&qlinear_conv_graph(inputs));
    let declared = element_format(output.data_type)
        .expect("the fixture's element type is known")
        .to_dtype()
        .expect("the fixture's element type has a dtype");
    assert_eq!(typed.dtype(), declared, "output element type");
    let values = typed.to_words().expect("the output has a word view");
    let want = proxima_onnx::decode_numeric_tensor(&output).expect("fixture decodes");
    let want_shape: Vec<u64> = output.dims.iter().map(|&dim| dim as u64).collect();
    assert_close!("qlinearconv", (values, shape), want, want_shape);
}

#[test]
fn a_tie_adds_the_output_zero_point_before_it_rounds_half_to_even() {
    // res = 1, ratio = 0.5, so 0.5 + 1 = 1.5 rounds to 2; round-then-add would give 0 + 1 = 1
    let one = [1u8];
    let (typed, shape) = evaluate(&qlinear_conv_graph(unit_inputs(&one_by_one(
        &HALF_BYTES,
        &one,
    ))));
    let values = typed.to_words().expect("the output has a word view");
    assert_close!("tie", (values, shape), [2.0], [1u64, 1, 1, 1]);
}

#[test]
fn a_per_channel_weight_scale_scales_each_output_channel() {
    let weights = [1u8, 1];
    let scales = [ONE_BYTES, TWO_BYTES].concat();
    let zero = [0u8];
    let unit = Unit {
        w: (&weights, &[2, 1, 1, 1]),
        w_scale: (&scales, &[2]),
        ..one_by_one(&ONE_BYTES, &zero)
    };
    let (typed, shape) = evaluate(&qlinear_conv_graph(unit_inputs(&unit)));
    let values = typed.to_words().expect("the output has a word view");
    assert_close!("per channel", (values, shape), [1.0, 2.0], [1u64, 2, 1, 1]);
}

#[test]
fn without_an_output_zero_point_the_result_takes_the_input_type() {
    // res = 3, ratio = 0.5, so 1.5 is clipped to 0..=255 and rounds half to even to 2, in uint8
    let three = [3u8];
    let zero = [0u8];
    let unit = Unit {
        x: (&three, &[1, 1, 1, 1]),
        ..one_by_one(&HALF_BYTES, &zero)
    };
    let mut inputs = unit_inputs(&unit);
    inputs.pop();
    let (typed, shape) = evaluate(&qlinear_conv_graph(inputs));
    let declared = element_format(UINT8)
        .expect("uint8 is a known element type")
        .to_dtype()
        .expect("uint8 has a dtype");
    assert_eq!(typed.dtype(), declared, "output element type");
    let values = typed.to_words().expect("the output has a word view");
    assert_close!("no zero point", (values, shape), [2.0], [1u64, 1, 1, 1]);
}

#[test]
fn a_constant_bias_joins_the_integer_sum_before_the_rescale() {
    // res = 1, bias = 3, so the sum is 4 and the ratio 1 keeps it
    let zero = [0u8];
    let bias = 3i32.to_le_bytes();
    let mut inputs = unit_inputs(&one_by_one(&ONE_BYTES, &zero));
    inputs.push(raw(INPUT_NAMES[8], 6, &[1], &bias));
    let (typed, shape) = evaluate(&qlinear_conv_graph(inputs));
    let values = typed.to_words().expect("the output has a word view");
    assert_close!("bias", (values, shape), [4.0], [1u64, 1, 1, 1]);
}

#[test]
fn a_constant_bias_that_can_pass_the_exact_range_is_refused_by_name() {
    let zero = [0u8];
    let bias = 16_777_216i32.to_le_bytes();
    let mut inputs = unit_inputs(&one_by_one(&ONE_BYTES, &zero));
    inputs.push(raw(INPUT_NAMES[8], 6, &[1], &bias));
    let error = lower_graph(&qlinear_conv_graph(inputs)).expect_err("65025 + 2^24 exceeds 2^24");
    let LowerError::UnsupportedShape {
        op_type, reason, ..
    } = error
    else {
        panic!("expected a named refusal, got {error:?}");
    };
    assert_eq!(op_type, "QLinearConv");
    assert!(reason.contains("sums up to Some(16842241)"), "{reason}");
}

#[test]
fn a_bias_that_is_not_a_lower_time_constant_is_refused_by_name() {
    let zero = [0u8];
    let initializer = unit_inputs(&one_by_one(&ONE_BYTES, &zero));
    let mut graph = qlinear_conv_graph(initializer);
    graph.node[0].input.push(INPUT_NAMES[8]);
    graph.input = vec![live_bias()];
    let error = lower_graph(&graph).expect_err("a live bias has no known range");
    let LowerError::UnsupportedShape {
        op_type, reason, ..
    } = error
    else {
        panic!("expected a named refusal, got {error:?}");
    };
    assert_eq!(op_type, "QLinearConv");
    assert!(
        reason.contains("range is unknown at lower time"),
        "{reason}"
    );
}

fn live_bias() -> ValueInfoProto<'static> {
    ValueInfoProto {
        name: INPUT_NAMES[8],
        r#type: Some(TypeProto {
            value: Some(TypeValue::Tensor(TypeProtoTensor {
                elem_type: 6,
                shape: Some(TensorShapeProto {
                    dim: vec![Dimension {
                        value: Some(DimensionValue::Value(1)),
                        denotation: "",
                    }],
                }),
            })),
            denotation: "",
        }),
        doc_string: "",
    }
}

#[test]
fn a_weight_past_the_exact_sum_bound_is_refused_by_name() {
    let wide = [255u8; 300];
    let one = [1u8];
    let unit = Unit {
        x: (&wide, &[1, 300, 1, 1]),
        w: (&wide, &[1, 300, 1, 1]),
        ..one_by_one(&ONE_BYTES, &one)
    };
    let error =
        lower_graph(&qlinear_conv_graph(unit_inputs(&unit))).expect_err("300 terms exceed 2^24");
    let LowerError::UnsupportedShape {
        op_type, reason, ..
    } = error
    else {
        panic!("expected a named refusal, got {error:?}");
    };
    assert_eq!(op_type, "QLinearConv");
    assert!(reason.contains("contracts Some(300) terms"), "{reason}");
}
