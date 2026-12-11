//! `STFT` lowered through its framing and DFT body and evaluated on the CPU
//! backend, on the ONNX node-test tensors. The comparison is relative to each
//! expected value; the control alters the first expectation and must fail.

// the harness asserts on a successful lowering and evaluation, so a failure there is the test failure
#![allow(clippy::expect_used)]

use proxima_onnx::lower::{LowerError, Lowered, lower_graph};
use proxima_onnx::messages::{GraphProto, NodeProto, TensorProto, ValueInfoProto};
use proxima_onnx::{decode_numeric_tensor, decode_tensor};
use proxima_tensor::Op;
use proxima_tensor::cpu::evaluate_named;
use proxima_tensor::op::ConstantLiteral;

type Fixture = (Vec<i64>, Vec<ConstantLiteral>);

const RELATIVE: ConstantLiteral = 1e-4;

macro_rules! node_values {
    ($name:literal, $file:literal) => {{
        let bytes: &[u8] =
            include_bytes!(concat!("fixtures/node_tensors/", $name, ".", $file, ".pb"));
        let tensor = decode_tensor(bytes).expect("fixture is a TensorProto");
        let values = decode_numeric_tensor(&tensor).expect("fixture decodes");
        (tensor.dims.clone(), values)
    }};
}

fn float_tensor<'a>(name: &'a str, fixture: &Fixture) -> TensorProto<'a> {
    TensorProto {
        dims: fixture.0.clone(),
        data_type: 1,
        float_data: fixture.1.clone(),
        name,
        ..TensorProto::default()
    }
}

fn scalar_tensor<'a>(name: &'a str, fixture: &Fixture) -> TensorProto<'a> {
    TensorProto {
        data_type: 7,
        int64_data: fixture.1.iter().map(|&value| value as i64).collect(),
        name,
        ..TensorProto::default()
    }
}

fn lowered(
    inputs: Vec<&'static str>,
    initializer: Vec<TensorProto<'_>>,
) -> Result<Lowered, LowerError> {
    let node = NodeProto {
        input: inputs,
        output: vec!["output"],
        op_type: "STFT",
        name: "stft",
        ..NodeProto::default()
    };
    let graph = GraphProto {
        node: vec![node],
        name: "stft_graph",
        initializer,
        output: vec![ValueInfoProto {
            name: "output",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    };
    lower_graph(&graph)
}

fn evaluate(
    inputs: Vec<&'static str>,
    initializer: Vec<TensorProto<'_>>,
) -> Result<(Vec<ConstantLiteral>, Vec<u64>), LowerError> {
    let lowered = lowered(inputs, initializer)?;
    let named: Vec<(&str, &[ConstantLiteral])> = lowered
        .initializers
        .iter()
        .map(|(name, data)| (name.as_str(), data.as_slice()))
        .collect();
    let id = lowered.graph_outputs[0].1;
    let evaluated = evaluate_named(&lowered.program, &[], &named, &[id])
        .expect("the lowered program evaluates on the cpu backend");
    let data = evaluated.get(id).expect("the output is present").0.to_vec();
    Ok((data, lowered.graph_output_shapes[0].1.clone()))
}

// table angles lose low bits at large n k, so a zero bin drifts by a fraction of the peak
fn within(actual: &[ConstantLiteral], expected: &[ConstantLiteral]) -> bool {
    let peak = expected
        .iter()
        .fold(0.0, |top: ConstantLiteral, value| top.max(value.abs()));
    actual.len() == expected.len()
        && actual
            .iter()
            .zip(expected)
            .all(|(left, right)| (left - right).abs() <= RELATIVE * (1.0 + peak))
}

fn assert_matches(label: &str, got: (Vec<ConstantLiteral>, Vec<u64>), expected: &Fixture) {
    let dims: Vec<u64> = expected.0.iter().map(|&dim| dim as u64).collect();
    assert_eq!(got.1, dims, "{label}: output shape");
    assert!(within(&got.0, &expected.1), "{label}: {:?}", got.0);
    let mut altered = expected.1.clone();
    altered[0] += 1.0;
    assert!(
        !within(&got.0, &altered),
        "{label}: the altered control must fail"
    );
}

#[test]
fn frame_length_input_frames_the_signal_without_a_window() {
    let signal = node_values!("test_stft", "input_0");
    let step = node_values!("test_stft", "input_1");
    let length = node_values!("test_stft", "input_2");
    let expected = node_values!("test_stft", "output_0");
    let initializer = vec![
        float_tensor("signal", &signal),
        scalar_tensor("frame_step", &step),
        scalar_tensor("frame_length", &length),
    ];
    let got = evaluate(
        vec!["signal", "frame_step", "", "frame_length"],
        initializer,
    )
    .expect("the node lowers");
    assert_matches("stft", got, &expected);
}

#[test]
fn window_weights_each_frame_before_the_transform() {
    let signal = node_values!("test_stft_with_window", "input_0");
    let step = node_values!("test_stft_with_window", "input_1");
    let window = node_values!("test_stft_with_window", "input_2");
    let expected = node_values!("test_stft_with_window", "output_0");
    let initializer = vec![
        float_tensor("signal", &signal),
        scalar_tensor("frame_step", &step),
        float_tensor("window", &window),
    ];
    let got =
        evaluate(vec!["signal", "frame_step", "window"], initializer).expect("the node lowers");
    assert_matches("stft window", got, &expected);
}

fn contractions(program: &Lowered) -> usize {
    program
        .program
        .iter()
        .filter(|lowered_op| matches!(lowered_op, Op::Reduce(_)))
        .count()
}

#[test]
fn the_stft_node_test_lowers_without_a_matrix_contraction() {
    let signal = node_values!("test_stft", "input_0");
    let step = node_values!("test_stft", "input_1");
    let length = node_values!("test_stft", "input_2");
    let initializer = vec![
        float_tensor("signal", &signal),
        scalar_tensor("frame_step", &step),
        scalar_tensor("frame_length", &length),
    ];
    let inputs = vec!["signal", "frame_step", "", "frame_length"];
    let program = lowered(inputs, initializer).expect("the node lowers");
    assert_eq!(contractions(&program), 0);
}

#[test]
fn window_that_disagrees_with_frame_length_is_refused_by_name() {
    let signal = node_values!("test_stft_with_window", "input_0");
    let step = node_values!("test_stft_with_window", "input_1");
    let window = node_values!("test_stft_with_window", "input_2");
    let length: Fixture = (Vec::new(), vec![8.0]);
    let initializer = vec![
        float_tensor("signal", &signal),
        scalar_tensor("frame_step", &step),
        float_tensor("window", &window),
        scalar_tensor("frame_length", &length),
    ];
    let error = evaluate(
        vec!["signal", "frame_step", "window", "frame_length"],
        initializer,
    )
    .expect_err("a mismatched window is refused");
    assert!(format!("{error}").contains("match the window"), "{error}");
}
