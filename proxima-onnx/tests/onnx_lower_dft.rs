//! `DFT` lowered through its twiddle-table body and evaluated on the CPU
//! backend, on the ONNX node-test tensors. The transform sums hundreds of
//! products, so the comparison is relative to each expected value; the control
//! alters the first expectation and must fail.

// the harness asserts on a successful lowering and evaluation, so a failure there is the test failure
#![allow(clippy::expect_used)]

use proxima_onnx::lower::{LowerError, lower_graph};
use proxima_onnx::messages::{AttributeProto, GraphProto, NodeProto, TensorProto, ValueInfoProto};
use proxima_onnx::{decode_numeric_tensor, decode_tensor};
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

fn flag(name: &'static str, value: i64) -> AttributeProto<'static> {
    AttributeProto {
        name,
        i: value,
        ..AttributeProto::default()
    }
}

fn graph_for<'a>(
    signal: &'a Fixture,
    inputs: Vec<&'static str>,
    attribute: Vec<AttributeProto<'static>>,
    extra: Vec<TensorProto<'a>>,
) -> GraphProto<'a> {
    let node = NodeProto {
        input: inputs,
        output: vec!["y"],
        op_type: "DFT",
        name: "dft",
        attribute,
        ..NodeProto::default()
    };
    let mut initializer = vec![TensorProto {
        dims: signal.0.clone(),
        data_type: 1,
        float_data: signal.1.clone(),
        name: "x",
        ..TensorProto::default()
    }];
    initializer.extend(extra);
    GraphProto {
        node: vec![node],
        name: "dft_graph",
        initializer,
        output: vec![ValueInfoProto {
            name: "y",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    }
}

fn evaluate(graph: &GraphProto<'_>) -> Result<(Vec<ConstantLiteral>, Vec<u64>), LowerError> {
    let lowered = lower_graph(graph)?;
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

fn within(actual: &[ConstantLiteral], expected: &[ConstantLiteral]) -> bool {
    actual.len() == expected.len()
        && actual
            .iter()
            .zip(expected)
            .all(|(left, right)| (left - right).abs() <= RELATIVE * (1.0 + right.abs()))
}

fn check(
    label: &str,
    signal: &Fixture,
    expected: &Fixture,
    attribute: Vec<AttributeProto<'static>>,
) {
    let graph = graph_for(signal, vec!["x"], attribute, Vec::new());
    let (values, shape) = evaluate(&graph).expect("the node lowers");
    let dims: Vec<u64> = expected.0.iter().map(|&dim| dim as u64).collect();
    assert_eq!(shape, dims, "{label}: output shape");
    assert!(
        within(&values, &expected.1),
        "{label}: {values:?} against {:?}",
        expected.1
    );
    let mut altered = expected.1.clone();
    altered[0] += 1.0;
    assert!(
        !within(&values, &altered),
        "{label}: the altered control must fail"
    );
}

#[test]
fn real_signal_transforms_along_axis_one() {
    let signal = node_values!("test_dft_opset19", "input_0");
    let expected = node_values!("test_dft_opset19", "output_0");
    check("dft", &signal, &expected, vec![flag("axis", 1)]);
}

#[test]
fn real_signal_transforms_along_axis_two_with_the_axis_moved_last_and_back() {
    let signal = node_values!("test_dft_axis_opset19", "input_0");
    let expected = node_values!("test_dft_axis_opset19", "output_0");
    check("dft axis", &signal, &expected, vec![flag("axis", 2)]);
}

#[test]
fn onesided_real_signal_keeps_half_the_spectrum() {
    let signal = node_values!("test_dft_rfft_opset19", "input_0");
    let expected = node_values!("test_dft_rfft_opset19", "output_0");
    check(
        "rfft",
        &signal,
        &expected,
        vec![flag("axis", 1), flag("onesided", 1)],
    );
}

#[test]
fn inverse_scales_by_the_length_and_flips_the_sign() {
    let signal = node_values!("test_dft_inverse_opset19", "input_0");
    let expected = node_values!("test_dft_inverse_opset19", "output_0");
    check(
        "inverse",
        &signal,
        &expected,
        vec![flag("axis", 1), flag("inverse", 1)],
    );
}

#[test]
fn onesided_inverse_returns_the_full_real_signal() {
    let signal = node_values!("test_dft_irfft_opset19", "input_0");
    let expected = node_values!("test_dft_irfft_opset19", "output_0");
    let attribute = vec![flag("axis", 1), flag("inverse", 1), flag("onesided", 1)];
    check("irfft", &signal, &expected, attribute);
}

#[test]
fn axis_input_is_read_as_a_lower_time_scalar() {
    let signal = node_values!("test_dft_axis_opset19", "input_0");
    let expected = node_values!("test_dft_axis_opset19", "output_0");
    let axis = TensorProto {
        data_type: 7,
        int64_data: vec![2],
        name: "axis",
        ..TensorProto::default()
    };
    let graph = graph_for(&signal, vec!["x", "", "axis"], Vec::new(), vec![axis]);
    let (values, _) = evaluate(&graph).expect("the node lowers");
    assert!(within(&values, &expected.1), "axis input: {values:?}");
}

#[test]
fn onesided_forward_over_complex_input_is_refused_by_name() {
    let signal = node_values!("test_dft_inverse_opset19", "input_0");
    let graph = graph_for(
        &signal,
        vec!["x"],
        vec![flag("axis", 1), flag("onesided", 1)],
        Vec::new(),
    );
    let error = evaluate(&graph).expect_err("the schema forbids it");
    assert!(format!("{error}").contains("onesided forward"), "{error}");
}

const INVERSE_INDEX_101_WORD: u32 = 0x344c_cccd;

fn inverse_words() -> (Vec<u32>, Vec<u32>) {
    let signal = node_values!("test_dft_inverse_opset19", "input_0");
    let expected = node_values!("test_dft_inverse_opset19", "output_0");
    let attribute = vec![flag("axis", 1), flag("inverse", 1)];
    let graph = graph_for(&signal, vec!["x"], attribute, Vec::new());
    let (values, _) = evaluate(&graph).expect("the node lowers");
    let words = |data: &[ConstantLiteral]| data.iter().map(|value| value.to_bits()).collect();
    (words(&values), words(&expected.1))
}

#[test]
fn inverse_index_101_is_the_word_numpy_produces() {
    let (got, want) = inverse_words();
    assert_eq!(want[101], INVERSE_INDEX_101_WORD, "the fixture word");
    assert_eq!(
        got[101], INVERSE_INDEX_101_WORD,
        "pocketfft's float32 residue"
    );
}

#[test]
fn inverse_index_101_altered_control_fails() {
    let (got, _) = inverse_words();
    assert_ne!(got[101], 0, "an exact zero is not the reference residue");
}

#[test]
fn inverse_reproduces_every_reference_word_bit_for_bit() {
    let (got, want) = inverse_words();
    let mismatches: Vec<(usize, u32, u32)> = got
        .iter()
        .zip(&want)
        .enumerate()
        .filter(|(_, (left, right))| left != right)
        .map(|(index, (left, right))| (index, *left, *right))
        .collect();
    assert_eq!(got.len(), 200, "the output has 200 words");
    assert!(
        mismatches.is_empty(),
        "(index, got, want) mismatches: {mismatches:x?}"
    );
}

fn two_point_graph<'a>(signal: TensorProto<'a>) -> GraphProto<'a> {
    let node = NodeProto {
        input: vec!["x"],
        output: vec!["y"],
        op_type: "DFT",
        name: "dft",
        attribute: vec![flag("axis", 1)],
        ..NodeProto::default()
    };
    GraphProto {
        node: vec![node],
        name: "dft_graph",
        initializer: vec![signal],
        output: vec![ValueInfoProto {
            name: "y",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    }
}

#[test]
fn a_double_precision_dft_is_refused_with_its_dtype() {
    let signal = TensorProto {
        dims: vec![1, 2, 2],
        data_type: 11,
        double_data: vec![1.0, 0.5, -2.0, 0.25],
        name: "x",
        ..TensorProto::default()
    };
    let error = evaluate(&two_point_graph(signal)).expect_err("the codec cannot carry the tables");
    let message = format!("{error}");
    assert!(message.contains("PROXIMAONNX-195"), "{message}");
    assert!(message.contains("DFT of"), "{message}");
}

#[test]
fn altered_control_the_same_signal_in_single_precision_lowers() {
    let signal = TensorProto {
        dims: vec![1, 2, 2],
        data_type: 1,
        float_data: vec![1.0, 0.5, -2.0, 0.25],
        name: "x",
        ..TensorProto::default()
    };
    let (values, shape) = evaluate(&two_point_graph(signal)).expect("single precision lowers");
    assert_eq!(shape, vec![1, 2, 2]);
    assert_eq!(values, vec![-1.0, 0.75, 3.0, 0.25]);
}
