//! `DFT` framing around pocketfft's passes: `dft_length` cropping or zero-padding the signal
//! axis of a complex signal (through the passes), and real signals and the one-sided forward
//! crop (through the matrix lowering until the real plan lands). Every case runs data against an
//! exact transform of the same framed signal.

// the harness asserts on a successful lowering and evaluation, so a failure there is the test failure
#![allow(clippy::expect_used)]

use proxima_onnx::lower::lower_graph;
use proxima_onnx::messages::{AttributeProto, GraphProto, NodeProto, TensorProto, ValueInfoProto};
use proxima_tensor::cpu::evaluate_named;
use proxima_tensor::op::ConstantLiteral;

const RELATIVE: ConstantLiteral = 1e-4;

struct Case {
    extent: usize,
    complex: bool,
    length: Option<i64>,
    onesided: bool,
    inverse: bool,
}

fn flag(name: &'static str, value: i64) -> AttributeProto<'static> {
    AttributeProto {
        name,
        i: value,
        ..AttributeProto::default()
    }
}

fn graph<'a>(case: &Case, samples: &[ConstantLiteral]) -> GraphProto<'a> {
    let width = if case.complex { 2 } else { 1 };
    let attribute = vec![
        flag("axis", 1),
        flag("inverse", i64::from(case.inverse)),
        flag("onesided", i64::from(case.onesided)),
    ];
    let mut input = vec!["x"];
    let mut initializer = vec![TensorProto {
        dims: vec![1, case.extent as i64, width],
        data_type: 1,
        float_data: samples.to_vec(),
        name: "x",
        ..TensorProto::default()
    }];
    if let Some(length) = case.length {
        input.push("n");
        initializer.push(TensorProto {
            data_type: 7,
            int64_data: vec![length],
            name: "n",
            ..TensorProto::default()
        });
    }
    let node = NodeProto {
        input,
        output: vec!["y"],
        op_type: "DFT",
        name: "dft",
        attribute,
        ..NodeProto::default()
    };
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

fn transform(case: &Case, samples: &[ConstantLiteral]) -> Vec<ConstantLiteral> {
    let lowered = lower_graph(&graph(case, samples)).expect("the node lowers");
    let named: Vec<(&str, &[ConstantLiteral])> = lowered
        .initializers
        .iter()
        .map(|(name, data)| (name.as_str(), data.as_slice()))
        .collect();
    let output = lowered.graph_outputs[0].1;
    let evaluated = evaluate_named(&lowered.program, &[], &named, &[output])
        .expect("the lowered program evaluates on the cpu backend");
    evaluated
        .get(output)
        .expect("the output is present")
        .0
        .to_vec()
}

fn as_complex(case: &Case, samples: &[ConstantLiteral]) -> Vec<ConstantLiteral> {
    match case.complex {
        true => samples.to_vec(),
        false => samples.iter().flat_map(|&real| [real, 0.0]).collect(),
    }
}

fn framed(case: &Case, samples: &[ConstantLiteral], length: usize) -> Vec<ConstantLiteral> {
    let mut pairs = as_complex(case, samples);
    pairs.resize(2 * length, 0.0);
    pairs
}

fn exact(case: &Case, samples: &[ConstantLiteral], length: usize) -> Vec<ConstantLiteral> {
    let framed = framed(case, samples, length);
    let turn = ConstantLiteral::atan(1.0) * 8.0;
    let sign = if case.inverse { 1.0 } else { -1.0 };
    let scale = if case.inverse {
        1.0 / length as ConstantLiteral
    } else {
        1.0
    };
    let bins = if case.onesided {
        length / 2 + 1
    } else {
        length
    };
    let mut spectrum = Vec::new();
    for bin in 0..bins {
        let (mut real, mut imag) = (0.0, 0.0);
        for index in 0..length {
            let angle = sign * turn * ((bin * index) % length) as ConstantLiteral
                / length as ConstantLiteral;
            let (cosine, sine) = (angle.cos(), angle.sin());
            let (re_in, im_in) = (framed[2 * index], framed[2 * index + 1]);
            real += re_in * cosine - im_in * sine;
            imag += re_in * sine + im_in * cosine;
        }
        spectrum.extend([real * scale, imag * scale]);
    }
    spectrum
}

fn samples(case: &Case) -> Vec<ConstantLiteral> {
    let count = case.extent * if case.complex { 2 } else { 1 };
    (0..count)
        .map(|index| ((index as ConstantLiteral) * 1.3 + 0.2).sin() * 3.0 + 0.5)
        .collect()
}

fn within(actual: &[ConstantLiteral], expected: &[ConstantLiteral]) -> bool {
    actual.len() == expected.len()
        && actual
            .iter()
            .zip(expected)
            .all(|(left, right)| (left - right).abs() <= RELATIVE * (1.0 + right.abs()))
}

fn matches_exact(case: &Case) -> bool {
    let length = case.length.map_or(case.extent, |length| length as usize);
    let input = samples(case);
    within(&transform(case, &input), &exact(case, &input, length))
}

fn case(extent: usize, complex: bool, length: Option<i64>, onesided: bool) -> Case {
    Case {
        extent,
        complex,
        length,
        onesided,
        inverse: false,
    }
}

#[test]
fn real_input_runs_as_complex_with_a_zero_imaginary_part() {
    for extent in [2, 3, 5, 8, 12, 15] {
        assert!(matches_exact(&case(extent, false, None, false)), "{extent}");
    }
}

#[test]
fn real_inverse_input_runs_as_complex() {
    let inverse = Case {
        inverse: true,
        ..case(10, false, None, false)
    };
    assert!(matches_exact(&inverse));
}

#[test]
fn length_one_is_the_signal_with_a_zero_imaginary_part() {
    assert_eq!(transform(&case(1, false, None, false), &[2.5]), [2.5, 0.0]);
    assert_eq!(
        transform(&case(1, true, None, false), &[2.5, -1.5]),
        [2.5, -1.5]
    );
}

#[test]
fn a_longer_dft_length_zero_pads_the_signal() {
    assert!(matches_exact(&case(5, true, Some(8), false)));
    assert!(matches_exact(&case(5, false, Some(12), false)));
}

#[test]
fn a_shorter_dft_length_crops_the_signal() {
    assert!(matches_exact(&case(12, true, Some(8), false)));
    assert!(matches_exact(&case(12, false, Some(5), false)));
}

#[test]
fn onesided_forward_keeps_the_first_half_plus_one_bins() {
    for extent in [8, 15, 6] {
        assert!(matches_exact(&case(extent, false, None, true)), "{extent}");
    }
    assert!(matches_exact(&case(6, false, Some(10), true)));
}

#[test]
fn altered_control_a_different_pad_length_does_not_match() {
    let padded = case(5, true, Some(8), false);
    let input = samples(&padded);
    let wrong = exact(&padded, &input, 9);
    assert!(!within(&transform(&padded, &input), &wrong[..16]));
}

#[test]
fn altered_control_a_perturbed_sample_does_not_match() {
    let onesided = case(8, false, None, true);
    let mut input = samples(&onesided);
    let expected = exact(&onesided, &input, 8);
    input[3] += 1.0;
    assert!(!within(&transform(&onesided, &input), &expected));
}
