//! `DFT` of a real signal through pocketfft's real plan (`rfftp`): each radf radix against an
//! exact transform, one hand-rounded word per radix from an impulse at index 1, the exact-zero
//! DC and Nyquist imaginary parts of numpy's `rfft_impl`, and a lowered program without any
//! matrix contraction for every packed length, including the generic radices. A Bluestein length
//! runs the complex plan, whose digit merge is a scatter `Reduce`, so only its values are checked.

// the harness asserts on a successful lowering and evaluation, so a failure there is the test failure
#![allow(clippy::expect_used)]

use proxima_onnx::lower::{Lowered, lower_graph};
use proxima_onnx::messages::{AttributeProto, GraphProto, NodeProto, TensorProto, ValueInfoProto};
use proxima_tensor::Op;
use proxima_tensor::cpu::evaluate_named;
use proxima_tensor::op::ConstantLiteral;

const RELATIVE: ConstantLiteral = 1e-4;

fn flag(name: &'static str, value: i64) -> AttributeProto<'static> {
    AttributeProto {
        name,
        i: value,
        ..AttributeProto::default()
    }
}

fn graph<'a>(samples: &[ConstantLiteral], onesided: bool) -> GraphProto<'a> {
    let node = NodeProto {
        input: vec!["x"],
        output: vec!["y"],
        op_type: "DFT",
        name: "dft",
        attribute: vec![flag("axis", 1), flag("onesided", i64::from(onesided))],
        ..NodeProto::default()
    };
    let signal = TensorProto {
        dims: vec![1, samples.len() as i64, 1],
        data_type: 1,
        float_data: samples.to_vec(),
        name: "x",
        ..TensorProto::default()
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

fn lowered(samples: &[ConstantLiteral], onesided: bool) -> Lowered {
    lower_graph(&graph(samples, onesided)).expect("the node lowers")
}

fn transform(samples: &[ConstantLiteral], onesided: bool) -> Vec<ConstantLiteral> {
    let program = lowered(samples, onesided);
    let named: Vec<(&str, &[ConstantLiteral])> = program
        .initializers
        .iter()
        .map(|(name, data)| (name.as_str(), data.as_slice()))
        .collect();
    let output = program.graph_outputs[0].1;
    let evaluated = evaluate_named(&program.program, &[], &named, &[output])
        .expect("the lowered program evaluates on the cpu backend");
    evaluated
        .get(output)
        .expect("the output is present")
        .0
        .to_vec()
}

fn exact(samples: &[ConstantLiteral], onesided: bool) -> Vec<ConstantLiteral> {
    let length = samples.len();
    let turn = ConstantLiteral::atan(1.0) * 8.0;
    let bins = if onesided { length / 2 + 1 } else { length };
    let mut spectrum = Vec::new();
    for bin in 0..bins {
        let (mut real, mut imag) = (0.0, 0.0);
        for (index, sample) in samples.iter().enumerate() {
            let angle =
                -turn * ((bin * index) % length) as ConstantLiteral / length as ConstantLiteral;
            real += sample * angle.cos();
            imag += sample * angle.sin();
        }
        spectrum.extend([real, imag]);
    }
    spectrum
}

fn signal(length: usize) -> Vec<ConstantLiteral> {
    (0..length)
        .map(|index| ((index as ConstantLiteral) * 1.3 + 0.2).sin() * 3.0 + 0.5)
        .collect()
}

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

fn impulse_bin_one(length: usize) -> (u32, u32) {
    let mut samples = vec![0.0; length];
    samples[1] = 1.0;
    let spectrum = transform(&samples, false);
    (spectrum[2].to_bits(), spectrum[3].to_bits())
}

#[test]
fn every_radf_radix_and_mixed_length_matches_the_exact_transform() {
    for length in [
        2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 20, 21, 25, 30, 32, 36, 45, 48, 49, 60,
        64, 77, 100, 101, 125, 143, 150, 211,
    ] {
        let samples = signal(length);
        for onesided in [false, true] {
            let got = transform(&samples, onesided);
            assert!(
                within(&got, &exact(&samples, onesided)),
                "length {length} onesided {onesided}"
            );
        }
    }
}

#[test]
fn radix_three_impulse_at_one_is_the_hand_rounded_twiddle() {
    assert_eq!(impulse_bin_one(3), (0xbf00_0000, 0xbf5d_b3d7));
}

#[test]
fn radix_five_impulse_at_one_is_the_hand_rounded_twiddle() {
    assert_eq!(impulse_bin_one(5), (0x3e9e_377a, 0xbf73_7871));
}

#[test]
fn radix_four_impulse_at_one_is_minus_i() {
    let (real, imag) = impulse_bin_one(4);
    assert_eq!(real & 0x7fff_ffff, 0, "real word is an exact zero");
    assert_eq!(imag, 0xbf80_0000);
}

#[test]
fn radix_two_impulse_at_one_is_minus_one_with_an_exact_zero_imaginary_part() {
    let (real, imag) = impulse_bin_one(2);
    assert_eq!(real, 0xbf80_0000);
    assert_eq!(imag, 0);
}

#[test]
fn altered_control_the_next_word_fails() {
    assert_ne!(impulse_bin_one(5).1, 0xbf73_7871 + 1);
}

#[test]
fn altered_control_a_perturbed_sample_does_not_match() {
    let mut samples = signal(10);
    let expected = exact(&samples, false);
    samples[4] += 1.0;
    assert!(!within(&transform(&samples, false), &expected));
}

#[test]
fn dc_and_nyquist_imaginary_parts_of_an_even_length_are_exact_zeros() {
    for length in [4, 8, 10, 12, 100] {
        let spectrum = transform(&signal(length), true);
        assert_eq!(spectrum[1].to_bits(), 0, "dc imaginary, length {length}");
        let nyquist = spectrum.len() - 1;
        assert_eq!(
            spectrum[nyquist].to_bits(),
            0,
            "nyquist imaginary, length {length}"
        );
    }
}

#[test]
fn the_upper_half_is_the_conjugate_of_the_lower_half() {
    let spectrum = transform(&signal(12), false);
    for bin in 1..6 {
        let (low, high) = (
            &spectrum[2 * bin..2 * bin + 2],
            &spectrum[2 * (12 - bin)..2 * (12 - bin) + 2],
        );
        assert_eq!(low[0].to_bits(), high[0].to_bits(), "real of bin {bin}");
        assert_eq!(low[1], -high[1], "imaginary of bin {bin}");
    }
}

fn reduces(samples: &[ConstantLiteral]) -> usize {
    lowered(samples, false)
        .program
        .iter()
        .filter(|lowered_op| matches!(lowered_op, Op::Reduce(_)))
        .count()
}

#[test]
fn the_lowered_program_has_no_matrix_contraction() {
    assert_eq!(reduces(&signal(100)), 0);
}

#[test]
fn generic_radix_lengths_have_no_matrix_contraction() {
    for length in [7, 11, 13, 14, 101, 143] {
        assert_eq!(reduces(&signal(length)), 0, "length {length}");
    }
}

#[test]
fn altered_control_the_program_counts_a_contraction_when_one_is_there() {
    let matmul = NodeProto {
        input: vec!["x", "x"],
        output: vec!["y"],
        op_type: "MatMul",
        name: "product",
        ..NodeProto::default()
    };
    let square = TensorProto {
        dims: vec![2, 2],
        data_type: 1,
        float_data: vec![1.0, 2.0, 3.0, 4.0],
        name: "x",
        ..TensorProto::default()
    };
    let product = GraphProto {
        node: vec![matmul],
        name: "matmul_graph",
        initializer: vec![square],
        output: vec![ValueInfoProto {
            name: "y",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    };
    let program = lower_graph(&product).expect("the matmul lowers");
    let counted = program
        .program
        .iter()
        .filter(|lowered_op| matches!(lowered_op, Op::Reduce(_)))
        .count();
    assert!(counted > 0, "the counter sees a Reduce");
}
