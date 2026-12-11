//! `DFT` lowered through pocketfft's passes, one length per pass family against an exact
//! transform, and one hand-rounded word per family from an impulse at index 1 (whose spectrum is
//! the twiddle `cos(2 pi k / n) - i sin(2 pi k / n)` rounded once to float).

// the harness asserts on a successful lowering and evaluation, so a failure there is the test failure
#![allow(clippy::expect_used)]

use proxima_onnx::lower::lower_graph;
use proxima_onnx::messages::{AttributeProto, GraphProto, NodeProto, TensorProto, ValueInfoProto};
use proxima_tensor::cpu::evaluate_named;
use proxima_tensor::op::ConstantLiteral;

const RELATIVE: ConstantLiteral = 1e-4;
const SIGN_BIT: u32 = 0x8000_0000;

fn flag(name: &'static str, value: i64) -> AttributeProto<'static> {
    AttributeProto {
        name,
        i: value,
        ..AttributeProto::default()
    }
}

fn graph<'a>(signal: &[ConstantLiteral], length: usize, inverse: bool) -> GraphProto<'a> {
    let node = NodeProto {
        input: vec!["x"],
        output: vec!["y"],
        op_type: "DFT",
        name: "dft",
        attribute: vec![flag("axis", 1), flag("inverse", i64::from(inverse))],
        ..NodeProto::default()
    };
    let signal_tensor = TensorProto {
        dims: vec![1, length as i64, 2],
        data_type: 1,
        float_data: signal.to_vec(),
        name: "x",
        ..TensorProto::default()
    };
    GraphProto {
        node: vec![node],
        name: "dft_graph",
        initializer: vec![signal_tensor],
        output: vec![ValueInfoProto {
            name: "y",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    }
}

fn transform(signal: &[ConstantLiteral], inverse: bool) -> Vec<ConstantLiteral> {
    let lowered = lower_graph(&graph(signal, signal.len() / 2, inverse)).expect("the node lowers");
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

fn exact(signal: &[ConstantLiteral], inverse: bool) -> Vec<ConstantLiteral> {
    let length = signal.len() / 2;
    let turn = ConstantLiteral::atan(1.0) * 8.0;
    let sign = if inverse { 1.0 } else { -1.0 };
    let scale = if inverse {
        1.0 / length as ConstantLiteral
    } else {
        1.0
    };
    let mut spectrum = Vec::new();
    for bin in 0..length {
        let (mut real, mut imag) = (0.0, 0.0);
        for index in 0..length {
            let angle = sign * turn * ((bin * index) % length) as ConstantLiteral
                / length as ConstantLiteral;
            let (cosine, sine) = (angle.cos(), angle.sin());
            let (sample_real, sample_imag) = (signal[2 * index], signal[2 * index + 1]);
            real += sample_real * cosine - sample_imag * sine;
            imag += sample_real * sine + sample_imag * cosine;
        }
        spectrum.extend([real * scale, imag * scale]);
    }
    spectrum
}

fn signal(length: usize) -> Vec<ConstantLiteral> {
    (0..2 * length)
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

fn impulse_word(length: usize, part: usize) -> u32 {
    let mut samples = vec![0.0; 2 * length];
    samples[2] = 1.0;
    transform(&samples, false)[2 + part].to_bits()
}

macro_rules! pass_case {
    ($name:ident, $length:expr, ($real:expr, $imag:expr)) => {
        mod $name {
            use super::*;

            #[test]
            fn forward_matches_the_exact_transform() {
                let samples = signal($length);
                assert!(within(&transform(&samples, false), &exact(&samples, false)));
            }

            #[test]
            fn inverse_matches_the_exact_transform() {
                let samples = signal($length);
                assert!(within(&transform(&samples, true), &exact(&samples, true)));
            }

            #[test]
            fn impulse_at_one_is_the_hand_rounded_twiddle() {
                assert_eq!(impulse_word($length, 0), $real, "real word");
                assert_eq!(impulse_word($length, 1), $imag, "imaginary word");
            }

            #[test]
            fn altered_control_the_next_word_fails() {
                assert_ne!(impulse_word($length, 1), $imag + 1);
            }
        }
    };
}

pass_case!(radix_three, 3, (0xbf00_0000, 0xbf5d_b3d7));
pass_case!(radix_five, 5, (0x3e9e_377a, 0xbf73_7871));
pass_case!(radix_seven, 7, (0x3f1f_9d07, 0xbf48_261c));
pass_case!(radix_eight, 8, (0x3f35_04f3, 0xbf35_04f3));
pass_case!(radix_eleven, 11, (0x3f57_5c64, 0xbf0a_6770));
pass_case!(generic_thirteen, 13, (0x3f62_ad3f, 0xbeed_f032));
pass_case!(generic_seventeen, 17, (0x3f6e_b680, 0xbeb8_f4ab));

#[test]
fn radix_two_impulse_at_one_is_minus_one() {
    assert_eq!(impulse_word(2, 0), 0xbf80_0000, "real word");
    assert_eq!(
        impulse_word(2, 1) & !SIGN_BIT,
        0,
        "imaginary word is an exact zero"
    );
}

#[test]
fn radix_two_matches_the_exact_transform_both_ways() {
    let samples = signal(2);
    assert!(within(&transform(&samples, false), &exact(&samples, false)));
    assert!(within(&transform(&samples, true), &exact(&samples, true)));
}

#[test]
fn radix_four_impulse_at_one_is_minus_i() {
    assert_eq!(
        impulse_word(4, 0) & !SIGN_BIT,
        0,
        "real word is an exact zero"
    );
    assert_eq!(impulse_word(4, 1), 0xbf80_0000, "imaginary word");
}

#[test]
fn radix_four_matches_the_exact_transform_both_ways() {
    let samples = signal(4);
    assert!(within(&transform(&samples, false), &exact(&samples, false)));
    assert!(within(&transform(&samples, true), &exact(&samples, true)));
}

#[test]
fn bluestein_lengths_match_the_exact_transform_both_ways() {
    for length in [101, 103] {
        let samples = signal(length);
        let forward = transform(&samples, false);
        assert!(
            within(&forward, &exact(&samples, false)),
            "forward {length}"
        );
        let backward = transform(&samples, true);
        assert!(
            within(&backward, &exact(&samples, true)),
            "inverse {length}"
        );
    }
}

#[test]
fn bluestein_altered_control_a_perturbed_sample_does_not_match() {
    let mut samples = signal(101);
    let expected = exact(&samples, false);
    samples[7] += 1.0;
    assert!(!within(&transform(&samples, false), &expected));
}

#[test]
fn mixed_radix_lengths_match_the_exact_transform() {
    for length in [6, 10, 12, 15, 16, 24, 26, 30, 39, 40, 56, 77, 85] {
        let samples = signal(length);
        let got = transform(&samples, false);
        assert!(
            within(&got, &exact(&samples, false)),
            "forward length {length}"
        );
        let back = transform(&samples, true);
        assert!(
            within(&back, &exact(&samples, true)),
            "inverse length {length}"
        );
    }
}
