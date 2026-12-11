//! The one-sided inverse `DFT` through pocketfft's backward real plan (numpy's `irfft`): each
//! radb radix against an exact inverse, one hand-rounded word per radix from an impulse at bin 1,
//! the ignored imaginary parts of DC and Nyquist, the crop and zero pad of `dft_length`, a real
//! non-one-sided inverse through the complex plan, and the lowered programs without any matrix
//! contraction.

// the harness asserts on a successful lowering and evaluation, so a failure there is the test failure
#![allow(clippy::expect_used)]

use proxima_onnx::lower::{Lowered, lower_graph};
use proxima_onnx::messages::{AttributeProto, GraphProto, NodeProto, TensorProto, ValueInfoProto};
use proxima_onnx::{decode_numeric_tensor, decode_tensor};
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

fn graph<'a>(
    (values, last): (&[ConstantLiteral], i64),
    length: Option<i64>,
    onesided: bool,
) -> GraphProto<'a> {
    let rows = values.len() as i64 / last;
    graph_of((values, vec![1, rows, last]), length, onesided)
}

fn graph_of<'a>(
    (values, dims): (&[ConstantLiteral], Vec<i64>),
    length: Option<i64>,
    onesided: bool,
) -> GraphProto<'a> {
    let signal = TensorProto {
        dims,
        data_type: 1,
        float_data: values.to_vec(),
        name: "x",
        ..TensorProto::default()
    };
    let size = TensorProto {
        data_type: 7,
        int64_data: length.into_iter().collect(),
        name: "n",
        ..TensorProto::default()
    };
    let node = NodeProto {
        input: if length.is_some() {
            vec!["x", "n"]
        } else {
            vec!["x"]
        },
        output: vec!["y"],
        op_type: "DFT",
        name: "dft",
        attribute: vec![
            flag("axis", 1),
            flag("inverse", 1),
            flag("onesided", i64::from(onesided)),
        ],
        ..NodeProto::default()
    };
    GraphProto {
        node: vec![node],
        name: "dft_graph",
        initializer: [Some(signal), length.map(|_| size)]
            .into_iter()
            .flatten()
            .collect(),
        output: vec![ValueInfoProto {
            name: "y",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    }
}

fn run(program: &Lowered) -> Vec<ConstantLiteral> {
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

fn inverse(half: &[ConstantLiteral], length: usize) -> Vec<ConstantLiteral> {
    let program =
        lower_graph(&graph((half, 2), Some(length as i64), true)).expect("the node lowers");
    run(&program)
}

fn half_spectrum(bins: usize) -> Vec<ConstantLiteral> {
    (0..bins)
        .flat_map(|bin| {
            let phase = bin as ConstantLiteral;
            [
                (phase * 0.7 + 0.1).sin() * 2.0 + 0.25,
                (phase * 1.1).cos() * 1.5,
            ]
        })
        .collect()
}

/// numpy's `irfft(a, n)`: bins cropped or zero padded to `n / 2 + 1`, DC and Nyquist real only.
fn exact(half: &[ConstantLiteral], length: usize) -> Vec<ConstantLiteral> {
    let turn = ConstantLiteral::atan(1.0) * 8.0;
    let bin = |index: usize, part: usize| half.get(2 * index + part).copied().unwrap_or(0.0);
    let pairs = (length - 1) / 2;
    (0..length)
        .map(|time| {
            let mut total = bin(0, 0);
            for index in 1..=pairs {
                let angle =
                    turn * ((index * time) % length) as ConstantLiteral / length as ConstantLiteral;
                total += 2.0 * (bin(index, 0) * angle.cos() - bin(index, 1) * angle.sin());
            }
            if length.is_multiple_of(2) && length > 1 {
                total += bin(length / 2, 0) * if time % 2 == 0 { 1.0 } else { -1.0 };
            }
            total / length as ConstantLiteral
        })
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

fn words(values: &[ConstantLiteral]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

fn impulse_at_bin_one(length: usize) -> Vec<u32> {
    let mut half = alloc_zeros(length / 2 + 1);
    half[2] = 1.0;
    words(&inverse(&half, length))
}

fn alloc_zeros(bins: usize) -> Vec<ConstantLiteral> {
    vec![0.0; 2 * bins]
}

#[test]
fn every_radb_radix_and_mixed_length_matches_the_exact_inverse() {
    for length in [
        2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 20, 21, 25, 30, 36, 45, 49, 60, 64, 77,
        100, 101, 125, 143, 150, 211,
    ] {
        let half = half_spectrum(length / 2 + 1);
        assert!(
            within(&inverse(&half, length), &exact(&half, length)),
            "length {length}"
        );
    }
}

#[test]
fn dft_length_crops_and_zero_pads_the_half_spectrum() {
    let half = half_spectrum(6);
    for length in [4, 7, 8, 10, 14, 21] {
        assert!(
            within(&inverse(&half, length), &exact(&half, length)),
            "length {length} over six bins"
        );
    }
}

#[test]
fn radix_two_impulse_at_the_nyquist_bin_is_half_and_minus_half() {
    assert_eq!(impulse_at_bin_one(2), [0x3f00_0000, 0xbf00_0000]);
}

#[test]
fn radix_three_impulse_at_bin_one_is_the_hand_rounded_third() {
    assert_eq!(
        impulse_at_bin_one(3),
        [0x3f2a_aaab, 0xbeaa_aaab, 0xbeaa_aaab]
    );
}

#[test]
fn radix_four_impulse_at_bin_one_is_a_half_cosine_with_exact_zeros() {
    assert_eq!(impulse_at_bin_one(4), [0x3f00_0000, 0, 0xbf00_0000, 0]);
}

#[test]
fn radix_five_impulse_at_bin_one_is_the_hand_rounded_product() {
    let spectrum = impulse_at_bin_one(5);
    assert_eq!(spectrum[1], 0x3dfd_2590);
    assert_eq!(spectrum[4], spectrum[1]);
}

#[test]
fn radix_seven_impulse_at_bin_one_is_the_hand_rounded_product() {
    let spectrum = impulse_at_bin_one(7);
    assert_eq!(spectrum[1], 0x3e36_6a52);
    assert_eq!(spectrum[6], spectrum[1]);
}

#[test]
fn altered_control_the_next_word_fails_for_every_radix() {
    assert_ne!(impulse_at_bin_one(2)[0], 0x3f00_0001);
    assert_ne!(impulse_at_bin_one(3)[0], 0x3f2a_aaac);
    assert_ne!(impulse_at_bin_one(4)[2], 0xbf00_0001);
    assert_ne!(impulse_at_bin_one(5)[1], 0x3dfd_2591);
    assert_ne!(impulse_at_bin_one(7)[1], 0x3e36_6a53);
}

#[test]
fn altered_control_a_perturbed_bin_does_not_match() {
    let mut half = half_spectrum(9);
    let expected = exact(&half, 16);
    half[6] += 1.0;
    assert!(!within(&inverse(&half, 16), &expected));
}

#[test]
fn the_imaginary_parts_of_dc_and_nyquist_are_dropped() {
    let clean = half_spectrum(5);
    let mut dirty = clean.clone();
    dirty[1] += 3.0;
    dirty[9] -= 2.0;
    assert_eq!(words(&inverse(&clean, 8)), words(&inverse(&dirty, 8)));
}

#[test]
fn altered_control_an_interior_imaginary_part_is_not_dropped() {
    let clean = half_spectrum(5);
    let mut dirty = clean.clone();
    dirty[3] += 3.0;
    assert_ne!(words(&inverse(&clean, 8)), words(&inverse(&dirty, 8)));
}

fn exact_complex_inverse(values: &[ConstantLiteral]) -> Vec<ConstantLiteral> {
    let length = values.len();
    let turn = ConstantLiteral::atan(1.0) * 8.0;
    let mut spectrum = Vec::new();
    for index in 0..length {
        let (mut real, mut imag) = (0.0, 0.0);
        for (time, value) in values.iter().enumerate() {
            let angle =
                turn * ((index * time) % length) as ConstantLiteral / length as ConstantLiteral;
            real += value * angle.cos();
            imag += value * angle.sin();
        }
        spectrum.extend([
            real / length as ConstantLiteral,
            imag / length as ConstantLiteral,
        ]);
    }
    spectrum
}

#[test]
fn a_real_inverse_that_is_not_onesided_is_the_complex_inverse_of_a_zero_imaginary_part() {
    for length in [4, 6, 7, 10] {
        let samples: Vec<ConstantLiteral> = half_spectrum(length).into_iter().step_by(2).collect();
        let program = lower_graph(&graph((&samples, 1), None, false)).expect("the node lowers");
        assert!(
            within(&run(&program), &exact_complex_inverse(&samples)),
            "length {length}"
        );
    }
}

fn error_of(values: &[ConstantLiteral], last: i64, onesided: bool) -> String {
    let refused = lower_graph(&graph((values, last), None, onesided));
    format!("{}", refused.expect_err("the shape is refused"))
}

#[test]
fn onesided_inverse_over_real_input_is_refused_by_name() {
    let message = error_of(
        &half_spectrum(3).into_iter().step_by(2).collect::<Vec<_>>(),
        1,
        true,
    );
    assert!(message.contains("onesided inverse"), "{message}");
}

#[test]
fn a_last_dimension_other_than_one_or_two_is_refused_by_name() {
    let message = error_of(&[0.0; 6], 3, false);
    assert!(message.contains("last dimension must be 1"), "{message}");
}

fn reduces(program: &Lowered) -> usize {
    program
        .program
        .iter()
        .filter(|lowered_op| matches!(lowered_op, Op::Reduce(_)))
        .count()
}

#[test]
fn the_irfft_node_test_lowers_without_a_matrix_contraction() {
    let bytes: &[u8] = include_bytes!("fixtures/node_tensors/test_dft_irfft_opset19.input_0.pb");
    let tensor = decode_tensor(bytes).expect("fixture is a TensorProto");
    let values = decode_numeric_tensor(&tensor).expect("fixture decodes");
    let reference: &[u8] =
        include_bytes!("fixtures/node_tensors/test_dft_irfft_opset19.output_0.pb");
    let wanted = decode_tensor(reference).expect("fixture is a TensorProto");
    let expected = decode_numeric_tensor(&wanted).expect("fixture decodes");
    let signal = (values.as_slice(), tensor.dims.clone());
    let program = lower_graph(&graph_of(signal, None, true)).expect("the node lowers");
    assert_eq!(reduces(&program), 0);
    assert!(
        within(&run(&program), &expected),
        "{:?} against {expected:?}",
        run(&program)
    );
}

#[test]
fn altered_control_the_irfft_program_counts_no_reduce_only_because_none_is_there() {
    let program = lower_graph(&graph((&half_spectrum(4), 2), Some(7), true)).expect("lowers");
    let elementwise = program
        .program
        .iter()
        .filter(|lowered_op| matches!(lowered_op, Op::Elementwise { .. }))
        .count();
    assert!(elementwise > 0);
    assert_eq!(reduces(&program), 0);
}
