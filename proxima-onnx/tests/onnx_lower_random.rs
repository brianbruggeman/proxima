//! `RandomUniform` lowered through [`proxima_onnx::lower::lower_graph`] and evaluated on the CPU
//! backend. The seeded draw folds at lower time, so the expected words are numpy's
//! `RandomState(seed).rand(*shape)` rounded once to binary32, then `* (high - low) + low`
//! (`onnx/reference/ops/op_random_uniform.py:13-15`). Each value case carries a control that alters
//! the expected words and must not match.

// the harness asserts on a successful lowering and evaluation, so a failure there is the test failure
#![allow(clippy::expect_used)]

use proxima_onnx::lower::{LowerError, lower_graph};
use proxima_onnx::messages::{
    AttributeProto, Dimension, DimensionValue, GraphProto, NodeProto, TensorShapeProto, TypeProto,
    TypeProtoTensor, TypeValue, ValueInfoProto,
};
use proxima_tensor::cpu::evaluate_named;
use proxima_tensor::op::ConstantLiteral;

// the draws of RandomState(0): proxima-numeric/src/rng.rs:275-279 pins the integers and
// proxima-onnx/src/lower.rs holds these words for d0..d3 (test_bernoulli_seed_expanded's input_0)
const SEED_ZERO_UNIT_WORDS: [u32; 3] = [0x3f0c_7f0b, 0x3f37_16a6, 0x3f1a_4eb3];

// worked by hand in PROXIMAONNX-199.worked.md section 1.2: (word of d) * 4 - 1 is exact in binary32
const LOW_MINUS_ONE_HIGH_THREE_WORDS: [u32; 4] =
    [0x3f98_fe16, 0x3fee_2d4c, 0x3fb4_9d66, 0x3f96_faee];

// section 1.4: scaling in double before the single rounding differs in the last place of d0..d2
const DOUBLE_ROUNDED_WORDS: [u32; 3] = [0x3f98_fe15, 0x3fee_2d4d, 0x3fb4_9d67];

fn float_attribute(name: &'static str, value: ConstantLiteral) -> AttributeProto<'static> {
    AttributeProto {
        name,
        f: value,
        ..AttributeProto::default()
    }
}

fn int_attribute(name: &'static str, value: i64) -> AttributeProto<'static> {
    AttributeProto {
        name,
        i: value,
        ..AttributeProto::default()
    }
}

fn shape_attribute(dims: &[i64]) -> AttributeProto<'static> {
    AttributeProto {
        name: "shape",
        ints: dims.to_vec(),
        ..AttributeProto::default()
    }
}

fn output_info(dims: &[i64]) -> ValueInfoProto<'static> {
    let dim = dims
        .iter()
        .map(|&extent| Dimension {
            value: Some(DimensionValue::Value(extent)),
            denotation: "",
        })
        .collect();
    ValueInfoProto {
        name: "y",
        r#type: Some(TypeProto {
            value: Some(TypeValue::Tensor(TypeProtoTensor {
                elem_type: 1,
                shape: Some(TensorShapeProto { dim }),
            })),
            denotation: "",
        }),
        doc_string: "",
    }
}

fn uniform_graph(attribute: Vec<AttributeProto<'static>>, dims: &[i64]) -> GraphProto<'static> {
    let node = NodeProto {
        output: vec!["y"],
        op_type: "RandomUniform",
        name: "uniform",
        attribute,
        ..NodeProto::default()
    };
    GraphProto {
        node: vec![node],
        name: "uniform_graph",
        output: vec![output_info(dims)],
        ..GraphProto::default()
    }
}

fn seeded_attributes(
    seed: ConstantLiteral,
    bounds: Option<(ConstantLiteral, ConstantLiteral)>,
    dims: &[i64],
) -> Vec<AttributeProto<'static>> {
    let mut attributes = vec![float_attribute("seed", seed), shape_attribute(dims)];
    if let Some((low, high)) = bounds {
        attributes.push(float_attribute("low", low));
        attributes.push(float_attribute("high", high));
    }
    attributes
}

fn evaluate(graph: &GraphProto<'static>) -> (Vec<ConstantLiteral>, Vec<u64>) {
    let lowered = lower_graph(graph).expect("a seeded RandomUniform lowers");
    let named: Vec<(&str, &[ConstantLiteral])> = lowered
        .initializers
        .iter()
        .map(|(name, data)| (name.as_str(), data.as_slice()))
        .collect();
    let output = lowered.graph_outputs[0].1;
    let evaluated =
        evaluate_named(&lowered.program, &[], &named, &[output]).expect("evaluate the draw");
    let (data, shape) = evaluated.get(output).expect("y present");
    (data.to_vec(), shape.to_vec())
}

fn words(values: &[ConstantLiteral]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

fn refusal(graph: &GraphProto<'static>) -> String {
    match lower_graph(graph).expect_err("the node is refused") {
        LowerError::UnsupportedShape {
            op_type, reason, ..
        } => {
            assert_eq!(op_type, "RandomUniform");
            reason
        }
        other => panic!("expected an UnsupportedShape refusal, got {other:?}"),
    }
}

#[test]
fn a_seeded_random_uniform_draws_numpys_rand_scaled_into_low_and_high() {
    let attributes = seeded_attributes(0.0, Some((-1.0, 3.0)), &[2, 2]);

    let (data, shape) = evaluate(&uniform_graph(attributes, &[2, 2]));

    assert_eq!(shape, [2, 2]);
    assert_eq!(words(&data), LOW_MINUS_ONE_HIGH_THREE_WORDS);
}

#[test]
fn an_altered_expected_word_does_not_match_the_draw() {
    let attributes = seeded_attributes(0.0, Some((-1.0, 3.0)), &[2, 2]);
    let (data, _) = evaluate(&uniform_graph(attributes, &[2, 2]));
    let mut altered = LOW_MINUS_ONE_HIGH_THREE_WORDS;
    altered[3] += 1;

    assert_ne!(words(&data), altered);
}

#[test]
fn scaling_in_double_before_the_rounding_is_not_what_the_reference_computes() {
    let attributes = seeded_attributes(0.0, Some((-1.0, 3.0)), &[2, 2]);
    let (data, _) = evaluate(&uniform_graph(attributes, &[2, 2]));

    assert_ne!(words(&data)[..3], DOUBLE_ROUNDED_WORDS);
    assert_eq!(
        words(&data)[..3],
        LOW_MINUS_ONE_HIGH_THREE_WORDS[..3],
        "the single rounding of the draw comes first, the scale and offset follow"
    );
}

#[test]
fn low_and_high_default_to_zero_and_one_so_the_output_is_the_rounded_draw() {
    let attributes = seeded_attributes(0.0, None, &[3]);

    let (data, shape) = evaluate(&uniform_graph(attributes, &[3]));

    assert_eq!(shape, [3]);
    assert_eq!(words(&data), SEED_ZERO_UNIT_WORDS);
    assert_ne!(
        words(&data),
        [SEED_ZERO_UNIT_WORDS[0], SEED_ZERO_UNIT_WORDS[1], 0]
    );
}

#[test]
fn the_dtype_attribute_defaults_to_float_and_float_spelled_out_matches() {
    let mut spelled = seeded_attributes(0.0, Some((-1.0, 3.0)), &[2, 2]);
    spelled.push(int_attribute("dtype", 1));

    let (data, _) = evaluate(&uniform_graph(spelled, &[2, 2]));

    assert_eq!(words(&data), LOW_MINUS_ONE_HIGH_THREE_WORDS);
}

#[test]
fn a_dtype_the_folded_draw_cannot_carry_is_refused_by_name() {
    let mut attributes = seeded_attributes(0.0, Some((-1.0, 3.0)), &[2, 2]);
    attributes.push(int_attribute("dtype", 11));

    let reason = refusal(&uniform_graph(attributes, &[2, 2]));

    assert!(reason.contains("dtype 11"), "{reason}");
}

#[test]
fn a_node_with_no_seed_is_refused_as_not_reproducible() {
    let attributes = vec![shape_attribute(&[2, 2])];

    let reason = refusal(&uniform_graph(attributes, &[2, 2]));

    assert!(reason.contains("no seed attribute"), "{reason}");
    assert!(reason.contains("not reproducible"), "{reason}");
}

#[test]
fn a_nan_seed_is_unseeded_exactly_as_the_reference_treats_it() {
    let attributes = seeded_attributes(ConstantLiteral::NAN, None, &[2, 2]);

    let reason = refusal(&uniform_graph(attributes, &[2, 2]));

    assert!(reason.contains("not reproducible"), "{reason}");
}

#[test]
fn a_negative_seed_is_outside_randomstates_range() {
    let attributes = seeded_attributes(-1.0, None, &[2, 2]);

    let reason = refusal(&uniform_graph(attributes, &[2, 2]));

    assert!(reason.contains("seed -1 is outside"), "{reason}");
}

#[test]
fn the_same_graph_with_a_seed_is_not_refused() {
    let attributes = seeded_attributes(0.0, None, &[2, 2]);

    assert!(lower_graph(&uniform_graph(attributes, &[2, 2])).is_ok());
}

#[test]
fn an_empty_shape_is_refused_as_the_reference_raises_value_error() {
    let attributes = seeded_attributes(0.0, None, &[]);

    let reason = refusal(&uniform_graph(attributes, &[]));

    assert!(reason.contains("shape cannot be empty"), "{reason}");
}

#[test]
fn a_missing_shape_attribute_is_refused_by_name() {
    let attributes = vec![float_attribute("seed", 0.0)];

    let reason = refusal(&uniform_graph(attributes, &[2]));

    assert!(reason.contains("no shape attribute"), "{reason}");
}

#[test]
fn a_negative_shape_dimension_is_refused_by_name() {
    let attributes = seeded_attributes(0.0, None, &[2, -3]);

    let reason = refusal(&uniform_graph(attributes, &[2, 3]));

    assert!(reason.contains("dimension -3 is negative"), "{reason}");
}
