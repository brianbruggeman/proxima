//! `RandomNormal` and `RandomNormalLike` lowered through [`proxima_onnx::lower::lower_graph`] and
//! evaluated on the CPU backend. The seeded draw folds at lower time as numpy's `randn` does
//! (`legacy_gauss`, `onnx/reference/ops/op_random_normal.py:13-15`): the pair `(f*x2, f*x1)` per
//! accepted draw pair, `f*x1` being the cached second value, computed in double precision and
//! rounded once to binary32, then `* scale + mean`.
//!
//! The words are numpy's `np.random.seed(0); np.random.randn(16)` doubles, which are well-known
//! constants (1.764052345967664, 0.4001572083672233, 0.9787379841057392, 2.240893199201458, ...
//! 0.44386323274542566), rounded to binary32 by hand: the word is `exponent | round(frac * 2^23)`
//! where `frac` is the significand fraction, worked in PROXIMAONNX-199.worked.md section 4. Output
//! 0 was also derived from the ledger there (`f0 = 4.09883716771`, `x2 = 0.430378732744839`, product
//! 1.7640523459692), which agrees with the constant to 12 digits.

// the harness asserts on a successful lowering and evaluation, so a failure there is the test failure
#![allow(clippy::expect_used)]

use proxima_numeric::Mt19937;
use proxima_onnx::lower::{LowerError, lower_graph};
use proxima_onnx::messages::{
    AttributeProto, Dimension, DimensionValue, GraphProto, NodeProto, TensorShapeProto, TypeProto,
    TypeProtoTensor, TypeValue, ValueInfoProto,
};
use proxima_tensor::cpu::evaluate_named;
use proxima_tensor::op::ConstantLiteral;

// outputs 0..3 of randn at seed 0: pairs (d0,d1) and (d2,d3), each returning f*x2 then the cached f*x1
const FIRST_FOUR_WORDS: [u32; 4] = [0x3fe1_cc78, 0x3ecc_e168, 0x3f7a_8e93, 0x400f_6acb];

// 2 * word + 1 in binary32: scale and offset apply after the single rounding (op_random_normal.py:14-15)
const SCALED_TWO_OFFSET_ONE_WORDS: [u32; 4] = [0x4090_e63c, 0x3fe6_70b4, 0x403d_474a, 0x40af_6acb];

// numpy's 15th output, 0.44386323274542566: pairs (d14,d15) and (d16,d17) fall outside the unit disc
const AFTER_TWO_REJECTED_PAIRS_WORD: u32 = 0x3ee3_420b;

const DRAW_RANGE: i128 = 1 << 53;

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

fn value_info(name: &'static str, dims: &[i64]) -> ValueInfoProto<'static> {
    let dim = dims
        .iter()
        .map(|&extent| Dimension {
            value: Some(DimensionValue::Value(extent)),
            denotation: "",
        })
        .collect();
    ValueInfoProto {
        name,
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

fn normal_graph(attribute: Vec<AttributeProto<'static>>, dims: &[i64]) -> GraphProto<'static> {
    let node = NodeProto {
        output: vec!["y"],
        op_type: "RandomNormal",
        name: "normal",
        attribute,
        ..NodeProto::default()
    };
    GraphProto {
        node: vec![node],
        name: "normal_graph",
        output: vec![value_info("y", dims)],
        ..GraphProto::default()
    }
}

fn like_graph(attribute: Vec<AttributeProto<'static>>, dims: &[i64]) -> GraphProto<'static> {
    let node = NodeProto {
        input: vec!["x"],
        output: vec!["y"],
        op_type: "RandomNormalLike",
        name: "normal_like",
        attribute,
        ..NodeProto::default()
    };
    GraphProto {
        node: vec![node],
        name: "normal_like_graph",
        input: vec![value_info("x", dims)],
        output: vec![value_info("y", dims)],
        ..GraphProto::default()
    }
}

fn seeded(dims: &[i64]) -> Vec<AttributeProto<'static>> {
    vec![float_attribute("seed", 0.0), shape_attribute(dims)]
}

fn evaluate(graph: &GraphProto<'static>, feed: &[ConstantLiteral]) -> Vec<u32> {
    let lowered = lower_graph(graph).expect("a seeded random normal lowers");
    let named: Vec<(&str, &[ConstantLiteral])> = lowered
        .initializers
        .iter()
        .map(|(name, data)| (name.as_str(), data.as_slice()))
        .chain([("x", feed)])
        .collect();
    let output = lowered.graph_outputs[0].1;
    let evaluated =
        evaluate_named(&lowered.program, &[], &named, &[output]).expect("evaluate the draw");
    let (data, _) = evaluated.get(output).expect("y present");
    data.iter().map(|value| value.to_bits()).collect()
}

fn refusal(graph: &GraphProto<'static>, expected_op: &str) -> String {
    match lower_graph(graph).expect_err("the node is refused") {
        LowerError::UnsupportedShape {
            op_type, reason, ..
        } => {
            assert_eq!(op_type, expected_op);
            reason
        }
        other => panic!("expected an UnsupportedShape refusal, got {other:?}"),
    }
}

#[test]
fn a_seeded_random_normal_returns_the_pair_value_then_the_cached_one() {
    let words = evaluate(&normal_graph(seeded(&[2, 2]), &[2, 2]), &[]);

    assert_eq!(words, FIRST_FOUR_WORDS);
}

#[test]
fn an_altered_expected_word_does_not_match_the_draw() {
    let words = evaluate(&normal_graph(seeded(&[2, 2]), &[2, 2]), &[]);
    let mut altered = FIRST_FOUR_WORDS;
    altered[2] += 1;

    assert_ne!(words, altered);
}

#[test]
fn the_cached_value_is_the_second_output_and_drawing_stays_in_order() {
    let words = evaluate(&normal_graph(seeded(&[2, 2]), &[2, 2]), &[]);
    let swapped = [
        FIRST_FOUR_WORDS[1],
        FIRST_FOUR_WORDS[0],
        FIRST_FOUR_WORDS[2],
        FIRST_FOUR_WORDS[3],
    ];
    let cache_unused = [
        FIRST_FOUR_WORDS[0],
        FIRST_FOUR_WORDS[2],
        FIRST_FOUR_WORDS[1],
        FIRST_FOUR_WORDS[3],
    ];

    assert_ne!(
        words, swapped,
        "f*x2 comes first, f*x1 is cached for the next call"
    );
    assert_ne!(words, cache_unused, "the second output draws nothing");
}

#[test]
fn an_odd_count_stops_before_the_last_cached_value() {
    let words = evaluate(&normal_graph(seeded(&[3]), &[3]), &[]);

    assert_eq!(words, FIRST_FOUR_WORDS[..3]);
    assert_ne!(words, [FIRST_FOUR_WORDS[0], FIRST_FOUR_WORDS[1], 0]);
}

#[test]
fn scale_and_mean_apply_after_the_single_rounding() {
    let mut attributes = seeded(&[2, 2]);
    attributes.push(float_attribute("scale", 2.0));
    attributes.push(float_attribute("mean", 1.0));

    let words = evaluate(&normal_graph(attributes, &[2, 2]), &[]);

    assert_eq!(words, SCALED_TWO_OFFSET_ONE_WORDS);
    assert_ne!(words, FIRST_FOUR_WORDS, "scale and mean change the words");
    assert_ne!(
        words,
        [
            SCALED_TWO_OFFSET_ONE_WORDS[0],
            SCALED_TWO_OFFSET_ONE_WORDS[1],
            SCALED_TWO_OFFSET_ONE_WORDS[2] + 1,
            SCALED_TWO_OFFSET_ONE_WORDS[3]
        ]
    );
}

#[test]
fn the_dtype_attribute_spelled_as_the_default_matches() {
    let mut attributes = seeded(&[2, 2]);
    attributes.push(int_attribute("dtype", 1));

    let words = evaluate(&normal_graph(attributes, &[2, 2]), &[]);

    assert_eq!(words, FIRST_FOUR_WORDS);
}

#[test]
fn the_like_form_draws_the_same_stream_in_its_inputs_shape() {
    let attributes = vec![float_attribute("seed", 0.0)];

    let words = evaluate(&like_graph(attributes, &[2, 2]), &[0.0; 4]);

    assert_eq!(words, FIRST_FOUR_WORDS);
    assert_ne!(words, [FIRST_FOUR_WORDS[0], 0, 0, 0]);
}

fn centered_square(draw: u64) -> i128 {
    let offset = 2 * i128::from(draw) - DRAW_RANGE;
    offset * offset
}

fn radius_squares(draws: &[u64], first_pair: usize) -> i128 {
    centered_square(draws[first_pair]) + centered_square(draws[first_pair + 1])
}

#[test]
fn a_rejected_pair_is_redrawn_and_the_next_accepted_pair_gives_the_output() {
    let mut generator = Mt19937::new(0);
    let draws: Vec<u64> = (0..20).map(|_| generator.next_u53()).collect();
    let unit_disc = DRAW_RANGE * DRAW_RANGE;

    assert!(
        radius_squares(&draws, 14) >= unit_disc,
        "pair (d14, d15) has r2 >= 1"
    );
    assert!(
        radius_squares(&draws, 16) >= unit_disc,
        "pair (d16, d17) has r2 >= 1"
    );
    assert!(
        radius_squares(&draws, 18) < unit_disc,
        "pair (d18, d19) is accepted"
    );
    let words = evaluate(&normal_graph(seeded(&[15]), &[15]), &[]);
    assert_eq!(words[14], AFTER_TWO_REJECTED_PAIRS_WORD);
    assert_ne!(words[14], AFTER_TWO_REJECTED_PAIRS_WORD + 1);
    assert!(ConstantLiteral::from_bits(words[14]).is_finite());
}

#[test]
fn a_node_with_no_seed_is_refused_as_not_reproducible() {
    let attributes = vec![shape_attribute(&[2, 2])];

    let reason = refusal(&normal_graph(attributes, &[2, 2]), "RandomNormal");

    assert!(reason.contains("no seed attribute"), "{reason}");
    assert!(reason.contains("not reproducible"), "{reason}");
}

#[test]
fn an_unseeded_like_form_is_refused_as_not_reproducible() {
    let reason = refusal(&like_graph(Vec::new(), &[2, 2]), "RandomNormalLike");

    assert!(reason.contains("not reproducible"), "{reason}");
}

#[test]
fn the_same_graphs_with_a_seed_are_not_refused() {
    assert!(lower_graph(&normal_graph(seeded(&[2, 2]), &[2, 2])).is_ok());
    let attributes = vec![float_attribute("seed", 0.0)];
    assert!(lower_graph(&like_graph(attributes, &[2, 2])).is_ok());
}

#[test]
fn a_nan_seed_is_unseeded_exactly_as_the_reference_treats_it() {
    let attributes = vec![
        float_attribute("seed", ConstantLiteral::NAN),
        shape_attribute(&[2]),
    ];

    let reason = refusal(&normal_graph(attributes, &[2]), "RandomNormal");

    assert!(reason.contains("not reproducible"), "{reason}");
}

#[test]
fn a_dtype_the_folded_draw_cannot_carry_is_refused_by_name() {
    let mut attributes = seeded(&[2, 2]);
    attributes.push(int_attribute("dtype", 11));

    let reason = refusal(&normal_graph(attributes, &[2, 2]), "RandomNormal");

    assert!(reason.contains("dtype 11"), "{reason}");
}

#[test]
fn an_empty_or_missing_or_negative_shape_is_refused_by_name() {
    let empty = refusal(&normal_graph(seeded(&[]), &[]), "RandomNormal");
    assert!(empty.contains("shape cannot be empty"), "{empty}");
    let missing = vec![float_attribute("seed", 0.0)];
    let absent = refusal(&normal_graph(missing, &[2]), "RandomNormal");
    assert!(absent.contains("no shape attribute"), "{absent}");
    let negative = refusal(&normal_graph(seeded(&[2, -3]), &[2, 3]), "RandomNormal");
    assert!(negative.contains("dimension -3 is negative"), "{negative}");
}
