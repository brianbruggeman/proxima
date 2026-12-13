//! `Multinomial` lowered through [`proxima_onnx::lower::lower_graph`] and evaluated on the CPU
//! backend. The draws fold at lower time from `RandomState(0)`, whose first six uniforms are
//! 0.5488 0.7152 0.6028 0.5449 0.4237 0.6459 (`proxima-numeric/src/rng.rs:275-279` pins the first
//! three as integers; `proxima-onnx/src/lower.rs` holds all ten as binary32 words). Each expected
//! class was worked by hand in PROXIMAONNX-199.worked.md section 2 against the order in
//! `proxima-onnx/src/lower/seeded_multinomial.rs`: draw index `batch * sample_size + sample`, the
//! least class whose cdf exceeds `u * cdf_last`. Each value case carries a control that alters the
//! expected classes and must not match.

// the harness asserts on a successful lowering and evaluation, so a failure there is the test failure
#![allow(clippy::expect_used)]

use proxima_onnx::lower::{LowerError, element_format, lower_graph};
use proxima_onnx::messages::{
    AttributeProto, Dimension, DimensionValue, GraphProto, NodeProto, TensorProto,
    TensorShapeProto, TypeProto, TypeProtoTensor, TypeValue, ValueInfoProto,
};
use proxima_tensor::cpu::evaluate_named;
use proxima_tensor::op::ConstantLiteral;

const INT32: i32 = 6;
const INT64: i32 = 7;
const NEGATIVE_INFINITY: ConstantLiteral = ConstantLiteral::NEG_INFINITY;

fn class_words(classes: &[u32]) -> Vec<u32> {
    classes
        .iter()
        .map(|&class| (class as ConstantLiteral).to_bits())
        .collect()
}

fn attribute_int(name: &'static str, value: i64) -> AttributeProto<'static> {
    AttributeProto {
        name,
        i: value,
        ..AttributeProto::default()
    }
}

fn seeded(output_type: i32, samples: i64) -> Vec<AttributeProto<'static>> {
    let seed = AttributeProto {
        name: "seed",
        f: 0.0,
        ..AttributeProto::default()
    };
    vec![
        attribute_int("dtype", i64::from(output_type)),
        attribute_int("sample_size", samples),
        seed,
    ]
}

fn output_info(output_type: i32, dims: &[i64]) -> ValueInfoProto<'static> {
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
                elem_type: output_type,
                shape: Some(TensorShapeProto { dim }),
            })),
            denotation: "",
        }),
        doc_string: "",
    }
}

fn node_of(attribute: Vec<AttributeProto<'static>>) -> NodeProto<'static> {
    NodeProto {
        input: vec!["x"],
        output: vec!["y"],
        op_type: "Multinomial",
        name: "multinomial",
        attribute,
        ..NodeProto::default()
    }
}

fn constant_graph(
    logits: &[ConstantLiteral],
    dims: &[i64],
    attribute: Vec<AttributeProto<'static>>,
) -> GraphProto<'static> {
    let tensor = TensorProto {
        dims: dims.to_vec(),
        data_type: 1,
        float_data: logits.to_vec(),
        name: "x",
        ..TensorProto::default()
    };
    let declared = attribute
        .iter()
        .find(|candidate| candidate.name == "dtype")
        .map_or(INT32, |candidate| candidate.i as i32);
    GraphProto {
        node: vec![node_of(attribute)],
        name: "multinomial_graph",
        initializer: vec![tensor],
        output: vec![output_info(declared, &[1, 1])],
        ..GraphProto::default()
    }
}

fn evaluate(graph: &GraphProto<'static>, output_type: i32) -> (Vec<u32>, Vec<u64>) {
    let lowered = lower_graph(graph).expect("a seeded Multinomial over a constant lowers");
    let named: Vec<(&str, &[ConstantLiteral])> = lowered
        .initializers
        .iter()
        .map(|(name, data)| (name.as_str(), data.as_slice()))
        .collect();
    let output_id = lowered.graph_outputs[0].1;
    let evaluated =
        evaluate_named(&lowered.program, &[], &named, &[output_id]).expect("evaluate the draws");
    let (typed, shape) = evaluated.get_typed(output_id).expect("y present");
    let declared = element_format(output_type)
        .expect("a known element type")
        .to_dtype()
        .expect("the element type has a dtype");
    assert_eq!(typed.dtype(), declared, "output element type");
    let words = typed.to_words().expect("the output has a word view");
    (
        words.iter().map(|word| word.to_bits()).collect(),
        shape.to_vec(),
    )
}

fn refusal(graph: &GraphProto<'static>) -> String {
    match lower_graph(graph).expect_err("the node is refused") {
        LowerError::UnsupportedShape {
            op_type, reason, ..
        } => {
            assert_eq!(op_type, "Multinomial");
            reason
        }
        other => panic!("expected an UnsupportedShape refusal, got {other:?}"),
    }
}

#[test]
fn a_uniform_row_over_two_classes_takes_class_one_for_every_draw_above_half() {
    let graph = constant_graph(&[0.0, 0.0], &[1, 2], seeded(INT32, 3));

    let (words, shape) = evaluate(&graph, INT32);

    assert_eq!(shape, [1, 3]);
    assert_eq!(words, class_words(&[1, 1, 1]));
    assert_ne!(
        words,
        class_words(&[1, 1, 0]),
        "an altered class must not match"
    );
}

#[test]
fn a_three_class_row_splits_the_draws_at_its_cumulative_probabilities_in_int64() {
    let graph = constant_graph(&[1.0, 0.0, 0.0], &[1, 3], seeded(INT64, 3));

    let (words, shape) = evaluate(&graph, INT64);

    assert_eq!(shape, [1, 3]);
    assert_eq!(words, class_words(&[0, 1, 1]));
    assert_ne!(
        words,
        class_words(&[0, 1, 2]),
        "an altered class must not match"
    );
}

#[test]
fn a_second_batch_row_continues_the_same_stream_after_the_first_rows_samples() {
    let graph = constant_graph(&[1.0, 0.0, 0.0, 0.0], &[2, 2], seeded(INT32, 3));

    let (words, shape) = evaluate(&graph, INT32);

    assert_eq!(shape, [2, 3]);
    assert_eq!(words, class_words(&[0, 0, 0, 1, 0, 1]));
    assert_ne!(
        words,
        class_words(&[0, 0, 0, 1, 1, 1]),
        "an altered class must not match"
    );
}

#[test]
fn a_zero_mass_class_is_never_chosen_and_the_stream_runs_row_major() {
    let logits = [1.0, 0.0, 0.0, 0.0, NEGATIVE_INFINITY, 0.0];
    let graph = constant_graph(&logits, &[2, 3], seeded(INT64, 3));

    let (words, shape) = evaluate(&graph, INT64);

    assert_eq!(shape, [2, 3]);
    assert_eq!(words, class_words(&[0, 1, 1, 2, 0, 2]));
    assert_ne!(
        words,
        class_words(&[0, 1, 1, 2, 0, 1]),
        "choosing the zero-mass class must not match"
    );
    assert_ne!(
        words,
        class_words(&[0, 1, 0, 2, 2, 2]),
        "column-major draw assignment must not match"
    );
}

#[test]
fn sample_size_and_dtype_default_to_one_sample_of_int32() {
    let seed = AttributeProto {
        name: "seed",
        f: 0.0,
        ..AttributeProto::default()
    };
    let graph = constant_graph(&[0.0, 0.0], &[1, 2], vec![seed]);

    let (words, shape) = evaluate(&graph, INT32);

    assert_eq!(shape, [1, 1]);
    assert_eq!(words, class_words(&[1]));
    assert_ne!(words, class_words(&[0]), "an altered class must not match");
}

#[test]
fn a_node_with_no_seed_is_refused_as_not_reproducible() {
    let mut attributes = seeded(INT32, 3);
    attributes.pop();

    let reason = refusal(&constant_graph(&[0.0, 0.0], &[1, 2], attributes));

    assert!(reason.contains("no seed attribute"), "{reason}");
    assert!(reason.contains("not reproducible"), "{reason}");
    assert!(lower_graph(&constant_graph(&[0.0, 0.0], &[1, 2], seeded(INT32, 3))).is_ok());
}

#[test]
fn a_seed_outside_randomstates_range_is_refused() {
    let mut attributes = seeded(INT32, 3);
    attributes.pop();
    attributes.push(AttributeProto {
        name: "seed",
        f: -1.0,
        ..AttributeProto::default()
    });

    let reason = refusal(&constant_graph(&[0.0, 0.0], &[1, 2], attributes));

    assert!(reason.contains("seed -1 is outside"), "{reason}");
}

#[test]
fn a_live_input_is_refused_naming_it() {
    let input = ValueInfoProto {
        name: "x",
        ..output_info(1, &[1, 2])
    };
    let graph = GraphProto {
        node: vec![node_of(seeded(INT32, 3))],
        name: "live_graph",
        input: vec![input],
        output: vec![output_info(INT32, &[1, 3])],
        ..GraphProto::default()
    };

    let reason = refusal(&graph);

    assert!(
        reason.contains("\"x\" is not a lower-time constant"),
        "{reason}"
    );
}

#[test]
fn a_dtype_other_than_int32_or_int64_is_refused_by_name() {
    let graph = constant_graph(&[0.0, 0.0], &[1, 2], seeded(11, 3));

    let reason = refusal(&graph);

    assert!(
        reason.contains("dtype 11 is not int32 (6) or int64 (7)"),
        "{reason}"
    );
}

#[test]
fn an_input_that_is_not_rank_two_is_refused_naming_its_shape() {
    let graph = constant_graph(&[0.0, 0.0], &[2], seeded(INT32, 3));

    let reason = refusal(&graph);

    assert!(reason.contains("[2], not [batch, class]"), "{reason}");
}

#[test]
fn a_sample_size_below_one_is_refused_by_name() {
    let graph = constant_graph(&[0.0, 0.0], &[1, 2], seeded(INT32, 0));

    let reason = refusal(&graph);

    assert!(reason.contains("sample_size 0 is below 1"), "{reason}");
}

#[test]
fn a_row_with_no_finite_logit_is_refused_because_it_has_no_class_to_pick() {
    let logits = [NEGATIVE_INFINITY, NEGATIVE_INFINITY];
    let graph = constant_graph(&logits, &[1, 2], seeded(INT32, 3));

    let reason = refusal(&graph);

    assert!(reason.contains("no finite logit"), "{reason}");
}
