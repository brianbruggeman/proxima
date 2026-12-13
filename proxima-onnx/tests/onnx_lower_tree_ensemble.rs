//! `TreeEnsemble` lowers through the unrolled chain builder. Each worked example is computed by
//! hand from `op_tree_ensemble.py:164-262` over two stumps, with dyadic weights so every sum is
//! exact, and each carries an altered expectation that must not match.

// the harness asserts on a successful lowering and evaluation, so a failure there is the test failure
#![allow(clippy::expect_used)]

use proxima_onnx::lower::{Lowered, lower_graph};
use proxima_onnx::messages::{
    AttributeProto, Dimension, DimensionValue, GraphProto, NodeProto, TensorProto,
    TensorShapeProto, TypeProto, TypeProtoTensor, TypeValue, ValueInfoProto,
};
use proxima_tensor::cpu::evaluate_named;
use proxima_tensor::op::ConstantLiteral;

const FLOAT_ELEMENT: i32 = 1;
const BYTE_ELEMENT: i32 = 2;
const AVERAGE: i64 = 0;
const SUM: i64 = 1;
const MIN: i64 = 2;
const MAX: i64 = 3;
const TARGETS: usize = 3;
// rows [0.5, 1.0] and [2.0, 0.0]
const ROWS: [ConstantLiteral; 4] = [0.5, 1.0, 2.0, 0.0];
// stump A: x0 <= 1.0 ? leaf0 : leaf1 ; stump B: x1 > 0.5 ? leaf2 : leaf3 (modes LEQ=0, GT=3)
const MODES: [u8; 2] = [0, 3];
const NO_TRACKING: [i64; 2] = [0, 0];

fn value_info<'a>(name: &'a str, dims: &[i64]) -> ValueInfoProto<'a> {
    let dim = dims
        .iter()
        .map(|extent| Dimension {
            value: Some(DimensionValue::Value(*extent)),
            denotation: "",
        })
        .collect();
    ValueInfoProto {
        name,
        r#type: Some(TypeProto {
            value: Some(TypeValue::Tensor(TypeProtoTensor {
                elem_type: FLOAT_ELEMENT,
                shape: Some(TensorShapeProto { dim }),
            })),
            ..TypeProto::default()
        }),
        ..ValueInfoProto::default()
    }
}

fn ints(name: &'static str, values: &[i64]) -> AttributeProto<'static> {
    AttributeProto {
        name,
        ints: values.to_vec(),
        ..AttributeProto::default()
    }
}

fn int(name: &'static str, value: i64) -> AttributeProto<'static> {
    AttributeProto {
        name,
        i: value,
        ..AttributeProto::default()
    }
}

fn float_tensor(name: &'static str, values: &[ConstantLiteral]) -> AttributeProto<'static> {
    AttributeProto {
        name,
        t: Some(TensorProto {
            dims: vec![values.len() as i64],
            data_type: FLOAT_ELEMENT,
            float_data: values.to_vec(),
            ..TensorProto::default()
        }),
        ..AttributeProto::default()
    }
}

fn mode_tensor(modes: &'static [u8]) -> AttributeProto<'static> {
    AttributeProto {
        name: "nodes_modes",
        t: Some(TensorProto {
            dims: vec![modes.len() as i64],
            data_type: BYTE_ELEMENT,
            raw_data: Some(modes),
            ..TensorProto::default()
        }),
        ..AttributeProto::default()
    }
}

fn two_stumps(aggregate: i64, tracking: &[i64]) -> Vec<AttributeProto<'static>> {
    vec![
        float_tensor("nodes_splits", &[1.0, 0.5]),
        ints("nodes_featureids", &[0, 1]),
        mode_tensor(&MODES),
        ints("nodes_truenodeids", &[0, 2]),
        ints("nodes_falsenodeids", &[1, 3]),
        ints("nodes_trueleafs", &[1, 1]),
        ints("nodes_falseleafs", &[1, 1]),
        ints("leaf_targetids", &[0, 0, 1, 1]),
        float_tensor("leaf_weights", &[1.5, -2.0, 4.0, 0.5]),
        ints("tree_roots", &[0, 1]),
        int("n_targets", TARGETS as i64),
        int("aggregate_function", aggregate),
        ints("nodes_missing_value_tracks_true", tracking),
    ]
}

fn node(attribute: &[AttributeProto<'static>]) -> NodeProto<'static> {
    NodeProto {
        input: vec!["x"],
        output: vec!["y"],
        op_type: "TreeEnsemble",
        name: "ensemble",
        domain: "ai.onnx.ml",
        attribute: attribute.to_vec(),
        ..NodeProto::default()
    }
}

fn graph(node: NodeProto<'_>, rows: i64, features: i64, targets: i64) -> GraphProto<'_> {
    GraphProto {
        node: vec![node],
        name: "ensemble_graph",
        input: vec![value_info("x", &[rows, features])],
        output: vec![value_info("y", &[rows, targets])],
        ..GraphProto::default()
    }
}

fn named_inputs<'lowered>(
    lowered: &'lowered Lowered,
    data: &'lowered [ConstantLiteral],
) -> Vec<(&'lowered str, &'lowered [ConstantLiteral])> {
    let mut named: Vec<(&str, &[ConstantLiteral])> = lowered
        .initializers
        .iter()
        .map(|(name, words)| (name.as_str(), words.as_slice()))
        .collect();
    named.push(("x", data));
    named
}

fn run_graph(graph: &GraphProto<'_>, data: &[ConstantLiteral]) -> Vec<ConstantLiteral> {
    let lowered = lower_graph(graph).expect("the ensemble lowers");
    let named = named_inputs(&lowered, data);
    let outputs: Vec<_> = lowered
        .graph_outputs
        .iter()
        .map(|(_, output)| *output)
        .collect();
    let evaluated =
        evaluate_named(&lowered.program, &[], &named, &outputs).expect("the program evaluates");
    let (typed, _) = evaluated.get_typed(outputs[0]).expect("output present");
    typed.to_words().expect("the output has a word view")
}

fn run(attribute: &[AttributeProto<'static>], data: &[ConstantLiteral]) -> Vec<ConstantLiteral> {
    let features = 2;
    let rows = data.len() as i64 / features;
    run_graph(
        &graph(node(attribute), rows, features, TARGETS as i64),
        data,
    )
}

fn assert_words(
    attribute: &[AttributeProto<'static>],
    data: &[ConstantLiteral],
    expected: &[ConstantLiteral],
) {
    let words = run(attribute, data);
    assert_eq!(words, expected);
    let mut altered = expected.to_vec();
    altered[0] += 1.0;
    assert_ne!(words, altered, "an altered word must not match");
}

fn refusal(attribute: &[AttributeProto<'static>]) -> String {
    let graph = graph(node(attribute), 2, 2, TARGETS as i64);
    lower_graph(&graph)
        .expect_err("the ensemble is refused")
        .to_string()
}

#[test]
fn sum_adds_each_stump_into_its_own_target_and_leaves_the_rest_zero() {
    // op_tree_ensemble.py:251-253: row 0 hits leaf0 (1.5) and leaf2 (4.0), row 1 leaf1 (-2.0) and leaf3 (0.5)
    let expected = [1.5, 4.0, 0.0, -2.0, 0.5, 0.0];
    assert_words(&two_stumps(SUM, &NO_TRACKING), &ROWS, &expected);
}

#[test]
fn average_divides_each_leaf_by_the_tree_count() {
    // op_tree_ensemble.py:254-256: value / len(trees) with two trees halves every weight
    let expected = [0.75, 2.0, 0.0, -1.0, 0.25, 0.0];
    assert_words(&two_stumps(AVERAGE, &NO_TRACKING), &ROWS, &expected);
}

#[test]
fn min_keeps_the_largest_finite_value_for_a_target_no_leaf_reaches() {
    // op_tree_ensemble.py:240-241 starts at finfo.max and :257-259 folds only the reached leaves
    let top = ConstantLiteral::MAX;
    let expected = [1.5, 4.0, top, -2.0, 0.5, top];
    assert_words(&two_stumps(MIN, &NO_TRACKING), &ROWS, &expected);
}

#[test]
fn max_keeps_the_smallest_finite_value_for_a_target_no_leaf_reaches() {
    // op_tree_ensemble.py:242-243 starts at finfo.min and :260-262 folds only the reached leaves
    let bottom = ConstantLiteral::MIN;
    let expected = [1.5, 4.0, bottom, -2.0, 0.5, bottom];
    assert_words(&two_stumps(MAX, &NO_TRACKING), &ROWS, &expected);
}

#[test]
fn a_nan_feature_takes_the_true_branch_where_the_node_tracks_missing_values() {
    // op_tree_ensemble.py:73-76: stump A tracks, stump B does not; NaN > 0.5 is false so B takes leaf3
    let nan = ConstantLiteral::NAN;
    let data = [nan, 1.0, nan, nan];
    let expected = [1.5, 4.0, 0.0, 1.5, 0.5, 0.0];
    assert_words(&two_stumps(SUM, &[1, 0]), &data, &expected);
}

#[test]
fn a_nan_feature_takes_the_false_branch_when_no_node_tracks_missing_values() {
    // op_tree_ensemble.py:73-76 with missing_tracks_true false: NaN <= 1.0 is false so A takes leaf1
    let nan = ConstantLiteral::NAN;
    let data = [nan, 1.0, nan, nan];
    let expected = [-2.0, 4.0, 0.0, -2.0, 0.5, 0.0];
    assert_words(&two_stumps(SUM, &NO_TRACKING), &data, &expected);
    assert_ne!(
        run(&two_stumps(SUM, &[1, 0]), &data),
        expected,
        "tracking changes the result"
    );
}

#[test]
fn a_negative_zero_leaf_sums_to_positive_zero_like_the_zeroed_result() {
    // op_tree_ensemble.py:239 starts the result at +0.0, and +0.0 + -0.0 is +0.0
    let attribute = vec![
        float_tensor("nodes_splits", &[1.0]),
        ints("nodes_featureids", &[0]),
        mode_tensor(&[0]),
        ints("nodes_truenodeids", &[0]),
        ints("nodes_falsenodeids", &[1]),
        ints("nodes_trueleafs", &[1]),
        ints("nodes_falseleafs", &[1]),
        ints("leaf_targetids", &[0, 0]),
        float_tensor("leaf_weights", &[-0.0, 1.0]),
        ints("tree_roots", &[0]),
        int("n_targets", 1),
        int("aggregate_function", SUM),
    ];
    let words = run_graph(&graph(node(&attribute), 1, 1, 1), &[0.5]);
    let positive: ConstantLiteral = 0.0;
    let negative: ConstantLiteral = -0.0;
    assert_eq!(words[0].to_bits(), positive.to_bits(), "positive zero");
    assert_ne!(
        words[0].to_bits(),
        negative.to_bits(),
        "negative zero is the altered control"
    );
}

#[test]
fn an_unknown_aggregate_function_is_refused_naming_its_code() {
    let message = refusal(&two_stumps(9, &NO_TRACKING));
    assert!(message.contains("aggregate_function 9"), "{message}");
}

#[test]
fn a_post_transform_other_than_none_is_refused_by_name() {
    let mut attribute = two_stumps(SUM, &NO_TRACKING);
    attribute.push(int("post_transform", 2));
    let message = refusal(&attribute);
    assert!(message.contains("post_transform"), "{message}");
}
