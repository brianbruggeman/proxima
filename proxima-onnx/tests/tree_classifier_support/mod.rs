//! Graph builders shared by the `TreeEnsembleClassifier` test binaries: the legacy attribute layout
//! of `op_tree_ensemble_helper.py` with `class_*` entries, one-node graphs, and evaluation of both
//! outputs on the CPU reference. The tree layouts come from `tree_regressor_support`.

// the lowering and evaluation harness fails the test itself, and each test binary uses a subset
#![allow(clippy::expect_used, dead_code)]

use proxima_onnx::lower::{Lowered, lower_graph};
use proxima_onnx::messages::{GraphProto, NodeProto};
use proxima_tensor::cpu::evaluate_named;
use proxima_tensor::op::ConstantLiteral;

use crate::tree_regressor_support::{
    Attributes, FLOAT_ELEMENT, INT64_ELEMENT, LEAF, bits, floats, ints, layout, names, text,
    value_info, word,
};

pub type Outputs = (Vec<ConstantLiteral>, Vec<ConstantLiteral>);

pub fn class_entries(
    trees: &[i64],
    nodes: &[i64],
    ids: &[i64],
    weights: &[ConstantLiteral],
) -> Attributes {
    vec![
        ints("class_treeids", trees),
        ints("class_nodeids", nodes),
        ints("class_ids", ids),
        floats("class_weights", weights),
    ]
}

pub fn labels(values: &[i64]) -> Attributes {
    vec![ints("classlabels_int64s", values)]
}

pub fn post(named: &'static [u8]) -> Attributes {
    vec![text("post_transform", named)]
}

pub fn bases(values: &[ConstantLiteral]) -> Attributes {
    vec![floats("base_values", values)]
}

pub fn classifier(parts: &[Attributes]) -> Attributes {
    parts.iter().flatten().cloned().collect()
}

// three classes over the two out-of-order trees of the regressor layout, base values seeding the sums
pub fn three_class_forest() -> Attributes {
    let entries = class_entries(
        &[7, 7, 7, 3, 3],
        &[1, 2, 2, 1, 2],
        &[0, 1, 2, 2, 1],
        &[1.5, 2.0, 0.25, 4.0, -0.5],
    );
    classifier(&[
        layout(),
        entries,
        labels(&[10, 20, 30]),
        bases(&[0.5, 0.0, -0.5]),
    ])
}

// root compares feature 0 with 1.0; leaf 1 is the true branch and leaf 2 the false branch
pub fn stump_nodes(mode: &'static [u8], tracks: i64) -> Attributes {
    vec![
        ints("nodes_treeids", &[0, 0, 0]),
        ints("nodes_nodeids", &[0, 1, 2]),
        ints("nodes_featureids", &[0, 0, 0]),
        names("nodes_modes", &[mode, LEAF, LEAF]),
        floats("nodes_values", &[1.0, 0.0, 0.0]),
        ints("nodes_truenodeids", &[1, 0, 0]),
        ints("nodes_falsenodeids", &[2, 0, 0]),
        ints("nodes_missing_value_tracks_true", &[tracks, 0, 0]),
    ]
}

// the true leaf carries the first weights and the false leaf the second, one entry per class
pub fn stump_classes(true_leaf: &[ConstantLiteral], false_leaf: &[ConstantLiteral]) -> Attributes {
    let count = true_leaf.len();
    let ids: Vec<i64> = (0..count as i64).chain(0..count as i64).collect();
    let nodes: Vec<i64> = [vec![1; count], vec![2; count]].concat();
    let trees = vec![0; count * 2];
    let weights: Vec<ConstantLiteral> = true_leaf.iter().chain(false_leaf).copied().collect();
    class_entries(&trees, &nodes, &ids, &weights)
}

fn node(attribute: &[proxima_onnx::messages::AttributeProto<'static>]) -> NodeProto<'static> {
    NodeProto {
        input: vec!["x"],
        output: vec!["labels", "scores"],
        op_type: "TreeEnsembleClassifier",
        name: "classifier",
        domain: "ai.onnx.ml",
        attribute: attribute.to_vec(),
        ..NodeProto::default()
    }
}

fn evaluate(lowered: &Lowered, data: &[ConstantLiteral]) -> Outputs {
    let mut named: Vec<(&str, &[ConstantLiteral])> = lowered
        .initializers
        .iter()
        .map(|(name, words)| (name.as_str(), words.as_slice()))
        .collect();
    named.push(("x", data));
    let outputs: Vec<_> = lowered
        .graph_outputs
        .iter()
        .map(|(_, output)| *output)
        .collect();
    let evaluated =
        evaluate_named(&lowered.program, &[], &named, &outputs).expect("the program evaluates");
    let words = |index: usize| {
        let (typed, _) = evaluated.get_typed(outputs[index]).expect("output present");
        typed.to_words().expect("the output has a word view")
    };
    (words(0), words(1))
}

pub fn run_with(
    attribute: &Attributes,
    data: &[ConstantLiteral],
    shape: (i64, i64),
    element: i32,
) -> Outputs {
    let (features, columns) = shape;
    let rows = data.len() as i64 / features;
    let graph = GraphProto {
        node: vec![node(attribute)],
        name: "classifier_graph",
        input: vec![value_info("x", element, &[rows, features])],
        output: vec![
            value_info("labels", INT64_ELEMENT, &[rows]),
            value_info("scores", FLOAT_ELEMENT, &[rows, columns]),
        ],
        ..GraphProto::default()
    };
    evaluate(&lower_graph(&graph).expect("the classifier lowers"), data)
}

pub fn run(attribute: &Attributes, data: &[ConstantLiteral], shape: (i64, i64)) -> Outputs {
    run_with(attribute, data, shape, FLOAT_ELEMENT)
}

pub fn assert_outputs(
    attribute: &Attributes,
    data: &[ConstantLiteral],
    shape: (i64, i64),
    expected: (&[ConstantLiteral], &[ConstantLiteral]),
) {
    let (held_labels, held_scores) = run(attribute, data, shape);
    assert_eq!(bits(&held_labels), bits(expected.0), "labels");
    assert_eq!(bits(&held_scores), bits(expected.1), "scores");
    let mut altered_scores = expected.1.to_vec();
    altered_scores[0] = word(altered_scores[0].to_bits() ^ 1);
    assert_ne!(
        bits(&held_scores),
        bits(&altered_scores),
        "an altered score word must not match"
    );
    let mut altered_labels = expected.0.to_vec();
    altered_labels[0] += 1.0;
    assert_ne!(
        bits(&held_labels),
        bits(&altered_labels),
        "an altered label must not match"
    );
}

pub fn refusal(attribute: &Attributes, element: i32) -> String {
    let graph = GraphProto {
        node: vec![node(attribute)],
        name: "classifier_graph",
        input: vec![value_info("x", element, &[1, 3])],
        output: vec![
            value_info("labels", INT64_ELEMENT, &[1]),
            value_info("scores", FLOAT_ELEMENT, &[1, 2]),
        ],
        ..GraphProto::default()
    };
    lower_graph(&graph)
        .expect_err("the classifier is refused")
        .to_string()
}
