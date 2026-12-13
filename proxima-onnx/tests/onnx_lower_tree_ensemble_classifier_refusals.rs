//! `TreeEnsembleClassifier` refuses the shapes the reference cannot run or the lowering cannot hold
//! exactly, each by a message naming the shape (`op_tree_ensemble_classifier.py:117-130`,
//! `_common_classifier.py`).

mod tree_classifier_support;
mod tree_regressor_support;

use tree_classifier_support::{
    class_entries, classifier, labels, post, refusal, stump_classes, stump_nodes,
    three_class_forest,
};
use tree_regressor_support::{Attributes, FLOAT_ELEMENT, names, without};

// the wide element id the classifier input must not carry
const WIDE_ELEMENT: i32 = 11;

fn assert_names(message: &str, words: &[&str]) {
    for word in words {
        assert!(message.contains(word), "{word}: {message}");
    }
}

fn relabelled(values: &[i64]) -> Attributes {
    let mut attribute = three_class_forest();
    without(&mut attribute, "classlabels_int64s");
    attribute.extend(labels(values));
    attribute
}

#[test]
fn string_class_labels_are_refused_naming_the_attribute() {
    let mut attribute = three_class_forest();
    without(&mut attribute, "classlabels_int64s");
    attribute.push(names("classlabels_strings", &[b"a", b"b", b"c"]));
    assert_names(
        &refusal(&attribute, FLOAT_ELEMENT),
        &["classlabels_strings"],
    );
}

#[test]
fn a_single_label_other_than_one_is_refused_naming_the_attribute() {
    let attribute = classifier(&[
        stump_nodes(b"BRANCH_LEQ", 0),
        stump_classes(&[0.5], &[-1.5]),
        labels(&[0]),
    ]);
    assert_names(
        &refusal(&attribute, FLOAT_ELEMENT),
        &["classlabels_int64s", "[1]"],
    );
}

#[test]
fn a_label_beyond_two_to_the_twenty_fourth_is_refused_with_its_value() {
    let message = refusal(&relabelled(&[10, 20, 16_777_217]), FLOAT_ELEMENT);
    assert_names(&message, &["classlabels_int64s", "16777217"]);
}

#[test]
fn absent_labels_are_refused_because_the_class_count_is_unknown() {
    let mut attribute = three_class_forest();
    without(&mut attribute, "classlabels_int64s");
    assert_names(
        &refusal(&attribute, FLOAT_ELEMENT),
        &["classlabels_int64s", "empty"],
    );
}

#[test]
fn a_duplicate_tree_node_class_entry_is_refused_by_name() {
    let mut attribute = three_class_forest();
    without(&mut attribute, "class_");
    let weights = class_entries(
        &[7, 7, 7, 3, 3, 7],
        &[1, 2, 2, 1, 2, 1],
        &[0, 1, 2, 2, 1, 0],
        &[1.5, 2.0, 0.25, 4.0, -0.5, 1.0],
    );
    attribute.extend(weights);
    let message = refusal(&attribute, FLOAT_ELEMENT);
    assert_names(&message, &["duplicate", "tree 7", "node 1", "target 0"]);
}

#[test]
fn probit_is_refused_naming_the_card_that_supplies_its_constants() {
    let mut attribute = three_class_forest();
    attribute.extend(post(b"PROBIT"));
    let message = refusal(&attribute, FLOAT_ELEMENT);
    assert_names(&message, &["PROBIT", "1.41421356", "PROXIMAONNX-195"]);
}

#[test]
fn logistic_is_refused_naming_the_wide_evaluation_it_needs() {
    let mut attribute = three_class_forest();
    attribute.extend(post(b"LOGISTIC"));
    let message = refusal(&attribute, FLOAT_ELEMENT);
    assert_names(&message, &["LOGISTIC", "wide", "index buffers"]);
}

#[test]
fn softmax_over_eight_classes_is_refused_naming_the_class_sum() {
    let weights = [0.0; 8];
    let attribute = classifier(&[
        stump_nodes(b"BRANCH_LEQ", 0),
        stump_classes(&weights, &weights),
        labels(&[0, 1, 2, 3, 4, 5, 6, 7]),
        post(b"SOFTMAX"),
    ]);
    let message = refusal(&attribute, FLOAT_ELEMENT);
    assert_names(&message, &["SOFTMAX", "8 classes", "pairwise"]);
}

#[test]
fn softmax_over_seven_classes_lowers() {
    let weights = [0.0; 7];
    let attribute = classifier(&[
        stump_nodes(b"BRANCH_LEQ", 0),
        stump_classes(&weights, &weights),
        labels(&[0, 1, 2, 3, 4, 5, 6]),
        post(b"SOFTMAX"),
    ]);
    let (found, scores) = tree_classifier_support::run(&attribute, &[0.5], (1, 7));
    assert_eq!(found.len(), 1);
    assert_eq!(scores.len(), 7);
}

#[test]
fn an_unknown_post_transform_is_refused_by_name() {
    let mut attribute = three_class_forest();
    attribute.extend(post(b"BOGUS"));
    assert_names(
        &refusal(&attribute, FLOAT_ELEMENT),
        &["post_transform", "BOGUS"],
    );
}

#[test]
fn a_wide_input_is_refused_naming_the_input() {
    let message = refusal(&three_class_forest(), WIDE_ELEMENT);
    assert_names(&message, &["TreeEnsembleClassifier", "input X", "wider"]);
}
