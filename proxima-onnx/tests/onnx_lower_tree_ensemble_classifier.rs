//! `TreeEnsembleClassifier` lowers through the tree chain builder and the shared post transform
//! body. Each worked example is computed by hand from `op_tree_ensemble_classifier.py`,
//! `op_tree_ensemble_helper.py` and `_common_classifier.py` (onnx-v1.23.2,
//! `onnx/reference/ops/aionnxml/`) with dyadic inputs so every intermediate is exact, and each
//! carries an altered expectation that must not match. The wide-element transforms are exact on the
//! CPU reference only.

mod tree_classifier_support;
mod tree_regressor_support;

use proxima_tensor::op::ConstantLiteral;
use tree_classifier_support::{
    assert_outputs, bases, class_entries, classifier, labels, post, run, run_with, stump_classes,
    stump_nodes, three_class_forest,
};
use tree_regressor_support::{
    Attributes, INT64_ELEMENT, LEAF, NAN, R1_ROWS, bits, floats, ints, names, word,
};

#[test]
fn per_class_sums_start_from_the_base_values_and_add_trees_in_sorted_order() {
    // classifier.py:69-84: row 0 = [0.5 + 1.5, 0 - 0.5, -0.5], row 1 = [0.5, 0 + 2.0, -0.5 + 4.0 + 0.25]
    let expected = [2.0, -0.5, -0.5, 0.5, 2.0, 3.75];
    assert_outputs(
        &three_class_forest(),
        &R1_ROWS,
        (3, 3),
        (&[10.0, 30.0], &expected),
    );
}

#[test]
fn changing_one_class_weight_changes_the_third_score() {
    // control for the case above: entry (3,1) weighing 3.5 leaves row 1 at [0.5, 2.0, -0.5 + 3.5 + 0.25]
    let mut attribute = three_class_forest();
    attribute.retain(|held| !held.name.starts_with("class_"));
    let weights = class_entries(
        &[7, 7, 7, 3, 3],
        &[1, 2, 2, 1, 2],
        &[0, 1, 2, 2, 1],
        &[1.5, 2.0, 0.25, 3.5, -0.5],
    );
    attribute.extend(weights);
    let (_, scores) = run(&attribute, &R1_ROWS, (3, 3));
    assert_eq!(bits(&scores[3..]), bits(&[0.5, 2.0, 3.25]));
    assert_ne!(bits(&scores[3..]), bits(&[0.5, 2.0, 3.75]));
}

fn softmax_stump() -> Attributes {
    classifier(&[
        stump_nodes(b"BRANCH_LEQ", 0),
        stump_classes(&[4.5, 4.5, -200.5], &[0.0, 0.0, 0.0]),
        labels(&[3, 4, 5]),
        bases(&[0.5, 0.5, 0.5]),
        post(b"SOFTMAX"),
    ])
}

#[test]
fn softmax_divides_by_a_left_to_right_class_sum_and_ties_pick_the_first_label() {
    // _common_classifier.py:45-51 and classifier.py:109: [5, 5, -200] gives [0.5, 0.5, 0], and a
    // three-way tie of exps gives 1/3 = 0x3EAAAAAB with label index 0
    let third = word(0x3EAA_AAAB);
    let expected = [0.5, 0.5, 0.0, third, third, third];
    assert_outputs(
        &softmax_stump(),
        &[0.5, 2.0],
        (1, 3),
        (&[3.0, 3.0], &expected),
    );
}

#[test]
fn softmax_of_a_three_way_tie_is_not_one_ulp_low() {
    let (_, scores) = run(&softmax_stump(), &[0.5, 2.0], (1, 3));
    assert_ne!(scores[4].to_bits(), 0x3EAA_AAAA);
}

#[test]
fn softmax_zero_turns_a_zero_row_into_one_half_each() {
    // _common_classifier.py:15-30: [2, 2, 0] gives exp(0) twice and 0 * exp(-2), then /2; [0, 0, 0] sums to 0
    let attribute = classifier(&[
        stump_nodes(b"BRANCH_LEQ", 0),
        stump_classes(&[2.0, 2.0, 0.0], &[0.0, 0.0, 0.0]),
        labels(&[3, 4, 5]),
        post(b"SOFTMAX_ZERO"),
    ]);
    let expected = [0.5, 0.5, 0.0, 0.5, 0.5, 0.5];
    assert_outputs(&attribute, &[0.5, 2.0], (1, 3), (&[3.0, 3.0], &expected));
}

fn binary_stump(
    weights: (ConstantLiteral, ConstantLiteral),
    group: &'static [u8],
    classes: &[i64],
) -> Attributes {
    classifier(&[
        stump_nodes(b"BRANCH_LEQ", 0),
        stump_classes(&[weights.0], &[weights.1]),
        labels(classes),
        bases(&[0.25]),
        post(group),
    ])
}

#[test]
fn a_binary_model_mirrors_one_minus_the_score_for_none() {
    // classifier.py:97-105: scores [0.75, -1.25] become [[1 - 0.75, 0.75], [1 + 1.25, -1.25]]
    let attribute = binary_stump((0.5, -1.5), b"NONE", &[0, 1]);
    let expected = [0.25, 0.75, 2.25, -1.25];
    assert_outputs(&attribute, &[0.5, 2.0], (1, 2), (&[1.0, 0.0], &expected));
}

#[test]
fn a_binary_model_mirrors_the_negated_score_for_softmax() {
    // classifier.py:103-107: [200, -200] gives columns [-200, 200] whose softmax is [0, 1]
    let attribute = binary_stump((199.75, -200.25), b"SOFTMAX", &[0, 1]);
    let expected = [0.0, 1.0, 1.0, 0.0];
    assert_outputs(&attribute, &[0.5, 2.0], (1, 2), (&[1.0, 0.0], &expected));
}

#[test]
fn a_single_label_one_makes_the_column_index_the_label() {
    // classifier.py:98-101 builds the second column and :113-116 maps index 1 to 1 and the rest to 0
    let attribute = binary_stump((0.5, -1.5), b"NONE", &[1]);
    let expected = [0.25, 0.75, 2.25, -1.25];
    assert_outputs(&attribute, &[0.5, 2.0], (1, 2), (&[1.0, 0.0], &expected));
}

// trees 9, 5 and 2 each split on feature 0 into two leaves of equal weight, so the sums do not
// depend on the input and the chain still reads it
fn three_leaf_trees() -> Attributes {
    let root: &'static [u8] = b"BRANCH_LEQ";
    let nodes = vec![
        ints("nodes_treeids", &[9, 9, 9, 5, 5, 5, 2, 2, 2]),
        ints("nodes_nodeids", &[0, 1, 2, 0, 1, 2, 0, 1, 2]),
        ints("nodes_featureids", &[0; 9]),
        names("nodes_modes", &[root, LEAF, LEAF].repeat(3)),
        floats("nodes_values", &[1.0, 0.0, 0.0].repeat(3)),
        ints("nodes_truenodeids", &[1, 0, 0].repeat(3)),
        ints("nodes_falsenodeids", &[2, 0, 0].repeat(3)),
    ];
    let weights = class_entries(
        &[9, 9, 5, 5, 2, 2, 2, 2, 2, 2],
        &[1, 2, 1, 2, 1, 1, 1, 2, 2, 2],
        &[0, 0, 0, 0, 0, 1, 2, 0, 1, 2],
        &[
            2.0,
            2.0,
            1.0,
            1.0,
            16_777_216.0,
            0.0,
            0.0,
            16_777_216.0,
            0.0,
            0.0,
        ],
    );
    classifier(&[nodes, weights, labels(&[7, 8, 9]), bases(&[1.0, 0.0, 0.0])])
}

#[test]
fn the_base_seeds_the_chain_so_the_sum_rounds_in_sorted_tree_order() {
    // classifier.py:72 and :82-84: ((1 + 2^24) + 1) + 2 = 2^24 + 2 = 0x4B800001, not base-last 2^24 + 4
    let expected = [word(0x4B80_0001), 0.0, 0.0];
    assert_outputs(&three_leaf_trees(), &[0.0], (1, 3), (&[7.0], &expected));
    let (_, scores) = run(&three_leaf_trees(), &[0.0], (1, 3));
    assert_ne!(
        scores[0].to_bits(),
        0x4B80_0002,
        "base-last rounding differs"
    );
}

fn two_class_stump(mode: &'static [u8], tracks: i64) -> Attributes {
    classifier(&[
        stump_nodes(mode, tracks),
        stump_classes(&[1.0, 0.0], &[0.0, 2.0]),
        labels(&[10, 20]),
    ])
}

#[test]
fn a_nan_feature_takes_the_true_leaf_when_the_node_tracks_missing_values() {
    // helper.py:64-65: NaN follows nodes_missing_value_tracks_true[index] >= 1
    let expected = [1.0, 0.0, 0.0, 2.0];
    let attribute = two_class_stump(b"BRANCH_LEQ", 1);
    assert_outputs(&attribute, &[NAN, 3.0], (1, 2), (&[10.0, 20.0], &expected));
}

#[test]
fn a_nan_feature_takes_the_false_leaf_when_the_node_does_not_track() {
    let expected = [0.0, 2.0, 0.0, 2.0];
    let attribute = two_class_stump(b"BRANCH_LEQ", 0);
    assert_outputs(&attribute, &[NAN, 3.0], (1, 2), (&[20.0, 20.0], &expected));
}

#[test]
fn a_nan_feature_goes_false_on_not_equal_unless_the_node_tracks() {
    // helper.py:64-65 reads the flag before the mode, so NaN goes false although NaN != 1.0 in IEEE
    let expected = [0.0, 2.0, 1.0, 0.0];
    let attribute = two_class_stump(b"BRANCH_NEQ", 0);
    assert_outputs(&attribute, &[NAN, 3.0], (1, 2), (&[20.0, 10.0], &expected));
}

#[test]
fn an_integer_input_is_cast_before_the_comparisons() {
    // classifier.py:64-65 casts X that is not float to float32 first
    let attribute = two_class_stump(b"BRANCH_LEQ", 0);
    let (found, scores) = run_with(&attribute, &[0.0, 2.0], (1, 2), INT64_ELEMENT);
    assert_eq!(bits(&scores), bits(&[1.0, 0.0, 0.0, 2.0]));
    assert_eq!(bits(&found), bits(&[10.0, 20.0]));
    assert_ne!(
        bits(&found),
        bits(&[20.0, 10.0]),
        "swapped labels are the control"
    );
}

#[test]
fn a_label_of_exactly_two_to_the_twenty_fourth_is_accepted() {
    let mut attribute = three_class_forest();
    attribute.retain(|held| held.name != "classlabels_int64s");
    attribute.extend(labels(&[10, 20, 16_777_216]));
    let (found, _) = run(&attribute, &R1_ROWS[..3], (3, 3));
    assert_eq!(bits(&found), bits(&[10.0]));
    assert_ne!(bits(&found), bits(&[20.0]));
}
