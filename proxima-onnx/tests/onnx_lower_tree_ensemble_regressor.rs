//! `TreeEnsembleRegressor` lowers through the tree chain builder. Each worked example is computed
//! by hand from `op_tree_ensemble_regressor.py` and `op_tree_ensemble_helper.py` (onnx-v1.23.2,
//! `onnx/reference/ops/aionnxml/`) with dyadic weights so every sum is exact, and each carries an
//! altered expectation that must not match.

mod tree_regressor_support;

use proxima_tensor::op::ConstantLiteral;
use tree_regressor_support::{
    LEAF, NAN, R1_ROWS, assert_words, bits, entries, float_tensor, floats, ints, layout,
    leaf_trees, names, r1, regressor, run, stump, two_target_entries, without, word,
};

#[test]
fn sum_adds_trees_in_sorted_order_and_the_base_after_the_sum() {
    // regressor.py:76-79 and :104-105: row 0 = [-0.5 + 1.5, 0] + base, row 1 = [2.0, 4.0 + 0.25] + base
    let expected = [1.5, -1.0, 2.5, 3.25];
    assert_words(&r1(b"SUM", &[0.5, -1.0]), &R1_ROWS, (3, 2), &expected);
}

#[test]
fn dropping_the_base_values_changes_the_second_target() {
    // control for the case above: without base_values row 1 target 1 is 4.25
    let attribute = regressor(b"SUM", 2, &[layout(), two_target_entries()]);
    let words = run(&attribute, &R1_ROWS, (3, 2));
    assert_eq!(bits(&words), bits(&[1.0, 0.0, 2.0, 4.25]));
    assert_ne!(words[3], 3.25);
}

#[test]
fn average_divides_after_the_sum_and_leaves_the_base_undivided() {
    // regressor.py:100-101 divides by len(set(nodes_treeids)) = 2 before :104-105 adds the base
    let expected = [1.0, -1.0, 1.5, 1.125];
    assert_words(&r1(b"AVERAGE", &[0.5, -1.0]), &R1_ROWS, (3, 2), &expected);
}

#[test]
fn a_float_tensor_stands_in_when_the_list_attribute_is_absent() {
    // helper.py:68 reads the list; the lowering reads the _as_tensor form only as a fallback
    let mut attribute = r1(b"SUM", &[0.5, -1.0]);
    without(&mut attribute, "nodes_values");
    let values = [1.0, 0.0, 0.0, 2.0, 0.0, 0.0];
    attribute.push(float_tensor("nodes_values_as_tensor", &values));
    assert_words(&attribute, &R1_ROWS, (3, 2), &[1.5, -1.0, 2.5, 3.25]);
}

fn untouched_second_target() -> Vec<proxima_onnx::messages::AttributeProto<'static>> {
    let weights = entries(
        &[7, 7, 3, 3],
        &[1, 2, 1, 2],
        &[0; 4],
        &[1.5, 2.0, 4.0, -0.5],
    );
    let base = vec![floats("base_values", &[0.5, -1.0])];
    [layout(), weights, base].concat()
}

#[test]
fn min_keeps_the_largest_finite_value_for_a_target_no_leaf_reaches() {
    // regressor.py:80-87 starts at finfo.max; target 1 has no entry, and FLT_MAX + -1.0 rounds back
    let attribute = regressor(b"MIN", 2, &[untouched_second_target()]);
    let top = ConstantLiteral::MAX;
    assert_words(&attribute, &R1_ROWS, (3, 2), &[0.0, top, 2.5, top]);
}

#[test]
fn max_keeps_the_smallest_finite_value_for_a_target_no_leaf_reaches() {
    // regressor.py:88-95 starts at finfo.min; row 0 maxes -0.5 and 1.5, row 1 maxes 4.0 and 2.0
    let attribute = regressor(b"MAX", 2, &[untouched_second_target()]);
    let bottom = ConstantLiteral::MIN;
    assert_words(&attribute, &R1_ROWS, (3, 2), &[2.0, bottom, 4.5, bottom]);
}

fn six_mode_stumps() -> Vec<proxima_onnx::messages::AttributeProto<'static>> {
    let modes: [&'static [u8]; 6] = [
        b"BRANCH_LEQ",
        b"BRANCH_LT",
        b"BRANCH_GTE",
        b"BRANCH_GT",
        b"BRANCH_EQ",
        b"BRANCH_NEQ",
    ];
    let trees: Vec<i64> = (0..6).flat_map(|tree| [tree; 3]).collect();
    let nodes: Vec<i64> = (0..6).flat_map(|_| [0, 1, 2]).collect();
    let listed: Vec<&'static [u8]> = modes.iter().flat_map(|mode| [*mode, LEAF, LEAF]).collect();
    let values: Vec<ConstantLiteral> = (0..6).flat_map(|_| [2.0, 0.0, 0.0]).collect();
    let true_ids: Vec<i64> = (0..6).flat_map(|_| [1, 0, 0]).collect();
    let false_ids: Vec<i64> = (0..6).flat_map(|_| [2, 0, 0]).collect();
    vec![
        ints("nodes_treeids", &trees),
        ints("nodes_nodeids", &nodes),
        ints("nodes_featureids", &[0; 18]),
        names("nodes_modes", &listed),
        floats("nodes_values", &values),
        ints("nodes_truenodeids", &true_ids),
        ints("nodes_falsenodeids", &false_ids),
    ]
}

#[test]
fn every_branch_mode_sets_its_own_bit_of_the_sum() {
    // helper.py:69-80 against 2.0; tree k weighs 2^k when its comparison holds, so x = 1, 2, 3 give 35, 21, 44
    let weights = [1.0, 0.0, 2.0, 0.0, 4.0, 0.0, 8.0, 0.0, 16.0, 0.0, 32.0, 0.0];
    let trees: Vec<i64> = (0..6).flat_map(|tree| [tree; 2]).collect();
    let nodes: Vec<i64> = (0..6).flat_map(|_| [1, 2]).collect();
    let target = entries(&trees, &nodes, &[0; 12], &weights);
    let attribute = regressor(b"SUM", 1, &[six_mode_stumps(), target]);
    assert_words(&attribute, &[1.0, 2.0, 3.0], (1, 1), &[35.0, 21.0, 44.0]);
}

#[test]
fn average_of_three_leaf_trees_divides_the_sum_not_each_leaf() {
    // R3b: sorted order sums 2^24 + 1 + 1 = 2^24 (ties to even), then /3 = 5592405.5 = 0x4AAAAAAB
    assert_words(
        &leaf_trees(b"AVERAGE"),
        &[0.0],
        (1, 1),
        &[word(0x4AAA_AAAB)],
    );
    let words = run(&leaf_trees(b"AVERAGE"), &[0.0], (1, 1));
    assert_ne!(
        words[0],
        word(0x4AAA_AAAD),
        "dividing each leaf gives 0x4AAAAAAD"
    );
}

#[test]
fn sum_of_three_leaf_trees_follows_sorted_tree_order() {
    // array order 9, 5, 2 would give 1 + 1 + 2^24 = 0x4B800001
    assert_words(&leaf_trees(b"SUM"), &[0.0], (1, 1), &[word(0x4B80_0000)]);
    let words = run(&leaf_trees(b"SUM"), &[0.0], (1, 1));
    assert_ne!(words[0], word(0x4B80_0001));
}

#[test]
fn a_nan_feature_takes_the_true_leaf_when_the_node_tracks_missing_values() {
    // helper.py:64-65: NaN follows nodes_missing_value_tracks_true[index] >= 1
    assert_words(&stump(b"BRANCH_LEQ", 1), &[NAN, 3.0], (1, 1), &[1.0, 2.0]);
}

#[test]
fn a_nan_feature_takes_the_false_leaf_when_the_node_does_not_track() {
    assert_words(&stump(b"BRANCH_LEQ", 0), &[NAN, 3.0], (1, 1), &[2.0, 2.0]);
}

#[test]
fn a_nan_feature_goes_false_on_not_equal_unless_the_node_tracks() {
    // helper.py:64-65 reads the flag before the mode, so NaN goes false although NaN != 1.0 in IEEE
    assert_words(&stump(b"BRANCH_NEQ", 0), &[NAN, 3.0], (1, 1), &[2.0, 1.0]);
}

#[test]
fn a_negative_zero_leaf_sums_to_positive_zero_like_the_zeroed_result() {
    // regressor.py:61 starts the result at +0.0 and +0.0 + -0.0 is +0.0
    let mut attribute = stump(b"BRANCH_LEQ", 0);
    without(&mut attribute, "target_weights");
    attribute.push(floats("target_weights", &[-0.0, 2.0]));
    let words = run(&attribute, &[0.0], (1, 1));
    let negative: ConstantLiteral = -0.0;
    assert_eq!(bits(&words), bits(&[0.0]));
    assert_ne!(
        bits(&words),
        bits(&[negative]),
        "negative zero is the altered control"
    );
}
