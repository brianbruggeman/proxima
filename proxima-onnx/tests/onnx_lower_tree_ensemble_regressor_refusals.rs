//! `TreeEnsembleRegressor` refuses the shapes the reference cannot run or the lowering cannot hold
//! exactly, each by a message naming the shape (`op_tree_ensemble_regressor.py:61`, `:97-99`,
//! `:107-109`).

mod tree_regressor_support;

use tree_regressor_support::{
    FLOAT_ELEMENT, INT32_ELEMENT, INT64_ELEMENT, entries, leaf_trees, r1, refusal, stump, text,
    wide_tensor, without,
};

fn assert_names(message: &str, words: &[&str]) {
    for word in words {
        assert!(message.contains(word), "{word}: {message}");
    }
}

#[test]
fn a_duplicate_tree_node_target_entry_is_refused_by_name() {
    let mut attribute = leaf_trees(b"SUM");
    without(&mut attribute, "target_");
    attribute.extend(entries(&[2, 2], &[0, 0], &[0, 0], &[1.0, 2.0]));
    let message = refusal(&attribute, FLOAT_ELEMENT);
    assert_names(&message, &["duplicate", "tree 2", "node 0", "target 0"]);
}

#[test]
fn an_integer_input_is_refused_naming_its_type() {
    for (element, word) in [(INT64_ELEMENT, "int64"), (INT32_ELEMENT, "int32")] {
        let message = refusal(&stump(b"BRANCH_LEQ", 0), element);
        assert_names(&message, &["TreeEnsembleRegressor", word]);
    }
}

#[test]
fn a_post_transform_other_than_none_is_refused_naming_it() {
    let mut attribute = r1(b"SUM", &[0.5, -1.0]);
    attribute.push(text("post_transform", b"SOFTMAX"));
    let message = refusal(&attribute, FLOAT_ELEMENT);
    assert_names(&message, &["post_transform", "SOFTMAX"]);
}

#[test]
fn an_unknown_aggregate_function_is_refused_naming_it() {
    let message = refusal(&r1(b"BOGUS", &[0.5, -1.0]), FLOAT_ELEMENT);
    assert_names(&message, &["aggregate_function", "BOGUS"]);
}

#[test]
fn a_wide_nodes_values_tensor_is_refused_naming_the_attribute() {
    let mut attribute = r1(b"SUM", &[0.5, -1.0]);
    without(&mut attribute, "nodes_values");
    attribute.push(wide_tensor("nodes_values_as_tensor", 6));
    let message = refusal(&attribute, FLOAT_ELEMENT);
    assert_names(&message, &["nodes_values_as_tensor", "wider"]);
}

#[test]
fn a_leaf_without_a_target_entry_is_refused_by_name() {
    let mut attribute = r1(b"SUM", &[0.5, -1.0]);
    without(&mut attribute, "target_");
    attribute.extend(entries(
        &[7, 7, 7],
        &[1, 2, 2],
        &[0, 0, 1],
        &[1.5, 2.0, 0.25],
    ));
    let message = refusal(&attribute, FLOAT_ELEMENT);
    assert_names(&message, &["tree 3", "no target entry"]);
}

#[test]
fn a_target_id_outside_n_targets_is_refused_by_name() {
    let mut attribute = stump(b"BRANCH_LEQ", 0);
    without(&mut attribute, "target_");
    attribute.extend(entries(&[0, 0], &[1, 2], &[0, 3], &[1.0, 2.0]));
    let message = refusal(&attribute, FLOAT_ELEMENT);
    assert_names(&message, &["target_ids entry 3", "n_targets 1"]);
}
