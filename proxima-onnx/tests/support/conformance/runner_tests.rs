#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::BTreeMap;
use std::fs;

use proxima_onnx::lower::lower_graph;
use proxima_onnx::messages::AttributeProto;
use proxima_onnx::{GraphProto, Lowered, NodeProto, TensorProto, ValueInfoProto, decode_tensor};
use proxima_tensor::cpu::evaluate_named;
use proxima_tensor::op::ConstantLiteral;

use super::graph_lowering::{has_symbolic_dim, pin_symbolic_dims};
use super::outcome_types::{Outcome, Stage, error, guarded, panicked};
use super::output_comparison::compare_outputs;
use super::suite_walk::{run_node_test, run_suite};
use super::test_fixtures::{
    BOOL_ELEM_TYPE, LESS_MASK, SHAPE, comparison_model_bytes, left, model_bytes, model_bytes_with,
    right, sum, symbolic_input, tensor_bytes, write_bool_test_dir, write_test_dir,
    write_test_dir_with_output_dims,
};

const FLOAT_DATA_TYPE: i32 = 1;

#[test]
fn a_symbolic_dimension_takes_the_extent_of_its_data_set_tensor() {
    let data = TensorProto {
        dims: vec![4],
        float_data: vec![0.5, 1.5, 2.5, 3.5],
        ..TensorProto::default()
    };
    let mut extents = BTreeMap::new();

    pin_symbolic_dims(&symbolic_input("x1", "N"), &data, &mut extents);

    assert_eq!(extents.get("N"), Some(&4));
    assert_ne!(extents.get("N"), Some(&5));
    assert!(has_symbolic_dim(&GraphProto {
        input: vec![symbolic_input("x1", "N")],
        ..GraphProto::default()
    }));
}

#[test]
fn an_add_model_with_its_real_tensor_files_passes() {
    let dir = write_test_dir(
        &model_bytes("Add", &["x", "y"]),
        &[left(), right()],
        &[sum()],
    );

    assert_eq!(run_node_test(dir.path()), Outcome::Pass);
}

#[test]
fn a_wrong_expected_output_reports_the_first_mismatching_index() {
    let mut wrong = sum();
    wrong.float_data[4] = 9.0;
    let dir = write_test_dir(
        &model_bytes("Add", &["x", "y"]),
        &[left(), right()],
        &[wrong],
    );

    assert_eq!(
        run_node_test(dir.path()),
        Outcome::Fail {
            output: 0,
            index: 4,
            got: "4".to_owned(),
            want: "9".to_owned()
        }
    );
}

#[test]
fn matching_values_with_a_different_expected_shape_fail_on_shape() {
    let dir = write_test_dir_with_output_dims(
        &model_bytes("Add", &["x", "y"]),
        &[left(), right()],
        &[sum()],
        &[3, 2],
    );

    assert_eq!(
        run_node_test(dir.path()),
        Outcome::ShapeFail {
            output: 0,
            got: vec![2, 3],
            want: vec![3, 2]
        }
    );
}

#[test]
fn a_panic_renders_as_a_panic_line_never_an_ordinary_error() {
    let outcome = panicked(Stage::Evaluate, "index out of bounds".to_owned());

    assert_eq!(
        outcome.to_string(),
        "error stage=evaluate panic=index out of bounds"
    );
}

#[test]
fn a_guarded_panic_carries_its_message() {
    let result = guarded(|| -> u8 { panic!("boom") });

    assert_eq!(result, Err("boom".to_owned()));
}

#[test]
fn an_op_lower_graph_lacks_is_unsupported_with_its_op_type() {
    let dir = write_test_dir(&model_bytes("InventedOpAlpha", &["x"]), &[left()], &[sum()]);

    assert_eq!(
        run_node_test(dir.path()),
        Outcome::Unsupported {
            op_type: "InventedOpAlpha".to_owned()
        }
    );
}

#[test]
fn a_directory_without_a_model_is_a_read_error() {
    let dir = tempfile::tempdir().expect("tempdir");

    let outcome = run_node_test(dir.path());

    assert!(matches!(
        outcome,
        Outcome::Error {
            stage: Stage::Read,
            ..
        }
    ));
}

#[test]
fn run_suite_names_each_test_directory_and_its_outcome() {
    let suite = tempfile::tempdir().expect("tempdir");
    let passing = write_test_dir(
        &model_bytes("Add", &["x", "y"]),
        &[left(), right()],
        &[sum()],
    );
    fs::rename(passing.path(), suite.path().join("test_add")).expect("move test dir");
    let unsupported = write_test_dir(&model_bytes("InventedOpAlpha", &["x"]), &[left()], &[sum()]);
    fs::rename(unsupported.path(), suite.path().join("test_sin")).expect("move test dir");

    let results = run_suite(suite.path()).expect("suite");

    let names = results
        .iter()
        .map(|(name, _)| name.as_str())
        .collect::<Vec<_>>();
    assert_eq!(names, ["test_add", "test_sin"]);
    assert_eq!(results[0].1, Outcome::Pass);
}

// Flatten axis 0 of [2, 3]: the evaluated buffer keeps its [2, 3] label, the ONNX shape is [1, 6]
#[test]
fn a_flatten_output_is_checked_against_its_onnx_shape() {
    let axis = AttributeProto {
        name: "axis",
        i: 0,
        ..AttributeProto::default()
    };
    let model = model_bytes_with("Flatten", &["x"], vec![axis]);
    let passing = write_test_dir_with_output_dims(&model, &[left()], &[left()], &[1, 6]);
    let altered = write_test_dir_with_output_dims(&model, &[left()], &[left()], &SHAPE);

    assert_eq!(run_node_test(passing.path()), Outcome::Pass);
    assert_eq!(
        run_node_test(altered.path()),
        Outcome::ShapeFail {
            output: 0,
            got: vec![1, 6],
            want: vec![2, 3]
        }
    );
}

#[test]
fn a_less_graph_with_a_bool_output_compares_exactly() {
    let model = comparison_model_bytes("Less", BOOL_ELEM_TYPE);
    let passing = write_bool_test_dir(&model, &LESS_MASK, BOOL_ELEM_TYPE as u8);
    let mut altered_mask = LESS_MASK;
    altered_mask[3] = true;
    let altered = write_bool_test_dir(&model, &altered_mask, BOOL_ELEM_TYPE as u8);

    assert_eq!(run_node_test(passing.path()), Outcome::Pass);
    assert_eq!(
        run_node_test(altered.path()),
        Outcome::Fail {
            output: 0,
            index: 3,
            got: "0".to_owned(),
            want: "1".to_owned()
        }
    );
}

#[test]
fn an_output_whose_element_type_has_no_format_is_refused_by_name_at_lowering() {
    let model = comparison_model_bytes("Less", 8);
    let dir = write_bool_test_dir(&model, &LESS_MASK, BOOL_ELEM_TYPE as u8);

    let outcome = run_node_test(dir.path());

    assert!(
        matches!(
            &outcome,
            Outcome::Error { stage: Stage::Lower, message } if message.contains("element type 8")
        ),
        "{outcome:?}"
    );
}

fn add_lowered() -> Lowered {
    let leaf = |name: &'static str, data: &[ConstantLiteral]| TensorProto {
        dims: SHAPE.to_vec(),
        data_type: FLOAT_DATA_TYPE,
        float_data: data.to_vec(),
        name,
        ..TensorProto::default()
    };
    let node = NodeProto {
        input: vec!["x", "y"],
        output: vec!["sum"],
        name: "add_node",
        op_type: "Add",
        ..NodeProto::default()
    };
    let graph = GraphProto {
        node: vec![node],
        name: "add_graph",
        initializer: vec![
            leaf("x", &left().float_data),
            leaf("y", &right().float_data),
        ],
        output: vec![ValueInfoProto {
            name: "sum",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    };
    lower_graph(&graph).expect("the add graph lowers")
}

fn compare_add(lowered: &Lowered) -> Outcome {
    let named = lowered
        .initializers
        .iter()
        .map(|(name, data)| (name.as_str(), data.as_slice()))
        .collect::<Vec<_>>();
    let nodes = lowered
        .graph_outputs
        .iter()
        .map(|(_, node)| *node)
        .collect::<Vec<_>>();
    let evaluated =
        evaluate_named(&lowered.program, &[], &named, &nodes).expect("the add graph evaluates");
    let bytes = tensor_bytes(&SHAPE, &sum());
    let wants = [decode_tensor(&bytes).expect("the expected tensor decodes")];
    compare_outputs(lowered, &evaluated, &wants)
}

#[test]
fn a_logical_shape_with_another_element_count_than_the_buffer_is_a_compare_error() {
    let mut lowered = add_lowered();
    assert_eq!(compare_add(&lowered), Outcome::Pass);

    lowered.graph_output_shapes[0].1 = vec![4];

    assert_eq!(
        compare_add(&lowered),
        error(
            Stage::Compare,
            "output sum logical shape [4] holds 4 elements, evaluated shape [2, 3] holds 6"
        )
    );
}

#[test]
fn an_output_without_a_graph_output_shapes_entry_is_a_compare_error() {
    let mut lowered = add_lowered();
    assert_eq!(compare_add(&lowered), Outcome::Pass);

    lowered.graph_output_shapes.clear();

    assert_eq!(
        compare_add(&lowered),
        error(
            Stage::Compare,
            "output sum has no graph_output_shapes entry"
        )
    );
}
