//! A graph output carries its ONNX shape in `Lowered::graph_output_shapes`:
//! `Flatten`, `Unsqueeze`, `ReduceMean` (keepdims 1 and 0) and a folded
//! `Shape` constant report the logical shape while the evaluated buffer keeps
//! its element order, and no node is added to re-label it. Lowered through
//! [`proxima_onnx::lower::lower_graph`] and evaluated on the CPU backend.
//! Expectations are hand-derived literals; each case has a control that alters
//! the expected value or shape and must fail.

// the harness asserts on a successful lowering and evaluation, so a failure there is the test failure
#![allow(clippy::expect_used)]

use proxima_onnx::lower::lower_graph;
use proxima_onnx::messages::{AttributeProto, GraphProto, NodeProto, TensorProto, ValueInfoProto};
use proxima_tensor::cpu::evaluate_named;
use proxima_tensor::op::ConstantLiteral;

#[macro_use]
#[path = "support/compare.rs"]
mod compare;

fn float_tensor(
    name: &'static str,
    dims: &[i64],
    data: &[ConstantLiteral],
) -> TensorProto<'static> {
    TensorProto {
        dims: dims.to_vec(),
        data_type: 1,
        float_data: data.to_vec(),
        name,
        ..TensorProto::default()
    }
}

fn node(
    op_type: &'static str,
    input: &[&'static str],
    attribute: Vec<AttributeProto<'static>>,
) -> NodeProto<'static> {
    NodeProto {
        input: input.to_vec(),
        output: vec!["y"],
        op_type,
        name: op_type,
        attribute,
        ..NodeProto::default()
    }
}

fn ints_attribute(name: &'static str, values: &[i64]) -> AttributeProto<'static> {
    AttributeProto {
        name,
        ints: values.to_vec(),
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

struct Outcome {
    data: Vec<ConstantLiteral>,
    logical: Vec<u64>,
    physical: Vec<u64>,
    program_len: usize,
}

fn run(nodes: Vec<NodeProto<'static>>, initializer: Vec<TensorProto<'static>>) -> Outcome {
    let graph = GraphProto {
        node: nodes,
        name: "output_shape_graph",
        initializer,
        output: vec![ValueInfoProto {
            name: "y",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    };
    let lowered = lower_graph(&graph).expect("the graph lowers");
    let named: Vec<(&str, &[ConstantLiteral])> = lowered
        .initializers
        .iter()
        .map(|(name, data)| (name.as_str(), data.as_slice()))
        .collect();
    let output = lowered.graph_outputs[0].1;
    let evaluated = evaluate_named(&lowered.program, &[], &named, &[output])
        .expect("the lowered program evaluates on the cpu backend");
    let (data, physical) = evaluated.get(output).expect("the graph output is present");
    assert_eq!(
        lowered.graph_output_shapes.len(),
        1,
        "one shape per graph output"
    );
    let (name, logical) = lowered.graph_output_shapes[0].clone();
    assert_eq!(name, "y", "the shape is keyed by the output name");
    let count: u64 = logical.iter().product();
    assert_eq!(
        count,
        data.len() as u64,
        "logical {logical:?} against evaluated {physical:?}"
    );
    Outcome {
        data: data.to_vec(),
        logical,
        physical: physical.to_vec(),
        program_len: lowered.program.len(),
    }
}

const TWELVE: [ConstantLiteral; 12] = [
    1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
];

fn flatten(axis: i64) -> Outcome {
    run(
        vec![node("Flatten", &["x"], vec![int_attribute("axis", axis)])],
        vec![float_tensor("x", &[2, 3, 2], &TWELVE)],
    )
}

// test_flatten_axis1: [2, 3, 2] -> [2, 6], the trailing two axes merged
#[test]
fn onnx_output_shapes_flatten_axis_one_merges_the_trailing_axes() {
    let outcome = flatten(1);

    assert_eq!(outcome.logical, vec![2, 6]);
    assert_ne!(outcome.logical, vec![2, 3, 2]);
    assert_close!("Flatten axis 1", outcome.data, TWELVE);
}

// the merge is a label: the buffer keeps its physical shape and no node follows the leaf
#[test]
fn onnx_output_shapes_a_merged_output_adds_no_node() {
    let outcome = flatten(1);

    assert_eq!(outcome.physical, vec![2, 3, 2]);
    assert_ne!(outcome.physical, outcome.logical);
    assert_eq!(outcome.program_len, 1);
    assert_ne!(outcome.program_len, 2);
}

// test_flatten_axis2: both groups merge, [6, 2]
#[test]
fn onnx_output_shapes_flatten_axis_two_merges_the_leading_axes() {
    let outcome = flatten(2);

    assert_eq!(outcome.logical, vec![6, 2]);
    assert_ne!(outcome.logical, vec![2, 6]);
    assert_close!("Flatten axis 2", outcome.data, TWELVE);
}

// test_flatten_axis0 and the rank-end form: an empty group is a unit axis
#[test]
fn onnx_output_shapes_flatten_at_either_end_keeps_a_unit_axis() {
    let first = flatten(0);
    let last = flatten(3);

    assert_eq!(first.logical, vec![1, 12]);
    assert_eq!(last.logical, vec![12, 1]);
    assert_ne!(last.logical, first.logical);
    assert_close!("Flatten axis 0", first.data, TWELVE);
    assert_close!("Flatten axis 3", last.data, TWELVE);
}

// test_unsqueeze_two_axes: [2, 2] with axes [0, 2] -> [1, 2, 1, 2]
#[test]
fn onnx_output_shapes_unsqueeze_adds_its_unit_axes() {
    let attribute = vec![ints_attribute("axes", &[0, 2])];
    let outcome = run(
        vec![node("Unsqueeze", &["x"], attribute)],
        vec![float_tensor("x", &[2, 2], &[1.0, 2.0, 3.0, 4.0])],
    );

    assert_eq!(outcome.logical, vec![1, 2, 1, 2]);
    assert_ne!(outcome.logical, vec![2, 2]);
    assert_eq!(outcome.physical, vec![2, 2]);
    assert_eq!(outcome.program_len, 1);
    assert_close!("Unsqueeze", outcome.data, [1.0, 2.0, 3.0, 4.0]);
}

fn reduce_mean(keepdims: i64) -> Outcome {
    let attribute = vec![
        ints_attribute("axes", &[1]),
        int_attribute("keepdims", keepdims),
    ];
    run(
        vec![node("ReduceMean", &["x"], attribute)],
        vec![float_tensor("x", &[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])],
    )
}

// test_reduce_mean_keepdims_example: [2, 3] over axis 1 keeps a unit axis, [2, 1]
#[test]
fn onnx_output_shapes_reduce_keepdims_one_keeps_the_reduced_axis() {
    let outcome = reduce_mean(1);

    assert_eq!(outcome.logical, vec![2, 1]);
    assert_ne!(outcome.logical, vec![2]);
    assert_close!("ReduceMean keepdims 1", outcome.data, [2.0, 5.0]);
}

// test_reduce_mean_do_not_keepdims_example: the same reduction drops it, [2]
#[test]
fn onnx_output_shapes_reduce_keepdims_zero_drops_the_reduced_axis() {
    let outcome = reduce_mean(0);

    assert_eq!(outcome.logical, vec![2]);
    assert_ne!(outcome.logical, vec![2, 1]);
    assert_close!("ReduceMean keepdims 0", outcome.data, [2.0, 5.0]);
}

// a folded Shape chain is materialized at its own shape: [3] holding the extents of x
#[test]
fn onnx_output_shapes_a_folded_constant_output_carries_its_shape() {
    let outcome = run(
        vec![node("Shape", &["x"], Vec::new())],
        vec![float_tensor("x", &[2, 3, 2], &TWELVE)],
    );

    assert_eq!(outcome.logical, vec![3]);
    assert_ne!(outcome.logical, vec![2, 3, 2]);
    assert_close!("Shape", outcome.data, [2.0, 3.0, 2.0]);
}

// two input leaves and the Add itself: a value at its physical shape binds to its own node
#[test]
fn onnx_output_shapes_a_plain_add_output_adds_no_node() {
    let outcome = run(
        vec![node("Add", &["a", "b"], Vec::new())],
        vec![
            float_tensor("a", &[2], &[1.0, 2.0]),
            float_tensor("b", &[2], &[10.0, 20.0]),
        ],
    );

    assert_eq!(outcome.logical, vec![2]);
    assert_eq!(outcome.program_len, 3);
    assert_ne!(outcome.program_len, 4);
    assert_close!("Add", outcome.data, [11.0, 22.0]);
}

fn int64_tensor(name: &'static str, dims: &[i64], data: &[i64]) -> TensorProto<'static> {
    TensorProto {
        dims: dims.to_vec(),
        data_type: 7,
        int64_data: data.to_vec(),
        name,
        ..TensorProto::default()
    }
}

// a rank-0 initializer records an empty shape, so an integer fold over two of them is a scalar
#[test]
fn onnx_output_shapes_a_folded_sum_of_rank_zero_initializers_is_a_scalar() {
    let outcome = run(
        vec![node("Add", &["a", "b"], Vec::new())],
        vec![int64_tensor("a", &[], &[3]), int64_tensor("b", &[], &[4])],
    );

    assert_eq!(outcome.logical, Vec::<u64>::new());
    assert_ne!(outcome.logical, vec![1]);
    assert_close!("Add", outcome.data, [7.0]);
}

// the control: one-element vector initializers keep their [1] shape
#[test]
fn onnx_output_shapes_a_folded_sum_of_one_element_vectors_stays_a_vector() {
    let outcome = run(
        vec![node("Add", &["a", "b"], Vec::new())],
        vec![int64_tensor("a", &[1], &[3]), int64_tensor("b", &[1], &[4])],
    );

    assert_eq!(outcome.logical, vec![1]);
    assert_ne!(outcome.logical, Vec::<u64>::new());
    assert_close!("Add", outcome.data, [7.0]);
}
