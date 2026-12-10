//! `ScatterElements` and `ScatterND` lowered onto the scatter reduce and evaluated on
//! the CPU backend. Expectations are hand-derived literals or the decoded ONNX node
//! tests; each value check carries an altered-expected control (see `assert_close!`).

// the harness asserts on a successful lowering and evaluation, so a failure there is the test failure
#![allow(clippy::expect_used)]

use proxima_onnx::lower::lower_graph;
use proxima_onnx::messages::{AttributeProto, GraphProto, NodeProto, TensorProto, ValueInfoProto};
use proxima_onnx::{decode_numeric_tensor, decode_tensor};
use proxima_tensor::cpu::evaluate_named;
use proxima_tensor::op::ConstantLiteral;

#[macro_use]
#[path = "support/compare.rs"]
mod compare;

type Fixture = (Vec<i64>, Vec<ConstantLiteral>);

fn float_tensor(name: &'static str, fixture: &Fixture) -> TensorProto<'static> {
    TensorProto {
        dims: fixture.0.clone(),
        data_type: 1,
        float_data: fixture.1.clone(),
        name,
        ..TensorProto::default()
    }
}

fn index_tensor(fixture: &Fixture) -> TensorProto<'static> {
    TensorProto {
        dims: fixture.0.clone(),
        data_type: 7,
        int64_data: fixture.1.iter().map(|&value| value as i64).collect(),
        name: "indices",
        ..TensorProto::default()
    }
}

fn counting(count: u8) -> Vec<ConstantLiteral> {
    (1..=count).map(ConstantLiteral::from).collect()
}

fn attributes(axis: Option<i64>, reduction: &'static str) -> Vec<AttributeProto<'static>> {
    let mut found = Vec::new();
    if let Some(value) = axis {
        found.push(AttributeProto {
            name: "axis",
            i: value,
            ..AttributeProto::default()
        });
    }
    found.push(AttributeProto {
        name: "reduction",
        s: reduction.as_bytes(),
        ..AttributeProto::default()
    });
    found
}

struct Case {
    op_type: &'static str,
    attribute: Vec<AttributeProto<'static>>,
    data: Fixture,
    indices: Fixture,
    updates: Fixture,
}

fn graph(case: &Case) -> GraphProto<'static> {
    let node = NodeProto {
        input: vec!["data", "indices", "updates"],
        output: vec!["y"],
        op_type: case.op_type,
        name: "scatter_node",
        attribute: case.attribute.clone(),
        ..NodeProto::default()
    };
    GraphProto {
        node: vec![node],
        name: "scatter_graph",
        initializer: vec![
            float_tensor("data", &case.data),
            index_tensor(&case.indices),
            float_tensor("updates", &case.updates),
        ],
        output: vec![ValueInfoProto {
            name: "y",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    }
}

fn run(case: &Case) -> (Vec<ConstantLiteral>, Vec<u64>) {
    let lowered = lower_graph(&graph(case)).expect("the graph lowers");
    let named: Vec<(&str, &[ConstantLiteral])> = lowered
        .initializers
        .iter()
        .map(|(name, data)| (name.as_str(), data.as_slice()))
        .collect();
    let output = lowered.graph_outputs[0].1;
    let evaluated = evaluate_named(&lowered.program, &[], &named, &[output])
        .expect("the lowered program evaluates on the cpu backend");
    let (values, shape) = evaluated.get(output).expect("the graph output is present");
    (values.to_vec(), shape.to_vec())
}

fn rows_case(reduction: &'static str) -> Case {
    Case {
        op_type: "ScatterElements",
        attribute: attributes(Some(1), reduction),
        data: (vec![3, 3], counting(9)),
        indices: (vec![3, 2], vec![0.0, -1.0, 1.0, 2.0, -2.0, 0.0]),
        updates: (vec![3, 2], vec![10.0, 20.0, 3.0, 40.0, 50.0, 60.0]),
    }
}

// row 0 writes column 0 and, by -1, column 2; row 2 writes column 1 by -2 and column 0
#[test]
fn scatter_elements_without_reduction_overwrites_with_negative_index_wrapped() {
    let (values, shape) = run(&rows_case("none"));

    assert_eq!(shape, vec![3, 3]);
    assert_close!(
        "none",
        values,
        [10.0, 2.0, 20.0, 4.0, 3.0, 40.0, 60.0, 50.0, 9.0]
    );
}

#[test]
fn scatter_elements_add_reduction_sums_updates_into_data() {
    let (values, _) = run(&rows_case("add"));

    assert_close!(
        "add",
        values,
        [11.0, 2.0, 23.0, 4.0, 8.0, 46.0, 67.0, 58.0, 9.0]
    );
}

// the update 3 loses to data 5 at row 1 column 1
#[test]
fn scatter_elements_max_reduction_keeps_the_larger_of_data_and_update() {
    let (values, _) = run(&rows_case("max"));

    assert_close!(
        "max",
        values,
        [10.0, 2.0, 20.0, 4.0, 5.0, 40.0, 60.0, 50.0, 9.0]
    );
}

macro_rules! node_values {
    ($name:literal, $file:literal) => {{
        let bytes: &[u8] =
            include_bytes!(concat!("fixtures/node_tensors/", $name, ".", $file, ".pb"));
        let tensor = decode_tensor(bytes).expect("fixture is a TensorProto");
        let values = decode_numeric_tensor(&tensor).expect("fixture decodes");
        (tensor.dims.clone(), values)
    }};
}

// test_scatter_elements_with_duplicate_indices: 2 + 1.1 + 2.1 lands on one cell
#[test]
fn scatter_elements_duplicate_indices_accumulate_under_add() {
    let case = Case {
        op_type: "ScatterElements",
        attribute: attributes(Some(1), "add"),
        data: node_values!("test_scatter_elements_with_duplicate_indices", "input_0"),
        indices: node_values!("test_scatter_elements_with_duplicate_indices", "input_1"),
        updates: node_values!("test_scatter_elements_with_duplicate_indices", "input_2"),
    };
    let expected = node_values!("test_scatter_elements_with_duplicate_indices", "output_0");
    let (values, shape) = run(&case);

    assert_eq!(shape, vec![1, 5]);
    assert_close!("duplicates", values, expected.1);
}

#[test]
fn scatter_elements_unknown_reduction_is_refused_by_name() {
    let case = rows_case("xor");
    let error = lower_graph(&graph(&case)).expect_err("an unknown reduction is refused");

    assert!(error.to_string().contains("xor"), "{error}");
}

#[test]
fn scatter_elements_updates_shape_disagreeing_with_indices_is_refused() {
    let mut case = rows_case("none");
    case.updates = (vec![3, 1], vec![10.0, 3.0, 50.0]);
    let error = lower_graph(&graph(&case)).expect_err("a shape disagreement is refused");

    assert!(error.to_string().contains("[3, 1]"), "{error}");
}

fn nd_case(reduction: &'static str) -> Case {
    Case {
        op_type: "ScatterND",
        attribute: attributes(None, reduction),
        data: (vec![4, 3], counting(12)),
        indices: (vec![2, 1], vec![1.0, 3.0]),
        updates: (vec![2, 3], vec![100.0, 200.0, 300.0, 400.0, 500.0, 600.0]),
    }
}

// rows 1 and 3 of [4, 3] are replaced whole
#[test]
fn scatter_nd_writes_two_rows_of_a_matrix() {
    let (values, shape) = run(&nd_case("none"));

    assert_eq!(shape, vec![4, 3]);
    assert_close!(
        "rows",
        values,
        [
            1.0, 2.0, 3.0, 100.0, 200.0, 300.0, 7.0, 8.0, 9.0, 400.0, 500.0, 600.0
        ]
    );
}

// test_scatternd_multiply
#[test]
fn scatter_nd_multiply_reduction_matches_the_node_test() {
    let case = Case {
        op_type: "ScatterND",
        attribute: attributes(None, "mul"),
        data: node_values!("test_scatternd_multiply", "input_0"),
        indices: node_values!("test_scatternd_multiply", "input_1"),
        updates: node_values!("test_scatternd_multiply", "input_2"),
    };
    let expected = node_values!("test_scatternd_multiply", "output_0");
    let (values, shape) = run(&case);

    let expected_shape: Vec<u64> = expected.0.iter().map(|&dim| dim as u64).collect();
    assert_eq!(shape, expected_shape);
    assert_close!("multiply", values, expected.1);
}
