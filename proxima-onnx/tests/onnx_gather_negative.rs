//! `Gather` with negative indices: ONNX counts them from the end of the
//! gathered axis (`-1` is the last row). Lowered through
//! [`proxima_onnx::lower::lower_graph`] and evaluated on the CPU backend.
//! Expectations are hand-derived literals; each case has a control that
//! alters the expected value and must fail.

// the harness asserts on a successful lowering and evaluation, so a failure there is the test failure
#![allow(clippy::expect_used)]

use proxima_onnx::lower::lower_graph;
use proxima_onnx::messages::{
    AttributeProto, Dimension, DimensionValue, GraphProto, NodeProto, TensorProto,
    TensorShapeProto, TypeProto, TypeProtoTensor, TypeValue, ValueInfoProto,
};
use proxima_tensor::TensorError;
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

fn index_tensor(values: &[i64]) -> TensorProto<'static> {
    TensorProto {
        dims: vec![values.len() as i64],
        data_type: 7,
        int64_data: values.to_vec(),
        name: "indices",
        ..TensorProto::default()
    }
}

fn gather_graph(axis: i64, data: TensorProto<'static>, indices: &[i64]) -> GraphProto<'static> {
    let attribute = vec![AttributeProto {
        name: "axis",
        i: axis,
        ..AttributeProto::default()
    }];
    let gather = NodeProto {
        input: vec!["x", "indices"],
        output: vec!["y"],
        op_type: "Gather",
        name: "gather_node",
        attribute,
        ..NodeProto::default()
    };
    GraphProto {
        node: vec![gather],
        name: "gather_graph",
        initializer: vec![data, index_tensor(indices)],
        output: vec![ValueInfoProto {
            name: "y",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    }
}

fn gather(
    axis: i64,
    data: TensorProto<'static>,
    indices: &[i64],
) -> (Vec<ConstantLiteral>, Vec<u64>) {
    let graph = gather_graph(axis, data, indices);
    let lowered = lower_graph(&graph).expect("the graph lowers");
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

// test_gather_negative_indices: -1 is the last row of axis 0
#[test]
fn onnx_gather_negative_index_on_axis_zero_counts_from_the_end() {
    let data = float_tensor("x", &[3, 2], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let (actual, shape) = gather(0, data, &[-1, 0]);

    assert_eq!(shape, vec![2, 2]);
    assert_close!("axis 0", actual, [5.0, 6.0, 1.0, 2.0]);
}

// -1 on axis 1 of [2, 3] is the last column of each row
#[test]
fn onnx_gather_negative_index_on_axis_one_counts_from_the_end() {
    let data = float_tensor("x", &[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let (actual, shape) = gather(1, data, &[-1, 1]);

    assert_eq!(shape, vec![2, 2]);
    assert_close!("axis 1", actual, [3.0, 2.0, 6.0, 5.0]);
}

// negative and non-negative indices in one tensor: -2 is 30, -4 is 10
#[test]
fn onnx_gather_mixed_negative_and_positive_indices() {
    let data = float_tensor("x", &[4], &[10.0, 20.0, 30.0, 40.0]);
    let (actual, _) = gather(0, data, &[-2, 1, -4, 3]);

    assert_close!("mixed", actual, [30.0, 20.0, 10.0, 40.0]);
}

fn typed_input(name: &'static str, data_type: i32, length: i64) -> ValueInfoProto<'static> {
    ValueInfoProto {
        name,
        r#type: Some(TypeProto {
            value: Some(TypeValue::Tensor(TypeProtoTensor {
                elem_type: data_type,
                shape: Some(TensorShapeProto {
                    dim: vec![Dimension {
                        value: Some(DimensionValue::Value(length)),
                        denotation: "",
                    }],
                }),
            })),
            denotation: "",
        }),
        doc_string: "",
    }
}

fn node(op_type: &'static str, input: &[&'static str], output: &'static str) -> NodeProto<'static> {
    NodeProto {
        input: input.to_vec(),
        output: vec![output],
        op_type,
        name: op_type,
        ..NodeProto::default()
    }
}

fn output_info(name: &'static str) -> ValueInfoProto<'static> {
    ValueInfoProto {
        name,
        ..ValueInfoProto::default()
    }
}

// lowers `graph`, binds every initializer plus `inputs`, and evaluates its first output
fn run(
    graph: &GraphProto<'static>,
    inputs: &[(&str, &[ConstantLiteral])],
) -> Result<Vec<ConstantLiteral>, TensorError> {
    let lowered = lower_graph(graph).expect("the graph lowers");
    let mut named: Vec<(&str, &[ConstantLiteral])> = lowered
        .initializers
        .iter()
        .map(|(name, data)| (name.as_str(), data.as_slice()))
        .collect();
    named.extend_from_slice(inputs);
    let output = lowered.graph_outputs[0].1;
    let evaluated = evaluate_named(&lowered.program, &[], &named, &[output])?;
    let (values, _shape) = evaluated.get(output).expect("the graph output is present");
    Ok(values.to_vec())
}

// -1 arrives as a runtime int32 graph input read only by Gather: the wrap's
// compare/add/select over it must still evaluate
#[test]
fn onnx_gather_negative_int32_graph_input_read_only_by_gather_evaluates() -> Result<(), TensorError>
{
    let graph = GraphProto {
        node: vec![node("Gather", &["x", "ids"], "y")],
        name: "wrapped_gather",
        initializer: vec![float_tensor("x", &[4], &[10.0, 20.0, 30.0, 40.0])],
        input: vec![typed_input("ids", 6, 2)],
        output: vec![output_info("y")],
        ..GraphProto::default()
    };

    let actual = run(&graph, &[("ids", &[-1.0, 2.0])])?;

    assert_close!("int32 ids", actual, [40.0, 30.0]);
    Ok(())
}

// an int32 input read by Add only is not an index: lowering demotes it to a float leaf
#[test]
fn onnx_int32_graph_input_read_only_by_add_is_arithmetic_on_a_float_leaf() -> Result<(), TensorError>
{
    let graph = GraphProto {
        node: vec![node("Add", &["a", "b"], "y")],
        name: "plain_add",
        input: vec![typed_input("a", 6, 2), typed_input("b", 1, 2)],
        output: vec![output_info("y")],
        ..GraphProto::default()
    };

    let actual = run(&graph, &[("a", &[1.0, 2.0]), ("b", &[10.0, 20.0])])?;

    assert_close!("add", actual, [11.0, 22.0]);
    Ok(())
}

// one int32 input that is both a Gather index and an Add operand: the index
// exemption must not cover the arithmetic read
#[test]
fn onnx_int32_graph_input_feeding_gather_and_add_is_refused() {
    let graph = GraphProto {
        node: vec![
            node("Gather", &["x", "ids"], "y"),
            node("Add", &["ids", "b"], "z"),
        ],
        name: "gather_and_add",
        initializer: vec![float_tensor("x", &[4], &[10.0, 20.0, 30.0, 40.0])],
        input: vec![typed_input("ids", 6, 2), typed_input("b", 1, 2)],
        output: vec![output_info("y"), output_info("z")],
        ..GraphProto::default()
    };

    let refusal = run(&graph, &[("ids", &[-1.0, 2.0]), ("b", &[1.0, 2.0])])
        .expect_err("an index input also read by arithmetic must be refused");

    assert!(
        matches!(refusal, TensorError::NotLowerable { .. }),
        "{refusal}"
    );
}
