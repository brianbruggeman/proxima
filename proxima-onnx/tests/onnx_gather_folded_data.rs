//! `Gather` over a folded array (a `Shape` output): with live indices the
//! array is materialized and the runtime gather runs; with folded indices
//! the gather stays lower-time only. Expectations are hand-derived literals;
//! each case has a control that alters the expected value.

// the harness asserts on a successful lowering and evaluation, so a failure there is the test failure
#![allow(clippy::expect_used)]

use proxima_onnx::lower::lower_graph;
use proxima_onnx::messages::{
    Dimension, DimensionValue, GraphProto, NodeProto, TensorProto, TensorShapeProto, TypeProto,
    TypeProtoTensor, TypeValue, ValueInfoProto,
};
use proxima_tensor::cpu::evaluate_named;
use proxima_tensor::op::ConstantLiteral;

fn cube() -> TensorProto<'static> {
    TensorProto {
        dims: vec![2, 3, 4],
        data_type: 1,
        float_data: vec![0.0; 24],
        name: "x",
        ..TensorProto::default()
    }
}

fn shape_node() -> NodeProto<'static> {
    NodeProto {
        input: vec!["x"],
        output: vec!["extents"],
        op_type: "Shape",
        name: "shape_node",
        ..NodeProto::default()
    }
}

fn gather_node() -> NodeProto<'static> {
    NodeProto {
        input: vec!["extents", "ids"],
        output: vec!["y"],
        op_type: "Gather",
        name: "gather_node",
        ..NodeProto::default()
    }
}

fn graph_output() -> Vec<ValueInfoProto<'static>> {
    vec![ValueInfoProto {
        name: "y",
        ..ValueInfoProto::default()
    }]
}

fn index_input(length: i64) -> ValueInfoProto<'static> {
    ValueInfoProto {
        name: "ids",
        r#type: Some(TypeProto {
            value: Some(TypeValue::Tensor(TypeProtoTensor {
                elem_type: 7,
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

#[test]
fn a_shape_gathered_by_a_graph_input_index_runs_at_runtime() {
    let graph = GraphProto {
        node: vec![shape_node(), gather_node()],
        name: "shape_gather_live",
        initializer: vec![cube()],
        input: vec![index_input(2)],
        output: graph_output(),
        ..GraphProto::default()
    };

    let lowered = lower_graph(&graph).expect("a folded shape gathered by live indices lowers");
    let mut named: Vec<(&str, &[ConstantLiteral])> = lowered
        .initializers
        .iter()
        .map(|(name, data)| (name.as_str(), data.as_slice()))
        .collect();
    named.push(("ids", &[2.0, 0.0]));
    let output = lowered.graph_outputs[0].1;
    let evaluated =
        evaluate_named(&lowered.program, &[], &named, &[output]).expect("the program evaluates");
    let (data, shape) = evaluated.get(output).expect("the graph output is present");

    assert_eq!(shape, &[2]);
    assert_eq!(data, &[4.0, 2.0], "extents [2, 3, 4] at [2, 0]");
    assert_ne!(data, &[2.0, 4.0], "control: the indices pick back to front");
}

#[test]
fn a_shape_gathered_by_folded_indices_binds_no_extents_leaf() {
    let ids = TensorProto {
        dims: vec![2],
        data_type: 7,
        int64_data: vec![2, 0],
        name: "ids",
        ..TensorProto::default()
    };
    let graph = GraphProto {
        node: vec![shape_node(), gather_node()],
        name: "shape_gather_folded",
        initializer: vec![cube(), ids],
        output: graph_output(),
        ..GraphProto::default()
    };

    let lowered = lower_graph(&graph).expect("a folded shape gathered by folded indices lowers");
    let names: Vec<&str> = lowered
        .initializers
        .iter()
        .map(|(name, _)| name.as_str())
        .collect();
    let (_, data) = lowered
        .initializers
        .iter()
        .find(|(name, _)| name == "y")
        .expect("the folded output is bound as an initializer");

    assert!(!names.contains(&"extents"), "leaves: {names:?}");
    assert_eq!(data, &[4.0, 2.0]);
    assert_ne!(data, &[2.0, 4.0], "control: the fold keeps index order");
}
