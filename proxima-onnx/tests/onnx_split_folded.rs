//! `Split` over a folded array (a `Shape` output) stays a lower-time
//! constant, so a `Concat` of its pieces reaches `Expand`-style constant
//! slots. Expectations are hand-derived literals; each case has a control that
//! alters the expected value.

// the harness asserts on a successful lowering and evaluation, so a failure there is the test failure
#![allow(clippy::expect_used)]

use proxima_onnx::lower::{lower_graph, lower_time_inputs};
use proxima_onnx::messages::{AttributeProto, GraphProto, NodeProto, TensorProto, ValueInfoProto};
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

fn axis_attribute(value: i64) -> Vec<AttributeProto<'static>> {
    vec![AttributeProto {
        name: "axis",
        i: value,
        ..AttributeProto::default()
    }]
}

fn split_graph(picks: Vec<&'static str>) -> GraphProto<'static> {
    let shape = NodeProto {
        input: vec!["x"],
        output: vec!["extents"],
        op_type: "Shape",
        name: "shape_node",
        ..NodeProto::default()
    };
    let split = NodeProto {
        input: vec!["extents"],
        output: vec!["p0", "p1", "p2"],
        op_type: "Split",
        name: "split_node",
        attribute: axis_attribute(0),
        ..NodeProto::default()
    };
    let concat = NodeProto {
        input: picks,
        output: vec!["y"],
        op_type: "Concat",
        name: "concat_node",
        attribute: axis_attribute(0),
        ..NodeProto::default()
    };
    GraphProto {
        node: vec![shape, split, concat],
        name: "split_folded",
        initializer: vec![cube()],
        output: vec![ValueInfoProto {
            name: "y",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    }
}

fn evaluate(picks: Vec<&'static str>) -> Vec<ConstantLiteral> {
    let lowered = lower_graph(&split_graph(picks)).expect("a split of a folded shape lowers");
    let named: Vec<(&str, &[ConstantLiteral])> = lowered
        .initializers
        .iter()
        .map(|(name, data)| (name.as_str(), data.as_slice()))
        .collect();
    let output = lowered.graph_outputs[0].1;
    let evaluated =
        evaluate_named(&lowered.program, &[], &named, &[output]).expect("the program evaluates");
    let (data, _) = evaluated.get(output).expect("the graph output is present");
    data.to_vec()
}

#[test]
fn concat_of_split_pieces_of_a_shape_folds_to_the_picked_extents() {
    let data = evaluate(vec!["p2", "p0"]);

    assert_eq!(data, [4.0, 2.0], "extents [2, 3, 4]: p2 is 4, p0 is 2");
    assert_ne!(data, [2.0, 4.0], "control: pieces keep their order");
}

#[test]
fn a_split_piece_keeps_its_position_in_the_shape() {
    let data = evaluate(vec!["p1", "p1"]);

    assert_eq!(data, [3.0, 3.0], "extents [2, 3, 4]: p1 is 3");
    assert_ne!(data, [2.0, 2.0], "control: p1 is not the first extent");
}

fn size_graph(reshape_by_split: bool) -> GraphProto<'static> {
    let split = NodeProto {
        input: vec!["size"],
        output: vec!["p0", "p1"],
        op_type: "Split",
        name: "split_node",
        ..NodeProto::default()
    };
    let shape_source = if reshape_by_split { "p1" } else { "x" };
    let reshape = NodeProto {
        input: vec!["x", shape_source],
        output: vec!["r"],
        op_type: "Reshape",
        name: "reshape_node",
        ..NodeProto::default()
    };
    let live_read = NodeProto {
        input: vec!["size", "size"],
        output: vec!["twice"],
        op_type: "Mul",
        name: "mul_node",
        ..NodeProto::default()
    };
    GraphProto {
        node: vec![split, reshape, live_read],
        name: "size_graph",
        initializer: vec![cube()],
        input: vec![ValueInfoProto {
            name: "size",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    }
}

#[test]
fn an_input_split_into_a_reshape_slot_is_pinned_even_when_also_read_as_data() {
    let pinned = lower_time_inputs(&size_graph(true));
    let unrelated = lower_time_inputs(&size_graph(false));

    assert!(pinned.contains("size"), "pinned: {pinned:?}");
    assert!(
        !unrelated.contains("size"),
        "control: a split that reaches no slot pins nothing: {unrelated:?}"
    );
}
