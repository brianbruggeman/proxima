//! `Range` over lower-time integer bounds folds to a constant array even
//! when a live tensor reads it, so no integer-typed live node reaches the
//! f32 evaluator. Expectations are hand-derived literals; each case has a
//! control that alters the expected value.

// the harness asserts on a successful lowering and evaluation, so a failure there is the test failure
#![allow(clippy::expect_used)]

use proxima_onnx::lower::lower_graph;
use proxima_onnx::messages::{AttributeProto, GraphProto, NodeProto, TensorProto, ValueInfoProto};
use proxima_tensor::cpu::evaluate_named;
use proxima_tensor::op::ConstantLiteral;

fn int64_constant(output: &'static str, value: i64) -> NodeProto<'static> {
    let tensor = TensorProto {
        dims: vec![],
        data_type: 7,
        int64_data: vec![value],
        name: "value",
        ..TensorProto::default()
    };
    NodeProto {
        output: vec![output],
        op_type: "Constant",
        name: output,
        attribute: vec![AttributeProto {
            name: "value",
            t: Some(tensor),
            ..AttributeProto::default()
        }],
        ..NodeProto::default()
    }
}

fn offsets() -> TensorProto<'static> {
    TensorProto {
        dims: vec![3],
        data_type: 1,
        float_data: vec![10.0, 20.0, 30.0],
        name: "offsets",
        ..TensorProto::default()
    }
}

fn node(op_type: &'static str, input: &[&'static str], output: &'static str) -> NodeProto<'static> {
    NodeProto {
        input: input.to_vec(),
        output: vec![output],
        op_type,
        name: output,
        ..NodeProto::default()
    }
}

fn evaluate(limit: i64) -> Vec<ConstantLiteral> {
    let graph = GraphProto {
        node: vec![
            int64_constant("start", 0),
            int64_constant("limit", limit),
            int64_constant("step", 1),
            node("Range", &["start", "limit", "step"], "steps"),
            node("Add", &["steps", "offsets"], "y"),
        ],
        name: "range_live_read",
        initializer: vec![offsets()],
        output: vec![ValueInfoProto {
            name: "y",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    };
    let lowered = lower_graph(&graph).expect("a folded range read as data lowers");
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
fn a_range_read_as_data_adds_its_steps_to_a_live_tensor() {
    let data = evaluate(3);

    assert_eq!(data, [10.0, 21.0, 32.0], "Range(0, 3, 1) + [10, 20, 30]");
    assert_ne!(data, [10.0, 20.0, 30.0], "control: the steps are applied");
}
