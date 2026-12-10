//! `Squeeze` over a folded `Constant` stays a lower-time constant, so the
//! causal-mask chain `Op(Squeeze(zero), Gather(Shape, Squeeze(axis)))` reaches
//! constant slots (`Slice` bounds here, `Range` in the attention bodies).
//! Expectations are hand-derived literals;
//! each case has a control that alters the expected value.

// the harness asserts on a successful lowering and evaluation, so a failure there is the test failure
#![allow(clippy::expect_used)]

use proxima_onnx::lower::lower_graph;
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

fn table() -> TensorProto<'static> {
    TensorProto {
        dims: vec![6],
        data_type: 1,
        float_data: vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
        name: "table",
        ..TensorProto::default()
    }
}

fn int64_constant(output: &'static str, dims: &[i64], data: &[i64]) -> NodeProto<'static> {
    let value = TensorProto {
        dims: dims.to_vec(),
        data_type: 7,
        int64_data: data.to_vec(),
        name: "value",
        ..TensorProto::default()
    };
    NodeProto {
        output: vec![output],
        op_type: "Constant",
        name: output,
        attribute: vec![AttributeProto {
            name: "value",
            t: Some(value),
            ..AttributeProto::default()
        }],
        ..NodeProto::default()
    }
}

fn plain(
    op_type: &'static str,
    input: &[&'static str],
    output: &'static str,
) -> NodeProto<'static> {
    NodeProto {
        input: input.to_vec(),
        output: vec![output],
        op_type,
        name: output,
        ..NodeProto::default()
    }
}

fn range_graph(gathered_axis: i64) -> GraphProto<'static> {
    GraphProto {
        node: vec![
            plain("Shape", &["x"], "extents"),
            int64_constant("zero", &[1], &[0]),
            int64_constant("axis", &[1], &[gathered_axis]),
            plain("Squeeze", &["zero", "zero"], "zero_scalar"),
            plain("Squeeze", &["axis", "zero"], "axis_scalar"),
            plain("Gather", &["extents", "axis_scalar"], "length"),
            plain("Slice", &["table", "zero_scalar", "length"], "y"),
        ],
        name: "squeeze_slice",
        initializer: vec![cube(), table()],
        output: vec![ValueInfoProto {
            name: "y",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    }
}

fn evaluate(graph: &GraphProto<'static>) -> Vec<ConstantLiteral> {
    let lowered = lower_graph(graph).expect("a range over a squeezed shape gather lowers");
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
fn slice_bounded_by_a_squeezed_shape_gather_cuts_the_first_extent() {
    let data = evaluate(&range_graph(0));

    assert_eq!(data, [10.0, 20.0], "extents [2, 3, 4]: table[0:2]");
    assert_ne!(data, [10.0, 20.0, 30.0], "control: the end is 2, not 3");
}

#[test]
fn slice_bounded_by_a_squeezed_shape_gather_cuts_the_last_extent() {
    let data = evaluate(&range_graph(2));

    assert_eq!(
        data,
        [10.0, 20.0, 30.0, 40.0],
        "extents [2, 3, 4]: table[0:4]"
    );
    assert_ne!(data, [10.0, 20.0], "control: the end is 4, not 2");
}
