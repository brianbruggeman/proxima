//! `GRU` lowered by unrolling its steps and evaluated on the CPU backend, on the
//! ONNX node-test tensors of `test_gru_defaults`. Each check goes through the
//! shared `assert_close!`, whose control alters the expectation and must fail.

// the harness asserts on a successful lowering and evaluation, so a failure there is the test failure
#![allow(clippy::expect_used)]

use proxima_onnx::lower::{LowerError, lower_graph};
use proxima_onnx::messages::{AttributeProto, GraphProto, NodeProto, TensorProto, ValueInfoProto};
use proxima_onnx::{decode_numeric_tensor, decode_tensor};
use proxima_tensor::cpu::evaluate_named;
use proxima_tensor::op::ConstantLiteral;

#[macro_use]
#[path = "support/compare.rs"]
mod compare;

type Fixture = (Vec<i64>, Vec<ConstantLiteral>);

macro_rules! node_values {
    ($name:literal, $file:literal) => {{
        let bytes: &[u8] =
            include_bytes!(concat!("fixtures/node_tensors/", $name, ".", $file, ".pb"));
        let tensor = decode_tensor(bytes).expect("fixture is a TensorProto");
        let values = decode_numeric_tensor(&tensor).expect("fixture decodes");
        (tensor.dims.clone(), values)
    }};
}

fn float_tensor<'a>(name: &'a str, fixture: &Fixture) -> TensorProto<'a> {
    TensorProto {
        dims: fixture.0.clone(),
        data_type: 1,
        float_data: fixture.1.clone(),
        name,
        ..TensorProto::default()
    }
}

fn defaults_inputs() -> Vec<(&'static str, Fixture)> {
    vec![
        ("X", node_values!("test_gru_defaults", "input_0")),
        ("W", node_values!("test_gru_defaults", "input_1")),
        ("R", node_values!("test_gru_defaults", "input_2")),
    ]
}

fn node_with<'a>(attribute: Vec<AttributeProto<'a>>) -> NodeProto<'a> {
    NodeProto {
        input: vec!["X", "W", "R"],
        output: vec!["", "Y_h"],
        op_type: "GRU",
        name: "gru",
        attribute,
        ..NodeProto::default()
    }
}

fn hidden_size() -> AttributeProto<'static> {
    AttributeProto {
        name: "hidden_size",
        i: 5,
        ..AttributeProto::default()
    }
}

fn lower_and_run(
    node: NodeProto<'_>,
    inputs: &[(&'static str, Fixture)],
) -> Result<(Vec<ConstantLiteral>, Vec<u64>), LowerError> {
    let graph = GraphProto {
        node: vec![node],
        name: "gru_graph",
        initializer: inputs
            .iter()
            .map(|(name, fixture)| float_tensor(name, fixture))
            .collect(),
        output: vec![ValueInfoProto {
            name: "Y_h",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    };
    let lowered = lower_graph(&graph)?;
    let named: Vec<(&str, &[ConstantLiteral])> = lowered
        .initializers
        .iter()
        .map(|(name, data)| (name.as_str(), data.as_slice()))
        .collect();
    let id = lowered.graph_outputs[0].1;
    let evaluated = evaluate_named(&lowered.program, &[], &named, &[id])
        .expect("the lowered program evaluates on the cpu backend");
    let data = evaluated.get(id).expect("the output is present").0.to_vec();
    Ok((data, lowered.graph_output_shapes[0].1.clone()))
}

fn dims(fixture: &Fixture) -> Vec<u64> {
    fixture.0.iter().map(|&dim| dim as u64).collect()
}

#[test]
fn single_step_hidden_state_matches_the_node_suite_output() {
    let expected = node_values!("test_gru_defaults", "output_0");
    let out =
        lower_and_run(node_with(vec![hidden_size()]), &defaults_inputs()).expect("the node lowers");
    assert_close!("Y_h", out, expected.1.clone(), dims(&expected));
}

#[test]
fn reset_after_recurrence_lowers_and_keeps_the_hidden_shape() {
    let reset_after = AttributeProto {
        name: "linear_before_reset",
        i: 1,
        ..AttributeProto::default()
    };
    let (_, shape) = lower_and_run(
        node_with(vec![hidden_size(), reset_after]),
        &defaults_inputs(),
    )
    .expect("the reset-after node lowers");
    assert_eq!(shape, vec![1, 3, 5]);
}

#[test]
fn reverse_direction_is_refused_by_name() {
    let direction = AttributeProto {
        name: "direction",
        s: b"reverse",
        ..AttributeProto::default()
    };
    let error = lower_and_run(
        node_with(vec![hidden_size(), direction]),
        &defaults_inputs(),
    )
    .expect_err("reverse is not lowered");
    assert!(
        error.to_string().contains("direction \"reverse\""),
        "{error}"
    );
}
