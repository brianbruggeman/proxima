//! `LSTM` lowered by unrolling its steps and evaluated on the CPU backend, on the
//! ONNX node-test tensors of `test_lstm_with_peepholes`, the row that uses every
//! optional input. Each check goes through the shared `assert_close!`, whose
//! control alters the expectation and must fail.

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

const INT32_DATA_TYPE: i32 = 6;

type Fixture = (Vec<i64>, Vec<ConstantLiteral>, i32);

macro_rules! node_values {
    ($name:literal, $file:literal) => {{
        let bytes: &[u8] =
            include_bytes!(concat!("fixtures/node_tensors/", $name, ".", $file, ".pb"));
        let tensor = decode_tensor(bytes).expect("fixture is a TensorProto");
        let values = decode_numeric_tensor(&tensor).expect("fixture decodes");
        (tensor.dims.clone(), values, tensor.data_type)
    }};
}

fn tensor_of<'a>(name: &'a str, fixture: &Fixture) -> TensorProto<'a> {
    let integer = fixture.2 == INT32_DATA_TYPE;
    TensorProto {
        dims: fixture.0.clone(),
        data_type: fixture.2,
        float_data: if integer {
            Vec::new()
        } else {
            fixture.1.clone()
        },
        int32_data: if integer {
            fixture.1.iter().map(|&value| value as i32).collect()
        } else {
            Vec::new()
        },
        name,
        ..TensorProto::default()
    }
}

fn peephole_inputs() -> Vec<(&'static str, Fixture)> {
    vec![
        ("X", node_values!("test_lstm_with_peepholes", "input_0")),
        ("W", node_values!("test_lstm_with_peepholes", "input_1")),
        ("R", node_values!("test_lstm_with_peepholes", "input_2")),
        ("B", node_values!("test_lstm_with_peepholes", "input_3")),
        ("lens", node_values!("test_lstm_with_peepholes", "input_4")),
        ("H0", node_values!("test_lstm_with_peepholes", "input_5")),
        ("C0", node_values!("test_lstm_with_peepholes", "input_6")),
        ("P", node_values!("test_lstm_with_peepholes", "input_7")),
    ]
}

fn peephole_node<'a>(attribute: Vec<AttributeProto<'a>>) -> NodeProto<'a> {
    NodeProto {
        input: vec!["X", "W", "R", "B", "lens", "H0", "C0", "P"],
        output: vec!["", "Y_h", "Y_c"],
        op_type: "LSTM",
        name: "lstm",
        attribute,
        ..NodeProto::default()
    }
}

fn hidden_size() -> AttributeProto<'static> {
    AttributeProto {
        name: "hidden_size",
        i: 3,
        ..AttributeProto::default()
    }
}

fn lower_and_run(
    node: NodeProto<'_>,
    inputs: &[(&'static str, Fixture)],
    output: &'static str,
) -> Result<(Vec<ConstantLiteral>, Vec<u64>), LowerError> {
    let graph = GraphProto {
        node: vec![node],
        name: "lstm_graph",
        initializer: inputs
            .iter()
            .map(|(name, fixture)| tensor_of(name, fixture))
            .collect(),
        output: vec![ValueInfoProto {
            name: output,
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
fn peephole_hidden_state_matches_the_node_suite_output() {
    let expected = node_values!("test_lstm_with_peepholes", "output_0");
    let out = lower_and_run(
        peephole_node(vec![hidden_size()]),
        &peephole_inputs(),
        "Y_h",
    )
    .expect("the node lowers");
    assert_close!("Y_h", out, expected.1.clone(), dims(&expected));
}

#[test]
fn cell_state_output_has_the_hidden_state_shape() {
    let expected = node_values!("test_lstm_with_peepholes", "output_0");
    let (_, shape) = lower_and_run(
        peephole_node(vec![hidden_size()]),
        &peephole_inputs(),
        "Y_c",
    )
    .expect("the node lowers");
    assert_eq!(shape, dims(&expected));
}

#[test]
fn input_forget_is_refused_by_name() {
    let input_forget = AttributeProto {
        name: "input_forget",
        i: 1,
        ..AttributeProto::default()
    };
    let error = lower_and_run(
        peephole_node(vec![hidden_size(), input_forget]),
        &peephole_inputs(),
        "Y_h",
    )
    .expect_err("input_forget is not lowered");
    assert!(error.to_string().contains("input_forget"), "{error}");
}
