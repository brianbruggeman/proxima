//! `BatchNormalization` in training mode lowered through its batch-reduction body and
//! evaluated on the CPU backend, on the ONNX node-test tensors of
//! `test_batchnorm_example_training_mode`. Each check goes through the shared
//! `assert_close!`, whose control alters the expectation and must fail.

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

fn dims(fixture: &Fixture) -> Vec<u64> {
    fixture.0.iter().map(|&dim| dim as u64).collect()
}

fn example_inputs() -> Vec<(&'static str, Fixture)> {
    vec![
        (
            "x",
            node_values!("test_batchnorm_example_training_mode", "input_0"),
        ),
        (
            "s",
            node_values!("test_batchnorm_example_training_mode", "input_1"),
        ),
        (
            "bias",
            node_values!("test_batchnorm_example_training_mode", "input_2"),
        ),
        (
            "mean",
            node_values!("test_batchnorm_example_training_mode", "input_3"),
        ),
        (
            "var",
            node_values!("test_batchnorm_example_training_mode", "input_4"),
        ),
    ]
}

fn training_node<'a>(outputs: Vec<&'a str>) -> NodeProto<'a> {
    NodeProto {
        input: vec!["x", "s", "bias", "mean", "var"],
        output: outputs,
        op_type: "BatchNormalization",
        name: "batch_norm",
        attribute: vec![AttributeProto {
            name: "training_mode",
            i: 1,
            ..AttributeProto::default()
        }],
        ..NodeProto::default()
    }
}

fn lower_and_run(
    node: NodeProto<'_>,
    inputs: &[(&'static str, Fixture)],
) -> Vec<(Vec<ConstantLiteral>, Vec<u64>)> {
    let graph = GraphProto {
        output: node
            .output
            .iter()
            .map(|&name| ValueInfoProto {
                name,
                ..ValueInfoProto::default()
            })
            .collect(),
        node: vec![node],
        name: "batch_norm_graph",
        initializer: inputs
            .iter()
            .map(|(name, fixture)| float_tensor(name, fixture))
            .collect(),
        ..GraphProto::default()
    };
    let lowered = lower_graph(&graph).expect("the training node lowers");
    let named: Vec<(&str, &[ConstantLiteral])> = lowered
        .initializers
        .iter()
        .map(|(name, data)| (name.as_str(), data.as_slice()))
        .collect();
    let ids: Vec<_> = lowered
        .graph_outputs
        .iter()
        .map(|(_, output_id)| *output_id)
        .collect();
    let evaluated = evaluate_named(&lowered.program, &[], &named, &ids)
        .expect("the lowered program evaluates on the cpu backend");
    ids.iter()
        .zip(&lowered.graph_output_shapes)
        .map(|(id, (_, shape))| {
            let data = evaluated
                .get(*id)
                .expect("the output is present")
                .0
                .to_vec();
            (data, shape.clone())
        })
        .collect()
}

#[test]
fn normalized_output_matches_the_node_suite_output() {
    let expected = node_values!("test_batchnorm_example_training_mode", "output_0");
    let outputs = lower_and_run(
        training_node(vec!["y", "output_mean", "output_var"]),
        &example_inputs(),
    );
    assert_close!("y", outputs[0].clone(), expected.1.clone(), dims(&expected));
}

#[test]
fn running_mean_matches_the_node_suite_output() {
    let expected = node_values!("test_batchnorm_example_training_mode", "output_1");
    let outputs = lower_and_run(
        training_node(vec!["y", "output_mean", "output_var"]),
        &example_inputs(),
    );
    assert_close!(
        "output_mean",
        outputs[1].clone(),
        expected.1.clone(),
        dims(&expected)
    );
}

#[test]
fn running_variance_matches_the_node_suite_output() {
    let expected = node_values!("test_batchnorm_example_training_mode", "output_2");
    let outputs = lower_and_run(
        training_node(vec!["y", "output_mean", "output_var"]),
        &example_inputs(),
    );
    assert_close!(
        "output_var",
        outputs[2].clone(),
        expected.1.clone(),
        dims(&expected)
    );
}

#[test]
fn normalized_output_alone_is_a_valid_training_graph() {
    let expected = node_values!("test_batchnorm_example_training_mode", "output_0");
    let outputs = lower_and_run(training_node(vec!["y"]), &example_inputs());
    assert_eq!(outputs.len(), 1);
    assert_close!("y", outputs[0].clone(), expected.1.clone(), dims(&expected));
}
