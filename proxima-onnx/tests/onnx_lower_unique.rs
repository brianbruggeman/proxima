//! `Unique` folds at lower time when `X` is a constant: all four outputs (`Y`, `indices`,
//! `inverse_indices`, `counts`) are checked against the ONNX node-test tensors for element type
//! and values, each with an altered expectation that must not match. An `X` that is computed
//! at run time is refused by name.

// the harness asserts on a successful lowering and evaluation, so a failure there is the test failure
#![allow(clippy::expect_used)]

use proxima_onnx::lower::{element_format, lower_graph};
use proxima_onnx::messages::{
    AttributeProto, GraphProto, NodeProto, TensorProto, TypeProto, TypeProtoTensor, TypeValue,
    ValueInfoProto,
};
use proxima_onnx::{LowerError, decode_numeric_tensor, decode_tensor};
use proxima_tensor::cpu::{TypedBuffer, evaluate_named};
use proxima_tensor::op::ConstantLiteral;

const OUTPUTS: [&str; 4] = ["y", "indices", "inverse_indices", "counts"];
const OUTPUT_FILES: [&str; 4] = ["output_0", "output_1", "output_2", "output_3"];

macro_rules! node_tensor {
    ($name:literal, $file:literal) => {{
        let bytes: &[u8] =
            include_bytes!(concat!("fixtures/node_tensors/", $name, ".", $file, ".pb"));
        decode_tensor(bytes).expect("fixture is a TensorProto")
    }};
}

fn int_attribute(name: &'static str, value: i64) -> AttributeProto<'static> {
    AttributeProto {
        name,
        i: value,
        ..AttributeProto::default()
    }
}

fn typed_output<'a>(name: &'a str, want: &TensorProto<'_>) -> ValueInfoProto<'a> {
    ValueInfoProto {
        name,
        r#type: Some(TypeProto {
            value: Some(TypeValue::Tensor(TypeProtoTensor {
                elem_type: want.data_type,
                shape: None,
            })),
            ..TypeProto::default()
        }),
        ..ValueInfoProto::default()
    }
}

fn unique_node<'a>(attribute: Vec<AttributeProto<'a>>) -> NodeProto<'a> {
    NodeProto {
        input: vec!["x"],
        output: OUTPUTS.to_vec(),
        op_type: "Unique",
        name: "unique",
        attribute,
        ..NodeProto::default()
    }
}

fn run_unique(
    x: &TensorProto<'_>,
    attribute: Vec<AttributeProto<'_>>,
    wants: &[TensorProto<'_>],
) -> Vec<(TypedBuffer, Vec<ConstantLiteral>)> {
    let graph = GraphProto {
        node: vec![unique_node(attribute)],
        name: "unique_graph",
        initializer: vec![TensorProto {
            name: "x",
            ..x.clone()
        }],
        output: OUTPUTS
            .iter()
            .zip(wants)
            .map(|(name, want)| typed_output(name, want))
            .collect(),
        ..GraphProto::default()
    };
    let lowered = lower_graph(&graph).expect("Unique lowers over a constant X");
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
    let evaluated =
        evaluate_named(&lowered.program, &[], &named, &ids).expect("the program evaluates");
    ids.iter()
        .map(|output_id| {
            let (typed, _) = evaluated
                .get_typed(*output_id)
                .expect("the output is present");
            let words = typed.to_words().expect("the output has a word view");
            (typed.clone(), words)
        })
        .collect()
}

fn assert_output(want: &TensorProto<'_>, got: &(TypedBuffer, Vec<ConstantLiteral>), label: &str) {
    let declared = element_format(want.data_type)
        .expect("the fixture's element type is known")
        .to_dtype()
        .expect("the fixture's element type has a dtype");
    assert_eq!(got.0.dtype(), declared, "{label} element type");
    let expected = decode_numeric_tensor(want).expect("fixture decodes");
    assert_eq!(got.1, expected, "{label} values");
    let mut altered = expected;
    if let Some(first) = altered.first_mut() {
        *first += 1.0;
    }
    assert_ne!(
        got.1, altered,
        "{label}: an altered expectation must not match"
    );
}

fn assert_all_outputs(
    x: &TensorProto<'_>,
    attribute: Vec<AttributeProto<'_>>,
    wants: &[TensorProto<'_>],
) {
    let outputs = run_unique(x, attribute, wants);
    assert_eq!(outputs.len(), OUTPUTS.len());
    for ((want, got), label) in wants.iter().zip(&outputs).zip(OUTPUT_FILES) {
        assert_output(want, got, label);
    }
}

#[test]
fn unique_sorted_along_axis_one_of_a_rank_three_tensor() {
    let x = node_tensor!("test_unique_sorted_with_axis_3d", "input_0");
    let wants = [
        node_tensor!("test_unique_sorted_with_axis_3d", "output_0"),
        node_tensor!("test_unique_sorted_with_axis_3d", "output_1"),
        node_tensor!("test_unique_sorted_with_axis_3d", "output_2"),
        node_tensor!("test_unique_sorted_with_axis_3d", "output_3"),
    ];
    let attribute = vec![int_attribute("axis", 1), int_attribute("sorted", 1)];
    assert_all_outputs(&x, attribute, &wants);
}

#[test]
fn unique_unsorted_without_axis_keeps_first_occurrence_order() {
    let x = node_tensor!("test_unique_not_sorted_without_axis", "input_0");
    let wants = [
        node_tensor!("test_unique_not_sorted_without_axis", "output_0"),
        node_tensor!("test_unique_not_sorted_without_axis", "output_1"),
        node_tensor!("test_unique_not_sorted_without_axis", "output_2"),
        node_tensor!("test_unique_not_sorted_without_axis", "output_3"),
    ];
    assert_all_outputs(&x, vec![int_attribute("sorted", 0)], &wants);
}

#[test]
fn unique_over_a_computed_input_is_refused_by_name() {
    let weights = node_tensor!("test_unique_not_sorted_without_axis", "input_0");
    let graph = GraphProto {
        node: vec![
            NodeProto {
                input: vec!["w"],
                output: vec!["x"],
                op_type: "Sigmoid",
                name: "sigmoid",
                ..NodeProto::default()
            },
            unique_node(Vec::new()),
        ],
        name: "unique_graph",
        initializer: vec![TensorProto {
            name: "w",
            ..weights
        }],
        output: vec![ValueInfoProto {
            name: "y",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    };
    let error = lower_graph(&graph).expect_err("a computed X has no lower-time values");
    let LowerError::UnsupportedShape {
        op_type, reason, ..
    } = &error
    else {
        panic!("expected a named refusal, got {error:?}");
    };
    assert_eq!(op_type, "Unique");
    assert!(
        reason.contains("output shape depends on X's values"),
        "refusal names why: {reason}"
    );
}
