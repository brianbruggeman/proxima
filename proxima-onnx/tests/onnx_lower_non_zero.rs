//! `NonZero` folds at lower time when `X` is a constant: the `[rank, count]` index matrix is
//! checked against the ONNX node-test tensor for element type and values, with an altered
//! expectation that must not match. An `X` that is computed at run time is refused by name.

// the harness asserts on a successful lowering and evaluation, so a failure there is the test failure
#![allow(clippy::expect_used)]

use proxima_onnx::lower::{element_format, lower_graph};
use proxima_onnx::messages::{
    GraphProto, NodeProto, TensorProto, TypeProto, TypeProtoTensor, TypeValue, ValueInfoProto,
};
use proxima_onnx::{LowerError, decode_numeric_tensor, decode_tensor};
use proxima_tensor::cpu::evaluate_named;
use proxima_tensor::op::ConstantLiteral;

macro_rules! node_tensor {
    ($name:literal, $file:literal) => {{
        let bytes: &[u8] =
            include_bytes!(concat!("fixtures/node_tensors/", $name, ".", $file, ".pb"));
        decode_tensor(bytes).expect("fixture is a TensorProto")
    }};
}

fn non_zero_node() -> NodeProto<'static> {
    NodeProto {
        input: vec!["x"],
        output: vec!["y"],
        op_type: "NonZero",
        name: "non_zero",
        ..NodeProto::default()
    }
}

fn declared_output<'a>(want: &TensorProto<'_>) -> ValueInfoProto<'a> {
    ValueInfoProto {
        name: "y",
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

fn run_non_zero(
    x: &TensorProto<'_>,
    want: &TensorProto<'_>,
) -> (proxima_tensor::cpu::TypedBuffer, Vec<ConstantLiteral>) {
    let graph = GraphProto {
        node: vec![non_zero_node()],
        name: "non_zero_graph",
        initializer: vec![TensorProto {
            name: "x",
            ..x.clone()
        }],
        output: vec![declared_output(want)],
        ..GraphProto::default()
    };
    let lowered = lower_graph(&graph).expect("NonZero lowers over a constant X");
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
    let (typed, _) = evaluated.get_typed(ids[0]).expect("the output is present");
    let words = typed.to_words().expect("the output has a word view");
    (typed.clone(), words)
}

#[test]
fn nonzero_of_a_bool_matrix_lists_row_major_coordinates_one_row_per_axis() {
    let x = node_tensor!("test_nonzero_example", "input_0");
    let want = node_tensor!("test_nonzero_example", "output_0");
    let (typed, words) = run_non_zero(&x, &want);
    let declared = element_format(want.data_type)
        .expect("the fixture's element type is known")
        .to_dtype()
        .expect("the fixture's element type has a dtype");
    assert_eq!(typed.dtype(), declared, "element type");
    let expected = decode_numeric_tensor(&want).expect("fixture decodes");
    assert_eq!(words, expected, "values");
    let mut altered = expected;
    altered[0] += 1.0;
    assert_ne!(words, altered, "an altered expectation must not match");
}

#[test]
fn nonzero_over_a_computed_input_is_refused_by_name() {
    let weights = node_tensor!("test_nonzero_example", "input_0");
    let graph = GraphProto {
        node: vec![
            NodeProto {
                input: vec!["w"],
                output: vec!["x"],
                op_type: "Relu",
                name: "relu",
                ..NodeProto::default()
            },
            non_zero_node(),
        ],
        name: "non_zero_graph",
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
    assert_eq!(op_type, "NonZero");
    assert!(
        reason.contains("output shape depends on X's values"),
        "refusal names why: {reason}"
    );
}
