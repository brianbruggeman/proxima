//! `MelWeightMatrix` folds at lower time from its five constant scalars: the filter bank is
//! checked against the ONNX node-test tensor for element type and values, with an altered
//! expectation that must not match. A scalar computed at run time is refused by name.

// the harness asserts on a successful lowering and evaluation, so a failure there is the test failure
#![allow(clippy::expect_used)]

use proxima_onnx::lower::{element_format, lower_graph};
use proxima_onnx::messages::{
    GraphProto, NodeProto, TensorProto, TypeProto, TypeProtoTensor, TypeValue, ValueInfoProto,
};
use proxima_onnx::{LowerError, decode_numeric_tensor, decode_tensor};
use proxima_tensor::cpu::{TypedBuffer, evaluate_named};
use proxima_tensor::op::ConstantLiteral;

const INPUTS: [&str; 5] = [
    "num_mel_bins",
    "dft_length",
    "sample_rate",
    "lower_edge_hertz",
    "upper_edge_hertz",
];

macro_rules! node_tensor {
    ($name:literal, $file:literal) => {{
        let bytes: &[u8] =
            include_bytes!(concat!("fixtures/node_tensors/", $name, ".", $file, ".pb"));
        decode_tensor(bytes).expect("fixture is a TensorProto")
    }};
}

fn mel_node() -> NodeProto<'static> {
    NodeProto {
        input: INPUTS.to_vec(),
        output: vec!["output"],
        op_type: "MelWeightMatrix",
        name: "mel",
        ..NodeProto::default()
    }
}

fn declared_output<'a>(want: &TensorProto<'_>) -> ValueInfoProto<'a> {
    ValueInfoProto {
        name: "output",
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

fn node_inputs() -> Vec<TensorProto<'static>> {
    let scalars = [
        node_tensor!("test_melweightmatrix", "input_0"),
        node_tensor!("test_melweightmatrix", "input_1"),
        node_tensor!("test_melweightmatrix", "input_2"),
        node_tensor!("test_melweightmatrix", "input_3"),
        node_tensor!("test_melweightmatrix", "input_4"),
    ];
    scalars
        .into_iter()
        .zip(INPUTS)
        .map(|(scalar, name)| TensorProto { name, ..scalar })
        .collect()
}

fn run_mel(want: &TensorProto<'_>) -> (TypedBuffer, Vec<ConstantLiteral>) {
    let graph = GraphProto {
        node: vec![mel_node()],
        name: "mel_graph",
        initializer: node_inputs(),
        output: vec![declared_output(want)],
        ..GraphProto::default()
    };
    let lowered = lower_graph(&graph).expect("MelWeightMatrix lowers over constant scalars");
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
fn mel_filter_bank_of_eight_bins_over_a_sixteen_point_dft_matches_the_node_test() {
    let want = node_tensor!("test_melweightmatrix", "output_0");
    let (typed, words) = run_mel(&want);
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
fn mel_weight_matrix_over_a_computed_scalar_is_refused_by_name() {
    let mut initializers = node_inputs();
    initializers.retain(|tensor| tensor.name != "dft_length");
    let graph = GraphProto {
        node: vec![
            NodeProto {
                input: vec!["num_mel_bins"],
                output: vec!["dft_length"],
                op_type: "Relu",
                name: "relu",
                ..NodeProto::default()
            },
            mel_node(),
        ],
        name: "mel_graph",
        initializer: initializers,
        output: vec![ValueInfoProto {
            name: "output",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    };
    let error = lower_graph(&graph).expect_err("a computed scalar has no lower-time value");
    let LowerError::UnsupportedShape {
        op_type, reason, ..
    } = &error
    else {
        panic!("expected a named refusal, got {error:?}");
    };
    assert_eq!(op_type, "MelWeightMatrix");
    assert!(
        reason.contains("dft_length"),
        "refusal names the scalar: {reason}"
    );
}
