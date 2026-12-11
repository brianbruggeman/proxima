//! `ImageDecoder` folds at lower time when the encoded bytes are constant: the decoded
//! `[height, width, channels]` image is checked against the ONNX node-test tensor for element type
//! and values, with an altered expectation that must not match. A container, field or pixel format
//! the decoder does not implement is refused by name. The tests live in one module per container
//! under `onnx_lower_image_decoder/`; this file holds the graph builder and the shared assertions.

// the harness asserts on a successful lowering and evaluation, so a failure there is the test failure
#![allow(clippy::expect_used)]

use proxima_onnx::lower::{element_format, lower_graph};
use proxima_onnx::messages::{
    AttributeProto, GraphProto, NodeProto, TensorProto, TypeProto, TypeProtoTensor, TypeValue,
    ValueInfoProto,
};
use proxima_onnx::{LowerError, decode_numeric_tensor};
use proxima_tensor::cpu::{TypedBuffer, evaluate_named};
use proxima_tensor::op::ConstantLiteral;

macro_rules! node_tensor {
    ($name:literal, $file:literal) => {{
        let bytes: &[u8] = include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/node_tensors/",
            $name,
            ".",
            $file,
            ".pb"
        ));
        proxima_onnx::decode_tensor(bytes).expect("fixture is a TensorProto")
    }};
}

mod bmp;
mod jpeg;
mod jpeg2000;
mod pixel_format;
mod png;
mod pnm;
mod tiff;
mod webp;

fn image_decoder_graph<'a>(
    encoded: &TensorProto<'a>,
    pixel_format: Option<&'a [u8]>,
    declared: i32,
) -> GraphProto<'a> {
    let attribute = pixel_format.map(|format| AttributeProto {
        name: "pixel_format",
        s: format,
        ..AttributeProto::default()
    });
    GraphProto {
        node: vec![NodeProto {
            input: vec!["data"],
            output: vec!["output"],
            op_type: "ImageDecoder",
            name: "image_decoder",
            attribute: attribute.into_iter().collect(),
            ..NodeProto::default()
        }],
        name: "image_decoder_graph",
        initializer: vec![TensorProto {
            name: "data",
            ..encoded.clone()
        }],
        output: vec![ValueInfoProto {
            name: "output",
            r#type: Some(TypeProto {
                value: Some(TypeValue::Tensor(TypeProtoTensor {
                    elem_type: declared,
                    shape: None,
                })),
                ..TypeProto::default()
            }),
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    }
}

fn run_image_decoder(
    encoded: &TensorProto<'_>,
    pixel_format: Option<&[u8]>,
    declared: i32,
) -> (TypedBuffer, Vec<ConstantLiteral>) {
    let graph = image_decoder_graph(encoded, pixel_format, declared);
    let lowered = lower_graph(&graph).expect("ImageDecoder lowers over constant bytes");
    let named: Vec<(&str, &[ConstantLiteral])> = lowered
        .initializers
        .iter()
        .map(|(name, data)| (name.as_str(), data.as_slice()))
        .collect();
    let ids: Vec<_> = lowered
        .graph_outputs
        .iter()
        .map(|(_, node)| *node)
        .collect();
    let evaluated =
        evaluate_named(&lowered.program, &[], &named, &ids).expect("the program evaluates");
    let (typed, _) = evaluated.get_typed(ids[0]).expect("the output is present");
    let words = typed.to_words().expect("the output has a word view");
    (typed.clone(), words)
}

fn assert_decodes_to_node_test_output(encoded: &TensorProto<'_>, want: &TensorProto<'_>) {
    let (typed, words) = run_image_decoder(encoded, None, want.data_type);
    let declared = element_format(want.data_type)
        .expect("the fixture's element type is known")
        .to_dtype()
        .expect("the fixture's element type has a dtype");
    assert_eq!(typed.dtype(), declared, "element type");
    let expected = decode_numeric_tensor(want).expect("fixture decodes");
    assert_eq!(words, expected, "values");
    let mut altered = expected;
    altered[0] += 1.0;
    assert_ne!(words, altered, "an altered expectation must not match");
}

fn with_bytes<'a>(template: &TensorProto<'a>, bytes: &'a [u8]) -> TensorProto<'a> {
    TensorProto {
        dims: vec![bytes.len() as i64],
        raw_data: Some(bytes),
        ..template.clone()
    }
}

fn refusal_reason(graph: &GraphProto<'_>) -> String {
    let error = lower_graph(graph).expect_err("the decoder refuses this input");
    let LowerError::UnsupportedShape {
        op_type, reason, ..
    } = error
    else {
        panic!("expected a named refusal, got {error:?}");
    };
    assert_eq!(op_type, "ImageDecoder");
    reason
}
