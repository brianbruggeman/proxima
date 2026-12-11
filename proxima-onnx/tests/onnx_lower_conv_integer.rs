//! `ConvInteger` lowered through its function body (cast, zero-point shift,
//! `Conv`, cast to int32) and evaluated on the CPU backend, on the ONNX node-test
//! tensors. Each check goes through the shared `assert_close!`, whose control
//! alters the expectation and must fail.

// the harness asserts on a successful lowering and evaluation, so a failure there is the test failure
#![allow(clippy::expect_used)]

use proxima_onnx::decode_tensor;
use proxima_onnx::lower::{LowerError, element_format, lower_graph};
use proxima_onnx::messages::{AttributeProto, GraphProto, NodeProto, TensorProto, ValueInfoProto};
use proxima_tensor::cpu::evaluate_named;
use proxima_tensor::op::ConstantLiteral;

#[macro_use]
#[path = "support/compare.rs"]
mod compare;

macro_rules! node_tensor {
    ($name:literal, $file:literal, $input:literal) => {{
        let bytes: &[u8] =
            include_bytes!(concat!("fixtures/node_tensors/", $name, ".", $file, ".pb"));
        let mut tensor = decode_tensor(bytes).expect("fixture is a TensorProto");
        tensor.name = $input;
        tensor
    }};
}

fn conv_integer_graph<'a>(
    initializer: Vec<TensorProto<'a>>,
    attribute: Vec<AttributeProto<'static>>,
) -> GraphProto<'a> {
    let input = initializer.iter().map(|tensor| tensor.name).collect();
    GraphProto {
        node: vec![NodeProto {
            input,
            output: vec!["y"],
            op_type: "ConvInteger",
            name: "conv_integer",
            attribute,
            ..NodeProto::default()
        }],
        name: "conv_integer_graph",
        initializer,
        output: vec![ValueInfoProto {
            name: "y",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    }
}

fn pads(values: &[i64]) -> AttributeProto<'static> {
    AttributeProto {
        name: "pads",
        ints: values.to_vec(),
        ..AttributeProto::default()
    }
}

fn evaluate(graph: &GraphProto<'_>, output_type: i32) -> (Vec<ConstantLiteral>, Vec<u64>) {
    let lowered = lower_graph(graph).expect("the node lowers");
    let named: Vec<(&str, &[ConstantLiteral])> = lowered
        .initializers
        .iter()
        .map(|(name, data)| (name.as_str(), data.as_slice()))
        .collect();
    let id = lowered.graph_outputs[0].1;
    let evaluated = evaluate_named(&lowered.program, &[], &named, &[id])
        .expect("the lowered program evaluates on the cpu backend");
    let (typed, _) = evaluated.get_typed(id).expect("the output is present");
    let declared = element_format(output_type)
        .expect("the fixture's element type is known")
        .to_dtype()
        .expect("the fixture's element type has a dtype");
    assert_eq!(typed.dtype(), declared, "output element type");
    let words = typed.to_words().expect("the output has a word view");
    (words, lowered.graph_output_shapes[0].1.clone())
}

fn expected(tensor: &TensorProto<'_>) -> (Vec<ConstantLiteral>, Vec<u64>) {
    let values = proxima_onnx::decode_numeric_tensor(tensor).expect("fixture decodes");
    (values, tensor.dims.iter().map(|&dim| dim as u64).collect())
}

#[test]
fn padded_convolution_shifts_each_output_channel_by_its_own_zero_point() {
    let graph = conv_integer_graph(
        vec![
            node_tensor!("test_convinteger_with_padding", "input_0", "x"),
            node_tensor!("test_convinteger_with_padding", "input_1", "w"),
            node_tensor!("test_convinteger_with_padding", "input_2", "x_zero_point"),
            node_tensor!("test_convinteger_with_padding", "input_3", "w_zero_points"),
        ],
        vec![pads(&[1, 1, 1, 1])],
    );
    let output = node_tensor!("test_convinteger_with_padding", "output_0", "y");
    let (values, shape) = evaluate(&graph, output.data_type);
    let (want, want_shape) = expected(&output);
    assert_close!("padded", (values, shape), want, want_shape);
}

#[test]
fn unpadded_convolution_without_a_weight_zero_point_matches() {
    let graph = conv_integer_graph(
        vec![
            node_tensor!("test_convinteger_without_padding", "input_0", "x"),
            node_tensor!("test_convinteger_without_padding", "input_1", "w"),
            node_tensor!(
                "test_convinteger_without_padding",
                "input_2",
                "x_zero_point"
            ),
        ],
        Vec::new(),
    );
    let output = node_tensor!("test_convinteger_without_padding", "output_0", "y");
    let (values, shape) = evaluate(&graph, output.data_type);
    let (want, want_shape) = expected(&output);
    assert_close!("unpadded", (values, shape), want, want_shape);
}

#[test]
fn a_weight_past_the_exact_sum_bound_is_refused_by_name() {
    let zeros = [0u8; 300];
    let weight = TensorProto {
        dims: vec![1, 300, 1, 1],
        data_type: 2,
        name: "w",
        raw_data: Some(&zeros),
        ..TensorProto::default()
    };
    let image = [0u8; 300];
    let input = TensorProto {
        dims: vec![1, 300, 1, 1],
        data_type: 2,
        name: "x",
        raw_data: Some(&image),
        ..TensorProto::default()
    };
    let graph = conv_integer_graph(vec![input, weight], Vec::new());
    let error = lower_graph(&graph).expect_err("a sum of 300 terms of 255 * 255 exceeds 2^24");
    let LowerError::UnsupportedShape {
        op_type, reason, ..
    } = error
    else {
        panic!("expected a named refusal, got {error:?}");
    };
    assert_eq!(op_type, "ConvInteger");
    assert!(reason.contains("stores exactly"), "{reason}");
}
