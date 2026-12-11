//! `MatMulInteger` lowered through its function body (cast to int32, zero-point
//! shift, `MatMul`) and evaluated on the CPU backend, on the ONNX node-test
//! tensors and on a contraction whose exact sum passes 2^24. Each node-test check
//! goes through the shared `assert_close!`, whose control alters the expectation
//! and must fail.

// the harness asserts on a successful lowering and evaluation, so a failure there is the test failure
#![allow(clippy::expect_used)]

use proxima_onnx::decode_tensor;
use proxima_onnx::lower::{LowerError, lower_graph};
use proxima_onnx::messages::{GraphProto, NodeProto, TensorProto, ValueInfoProto};
use proxima_tensor::cpu::{TypedBuffer, evaluate_named};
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

fn matmul_integer_graph(initializer: Vec<TensorProto<'_>>) -> GraphProto<'_> {
    let input = initializer.iter().map(|tensor| tensor.name).collect();
    GraphProto {
        node: vec![NodeProto {
            input,
            output: vec!["y"],
            op_type: "MatMulInteger",
            name: "matmul_integer",
            ..NodeProto::default()
        }],
        name: "matmul_integer_graph",
        initializer,
        output: vec![ValueInfoProto {
            name: "y",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    }
}

fn evaluate(graph: &GraphProto<'_>) -> (TypedBuffer, Vec<u64>) {
    let lowered = lower_graph(graph).expect("the node lowers");
    let named: Vec<(&str, &[ConstantLiteral])> = lowered
        .initializers
        .iter()
        .map(|(name, data)| (name.as_str(), data.as_slice()))
        .collect();
    let output_node = lowered.graph_outputs[0].1;
    let evaluated = evaluate_named(&lowered.program, &[], &named, &[output_node])
        .expect("the lowered program evaluates on the cpu backend");
    let (typed, _) = evaluated
        .get_typed(output_node)
        .expect("the output is present");
    (typed.clone(), lowered.graph_output_shapes[0].1.clone())
}

fn uint8_tensor<'a>(name: &'a str, dims: &[i64], bytes: &'a [u8]) -> TensorProto<'a> {
    TensorProto {
        dims: dims.to_vec(),
        data_type: 2,
        name,
        raw_data: Some(bytes),
        ..TensorProto::default()
    }
}

#[test]
fn node_test_contraction_shifts_both_operands_by_their_zero_points() {
    let graph = matmul_integer_graph(vec![
        node_tensor!("test_matmulinteger", "input_0", "a"),
        node_tensor!("test_matmulinteger", "input_1", "b"),
        node_tensor!("test_matmulinteger", "input_2", "a_zero_point"),
        node_tensor!("test_matmulinteger", "input_3", "b_zero_point"),
    ]);
    let output = node_tensor!("test_matmulinteger", "output_0", "y");
    let (typed, shape) = evaluate(&graph);
    let values = typed.to_words().expect("the output has a word view");
    let want = proxima_onnx::decode_numeric_tensor(&output).expect("fixture decodes");
    let want_shape: Vec<u64> = output.dims.iter().map(|&dim| dim as u64).collect();
    assert_close!("matmulinteger", (values, shape), want, want_shape);
}

#[test]
fn contraction_just_under_two_to_the_24_is_exact_in_int32() {
    let ones = [255u8; 257];
    let graph = matmul_integer_graph(vec![
        uint8_tensor("a", &[1, 257], &ones),
        uint8_tensor("b", &[257, 1], &ones),
    ]);
    let (typed, shape) = evaluate(&graph);
    assert_eq!(shape, vec![1, 1]);
    assert_eq!(typed, TypedBuffer::Int32(vec![16_711_425]));
}

#[test]
fn altered_expectation_under_two_to_the_24_does_not_match() {
    let ones = [255u8; 257];
    let graph = matmul_integer_graph(vec![
        uint8_tensor("a", &[1, 257], &ones),
        uint8_tensor("b", &[257, 1], &ones),
    ]);
    let (typed, _) = evaluate(&graph);
    assert_ne!(typed, TypedBuffer::Int32(vec![16_711_426]));
}

#[test]
fn contraction_of_259_terms_is_refused_by_name() {
    let ones = [255u8; 259];
    let graph = matmul_integer_graph(vec![
        uint8_tensor("a", &[1, 259], &ones),
        uint8_tensor("b", &[259, 1], &ones),
    ]);
    let error = lower_graph(&graph).expect_err("259 * 255 * 255 = 16841475 exceeds 2^24");
    let LowerError::UnsupportedShape {
        op_type, reason, ..
    } = error
    else {
        panic!("expected a named refusal, got {error:?}");
    };
    assert_eq!(op_type, "MatMulInteger");
    assert!(
        reason.contains("sums up to Some(16841475) past the 16777216"),
        "{reason}"
    );
}

#[test]
fn a_wider_operand_is_refused_by_name() {
    let words = [0u8; 8];
    let wide = TensorProto {
        dims: vec![1, 2],
        data_type: 6,
        name: "a",
        raw_data: Some(&words),
        ..TensorProto::default()
    };
    let graph = matmul_integer_graph(vec![wide, uint8_tensor("b", &[2, 1], &words[..2])]);
    let error = lower_graph(&graph).expect_err("an int32 operand is not 8-bit");
    let LowerError::UnsupportedShape {
        op_type, reason, ..
    } = error
    else {
        panic!("expected a named refusal, got {error:?}");
    };
    assert_eq!(op_type, "MatMulInteger");
    assert!(reason.contains("not an 8-bit integer"), "{reason}");
}
