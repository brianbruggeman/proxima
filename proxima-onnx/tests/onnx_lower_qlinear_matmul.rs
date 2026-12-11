//! `QLinearMatMul` lowered through its function body (shift, contract, rescale,
//! add the output zero point, round half to even, clip, cast) and evaluated on
//! the CPU backend, on the 8 ONNX node-test tensor sets and on a tie where
//! adding the zero point before the round differs from adding it after. Each
//! node-test check goes through the shared `assert_close!`, whose control alters
//! the expectation and must fail.

// the harness asserts on a successful lowering and evaluation, so a failure there is the test failure
#![allow(clippy::expect_used)]

use proxima_onnx::decode_tensor;
use proxima_onnx::lower::{LowerError, element_format, lower_graph};
use proxima_onnx::messages::{GraphProto, NodeProto, TensorProto, ValueInfoProto};
use proxima_tensor::cpu::{TypedBuffer, evaluate_named};
use proxima_tensor::op::ConstantLiteral;

#[macro_use]
#[path = "support/compare.rs"]
mod compare;

const INPUT_NAMES: [&str; 8] = [
    "a",
    "a_scale",
    "a_zero_point",
    "b",
    "b_scale",
    "b_zero_point",
    "y_scale",
    "y_zero_point",
];

fn load(bytes: &'static [u8], input: &'static str) -> TensorProto<'static> {
    let mut tensor = decode_tensor(bytes).expect("fixture is a TensorProto");
    tensor.name = input;
    tensor
}

macro_rules! node_test {
    ($test:ident, $name:literal) => {
        #[test]
        fn $test() {
            macro_rules! fixture {
                ($file:literal, $input:expr) => {
                    load(
                        include_bytes!(concat!("fixtures/node_tensors/", $name, ".", $file, ".pb")),
                        $input,
                    )
                };
            }
            let inputs = vec![
                fixture!("input_0", INPUT_NAMES[0]),
                fixture!("input_1", INPUT_NAMES[1]),
                fixture!("input_2", INPUT_NAMES[2]),
                fixture!("input_3", INPUT_NAMES[3]),
                fixture!("input_4", INPUT_NAMES[4]),
                fixture!("input_5", INPUT_NAMES[5]),
                fixture!("input_6", INPUT_NAMES[6]),
                fixture!("input_7", INPUT_NAMES[7]),
            ];
            let output = fixture!("output_0", "y");
            check_node_test($name, inputs, &output);
        }
    };
}

node_test!(
    int8_matrices_with_half_precision_scales,
    "test_qlinearmatmul_2D_int8_float16"
);
node_test!(
    int8_matrices_with_single_precision_scales,
    "test_qlinearmatmul_2D_int8_float32"
);
node_test!(
    uint8_matrices_with_half_precision_scales,
    "test_qlinearmatmul_2D_uint8_float16"
);
node_test!(
    uint8_matrices_with_single_precision_scales,
    "test_qlinearmatmul_2D_uint8_float32"
);
node_test!(
    int8_batches_with_half_precision_scales,
    "test_qlinearmatmul_3D_int8_float16"
);
node_test!(
    int8_batches_with_single_precision_scales,
    "test_qlinearmatmul_3D_int8_float32"
);
node_test!(
    uint8_batches_with_half_precision_scales,
    "test_qlinearmatmul_3D_uint8_float16"
);
node_test!(
    uint8_batches_with_single_precision_scales,
    "test_qlinearmatmul_3D_uint8_float32"
);

fn qlinear_graph(initializer: Vec<TensorProto<'_>>) -> GraphProto<'_> {
    let input = initializer.iter().map(|tensor| tensor.name).collect();
    GraphProto {
        node: vec![NodeProto {
            input,
            output: vec!["y"],
            op_type: "QLinearMatMul",
            name: "qlinear_matmul",
            ..NodeProto::default()
        }],
        name: "qlinear_matmul_graph",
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

fn check_node_test(label: &str, inputs: Vec<TensorProto<'_>>, output: &TensorProto<'_>) {
    let graph = qlinear_graph(inputs);
    let (typed, shape) = evaluate(&graph);
    let declared = element_format(output.data_type)
        .expect("the fixture's element type is known")
        .to_dtype()
        .expect("the fixture's element type has a dtype");
    assert_eq!(typed.dtype(), declared, "{label}: output element type");
    let values = typed.to_words().expect("the output has a word view");
    let want = proxima_onnx::decode_numeric_tensor(output).expect("fixture decodes");
    let want_shape: Vec<u64> = output.dims.iter().map(|&dim| dim as u64).collect();
    assert_close!(label, (values, shape), want, want_shape);
}

fn raw<'a>(name: &'a str, data_type: i32, dims: &[i64], bytes: &'a [u8]) -> TensorProto<'a> {
    TensorProto {
        dims: dims.to_vec(),
        data_type,
        name,
        raw_data: Some(bytes),
        ..TensorProto::default()
    }
}

const UINT8: i32 = 2;
const SINGLE: i32 = 1;
const HALF_BYTES: [u8; 4] = [0x00, 0x00, 0x00, 0x3f];
const ONE_BYTES: [u8; 4] = [0x00, 0x00, 0x80, 0x3f];

fn unit_inputs<'a>(
    a: &'a [u8],
    b: &'a [u8],
    dims: ([i64; 2], [i64; 2]),
    a_scale: &'a [u8],
) -> Vec<TensorProto<'a>> {
    static ZERO_BYTE: [u8; 1] = [0];
    static ONE_BYTE: [u8; 1] = [1];
    let (zero, one): (&'static [u8], &'static [u8]) = (&ZERO_BYTE, &ONE_BYTE);
    vec![
        raw(INPUT_NAMES[0], UINT8, &dims.0, a),
        raw(INPUT_NAMES[1], SINGLE, &[1], a_scale),
        raw(INPUT_NAMES[2], UINT8, &[1], zero),
        raw(INPUT_NAMES[3], UINT8, &dims.1, b),
        raw(INPUT_NAMES[4], SINGLE, &[1], &ONE_BYTES),
        raw(INPUT_NAMES[5], UINT8, &[1], zero),
        raw(INPUT_NAMES[6], SINGLE, &[1], &ONE_BYTES),
        raw(INPUT_NAMES[7], UINT8, &[1], one),
    ]
}

#[test]
fn a_tie_adds_the_output_zero_point_before_it_rounds_half_to_even() {
    // C = 1, ratio = 0.5 * 1 / 1, so 0.5 + 1 = 1.5 rounds to 2; round-then-add would give 0 + 1 = 1
    let one = [1u8; 1];
    let graph = qlinear_graph(unit_inputs(&one, &one, ([1, 1], [1, 1]), &HALF_BYTES));
    let (typed, shape) = evaluate(&graph);
    let values = typed.to_words().expect("the output has a word view");
    assert_close!("tie", (values, shape), [2.0], [1u64, 1]);
}

#[test]
fn without_an_output_zero_point_the_result_takes_the_first_operands_type() {
    // C = 3, ratio = 0.5, so 1.5 rounds half to even to 2, in the uint8 type of a
    let three = [3u8; 1];
    let one = [1u8; 1];
    let mut inputs = unit_inputs(&three, &one, ([1, 1], [1, 1]), &HALF_BYTES);
    inputs.pop();
    let (typed, shape) = evaluate(&qlinear_graph(inputs));
    let declared = element_format(UINT8)
        .expect("uint8 is a known element type")
        .to_dtype()
        .expect("uint8 has a dtype");
    assert_eq!(typed.dtype(), declared, "output element type");
    let values = typed.to_words().expect("the output has a word view");
    assert_close!("no zero point", (values, shape), [2.0], [1u64, 1]);
}

#[test]
fn a_sum_past_the_output_range_saturates_to_the_output_type() {
    let wide = [255u8; 4];
    let graph = qlinear_graph(unit_inputs(&wide, &wide, ([1, 4], [4, 1]), &ONE_BYTES));
    let (typed, shape) = evaluate(&graph);
    let values = typed.to_words().expect("the output has a word view");
    assert_close!("saturated", (values, shape), [255.0], [1u64, 1]);
}

#[test]
fn a_contraction_of_259_terms_is_refused_by_name() {
    let wide = [255u8; 259];
    let graph = qlinear_graph(unit_inputs(&wide, &wide, ([1, 259], [259, 1]), &ONE_BYTES));
    let error = lower_graph(&graph).expect_err("259 * 255 * 255 exceeds 2^24");
    let LowerError::UnsupportedShape {
        op_type, reason, ..
    } = error
    else {
        panic!("expected a named refusal, got {error:?}");
    };
    assert_eq!(op_type, "QLinearMatMul");
    assert!(reason.contains("contracts Some(259) terms"), "{reason}");
}

#[test]
fn a_scale_of_two_elements_is_refused_by_name() {
    let one = [1u8; 1];
    let pair = [0u8, 0, 0x80, 0x3f, 0, 0, 0x80, 0x3f];
    let mut inputs = unit_inputs(&one, &one, ([1, 1], [1, 1]), &ONE_BYTES);
    inputs[1] = raw(INPUT_NAMES[1], SINGLE, &[2], &pair);
    let error = lower_graph(&qlinear_graph(inputs)).expect_err("a scale vector is refused");
    let LowerError::UnsupportedShape {
        op_type, reason, ..
    } = error
    else {
        panic!("expected a named refusal, got {error:?}");
    };
    assert_eq!(op_type, "QLinearMatMul");
    assert!(reason.contains("not one element"), "{reason}");
}
