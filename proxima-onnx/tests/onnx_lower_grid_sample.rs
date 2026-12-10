//! `GridSample` lowered through [`proxima_onnx::lower::lower_graph`] and evaluated on the CPU
//! backend, on the ONNX node-test tensors: zeros and reflection padding, nearest rounding with
//! aligned corners, and the three-axis two-tap form. Each value check goes through the shared
//! `assert_close!`, whose control alters the expectation and must fail; each refusal names the
//! offending value.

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

// the node-suite bicubic output is printed to four decimals, so it cannot match to the shared 1e-5
const ROUNDED_OUTPUT_TOLERANCE: ConstantLiteral = 1e-4;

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

macro_rules! node_case {
    ($name:literal) => {{
        [
            node_values!($name, "input_0"),
            node_values!($name, "input_1"),
            node_values!($name, "output_0"),
        ]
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

fn text<'a>(name: &'a str, value: &'a str) -> AttributeProto<'a> {
    AttributeProto {
        name,
        s: value.as_bytes(),
        ..AttributeProto::default()
    }
}

fn number(name: &str, value: i64) -> AttributeProto<'_> {
    AttributeProto {
        name,
        i: value,
        ..AttributeProto::default()
    }
}

fn graph<'a>(case: &[Fixture; 3], attribute: Vec<AttributeProto<'a>>) -> GraphProto<'a> {
    let node = NodeProto {
        input: vec!["X", "Grid"],
        output: vec!["Y"],
        op_type: "GridSample",
        name: "grid_sample",
        attribute,
        ..NodeProto::default()
    };
    GraphProto {
        node: vec![node],
        name: "grid_sample_graph",
        initializer: vec![float_tensor("X", &case[0]), float_tensor("Grid", &case[1])],
        output: vec![ValueInfoProto {
            name: "Y",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    }
}

fn run(
    case: &[Fixture; 3],
    attribute: Vec<AttributeProto<'_>>,
) -> (Vec<ConstantLiteral>, Vec<u64>) {
    let lowered = lower_graph(&graph(case, attribute)).expect("the node lowers");
    let named: Vec<(&str, &[ConstantLiteral])> = lowered
        .initializers
        .iter()
        .map(|(name, data)| (name.as_str(), data.as_slice()))
        .collect();
    let id = lowered.graph_outputs[0].1;
    let evaluated = evaluate_named(&lowered.program, &[], &named, &[id])
        .expect("the lowered program evaluates on the cpu backend");
    let data = evaluated
        .get(id)
        .expect("the grid sample output is present")
        .0
        .to_vec();
    (data, lowered.graph_output_shapes[0].1.clone())
}

fn dims(fixture: &Fixture) -> Vec<u64> {
    fixture.0.iter().map(|&dim| dim as u64).collect()
}

fn refusal(case: &[Fixture; 3], attribute: Vec<AttributeProto<'_>>) -> String {
    let Err(error) = lower_graph(&graph(case, attribute)) else {
        panic!("the node lowers but should be refused");
    };
    error.to_string()
}

#[test]
fn two_tap_sampling_with_zeros_padding_matches_the_node_suite_output() {
    let case = node_case!("test_gridsample");
    let attribute = vec![number("align_corners", 0), text("mode", "linear")];
    let out = run(&case, attribute);
    assert_close!("gridsample", out, case[2].1.clone(), dims(&case[2]));
}

#[test]
fn reflection_padding_reflects_off_the_border_like_the_reference() {
    let case = node_case!("test_gridsample_reflection_padding");
    let out = run(&case, vec![text("padding_mode", "reflection")]);
    assert_close!(
        "gridsample reflection",
        out,
        case[2].1.clone(),
        dims(&case[2])
    );
}

#[test]
fn nearest_sampling_rounds_half_to_even_with_aligned_corners() {
    let case = node_case!("test_gridsample_nearest_align_corners_1_additional_1");
    let attribute = vec![number("align_corners", 1), text("mode", "nearest")];
    let out = run(&case, attribute);
    assert_close!("gridsample nearest", out, case[2].1.clone(), dims(&case[2]));
}

#[test]
fn two_tap_sampling_reads_eight_taps_over_three_spatial_axes() {
    let case = node_case!("test_gridsample_volumetric_bilinear_align_corners_0");
    let attribute = vec![number("align_corners", 0), text("mode", "linear")];
    let out = run(&case, attribute);
    assert_close!(
        "gridsample volumetric",
        out,
        case[2].1.clone(),
        dims(&case[2])
    );
}

#[test]
fn four_tap_sampling_weights_each_axis_by_the_cubic_convolution() {
    let case = node_case!("test_gridsample_bicubic");
    let attribute = vec![number("align_corners", 0), text("mode", "cubic")];
    let (values, shape) = run(&case, attribute);
    assert_eq!(shape, dims(&case[2]), "bicubic output shape");
    let expected = &case[2].1;
    let gap = compare::max_abs_difference(&values, expected);
    assert!(
        gap <= ROUNDED_OUTPUT_TOLERANCE,
        "bicubic gap {gap}: {values:?}"
    );
    let altered = compare::altered(expected);
    let altered_gap = compare::max_abs_difference(&values, &altered);
    assert!(
        altered_gap > ROUNDED_OUTPUT_TOLERANCE,
        "the altered control must fail"
    );
}

#[test]
fn an_unknown_mode_is_refused_naming_it() {
    let case = node_case!("test_gridsample");
    let message = refusal(&case, vec![text("mode", "lanczos")]);
    assert!(message.contains("lanczos"), "{message}");
}

#[test]
fn an_unknown_padding_mode_is_refused_naming_it() {
    let case = node_case!("test_gridsample");
    let message = refusal(&case, vec![text("padding_mode", "mirror")]);
    assert!(message.contains("mirror"), "{message}");
}

#[test]
fn a_grid_whose_last_axis_is_not_the_spatial_rank_is_refused_with_both_shapes() {
    let mut case = node_case!("test_gridsample");
    case[1].0.push(1);
    let message = refusal(&case, Vec::new());
    assert!(message.contains("spatial rank"), "{message}");
}
