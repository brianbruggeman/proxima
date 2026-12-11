//! `RoiAlign` lowered through [`proxima_onnx::lower::lower_graph`] and evaluated on the CPU
//! backend, on the ONNX node-test tensors: average pooling in output_half_pixel mode and max
//! pooling over the individually weighted corners. Each value check goes through the shared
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

const AVERAGE_TOLERANCE: ConstantLiteral = 1e-4;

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
            node_values!($name, "input_2"),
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

fn index_tensor<'a>(name: &'a str, fixture: &Fixture) -> TensorProto<'a> {
    TensorProto {
        dims: fixture.0.clone(),
        data_type: 7,
        int64_data: fixture.1.iter().map(|&value| value as i64).collect(),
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

fn graph<'a>(case: &[Fixture; 4], attribute: Vec<AttributeProto<'a>>) -> GraphProto<'a> {
    let node = NodeProto {
        input: vec!["X", "rois", "batch_indices"],
        output: vec!["Y"],
        op_type: "RoiAlign",
        name: "roi_align",
        attribute,
        ..NodeProto::default()
    };
    GraphProto {
        node: vec![node],
        name: "roi_align_graph",
        initializer: vec![
            float_tensor("X", &case[0]),
            float_tensor("rois", &case[1]),
            index_tensor("batch_indices", &case[2]),
        ],
        output: vec![ValueInfoProto {
            name: "Y",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    }
}

fn run(
    case: &[Fixture; 4],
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
        .expect("the roi align output is present")
        .0
        .to_vec();
    (data, lowered.graph_output_shapes[0].1.clone())
}

fn dims(fixture: &Fixture) -> Vec<u64> {
    fixture.0.iter().map(|&dim| dim as u64).collect()
}

fn refusal(case: &[Fixture; 4], attribute: Vec<AttributeProto<'_>>) -> String {
    let Err(error) = lower_graph(&graph(case, attribute)) else {
        panic!("the node lowers but should be refused");
    };
    error.to_string()
}

fn pooled_attributes() -> Vec<AttributeProto<'static>> {
    vec![
        number("output_height", 5),
        number("output_width", 5),
        number("sampling_ratio", 2),
    ]
}

#[test]
fn average_pooling_with_output_half_pixel_matches_the_node_suite_output() {
    let case = node_case!("test_roialign_aligned_false");
    let mut attribute = pooled_attributes();
    attribute.push(text("coordinate_transformation_mode", "output_half_pixel"));
    let out = run(&case, attribute);
    let (values, shape) = out;
    assert_eq!(shape, dims(&case[3]), "roialign avg output shape");
    let gap = compare::max_abs_difference(&values, &case[3].1);
    assert!(gap <= AVERAGE_TOLERANCE, "roialign avg gap {gap}");
    let altered = compare::altered(&case[3].1);
    let altered_gap = compare::max_abs_difference(&values, &altered);
    assert!(
        altered_gap > AVERAGE_TOLERANCE,
        "the altered control must fail"
    );
}

#[test]
fn max_pooling_takes_the_largest_weighted_corner_term() {
    let case = node_case!("test_roialign_mode_max");
    let mut attribute = pooled_attributes();
    attribute.push(text("coordinate_transformation_mode", "output_half_pixel"));
    attribute.push(text("mode", "max"));
    let out = run(&case, attribute);
    assert_close!("roialign max", out, case[3].1.clone(), dims(&case[3]));
}

#[test]
fn an_adaptive_sampling_ratio_is_refused_naming_it() {
    let case = node_case!("test_roialign_aligned_false");
    let message = refusal(&case, vec![number("sampling_ratio", 0)]);
    assert!(message.contains("sampling_ratio 0"), "{message}");
}

#[test]
fn an_unknown_pooling_mode_is_refused_naming_it() {
    let case = node_case!("test_roialign_aligned_false");
    let message = refusal(
        &case,
        vec![number("sampling_ratio", 2), text("mode", "min")],
    );
    assert!(message.contains("min"), "{message}");
}
