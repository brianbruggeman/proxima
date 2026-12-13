//! `NonMaxSuppression` folds at lower time when its five inputs are constants: `selected_indices`
//! is checked against the ONNX node-test tensors for element type and values, each with an
//! altered expectation that must not match. A `scores` input computed at run time is refused by
//! name.

// the harness asserts on a successful lowering and evaluation, so a failure there is the test failure
#![allow(clippy::expect_used)]

use proxima_onnx::lower::{element_format, lower_graph};
use proxima_onnx::messages::{
    GraphProto, NodeProto, TensorProto, TypeProto, TypeProtoTensor, TypeValue, ValueInfoProto,
};
use proxima_onnx::{LowerError, decode_numeric_tensor, decode_tensor};
use proxima_tensor::cpu::evaluate_named;
use proxima_tensor::op::ConstantLiteral;

const INPUTS: [&str; 5] = [
    "boxes",
    "scores",
    "max_output_boxes_per_class",
    "iou_threshold",
    "score_threshold",
];

macro_rules! node_tensor {
    ($name:literal, $file:literal) => {{
        let bytes: &[u8] =
            include_bytes!(concat!("fixtures/node_tensors/", $name, ".", $file, ".pb"));
        decode_tensor(bytes).expect("fixture is a TensorProto")
    }};
}

macro_rules! node_inputs {
    ($name:literal) => {
        [
            node_tensor!($name, "input_0"),
            node_tensor!($name, "input_1"),
            node_tensor!($name, "input_2"),
            node_tensor!($name, "input_3"),
            node_tensor!($name, "input_4"),
        ]
    };
}

fn suppression_node() -> NodeProto<'static> {
    NodeProto {
        input: INPUTS.to_vec(),
        output: vec!["selected_indices"],
        op_type: "NonMaxSuppression",
        name: "suppress",
        ..NodeProto::default()
    }
}

fn typed_output<'a>(want: &TensorProto<'_>) -> ValueInfoProto<'a> {
    ValueInfoProto {
        name: "selected_indices",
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

fn run_suppression(
    inputs: &[TensorProto<'static>; 5],
    want: &TensorProto<'_>,
) -> (proxima_tensor::cpu::TypedBuffer, Vec<ConstantLiteral>) {
    let graph = GraphProto {
        node: vec![suppression_node()],
        name: "suppression_graph",
        initializer: INPUTS
            .iter()
            .zip(inputs)
            .map(|(name, tensor)| TensorProto {
                name,
                ..tensor.clone()
            })
            .collect(),
        output: vec![typed_output(want)],
        ..GraphProto::default()
    };
    let lowered = lower_graph(&graph).expect("NonMaxSuppression lowers over constant inputs");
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

fn assert_selected(inputs: &[TensorProto<'static>; 5], want: &TensorProto<'_>) {
    let (typed, words) = run_suppression(inputs, want);
    let declared = element_format(want.data_type)
        .expect("the fixture's element type is known")
        .to_dtype()
        .expect("the fixture's element type has a dtype");
    assert_eq!(typed.dtype(), declared, "selected_indices element type");
    let expected = decode_numeric_tensor(want).expect("fixture decodes");
    assert_eq!(words, expected, "selected_indices values");
    let mut altered = expected;
    if let Some(first) = altered.last_mut() {
        *first += 1.0;
    }
    assert_ne!(words, altered, "an altered expectation must not match");
}

#[test]
fn two_classes_select_the_best_two_boxes_per_class() {
    let inputs = node_inputs!("test_nonmaxsuppression_two_classes");
    let want = node_tensor!("test_nonmaxsuppression_two_classes", "output_0");
    assert_selected(&inputs, &want);
}

#[test]
fn an_iou_exactly_at_the_threshold_does_not_suppress() {
    let inputs = node_inputs!("test_nonmaxsuppression_iou_threshold_boundary");
    let want = node_tensor!("test_nonmaxsuppression_iou_threshold_boundary", "output_0");
    assert_selected(&inputs, &want);
}

#[test]
fn a_raised_iou_threshold_changes_the_selection() {
    let mut inputs = node_inputs!("test_nonmaxsuppression_iou_threshold_boundary");
    let want = node_tensor!("test_nonmaxsuppression_iou_threshold_boundary", "output_0");
    let (_, kept) = run_suppression(&inputs, &want);
    inputs[3] = TensorProto {
        float_data: vec![0.0],
        raw_data: None,
        ..inputs[3].clone()
    };
    let (_, suppressed) = run_suppression(&inputs, &want);
    assert_ne!(
        kept, suppressed,
        "a zero IoU threshold suppresses the overlap"
    );
}

#[test]
fn nms_over_computed_scores_is_refused_by_name() {
    let [boxes, scores, limit, iou, floor] = node_inputs!("test_nonmaxsuppression_two_classes");
    let tensors = [boxes, limit, iou, floor];
    let names = [INPUTS[0], INPUTS[2], INPUTS[3], INPUTS[4]];
    let mut initializer: Vec<TensorProto<'static>> = names
        .iter()
        .zip(tensors)
        .map(|(name, tensor)| TensorProto { name, ..tensor })
        .collect();
    initializer.push(TensorProto {
        name: "raw_scores",
        ..scores
    });
    let graph = GraphProto {
        node: vec![
            NodeProto {
                input: vec!["raw_scores"],
                output: vec!["scores"],
                op_type: "Sigmoid",
                name: "sigmoid",
                ..NodeProto::default()
            },
            suppression_node(),
        ],
        name: "suppression_graph",
        initializer,
        output: vec![ValueInfoProto {
            name: "selected_indices",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    };
    let error = lower_graph(&graph).expect_err("computed scores have no lower-time values");
    let LowerError::UnsupportedShape {
        op_type, reason, ..
    } = &error
    else {
        panic!("expected a named refusal, got {error:?}");
    };
    assert_eq!(op_type, "NonMaxSuppression");
    assert!(
        reason.contains("depends on the scores' values"),
        "refusal names why: {reason}"
    );
}
