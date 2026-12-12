//! `LinearClassifier` lowers through a function body. Each worked example is computed by hand
//! from `op_linear_classifier.py:37-98` with dyadic values so every product and sum is exact in
//! any accumulation order, and each carries an altered expectation that must not match.

// the harness asserts on a successful lowering and evaluation, so a failure there is the test failure
#![allow(clippy::expect_used)]

use proxima_onnx::lower::{Lowered, lower_graph};
use proxima_onnx::messages::{
    AttributeProto, Dimension, DimensionValue, GraphProto, NodeProto, TensorShapeProto, TypeProto,
    TypeProtoTensor, TypeValue, ValueInfoProto,
};
use proxima_tensor::cpu::evaluate_named;
use proxima_tensor::op::ConstantLiteral;

const FLOAT_ELEMENT: i32 = 1;
const LABEL_ELEMENT: i32 = 7;
const SAMPLES: [ConstantLiteral; 6] = [1.0, 2.0, 3.0, 4.0, 0.0, -2.0];
const ZEROS: [ConstantLiteral; 6] = [0.0; 6];
// three classes over three features: rows [0.5, -1, 2], [1, 1, 0.5], [-1, 0, 0.25]
const THREE_CLASSES: [ConstantLiteral; 9] = [0.5, -1.0, 2.0, 1.0, 1.0, 0.5, -1.0, 0.0, 0.25];
const ONE_ROW: [ConstantLiteral; 3] = [0.5, -1.0, 2.0];

fn value_info<'a>(name: &'a str, element: i32, dims: &[i64]) -> ValueInfoProto<'a> {
    let dim = dims
        .iter()
        .map(|extent| Dimension {
            value: Some(DimensionValue::Value(*extent)),
            denotation: "",
        })
        .collect();
    ValueInfoProto {
        name,
        r#type: Some(TypeProto {
            value: Some(TypeValue::Tensor(TypeProtoTensor {
                elem_type: element,
                shape: Some(TensorShapeProto { dim }),
            })),
            ..TypeProto::default()
        }),
        ..ValueInfoProto::default()
    }
}

fn floats(name: &'static str, values: &[ConstantLiteral]) -> AttributeProto<'static> {
    AttributeProto {
        name,
        floats: values.to_vec(),
        ..AttributeProto::default()
    }
}

fn ints(name: &'static str, values: &[i64]) -> AttributeProto<'static> {
    AttributeProto {
        name,
        ints: values.to_vec(),
        ..AttributeProto::default()
    }
}

fn post_transform(named: &'static str) -> AttributeProto<'static> {
    AttributeProto {
        name: "post_transform",
        s: named.as_bytes(),
        ..AttributeProto::default()
    }
}

struct Case {
    attribute: Vec<AttributeProto<'static>>,
    input_element: i32,
    rows: i64,
    classes: i64,
    label_dims: Vec<i64>,
}

impl Case {
    fn new(attribute: Vec<AttributeProto<'static>>, classes: i64) -> Self {
        Self {
            attribute,
            input_element: FLOAT_ELEMENT,
            rows: 2,
            classes,
            label_dims: vec![2],
        }
    }

    fn node(&self) -> NodeProto<'_> {
        NodeProto {
            input: vec!["x"],
            output: vec!["labels", "scores"],
            op_type: "LinearClassifier",
            name: "classifier",
            domain: "ai.onnx.ml",
            attribute: self.attribute.clone(),
            ..NodeProto::default()
        }
    }

    fn graph(&self) -> GraphProto<'_> {
        GraphProto {
            node: vec![self.node()],
            name: "classifier_graph",
            input: vec![value_info("x", self.input_element, &[self.rows, 3])],
            output: vec![
                value_info("labels", LABEL_ELEMENT, &self.label_dims),
                value_info("scores", FLOAT_ELEMENT, &[self.rows, self.classes]),
            ],
            ..GraphProto::default()
        }
    }

    fn run(&self, data: &[ConstantLiteral]) -> (Vec<ConstantLiteral>, Vec<ConstantLiteral>) {
        let graph = self.graph();
        let lowered = lower_graph(&graph).expect("the classifier lowers");
        let named = named_inputs(&lowered, data);
        let outputs: Vec<_> = lowered
            .graph_outputs
            .iter()
            .map(|(_, output)| *output)
            .collect();
        let evaluated =
            evaluate_named(&lowered.program, &[], &named, &outputs).expect("the program evaluates");
        let words = |index: usize| {
            let (typed, _) = evaluated.get_typed(outputs[index]).expect("output present");
            typed.to_words().expect("the output has a word view")
        };
        (words(0), words(1))
    }

    fn refusal(&self) -> String {
        let graph = self.graph();
        lower_graph(&graph)
            .expect_err("the classifier is refused")
            .to_string()
    }
}

fn named_inputs<'lowered>(
    lowered: &'lowered Lowered,
    data: &'lowered [ConstantLiteral],
) -> Vec<(&'lowered str, &'lowered [ConstantLiteral])> {
    let mut named: Vec<(&str, &[ConstantLiteral])> = lowered
        .initializers
        .iter()
        .map(|(name, words)| (name.as_str(), words.as_slice()))
        .collect();
    named.push(("x", data));
    named
}

fn assert_outputs(
    case: &Case,
    data: &[ConstantLiteral],
    expected: (&[ConstantLiteral], &[ConstantLiteral]),
) {
    let (labels, scores) = case.run(data);
    assert_eq!(labels, expected.0, "labels");
    assert_eq!(scores, expected.1, "scores");
    let mut altered_labels = expected.0.to_vec();
    altered_labels[0] += 1.0;
    assert_ne!(labels, altered_labels, "an altered label must not match");
    let mut altered_scores = expected.1.to_vec();
    altered_scores[0] += 1.0;
    assert_ne!(scores, altered_scores, "an altered score must not match");
}

fn three_class_attributes(extra: Vec<AttributeProto<'static>>) -> Vec<AttributeProto<'static>> {
    let mut attribute = vec![
        floats("coefficients", &THREE_CLASSES),
        floats("intercepts", &[0.25, -0.5, 0.0]),
    ];
    attribute.extend(extra);
    attribute
}

#[test]
fn three_classes_score_each_row_and_pick_the_argmax_label() {
    // op_linear_classifier.py:42-43: row 0 scores [4.75, 4.0, -0.25], row 1 [-1.75, 2.5, -4.5]
    let attribute = three_class_attributes(vec![ints("classlabels_ints", &[10, 20, 30])]);
    let case = Case::new(attribute, 3);
    let scores = [4.75, 4.0, -0.25, -1.75, 2.5, -4.5];
    assert_outputs(&case, &SAMPLES, (&[10.0, 20.0], &scores));
}

#[test]
fn absent_class_labels_make_the_argmax_the_label() {
    // op_linear_classifier.py:77: no classlabels maps nothing, so the label is the column index
    let case = Case::new(three_class_attributes(vec![]), 3);
    let scores = [4.75, 4.0, -0.25, -1.75, 2.5, -4.5];
    assert_outputs(&case, &SAMPLES, (&[0.0, 1.0], &scores));
}

#[test]
fn integer_input_is_cast_to_float_before_scoring() {
    // op_linear_classifier.py:38-39 casts any non-double x to single precision first
    let attribute = three_class_attributes(vec![ints("classlabels_ints", &[10, 20, 30])]);
    let mut case = Case::new(attribute, 3);
    case.input_element = LABEL_ELEMENT;
    let scores = [4.75, 4.0, -0.25, -1.75, 2.5, -4.5];
    assert_outputs(&case, &SAMPLES, (&[10.0, 20.0], &scores));
}

#[test]
fn one_coefficient_row_and_two_labels_score_minus_s_then_s() {
    // op_linear_classifier.py:48-52: s = [4.75, -1.75] becomes [-4.75, 4.75, 1.75, -1.75]
    let attribute = vec![
        floats("coefficients", &ONE_ROW),
        floats("intercepts", &[0.25]),
        ints("classlabels_ints", &[3, 7]),
    ];
    let case = Case::new(attribute, 2);
    assert_outputs(&case, &SAMPLES, (&[7.0, 3.0], &[-4.75, 4.75, 1.75, -1.75]));
}

#[test]
fn logistic_of_zero_scores_is_one_half_and_ties_pick_the_first_column() {
    // op_linear_classifier.py:56-57 expit(0) = 0.5; np.argmax picks index 0 on a tie (:77)
    let attribute = vec![
        floats("coefficients", &ONE_ROW),
        ints("classlabels_ints", &[3, 7]),
        post_transform("LOGISTIC"),
    ];
    let case = Case::new(attribute, 2);
    assert_outputs(&case, &ZEROS, (&[3.0, 3.0], &[0.5, 0.5, 0.5, 0.5]));
}

#[test]
fn softmax_of_equal_scores_is_one_over_the_class_count() {
    // op_linear_classifier.py:58-65: four equal scores give exp(0) / 4 = 0.25 each
    let attribute = vec![
        floats("coefficients", &[0.0; 12]),
        ints("classlabels_ints", &[5, 6, 7, 8]),
        post_transform("SOFTMAX"),
    ];
    let case = Case::new(attribute, 4);
    assert_outputs(&case, &ZEROS, (&[5.0, 5.0], &[0.25; 8]));
}

#[test]
fn a_single_column_without_a_transform_thresholds_at_zero() {
    // op_linear_classifier.py:83-97: scores [4.75, -1.75] against 0 give int64 [1, 0]
    let attribute = vec![
        floats("coefficients", &ONE_ROW),
        floats("intercepts", &[0.25]),
    ];
    let case = Case::new(attribute, 1);
    assert_outputs(&case, &SAMPLES, (&[1.0, 0.0], &[4.75, -1.75]));
}

#[test]
fn a_single_column_with_a_label_selects_that_label_or_zero() {
    // op_linear_classifier.py:84-89: np.where(scores >= 0, classlabels_ints[0], 0)
    let attribute = vec![
        floats("coefficients", &ONE_ROW),
        floats("intercepts", &[0.25]),
        ints("classlabels_ints", &[9]),
    ];
    let case = Case::new(attribute, 1);
    assert_outputs(&case, &SAMPLES, (&[9.0, 0.0], &[4.75, -1.75]));
}

#[test]
fn a_single_logistic_column_thresholds_at_one_half() {
    // op_linear_classifier.py:83: any transform but NONE thresholds at 0.5, and expit(0) = 0.5
    let attribute = vec![floats("coefficients", &ONE_ROW), post_transform("LOGISTIC")];
    let case = Case::new(attribute, 1);
    let (labels, scores) = case.run(&[0.0, 0.0, 0.0, 4.0, 0.0, -2.0]);
    assert_eq!(labels, [1.0, 0.0], "labels");
    assert_eq!(scores[0], 0.5, "expit of zero");
    assert_ne!(labels, [0.0, 0.0], "an altered label must not match");
}

#[test]
fn string_class_labels_are_refused_naming_the_attribute() {
    let mut attribute = three_class_attributes(vec![]);
    attribute.push(AttributeProto {
        name: "classlabels_strings",
        strings: vec![b"a".as_slice(), b"b".as_slice(), b"c".as_slice()],
        ..AttributeProto::default()
    });
    let message = Case::new(attribute, 3).refusal();
    assert!(message.contains("classlabels_strings"), "{message}");
}

#[test]
fn a_label_beyond_two_to_the_twenty_fourth_is_refused_with_its_value() {
    let attribute = three_class_attributes(vec![ints("classlabels_ints", &[1, 2, 16_777_217])]);
    let message = Case::new(attribute, 3).refusal();
    assert!(message.contains("16777217"), "{message}");
}

#[test]
fn an_unlowered_post_transform_is_refused_by_name() {
    for named in ["SOFTMAX_ZERO", "PROBIT"] {
        let attribute = three_class_attributes(vec![post_transform(named)]);
        let message = Case::new(attribute, 3).refusal();
        assert!(message.contains(named), "{message}");
    }
}

#[test]
fn coefficients_not_divisible_by_the_features_are_refused_with_both_counts() {
    let attribute = vec![floats("coefficients", &[0.5, -1.0, 2.0, 1.0])];
    let message = Case::new(attribute, 1).refusal();
    assert!(
        message.contains("length 4") && message.contains("3 features"),
        "{message}"
    );
}

#[test]
fn a_label_count_that_differs_from_the_columns_is_refused_with_both() {
    let attribute = three_class_attributes(vec![ints("classlabels_ints", &[1, 2])]);
    let message = Case::new(attribute, 3).refusal();
    assert!(
        message.contains("2 class labels") && message.contains("3 score columns"),
        "{message}"
    );
}
