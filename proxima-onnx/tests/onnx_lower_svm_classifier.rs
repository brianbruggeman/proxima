//! `SVMClassifier` votes lower through a function body. Each worked example is computed by hand
//! from `op_svm_classifier.py:123-333` with integers and dyadic fractions, so every product and
//! sum is exact in any accumulation order, and each carries an altered expectation that must not
//! match. Scores are compared by their bits so a negative zero is told from a positive one.

// the harness asserts on a successful lowering and evaluation, so a failure there is the test failure
#![allow(clippy::expect_used)]

use proxima_onnx::lower::lower_graph;
use proxima_onnx::messages::{
    AttributeProto, Dimension, DimensionValue, GraphProto, NodeProto, TensorShapeProto, TypeProto,
    TypeProtoTensor, TypeValue, ValueInfoProto,
};
use proxima_tensor::cpu::evaluate_named;
use proxima_tensor::op::ConstantLiteral;

const FLOAT_ELEMENT: i32 = 1;
const INT64_ELEMENT: i32 = 7;

type Attributes = Vec<AttributeProto<'static>>;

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

fn text(name: &'static str, value: &'static str) -> AttributeProto<'static> {
    AttributeProto {
        name,
        s: value.as_bytes(),
        ..AttributeProto::default()
    }
}

fn replace(attribute: &mut Attributes, entry: AttributeProto<'static>) {
    attribute.retain(|held| held.name != entry.name);
    attribute.push(entry);
}

fn bits(values: &[ConstantLiteral]) -> Vec<u32> {
    values.iter().map(|word| word.to_bits()).collect()
}

struct Case {
    attribute: Attributes,
    element: i32,
    features: i64,
    columns: i64,
}

impl Case {
    fn new(attribute: Attributes, columns: i64) -> Self {
        Self {
            attribute,
            element: FLOAT_ELEMENT,
            features: 2,
            columns,
        }
    }

    fn graph<'a>(&self, input: &'a ValueInfoProto<'a>, rows: i64) -> GraphProto<'a> {
        let node = NodeProto {
            input: vec!["x"],
            output: vec!["labels", "scores"],
            op_type: "SVMClassifier",
            name: "classifier",
            domain: "ai.onnx.ml",
            attribute: self.attribute.clone(),
            ..NodeProto::default()
        };
        GraphProto {
            node: vec![node],
            name: "classifier_graph",
            input: vec![input.clone()],
            output: vec![
                value_info("labels", INT64_ELEMENT, &[rows]),
                value_info("scores", FLOAT_ELEMENT, &[rows, self.columns]),
            ],
            ..GraphProto::default()
        }
    }

    fn run(&self, data: &[ConstantLiteral]) -> (Vec<ConstantLiteral>, Vec<u32>) {
        let rows = data.len() as i64 / self.features;
        let input = value_info("x", self.element, &[rows, self.features]);
        let lowered = lower_graph(&self.graph(&input, rows)).expect("the classifier lowers");
        let mut named: Vec<(&str, &[ConstantLiteral])> = lowered
            .initializers
            .iter()
            .map(|(name, words)| (name.as_str(), words.as_slice()))
            .collect();
        named.push(("x", data));
        let outputs: Vec<_> = lowered.graph_outputs.iter().map(|(_, id)| *id).collect();
        let evaluated =
            evaluate_named(&lowered.program, &[], &named, &outputs).expect("the program evaluates");
        let words = |index: usize| {
            let (typed, _) = evaluated.get_typed(outputs[index]).expect("output present");
            typed.to_words().expect("the output has a word view")
        };
        (words(0), bits(&words(1)))
    }

    fn refusal(&self) -> String {
        let input = value_info("x", self.element, &[1, self.features]);
        lower_graph(&self.graph(&input, 1))
            .expect_err("the classifier is refused")
            .to_string()
    }

    fn assert_outputs(
        &self,
        data: &[ConstantLiteral],
        (labels, scores): (&[ConstantLiteral], &[ConstantLiteral]),
    ) {
        let (got_labels, got_scores) = self.run(data);
        let wanted = bits(scores);
        assert_eq!(got_labels, labels, "labels");
        assert_eq!(got_scores, wanted, "score words");
        let mut other_labels = labels.to_vec();
        other_labels[0] += 1.0;
        assert_ne!(got_labels, other_labels, "an altered label must not match");
        let mut other_scores = wanted;
        other_scores[0] ^= 1;
        assert_ne!(got_scores, other_scores, "an altered word must not match");
    }
}

fn assert_names(message: &str, words: &[&str]) {
    for word in words {
        assert!(message.contains(word), "{word:?} missing from: {message}");
    }
}

const VECTORS: [ConstantLiteral; 6] = [1.0, 0.0, 0.0, 1.0, 1.0, 1.0];
const TWO_CLASS_ROWS: [ConstantLiteral; 6] = [2.0, 1.0, 1.0, 0.0, 1.0, 0.5];

fn base(labels: &[i64], counts: &[i64], weights: &[ConstantLiteral]) -> Attributes {
    vec![
        ints("classlabels_ints", labels),
        text("kernel_type", "LINEAR"),
        floats("kernel_params", &[0.0, 0.0, 0.0]),
        text("post_transform", "NONE"),
        floats("support_vectors", &VECTORS),
        ints("vectors_per_class", counts),
        floats("coefficients", weights),
    ]
}

fn two_class(rho: ConstantLiteral) -> Attributes {
    let mut attribute = base(&[10, 20], &[2, 1], &[1.0, 2.0, -1.0]);
    attribute.push(floats("rho", &[rho]));
    attribute
}

fn three_class(rho: &[ConstantLiteral]) -> Attributes {
    let mut attribute = base(&[5, 6, 7], &[1, 1, 1], &[1.0, -1.0, 2.0, 2.0, 1.0, -2.0]);
    attribute.push(floats("rho", rho));
    attribute
}

fn with_post(mut attribute: Attributes, named: &'static str) -> Attributes {
    replace(&mut attribute, text("post_transform", named));
    attribute
}

#[test]
fn two_classes_vote_and_write_minus_s_then_s() {
    // op_svm_classifier.py:161-166 and :95: s = 0.5, -0.5, +0.0 give votes for 0, 1, 1 and [-s, s]
    let case = Case::new(two_class(-0.5), 2);
    let scores = [-0.5, 0.5, 0.5, -0.5, -0.0, 0.0];
    case.assert_outputs(&TWO_CLASS_ROWS, (&[10.0, 20.0, 20.0], &scores));
}

#[test]
fn a_tied_score_of_zero_votes_for_the_second_class() {
    // op_svm_classifier.py:163-166: s = +0.0 is not positive, and negating it gives the -0.0 first column
    let (labels, scores) = Case::new(two_class(-0.5), 2).run(&[1.0, 0.5]);
    let (negative, positive): (ConstantLiteral, ConstantLiteral) = (-0.0, 0.0);
    assert_eq!(labels, [20.0]);
    assert_eq!(scores, bits(&[negative, positive]));
    assert_ne!(
        scores,
        bits(&[positive, positive]),
        "the first column is not 0 - s"
    );
}

#[test]
fn all_positive_coefficients_force_the_second_label() {
    // op_svm_classifier.py:113-114: min(coefficients) >= 0 and one vote gives classlabels[1] whoever won
    let mut attribute = base(&[10, 20], &[2, 1], &[1.0, 2.0, 0.5]);
    attribute.push(floats("rho", &[-0.5]));
    let case = Case::new(attribute, 2);
    case.assert_outputs(&[2.0, 1.0], (&[20.0], &[-5.0, 5.0]));
}

#[test]
fn three_classes_count_pairwise_votes_with_the_first_maximum_winning_ties() {
    // op_svm_classifier.py:152-166: rows give votes [2,0,1], [1,1,1] (a tie) and [0,2,1]
    let case = Case::new(three_class(&[0.5, -0.5, 0.0]), 3);
    let rows = [2.0, 1.0, -1.0, -1.0, -1.0, 0.0];
    let scores = [1.5, 9.5, -5.0, 0.5, -6.5, 3.0, -0.5, -4.5, 2.0];
    case.assert_outputs(&rows, (&[5.0, 5.0, 6.0], &scores));
}

#[test]
fn a_poly_kernel_scores_each_pair_through_its_support_chain() {
    // op_svm_helper.py:54-57 at x = [1,3]: kernels 9, 4, 6.25; s1 = 9 - 2, s2 = 2 * 6.25, s = (-1 + 7) + 12.5
    let mut attribute = base(&[10, 20], &[2, 1], &[1.0, -0.5, 2.0]);
    replace(&mut attribute, text("kernel_type", "POLY"));
    replace(&mut attribute, floats("kernel_params", &[0.5, 1.0, 2.0]));
    let vectors = [1.0, 1.0, 2.0, 0.0, 0.0, 1.0];
    replace(&mut attribute, floats("support_vectors", &vectors));
    attribute.push(floats("rho", &[-1.0]));
    let case = Case::new(attribute, 2);
    case.assert_outputs(&[1.0, 3.0], (&[10.0], &[-18.5, 18.5]));
}

#[test]
fn softmax_of_one_pairwise_score_of_zero_is_one_half_each() {
    // op_svm_classifier.py:85-86 softmax([-0.0, 0.0]) = exp(0) / 2
    let case = Case::new(with_post(two_class(-0.5), "SOFTMAX"), 2);
    case.assert_outputs(&[1.0, 0.5], (&[20.0], &[0.5, 0.5]));
}

#[test]
fn softmax_zero_of_one_pairwise_score_of_zero_is_one_half_each() {
    // op_svm_classifier.py:87-90 and _common_classifier.py:26-27: a zero sum writes 0.5
    let case = Case::new(with_post(two_class(-0.5), "SOFTMAX_ZERO"), 2);
    case.assert_outputs(&[1.0, 0.5], (&[20.0], &[0.5, 0.5]));
}

#[test]
fn probit_of_one_pairwise_score_keeps_one_column() {
    // op_svm_classifier.py:76-77 returns before :91-94, so the raise is dead: probit(0.5) = 1.41421356 * erf_inv(0) = 0
    let case = Case::new(with_post(two_class(-0.5), "PROBIT"), 1);
    case.assert_outputs(&[2.0, 1.0], (&[10.0], &[0.0]));
}

#[test]
fn softmax_over_three_equal_scores_is_one_third_each() {
    // op_svm_classifier.py:70-71: rho [-1,-10,5] zero all three pair scores, so exp(0) / 3 and votes [0,1,2]
    let case = Case::new(with_post(three_class(&[-1.0, -10.0, 5.0]), "SOFTMAX"), 3);
    let third: ConstantLiteral = 1.0 / 3.0;
    case.assert_outputs(&[2.0, 1.0], (&[7.0], &[third, third, third]));
}

#[test]
fn softmax_zero_over_three_zero_scores_is_one_half_each() {
    // op_svm_classifier.py:72-73: every score is inside the zero band, the sum is 0, so 0.5
    let attribute = with_post(three_class(&[-1.0, -10.0, 5.0]), "SOFTMAX_ZERO");
    let case = Case::new(attribute, 3);
    case.assert_outputs(&[2.0, 1.0], (&[7.0], &[0.5, 0.5, 0.5]));
}

#[test]
fn probit_over_three_scores_of_one_half_is_zero() {
    // op_svm_classifier.py:65-67: rho [-0.5,-9.5,5.5] make every pair score 0.5, and 2 * 0.5 - 1 = 0
    let case = Case::new(with_post(three_class(&[-0.5, -9.5, 5.5]), "PROBIT"), 3);
    case.assert_outputs(&[2.0, 1.0], (&[5.0], &[0.0, 0.0, 0.0]));
}

fn per_class(rho: ConstantLiteral, labels: &[i64], weights: &[ConstantLiteral]) -> Attributes {
    vec![
        ints("classlabels_ints", labels),
        floats("coefficients", weights),
        floats("rho", &[rho]),
        text("post_transform", "NONE"),
    ]
}

#[test]
fn without_supports_each_class_scores_rho_plus_its_coefficient_row() {
    // op_svm_classifier.py:124-130 and :116: [2.5, -0.5] and [-2.5, 2.5]; a negative weight keeps the vote winner
    let case = Case::new(per_class(0.5, &[3, 7], &[1.0, 0.0, 0.0, -1.0]), 2);
    let scores = [2.5, -0.5, -2.5, 2.5];
    case.assert_outputs(&[2.0, 1.0, -3.0, -2.0], (&[3.0, 7.0], &scores));
}

#[test]
fn without_supports_a_single_rho_and_three_labels_sign_the_best_score() {
    // op_svm_classifier.py:118-120: the label is 1 when the best score is above 0 and 0 otherwise
    let attribute = per_class(-2.0, &[4, 5, 6], &[1.0, 0.0, 0.0, 1.0, -1.0, -1.0]);
    let case = Case::new(attribute, 3);
    let scores = [0.0, -1.0, -5.0, -4.0, -5.0, 3.0];
    case.assert_outputs(&[2.0, 1.0, -2.0, -3.0], (&[0.0, 1.0], &scores));
}

#[test]
fn logistic_is_refused_naming_the_transform() {
    let message = Case::new(with_post(two_class(-0.5), "LOGISTIC"), 2).refusal();
    assert_names(&message, &["SVMClassifier", "LOGISTIC"]);
}

#[test]
fn a_negative_poly_degree_is_refused_naming_it() {
    let mut attribute = two_class(-0.5);
    replace(&mut attribute, text("kernel_type", "POLY"));
    replace(&mut attribute, floats("kernel_params", &[0.5, 1.0, -2.0]));
    let message = Case::new(attribute, 2).refusal();
    assert_names(
        &message,
        &["SVMClassifier", "POLY", "negative", "degree -2"],
    );
}

#[test]
fn a_negative_degree_is_never_read_by_other_kernels() {
    // op_svm_helper.py:53-67: only the POLY branch reads degree_
    let mut attribute = two_class(-0.5);
    replace(&mut attribute, floats("kernel_params", &[0.5, 1.0, -2.0]));
    let case = Case::new(attribute, 2);
    case.assert_outputs(&[2.0, 1.0], (&[10.0], &[-0.5, 0.5]));
}

#[test]
fn an_integer_input_is_refused_naming_its_type() {
    let mut case = Case::new(two_class(-0.5), 2);
    case.element = INT64_ELEMENT;
    assert_names(
        &case.refusal(),
        &["SVMClassifier", "X", "int64", "floating"],
    );
}

#[test]
fn platt_probabilities_are_refused_naming_the_iteration() {
    let mut attribute = two_class(-0.5);
    attribute.push(floats("prob_a", &[1.0]));
    attribute.push(floats("prob_b", &[0.0]));
    let message = Case::new(attribute, 2).refusal();
    assert_names(
        &message,
        &["prob_a/prob_b", "multiclass_probability iteration"],
    );
}

#[test]
fn string_labels_are_refused_naming_the_attribute() {
    let mut attribute = two_class(-0.5);
    attribute.retain(|held| held.name != "classlabels_ints");
    attribute.push(AttributeProto {
        name: "classlabels_strings",
        strings: vec![b"a", b"b"],
        ..AttributeProto::default()
    });
    let message = Case::new(attribute, 2).refusal();
    assert_names(&message, &["classlabels_strings"]);
}

#[test]
fn vectors_per_class_that_do_not_match_the_labels_are_refused_naming_it() {
    let mut attribute = two_class(-0.5);
    replace(&mut attribute, ints("vectors_per_class", &[3]));
    let message = Case::new(attribute, 2).refusal();
    assert_names(&message, &["vectors_per_class", "1 vectors_per_class"]);
}

#[test]
fn a_short_rho_is_refused_naming_it() {
    let mut attribute = three_class(&[0.5, -0.5, 0.0]);
    replace(&mut attribute, floats("rho", &[0.5, -0.5]));
    let message = Case::new(attribute, 3).refusal();
    assert_names(&message, &["rho", "2 entries", "3 class pairs"]);
}
