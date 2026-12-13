//! `SVMClassifier` Platt probabilities lower through a function body. The zero-logit cases are worked
//! by hand from `op_svm_classifier.py:20-97`: a logit of 0 makes every probability 0.5 and the coupling
//! stops in its first round. A clamped probability needs the iteration, which no hand derivation
//! carries through 100 rounds, so those cases replay `multiclass_probability` (`:20-54`) with a
//! straight single-width Rust port that breaks as the reference does; the logits are +-20, where
//! `exp(-20)` vanishes against 1 in any exponential, so the clamp branches do not lean on a libm.
//! Scores are compared by their bits.

// the harness asserts on a successful lowering and evaluation, so a failure there is the test failure
#![allow(clippy::expect_used)]

use proxima_onnx::lower::lower_graph;
use proxima_onnx::messages::{
    AttributeProto, Dimension, DimensionValue, GraphProto, NodeProto, TensorShapeProto, TypeProto,
    TypeProtoTensor, TypeValue, ValueInfoProto,
};
use proxima_tensor::cpu::evaluate_named;
use proxima_tensor::op::ConstantLiteral;

#[path = "support/svm_platt_port.rs"]
mod port;

use port::couple;

const FLOAT_ELEMENT: i32 = 1;
const INT64_ELEMENT: i32 = 7;
const LOW: ConstantLiteral = 1e-7;
const HIGH: ConstantLiteral = 0.9999999;
const HALF: ConstantLiteral = 0.5;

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
    columns: i64,
}

impl Case {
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
        let rows = data.len() as i64 / 2;
        let input = value_info("x", FLOAT_ELEMENT, &[rows, 2]);
        let lowered = lower_graph(&self.graph(&input, rows)).expect("the classifier lowers");
        let mut named: Vec<(&str, &[ConstantLiteral])> = lowered
            .initializers
            .iter()
            .map(|(name, words)| (name.as_str(), words.as_slice()))
            .collect();
        named.push(("x", data));
        let outputs: Vec<_> = lowered
            .graph_outputs
            .iter()
            .map(|(_, output_id)| *output_id)
            .collect();
        let evaluated =
            evaluate_named(&lowered.program, &[], &named, &outputs).expect("the program evaluates");
        let words = |index: usize| {
            let (typed, _) = evaluated.get_typed(outputs[index]).expect("output present");
            typed.to_words().expect("the output has a word view")
        };
        (words(0), bits(&words(1)))
    }

    fn refusal(&self) -> String {
        let input = value_info("x", FLOAT_ELEMENT, &[1, 2]);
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

fn two_class(logit: (ConstantLiteral, ConstantLiteral)) -> Attributes {
    let mut attribute = base(&[10, 20], &[2, 1], &[1.0, 2.0, -1.0]);
    attribute.push(floats("rho", &[-0.5]));
    attribute.push(floats("prob_a", &[logit.0]));
    attribute.push(floats("prob_b", &[logit.1]));
    attribute
}

fn three_class(slope: &[ConstantLiteral], offset: &[ConstantLiteral]) -> Attributes {
    let mut attribute = base(&[5, 6, 7], &[1, 1, 1], &[1.0, -1.0, 2.0, 2.0, 1.0, -2.0]);
    attribute.push(floats("rho", &[-1.0, -10.0, 5.0]));
    attribute.push(floats("prob_a", slope));
    attribute.push(floats("prob_b", offset));
    attribute
}

fn with_post(mut attribute: Attributes, named: &'static str) -> Attributes {
    replace(&mut attribute, text("post_transform", named));
    attribute
}

#[test]
fn zero_logits_give_one_half_each_and_the_vote_winner_names_the_label() {
    // op_svm_classifier.py:59 val = 0, :8 v = 1 / (1 + exp(-0)) = 0.5, :60 1 - 0.5; the votes of C1 give 10, 20, 20
    let case = Case {
        attribute: two_class((0.0, 0.0)),
        columns: 2,
    };
    let scores = [HALF; 6];
    case.assert_outputs(&TWO_CLASS_ROWS, (&[10.0, 20.0, 20.0], &scores));
}

#[test]
fn with_probabilities_all_positive_coefficients_no_longer_force_the_second_label() {
    // op_svm_classifier.py:112-117: has_proba skips the :113 rule, so the vote winner (class 0) names the label
    let mut attribute = two_class((0.0, 0.0));
    replace(&mut attribute, floats("coefficients", &[1.0, 2.0, 0.5]));
    let case = Case {
        attribute,
        columns: 2,
    };
    case.assert_outputs(&[2.0, 1.0], (&[10.0], &[HALF, HALF]));
}

#[test]
fn a_pair_score_of_zero_with_a_logit_of_zero_stays_one_half_each() {
    // op_svm_classifier.py:161 s = +0.0 on the third row; 0 * 40 + 0 = 0, so :60 gives 0.5 although prob_a is not 0
    let case = Case {
        attribute: two_class((40.0, 0.0)),
        columns: 2,
    };
    let (labels, scores) = case.run(&[1.0, 0.5]);
    assert_eq!(labels, [20.0]);
    assert_eq!(scores, bits(&[HALF, HALF]));
    assert_ne!(
        scores,
        bits(&[HALF, LOW]),
        "the second probability is not clamped"
    );
}

fn clamped_two_class(low_first: bool) -> Vec<ConstantLiteral> {
    let (first, second) = match low_first {
        true => (LOW, HIGH),
        false => (HIGH, LOW),
    };
    couple(&[vec![0.0, first], vec![second, 0.0]], 0.0025)
}

#[test]
fn clamped_probabilities_follow_the_reference_coupling_in_both_directions() {
    // op_svm_classifier.py:181-184: logit +20 clamps val1 = 0 up to 1e-7 and its complement is 0.9999999; -20 the reverse
    let case = Case {
        attribute: two_class((40.0, 0.0)),
        columns: 2,
    };
    let wanted: Vec<ConstantLiteral> = [clamped_two_class(true), clamped_two_class(false)].concat();
    case.assert_outputs(&[2.0, 1.0, 1.0, 0.0], (&[10.0, 20.0], &wanted));
    assert_ne!(clamped_two_class(true), clamped_two_class(false));
}

#[test]
fn a_high_clamp_complements_to_one_e_minus_seven_not_to_the_single_width_difference() {
    // op_svm_classifier.py:182-184: min(val2, 1 - 1e-7) returns the Python float, so 1 - val2 is 1e-7 after the wide subtraction
    let single_width_complement = 1.0 - HIGH;
    assert_ne!(single_width_complement.to_bits(), LOW.to_bits());
    let wrong = couple(
        &[vec![0.0, HIGH], vec![single_width_complement, 0.0]],
        0.0025,
    );
    let case = Case {
        attribute: two_class((40.0, 0.0)),
        columns: 2,
    };
    let (_, got) = case.run(&[1.0, 0.0]);
    assert_ne!(
        got,
        bits(&wrong),
        "the single-width complement is the wrong route"
    );
    assert_eq!(got, bits(&clamped_two_class(false)));
}

#[test]
fn three_classes_couple_one_clamped_pair_in_each_direction_and_a_half() {
    // op_svm_classifier.py:20-54 over logits +20, 0, -20 (pairs 01, 02, 12), all pair scores being 0 at x = [2, 1]
    let attribute = three_class(&[1.0, 1.0, 1.0], &[20.0, 0.0, -20.0]);
    let case = Case {
        attribute,
        columns: 3,
    };
    let rates = [
        vec![0.0, LOW, HALF],
        vec![HIGH, 0.0, HIGH],
        vec![HALF, LOW, 0.0],
    ];
    let wanted = couple(&rates, 0.0016666667);
    assert!(wanted.iter().all(|share| share.is_finite()));
    case.assert_outputs(&[2.0, 1.0], (&[7.0], &wanted));
}

#[test]
fn three_zero_logits_couple_the_all_half_matrix() {
    // op_svm_classifier.py:27-54: every rate is 0.5, so Q = [[.5,-.5,-.5],[-.5,.5,-.25],[-.5,-.25,.5]] and the rounds run
    let attribute = three_class(&[0.0, 0.0, 0.0], &[0.0, 0.0, 0.0]);
    let half_rates = vec![vec![HALF; 3]; 3];
    let wanted = couple(&half_rates, 0.0016666667);
    let case = Case {
        attribute,
        columns: 3,
    };
    case.assert_outputs(&[2.0, 1.0], (&[7.0], &wanted));
}

#[test]
fn probit_writes_one_column_per_class_over_the_probabilities() {
    // op_svm_classifier.py:64-67: two probabilities of 0.5 give 2 * 0.5 - 1 = 0 and erf_inv(0) = 0
    let case = Case {
        attribute: with_post(two_class((0.0, 0.0)), "PROBIT"),
        columns: 2,
    };
    case.assert_outputs(&[1.0, 0.5], (&[20.0], &[0.0, 0.0]));
}

#[test]
fn softmax_writes_one_column_per_class_over_the_probabilities() {
    // op_svm_classifier.py:70-71: softmax of [0.5, 0.5] is exp(0) / 2 each
    let case = Case {
        attribute: with_post(two_class((0.0, 0.0)), "SOFTMAX"),
        columns: 2,
    };
    case.assert_outputs(&[1.0, 0.5], (&[20.0], &[HALF, HALF]));
}

#[test]
fn probabilities_are_ignored_without_support_vectors() {
    // op_svm_classifier.py:300-304: the probability branch needs mode SVM_SVC; linear mode keeps its scores
    let attribute = vec![
        ints("classlabels_ints", &[3, 7]),
        floats("coefficients", &[1.0, 0.0, 0.0, -1.0]),
        floats("rho", &[0.5]),
        floats("prob_a", &[1.0]),
        floats("prob_b", &[0.0]),
    ];
    let case = Case {
        attribute,
        columns: 2,
    };
    case.assert_outputs(&[2.0, 1.0], (&[3.0], &[2.5, -0.5]));
}

#[test]
fn logistic_is_still_refused_over_probabilities() {
    let message = Case {
        attribute: with_post(two_class((0.0, 0.0)), "LOGISTIC"),
        columns: 2,
    }
    .refusal();
    assert_names(&message, &["SVMClassifier", "LOGISTIC"]);
}

#[test]
fn short_probability_lists_are_refused_naming_both() {
    let mut attribute = two_class((1.0, 0.0));
    replace(&mut attribute, floats("prob_b", &[]));
    let message = Case {
        attribute,
        columns: 2,
    }
    .refusal();
    assert_names(&message, &["prob_a has 1", "prob_b has 0", "1 class pairs"]);
}

#[test]
fn eight_classes_are_refused_naming_the_iteration() {
    let labels: Vec<i64> = (1..=8).collect();
    let mut attribute = base(&labels, &[1; 8], &[0.5; 56]);
    replace(&mut attribute, floats("support_vectors", &[1.0; 16]));
    attribute.push(floats("rho", &[0.0; 28]));
    attribute.push(floats("prob_a", &[1.0; 28]));
    attribute.push(floats("prob_b", &[0.0; 28]));
    let message = Case {
        attribute,
        columns: 8,
    }
    .refusal();
    assert_names(
        &message,
        &[
            "SVMClassifier",
            "prob_a/prob_b",
            "8 classes",
            "multiclass_probability iteration",
        ],
    );
}
