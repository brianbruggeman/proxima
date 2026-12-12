//! `LinearClassifier` post transforms `SOFTMAX_ZERO` and `PROBIT`, computed by hand from
//! `_common_classifier.py:15-30` and `:59-72` over identity coefficients (scores equal the input)
//! at points where every step is exact, plus tolerance cases where exp and log words cannot be
//! derived by hand. Each case carries an altered expectation that must not match.

// the harness asserts on a successful lowering and evaluation, so a failure there is the test failure
#![allow(clippy::expect_used)]

use proxima_onnx::lower::{Lowered, lower_graph};
use proxima_onnx::messages::{
    AttributeProto, Dimension, DimensionValue, GraphProto, NodeProto, TensorShapeProto, TypeProto,
    TypeProtoTensor, TypeValue, ValueInfoProto,
};
use proxima_tensor::cpu::evaluate_named;
use proxima_tensor::op::ConstantLiteral;

const NARROW_ELEMENT: i32 = 1;
const WIDE_ELEMENT: i32 = 11;
const LABEL_ELEMENT: i32 = 7;
const IDENTITY: [ConstantLiteral; 9] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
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
    classes: i64,
}

impl Case {
    fn new(named: &'static str, classes: i64) -> Self {
        let coefficients = match classes {
            3 => floats("coefficients", &IDENTITY),
            _ => floats("coefficients", &ONE_ROW),
        };
        let labels = [10, 20, 30];
        Self {
            attribute: vec![
                coefficients,
                ints("classlabels_ints", &labels[..classes as usize]),
                post_transform(named),
            ],
            input_element: NARROW_ELEMENT,
            classes,
        }
    }

    fn graph(&self) -> GraphProto<'_> {
        let node = NodeProto {
            input: vec!["x"],
            output: vec!["labels", "scores"],
            op_type: "LinearClassifier",
            name: "classifier",
            domain: "ai.onnx.ml",
            attribute: self.attribute.clone(),
            ..NodeProto::default()
        };
        GraphProto {
            node: vec![node],
            name: "classifier_graph",
            input: vec![value_info("x", self.input_element, &[2, 3])],
            output: vec![
                value_info("labels", LABEL_ELEMENT, &[2]),
                value_info("scores", NARROW_ELEMENT, &[2, self.classes]),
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
        lower_graph(&self.graph())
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

fn close(
    actual: &[ConstantLiteral],
    expected: &[ConstantLiteral],
    tolerance: ConstantLiteral,
) -> bool {
    actual.len() == expected.len()
        && actual
            .iter()
            .zip(expected)
            .all(|(left, right)| (left - right).abs() <= tolerance)
}

fn assert_exact(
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

#[test]
fn softmax_zero_of_all_zero_scores_is_one_half_and_ties_pick_the_first_column() {
    // _common_classifier.py:26-27: a zero sum sets every entry to 0.5
    let case = Case::new("SOFTMAX_ZERO", 3);
    assert_exact(&case, &[0.0; 6], (&[10.0, 10.0], &[0.5; 6]));
}

#[test]
fn softmax_zero_scales_by_the_row_max_and_zeroes_stay_zero() {
    // :20-29: [2,2,0] -> exp(0), exp(0), 0 * exp(-2) = 0, sum 2; [0,0,3] -> 0, 0, exp(0), sum 1
    let case = Case::new("SOFTMAX_ZERO", 3);
    let data = [2.0, 2.0, 0.0, 0.0, 0.0, 3.0];
    let expected = [0.5, 0.5, 0.0, 0.0, 0.0, 1.0];
    assert_exact(&case, &data, (&[10.0, 30.0], &expected));
}

#[test]
fn softmax_zero_scales_a_near_zero_entry_by_exp_of_minus_the_max() {
    // :24 v * exp(-v_max) for |v| <= 1e-7: 2^-30 * exp(-1) = 3.42614e-10, not exp(2^-30 - 1) = 0.3679
    let case = Case::new("SOFTMAX_ZERO", 3);
    let tiny = 1.0 / 1_073_741_824.0;
    let (_, scores) = case.run(&[tiny, 1.0, 0.0, 0.0, 0.0, 0.0]);
    assert!(
        close(&scores[..3], &[3.42614e-10, 1.0, 0.0], 1e-12),
        "{scores:?}"
    );
    let wrong_branch = [0.3678794, 1.0, 0.0];
    assert!(
        !close(&scores[..3], &wrong_branch, 1e-3),
        "the wrong branch must not match"
    );
    assert!(close(&scores[3..], &[0.5, 0.5, 0.5], 0.0), "{scores:?}");
}

#[test]
fn softmax_zero_on_a_binary_pair_of_zero_scores_is_one_half_each() {
    // op_linear_classifier.py:48-52 pairs s = 0 as [-0, 0]; _common_classifier.py:26-27 gives 0.5
    let case = Case::new("SOFTMAX_ZERO", 2);
    let (_, scores) = case.run(&[0.0; 6]);
    assert_eq!(scores, [0.5; 4], "all-zero scores");
    assert_ne!(
        scores,
        [0.5, 0.5, 0.5, 0.0],
        "an altered score must not match"
    );
}

#[test]
fn probit_of_one_half_zero_and_one_is_zero() {
    // :62-63 x == 0 returns 0 at val 0 (t = -1) and val 1 (t = 1); val 0.5 gives log(1) = 0 and
    // v3 = -v + sqrt(v * v) = 0, so every word is zero
    let case = Case::new("PROBIT", 3);
    let data = [0.5, 0.0, 1.0, 0.5, 0.5, 0.5];
    assert_exact(&case, &data, (&[10.0, 10.0], &[0.0; 6]));
}

#[test]
fn probit_takes_the_sign_of_two_v_minus_one() {
    // :60-68 at val 0.75 and 0.25: erf_inv approximation times 1.41421356 = +-0.6745742457
    let case = Case::new("PROBIT", 3);
    let (labels, scores) = case.run(&[0.75, 0.25, 0.5, 0.25, 0.75, 0.5]);
    let expected = [
        0.674_574_2,
        -0.674_574_2,
        0.0,
        -0.674_574_2,
        0.674_574_2,
        0.0,
    ];
    assert!(close(&scores, &expected, 1e-5), "{scores:?}");
    assert_eq!(labels, [10.0, 20.0], "labels");
    let flipped = [
        -0.674_574_2,
        0.674_574_2,
        0.0,
        0.674_574_2,
        -0.674_574_2,
        0.0,
    ];
    assert!(
        !close(&scores, &flipped, 1e-5),
        "the opposite sign must not match"
    );
}

#[test]
fn wide_scores_are_refused_naming_the_softmax_zero_constant() {
    let mut case = Case::new("SOFTMAX_ZERO", 3);
    case.input_element = WIDE_ELEMENT;
    let message = case.refusal();
    assert!(
        message.contains("SOFTMAX_ZERO") && message.contains("1e-7"),
        "{message}"
    );
}

#[test]
fn wide_scores_are_refused_naming_the_probit_constants() {
    let mut case = Case::new("PROBIT", 3);
    case.input_element = WIDE_ELEMENT;
    let message = case.refusal();
    assert!(
        message.contains("PROBIT") && message.contains("0.147"),
        "{message}"
    );
}

#[test]
fn wide_input_narrowed_by_the_binary_pair_still_lowers() {
    // op_linear_classifier.py:49 makes the pair single width, so the single-width constants are exact
    let mut case = Case::new("SOFTMAX_ZERO", 2);
    case.input_element = WIDE_ELEMENT;
    lower_graph(&case.graph()).expect("the narrowed pair lowers");
}
