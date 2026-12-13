//! The evaluator seam: a parameter evaluator, the plan stage, the program dtype
//! and the word feeds, each with the case that must not match beside it.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::fs;

use proxima_onnx::TensorProto;
use proxima_onnx::lower::decode_element_payload;
use proxima_tensor::cpu::{Evaluated, TypedBuffer, evaluate_named_exact};
use proxima_tensor::op::ConstantLiteral;
use proxima_tensor::{NodeId, Op};

use super::evaluator::{DEVICE_WITHOUT_TYPED_INPUT, EvaluateFailure, cpu_reference, word_feeds};
use super::test_fixtures::{
    BOOL_ELEM_TYPE, LESS_MASK, comparison_model_bytes, left, model_bytes, right, sum,
    write_bool_test_dir, write_test_dir,
};
use super::{Outcome, Stage, run_node_test, run_node_test_with, run_suite_with};

const NO_KERNEL: &str = "no kernel for shape [2, 3]";
const BEYOND_THE_WORD: i64 = (1 << 40) + 1;

// stands in for a backend that returns every output as words, as the gpu drivers do
fn words_only(
    program: &[Op],
    symbols: &[u64],
    named: &[(&str, &[ConstantLiteral])],
    fed: (&[(&str, &TypedBuffer)], &[NodeId]),
) -> Result<Evaluated, EvaluateFailure> {
    let outputs = fed.1;
    let evaluated = evaluate_named_exact(program, symbols, named, fed)?;
    let results = outputs
        .iter()
        .map(|node| {
            let (typed, shape) = evaluated.get_typed(*node)?;
            Some((*node, shape.to_vec(), typed.to_words()?))
        })
        .collect::<Option<Vec<_>>>();
    let root = outputs.first().copied();
    match (root, results) {
        (Some(root), Some(results)) => Ok(Evaluated::from_parts(root, results, None)),
        _ => Err(EvaluateFailure::Failed(
            "an output has no word view".to_owned(),
        )),
    }
}

fn declining(
    _program: &[Op],
    _symbols: &[u64],
    _named: &[(&str, &[ConstantLiteral])],
    _fed: (&[(&str, &TypedBuffer)], &[NodeId]),
) -> Result<Evaluated, EvaluateFailure> {
    Err(EvaluateFailure::Refused(NO_KERNEL.to_owned()))
}

fn crashing(
    _program: &[Op],
    _symbols: &[u64],
    _named: &[(&str, &[ConstantLiteral])],
    _fed: (&[(&str, &TypedBuffer)], &[NodeId]),
) -> Result<Evaluated, EvaluateFailure> {
    Err(EvaluateFailure::Failed("kernel crashed".to_owned()))
}

fn add_dir() -> tempfile::TempDir {
    write_test_dir(
        &model_bytes("Add", &["x", "y"]),
        &[left(), right()],
        &[sum()],
    )
}

fn index_buffer(value: i64) -> TypedBuffer {
    let tensor = TensorProto {
        data_type: 7,
        int64_data: vec![value],
        ..TensorProto::default()
    };
    let (dtype, bytes) =
        decode_element_payload(&tensor).expect("an index tensor has an element row");
    TypedBuffer::from_le_bytes(dtype, &bytes).expect("the element row holds the index bytes")
}

// Less over left=[0.5,-1.25,2,3.5,-0.75,10] and right=[1.5,0.25,-2,0.5,4.75,-6] is LESS_MASK
// (conformance.rs tests), and a words-only evaluator hands that mask back as 1.0 and 0.0
#[test]
fn a_words_only_evaluator_passes_a_bool_output_by_its_program_dtype() {
    let model = comparison_model_bytes("Less", BOOL_ELEM_TYPE);
    let passing = write_bool_test_dir(&model, &LESS_MASK, BOOL_ELEM_TYPE as u8);
    let mut altered_mask = LESS_MASK;
    altered_mask[3] = true;
    let altered = write_bool_test_dir(&model, &altered_mask, BOOL_ELEM_TYPE as u8);

    assert_eq!(
        run_node_test_with(passing.path(), &words_only),
        Outcome::Pass
    );
    assert_eq!(
        run_node_test_with(altered.path(), &words_only),
        Outcome::Fail {
            output: 0,
            index: 3,
            got: "0".to_owned(),
            want: "1".to_owned()
        }
    );
}

#[test]
fn the_cpu_reference_is_the_default_evaluator() {
    let dir = add_dir();

    assert_eq!(run_node_test(dir.path()), Outcome::Pass);
    assert_eq!(
        run_node_test_with(dir.path(), &cpu_reference),
        Outcome::Pass
    );
    assert_eq!(run_node_test_with(dir.path(), &words_only), Outcome::Pass);
}

#[test]
fn a_refusal_is_an_error_at_the_plan_stage_naming_the_reason() {
    let dir = add_dir();

    let outcome = run_node_test_with(dir.path(), &declining);

    assert_eq!(
        outcome,
        Outcome::Error {
            stage: Stage::Plan,
            message: format!("refused: {NO_KERNEL}")
        }
    );
    assert_eq!(
        outcome.to_string(),
        "error stage=plan message=refused: no kernel for shape [2, 3]"
    );
}

#[test]
fn a_failed_run_stays_an_evaluate_error_and_is_not_a_refusal() {
    let dir = add_dir();

    let outcome = run_node_test_with(dir.path(), &crashing);

    assert_eq!(
        outcome,
        Outcome::Error {
            stage: Stage::Evaluate,
            message: "kernel crashed".to_owned()
        }
    );
    assert_ne!(outcome, run_node_test_with(dir.path(), &declining));
}

#[test]
fn a_refusal_counts_under_error_and_never_under_fail() {
    let suite = tempfile::tempdir().expect("tempdir");
    let dir = add_dir();
    fs::rename(dir.path(), suite.path().join("test_add")).expect("move test dir");

    let results = run_suite_with(suite.path(), &declining).expect("suite");

    let refused = |outcome: &Outcome| {
        matches!(
            outcome,
            Outcome::Error {
                stage: Stage::Plan,
                ..
            }
        )
    };
    let failed =
        |outcome: &Outcome| matches!(outcome, Outcome::Fail { .. } | Outcome::ShapeFail { .. });
    assert_eq!(
        results
            .iter()
            .filter(|(_, outcome)| refused(outcome))
            .count(),
        1
    );
    assert_eq!(
        results
            .iter()
            .filter(|(_, outcome)| failed(outcome))
            .count(),
        0
    );
}

#[test]
fn the_reference_evaluator_function_itself_runs_a_suite_with_its_own_error_type() {
    let suite = tempfile::tempdir().expect("tempdir");
    let dir = add_dir();
    fs::rename(dir.path(), suite.path().join("test_add")).expect("move test dir");

    let results = run_suite_with(suite.path(), &evaluate_named_exact).expect("suite");

    assert_eq!(results, [("test_add".to_owned(), Outcome::Pass)]);
}

// a typed feed that fits the word is bound by value: named scale first, then the index 5
#[test]
fn word_feeds_hold_the_named_words_then_each_exact_value() {
    let scale: [ConstantLiteral; 2] = [2.0, 3.0];
    let index = index_buffer(5);

    let feeds = word_feeds(
        &[("scale", &scale)],
        &[("index", &index)],
        DEVICE_WITHOUT_TYPED_INPUT,
    )
    .expect("both feeds bind");

    assert_eq!(
        feeds,
        [
            ("scale".to_owned(), vec![2.0, 3.0]),
            ("index".to_owned(), vec![5.0])
        ]
    );
    assert_ne!(feeds[1].1, vec![6.0]);
}

#[test]
fn a_typed_feed_the_word_cannot_carry_is_refused_by_input_name() {
    let beyond = index_buffer(BEYOND_THE_WORD);
    let within = index_buffer(BEYOND_THE_WORD - (1 << 40));

    let refused = word_feeds(&[], &[("wide_index", &beyond)], DEVICE_WITHOUT_TYPED_INPUT);
    let bound = word_feeds(&[], &[("wide_index", &within)], DEVICE_WITHOUT_TYPED_INPUT);

    assert_eq!(
        refused,
        Err(EvaluateFailure::Refused(
            "input wide_index is refused: the device has no typed input buffer, so an input held past the word cannot be bound"
                .to_owned()
        ))
    );
    assert_ne!(
        refused,
        Err(EvaluateFailure::Refused(
            "input wide_index is held at a width the word feed cannot carry exactly; this evaluator binds words only"
                .to_owned()
        ))
    );
    assert_eq!(bound, Ok(vec![("wide_index".to_owned(), vec![1.0])]));
}
