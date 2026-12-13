//! The Platt probabilities of `SVMClassifier` (`op_svm_classifier.py:57-60`, `:170-186`) as
//! [`BodyStep`] lists over ops that already lower.
//!
//! Each pair score `s` becomes `1 - logistic(s * prob_a + prob_b)` in single steps
//! (`compute_logistic` is called on a scalar there, not vectorized). The reference clamps with
//! Python's `max`/`min`, so a clamped value is a Python float and its complement `1 - v` is taken
//! in a wider type: the high clamp complements to `1e-7` rather than to `1 - 0.9999999` in single
//! steps. Each clamp branch therefore selects between constants instead of subtracting.
//!
//! The coupling matrix `Q` follows `multiclass_probability` (`:20-33`), including that
//! `Q[t, t+1:] = -R[t+1:, t] @ R[t, t+1:]` writes one dot product over the whole slice. Its
//! iteration is [`super::ml_svm_coupling`].

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use proxima_tensor::op::ConstantLiteral;

use super::LowerError;
use super::function::BodyStep;
use super::ml_linear::floats_of;
use super::ml_svm_classifier::{Plan, chain_steps, input_of, local};
use super::ml_svm_coupling::coupling_steps;
use super::ml_svm_kernel::like_steps;
use super::string_tensor::refuse;
use crate::messages::NodeProto;

const CLAMP_LOW: ConstantLiteral = 1e-7;
const CLAMP_HIGH: ConstantLiteral = 0.9999999;
const BLOCKED_FROM: usize = 8;

pub(super) fn step(op_type: &'static str, inputs: &[&str], output: &str) -> BodyStep {
    BodyStep::new(op_type, inputs, &[output])
}

pub(super) fn refuse_probabilities(
    node: &NodeProto<'_>,
    plan: &Plan<'_>,
) -> Result<(), LowerError> {
    let (first, second) = (
        floats_of(node, "prob_a").len(),
        floats_of(node, "prob_b").len(),
    );
    if first == 0 || plan.supports == 0 {
        return Ok(());
    }
    let pairs = plan.pair_count();
    if first < pairs || second < pairs {
        let reason = format!(
            "prob_a has {first} and prob_b has {second} entries for {pairs} class pairs; the reference reads one of each per pair"
        );
        return Err(refuse(node, reason));
    }
    if plan.classes >= BLOCKED_FROM {
        let reason = format!(
            "prob_a/prob_b over {} classes need the multiclass_probability iteration of op_svm_classifier.py:20-54, whose sums numpy blocks from {BLOCKED_FROM} terms in an unverified order; fewer classes lower",
            plan.classes
        );
        return Err(refuse(node, reason));
    }
    Ok(())
}

pub(super) fn probability_steps(
    node: &NodeProto<'_>,
    plan: &Plan<'_>,
) -> Result<Vec<BodyStep>, LowerError> {
    let input = input_of(node);
    let mut steps = Vec::from(like_steps(node, ("ClampLow", CLAMP_LOW), input));
    steps.extend(like_steps(node, ("ClampHigh", CLAMP_HIGH), input));
    for (pair, classes) in plan.pairs().enumerate() {
        steps.extend(pair_steps(node, pair, classes));
    }
    steps.extend(matrix_steps(node, plan.classes));
    steps.extend(coupling_steps(node, plan.classes)?);
    Ok(steps)
}

fn probability_name(node: &NodeProto<'_>, row: usize, column: usize) -> String {
    local(node, &format!("Prob{row}_{column}"))
}

pub(super) fn matrix_name(node: &NodeProto<'_>, row: usize, column: usize) -> String {
    match row == column {
        true => local(node, &format!("Diagonal{row}")),
        false => local(node, &format!("Across{}", row.min(column))),
    }
}

fn pair_steps(node: &NodeProto<'_>, pair: usize, classes: (usize, usize)) -> Vec<BodyStep> {
    let input = input_of(node);
    let (first, second) = (floats_of(node, "prob_a"), floats_of(node, "prob_b"));
    let mut steps = Vec::from(like_steps(
        node,
        (&format!("ProbA{pair}"), first[pair]),
        input,
    ));
    steps.extend(like_steps(
        node,
        (&format!("ProbB{pair}"), second[pair]),
        input,
    ));
    steps.extend(logistic_steps(node, pair));
    steps.extend(clamp_steps(node, pair, classes));
    steps
}

fn logistic_steps(node: &NodeProto<'_>, pair: usize) -> Vec<BodyStep> {
    let name = |text: &str| local(node, &format!("{text}{pair}"));
    let (one, zero) = (local(node, "One"), local(node, "Zero"));
    alloc::vec![
        step("Mul", &[&name("Score"), &name("ProbA")], &name("Scaled")),
        step("Add", &[&name("Scaled"), &name("ProbB")], &name("Val")),
        step("Abs", &[&name("Val")], &name("Mag")),
        step("Neg", &[&name("Mag")], &name("Sunk")),
        step("Exp", &[&name("Sunk")], &name("Decay")),
        step("Add", &[&one, &name("Decay")], &name("Denominator")),
        step("Div", &[&one, &name("Denominator")], &name("Rise")),
        step("Sub", &[&one, &name("Rise")], &name("Fall")),
        step("Less", &[&name("Val"), &zero], &name("Below")),
        step(
            "Where",
            &[&name("Below"), &name("Fall"), &name("Rise")],
            &name("Logistic")
        ),
        step("Sub", &[&one, &name("Logistic")], &name("Chance")),
    ]
}

fn clamp_steps(
    node: &NodeProto<'_>,
    pair: usize,
    (first, second): (usize, usize),
) -> Vec<BodyStep> {
    let name = |text: &str| local(node, &format!("{text}{pair}"));
    let (one, low, high) = (
        local(node, "One"),
        local(node, "ClampLow"),
        local(node, "ClampHigh"),
    );
    let (upper, lower) = (
        probability_name(node, first, second),
        probability_name(node, second, first),
    );
    alloc::vec![
        step("Less", &[&name("Chance"), &low], &name("TooLow")),
        step("Greater", &[&name("Chance"), &high], &name("TooHigh")),
        step(
            "Where",
            &[&name("TooHigh"), &high, &name("Chance")],
            &name("Held")
        ),
        step("Where", &[&name("TooLow"), &low, &name("Held")], &upper),
        step("Sub", &[&one, &name("Chance")], &name("Remainder")),
        step(
            "Where",
            &[&name("TooHigh"), &low, &name("Remainder")],
            &name("Kept")
        ),
        step("Where", &[&name("TooLow"), &high, &name("Kept")], &lower),
    ]
}

fn matrix_steps(node: &NodeProto<'_>, classes: usize) -> Vec<BodyStep> {
    let mut steps = Vec::new();
    for column in 0..classes {
        steps.extend(diagonal_steps(node, classes, column));
        steps.extend(across_steps(node, classes, column));
    }
    steps
}

fn diagonal_steps(node: &NodeProto<'_>, classes: usize, column: usize) -> Vec<BodyStep> {
    let mut steps = Vec::new();
    let mut totals = Vec::new();
    for (side, rows) in [0..column, column + 1..classes].into_iter().enumerate() {
        let mut squares = Vec::new();
        for row in rows {
            let held = probability_name(node, row, column);
            let square = local(node, &format!("Square{column}_{side}_{row}"));
            steps.push(step("Mul", &[&held, &held], &square));
            squares.push(square);
        }
        let tag = format!("Squares{column}_{side}");
        totals.push(chain_steps(node, &mut steps, (&tag, &squares)));
    }
    let output = matrix_name(node, column, column);
    steps.push(step("Add", &[&totals[0], &totals[1]], &output));
    steps
}

fn across_steps(node: &NodeProto<'_>, classes: usize, column: usize) -> Vec<BodyStep> {
    let mut steps = Vec::new();
    let mut terms = Vec::new();
    for row in column + 1..classes {
        let negated = local(node, &format!("Negated{column}_{row}"));
        let term = local(node, &format!("Product{column}_{row}"));
        steps.push(step(
            "Neg",
            &[&probability_name(node, row, column)],
            &negated,
        ));
        let beside = probability_name(node, column, row);
        steps.push(step("Mul", &[&negated, &beside], &term));
        terms.push(term);
    }
    if terms.is_empty() {
        return steps;
    }
    let total = chain_steps(node, &mut steps, (&format!("Dot{column}"), &terms));
    let output = matrix_name(node, column, column + 1);
    steps.push(step("Identity", &[&total], &output));
    steps
}
