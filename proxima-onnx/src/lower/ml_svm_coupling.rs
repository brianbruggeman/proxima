//! `multiclass_probability` of `op_svm_classifier.py:20-54`, unrolled.
//!
//! The reference runs up to `max(100, k)` rounds and breaks when every `|Qp[t] - pQp|` is below
//! `0.005 / k`. The program has no loop, so every round is written out and a stop flag, computed
//! from the round's own state, keeps that state with `Where`: a stopped state yields the same
//! errors again, so the flag needs no memory. Each round recomputes `Qp = Q @ P` and `pQp` from
//! `P` (`:37-38`), updates class by class in place (`:47-52`), and every sum is an explicit
//! left-to-right `Add` chain, so the order is the reference's wherever numpy's is. The tolerance
//! is the exact quotient `5 / (1000 * k)`, rounded once.
//!
//! The state of round `r` is `P{r}_{class}`; round zero is the scalar `PStart = 1 / k` (`:28`).

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use proxima_tensor::op::ConstantLiteral;

use super::LowerError;
use super::function::BodyStep;
use super::ml_svm_classifier::{input_of, local};
use super::ml_svm_kernel::like_steps;
use super::ml_svm_platt::{matrix_name, step};
use super::string_tensor::refuse;
use crate::messages::NodeProto;

const ROUNDS_FLOOR: usize = 100;
const TOLERANCE_NUMERATOR: ConstantLiteral = 5.0;
const TOLERANCE_SCALE: ConstantLiteral = 1000.0;

struct Running {
    weights: Vec<String>,
    residuals: Vec<String>,
    energy: String,
}

pub(super) fn coupling_steps(
    node: &NodeProto<'_>,
    classes: usize,
) -> Result<Vec<BodyStep>, LowerError> {
    let mut steps = start_steps(node, classes)?;
    let rounds = classes.max(ROUNDS_FLOOR);
    for round in 0..rounds {
        steps.extend(round_steps(node, classes, round));
    }
    let finals: Vec<String> = (0..classes)
        .map(|class| held(node, rounds, class))
        .collect();
    let names: Vec<&str> = finals.iter().map(String::as_str).collect();
    let raw = local(node, "Raw");
    steps.push(BodyStep::new("Concat", &names, &[&raw]).int("axis", 1));
    Ok(steps)
}

fn start_steps(node: &NodeProto<'_>, classes: usize) -> Result<Vec<BodyStep>, LowerError> {
    let input = input_of(node);
    let count = u16::try_from(classes)
        .map(ConstantLiteral::from)
        .map_err(|_| refuse(node, format!("{classes} classes do not make a count")))?;
    let mut steps = Vec::from(like_steps(node, ("Classes", count), input));
    steps.extend(like_steps(node, ("Numerator", TOLERANCE_NUMERATOR), input));
    let scaled = count * TOLERANCE_SCALE;
    steps.extend(like_steps(node, ("Scaled", scaled), input));
    let (one, classes_name) = (local(node, "One"), local(node, "Classes"));
    steps.push(step("Div", &[&one, &classes_name], &local(node, "PStart")));
    let (numerator, scale) = (local(node, "Numerator"), local(node, "Scaled"));
    steps.push(step(
        "Div",
        &[&numerator, &scale],
        &local(node, "Tolerance"),
    ));
    Ok(steps)
}

fn held(node: &NodeProto<'_>, round: usize, class: usize) -> String {
    match round {
        0 => local(node, "PStart"),
        _ => local(node, &format!("P{round}_{class}")),
    }
}

fn tagged(node: &NodeProto<'_>, tag: &str, text: &str) -> String {
    local(node, &format!("{tag}{text}"))
}

fn round_steps(node: &NodeProto<'_>, classes: usize, round: usize) -> Vec<BodyStep> {
    let tag = format!("Round{round}");
    let mut steps = residual_steps(node, classes, (round, &tag));
    steps.extend(stop_steps(node, classes, &tag));
    let running = Running {
        weights: (0..classes).map(|class| held(node, round, class)).collect(),
        residuals: (0..classes)
            .map(|class| tagged(node, &tag, &format!("Qp{class}")))
            .collect(),
        energy: tagged(node, &tag, "Energy"),
    };
    let (updates, running) = update_steps(node, classes, &tag, running);
    steps.extend(updates);
    steps.extend(keep_steps(node, (round, &tag), &running.weights));
    steps
}

fn product_steps(
    node: &NodeProto<'_>,
    steps: &mut Vec<BodyStep>,
    (label, pairs): (&str, &[(String, String)]),
) -> Vec<String> {
    pairs
        .iter()
        .enumerate()
        .map(|(index, (left, right))| {
            let product = local(node, &format!("{label}Term{index}"));
            steps.push(step("Mul", &[left, right], &product));
            product
        })
        .collect()
}

fn fold_into(steps: &mut Vec<BodyStep>, op_type: &'static str, terms: &[String], output: &str) {
    let Some(first) = terms.first() else {
        return;
    };
    let mut running = first.clone();
    for (position, term) in terms.iter().enumerate().skip(1) {
        let next = match position + 1 == terms.len() {
            true => String::from(output),
            false => format!("{output}_{position}"),
        };
        steps.push(step(op_type, &[&running, term], &next));
        running = next;
    }
    if terms.len() == 1 {
        steps.push(step("Identity", &[first], output));
    }
}

fn residual_steps(
    node: &NodeProto<'_>,
    classes: usize,
    (round, tag): (usize, &str),
) -> Vec<BodyStep> {
    let mut steps = Vec::new();
    for row in 0..classes {
        let pairs: Vec<(String, String)> = (0..classes)
            .map(|column| (matrix_name(node, row, column), held(node, round, column)))
            .collect();
        let label = format!("{tag}Qp{row}");
        let terms = product_steps(node, &mut steps, (&label, &pairs));
        fold_into(&mut steps, "Add", &terms, &local(node, &label));
    }
    let pairs: Vec<(String, String)> = (0..classes)
        .map(|class| {
            (
                held(node, round, class),
                tagged(node, tag, &format!("Qp{class}")),
            )
        })
        .collect();
    let label = format!("{tag}Energy");
    let terms = product_steps(node, &mut steps, (&label, &pairs));
    fold_into(&mut steps, "Add", &terms, &local(node, &label));
    steps
}

fn stop_steps(node: &NodeProto<'_>, classes: usize, tag: &str) -> Vec<BodyStep> {
    let mut steps = Vec::new();
    let mut errors = Vec::new();
    for class in 0..classes {
        let residual = tagged(node, tag, &format!("Qp{class}"));
        let gap = tagged(node, tag, &format!("Gap{class}"));
        let error = tagged(node, tag, &format!("Error{class}"));
        steps.push(step(
            "Sub",
            &[&residual, &tagged(node, tag, "Energy")],
            &gap,
        ));
        steps.push(step("Abs", &[&gap], &error));
        errors.push(error);
    }
    let worst = tagged(node, tag, "Worst");
    fold_into(&mut steps, "Max", &errors, &worst);
    let tolerance = local(node, "Tolerance");
    steps.push(step(
        "Less",
        &[&worst, &tolerance],
        &tagged(node, tag, "Stop"),
    ));
    steps
}

fn unit(node: &NodeProto<'_>, (tag, class): (&str, usize), text: &str) -> String {
    tagged(node, tag, &format!("{text}U{class}"))
}

fn update_steps(
    node: &NodeProto<'_>,
    classes: usize,
    tag: &str,
    mut running: Running,
) -> (Vec<BodyStep>, Running) {
    let mut steps = Vec::new();
    for class in 0..classes {
        steps.extend(scalar_steps(node, (tag, class), &running));
        steps.extend(spread_steps(node, classes, (tag, class), &running));
        let named = |text: &str, index: usize| unit(node, (tag, class), &format!("{text}{index}"));
        running = Running {
            weights: (0..classes).map(|index| named("P", index)).collect(),
            residuals: (0..classes).map(|index| named("Qp", index)).collect(),
            energy: unit(node, (tag, class), "Energy"),
        };
    }
    (steps, running)
}

fn scalar_steps(
    node: &NodeProto<'_>,
    (tag, class): (&str, usize),
    running: &Running,
) -> Vec<BodyStep> {
    let name = |text: &str| unit(node, (tag, class), text);
    let diagonal = matrix_name(node, class, class);
    let (weight, residual) = (&running.weights[class], &running.residuals[class]);
    alloc::vec![
        step("Sub", &[&running.energy, residual], &name("Gap")),
        step("Div", &[&name("Gap"), &diagonal], &name("Diff")),
        step("Add", &[weight, &name("Diff")], &name("Lifted")),
        step("Mul", &[&name("Diff"), &diagonal], &name("Weighted")),
        step("Add", &[residual, residual], &name("Doubled")),
        step(
            "Add",
            &[&name("Weighted"), &name("Doubled")],
            &name("Inner")
        ),
        step("Mul", &[&name("Diff"), &name("Inner")], &name("Scaled")),
        step(
            "Add",
            &[&running.energy, &name("Scaled")],
            &name("Numerator")
        ),
        step(
            "Add",
            &[&local(node, "One"), &name("Diff")],
            &name("Divisor")
        ),
        step(
            "Mul",
            &[&name("Divisor"), &name("Divisor")],
            &name("Square")
        ),
        step(
            "Div",
            &[&name("Numerator"), &name("Square")],
            &name("Energy")
        ),
    ]
}

fn spread_steps(
    node: &NodeProto<'_>,
    classes: usize,
    (tag, class): (&str, usize),
    running: &Running,
) -> Vec<BodyStep> {
    let name = |text: &str, index: usize| unit(node, (tag, class), &format!("{text}{index}"));
    let (divisor, diff) = (
        unit(node, (tag, class), "Divisor"),
        unit(node, (tag, class), "Diff"),
    );
    let mut steps = Vec::new();
    for index in 0..classes {
        let weight = match index == class {
            true => unit(node, (tag, class), "Lifted"),
            false => running.weights[index].clone(),
        };
        let beside = matrix_name(node, class, index);
        steps.push(step("Div", &[&weight, &divisor], &name("P", index)));
        steps.push(step("Mul", &[&diff, &beside], &name("Pull", index)));
        let (residual, pull) = (&running.residuals[index], name("Pull", index));
        steps.push(step("Add", &[residual, &pull], &name("Pulled", index)));
        steps.push(step(
            "Div",
            &[&name("Pulled", index), &divisor],
            &name("Qp", index),
        ));
    }
    steps
}

fn keep_steps(
    node: &NodeProto<'_>,
    (round, tag): (usize, &str),
    updated: &[String],
) -> Vec<BodyStep> {
    let stop = tagged(node, tag, "Stop");
    updated
        .iter()
        .enumerate()
        .map(|(class, next)| {
            let now = held(node, round, class);
            step("Where", &[&stop, &now, next], &held(node, round + 1, class))
        })
        .collect()
}
