//! The score transform and the label of `SVMClassifier` (`op_svm_classifier.py:63-120`, `:188-221`),
//! as [`BodyStep`] lists over the `Raw` scores and the `Votes` that
//! [`super::ml_svm_classifier`] leaves in the body.

use alloc::vec::Vec;

use super::LowerError;
use super::function::BodyStep;
use super::ml_classifier::{Post, scores_name};
use super::ml_classifier_post::{Width, transform_steps};
use super::ml_svm_classifier::{Plan, local};
use crate::messages::NodeProto;

pub(super) fn post_steps(
    node: &NodeProto<'_>,
    plan: &Plan<'_>,
) -> Result<Vec<BodyStep>, LowerError> {
    let (raw, scores) = (local(node, "Raw"), scores_name(node));
    let probit = plan.post == Post::Probit;
    let count = plan.score_count();
    let width = if probit {
        Width::Direct
    } else {
        Width::Vectorized
    };
    if count >= 2 {
        return transform_steps(node, (plan.post, width, count), (&raw, &scores));
    }
    if probit {
        return transform_steps(node, (plan.post, Width::Direct, 1), (&raw, &scores));
    }
    if !plan.mirrors() {
        return transform_steps(node, (Post::None, Width::Direct, 1), (&raw, &scores));
    }
    mirrored_steps(node, plan, (&raw, &scores))
}

fn mirrored_steps(
    node: &NodeProto<'_>,
    plan: &Plan<'_>,
    (raw, scores): (&str, &str),
) -> Result<Vec<BodyStep>, LowerError> {
    let (negated, paired) = (local(node, "Negated"), local(node, "Paired"));
    let mut steps = alloc::vec![
        BodyStep::new("Neg", &[raw], &[&negated]),
        BodyStep::new("Concat", &[&negated, raw], &[&paired]).int("axis", 1),
    ];
    let shape = (plan.post, Width::Vectorized, 2);
    steps.extend(transform_steps(node, shape, (&paired, scores))?);
    Ok(steps)
}

pub(super) fn label_steps(node: &NodeProto<'_>, plan: &Plan<'_>) -> Vec<BodyStep> {
    let output = node.output.first().copied().unwrap_or("");
    let source = local(node, if plan.supports > 0 { "Votes" } else { "Raw" });
    match (plan.single_rho, plan.labels.len()) {
        (true, 2) => pair_label_steps(node, plan, (&source, output)),
        (true, _) => sign_label_steps(node, (&source, output)),
        (false, _) => pick_steps(node, plan.labels, (&source, output)),
    }
}

fn pick_steps(
    node: &NodeProto<'_>,
    labels: &[i64],
    (source, output): (&str, &str),
) -> Vec<BodyStep> {
    let name = |text: &str| local(node, text);
    let argmax = |target: &str| {
        BodyStep::new("ArgMax", &[source], &[target])
            .int("axis", 1)
            .int("keepdims", 0)
    };
    if labels.is_empty() {
        return alloc::vec![argmax(output)];
    }
    alloc::vec![
        argmax(&name("Index")),
        BodyStep::ints_constant(&name("Labels"), labels),
        BodyStep::new("Gather", &[&name("Labels"), &name("Index")], &[output]),
    ]
}

fn peak_step(node: &NodeProto<'_>, source: &str) -> BodyStep {
    BodyStep::new("ReduceMax", &[source], &[&local(node, "Peak")])
        .ints("axes", &[1])
        .int("keepdims", 0)
}

fn pair_label_steps(
    node: &NodeProto<'_>,
    plan: &Plan<'_>,
    (source, output): (&str, &str),
) -> Vec<BodyStep> {
    if !plan.positive || plan.proba {
        return pick_steps(node, plan.labels, (source, output));
    }
    let name = |text: &str| local(node, text);
    let mut steps = pick_steps(node, plan.labels, (source, &name("Picked")));
    steps.push(peak_step(node, source));
    steps.push(BodyStep::new(
        "GreaterOrEqual",
        &[&name("Peak"), &name("Half")],
        &[&name("Heavy")],
    ));
    steps.push(BodyStep::ints_constant(&name("Second"), &[plan.labels[1]]));
    steps.push(BodyStep::new(
        "Where",
        &[&name("Heavy"), &name("Second"), &name("Picked")],
        &[output],
    ));
    steps
}

fn sign_label_steps(node: &NodeProto<'_>, (source, output): (&str, &str)) -> Vec<BodyStep> {
    let name = |text: &str| local(node, text);
    alloc::vec![
        peak_step(node, source),
        BodyStep::new(
            "Greater",
            &[&name("Peak"), &name("Zero")],
            &[&name("Heavy")]
        ),
        BodyStep::ints_constant(&name("Yes"), &[1]),
        BodyStep::ints_constant(&name("No"), &[0]),
        BodyStep::new(
            "Where",
            &[&name("Heavy"), &name("Yes"), &name("No")],
            &[output]
        ),
    ]
}
