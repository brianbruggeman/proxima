//! `SVMClassifier` without `prob_a`/`prob_b`, lowered through [`super::function::lower_body`]
//! over ops that already lower, following `op_svm_classifier.py:123-333`.
//!
//! - support vectors present: every kernel value is computed once (`:137-140`), each class pair
//!   `i < j` scores `((rho[e] + s1) + s2)` with `s1`, `s2` explicit left-to-right sums
//!   (`:152-161`), and a positive score votes for `i`, any other for `j` (`:163-166`);
//! - no support vectors: `rho[0] + <x, coefficients[j]>` per class (`:124-130`), no votes;
//! - the label is `argmax` of the votes, or of the scores, through `classlabels_ints`, except that
//!   a single `rho` entry runs `set_score_svm` (`:100-120`);
//! - `post_transform` follows `write_scores` (`:63-97`): `PROBIT` runs per element in single
//!   steps, `LOGISTIC`, `SOFTMAX` and `SOFTMAX_ZERO` are the vectorized bodies of
//!   [`super::ml_classifier_post`], and one pairwise score becomes `[-s, s]`.
//!
//! `prob_a`/`prob_b` replace the pair scores by the Platt probabilities of
//! [`super::ml_svm_platt`], coupled by the unrolled iteration of [`super::ml_svm_coupling`].

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use proxima_tensor::Op;

use super::function::{BodyStep, lower_body};
use super::ml::scope_name;
use super::ml_classifier::{Post, post_of, refuse_inexact_labels, refuse_string_labels};
use super::ml_classifier_post::refuse_wide_constants;
use super::ml_linear::floats_of;
use super::ml_svm::{expect_length, feature_count, first_rho, read_kernel, refuse_non_fractional};
use super::ml_svm_classifier_label::{label_steps, post_steps};
use super::ml_svm_kernel::{Kernel, like_steps, shared_steps, support_steps};
use super::ml_svm_platt::{probability_steps, refuse_probabilities};
use super::string_tensor::refuse;
use super::{FoldState, LowerError, Value, attr_ints, lookup};
use crate::messages::NodeProto;

const FAMILY: &str = "svm";

pub(super) struct Plan<'node> {
    pub(super) labels: &'node [i64],
    counts: Vec<usize>,
    starts: Vec<usize>,
    pub(super) supports: usize,
    features: usize,
    pub(super) classes: usize,
    pub(super) post: Post,
    pub(super) positive: bool,
    pub(super) single_rho: bool,
    pub(super) proba: bool,
}

impl<'node> Plan<'node> {
    fn read(node: &'node NodeProto<'_>, features: usize) -> Result<Self, LowerError> {
        let labels = attr_ints(node, "classlabels_ints").unwrap_or(&[]);
        refuse_inexact_labels(node, ("classlabels_ints", labels))?;
        let counts = counts_of(node)?;
        let weights = floats_of(node, "coefficients");
        let supports: usize = counts.iter().sum();
        let plan = Self {
            labels,
            starts: starts_of(&counts),
            supports,
            counts,
            features,
            classes: labels.len().max(1),
            post: post_of(node)?,
            positive: weights.iter().all(|weight| *weight >= 0.0),
            single_rho: floats_of(node, "rho").len() == 1,
            proba: supports > 0 && !floats_of(node, "prob_a").is_empty(),
        };
        plan.validate(node)?;
        Ok(plan)
    }

    pub(super) fn pairs(&self) -> impl Iterator<Item = (usize, usize)> + use<> {
        let classes = self.classes;
        (0..classes).flat_map(move |first| (first + 1..classes).map(move |second| (first, second)))
    }

    pub(super) fn pair_count(&self) -> usize {
        self.classes * (self.classes - 1) / 2
    }

    pub(super) fn score_count(&self) -> usize {
        match (self.supports, self.proba) {
            (0, _) | (_, true) => self.classes,
            _ => self.pair_count(),
        }
    }

    pub(super) fn mirrors(&self) -> bool {
        self.single_rho && self.labels.len() == 2
    }

    fn validate(&self, node: &NodeProto<'_>) -> Result<(), LowerError> {
        if self.single_rho && self.labels.is_empty() {
            let reason = "classlabels_ints is absent while rho has one entry; the reference reads its length (op_svm_classifier.py:110)";
            return Err(refuse(node, String::from(reason)));
        }
        let weights = floats_of(node, "coefficients").len();
        match self.supports {
            0 => expect_length(
                node,
                ("coefficients", weights),
                self.classes * self.features,
            ),
            _ => self.validate_pairwise(node, weights),
        }
    }

    fn validate_pairwise(&self, node: &NodeProto<'_>, weights: usize) -> Result<(), LowerError> {
        if self.classes < 2 || self.counts.len() != self.classes {
            let reason = format!(
                "{} class labels and {} vectors_per_class entries do not make class pairs",
                self.labels.len(),
                self.counts.len()
            );
            return Err(refuse(node, reason));
        }
        let vectors = floats_of(node, "support_vectors").len();
        expect_length(
            node,
            ("support_vectors", vectors),
            self.supports * self.features,
        )?;
        let wanted = (self.classes - 1) * self.supports;
        if weights < wanted || !weights.is_multiple_of(self.supports) {
            let reason = format!(
                "coefficients has {weights} entries, not a multiple of {} supports holding {} rows",
                self.supports,
                self.classes - 1
            );
            return Err(refuse(node, reason));
        }
        let rho = floats_of(node, "rho").len();
        if rho < self.pair_count() {
            let reason = format!(
                "rho has {rho} entries for {} class pairs",
                self.pair_count()
            );
            return Err(refuse(node, reason));
        }
        Ok(())
    }
}

fn starts_of(counts: &[usize]) -> Vec<usize> {
    let mut held = 0;
    counts
        .iter()
        .map(|count| {
            held += count;
            held - count
        })
        .collect()
}

fn counts_of(node: &NodeProto<'_>) -> Result<Vec<usize>, LowerError> {
    let named = attr_ints(node, "vectors_per_class").unwrap_or(&[]);
    let convert = |count: &i64| {
        usize::try_from(*count)
            .map_err(|_| refuse(node, format!("vectors_per_class entry {count} is negative")))
    };
    named.iter().map(convert).collect()
}

pub(super) fn lower_svm_classifier(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    refuse_string_labels(node)?;
    let wide = refuse_non_fractional(program, values, fold, node)?;
    let features = feature_count(node, &lookup(values, node, 0)?.shape)?;
    let plan = Plan::read(node, features)?;
    refuse_probabilities(node, &plan)?;
    refuse_wide_constants(node, plan.post, wide)?;
    let body = body_steps(node, &plan)?;
    lower_body(program, values, fold, &body)
}

pub(super) fn local(node: &NodeProto<'_>, text: &str) -> String {
    scope_name(node, FAMILY, text)
}

pub(super) fn input_of<'a>(node: &'a NodeProto<'_>) -> &'a str {
    node.input.first().copied().unwrap_or("")
}

fn body_steps(node: &NodeProto<'_>, plan: &Plan<'_>) -> Result<Vec<BodyStep>, LowerError> {
    let input = input_of(node);
    let kernel = read_kernel(node, plan.supports)?;
    let mut steps = shared_steps(&kernel, node, input);
    steps.extend(like_steps(node, ("Zero", 0.0), input));
    steps.extend(like_steps(node, ("Half", 0.5), input));
    steps.extend(match plan.supports {
        0 => per_class_steps(node, plan)?,
        _ => pairwise_steps(&kernel, node, plan)?,
    });
    steps.extend(post_steps(node, plan)?);
    steps.extend(label_steps(node, plan));
    Ok(steps)
}

fn per_class_steps(node: &NodeProto<'_>, plan: &Plan<'_>) -> Result<Vec<BodyStep>, LowerError> {
    let input = input_of(node);
    let name = |text: &str| local(node, text);
    let mut steps = weight_steps(node, plan);
    steps.extend(like_steps(node, ("Rho", first_rho(node)?), input));
    steps.push(BodyStep::new(
        "MatMul",
        &[input, &name("Weights")],
        &[&name("Product")],
    ));
    steps.push(BodyStep::new(
        "Add",
        &[&name("Rho"), &name("Product")],
        &[&name("Raw")],
    ));
    Ok(steps)
}

fn weight_steps(node: &NodeProto<'_>, plan: &Plan<'_>) -> Vec<BodyStep> {
    let name = |text: &str| local(node, text);
    let dims = [plan.classes as i64, plan.features as i64];
    alloc::vec![
        BodyStep::floats_constant(&name("CoefficientsRaw"), floats_of(node, "coefficients")),
        BodyStep::new(
            "CastLike",
            &[&name("CoefficientsRaw"), input_of(node)],
            &[&name("Coefficients")]
        ),
        BodyStep::ints_constant(&name("Dims"), &dims),
        BodyStep::new(
            "Reshape",
            &[&name("Coefficients"), &name("Dims")],
            &[&name("Matrix")]
        ),
        BodyStep::new("Transpose", &[&name("Matrix")], &[&name("Weights")]).ints("perm", &[1, 0]),
    ]
}

fn pairwise_steps(
    kernel: &Kernel,
    node: &NodeProto<'_>,
    plan: &Plan<'_>,
) -> Result<Vec<BodyStep>, LowerError> {
    let vectors = floats_of(node, "support_vectors");
    let mut steps = Vec::new();
    for (index, vector) in vectors.chunks(plan.features).enumerate() {
        let output = local(node, &format!("Kernel{index}"));
        let input_slot = (input_of(node), index);
        steps.extend(support_steps(kernel, node, input_slot, (vector, &output)));
    }
    let mut scores = Vec::new();
    for (pair, classes) in plan.pairs().enumerate() {
        steps.extend(score_steps(node, plan, (pair, classes)));
        scores.push(local(node, &format!("Score{pair}")));
    }
    steps.extend(vote_steps(node, plan, &scores));
    match plan.proba {
        true => steps.extend(probability_steps(node, plan)?),
        false => steps.push(join(&scores, &local(node, "Raw"))),
    }
    Ok(steps)
}

fn join(names: &[String], output: &str) -> BodyStep {
    let held: Vec<&str> = names.iter().map(String::as_str).collect();
    match held.as_slice() {
        [only] => BodyStep::new("Identity", &[*only], &[output]),
        _ => BodyStep::new("Concat", &held, &[output]).int("axis", 1),
    }
}

fn score_steps(
    node: &NodeProto<'_>,
    plan: &Plan<'_>,
    (pair, (first, second)): (usize, (usize, usize)),
) -> Vec<BodyStep> {
    let name = |text: &str| local(node, &format!("{text}{pair}"));
    let rho = floats_of(node, "rho")[pair];
    let mut steps = Vec::from(like_steps(
        node,
        (&format!("Rho{pair}"), rho),
        input_of(node),
    ));
    let (left_steps, left) = weighted_steps(node, plan, (format!("L{pair}"), second - 1, first));
    let (right_steps, right) = weighted_steps(node, plan, (format!("R{pair}"), first, second));
    steps.extend(left_steps);
    steps.extend(right_steps);
    steps.push(BodyStep::new(
        "Add",
        &[&name("Rho"), &left],
        &[&name("Partial")],
    ));
    steps.push(BodyStep::new(
        "Add",
        &[&name("Partial"), &right],
        &[&name("Score")],
    ));
    steps
}

fn weighted_steps(
    node: &NodeProto<'_>,
    plan: &Plan<'_>,
    (tag, row, class): (String, usize, usize),
) -> (Vec<BodyStep>, String) {
    let weights = floats_of(node, "coefficients");
    let mut steps = Vec::new();
    let mut terms = Vec::new();
    for offset in 0..plan.counts[class] {
        let support = plan.starts[class] + offset;
        let weight = format!("{tag}Weight{offset}");
        let value = weights[row * plan.supports + support];
        steps.extend(like_steps(node, (&weight, value), input_of(node)));
        let term = local(node, &format!("{tag}Term{offset}"));
        let kernel = local(node, &format!("Kernel{support}"));
        let held = local(node, &weight);
        steps.push(BodyStep::new("Mul", &[&held, &kernel], &[&term]));
        terms.push(term);
    }
    let total = chain_steps(node, &mut steps, (&tag, &terms));
    (steps, total)
}

pub(super) fn chain_steps(
    node: &NodeProto<'_>,
    steps: &mut Vec<BodyStep>,
    (tag, terms): (&str, &[String]),
) -> String {
    let Some(first) = terms.first() else {
        return local(node, "Zero");
    };
    let mut running = first.clone();
    for (position, term) in terms.iter().enumerate().skip(1) {
        let next = local(node, &format!("{tag}Sum{position}"));
        steps.push(BodyStep::new("Add", &[&running, term], &[&next]));
        running = next;
    }
    running
}

fn vote_steps(node: &NodeProto<'_>, plan: &Plan<'_>, scores: &[String]) -> Vec<BodyStep> {
    let mut steps = Vec::new();
    let mut ballots: Vec<Vec<String>> = alloc::vec![Vec::new(); plan.classes];
    for (pair, (first, second)) in plan.pairs().enumerate() {
        steps.extend(ballot_steps(node, pair, &scores[pair]));
        ballots[first].push(local(node, &format!("ForFirst{pair}")));
        ballots[second].push(local(node, &format!("ForSecond{pair}")));
    }
    let mut totals = Vec::new();
    for (class, held) in ballots.iter().enumerate() {
        let tag = format!("Votes{class}");
        totals.push(chain_steps(node, &mut steps, (&tag, held)));
    }
    steps.push(join(&totals, &local(node, "Votes")));
    steps
}

fn ballot_steps(node: &NodeProto<'_>, pair: usize, score: &str) -> Vec<BodyStep> {
    let name = |text: &str| local(node, &format!("{text}{pair}"));
    let (zero, one) = (local(node, "Zero"), local(node, "One"));
    alloc::vec![
        BodyStep::new("Greater", &[score, &zero], &[&name("Positive")]),
        BodyStep::new(
            "Where",
            &[&name("Positive"), &one, &zero],
            &[&name("ForFirst")]
        ),
        BodyStep::new(
            "Where",
            &[&name("Positive"), &zero, &one],
            &[&name("ForSecond")]
        ),
    ]
}
