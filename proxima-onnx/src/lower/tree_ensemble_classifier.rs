//! `TreeEnsembleClassifier` (`ai.onnx.ml`, opset 3) lowered through the chain
//! builder [`super::tree_ensemble_unroll`], following
//! `op_tree_ensemble_classifier.py`:
//!
//! - an input that is not fractional is cast first (`:64-65`), and the per-class
//!   sums are seeded with `base_values` and add each tree in sorted tree-id order
//!   (`:69-84`);
//! - one class id makes a binary model, whose second column is a copy of the
//!   first and whose first column is `1 - x` for `NONE` and `PROBIT`, else `-x`
//!   (`:87-107`);
//! - the post transform is the shared body of [`super::ml_classifier_post`] at
//!   the `Vectorized` width (`_common_classifier.py`);
//! - labels are the `argmax` mapped through `classlabels_int64s`, a single label
//!   `[1]` meaning the column index itself (`:109-124`).
//!
//! `classlabels_strings` and labels beyond the exact limit are refused by name.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::mem::size_of;

use proxima_tensor::Op;
use proxima_tensor::op::ConstantLiteral;

use super::extra::reject;
use super::function::{BodyStep, lower_body};
use super::ml::scope_name;
use super::ml_classifier::{
    FLOAT_CODE, Post, argmax_steps, post_of, refuse_inexact_labels, refuse_string_labels,
    scores_name,
};
use super::ml_classifier_post::{Width, transform_steps};
use super::tree_ensemble::Aggregate;
use super::tree_ensemble_legacy::{Entry, bases_named, entries_named, legacy_forest};
use super::tree_ensemble_unroll::Unroll;
use super::{FoldState, LowerError, Value, attr_ints, declared_dtype};
use crate::messages::NodeProto;

fn refuse_labels(node: &NodeProto<'_>, labels: &[i64]) -> Result<(), LowerError> {
    refuse_string_labels(node)?;
    match labels {
        [] => Err(reject(
            node,
            String::from("classlabels_int64s is empty, so the class count is unknown"),
        )),
        [only] if *only != 1 => Err(reject(
            node,
            format!(
                "classlabels_int64s {labels:?} holds one label other than [1], which the reference rejects"
            ),
        )),
        _ => refuse_inexact_labels(node, ("classlabels_int64s", labels)),
    }
}

fn needs_cast(
    program: &[Op],
    values: &BTreeMap<String, Value>,
    fold: &FoldState,
    node: &NodeProto<'_>,
) -> Result<bool, LowerError> {
    let input = node.input.first().copied().unwrap_or("");
    let dtype = declared_dtype(program, values, fold, (node, input))?;
    if dtype.is_float() && dtype.size_bytes() > size_of::<ConstantLiteral>() {
        let reason = String::from(
            "TreeEnsembleClassifier input X is wider than the class sums it feeds; only single-width and non-fractional inputs lower",
        );
        return Err(reject(node, reason));
    }
    Ok(!dtype.is_float())
}

fn entries_of(node: &NodeProto<'_>, classes: usize) -> Result<Vec<Entry>, LowerError> {
    let names = [
        "class_treeids",
        "class_nodeids",
        "class_ids",
        "class_weights",
    ];
    entries_named(node, names, ("classlabels_int64s", classes))
}

fn is_binary(entries: &[Entry]) -> bool {
    entries
        .iter()
        .map(|entry| entry.target)
        .collect::<BTreeSet<_>>()
        .len()
        == 1
}

fn seeds_of(node: &NodeProto<'_>, classes: usize) -> Result<Vec<ConstantLiteral>, LowerError> {
    let bases = bases_named(node, ("classlabels_int64s", classes))?;
    Ok(if bases.is_empty() {
        alloc::vec![0.0; classes]
    } else {
        bases
    })
}

fn binary_steps(
    node: &NodeProto<'_>,
    post: Post,
    totals: &mut Vec<String>,
) -> Result<Vec<BodyStep>, LowerError> {
    let name = |local: &str| scope_name(node, "tree_classifier", local);
    let Some(hot) = totals.first().cloned() else {
        return Err(reject(
            node,
            String::from("TreeEnsembleClassifier has no class column"),
        ));
    };
    let mirror = name("Mirror");
    let steps = match post {
        Post::None | Post::Probit => alloc::vec![
            BodyStep::float_constant(&name("OneRaw"), 1.0),
            BodyStep::new("CastLike", &[&name("OneRaw"), &hot], &[&name("One")]),
            BodyStep::new("Sub", &[&name("One"), &hot], &[&mirror]),
        ],
        _ => alloc::vec![BodyStep::new("Neg", &[&hot], &[&mirror])],
    };
    match totals.len() {
        1 => *totals = alloc::vec![mirror, hot],
        _ => {
            totals[1] = hot;
            totals[0] = mirror;
        }
    }
    Ok(steps)
}

fn input_steps(node: &NodeProto<'_>, cast: bool) -> (String, Vec<BodyStep>) {
    let raw = node.input.first().copied().unwrap_or("");
    if !cast {
        return (String::from(raw), Vec::new());
    }
    let cast_name = scope_name(node, "tree_classifier", "Input");
    let step = BodyStep::new("Cast", &[raw], &[&cast_name]).int("to", FLOAT_CODE);
    (cast_name, alloc::vec![step])
}

pub(super) fn lower_tree_ensemble_classifier(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let labels = attr_ints(node, "classlabels_int64s").unwrap_or(&[]);
    refuse_labels(node, labels)?;
    let post = post_of(node)?;
    let cast = needs_cast(program, values, fold, node)?;
    let entries = entries_of(node, labels.len())?;
    let mut forest = legacy_forest(node, &entries, labels.len(), Aggregate::Sum)?;
    forest.seeds = seeds_of(node, labels.len())?;
    let (reading, mut body) = input_steps(node, cast);
    let unrolled = Unroll::new(&forest, node).reading(&reading).totals();
    let (steps, mut totals) = unrolled.map_err(|reason| reject(node, reason))?;
    body.extend(steps);
    if is_binary(&entries) {
        body.extend(binary_steps(node, post, &mut totals)?);
    }
    body.extend(score_steps(node, post, &totals)?);
    let picked = if labels.len() == 1 { &[][..] } else { labels };
    body.extend(argmax_steps(node, picked));
    lower_body(program, values, fold, &body)
}

fn score_steps(
    node: &NodeProto<'_>,
    post: Post,
    totals: &[String],
) -> Result<Vec<BodyStep>, LowerError> {
    let paired = scope_name(node, "linear_classifier", "Paired");
    let refs: Vec<&str> = totals.iter().map(String::as_str).collect();
    let mut steps = alloc::vec![BodyStep::new("Concat", &refs, &[&paired]).int("axis", 1)];
    let shape = (post, Width::Vectorized, totals.len());
    steps.extend(transform_steps(node, shape, (&paired, &scores_name(node)))?);
    Ok(steps)
}
