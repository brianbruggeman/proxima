//! `LinearClassifier` lowered through [`super::function::lower_body`] over ops
//! that already lower. The reference (`op_linear_classifier.py:37-98`) casts a
//! non-double `x` to single precision, scores `x @ coefficients.reshape(-1, F).T`
//! plus the intercepts, turns one score column of a two-class model into
//! `[-s, s]` (always single precision, `:49`), applies `post_transform`
//! (`NONE`, `LOGISTIC` as one `Sigmoid`, `SOFTMAX` as one `Softmax` over axis 1),
//! and labels each row by `argmax` mapped through `classlabels_ints`; a single
//! column is thresholded instead (`:83-97`). Absent `intercepts` add nothing.
//!
//! `SOFTMAX_ZERO` and `PROBIT` are bodies in [`super::ml_classifier_post`].
//! `classlabels_strings` is refused because strings never enter the IR, as is
//! any label the int constant path cannot hold.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::mem::size_of;

use proxima_tensor::Op;
use proxima_tensor::op::ConstantLiteral;

use super::function::{BodyStep, lower_body};
use super::ml::scope_name;
use super::ml_classifier_post::{probit_steps, refuse_wide_constants, softmax_zero_steps};
use super::ml_imputer::EXACT_LIMIT;
use super::string_tensor::refuse;
use super::{FoldState, LowerError, Value, attr_ints, declared_dtype, find_attr, lookup};
use crate::messages::NodeProto;

const FLOAT_CODE: i64 = 1;

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Post {
    None,
    Logistic,
    Softmax,
    SoftmaxZero,
    Probit,
}

struct Plan<'node> {
    rows: usize,
    features: usize,
    columns: usize,
    cast: bool,
    wide: bool,
    post: Post,
    labels: &'node [i64],
}

impl Plan<'_> {
    fn is_pair(&self) -> bool {
        self.rows == 1 && self.columns == 2
    }
}

fn floats_of<'node>(node: &'node NodeProto<'_>, name: &str) -> &'node [ConstantLiteral] {
    find_attr(node, name).map_or(&[], |attribute| attribute.floats.as_slice())
}

fn post_of(node: &NodeProto<'_>) -> Result<Post, LowerError> {
    let named = find_attr(node, "post_transform").map_or(&b"NONE"[..], |attribute| attribute.s);
    match named {
        b"" | b"NONE" => Ok(Post::None),
        b"LOGISTIC" => Ok(Post::Logistic),
        b"SOFTMAX" => Ok(Post::Softmax),
        b"SOFTMAX_ZERO" => Ok(Post::SoftmaxZero),
        b"PROBIT" => Ok(Post::Probit),
        other => {
            let shown = String::from_utf8_lossy(other);
            let reason = format!(
                "post_transform {shown:?} does not lower; NONE, LOGISTIC, SOFTMAX, SOFTMAX_ZERO and PROBIT do"
            );
            Err(refuse(node, reason))
        }
    }
}

fn refuse_string_labels(node: &NodeProto<'_>) -> Result<(), LowerError> {
    let strings =
        find_attr(node, "classlabels_strings").map_or(0, |attribute| attribute.strings.len());
    match strings {
        0 => Ok(()),
        count => Err(refuse(
            node,
            format!("classlabels_strings with {count} labels: string labels never enter the IR"),
        )),
    }
}

fn refuse_inexact_labels(node: &NodeProto<'_>, labels: &[i64]) -> Result<(), LowerError> {
    match labels.iter().find(|label| label.abs() > EXACT_LIMIT) {
        Some(label) => {
            let reason = format!("class label {label} is beyond the exact limit {EXACT_LIMIT}");
            Err(refuse(node, reason))
        }
        None => Ok(()),
    }
}

fn coefficient_rows(node: &NodeProto<'_>, shape: &[u64]) -> Result<(usize, usize), LowerError> {
    let [_, features] = shape else {
        let reason = format!("input shape {shape:?} has rank {}, not 2", shape.len());
        return Err(refuse(node, reason));
    };
    let features = *features as usize;
    let length = floats_of(node, "coefficients").len();
    if features == 0 || length == 0 || !length.is_multiple_of(features) {
        let reason = format!(
            "coefficients length {length} is not a positive multiple of the {features} features of {shape:?}"
        );
        return Err(refuse(node, reason));
    }
    Ok((length / features, features))
}

fn column_count(rows: usize, labels: usize) -> usize {
    match (rows, labels) {
        (1, 2) => 2,
        _ => rows,
    }
}

fn plan_of<'node>(
    node: &'node NodeProto<'_>,
    shape: &[u64],
    (cast, wide): (bool, bool),
) -> Result<Plan<'node>, LowerError> {
    let (rows, features) = coefficient_rows(node, shape)?;
    let labels = attr_ints(node, "classlabels_ints").unwrap_or(&[]);
    let columns = column_count(rows, labels.len());
    refuse_label_count(node, labels.len(), columns)?;
    let post = post_of(node)?;
    Ok(Plan {
        rows,
        features,
        columns,
        cast,
        wide,
        post,
        labels,
    })
}

fn refuse_label_count(
    node: &NodeProto<'_>,
    count: usize,
    columns: usize,
) -> Result<(), LowerError> {
    if columns > 1 && count != 0 && count != columns {
        let reason = format!("{count} class labels for {columns} score columns");
        return Err(refuse(node, reason));
    }
    Ok(())
}

fn refuse_intercepts(node: &NodeProto<'_>, rows: usize) -> Result<(), LowerError> {
    let length = floats_of(node, "intercepts").len();
    if length != 0 && length != rows && length != 1 {
        let reason =
            format!("intercepts length {length} does not broadcast over {rows} coefficient rows");
        return Err(refuse(node, reason));
    }
    Ok(())
}

pub(super) fn lower_linear_classifier(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    refuse_string_labels(node)?;
    let shape = lookup(values, node, 0)?.shape.clone();
    let input = node.input.first().copied().unwrap_or("");
    let dtype = declared_dtype(program, values, fold, (node, input))?;
    let wide = dtype.is_float() && dtype.size_bytes() > size_of::<ConstantLiteral>();
    let cast = !wide && !(dtype.is_float() && dtype.size_bytes() == size_of::<ConstantLiteral>());
    let plan = plan_of(node, &shape, (cast, wide))?;
    refuse_wide_constants(node, plan.post, plan.wide && !plan.is_pair())?;
    refuse_intercepts(node, plan.rows)?;
    refuse_inexact_labels(node, plan.labels)?;
    let mut body = score_steps(node, &plan);
    body.extend(label_steps(node, &plan));
    lower_body(program, values, fold, &body)
}

fn scores_name(node: &NodeProto<'_>) -> String {
    match node.output.get(1) {
        Some(output) => String::from(*output),
        None => scope_name(node, "linear_classifier", "Scores"),
    }
}

fn score_steps(node: &NodeProto<'_>, plan: &Plan<'_>) -> Vec<BodyStep> {
    let name = |local: &str| scope_name(node, "linear_classifier", local);
    let raw_input = node.input.first().copied().unwrap_or("");
    let input = if plan.cast {
        name("Input")
    } else {
        String::from(raw_input)
    };
    let mut steps = Vec::new();
    if plan.cast {
        steps.push(BodyStep::new("Cast", &[raw_input], &[&input]).int("to", FLOAT_CODE));
    }
    steps.extend(matmul_steps(node, plan, &input));
    steps.extend(pair_steps(node, plan));
    steps.extend(post_steps(node, plan));
    steps
}

fn matmul_steps(node: &NodeProto<'_>, plan: &Plan<'_>, input: &str) -> Vec<BodyStep> {
    let name = |local: &str| scope_name(node, "linear_classifier", local);
    let has_intercepts = !floats_of(node, "intercepts").is_empty();
    let product = if has_intercepts {
        name("Product")
    } else {
        name("Raw")
    };
    let mut steps = weight_steps(node, plan, input);
    steps.push(BodyStep::new(
        "MatMul",
        &[input, &name("Weights")],
        &[&product],
    ));
    if has_intercepts {
        steps.extend(intercept_steps(node, input, &product));
    }
    steps
}

fn weight_steps(node: &NodeProto<'_>, plan: &Plan<'_>, input: &str) -> Vec<BodyStep> {
    let name = |local: &str| scope_name(node, "linear_classifier", local);
    let dims = [plan.rows as i64, plan.features as i64];
    alloc::vec![
        BodyStep::floats_constant(&name("Coefficients"), floats_of(node, "coefficients")),
        BodyStep::ints_constant(&name("Dims"), &dims),
        BodyStep::new(
            "CastLike",
            &[&name("Coefficients"), input],
            &[&name("CoefficientsLike")]
        ),
        BodyStep::new(
            "Reshape",
            &[&name("CoefficientsLike"), &name("Dims")],
            &[&name("Matrix")]
        ),
        BodyStep::new("Transpose", &[&name("Matrix")], &[&name("Weights")]).ints("perm", &[1, 0]),
    ]
}

fn intercept_steps(node: &NodeProto<'_>, input: &str, product: &str) -> Vec<BodyStep> {
    let name = |local: &str| scope_name(node, "linear_classifier", local);
    alloc::vec![
        BodyStep::floats_constant(&name("Intercepts"), floats_of(node, "intercepts")),
        BodyStep::new(
            "CastLike",
            &[&name("Intercepts"), input],
            &[&name("InterceptsLike")]
        ),
        BodyStep::new("Add", &[product, &name("InterceptsLike")], &[&name("Raw")]),
    ]
}

fn pair_steps(node: &NodeProto<'_>, plan: &Plan<'_>) -> Vec<BodyStep> {
    let name = |local: &str| scope_name(node, "linear_classifier", local);
    if plan.columns != 2 || plan.rows != 1 {
        return alloc::vec![rename(&name("Raw"), &name("Paired"))];
    }
    let mut steps = alloc::vec![
        BodyStep::new("Neg", &[&name("Raw")], &[&name("Negated")]),
        BodyStep::new(
            "Concat",
            &[&name("Negated"), &name("Raw")],
            &[&name("Joined")]
        )
        .int("axis", 1),
    ];
    steps.push(narrow_step(node, plan.wide));
    steps
}

fn rename(from: &str, target: &str) -> BodyStep {
    BodyStep::new("Identity", &[from], &[target])
}

fn narrow_step(node: &NodeProto<'_>, wide: bool) -> BodyStep {
    let name = |local: &str| scope_name(node, "linear_classifier", local);
    match wide {
        true => BodyStep::new("Cast", &[&name("Joined")], &[&name("Paired")]).int("to", FLOAT_CODE),
        false => BodyStep::new("Identity", &[&name("Joined")], &[&name("Paired")]),
    }
}

fn post_steps(node: &NodeProto<'_>, plan: &Plan<'_>) -> Vec<BodyStep> {
    let paired = scope_name(node, "linear_classifier", "Paired");
    let scores = scores_name(node);
    match plan.post {
        Post::None => alloc::vec![rename(&paired, &scores)],
        Post::Logistic => alloc::vec![BodyStep::new("Sigmoid", &[&paired], &[&scores])],
        Post::Softmax => {
            alloc::vec![BodyStep::new("Softmax", &[&paired], &[&scores]).int("axis", 1)]
        }
        Post::SoftmaxZero => softmax_zero_steps(node, &paired, &scores),
        Post::Probit => probit_steps(node, &paired, &scores),
    }
}

fn label_steps(node: &NodeProto<'_>, plan: &Plan<'_>) -> Vec<BodyStep> {
    if plan.columns > 1 {
        argmax_steps(node, plan)
    } else {
        threshold_steps(node, plan)
    }
}

fn argmax_steps(node: &NodeProto<'_>, plan: &Plan<'_>) -> Vec<BodyStep> {
    let name = |local: &str| scope_name(node, "linear_classifier", local);
    let output = node.output.first().copied().unwrap_or("");
    let scores = scores_name(node);
    if plan.labels.is_empty() {
        return alloc::vec![argmax(&scores, output)];
    }
    alloc::vec![
        argmax(&scores, &name("Index")),
        BodyStep::ints_constant(&name("Labels"), plan.labels),
        BodyStep::new("Gather", &[&name("Labels"), &name("Index")], &[output]),
    ]
}

fn argmax(scores: &str, output: &str) -> BodyStep {
    BodyStep::new("ArgMax", &[scores], &[output])
        .int("axis", 1)
        .int("keepdims", 0)
}

fn threshold_steps(node: &NodeProto<'_>, plan: &Plan<'_>) -> Vec<BodyStep> {
    let name = |local: &str| scope_name(node, "linear_classifier", local);
    let output = node.output.first().copied().unwrap_or("");
    let scores = scores_name(node);
    let hit = plan.labels.first().copied().unwrap_or(1);
    let mut steps = limit_steps(node, plan, &scores);
    steps.extend(alloc::vec![
        BodyStep::ints_constant(&name("Yes"), &[hit]),
        BodyStep::ints_constant(&name("No"), &[0]),
        BodyStep::new(
            "Where",
            &[&name("Hit"), &name("Yes"), &name("No")],
            &[&name("Picked")]
        ),
        BodyStep::ints_constant(&name("Flat"), &[-1]),
        BodyStep::new("Reshape", &[&name("Picked"), &name("Flat")], &[output]),
    ]);
    steps
}

fn limit_steps(node: &NodeProto<'_>, plan: &Plan<'_>, scores: &str) -> Vec<BodyStep> {
    let name = |local: &str| scope_name(node, "linear_classifier", local);
    let limit = if plan.post == Post::None { 0.0 } else { 0.5 };
    alloc::vec![
        BodyStep::float_constant(&name("Limit"), limit),
        BodyStep::new("CastLike", &[&name("Limit"), scores], &[&name("LimitLike")]),
        BodyStep::new(
            "GreaterOrEqual",
            &[scores, &name("LimitLike")],
            &[&name("Hit")]
        ),
    ]
}
