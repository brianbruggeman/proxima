//! The `SOFTMAX_ZERO` and `PROBIT` post transforms of `LinearClassifier`, each a
//! list of [`BodyStep`]s over ops that already lower.
//!
//! `SOFTMAX_ZERO` (`_common_classifier.py:15-30`): entries farther than `1e-7`
//! from zero become `exp(v - max)`, the rest `v * exp(-max)`; each row divides by
//! its sum, and a zero sum gives `0.5`. `PROBIT` (`:59-72`) is `1.41421356 *
//! erf_inv(2v - 1)` with the 0.147 approximation, a zero `(1 - t) * (1 + t)`
//! kept zero by an `Equal` select, and the sign `-1` below zero and `+1` otherwise.
//!
//! The constants are single width, which is exact for the single-width scores
//! the classifier makes of any other input; scores that stay wider are refused
//! by name.

use alloc::format;
use alloc::vec::Vec;

use proxima_tensor::op::ConstantLiteral;

use super::LowerError;
use super::function::BodyStep;
use super::ml::scope_name;
use super::ml_classifier::Post;
use super::string_tensor::refuse;
use crate::messages::NodeProto;

const ZERO_BAND: ConstantLiteral = 1e-7;
const PROBIT_LEAD: ConstantLiteral = 4.3307467;
const PROBIT_SLOPE: ConstantLiteral = 6.802721;

pub(super) fn refuse_wide_constants(
    node: &NodeProto<'_>,
    post: Post,
    wide_scores: bool,
) -> Result<(), LowerError> {
    let (transform, constants) = match post {
        Post::SoftmaxZero => ("SOFTMAX_ZERO", "1e-7"),
        Post::Probit => ("PROBIT", "2/(pi*0.147), 1/0.147 and 1.41421356"),
        _ => return Ok(()),
    };
    if !wide_scores {
        return Ok(());
    }
    let reason = format!(
        "post_transform {transform} on wide scores needs the constants {constants} at the scores' own width, which wait for wide constant tables"
    );
    Err(refuse(node, reason))
}

fn plain(op_type: &'static str, inputs: &[&str], output: &str) -> BodyStep {
    BodyStep::new(op_type, inputs, &[output])
}

fn reduce(op_type: &'static str, source: &str, output: &str) -> BodyStep {
    BodyStep::new(op_type, &[source], &[output])
        .ints("axes", &[1])
        .int("keepdims", 1)
}

pub(super) fn softmax_zero_steps(
    node: &NodeProto<'_>,
    paired: &str,
    scores: &str,
) -> Vec<BodyStep> {
    let mut steps = peak_steps(node, paired);
    steps.extend(entry_steps(node, paired));
    steps.extend(share_steps(node, scores));
    steps
}

fn peak_steps(node: &NodeProto<'_>, paired: &str) -> Vec<BodyStep> {
    let name = |local: &str| scope_name(node, "linear_classifier", local);
    alloc::vec![
        reduce("ReduceMax", paired, &name("Peak")),
        plain("Sub", &[paired, &name("Peak")], &name("Shifted")),
        plain("Exp", &[&name("Shifted")], &name("Raised")),
        plain("Neg", &[&name("Peak")], &name("NegPeak")),
        plain("Exp", &[&name("NegPeak")], &name("Damp")),
    ]
}

fn entry_steps(node: &NodeProto<'_>, paired: &str) -> Vec<BodyStep> {
    let name = |local: &str| scope_name(node, "linear_classifier", local);
    alloc::vec![
        plain("Mul", &[paired, &name("Damp")], &name("Tiny")),
        plain("Abs", &[paired], &name("Mag")),
        BodyStep::float_constant(&name("Band"), ZERO_BAND),
        plain("Greater", &[&name("Mag"), &name("Band")], &name("Large")),
        plain(
            "Where",
            &[&name("Large"), &name("Raised"), &name("Tiny")],
            &name("Entries")
        ),
    ]
}

fn share_steps(node: &NodeProto<'_>, scores: &str) -> Vec<BodyStep> {
    let name = |local: &str| scope_name(node, "linear_classifier", local);
    alloc::vec![
        reduce("ReduceSum", &name("Entries"), &name("Total")),
        plain("Div", &[&name("Entries"), &name("Total")], &name("Share")),
        BodyStep::float_constant(&name("Nothing"), 0.0),
        plain(
            "Equal",
            &[&name("Total"), &name("Nothing")],
            &name("Vacant")
        ),
        BodyStep::float_constant(&name("Half"), 0.5),
        plain(
            "Where",
            &[&name("Vacant"), &name("Half"), &name("Share")],
            scores
        ),
    ]
}

pub(super) fn probit_steps(node: &NodeProto<'_>, paired: &str, scores: &str) -> Vec<BodyStep> {
    let mut steps = argument_steps(node, paired);
    steps.extend(sign_steps(node));
    steps.extend(log_steps(node));
    steps.extend(root_steps(node));
    steps.extend(scale_steps(node, scores));
    steps
}

fn argument_steps(node: &NodeProto<'_>, paired: &str) -> Vec<BodyStep> {
    let name = |local: &str| scope_name(node, "linear_classifier", local);
    alloc::vec![
        BodyStep::float_constant(&name("Two"), 2.0),
        BodyStep::float_constant(&name("One"), 1.0),
        plain("Mul", &[paired, &name("Two")], &name("Doubled")),
        plain("Sub", &[&name("Doubled"), &name("One")], &name("Arg")),
    ]
}

fn sign_steps(node: &NodeProto<'_>) -> Vec<BodyStep> {
    let name = |local: &str| scope_name(node, "linear_classifier", local);
    alloc::vec![
        BodyStep::float_constant(&name("Zero"), 0.0),
        BodyStep::float_constant(&name("MinusOne"), -1.0),
        plain("Less", &[&name("Arg"), &name("Zero")], &name("Below")),
        plain(
            "Where",
            &[&name("Below"), &name("MinusOne"), &name("One")],
            &name("Sign")
        ),
    ]
}

fn log_steps(node: &NodeProto<'_>) -> Vec<BodyStep> {
    let name = |local: &str| scope_name(node, "linear_classifier", local);
    alloc::vec![
        plain("Sub", &[&name("One"), &name("Arg")], &name("Down")),
        plain("Add", &[&name("One"), &name("Arg")], &name("Up")),
        plain("Mul", &[&name("Down"), &name("Up")], &name("Product")),
        plain("Equal", &[&name("Product"), &name("Zero")], &name("Flat")),
        plain("Log", &[&name("Product")], &name("Logged")),
    ]
}

fn root_steps(node: &NodeProto<'_>) -> Vec<BodyStep> {
    let name = |local: &str| scope_name(node, "linear_classifier", local);
    let mut steps = alloc::vec![
        BodyStep::float_constant(&name("Half"), 0.5),
        BodyStep::float_constant(&name("Lead"), PROBIT_LEAD),
        BodyStep::float_constant(&name("Slope"), PROBIT_SLOPE),
        plain("Mul", &[&name("Half"), &name("Logged")], &name("HalfLog")),
        plain("Add", &[&name("Lead"), &name("HalfLog")], &name("Lifted")),
        plain("Mul", &[&name("Slope"), &name("Logged")], &name("Curve")),
    ];
    steps.extend(spread_steps(node));
    steps
}

fn spread_steps(node: &NodeProto<'_>) -> Vec<BodyStep> {
    let name = |local: &str| scope_name(node, "linear_classifier", local);
    alloc::vec![
        plain("Mul", &[&name("Lifted"), &name("Lifted")], &name("Square")),
        plain("Sub", &[&name("Square"), &name("Curve")], &name("Spread")),
        plain("Sqrt", &[&name("Spread")], &name("Root")),
        plain("Neg", &[&name("Lifted")], &name("Dropped")),
        plain("Add", &[&name("Dropped"), &name("Root")], &name("Inner")),
        plain("Sqrt", &[&name("Inner")], &name("Magnitude")),
    ]
}

fn scale_steps(node: &NodeProto<'_>, scores: &str) -> Vec<BodyStep> {
    let name = |local: &str| scope_name(node, "linear_classifier", local);
    alloc::vec![
        plain("Mul", &[&name("Sign"), &name("Magnitude")], &name("Signed")),
        plain(
            "Where",
            &[&name("Flat"), &name("Zero"), &name("Signed")],
            &name("Core")
        ),
        plain("Sqrt", &[&name("Two")], &name("Scale")),
        plain("Mul", &[&name("Scale"), &name("Core")], scores),
    ]
}
