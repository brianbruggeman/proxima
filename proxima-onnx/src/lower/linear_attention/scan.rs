//! The `Scan` stage of `LinearAttention`: one complete recurrence body per
//! `update_rule`, accumulated in the wide float and read through the
//! (optionally group-expanded) state.

use alloc::string::String;
use alloc::vec::Vec;

use super::{Heads, Name, UpdateRule};
use crate::lower::function::{BodyGraph, BodyStep};

pub(super) fn scan_step(rule: UpdateRule, heads: &Heads, name: Name<'_>) -> BodyStep {
    let mut operands = alloc::vec![name("State0"), name("Q4D"), name("K4D"), name("V4D")];
    let mut inputs = alloc::vec![name("state_in"), name("q_t"), name("k_t"), name("v_t")];
    if rule.has_decay() {
        operands.push(name("Decay4D"));
        inputs.push(name("decay_t"));
    }
    if rule.has_beta() {
        operands.push(name("Beta4D"));
        inputs.push(name("beta_t"));
    }
    let (state_out, output_t) = (name("state_out"), name("output_t"));
    let input_refs: Vec<&str> = inputs.iter().map(String::as_str).collect();
    let operand_refs: Vec<&str> = operands.iter().map(String::as_str).collect();
    let body = BodyGraph::new(
        &input_refs,
        &[&state_out, &output_t],
        recurrence_steps(rule, heads, name),
    );
    BodyStep::new(
        "Scan",
        &operand_refs,
        &[&name("FinalState"), &name("OutputAccum")],
    )
    .int("num_scan_inputs", rule.scan_input_count())
    .graph("body", body)
}

fn wide(source: &str, output: &str) -> BodyStep {
    BodyStep::new("Cast", &[source], &[output]).int("to", 1)
}

fn recurrence_steps(rule: UpdateRule, heads: &Heads, name: Name<'_>) -> Vec<BodyStep> {
    let mut steps = alloc::vec![
        wide(&name("q_t"), &name("q_t_f")),
        wide(&name("k_t"), &name("k_t_f")),
        wide(&name("v_t"), &name("v_t_f")),
    ];
    if rule.has_decay() {
        steps.push(wide(&name("decay_t"), &name("decay_t_f")));
    }
    if rule.has_beta() {
        steps.push(wide(&name("beta_t"), &name("beta_t_f")));
    }
    steps.extend(write_steps(rule, name));
    steps.extend(read_steps(heads, name));
    steps
}

fn write_steps(rule: UpdateRule, name: Name<'_>) -> Vec<BodyStep> {
    let (neg_one, neg_two) = (name("NegOne1D"), name("NegTwo1D"));
    let (column, row, outer) = (name("KtCol"), name("WriteRow"), name("Outer"));
    let mut steps = Vec::new();
    let mut base = name("state_in");
    if rule.has_decay() {
        let (exp, unsqueezed, decayed) =
            (name("DecayExp"), name("DecayExpUnsq"), name("DecayedState"));
        steps.push(BodyStep::new("Exp", &[&name("decay_t_f")], &[&exp]));
        steps.push(BodyStep::new(
            "Unsqueeze",
            &[&exp, &neg_one],
            &[&unsqueezed],
        ));
        steps.push(BodyStep::new("Mul", &[&base, &unsqueezed], &[&decayed]));
        base = decayed;
    }
    steps.push(BodyStep::new(
        "Unsqueeze",
        &[&name("k_t_f"), &neg_one],
        &[&column],
    ));
    if rule.has_beta() {
        steps.extend(delta_steps(&base, name));
    } else {
        steps.push(BodyStep::new(
            "Unsqueeze",
            &[&name("v_t_f"), &neg_two],
            &[&row],
        ));
    }
    steps.push(BodyStep::new("MatMul", &[&column, &row], &[&outer]));
    steps.push(BodyStep::new(
        "Add",
        &[&base, &outer],
        &[&name("state_out")],
    ));
    steps
}

fn delta_steps(base: &str, name: Name<'_>) -> Vec<BodyStep> {
    let (transposed, retrieved, squeezed) =
        (name("StateT"), name("Retrieved"), name("RetrievedSq"));
    let (diff, delta) = (name("Diff"), name("Delta"));
    alloc::vec![
        BodyStep::new("Transpose", &[base], &[&transposed]).ints("perm", &[0, 1, 3, 2]),
        BodyStep::new("MatMul", &[&transposed, &name("KtCol")], &[&retrieved]),
        BodyStep::new("Squeeze", &[&retrieved, &name("NegOne1D")], &[&squeezed]),
        BodyStep::new("Sub", &[&name("v_t_f"), &squeezed], &[&diff]),
        BodyStep::new("Mul", &[&name("beta_t_f"), &diff], &[&delta]),
        BodyStep::new(
            "Unsqueeze",
            &[&delta, &name("NegTwo1D")],
            &[&name("WriteRow")]
        ),
    ]
}

// the per-kv-head state is repeat-interleaved across its query heads before the read
fn read_steps(heads: &Heads, name: Name<'_>) -> Vec<BodyStep> {
    let neg_two = name("NegTwo1D");
    let (row, read, squeezed) = (name("QtRow"), name("ReadOut"), name("ReadSq"));
    let mut steps = Vec::new();
    let mut state = name("state_out");
    if heads.group_size() > 1 {
        let (unsqueezed, expanded, read_state) = (
            name("StateUnsq"),
            name("StateExpanded"),
            name("StateForRead"),
        );
        steps.push(BodyStep::new(
            "Unsqueeze",
            &[&state, &name("Two1D")],
            &[&unsqueezed],
        ));
        steps.push(BodyStep::new(
            "Expand",
            &[&unsqueezed, &name("StateExpandShape")],
            &[&expanded],
        ));
        steps.push(BodyStep::new(
            "Reshape",
            &[&expanded, &name("StateReadShape")],
            &[&read_state],
        ));
        state = read_state;
    }
    let scaled = name("output_t_f");
    steps.push(BodyStep::new(
        "Unsqueeze",
        &[&name("q_t_f"), &neg_two],
        &[&row],
    ));
    steps.push(BodyStep::new("MatMul", &[&row, &state], &[&read]));
    steps.push(BodyStep::new("Squeeze", &[&read, &neg_two], &[&squeezed]));
    steps.push(BodyStep::new(
        "Mul",
        &[&name("ScaleFactor"), &squeezed],
        &[&scaled],
    ));
    steps.push(BodyStep::new(
        "CastLike",
        &[&scaled, &name("q_t")],
        &[&name("output_t")],
    ));
    steps
}
