//! Recurrent ops (`RNN` here; `GRU` and `LSTM` reuse the same builder) lowered
//! as a function body unrolled over the sequence axis, whose length is static
//! from the declared shape of `X`. [`lower_recurrence`] owns everything the
//! three ops share -- layout, per-step input slices, initial state, the `Y` and
//! `Y_h` assembly -- and takes the per-step cell as a parameter, so a new op
//! adds only its cell. Every step goes back through `lower_node` via
//! [`super::function::lower_body`].

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use proxima_tensor::Op;

use super::extra::{constant_operand, reject};
use super::function::{BodyStep, lower_body};
use super::{FoldState, LowerError, Value, attr_int, attr_str, find_attr, lookup, optional_input};
use crate::messages::NodeProto;

/// Names for one unrolled recurrence: every local value is `<scope>/<role>`.
pub(super) struct Scope {
    prefix: String,
    has_bias: bool,
    has_initial: bool,
    has_initial_cell: bool,
    has_peepholes: bool,
}

impl Scope {
    fn new(node: &NodeProto<'_>) -> Self {
        let prefix = node
            .output
            .iter()
            .copied()
            .find(|name| !name.is_empty())
            .unwrap_or(node.name);
        Self {
            prefix: prefix.to_string(),
            has_bias: optional_input(node, 3).is_some(),
            has_initial: optional_input(node, 5).is_some(),
            has_initial_cell: optional_input(node, 6).is_some(),
            has_peepholes: optional_input(node, 7).is_some(),
        }
    }

    pub(super) fn name(&self, role: &str) -> String {
        format!("{}/{role}", self.prefix)
    }

    pub(super) fn input_at(&self, step: usize) -> String {
        self.name(&format!("X{step}"))
    }

    pub(super) fn state(&self, step: usize) -> String {
        self.name(&format!("H{step}"))
    }

    pub(super) fn previous_state(&self, step: usize) -> Option<String> {
        match step {
            0 => self.has_initial.then(|| self.name("H_init")),
            _ => Some(self.state(step - 1)),
        }
    }

    pub(super) fn cell(&self, step: usize) -> String {
        self.name(&format!("C{step}"))
    }

    pub(super) fn previous_cell(&self, step: usize) -> Option<String> {
        match step {
            0 => self.has_initial_cell.then(|| self.name("C_init")),
            _ => Some(self.cell(step - 1)),
        }
    }
}

/// `RNN(X, W, R, B?, sequence_lens?, initial_h?)` into `(Y?, Y_h?)`.
pub(super) fn lower_rnn(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    lower_recurrence(program, values, fold, node, rnn_cell)
}

/// Unrolls `node` over its sequence axis, one `cell` call per step. The cell
/// returns the steps that bind `scope.state(step)` from `scope.input_at(step)`,
/// `scope.previous_state(step)`, the transposed weights `W_T` and `R_T`, and
/// the squeezed bias `B`.
pub(super) fn lower_recurrence(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
    cell: impl Fn(&Scope, &NodeProto<'_>, usize) -> Result<Vec<BodyStep>, LowerError>,
) -> Result<(), LowerError> {
    require_forward(node)?;
    let batchwise = attr_int(node, "layout").unwrap_or(0) == 1;
    let length = sequence_length(values, node, batchwise)?;
    require_full_lengths(node, fold, length)?;
    let scope = Scope::new(node);
    let mut steps = prepare_steps(node, &scope, batchwise, length);
    for step in 0..length {
        steps.extend(cell(&scope, node, step)?);
    }
    steps.extend(output_steps(node, &scope, batchwise, length));
    lower_body(program, values, fold, &steps)
}

fn require_forward(node: &NodeProto<'_>) -> Result<(), LowerError> {
    match attr_str(node, "direction").unwrap_or(b"forward") {
        b"forward" => Ok(()),
        other => Err(reject(
            node,
            format!(
                "{} direction {:?} is not lowered, only forward",
                node.op_type,
                String::from_utf8_lossy(other)
            ),
        )),
    }
}

fn sequence_length(
    values: &BTreeMap<String, Value>,
    node: &NodeProto<'_>,
    batchwise: bool,
) -> Result<usize, LowerError> {
    let shape = &lookup(values, node, 0)?.shape;
    match shape.get(usize::from(batchwise)).copied() {
        Some(length) if length > 0 => Ok(length as usize),
        _ => Err(reject(
            node,
            format!(
                "{} needs a static sequence length, X is {shape:?}",
                node.op_type
            ),
        )),
    }
}

fn require_full_lengths(
    node: &NodeProto<'_>,
    fold: &FoldState,
    length: usize,
) -> Result<(), LowerError> {
    if optional_input(node, 4).is_none() {
        return Ok(());
    }
    let lengths = constant_operand(node, fold, 4)?;
    match lengths.iter().find(|&&entry| entry != length as i64) {
        Some(entry) => Err(reject(
            node,
            format!(
                "{} sequence_lens entry {entry} differs from the sequence length {length}",
                node.op_type
            ),
        )),
        None => Ok(()),
    }
}

fn prepare_steps(
    node: &NodeProto<'_>,
    scope: &Scope,
    batchwise: bool,
    length: usize,
) -> Vec<BodyStep> {
    let input = node.input.first().copied().unwrap_or("");
    let axis_zero = scope.name("Axis0");
    let mut steps = alloc::vec![BodyStep::ints_constant(&axis_zero, &[0])];
    let sequence = scope.name("X_seq");
    if batchwise {
        steps.push(BodyStep::new("Transpose", &[input], &[&sequence]).ints("perm", &[1, 0, 2]));
    }
    let source = if batchwise { sequence.as_str() } else { input };
    steps.extend(weight_steps(node, scope));
    steps.extend(initial_steps(node, scope, batchwise, (5, "H_init")));
    steps.extend(initial_steps(node, scope, batchwise, (6, "C_init")));
    steps.extend(slice_steps(scope, source, length));
    steps
}

fn weight_steps(node: &NodeProto<'_>, scope: &Scope) -> Vec<BodyStep> {
    let axis_zero = scope.name("Axis0");
    let mut steps = Vec::new();
    for (index, role) in [(1, "W"), (2, "R")] {
        let source = node.input.get(index).copied().unwrap_or("");
        let (squeezed, transposed) = (scope.name(role), scope.name(&format!("{role}_T")));
        steps.push(BodyStep::new(
            "Squeeze",
            &[source, &axis_zero],
            &[&squeezed],
        ));
        steps.push(BodyStep::new("Transpose", &[&squeezed], &[&transposed]).ints("perm", &[1, 0]));
    }
    if let Some(bias) = optional_input(node, 3) {
        steps.push(BodyStep::new(
            "Squeeze",
            &[bias, &axis_zero],
            &[&scope.name("B")],
        ));
    }
    steps
}

fn initial_steps(
    node: &NodeProto<'_>,
    scope: &Scope,
    batchwise: bool,
    (index, role): (usize, &str),
) -> Vec<BodyStep> {
    let Some(initial) = optional_input(node, index) else {
        return Vec::new();
    };
    let (axis_zero, ordered, squeezed) = (
        scope.name("Axis0"),
        scope.name(&format!("{role}_ordered")),
        scope.name(role),
    );
    let source = if batchwise { ordered.as_str() } else { initial };
    let mut steps = Vec::new();
    if batchwise {
        steps.push(BodyStep::new("Transpose", &[initial], &[&ordered]).ints("perm", &[1, 0, 2]));
    }
    steps.push(BodyStep::new(
        "Squeeze",
        &[source, &axis_zero],
        &[&squeezed],
    ));
    steps
}

fn slice_steps(scope: &Scope, sequence: &str, length: usize) -> Vec<BodyStep> {
    let axis_zero = scope.name("Axis0");
    let mut steps = Vec::new();
    for step in 0..length {
        let (start, end) = (
            scope.name(&format!("Start{step}")),
            scope.name(&format!("End{step}")),
        );
        let (slab, input) = (scope.name(&format!("XS{step}")), scope.input_at(step));
        steps.push(BodyStep::ints_constant(&start, &[step as i64]));
        steps.push(BodyStep::ints_constant(&end, &[step as i64 + 1]));
        steps.push(BodyStep::new(
            "Slice",
            &[sequence, &start, &end, &axis_zero],
            &[&slab],
        ));
        steps.push(BodyStep::new("Squeeze", &[&slab, &axis_zero], &[&input]));
    }
    steps
}

fn output_steps(
    node: &NodeProto<'_>,
    scope: &Scope,
    batchwise: bool,
    length: usize,
) -> Vec<BodyStep> {
    let mut steps = Vec::new();
    let wanted = |index: usize| {
        node.output
            .get(index)
            .copied()
            .filter(|name| !name.is_empty())
    };
    if let Some(sequence) = wanted(0) {
        steps.extend(sequence_steps(scope, sequence, batchwise, length));
    }
    if let Some(last) = wanted(1) {
        steps.extend(last_state_steps(
            scope,
            last,
            &scope.state(length - 1),
            batchwise,
        ));
    }
    if let Some(last) = wanted(2) {
        steps.extend(last_state_steps(
            scope,
            last,
            &scope.cell(length - 1),
            batchwise,
        ));
    }
    steps
}

fn sequence_steps(scope: &Scope, output: &str, batchwise: bool, length: usize) -> Vec<BodyStep> {
    let axis_zero = scope.name("Axis0");
    let mut steps = Vec::new();
    let lifted: Vec<String> = (0..length)
        .map(|step| scope.name(&format!("HU{step}")))
        .collect();
    for (step, name) in lifted.iter().enumerate() {
        steps.push(BodyStep::new(
            "Unsqueeze",
            &[&scope.state(step), &axis_zero],
            &[name],
        ));
    }
    let (joined, axis_one) = (scope.name("Ycat"), scope.name("Axis1"));
    let operands: Vec<&str> = lifted.iter().map(String::as_str).collect();
    steps.push(match operands.as_slice() {
        [only] => BodyStep::new("Identity", &[only], &[&joined]),
        _ => BodyStep::new("Concat", &operands, &[&joined]).int("axis", 0),
    });
    steps.push(BodyStep::ints_constant(&axis_one, &[1]));
    let direction = scope.name("Y_dir");
    let target = if batchwise {
        direction.as_str()
    } else {
        output
    };
    steps.push(BodyStep::new("Unsqueeze", &[&joined, &axis_one], &[target]));
    if batchwise {
        steps.push(BodyStep::new("Transpose", &[target], &[output]).ints("perm", &[2, 0, 1, 3]));
    }
    steps
}

fn last_state_steps(scope: &Scope, output: &str, last: &str, batchwise: bool) -> Vec<BodyStep> {
    let (axis_zero, direction) = (scope.name("Axis0"), scope.name(&format!("{last}_dir")));
    let target = if batchwise {
        direction.as_str()
    } else {
        output
    };
    let mut steps = alloc::vec![BodyStep::new("Unsqueeze", &[last, &axis_zero], &[target])];
    if batchwise {
        steps.push(BodyStep::new("Transpose", &[target], &[output]).ints("perm", &[1, 0, 2]));
    }
    steps
}

fn hidden_size(node: &NodeProto<'_>) -> Result<i64, LowerError> {
    attr_int(node, "hidden_size")
        .filter(|&hidden| hidden > 0)
        .ok_or_else(|| {
            reject(
                node,
                format!("{} needs a positive hidden_size", node.op_type),
            )
        })
}

fn activation_of(node: &NodeProto<'_>) -> Result<&'static str, LowerError> {
    if find_attr(node, "activation_alpha").is_some() || find_attr(node, "activation_beta").is_some()
    {
        return Err(reject(
            node,
            "RNN activation_alpha and activation_beta are not lowered".to_string(),
        ));
    }
    let named =
        find_attr(node, "activations").and_then(|attribute| attribute.strings.first().copied());
    match named.unwrap_or(b"Tanh") {
        text if text.eq_ignore_ascii_case(b"Tanh") => Ok("Tanh"),
        text if text.eq_ignore_ascii_case(b"Relu") => Ok("Relu"),
        text if text.eq_ignore_ascii_case(b"Sigmoid") => Ok("Sigmoid"),
        other => Err(reject(
            node,
            format!(
                "RNN activation {:?} must be Tanh, Relu or Sigmoid",
                String::from_utf8_lossy(other)
            ),
        )),
    }
}

/// `H_t = f(X_t . W_T + H_(t-1) . R_T + Wb + Rb)`; with no `initial_h` the
/// first step has no recurrent term, which is the same sum with `H_(-1) = 0`.
fn rnn_cell(scope: &Scope, node: &NodeProto<'_>, step: usize) -> Result<Vec<BodyStep>, LowerError> {
    let activation = activation_of(node)?;
    let mut steps = if step == 0 {
        bias_steps(node, scope)?
    } else {
        Vec::new()
    };
    let mut current = scope.name(&format!("XW{step}"));
    steps.push(BodyStep::new(
        "MatMul",
        &[&scope.input_at(step), &scope.name("W_T")],
        &[&current],
    ));
    if let Some(previous) = scope.previous_state(step) {
        let (recurrent, summed) = (
            scope.name(&format!("HR{step}")),
            scope.name(&format!("Sum{step}")),
        );
        steps.push(BodyStep::new(
            "MatMul",
            &[&previous, &scope.name("R_T")],
            &[&recurrent],
        ));
        steps.push(BodyStep::new("Add", &[&current, &recurrent], &[&summed]));
        current = summed;
    }
    if scope.has_bias {
        let biased = scope.name(&format!("Biased{step}"));
        steps.push(BodyStep::new(
            "Add",
            &[&current, &scope.name("Bsum")],
            &[&biased],
        ));
        current = biased;
    }
    if let Some(bound) = find_attr(node, "clip") {
        let clipped = scope.name(&format!("Clipped{step}"));
        let (low, high) = (scope.name("ClipLow"), scope.name("ClipHigh"));
        steps.push(BodyStep::float_constant_from(&high, bound));
        steps.push(BodyStep::new("Neg", &[&high], &[&low]));
        steps.push(BodyStep::new("Clip", &[&current, &low, &high], &[&clipped]));
        current = clipped;
    }
    steps.push(BodyStep::new(
        activation,
        &[&current],
        &[&scope.state(step)],
    ));
    Ok(steps)
}

fn bias_steps(node: &NodeProto<'_>, scope: &Scope) -> Result<Vec<BodyStep>, LowerError> {
    if !scope.has_bias {
        return Ok(Vec::new());
    }
    let hidden = hidden_size(node)?;
    let (axis_zero, bias) = (scope.name("Axis0"), scope.name("B"));
    let bounds = [
        ("WbStart", 0),
        ("WbEnd", hidden),
        ("RbStart", hidden),
        ("RbEnd", 2 * hidden),
    ];
    let mut steps: Vec<BodyStep> = bounds
        .iter()
        .map(|&(role, bound)| BodyStep::ints_constant(&scope.name(role), &[bound]))
        .collect();
    for (half, from, to) in [("Wb", "WbStart", "WbEnd"), ("Rb", "RbStart", "RbEnd")] {
        let (from, to) = (scope.name(from), scope.name(to));
        steps.push(BodyStep::new(
            "Slice",
            &[&bias, &from, &to, &axis_zero],
            &[&scope.name(half)],
        ));
    }
    steps.push(BodyStep::new(
        "Add",
        &[&scope.name("Wb"), &scope.name("Rb")],
        &[&scope.name("Bsum")],
    ));
    Ok(steps)
}

/// `GRU(X, W, R, B?, sequence_lens?, initial_h?)` into `(Y?, Y_h?)`.
pub(super) fn lower_gru(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    lower_recurrence(program, values, fold, node, gru_cell)
}

/// Slices the transposed `W_T` and `R_T` (and the squeezed `B`, when given)
/// into `gates` equal parts: `WG<k>`, `RG<k>`, `Wb<k>` and `Rb<k>`. The gate
/// order is the op's own (GRU z, r, h), so LSTM's four gates reuse it.
fn gate_steps(
    node: &NodeProto<'_>,
    scope: &Scope,
    gates: usize,
) -> Result<Vec<BodyStep>, LowerError> {
    let hidden = hidden_size(node)?;
    let (axis_zero, axis_one) = (scope.name("Axis0"), scope.name("Axis1"));
    let mut steps = alloc::vec![BodyStep::ints_constant(&axis_one, &[1])];
    for gate in 0..gates {
        let (start, end) = (
            scope.name(&format!("GStart{gate}")),
            scope.name(&format!("GEnd{gate}")),
        );
        steps.push(BodyStep::ints_constant(&start, &[gate as i64 * hidden]));
        steps.push(BodyStep::ints_constant(&end, &[(gate as i64 + 1) * hidden]));
        for role in ["W", "R"] {
            steps.push(BodyStep::new(
                "Slice",
                &[&scope.name(&format!("{role}_T")), &start, &end, &axis_one],
                &[&scope.name(&format!("{role}G{gate}"))],
            ));
        }
        if scope.has_bias {
            let (second_start, second_end) = (
                scope.name(&format!("GRStart{gate}")),
                scope.name(&format!("GREnd{gate}")),
            );
            steps.push(BodyStep::ints_constant(
                &second_start,
                &[(gates + gate) as i64 * hidden],
            ));
            steps.push(BodyStep::ints_constant(
                &second_end,
                &[(gates + gate + 1) as i64 * hidden],
            ));
            for (role, from, to) in [("Wb", &start, &end), ("Rb", &second_start, &second_end)] {
                steps.push(BodyStep::new(
                    "Slice",
                    &[&scope.name("B"), from, to, &axis_zero],
                    &[&scope.name(&format!("{role}{gate}"))],
                ));
            }
        }
    }
    Ok(steps)
}

fn require_gru_activations(node: &NodeProto<'_>) -> Result<(), LowerError> {
    if find_attr(node, "activation_alpha").is_some() || find_attr(node, "activation_beta").is_some()
    {
        return Err(reject(
            node,
            "GRU activation_alpha and activation_beta are not lowered".to_string(),
        ));
    }
    let named =
        find_attr(node, "activations").map_or(&[][..], |attribute| attribute.strings.as_slice());
    match named {
        [] => Ok(()),
        [gate, candidate]
            if gate.eq_ignore_ascii_case(b"Sigmoid") && candidate.eq_ignore_ascii_case(b"Tanh") =>
        {
            Ok(())
        }
        _ => Err(reject(
            node,
            "GRU activations must be Sigmoid then Tanh".to_string(),
        )),
    }
}

fn gru_setup(
    node: &NodeProto<'_>,
    scope: &Scope,
    reset_after: bool,
) -> Result<Vec<BodyStep>, LowerError> {
    require_gru_activations(node)?;
    let mut steps = gate_steps(node, scope, 3)?;
    steps.extend(bias_sum_steps(scope, if reset_after { 2 } else { 3 }));
    steps.extend(clip_bound_steps(node, scope));
    Ok(steps)
}

fn bias_sum_steps(scope: &Scope, summed: usize) -> Vec<BodyStep> {
    if !scope.has_bias {
        return Vec::new();
    }
    (0..summed)
        .map(|gate| {
            BodyStep::new(
                "Add",
                &[
                    &scope.name(&format!("Wb{gate}")),
                    &scope.name(&format!("Rb{gate}")),
                ],
                &[&scope.name(&format!("Bg{gate}"))],
            )
        })
        .collect()
}

fn clip_bound_steps(node: &NodeProto<'_>, scope: &Scope) -> Vec<BodyStep> {
    let Some(bound) = find_attr(node, "clip") else {
        return Vec::new();
    };
    let (low, high) = (scope.name("ClipLow"), scope.name("ClipHigh"));
    alloc::vec![
        BodyStep::float_constant_from(&high, bound),
        BodyStep::new("Neg", &[&high], &[&low]),
    ]
}

fn project(
    steps: &mut Vec<BodyStep>,
    scope: &Scope,
    label: &str,
    left: &str,
    weight: &str,
) -> String {
    let product = scope.name(label);
    steps.push(BodyStep::new(
        "MatMul",
        &[left, &scope.name(weight)],
        &[&product],
    ));
    product
}

fn combine(
    steps: &mut Vec<BodyStep>,
    scope: &Scope,
    label: &str,
    op_type: &'static str,
    left: &str,
    right: &str,
) -> String {
    let combined = scope.name(label);
    steps.push(BodyStep::new(op_type, &[left, right], &[&combined]));
    combined
}

fn clipped(
    steps: &mut Vec<BodyStep>,
    scope: &Scope,
    node: &NodeProto<'_>,
    label: &str,
    source: String,
) -> String {
    if find_attr(node, "clip").is_none() {
        return source;
    }
    let bounded = scope.name(label);
    let (low, high) = (scope.name("ClipLow"), scope.name("ClipHigh"));
    steps.push(BodyStep::new("Clip", &[&source, &low, &high], &[&bounded]));
    bounded
}

/// `act(X_t . WG<gate> + H_(t-1) . RG<gate> + Bg<gate>)`; with no previous
/// state the recurrent term is the same sum with `H = 0`.
fn gate_activation(
    steps: &mut Vec<BodyStep>,
    scope: &Scope,
    node: &NodeProto<'_>,
    step: usize,
    gate: usize,
) -> String {
    let sum = gate_preactivation(steps, scope, step, gate);
    activated(steps, scope, node, (step, gate), sum, "Sigmoid")
}

fn activated(
    steps: &mut Vec<BodyStep>,
    scope: &Scope,
    node: &NodeProto<'_>,
    (step, gate): (usize, usize),
    sum: String,
    function: &'static str,
) -> String {
    let bounded = clipped(steps, scope, node, &format!("ClippedG{gate}_{step}"), sum);
    let output = scope.name(&format!("Gate{gate}_{step}"));
    steps.push(BodyStep::new(function, &[&bounded], &[&output]));
    output
}

fn gate_preactivation(
    steps: &mut Vec<BodyStep>,
    scope: &Scope,
    step: usize,
    gate: usize,
) -> String {
    let weight = format!("WG{gate}");
    let mut sum = project(
        steps,
        scope,
        &format!("XG{gate}_{step}"),
        &scope.input_at(step),
        &weight,
    );
    if let Some(previous) = scope.previous_state(step) {
        let recurrent = project(
            steps,
            scope,
            &format!("HG{gate}_{step}"),
            &previous,
            &format!("RG{gate}"),
        );
        sum = combine(
            steps,
            scope,
            &format!("SumG{gate}_{step}"),
            "Add",
            &sum,
            &recurrent,
        );
    }
    if scope.has_bias {
        sum = combine(
            steps,
            scope,
            &format!("BiasedG{gate}_{step}"),
            "Add",
            &sum,
            &scope.name(&format!("Bg{gate}")),
        );
    }
    sum
}

/// The candidate `h`: `linear_before_reset = 0` multiplies `r` into `H` before
/// the recurrent weights, otherwise after them.
fn candidate_activation(
    steps: &mut Vec<BodyStep>,
    scope: &Scope,
    node: &NodeProto<'_>,
    step: usize,
    reset: &str,
) -> String {
    let reset_after = attr_int(node, "linear_before_reset").unwrap_or(0) != 0;
    let mut sum = project(
        steps,
        scope,
        &format!("XG2_{step}"),
        &scope.input_at(step),
        "WG2",
    );
    let previous = scope.previous_state(step);
    let recurrent = match (&previous, reset_after) {
        (Some(state), true) => {
            let raw = project(steps, scope, &format!("HG2_{step}"), state, "RG2");
            let shifted = if scope.has_bias {
                combine(
                    steps,
                    scope,
                    &format!("HRb2_{step}"),
                    "Add",
                    &raw,
                    &scope.name("Rb2"),
                )
            } else {
                raw
            };
            Some(combine(
                steps,
                scope,
                &format!("ResetH2_{step}"),
                "Mul",
                reset,
                &shifted,
            ))
        }
        (Some(state), false) => {
            let gated = combine(
                steps,
                scope,
                &format!("ResetH2_{step}"),
                "Mul",
                reset,
                state,
            );
            Some(project(steps, scope, &format!("HG2_{step}"), &gated, "RG2"))
        }
        (None, true) if scope.has_bias => Some(combine(
            steps,
            scope,
            &format!("ResetH2_{step}"),
            "Mul",
            reset,
            &scope.name("Rb2"),
        )),
        (None, _) => None,
    };
    if let Some(term) = recurrent {
        sum = combine(steps, scope, &format!("SumG2_{step}"), "Add", &sum, &term);
    }
    if scope.has_bias {
        let bias = if reset_after { "Wb2" } else { "Bg2" };
        sum = combine(
            steps,
            scope,
            &format!("BiasedG2_{step}"),
            "Add",
            &sum,
            &scope.name(bias),
        );
    }
    let bounded = clipped(steps, scope, node, &format!("ClippedG2_{step}"), sum);
    let output = scope.name(&format!("Gate2_{step}"));
    steps.push(BodyStep::new("Tanh", &[&bounded], &[&output]));
    output
}

/// `H_t = (1 - z) * h + z * H_(t-1)`, written as `h - z*h + z*H_(t-1)` so the
/// body needs no constant one; with no previous state the last term is zero.
fn blend_state(
    steps: &mut Vec<BodyStep>,
    scope: &Scope,
    step: usize,
    update: &str,
    candidate: &str,
) {
    let kept = combine(steps, scope, &format!("ZH{step}"), "Mul", update, candidate);
    let Some(previous) = scope.previous_state(step) else {
        steps.push(BodyStep::new(
            "Sub",
            &[candidate, &kept],
            &[&scope.state(step)],
        ));
        return;
    };
    let carried = combine(steps, scope, &format!("ZP{step}"), "Mul", update, &previous);
    let fresh = combine(
        steps,
        scope,
        &format!("Fresh{step}"),
        "Sub",
        candidate,
        &kept,
    );
    steps.push(BodyStep::new(
        "Add",
        &[&fresh, &carried],
        &[&scope.state(step)],
    ));
}

fn gru_cell(scope: &Scope, node: &NodeProto<'_>, step: usize) -> Result<Vec<BodyStep>, LowerError> {
    let reset_after = attr_int(node, "linear_before_reset").unwrap_or(0) != 0;
    let mut steps = if step == 0 {
        gru_setup(node, scope, reset_after)?
    } else {
        Vec::new()
    };
    let update = gate_activation(&mut steps, scope, node, step, 0);
    let reset = gate_activation(&mut steps, scope, node, step, 1);
    let candidate = candidate_activation(&mut steps, scope, node, step, &reset);
    blend_state(&mut steps, scope, step, &update, &candidate);
    Ok(steps)
}

/// `LSTM(X, W, R, B?, sequence_lens?, initial_h?, initial_c?, P?)` into
/// `(Y?, Y_h?, Y_c?)`.
pub(super) fn lower_lstm(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    lower_recurrence(program, values, fold, node, lstm_cell)
}

fn require_lstm_defaults(node: &NodeProto<'_>) -> Result<(), LowerError> {
    if find_attr(node, "activation_alpha").is_some() || find_attr(node, "activation_beta").is_some()
    {
        return Err(reject(
            node,
            "LSTM activation_alpha and activation_beta are not lowered".to_string(),
        ));
    }
    if attr_int(node, "input_forget").unwrap_or(0) != 0 {
        return Err(reject(node, "LSTM input_forget is not lowered".to_string()));
    }
    let named =
        find_attr(node, "activations").map_or(&[][..], |attribute| attribute.strings.as_slice());
    match named {
        [] => Ok(()),
        [gate, cell, output]
            if gate.eq_ignore_ascii_case(b"Sigmoid")
                && cell.eq_ignore_ascii_case(b"Tanh")
                && output.eq_ignore_ascii_case(b"Tanh") =>
        {
            Ok(())
        }
        _ => Err(reject(
            node,
            "LSTM activations must be Sigmoid, Tanh then Tanh".to_string(),
        )),
    }
}

/// Splits the squeezed peephole vector `P` into `PG0` (i), `PG1` (o) and
/// `PG2` (f), reusing the gate bounds `gate_steps` already bound.
fn peephole_steps(node: &NodeProto<'_>, scope: &Scope) -> Vec<BodyStep> {
    let Some(source) = optional_input(node, 7) else {
        return Vec::new();
    };
    let (axis_zero, peephole) = (scope.name("Axis0"), scope.name("P"));
    let mut steps = alloc::vec![BodyStep::new(
        "Squeeze",
        &[source, &axis_zero],
        &[&peephole],
    )];
    for gate in 0..3 {
        steps.push(BodyStep::new(
            "Slice",
            &[
                &peephole,
                &scope.name(&format!("GStart{gate}")),
                &scope.name(&format!("GEnd{gate}")),
                &axis_zero,
            ],
            &[&scope.name(&format!("PG{gate}"))],
        ));
    }
    steps
}

fn lstm_setup(node: &NodeProto<'_>, scope: &Scope) -> Result<Vec<BodyStep>, LowerError> {
    require_lstm_defaults(node)?;
    let mut steps = gate_steps(node, scope, 4)?;
    steps.extend(bias_sum_steps(scope, 4));
    steps.extend(clip_bound_steps(node, scope));
    steps.extend(peephole_steps(node, scope));
    Ok(steps)
}

/// A sigmoid gate whose pre-activation also carries `P_gate * cell` when
/// peepholes are given and the cell it reads exists.
fn peephole_gate(
    steps: &mut Vec<BodyStep>,
    scope: &Scope,
    node: &NodeProto<'_>,
    (step, gate): (usize, usize),
    cell: Option<&str>,
) -> String {
    let mut sum = gate_preactivation(steps, scope, step, gate);
    if let (true, Some(cell)) = (scope.has_peepholes, cell) {
        let weight = scope.name(&format!("PG{gate}"));
        let term = combine(
            steps,
            scope,
            &format!("PeepG{gate}_{step}"),
            "Mul",
            &weight,
            cell,
        );
        sum = combine(
            steps,
            scope,
            &format!("PeepSumG{gate}_{step}"),
            "Add",
            &sum,
            &term,
        );
    }
    activated(steps, scope, node, (step, gate), sum, "Sigmoid")
}

/// `C_t = f * C_(t-1) + i * c`, with the first term absent when there is no
/// previous cell (the same sum with `C = 0`).
fn blend_cell(
    steps: &mut Vec<BodyStep>,
    scope: &Scope,
    step: usize,
    (input_gate, forget_gate, candidate): (&str, &str, &str),
) {
    let fresh = combine(
        steps,
        scope,
        &format!("IC{step}"),
        "Mul",
        input_gate,
        candidate,
    );
    let Some(previous) = scope.previous_cell(step) else {
        steps.push(BodyStep::new("Identity", &[&fresh], &[&scope.cell(step)]));
        return;
    };
    let kept = combine(
        steps,
        scope,
        &format!("FC{step}"),
        "Mul",
        forget_gate,
        &previous,
    );
    steps.push(BodyStep::new("Add", &[&kept, &fresh], &[&scope.cell(step)]));
}

fn lstm_cell(
    scope: &Scope,
    node: &NodeProto<'_>,
    step: usize,
) -> Result<Vec<BodyStep>, LowerError> {
    let mut steps = if step == 0 {
        lstm_setup(node, scope)?
    } else {
        Vec::new()
    };
    let previous = scope.previous_cell(step);
    let input_gate = peephole_gate(&mut steps, scope, node, (step, 0), previous.as_deref());
    let forget_gate = peephole_gate(&mut steps, scope, node, (step, 2), previous.as_deref());
    let candidate_sum = gate_preactivation(&mut steps, scope, step, 3);
    let candidate = activated(&mut steps, scope, node, (step, 3), candidate_sum, "Tanh");
    blend_cell(
        &mut steps,
        scope,
        step,
        (&input_gate, &forget_gate, &candidate),
    );
    let cell = scope.cell(step);
    let output_gate = peephole_gate(&mut steps, scope, node, (step, 1), Some(&cell));
    let squashed = scope.name(&format!("TanhC{step}"));
    steps.push(BodyStep::new("Tanh", &[&cell], &[&squashed]));
    steps.push(BodyStep::new(
        "Mul",
        &[&output_gate, &squashed],
        &[&scope.state(step)],
    ));
    Ok(steps)
}
