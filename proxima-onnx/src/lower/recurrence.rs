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
    steps.extend(initial_steps(node, scope, batchwise));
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

fn initial_steps(node: &NodeProto<'_>, scope: &Scope, batchwise: bool) -> Vec<BodyStep> {
    let Some(initial) = optional_input(node, 5) else {
        return Vec::new();
    };
    let (axis_zero, ordered, squeezed) = (
        scope.name("Axis0"),
        scope.name("H_init_ordered"),
        scope.name("H_init"),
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
        steps.extend(last_state_steps(scope, last, batchwise, length));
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

fn last_state_steps(scope: &Scope, output: &str, batchwise: bool, length: usize) -> Vec<BodyStep> {
    let (axis_zero, direction) = (scope.name("Axis0"), scope.name("Yh_dir"));
    let last = scope.state(length - 1);
    let target = if batchwise {
        direction.as_str()
    } else {
        output
    };
    let mut steps = alloc::vec![BodyStep::new("Unsqueeze", &[&last, &axis_zero], &[target])];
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
