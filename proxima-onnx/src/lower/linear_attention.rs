//! `LinearAttention` (opset 27): the schema's own function body, built from the
//! node's attributes and inputs the way its context-dependent builder does
//! (nn/defs.cc:4283-4748) and lowered through
//! [`super::function::lower_body`]. The packed `(B, T, H*D)` operands are
//! reshaped to `(T, B, H, D)`, a `Scan` over `T` runs one recurrence body per
//! `update_rule` (linear, gated, delta, gated_delta) in the wide float, and
//! the per-step outputs are repacked to `(B, T, Hq*Dv)`.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use proxima_tensor::Op;

use super::extra::reject;
use super::function::{BodyStep, lower_body};
use super::{FoldState, LowerError, Value, attr_int, attr_str, find_attr, optional_input};
use crate::messages::NodeProto;

mod scan;

use scan::scan_step;

type Name<'scope> = &'scope dyn Fn(&str) -> String;

#[derive(Clone, Copy)]
enum UpdateRule {
    Linear,
    Gated,
    Delta,
    GatedDelta,
}

impl UpdateRule {
    fn parse(node: &NodeProto<'_>) -> Result<Self, LowerError> {
        match attr_str(node, "update_rule").unwrap_or(b"gated_delta") {
            b"linear" => Ok(Self::Linear),
            b"gated" => Ok(Self::Gated),
            b"delta" => Ok(Self::Delta),
            b"gated_delta" => Ok(Self::GatedDelta),
            other => Err(reject(
                node,
                format!(
                    "LinearAttention update_rule {:?} must be linear, gated, delta or gated_delta",
                    String::from_utf8_lossy(other)
                ),
            )),
        }
    }

    fn has_decay(self) -> bool {
        matches!(self, Self::Gated | Self::GatedDelta)
    }

    fn has_beta(self) -> bool {
        matches!(self, Self::Delta | Self::GatedDelta)
    }

    fn scan_input_count(self) -> i64 {
        3 + i64::from(self.has_decay()) + i64::from(self.has_beta())
    }
}

struct Heads {
    query: i64,
    key_value: i64,
}

impl Heads {
    fn parse(node: &NodeProto<'_>) -> Result<Self, LowerError> {
        let query = attr_int(node, "q_num_heads").filter(|count| *count > 0);
        let key_value = attr_int(node, "kv_num_heads").filter(|count| *count > 0);
        match (query, key_value) {
            (Some(query), Some(key_value)) if query % key_value == 0 => {
                Ok(Self { query, key_value })
            }
            _ => Err(reject(
                node,
                "LinearAttention needs q_num_heads as a positive multiple of a positive kv_num_heads"
                    .to_string(),
            )),
        }
    }

    fn group_size(&self) -> i64 {
        self.query / self.key_value
    }
}

/// `LinearAttention(query, key, value, past_state?, decay?, beta?)` into
/// `(output, present_state)`.
pub(super) fn lower_linear_attention(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let body = body_steps(node)?;
    lower_body(program, values, fold, &body)
}

fn body_steps(node: &NodeProto<'_>) -> Result<Vec<BodyStep>, LowerError> {
    let rule = UpdateRule::parse(node)?;
    let heads = Heads::parse(node)?;
    require_inputs(node, rule)?;
    let scope = node.output.first().copied().unwrap_or(node.name);
    let name = |local: &str| format!("{scope}/{local}");
    let mut steps = constant_steps(&heads, &name);
    steps.extend(packed_steps(node, rule, &name));
    steps.extend(state_steps(node, &name));
    steps.extend(scale_steps(node, &name));
    steps.extend(group_steps(&heads, &name));
    steps.push(scan_step(rule, &heads, &name));
    steps.extend(unpack_steps(node, &name));
    Ok(steps)
}

fn require_inputs(node: &NodeProto<'_>, rule: UpdateRule) -> Result<(), LowerError> {
    let missing = |index: usize, what: &str| {
        optional_input(node, index).map_or_else(
            || {
                Err(reject(
                    node,
                    format!("LinearAttention update_rule requires the {what} input"),
                ))
            },
            |_| Ok(()),
        )
    };
    if rule.has_decay() {
        missing(4, "decay")?;
    }
    if rule.has_beta() {
        missing(5, "beta")?;
    }
    Ok(())
}

fn constant_steps(heads: &Heads, name: Name<'_>) -> Vec<BodyStep> {
    let mut steps = alloc::vec![
        BodyStep::ints_constant(&name("NegOne1D"), &[-1]),
        BodyStep::ints_constant(&name("NegTwo1D"), &[-2]),
        BodyStep::ints_constant(&name("One1D"), &[1]),
        BodyStep::ints_constant(&name("HqConst"), &[heads.query]),
        BodyStep::ints_constant(&name("HkvConst"), &[heads.key_value]),
    ];
    if heads.group_size() > 1 {
        steps.push(BodyStep::ints_constant(
            &name("GroupSize"),
            &[heads.group_size()],
        ));
        steps.push(BodyStep::ints_constant(&name("Two1D"), &[2]));
    }
    steps
}

fn swap_axes(source: &str, output: &str) -> BodyStep {
    BodyStep::new("Transpose", &[source], &[output]).ints("perm", &[1, 0, 2, 3])
}

fn packed_steps(node: &NodeProto<'_>, rule: UpdateRule, name: Name<'_>) -> Vec<BodyStep> {
    let input = |index: usize| node.input.get(index).copied().unwrap_or("");
    let (batch, length) = (name("BatchDim"), name("SeqLenDim"));
    let (q_shape, kv_shape) = (name("QShape4D"), name("KVShape4D"));
    let (neg_one, q_heads, kv_heads) = (name("NegOne1D"), name("HqConst"), name("HkvConst"));
    let mut steps = alloc::vec![
        BodyStep::new("Shape", &[input(0)], &[&batch])
            .int("start", 0)
            .int("end", 1),
        BodyStep::new("Shape", &[input(0)], &[&length])
            .int("start", 1)
            .int("end", 2),
        BodyStep::new(
            "Concat",
            &[&batch, &length, &q_heads, &neg_one],
            &[&q_shape]
        )
        .int("axis", 0),
        BodyStep::new(
            "Concat",
            &[&batch, &length, &kv_heads, &neg_one],
            &[&kv_shape]
        )
        .int("axis", 0),
    ];
    let pack = |source: &str, shape: &str, local: &str| {
        let (reshaped, packed) = (
            name(&format!("{local}Reshaped")),
            name(&format!("{local}4D")),
        );
        [
            BodyStep::new("Reshape", &[source, shape], &[&reshaped]),
            swap_axes(&reshaped, &packed),
        ]
    };
    steps.extend(pack(input(0), &q_shape, "Q"));
    steps.extend(pack(input(1), &kv_shape, "K"));
    steps.extend(pack(input(2), &kv_shape, "V"));
    if rule.has_decay() {
        steps.extend(pack(input(4), &kv_shape, "Decay"));
    }
    if rule.has_beta() {
        let beta_shape = name("BetaShape4D");
        let one = name("One1D");
        steps.push(
            BodyStep::new("Concat", &[&batch, &length, &neg_one, &one], &[&beta_shape])
                .int("axis", 0),
        );
        steps.extend(pack(input(5), &beta_shape, "Beta"));
    }
    steps
}

// state and scale accumulate in the wide float; present_state is cast back after the scan
fn state_steps(node: &NodeProto<'_>, name: Name<'_>) -> Vec<BodyStep> {
    let input = |index: usize| node.input.get(index).copied().unwrap_or("");
    let (q_last, v_last) = (name("QLastDim"), name("VLastDim"));
    let (key_dim, value_dim) = (name("DkDim"), name("DvDim"));
    let mut steps = alloc::vec![
        BodyStep::new("Shape", &[input(0)], &[&q_last])
            .int("start", 2)
            .int("end", 3),
        BodyStep::new("Shape", &[input(2)], &[&v_last])
            .int("start", 2)
            .int("end", 3),
        BodyStep::new("Div", &[&q_last, &name("HqConst")], &[&key_dim]),
        BodyStep::new("Div", &[&v_last, &name("HkvConst")], &[&value_dim]),
    ];
    if let Some(past) = optional_input(node, 3) {
        steps.push(BodyStep::new("Cast", &[past], &[&name("State0")]).int("to", 1));
        return steps;
    }
    let shape = name("StateShape");
    steps.push(
        BodyStep::new(
            "Concat",
            &[&name("BatchDim"), &name("HkvConst"), &key_dim, &value_dim],
            &[&shape],
        )
        .int("axis", 0),
    );
    steps.push(BodyStep::new(
        "ConstantOfShape",
        &[&shape],
        &[&name("State0")],
    ));
    steps
}

fn scale_steps(node: &NodeProto<'_>, name: Name<'_>) -> Vec<BodyStep> {
    let scale = name("ScaleFactor");
    match find_attr(node, "scale").filter(|attribute| attribute.f != 0.0) {
        Some(attribute) => alloc::vec![BodyStep::float_constant_from(&scale, attribute)],
        None => {
            let (squeezed, wide, root) = (name("DkScalar"), name("DkFloat"), name("SqrtDk"));
            alloc::vec![
                BodyStep::new("Squeeze", &[&name("DkDim")], &[&squeezed]),
                BodyStep::new("Cast", &[&squeezed], &[&wide]).int("to", 1),
                BodyStep::new("Sqrt", &[&wide], &[&root]),
                BodyStep::new("Reciprocal", &[&root], &[&scale]),
            ]
        }
    }
}

fn group_steps(heads: &Heads, name: Name<'_>) -> Vec<BodyStep> {
    if heads.group_size() <= 1 {
        return Vec::new();
    }
    let (batch, key_dim, value_dim) = (name("BatchDim"), name("DkDim"), name("DvDim"));
    alloc::vec![
        BodyStep::new(
            "Concat",
            &[
                &batch,
                &name("HkvConst"),
                &name("GroupSize"),
                &key_dim,
                &value_dim
            ],
            &[&name("StateExpandShape")],
        )
        .int("axis", 0),
        BodyStep::new(
            "Concat",
            &[&batch, &name("HqConst"), &key_dim, &value_dim],
            &[&name("StateReadShape")],
        )
        .int("axis", 0),
    ]
}

fn unpack_steps(node: &NodeProto<'_>, name: Name<'_>) -> Vec<BodyStep> {
    let input = |index: usize| node.input.get(index).copied().unwrap_or("");
    let output_name = |index: usize, local: &str| {
        node.output
            .get(index)
            .copied()
            .filter(|bound| !bound.is_empty())
            .map_or_else(|| name(local), String::from)
    };
    let (transposed, shape) = (name("OutputTransposed"), name("OutputShape3D"));
    let anchor = optional_input(node, 3).unwrap_or(input(0));
    alloc::vec![
        swap_axes(&name("OutputAccum"), &transposed),
        BodyStep::new(
            "Concat",
            &[&name("BatchDim"), &name("SeqLenDim"), &name("NegOne1D")],
            &[&shape],
        )
        .int("axis", 0),
        BodyStep::new(
            "Reshape",
            &[&transposed, &shape],
            &[&output_name(0, "output")]
        ),
        BodyStep::new(
            "CastLike",
            &[&name("FinalState"), anchor],
            &[&output_name(1, "present_state")],
        ),
    ]
}
