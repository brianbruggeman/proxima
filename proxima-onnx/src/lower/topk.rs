//! `TopK(x, k)` lowered through [`super::function::lower_body`] from pairwise
//! ranks: element `i` ranks `#{j : x_j beats x_i} + #{j < i : x_j == x_i}`
//! along `axis`, so a tie falls to the lower index as ONNX requires. Output
//! position `p` then sums, over `i`, the `x_i` (and the index `i`) whose rank
//! is `p`; exactly one term survives the `Where`, so the sum is exact and no
//! sentinel value is needed.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use proxima_tensor::Op;

use super::extra::{constant_literals, reject, require_exact_integer_operands};
use super::function::{BodyStep, lower_body};
use super::{FoldState, LowerError, Value, attr_int, declared_dtype, lookup};
use crate::messages::NodeProto;

struct Plan {
    axis: i64,
    rank: usize,
    extent: i64,
    count: i64,
    largest: bool,
}

/// `TopK(x, k; axis = -1, largest = 1, sorted = 1)` into `(values, indices)`.
pub(super) fn lower_topk(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let input = lookup(values, node, 0)?.clone();
    let declared = node.input.first().copied().unwrap_or("");
    if !declared_dtype(program, values, fold, (node, declared))?.is_float() {
        require_exact_integer_operands(program, fold, node, &input)?;
    }
    let plan = plan_of(node, fold, &input.shape)?;
    let body = body_steps(node, &plan);
    lower_body(program, values, fold, &body)
}

fn plan_of(node: &NodeProto<'_>, fold: &FoldState, shape: &[u64]) -> Result<Plan, LowerError> {
    let rank = shape.len();
    let axis = attr_int(node, "axis").unwrap_or(-1);
    let wrapped = if axis < 0 { axis + rank as i64 } else { axis };
    if wrapped < 0 || wrapped >= rank as i64 {
        let reason = format!("TopK axis {axis} is outside rank {rank}");
        return Err(reject(node, reason));
    }
    let extent = shape.get(wrapped as usize).copied().unwrap_or(0) as i64;
    let count = constant_literals(node, fold, 1)?
        .first()
        .map(|&value| value as i64)
        .ok_or_else(|| reject(node, "TopK k input is empty".to_string()))?;
    if count < 0 || count > extent {
        let reason =
            format!("TopK k {count} is outside 0..={extent}, the extent of axis {wrapped}");
        return Err(reject(node, reason));
    }
    let largest = attr_int(node, "largest").unwrap_or(1) != 0;
    Ok(Plan {
        axis: wrapped,
        rank,
        extent,
        count,
        largest,
    })
}

fn others(rank: usize, keep: i64) -> Vec<i64> {
    (0..=rank as i64).filter(|axis| *axis != keep).collect()
}

fn range_steps(name: &dyn Fn(&str) -> String, plan: &Plan) -> Vec<BodyStep> {
    let (zero, one, limit, count) = (name("Zero"), name("One"), name("Extent"), name("Count"));
    let (past, before, slots) = (name("PastAxes"), name("BeforeAxes"), name("SlotAxes"));
    alloc::vec![
        BodyStep::ints_constant(&zero, &[0]),
        BodyStep::ints_constant(&one, &[1]),
        BodyStep::ints_constant(&limit, &[plan.extent]),
        BodyStep::ints_constant(&count, &[plan.count]),
        BodyStep::ints_constant(&past, &others(plan.rank, plan.axis + 1)),
        BodyStep::ints_constant(&before, &others(plan.rank, plan.axis)),
        BodyStep::ints_constant(&slots, &others(plan.rank, plan.axis)),
        BodyStep::new("Range", &[&zero, &limit, &one], &[&name("Positions")]),
        BodyStep::new("Range", &[&zero, &count, &one], &[&name("Slots")]),
        BodyStep::new(
            "Unsqueeze",
            &[&name("Positions"), &past],
            &[&name("PastIndex")]
        ),
        BodyStep::new(
            "Unsqueeze",
            &[&name("Positions"), &before],
            &[&name("SelfIndex")]
        ),
        BodyStep::new(
            "Unsqueeze",
            &[&name("Slots"), &slots],
            &[&name("SlotIndex")]
        ),
    ]
}

fn rank_steps(node: &NodeProto<'_>, name: &dyn Fn(&str) -> String, plan: &Plan) -> Vec<BodyStep> {
    let input = node.input.first().copied().unwrap_or("");
    let (low, high) = (name("AxisLow"), name("AxisHigh"));
    let beats = if plan.largest { "Greater" } else { "Less" };
    alloc::vec![
        BodyStep::ints_constant(&low, &[plan.axis]),
        BodyStep::ints_constant(&high, &[plan.axis + 1]),
        BodyStep::new("Unsqueeze", &[input, &low], &[&name("Past")]),
        BodyStep::new("Unsqueeze", &[input, &high], &[&name("Self")]),
        BodyStep::new(beats, &[&name("Past"), &name("Self")], &[&name("Beats")]),
        BodyStep::new("Equal", &[&name("Past"), &name("Self")], &[&name("Same")]),
        BodyStep::new(
            "Less",
            &[&name("PastIndex"), &name("SelfIndex")],
            &[&name("Earlier")]
        ),
        BodyStep::new("Mul", &[&name("Same"), &name("Earlier")], &[&name("Tie")]),
        BodyStep::new("Add", &[&name("Beats"), &name("Tie")], &[&name("Wins")]),
        BodyStep::new("ReduceSum", &[&name("Wins"), &high], &[&name("Rank")]).int("keepdims", 0),
        BodyStep::new("Unsqueeze", &[&name("Rank"), &low], &[&name("RankSlot")]),
    ]
}

fn pick_steps(node: &NodeProto<'_>, name: &dyn Fn(&str) -> String) -> Vec<BodyStep> {
    let input = node.input.first().copied().unwrap_or("");
    let high = name("AxisHigh");
    let output = |index: usize| node.output.get(index).copied().unwrap_or("").to_string();
    alloc::vec![
        BodyStep::new(
            "Equal",
            &[&name("RankSlot"), &name("SlotIndex")],
            &[&name("Hit")]
        ),
        BodyStep::new("CastLike", &[&name("Zero"), input], &[&name("ZeroLike")]),
        BodyStep::new(
            "Where",
            &[&name("Hit"), &name("Past"), &name("ZeroLike")],
            &[&name("Chosen")]
        ),
        BodyStep::new("ReduceSum", &[&name("Chosen"), &high], &[&output(0)]).int("keepdims", 0),
        BodyStep::new(
            "Where",
            &[&name("Hit"), &name("PastIndex"), &name("Zero")],
            &[&name("Located")]
        ),
        BodyStep::new("ReduceSum", &[&name("Located"), &high], &[&output(1)]).int("keepdims", 0),
    ]
}

fn body_steps(node: &NodeProto<'_>, plan: &Plan) -> Vec<BodyStep> {
    let scope = node.output.first().copied().unwrap_or(node.name);
    let name = |local: &str| format!("{scope}/topk/{local}");
    let mut steps = range_steps(&name, plan);
    steps.extend(rank_steps(node, &name, plan));
    steps.extend(pick_steps(node, &name));
    steps
}
