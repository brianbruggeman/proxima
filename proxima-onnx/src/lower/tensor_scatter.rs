//! `TensorScatter(past_cache, update, write_indices?; axis = -2, mode)` lowered
//! through [`super::function::lower_body`] as `ScatterElements` over computed
//! indices: position `j` along `axis` of batch row `b` lands at
//! `write_indices[b] + j`, taken modulo the cache length in circular mode. The
//! positions are a lower-time arange, `write_indices` reshapes to one value per
//! batch row, and the sum expands to `update`'s shape.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use proxima_tensor::Op;

use super::extra::{reject, require_exact_integer_operands};
use super::function::{BodyStep, lower_body};
use super::{FoldState, LowerError, Value, attr_int, attr_str, lookup};
use crate::messages::NodeProto;

struct Plan {
    axis: usize,
    batch: i64,
    capacity: i64,
    update_shape: Vec<i64>,
    circular: bool,
    positioned: bool,
}

/// `TensorScatter(past_cache, update, write_indices?; axis = -2, mode = "linear")`.
pub(super) fn lower_tensor_scatter(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let past = lookup(values, node, 0)?.clone();
    let update = lookup(values, node, 1)?.clone();
    let positioned = node.input.get(2).is_some_and(|name| !name.is_empty());
    let write = if positioned {
        let write = lookup(values, node, 2)?.clone();
        require_exact_integer_operands(program, fold, node, &write)?;
        Some(write)
    } else {
        None
    };
    let plan = plan_of(node, (&past.shape, &update.shape), write.as_ref())?;
    let body = body_steps(node, &plan);
    lower_body(program, values, fold, &body)
}

fn mode_is_circular(node: &NodeProto<'_>) -> Result<bool, LowerError> {
    match attr_str(node, "mode").unwrap_or(b"linear") {
        b"linear" => Ok(false),
        b"circular" => Ok(true),
        other => {
            let reason = format!(
                "TensorScatter mode {:?} is neither linear nor circular",
                String::from_utf8_lossy(other)
            );
            Err(reject(node, reason))
        }
    }
}

fn cache_axis(node: &NodeProto<'_>, rank: usize) -> Result<usize, LowerError> {
    let axis = attr_int(node, "axis").unwrap_or(-2);
    let wrapped = if axis < 0 { axis + rank as i64 } else { axis };
    if wrapped < 1 || wrapped >= rank as i64 {
        let reason = format!(
            "TensorScatter axis {axis} must name an axis after the batch axis of rank {rank}"
        );
        return Err(reject(node, reason));
    }
    Ok(wrapped as usize)
}

fn plan_of(
    node: &NodeProto<'_>,
    (past, update): (&[u64], &[u64]),
    write: Option<&Value>,
) -> Result<Plan, LowerError> {
    let axis = cache_axis(node, past.len())?;
    let aligned = past.len() == update.len()
        && (0..past.len()).all(|dim| dim == axis || past[dim] == update[dim])
        && update[axis] <= past[axis];
    let indexed = write.is_none_or(|value| value.shape == [past[0]]);
    if !aligned || !indexed {
        let reason = format!(
            "TensorScatter past_cache {past:?}, update {update:?} and write_indices {:?} disagree on axis {axis}",
            write.map(|value| &value.shape)
        );
        return Err(reject(node, reason));
    }
    Ok(Plan {
        axis,
        batch: past[0] as i64,
        capacity: past[axis] as i64,
        update_shape: update.iter().map(|&extent| extent as i64).collect(),
        circular: mode_is_circular(node)?,
        positioned: write.is_some(),
    })
}

fn position_steps(name: &dyn Fn(&str) -> String, plan: &Plan) -> Vec<BodyStep> {
    let length = plan.update_shape[plan.axis];
    let mut along = alloc::vec![1; plan.update_shape.len()];
    along[plan.axis] = length;
    let positions: Vec<i64> = (0..length).collect();
    alloc::vec![
        BodyStep::ints_constant(&name("Arange"), &positions),
        BodyStep::ints_constant(&name("AlongShape"), &along),
        BodyStep::new(
            "Reshape",
            &[&name("Arange"), &name("AlongShape")],
            &[&name("Positions")]
        ),
    ]
}

fn offset_steps(node: &NodeProto<'_>, name: &dyn Fn(&str) -> String, plan: &Plan) -> Vec<BodyStep> {
    let Some(write) = node.input.get(2).filter(|_| plan.positioned) else {
        return Vec::new();
    };
    let mut per_row = alloc::vec![1; plan.update_shape.len()];
    per_row[0] = plan.batch;
    let mut steps = alloc::vec![BodyStep::ints_constant(&name("RowShape"), &per_row)];
    let mut start = write.to_string();
    if plan.circular {
        steps.push(BodyStep::ints_constant(&name("Capacity"), &[plan.capacity]));
        steps.push(BodyStep::new(
            "Mod",
            &[&start, &name("Capacity")],
            &[&name("Residue")],
        ));
        start = name("Residue");
    }
    steps.push(BodyStep::new(
        "Reshape",
        &[&start, &name("RowShape")],
        &[&name("Start")],
    ));
    steps.push(BodyStep::new(
        "Add",
        &[&name("Positions"), &name("Start")],
        &[&name("Offset")],
    ));
    steps
}

fn scatter_steps(
    node: &NodeProto<'_>,
    name: &dyn Fn(&str) -> String,
    plan: &Plan,
) -> Vec<BodyStep> {
    let past = node.input.first().copied().unwrap_or("");
    let update = node.input.get(1).copied().unwrap_or("");
    let output = node.output.first().copied().unwrap_or("");
    let mut steps = Vec::new();
    let mut index = if plan.positioned {
        name("Offset")
    } else {
        name("Positions")
    };
    // the offset is a computed name with no declared integer type, so this mod takes fmod = 1;
    // both operands are non-negative here because the write index was reduced first
    if plan.circular && plan.positioned {
        steps.push(
            BodyStep::new("Mod", &[&index, &name("Capacity")], &[&name("Wrapped")]).int("fmod", 1),
        );
        index = name("Wrapped");
    }
    steps.push(BodyStep::ints_constant(
        &name("UpdateShape"),
        &plan.update_shape,
    ));
    steps.push(BodyStep::new(
        "Expand",
        &[&index, &name("UpdateShape")],
        &[&name("Where")],
    ));
    steps.push(
        BodyStep::new(
            "ScatterElements",
            &[past, &name("Where"), update],
            &[output],
        )
        .int("axis", plan.axis as i64),
    );
    steps
}

fn body_steps(node: &NodeProto<'_>, plan: &Plan) -> Vec<BodyStep> {
    let scope = node
        .output
        .first()
        .copied()
        .unwrap_or(node.name)
        .to_string();
    let name = |local: &str| format!("{scope}/tensor_scatter/{local}");
    let mut steps = position_steps(&name, plan);
    steps.extend(offset_steps(node, &name, plan));
    steps.extend(scatter_steps(node, &name, plan));
    steps
}
