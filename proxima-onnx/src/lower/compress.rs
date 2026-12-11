//! `Compress(input, condition; axis)` lowered through
//! [`super::function::lower_body`] when `condition` is a lower-time constant
//! ([`super::CONSTANT_SLOTS`]): the true positions of the condition become an
//! index constant and the op is a `Gather` of them along `axis`. With no
//! `axis` the input is first reshaped to one dimension, as the schema says.
//! A condition shorter than the axis keeps only its own length.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};

use alloc::vec::Vec;

use proxima_tensor::Op;
use proxima_tensor::op::ConstantLiteral;

use super::extra::{constant_literals, reject};
use super::function::{BodyStep, lower_body};
use super::{FoldState, LowerError, Value, attr_int, lookup};
use crate::messages::NodeProto;

struct Plan {
    axis: Option<i64>,
    flat_extent: i64,
    positions: Vec<i64>,
}

/// `Compress(input, condition; axis)` into the kept slices of `input`.
pub(super) fn lower_compress(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let input = lookup(values, node, 0)?.clone();
    let condition = constant_literals(node, fold, 1)?;
    let plan = plan_of(node, &input.shape, &condition)?;
    let body = body_steps(node, &plan);
    lower_body(program, values, fold, &body)
}

fn plan_of(
    node: &NodeProto<'_>,
    shape: &[u64],
    condition: &[ConstantLiteral],
) -> Result<Plan, LowerError> {
    let rank = shape.len() as i64;
    let flat_extent = shape.iter().product::<u64>() as i64;
    let axis = match attr_int(node, "axis") {
        Some(raw) => {
            let wrapped = if raw < 0 { raw + rank } else { raw };
            if wrapped < 0 || wrapped >= rank {
                let reason = format!("Compress axis {raw} is outside rank {rank}");
                return Err(reject(node, reason));
            }
            Some(wrapped)
        }
        None => None,
    };
    let extent = axis.map_or(flat_extent, |axis| shape[axis as usize] as i64);
    let positions: Vec<i64> = condition
        .iter()
        .take(extent as usize)
        .enumerate()
        .filter(|&(_, &keep)| keep != ConstantLiteral::default())
        .map(|(position, _)| position as i64)
        .collect();
    if positions.is_empty() {
        let reason = format!("Compress keeps no slice of an axis of extent {extent}");
        return Err(reject(node, reason));
    }
    Ok(Plan {
        axis,
        flat_extent,
        positions,
    })
}

fn body_steps(node: &NodeProto<'_>, plan: &Plan) -> Vec<BodyStep> {
    let input = node.input.first().copied().unwrap_or("");
    let output = node.output.first().copied().unwrap_or("");
    let scope = if output.is_empty() { node.name } else { output };
    let name = |local: &str| format!("{scope}/compress/{local}");
    let (flat_shape, flat, kept) = (name("FlatShape"), name("Flat"), name("Kept"));
    let mut steps = Vec::new();
    let source = match plan.axis {
        Some(_) => input.to_string(),
        None => {
            steps.push(BodyStep::ints_constant(&flat_shape, &[plan.flat_extent]));
            steps.push(BodyStep::new("Reshape", &[input, &flat_shape], &[&flat]));
            flat
        }
    };
    steps.push(BodyStep::ints_constant(&kept, &plan.positions));
    let gather = BodyStep::new("Gather", &[&source, &kept], &[output]);
    steps.push(gather.int("axis", plan.axis.unwrap_or(0)));
    steps
}
