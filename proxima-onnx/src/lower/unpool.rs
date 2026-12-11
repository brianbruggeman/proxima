//! `MaxUnpool(x, indices, output_shape?)` lowered through
//! [`super::function::lower_body`]: `x` and `indices` flatten to one row, the
//! row scatters into a zero row along axis 1 (`indices` address the whole
//! flattened inferred output, batch and channel included), and the row reshapes
//! to the inferred shape. A larger `output_shape` pads the high side with zeros.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use proxima_tensor::Op;

use super::extra::{constant_literals, reject, require_exact_integer_operands};
use super::function::{BodyStep, lower_body};
use super::{FoldState, LowerError, Value, attr_ints, lookup};
use crate::messages::NodeProto;

struct Plan {
    source_count: i64,
    inferred: Vec<i64>,
    target: Vec<i64>,
}

/// `MaxUnpool(x, indices, output_shape?; kernel_shape, pads, strides)`.
pub(super) fn lower_max_unpool(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let input = lookup(values, node, 0)?.clone();
    let indices = lookup(values, node, 1)?.clone();
    require_exact_integer_operands(program, fold, node, &indices)?;
    let plan = plan_of(node, fold, &input.shape, &indices.shape)?;
    let body = body_steps(node, &plan);
    lower_body(program, values, fold, &body)
}

fn inferred_shape(node: &NodeProto<'_>, shape: &[u64]) -> Result<Vec<i64>, LowerError> {
    let kernel = attr_ints(node, "kernel_shape").unwrap_or_default();
    let spatial = shape.len().saturating_sub(2);
    if kernel.len() != spatial || spatial == 0 {
        let reason = format!(
            "MaxUnpool kernel_shape {kernel:?} must name every spatial axis of input {shape:?}"
        );
        return Err(reject(node, reason));
    }
    let strides =
        attr_ints(node, "strides").map_or_else(|| alloc::vec![1; spatial], <[i64]>::to_vec);
    let pads = attr_ints(node, "pads").map_or_else(|| alloc::vec![0; 2 * spatial], <[i64]>::to_vec);
    if strides.len() != spatial || pads.len() != 2 * spatial {
        let reason = format!(
            "MaxUnpool strides {strides:?} and pads {pads:?} disagree with {spatial} spatial axes"
        );
        return Err(reject(node, reason));
    }
    let mut inferred: Vec<i64> = shape.iter().take(2).map(|&extent| extent as i64).collect();
    inferred.extend((0..spatial).map(|axis| {
        (shape[axis + 2] as i64 - 1) * strides[axis] - pads[axis] - pads[spatial + axis]
            + kernel[axis]
    }));
    Ok(inferred)
}

fn plan_of(
    node: &NodeProto<'_>,
    fold: &FoldState,
    shape: &[u64],
    index_shape: &[u64],
) -> Result<Plan, LowerError> {
    if shape != index_shape {
        let reason = format!("MaxUnpool indices {index_shape:?} must match input {shape:?}");
        return Err(reject(node, reason));
    }
    let inferred = inferred_shape(node, shape)?;
    let given = node.input.get(2).is_some_and(|name| !name.is_empty());
    let target = if given {
        constant_literals(node, fold, 2)?
            .iter()
            .map(|&extent| extent as i64)
            .collect()
    } else {
        inferred.clone()
    };
    let fits = target.len() == inferred.len()
        && inferred.iter().all(|&extent| extent > 0)
        && inferred
            .iter()
            .zip(&target)
            .all(|(have, want)| have <= want);
    if !fits {
        let reason =
            format!("MaxUnpool output shape {target:?} must cover the inferred shape {inferred:?}");
        return Err(reject(node, reason));
    }
    Ok(Plan {
        source_count: shape.iter().product::<u64>() as i64,
        inferred,
        target,
    })
}

fn scatter_steps(
    node: &NodeProto<'_>,
    name: &dyn Fn(&str) -> String,
    plan: &Plan,
    last: &str,
) -> Vec<BodyStep> {
    let input = node.input.first().copied().unwrap_or("");
    let indices = node.input.get(1).copied().unwrap_or("");
    let row = [1, plan.inferred.iter().product::<i64>()];
    alloc::vec![
        BodyStep::ints_constant(&name("SourceRow"), &[1, plan.source_count]),
        BodyStep::ints_constant(&name("Zero"), &[0]),
        BodyStep::ints_constant(&name("TargetRow"), &row),
        BodyStep::ints_constant(&name("Inferred"), &plan.inferred),
        BodyStep::new("Reshape", &[input, &name("SourceRow")], &[&name("Flat")]),
        BodyStep::new("Reshape", &[indices, &name("SourceRow")], &[&name("Where")]),
        BodyStep::new("CastLike", &[&name("Zero"), input], &[&name("ZeroLike")]),
        BodyStep::new(
            "Expand",
            &[&name("ZeroLike"), &name("TargetRow")],
            &[&name("Zeros")]
        ),
        BodyStep::new(
            "ScatterElements",
            &[&name("Zeros"), &name("Where"), &name("Flat")],
            &[&name("Scattered")]
        )
        .int("axis", 1),
        BodyStep::new("Reshape", &[&name("Scattered"), &name("Inferred")], &[last]),
    ]
}

fn body_steps(node: &NodeProto<'_>, plan: &Plan) -> Vec<BodyStep> {
    let output = node.output.first().copied().unwrap_or("").to_string();
    let name = |local: &str| format!("{output}/unpool/{local}");
    let padded = plan.target != plan.inferred;
    let last = if padded {
        name("Placed")
    } else {
        output.clone()
    };
    let mut steps = scatter_steps(node, &name, plan, &last);
    if padded {
        let mut pads = alloc::vec![0; plan.target.len()];
        pads.extend(
            plan.target
                .iter()
                .zip(&plan.inferred)
                .map(|(want, have)| want - have),
        );
        steps.push(BodyStep::ints_constant(&name("Pads"), &pads));
        steps.push(BodyStep::new("Pad", &[&last, &name("Pads")], &[&output]));
    }
    steps
}
