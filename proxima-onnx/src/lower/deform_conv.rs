//! `DeformConv` lowered through [`super::function::lower_body`]: the offsets move each kernel tap's
//! sample point, `GridSample` (bilinear, zeros padding, aligned corners) reads `X` there as the
//! reference `op_deform_conv.py` does, the optional mask scales each sample, and a `1x1` `Conv`
//! over the sampled columns sums `W` against them and adds the bias. Offset groups fold into the
//! batch axis so one `GridSample` serves every group.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use proxima_tensor::Op;

use super::extra::reject;
use super::function::{BodyStep, lower_body};
use super::{FoldState, LowerError, Value, attr_int, attr_ints, attr_ints_or, lookup};
use crate::messages::NodeProto;

#[derive(Clone, Copy)]
struct Plan {
    batch: i64,
    channels: i64,
    filters: i64,
    groups: i64,
    size: [i64; 2],
    kernel: [i64; 2],
    out: [i64; 2],
    strides: [i64; 2],
    dilations: [i64; 2],
    begin: [i64; 2],
}

impl Plan {
    fn taps(self) -> i64 {
        self.kernel[0] * self.kernel[1]
    }

    fn group_channels(self) -> i64 {
        self.channels / self.groups
    }
}

fn require(node: &NodeProto<'_>, holds: bool, reason: &str) -> Result<(), LowerError> {
    if holds {
        return Ok(());
    }
    Err(reject(node, format!("DeformConv {reason}")))
}

fn present(node: &NodeProto<'_>, index: usize) -> bool {
    node.input.get(index).is_some_and(|name| !name.is_empty())
}

fn dims_of(
    values: &BTreeMap<String, Value>,
    node: &NodeProto<'_>,
    index: usize,
) -> Result<Vec<i64>, LowerError> {
    let shape = &lookup(values, node, index)?.shape;
    Ok(shape.iter().map(|&extent| extent as i64).collect())
}

fn pair(node: &NodeProto<'_>, name: &str) -> Result<[i64; 2], LowerError> {
    let found = attr_ints_or(node, name, &[1, 1]);
    require(
        node,
        found.len() == 2,
        &format!("{name} must hold 2 values"),
    )?;
    Ok([found[0], found[1]])
}

fn plan_of(values: &BTreeMap<String, Value>, node: &NodeProto<'_>) -> Result<Plan, LowerError> {
    let (input, weight) = (dims_of(values, node, 0)?, dims_of(values, node, 1)?);
    let offset = dims_of(values, node, 2)?;
    let ranks = [input.len(), weight.len(), offset.len()];
    require(
        node,
        ranks == [4; 3],
        "lowers 2D images: X, W and offset must be rank 4",
    )?;
    let conv_group = attr_int(node, "group").unwrap_or(1);
    require(
        node,
        conv_group == 1,
        "group above 1 is not lowered, only group 1",
    )?;
    let kernel = [weight[2], weight[3]];
    let declared = attr_ints(node, "kernel_shape");
    require(
        node,
        declared.is_none_or(|ints| ints == kernel.as_slice()),
        "kernel_shape does not match the weight",
    )?;
    let size = [input[2], input[3]];
    require(
        node,
        size.iter().all(|&extent| extent > 1),
        "input spatial extent 1 divides by extent - 1 when normalizing the grid",
    )?;
    let pads = attr_ints_or(node, "pads", &[0; 4]);
    require(node, pads.len() == 4, "pads must hold 4 values")?;
    let (strides, dilations) = (pair(node, "strides")?, pair(node, "dilations")?);
    let out = [0, 1].map(|axis| {
        let span = size[axis] + pads[axis] + pads[axis + 2] - dilations[axis] * (kernel[axis] - 1);
        (span - 1) / strides[axis] + 1
    });
    let plan = Plan {
        batch: input[0],
        channels: input[1],
        filters: weight[0],
        groups: attr_int(node, "offset_group").unwrap_or(1),
        size,
        kernel,
        out,
        strides,
        dilations,
        begin: [pads[0], pads[1]],
    };
    check_operands(node, plan, (&weight, &offset))?;
    Ok(plan)
}

fn check_operands(
    node: &NodeProto<'_>,
    plan: Plan,
    (weight, offset): (&[i64], &[i64]),
) -> Result<(), LowerError> {
    require(node, plan.groups > 0, "offset_group must be positive")?;
    let divisible = plan.channels % plan.groups == 0;
    require(node, divisible, "channels must divide by offset_group")?;
    require(
        node,
        weight[1] == plan.channels,
        "weight channels differ from X",
    )?;
    let wanted = [
        plan.batch,
        plan.groups * plan.taps() * 2,
        plan.out[0],
        plan.out[1],
    ];
    require(
        node,
        offset == wanted,
        &format!("offset must have shape {wanted:?}, found {offset:?}"),
    )
}

fn check_mask(
    values: &BTreeMap<String, Value>,
    node: &NodeProto<'_>,
    plan: Plan,
) -> Result<(), LowerError> {
    let found = dims_of(values, node, 4)?;
    let wanted = [
        plan.batch,
        plan.groups * plan.taps(),
        plan.out[0],
        plan.out[1],
    ];
    require(
        node,
        found == wanted,
        &format!("mask must have shape {wanted:?}, found {found:?}"),
    )
}

fn base_coordinates(plan: Plan) -> Vec<i64> {
    let [kernel_h, kernel_w] = plan.kernel;
    let [out_h, out_w] = plan.out;
    (0..kernel_h)
        .flat_map(move |tap_row| {
            (0..kernel_w).flat_map(move |tap_col| {
                (0..out_h).flat_map(move |row| {
                    (0..out_w).flat_map(move |col| {
                        let across =
                            col * plan.strides[1] - plan.begin[1] + tap_col * plan.dilations[1];
                        let down =
                            row * plan.strides[0] - plan.begin[0] + tap_row * plan.dilations[0];
                        [across, down]
                    })
                })
            })
        })
        .collect()
}

fn reshaped(input: &str, dims: &[i64], output: &str) -> [BodyStep; 2] {
    let shape = format!("{output}/shape");
    [
        BodyStep::ints_constant(&shape, dims),
        BodyStep::new("Reshape", &[input, &shape], &[output]),
    ]
}

fn grid_steps(plan: Plan, name: &dyn Fn(&str) -> String, offset: &str) -> Vec<BodyStep> {
    let batch_groups = plan.batch * plan.groups;
    let [out_h, out_w] = plan.out;
    let (split, swapped, last) = (
        name("OffsetSplit"),
        name("OffsetSwapped"),
        name("OffsetLast"),
    );
    let (flat, base_flat, base_int) = (name("OffsetFlat"), name("BaseFlat"), name("BaseInt"));
    let (base, moved, flip) = (name("Base"), name("Moved"), name("Flip"));
    let mut steps = alloc::vec![BodyStep::ints_constant(&flip, &[1, 0])];
    steps.extend(reshaped(
        offset,
        &[batch_groups, plan.taps(), 2, out_h, out_w],
        &split,
    ));
    steps.push(BodyStep::new("Gather", &[&split, &flip], &[&swapped]).int("axis", 2));
    steps.push(BodyStep::new("Transpose", &[&swapped], &[&last]).ints("perm", &[0, 1, 3, 4, 2]));
    steps.extend(reshaped(
        &last,
        &[batch_groups, plan.taps() * out_h, out_w, 2],
        &flat,
    ));
    steps.push(BodyStep::ints_constant(&base_flat, &base_coordinates(plan)));
    steps.extend(reshaped(
        &base_flat,
        &[1, plan.taps() * out_h, out_w, 2],
        &base_int,
    ));
    steps.push(BodyStep::new("CastLike", &[&base_int, &flat], &[&base]));
    steps.push(BodyStep::new("Add", &[&flat, &base], &[&moved]));
    steps
}

fn normalize_steps(plan: Plan, name: &dyn Fn(&str) -> String) -> Vec<BodyStep> {
    let (reach, reach_int, two_int, one_int) = (
        name("Reach"),
        name("ReachInt"),
        name("TwoInt"),
        name("OneInt"),
    );
    let (two, one, flat) = (name("Two"), name("One"), name("OffsetFlat"));
    let (scaled, doubled) = (name("Scaled"), name("Doubled"));
    alloc::vec![
        BodyStep::ints_constant(&reach_int, &[plan.size[1] - 1, plan.size[0] - 1]),
        BodyStep::ints_constant(&two_int, &[2]),
        BodyStep::ints_constant(&one_int, &[1]),
        BodyStep::new("CastLike", &[&reach_int, &flat], &[&reach]),
        BodyStep::new("CastLike", &[&two_int, &flat], &[&two]),
        BodyStep::new("CastLike", &[&one_int, &flat], &[&one]),
        BodyStep::new("Div", &[&name("Moved"), &reach], &[&scaled]),
        BodyStep::new("Mul", &[&scaled, &two], &[&doubled]),
        BodyStep::new("Sub", &[&doubled, &one], &[&name("Grid")]),
    ]
}

fn column_steps(node: &NodeProto<'_>, plan: Plan, name: &dyn Fn(&str) -> String) -> Vec<BodyStep> {
    let [out_h, out_w] = plan.out;
    let taps = plan.taps();
    let sampled = name("Sampled");
    let columns = [plan.batch, plan.channels * taps, out_h, out_w];
    let mut steps = alloc::vec![
        BodyStep::new(
            "GridSample",
            &[&name("Grouped"), &name("Grid")],
            &[&sampled]
        )
        .int("align_corners", 1)
    ];
    if !present(node, 4) {
        steps.extend(reshaped(&sampled, &columns, &name("Columns")));
        return steps;
    }
    let (split, mask_split, masked) = (name("SampledSplit"), name("MaskSplit"), name("Masked"));
    let mask = node.input[4];
    let grouped = [
        plan.batch,
        plan.groups,
        plan.group_channels(),
        taps,
        out_h,
        out_w,
    ];
    steps.extend(reshaped(&sampled, &grouped, &split));
    steps.extend(reshaped(
        mask,
        &[plan.batch, plan.groups, 1, taps, out_h, out_w],
        &mask_split,
    ));
    steps.push(BodyStep::new("Mul", &[&split, &mask_split], &[&masked]));
    steps.extend(reshaped(&masked, &columns, &name("Columns")));
    steps
}

fn body_steps(node: &NodeProto<'_>, plan: Plan) -> Vec<BodyStep> {
    let scope = node.output.first().copied().unwrap_or(node.name);
    let name = |local: &str| format!("{scope}/deform/{local}");
    let input = |index: usize| node.input.get(index).copied().unwrap_or("");
    let [height, width] = plan.size;
    let grouped_shape = [
        plan.batch * plan.groups,
        plan.group_channels(),
        height,
        width,
    ];
    let mut steps = Vec::new();
    steps.extend(reshaped(input(0), &grouped_shape, &name("Grouped")));
    steps.extend(grid_steps(plan, &name, input(2)));
    steps.extend(normalize_steps(plan, &name));
    steps.extend(column_steps(node, plan, &name));
    let kernel = [plan.filters, plan.channels * plan.taps(), 1, 1];
    steps.extend(reshaped(input(1), &kernel, &name("Kernel")));
    let (columns, taps) = (name("Columns"), name("Kernel"));
    let mut operands = alloc::vec![columns.as_str(), taps.as_str()];
    if present(node, 3) {
        operands.push(input(3));
    }
    steps.push(BodyStep::new("Conv", &operands, &[input_output(node)]));
    steps
}

fn input_output<'node>(node: &NodeProto<'node>) -> &'node str {
    node.output.first().copied().unwrap_or("")
}

/// `DeformConv(X, W, offset, B?, mask?; offset_group, pads, strides, dilations)` into `Y`.
pub(super) fn lower_deform_conv(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let plan = plan_of(values, node)?;
    if present(node, 4) {
        check_mask(values, node, plan)?;
    }
    let body = body_steps(node, plan);
    lower_body(program, values, fold, &body)
}
