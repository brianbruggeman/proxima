//! `Resize` and `Upsample` in modes nearest and linear, built from the
//! read-side vocabulary the parent module teaches. Nearest is one
//! [`IndexMap::Computed`] gather per resized axis ([`gather_positions`]) whose
//! source positions are folded at lower time the way the ONNX reference
//! computes them. Linear, with or without antialias, is the same gather with
//! an `[out, taps]` index leaf, times an `[out, taps]` weight leaf, reduced by
//! `Add` over the tap axis: nearest is its one-tap case, and cubic is the same
//! with four taps (or the antialiased footprint) from the reference's own
//! coefficient functions, `exclude_outside` zeroing and renormalising the taps
//! that fall off the input. `roi`, `scales` and `sizes` are lower-time
//! constants (the `CONSTANT_SLOTS` rows for Resize and Upsample); an axis the
//! resize leaves unchanged is not gathered. The tf_crop_and_resize coordinate
//! mode reads its per-axis roi at lower time and flags the outputs whose source
//! falls outside the input in a mask leaf, which a `Select` turns into
//! `extrapolation_value`.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use proxima_numeric::DType;

use super::extra::{normalized_axis, reject};
use super::movement::{gather_positions, index_leaf, leaf_name};
use super::{
    FoldState, LowerError, Value, attr_float, attr_int, attr_ints, attr_str, bind_output,
    build_elementwise_dtype, build_reduce, computed_read, dtype_or_error, exact_integer_limit,
    identity_pattern, lookup_materialized, optional_input, resolve_constant_array,
    scalar_broadcast_pattern,
};
use crate::messages::NodeProto;
use proxima_tensor::op::ConstantLiteral;
use proxima_tensor::{Extent, IndexMap, NodeId, Op, ReduceInit, ScalarOp, append, projection};

#[derive(Clone, Copy)]
enum Coordinates {
    HalfPixel,
    HalfPixelSymmetric,
    PytorchHalfPixel,
    AlignCorners,
    Asymmetric,
    Crop(ConstantLiteral),
}

#[derive(Clone, Copy)]
enum Rounding {
    PreferFloor,
    PreferCeil,
    Floor,
    Ceil,
}

#[derive(Clone, Copy)]
enum Kernel {
    Nearest(Rounding),
    TwoTap {
        antialias: bool,
        exclude_outside: bool,
    },
    FourTap {
        antialias: bool,
        exclude_outside: bool,
        coefficient: ConstantLiteral,
    },
}

#[derive(Clone, Copy)]
enum Policy {
    Stretch,
    NotLarger,
    NotSmaller,
}

#[derive(Clone, Copy)]
struct Slots {
    scales: usize,
    sizes: Option<usize>,
}

struct AxisPlan {
    axis: usize,
    scale: ConstantLiteral,
    output: u64,
    roi: (ConstantLiteral, ConstantLiteral),
}

const WHOLE_AXIS: (ConstantLiteral, ConstantLiteral) = (0.0, 1.0);

fn choice<T: Copy>(
    node: &NodeProto<'_>,
    (name, default): (&str, &str),
    table: &[(&str, T)],
) -> Result<T, LowerError> {
    let bytes = attr_str(node, name).filter(|text| !text.is_empty());
    let text = bytes.map_or(Ok(default), core::str::from_utf8);
    let text = text.map_err(|_| reject(node, format!("Resize {name} is not valid text")))?;
    let found = table.iter().find(|&&(spelling, _)| spelling == text);
    found
        .map(|&(_, value)| value)
        .ok_or_else(|| reject(node, format!("Resize {name} {text:?} is not a known value")))
}

fn constant_values(
    node: &NodeProto<'_>,
    fold: &FoldState,
    index: usize,
    what: &str,
) -> Result<Vec<ConstantLiteral>, LowerError> {
    let name = optional_input(node, index)
        .ok_or_else(|| reject(node, format!("{what} input is missing")))?;
    let (data, values, arrays) = (
        &fold.initializer_data,
        &fold.constant_values,
        &fold.constant_arrays,
    );
    resolve_constant_array(name, data, values, arrays)
        .ok_or_else(|| reject(node, format!("{what} must be a lower-time constant")))
}

fn resize_axes(node: &NodeProto<'_>, rank: usize) -> Result<Vec<usize>, LowerError> {
    let Some(declared) = attr_ints(node, "axes") else {
        return Ok((0..rank).collect());
    };
    let axes: Vec<usize> = declared
        .iter()
        .map(|&axis| normalized_axis(node, axis, rank))
        .collect::<Result<_, _>>()?;
    match axes
        .iter()
        .enumerate()
        .find(|&(at, axis)| axes[..at].contains(axis))
    {
        Some((_, axis)) => Err(reject(node, format!("Resize axes repeat axis {axis}"))),
        None => Ok(axes),
    }
}

fn whole_number(
    node: &NodeProto<'_>,
    value: ConstantLiteral,
    what: &str,
) -> Result<u64, LowerError> {
    let whole = floor_of(value);
    let exact = whole as ConstantLiteral == value && whole > 0 && whole <= i64::from(u32::MAX);
    match exact {
        true => Ok(whole as u64),
        false => Err(reject(
            node,
            format!("Resize {what} {value} is not a positive extent in range"),
        )),
    }
}

fn floor_of(value: ConstantLiteral) -> i64 {
    let truncated = value as i64;
    match (truncated as ConstantLiteral) > value {
        true => truncated - 1,
        false => truncated,
    }
}

fn plans_from_scales(
    node: &NodeProto<'_>,
    (axes, shape): (&[usize], &[u64]),
    scales: &[ConstantLiteral],
) -> Result<Vec<AxisPlan>, LowerError> {
    if scales.len() != axes.len() {
        return Err(reject(
            node,
            format!("Resize scales {scales:?} do not fit axes {axes:?}"),
        ));
    }
    axes.iter()
        .zip(scales)
        .map(|(&axis, &scale)| {
            let positive = scale > 0.0 && scale.is_finite();
            let grown = scale * shape[axis] as ConstantLiteral;
            let output = whole_number(node, floor_of(grown) as ConstantLiteral, "output extent");
            match positive {
                true => output.map(|output| AxisPlan {
                    axis,
                    scale,
                    output,
                    roi: WHOLE_AXIS,
                }),
                false => Err(reject(
                    node,
                    format!("Resize scale {scale} is not positive"),
                )),
            }
        })
        .collect()
}

fn kept_scale(policy: Policy, ratios: &[ConstantLiteral]) -> Option<ConstantLiteral> {
    let order = |left: &&ConstantLiteral, right: &&ConstantLiteral| left.total_cmp(right);
    match policy {
        Policy::Stretch => None,
        Policy::NotLarger => ratios.iter().min_by(order).copied(),
        Policy::NotSmaller => ratios.iter().max_by(order).copied(),
    }
}

fn plans_from_sizes(
    node: &NodeProto<'_>,
    (axes, shape): (&[usize], &[u64]),
    (sizes, policy): (&[ConstantLiteral], Policy),
) -> Result<Vec<AxisPlan>, LowerError> {
    if sizes.len() != axes.len() {
        return Err(reject(
            node,
            format!("Resize sizes {sizes:?} do not fit axes {axes:?}"),
        ));
    }
    let wanted: Vec<u64> = sizes
        .iter()
        .map(|&size| whole_number(node, size, "size"))
        .collect::<Result<_, _>>()?;
    let ratio =
        |(&axis, &size): (&usize, &u64)| size as ConstantLiteral / shape[axis] as ConstantLiteral;
    let ratios: Vec<ConstantLiteral> = axes.iter().zip(&wanted).map(ratio).collect();
    let shared = kept_scale(policy, &ratios);
    let plan = |(at, &axis): (usize, &usize)| {
        let scale = shared.unwrap_or(ratios[at]);
        let kept = floor_of(scale * shape[axis] as ConstantLiteral + 0.5) as ConstantLiteral;
        let output = shared.map_or(Ok(wanted[at]), |_| {
            whole_number(node, kept, "output extent")
        });
        output.map(|output| AxisPlan {
            axis,
            scale,
            output,
            roi: WHOLE_AXIS,
        })
    };
    axes.iter().enumerate().map(plan).collect()
}

fn axis_plans(
    node: &NodeProto<'_>,
    fold: &FoldState,
    (slots, shape, policy): (Slots, &[u64], Policy),
) -> Result<Vec<AxisPlan>, LowerError> {
    let axes = resize_axes(node, shape.len())?;
    let scales = optional_input(node, slots.scales)
        .map(|_| constant_values(node, fold, slots.scales, "Resize scales"));
    let sizes = slots.sizes.and_then(|slot| {
        optional_input(node, slot).map(|_| constant_values(node, fold, slot, "Resize sizes"))
    });
    match (scales, sizes) {
        (Some(scales), None) => plans_from_scales(node, (&axes, shape), &scales?),
        (None, Some(sizes)) => plans_from_sizes(node, (&axes, shape), (&sizes?, policy)),
        (Some(_), Some(_)) => Err(reject(node, "Resize has both scales and sizes".into())),
        (None, None) => Err(reject(node, "Resize has neither scales nor sizes".into())),
    }
}

fn crop_coordinate(
    (index, width, wide): (ConstantLiteral, ConstantLiteral, ConstantLiteral),
    (start, end): (ConstantLiteral, ConstantLiteral),
) -> ConstantLiteral {
    let reach = match width == 1.0 {
        true => (end - start) * (wide - 1.0) / 2.0,
        false => index * (end - start) * (wide - 1.0) / (width - 1.0),
    };
    reach + start * (wide - 1.0)
}

fn source_coordinate(
    coordinates: Coordinates,
    plan: &AxisPlan,
    (at, input): (u64, u64),
) -> ConstantLiteral {
    let (scale, output) = (plan.scale, plan.output);
    let (index, width, wide) = (
        at as ConstantLiteral,
        scale * input as ConstantLiteral,
        input as ConstantLiteral,
    );
    let centred = (index + 0.5) / scale - 0.5;
    match coordinates {
        Coordinates::Crop(_) => crop_coordinate((index, width, wide), plan.roi),
        Coordinates::Asymmetric => index / scale,
        Coordinates::HalfPixel => centred,
        Coordinates::PytorchHalfPixel if width == 1.0 => -0.5,
        Coordinates::PytorchHalfPixel => centred,
        Coordinates::AlignCorners if width == 1.0 => 0.0,
        Coordinates::AlignCorners => index * (wide - 1.0) / (width - 1.0),
        Coordinates::HalfPixelSymmetric => {
            let adjustment = output as ConstantLiteral / width;
            wide / 2.0 * (1.0 - adjustment) + centred
        }
    }
}

fn nearest_position(coordinate: ConstantLiteral, rounding: Rounding, input: u64) -> u32 {
    let base = floor_of(coordinate);
    let ratio = coordinate - base as ConstantLiteral;
    let upper = match (ratio, rounding) {
        (0.0, _) => false,
        (_, Rounding::Floor) => false,
        (_, Rounding::Ceil) => true,
        (fraction, Rounding::PreferFloor) => fraction > 0.5,
        (fraction, Rounding::PreferCeil) => fraction >= 0.5,
    };
    (base + i64::from(upper)).clamp(0, input as i64 - 1) as u32
}

fn plan_positions(
    plan: &AxisPlan,
    input: u64,
    (coordinates, rounding): (Coordinates, Rounding),
) -> Vec<u32> {
    (0..plan.output)
        .map(|at| source_coordinate(coordinates, plan, (at, input)))
        .map(|coordinate| nearest_position(coordinate, rounding, input))
        .collect()
}

fn require_exact_extent(
    program: &[Op],
    node: &NodeProto<'_>,
    (value, extent): (&Value, u64),
) -> Result<(), LowerError> {
    let dtype = dtype_or_error(program, value.node, node)?;
    let exact = exact_integer_limit(dtype).is_some_and(|limit| extent <= limit);
    let host = extent as ConstantLiteral as u64 == extent;
    match exact && host {
        true => Ok(()),
        false => Err(reject(
            node,
            format!("Resize extent {extent} is not exact in the index element type {dtype:?}"),
        )),
    }
}

struct Taps {
    output: u32,
    count: u32,
    positions: Vec<u32>,
    weights: Vec<ConstantLiteral>,
}

fn hat(distance: ConstantLiteral) -> ConstantLiteral {
    (1.0 - distance.abs()).clamp(0.0, 1.0)
}

fn cubic_kernel(coefficient: ConstantLiteral) -> impl Fn(ConstantLiteral) -> ConstantLiteral {
    move |signed| {
        let distance = signed.abs();
        let (square, cube) = (distance * distance, distance * distance * distance);
        match distance {
            near if near <= 1.0 => (coefficient + 2.0) * cube - (coefficient + 3.0) * square + 1.0,
            far if far < 2.0 => {
                coefficient * cube - 5.0 * coefficient * square + 8.0 * coefficient * distance
                    - 4.0 * coefficient
            }
            _ => 0.0,
        }
    }
}

fn cubic_weights(ratio: ConstantLiteral, coefficient: ConstantLiteral) -> Vec<ConstantLiteral> {
    let outer = |at: ConstantLiteral| {
        ((coefficient * at - 5.0 * coefficient) * at + 8.0 * coefficient) * at - 4.0 * coefficient
    };
    let inner =
        |at: ConstantLiteral| ((coefficient + 2.0) * at - (coefficient + 3.0)) * at * at + 1.0;
    let mirror = 1.0 - ratio;
    alloc::vec![
        outer(ratio + 1.0),
        inner(ratio),
        inner(mirror),
        outer(mirror + 1.0)
    ]
}

fn widened_weights(
    (ratio, scale): (ConstantLiteral, ConstantLiteral),
    (reach, kernel): (i64, impl Fn(ConstantLiteral) -> ConstantLiteral),
) -> Vec<ConstantLiteral> {
    let scale = scale.min(1.0);
    let start = floor_of(-(reach as ConstantLiteral) / scale) + 1;
    let raw: Vec<ConstantLiteral> = (start..2 - start)
        .map(|tap| kernel(scale * (tap as ConstantLiteral - ratio)))
        .collect();
    let total: ConstantLiteral = raw.iter().sum();
    raw.iter().map(|weight| weight / total).collect()
}

fn tap_weights(
    kernel: Kernel,
    ratio: ConstantLiteral,
    scale: ConstantLiteral,
) -> Vec<ConstantLiteral> {
    match kernel {
        Kernel::Nearest(_) => alloc::vec![1.0],
        Kernel::TwoTap {
            antialias: true, ..
        } => widened_weights((ratio, scale), (1, hat)),
        Kernel::TwoTap { .. } => alloc::vec![1.0 - ratio, ratio],
        Kernel::FourTap {
            antialias: true,
            coefficient,
            ..
        } => widened_weights((ratio, scale), (2, cubic_kernel(coefficient))),
        Kernel::FourTap { coefficient, .. } => cubic_weights(ratio, coefficient),
    }
}

fn tap_window(coordinate: ConstantLiteral, count: usize) -> Vec<i64> {
    let (half, pad) = (count as i64 / 2, count.div_ceil(2) as i64);
    let padded = coordinate + pad as ConstantLiteral;
    let floor = floor_of(padded);
    let integral = padded - floor as ConstantLiteral == 0.0;
    let offset = if integral { -half } else { 1 - half };
    (0..count as i64)
        .map(|tap| floor + offset + tap - pad)
        .collect()
}

fn excludes_outside(kernel: Kernel) -> bool {
    matches!(
        kernel,
        Kernel::TwoTap {
            exclude_outside: true,
            ..
        } | Kernel::FourTap {
            exclude_outside: true,
            ..
        }
    )
}

fn exclude_outside(row: &mut [ConstantLiteral], window: &[i64], input: u64) {
    let inside = 0..input as i64;
    for (weight, position) in row.iter_mut().zip(window) {
        if !inside.contains(position) {
            *weight = 0.0;
        }
    }
    let total: ConstantLiteral = row.iter().sum();
    let divisor = match total {
        0.0 => 1.0,
        other => other,
    };
    row.iter_mut().for_each(|weight| *weight /= divisor);
}

fn tap_ratio(coordinate: ConstantLiteral) -> ConstantLiteral {
    let base = floor_of(coordinate) as ConstantLiteral;
    match coordinate == base {
        true => 1.0,
        false => coordinate - base,
    }
}

fn refuse_unfinite_weight(
    node: &NodeProto<'_>,
    weights: &[ConstantLiteral],
) -> Result<(), LowerError> {
    match weights.iter().find(|weight| !weight.is_finite()) {
        Some(weight) => Err(reject(
            node,
            format!("Resize weight {weight} is not finite in the operand element type"),
        )),
        None => Ok(()),
    }
}

fn tap_table(
    node: &NodeProto<'_>,
    plan: &AxisPlan,
    input: u64,
    (coordinates, kernel): (Coordinates, Kernel),
) -> Result<Taps, LowerError> {
    let (mut positions, mut weights) = (Vec::new(), Vec::new());
    let last = input as i64 - 1;
    for at in 0..plan.output {
        let coordinate = source_coordinate(coordinates, plan, (at, input));
        let mut row = tap_weights(kernel, tap_ratio(coordinate), plan.scale);
        let window = tap_window(coordinate, row.len());
        if excludes_outside(kernel) {
            exclude_outside(&mut row, &window, input);
        }
        positions.extend(window.iter().map(|&tap| tap.clamp(0, last) as u32));
        weights.extend(row);
    }
    refuse_unfinite_weight(node, &weights)?;
    let output = plan.output as u32;
    let count = (weights.len() / plan.output as usize) as u32;
    Ok(Taps {
        output,
        count,
        positions,
        weights,
    })
}

fn weight_leaf(
    program: &mut Vec<Op>,
    fold: &mut FoldState,
    dtype: DType,
    (name, dims): (String, &[u32]),
    weights: &[ConstantLiteral],
) -> NodeId {
    let shape = dims.iter().map(|&extent| Extent::Static(extent)).collect();
    let input = Op::Input {
        dtype,
        shape,
        name: Some(name.clone()),
    };
    fold.initializers.push((name, weights.to_vec()));
    append(program, input)
}

fn fold_taps(
    program: &mut Vec<Op>,
    dtype: DType,
    (gathered, weights): (NodeId, NodeId),
    (rank, axis): (usize, usize),
) -> NodeId {
    let tall = rank as u16 + 1;
    let pair = projection(tall, &[axis as u16, axis as u16 + 1]);
    let operands = alloc::vec![
        (gathered, IndexMap::Affine(identity_pattern(rank + 1))),
        (weights, IndexMap::Affine(pair)),
    ];
    let product = build_elementwise_dtype(program, dtype, ScalarOp::Multiply, operands);
    let kept: Vec<u16> = (0..tall).filter(|&at| at as usize != axis + 1).collect();
    let out_map = projection(tall, &kept);
    let in_map = identity_pattern(rank + 1);
    let init = ReduceInit::Zero;
    build_reduce(program, ScalarOp::Add, init, product, in_map, out_map, None)
}

fn read_taps(
    program: &mut Vec<Op>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
    (value, axis): (&Value, usize),
    taps: &Taps,
) -> Result<Value, LowerError> {
    let dtype = dtype_or_error(program, value.node, node)?;
    let dims = [taps.output, taps.count];
    let named = (leaf_name(node, &format!("taps{axis}")), &dims[..]);
    let index = index_leaf(program, fold, dtype, named, &taps.positions);
    let rank = value.shape.len();
    let at = axis as u16;
    let gathered = computed_read(program, value.node, (rank, axis), index, (&[at, at + 1], 2));
    let named = (leaf_name(node, &format!("weights{axis}")), &dims[..]);
    let weights = weight_leaf(program, fold, dtype, named, &taps.weights);
    let summed = fold_taps(program, dtype, (gathered, weights), (rank, axis));
    let mut shape = value.shape.clone();
    shape[axis] = u64::from(taps.output);
    Ok(Value {
        node: summed,
        shape,
        view: None,
        flatten_source: None,
    })
}

fn outside_flags(
    coordinates: Coordinates,
    plan: &AxisPlan,
    input: u64,
) -> Option<(ConstantLiteral, Vec<ConstantLiteral>)> {
    let Coordinates::Crop(extrapolation) = coordinates else {
        return None;
    };
    let last = input as ConstantLiteral - 1.0;
    let outside = |at: u64| {
        let coordinate = source_coordinate(coordinates, plan, (at, input));
        ConstantLiteral::from(coordinate < 0.0 || coordinate > last)
    };
    let flags: Vec<ConstantLiteral> = (0..plan.output).map(outside).collect();
    flags
        .iter()
        .any(|&flag| flag > 0.0)
        .then_some((extrapolation, flags))
}

fn extrapolate(
    program: &mut Vec<Op>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
    (value, axis): (Value, usize),
    (extrapolation, flags): (ConstantLiteral, &[ConstantLiteral]),
) -> Result<Value, LowerError> {
    let dtype = dtype_or_error(program, value.node, node)?;
    let named = (
        leaf_name(node, &format!("outside{axis}")),
        &[flags.len() as u32][..],
    );
    let mask = weight_leaf(program, fold, dtype, named, flags);
    let constant = append(
        program,
        Op::Constant {
            dtype,
            shape: Vec::new(),
            value: extrapolation,
        },
    );
    let rank = value.shape.len();
    let operands = alloc::vec![
        (
            mask,
            IndexMap::Affine(projection(rank as u16, &[axis as u16]))
        ),
        (constant, IndexMap::Affine(scalar_broadcast_pattern(rank))),
        (value.node, IndexMap::Affine(identity_pattern(rank))),
    ];
    let node_id = build_elementwise_dtype(program, dtype, ScalarOp::Select, operands);
    Ok(Value {
        node: node_id,
        ..value
    })
}

fn resize_axis(
    program: &mut Vec<Op>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
    (value, plan): (&Value, &AxisPlan),
    (coordinates, kernel): (Coordinates, Kernel),
) -> Result<Value, LowerError> {
    let sampled = sample_axis(program, fold, node, (value, plan), (coordinates, kernel))?;
    let extent = value.shape[plan.axis];
    match outside_flags(coordinates, plan, extent) {
        Some((extrapolation, flags)) => {
            let named = (sampled, plan.axis);
            extrapolate(program, fold, node, named, (extrapolation, &flags))
        }
        None => Ok(sampled),
    }
}

fn sample_axis(
    program: &mut Vec<Op>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
    (value, plan): (&Value, &AxisPlan),
    (coordinates, kernel): (Coordinates, Kernel),
) -> Result<Value, LowerError> {
    let extent = value.shape[plan.axis];
    match kernel {
        Kernel::Nearest(rounding) => {
            let positions = plan_positions(plan, extent, (coordinates, rounding));
            let named = (value, plan.axis, "resize");
            gather_positions(program, fold, node, named, &positions)
        }
        Kernel::TwoTap { .. } | Kernel::FourTap { .. } => {
            let taps = tap_table(node, plan, extent, (coordinates, kernel))?;
            read_taps(program, fold, node, (value, plan.axis), &taps)
        }
    }
}

fn resize_planned(
    program: &mut Vec<Op>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
    (input, setup): (Value, (Coordinates, Kernel)),
    plans: &[AxisPlan],
) -> Result<Value, LowerError> {
    let mut current = input;
    for plan in plans {
        let extent = current.shape[plan.axis];
        if plan.scale == 1.0 && plan.output == extent && plan.roi == WHOLE_AXIS {
            continue;
        }
        require_exact_extent(program, node, (&current, extent.max(plan.output)))?;
        current = resize_axis(program, fold, node, (&current, plan), setup)?;
    }
    Ok(current)
}

enum Mode {
    Nearest,
    TwoTap,
    FourTap,
}

fn four_tap(
    node: &NodeProto<'_>,
    antialias: bool,
    exclude_outside: bool,
) -> Result<Kernel, LowerError> {
    let coefficient = attr_float(node, "cubic_coeff_a").map_or(-0.75, ConstantLiteral::from);
    match coefficient.is_finite() {
        true => Ok(Kernel::FourTap {
            antialias,
            exclude_outside,
            coefficient,
        }),
        false => Err(reject(
            node,
            format!("Resize cubic_coeff_a {coefficient} is not finite"),
        )),
    }
}

fn kernel_of(node: &NodeProto<'_>, rounding: Rounding) -> Result<Kernel, LowerError> {
    let modes = [
        ("nearest", Mode::Nearest),
        ("linear", Mode::TwoTap),
        ("cubic", Mode::FourTap),
    ];
    let spelled = attr_str(node, "mode").filter(|text| !text.is_empty());
    let mode = modes
        .into_iter()
        .find(|&(name, _)| name.as_bytes() == spelled.unwrap_or(b"nearest"))
        .map(|(_, mode)| mode);
    let antialias = attr_int(node, "antialias").unwrap_or(0) != 0;
    let exclude_outside = attr_int(node, "exclude_outside").unwrap_or(0) != 0;
    match (mode, antialias) {
        (Some(Mode::FourTap), _) => four_tap(node, antialias, exclude_outside),
        (Some(Mode::Nearest), true) => Err(reject(
            node,
            "Resize antialias is not defined for mode nearest".into(),
        )),
        (Some(Mode::Nearest), false) if exclude_outside => Err(reject(
            node,
            "Resize exclude_outside is not defined for mode nearest".into(),
        )),
        (Some(Mode::Nearest), false) => Ok(Kernel::Nearest(rounding)),
        (Some(Mode::TwoTap), _) => Ok(Kernel::TwoTap {
            antialias,
            exclude_outside,
        }),
        (None, _) => Err(reject(
            node,
            format!(
                "Resize mode {:?} is not a known value",
                spelled.map(String::from_utf8_lossy).unwrap_or_default()
            ),
        )),
    }
}

fn coordinates_of(node: &NodeProto<'_>) -> Result<Coordinates, LowerError> {
    let spelled = attr_str(node, "coordinate_transformation_mode");
    match spelled == Some(b"tf_crop_and_resize") {
        true => {
            let value = attr_float(node, "extrapolation_value");
            Ok(Coordinates::Crop(value.map_or(0.0, ConstantLiteral::from)))
        }
        false => choice(
            node,
            ("coordinate_transformation_mode", "half_pixel"),
            COORDINATES,
        ),
    }
}

fn with_roi(
    node: &NodeProto<'_>,
    fold: &FoldState,
    (plans, coordinates): (Vec<AxisPlan>, Coordinates),
) -> Result<Vec<AxisPlan>, LowerError> {
    if !matches!(coordinates, Coordinates::Crop(_)) {
        return Ok(plans);
    }
    let roi = match node.input.len() > 2 {
        true => constant_values(node, fold, 1, "Resize roi")?,
        false => return Err(reject(node, "Resize tf_crop_and_resize needs roi".into())),
    };
    let count = plans.len();
    if roi.len() != 2 * count || roi.iter().any(|bound| !bound.is_finite()) {
        let message = format!("Resize roi {roi:?} is not {count} finite starts and ends");
        return Err(reject(node, message));
    }
    let crop = |(at, plan): (usize, AxisPlan)| AxisPlan {
        roi: (roi[at], roi[count + at]),
        ..plan
    };
    Ok(plans.into_iter().enumerate().map(crop).collect())
}

const COORDINATES: &[(&str, Coordinates)] = &[
    ("half_pixel", Coordinates::HalfPixel),
    ("half_pixel_symmetric", Coordinates::HalfPixelSymmetric),
    ("pytorch_half_pixel", Coordinates::PytorchHalfPixel),
    ("align_corners", Coordinates::AlignCorners),
    ("asymmetric", Coordinates::Asymmetric),
];

const ROUNDINGS: &[(&str, Rounding)] = &[
    ("round_prefer_floor", Rounding::PreferFloor),
    ("round_prefer_ceil", Rounding::PreferCeil),
    ("floor", Rounding::Floor),
    ("ceil", Rounding::Ceil),
];

const POLICIES: &[(&str, Policy)] = &[
    ("stretch", Policy::Stretch),
    ("not_larger", Policy::NotLarger),
    ("not_smaller", Policy::NotSmaller),
];

fn require_constant_roi(node: &NodeProto<'_>, fold: &FoldState) -> Result<(), LowerError> {
    let slot = usize::from(node.input.len() > 2);
    match slot == 1 && optional_input(node, 1).is_some() {
        true => constant_values(node, fold, 1, "Resize roi").map(drop),
        false => Ok(()),
    }
}

/// `Resize(X, roi?, scales?, sizes?; mode = nearest, ...)`: per resized axis one
/// [`gather_positions`] read (nearest) or one `[out, taps]` gather times its
/// weights reduced over the taps (linear, antialiased or not), the source
/// coordinate of each output position folded from
/// `coordinate_transformation_mode` as the ONNX reference does.
/// Compose-your-own: the same gather is what `Pad` reflect and `Tile` build; a
/// caller needing a different tap reads `gather_positions`.
pub(super) fn lower_resize(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let rounding = choice(node, ("nearest_mode", "round_prefer_floor"), ROUNDINGS)?;
    let kernel = kernel_of(node, rounding)?;
    let coordinates = coordinates_of(node)?;
    require_constant_roi(node, fold)?;
    let policy = choice(node, ("keep_aspect_ratio_policy", "stretch"), POLICIES)?;
    let slots = match node.input.len() {
        2 => Slots {
            scales: 1,
            sizes: None,
        },
        _ => Slots {
            scales: 2,
            sizes: Some(3),
        },
    };
    finish(
        program,
        values,
        fold,
        node,
        (slots, policy, (coordinates, kernel)),
    )
}

/// `Upsample(X, scales; mode = nearest)`: [`lower_resize`]'s nearest path with
/// asymmetric coordinates and floor rounding, which is the repeat the
/// deprecated op defines.
pub(super) fn lower_upsample(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let kernel = kernel_of(node, Rounding::Floor)?;
    if matches!(kernel, Kernel::FourTap { .. }) {
        return Err(reject(node, "Upsample mode cubic is not defined".into()));
    }
    let setup = (Coordinates::Asymmetric, kernel);
    finish(
        program,
        values,
        fold,
        node,
        (
            Slots {
                scales: 1,
                sizes: None,
            },
            Policy::Stretch,
            setup,
        ),
    )
}

fn finish(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
    (slots, policy, setup): (Slots, Policy, (Coordinates, Kernel)),
) -> Result<(), LowerError> {
    let input = lookup_materialized(program, values, node, 0)?;
    let plans = axis_plans(node, fold, (slots, &input.shape, policy))?;
    let plans = with_roi(node, fold, (plans, setup.0))?;
    let resized = resize_planned(program, fold, node, (input, setup), &plans)?;
    bind_output(values, node, 0, resized.node, resized.shape);
    Ok(())
}
