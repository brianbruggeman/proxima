//! `Resize` and `Upsample` in mode nearest, built from the read-side vocabulary
//! the parent module teaches: one [`IndexMap::Computed`] gather per resized
//! axis ([`gather_positions`]), whose source positions are folded at lower time
//! the way the ONNX reference computes them. `roi`, `scales` and `sizes` are
//! lower-time constants (the `CONSTANT_SLOTS` rows for Resize and Upsample); an
//! axis the resize leaves unchanged is not gathered. Modes linear and cubic and
//! the tf_crop_and_resize coordinate mode are refused by name until their
//! commit lands.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use super::extra::{normalized_axis, reject};
use super::movement::gather_positions;
use super::{
    FoldState, LowerError, Value, attr_int, attr_ints, attr_str, bind_output, dtype_or_error,
    exact_integer_limit, lookup_materialized, optional_input, resolve_constant_array,
};
use crate::messages::NodeProto;
use proxima_tensor::Op;
use proxima_tensor::op::ConstantLiteral;

#[derive(Clone, Copy)]
enum Coordinates {
    HalfPixel,
    HalfPixelSymmetric,
    PytorchHalfPixel,
    AlignCorners,
    Asymmetric,
}

#[derive(Clone, Copy)]
enum Rounding {
    PreferFloor,
    PreferCeil,
    Floor,
    Ceil,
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
}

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

fn source_coordinate(
    coordinates: Coordinates,
    (at, scale): (u64, ConstantLiteral),
    (input, output): (u64, u64),
) -> ConstantLiteral {
    let (index, width, wide) = (
        at as ConstantLiteral,
        scale * input as ConstantLiteral,
        input as ConstantLiteral,
    );
    let centred = (index + 0.5) / scale - 0.5;
    match coordinates {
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
        .map(|at| source_coordinate(coordinates, (at, plan.scale), (input, plan.output)))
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

fn resize_nearest(
    program: &mut Vec<Op>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
    (input, setup): (Value, (Coordinates, Rounding)),
    plans: &[AxisPlan],
) -> Result<Value, LowerError> {
    let mut current = input;
    for plan in plans {
        let extent = current.shape[plan.axis];
        let unchanged = plan.scale == 1.0 && plan.output == extent;
        if unchanged {
            continue;
        }
        require_exact_extent(program, node, (&current, extent.max(plan.output)))?;
        let positions = plan_positions(plan, extent, setup);
        current = gather_positions(
            program,
            fold,
            node,
            (&current, plan.axis, "resize"),
            &positions,
        )?;
    }
    Ok(current)
}

fn refuse_unlanded(node: &NodeProto<'_>) -> Result<(), LowerError> {
    let mode = choice(
        node,
        ("mode", "nearest"),
        &[("nearest", true), ("linear", false), ("cubic", false)],
    )?;
    let text = attr_str(node, "mode").map(String::from_utf8_lossy);
    let antialias = attr_int(node, "antialias").unwrap_or(0) != 0;
    match (mode, antialias) {
        (false, _) => Err(reject(
            node,
            format!(
                "Resize mode {} lands in PROXIMAONNX-32 commit 2",
                text.unwrap_or_default()
            ),
        )),
        (true, true) => Err(reject(
            node,
            "Resize antialias is not defined for mode nearest".into(),
        )),
        (true, false) => Ok(()),
    }
}

fn refuse_crop(node: &NodeProto<'_>) -> Result<(), LowerError> {
    let spelled = attr_str(node, "coordinate_transformation_mode");
    match spelled == Some(b"tf_crop_and_resize") {
        true => Err(reject(
            node,
            "Resize coordinate mode tf_crop_and_resize lands in PROXIMAONNX-32 commit 2".into(),
        )),
        false => Ok(()),
    }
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
/// [`gather_positions`] read, the source index of each output position folded
/// from `coordinate_transformation_mode` and `nearest_mode` as the ONNX
/// reference does. Compose-your-own: the same gather is what `Pad` reflect and
/// `Tile` build; a caller needing a different tap reads `gather_positions`.
pub(super) fn lower_resize(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    refuse_unlanded(node)?;
    refuse_crop(node)?;
    require_constant_roi(node, fold)?;
    let coordinates = choice(
        node,
        ("coordinate_transformation_mode", "half_pixel"),
        COORDINATES,
    )?;
    let rounding = choice(node, ("nearest_mode", "round_prefer_floor"), ROUNDINGS)?;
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
        (slots, policy, (coordinates, rounding)),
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
    refuse_unlanded(node)?;
    let setup = (Coordinates::Asymmetric, Rounding::Floor);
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
    (slots, policy, setup): (Slots, Policy, (Coordinates, Rounding)),
) -> Result<(), LowerError> {
    let input = lookup_materialized(program, values, node, 0)?;
    let plans = axis_plans(node, fold, (slots, &input.shape, policy))?;
    let resized = resize_nearest(program, fold, node, (input, setup), &plans)?;
    bind_output(values, node, 0, resized.node, resized.shape);
    Ok(())
}
