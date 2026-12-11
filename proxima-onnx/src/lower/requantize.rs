//! The requantize tail shared by `QLinearMatMul` and `QLinearConv`, as body steps
//! over [`super::function::lower_body`]: the integer accumulator times
//! `a_scale * b_scale / y_scale`, plus `y_zero_point` when there is one, rounded
//! half to even and clipped to the output type's range, then cast to it. The
//! output type is `y_zero_point`'s, or the first operand's without one, as the
//! references read it. The reference adds the zero point before it rounds, so
//! `QuantizeLinear`'s round-then-add (`quantize.rs` `quantized`) is not reused;
//! the rounding is `Round` ([`super::extra::lower_round`], `RoundEven`) and the
//! bounds are [`super::quantize::integer_range`]. The scale product is rounded
//! to the scales' declared type after each step, as numpy computes it in that
//! type; the rescale of the accumulator stays in the compute float.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use proxima_numeric::DType;
use proxima_tensor::op::ConstantLiteral;

use super::extra::reject;
use super::function::BodyStep;
use super::matmul_integer::COMPUTE_ELEMENT_ID;
use super::quantize::integer_range;
use super::{FoldState, LowerError, Value, element_format, lookup, optional_input};
use crate::messages::NodeProto;

/// Where the clip sits against the rounding: `QLinearMatMul` rounds then
/// clips, `QLinearConv` clips then rounds, each as its reference orders them.
#[derive(Clone, Copy)]
pub(super) enum Saturate {
    AfterRound,
    BeforeRound,
}

/// A scale input that is not one element is refused by name.
pub(super) fn require_scalar_scale(
    values: &BTreeMap<String, Value>,
    node: &NodeProto<'_>,
    index: usize,
) -> Result<(), LowerError> {
    let scale = lookup(values, node, index)?;
    if scale.shape.iter().product::<u64>() == 1 {
        return Ok(());
    }
    let reason = format!(
        "{} scale input {index} has shape {:?}, not one element",
        node.op_type, scale.shape
    );
    Err(reject(node, reason))
}

/// The wire element type of input `index`, from the declared element map; an
/// input with none is refused by name.
fn declared_id(fold: &FoldState, node: &NodeProto<'_>, index: usize) -> Result<i32, LowerError> {
    let name = node.input.get(index).copied().unwrap_or("");
    fold.element_types.get(name).copied().ok_or_else(|| {
        let reason = format!(
            "{} input {index} {name:?} has no declared element type",
            node.op_type
        );
        reject(node, reason)
    })
}

/// The wire element type and dtype of the output: `y_zero_point`'s (input 7),
/// else the first operand's.
fn output_type(fold: &FoldState, node: &NodeProto<'_>) -> Result<(i32, DType), LowerError> {
    let index = if optional_input(node, 7).is_some() {
        7
    } else {
        0
    };
    let element_id = declared_id(fold, node, index)?;
    let dtype = element_format(element_id)?
        .to_dtype()
        .ok_or(LowerError::UnknownElementType {
            data_type: element_id,
        })?;
    Ok((element_id, dtype))
}

/// The steps from the accumulator `accumulator` to `output`. `channel_scale`
/// is the `[1, M, 1, ..]` shape a per-output-channel `b_scale` (input 4) takes.
pub(super) fn requantize_steps(
    fold: &FoldState,
    node: &NodeProto<'_>,
    (scope, accumulator, output): (&str, &str, &str),
    (channel_scale, saturate): (Option<&[i64]>, Saturate),
) -> Result<Vec<BodyStep>, LowerError> {
    let (element_id, target) = output_type(fold, node)?;
    let scale_id = declared_id(fold, node, 1)?;
    let compute = element_format(COMPUTE_ELEMENT_ID as i32)?
        .to_dtype()
        .ok_or(LowerError::UnknownElementType {
            data_type: COMPUTE_ELEMENT_ID as i32,
        })?;
    let (low, high) = integer_range(node, target, compute)?;
    let name = |local: &str| format!("{scope}/{local}");
    let input = |index: usize| node.input.get(index).copied().unwrap_or("");
    let widen = |local: &str, index: usize| {
        BodyStep::new("Cast", &[input(index)], &[&name(local)]).int("to", COMPUTE_ELEMENT_ID)
    };
    let has_zero = optional_input(node, 7).is_some();
    let mut steps = alloc::vec![
        widen("ScaleLeft", 1),
        widen("ScaleRight", 4),
        widen("ScaleOut", 6),
    ];
    if has_zero {
        steps.push(widen("OutZero", 7));
    }
    let right = match channel_scale {
        Some(shape) => {
            steps.push(BodyStep::ints_constant(&name("ScaleShape"), shape));
            let (cast, shape_name, shaped) = (
                name("ScaleRight"),
                name("ScaleShape"),
                name("ScaleRightShaped"),
            );
            steps.push(BodyStep::new("Reshape", &[&cast, &shape_name], &[&shaped]));
            shaped
        }
        None => name("ScaleRight"),
    };
    steps.extend(rescale(&name, (accumulator, &right), (scale_id, has_zero)));
    steps.extend(saturated(&name, (low, high), saturate));
    let last = match saturate {
        Saturate::AfterRound => name("Held"),
        Saturate::BeforeRound => name("Rounded"),
    };
    let cast = BodyStep::new("Cast", &[&last], &[output]);
    steps.push(cast.int("to", i64::from(element_id)));
    Ok(steps)
}

// `from` rounded to the scales' declared type and read back in the compute float
fn rounded_to_scale_type((source, target): (&str, &str), scale_id: i32) -> [BodyStep; 2] {
    let narrow = format!("{target}Narrow");
    [
        BodyStep::new("Cast", &[source], &[&narrow]).int("to", i64::from(scale_id)),
        BodyStep::new("Cast", &[&narrow], &[target]).int("to", COMPUTE_ELEMENT_ID),
    ]
}

// the reference's `C * (a_scale * b_scale / y_scale)`, then `+ y_zero_point` when given, bound to `Moved`
fn rescale(
    name: &dyn Fn(&str) -> String,
    (accumulator, right): (&str, &str),
    (scale_id, has_zero): (i32, bool),
) -> Vec<BodyStep> {
    let (product, ratio) = (name("ScaleProduct"), name("Ratio"));
    let (wide_product, wide_ratio) = (name("ScaleProductWide"), name("RatioWide"));
    let mut steps = alloc::vec![BodyStep::new(
        "Mul",
        &[&name("ScaleLeft"), right],
        &[&wide_product]
    )];
    steps.extend(rounded_to_scale_type((&wide_product, &product), scale_id));
    steps.push(BodyStep::new(
        "Div",
        &[&product, &name("ScaleOut")],
        &[&wide_ratio],
    ));
    steps.extend(rounded_to_scale_type((&wide_ratio, &ratio), scale_id));
    let rescaled = if has_zero {
        name("Rescaled")
    } else {
        name("Moved")
    };
    steps.push(BodyStep::new("Mul", &[accumulator, &ratio], &[&rescaled]));
    if has_zero {
        let moved = name("Moved");
        steps.push(BodyStep::new(
            "Add",
            &[&rescaled, &name("OutZero")],
            &[&moved],
        ));
    }
    steps
}

// `Moved` rounded to `Rounded` and clipped to `Held`, in the reference's order
fn saturated(
    name: &dyn Fn(&str) -> String,
    (low, high): (ConstantLiteral, ConstantLiteral),
    saturate: Saturate,
) -> Vec<BodyStep> {
    let (low_name, high_name) = (name("Low"), name("High"));
    let bounds = [
        BodyStep::float_constant(&low_name, low),
        BodyStep::float_constant(&high_name, high),
    ];
    let clip = |input: &str, output: &str| {
        BodyStep::new("Clip", &[input, &low_name, &high_name], &[output])
    };
    let round = |input: &str, output: &str| BodyStep::new("Round", &[input], &[output]);
    let (moved, rounded, held) = (name("Moved"), name("Rounded"), name("Held"));
    let tail = match saturate {
        Saturate::AfterRound => [round(&moved, &rounded), clip(&rounded, &held)],
        Saturate::BeforeRound => [clip(&moved, &held), round(&held, &rounded)],
    };
    bounds.into_iter().chain(tail).collect()
}
