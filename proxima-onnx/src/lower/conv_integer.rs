//! `ConvInteger(x, w, x_zero_point?, w_zero_point?)` (opset 10) as its function
//! body over [`super::function::lower_body`]: `x` and `w` cast to the compute
//! float, each minus its zero point (`w`'s per output channel when it is a
//! vector), a `Conv` with the node's attributes, and a cast to int32. The sum
//! is exact only while its bound stays inside what the compute float stores, so
//! the bound is decided here from shapes and dtypes and a larger one is refused.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use proxima_tensor::Op;

use super::extra::reject;
use super::function::{BodyStep, lower_body};
use super::{
    FoldState, LowerError, Value, attr_int, attr_ints, attr_str, declared_dtype, element_format,
    exact_integer_limit, lookup, optional_input,
};
use crate::messages::NodeProto;

const COMPUTE_ELEMENT_ID: i64 = 1;
const OUTPUT_ELEMENT_ID: i64 = 6;
const EIGHT_BIT_SPAN: u64 = 255;
const CONV_INT_LIST_ATTRIBUTES: [&str; 4] = ["pads", "strides", "dilations", "kernel_shape"];

/// `ConvInteger` into its int32 output.
pub(super) fn lower_conv_integer(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    require_notset_auto_pad(node)?;
    let weight_shape = lookup(values, node, 1)?.shape.clone();
    require_exact_sum(program, values, fold, node, &weight_shape)?;
    let body = body_steps(values, node, &weight_shape)?;
    lower_body(program, values, fold, &body)
}

pub(super) fn require_notset_auto_pad(node: &NodeProto<'_>) -> Result<(), LowerError> {
    match attr_str(node, "auto_pad").unwrap_or(b"NOTSET") {
        b"NOTSET" => Ok(()),
        other => Err(reject(
            node,
            format!(
                "{} lowering supports auto_pad NOTSET only, got {}",
                node.op_type,
                String::from_utf8_lossy(other)
            ),
        )),
    }
}

// each term is at most span * span for 8-bit operands, summed over in-channels per group and
// the kernel window; the bound is a shape fact, never read from data
fn require_exact_sum(
    program: &[Op],
    values: &BTreeMap<String, Value>,
    fold: &FoldState,
    node: &NodeProto<'_>,
    weight_shape: &[u64],
) -> Result<(), LowerError> {
    for index in [0, 1] {
        let name = node.input.get(index).copied().unwrap_or("");
        let dtype = declared_dtype(program, values, fold, (node, name))?;
        let width = exact_integer_limit(dtype).filter(|&limit| limit <= 2 * (EIGHT_BIT_SPAN + 1));
        if !dtype.is_integer() || width.is_none() {
            let reason = format!("ConvInteger operand {name:?} is {dtype:?}, not an 8-bit integer");
            return Err(reject(node, reason));
        }
    }
    let terms = weight_shape
        .iter()
        .skip(1)
        .try_fold(1u64, |total, &extent| total.checked_mul(extent));
    let bound = terms.and_then(|count| count.checked_mul(EIGHT_BIT_SPAN * EIGHT_BIT_SPAN));
    let compute = element_format(COMPUTE_ELEMENT_ID as i32)?
        .to_dtype()
        .ok_or(LowerError::UnknownElementType {
            data_type: COMPUTE_ELEMENT_ID as i32,
        })?;
    let limit = exact_integer_limit(compute).unwrap_or(0);
    match bound {
        Some(sum) if sum <= limit => Ok(()),
        _ => Err(reject(
            node,
            format!(
                "ConvInteger weight {weight_shape:?} sums up to {bound:?} past the {limit} the compute type {compute:?} stores exactly"
            ),
        )),
    }
}

fn body_steps(
    values: &BTreeMap<String, Value>,
    node: &NodeProto<'_>,
    weight_shape: &[u64],
) -> Result<Vec<BodyStep>, LowerError> {
    let scope = node.output.first().copied().unwrap_or(node.name);
    let name = |local: &str| format!("{scope}/{local}");
    let input = node.input.first().copied().unwrap_or("");
    let weight = node.input.get(1).copied().unwrap_or("");
    let (shifted_x, shifted_w) = (name("ShiftedInput"), name("ShiftedWeight"));
    let mut steps = Vec::new();
    steps.extend(shifted_operand(
        &name,
        "Input",
        input,
        optional_input(node, 2),
        None,
    ));
    let channel_shape = channel_shape(values, node, weight_shape, 3)?;
    steps.extend(shifted_operand(
        &name,
        "Weight",
        weight,
        optional_input(node, 3),
        Some(channel_shape.as_slice()),
    ));
    let output = node.output.first().copied().unwrap_or("");
    steps.push(conv_step(node, &shifted_x, &shifted_w, &name("ConvOut")));
    steps.push(BodyStep::new("Cast", &[&name("ConvOut")], &[output]).int("to", OUTPUT_ELEMENT_ID));
    Ok(steps)
}

// `[M, 1, ..]` for a per-output-channel weight zero point, empty for a scalar one
pub(super) fn channel_shape(
    values: &BTreeMap<String, Value>,
    node: &NodeProto<'_>,
    weight_shape: &[u64],
    zero_index: usize,
) -> Result<Vec<i64>, LowerError> {
    let Some(name) = optional_input(node, zero_index) else {
        return Ok(Vec::new());
    };
    let zero_point = super::lookup_by_name(values, name, node.op_type, node.name)?;
    match zero_point.shape.as_slice() {
        [] | [1] => Ok(Vec::new()),
        &[channels] if weight_shape.first() == Some(&channels) => {
            let mut shape = alloc::vec![channels as i64];
            shape.extend(weight_shape.iter().skip(1).map(|_| 1));
            Ok(shape)
        }
        other => Err(reject(
            node,
            format!(
                "{} w_zero_point shape {other:?} is neither a scalar nor one per output channel of {weight_shape:?}",
                node.op_type
            ),
        )),
    }
}

/// `operand` cast to the compute float, less its zero point when one is given; the
/// result is bound to `Shifted<role>`.
pub(super) fn shifted_operand(
    name: &dyn Fn(&str) -> String,
    role: &str,
    operand: &str,
    zero_point: Option<&str>,
    channel_shape: Option<&[i64]>,
) -> Vec<BodyStep> {
    let (cast, shifted) = (
        name(&format!("{role}Cast")),
        name(&format!("Shifted{role}")),
    );
    let mut steps =
        alloc::vec![BodyStep::new("Cast", &[operand], &[&cast]).int("to", COMPUTE_ELEMENT_ID)];
    let Some(point) = zero_point else {
        steps.push(BodyStep::new("Identity", &[&cast], &[&shifted]));
        return steps;
    };
    let point_cast = name(&format!("{role}ZeroPointCast"));
    steps.push(BodyStep::new("Cast", &[point], &[&point_cast]).int("to", COMPUTE_ELEMENT_ID));
    let mut subtrahend = point_cast.clone();
    if let Some(shape) = channel_shape.filter(|shape| !shape.is_empty()) {
        let (shape_name, reshaped) = (
            name(&format!("{role}ZeroPointShape")),
            name(&format!("{role}ZeroPointPerChannel")),
        );
        steps.push(BodyStep::ints_constant(&shape_name, shape));
        steps.push(BodyStep::new(
            "Reshape",
            &[&point_cast, &shape_name],
            &[&reshaped],
        ));
        subtrahend = reshaped;
    }
    steps.push(BodyStep::new("Sub", &[&cast, &subtrahend], &[&shifted]));
    steps
}

pub(super) fn conv_step(node: &NodeProto<'_>, input: &str, weight: &str, output: &str) -> BodyStep {
    let mut step = BodyStep::new("Conv", &[input, weight], &[output]);
    for key in CONV_INT_LIST_ATTRIBUTES {
        if let Some(values) = attr_ints(node, key) {
            step = step.ints(key, values);
        }
    }
    match attr_int(node, "group") {
        Some(group) => step.int("group", group),
        None => step,
    }
}
