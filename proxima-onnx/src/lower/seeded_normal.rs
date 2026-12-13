//! `RandomNormalLike` and `RandomNormal`: `RandomState(seed).randn(*shape)` rounded once to the
//! element type, then `* scale + mean`, as the reference ops compute it (`op_random_normal.py:13-15`).
//! numpy's `randn` is `legacy_gauss`: two `random_sample` doubles give `x1 = 2u1 - 1` and
//! `x2 = 2u2 - 1`, the pair is redrawn while `r2 = x1*x1 + x2*x2` is `>= 1` or `0`, and with
//! `f = sqrt(-2 ln(r2) / r2)` the call returns `f*x2` and caches `f*x1` for the next call, which
//! draws nothing. Every step runs in the wide layout of ONNX type 11 through
//! [`proxima_numeric::wide`], rounded once per operation as numpy's doubles are, and only the
//! finished value is encoded once into the output's layout ([`FormatCodec::encode_wide`]); the
//! `* scale + mean` that follows is the element type's own arithmetic, after that rounding.
//! Draws and the seed come from [`super::seeded`], the shape from [`super::seeded_uniform`].

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::cmp::Ordering;

use proxima_numeric::float_layout::FloatLayout;
use proxima_numeric::wide::{add, cmp, div, from_ratio, ln, mul, neg, sqrt, sub, wide_supported};
use proxima_numeric::{FormatCodec, Mt19937, NumericFormat};
use proxima_tensor::NodeId;
use proxima_tensor::Op;
use proxima_tensor::op::ConstantLiteral;

use super::seeded::{float_seed, output_stem, require_leaf_dtype, require_wire_dtype, wire_id};
use super::seeded_uniform::shape_attribute;
use super::{
    FoldState, LowerError, Value, attr_float, attr_int, bind_folded_leaf, bind_output,
    element_format, extra, lookup,
};
use crate::messages::NodeProto;

const ONNX_DEFAULT_TYPE: i64 = 1;
const ONNX_WIDE_TYPE: i32 = 11;
const DRAW_RANGE: u128 = 1 << 53;

/// `RandomNormalLike`: the output has the input's shape and, unless `dtype` says otherwise, its
/// element type.
pub(super) fn lower_random_normal_like(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let like = lookup(values, node, 0)?.clone();
    let leaf = normal_leaf(program, fold, node, &like.shape)?;
    require_leaf_dtype(program, node, &like, leaf)?;
    if let Some(wire) = attr_int(node, "dtype").filter(|wire| *wire != 0) {
        require_wire_dtype(program, node, wire_id(node, wire)?, leaf)?;
    }
    bind_output(values, node, 0, leaf, like.shape);
    Ok(())
}

/// `RandomNormal`: no input; the shape is the `shape` attribute and `dtype` defaults to the
/// reference's default type.
pub(super) fn lower_random_normal(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let shape = shape_attribute(node, "RandomNormal")?;
    let leaf = normal_leaf(program, fold, node, &shape)?;
    let wire = attr_int(node, "dtype").unwrap_or(ONNX_DEFAULT_TYPE);
    require_wire_dtype(program, node, wire_id(node, wire)?, leaf)?;
    bind_output(values, node, 0, leaf, shape);
    Ok(())
}

fn normal_leaf(
    program: &mut Vec<Op>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
    shape: &[u64],
) -> Result<NodeId, LowerError> {
    let seed = float_seed(node)?;
    let mean = attr_float(node, "mean").unwrap_or(0.0);
    let scale = attr_float(node, "scale").unwrap_or(1.0);
    let count = shape.iter().product::<u64>() as usize;
    let wide = wide_layout(node)?;
    let codes = gauss_codes(&wide, Mt19937::new(seed), count);
    let drawn: Vec<ConstantLiteral> = literals(node, &wide, &codes)?
        .into_iter()
        .map(|value| value * scale + mean)
        .collect();
    let name = format!("{}.normal", output_stem(node)?);
    Ok(bind_folded_leaf(program, fold, &name, shape, drawn))
}

fn wide_layout(node: &NodeProto<'_>) -> Result<FloatLayout, LowerError> {
    let layout = element_format(ONNX_WIDE_TYPE)?
        .element_layout()
        .filter(|layout| wide_supported(layout).is_ok());
    layout.ok_or_else(|| {
        let reason = "legacy_gauss has no wide layout to run in";
        extra::reject(node, reason.to_string())
    })
}

/// `count` outputs of numpy's `legacy_gauss`: each accepted pair yields `f*x2` then `f*x1`, the
/// second being the cached value of the next call, so an odd count simply drops the last cache.
fn gauss_codes(layout: &FloatLayout, mut generator: Mt19937, count: usize) -> Vec<u64> {
    let mut codes = Vec::with_capacity(count + 1);
    while codes.len() < count {
        let (returned, cached) = accepted_pair(layout, &mut generator);
        codes.extend([returned, cached]);
    }
    codes.truncate(count);
    codes
}

fn accepted_pair(layout: &FloatLayout, generator: &mut Mt19937) -> (u64, u64) {
    loop {
        let first = centered(layout, generator.next_u53());
        let second = centered(layout, generator.next_u53());
        let radius = add(
            layout,
            mul(layout, first, first),
            mul(layout, second, second),
        );
        if inside_open_unit_disc(layout, radius) {
            let factor = polar_factor(layout, radius);
            return (mul(layout, factor, second), mul(layout, factor, first));
        }
    }
}

fn polar_factor(layout: &FloatLayout, radius: u64) -> u64 {
    let minus_two = neg(layout, from_ratio(layout, 2, 1));
    let scaled = mul(layout, minus_two, ln(layout, radius));
    sqrt(layout, div(layout, scaled, radius))
}

fn inside_open_unit_disc(layout: &FloatLayout, radius: u64) -> bool {
    let below_one = cmp(layout, radius, from_ratio(layout, 1, 1)) == Some(Ordering::Less);
    let above_zero = cmp(layout, radius, from_ratio(layout, 0, 1)) == Some(Ordering::Greater);
    below_one && above_zero
}

/// `2.0 * random_sample() - 1.0`, with the draw `k / 2^53` exact in the wide layout.
fn centered(layout: &FloatLayout, draw: u64) -> u64 {
    let unit = from_ratio(layout, u128::from(draw), DRAW_RANGE);
    let doubled = mul(layout, unit, from_ratio(layout, 2, 1));
    sub(layout, doubled, from_ratio(layout, 1, 1))
}

/// The codes encoded once through the host element's codec, which is the type a folded leaf carries.
fn literals(
    node: &NodeProto<'_>,
    wide: &FloatLayout,
    codes: &[u64],
) -> Result<Vec<ConstantLiteral>, LowerError> {
    let codec = FormatCodec::for_format(&NumericFormat::host_element())
        .ok_or_else(|| extra::reject(node, "the folded leaf's codec is unavailable".to_string()))?;
    let width = size_of::<ConstantLiteral>();
    let mut bytes = alloc::vec![0u8; codes.len() * width];
    codec
        .encode_wide(codes, wide, &mut bytes)
        .map_err(|fault| {
            extra::reject(
                node,
                format!("a legacy_gauss draw did not encode: {fault:?}"),
            )
        })?;
    Ok(bytes
        .chunks_exact(width)
        .filter_map(|chunk| chunk.try_into().ok().map(ConstantLiteral::from_le_bytes))
        .collect())
}
