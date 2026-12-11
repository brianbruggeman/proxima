//! Seeded random draws folded at lower time. A node whose seed is an attribute and whose shape is
//! known draws its numbers while lowering, so the draw is a constant leaf and the node's own
//! arithmetic is the existing elementwise lowering over it.
//!
//! The generator is [`proxima_numeric::Mt19937`], seeded as numpy's legacy `RandomState(int)` is,
//! because the ONNX reference ops draw through `RandomState(seed)`. Each element takes the 53-bit
//! integer `k` behind `random_sample` (`k / 2^53`); a comparison against a probability stays an
//! integer comparison against a threshold, never a float one.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use proxima_numeric::Mt19937;
use proxima_tensor::op::ConstantLiteral;
use proxima_tensor::{IndexMap, NodeId, Op, ScalarOp};

use super::{
    FoldState, LowerError, MASK_ELEMENT_TYPE, Value, attr_float, attr_int, bind_folded_leaf,
    bind_output, build_elementwise_dtype, constant_scalar_value, dtype_or_error, element_dtype,
    extra, identity_pattern, lookup, lower_pointwise, optional_input, plain_value,
    resolve_constant_array,
};
use crate::messages::NodeProto;

const FRACTION_BITS: u32 = 23;
const EXPONENT_BIAS_PLUS_FRACTION: i32 = 150;
const UNIT_BITS: i32 = 53;
const DRAW_RANGE: u64 = 1 << UNIT_BITS;
const UNIT: ConstantLiteral = 1.0 / 9_007_199_254_740_992.0;

/// The seed of a node, which numpy's `RandomState(int)` takes as an unsigned 32-bit value. A node
/// with no seed draws from an unseeded state, which no lowering can reproduce, so it is refused.
pub(super) fn seed_word(node: &NodeProto<'_>, seed: Option<i64>) -> Result<u32, LowerError> {
    let seed = seed.ok_or_else(|| {
        extra::reject(
            node,
            "the node has no seed attribute; an unseeded draw is not reproducible".to_string(),
        )
    })?;
    u32::try_from(seed).map_err(|_| {
        let reason = format!("seed {seed} is outside RandomState's range 0..=4294967295");
        extra::reject(node, reason)
    })
}

/// `count` draws of the 53-bit integer behind numpy's `random_sample`, from `RandomState(seed)`.
pub(super) fn draw_integers(seed: u32, count: usize) -> Vec<u64> {
    let mut generator = Mt19937::new(seed);
    (0..count).map(|_| generator.next_u53()).collect()
}

/// The least `k` with `k / 2^53 >= ratio`, so `uniform >= ratio` is `k >= threshold`. The ratio's
/// own bits give the integer exactly: `ratio = mantissa * 2^(exponent - 150)`.
pub(super) fn keep_threshold(
    node: &NodeProto<'_>,
    ratio: ConstantLiteral,
) -> Result<u64, LowerError> {
    if !(ratio > 0.0 && ratio < 1.0) {
        let reason =
            format!("ratio {ratio} is outside the open interval (0, 1) a draw compares to");
        return Err(extra::reject(node, reason));
    }
    let bits = ratio.to_bits();
    let exponent = ((bits >> FRACTION_BITS) & 0xff) as i32;
    let fraction = u64::from(bits & ((1 << FRACTION_BITS) - 1));
    if exponent == 0 {
        return Ok(1);
    }
    let mantissa = fraction | (1 << FRACTION_BITS);
    let shift = exponent - EXPONENT_BIAS_PLUS_FRACTION + UNIT_BITS;
    Ok(scaled_ceil(mantissa, shift))
}

fn scaled_ceil(mantissa: u64, shift: i32) -> u64 {
    match u32::try_from(shift) {
        Ok(left) => mantissa << left,
        Err(_) => {
            let right = shift.unsigned_abs();
            if right >= u64::BITS {
                return 1;
            }
            let dropped = mantissa & ((1_u64 << right) - 1);
            (mantissa >> right) + u64::from(dropped != 0)
        }
    }
}

/// The ratio of a training `Dropout`: the `ratio` input as a lower-time constant, or ONNX's
/// default `0.5` when the input is absent. A `training_mode` or `ratio` known only at run time is
/// refused, because the mask is drawn here.
pub(super) fn dropout_ratio(
    fold: &FoldState,
    node: &NodeProto<'_>,
) -> Result<ConstantLiteral, LowerError> {
    let constant = |name: &str, role: &str| {
        constant_scalar_value(name, fold).ok_or_else(|| {
            extra::reject(node, format!("Dropout {role} is not a lower-time constant"))
        })
    };
    if let Some(name) = optional_input(node, 2) {
        constant(name, "training_mode")?;
    }
    optional_input(node, 1).map_or(Ok(0.5), |name| constant(name, "ratio"))
}

/// Training `Dropout` with a seed: `output = data * keep * scale` where `keep` is the mask
/// `RandomState(seed).uniform(0, 1, shape) >= ratio` and `scale = 1 / (1 - ratio)`. The scaled
/// keep array is one folded leaf multiplied into `data`; the optional `mask` output is the
/// unscaled keep array, bool. Composes [`bind_folded_leaf`] and the shared pointwise lowering.
pub(super) fn lower_training_dropout(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let ratio = dropout_ratio(fold, node)?;
    let data = lookup(values, node, 0)?.clone();
    let seed = seed_word(node, attr_int(node, "seed"))?;
    let threshold = keep_threshold(node, ratio)?;
    let count = data.shape.iter().product::<u64>() as usize;
    let keep: Vec<ConstantLiteral> = draw_integers(seed, count)
        .into_iter()
        .map(|draw| if draw >= threshold { 1.0 } else { 0.0 })
        .collect();
    let scale = (1.0 - ratio).recip();
    let scaled: Vec<ConstantLiteral> = keep.iter().map(|flag| flag * scale).collect();
    let name = format!("{}.scaled_keep", output_stem(node)?);
    let leaf = bind_folded_leaf(program, fold, &name, &data.shape, scaled);
    require_leaf_dtype(program, node, &data, leaf)?;
    let factor = plain_value(leaf, data.shape.clone());
    lower_pointwise(program, values, node, ScalarOp::Multiply, &[&data, &factor])?;
    bind_keep_mask(program, values, fold, node, (&data.shape, keep))
}

/// `RandomUniformLike`: `RandomState(seed).rand(*shape)` rounded once to the element type, then
/// `* (high - low) + low`. The draw is one folded leaf, so the output is that leaf.
pub(super) fn lower_random_uniform_like(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let like = lookup(values, node, 0)?.clone();
    let high = attr_float(node, "high").unwrap_or(1.0);
    let low = attr_float(node, "low").unwrap_or(0.0);
    let draw = uniform_draw(program, fold, node, (&like, (low, high)))?;
    bind_output(values, node, 0, draw.node, draw.shape);
    Ok(())
}

/// `Bernoulli` as the reference runs it: `RandomState(seed).binomial(1, p=x)`, element by element
/// over a probability array that is a lower-time constant. The stream position of element `i`
/// depends on how many earlier elements drew, so `x` must be known here, and an `x` known only at
/// run time is refused. The whole output is one folded leaf.
///
/// `RandomState.binomial` runs `legacy_random_binomial_original`, which has no `p == 0` early
/// return: every element takes exactly one uniform `U`, because `legacy_random_binomial_inversion`
/// draws before its loop. `p <= 0.5` is 1 iff `U > 1 - p` (so `p == 0` gives 0); `p > 0.5` is
/// `1 - inversion(1 - p)`, 1 iff `U <= p` (so `p == 1` gives 1). A `p` below 0, above 1 or NaN
/// raises `ValueError` in numpy, so it is refused here by name.
/// Numpy's inversion compares against `exp(n * log(q))`, which can differ from `q` by an ulp; that
/// matters only for a `U` within an ulp of the boundary, and this fold compares exactly.
pub(super) fn lower_bernoulli(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let name = optional_input(node, 0)
        .ok_or_else(|| extra::reject(node, "Bernoulli has no probability input".to_string()))?;
    let probabilities = constant_probabilities(fold, node, name)?;
    let shape = fold
        .constant_tensor_shapes
        .get(name)
        .cloned()
        .ok_or_else(|| {
            extra::reject(
                node,
                format!("Bernoulli probability {name:?} has no known shape"),
            )
        })?;
    let generator = Mt19937::new(float_seed(node)?);
    let outcomes = bernoulli_outcomes(node, generator, &probabilities)?;
    let leaf_name = format!("{}.bernoulli", output_stem(node)?);
    let leaf = bind_folded_leaf(program, fold, &leaf_name, &shape, outcomes);
    require_probability_dtype(program, fold, node, (name, leaf))?;
    bind_output(values, node, 0, leaf, shape);
    Ok(())
}

fn constant_probabilities(
    fold: &FoldState,
    node: &NodeProto<'_>,
    name: &str,
) -> Result<Vec<ConstantLiteral>, LowerError> {
    resolve_constant_array(
        name,
        &fold.initializer_data,
        &fold.constant_values,
        &fold.constant_arrays,
    )
    .ok_or_else(|| {
        let reason = "Bernoulli probability is not a lower-time constant; the draw stream position depends on its values";
        extra::reject(node, reason.to_string())
    })
}

fn require_probability_dtype(
    program: &[Op],
    fold: &FoldState,
    node: &NodeProto<'_>,
    (name, leaf): (&str, NodeId),
) -> Result<(), LowerError> {
    let carried = dtype_or_error(program, leaf, node)?;
    if fold.constant_dtypes.get(name) != Some(&carried) {
        let reason =
            format!("a seeded draw folds for the constant literal's type only, not {name:?}'s");
        return Err(extra::reject(node, reason));
    }
    match attr_int(node, "dtype").filter(|wire| *wire != 0) {
        Some(wire) => require_wire_dtype(program, node, wire_id(node, wire)?, leaf),
        None => Ok(()),
    }
}

fn wire_id(node: &NodeProto<'_>, wire: i64) -> Result<i32, LowerError> {
    i32::try_from(wire)
        .map_err(|_| extra::reject(node, format!("dtype {wire} is not an element type id")))
}

/// One outcome per probability, one draw from `generator` per element, 0 and 1 included.
fn bernoulli_outcomes(
    node: &NodeProto<'_>,
    mut generator: Mt19937,
    probabilities: &[ConstantLiteral],
) -> Result<Vec<ConstantLiteral>, LowerError> {
    probabilities
        .iter()
        .map(|&probability| bernoulli_outcome(node, &mut generator, probability))
        .collect()
}

fn bernoulli_outcome(
    node: &NodeProto<'_>,
    generator: &mut Mt19937,
    probability: ConstantLiteral,
) -> Result<ConstantLiteral, LowerError> {
    if !(0.0..=1.0).contains(&probability) {
        let reason = format!(
            "probability {probability} is outside [0, 1]; numpy's binomial raises ValueError for p < 0, p > 1 and NaN"
        );
        return Err(extra::reject(node, reason));
    }
    let draw = generator.next_u53();
    if probability <= 0.0 || probability >= 1.0 {
        return Ok(if probability <= 0.0 { 0.0 } else { 1.0 });
    }
    let threshold = keep_threshold(node, probability)?;
    let kept = if probability <= 0.5 {
        DRAW_RANGE - draw < threshold
    } else {
        draw <= threshold
    };
    Ok(if kept { 1.0 } else { 0.0 })
}

struct Draw {
    node: NodeId,
    shape: Vec<u64>,
}

fn uniform_draw(
    program: &mut Vec<Op>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
    (like, (low, high)): (&Value, (ConstantLiteral, ConstantLiteral)),
) -> Result<Draw, LowerError> {
    let seed = float_seed(node)?;
    let count = like.shape.iter().product::<u64>() as usize;
    let span = high - low;
    let drawn: Vec<ConstantLiteral> = draw_integers(seed, count)
        .into_iter()
        .map(|draw| draw as ConstantLiteral * UNIT * span + low)
        .collect();
    let name = format!("{}.uniform", output_stem(node)?);
    let leaf = bind_folded_leaf(program, fold, &name, &like.shape, drawn);
    require_leaf_dtype(program, node, like, leaf)?;
    if let Some(wire) = attr_int(node, "dtype").filter(|wire| *wire != 0) {
        let wanted = i32::try_from(wire)
            .map_err(|_| extra::reject(node, format!("dtype {wire} is not an element type id")))?;
        require_wire_dtype(program, node, wanted, leaf)?;
    }
    Ok(Draw {
        node: leaf,
        shape: like.shape.clone(),
    })
}

fn require_wire_dtype(
    program: &[Op],
    node: &NodeProto<'_>,
    wire: i32,
    leaf: NodeId,
) -> Result<(), LowerError> {
    if element_dtype(wire)? == dtype_or_error(program, leaf, node)? {
        return Ok(());
    }
    let reason = format!("dtype {wire} is not the constant literal's type a seeded draw folds to");
    Err(extra::reject(node, reason))
}

/// ONNX carries the random ops' seed as a float; numpy's `RandomState(seed=int(seed))` truncates
/// it, and a NaN or absent seed is an unseeded state, which is refused.
fn float_seed(node: &NodeProto<'_>) -> Result<u32, LowerError> {
    let seed = attr_float(node, "seed")
        .filter(|seed| !seed.is_nan())
        .map(|seed| seed as i64);
    seed_word(node, seed)
}

fn bind_keep_mask(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
    (shape, keep): (&[u64], Vec<ConstantLiteral>),
) -> Result<(), LowerError> {
    if node.output.get(1).is_none_or(|name| name.is_empty()) {
        return Ok(());
    }
    let name = format!("{}.keep", output_stem(node)?);
    let leaf = bind_folded_leaf(program, fold, &name, shape, keep);
    let pattern = IndexMap::Affine(identity_pattern(shape.len()));
    let mask_dtype = element_dtype(MASK_ELEMENT_TYPE)?;
    let mask = build_elementwise_dtype(
        program,
        mask_dtype,
        ScalarOp::Identity,
        alloc::vec![(leaf, pattern)],
    );
    bind_output(values, node, 1, mask, shape.to_vec());
    Ok(())
}

fn output_stem<'node>(node: &NodeProto<'node>) -> Result<&'node str, LowerError> {
    let first = node.output.first().copied().filter(|name| !name.is_empty());
    first.ok_or_else(|| {
        extra::reject(
            node,
            "the node has no first output to name its draw".to_string(),
        )
    })
}

/// The folded leaf carries the one element type a constant literal has; data of any other type
/// would multiply against it silently, so it is refused by name.
fn require_leaf_dtype(
    program: &[Op],
    node: &NodeProto<'_>,
    data: &Value,
    leaf: NodeId,
) -> Result<(), LowerError> {
    let carried = dtype_or_error(program, data.node, node)?;
    if carried == dtype_or_error(program, leaf, node)? {
        return Ok(());
    }
    let reason =
        format!("a seeded draw folds for the constant literal's type only, not {carried:?}");
    Err(extra::reject(node, reason))
}

#[cfg(test)]
mod tests {
    use super::*;

    const SEED_ZERO_FIRST_DRAW: u64 = 4_943_272_583_565_992;

    /// test_bernoulli_seed's `input_0` and `output_0`. The node test's expected output was drawn
    /// from numpy's global stream after `x` took its first ten draws (`bernoulli.py` never reseeds,
    /// and says the case is "for informational purpose"), so it is reproduced here from a
    /// generator advanced by ten; `RandomState(seed)` itself starts at draw 0.
    #[test]
    fn the_binomial_rule_reproduces_the_node_tests_expected_samples() {
        let node = NodeProto::default();
        let bits = [
            0x3f0c_7f0b_u32,
            0x3f37_16a6,
            0x3f1a_4eb3,
            0x3f0b_7d77,
            0x3ed8_e948,
            0x3f25_5951,
            0x3ee0_0b6e,
            0x3f64_4b3c,
            0x3f76_b29a,
            0x3ec4_5272,
        ]
        .map(ConstantLiteral::from_bits);
        let mut generator = Mt19937::new(0);
        for _ in 0..10 {
            generator.next_u53();
        }
        let drawn = bernoulli_outcomes(&node, generator, &bits).expect("probabilities in range");
        let expected = [0., 1., 1., 0., 0., 1., 0., 1., 1., 1.];
        assert_eq!(drawn, expected);
        let mut altered = expected;
        altered[9] = 0.0;
        assert_ne!(drawn, altered, "an altered expected sample must not match");
        let fresh = bernoulli_outcomes(&node, Mt19937::new(0), &bits).expect("in range");
        assert_ne!(
            fresh, expected,
            "RandomState(0) starts at draw 0, not draw 10"
        );
    }

    #[test]
    fn a_zero_seed_draws_the_numpy_random_sample_integers() {
        assert_eq!(draw_integers(0, 2)[0], SEED_ZERO_FIRST_DRAW);
        assert_ne!(draw_integers(0, 1)[0], SEED_ZERO_FIRST_DRAW + 1);
    }

    #[test]
    fn a_ratio_becomes_its_exact_integer_threshold() {
        let node = NodeProto::default();
        assert_eq!(
            keep_threshold(&node, 0.75).expect("in range"),
            6_755_399_441_055_744
        );
        assert_eq!(
            keep_threshold(&node, 0.5).expect("in range"),
            4_503_599_627_370_496
        );
        assert_ne!(
            keep_threshold(&node, 0.5).expect("in range"),
            4_503_599_627_370_497
        );
    }

    #[test]
    fn a_ratio_outside_zero_to_one_and_an_out_of_range_seed_are_refused() {
        let node = NodeProto::default();
        assert!(keep_threshold(&node, 1.0).is_err());
        assert!(keep_threshold(&node, ConstantLiteral::NAN).is_err());
        assert!(seed_word(&node, None).is_err());
        assert!(seed_word(&node, Some(-1)).is_err());
        assert_eq!(seed_word(&node, Some(7)).expect("in range"), 7);
    }
}
