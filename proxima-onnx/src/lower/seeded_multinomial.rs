//! `Multinomial` over a lower-time input, folded at lower time. ONNX ships no reference op for it,
//! so the order is onnxruntime's kernel (`generator/random.cc`, `MultinomialComputeShared`) with the
//! differences below. Per row `b`, with `peak` the largest finite logit, `mass_c = exp(x_bc - peak)`
//! and `cdf_c = mass_0 + .. + mass_c`; a logit that is not finite (`-inf` included) has no mass.
//! Sample `s` of row `b` takes the draw of index `b * sample_size + s` from one `RandomState(seed)`
//! stream, forms `target = (k / 2^53) * cdf_last` and picks the least class `c` with
//! `target < cdf_c` (onnxruntime's `std::upper_bound`), so a draw on a boundary goes to the class
//! above it and a zero-mass class is never picked. Worked: logits `[[0, 0]]`, seed 0, three
//! samples: cdf `[1, 2]`, draws `0.5488 0.7152 0.6028` give targets `1.098 1.430 1.206`, all `>= 1`,
//! so the classes are `[[1, 1, 1]]`.
//!
//! Differences from onnxruntime, each deliberate. The generator is MT19937 seeded as numpy's
//! `RandomState(int)`, the stream every other seeded node here draws from, where onnxruntime keeps a
//! `std::default_random_engine` and a `uniform_real_distribution<double>`, so seeded draws are not
//! its draws. The cdf is accumulated in the constant literal's type where onnxruntime uses double.
//! A row with no finite logit has no class to pick, where onnxruntime would index past the row, so
//! it is refused. A rounded `target` equal to `cdf_last` falls to the last class with mass.
//! Composes [`bind_folded_leaf`] and one identity elementwise node retyping the leaf to the output.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use proxima_tensor::op::ConstantLiteral;
use proxima_tensor::{IndexMap, NodeId, Op, ScalarOp};

use super::seeded::{draw_integers, float_seed, output_stem};
use super::seeded_uniform::UNIT;
use super::{
    FoldState, LowerError, Value, attr_int, bind_folded_leaf, bind_output, build_elementwise_dtype,
    dtype_or_error, element_dtype, extra, identity_pattern, optional_input, resolve_constant_array,
};
use crate::messages::NodeProto;

const INT32_WIRE: i64 = 6;
const INT64_WIRE: i64 = 7;

/// `Multinomial`: `[batch, class]` logits in, `[batch, sample_size]` class indices out, `dtype`
/// int32 (the default) or int64.
pub(super) fn lower_multinomial(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let name = optional_input(node, 0)
        .ok_or_else(|| extra::reject(node, "Multinomial has no input".to_string()))?;
    let seed = float_seed(node)?;
    let wire = output_wire(node)?;
    let samples = sample_size(node)?;
    let logits = constant_logits(fold, node, name)?;
    let (batch, classes) = matrix_extents(fold, node, name)?;
    let draws = draw_integers(seed, batch * samples);
    let chosen = choose_classes(node, &logits, classes, &draws, samples)?;
    let shape = [batch as u64, samples as u64];
    let leaf_name = format!("{}.multinomial", output_stem(node)?);
    let leaf = bind_folded_leaf(program, fold, &leaf_name, &shape, chosen);
    require_float_logits(program, fold, node, (name, leaf))?;
    let typed = retype_leaf(program, wire, leaf)?;
    bind_output(values, node, 0, typed, shape.to_vec());
    Ok(())
}

fn output_wire(node: &NodeProto<'_>) -> Result<i32, LowerError> {
    let wire = attr_int(node, "dtype").unwrap_or(INT32_WIRE);
    if wire != INT32_WIRE && wire != INT64_WIRE {
        let reason = format!("Multinomial dtype {wire} is not int32 (6) or int64 (7)");
        return Err(extra::reject(node, reason));
    }
    Ok(wire as i32)
}

fn sample_size(node: &NodeProto<'_>) -> Result<usize, LowerError> {
    let samples = attr_int(node, "sample_size").unwrap_or(1);
    usize::try_from(samples)
        .ok()
        .filter(|&count| count >= 1)
        .ok_or_else(|| {
            extra::reject(
                node,
                format!("Multinomial sample_size {samples} is below 1"),
            )
        })
}

fn constant_logits(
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
        let reason = format!(
            "Multinomial input {name:?} is not a lower-time constant; the draws select against its values"
        );
        extra::reject(node, reason)
    })
}

fn matrix_extents(
    fold: &FoldState,
    node: &NodeProto<'_>,
    name: &str,
) -> Result<(usize, usize), LowerError> {
    match fold.constant_tensor_shapes.get(name).map(Vec::as_slice) {
        Some(&[batch, classes]) if batch >= 1 && classes >= 1 => {
            Ok((batch as usize, classes as usize))
        }
        other => {
            let shape = other.unwrap_or_default();
            let reason =
                format!("Multinomial input {name:?} has shape {shape:?}, not [batch, class]");
            Err(extra::reject(node, reason))
        }
    }
}

fn require_float_logits(
    program: &[Op],
    fold: &FoldState,
    node: &NodeProto<'_>,
    (name, leaf): (&str, NodeId),
) -> Result<(), LowerError> {
    if fold.constant_dtypes.get(name) == Some(&dtype_or_error(program, leaf, node)?) {
        return Ok(());
    }
    let reason =
        format!("a seeded draw folds for the constant literal's type only, not {name:?}'s");
    Err(extra::reject(node, reason))
}

fn retype_leaf(program: &mut Vec<Op>, wire: i32, leaf: NodeId) -> Result<NodeId, LowerError> {
    let pattern = IndexMap::Affine(identity_pattern(2));
    let dtype = element_dtype(wire)?;
    let operands = alloc::vec![(leaf, pattern)];
    Ok(build_elementwise_dtype(
        program,
        dtype,
        ScalarOp::Identity,
        operands,
    ))
}

fn choose_classes(
    node: &NodeProto<'_>,
    logits: &[ConstantLiteral],
    classes: usize,
    draws: &[u64],
    samples: usize,
) -> Result<Vec<ConstantLiteral>, LowerError> {
    let mut chosen = Vec::with_capacity(draws.len());
    for (row, row_draws) in logits.chunks(classes).zip(draws.chunks(samples)) {
        let cdf = row_cdf(node, row)?;
        chosen.extend(row_draws.iter().map(|&draw| class_of(&cdf, draw)));
    }
    Ok(chosen)
}

fn row_cdf(
    node: &NodeProto<'_>,
    row: &[ConstantLiteral],
) -> Result<Vec<ConstantLiteral>, LowerError> {
    let peak = row
        .iter()
        .copied()
        .filter(|logit| logit.is_finite())
        .reduce(ConstantLiteral::max)
        .ok_or_else(|| extra::reject(node, "Multinomial row has no finite logit".to_string()))?;
    let mut running = 0.0;
    Ok(row
        .iter()
        .map(|&logit| {
            if logit.is_finite() {
                running += libm::expf(logit - peak);
            }
            running
        })
        .collect())
}

fn class_of(cdf: &[ConstantLiteral], draw: u64) -> ConstantLiteral {
    let total = cdf.last().copied().unwrap_or(0.0);
    let target = draw as ConstantLiteral * UNIT * total;
    let found = cdf.partition_point(|&mass| mass <= target);
    let class = if found < cdf.len() {
        found
    } else {
        last_class_with_mass(cdf)
    };
    class as ConstantLiteral
}

fn last_class_with_mass(cdf: &[ConstantLiteral]) -> usize {
    let below = |class: usize| class.checked_sub(1).map_or(0.0, |prior| cdf[prior]);
    (0..cdf.len())
        .rev()
        .find(|&class| cdf[class] > below(class))
        .unwrap_or(0)
}
