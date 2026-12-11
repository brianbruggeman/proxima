//! `Unique`, folded at lower time.
//!
//! The output extents depend on `X`'s values, the way `Range`'s length depends on its inputs, so
//! `X` is a lower-time constant (`CONSTANT_SLOTS`, `lower_time_inputs`) and the four outputs are
//! computed here and bound as folded leaves through `bind_folded_leaf`. A graph output retags a
//! leaf to its declared element type, so `Y` takes `X`'s type and the three index outputs take
//! `int64`. No `Op` and no `ScalarOp` is added.

use alloc::collections::BTreeMap;
use alloc::vec::Vec;
use core::cmp::Ordering;

use proxima_tensor::op::ConstantLiteral;

use super::extra::{normalized_axis, reject};
use super::{FoldState, LowerError, Value, attr_int, bind_folded_leaf, find_attr, folded_array};
use crate::messages::NodeProto;

struct Grouping {
    firsts: Vec<usize>,
    inverse: Vec<usize>,
    counts: Vec<usize>,
}

struct AxisSplit {
    outer: usize,
    extent: usize,
    inner: usize,
}

fn compare_slices(left: &[ConstantLiteral], right: &[ConstantLiteral]) -> Ordering {
    left.iter()
        .zip(right)
        .map(|(a, b)| a.partial_cmp(b).unwrap_or_else(|| a.total_cmp(b)))
        .find(|order| order.is_ne())
        .unwrap_or(Ordering::Equal)
}

fn split_at_axis(dims: &[u64], axis: usize) -> AxisSplit {
    let product = |part: &[u64]| part.iter().product::<u64>() as usize;
    AxisSplit {
        outer: product(&dims[..axis]),
        extent: dims[axis] as usize,
        inner: product(&dims[axis + 1..]),
    }
}

fn axis_slices(data: &[ConstantLiteral], split: &AxisSplit) -> Vec<Vec<ConstantLiteral>> {
    let AxisSplit {
        outer,
        extent,
        inner,
    } = *split;
    (0..extent)
        .map(|position| {
            (0..outer)
                .flat_map(|row| {
                    (0..inner).map(move |lane| (row * extent + position) * inner + lane)
                })
                .map(|offset| data[offset])
                .collect()
        })
        .collect()
}

fn equal_runs(slices: &[Vec<ConstantLiteral>]) -> Vec<Vec<usize>> {
    let mut order: Vec<usize> = (0..slices.len()).collect();
    order.sort_by(|left, right| {
        compare_slices(&slices[*left], &slices[*right]).then(left.cmp(right))
    });
    let mut runs: Vec<Vec<usize>> = Vec::new();
    for index in order {
        match runs.last_mut() {
            Some(run) if compare_slices(&slices[run[0]], &slices[index]).is_eq() => run.push(index),
            _ => runs.push(alloc::vec![index]),
        }
    }
    runs
}

fn group_slices(slices: &[Vec<ConstantLiteral>], sorted: bool) -> Grouping {
    let mut runs = equal_runs(slices);
    if !sorted {
        runs.sort_by_key(|run| run[0]);
    }
    let mut inverse = alloc::vec![0; slices.len()];
    for (position, run) in runs.iter().enumerate() {
        for &index in run {
            inverse[index] = position;
        }
    }
    Grouping {
        firsts: runs.iter().map(|run| run[0]).collect(),
        counts: runs.iter().map(Vec::len).collect(),
        inverse,
    }
}

fn unique_values(
    slices: &[Vec<ConstantLiteral>],
    split: &AxisSplit,
    firsts: &[usize],
) -> Vec<ConstantLiteral> {
    let AxisSplit { outer, inner, .. } = *split;
    (0..outer)
        .flat_map(|row| {
            firsts.iter().flat_map(move |&first| {
                slices[first][row * inner..(row + 1) * inner]
                    .iter()
                    .copied()
            })
        })
        .collect()
}

fn as_literals(indices: &[usize]) -> Vec<ConstantLiteral> {
    indices
        .iter()
        .map(|&index| index as ConstantLiteral)
        .collect()
}

pub(super) fn input_constant(
    fold: &FoldState,
    node: &NodeProto<'_>,
) -> Result<(Vec<ConstantLiteral>, Vec<u64>), LowerError> {
    let name = node.input.first().copied().unwrap_or_default();
    let op_type = node.op_type;
    let data = folded_array(fold, name).ok_or_else(|| {
        let reason = alloc::format!(
            "{op_type}'s output shape depends on X's values, so X (input 0) must be a lower-time constant"
        );
        reject(node, reason)
    })?;
    let dims = fold
        .constant_tensor_shapes
        .get(name)
        .cloned()
        .unwrap_or_else(|| alloc::vec![data.len() as u64]);
    if dims.iter().product::<u64>() != data.len() as u64 {
        let reason = alloc::format!(
            "{op_type} X {name:?} has {} elements for shape {dims:?}",
            data.len()
        );
        return Err(reject(node, reason));
    }
    Ok((data, dims))
}

fn unique_axis(node: &NodeProto<'_>, dims: &[u64]) -> Result<(Vec<u64>, usize), LowerError> {
    match find_attr(node, "axis") {
        Some(attribute) => {
            let axis = normalized_axis(node, attribute.i, dims.len())?;
            Ok((dims.to_vec(), axis))
        }
        None => Ok((alloc::vec![dims.iter().product::<u64>()], 0)),
    }
}

type FoldedOutput = (Vec<u64>, Vec<ConstantLiteral>);

fn unique_outputs(fold: &FoldState, node: &NodeProto<'_>) -> Result<[FoldedOutput; 4], LowerError> {
    let (data, dims) = input_constant(fold, node)?;
    let (mut dims, axis) = unique_axis(node, &dims)?;
    let split = split_at_axis(&dims, axis);
    let slices = axis_slices(&data, &split);
    let sorted = attr_int(node, "sorted").is_none_or(|flag| flag != 0);
    let grouping = group_slices(&slices, sorted);
    let unique = alloc::vec![grouping.firsts.len() as u64];
    let length = alloc::vec![slices.len() as u64];
    let values = unique_values(&slices, &split, &grouping.firsts);
    dims[axis] = grouping.firsts.len() as u64;
    Ok([
        (dims, values),
        (unique.clone(), as_literals(&grouping.firsts)),
        (length, as_literals(&grouping.inverse)),
        (unique, as_literals(&grouping.counts)),
    ])
}

/// `Unique(X; axis?, sorted = 1)` with `X` a lower-time constant: slices along `axis` (every
/// element when absent) are compared exactly, ascending when `sorted` and in first-occurrence
/// order otherwise. The outputs are `Y`, the first-occurrence `indices`, the `inverse_indices`
/// into `Y` and the `counts`; an output with an empty name is skipped. An `X` that is not a
/// lower-time constant errors naming that Unique's output shape depends on `X`'s values.
pub(super) fn lower_unique(
    program: &mut Vec<proxima_tensor::Op>,
    values: &mut BTreeMap<alloc::string::String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let outputs = unique_outputs(fold, node)?;
    for (name, (shape, literals)) in node.output.iter().zip(outputs) {
        if name.is_empty() {
            continue;
        }
        let leaf = bind_folded_leaf(program, fold, name, &shape, literals);
        values.insert((*name).into(), Value::leaf(leaf, shape));
    }
    Ok(())
}
