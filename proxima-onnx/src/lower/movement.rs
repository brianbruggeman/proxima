//! `Split`, `Tile`, `GatherElements`, `Pad` and `DepthToSpace`: data-movement
//! ops built from the read-side vocabulary the parent module teaches -- a
//! static [`slice_axis_range`] window or an [`IndexMap::Computed`] gather -- so
//! no new `Op` form or `ScalarOp` is introduced. Sizes, repeats and pads arrive
//! as lower-time constants, the slots `CONSTANT_SLOTS` lists for these ops.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use super::extra::{normalized_axis, reject};
use super::{
    FoldState, LowerError, Value, as_index, attr_int, bind_output, computed_read, dtype_or_error,
    gather_along, gather_index_operand, lookup, lookup_materialized, optional_input,
    resolve_constant_array, slice_axis_range,
};
use crate::messages::NodeProto;
use proxima_numeric::DType;
use proxima_tensor::op::ConstantLiteral;
use proxima_tensor::{Extent, NodeId, Op, append};

fn constant_ints(
    node: &NodeProto<'_>,
    fold: &FoldState,
    index: usize,
    what: &str,
) -> Result<Vec<i64>, LowerError> {
    let name = optional_input(node, index)
        .ok_or_else(|| reject(node, format!("{what} input is missing")))?;
    let (data, values, arrays) = (
        &fold.initializer_data,
        &fold.constant_values,
        &fold.constant_arrays,
    );
    let raw = resolve_constant_array(name, data, values, arrays)
        .ok_or_else(|| reject(node, format!("{what} must be a lower-time constant")))?;
    Ok(raw.iter().map(|&entry| entry as i64).collect())
}

// num_outputs chunks by ceil with a smaller last chunk; no attribute means equal parts, one per output
fn even_sizes(node: &NodeProto<'_>, extent: u64) -> Result<Vec<u64>, LowerError> {
    let declared = attr_int(node, "num_outputs");
    let parts = declared.map_or(node.output.len() as u64, |count| count as u64);
    if parts == 0 || (declared.is_none() && !extent.is_multiple_of(parts)) {
        return Err(reject(
            node,
            format!("Split cannot cut extent {extent} into {parts} equal parts"),
        ));
    }
    let chunk = extent.div_ceil(parts);
    Ok((0..parts)
        .map(|part| chunk.min(extent.saturating_sub(part * chunk)))
        .collect())
}

fn partitions(node: &NodeProto<'_>, sizes: &[u64], extent: u64) -> Result<(), LowerError> {
    let empty_part = extent > 0 && sizes.contains(&0);
    let exact = sizes.iter().sum::<u64>() == extent && !empty_part;
    if exact && sizes.len() == node.output.len() {
        return Ok(());
    }
    let outputs = node.output.len();
    let reason =
        format!("Split sizes {sizes:?} do not partition extent {extent} into {outputs} outputs");
    Err(reject(node, reason))
}

fn split_sizes(
    node: &NodeProto<'_>,
    fold: &FoldState,
    extent: u64,
) -> Result<Vec<u64>, LowerError> {
    let sizes: Vec<u64> = match optional_input(node, 1) {
        Some(_) => constant_ints(node, fold, 1, "Split sizes")?
            .iter()
            .map(|&size| size as u64)
            .collect(),
        None => even_sizes(node, extent)?,
    };
    partitions(node, &sizes, extent)?;
    Ok(sizes)
}

/// `Split(input, split?; axis = 0, num_outputs?)`: each output is one
/// [`slice_axis_range`] window along `axis`. Sizes come from input 1 (a
/// lower-time constant), else `num_outputs` (opset 18: ceil-sized chunks, the
/// last one smaller), else equal parts, one per declared output.
pub(super) fn lower_split(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let input = lookup(values, node, 0)?.clone();
    let axis = normalized_axis(node, attr_int(node, "axis").unwrap_or(0), input.shape.len())?;
    let sizes = split_sizes(node, fold, input.shape[axis])?;
    let mut start = 0;
    for (index, &length) in sizes.iter().enumerate() {
        let part = slice_axis_range(program, &input, axis, start, length);
        bind_output(values, node, index, part.node, part.shape);
        start += length;
    }
    Ok(())
}

fn leaf_name(node: &NodeProto<'_>, tag: &str) -> String {
    let base = node.output.first().copied().unwrap_or(node.name);
    format!("{base}.{tag}")
}

// lower-time source positions bind once as a named initializer leaf in the data's own dtype, then
// retag through as_index: a leaf read only through a Computed index stays inside the index subgraph
fn index_leaf(
    program: &mut Vec<Op>,
    fold: &mut FoldState,
    dtype: DType,
    (name, dims): (String, &[u32]),
    positions: &[u32],
) -> NodeId {
    let shape = dims.iter().map(|&extent| Extent::Static(extent)).collect();
    let input = Op::Input {
        dtype,
        shape,
        name: Some(name.clone()),
    };
    let leaf = append(program, input);
    let lanes = positions
        .iter()
        .map(|&position| position as ConstantLiteral);
    fold.initializers.push((name, lanes.collect()));
    as_index(program, leaf, dims.len())
}

// reads `value` along `axis` at the lower-time source `positions`, bound as one named index leaf
fn gather_positions(
    program: &mut Vec<Op>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
    (value, axis, tag): (&Value, usize, &str),
    positions: &[u32],
) -> Result<Value, LowerError> {
    let length = positions.len();
    let name = leaf_name(node, &format!("{tag}{axis}"));
    let dtype = dtype_or_error(program, value.node, node)?;
    let index = index_leaf(program, fold, dtype, (name, &[length as u32]), positions);
    Ok(gather_along(program, value, axis, index, length as u64))
}

fn tile_axis(
    program: &mut Vec<Op>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
    (value, axis): (&Value, usize),
    count: u32,
) -> Result<Value, LowerError> {
    let extent = value.shape[axis] as u32;
    let positions: Vec<u32> = (0..extent * count).map(|at| at % extent).collect();
    gather_positions(program, fold, node, (value, axis, "tile"), &positions)
}

fn tile_repeats(
    node: &NodeProto<'_>,
    fold: &FoldState,
    shape: &[u64],
) -> Result<Vec<i64>, LowerError> {
    let repeats = constant_ints(node, fold, 1, "Tile repeats")?;
    if repeats.len() == shape.len()
        && repeats.iter().all(|&count| count >= 1)
        && !shape.contains(&0)
    {
        return Ok(repeats);
    }
    Err(reject(
        node,
        format!("Tile repeats {repeats:?} do not fit shape {shape:?}"),
    ))
}

/// `Tile(input, repeats)`: one [`gather_positions`] per repeated axis, reading
/// `i mod extent` through an [`index_leaf`] (`ScalarOp` has no `Mod`), so the
/// work is `extent * repeat` per axis, never a chain of concatenations.
pub(super) fn lower_tile(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let mut tiled = lookup(values, node, 0)?.clone();
    let repeats = tile_repeats(node, fold, &tiled.shape)?;
    for (axis, &count) in repeats.iter().enumerate().filter(|&(_, &count)| count > 1) {
        tiled = tile_axis(program, fold, node, (&tiled, axis), count as u32)?;
    }
    bind_output(values, node, 0, tiled.node, tiled.shape);
    Ok(())
}

fn same_rank(node: &NodeProto<'_>, data: &Value, indices: &Value) -> Result<(), LowerError> {
    if data.shape.len() == indices.shape.len() {
        return Ok(());
    }
    let (found, wanted) = (indices.shape.len(), data.shape.len());
    let reason = format!("GatherElements indices rank {found} differs from data rank {wanted}");
    Err(reject(node, reason))
}

/// `GatherElements(data, indices; axis = 0)`: `out[..j..] = data[..indices[..j..]..]`
/// along `axis`, one full-rank [`computed_read`] whose index map is the
/// identity over `indices`' own shape (the data-dependent sibling of
/// [`gather_along`]). Negative indices wrap by the axis extent through the
/// same [`gather_index_operand`] `Gather` uses.
pub(super) fn lower_gather_elements(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let data = lookup_materialized(program, values, node, 0)?;
    let indices = lookup_materialized(program, values, node, 1)?;
    same_rank(node, &data, &indices)?;
    let rank = data.shape.len();
    let axis = normalized_axis(node, attr_int(node, "axis").unwrap_or(0), rank)?;
    let dtype = dtype_or_error(program, indices.node, node)?;
    let wrapped = gather_index_operand(program, indices.node, dtype, (rank, data.shape[axis]));
    let index = as_index(program, wrapped, rank);
    let every_axis: Vec<u16> = (0..rank as u16).collect();
    let read = computed_read(program, data.node, (rank, axis), index, (&every_axis, 1));
    bind_output(values, node, 0, read, indices.shape);
    Ok(())
}
