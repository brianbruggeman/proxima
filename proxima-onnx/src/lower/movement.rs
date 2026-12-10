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
    FoldState, LowerError, Value, attr_int, bind_output, lookup, optional_input,
    resolve_constant_array, slice_axis_range,
};
use crate::messages::NodeProto;
use proxima_tensor::Op;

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
