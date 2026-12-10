//! `Split`, `Tile`, `GatherElements`, `Pad` and `DepthToSpace`: data-movement
//! ops built from the read-side vocabulary the parent module teaches -- a
//! static [`slice_axis_range`] window or an [`IndexMap::Computed`] gather -- so
//! no new `Op` form or `ScalarOp` is introduced. Sizes, repeats and pads arrive
//! as lower-time constants, the slots `CONSTANT_SLOTS` lists for these ops.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::ops::Range;

use super::extra::{normalized_axis, reject};
use super::{
    FoldState, LowerError, ReshapeSite, Value, as_index, attr_int, attr_ints, attr_str,
    bind_output, build_elementwise, build_elementwise_dtype, computed_read, constant_scalar,
    constant_scalar_value, dtype_or_error, flat_index_tensor, folded_array, gather_along,
    gather_index_operand, identity_pattern, lookup, lookup_materialized, optional_input, pad_axis,
    resolve_constant_array, scalar_broadcast_pattern, scaled_position, single_term_axis,
    slice_axis_range, wrap_negative_indices,
};
use crate::messages::NodeProto;
use proxima_numeric::DType;
use proxima_tensor::op::ConstantLiteral;
use proxima_tensor::{
    AxisIndex, Extent, IndexMap, IndexPattern, NodeId, Op, ScalarOp, append, projection,
};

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
    let exact = sizes.iter().sum::<u64>() == extent;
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

/// `Split` over an input that only exists in the fold state (a `Shape`
/// output, a pinned lower-time input): every output is the matching slice of
/// the flat array, written back to the fold state with its dims and dtype so
/// downstream lower-time readers (`Concat`, `Expand`, `ConstantOfShape`) still
/// see a constant. Returns whether it folded; a live input is left to
/// [`lower_split`].
pub(super) fn fold_split(
    values: &BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<bool, LowerError> {
    let Some(name) = node.input.first().copied() else {
        return Ok(false);
    };
    let Some(array) = folded_array(fold, name).filter(|_| !values.contains_key(name)) else {
        return Ok(false);
    };
    let declared = fold.constant_tensor_shapes.get(name).cloned();
    let dims = declared.unwrap_or_else(|| Vec::from([array.len() as u64]));
    if dims.is_empty() || dims.iter().product::<u64>() != array.len() as u64 {
        return Ok(false);
    }
    let axis = normalized_axis(node, attr_int(node, "axis").unwrap_or(0), dims.len())?;
    let sizes = split_sizes(node, fold, dims[axis])?;
    let dtype = fold.constant_dtypes.get(name).copied();
    let mut start = 0;
    for (output, &length) in node.output.iter().zip(&sizes) {
        let part = slice_flat_axis(&array, (&dims, axis), (start, length));
        let mut part_dims = dims.clone();
        part_dims[axis] = length;
        fold.constant_arrays.insert((*output).to_string(), part);
        fold.constant_tensor_shapes
            .insert((*output).to_string(), part_dims);
        if let Some(dtype) = dtype {
            fold.constant_dtypes.insert((*output).to_string(), dtype);
        }
        start += length;
    }
    Ok(true)
}

fn slice_flat_axis(
    array: &[ConstantLiteral],
    (dims, axis): (&[u64], usize),
    (start, length): (u64, u64),
) -> Vec<ConstantLiteral> {
    let outer = dims[..axis].iter().product::<u64>() as usize;
    let inner = dims[axis + 1..].iter().product::<u64>() as usize;
    let extent = dims[axis] as usize;
    (0..outer)
        .flat_map(|row| {
            let from = (row * extent + start as usize) * inner;
            array[from..from + length as usize * inner].iter().copied()
        })
        .collect()
}

pub(super) fn leaf_name(node: &NodeProto<'_>, tag: &str) -> String {
    let base = node.output.first().copied().unwrap_or(node.name);
    format!("{base}.{tag}")
}

// lower-time source positions bind once as a named initializer leaf in the data's own dtype, then
// retag through as_index: a leaf read only through a Computed index stays inside the index subgraph
pub(super) fn index_leaf(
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
pub(super) fn gather_positions(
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

// like gather_positions, but the index leaf has several dims read at `axes`: the last dim is the new extent of `axis`
fn read_positions(
    program: &mut Vec<Op>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
    (value, axis, tag): (&Value, usize, &str),
    (axes, dims, positions): (&[u16], &[u32], &[u32]),
) -> Result<Value, LowerError> {
    let name = leaf_name(node, &format!("{tag}{axis}"));
    let dtype = dtype_or_error(program, value.node, node)?;
    let index = index_leaf(program, fold, dtype, (name, dims), positions);
    let id = computed_read(
        program,
        value.node,
        (value.shape.len(), axis),
        index,
        (axes, 1),
    );
    let mut shape = value.shape.clone();
    shape[axis] = dims.last().copied().map_or(0, u64::from);
    Ok(Value {
        node: id,
        shape,
        view: None,
        flatten_source: None,
    })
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

// a padded axis with its (begin, end) pads
type AxisPads = (usize, (i64, i64));

#[derive(Clone, Copy, PartialEq)]
enum PadMode {
    Constant,
    Reflect,
    Edge,
    Wrap,
}

fn pad_mode(node: &NodeProto<'_>) -> Result<PadMode, LowerError> {
    match attr_str(node, "mode").unwrap_or(b"constant") {
        b"constant" => Ok(PadMode::Constant),
        b"reflect" => Ok(PadMode::Reflect),
        b"edge" => Ok(PadMode::Edge),
        b"wrap" => Ok(PadMode::Wrap),
        other => {
            let mode = String::from_utf8_lossy(other);
            let reason = format!("Pad mode {mode:?} is not constant, reflect, edge or wrap");
            Err(reject(node, reason))
        }
    }
}

// where the padded position `offset` (relative to the first source element) reads from, for a non-constant mode
fn source_position(mode: PadMode, offset: i64, extent: i64) -> u32 {
    let period = 2 * (extent - 1);
    let source = match mode {
        PadMode::Constant | PadMode::Edge => offset.clamp(0, extent - 1),
        PadMode::Wrap => offset.rem_euclid(extent),
        PadMode::Reflect if period == 0 => 0,
        PadMode::Reflect => {
            let folded = offset.rem_euclid(period);
            folded.min(period - folded)
        }
    };
    source as u32
}

fn crop_to_nothing(node: &NodeProto<'_>, axis: usize, extent: u64) -> LowerError {
    reject(
        node,
        format!("Pad crops axis {axis} of extent {extent} to nothing"),
    )
}

// a negative pad crops the axis before any positive pad is applied
fn crop_axis(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    (value, axis): (Value, usize),
    pair: (i64, i64),
) -> Result<Value, LowerError> {
    let (head, tail) = ((-pair.0).max(0) as u64, (-pair.1).max(0) as u64);
    let extent = value.shape[axis];
    match head + tail {
        0 => Ok(value),
        cut if cut >= extent => Err(crop_to_nothing(node, axis, extent)),
        cut => Ok(slice_axis_range(program, &value, axis, head, extent - cut)),
    }
}

fn gather_pad_axis(
    program: &mut Vec<Op>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
    (value, axis): (&Value, usize),
    (mode, grow): (PadMode, (u64, u64)),
) -> Result<Value, LowerError> {
    let extent = value.shape[axis] as i64;
    let source = |at: i64| source_position(mode, at - grow.0 as i64, extent);
    let positions: Vec<u32> = (0..extent + (grow.0 + grow.1) as i64).map(source).collect();
    gather_positions(program, fold, node, (value, axis, "pad"), &positions)
}

fn pad_axes(node: &NodeProto<'_>, fold: &FoldState, rank: usize) -> Result<Vec<usize>, LowerError> {
    if optional_input(node, 3).is_none() {
        return Ok((0..rank).collect());
    }
    let axes = constant_ints(node, fold, 3, "Pad axes")?;
    axes.iter()
        .map(|&axis| normalized_axis(node, axis, rank))
        .collect()
}

fn pad_pairs(
    node: &NodeProto<'_>,
    fold: &FoldState,
    shape: &[u64],
) -> Result<Vec<AxisPads>, LowerError> {
    let pads = constant_ints(node, fold, 1, "Pad pads")?;
    let axes = pad_axes(node, fold, shape.len())?;
    if pads.len() != 2 * axes.len() || shape.contains(&0) {
        let reason = format!("Pad pads {pads:?} do not fit axes {axes:?} of shape {shape:?}");
        return Err(reject(node, reason));
    }
    let pair = |(slot, &axis): (usize, &usize)| (axis, (pads[slot], pads[axes.len() + slot]));
    Ok(axes.iter().enumerate().map(pair).collect())
}

fn pad_fill(node: &NodeProto<'_>, fold: &FoldState) -> Result<ConstantLiteral, LowerError> {
    let Some(name) = optional_input(node, 2) else {
        return Ok(0.0);
    };
    constant_scalar_value(name, &fold.initializer_data, &fold.constant_values).ok_or_else(|| {
        reject(
            node,
            "Pad constant_value must be a lower-time constant".into(),
        )
    })
}

fn constant_pad(
    program: &mut Vec<Op>,
    fold: &FoldState,
    node: &NodeProto<'_>,
    (value, axis): (&Value, usize),
    grow: (u64, u64),
) -> Result<Value, LowerError> {
    let fill = pad_fill(node, fold)?;
    Ok(pad_axis(program, value, axis, grow.0, grow.1, fill))
}

fn pad_one(
    program: &mut Vec<Op>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
    (value, axis, mode): (Value, usize, PadMode),
    pair: (i64, i64),
) -> Result<Value, LowerError> {
    let cropped = crop_axis(program, node, (value, axis), pair)?;
    let grow = (pair.0.max(0) as u64, pair.1.max(0) as u64);
    match mode {
        _ if grow == (0, 0) => Ok(cropped),
        PadMode::Constant => constant_pad(program, fold, node, (&cropped, axis), grow),
        _ => gather_pad_axis(program, fold, node, (&cropped, axis), (mode, grow)),
    }
}

/// `Pad(data, pads, constant_value?, axes?; mode = "constant")`: per padded
/// axis, a negative pad first crops with [`slice_axis_range`]; a positive
/// constant pad is [`pad_axis`]; reflect, edge and wrap read the source
/// through [`gather_along`] over an [`index_leaf`] of source positions.
pub(super) fn lower_pad(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let mut padded = lookup(values, node, 0)?.clone();
    let mode = pad_mode(node)?;
    for (axis, pair) in pad_pairs(node, fold, &padded.shape)? {
        padded = pad_one(program, fold, node, (padded, axis, mode), pair)?;
    }
    bind_output(values, node, 0, padded.node, padded.shape);
    Ok(())
}

// the pad pair that centres `extent` on `target`: a crop (negative) or a grow, the odd element going to the tail
fn centering_pair(extent: u64, target: i64) -> (i64, i64) {
    let diff = target - extent as i64;
    let head = diff.abs() / 2;
    let tail = diff.abs() - head;
    if diff < 0 {
        (-head, -tail)
    } else {
        (head, tail)
    }
}

fn crop_pad_axes(
    node: &NodeProto<'_>,
    rank: usize,
    count: usize,
) -> Result<Vec<usize>, LowerError> {
    let Some(axes) = attr_ints(node, "axes") else {
        return Ok((0..rank).collect());
    };
    let named = axes.iter().map(|&axis| normalized_axis(node, axis, rank));
    let axes: Vec<usize> = named.collect::<Result<_, _>>()?;
    match axes.len() == count {
        true => Ok(axes),
        false => Err(reject(
            node,
            format!("CenterCropPad axes {axes:?} do not match {count} target extents"),
        )),
    }
}

/// `CenterCropPad(data, shape; axes)`: per named axis, a centred crop when the
/// target is smaller and a centred zero pad when it is larger. Each axis is
/// one [`pad_one`] with the pair from [`centering_pair`], so the crop is
/// [`slice_axis_range`] and the pad is [`pad_axis`], exactly as `Pad` does;
/// `shape` is read at lower time. The odd element of a centring goes to the
/// tail, as the ONNX reference does.
pub(super) fn lower_centercroppad(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let mut centred = lookup(values, node, 0)?.clone();
    let targets = constant_ints(node, fold, 1, "CenterCropPad shape")?;
    let axes = crop_pad_axes(node, centred.shape.len(), targets.len())?;
    for (&axis, &target) in axes.iter().zip(&targets) {
        let pair = centering_pair(centred.shape[axis], target);
        centred = pad_one(
            program,
            fold,
            node,
            (centred, axis, PadMode::Constant),
            pair,
        )?;
    }
    bind_output(values, node, 0, centred.node, centred.shape);
    Ok(())
}

// DCR reads channel slot * channels + c, CRD reads c * block^2 + slot
fn depth_mode(node: &NodeProto<'_>) -> Result<bool, LowerError> {
    match attr_str(node, "mode").unwrap_or(b"DCR") {
        b"DCR" => Ok(false),
        b"CRD" => Ok(true),
        other => {
            let mode = String::from_utf8_lossy(other);
            Err(reject(
                node,
                format!("DepthToSpace mode {mode:?} is not DCR or CRD"),
            ))
        }
    }
}

type BlockFit = fn(&[u64], u64) -> bool;

// a positive blocksize on a rank-4 input where `fits` accepts the size; `needs` names what it must divide
fn block_size(
    node: &NodeProto<'_>,
    input: &Value,
    (needs, fits): (&str, BlockFit),
) -> Result<u32, LowerError> {
    let block = attr_int(node, "blocksize").and_then(|size| u32::try_from(size).ok());
    let accepts = |size: u32| input.shape.len() == 4 && fits(&input.shape, u64::from(size));
    block.filter(|&size| size > 0 && accepts(size)).ok_or_else(|| {
        let (op, shape) = (node.op_type, &input.shape);
        reject(node, format!("{op} needs a positive blocksize dividing the {needs} of a rank-4 input, got shape {shape:?}"))
    })
}

fn depth_block(node: &NodeProto<'_>, input: &Value) -> Result<u32, LowerError> {
    let fits: BlockFit = |shape, size| shape[1].is_multiple_of(size * size);
    block_size(node, input, ("channels", fits))
}

// the source channel for output element (channel, row, column): the block offset (row, column) mod block picks the slot
fn depth_positions((channel_major, block): (bool, u32), dims: [u32; 3]) -> Vec<u32> {
    let [channels, rows, columns] = dims;
    let source = |flat: u32| {
        let (channel, row, column) = (
            flat / (rows * columns),
            flat / columns % rows,
            flat % columns,
        );
        let slot = (row % block) * block + column % block;
        if channel_major {
            channel * block * block + slot
        } else {
            slot * channels + channel
        }
    };
    (0..channels * rows * columns).map(source).collect()
}

fn channel_index(
    program: &mut Vec<Op>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
    wide: &Value,
    form: (bool, u32),
) -> Result<NodeId, LowerError> {
    let channels = (wide.shape[1] as u32) / (form.1 * form.1);
    let dims = [channels, wide.shape[2] as u32, wide.shape[3] as u32];
    let dtype = dtype_or_error(program, wide.node, node)?;
    let name = (leaf_name(node, "channels"), &dims[..]);
    Ok(index_leaf(
        program,
        fold,
        dtype,
        name,
        &depth_positions(form, dims),
    ))
}

// one read over the spatially widened input: a rank-3 index leaf names, per output element, its source channel
fn channel_read(
    program: &mut Vec<Op>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
    wide: &Value,
    form: (bool, u32),
) -> Result<Value, LowerError> {
    let index = channel_index(program, fold, node, wide, form)?;
    let id = computed_read(program, wide.node, (4, 1), index, (&[1, 2, 3], 1));
    let mut shape = wide.shape.clone();
    shape[1] /= u64::from(form.1 * form.1);
    Ok(Value {
        node: id,
        shape,
        view: None,
        flatten_source: None,
    })
}

/// `DepthToSpace(input; blocksize, mode = "DCR")` on NCHW: height and width are
/// each widened by [`gather_positions`] (every position repeated `blocksize`
/// times), then one channel read ([`computed_read`]) picks, per output element,
/// the channel its block slot lives in (`DCR`: slot-major, `CRD`:
/// channel-major). Three reads over [`index_leaf`]s, no reshape or transpose.
pub(super) fn lower_depthtospace(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let input = lookup_materialized(program, values, node, 0)?;
    let (block, channel_major) = (depth_block(node, &input)?, depth_mode(node)?);
    let repeated = |extent: u64| (0..extent as u32 * block).map(|at| at / block).collect();
    let tall: Vec<u32> = repeated(input.shape[2]);
    let tall = gather_positions(program, fold, node, (&input, 2, "rows"), &tall)?;
    let wide: Vec<u32> = repeated(input.shape[3]);
    let wide = gather_positions(program, fold, node, (&tall, 3, "columns"), &wide)?;
    let out = channel_read(program, fold, node, &wide, (channel_major, block))?;
    bind_output(values, node, 0, out.node, out.shape);
    Ok(())
}

fn space_block(node: &NodeProto<'_>, input: &Value) -> Result<u32, LowerError> {
    let fits: BlockFit =
        |shape, size| shape[2].is_multiple_of(size) && shape[3].is_multiple_of(size);
    block_size(node, input, ("height and width", fits))
}

/// `SpaceToDepth(input; blocksize)` on NCHW, the inverse of `DepthToSpace`'s
/// DCR form: output channel `(row_offset * block + column_offset) * channels + c`
/// at `(h, w)` reads `input[c, h * block + row_offset, w * block + column_offset]`.
/// Three reads ([`read_positions`]) over [`index_leaf`]s, sharing
/// [`block_size`] with `DepthToSpace`: the channel axis is widened to
/// `channels * block^2`, then rows and columns each pick their strided source
/// per widened channel. No reshape or transpose.
pub(super) fn lower_spacetodepth(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let input = lookup_materialized(program, values, node, 0)?;
    let block = space_block(node, &input)?;
    let [channels, rows, columns] = [1, 2, 3].map(|axis| input.shape[axis] as u32);
    let widened = channels * block * block;
    let (tall, wide) = (rows / block, columns / block);
    let slot = |channel: u32| channel / channels;
    let source: Vec<u32> = (0..widened).map(|channel| channel % channels).collect();
    let deep = read_positions(
        program,
        fold,
        node,
        (&input, 1, "depth"),
        (&[1], &[widened], &source),
    )?;
    let row_of = |at: u32| (at / tall, at % tall);
    let rows_at: Vec<u32> = (0..widened * tall)
        .map(row_of)
        .map(|(channel, row)| row * block + slot(channel) / block)
        .collect();
    let rows_dims = (&[1, 2][..], &[widened, tall][..], &rows_at[..]);
    let tall_read = read_positions(program, fold, node, (&deep, 2, "rows"), rows_dims)?;
    let column_of = |at: u32| (at / wide, at % wide);
    let columns_at: Vec<u32> = (0..widened * wide)
        .map(column_of)
        .map(|(channel, column)| column * block + slot(channel) % block)
        .collect();
    let columns_dims = (&[1, 3][..], &[widened, wide][..], &columns_at[..]);
    let out = read_positions(
        program,
        fold,
        node,
        (&tall_read, 3, "columns"),
        columns_dims,
    )?;
    bind_output(values, node, 0, out.node, out.shape);
    Ok(())
}

// the source step for every (step, batch): the first `lens[batch]` steps mirror, the rest read in place
fn reversed_steps(program: &mut Vec<Op>, lens: (NodeId, DType), steps: u32) -> NodeId {
    let (lens, step_dtype) = lens;
    let step = append(
        program,
        Op::Iota {
            dtype: step_dtype,
            extent: Extent::Static(steps),
        },
    );
    let along_steps = || IndexMap::Affine(projection(2, &[0]));
    let along_batch = || IndexMap::Affine(projection(2, &[1]));
    let everywhere = || IndexMap::Affine(identity_pattern(2));
    let one = constant_scalar(program, 1.0);
    let last = build_elementwise(
        program,
        ScalarOp::Subtract,
        alloc::vec![
            (lens, IndexMap::Affine(identity_pattern(1))),
            (one, IndexMap::Affine(scalar_broadcast_pattern(1))),
        ],
    );
    let within = build_elementwise(
        program,
        ScalarOp::Greater,
        alloc::vec![(lens, along_batch()), (step, along_steps())],
    );
    let mirrored = build_elementwise(
        program,
        ScalarOp::Subtract,
        alloc::vec![(last, along_batch()), (step, along_steps())],
    );
    let chosen = build_elementwise(
        program,
        ScalarOp::Select,
        alloc::vec![
            (within, everywhere()),
            (mirrored, everywhere()),
            (step, along_steps()),
        ],
    );
    as_index(program, chosen, 2)
}

fn reverse_axes(
    node: &NodeProto<'_>,
    input: &Value,
    lens: &Value,
) -> Result<(usize, usize), LowerError> {
    let rank = input.shape.len();
    let time = normalized_axis(node, attr_int(node, "time_axis").unwrap_or(0), rank)?;
    let batch = normalized_axis(node, attr_int(node, "batch_axis").unwrap_or(1), rank)?;
    if time != batch && lens.shape == [input.shape[batch]] {
        return Ok((time, batch));
    }
    let (shape, lens_shape) = (&input.shape, &lens.shape);
    let reason = format!(
        "ReverseSequence time axis {time}, batch axis {batch} and sequence_lens {lens_shape:?} do not fit shape {shape:?}"
    );
    Err(reject(node, reason))
}

/// `ReverseSequence(input, sequence_lens; time_axis = 0, batch_axis = 1)`:
/// `out[t, b] = input[t < lens[b] ? lens[b] - 1 - t : t, b]`, one
/// [`computed_read`] along `time_axis` whose index operand is the
/// `Select(lens[b] > t, lens[b] - 1 - t, t)` plane over (time, batch), built
/// from [`Op::Iota`] and `sequence_lens` read as indices. The data-dependent
/// sibling of [`lower_gather_elements`].
pub(super) fn lower_reversesequence(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let input = lookup_materialized(program, values, node, 0)?;
    let lens = lookup_materialized(program, values, node, 1)?;
    let (time, batch) = reverse_axes(node, &input, &lens)?;
    let step_dtype = dtype_or_error(program, input.node, node)?;
    let index = reversed_steps(program, (lens.node, step_dtype), input.shape[time] as u32);
    let axes = [time as u16, batch as u16];
    let read = computed_read(
        program,
        input.node,
        (input.shape.len(), time),
        index,
        (&axes, 1),
    );
    bind_output(values, node, 0, read, input.shape);
    Ok(())
}

// indices[..., position] as its own tensor over the leading index axes: a fixed offset on the last axis
pub(super) fn index_component(
    program: &mut Vec<Op>,
    indices: &Value,
    dtype: DType,
    position: usize,
) -> NodeId {
    let leading = indices.shape.len() - 1;
    let mut axes: Vec<AxisIndex> = (0..leading as u16).map(single_term_axis).collect();
    axes.push(AxisIndex {
        offset: position as i32,
        ..AxisIndex::default()
    });
    let pattern = IndexPattern {
        iter_rank: leading as u16,
        axes: axes.into_iter().collect(),
    };
    build_elementwise_dtype(
        program,
        dtype,
        ScalarOp::Identity,
        alloc::vec![(indices.node, IndexMap::Affine(pattern))],
    )
}

// batch_dims leading axes shared, a tuple width of at least one that fits the data, indices of rank two or more
fn gather_nd_form(
    node: &NodeProto<'_>,
    data: &Value,
    indices: &Value,
) -> Result<(usize, usize), LowerError> {
    let batch = attr_int(node, "batch_dims").map_or(0, |dims| dims.max(0) as usize);
    let width = indices.shape.last().map_or(0, |&extent| extent as usize);
    let (rank, lead) = (data.shape.len(), indices.shape.len().saturating_sub(1));
    let fits = lead >= 1
        && width >= 1
        && batch <= lead
        && batch + width <= rank
        && data.shape[..batch] == indices.shape[..batch];
    if fits {
        return Ok((batch, width));
    }
    let (data_shape, indices_shape) = (&data.shape, &indices.shape);
    let reason = format!(
        "GatherND batch_dims {batch} does not fit data {data_shape:?} and indices {indices_shape:?} of rank two or more"
    );
    Err(reject(node, reason))
}

/// `GatherND(data, indices; batch_dims = 0)`: each innermost `indices` tuple of
/// width `k` names a slice of `data` after `batch_dims` shared leading axes.
/// One [`computed_read`] per tuple component: the first widens the axis after
/// the batch axes to the index axes, the rest read the next data axis at the
/// same position (width 0 drops it). Components come from
/// [`index_component`] and wrap negatives like [`lower_gather_elements`].
pub(super) fn lower_gathernd(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let data = lookup_materialized(program, values, node, 0)?;
    let indices = lookup_materialized(program, values, node, 1)?;
    let (batch, width) = gather_nd_form(node, &data, &indices)?;
    let dtype = dtype_or_error(program, data.node, node)?;
    let (rank, lead) = (data.shape.len(), indices.shape.len() - 1);
    let over: Vec<u16> = (0..lead as u16).collect();
    let mut current = data.node;
    for position in 0..width {
        let component = index_component(program, &indices, dtype, position);
        let extent = data.shape[batch + position];
        let wrapped = wrap_negative_indices(program, component, dtype, lead, extent);
        let index = as_index(program, wrapped, lead);
        let (source_rank, axis, widen) = match position {
            0 => (rank, batch, lead - batch),
            _ => (rank + lead - batch - position, lead, 0),
        };
        current = computed_read(program, current, (source_rank, axis), index, (&over, widen));
    }
    let mut shape = indices.shape[..lead].to_vec();
    shape.extend_from_slice(&data.shape[batch + width..]);
    bind_output(values, node, 0, current, shape);
    Ok(())
}

/// One group of input axes that becomes one group of output axes: a kept axis
/// (1 to 1), a merge (k to 1) or a split (1 to k). Positions index the shape
/// as it stands when the run is applied, because earlier runs are already in
/// output form and later runs still in input form.
struct AxisRun {
    input: Range<usize>,
    output: Range<usize>,
}

// the run starting at the two cursors ends where the running products of both sides meet
fn axis_run_end(
    input: &[u64],
    output: &[u64],
    (start_input, start_output): (usize, usize),
) -> Option<(usize, usize)> {
    let (mut end_input, mut end_output) = (start_input + 1, start_output + 1);
    let (mut size_input, mut size_output) = (input[start_input], output[start_output]);
    while size_input != size_output {
        if size_input < size_output {
            size_input *= input.get(end_input)?;
            end_input += 1;
        } else {
            size_output *= output.get(end_output)?;
            end_output += 1;
        }
    }
    Some((end_input, end_output))
}

fn partition_axis_runs(input: &[u64], output: &[u64]) -> Option<Vec<AxisRun>> {
    let (mut runs, mut at_input, mut at_output) = (Vec::new(), 0, 0);
    while at_input < input.len() && at_output < output.len() {
        let (end_input, end_output) = axis_run_end(input, output, (at_input, at_output))?;
        runs.push(AxisRun {
            input: at_input..end_input,
            output: at_output..end_output,
        });
        (at_input, at_output) = (end_input, end_output);
    }
    absorb_unit_tail(&mut runs, (&input[at_input..], &output[at_output..])).then_some(runs)
}

// axes left after one side ran out must all be extent 1; they join the last run
fn absorb_unit_tail(runs: &mut [AxisRun], (input, output): (&[u64], &[u64])) -> bool {
    let units = |dims: &[u64]| dims.iter().all(|&extent| extent == 1);
    let (left_input, left_output) = (input.len(), output.len());
    match runs.last_mut() {
        Some(last) if units(input) && units(output) => {
            last.input.end += left_input;
            last.output.end += left_output;
            true
        }
        _ => left_input + left_output == 0,
    }
}

fn unmatched_axes_refusal(node: &NodeProto<'_>, input: &[u64], output: &[u64]) -> LowerError {
    reject(
        node,
        format!(
            "Reshape from {input:?} to {output:?} leaves a unit axis unmatched; every run of axes must merge, split or merge then split"
        ),
    )
}

/// `Reshape` over any sequence of kept, merged and split axis runs, applied
/// to the real (view-free) `input`. A merge run is a chain of
/// [`IndexMap::Computed`] gathers ([`merge_axis_run`]); a split run is one
/// ([`split_axis_run`]). Both read through [`computed_read`], so every backend
/// lowers them like any other gather.
pub(super) fn reshape_axis_runs(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    input: &Value,
    out_shape: &[u64],
) -> Result<Value, LowerError> {
    let refusal = || unmatched_axes_refusal(node, &input.shape, out_shape);
    let runs = partition_axis_runs(&input.shape, out_shape).ok_or_else(refusal)?;
    let start = Value::leaf(input.node, input.shape.clone());
    let site = (node, input.shape.as_slice(), out_shape);
    runs.iter().try_fold(start, |value, run| {
        apply_axis_run(program, site, &value, run)
    })
}

fn apply_axis_run(
    program: &mut Vec<Op>,
    site: ReshapeSite<'_>,
    value: &Value,
    run: &AxisRun,
) -> Result<Value, LowerError> {
    let (_, input, output) = site;
    let at = run.output.start;
    let merged = match run.input.len() {
        1 => value.clone(),
        _ => merge_axis_run(program, site, (value, at), &input[run.input.clone()])?,
    };
    match run.output.len() {
        1 => Ok(merged),
        _ => split_axis_run(program, site, (&merged, at), &output[run.output.clone()]),
    }
}

// `extents` merge into one axis at `axis`: gather the first extent over the merged position, then
// drop each later extent by a gather read at the same merged position
fn merge_axis_run(
    program: &mut Vec<Op>,
    site: ReshapeSite<'_>,
    (value, axis): (&Value, usize),
    extents: &[u64],
) -> Result<Value, LowerError> {
    let total: u64 = extents.iter().product();
    let first = merge_stage_index(program, site, extents, 0)?;
    let merged = gather_along(program, value, axis, first, total);
    (1..extents.len()).try_fold(merged, |current, stage| {
        let index = merge_stage_index(program, site, extents, stage)?;
        Ok(gather_dropping_next_axis(program, &current, axis, index))
    })
}

fn gather_dropping_next_axis(
    program: &mut Vec<Op>,
    value: &Value,
    axis: usize,
    index: NodeId,
) -> Value {
    let source = (value.shape.len(), axis + 1);
    let id = computed_read(program, value.node, source, index, (&[axis as u16], 0));
    let mut shape = value.shape.clone();
    shape.remove(axis + 1);
    Value::leaf(id, shape)
}

// digit `stage` of merged position p over `extents`: floor(p / stride) - extent * floor(p / (stride * extent))
fn merge_stage_index(
    program: &mut Vec<Op>,
    site: ReshapeSite<'_>,
    extents: &[u64],
    stage: usize,
) -> Result<NodeId, LowerError> {
    let total: u64 = extents.iter().product();
    let stride: u64 = extents[stage + 1..].iter().product();
    let position = scaled_position(program, site, &[total], 0)?;
    let quotient = floor_quotient(program, position, stride);
    let digit = if stage == 0 {
        quotient
    } else {
        let carry = floor_quotient(program, position, stride * extents[stage]);
        let scaled = scalar_with_constant(program, ScalarOp::Multiply, carry, extents[stage]);
        let operands = alloc::vec![
            (quotient, IndexMap::Affine(identity_pattern(1))),
            (scaled, IndexMap::Affine(identity_pattern(1)))
        ];
        build_elementwise(program, ScalarOp::Subtract, operands)
    };
    Ok(as_index(program, digit, 1))
}

fn floor_quotient(program: &mut Vec<Op>, position: NodeId, divisor: u64) -> NodeId {
    if divisor == 1 {
        return position;
    }
    let quotient = scalar_with_constant(program, ScalarOp::Divide, position, divisor);
    let read = IndexMap::Affine(identity_pattern(1));
    build_elementwise(program, ScalarOp::Floor, alloc::vec![(quotient, read)])
}

fn scalar_with_constant(
    program: &mut Vec<Op>,
    body: ScalarOp,
    operand: NodeId,
    constant: u64,
) -> NodeId {
    let constant_node = constant_scalar(program, constant as ConstantLiteral);
    let operands = alloc::vec![
        (operand, IndexMap::Affine(identity_pattern(1))),
        (constant_node, IndexMap::Affine(scalar_broadcast_pattern(1)))
    ];
    build_elementwise(program, body, operands)
}

// the axis at `axis` splits into `tail`: one gather reads it through the row-major flat position of
// every cell of `tail`, widening the axis into `tail.len()` output axes
fn split_axis_run(
    program: &mut Vec<Op>,
    site: ReshapeSite<'_>,
    (value, axis): (&Value, usize),
    tail: &[u64],
) -> Result<Value, LowerError> {
    let index = flat_index_tensor(program, site, tail)?;
    let over: Vec<u16> = (axis as u16..(axis + tail.len()) as u16).collect();
    let source = (value.shape.len(), axis);
    let id = computed_read(program, value.node, source, index, (&over, tail.len()));
    let mut shape = value.shape.clone();
    shape.splice(axis..=axis, tail.iter().copied());
    Ok(Value::leaf(id, shape))
}
