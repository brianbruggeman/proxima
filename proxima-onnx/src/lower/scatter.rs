//! `ScatterElements`, `Scatter` and `ScatterND`: every write is one data-dependent
//! [`Op::Reduce`] (an [`IndexMap::scatter`] `out_map`, the same shape
//! [`super::merge_run`] builds), joined with `data` through elementwise bodies.
//!
//! Each op is two scatters over the same index tensor. The written mask scatters a
//! tensor of ones under `Add`, so a cell is nonzero exactly where an update lands.
//! The value scatter uses the reduction's own body and identity (`none` and `add`
//! `Add`/`Zero`, `mul` `Multiply`/`One`, `max` `Maximum`/`NegativeInfinity`, `min`
//! `Minimum`/`PositiveInfinity`). The join then keeps `data` where nothing landed.
//! No new `Op` and no backend code: a backend that cannot render a scatter reduce
//! refuses it by name, as for any other scatter.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use proxima_numeric::DType;
use proxima_tensor::{
    AxisIndex, IndexMap, Keep, NodeId, Op, Reduce, ReduceInit, ScalarOp, append, projection,
};

use super::extra::{normalized_axis, reject};
use super::movement::{index_component, reshape_axis_runs};
use super::{
    LowerError, Value, as_index, attr_int, attr_str, bind_output, build_elementwise_dtype,
    constant_scalar, dtype_or_error, exact_integer_limit, gather_index_operand, identity_pattern,
    lookup_materialized, scalar_broadcast_pattern, single_term_axis, wrap_negative_indices,
};
use crate::messages::NodeProto;

#[derive(Clone, Copy)]
enum Reduction {
    Overwrite,
    Add,
    Multiply,
    Maximum,
    Minimum,
}

impl Reduction {
    fn parse(node: &NodeProto<'_>) -> Result<Self, LowerError> {
        match attr_str(node, "reduction").unwrap_or(b"none") {
            b"none" => Ok(Self::Overwrite),
            b"add" => Ok(Self::Add),
            b"mul" => Ok(Self::Multiply),
            b"max" => Ok(Self::Maximum),
            b"min" => Ok(Self::Minimum),
            other => {
                let name = String::from_utf8_lossy(other);
                let reason = format!(
                    "{} reduction {name:?} is not none, add, mul, max or min",
                    node.op_type
                );
                Err(reject(node, reason))
            }
        }
    }

    fn body(self) -> (ScalarOp, ReduceInit) {
        match self {
            Self::Overwrite | Self::Add => (ScalarOp::Add, ReduceInit::Zero),
            Self::Multiply => (ScalarOp::Multiply, ReduceInit::One),
            Self::Maximum => (ScalarOp::Maximum, ReduceInit::NegativeInfinity),
            Self::Minimum => (ScalarOp::Minimum, ReduceInit::PositiveInfinity),
        }
    }
}

/// What both scatters of one node share: the update element type, the iteration rank
/// (the updates' own rank) and the data-dependent `out_map`.
struct ScatterSite {
    dtype: DType,
    rank: usize,
    updates: NodeId,
    out_map: IndexMap,
}

fn scatter_reduce(
    program: &mut Vec<Op>,
    site: &ScatterSite,
    operand: NodeId,
    (body, init): (ScalarOp, ReduceInit),
) -> NodeId {
    append(
        program,
        Op::Reduce(Reduce {
            dtype: site.dtype,
            body,
            init,
            operand,
            in_map: IndexMap::Affine(identity_pattern(site.rank)),
            out_map: site.out_map.clone(),
            keep: Keep::Reduce,
            name: None,
        }),
    )
}

// one in every cell of `source`'s shape: `source > source` is zero everywhere, even for NaN
fn ones_like(program: &mut Vec<Op>, dtype: DType, source: NodeId, rank: usize) -> NodeId {
    let read = || IndexMap::Affine(identity_pattern(rank));
    let zeros = build_elementwise_dtype(
        program,
        dtype,
        ScalarOp::Greater,
        alloc::vec![(source, read()), (source, read())],
    );
    build_elementwise_dtype(
        program,
        dtype,
        ScalarOp::Equal,
        alloc::vec![(zeros, read()), (zeros, read())],
    )
}

// the written mask, then the reduction's scattered values
fn scatter_pair(
    program: &mut Vec<Op>,
    site: &ScatterSite,
    reduction: Reduction,
) -> (NodeId, NodeId) {
    let ones = ones_like(program, site.dtype, site.updates, site.rank);
    let counted = (ScalarOp::Add, ReduceInit::Zero);
    let mask = scatter_reduce(program, site, ones, counted);
    let scattered = scatter_reduce(program, site, site.updates, reduction.body());
    (mask, scattered)
}

fn combine(
    program: &mut Vec<Op>,
    (dtype, rank): (DType, usize),
    body: ScalarOp,
    (left, right): (NodeId, NodeId),
) -> NodeId {
    let read = || IndexMap::Affine(identity_pattern(rank));
    let operands = alloc::vec![(left, read()), (right, read())];
    build_elementwise_dtype(program, dtype, body, operands)
}

fn select_written(
    program: &mut Vec<Op>,
    (dtype, rank): (DType, usize),
    (mask, written, data): (NodeId, NodeId, NodeId),
) -> NodeId {
    let read = || IndexMap::Affine(identity_pattern(rank));
    let operands = alloc::vec![(mask, read()), (written, read()), (data, read())];
    build_elementwise_dtype(program, dtype, ScalarOp::Select, operands)
}

// `data` with the scattered values folded in, over data's own shape
fn join(
    program: &mut Vec<Op>,
    shape: (DType, usize),
    reduction: Reduction,
    (data, scattered, mask): (NodeId, NodeId, NodeId),
) -> NodeId {
    let pair = (data, scattered);
    match reduction {
        Reduction::Overwrite => select_written(program, shape, (mask, scattered, data)),
        Reduction::Add => combine(program, shape, ScalarOp::Add, pair),
        Reduction::Multiply => combine(program, shape, ScalarOp::Multiply, pair),
        Reduction::Maximum => {
            let folded = combine(program, shape, ScalarOp::Maximum, pair);
            select_written(program, shape, (mask, folded, data))
        }
        Reduction::Minimum => {
            let folded = combine(program, shape, ScalarOp::Minimum, pair);
            select_written(program, shape, (mask, folded, data))
        }
    }
}

fn elements_shape_check(
    node: &NodeProto<'_>,
    (data, indices, updates): (&Value, &Value, &Value),
) -> Result<(), LowerError> {
    if indices.shape == updates.shape && indices.shape.len() == data.shape.len() {
        return Ok(());
    }
    let reason = format!(
        "{} indices shape {:?} must equal updates shape {:?} and match data rank {}",
        node.op_type,
        indices.shape,
        updates.shape,
        data.shape.len()
    );
    Err(reject(node, reason))
}

fn elements_out_map(index: NodeId, rank: usize, (axis, extent): (usize, u64)) -> IndexMap {
    let kept: Vec<(u16, AxisIndex)> = (0..rank as u16)
        .filter(|&other| usize::from(other) != axis)
        .map(|other| (other, single_term_axis(other)))
        .collect();
    let (rank_wide, axis_wide) = (rank as u16, axis as u16);
    IndexMap::scatter(
        index,
        identity_pattern(rank),
        rank_wide,
        &kept,
        axis_wide,
        extent as u32,
    )
}

/// `ScatterElements(data, indices, updates; axis, reduction)` and the opset 9-10
/// `Scatter` (reduction `none`): `data` with `updates[..j..]` folded in at
/// `indices[..j..]` along `axis`. Negative indices wrap by the axis extent through
/// the same [`gather_index_operand`] `GatherElements` uses. Composes
/// [`IndexMap::scatter`] over [`Op::Reduce`], see the module doc.
pub(super) fn lower_scatter_elements(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let data = lookup_materialized(program, values, node, 0)?;
    let indices = lookup_materialized(program, values, node, 1)?;
    let updates = lookup_materialized(program, values, node, 2)?;
    let reduction = Reduction::parse(node)?;
    elements_shape_check(node, (&data, &indices, &updates))?;
    let rank = data.shape.len();
    let axis = normalized_axis(node, attr_int(node, "axis").unwrap_or(0), rank)?;
    let index_dtype = dtype_or_error(program, indices.node, node)?;
    let extent = data.shape[axis];
    let wrapped = gather_index_operand(program, indices.node, index_dtype, (rank, extent));
    let index = as_index(program, wrapped, rank);
    let dtype = dtype_or_error(program, updates.node, node)?;
    let out_map = elements_out_map(index, rank, (axis, extent));
    let site = ScatterSite {
        dtype,
        rank,
        updates: updates.node,
        out_map,
    };
    let (mask, scattered) = scatter_pair(program, &site, reduction);
    let triple = (data.node, scattered, mask);
    let joined = join(program, (dtype, rank), reduction, triple);
    bind_output(values, node, 0, joined, data.shape);
    Ok(())
}

// the tuple width: the last indices axis, between one and data's rank, with updates shaped
// indices.shape[..-1] ++ data.shape[width..]
fn nd_width(
    node: &NodeProto<'_>,
    (data, indices, updates): (&Value, &Value, &Value),
) -> Result<usize, LowerError> {
    let width = indices.shape.last().map_or(0, |&last| last as usize);
    let lead = indices.shape.len().saturating_sub(1);
    let fits = (1..=data.shape.len()).contains(&width);
    let mut expected = indices.shape.get(..lead).unwrap_or_default().to_vec();
    expected.extend_from_slice(data.shape.get(width..).unwrap_or_default());
    if fits && expected == updates.shape {
        return Ok(width);
    }
    let reason = format!(
        "ScatterND data {:?}, indices {:?} and updates {:?} disagree: updates must be indices[..-1] followed by data[width..] with 1 <= width <= data rank",
        data.shape, indices.shape, updates.shape
    );
    Err(reject(node, reason))
}

// a flat position is a float sum: past the element type's exact integers it rounds
fn require_exact_flat(node: &NodeProto<'_>, dtype: DType, extent: u64) -> Result<(), LowerError> {
    match exact_integer_limit(dtype) {
        Some(limit) if extent <= limit => Ok(()),
        Some(limit) => Err(reject(
            node,
            format!(
                "ScatterND flat extent {extent} is above the {limit} its index element type holds exactly"
            ),
        )),
        None => Err(reject(
            node,
            format!("ScatterND index element type {dtype:?} has no exact-integer range"),
        )),
    }
}

// indices[..., position], negatives wrapped, times the row-major stride of that data axis
fn position_term(
    program: &mut Vec<Op>,
    (data, indices): (&Value, &Value),
    dtype: DType,
    (position, width): (usize, usize),
) -> NodeId {
    let lead = indices.shape.len() - 1;
    let component = index_component(program, indices, dtype, position);
    let wrapped = wrap_negative_indices(program, component, dtype, lead, data.shape[position]);
    let stride: u64 = data.shape[position + 1..width].iter().product();
    let factor = constant_scalar(program, stride as _);
    let operands = alloc::vec![
        (wrapped, IndexMap::Affine(identity_pattern(lead))),
        (factor, IndexMap::Affine(scalar_broadcast_pattern(lead))),
    ];
    build_elementwise_dtype(program, dtype, ScalarOp::Multiply, operands)
}

// sum idx[..., i] * stride_i over the indexed leading axes, as an index operand
fn flat_position(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    (data, indices): (&Value, &Value),
    width: usize,
) -> Result<NodeId, LowerError> {
    let dtype = dtype_or_error(program, data.node, node)?;
    let extent: u64 = data.shape[..width].iter().product();
    require_exact_flat(node, dtype, extent)?;
    let lead = indices.shape.len() - 1;
    let terms: Vec<NodeId> = (0..width)
        .map(|position| position_term(program, (data, indices), dtype, (position, width)))
        .collect();
    let total = terms[1..].iter().fold(terms[0], |sum, &next| {
        combine(program, (dtype, lead), ScalarOp::Add, (sum, next))
    });
    Ok(as_index(program, total, lead))
}

// one scatter onto the merged indexed axes: output axis 0, then the trailing slice axes in place
fn nd_out_map(flat: NodeId, (lead, rank): (usize, usize), extent: u64) -> IndexMap {
    let over: Vec<u16> = (0..lead as u16).collect();
    let kept: Vec<(u16, AxisIndex)> = (lead..rank)
        .map(|iteration| {
            let output_axis = (iteration - lead + 1) as u16;
            (output_axis, single_term_axis(iteration as u16))
        })
        .collect();
    let index_map = projection(rank as u16, &over);
    IndexMap::scatter(flat, index_map, rank as u16, &kept, 0, extent as u32)
}

// the flat axis read back as data's own indexed axes
fn split_flat(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    (source, flat_shape): (NodeId, &[u64]),
    data_shape: &[u64],
) -> Result<NodeId, LowerError> {
    let flat = Value::leaf(source, flat_shape.to_vec());
    Ok(reshape_axis_runs(program, node, &flat, data_shape)?.node)
}

/// `ScatterND(data, indices, updates; reduction)`: `indices[..., :]` names a slice of
/// `data` over its leading axes; `updates` folds into that slice. The tuple becomes
/// one flat position (`sum idx[..., i] * stride_i`), one scatter writes the merged
/// axis, and [`reshape_axis_runs`] reads it back as `data`'s own axes before the join.
pub(super) fn lower_scatter_nd(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let data = lookup_materialized(program, values, node, 0)?;
    let indices = lookup_materialized(program, values, node, 1)?;
    let updates = lookup_materialized(program, values, node, 2)?;
    let reduction = Reduction::parse(node)?;
    let width = nd_width(node, (&data, &indices, &updates))?;
    let flat = flat_position(program, node, (&data, &indices), width)?;
    let extent: u64 = data.shape[..width].iter().product();
    let dtype = dtype_or_error(program, updates.node, node)?;
    let lead = indices.shape.len() - 1;
    let rank = updates.shape.len();
    let out_map = nd_out_map(flat, (lead, rank), extent);
    let site = ScatterSite {
        dtype,
        rank,
        updates: updates.node,
        out_map,
    };
    let (mask, scattered) = scatter_pair(program, &site, reduction);
    let mut flat_shape = alloc::vec![extent];
    flat_shape.extend_from_slice(&data.shape[width..]);
    let mask = split_flat(program, node, (mask, &flat_shape), &data.shape)?;
    let scattered = split_flat(program, node, (scattered, &flat_shape), &data.shape)?;
    let triple = (data.node, scattered, mask);
    let joined = join(program, (dtype, data.shape.len()), reduction, triple);
    bind_output(values, node, 0, joined, data.shape);
    Ok(())
}
