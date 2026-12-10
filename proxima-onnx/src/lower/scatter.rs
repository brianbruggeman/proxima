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
use proxima_tensor::{AxisIndex, IndexMap, Keep, NodeId, Op, Reduce, ReduceInit, ScalarOp, append};

use super::extra::{normalized_axis, reject};
use super::{
    LowerError, Value, as_index, attr_int, attr_str, bind_output, build_elementwise_dtype,
    dtype_or_error, gather_index_operand, identity_pattern, lookup_materialized, single_term_axis,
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
