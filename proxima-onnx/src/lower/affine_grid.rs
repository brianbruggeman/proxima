//! `AffineGrid` in two and three dimensions: per spatial axis one [`Op::Iota`]
//! normalized to `[-1, 1]` (`i * step + shift`), then `theta` contracted with
//! the homogeneous base grid as `sum_c theta[n, r, c] * coordinate_c + theta[n,
//! r, d]`. The contraction is a chain of pointwise [`ScalarOp::Multiply`] and
//! [`ScalarOp::Add`] nodes, each over only the iteration axes its operands
//! name, with the bias column read through a fixed-offset axis. No new `Op`
//! and no new [`ScalarOp`]; `size` is a lower-time operand
//! ([`super::CONSTANT_SLOTS`]).

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use proxima_numeric::DType;
use proxima_tensor::op::ConstantLiteral;
use proxima_tensor::{
    AxisIndex, AxisTerm, Extent, IndexMap, IndexPattern, NodeId, Op, ScalarOp, append,
};

use super::extra::{bind_value, constant_operand, reject};
use super::{
    FoldState, LowerError, Value, attr_int, build_elementwise_dtype, constant_scalar_of,
    dtype_or_error, lookup_materialized, plain_value,
};
use crate::messages::NodeProto;

enum Read {
    Iter(u16),
    Fixed(i32),
}

struct Operand {
    node: NodeId,
    reads: Vec<Read>,
}

fn position(space: &[u16], axis: u16) -> u16 {
    space
        .iter()
        .position(|&candidate| candidate == axis)
        .map_or(0, |found| found as u16)
}

fn axis_index(read: &Read, space: &[u16]) -> AxisIndex {
    let (terms, offset) = match read {
        Read::Iter(axis) => (
            core::iter::once(AxisTerm::projection(position(space, *axis))).collect(),
            0,
        ),
        Read::Fixed(offset) => (core::iter::empty().collect(), *offset),
    };
    AxisIndex {
        terms,
        offset,
        len: None,
    }
}

fn pattern(operand: &Operand, space: &[u16]) -> IndexPattern {
    IndexPattern {
        iter_rank: space.len() as u16,
        axes: operand
            .reads
            .iter()
            .map(|read| axis_index(read, space))
            .collect(),
    }
}

fn combine(
    program: &mut Vec<Op>,
    dtype: DType,
    body: ScalarOp,
    (lhs, rhs): (&Operand, &Operand),
) -> Operand {
    let mut space: Vec<u16> = lhs
        .reads
        .iter()
        .chain(&rhs.reads)
        .filter_map(|read| match read {
            Read::Iter(axis) => Some(*axis),
            Read::Fixed(_) => None,
        })
        .collect();
    space.sort_unstable();
    space.dedup();
    let operands = alloc::vec![
        (lhs.node, IndexMap::Affine(pattern(lhs, &space))),
        (rhs.node, IndexMap::Affine(pattern(rhs, &space))),
    ];
    let node = build_elementwise_dtype(program, dtype, body, operands);
    let reads = space.into_iter().map(Read::Iter).collect();
    Operand { node, reads }
}

fn constant(program: &mut Vec<Op>, dtype: DType, value: ConstantLiteral) -> Operand {
    Operand {
        node: constant_scalar_of(program, dtype, value),
        reads: Vec::new(),
    }
}

fn coordinate(
    program: &mut Vec<Op>,
    dtype: DType,
    (extent, axis): (u64, u16),
    align_corners: bool,
) -> Operand {
    let (step, shift) = if align_corners {
        (2.0 / (extent - 1) as ConstantLiteral, -1.0)
    } else {
        let step = 2.0 / extent as ConstantLiteral;
        (step, step / 2.0 - 1.0)
    };
    let extent = Extent::Static(extent as u32);
    let node = append(program, Op::Iota { dtype, extent });
    let index = Operand {
        node,
        reads: alloc::vec![Read::Iter(axis)],
    };
    let step = constant(program, dtype, step);
    let scaled = combine(program, dtype, ScalarOp::Multiply, (&index, &step));
    let shift = constant(program, dtype, shift);
    combine(program, dtype, ScalarOp::Add, (&scaled, &shift))
}

fn spatial_extents(
    node: &NodeProto<'_>,
    theta: &Value,
    size: &[i64],
    align_corners: bool,
) -> Result<Vec<u64>, LowerError> {
    let dims = match theta.shape.as_slice() {
        &[batch, rows, columns] if (2..=3).contains(&rows) && columns == rows + 1 => {
            Some((batch, rows as usize))
        }
        _ => None,
    };
    let spatial: Vec<u64> = size.iter().skip(2).map(|&extent| extent as u64).collect();
    let floor = if align_corners { 2 } else { 1 };
    match dims {
        Some((batch, rows))
            if size.len() == rows + 2
                && size[0] as u64 == batch
                && spatial.iter().all(|&extent| extent >= floor) =>
        {
            Ok(spatial)
        }
        _ => Err(reject(
            node,
            format!(
                "AffineGrid needs theta [N, d, d+1] with d 2 or 3, a size [N, C, spatial x d] \
                 matching it and spatial extents of at least {floor}; got theta {:?}, size {size:?}",
                theta.shape
            ),
        )),
    }
}

fn theta_read(theta: &Value, rank: usize, column: usize) -> Operand {
    Operand {
        node: theta.node,
        reads: alloc::vec![
            Read::Iter(0),
            Read::Iter(rank as u16 + 1),
            Read::Fixed(column as i32)
        ],
    }
}

pub(super) fn lower_affine_grid(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let theta = lookup_materialized(program, values, node, 0)?;
    let dtype = dtype_or_error(program, theta.node, node)?;
    let size = constant_operand(node, fold, 1)?;
    let align_corners = attr_int(node, "align_corners").unwrap_or(0) != 0;
    let spatial = spatial_extents(node, &theta, &size, align_corners)?;
    let rank = spatial.len();
    let mut total = theta_read(&theta, rank, rank);
    for column in 0..rank {
        let axis = (rank - column) as u16;
        let along = coordinate(
            program,
            dtype,
            (spatial[rank - 1 - column], axis),
            align_corners,
        );
        let weight = theta_read(&theta, rank, column);
        let term = combine(program, dtype, ScalarOp::Multiply, (&weight, &along));
        total = combine(program, dtype, ScalarOp::Add, (&term, &total));
    }
    let shape = [theta.shape[0]]
        .into_iter()
        .chain(spatial)
        .chain([rank as u64])
        .collect();
    bind_value(values, node, plain_value(total.node, shape));
    Ok(())
}
