//! `Det`: Gaussian elimination with partial pivoting, unrolled over the static
//! matrix extent `n`. Each step finds the pivot row as the first row holding
//! the largest magnitude of the column (a masked [`ScalarOp::Maximum`]
//! [`Op::Reduce`], then a [`ScalarOp::Minimum`] one over the tied row
//! indices, the composition `lower_hardmax` uses), swaps it into place through
//! [`ScalarOp::Select`], flips the sign when the row moved, and subtracts the
//! multiples of the pivot row below it. A zero pivot divides by one, so a
//! singular matrix gives zero, never NaN. Leading axes are batch axes. No new
//! `Op` and no new [`ScalarOp`]; every reduce goes through `build_reduce`.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use proxima_numeric::DType;
use proxima_tensor::op::ConstantLiteral;
use proxima_tensor::{Extent, IndexMap, NodeId, Op, ReduceInit, ScalarOp, append, projection};

use super::extra::{bind_value, reject};
use super::{
    LowerError, Value, build_elementwise_dtype, build_reduce, constant_scalar_of, dtype_or_error,
    identity_pattern, lookup_materialized, plain_value,
};
use crate::messages::NodeProto;

struct Frame {
    dtype: DType,
    batch: u16,
    extent: u16,
    rows: NodeId,
    cols: NodeId,
}

impl Frame {
    fn new(program: &mut Vec<Op>, dtype: DType, batch: u16, extent: u16) -> Self {
        let mut iota = || {
            append(
                program,
                Op::Iota {
                    dtype,
                    extent: Extent::Static(u32::from(extent)),
                },
            )
        };
        let rows = iota();
        let cols = iota();
        Self {
            dtype,
            batch,
            extent,
            rows,
            cols,
        }
    }

    fn full(&self) -> u16 {
        self.batch + 2
    }

    fn row(&self) -> u16 {
        self.batch
    }

    fn col(&self) -> u16 {
        self.batch + 1
    }

    fn lead(&self) -> Vec<u16> {
        (0..self.batch).collect()
    }

    fn lead_then(&self, axis: u16) -> Vec<u16> {
        let mut axes = self.lead();
        axes.push(axis);
        axes
    }

    fn everywhere(&self) -> Vec<u16> {
        (0..self.full()).collect()
    }

    fn num(&self, program: &mut Vec<Op>, value: ConstantLiteral) -> NodeId {
        constant_scalar_of(program, self.dtype, value)
    }

    fn ew(
        &self,
        program: &mut Vec<Op>,
        (space, body): (u16, ScalarOp),
        operands: &[(NodeId, &[u16])],
    ) -> NodeId {
        let reads = operands
            .iter()
            .map(|(node, axes)| (*node, IndexMap::Affine(projection(space, axes))))
            .collect();
        build_elementwise_dtype(program, self.dtype, body, reads)
    }

    fn sum_to(&self, program: &mut Vec<Op>, operand: NodeId, kept: &[u16]) -> NodeId {
        self.reduce(program, (ScalarOp::Add, ReduceInit::Zero), operand, kept)
    }

    fn reduce(
        &self,
        program: &mut Vec<Op>,
        (body, init): (ScalarOp, ReduceInit),
        operand: NodeId,
        kept: &[u16],
    ) -> NodeId {
        let space = self.full();
        let in_map = identity_pattern(usize::from(space));
        build_reduce(
            program,
            body,
            init,
            operand,
            in_map,
            projection(space, kept),
            None,
        )
    }

    fn column_is(&self, program: &mut Vec<Op>, at: ConstantLiteral) -> NodeId {
        let target = self.num(program, at);
        let read: [(NodeId, &[u16]); 2] = [(self.cols, &[0]), (target, &[])];
        self.ew(program, (1, ScalarOp::Equal), &read)
    }

    fn rows_after(&self, program: &mut Vec<Op>, threshold: ConstantLiteral) -> NodeId {
        let target = self.num(program, threshold);
        let read: [(NodeId, &[u16]); 2] = [(self.rows, &[0]), (target, &[])];
        self.ew(program, (1, ScalarOp::Greater), &read)
    }

    fn picks_row_k(&self, program: &mut Vec<Op>, at: ConstantLiteral) -> NodeId {
        let target = self.num(program, at);
        let read: [(NodeId, &[u16]); 2] = [(self.rows, &[0]), (target, &[])];
        self.ew(program, (1, ScalarOp::Equal), &read)
    }

    fn picks_row_p(&self, program: &mut Vec<Op>, pivot_row: NodeId) -> NodeId {
        let lead = self.lead();
        let read: [(NodeId, &[u16]); 2] = [(self.rows, &[self.batch]), (pivot_row, &lead)];
        self.ew(program, (self.batch + 1, ScalarOp::Equal), &read)
    }

    fn cell(&self, program: &mut Vec<Op>, (row_mask, col_mask): (NodeId, NodeId)) -> NodeId {
        let read: [(NodeId, &[u16]); 2] = [(row_mask, &[0]), (col_mask, &[1])];
        self.ew(program, (2, ScalarOp::Multiply), &read)
    }

    fn pivot_scores(&self, program: &mut Vec<Op>, matrix: NodeId, at: ConstantLiteral) -> NodeId {
        let (space, all) = (self.full(), self.everywhere());
        let negated = self.ew(program, (space, ScalarOp::Negate), &[(matrix, &all)]);
        let magnitude = self.ew(
            program,
            (space, ScalarOp::Maximum),
            &[(matrix, &all), (negated, &all)],
        );
        let below = self.rows_after(program, at - 1.0);
        let onto = self.column_is(program, at);
        let admit = self.cell(program, (below, onto));
        let floor = self.num(program, -1.0);
        let cell_axes = [self.row(), self.col()];
        let picked: [(NodeId, &[u16]); 3] = [(admit, &cell_axes), (magnitude, &all), (floor, &[])];
        self.ew(program, (space, ScalarOp::Select), &picked)
    }

    fn pivot_index(&self, program: &mut Vec<Op>, matrix: NodeId, at: ConstantLiteral) -> NodeId {
        let (space, all, lead) = (self.full(), self.everywhere(), self.lead());
        let scores = self.pivot_scores(program, matrix, at);
        let max = (ScalarOp::Maximum, ReduceInit::NegativeInfinity);
        let top = self.reduce(program, max, scores, &lead);
        let tied_read: [(NodeId, &[u16]); 2] = [(scores, &all), (top, &lead)];
        let tied = self.ew(program, (space, ScalarOp::Equal), &tied_read);
        let beyond = self.num(program, ConstantLiteral::from(self.extent));
        let first_read: [(NodeId, &[u16]); 3] =
            [(tied, &all), (self.rows, &[self.row()]), (beyond, &[])];
        let candidates = self.ew(program, (space, ScalarOp::Select), &first_read);
        let min = (ScalarOp::Minimum, ReduceInit::PositiveInfinity);
        self.reduce(program, min, candidates, &lead)
    }

    fn fetch_row(&self, program: &mut Vec<Op>, matrix: NodeId, picker: (NodeId, &[u16])) -> NodeId {
        let (space, all) = (self.full(), self.everywhere());
        let zero = self.num(program, 0.0);
        let read: [(NodeId, &[u16]); 3] = [picker, (matrix, &all), (zero, &[])];
        let masked = self.ew(program, (space, ScalarOp::Select), &read);
        self.sum_to(program, masked, &self.lead_then(self.col()))
    }

    fn swap_rows(
        &self,
        program: &mut Vec<Op>,
        (matrix, at, pivot_row): (NodeId, ConstantLiteral, NodeId),
    ) -> (NodeId, NodeId) {
        let (space, all, along) = (self.full(), self.everywhere(), self.lead_then(self.col()));
        let (sel_k, sel_p) = (
            self.picks_row_k(program, at),
            self.picks_row_p(program, pivot_row),
        );
        let (at_k, at_p) = ([self.row()], self.lead_then(self.row()));
        let row_k = self.fetch_row(program, matrix, (sel_k, &at_k));
        let row_p = self.fetch_row(program, matrix, (sel_p, &at_p));
        let inner: [(NodeId, &[u16]); 3] = [(sel_p, &at_p), (row_k, &along), (matrix, &all)];
        let moved = self.ew(program, (space, ScalarOp::Select), &inner);
        let outer: [(NodeId, &[u16]); 3] = [(sel_k, &at_k), (row_p, &along), (moved, &all)];
        (self.ew(program, (space, ScalarOp::Select), &outer), row_p)
    }

    fn pivot_value(&self, program: &mut Vec<Op>, swapped: NodeId, at: ConstantLiteral) -> NodeId {
        let (space, all) = (self.full(), self.everywhere());
        let (sel_k, onto) = (self.picks_row_k(program, at), self.column_is(program, at));
        let diagonal = self.cell(program, (sel_k, onto));
        let zero = self.num(program, 0.0);
        let cell_axes = [self.row(), self.col()];
        let read: [(NodeId, &[u16]); 3] = [(diagonal, &cell_axes), (swapped, &all), (zero, &[])];
        let masked = self.ew(program, (space, ScalarOp::Select), &read);
        self.sum_to(program, masked, &self.lead())
    }

    fn signed(
        &self,
        program: &mut Vec<Op>,
        (pivot_row, pivot): (NodeId, NodeId),
        at: ConstantLiteral,
    ) -> NodeId {
        let (space, lead) = (self.batch, self.lead());
        let target = self.num(program, at);
        let moved_read: [(NodeId, &[u16]); 2] = [(pivot_row, &lead), (target, &[])];
        let moved = self.ew(program, (space, ScalarOp::Greater), &moved_read);
        let (minus, plus) = (self.num(program, -1.0), self.num(program, 1.0));
        let flip_read: [(NodeId, &[u16]); 3] = [(moved, &lead), (minus, &[]), (plus, &[])];
        let flip = self.ew(program, (space, ScalarOp::Select), &flip_read);
        self.ew(
            program,
            (space, ScalarOp::Multiply),
            &[(pivot, &lead), (flip, &lead)],
        )
    }

    fn multipliers(
        &self,
        program: &mut Vec<Op>,
        (swapped, pivot): (NodeId, NodeId),
        at: ConstantLiteral,
    ) -> NodeId {
        let (all, lead, down) = (self.everywhere(), self.lead(), self.lead_then(self.batch));
        let (onto, zero) = (self.column_is(program, at), self.num(program, 0.0));
        let read: [(NodeId, &[u16]); 3] = [(onto, &[self.col()]), (swapped, &all), (zero, &[])];
        let masked = self.ew(program, (self.full(), ScalarOp::Select), &read);
        let column = self.sum_to(program, masked, &down);
        let safe = self.safe_pivot(program, pivot);
        let ratio_read: [(NodeId, &[u16]); 2] = [(column, &down), (safe, &lead)];
        let ratio = self.ew(program, (self.batch + 1, ScalarOp::Divide), &ratio_read);
        let lower = self.rows_after(program, at);
        let keep: [(NodeId, &[u16]); 3] = [(lower, &[self.batch]), (ratio, &down), (zero, &[])];
        self.ew(program, (self.batch + 1, ScalarOp::Select), &keep)
    }

    fn safe_pivot(&self, program: &mut Vec<Op>, pivot: NodeId) -> NodeId {
        let (lead, zero, one) = (self.lead(), self.num(program, 0.0), self.num(program, 1.0));
        let singular_read: [(NodeId, &[u16]); 2] = [(pivot, &lead), (zero, &[])];
        let singular = self.ew(program, (self.batch, ScalarOp::Equal), &singular_read);
        let safe_read: [(NodeId, &[u16]); 3] = [(singular, &lead), (one, &[]), (pivot, &lead)];
        self.ew(program, (self.batch, ScalarOp::Select), &safe_read)
    }

    fn eliminate(
        &self,
        program: &mut Vec<Op>,
        (swapped, pivot_row, pivot): (NodeId, NodeId, NodeId),
        at: ConstantLiteral,
    ) -> NodeId {
        let (space, all) = (self.full(), self.everywhere());
        let multiplier = self.multipliers(program, (swapped, pivot), at);
        let (along, down) = (self.lead_then(self.col()), self.lead_then(self.row()));
        let update_read: [(NodeId, &[u16]); 2] = [(multiplier, &down), (pivot_row, &along)];
        let update = self.ew(program, (space, ScalarOp::Multiply), &update_read);
        let result: [(NodeId, &[u16]); 2] = [(swapped, &all), (update, &all)];
        self.ew(program, (space, ScalarOp::Subtract), &result)
    }

    fn accumulate(&self, program: &mut Vec<Op>, product: Option<NodeId>, term: NodeId) -> NodeId {
        let Some(running) = product else {
            return term;
        };
        let lead = self.lead();
        let read: [(NodeId, &[u16]); 2] = [(running, &lead), (term, &lead)];
        self.ew(program, (self.batch, ScalarOp::Multiply), &read)
    }

    fn determinant(&self, program: &mut Vec<Op>, matrix: NodeId) -> Option<NodeId> {
        let mut current = matrix;
        let mut product = None;
        for index in 0..self.extent {
            let at = ConstantLiteral::from(index);
            let pivot_row = self.pivot_index(program, current, at);
            let (swapped, row_p) = self.swap_rows(program, (current, at, pivot_row));
            let pivot = self.pivot_value(program, swapped, at);
            let term = self.signed(program, (pivot_row, pivot), at);
            product = Some(self.accumulate(program, product, term));
            if index + 1 < self.extent {
                current = self.eliminate(program, (swapped, row_p, pivot), at);
            }
        }
        product
    }
}

fn square_tail(node: &NodeProto<'_>, shape: &[u64]) -> Result<(u16, u16), LowerError> {
    let [lead @ .., rows, cols] = shape else {
        return Err(reject(
            node,
            format!("Det needs rank 2 or more, got {shape:?}"),
        ));
    };
    let extent = u16::try_from(*rows).ok().filter(|&size| size > 0);
    match extent {
        Some(size) if rows == cols => Ok((lead.len() as u16, size)),
        _ => Err(reject(
            node,
            format!("Det needs square [..., n, n] with n in 1..=65535, got {shape:?}"),
        )),
    }
}

pub(super) fn lower_det(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let input = lookup_materialized(program, values, node, 0)?;
    let dtype = dtype_or_error(program, input.node, node)?;
    let (batch, extent) = square_tail(node, &input.shape)?;
    let frame = Frame::new(program, dtype, batch, extent);
    let id = frame
        .determinant(program, input.node)
        .ok_or_else(|| reject(node, "Det has no pivot to multiply".to_string()))?;
    let shape = input.shape[..usize::from(batch)].to_vec();
    bind_value(values, node, plain_value(id, shape));
    Ok(())
}
