//! `GridSample` in modes nearest, linear and cubic, over any number of spatial axes, built as Resize's form C with
//! runtime taps: the grid is a live input, so each spatial axis computes its tap positions and
//! weights in the program from the grid's own coordinates (unnormalize, the padding transform, the
//! tap weights), the spatial axes merge into one flat position, and each tap is one
//! [`IndexMap::Computed`] read of `X` merged to `[N, C, spatial]`, broadcast over `C` by the
//! index axes it iterates. The taps join with `Multiply` and `Add` as `resize.rs` `fold_taps` does,
//! over runtime weight tensors. The reference is `onnx/reference/ops/op_grid_sample.py`.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use proxima_numeric::DType;
use proxima_tensor::op::ConstantLiteral;
use proxima_tensor::{AxisIndex, IndexMap, IndexPattern, NodeId, Op, ScalarOp, append, projection};

use super::extra::reject;
use super::movement::reshape_axis_runs;
use super::{
    LowerError, Value, as_index, attr_int, attr_str, bind_output, build_elementwise_dtype,
    computed_read, dtype_or_error, exact_integer_limit, identity_pattern, lookup_materialized,
    scalar_broadcast_pattern,
};
use crate::messages::NodeProto;

#[derive(Clone, Copy)]
enum Mode {
    Nearest,
    Linear,
    Cubic,
}

#[derive(Clone, Copy)]
enum Padding {
    Zeros,
    Border,
    Reflection,
}

#[derive(Clone, Copy)]
struct Settings {
    mode: Mode,
    padding: Padding,
    align_corners: bool,
}

#[derive(Clone, Copy)]
struct Axis {
    extent: u64,
    align_corners: bool,
}

impl Axis {
    fn low(self) -> ConstantLiteral {
        if self.align_corners { 0.0 } else { -0.5 }
    }

    fn high(self) -> ConstantLiteral {
        let edge = if self.align_corners { 1.0 } else { 0.5 };
        self.extent as ConstantLiteral - edge
    }

    fn last(self) -> ConstantLiteral {
        self.extent as ConstantLiteral - 1.0
    }
}

struct AxisTap {
    index: NodeId,
    weight: Option<NodeId>,
}

enum Term {
    Node(NodeId),
    Const(ConstantLiteral),
}

impl From<NodeId> for Term {
    fn from(node: NodeId) -> Self {
        Term::Node(node)
    }
}

impl From<ConstantLiteral> for Term {
    fn from(value: ConstantLiteral) -> Self {
        Term::Const(value)
    }
}

// elementwise bodies over the grid's iteration space `[N, out..]`, all in the grid's dtype
struct Chain<'a> {
    program: &'a mut Vec<Op>,
    dtype: DType,
    rank: usize,
}

impl Chain<'_> {
    fn operand(&mut self, term: Term) -> (NodeId, IndexMap) {
        match term {
            Term::Node(node) => (node, IndexMap::Affine(identity_pattern(self.rank))),
            Term::Const(value) => {
                let constant = Op::Constant {
                    dtype: self.dtype,
                    shape: Vec::new(),
                    value,
                };
                let node = append(self.program, constant);
                (node, IndexMap::Affine(scalar_broadcast_pattern(self.rank)))
            }
        }
    }

    fn apply<const COUNT: usize>(&mut self, body: ScalarOp, terms: [Term; COUNT]) -> NodeId {
        let operands = terms.into_iter().map(|term| self.operand(term)).collect();
        build_elementwise_dtype(self.program, self.dtype, body, operands)
    }

    fn unary(&mut self, body: ScalarOp, operand: impl Into<Term>) -> NodeId {
        self.apply(body, [operand.into()])
    }

    fn binary(&mut self, body: ScalarOp, (lhs, rhs): (impl Into<Term>, impl Into<Term>)) -> NodeId {
        self.apply(body, [lhs.into(), rhs.into()])
    }

    fn select(&mut self, condition: NodeId, taken: NodeId, kept: NodeId) -> NodeId {
        let terms = [condition.into(), taken.into(), kept.into()];
        self.apply(ScalarOp::Select, terms)
    }

    fn component(&mut self, grid: NodeId, at: i32) -> NodeId {
        let mut axes = identity_pattern(self.rank).axes;
        axes.push(AxisIndex {
            terms: Default::default(),
            offset: at,
            len: None,
        });
        let pattern = IndexPattern {
            iter_rank: self.rank as u16,
            axes,
        };
        let read = alloc::vec![(grid, IndexMap::Affine(pattern))];
        build_elementwise_dtype(self.program, self.dtype, ScalarOp::Identity, read)
    }
}

fn text_attr<'node>(
    node: &'node NodeProto<'_>,
    (name, default): (&str, &'node str),
) -> Result<&'node str, LowerError> {
    let bytes = attr_str(node, name).filter(|text| !text.is_empty());
    let text = bytes.map_or(Ok(default), core::str::from_utf8);
    text.map_err(|_| reject(node, format!("GridSample {name} is not valid text")))
}

fn settings_of(node: &NodeProto<'_>) -> Result<Settings, LowerError> {
    let mode = match text_attr(node, ("mode", "linear"))? {
        "linear" | "bilinear" => Mode::Linear,
        "nearest" => Mode::Nearest,
        "cubic" | "bicubic" => Mode::Cubic,
        other => {
            let reason = format!("GridSample mode {other:?} is not lowered");
            return Err(reject(node, reason));
        }
    };
    let padding = match text_attr(node, ("padding_mode", "zeros"))? {
        "zeros" => Padding::Zeros,
        "border" => Padding::Border,
        "reflection" => Padding::Reflection,
        other => {
            let reason = format!("GridSample padding_mode {other:?} is not a known value");
            return Err(reject(node, reason));
        }
    };
    let align_corners = attr_int(node, "align_corners").unwrap_or(0) != 0;
    Ok(Settings {
        mode,
        padding,
        align_corners,
    })
}

fn require_shapes(node: &NodeProto<'_>, x: &Value, grid: &Value) -> Result<usize, LowerError> {
    let spatial = x.shape.len().saturating_sub(2);
    let valid = spatial >= 1
        && grid.shape.len() == x.shape.len()
        && grid.shape.last() == Some(&(spatial as u64))
        && grid.shape.first() == x.shape.first();
    if valid {
        return Ok(spatial);
    }
    let reason = format!(
        "GridSample grid {:?} does not fit X {:?}: its last axis must be the spatial rank",
        grid.shape, x.shape
    );
    Err(reject(node, reason))
}

fn require_exact_extent(
    node: &NodeProto<'_>,
    dtype: DType,
    positions: u64,
) -> Result<(), LowerError> {
    match exact_integer_limit(dtype) {
        Some(limit) if positions <= limit => Ok(()),
        limit => {
            let reason = format!(
                "GridSample has {positions} flat positions, above the {limit:?} its grid element type {dtype:?} holds exactly"
            );
            Err(reject(node, reason))
        }
    }
}

fn unnormalize(chain: &mut Chain<'_>, coordinate: NodeId, axis: Axis) -> NodeId {
    let shifted = chain.binary(ScalarOp::Add, (coordinate, 1.0));
    let length = axis.extent as ConstantLiteral;
    if axis.align_corners {
        let half = chain.binary(ScalarOp::Divide, (shifted, 2.0));
        return chain.binary(ScalarOp::Multiply, (half, axis.last()));
    }
    let scaled = chain.binary(ScalarOp::Multiply, (shifted, length));
    let less = chain.binary(ScalarOp::Subtract, (scaled, 1.0));
    chain.binary(ScalarOp::Divide, (less, 2.0))
}

fn clamp(chain: &mut Chain<'_>, position: NodeId, axis: Axis) -> NodeId {
    let floored = chain.binary(ScalarOp::Maximum, (position, 0.0));
    chain.binary(ScalarOp::Minimum, (floored, axis.last()))
}

fn reflect(
    chain: &mut Chain<'_>,
    value: NodeId,
    (low, high): (ConstantLiteral, ConstantLiteral),
) -> NodeId {
    let below = chain.binary(ScalarOp::Greater, (low, value));
    let above = chain.binary(ScalarOp::Greater, (value, high));
    let down = chain.binary(ScalarOp::Subtract, (low, value));
    let up = chain.binary(ScalarOp::Subtract, (value, high));
    let distance = chain.select(below, down, up);
    let turns = chain.binary(ScalarOp::Divide, (distance, high - low));
    let turns = chain.unary(ScalarOp::Floor, turns);
    let spent = chain.binary(ScalarOp::Multiply, (turns, high - low));
    let rest = chain.binary(ScalarOp::Subtract, (distance, spent));
    let pairs = chain.binary(ScalarOp::Divide, (turns, 2.0));
    let pairs = chain.unary(ScalarOp::Floor, pairs);
    let twice = chain.binary(ScalarOp::Multiply, (pairs, 2.0));
    let parity = chain.binary(ScalarOp::Subtract, (turns, twice));
    let even = chain.binary(ScalarOp::Equal, (parity, 0.0));
    let from_low = chain.binary(ScalarOp::Add, (rest, low));
    let from_high = chain.binary(ScalarOp::Subtract, (high, rest));
    let near_low = chain.select(even, from_low, from_high);
    let near_high = chain.select(even, from_high, from_low);
    let inside = chain.select(above, near_high, value);
    chain.select(below, near_low, inside)
}

// the reference moves a coordinate only when it lies outside [low, high]
fn coordinate(chain: &mut Chain<'_>, value: NodeId, axis: Axis, padding: Padding) -> NodeId {
    match padding {
        Padding::Zeros => value,
        Padding::Reflection => reflect(chain, value, (axis.low(), axis.high())),
        Padding::Border => {
            let clamped = clamp(chain, value, axis);
            let below = chain.binary(ScalarOp::Greater, (axis.low(), value));
            let above = chain.binary(ScalarOp::Greater, (value, axis.high()));
            let kept = chain.select(above, clamped, value);
            chain.select(below, clamped, kept)
        }
    }
}

// the tap's read index and, for zeros padding, the in-bounds 1/0 weight
fn locate(
    chain: &mut Chain<'_>,
    position: NodeId,
    axis: Axis,
    padding: Padding,
) -> (NodeId, Option<NodeId>) {
    match padding {
        Padding::Border => (clamp(chain, position, axis), None),
        Padding::Reflection => {
            let reflected = reflect(chain, position, (axis.low(), axis.high()));
            (chain.unary(ScalarOp::Trunc, reflected), None)
        }
        Padding::Zeros => {
            let after = chain.binary(ScalarOp::Add, (position, 1.0));
            let at_or_after_start = chain.binary(ScalarOp::Greater, (after, 0.0));
            let extent = axis.extent as ConstantLiteral;
            let before_end = chain.binary(ScalarOp::Greater, (extent, position));
            let mask = chain.binary(ScalarOp::Multiply, (at_or_after_start, before_end));
            (clamp(chain, position, axis), Some(mask))
        }
    }
}

fn merge_weights(
    chain: &mut Chain<'_>,
    left: Option<NodeId>,
    right: Option<NodeId>,
) -> Option<NodeId> {
    match (left, right) {
        (Some(first), Some(second)) => Some(chain.binary(ScalarOp::Multiply, (first, second))),
        (first, second) => first.or(second),
    }
}

fn tap_at(
    chain: &mut Chain<'_>,
    position: NodeId,
    (axis, padding): (Axis, Padding),
    weight: Option<NodeId>,
) -> AxisTap {
    let (index, mask) = locate(chain, position, axis, padding);
    let weight = merge_weights(chain, weight, mask);
    AxisTap { index, weight }
}

fn two_tap_weights(chain: &mut Chain<'_>, fraction: NodeId) -> Vec<NodeId> {
    let rest = chain.binary(ScalarOp::Subtract, (1.0, fraction));
    alloc::vec![rest, fraction]
}

// Horner steps: ((c0 * t + c1) * t + c2) * t + c3, the reference's cubic convolution (alpha = -0.75)
fn horner(chain: &mut Chain<'_>, at: NodeId, coefficients: [ConstantLiteral; 4]) -> NodeId {
    let [leading, rest @ ..] = coefficients;
    let start = chain.binary(ScalarOp::Multiply, (at, leading));
    let first = chain.binary(ScalarOp::Add, (start, rest[0]));
    let second = chain.binary(ScalarOp::Multiply, (first, at));
    let third = chain.binary(ScalarOp::Add, (second, rest[1]));
    let fourth = chain.binary(ScalarOp::Multiply, (third, at));
    chain.binary(ScalarOp::Add, (fourth, rest[2]))
}

// the outer taps, at distance 1 + f and 2 - f from the sample
fn outer_cubic(chain: &mut Chain<'_>, distance: NodeId) -> NodeId {
    horner(chain, distance, [-0.75, 3.75, -6.0, 3.0])
}

// the inner taps, at distance f and 1 - f: ((a + 2) t - (a + 3)) t t + 1
fn inner_cubic(chain: &mut Chain<'_>, distance: NodeId) -> NodeId {
    horner(chain, distance, [1.25, -2.25, 0.0, 1.0])
}

fn four_tap_weights(chain: &mut Chain<'_>, fraction: NodeId) -> Vec<NodeId> {
    let before = chain.binary(ScalarOp::Add, (fraction, 1.0));
    let rest = chain.binary(ScalarOp::Subtract, (1.0, fraction));
    let after = chain.binary(ScalarOp::Subtract, (2.0, fraction));
    alloc::vec![
        outer_cubic(chain, before),
        inner_cubic(chain, fraction),
        inner_cubic(chain, rest),
        outer_cubic(chain, after),
    ]
}

fn axis_taps(
    chain: &mut Chain<'_>,
    component: NodeId,
    axis: Axis,
    settings: Settings,
) -> Vec<AxisTap> {
    let located = unnormalize(chain, component, axis);
    let style = (axis, settings.padding);
    if matches!(settings.mode, Mode::Nearest) {
        let nearest = chain.unary(ScalarOp::RoundEven, located);
        let moved = coordinate(chain, nearest, axis, settings.padding);
        return alloc::vec![tap_at(chain, moved, style, None)];
    }
    let moved = coordinate(chain, located, axis, settings.padding);
    let base = chain.unary(ScalarOp::Floor, moved);
    let fraction = chain.binary(ScalarOp::Subtract, (moved, base));
    let (offsets, weights) = match settings.mode {
        Mode::Cubic => (
            alloc::vec![-1.0, 0.0, 1.0, 2.0],
            four_tap_weights(chain, fraction),
        ),
        _ => (alloc::vec![0.0, 1.0], two_tap_weights(chain, fraction)),
    };
    let pairs = offsets.into_iter().zip(weights);
    pairs
        .map(|(offset, weight): (ConstantLiteral, NodeId)| {
            let position = chain.binary(ScalarOp::Add, (base, offset));
            tap_at(chain, position, style, Some(weight))
        })
        .collect()
}

// the cartesian product of every axis's taps, flat position = outer * extent + inner
fn combine(chain: &mut Chain<'_>, per_axis: Vec<(Axis, Vec<AxisTap>)>) -> Vec<AxisTap> {
    let mut joined: Vec<AxisTap> = Vec::new();
    for (position, (axis, taps)) in per_axis.into_iter().enumerate() {
        if position == 0 {
            joined = taps;
            continue;
        }
        let mut next = Vec::new();
        for left in &joined {
            for right in &taps {
                let extent = axis.extent as ConstantLiteral;
                let scaled = chain.binary(ScalarOp::Multiply, (left.index, extent));
                let index = chain.binary(ScalarOp::Add, (scaled, right.index));
                let weight = merge_weights(chain, left.weight, right.weight);
                next.push(AxisTap { index, weight });
            }
        }
        joined = next;
    }
    joined
}

fn weighted_read(
    program: &mut Vec<Op>,
    (read, dtype): (NodeId, DType),
    weight: Option<NodeId>,
    kept: &[u16],
) -> NodeId {
    let out_rank = kept.len() + 1;
    let mut operands = alloc::vec![(read, IndexMap::Affine(identity_pattern(out_rank)))];
    let body = match weight {
        Some(weight) => {
            let pattern = projection(out_rank as u16, kept);
            operands.push((weight, IndexMap::Affine(pattern)));
            ScalarOp::Multiply
        }
        None => ScalarOp::Identity,
    };
    build_elementwise_dtype(program, dtype, body, operands)
}

// one Computed read per tap of X merged to [N, C, spatial], weighted over the grid's own axes
fn sample(
    program: &mut Vec<Op>,
    (flat, dtype): (NodeId, DType),
    taps: &[AxisTap],
    spatial: usize,
) -> NodeId {
    let out_rank = 2 + spatial;
    let kept: Vec<u16> = core::iter::once(0).chain(2..out_rank as u16).collect();
    let mut terms: Vec<NodeId> = Vec::with_capacity(taps.len());
    for tap in taps {
        let index = as_index(program, tap.index, 1 + spatial);
        let read = computed_read(program, flat, (3, 2), index, (&kept, spatial));
        terms.push(weighted_read(program, (read, dtype), tap.weight, &kept));
    }
    let pattern = || IndexMap::Affine(identity_pattern(out_rank));
    let mut running = terms.first().copied().unwrap_or(flat);
    for &term in terms.iter().skip(1) {
        let pair = alloc::vec![(running, pattern()), (term, pattern())];
        running = build_elementwise_dtype(program, dtype, ScalarOp::Add, pair);
    }
    running
}

pub(super) fn lower_grid_sample(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let settings = settings_of(node)?;
    let x = lookup_materialized(program, values, node, 0)?;
    let grid = lookup_materialized(program, values, node, 1)?;
    let spatial = require_shapes(node, &x, &grid)?;
    let dtype = dtype_or_error(program, grid.node, node)?;
    let positions: u64 = x.shape[2..].iter().product();
    require_exact_extent(node, dtype, positions)?;
    let merged = [x.shape[0], x.shape[1], positions];
    let flat = reshape_axis_runs(program, node, &x, &merged)?;
    let x_dtype = dtype_or_error(program, x.node, node)?;
    let rank = grid.shape.len() - 1;
    let mut chain = Chain {
        program,
        dtype,
        rank,
    };
    let per_axis: Vec<(Axis, Vec<AxisTap>)> = (0..spatial)
        .map(|at| {
            let align_corners = settings.align_corners;
            let axis = Axis {
                extent: x.shape[2 + at],
                align_corners,
            };
            let component = chain.component(grid.node, (spatial - 1 - at) as i32);
            (axis, axis_taps(&mut chain, component, axis, settings))
        })
        .collect();
    let taps = combine(&mut chain, per_axis);
    let sampled = sample(program, (flat.node, x_dtype), &taps, spatial);
    let mut shape = x.shape[..2].to_vec();
    shape.extend_from_slice(&grid.shape[1..rank]);
    bind_output(values, node, 0, sampled, shape);
    Ok(())
}
