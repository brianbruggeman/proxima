//! Shape inference — and, since it must touch every reference to do it, the
//! only structural validation a program gets.
//!
//! A tensor program is not validated on construction the way the old arena
//! was: [`Op`] is just data. [`ShapeTable`] is where "well-formed" is
//! actually checked — backwards references, elementwise arity, the
//! accumulator-widening rule, iteration-axis range, and the affine
//! unification that resolves every extent. An `Op` is fully judged the
//! moment it is pushed.
//!
//! [`ShapeTable`] is also this crate's sans-IO stance made concrete: a
//! tensor program is something that can arrive a step at a time (a
//! partition crossing a wire is a stream of `Op`s; compiling overlaps
//! transport), and `ShapeTable` is the core that judges each step against
//! everything before it, with no I/O of its own. [`infer`] is the batch
//! case, three lines over the stream; `ShapeTable` also implements [`Pipe`]
//! directly (`In = Op`, `Out = (Op, Shapes)`) — the same core, not a
//! second type wrapping it. [`Pipe::call`] takes `&self`, while judging a
//! node is inherently a mutation, so `dtypes`/`shapes` below are
//! `RefCell`s: the interior-mutability idiom
//! `proxima_primitives::pipe::isolate`'s module doc names for runtime-owned
//! `!Send` pipe state, applied to the state that was already here rather
//! than to a wrapper around it.

use alloc::vec;
use alloc::vec::Vec;
use core::cell::RefCell;
use core::future::Future;

use proxima_primitives::pipe::Pipe;
#[cfg(feature = "instrument")]
use proxima_telemetry::counter;

use crate::error::TensorError;
use crate::map::{AxisIndex, IndexMap, IndexPattern};
use crate::op::{Extent, Keep, NodeId, Op, Reduce, ReduceInit, ScalarOp};
use proxima_numeric::DType;

/// The largest integer an f32 can represent exactly — its 24-bit mantissa's
/// width. Gather indices ride in f32 buffers (see `IndexMap::Computed` and
/// `cpu.rs`'s module docs), so a gathered axis wider than this could
/// silently address the wrong row once an index value loses precision.
pub use crate::sized::GATHER_EXTENT_EXACT_FLOAT_LIMIT;

/// Every node's resolved output extents, in `u64` regardless of how the
/// program spelled them (`Extent::Static` or a bound `Extent::Symbolic`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Shapes {
    extents: Vec<Vec<u64>>,
}

impl Shapes {
    /// The resolved output shape of `node`.
    ///
    /// Panics if `node` was never pushed to the [`ShapeTable`] that built
    /// this `Shapes` — every valid `NodeId` a program can produce was, by
    /// the backwards-reference rule, resolved before anything that could
    /// ask for it.
    #[must_use]
    pub fn of(&self, node: NodeId) -> &[u64] {
        &self.extents[node.0 as usize]
    }

    #[must_use]
    pub fn from_extents(extents: Vec<Vec<u64>>) -> Self {
        Self { extents }
    }

    #[must_use]
    pub fn extents(&self) -> &[Vec<u64>] {
        &self.extents
    }

    fn push(&mut self, resolved: Vec<u64>) {
        self.extents.push(resolved);
    }

    /// Appends a fresh row cloned from `existing`'s own resolved shape,
    /// under the assumption `existing`'s row sits at the very next unused
    /// index (`self.extents.len()`) -- the invariant every caller of this
    /// pass must hold. Used by the duplicate-dispatch attribution harness
    /// (`bind::apply_repeat_nodes`, `instrument`-gated): a duplicate
    /// [`BoundOp`](crate::bind::BoundOp) computes the exact same value as
    /// the node it copies, so its resolved output shape is that node's own
    /// shape verbatim -- no re-inference needed, and re-running [`infer`]
    /// over the whole (now longer) program would be the wasteful
    /// alternative this sidesteps.
    #[cfg(feature = "instrument")]
    pub fn push_alias(&mut self, existing: crate::op::NodeId) {
        let row = self.extents[existing.0 as usize].clone();
        self.extents.push(row);
    }

    /// Test-only fixture constructor: one row per entry, in order, so a unit
    /// test can build a [`Shapes`] without running [`infer`] over a real
    /// program.
    #[cfg(test)]
    #[cfg_attr(
        not(feature = "instrument"),
        allow(
            dead_code,
            reason = "only called by bind::repeat_nodes's tests, gated on identity-copy-alias+instrument"
        )
    )]
    pub(crate) fn from_rows(rows: alloc::vec::Vec<alloc::vec::Vec<u64>>) -> Self {
        Self { extents: rows }
    }
}

/// The prefix state of shape inference: every node judged so far.
pub struct ShapeTable {
    symbols: Vec<u64>,
    dtypes: RefCell<Vec<DType>>,
    shapes: RefCell<Shapes>,
}

impl Default for ShapeTable {
    fn default() -> Self {
        Self::new(&[])
    }
}

impl ShapeTable {
    #[must_use]
    pub fn new(symbols: &[u64]) -> Self {
        Self {
            symbols: symbols.to_vec(),
            dtypes: RefCell::new(Vec::new()),
            shapes: RefCell::new(Shapes::default()),
        }
    }

    /// Judge one expression against everything pushed before it.
    pub fn push(&self, expr: &Op) -> Result<(), TensorError> {
        let node = NodeId(self.shapes.borrow().extents.len() as u32);
        let resolved = match expr {
            Op::Input { shape, .. } => resolve_leaf_shape(shape, &self.symbols)?,
            Op::Elementwise { body, operands, .. } => {
                let extents = self.infer_elementwise(node, *body, operands)?;
                self.check_bitcast_width(node, expr.dtype(), *body, operands)?;
                extents
            }
            Op::Reduce(reduce) => self.infer_reduce(node, reduce)?,
            Op::Iota { extent, .. } => {
                resolve_leaf_shape(core::slice::from_ref(extent), &self.symbols)?
            }
            Op::Constant { shape, .. } => resolve_leaf_shape(shape, &self.symbols)?,
        };
        self.dtypes.borrow_mut().push(expr.dtype());
        self.shapes.borrow_mut().push(resolved);
        Ok(())
    }

    /// A snapshot of every shape resolved so far — legal to call mid-stream.
    #[must_use]
    pub fn shapes(&self) -> Shapes {
        self.shapes.borrow().clone()
    }

    #[must_use]
    pub fn finish(self) -> Shapes {
        self.shapes.into_inner()
    }

    fn infer_elementwise(
        &self,
        here: NodeId,
        body: ScalarOp,
        operands: &[(NodeId, IndexMap)],
    ) -> Result<Vec<u64>, TensorError> {
        if operands.is_empty() {
            return Err(TensorError::EmptyElementwise(here));
        }
        if operands.len() != body.arity() {
            return Err(TensorError::ArityMismatch {
                node: here,
                found: operands.len(),
                expected: body.arity(),
            });
        }
        for (operand_node, map) in operands {
            check_backward(here, *operand_node)?;
            check_map(here, map)?;
            self.check_indices_dtype(here, map)?;
            self.check_gather_extent(here, *operand_node, map)?;
            self.check_integer_operand(here, body, *operand_node)?;
        }
        let iter_rank = operands
            .iter()
            .map(|(_, map)| combined_iter_rank(map))
            .max()
            .unwrap_or(0);
        let refs: Vec<(NodeId, &IndexMap)> =
            operands.iter().map(|(node, map)| (*node, map)).collect();
        self.unify_iteration_space(here, iter_rank, &refs)
    }

    fn infer_reduce(&self, here: NodeId, reduce: &Reduce) -> Result<Vec<u64>, TensorError> {
        check_backward(here, reduce.operand)?;
        check_map(here, &reduce.in_map)?;
        check_map(here, &reduce.out_map)?;
        self.check_indices_dtype(here, &reduce.in_map)?;
        self.check_indices_dtype(here, &reduce.out_map)?;
        self.check_gather_extent(here, reduce.operand, &reduce.in_map)?;

        if reduce.body.is_associative() && !reduce.dtype.accumulates_in_place() {
            return Err(TensorError::NarrowAccumulator {
                node: here,
                element: self.dtypes.borrow()[reduce.operand.0 as usize],
                accumulator: reduce.dtype,
            });
        }

        let iter_rank = combined_iter_rank(&reduce.in_map);
        let iter_extents =
            self.unify_iteration_space(here, iter_rank, &[(reduce.operand, &reduce.in_map)])?;

        // A scatter's output *shape* is static even though its *addressing*
        // is not: `scatter_output_shape` reads the destination extent
        // [`IndexMap::scatter_extent`] carries, never anything from `here`'s
        // own (not-yet-resolved) shape. Everything below this is the reason
        // a `Reduce`-wide field for that extent was rejected in favor of
        // reusing `IndexMap::Computed`'s existing (otherwise dead, for a
        // write) `base`-at-`gathered_dim` slot: a `Reduce { .. }` struct
        // literal is built at ~150 call sites across this workspace (`grep
        // -rn 'Reduce {'`, checked against this row's own worktree), every
        // one of which a new required field breaks; `IndexMap::Computed`'s
        // own construction sites number ~56, still real but a third the
        // size, and every one of *those* is already about gather/scatter
        // addressing rather than an unrelated majority paying for a feature
        // they never use — the same blast-radius judgment this file's
        // fused-QKV row (below) already applied to `AxisIndex::len`.
        if reduce.out_map.is_data_dependent() {
            if reduce.keep == Keep::Scan {
                return Err(TensorError::NotLowerable {
                    node: here,
                    reason: "a scatter (data-dependent reduce output) cannot be a Keep::Scan: \
                             each scan step would need the destination it just wrote to read \
                             its own predecessor, which the sequential CPU interpreter does not \
                             order that way",
                });
            }
            if reduce.init == ReduceInit::FirstElement {
                return Err(TensorError::NotLowerable {
                    node: here,
                    reason: "a scatter cannot use ReduceInit::FirstElement: which source element \
                             is \"first\" at a colliding destination depends on iteration order, \
                             not a well-defined identity",
                });
            }
            return scatter_output_shape(here, &reduce.out_map, &iter_extents);
        }

        match reduce.keep {
            Keep::Scan => Ok(iter_extents),
            Keep::Reduce => {
                if reduce.init == ReduceInit::FirstElement
                    && reduces_empty_axis(&reduce.out_map, &iter_extents)
                {
                    return Err(TensorError::NotLowerable {
                        node: here,
                        reason: "ReduceInit::FirstElement over a zero-extent axis: no first \
                                 element exists to seed the result",
                    });
                }
                project_output_shape(here, &reduce.out_map, &iter_extents)
            }
        }
    }

    fn unify_iteration_space(
        &self,
        here: NodeId,
        iter_rank: u16,
        operands: &[(NodeId, &IndexMap)],
    ) -> Result<Vec<u64>, TensorError> {
        let mut resolved: Vec<Option<u64>> = vec![None; iter_rank as usize];
        let refs = flatten_operand_maps(operands);
        let shapes = self.shapes.borrow();

        for entry in &refs {
            let operand_shape = shapes.of(entry.node);
            for (axis_index, axis) in entry.pattern.axes.iter().enumerate() {
                if entry.skip_axis == Some(axis_index as u16) {
                    continue;
                }
                // A declared `len` is the axis's true extent regardless of
                // how the address term is spelled -- single-term, shifted
                // (`i+1@2`), scaled (`2*i@4`), or multi-term (`2*i+p@2`,
                // resolved onto whichever term is the plain, `coeff == 1`
                // one; see `AxisIndex::len_target_axis`). Without `len` this
                // falls back to today's only other extent-defining shape: a
                // pure, unshifted `coeff == 1` projection reading the
                // operand's own on-disk width -- itself just as much an
                // anchor as a declared `len`, so the two are unified into
                // the same `resolved` slot below and disagree the same way.
                let defines = if let Some(len) = &axis.len {
                    let target = axis
                        .len_target_axis()
                        .ok_or(TensorError::AmbiguousLenAxis {
                            node: here,
                            dim: axis_index as u16,
                        })?;
                    Some((target, resolve_extent(len, &self.symbols)?))
                } else if let [term] = axis.terms.as_slice()
                    && term.coeff == 1
                    && axis.offset == 0
                    && let Some(&extent) = operand_shape.get(axis_index)
                {
                    Some((term.axis, extent))
                } else {
                    None
                };
                let Some((target, extent)) = defines else {
                    continue;
                };
                let slot = &mut resolved[target as usize];
                match *slot {
                    None => *slot = Some(extent),
                    Some(existing) if existing == extent => {}
                    Some(existing) => {
                        return Err(TensorError::ExtentMismatch {
                            node: here,
                            dim: target,
                            left: existing,
                            right: extent,
                        });
                    }
                }
            }
        }

        for entry in &refs {
            let operand_shape = shapes.of(entry.node);
            for (axis_index, axis) in entry.pattern.axes.iter().enumerate() {
                if entry.skip_axis == Some(axis_index as u16) {
                    continue;
                }
                let Some(&operand_extent) = operand_shape.get(axis_index) else {
                    continue;
                };
                let split = split_outer_extent(axis, operand_extent, &self.symbols)?;
                if let Some((outer, extent)) = split
                    && resolved[outer as usize].is_none()
                {
                    resolved[outer as usize] = Some(extent);
                }
            }
        }

        let extents: Vec<u64> = resolved
            .into_iter()
            .enumerate()
            .map(|(axis, extent)| {
                extent.ok_or(TensorError::UnconstrainedDim {
                    node: here,
                    dim: axis as u16,
                })
            })
            .collect::<Result<_, _>>()?;

        for entry in &refs {
            let operand_shape = shapes.of(entry.node);
            for (axis_index, axis) in entry.pattern.axes.iter().enumerate() {
                if entry.skip_axis == Some(axis_index as u16) {
                    continue;
                }
                if axis_index >= operand_shape.len() {
                    return Err(TensorError::PatternAxisPastRank {
                        node: here,
                        operand: entry.node,
                        dim: axis_index as u16,
                    });
                }
                // `len` forces this axis through the bounds check below even
                // when its address is an otherwise-pure `coeff == 1`,
                // `offset == 0` projection — it declared its own extent
                // rather than borrowing the operand's on-disk width, so that
                // width still needs validating, exactly like a nonzero
                // offset already does.
                let is_pure_projection = axis.len.is_none()
                    && matches!(axis.terms.as_slice(), [term] if term.coeff == 1)
                    && axis.offset == 0;
                if is_pure_projection {
                    continue;
                }
                let Some(&operand_extent) = operand_shape.get(axis_index) else {
                    return Err(TensorError::IndexOutOfBounds {
                        node: here,
                        dim: axis_index as u16,
                    });
                };
                bounds_check(here, axis_index as u16, axis, &extents, operand_extent)?;
            }
        }

        Ok(extents)
    }

    /// A [`IndexMap::Computed`]'s `indices` must resolve to an integer-like
    /// [`DType`].  Float32 is accepted because the existing graph algebra
    /// carries synthesized route indices in exact f32 values; the gather
    /// boundary converts those values to integer offsets.
    fn check_integer_operand(
        &self,
        here: NodeId,
        body: ScalarOp,
        operand: NodeId,
    ) -> Result<(), TensorError> {
        let dtype = self.dtypes.borrow()[operand.0 as usize];
        if body.requires_integer() && !dtype.is_integer() {
            return Err(TensorError::UnsupportedScalarOp {
                node: here,
                op: body,
                dtype,
            });
        }
        Ok(())
    }

    /// A [`ScalarOp::BitCast`] reads the operand's bytes as the node's own format, so the two
    /// formats must be the same size; the error names both.
    fn check_bitcast_width(
        &self,
        here: NodeId,
        target: DType,
        body: ScalarOp,
        operands: &[(NodeId, IndexMap)],
    ) -> Result<(), TensorError> {
        let Some((operand, _)) = operands.first().filter(|_| body == ScalarOp::BitCast) else {
            return Ok(());
        };
        let from = self.dtypes.borrow()[operand.0 as usize];
        if from.size_bytes() == target.size_bytes() {
            return Ok(());
        }
        Err(TensorError::BitCastWidth {
            node: here,
            from,
            target,
            from_bytes: from.size_bytes(),
            target_bytes: target.size_bytes(),
        })
    }

    fn check_indices_dtype(&self, here: NodeId, map: &IndexMap) -> Result<(), TensorError> {
        if let IndexMap::Computed { indices, .. } = map {
            let dtype = self.dtypes.borrow()[indices.0 as usize];
            if !dtype.is_integer() && dtype != DType::FLOAT32 {
                return Err(TensorError::NonIntegerIndices { node: here, dtype });
            }
        }
        Ok(())
    }

    /// A [`IndexMap::Computed`]'s `gathered_dim` extent, read off `operand`'s
    /// already-resolved shape, must fit the index dtype's exact range: a float
    /// index only to its significand ([`GATHER_EXTENT_EXACT_FLOAT_LIMIT`]), an
    /// integer index to its own range. `check_map` has already confirmed
    /// `gathered_dim` is in range for `operand`'s rank before this runs.
    fn check_gather_extent(
        &self,
        here: NodeId,
        operand: NodeId,
        map: &IndexMap,
    ) -> Result<(), TensorError> {
        let IndexMap::Computed {
            indices,
            gathered_dim,
            ..
        } = map
        else {
            return Ok(());
        };
        let extent = self.shapes.borrow().of(operand)[*gathered_dim as usize];
        let dtype = self.dtypes.borrow()[indices.0 as usize];
        match dtype.is_integer() {
            true if u128::from(extent) > dtype.exact_integer_limit() => {
                Err(TensorError::GatherExtentExceedsIndexRange {
                    node: here,
                    extent,
                    dtype,
                })
            }
            false if extent > GATHER_EXTENT_EXACT_FLOAT_LIMIT => {
                Err(TensorError::GatherExtentExceedsExactFloat { node: here, extent })
            }
            _ => Ok(()),
        }
    }
}

/// `In = Op`, `Out = (Op, Shapes)`: an expression is fully judged the
/// moment [`ShapeTable::push`] resolves it, and the same `Op` is handed
/// back unchanged, paired with a snapshot of every shape known so far. The
/// pair (not `Out = ()` or a bare resolved shape) is what lets a downstream
/// stage ([`crate::bind::BoundOpBuilder`]'s own `Pipe` impl) compose with
/// `.and_then`: op building needs both the `Op` just judged *and* the
/// accumulated [`Shapes`] to build its [`crate::bind::BoundOp`], and `AndThen`
/// requires `Second::In = First::Out`, so both travel together in this one
/// `Out` rather than one of them being reconstructed by a shared handle on
/// the other side.
impl Pipe for ShapeTable {
    type In = Op;
    type Out = (Op, Shapes);
    type Err = TensorError;

    fn call(&self, input: Op) -> impl Future<Output = Result<(Op, Shapes), TensorError>> {
        async move {
            self.push(&input)?;
            let shapes = self.shapes();
            Ok((input, shapes))
        }
    }
}

/// One [`IndexPattern`] reference flattened out of an [`IndexMap`]: `Affine`
/// contributes one, `Computed` contributes two — `index_map` (addressing the
/// `indices` tensor) and `base` (addressing the operand, with `skip_axis`
/// marking the axis the fetch supplies instead of iteration). Unifying and
/// bounds-checking both `Affine` and `Computed` operands is then one loop
/// over this flat list rather than two special cases.
struct MapRef<'a> {
    node: NodeId,
    pattern: &'a IndexPattern,
    skip_axis: Option<u16>,
}

fn flatten_operand_maps<'a>(operands: &[(NodeId, &'a IndexMap)]) -> Vec<MapRef<'a>> {
    let mut refs = Vec::with_capacity(operands.len());
    for (node, map) in operands {
        match map {
            IndexMap::Affine(pattern) => refs.push(MapRef {
                node: *node,
                pattern,
                skip_axis: None,
            }),
            IndexMap::Computed {
                indices,
                index_map,
                base,
                gathered_dim,
            } => {
                refs.push(MapRef {
                    node: *indices,
                    pattern: index_map,
                    skip_axis: None,
                });
                refs.push(MapRef {
                    node: *node,
                    pattern: base,
                    skip_axis: Some(*gathered_dim),
                });
            }
        }
    }
    refs
}

/// The widest iteration rank a map touches: `Affine` only ever names one
/// [`IndexPattern`], but `Computed` names two (`index_map` and `base`), both
/// drawn from the same iteration space, so both must be considered when an
/// iteration space's rank is derived from its operands.
fn combined_iter_rank(map: &IndexMap) -> u16 {
    match map {
        IndexMap::Affine(pattern) => pattern.iter_rank,
        IndexMap::Computed {
            index_map, base, ..
        } => index_map.iter_rank.max(base.iter_rank),
    }
}

fn check_backward(here: NodeId, referenced: NodeId) -> Result<(), TensorError> {
    if referenced.0 == here.0 {
        return Err(TensorError::Cycle(here));
    }
    if referenced.0 > here.0 {
        return Err(TensorError::NodeOutOfRange(here, referenced));
    }
    Ok(())
}

fn check_map(here: NodeId, map: &IndexMap) -> Result<(), TensorError> {
    match map {
        IndexMap::Affine(pattern) => check_pattern_axes(here, pattern),
        IndexMap::Computed {
            indices,
            index_map,
            base,
            gathered_dim,
        } => {
            check_backward(here, *indices)?;
            check_pattern_axes(here, index_map)?;
            check_pattern_axes(here, base)?;
            if *gathered_dim as usize >= base.axes.len() {
                return Err(TensorError::GatheredDimOutOfRange {
                    node: here,
                    dim: *gathered_dim,
                });
            }
            Ok(())
        }
    }
}

fn check_pattern_axes(here: NodeId, pattern: &IndexPattern) -> Result<(), TensorError> {
    for axis in &pattern.axes {
        for term in &axis.terms {
            if term.axis >= pattern.iter_rank {
                return Err(TensorError::IterDimOutOfRange {
                    node: here,
                    dim: term.axis,
                });
            }
        }
    }
    Ok(())
}

/// Whether a reduce output drops an iteration axis of extent 0, so the fold
/// over it has no element at all.
fn reduces_empty_axis(out_map: &IndexMap, iter_extents: &[u64]) -> bool {
    let kept: Vec<u16> = out_map
        .affine()
        .axes
        .iter()
        .flat_map(|axis| axis.terms.iter().map(|term| term.axis))
        .collect();
    iter_extents
        .iter()
        .enumerate()
        .any(|(axis, extent)| *extent == 0 && !kept.contains(&(axis as u16)))
}

fn bounds_check(
    here: NodeId,
    axis_index: u16,
    axis: &AxisIndex,
    extents: &[u64],
    operand_extent: u64,
) -> Result<(), TensorError> {
    // a zero-extent term iterates nothing, so no index is ever read
    if axis
        .terms
        .iter()
        .any(|term| extents[term.axis as usize] == 0)
    {
        return Ok(());
    }
    let mut max_index = i64::from(axis.offset);
    let mut min_index = i64::from(axis.offset);
    for term in &axis.terms {
        let extent = extents[term.axis as usize];
        let max_step = extent.saturating_sub(1) as i64;
        let coeff = i64::from(term.coeff);
        if coeff >= 0 {
            max_index += coeff * max_step;
        } else {
            min_index += coeff * max_step;
        }
    }
    if min_index < 0 || max_index >= operand_extent as i64 {
        return Err(TensorError::IndexOutOfBounds {
            node: here,
            dim: axis_index,
        });
    }
    Ok(())
}

fn project_output_shape(
    here: NodeId,
    out_map: &IndexMap,
    iter_extents: &[u64],
) -> Result<Vec<u64>, TensorError> {
    out_map
        .affine()
        .axes
        .iter()
        .map(|axis| match axis.terms.as_slice() {
            [term] if term.coeff == 1 => Ok(iter_extents[term.axis as usize]),
            _ => Err(TensorError::NotLowerable {
                node: here,
                reason: "reduce output maps must be pure projections in v1",
            }),
        })
        .collect()
}

/// A scatter's output shape: every axis but `gathered_dim` is a pure
/// projection onto an already-resolved iteration axis, exactly like
/// [`project_output_shape`]'s ordinary (affine) case; `gathered_dim` itself
/// reads [`IndexMap::scatter_extent`] instead of `iter_extents`, since that
/// axis's *position* is data-dependent while its *width* is a static number
/// the caller supplied — the whole reason this is shape-inferable at all
/// (`map.rs`'s `IndexMap::Computed` doc has the full convention).
fn scatter_output_shape(
    here: NodeId,
    out_map: &IndexMap,
    iter_extents: &[u64],
) -> Result<Vec<u64>, TensorError> {
    let IndexMap::Computed {
        base, gathered_dim, ..
    } = out_map
    else {
        return Err(TensorError::NotLowerable {
            node: here,
            reason: "scatter_output_shape called on a non-data-dependent out_map",
        });
    };
    let extent = out_map.scatter_extent().ok_or(TensorError::NotLowerable {
        node: here,
        reason: "a scatter out_map's gathered_dim is out of range for its own base pattern",
    })?;
    if extent < 0 {
        return Err(TensorError::NotLowerable {
            node: here,
            reason: "a scatter's destination extent must be non-negative",
        });
    }
    let extent = extent as u64;
    if extent > GATHER_EXTENT_EXACT_FLOAT_LIMIT {
        return Err(TensorError::GatherExtentExceedsExactFloat { node: here, extent });
    }

    base.axes
        .iter()
        .enumerate()
        .map(|(axis_index, axis)| {
            if axis_index as u16 == *gathered_dim {
                return Ok(extent);
            }
            match axis.terms.as_slice() {
                [term] if term.coeff == 1 && axis.offset == 0 => {
                    Ok(iter_extents[term.axis as usize])
                }
                _ => Err(TensorError::NotLowerable {
                    node: here,
                    reason: "a scatter output map's non-scattered axes must be pure projections",
                }),
            }
        })
        .collect()
}

fn resolve_extent(extent: &crate::op::Extent, symbols: &[u64]) -> Result<u64, TensorError> {
    match extent {
        crate::op::Extent::Static(size) => Ok(u64::from(*size)),
        crate::op::Extent::Symbolic(symbol) => symbols
            .get(*symbol as usize)
            .copied()
            .ok_or(TensorError::UnboundSymbol { symbol: *symbol }),
    }
}

/// Size of the outer axis of a tiled split (`AxisIndex::split_outer_axis`):
/// the operand's extent divided by the tile width. `None` when the axis is
/// not a split, the declared `len` is not the tile width, or the operand's
/// extent is not a whole number of tiles.
fn split_outer_extent(
    axis: &AxisIndex,
    operand_extent: u64,
    symbols: &[u64],
) -> Result<Option<(u16, u64)>, TensorError> {
    let (Some((outer, width)), Some(len)) = (axis.split_outer_axis(), axis.len.as_ref()) else {
        return Ok(None);
    };
    let width = u64::from(width.unsigned_abs());
    let whole_tiles =
        resolve_extent(len, symbols)? == width && operand_extent.is_multiple_of(width);
    Ok(whole_tiles.then_some((outer, operand_extent / width)))
}

/// Count a leaf's host elements without building a resolved shape.
///
/// # Errors
/// Reports unbound symbols and products outside the host address space.
pub fn resolve_leaf_elements(
    node: NodeId,
    shape: &[Extent],
    symbols: &[u64],
) -> Result<usize, TensorError> {
    shape.iter().try_fold(1usize, |count, axis| {
        usize::try_from(resolve_extent(axis, symbols)?)
            .ok()
            .and_then(|width| count.checked_mul(width))
            .ok_or(TensorError::HostTensorSizeOverflow { node })
    })
}

/// The extents shape inference gives a leaf (`Op::Input`/`Op::Constant`) at `symbols`.
pub fn resolve_leaf_shape(
    shape: &[crate::op::Extent],
    symbols: &[u64],
) -> Result<Vec<u64>, TensorError> {
    shape
        .iter()
        .map(|extent| resolve_extent(extent, symbols))
        .collect()
}

/// The full iteration-space extents a [`Reduce`] walks, re-derived from an
/// already-resolved [`Shapes`].
///
/// [`ShapeTable`] discards this once it has projected a reduce's *output*
/// shape (smaller than the iteration space for `Keep::Reduce`), but
/// [`bind::bind`](crate::bind::bind) needs the full space back to size its loop.
/// Re-deriving is a handful of lines over data [`ShapeTable`] already proved
/// valid, versus a second parallel store on [`Shapes`] whose only consumer
/// is op building.
///
/// Does not consult [`crate::map::AxisIndex::len`]: no construction site
/// puts a `len`-marked axis on a [`Reduce`]'s `in_map` today (only
/// `Op::Elementwise` operands need the partial-read case `len` exists for),
/// and honoring it here would need `symbols` threaded into a function that
/// re-derives from already-*resolved* [`Shapes`] specifically to avoid that.
/// A `len`-marked axis is rejected with [`TensorError::ReduceLenAxisUnsupported`]
/// rather than silently folded from the operand's own on-disk width, which
/// would be wrong whenever `len` narrows it.
pub(crate) fn fold_iteration_extents(
    node: NodeId,
    reduce: &Reduce,
    shapes: &Shapes,
) -> Result<Vec<u64>, TensorError> {
    let pattern = reduce.in_map.affine();
    let mut resolved = vec![0u64; pattern.iter_rank as usize];
    let operand_shape = shapes.of(reduce.operand);
    for (axis_index, axis) in pattern.axes.iter().enumerate() {
        if axis.len.is_some() {
            return Err(TensorError::ReduceLenAxisUnsupported {
                node,
                dim: axis_index as u16,
            });
        }
        if let [term] = axis.terms.as_slice()
            && term.coeff == 1
        {
            resolved[term.axis as usize] = operand_shape[axis_index];
        }
    }
    Ok(resolved)
}

/// Batch driver: `new` / `push` each expression / `finish`, over the whole
/// program at once.
pub fn infer(program: &[Op], symbols: &[u64]) -> Result<Shapes, TensorError> {
    #[cfg(feature = "instrument")]
    counter!(crate::instrument::SHAPE_INFER_CALLS, 1);
    let inference = ShapeTable::new(symbols);
    for expr in program {
        inference.push(expr)?;
    }
    Ok(inference.finish())
}

/// One symbol's bit, or `0` if the symbol index is past bit 63 — dropped
/// rather than panicking on the shift, since no real program today declares
/// more than a handful (kv-length, new-token-count).
fn extent_symbol_mask(extent: &Extent) -> u64 {
    match extent {
        Extent::Symbolic(symbol) => 1u64.checked_shl(u32::from(*symbol)).unwrap_or(0),
        Extent::Static(_) => 0,
    }
}

/// One [`Extent`] per axis, each folded down to its own symbol bit — a
/// leaf's ([`Op::Input`]/[`Op::Iota`]/[`Op::Constant`]) per-axis mask is
/// exactly its own declared shape, axis for axis.
fn leaf_axis_masks(shape: &[Extent]) -> Vec<u64> {
    shape.iter().map(extent_symbol_mask).collect()
}

/// Which target iteration axis an operand axis DEFINES, and the mask it
/// contributes there — the mask-provenance twin of
/// [`ShapeTable::unify_iteration_space`]'s own "defines" step (that
/// function's `defines` local), reusing the identical two cases so a future
/// change to either cannot silently diverge from the other:
///
/// - a declared [`AxisIndex::len`] names its own target via
///   [`AxisIndex::len_target_axis`] and contributes the `len` [`Extent`]'s
///   OWN symbol (not the operand's — `unify_iteration_space` resolves `len`
///   independently of the operand's on-disk width, so a `len`-marked axis's
///   symbolism must come from `len` itself, never from `operand_axis_masks`).
/// - a pure, unshifted, unit-coefficient single term borrows the operand's
///   own mask at that axis.
///
/// Any other shape (zero terms, multiple terms, a nonzero offset without a
/// declared `len`) does not define a target here — same as
/// `unify_iteration_space`, which leaves it to another operand or the out_map
/// instead.
fn axis_definition_mask(axis: &AxisIndex, operand_axis_mask: u64) -> Option<(u16, u64)> {
    if let Some(len) = &axis.len {
        let target = axis.len_target_axis()?;
        return Some((target, extent_symbol_mask(len)));
    }
    if let [term] = axis.terms.as_slice()
        && term.coeff == 1
        && axis.offset == 0
    {
        return Some((term.axis, operand_axis_mask));
    }
    None
}

/// Folds one flattened operand reference's axes into `target`, the
/// iteration-space mask table being built — the mask-provenance twin of
/// [`ShapeTable::unify_iteration_space`]'s first loop (the one that resolves
/// `resolved[target]`), walking the exact same [`MapRef`] shape
/// [`flatten_operand_maps`] already produces so a `Computed` map's
/// `index_map` (the fetched-indices tensor's own shape) and `base` (the
/// gathered operand, `skip_axis` excluded) both contribute the same way they
/// do to a resolved extent.
fn fold_operand_into_iteration_masks(
    entry: &MapRef<'_>,
    operand_axis_masks: &[u64],
    target: &mut [u64],
    defined: &mut [bool],
) {
    for (axis_index, axis) in entry.pattern.axes.iter().enumerate() {
        if entry.skip_axis == Some(axis_index as u16) {
            continue;
        }
        let operand_axis_mask = operand_axis_masks.get(axis_index).copied().unwrap_or(0);
        if let Some((axis, mask)) = axis_definition_mask(axis, operand_axis_mask) {
            defined[axis as usize] = true;
            target[axis as usize] |= mask;
        }
    }
}

/// The mask-provenance twin of the split fallback in
/// [`ShapeTable::unify_iteration_space`]: a tiled split's outer axis takes the
/// operand axis's mask only where no other operand defined it.
fn fold_split_into_iteration_masks(
    entry: &MapRef<'_>,
    operand_axis_masks: &[u64],
    defined: &[bool],
    target: &mut [u64],
) {
    for (axis_index, axis) in entry.pattern.axes.iter().enumerate() {
        if entry.skip_axis == Some(axis_index as u16) {
            continue;
        }
        if let Some((outer, _)) = axis.split_outer_axis()
            && !defined[outer as usize]
        {
            target[outer as usize] |= operand_axis_masks.get(axis_index).copied().unwrap_or(0);
        }
    }
}

/// One [`Op::Elementwise`]'s per-OUTPUT-axis mask: output rank always equals
/// iteration rank for an elementwise expression
/// ([`ShapeTable::infer_elementwise`] returns `unify_iteration_space`
/// directly), so the iteration-space table this builds IS the output table,
/// no further projection needed — unlike a [`Reduce`], which projects.
fn elementwise_axis_masks(operands: &[(NodeId, IndexMap)], output_masks: &[Vec<u64>]) -> Vec<u64> {
    let iter_rank = operands
        .iter()
        .map(|(_, map)| combined_iter_rank(map))
        .max()
        .unwrap_or(0);
    let mut target = vec![0u64; iter_rank as usize];
    let mut defined = vec![false; iter_rank as usize];
    let refs: Vec<(NodeId, &IndexMap)> = operands.iter().map(|(node, map)| (*node, map)).collect();
    let entries = flatten_operand_maps(&refs);
    for entry in &entries {
        let operand_axis_masks = &output_masks[entry.node.0 as usize];
        fold_operand_into_iteration_masks(entry, operand_axis_masks, &mut target, &mut defined);
    }
    for entry in &entries {
        let operand_axis_masks = &output_masks[entry.node.0 as usize];
        fold_split_into_iteration_masks(entry, operand_axis_masks, &defined, &mut target);
    }
    target
}

/// A [`Reduce`]'s full pre-reduction iteration-space mask, one entry per
/// iteration axis — the mask-provenance twin of [`fold_iteration_extents`],
/// which this mirrors exactly down to the same restriction: only
/// `reduce.in_map.affine()`'s pure, unshifted, unit-coefficient axes
/// contribute (see that function's own doc for why a `len`-marked axis or a
/// data-dependent `in_map`'s `index_map` side is not honored here). This is
/// deliberately WIDER than the reduce's own output mask
/// ([`reduce_output_axis_masks`]) whenever [`Keep::Reduce`] drops an axis —
/// callers needing "does this bound op's iteration space depend on symbol
/// K" (a kernel's loop bound, not its output shape) want this, not the
/// output table.
fn reduce_iteration_axis_masks(reduce: &Reduce, output_masks: &[Vec<u64>]) -> Vec<u64> {
    let pattern = reduce.in_map.affine();
    let operand_axis_masks = &output_masks[reduce.operand.0 as usize];
    let mut resolved = vec![0u64; pattern.iter_rank as usize];
    for (axis_index, axis) in pattern.axes.iter().enumerate() {
        if let [term] = axis.terms.as_slice()
            && term.coeff == 1
        {
            let operand_mask = operand_axis_masks.get(axis_index).copied().unwrap_or(0);
            resolved[term.axis as usize] |= operand_mask;
        }
    }
    resolved
}

/// A [`Reduce`]'s per-OUTPUT-axis mask, projected from its full iteration
/// space the same way [`ShapeTable::infer_reduce`] projects a resolved
/// extent: [`scatter_output_shape`]'s shape for a data-dependent `out_map`,
/// the full iteration space unchanged for [`Keep::Scan`] (a scan drops no
/// axis), or [`project_output_shape`]'s shape for [`Keep::Reduce`] — which is
/// exactly where a reduced axis's mask stops propagating: an axis
/// `out_map` does not name is simply absent from the returned table, not
/// unioned in.
fn reduce_output_axis_masks(reduce: &Reduce, iteration_masks: &[u64]) -> Vec<u64> {
    if let IndexMap::Computed {
        base, gathered_dim, ..
    } = &reduce.out_map
    {
        return base
            .axes
            .iter()
            .enumerate()
            .map(|(axis_index, axis)| {
                if axis_index as u16 == *gathered_dim {
                    return 0;
                }
                match axis.terms.as_slice() {
                    [term] if term.coeff == 1 && axis.offset == 0 => iteration_masks
                        .get(term.axis as usize)
                        .copied()
                        .unwrap_or(0),
                    _ => 0,
                }
            })
            .collect();
    }
    match reduce.keep {
        Keep::Scan => iteration_masks.to_vec(),
        Keep::Reduce => reduce
            .out_map
            .affine()
            .axes
            .iter()
            .map(|axis| match axis.terms.as_slice() {
                [term] if term.coeff == 1 => iteration_masks
                    .get(term.axis as usize)
                    .copied()
                    .unwrap_or(0),
                _ => 0,
            })
            .collect(),
    }
}

/// Which symbols each node's shape depends on, per OUTPUT axis, one
/// `Vec<u64>` per [`NodeId`] in program order — mirrors [`infer`]'s own
/// per-[`Op`] dispatch exactly (same five arms, same operand walk
/// `ShapeTable::infer_elementwise`/`ShapeTable::infer_reduce` use to
/// resolve a shape), but tracks axis-level *provenance* (which symbol, on
/// which axis) instead of a *resolved value*, which is what
/// [`ShapeTable`]/[`Shapes`] deliberately do not keep once a symbol is
/// looked up (see `resolve_extent`).
///
/// Axis-level, not whole-node, is the fix over this function's own earlier
/// shape (a single `u64` per node, unioning every operand's mask
/// unconditionally): that version over-approximated past a [`Keep::Reduce`]
/// fold, because a fold's OUTPUT can drop the very axis a symbol lived on
/// (a softmax/AV reduce over a symbolic kv axis, say) while the whole-node
/// union kept propagating the bit to every downstream consumer regardless.
/// Tracking per output axis and projecting through `reduce_output_axis_masks`
/// the same way `ShapeTable::infer_reduce` itself projects a resolved shape
/// is what lets the dropped axis's bit actually disappear from what
/// downstream ops inherit.
///
/// A plain `Vec<Vec<u64>>` indexed by [`NodeId`] then by axis, mirroring
/// [`Shapes`]'s own `extents: Vec<Vec<u64>>` shape rather than a newtype:
/// `NodeId` is already the "id is index" idiom
/// ([`crate::op::append`]'s own doc), and a caller composes this with
/// ordinary indexing exactly as it would [`Shapes`] itself.
#[must_use]
pub fn symbol_dependency_output_masks(program: &[Op]) -> Vec<Vec<u64>> {
    let mut masks: Vec<Vec<u64>> = Vec::with_capacity(program.len());
    for op in program {
        let resolved = match op {
            Op::Input { shape, .. } | Op::Constant { shape, .. } => leaf_axis_masks(shape),
            Op::Iota { extent, .. } => leaf_axis_masks(core::slice::from_ref(extent)),
            Op::Elementwise { operands, .. } => elementwise_axis_masks(operands, &masks),
            Op::Reduce(reduce) => {
                let iteration_masks = reduce_iteration_axis_masks(reduce, &masks);
                reduce_output_axis_masks(reduce, &iteration_masks)
            }
        };
        masks.push(resolved);
    }
    masks
}

/// One [`Reduce`]'s full pre-reduction iteration-space mask, aggregated —
/// what a caller derives a bound op's loop-bound/refresh dependency from,
/// since [`symbol_dependency_output_masks`] only keeps the narrower,
/// [`Keep::Reduce`]-projected OUTPUT mask once binding is done. `output_masks`
/// is [`symbol_dependency_output_masks`]'s own return value — `reduce.operand`
/// is a backwards reference, so its entry is already resolved by the time any
/// caller has a full table to pass in.
#[must_use]
pub fn symbol_dependency_iteration_mask(reduce: &Reduce, output_masks: &[Vec<u64>]) -> u64 {
    reduce_iteration_axis_masks(reduce, output_masks)
        .into_iter()
        .fold(0, |mask, axis| mask | axis)
}

/// The whole-node aggregate of [`symbol_dependency_output_masks`] — every
/// axis unioned into one bit set per node. Kept as the simple, node-level
/// question ("does this node's shape depend on symbol K at all") for callers
/// that do not need per-axis precision, built from the same axis-precise
/// pass rather than a second, separately-maintained walk.
#[must_use]
pub fn symbol_dependency_masks(program: &[Op]) -> Vec<u64> {
    symbol_dependency_output_masks(program)
        .into_iter()
        .map(|axis_masks| axis_masks.into_iter().fold(0, |mask, axis| mask | axis))
        .collect()
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use crate::map::{self, AxisTerm};
    use crate::op::{Extent, ReduceInit, ScalarOp, append};
    use proxima_numeric::DType;
    use smallvec::SmallVec;

    #[test]
    fn leaf_elements_stream_static_and_symbolic_dimensions() {
        let node = NodeId(7);
        let count = |symbols: &[u64]| {
            resolve_leaf_elements(node, &[Extent::Symbolic(0), Extent::Static(3)], symbols)
        };
        assert_eq!(resolve_leaf_elements(node, &[], &[]).unwrap(), 1);
        assert_eq!(count(&[0]).unwrap(), 0);
        assert_eq!(count(&[5]).unwrap(), 15);
        assert!(matches!(count(&[]), Err(TensorError::UnboundSymbol { symbol: 0 })));
        assert!(matches!(count(&[u64::MAX]), Err(TensorError::HostTensorSizeOverflow { node: NodeId(7) })));
    }

    fn shifted_axis(offset: i32) -> AxisIndex {
        AxisIndex {
            terms: SmallVec::from_slice(&[AxisTerm::projection(0)]),
            offset,
            len: None,
        }
    }

    #[test]
    fn a_slice_at_the_end_of_an_axis_reads_nothing_when_its_extent_is_zero() {
        let empty = bounds_check(NodeId(1), 0, &shifted_axis(5), &[0], 5);
        let one_element = bounds_check(NodeId(1), 0, &shifted_axis(5), &[1], 5);

        assert_eq!(empty, Ok(()));
        assert_eq!(
            one_element,
            Err(TensorError::IndexOutOfBounds {
                node: NodeId(1),
                dim: 0
            }),
            "the extent-1 control still reads past the end"
        );
    }

    fn max_over_axis_one(operand: NodeId, dtype: DType, init: ReduceInit) -> Op {
        Op::Reduce(Reduce {
            dtype,
            body: ScalarOp::Maximum,
            init,
            operand,
            in_map: IndexMap::Affine(map::projection(3, &[0, 1, 2])),
            out_map: IndexMap::Affine(map::projection(3, &[0, 2])),
            keep: Keep::Reduce,
            name: None,
        })
    }

    fn reduce_over_axis_one(extent: u32, init: ReduceInit) -> Result<Shapes, TensorError> {
        let mut program = Vec::new();
        let shape = [Extent::Static(2), Extent::Static(extent), Extent::Static(4)];
        let operand = leaf(&mut program, &shape);
        let dtype = program[operand.0 as usize].dtype();
        append(&mut program, max_over_axis_one(operand, dtype, init));
        infer(&program, &[])
    }

    #[test]
    fn a_first_element_reduce_over_an_empty_axis_is_refused_at_infer() {
        let refused = reduce_over_axis_one(0, ReduceInit::FirstElement);
        let seeded = reduce_over_axis_one(0, ReduceInit::NegativeInfinity);
        let populated = reduce_over_axis_one(3, ReduceInit::FirstElement);

        assert!(matches!(refused, Err(TensorError::NotLowerable { .. })));
        assert!(seeded.is_ok(), "a synthetic identity seeds an empty fold");
        assert!(
            populated.is_ok(),
            "the extent-3 control has a first element"
        );
    }

    fn leaf(program: &mut Vec<Op>, shape: &[Extent]) -> NodeId {
        append(
            program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: shape.to_vec(),
                name: None,
            },
        )
    }

    fn matmul_program() -> (Vec<Op>, NodeId, NodeId) {
        let mut program = Vec::new();
        let lhs = leaf(&mut program, &[Extent::Symbolic(0), Extent::Static(768)]);
        let rhs = leaf(&mut program, &[Extent::Static(768), Extent::Static(3072)]);

        let lhs_map = IndexMap::Affine(map::projection(3, &[0, 2]));
        let rhs_map = IndexMap::Affine(map::projection(3, &[2, 1]));
        let product = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Multiply,
                operands: alloc::vec![(lhs, lhs_map), (rhs, rhs_map)],
                name: None,
            },
        );

        let sum = append(
            &mut program,
            Op::Reduce(Reduce {
                dtype: DType::FLOAT32,
                body: ScalarOp::Add,
                init: ReduceInit::Zero,
                operand: product,
                in_map: IndexMap::Affine(map::projection(3, &[0, 1, 2])),
                out_map: IndexMap::Affine(map::projection(3, &[0, 1])),
                keep: Keep::Reduce,
                name: Some("matmul".into()),
            }),
        );
        (program, product, sum)
    }

    /// `fold_iteration_extents` re-derives from the operand's on-disk
    /// shape and cannot honor a `len` override without the symbol table
    /// (see the function's own doc) — a `len`-marked axis on a reduce's
    /// `in_map` must be rejected, not silently folded from the operand's
    /// wider on-disk width.
    #[test]
    fn fold_iteration_extents_rejects_a_len_marked_axis() {
        let mut program = Vec::new();
        let operand = leaf(&mut program, &[Extent::Static(5)]);
        let in_map = IndexMap::Affine(map::IndexPattern {
            iter_rank: 1,
            axes: alloc::vec![map::AxisIndex {
                terms: core::iter::once(AxisTerm::projection(0)).collect(),
                offset: 0,
                len: Some(Extent::Static(3)),
            }],
        });
        let reduce = Reduce {
            dtype: DType::FLOAT32,
            body: ScalarOp::Add,
            init: ReduceInit::Zero,
            operand,
            in_map,
            out_map: IndexMap::Affine(map::projection(1, &[])),
            keep: Keep::Reduce,
            name: None,
        };
        let node = append(&mut program, Op::Reduce(reduce.clone()));
        let shapes =
            infer(&program, &[]).expect("a len-marked reduce axis still infers an output shape");

        let error = fold_iteration_extents(node, &reduce, &shapes)
            .expect_err("fold_iteration_extents must reject a len-marked axis");
        assert!(
            matches!(error, TensorError::ReduceLenAxisUnsupported { dim: 0, .. }),
            "{error}"
        );
    }

    #[test]
    fn matmul_shape_resolves_a_symbolic_sequence_length() {
        let (program, _product, sum) = matmul_program();
        let shapes = infer(&program, &[512]).expect("matmul infers");
        assert_eq!(shapes.of(sum), &[512, 3072]);
    }

    #[test]
    fn a_leaf_resolves_to_the_extents_inference_gives_it() {
        let input_shape = [Extent::Static(4), Extent::Symbolic(0)];
        let mut program = Vec::new();
        let input_node = leaf(&mut program, &input_shape);

        for symbol_value in [3u64, 7] {
            let symbols = [symbol_value];
            let resolved =
                resolve_leaf_shape(&input_shape, &symbols).expect("leaf extents resolve");
            let inferred = infer(&program, &symbols).expect("program infers");
            assert_eq!(
                resolved.as_slice(),
                inferred.of(input_node),
                "symbol value {symbol_value}"
            );
            assert_eq!(
                resolved.as_slice(),
                &[4, symbol_value],
                "symbol value {symbol_value}"
            );
        }
    }

    #[test]
    fn a_broadcast_bias_add_resolves_the_wider_shape() {
        let mut program = Vec::new();
        let matrix = leaf(&mut program, &[Extent::Static(4), Extent::Static(8)]);
        let bias = leaf(&mut program, &[Extent::Static(8)]);
        let matrix_map = IndexMap::Affine(map::projection(2, &[0, 1]));
        let bias_map = IndexMap::Affine(map::projection(2, &[1]));
        let sum = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Add,
                operands: alloc::vec![(matrix, matrix_map), (bias, bias_map)],
                name: None,
            },
        );

        let shapes = infer(&program, &[]).expect("broadcast add infers");
        assert_eq!(shapes.of(sum), &[4, 8]);
    }

    #[test]
    fn transpose_reads_the_permuted_shape() {
        let mut program = Vec::new();
        let matrix = leaf(&mut program, &[Extent::Static(3), Extent::Static(5)]);
        let transposed_map = IndexMap::Affine(map::projection(2, &[1, 0]));
        let transposed = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Identity,
                operands: alloc::vec![(matrix, transposed_map)],
                name: None,
            },
        );

        let shapes = infer(&program, &[]).expect("transpose infers");
        assert_eq!(shapes.of(transposed), &[5, 3]);
    }

    #[test]
    fn a_conv_window_within_bounds_infers() {
        let mut program = Vec::new();
        let anchor = leaf(&mut program, &[Extent::Static(4), Extent::Static(2)]);
        let signal = leaf(&mut program, &[Extent::Static(8)]);
        let anchor_map = IndexMap::Affine(map::projection(2, &[0, 1]));
        // out[h, r] reads in[h*2 + r], h in 0..4, r in 0..2: max index 3*2+1=7 < 8.
        let window = IndexMap::Affine(map::affine(
            2,
            &[(&[AxisTerm::scaled(0, 2), AxisTerm::scaled(1, 1)], 0)],
        ));
        let touched = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Add,
                operands: alloc::vec![(anchor, anchor_map), (signal, window)],
                name: None,
            },
        );

        let shapes = infer(&program, &[]).expect("windowed access within bounds infers");
        assert_eq!(shapes.of(touched), &[4, 2]);
    }

    #[test]
    fn a_conv_window_that_exceeds_bounds_is_rejected() {
        let mut program = Vec::new();
        let signal = leaf(&mut program, &[Extent::Static(8)]);
        let anchor = leaf(&mut program, &[Extent::Static(4), Extent::Static(2)]);
        let anchor_map = IndexMap::Affine(map::projection(2, &[0, 1]));
        // out[h] reads in[h*2 + r], h in 0..4, r in 0..2: max index 3*2+1=7,
        // but a +2 offset pushes the top read to 9, past the extent of 8.
        let window = IndexMap::Affine(map::affine(
            2,
            &[(&[AxisTerm::scaled(0, 2), AxisTerm::scaled(1, 1)], 2)],
        ));
        append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Add,
                operands: alloc::vec![(anchor, anchor_map), (signal, window)],
                name: None,
            },
        );

        let error = infer(&program, &[]).expect_err("out-of-bounds window is rejected");
        assert!(
            matches!(error, TensorError::IndexOutOfBounds { .. }),
            "{error}"
        );
    }

    #[test]
    fn disagreeing_operand_extents_are_rejected() {
        let mut program = Vec::new();
        let left = leaf(&mut program, &[Extent::Static(4)]);
        let right = leaf(&mut program, &[Extent::Static(5)]);
        let left_map = IndexMap::Affine(map::projection(1, &[0]));
        let right_map = IndexMap::Affine(map::projection(1, &[0]));
        append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Add,
                operands: alloc::vec![(left, left_map), (right, right_map)],
                name: None,
            },
        );

        let error = infer(&program, &[]).expect_err("4 vs 5 disagree");
        assert!(
            matches!(error, TensorError::ExtentMismatch { .. }),
            "{error}"
        );
    }

    /// The RoPE-shaped bug `AxisIndex::len` fixes, standalone: `source` is
    /// read via a plain `i` (offset 0, coefficient 1) but is really only 4
    /// wide of iteration, not its own on-disk width of 8 -- the shape
    /// `RopePairing::SplitHalf`'s former `"i+0*i"` spelling faked by adding a
    /// dead term. With `len` declared instead, `source`'s own width never
    /// competes to define the axis, and `donor`'s independently-correct
    /// extent (4) wins without an `ExtentMismatch` -- the same outcome
    /// `disagreeing_operand_extents_are_rejected` (above) still refuses when
    /// neither side says which one is the true donor.
    #[test]
    fn a_len_marked_axis_narrows_below_the_operands_own_width() {
        let mut program = Vec::new();
        let source = leaf(&mut program, &[Extent::Static(8)]);
        let donor = leaf(&mut program, &[Extent::Static(4)]);

        let source_map = IndexMap::Affine(map::IndexPattern {
            iter_rank: 1,
            axes: alloc::vec![map::AxisIndex {
                terms: alloc::vec![AxisTerm::projection(0)].into_iter().collect(),
                offset: 0,
                len: Some(Extent::Static(4)),
            }],
        });
        let donor_map = IndexMap::Affine(map::projection(1, &[0]));

        let narrowed = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Add,
                operands: alloc::vec![(source, source_map), (donor, donor_map)],
                name: None,
            },
        );

        let shapes =
            infer(&program, &[]).expect("a declared len resolves without an ExtentMismatch");
        assert_eq!(
            shapes.of(narrowed),
            &[4],
            "the declared len (4), not source's own on-disk width (8)"
        );
    }

    fn split_view_program(flat_width: u32, tile: i32, declared_tile: u32) -> (Vec<Op>, NodeId) {
        let mut program = Vec::new();
        let source = leaf(
            &mut program,
            &[Extent::Static(2), Extent::Static(flat_width)],
        );
        let split_map = IndexMap::Affine(map::IndexPattern {
            iter_rank: 3,
            axes: alloc::vec![
                map::AxisIndex {
                    terms: alloc::vec![AxisTerm::projection(0)].into_iter().collect(),
                    offset: 0,
                    len: None,
                },
                map::AxisIndex {
                    terms: alloc::vec![AxisTerm::scaled(1, tile), AxisTerm::scaled(2, 1)]
                        .into_iter()
                        .collect(),
                    offset: 0,
                    len: Some(Extent::Static(declared_tile)),
                },
            ],
        });
        let view = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Identity,
                operands: alloc::vec![(source, split_map)],
                name: None,
            },
        );
        (program, view)
    }

    /// `tile*outer + inner@tile` over a flat axis of `outer * tile` elements
    /// is a reshape `[outer * tile] -> [outer, tile]`: with no other operand
    /// to size `outer`, the operand's extent divided by the tile does.
    #[test]
    fn a_tiled_split_sizes_its_outer_axis_from_the_operand_extent() {
        let (program, view) = split_view_program(35 * 4, 4, 4);

        let shapes = infer(&program, &[]).expect("a whole number of tiles splits");

        assert_eq!(shapes.of(view), &[2, 35, 4]);
    }

    #[test]
    fn a_split_over_a_partial_tile_is_unconstrained_not_rounded() {
        let (program, _) = split_view_program(35 * 4 + 1, 4, 4);

        let error = infer(&program, &[]).expect_err("141 is not a whole number of 4-wide tiles");

        assert!(
            matches!(error, TensorError::UnconstrainedDim { dim: 1, .. }),
            "{error}"
        );
    }

    #[test]
    fn a_split_whose_declared_tile_is_not_its_stride_is_unconstrained() {
        let (program, _) = split_view_program(35 * 4, 4, 2);

        let error = infer(&program, &[]).expect_err("len 2 does not tile a stride of 4");

        assert!(
            matches!(error, TensorError::UnconstrainedDim { dim: 1, .. }),
            "{error}"
        );
    }

    /// `len` states a fact, not a wish: declaring a length wider than the
    /// operand's real storage still has to fit, exactly like a nonzero
    /// offset already does.
    #[test]
    fn a_len_that_exceeds_the_operands_own_width_is_still_rejected() {
        let mut program = Vec::new();
        let source = leaf(&mut program, &[Extent::Static(4)]);

        let source_map = IndexMap::Affine(map::IndexPattern {
            iter_rank: 1,
            axes: alloc::vec![map::AxisIndex {
                terms: alloc::vec![AxisTerm::projection(0)].into_iter().collect(),
                offset: 0,
                len: Some(Extent::Static(5)),
            }],
        });

        append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Identity,
                operands: alloc::vec![(source, source_map)],
                name: None,
            },
        );

        let error = infer(&program, &[])
            .expect_err("a declared len wider than the operand's real storage is rejected");
        assert!(
            matches!(error, TensorError::IndexOutOfBounds { .. }),
            "{error}"
        );
    }

    /// The owner-traced bug, reproduced exactly: `unify_iteration_space`
    /// only ever consulted `axis.len` inside the `coeff == 1, offset == 0`
    /// branch (before this test's fix), so `left`'s shifted `i+1@2` term
    /// never entered that branch at all -- its declared `len` was silently
    /// dropped -- while `right`'s plain, unshifted `i` projection anchored
    /// axis `i` at its own on-disk width (3) uncontested. `left`'s own
    /// address (`offset = 1`, extent 3) stayed in bounds against `left`'s
    /// on-disk width (4), so nothing ever raised, and `infer` returned
    /// `Ok([1, 3])` -- the declared `@2` silently ignored. A declared `len`
    /// is exactly as much an anchor as a plain projection's on-disk width
    /// (`AxisIndex::len`'s own doc, `map.rs`), so once both compete for the
    /// same iteration axis, disagreeing anchors (2 vs 3) must reject the
    /// same way two disagreeing plain projections already do
    /// (`disagreeing_operand_extents_are_rejected`, above) -- not silently
    /// prefer whichever one the old code's shape-matching happened to see.
    #[test]
    fn a_shifted_len_declaration_disagrees_with_an_unshifted_anchor() {
        let mut program = Vec::new();
        let left = leaf(&mut program, &[Extent::Static(1), Extent::Static(4)]);
        let right = leaf(&mut program, &[Extent::Static(1), Extent::Static(3)]);

        // "s,i+1@2->si": axis 0 is a plain projection onto `s`; axis 1 reads
        // `i+1` (offset 1) and declares its true extent as 2.
        let left_map = IndexMap::Affine(map::IndexPattern {
            iter_rank: 2,
            axes: alloc::vec![
                map::AxisIndex {
                    terms: alloc::vec![AxisTerm::projection(0)].into_iter().collect(),
                    offset: 0,
                    len: None,
                },
                map::AxisIndex {
                    terms: alloc::vec![AxisTerm::projection(1)].into_iter().collect(),
                    offset: 1,
                    len: Some(Extent::Static(2)),
                },
            ],
        });
        // "si->si": both axes are plain, unshifted projections -- axis 1
        // anchors `i` at `right`'s own on-disk width, 3.
        let right_map = IndexMap::Affine(map::projection(2, &[0, 1]));

        append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Add,
                operands: alloc::vec![(left, left_map), (right, right_map)],
                name: None,
            },
        );

        let error = infer(&program, &[]).expect_err(
            "a declared len (2) disagreeing with an anchor-derived extent (3) is rejected",
        );
        assert!(
            matches!(
                error,
                TensorError::ExtentMismatch {
                    dim: 1,
                    left: 2,
                    right: 3,
                    ..
                }
            ),
            "{error}"
        );
    }

    /// The same shifted `i+1@2` declaration as
    /// `a_shifted_len_declaration_disagrees_with_an_unshifted_anchor`, minus
    /// the conflicting anchor: `right` only ever projects `s` (a broadcast),
    /// so `left`'s declared `len` is the sole fact about axis `i` and wins
    /// cleanly -- proving the fix resolves the declaration, not merely that
    /// it detects a conflict.
    #[test]
    fn a_shifted_len_declaration_with_no_conflicting_anchor_resolves() {
        let mut program = Vec::new();
        let left = leaf(&mut program, &[Extent::Static(1), Extent::Static(4)]);
        let bias = leaf(&mut program, &[Extent::Static(1)]);

        let left_map = IndexMap::Affine(map::IndexPattern {
            iter_rank: 2,
            axes: alloc::vec![
                map::AxisIndex {
                    terms: alloc::vec![AxisTerm::projection(0)].into_iter().collect(),
                    offset: 0,
                    len: None,
                },
                map::AxisIndex {
                    terms: alloc::vec![AxisTerm::projection(1)].into_iter().collect(),
                    offset: 1,
                    len: Some(Extent::Static(2)),
                },
            ],
        });
        // "s->si": a broadcast that never touches axis `i` at all.
        let bias_map = IndexMap::Affine(map::projection(2, &[0]));

        let added = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Add,
                operands: alloc::vec![(left, left_map), (bias, bias_map)],
                name: None,
            },
        );

        let shapes =
            infer(&program, &[]).expect("a declared len with no competing anchor resolves cleanly");
        assert_eq!(
            shapes.of(added),
            &[1, 2],
            "axis i takes the declared len (2), not left's on-disk width (4) or bias's absence"
        );
    }

    /// A multi-term axis (`2*i+p@2`, the same two-term shape
    /// `a_compound_axis_infers_from_two_real_anchors_without_an_anchor_trick`
    /// exercises) can still declare `len` -- it resolves onto the one
    /// `coeff == 1` term (`p`, `AxisIndex::len_target_axis`), leaving the
    /// scaled term (`i`) to its own independent anchor. `x`'s own on-disk
    /// width (8) is wider than what either term needs, proving `p`'s extent
    /// comes from the declaration, not from `x`'s storage or a second
    /// anchor operand.
    #[test]
    fn a_multi_term_axis_resolves_len_onto_its_unit_coefficient_term() {
        let pairs = 3;
        let mut program = Vec::new();
        let x = leaf(&mut program, &[Extent::Static(8)]);
        let anchor_i = leaf(&mut program, &[Extent::Static(pairs)]);

        let x_map = IndexMap::Affine(map::IndexPattern {
            iter_rank: 2,
            axes: alloc::vec![map::AxisIndex {
                terms: alloc::vec![AxisTerm::scaled(0, 2), AxisTerm::projection(1)]
                    .into_iter()
                    .collect(),
                offset: 0,
                len: Some(Extent::Static(2)),
            }],
        });
        let anchor_i_map = IndexMap::Affine(map::projection(2, &[0]));

        let touched = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Add,
                operands: alloc::vec![(x, x_map), (anchor_i, anchor_i_map)],
                name: None,
            },
        );

        let shapes = infer(&program, &[])
            .expect("p's declared len needs no second anchor operand to resolve");
        assert_eq!(shapes.of(touched), &[pairs as u64, 2]);
    }

    /// `AxisIndex::len_target_axis` has no unique `coeff == 1` term to
    /// resolve `len` onto when two terms both carry one (`i+j@2`) --
    /// ambiguous, not a guessable default.
    #[test]
    fn a_len_on_two_unit_coefficient_terms_is_ambiguous() {
        let mut program = Vec::new();
        let x = leaf(&mut program, &[Extent::Static(8)]);
        let anchor_i = leaf(&mut program, &[Extent::Static(3)]);
        let anchor_j = leaf(&mut program, &[Extent::Static(3)]);

        let x_map = IndexMap::Affine(map::IndexPattern {
            iter_rank: 2,
            axes: alloc::vec![map::AxisIndex {
                terms: alloc::vec![AxisTerm::projection(0), AxisTerm::projection(1)]
                    .into_iter()
                    .collect(),
                offset: 0,
                len: Some(Extent::Static(2)),
            }],
        });
        let anchor_i_map = IndexMap::Affine(map::projection(2, &[0]));
        let anchor_j_map = IndexMap::Affine(map::projection(2, &[1]));

        append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Select,
                operands: alloc::vec![
                    (x, x_map),
                    (anchor_i, anchor_i_map),
                    (anchor_j, anchor_j_map)
                ],
                name: None,
            },
        );

        let error = infer(&program, &[])
            .expect_err("len has two equally-plain terms to choose between, not one");
        assert!(
            matches!(error, TensorError::AmbiguousLenAxis { dim: 0, .. }),
            "{error}"
        );
    }

    /// The RoPE single-node prerequisite: a node whose only read of an axis
    /// is a genuine two-term compound (`2*i+p`, the same shape
    /// `a_conv_window_within_bounds_infers` above already exercises) infers
    /// correctly from two real, independent anchors -- no `+0*` or other
    /// dummy-arithmetic anchor trick needed, because a multi-term axis was
    /// already routed through `bounds_check` rather than competing to define
    /// either `i` or `p`.
    #[test]
    fn a_compound_axis_infers_from_two_real_anchors_without_an_anchor_trick() {
        let pairs = 3;
        let mut program = Vec::new();
        let x = leaf(&mut program, &[Extent::Static(pairs * 2)]);
        let anchor_i = leaf(&mut program, &[Extent::Static(pairs)]);
        let anchor_p = leaf(&mut program, &[Extent::Static(2)]);

        let x_map = IndexMap::Affine(map::affine(
            2,
            &[(&[AxisTerm::scaled(0, 2), AxisTerm::scaled(1, 1)], 0)],
        ));
        let anchor_i_map = IndexMap::Affine(map::projection(2, &[0]));
        let anchor_p_map = IndexMap::Affine(map::projection(2, &[1]));

        let touched = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Select,
                operands: alloc::vec![
                    (x, x_map),
                    (anchor_i, anchor_i_map),
                    (anchor_p, anchor_p_map)
                ],
                name: None,
            },
        );

        let shapes = infer(&program, &[]).expect("both anchors pin their own axis independently");
        assert_eq!(shapes.of(touched), &[pairs as u64, 2]);
    }

    #[proxima::test]
    #[case::static_extent(Extent::Static(4), &[], &[4])]
    #[case::symbolic_extent(Extent::Symbolic(0), &[16], &[16])]
    async fn an_iota_resolves_its_own_shape_from_its_extent(
        #[case] extent: Extent,
        #[case] symbols: &[u64],
        #[case] expected: &[u64],
    ) {
        let mut program = Vec::new();
        let iota = append(
            &mut program,
            Op::Iota {
                dtype: DType::FLOAT32,
                extent,
            },
        );

        let shapes = infer(&program, symbols).expect("an iota leaf infers");
        assert_eq!(shapes.of(iota), expected);
    }

    #[test]
    fn an_iota_over_an_unbound_symbol_is_rejected() {
        let mut program = Vec::new();
        append(
            &mut program,
            Op::Iota {
                dtype: DType::FLOAT32,
                extent: Extent::Symbolic(0),
            },
        );

        let error = infer(&program, &[]).expect_err("no symbols supplied");
        assert!(
            matches!(error, TensorError::UnboundSymbol { symbol: 0 }),
            "{error}"
        );
    }

    /// `Iota` broadcasts into a higher-rank consumer through the same
    /// [`IndexMap`] machinery any other 1-D leaf uses — the mechanism
    /// `causal_attention.toml` relies on to spread `query_index`/`key_index`
    /// across the `st` iteration space.
    #[test]
    fn an_iota_broadcasts_into_a_higher_rank_consumer() {
        let mut program = Vec::new();
        let index = append(
            &mut program,
            Op::Iota {
                dtype: DType::FLOAT32,
                extent: Extent::Static(4),
            },
        );
        let other = leaf(&mut program, &[Extent::Static(4), Extent::Static(3)]);
        let broadcast = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Add,
                operands: alloc::vec![
                    (index, IndexMap::Affine(map::projection(2, &[0]))),
                    (other, IndexMap::Affine(map::projection(2, &[0, 1]))),
                ],
                name: None,
            },
        );

        let shapes = infer(&program, &[]).expect("iota broadcast infers");
        assert_eq!(shapes.of(broadcast), &[4, 3]);
    }

    #[test]
    fn an_unbound_symbol_is_rejected() {
        let mut program = Vec::new();
        leaf(&mut program, &[Extent::Symbolic(0)]);

        let error = infer(&program, &[]).expect_err("no symbols supplied");
        assert!(
            matches!(error, TensorError::UnboundSymbol { symbol: 0 }),
            "{error}"
        );
    }

    #[test]
    fn an_unconstrained_iteration_dim_is_rejected() {
        let mut program = Vec::new();
        let source = leaf(&mut program, &[Extent::Static(4)]);
        // iter_rank 2, but only axis 0 is ever addressed by a pure projection.
        let map = IndexMap::Affine(map::projection(2, &[0]));
        append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Identity,
                operands: alloc::vec![(source, map)],
                name: None,
            },
        );

        let error = infer(&program, &[]).expect_err("axis 1 is never constrained");
        assert!(
            matches!(error, TensorError::UnconstrainedDim { .. }),
            "{error}"
        );
    }

    #[test]
    fn a_non_pure_projection_cannot_index_past_a_lower_rank_operand() {
        let mut program = Vec::new();
        let source = leaf(&mut program, &[Extent::Static(4)]);
        let map = IndexMap::Affine(IndexPattern {
            iter_rank: 2,
            axes: alloc::vec![
                AxisIndex {
                    terms: alloc::vec![AxisTerm::projection(0)].into(),
                    offset: 0,
                    len: None,
                },
                AxisIndex {
                    terms: alloc::vec![AxisTerm { axis: 1, coeff: 2 }].into(),
                    offset: 0,
                    len: Some(Extent::Static(2)),
                },
            ],
        });
        append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Identity,
                operands: alloc::vec![(source, map)],
                name: None,
            },
        );

        let error = infer(&program, &[]).expect_err("a rank-mismatched operand must be rejected");
        assert!(
            matches!(error, TensorError::PatternAxisPastRank { dim: 1, .. }),
            "rank mismatch must become a typed rank error: {error}"
        );
    }

    #[test]
    fn a_pattern_axis_past_the_operand_rank_is_refused_not_panicked_on() -> Result<(), TensorError>
    {
        let mut program = Vec::new();
        let short = leaf(&mut program, &[Extent::Static(4)]);
        let full = leaf(&mut program, &[Extent::Static(4), Extent::Static(3)]);
        let dtype = program[full.0 as usize].dtype();
        append(
            &mut program,
            Op::Elementwise {
                dtype,
                body: ScalarOp::Add,
                operands: alloc::vec![
                    (short, IndexMap::Affine(map::projection(2, &[0, 1]))),
                    (full, IndexMap::Affine(map::projection(2, &[0, 1]))),
                ],
                name: None,
            },
        );

        let error = infer(&program, &[]).expect_err("axis 1 is past the rank-1 operand");
        assert!(
            matches!(error, TensorError::PatternAxisPastRank { operand, dim: 1, .. } if operand == short),
            "{error}"
        );
        Ok(())
    }

    #[test]
    fn a_pattern_shorter_than_its_operand_rank_stays_legal() -> Result<(), TensorError> {
        let mut program = Vec::new();
        let scalar = leaf(&mut program, &[]);
        let full = leaf(&mut program, &[Extent::Static(4)]);
        let dtype = program[full.0 as usize].dtype();
        append(
            &mut program,
            Op::Elementwise {
                dtype,
                body: ScalarOp::Add,
                operands: alloc::vec![
                    (scalar, IndexMap::Affine(map::projection(1, &[]))),
                    (full, IndexMap::Affine(map::projection(1, &[0]))),
                ],
                name: None,
            },
        );

        infer(&program, &[])?;
        Ok(())
    }
    #[test]
    fn scan_output_shape_equals_the_input_shape() {
        let mut program = Vec::new();
        let source = leaf(&mut program, &[Extent::Static(16)]);
        let in_map = IndexMap::Affine(map::projection(1, &[0]));
        let out_map = IndexMap::Affine(map::projection(1, &[0]));
        let scanned = append(
            &mut program,
            Op::Reduce(Reduce {
                dtype: DType::FLOAT32,
                body: ScalarOp::Add,
                init: ReduceInit::Zero,
                operand: source,
                in_map,
                out_map,
                keep: Keep::Scan,
                name: None,
            }),
        );

        let shapes = infer(&program, &[]).expect("cumsum shape infers");
        assert_eq!(shapes.of(scanned), &[16]);
    }

    #[test]
    fn reduce_output_shape_drops_the_contracted_dim() {
        let mut program = Vec::new();
        let source = leaf(&mut program, &[Extent::Static(4), Extent::Static(16)]);
        let in_map = IndexMap::Affine(map::projection(2, &[0, 1]));
        let out_map = IndexMap::Affine(map::projection(2, &[0]));
        let reduced = append(
            &mut program,
            Op::Reduce(Reduce {
                dtype: DType::FLOAT32,
                body: ScalarOp::Add,
                init: ReduceInit::Zero,
                operand: source,
                in_map,
                out_map,
                keep: Keep::Reduce,
                name: None,
            }),
        );

        let shapes = infer(&program, &[]).expect("reduce shape infers");
        assert_eq!(shapes.of(reduced), &[4]);
    }

    #[proxima::test]
    #[case::forward_reference(NodeId(2))]
    #[case::self_reference(NodeId(1))]
    async fn a_non_backward_reference_is_rejected(#[case] referenced: NodeId) {
        let mut program = Vec::new();
        leaf(&mut program, &[Extent::Static(4)]);
        let map = IndexMap::Affine(map::projection(1, &[0]));
        append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Identity,
                operands: alloc::vec![(referenced, map)],
                name: None,
            },
        );

        let error = infer(&program, &[]).expect_err("cannot reference a node not yet built");
        assert!(
            matches!(
                error,
                TensorError::NodeOutOfRange(_, _) | TensorError::Cycle(_)
            ),
            "{error}"
        );
    }

    #[test]
    fn a_bad_expr_is_rejected_at_push_time_not_at_finish() {
        let mut program = Vec::new();
        leaf(&mut program, &[Extent::Static(4)]);
        // an empty elementwise expression is malformed the instant it is pushed.
        let bad = Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Add,
            operands: Vec::new(),
            name: None,
        };

        let inference = ShapeTable::new(&[]);
        inference.push(&program[0]).expect("leaf pushes cleanly");
        let error = inference
            .push(&bad)
            .expect_err("empty elementwise expression rejected at push");
        assert!(matches!(error, TensorError::EmptyElementwise(_)), "{error}");
    }

    #[test]
    fn streaming_and_batch_inference_agree() {
        let (program, _product, sum) = matmul_program();

        let batch = infer(&program, &[512]).expect("batch infers");

        let streamed = ShapeTable::new(&[512]);
        for expr in &program {
            streamed.push(expr).expect("streamed push succeeds");
        }
        let streamed = streamed.finish();

        assert_eq!(batch.of(sum), streamed.of(sum));
    }

    #[test]
    fn summing_narrow_integers_in_place_is_rejected() {
        let mut program = Vec::new();
        let quantized = append(
            &mut program,
            Op::Input {
                dtype: DType::INT8,
                shape: alloc::vec![Extent::Static(64)],
                name: None,
            },
        );
        let in_map = IndexMap::Affine(map::projection(1, &[0]));
        let out_map = IndexMap::Affine(map::projection(1, &[]));
        append(
            &mut program,
            Op::Reduce(Reduce {
                dtype: DType::INT8,
                body: ScalarOp::Add,
                init: ReduceInit::Zero,
                operand: quantized,
                in_map,
                out_map,
                keep: Keep::Reduce,
                name: None,
            }),
        );

        let error = infer(&program, &[]).expect_err("i8 accumulator overflows");
        assert!(
            matches!(error, TensorError::NarrowAccumulator { .. }),
            "{error}"
        );
    }

    /// `table[ids[s], d]` over iteration space `(s, d)`: `ids` selects
    /// `table`'s axis 0 (vocab), `d` is a plain projection onto `table`'s
    /// axis 1 (feature). The worked example `map.rs` and this module's own
    /// docs both describe.
    fn embedding_lookup_program(vocab: u32, dim: u32, seq: u32) -> (Vec<Op>, NodeId, NodeId) {
        let mut program = Vec::new();
        let table = leaf(&mut program, &[Extent::Static(vocab), Extent::Static(dim)]);
        let ids = append(
            &mut program,
            Op::Input {
                dtype: DType::INT32,
                shape: alloc::vec![Extent::Static(seq)],
                name: None,
            },
        );
        let gathered_map = IndexMap::Computed {
            indices: ids,
            index_map: map::projection(2, &[0]),
            base: map::IndexPattern {
                iter_rank: 2,
                axes: alloc::vec![
                    map::AxisIndex::default(),
                    map::AxisIndex {
                        terms: core::iter::once(AxisTerm::projection(1)).collect(),
                        offset: 0,
                        len: None,
                    },
                ],
            },
            gathered_dim: 0,
        };
        let gathered = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Identity,
                operands: alloc::vec![(table, gathered_map)],
                name: None,
            },
        );
        (program, ids, gathered)
    }

    /// A minimal, fully-gathered rank-1 map: `table[ids[s]]`, iteration
    /// space is just `s`. Used by the sad-path tests below where the
    /// embedding-style 2D shape would only add noise.
    fn fully_gathered_map(indices: NodeId) -> IndexMap {
        IndexMap::Computed {
            indices,
            index_map: map::projection(1, &[0]),
            base: map::IndexPattern {
                iter_rank: 1,
                axes: alloc::vec![map::AxisIndex::default()],
            },
            gathered_dim: 0,
        }
    }

    #[test]
    fn an_embedding_lookup_infers_without_the_vocab_extent_leaking_into_iteration() {
        let (program, _ids, gathered) = embedding_lookup_program(50_000, 8, 4);
        let shapes = infer(&program, &[]).expect("embedding lookup infers");
        assert_eq!(
            shapes.of(gathered),
            &[4, 8],
            "seq x feature; vocab (50_000) never appears"
        );
    }

    #[test]
    fn a_gathered_extent_at_exactly_two_to_the_24_is_accepted() {
        let (program, _ids, gathered) = embedding_lookup_program(1 << 24, 2, 1);
        let shapes = infer(&program, &[]).expect("extent at the exact-float ceiling infers");
        assert_eq!(shapes.of(gathered), &[1, 2]);
    }

    #[test]
    fn an_integer_indexed_gather_past_the_float_limit_is_admitted() {
        let (program, _ids, gathered) = embedding_lookup_program((1 << 24) + 8, 2, 1);
        let shapes = infer(&program, &[]).expect("an integer index holds rows past the word limit");
        assert_eq!(shapes.of(gathered), &[1, 2]);
    }

    #[test]
    fn a_float_indexed_gather_past_the_float_limit_is_refused() {
        let (mut program, ids, _gathered) = embedding_lookup_program((1 << 24) + 8, 2, 1);
        let float_dtype = program[0].dtype();
        let Op::Input { dtype, .. } = &mut program[ids.0 as usize] else {
            panic!("the ids node is an input leaf");
        };
        *dtype = float_dtype;
        let error = infer(&program, &[]).expect_err("a word index is exact only to 2^24");
        assert!(
            matches!(
                error,
                TensorError::GatherExtentExceedsExactFloat { extent, .. }
                    if extent == (1 << 24) + 8
            ),
            "{error}"
        );
    }

    #[test]
    fn an_integer_indexed_gather_past_its_index_range_is_refused() {
        let (program, _ids, _gathered) = embedding_lookup_program(1 << 31, 1, 1);
        let error = infer(&program, &[]).expect_err("a row past the Int32 range is refused");
        assert!(
            matches!(
                error,
                TensorError::GatherExtentExceedsIndexRange { extent, .. } if extent == 1 << 31
            ),
            "{error}"
        );
    }

    #[test]
    fn exact_float_gather_indices_are_accepted() {
        let mut program = Vec::new();
        let table = leaf(&mut program, &[Extent::Static(4)]);
        let float_ids = leaf(&mut program, &[Extent::Static(3)]); // route indices are exact f32
        append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Identity,
                operands: alloc::vec![(table, fully_gathered_map(float_ids))],
                name: None,
            },
        );

        infer(&program, &[]).expect("exact f32 route indices are legal at the gather boundary");
    }

    #[test]
    fn a_gathered_dim_out_of_range_for_the_operand_is_rejected() {
        let mut program = Vec::new();
        let table = leaf(&mut program, &[Extent::Static(4)]);
        let ids = append(
            &mut program,
            Op::Input {
                dtype: DType::INT32,
                shape: alloc::vec![Extent::Static(3)],
                name: None,
            },
        );
        let mut map = fully_gathered_map(ids);
        if let IndexMap::Computed { gathered_dim, .. } = &mut map {
            *gathered_dim = 5;
        }
        append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Identity,
                operands: alloc::vec![(table, map)],
                name: None,
            },
        );

        let error = infer(&program, &[]).expect_err("gathered_dim 5 exceeds the operand's rank");
        assert!(
            matches!(error, TensorError::GatheredDimOutOfRange { .. }),
            "{error}"
        );
    }

    /// Builds a rank-1 `s in 0..4 -> out[ids[s]]` scatter program: `source`
    /// and `ids` both extent 4, `ids` dtype `Int32`, destination extent
    /// `dest_extent`. The shared fixture behind the worked example in
    /// [`a_scatter_out_map_infers_the_hand_worked_destination_shape`] and
    /// every other scatter shape test below.
    fn scatter_program(dest_extent: u32) -> (Vec<Op>, NodeId) {
        let mut program = Vec::new();
        let source = leaf(&mut program, &[Extent::Static(4)]);
        let ids = append(
            &mut program,
            Op::Input {
                dtype: DType::INT32,
                shape: alloc::vec![Extent::Static(4)],
                name: None,
            },
        );
        let out_map = IndexMap::scatter(ids, map::projection(1, &[0]), 1, &[], 0, dest_extent);
        let scattered = append(
            &mut program,
            Op::Reduce(Reduce {
                dtype: DType::FLOAT32,
                body: ScalarOp::Add,
                init: ReduceInit::Zero,
                operand: source,
                in_map: IndexMap::Affine(map::projection(1, &[0])),
                out_map,
                keep: Keep::Reduce,
                name: Some("scatter_add".into()),
            }),
        );
        (program, scattered)
    }

    /// The hand-worked example this task's own algorithm-development
    /// discipline requires: `src=[10,20,30,40]`, `idx=[2,0,2,1]`, a
    /// destination narrower than the source (extent 3, not 4) -- proof the
    /// destination shape is genuinely independent of the source's, not
    /// silently reusing it. Values are checked in `cpu.rs`'s own worked-
    /// example test; this one is shape alone.
    #[test]
    fn a_scatter_out_map_infers_the_hand_worked_destination_shape() {
        let (program, scattered) = scatter_program(3);
        let shapes = infer(&program, &[]).expect("a well-formed scatter infers");
        assert_eq!(shapes.of(scattered), &[3]);
    }

    #[test]
    fn a_scatter_as_a_keep_scan_is_rejected() {
        let (mut program, _) = scatter_program(3);
        let last = program
            .pop()
            .expect("scatter_program pushes at least one reduce");
        let Op::Reduce(mut reduce) = last else {
            panic!("scatter_program's last op is a Reduce");
        };
        reduce.keep = Keep::Scan;
        append(&mut program, Op::Reduce(reduce));

        let error = infer(&program, &[]).expect_err("a scatter scan has no defined step order");
        assert!(matches!(error, TensorError::NotLowerable { .. }), "{error}");
    }

    #[test]
    fn a_scatter_with_first_element_init_is_rejected() {
        let (mut program, _) = scatter_program(3);
        let last = program
            .pop()
            .expect("scatter_program pushes at least one reduce");
        let Op::Reduce(mut reduce) = last else {
            panic!("scatter_program's last op is a Reduce");
        };
        reduce.init = ReduceInit::FirstElement;
        append(&mut program, Op::Reduce(reduce));

        let error = infer(&program, &[])
            .expect_err("which source is \"first\" at a collision is undefined");
        assert!(matches!(error, TensorError::NotLowerable { .. }), "{error}");
    }

    #[test]
    fn a_scatter_destination_extent_past_two_to_the_24_is_rejected() {
        let (program, _) = scatter_program((1 << 24) + 1);
        let error = infer(&program, &[]).expect_err("extent past 2^24 is rejected");
        assert!(
            matches!(
                error,
                TensorError::GatherExtentExceedsExactFloat { extent, .. }
                    if extent == (1 << 24) + 1
            ),
            "{error}"
        );
    }

    #[test]
    fn infer_as_a_pipe_matches_the_free_function() {
        let (program, _product, sum) = matmul_program();

        let inference = ShapeTable::new(&[512]);
        let mut last_shapes = None;
        for expr in &program {
            let (echoed, shapes) =
                proxima_primitives::block_on(Pipe::call(&inference, expr.clone()))
                    .expect("infer pipe step succeeds");
            assert_eq!(&echoed, expr, "the observe form hands the same Op back");
            last_shapes = Some(shapes);
        }

        let via_pipe = last_shapes.expect("matmul program is non-empty");
        let via_free_function = infer(&program, &[512]).expect("free-function infer succeeds");
        assert_eq!(via_pipe.of(sum), via_free_function.of(sum));
    }

    /// The literal complaint: a fused checkpoint tensor's on-disk width
    /// (`12`, standing in for a real `[2048, 6144]` fused QKV/BCx weight)
    /// cannot be narrowed by an offset alone, because a pure single-term
    /// axis's extent used to come from the *sliced operand's own shape*
    /// regardless of its offset (`unify_iteration_space`, before this row).
    /// `donor` supplies the true width (`4`) through a plain 0-offset
    /// projection onto the same iteration axis -- the same
    /// externally-supplied-extent mechanism `Op::Iota`'s own `extent` field
    /// and `Op::Input`'s own `shape` already use -- so `fused`'s axis-1 term
    /// (`coeff == 1`, `offset == 8`) is no longer treated as extent-defining
    /// and instead falls through to `bounds_check`, which already handles a
    /// nonzero offset correctly (it is the same arithmetic a convolution
    /// window's multi-term axis already exercises).
    #[test]
    fn a_nonzero_offset_slice_of_a_wider_operand_narrows_via_a_companion_donor() {
        let mut program = Vec::new();
        let fused = leaf(&mut program, &[Extent::Static(2), Extent::Static(12)]);
        let donor = leaf(&mut program, &[Extent::Static(2), Extent::Static(4)]);

        let fused_map = IndexMap::Affine(map::affine(
            2,
            &[
                (&[AxisTerm::projection(0)], 0),
                (&[AxisTerm::scaled(1, 1)], 8),
            ],
        ));
        let donor_map = IndexMap::Affine(map::projection(2, &[0, 1]));
        let sliced = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Add,
                operands: alloc::vec![(fused, fused_map), (donor, donor_map)],
                name: None,
            },
        );

        let shapes = infer(&program, &[]).expect("an offset slice with a donor infers");
        assert_eq!(
            shapes.of(sliced),
            &[2, 4],
            "narrowed to the donor's width (4), not fused's on-disk width (12)"
        );
    }

    /// Perturbing the fix under test: reverting `unify_iteration_space` to
    /// ignore `axis.offset` (the pre-fix predicate) makes this test fail
    /// with `ExtentMismatch { dim: 1, left: 12, right: 4 }` -- the exact
    /// shape of the fused-checkpoint failure this row closes. Left in this
    /// comment rather than as a `#[should_panic]`, since the proof this row
    /// reports is the before/after `cargo nextest` transcript, not a second
    /// mechanism to keep green.
    #[test]
    fn a_nonzero_offset_slice_out_of_the_donors_bounds_is_still_rejected() {
        let mut program = Vec::new();
        let fused = leaf(&mut program, &[Extent::Static(2), Extent::Static(12)]);
        let donor = leaf(&mut program, &[Extent::Static(2), Extent::Static(4)]);

        // offset 9 + (donor extent 4 - 1) = 12, the first index past fused's
        // on-disk width of 12.
        let fused_map = IndexMap::Affine(map::affine(
            2,
            &[
                (&[AxisTerm::projection(0)], 0),
                (&[AxisTerm::scaled(1, 1)], 9),
            ],
        ));
        let donor_map = IndexMap::Affine(map::projection(2, &[0, 1]));
        append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Add,
                operands: alloc::vec![(fused, fused_map), (donor, donor_map)],
                name: None,
            },
        );

        let error =
            infer(&program, &[]).expect_err("a slice window past the buffer end is rejected");
        assert!(
            matches!(error, TensorError::IndexOutOfBounds { .. }),
            "{error}"
        );
    }

    /// The residual limitation `unify_iteration_space` cannot lift from
    /// inside `shape.rs` alone: an `offset == 0` slice narrower than its
    /// operand is indistinguishable, from `AxisIndex` alone, from "read the
    /// whole axis" -- `AxisIndex` carries a start (`offset`) and a stride
    /// (`coeff`) but no length, so there is no bit anywhere in the map that
    /// says "stop at 4, not 12" when the window starts at the origin. The
    /// donor's independently-correct extent (4) collides with `fused`'s
    /// offset-0 axis reading its own full on-disk width (12) as an
    /// `ExtentMismatch`, not as a silently-narrowed shape -- ambiguous, not
    /// wrong, and rejected rather than guessed.
    #[test]
    fn an_offset_zero_slice_narrower_than_its_operand_is_still_ambiguous() {
        let mut program = Vec::new();
        let fused = leaf(&mut program, &[Extent::Static(2), Extent::Static(12)]);
        let donor = leaf(&mut program, &[Extent::Static(2), Extent::Static(4)]);

        let fused_map = IndexMap::Affine(map::projection(2, &[0, 1]));
        let donor_map = IndexMap::Affine(map::projection(2, &[0, 1]));
        append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Add,
                operands: alloc::vec![(fused, fused_map), (donor, donor_map)],
                name: None,
            },
        );

        let error = infer(&program, &[]).expect_err(
            "an offset-0 slice narrower than its operand cannot be told apart from a full read",
        );
        assert!(
            matches!(error, TensorError::ExtentMismatch { .. }),
            "{error}"
        );
    }

    /// Row 131's own question -- "is this a precedence rule rather than a
    /// missing field?" -- tried directly against `unify_iteration_space`
    /// above, twice, each patch applied to this file, the suite run, then
    /// reverted; nothing below reflects either patch, only what the run
    /// showed:
    ///
    /// - *Narrower wins*: replace the `ExtentMismatch` arm (the `match *slot`
    ///   in `unify_iteration_space`, above) with
    ///   `Some(existing) => *slot = Some(existing.min(extent))`.
    ///   `disagreeing_operand_extents_are_rejected` FAILED:
    ///   `infer` returned `Ok(Shapes { extents: [[4], [5], [4]] })` -- a
    ///   genuine 4-vs-5 shape mismatch silently narrowed to 4.
    /// - *First operand wins*: ignore a later disagreement at an
    ///   already-resolved axis instead of erroring, and always run
    ///   `bounds_check` instead of skipping it for what looks like a pure
    ///   projection. Same test, same failure, same `Ok(Shapes { extents:
    ///   [[4], [5], [4]] })` -- because `bounds_check` only rejects an
    ///   operand *narrower* than the iteration space demands. Reading fewer
    ///   than all of a wider operand's elements is exactly what a legitimate
    ///   broadcast does everywhere else in this file, so `bounds_check`
    ///   cannot also be made to mean "these two operands were never
    ///   compatible."
    ///
    /// Both rules collapse two situations that must stay distinct -- "this
    /// narrower operand is the true donor" and "these two operands are
    /// simply the wrong sizes" -- into the same bit pattern: two 0-offset,
    /// `coeff == 1` pure projections onto the same axis that disagree.
    /// `unify_iteration_space` has no other information to tell them apart,
    /// so precedence is not the fix; the missing bit is real.
    ///
    /// That bit would need to live as a `len: Option<Extent>` on
    /// [`AxisIndex`] -- resolved the same way [`Op::Iota`]'s own `extent`
    /// field is, and, when present, always routed through `bounds_check`
    /// exactly like a nonzero offset already is, never treated as a pure
    /// projection. Its blast radius, by construction site
    /// (`grep -rn 'AxisIndex[[:space:]]*{'`, checked against this row's own
    /// worktree): 21 struct-literal sites across two crates need an added
    /// `len: None` to keep compiling. 16 sit in `proxima-tensor`: `map.rs`
    /// (x3) and this file (x1) are test-only and mine to change; `spec.rs`
    /// (x8), `cpu.rs` (x2), `benches/bench_vs_ggml.rs` (x1), and `bind.rs`
    /// (x1, inside `remap_pattern`'s operand-fusion rebuild of a remapped
    /// `AxisIndex`) are not. The other 5 sit in `omega` (`msl.rs` x1, two
    /// integration-test files x2 each), a separately-versioned downstream
    /// crate. `bind.rs`'s one site is the one this task's own scope forbids
    /// touching, and a Rust struct literal cannot omit a field
    /// conditionally: `cargo build --workspace --lib` would fail the moment
    /// `len` existed, independent of how many of the other 20 sites got
    /// fixed. The field is the right answer to the standalone,
    /// offset-0-alone case just above; landing it is not this session's to
    /// do.
    ///
    /// What follows is this row's acceptance criterion: a real fused-QKV
    /// checkpoint tensor, `[2048, 6144]`, read as three `[2048, 2048]`
    /// chunks at on-disk offsets 0, 2048, and 4096 -- values checked via
    /// [`crate::cpu::evaluate_with_binder`], not shape alone.
    ///
    /// The three offsets are one iteration axis (`chunk`, extent 3) rather
    /// than three separately-offset ops, because that is the primitive this
    /// crate already has for exactly this shape of problem: `fused`'s wide
    /// axis reads as `chunk * 2048 + within`, a genuine two-term axis with
    /// real, non-zero coefficients -- the same mechanism
    /// `a_conv_window_within_bounds_infers` (above) already exercises for a
    /// convolution window, not a new one. Because the axis carries two
    /// terms, `unify_iteration_space` never treats it as a "pure
    /// projection" (that match only ever fires for a *single*, `coeff == 1`,
    /// 0-offset term), so it always goes through `bounds_check` and never
    /// competes with `donor` for `chunk`'s or `within`'s extent -- exactly
    /// where the standalone offset-0 case just above gets stuck, because
    /// there the axis genuinely is one term with nothing to keep it from
    /// looking like a full read. `donor` (a zero-valued [`Op::Constant`],
    /// exactly the "carries an extent a consumer cannot otherwise infer"
    /// role its own doc names) supplies `chunk`'s and `within`'s extents
    /// through a plain 0-offset projection, unambiguous because nothing
    /// else here offers a competing value for either axis.
    #[test]
    fn a_fused_qkv_split_evaluates_all_three_chunks_by_a_real_chunk_axis() {
        let rows: u32 = 2048;
        let fused_cols: u32 = 6144;
        let chunk_extent: u32 = 3;
        let chunk_width: u32 = 2048;

        let mut program = Vec::new();
        let fused = leaf(
            &mut program,
            &[Extent::Static(rows), Extent::Static(fused_cols)],
        );
        let donor = append(
            &mut program,
            Op::Constant {
                dtype: DType::FLOAT32,
                shape: alloc::vec![Extent::Static(chunk_extent), Extent::Static(chunk_width)],
                value: 0.0,
            },
        );

        let fused_map = IndexMap::Affine(map::affine(
            3,
            &[
                (&[AxisTerm::projection(0)], 0),
                (
                    &[
                        AxisTerm::scaled(1, chunk_width as i32),
                        AxisTerm::scaled(2, 1),
                    ],
                    0,
                ),
            ],
        ));
        let donor_map = IndexMap::Affine(map::projection(3, &[1, 2]));
        let split = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Add,
                operands: alloc::vec![(fused, fused_map), (donor, donor_map)],
                name: None,
            },
        );

        let shapes = infer(&program, &[]).expect("the chunk-axis split infers");
        assert_eq!(
            shapes.of(split),
            &[
                u64::from(rows),
                u64::from(chunk_extent),
                u64::from(chunk_width)
            ],
            "row x chunk x within, not row x fused_cols"
        );

        let fused_data: Vec<f32> = (0..rows)
            .flat_map(|row| (0..fused_cols).map(move |col| (row * fused_cols + col) as f32))
            .collect();
        let evaluated = crate::cpu::evaluate(&program, &[], &[&fused_data], &[split])
            .expect("the chunk-axis split evaluates");
        let (data, shape) = evaluated.get(split).expect("split is a requested output");
        assert_eq!(
            shape,
            &[
                u64::from(rows),
                u64::from(chunk_extent),
                u64::from(chunk_width)
            ]
        );

        let at = |row: u32, chunk: u32, within: u32| {
            data[((row * chunk_extent + chunk) * chunk_width + within) as usize]
        };
        assert_eq!(
            at(0, 0, 0),
            0.0,
            "chunk 0 (offset 0) reads fused's first column"
        );
        assert_eq!(
            at(0, 1, 0),
            2048.0,
            "chunk 1 (offset 2048) reads fused's column 2048"
        );
        assert_eq!(
            at(0, 2, 0),
            4096.0,
            "chunk 2 (offset 4096) reads fused's column 4096"
        );
        assert_eq!(
            at(2047, 2, 2047),
            (2047 * fused_cols + 4096 + 2047) as f32,
            "the last row, last chunk, last column reads fused's final element"
        );
    }

    /// The literal per-chunk framing -- three independently offset-addressed
    /// ops, matching
    /// `a_nonzero_offset_slice_of_a_wider_operand_narrows_via_a_companion_donor`
    /// above -- already resolves shapes correctly for a nonzero offset; this
    /// checks it also evaluates the right *values*, for both nonzero chunks
    /// a real fused-QKV split needs (offsets `2048` and `4096`). The
    /// `0`-offset chunk is the one this row's remaining gap blocks -- see
    /// the doc above.
    #[proxima::test]
    #[case::second_chunk_offset_2048(2048)]
    #[case::third_chunk_offset_4096(4096)]
    async fn a_nonzero_offset_slice_evaluates_the_correct_chunk_values(#[case] offset: i32) {
        let mut program = Vec::new();
        let fused = leaf(&mut program, &[Extent::Static(2), Extent::Static(6144)]);
        let donor = leaf(&mut program, &[Extent::Static(2), Extent::Static(2048)]);

        let fused_map = IndexMap::Affine(map::affine(
            2,
            &[
                (&[AxisTerm::projection(0)], 0),
                (&[AxisTerm::scaled(1, 1)], offset),
            ],
        ));
        let donor_map = IndexMap::Affine(map::projection(2, &[0, 1]));
        let sliced = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Add,
                operands: alloc::vec![(fused, fused_map), (donor, donor_map)],
                name: None,
            },
        );

        let fused_data: Vec<f32> = (0..2 * 6144).map(|index| index as f32).collect();
        let donor_data = alloc::vec![0.0f32; 2 * 2048];
        let evaluated = crate::cpu::evaluate(&program, &[], &[&fused_data, &donor_data], &[sliced])
            .expect("a nonzero-offset slice with a donor evaluates");
        let (data, shape) = evaluated.get(sliced).expect("sliced is a requested output");

        assert_eq!(shape, &[2, 2048]);
        let start = offset as usize;
        assert_eq!(data[0], fused_data[start], "row 0, column 0 of the chunk");
        assert_eq!(
            data[2047],
            fused_data[start + 2047],
            "row 0, last column of the chunk"
        );
        assert_eq!(
            data[2048],
            fused_data[6144 + start],
            "row 1, column 0 of the chunk"
        );
    }

    #[test]
    fn a_leaf_mask_carries_exactly_its_own_symbolic_extents() {
        let mut program = Vec::new();
        let mixed = leaf(
            &mut program,
            &[Extent::Symbolic(2), Extent::Static(8), Extent::Symbolic(0)],
        );
        let masks = symbol_dependency_masks(&program);
        assert_eq!(masks[mixed.0 as usize], (1 << 2) | (1 << 0));
    }

    #[test]
    fn an_all_static_leaf_has_an_empty_mask() {
        let mut program = Vec::new();
        let static_leaf = leaf(&mut program, &[Extent::Static(4), Extent::Static(8)]);
        let masks = symbol_dependency_masks(&program);
        assert_eq!(masks[static_leaf.0 as usize], 0);
    }

    #[test]
    fn matmul_program_propagates_the_symbolic_operands_mask_through_reduce() {
        let (program, product, sum) = matmul_program();
        let masks = symbol_dependency_masks(&program);
        assert_eq!(
            masks[product.0 as usize],
            1 << 0,
            "elementwise inherits lhs's symbol 0"
        );
        assert_eq!(
            masks[sum.0 as usize],
            1 << 0,
            "reduce inherits its operand's mask"
        );
    }

    #[test]
    fn a_node_with_no_symbolic_ancestor_has_an_empty_mask() {
        let mut program = Vec::new();
        let lhs = leaf(&mut program, &[Extent::Static(4), Extent::Static(768)]);
        let rhs = leaf(&mut program, &[Extent::Static(768), Extent::Static(3072)]);
        let lhs_map = IndexMap::Affine(map::projection(3, &[0, 2]));
        let rhs_map = IndexMap::Affine(map::projection(3, &[2, 1]));
        let product = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Multiply,
                operands: alloc::vec![(lhs, lhs_map), (rhs, rhs_map)],
                name: None,
            },
        );
        let masks = symbol_dependency_masks(&program);
        assert_eq!(masks[product.0 as usize], 0);
    }

    #[test]
    fn an_iota_mask_carries_its_own_symbolic_extent() {
        let mut program = Vec::new();
        let position = append(
            &mut program,
            Op::Iota {
                dtype: DType::INT32,
                extent: Extent::Symbolic(1),
            },
        );
        let masks = symbol_dependency_masks(&program);
        assert_eq!(masks[position.0 as usize], 1 << 1);
    }

    /// The whole reason axis-level tracking replaced the old whole-node
    /// union: a `Keep::Reduce` fold that CONTRACTS a symbolic axis (a
    /// softmax/AV reduce over a symbolic kv length, say) must drop that
    /// symbol from its own OUTPUT mask, and a downstream consumer of that
    /// fold's output must not inherit it either — the exact over-approximation
    /// `SLICE1.md` measured (179 changed positions inside a 1090-position
    /// mask on the real E2B checkpoint).
    #[test]
    fn a_keep_reduce_fold_that_contracts_a_symbolic_axis_drops_it_from_the_output_mask() {
        let mut program = Vec::new();
        let matrix = leaf(&mut program, &[Extent::Static(4), Extent::Symbolic(0)]);
        let sum = append(
            &mut program,
            Op::Reduce(Reduce {
                dtype: DType::FLOAT32,
                body: ScalarOp::Add,
                init: ReduceInit::Zero,
                operand: matrix,
                in_map: IndexMap::Affine(map::projection(2, &[0, 1])),
                out_map: IndexMap::Affine(map::projection(2, &[0])),
                keep: Keep::Reduce,
                name: Some("row_sum".into()),
            }),
        );
        let consumer_map = IndexMap::Affine(map::projection(1, &[0]));
        let consumer = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Negate,
                operands: alloc::vec![(sum, consumer_map)],
                name: None,
            },
        );

        let masks = symbol_dependency_masks(&program);
        assert_eq!(
            masks[sum.0 as usize], 0,
            "the reduced axis carried symbol 0; the surviving output axis (axis 0, static \
             extent 4) never did, so the fold's own output mask must be empty"
        );
        assert_eq!(
            masks[consumer.0 as usize], 0,
            "a downstream consumer of a fold's output must not inherit a symbol the fold's \
             own output already dropped"
        );
    }

    /// The per-axis table itself, not just its whole-node aggregate: a
    /// leaf's mask is exactly its own declared extents, axis for axis, and a
    /// `Keep::Reduce` fold's per-axis output table has exactly as many
    /// entries as its `out_map` names — the reduced axis is genuinely
    /// ABSENT, not present with a zero bit.
    #[test]
    fn symbol_dependency_output_masks_are_indexed_per_axis_not_per_node() {
        let mut program = Vec::new();
        let matrix = leaf(&mut program, &[Extent::Symbolic(2), Extent::Static(8)]);
        let sum = append(
            &mut program,
            Op::Reduce(Reduce {
                dtype: DType::FLOAT32,
                body: ScalarOp::Add,
                init: ReduceInit::Zero,
                operand: matrix,
                in_map: IndexMap::Affine(map::projection(2, &[0, 1])),
                out_map: IndexMap::Affine(map::projection(2, &[0])),
                keep: Keep::Reduce,
                name: None,
            }),
        );
        let masks = symbol_dependency_output_masks(&program);
        assert_eq!(masks[matrix.0 as usize], alloc::vec![1u64 << 2, 0]);
        assert_eq!(
            masks[sum.0 as usize],
            alloc::vec![1u64 << 2],
            "row axis survives Keep::Reduce's projection and carries its symbol"
        );
    }

    /// [`symbol_dependency_iteration_mask`] is the WIDER, pre-projection
    /// counterpart the output table above deliberately narrows away from —
    /// a caller sizing a fold's own loop (not its output shape) needs the
    /// contracted axis's symbol back, even though the output mask correctly
    /// dropped it.
    #[test]
    fn symbol_dependency_iteration_mask_keeps_the_axis_the_output_mask_drops() {
        let mut program = Vec::new();
        let matrix = leaf(&mut program, &[Extent::Static(4), Extent::Symbolic(1)]);
        let reduce = Reduce {
            dtype: DType::FLOAT32,
            body: ScalarOp::Add,
            init: ReduceInit::Zero,
            operand: matrix,
            in_map: IndexMap::Affine(map::projection(2, &[0, 1])),
            out_map: IndexMap::Affine(map::projection(2, &[0])),
            keep: Keep::Reduce,
            name: None,
        };
        let sum = append(&mut program, Op::Reduce(reduce.clone()));

        let output_masks = symbol_dependency_output_masks(&program);
        assert_eq!(
            output_masks[sum.0 as usize],
            alloc::vec![0u64],
            "column axis (symbol 1) was contracted away"
        );
        let iteration_mask = symbol_dependency_iteration_mask(&reduce, &output_masks);
        assert_eq!(
            iteration_mask,
            1 << 1,
            "the full pre-reduction iteration space still walks the contracted column axis"
        );
    }

    proptest::proptest! {
        /// A node's mask equals the union of its own operands' masks OR-ed
        /// with any symbols it declares itself — the invariant
        /// [`symbol_dependency_masks`]'s own doc states, checked over
        /// randomly generated symbol assignments on the fixed
        /// `matmul_program` shape (varying WHICH symbols the two leaves
        /// declare, not the program's topology, keeps every generated case a
        /// well-formed program without a bespoke random-program generator).
        #[test]
        fn masks_compose_as_the_union_of_operand_masks(
            lhs_symbol in 0u16..8,
            rhs_symbol in 0u16..8,
        ) {
            let mut program = Vec::new();
            let lhs = leaf(&mut program, &[Extent::Symbolic(lhs_symbol), Extent::Static(768)]);
            let rhs = leaf(&mut program, &[Extent::Static(768), Extent::Symbolic(rhs_symbol)]);
            let lhs_map = IndexMap::Affine(map::projection(3, &[0, 2]));
            let rhs_map = IndexMap::Affine(map::projection(3, &[2, 1]));
            let product = append(
                &mut program,
                Op::Elementwise {
                    dtype: DType::FLOAT32,
                    body: ScalarOp::Multiply,
                    operands: alloc::vec![(lhs, lhs_map), (rhs, rhs_map)],
                    name: None,
                },
            );
            let sum = append(
                &mut program,
                Op::Reduce(Reduce {
                    dtype: DType::FLOAT32,
                    body: ScalarOp::Add,
                    init: ReduceInit::Zero,
                    operand: product,
                    in_map: IndexMap::Affine(map::projection(3, &[0, 1, 2])),
                    out_map: IndexMap::Affine(map::projection(3, &[0, 1])),
                    keep: Keep::Reduce,
                    name: None,
                }),
            );

            let masks = symbol_dependency_masks(&program);
            let expected_leaf_union = (1u64 << lhs_symbol) | (1u64 << rhs_symbol);
            proptest::prop_assert_eq!(masks[product.0 as usize], expected_leaf_union);
            proptest::prop_assert_eq!(
                masks[sum.0 as usize],
                masks[product.0 as usize],
                "reduce's mask must equal its sole operand's mask"
            );
        }

        /// The axis-drop property, generalized over WHICH axis carries the
        /// symbol: a `Keep::Reduce` fold over a two-axis matrix, contracting
        /// axis 1, must carry the symbol in its output mask exactly when the
        /// symbol lives on axis 0 (the surviving axis) and never when it
        /// lives on axis 1 (the contracted one) — the property the fix in
        /// this slice exists to establish, independent of any one hand-picked
        /// axis assignment.
        #[test]
        fn a_reduce_output_mask_carries_a_symbol_iff_it_lives_on_a_surviving_axis(
            symbol in 0u16..8,
            symbol_on_row_axis in proptest::bool::ANY,
        ) {
            let mut program = Vec::new();
            let shape = if symbol_on_row_axis {
                [Extent::Symbolic(symbol), Extent::Static(8)]
            } else {
                [Extent::Static(4), Extent::Symbolic(symbol)]
            };
            let matrix = leaf(&mut program, &shape);
            let sum = append(
                &mut program,
                Op::Reduce(Reduce {
                    dtype: DType::FLOAT32,
                    body: ScalarOp::Add,
                    init: ReduceInit::Zero,
                    operand: matrix,
                    in_map: IndexMap::Affine(map::projection(2, &[0, 1])),
                    out_map: IndexMap::Affine(map::projection(2, &[0])),
                    keep: Keep::Reduce,
                    name: None,
                }),
            );

            let masks = symbol_dependency_masks(&program);
            let expected = if symbol_on_row_axis { 1u64 << symbol } else { 0 };
            proptest::prop_assert_eq!(masks[sum.0 as usize], expected);
        }
    }
}
