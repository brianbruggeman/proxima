//! The adjoint transform: forward program plus a scalar loss node in,
//! adjoint program out. [`differentiate`] is the direct-call surface — a
//! plain `&[Op] -> Result<Differentiated, AutogradError>` function, no
//! `.await` needed at a straight-line call site. [`Differentiate`] is the
//! same core wearing this workspace's uniform algebra shape: a
//! [`proxima_primitives::pipe::Pipe`] whose `call` delegates straight to
//! `differentiate`, exactly the relationship
//! `proxima_tensor::shape::ShapeTable`'s own `Pipe` impl
//! (`proxima-tensor/src/shape.rs:292-304`) has to `shape::infer`'s
//! free-function loop over it — the incremental/whole-program primitive
//! wears `Pipe`, the batch convenience is a plain function. Both surfaces
//! exist for the same reason `proxima_tensor::spec::ProgramSpec` exposes a
//! builder AND a plain struct: pick whichever fits the call site, they are
//! the same value.
//!
//! One rule per [`Op`] form:
//!
//! - **`Elementwise` is elementwise.** Each operand gets the local partial
//!   derivative of `body` times the incoming gradient, still at the node's
//!   own iteration space, then routed back into that operand's native
//!   shape through its own [`IndexMap`] — see `route_contribution` (private).
//! - **`Reduce(Add)` broadcasts** the incoming gradient back across every
//!   iteration point.
//! - **`Reduce(Multiply)` divides.** `d(prod x)/dx_i = (prod x)/x_i`, so the
//!   contribution at each position is `gradient * output / x_i` -- the
//!   reduce's own already-computed output broadcast back the same way
//!   `Add`'s rule broadcasts `gradient`, then divided by that position's own
//!   input. Undefined (produces `inf`/`NaN`) where `x_i` is exactly zero;
//!   see the private `differentiate_reduce`'s own comment on that arm.
//! - **`Reduce(Maximum)`/`Reduce(Minimum)` mask-route** the incoming
//!   gradient to the argmax/argmin position only — the reduce's own
//!   already-computed output is broadcast back and compared against the
//!   operand with `Equal`, then multiplied in: `ScalarOp::Equal` +
//!   `ScalarOp::Multiply` + `Reduce(Add)`, the same three-primitive shape
//!   `proxima-tensor/src/cpu.rs:16062`'s
//!   `scatter_add_into_a_known_destination_via_mask_composition` test
//!   proves for scatter-add. Ties route the full gradient to every tied
//!   position (matches TensorFlow's `reduce_max` gradient; PyTorch instead
//!   picks one argmax kernel-side — either is a defensible convention,
//!   this crate documents the one it picked).
//! - **`Keep::Scan`** has a materially different derivation (a reversed
//!   prefix-sum for `Add`; no known closed form here for `Maximum`), and is
//!   rejected with [`AutogradError::ScanAdjointUnsupported`] rather than
//!   silently mishandled.
//! - **A gathered (`IndexMap::Computed`) operand's adjoint needs no scatter
//!   at all to *compute*.** `differentiate_elementwise`'s per-operand
//!   contribution is already produced at the *consuming* iteration space —
//!   `table[ids[s], d]`'s own `(s, d)` shape — which is exactly the compact
//!   `[len(ids), row_len]` gradient a caller needs, not the operand's full
//!   `[vocab, row_len]` shape. `route_contribution` (private) hands that
//!   contribution back as a [`GatheredContribution`] (paired with the same
//!   `indices` node the forward gather read from) instead of forcing it
//!   through `proxima-tensor/src/cpu.rs:16062`'s dense mask-composition
//!   scatter-add, which is `O(destination x source)` — at embedding scale
//!   (vocab 128k, 4k touched rows) that is 524M mask elements to place 4k
//!   rows. *Applying* a [`GatheredContribution`] back onto its full operand
//!   — the step this crate stops short of, the same way it already stops
//!   short of writing a trained parameter buffer back to disk — is
//!   `O(len(ids) x row_len)`, not `O(vocab x len(ids))`, via
//!   [`crate::sparse::dedupe_and_sum_rows`] plus the existing
//!   [`crate::optimizer::adam_step`] run at a rank sized to the *unique*
//!   touched rows, not the full vocab. See this crate's own report for the
//!   worked example and the element count at realistic dims.
//! - **`Reduce` directly over a gathered operand** (`Reduce::in_map` itself
//!   data-dependent — summing gathered rows before this crate's own
//!   `Reduce` adjoint reuses that same `in_map` as the backward node's
//!   `out_map`) is a materially different derivation from the elementwise
//!   case above: it would need shape.rs's data-dependent-`out_map` gate
//!   (`proxima-tensor/src/shape.rs:166-171`) taught a new lowering, not just
//!   a compact host-side buffer, so it stays out of scope and is rejected
//!   with [`AutogradError::ReduceOverGatherUnsupported`] rather than
//!   silently building a backward program shape.rs would only reject later,
//!   at evaluation time, with no adjoint-specific diagnosis.
//! - **A non-pure-projection operand map** (a head-group merge `2*i1 + i2`, a
//!   rope interleave `2*i2 + 1`, a convolution window: multi-term or
//!   non-unit-coefficient) cannot be reused as a backward `Reduce`'s `out_map`
//!   — `proxima-tensor/src/shape.rs:437-453` rejects any such `out_map` — so
//!   `crate::affine_scatter` composes the scatter-add along the map from
//!   `Iota`/`Equal`/`Multiply` and a pure-projection `Reduce(Add)`; a pure
//!   projection keeps the direct `Reduce(Add)`. An `Elementwise` operand map
//!   that cannot be lowered that way (an axis leaving the operand's extent),
//!   or a `Reduce::in_map` whose iteration extents stay unresolved, is
//!   rejected with [`AutogradError::NonProjectionOperandMap`]; a
//!   `Reduce::in_map` of this kind (a tiled `2*i + k` read) otherwise takes
//!   the same rule through `route_through_in_map`.

use alloc::collections::BTreeSet;
use alloc::vec;
use alloc::vec::Vec;
use core::future::Future;

use proxima_numeric::DType;
use proxima_primitives::pipe::Pipe;
use proxima_tensor::map::{AxisIndex, IndexMap, IndexPattern};
use proxima_tensor::op::{Keep, NodeId, Op, Reduce, ReduceInit, ScalarOp};
use proxima_tensor::shape::Shapes;

use crate::affine_scatter;
use crate::error::AutogradError;
use crate::expr;

/// One gathered operand's adjoint contribution, before anything scatters it
/// back onto the operand's full shape.
///
/// `values` is already the correct, compact gradient — computing it needed
/// no scatter at all, since `route_contribution` (private) hands back the
/// contribution exactly as produced at the *consuming* iteration space
/// (`table[ids[s], d]`'s own `(s, d)` shape), not the operand's own
/// `[vocab, row_len]` shape. `indices` is the same [`NodeId`] the forward
/// gather's [`IndexMap::Computed::indices`] read its row selector from, so
/// `values`'s row `n` belongs at the operand row named by `indices`'s
/// element `n`. `gathered_dim` is the operand axis the forward gather
/// selected (`IndexMap::Computed::gathered_dim`) — [`crate::sparse`]'s
/// helpers assume this is `0` (the operand's leading axis, the canonical
/// embedding-table layout); a caller with a non-leading gathered axis must
/// permute before applying.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GatheredContribution {
    pub values: NodeId,
    pub indices: NodeId,
    pub gathered_dim: u16,
}

/// The forward program's own nodes (unchanged, same indices) plus every
/// adjoint node this transform appended, the gradient node for each
/// [`Op::Input`] the loss actually depends on densely, and every gathered
/// operand's compact [`GatheredContribution`].
///
/// Bundling `program` and `gradients` in one value — rather than returning
/// a bare `(Vec<Op>, Vec<(NodeId, NodeId)>)` tuple — closes a real hazard:
/// without it, a caller could pass a `gradients` list computed against one
/// program alongside an unrelated, later-edited `program` value, and
/// `NodeId` is a plain index, so that mismatch would not be a compile
/// error. Moving them together removes that failure mode; it is not
/// grouping for its own sake — see this crate's own report for the "what
/// can a caller do that they could not before" check applied here.
pub struct Differentiated {
    pub program: Vec<Op>,
    pub loss: NodeId,
    gradients: Vec<(NodeId, NodeId)>,
    gathered: Vec<(NodeId, GatheredContribution)>,
}

impl Differentiated {
    fn input_named(&self, name: &str) -> Option<NodeId> {
        self.program
            .iter()
            .enumerate()
            .find_map(|(index, op)| match op {
                Op::Input {
                    name: Some(candidate),
                    ..
                } if candidate == name => Some(NodeId(index as u32)),
                _ => None,
            })
    }

    /// The dense gradient node for `node`, if the loss depends on it
    /// through at least one non-gathered (`IndexMap::Affine`) read. A node
    /// read *only* through a gather has no entry here — see
    /// [`Self::gathered_gradients_of`] instead. Covers every [`Op::Input`]
    /// the loss reaches, plus any non-input node named in the `wanted` list
    /// of [`differentiate_wanted`].
    #[must_use]
    pub fn gradient_of(&self, node: NodeId) -> Option<NodeId> {
        self.gradients
            .iter()
            .find(|(candidate, _)| *candidate == node)
            .map(|(_, gradient)| *gradient)
    }

    /// The gradient node for the [`Op::Input`] named `name` — the
    /// gradient-to-parameter binding this crate's scope asks for.
    /// `Op::Input::name` is already how weights load
    /// (`proxima-tensor/src/op.rs:181`) and how
    /// [`proxima_tensor::cpu::evaluate_named_with_binder`] binds values back in; this
    /// is a lookup over that same name, not a second tree structure.
    #[must_use]
    pub fn gradient_of_named(&self, name: &str) -> Option<NodeId> {
        self.input_named(name)
            .and_then(|node| self.gradient_of(node))
    }

    /// Every [`GatheredContribution`] recorded for `node` — one per forward
    /// site that gathered `node` as an `IndexMap::Computed` operand. Most
    /// programs gather a given table exactly once, so this is usually a
    /// single-element iterator, but nothing here assumes that: a table read
    /// by two separate gathers yields two contributions, both legitimate,
    /// neither one silently dropped.
    pub fn gathered_gradients_of(
        &self,
        node: NodeId,
    ) -> impl Iterator<Item = GatheredContribution> + '_ {
        self.gathered
            .iter()
            .filter(move |(candidate, _)| *candidate == node)
            .map(|(_, contribution)| *contribution)
    }

    /// [`Self::gathered_gradients_of`], looked up by the operand's
    /// [`Op::Input::name`] instead of its [`NodeId`] — the same convenience
    /// [`Self::gradient_of_named`] gives the dense case.
    pub fn gathered_gradients_of_named(
        &self,
        name: &str,
    ) -> impl Iterator<Item = GatheredContribution> + '_ {
        let node = self.input_named(name);
        self.gathered
            .iter()
            .filter(move |(candidate, _)| Some(*candidate) == node)
            .map(|(_, contribution)| *contribution)
    }
}

/// See this module's own doc for the rule per [`Op`] form.
pub fn differentiate(
    program: &[Op],
    loss: NodeId,
    shapes: &Shapes,
) -> Result<Differentiated, AutogradError> {
    differentiate_core(program, loss, None, shapes)
}

/// [`differentiate`], scoped to the [`Op::Input`] nodes named in `wanted`.
///
/// Every gradient `differentiate` would compute is still computed here — the
/// backward walk still visits every reachable node, and every wanted input's
/// gradient is bit-identical to what `differentiate` would produce for it
/// (same nodes, same order, same values). The only thing this function omits
/// is the *final* routing step into an [`Op::Input`] that is not in `wanted`:
/// the small `expr::reduce`/`accumulate` call that would otherwise
/// materialize that input's own gradient buffer and then have it go unread.
/// A shared intermediate node feeding both a wanted and an unwanted input
/// (e.g. a matmul's product feeding both a weight's gradient and the layer's
/// data gradient) is untouched — inputs are always leaves in this reverse
/// walk (`Op::Input`'s own match arm never recurses further), so gating only
/// at the leaf-routing sites (`route_contribution`'s two arms and
/// `differentiate_reduce`'s own direct accumulate) is exactly "skip the
/// final routing into unwanted inputs and nothing upstream of it" — no
/// separate liveness pass is needed because inputs never have downstream
/// adjoint work to prune in the first place.
///
/// See `proxima-tensor/docs/discipline.md` ROW 161/162: `differentiate`
/// unconditionally backprops through every reachable [`Op::Input`], including
/// training data the caller's own `rebind` list never reads back
/// (`train::train_step`'s own `grad_x` case) — this is the scoped surface
/// `train_step`/`fit` reach for instead, requesting gradients only for the
/// parameter+state inputs they actually rebind.
///
/// # Errors
///
/// Same as [`differentiate`].
#[must_use = "Result must be checked"]
pub fn differentiate_wanted(
    program: &[Op],
    loss: NodeId,
    wanted: &[NodeId],
    shapes: &Shapes,
) -> Result<Differentiated, AutogradError> {
    let wanted: BTreeSet<NodeId> = wanted.iter().copied().collect();
    differentiate_core(program, loss, Some(&wanted), shapes)
}

fn differentiate_core(
    program: &[Op],
    loss: NodeId,
    wanted: Option<&BTreeSet<NodeId>>,
    shapes: &Shapes,
) -> Result<Differentiated, AutogradError> {
    let covered = shapes.extents().len();
    if covered < program.len() {
        return Err(AutogradError::ShapesShort {
            program: program.len(),
            shapes: covered,
        });
    }
    let loss_index = loss.0 as usize;
    if loss_index >= program.len() {
        return Err(AutogradError::UnknownLoss(loss));
    }

    let loss_rank = shapes.of(loss).len();
    if loss_rank != 0 {
        return Err(AutogradError::LossNotScalar {
            node: loss,
            rank: loss_rank,
        });
    }

    let mut new_program: Vec<Op> = program[..=loss_index].to_vec();
    let mut grad_of: Vec<Option<NodeId>> = vec![None; loss_index + 1];
    let mut gathered_of: Vec<Vec<GatheredContribution>> = vec![Vec::new(); loss_index + 1];
    grad_of[loss_index] = Some(expr::constant(&mut new_program, DType::FLOAT32, 1.0));

    for index in (0..=loss_index).rev() {
        let Some(gradient) = grad_of[index] else {
            continue;
        };
        let node = NodeId(index as u32);
        match &program[index] {
            Op::Input { .. } | Op::Iota { .. } | Op::Constant { .. } => {}
            Op::Elementwise {
                dtype,
                body,
                operands,
                ..
            } => differentiate_elementwise(
                &mut new_program,
                &mut grad_of,
                &mut gathered_of,
                program,
                shapes,
                node,
                *dtype,
                *body,
                operands,
                gradient,
                wanted,
            )?,
            Op::Reduce(reduce) => differentiate_reduce(
                &mut new_program,
                &mut grad_of,
                program,
                shapes,
                node,
                reduce,
                gradient,
                wanted,
            )?,
        }
    }

    // `program[..=loss_index]`, not the full `program` slice: `grad_of` is
    // sized `loss_index + 1` on purpose (this crate's own differentiate
    // never needs a node past the loss to compute anything), and a caller
    // is free to hand `differentiate` a `program` that keeps growing PAST
    // `loss` -- e.g. a second, later loss node on the same forward graph
    // (`proxima-autograd/tests/actor_critic.rs`'s two-loss-node actor-critic
    // program). Indexing `grad_of` by every `Op::Input` in the FULL
    // `program` would walk off the end of `grad_of` the moment any such
    // later node existed.
    // ROW 237: the reduce-body-Add adjoint arm above materializes a
    // same-shape zero-anchor `Add` purely so shape inference can resolve
    // every axis (`expr::broadcast_anchor`'s own doc); when the very next
    // node is a `Multiply` that already resolves the same axes from its
    // other operand, the anchor buys nothing at runtime and its own reduce
    // consumer inherits a non-broadcast (real, materialized) operand stride
    // that a downstream GEMM tile's row-invariance gate then declines. Run
    // once over the whole differentiated program, not per-arm above, since
    // every `ScalarOp::Add`/`Maximum`/`Minimum`/`Multiply` reduce-body arm
    // builds the identical `(gradient, anchor)` shape.
    expr::eliminate_broadcast_anchor_adds(&mut new_program);

    let gradients = program[..=loss_index]
        .iter()
        .enumerate()
        .filter(|(index, operation)| {
            matches!(operation, Op::Input { .. })
                || wanted.is_some_and(|set| set.contains(&NodeId(*index as u32)))
        })
        .filter_map(|(index, _)| grad_of[index].map(|gradient| (NodeId(index as u32), gradient)))
        .collect();

    let gathered = gathered_of
        .into_iter()
        .enumerate()
        .flat_map(|(index, contributions)| {
            contributions
                .into_iter()
                .map(move |contribution| (NodeId(index as u32), contribution))
        })
        .collect();

    Ok(Differentiated {
        program: new_program,
        loss,
        gradients,
        gathered,
    })
}

fn accumulate(
    program: &mut Vec<Op>,
    grad_of: &mut [Option<NodeId>],
    dtype: DType,
    rank: u16,
    node_index: usize,
    contribution: NodeId,
) {
    grad_of[node_index] = Some(match grad_of[node_index] {
        None => contribution,
        Some(existing) => {
            let full = expr::identity(rank);
            expr::binary(
                program,
                dtype,
                ScalarOp::Add,
                (existing, full.clone()),
                (contribution, full),
            )
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn differentiate_elementwise(
    program: &mut Vec<Op>,
    grad_of: &mut [Option<NodeId>],
    gathered_of: &mut [Vec<GatheredContribution>],
    original_program: &[Op],
    shapes: &Shapes,
    node: NodeId,
    dtype: DType,
    body: ScalarOp,
    operands: &[(NodeId, IndexMap)],
    gradient: NodeId,
    wanted: Option<&BTreeSet<NodeId>>,
) -> Result<(), AutogradError> {
    let iter_rank = shapes.of(node).len() as u16;
    let full = expr::identity(iter_rank);
    let broadcast = expr::broadcast(iter_rank);

    let contributions: Vec<Option<NodeId>> = match body {
        ScalarOp::Identity => vec![Some(gradient)],
        ScalarOp::Negate => {
            vec![Some(expr::unary(
                program,
                dtype,
                ScalarOp::Negate,
                (gradient, full),
            ))]
        }
        ScalarOp::Add => vec![Some(gradient), Some(gradient)],
        ScalarOp::Subtract => {
            let negated = expr::unary(program, dtype, ScalarOp::Negate, (gradient, full.clone()));
            vec![Some(gradient), Some(negated)]
        }
        ScalarOp::Multiply => {
            let (a, map_a) = operands[0].clone();
            let (b, map_b) = operands[1].clone();
            let grad_a = expr::binary(
                program,
                dtype,
                ScalarOp::Multiply,
                (gradient, full.clone()),
                (b, map_b),
            );
            let grad_b = expr::binary(
                program,
                dtype,
                ScalarOp::Multiply,
                (gradient, full),
                (a, map_a),
            );
            vec![Some(grad_a), Some(grad_b)]
        }
        ScalarOp::Divide => {
            let (a, map_a) = operands[0].clone();
            let (b, map_b) = operands[1].clone();
            let recip_b = expr::unary(program, dtype, ScalarOp::Reciprocal, (b, map_b.clone()));
            let grad_a = expr::binary(
                program,
                dtype,
                ScalarOp::Multiply,
                (gradient, full.clone()),
                (recip_b, full.clone()),
            );
            let b_squared = expr::binary(
                program,
                dtype,
                ScalarOp::Multiply,
                (b, map_b.clone()),
                (b, map_b),
            );
            let neg_a = expr::unary(program, dtype, ScalarOp::Negate, (a, map_a));
            let recip_b_squared = expr::unary(
                program,
                dtype,
                ScalarOp::Reciprocal,
                (b_squared, full.clone()),
            );
            let slope = expr::binary(
                program,
                dtype,
                ScalarOp::Multiply,
                (neg_a, full.clone()),
                (recip_b_squared, full.clone()),
            );
            let grad_b = expr::binary(
                program,
                dtype,
                ScalarOp::Multiply,
                (gradient, full.clone()),
                (slope, full),
            );
            vec![Some(grad_a), Some(grad_b)]
        }
        ScalarOp::Maximum => {
            maximum_minimum_grads(program, dtype, operands, gradient, &full, &broadcast, true)
        }
        ScalarOp::Minimum => {
            maximum_minimum_grads(program, dtype, operands, gradient, &full, &broadcast, false)
        }
        ScalarOp::Reciprocal => {
            let out_squared = expr::binary(
                program,
                dtype,
                ScalarOp::Multiply,
                (node, full.clone()),
                (node, full.clone()),
            );
            let neg_out_squared = expr::unary(
                program,
                dtype,
                ScalarOp::Negate,
                (out_squared, full.clone()),
            );
            vec![Some(expr::binary(
                program,
                dtype,
                ScalarOp::Multiply,
                (gradient, full.clone()),
                (neg_out_squared, full),
            ))]
        }
        ScalarOp::Exponential => {
            vec![Some(expr::binary(
                program,
                dtype,
                ScalarOp::Multiply,
                (gradient, full.clone()),
                (node, full),
            ))]
        }
        ScalarOp::Logarithm => {
            let (x, map_x) = operands[0].clone();
            let recip = expr::unary(program, dtype, ScalarOp::Reciprocal, (x, map_x));
            vec![Some(expr::binary(
                program,
                dtype,
                ScalarOp::Multiply,
                (gradient, full.clone()),
                (recip, full),
            ))]
        }
        ScalarOp::SquareRoot => {
            let two = expr::constant(program, dtype, 2.0);
            let denominator = expr::binary(
                program,
                dtype,
                ScalarOp::Multiply,
                (two, broadcast),
                (node, full.clone()),
            );
            let recip = expr::unary(
                program,
                dtype,
                ScalarOp::Reciprocal,
                (denominator, full.clone()),
            );
            vec![Some(expr::binary(
                program,
                dtype,
                ScalarOp::Multiply,
                (gradient, full.clone()),
                (recip, full),
            ))]
        }
        ScalarOp::Tanh => {
            let squared = expr::binary(
                program,
                dtype,
                ScalarOp::Multiply,
                (node, full.clone()),
                (node, full.clone()),
            );
            let one = expr::constant(program, dtype, 1.0);
            let slope = expr::binary(
                program,
                dtype,
                ScalarOp::Subtract,
                (one, broadcast),
                (squared, full.clone()),
            );
            vec![Some(expr::binary(
                program,
                dtype,
                ScalarOp::Multiply,
                (gradient, full.clone()),
                (slope, full),
            ))]
        }
        ScalarOp::Erf => {
            let (x, map_x) = operands[0].clone();
            let coefficient =
                expr::constant(program, dtype, 2.0 / libm::sqrtf(core::f32::consts::PI));
            let x_squared = expr::binary(
                program,
                dtype,
                ScalarOp::Multiply,
                (x, map_x.clone()),
                (x, map_x),
            );
            let neg_x_squared =
                expr::unary(program, dtype, ScalarOp::Negate, (x_squared, full.clone()));
            let exponentiated = expr::unary(
                program,
                dtype,
                ScalarOp::Exponential,
                (neg_x_squared, full.clone()),
            );
            let slope = expr::binary(
                program,
                dtype,
                ScalarOp::Multiply,
                (coefficient, broadcast),
                (exponentiated, full.clone()),
            );
            vec![Some(expr::binary(
                program,
                dtype,
                ScalarOp::Multiply,
                (gradient, full.clone()),
                (slope, full),
            ))]
        }
        ScalarOp::Sin => {
            let (x, map_x) = operands[0].clone();
            let cosine = expr::unary(program, dtype, ScalarOp::Cos, (x, map_x));
            vec![Some(expr::binary(
                program,
                dtype,
                ScalarOp::Multiply,
                (gradient, full.clone()),
                (cosine, full),
            ))]
        }
        ScalarOp::Cos => {
            let (x, map_x) = operands[0].clone();
            let sine = expr::unary(program, dtype, ScalarOp::Sin, (x, map_x));
            let negated = expr::unary(program, dtype, ScalarOp::Negate, (sine, full.clone()));
            vec![Some(expr::binary(
                program,
                dtype,
                ScalarOp::Multiply,
                (gradient, full.clone()),
                (negated, full),
            ))]
        }
        ScalarOp::Tan => {
            let squared = expr::binary(
                program,
                dtype,
                ScalarOp::Multiply,
                (node, full.clone()),
                (node, full.clone()),
            );
            let one = expr::constant(program, dtype, 1.0);
            let slope = expr::binary(
                program,
                dtype,
                ScalarOp::Add,
                (one, broadcast),
                (squared, full.clone()),
            );
            vec![Some(expr::binary(
                program,
                dtype,
                ScalarOp::Multiply,
                (gradient, full.clone()),
                (slope, full),
            ))]
        }
        ScalarOp::Asin => {
            let slope = reciprocal_root_of_one_minus_square(
                program,
                dtype,
                operands[0].clone(),
                &full,
                broadcast,
            );
            vec![Some(expr::binary(
                program,
                dtype,
                ScalarOp::Multiply,
                (gradient, full.clone()),
                (slope, full),
            ))]
        }
        ScalarOp::Acos => {
            let slope = reciprocal_root_of_one_minus_square(
                program,
                dtype,
                operands[0].clone(),
                &full,
                broadcast,
            );
            let negated = expr::unary(program, dtype, ScalarOp::Negate, (slope, full.clone()));
            vec![Some(expr::binary(
                program,
                dtype,
                ScalarOp::Multiply,
                (gradient, full.clone()),
                (negated, full),
            ))]
        }
        ScalarOp::Atan => {
            let (operand, map_operand) = operands[0].clone();
            let squared = expr::binary(
                program,
                dtype,
                ScalarOp::Multiply,
                (operand, map_operand.clone()),
                (operand, map_operand),
            );
            let one = expr::constant(program, dtype, 1.0);
            let denominator = expr::binary(
                program,
                dtype,
                ScalarOp::Add,
                (one, broadcast),
                (squared, full.clone()),
            );
            let slope = expr::unary(
                program,
                dtype,
                ScalarOp::Reciprocal,
                (denominator, full.clone()),
            );
            vec![Some(expr::binary(
                program,
                dtype,
                ScalarOp::Multiply,
                (gradient, full.clone()),
                (slope, full),
            ))]
        }
        ScalarOp::Sinh => {
            let slope = expr::unary(program, dtype, ScalarOp::Cosh, operands[0].clone());
            vec![Some(expr::binary(
                program,
                dtype,
                ScalarOp::Multiply,
                (gradient, full.clone()),
                (slope, full),
            ))]
        }
        ScalarOp::Cosh => {
            let slope = expr::unary(program, dtype, ScalarOp::Sinh, operands[0].clone());
            vec![Some(expr::binary(
                program,
                dtype,
                ScalarOp::Multiply,
                (gradient, full.clone()),
                (slope, full),
            ))]
        }
        ScalarOp::Asinh => {
            let slope = reciprocal_root_of_square_with_one(
                program,
                dtype,
                operands[0].clone(),
                &full,
                broadcast,
                ScalarOp::Add,
            );
            vec![Some(expr::binary(
                program,
                dtype,
                ScalarOp::Multiply,
                (gradient, full.clone()),
                (slope, full),
            ))]
        }
        ScalarOp::Acosh => {
            let slope = reciprocal_root_of_square_with_one(
                program,
                dtype,
                operands[0].clone(),
                &full,
                broadcast,
                ScalarOp::Subtract,
            );
            vec![Some(expr::binary(
                program,
                dtype,
                ScalarOp::Multiply,
                (gradient, full.clone()),
                (slope, full),
            ))]
        }
        ScalarOp::Atanh => {
            let (operand, map_operand) = operands[0].clone();
            let squared = expr::binary(
                program,
                dtype,
                ScalarOp::Multiply,
                (operand, map_operand.clone()),
                (operand, map_operand),
            );
            let one = expr::constant(program, dtype, 1.0);
            let denominator = expr::binary(
                program,
                dtype,
                ScalarOp::Subtract,
                (one, broadcast),
                (squared, full.clone()),
            );
            let slope = expr::unary(
                program,
                dtype,
                ScalarOp::Reciprocal,
                (denominator, full.clone()),
            );
            vec![Some(expr::binary(
                program,
                dtype,
                ScalarOp::Multiply,
                (gradient, full.clone()),
                (slope, full),
            ))]
        }
        ScalarOp::Greater
        | ScalarOp::Equal
        | ScalarOp::Floor
        | ScalarOp::Ceil
        | ScalarOp::RoundEven
        | ScalarOp::Trunc => operands.iter().map(|_| None).collect(),
        ScalarOp::And
        | ScalarOp::Or
        | ScalarOp::Xor
        | ScalarOp::Not
        | ScalarOp::ShiftLeft
        | ScalarOp::ShiftRight
        | ScalarOp::BitCast => {
            return Err(AutogradError::UnsupportedElementwiseBody { node, body });
        }
        ScalarOp::Select => {
            let (condition, condition_map) = operands[0].clone();
            let true_mask = expr::binary(
                program,
                dtype,
                ScalarOp::Multiply,
                (gradient, full.clone()),
                (condition, condition_map.clone()),
            );
            // `condition_map` may broadcast over an axis (a causal mask
            // shared across every attention head, say) that this Select's
            // OTHER operands do not, so anchoring `one` at a bare rank-0
            // broadcast can leave that axis unconstrained even though the
            // forward `Select` itself lowered fine (`scaled`'s full-rank
            // operand covered it there) -- see `broadcast_anchor`'s own doc.
            let one = expr::broadcast_anchor(program, dtype, shapes.of(node), 1.0);
            let inverse_condition = expr::binary(
                program,
                dtype,
                ScalarOp::Subtract,
                (one, full.clone()),
                (condition, condition_map),
            );
            let false_mask = expr::binary(
                program,
                dtype,
                ScalarOp::Multiply,
                (gradient, full.clone()),
                (inverse_condition, full),
            );
            vec![None, Some(true_mask), Some(false_mask)]
        }
    };

    for (operand, contribution) in operands.iter().zip(contributions) {
        let Some(contribution) = contribution else {
            continue;
        };
        route_contribution(
            program,
            grad_of,
            gathered_of,
            original_program,
            shapes,
            node,
            operand,
            contribution,
            iter_rank,
            wanted,
        )?;
    }
    Ok(())
}

/// `true` when `node` is an [`Op::Input`] `differentiate_wanted` was NOT
/// asked for — the only case a leaf-routing site may skip. `wanted == None`
/// (plain [`differentiate`]) never skips anything, matching its documented
/// "backprop through every reachable `Op::Input`" contract.
fn is_unwanted_input(
    original_program: &[Op],
    wanted: Option<&BTreeSet<NodeId>>,
    node: NodeId,
) -> bool {
    let Some(wanted) = wanted else { return false };
    matches!(original_program[node.0 as usize], Op::Input { .. }) && !wanted.contains(&node)
}

/// `Maximum`/`Minimum` route the incoming gradient entirely to the operand
/// that produced the result; ties favor the first operand (`a`) for both —
/// see this module's own doc for the convention.
#[allow(clippy::too_many_arguments)]
fn reciprocal_root_of_one_minus_square(
    program: &mut Vec<Op>,
    dtype: DType,
    operand: (NodeId, IndexMap),
    full: &IndexMap,
    broadcast: IndexMap,
) -> NodeId {
    let (x, map_x) = operand;
    let squared = expr::binary(
        program,
        dtype,
        ScalarOp::Multiply,
        (x, map_x.clone()),
        (x, map_x),
    );
    let one = expr::constant(program, dtype, 1.0);
    let remainder = expr::binary(
        program,
        dtype,
        ScalarOp::Subtract,
        (one, broadcast),
        (squared, full.clone()),
    );
    let root = expr::unary(
        program,
        dtype,
        ScalarOp::SquareRoot,
        (remainder, full.clone()),
    );
    expr::unary(program, dtype, ScalarOp::Reciprocal, (root, full.clone()))
}

fn reciprocal_root_of_square_with_one(
    program: &mut Vec<Op>,
    dtype: DType,
    operand: (NodeId, IndexMap),
    full: &IndexMap,
    broadcast: IndexMap,
    body: ScalarOp,
) -> NodeId {
    let (x, map_x) = operand;
    let squared = expr::binary(
        program,
        dtype,
        ScalarOp::Multiply,
        (x, map_x.clone()),
        (x, map_x),
    );
    let one = expr::constant(program, dtype, 1.0);
    let radicand = expr::binary(
        program,
        dtype,
        body,
        (squared, full.clone()),
        (one, broadcast),
    );
    let root = expr::unary(
        program,
        dtype,
        ScalarOp::SquareRoot,
        (radicand, full.clone()),
    );
    expr::unary(program, dtype, ScalarOp::Reciprocal, (root, full.clone()))
}

fn maximum_minimum_grads(
    program: &mut Vec<Op>,
    dtype: DType,
    operands: &[(NodeId, IndexMap)],
    gradient: NodeId,
    full: &IndexMap,
    broadcast: &IndexMap,
    is_maximum: bool,
) -> Vec<Option<NodeId>> {
    let (a, map_a) = operands[0].clone();
    let (b, map_b) = operands[1].clone();
    let one = expr::constant(program, dtype, 1.0);

    let second_operand_wins = if is_maximum {
        expr::binary(program, dtype, ScalarOp::Greater, (b, map_b), (a, map_a))
    } else {
        expr::binary(program, dtype, ScalarOp::Greater, (a, map_a), (b, map_b))
    };
    let first_operand_wins = expr::binary(
        program,
        dtype,
        ScalarOp::Subtract,
        (one, broadcast.clone()),
        (second_operand_wins, full.clone()),
    );

    let grad_a = expr::binary(
        program,
        dtype,
        ScalarOp::Multiply,
        (gradient, full.clone()),
        (first_operand_wins, full.clone()),
    );
    let grad_b = expr::binary(
        program,
        dtype,
        ScalarOp::Multiply,
        (gradient, full.clone()),
        (second_operand_wins, full.clone()),
    );
    vec![Some(grad_a), Some(grad_b)]
}

/// Routes one operand's local contribution back into `grad_of` (an
/// `IndexMap::Affine` operand) or `gathered_of` (an `IndexMap::Computed`
/// operand) — see this module's own doc for why the two cases differ.
#[allow(clippy::too_many_arguments)]
fn route_contribution(
    program: &mut Vec<Op>,
    grad_of: &mut [Option<NodeId>],
    gathered_of: &mut [Vec<GatheredContribution>],
    original_program: &[Op],
    shapes: &Shapes,
    consumer: NodeId,
    operand: &(NodeId, IndexMap),
    contribution: NodeId,
    iter_rank: u16,
    wanted: Option<&BTreeSet<NodeId>>,
) -> Result<(), AutogradError> {
    let (operand_node, operand_map) = operand;
    if matches!(
        original_program[operand_node.0 as usize],
        Op::Constant { .. } | Op::Iota { .. }
    ) {
        return Ok(());
    }
    if is_unwanted_input(original_program, wanted, *operand_node) {
        return Ok(());
    }

    let dtype = original_program[operand_node.0 as usize].dtype();

    match operand_map {
        IndexMap::Affine(pattern) => {
            let operand_rank = shapes.of(*operand_node).len() as u16;
            let projected = expr::is_full_extent_projection(
                pattern,
                shapes.of(consumer),
                shapes.of(*operand_node),
            );
            let routed_rank = if projected {
                pattern.axes.len() as u16
            } else {
                operand_rank
            };
            let routed = if projected {
                expr::reduce(
                    program,
                    dtype,
                    ScalarOp::Add,
                    ReduceInit::Zero,
                    contribution,
                    expr::identity(iter_rank),
                    IndexMap::Affine(pattern.clone()),
                )
            } else {
                affine_scatter::scatter_add_along_map(
                    program,
                    dtype,
                    contribution,
                    pattern,
                    shapes.of(consumer),
                    shapes.of(*operand_node),
                )
                .ok_or(AutogradError::NonProjectionOperandMap {
                    node: consumer,
                    operand: *operand_node,
                })?
            };
            accumulate(
                program,
                grad_of,
                dtype,
                routed_rank,
                operand_node.0 as usize,
                routed,
            );
        }
        IndexMap::Computed {
            indices,
            index_map,
            base,
            gathered_dim,
        } => {
            if !expr::is_pure_projection(index_map) {
                return Err(AutogradError::NonProjectionIndexMap {
                    node: consumer,
                    operand: *operand_node,
                });
            }
            let leaf = matches!(original_program[operand_node.0 as usize], Op::Input { .. });
            let transpose = if leaf {
                None
            } else {
                gather_transpose(
                    program,
                    dtype,
                    shapes,
                    contribution,
                    (*indices, index_map, base, *gathered_dim),
                    (*operand_node, iter_rank),
                )
            };
            match transpose {
                Some(routed) => accumulate(
                    program,
                    grad_of,
                    dtype,
                    shapes.of(*operand_node).len() as u16,
                    operand_node.0 as usize,
                    routed,
                ),
                None => gathered_of[operand_node.0 as usize].push(GatheredContribution {
                    values: contribution,
                    indices: *indices,
                    gathered_dim: *gathered_dim,
                }),
            }
        }
    }
    Ok(())
}

/// The transpose of a gather read: a `Reduce(Add)` scatter of `contribution`
/// (at the consumer's iteration space) over the same `indices`, landing on the
/// operand's own shape. `None` when a non-gathered `base` axis is not a plain
/// unit-coefficient projection, which the scatter's output shape needs; the
/// caller then records the sparse [`GatheredContribution`] instead.
fn gather_transpose(
    program: &mut Vec<Op>,
    dtype: DType,
    shapes: &Shapes,
    contribution: NodeId,
    (indices, index_map, base, gathered_dim): (NodeId, &IndexPattern, &IndexPattern, u16),
    (operand_node, iter_rank): (NodeId, u16),
) -> Option<NodeId> {
    let operand_shape = shapes.of(operand_node);
    let destination = u32::try_from(*operand_shape.get(usize::from(gathered_dim))?).ok()?;
    let non_scattered: Vec<(u16, AxisIndex)> = base
        .axes
        .iter()
        .enumerate()
        .filter(|(position, _)| *position != usize::from(gathered_dim))
        .map(|(position, axis)| Some((u16::try_from(position).ok()?, axis.clone())))
        .collect::<Option<_>>()?;
    let plain = non_scattered.iter().all(|(_, axis)| {
        axis.offset == 0 && matches!(axis.terms.as_slice(), [term] if term.coeff == 1)
    });
    if !plain {
        return None;
    }
    let out_map = IndexMap::scatter(
        indices,
        index_map.clone(),
        iter_rank,
        &non_scattered,
        gathered_dim,
        destination,
    );
    Some(expr::reduce(
        program,
        dtype,
        ScalarOp::Add,
        ReduceInit::Zero,
        contribution,
        expr::identity(iter_rank),
        out_map,
    ))
}

#[allow(clippy::too_many_arguments)]
fn differentiate_reduce(
    program: &mut Vec<Op>,
    grad_of: &mut [Option<NodeId>],
    original_program: &[Op],
    shapes: &Shapes,
    node: NodeId,
    reduce: &Reduce,
    gradient: NodeId,
    wanted: Option<&BTreeSet<NodeId>>,
) -> Result<(), AutogradError> {
    if matches!(reduce.keep, Keep::Scan) {
        return differentiate_scan(
            program,
            grad_of,
            original_program,
            shapes,
            node,
            reduce,
            gradient,
            wanted,
        );
    }
    if reduce.out_map.is_data_dependent() {
        return differentiate_scatter(
            program,
            grad_of,
            original_program,
            shapes,
            node,
            reduce,
            gradient,
            wanted,
        );
    }
    if reduce.in_map.is_data_dependent() {
        return Err(AutogradError::ReduceOverGatherUnsupported {
            node,
            operand: reduce.operand,
        });
    }
    if is_unwanted_input(original_program, wanted, reduce.operand) {
        return Ok(());
    }
    let in_pattern = reduce.in_map.affine();
    let anchor_extents = expr::reduce_iteration_extents(shapes, node, reduce).ok_or(
        AutogradError::NonProjectionOperandMap {
            node,
            operand: reduce.operand,
        },
    )?;
    let full = expr::identity(in_pattern.iter_rank);
    let out_map_as_operand = IndexMap::Affine(reduce.out_map.affine().clone());

    let anchor = expr::broadcast_anchor(program, reduce.dtype, &anchor_extents, 0.0);

    let contribution = match reduce.body {
        ScalarOp::Add => expr::binary(
            program,
            reduce.dtype,
            ScalarOp::Add,
            (gradient, out_map_as_operand),
            (anchor, full.clone()),
        ),
        ScalarOp::Maximum | ScalarOp::Minimum => {
            let out_broadcast = expr::binary(
                program,
                reduce.dtype,
                ScalarOp::Add,
                (node, out_map_as_operand.clone()),
                (anchor, full.clone()),
            );
            let mask = expr::binary(
                program,
                reduce.dtype,
                ScalarOp::Equal,
                (reduce.operand, reduce.in_map.clone()),
                (out_broadcast, full.clone()),
            );
            let gradient_broadcast = expr::binary(
                program,
                reduce.dtype,
                ScalarOp::Add,
                (gradient, out_map_as_operand),
                (anchor, full.clone()),
            );
            expr::binary(
                program,
                reduce.dtype,
                ScalarOp::Multiply,
                (mask, full.clone()),
                (gradient_broadcast, full.clone()),
            )
        }
        // The standard divide-form product-reduction adjoint:
        // `d(prod x)/dx_i = (prod x) / x_i`, so `grad_i = gradient *
        // output / x_i`. `output` (this `Reduce` node's own already-computed
        // result) is broadcast back across the iteration space the same way
        // `Add`/`Maximum`/`Minimum` above broadcast `gradient` -- reusing
        // the forward pass's own product instead of recomputing "product of
        // every OTHER element" per position, which would need an extra
        // reduction this crate's algebra has no cheaper way to express.
        // Caveat: this divides by each input element, so it is undefined
        // (produces `inf`/`NaN`, not silently wrong) at any position where
        // that element is exactly zero -- the same caveat every
        // divide-form product-rule adjoint carries, documented here rather
        // than guarded, since guarding would silently change the value at
        // a legitimate zero input instead of surfacing the singularity.
        ScalarOp::Multiply => {
            let output_broadcast = expr::binary(
                program,
                reduce.dtype,
                ScalarOp::Add,
                (node, out_map_as_operand.clone()),
                (anchor, full.clone()),
            );
            let gradient_broadcast = expr::binary(
                program,
                reduce.dtype,
                ScalarOp::Add,
                (gradient, out_map_as_operand),
                (anchor, full.clone()),
            );
            let numerator = expr::binary(
                program,
                reduce.dtype,
                ScalarOp::Multiply,
                (gradient_broadcast, full.clone()),
                (output_broadcast, full.clone()),
            );
            let recip_operand = expr::unary(
                program,
                reduce.dtype,
                ScalarOp::Reciprocal,
                (reduce.operand, reduce.in_map.clone()),
            );
            expr::binary(
                program,
                reduce.dtype,
                ScalarOp::Multiply,
                (numerator, full.clone()),
                (recip_operand, full.clone()),
            )
        }
        other => return Err(AutogradError::UnsupportedReduceBody { node, body: other }),
    };

    let operand_dtype = original_program[reduce.operand.0 as usize].dtype();
    // `reduce.in_map` reads every one of `full`'s iteration positions
    // one-to-one (same rank, no axis dropped, no scaling) exactly when it
    // equals `full` itself -- no position ever accumulates with another, so
    // wrapping `contribution` in an `expr::reduce` here would materialize a
    // full [iter_rank] buffer to compute a pure copy. Skipping the wrapper
    // makes `contribution` (an `Op::Elementwise`) `grad_of[operand]`
    // directly, which `bind.rs`'s existing `held`/fusion path (only
    // `Elementwise` nodes are ever held, `Reduce` nodes always retire
    // unconditionally) can then fuse straight into whichever consumer reads
    // it next, instead of a forced intermediate materialize.
    let routed = route_through_in_map(
        program,
        shapes,
        node,
        reduce,
        contribution,
        &anchor_extents,
        operand_dtype,
    )?;
    let operand_rank = shapes.of(reduce.operand).len() as u16;
    accumulate(
        program,
        grad_of,
        operand_dtype,
        operand_rank,
        reduce.operand.0 as usize,
        routed,
    );
    Ok(())
}

/// Folds `contribution` (at `reduce`'s iteration space) back onto the
/// operand through `reduce.in_map`, the same operand-map rule
/// `route_contribution` applies to an `Elementwise` operand: the identity
/// map keeps `contribution` as is, a pure projection is the direct
/// `Reduce(Add)` with the map as its `out_map`, and anything else is
/// `affine_scatter::scatter_add_along_map`.
fn route_through_in_map(
    program: &mut Vec<Op>,
    shapes: &Shapes,
    node: NodeId,
    reduce: &Reduce,
    contribution: NodeId,
    iteration_extents: &[u64],
    operand_dtype: DType,
) -> Result<NodeId, AutogradError> {
    let pattern = reduce.in_map.affine();
    let full = expr::identity(pattern.iter_rank);
    if reduce.in_map == full {
        return Ok(contribution);
    }
    if expr::is_full_extent_projection(pattern, iteration_extents, shapes.of(reduce.operand)) {
        return Ok(expr::reduce(
            program,
            operand_dtype,
            ScalarOp::Add,
            ReduceInit::Zero,
            contribution,
            full,
            reduce.in_map.clone(),
        ));
    }
    affine_scatter::scatter_add_along_map(
        program,
        operand_dtype,
        contribution,
        pattern,
        iteration_extents,
        shapes.of(reduce.operand),
    )
    .ok_or(AutogradError::NonProjectionOperandMap {
        node,
        operand: reduce.operand,
    })
}

/// The adjoint of a forward scatter (`Reduce::out_map` data-dependent),
/// `body: Add` only.
///
/// Hand-worked example, the collision case
/// `proxima_tensor::cpu`'s own `scatter_add_matches_the_hand_worked_example`
/// test proves forward: `src=[10,20,30,40]`, `idx=[2,0,2,1]`, destination
/// extent 3, forward `out=[20,40,40]` (`out[2]` folds `src[0]` and `src[2]`).
/// Given an upstream gradient `grad_out=[g0,g1,g2]` (one value per
/// destination), the adjoint is:
/// - `grad_src[0] = grad_out[idx[0]] = grad_out[2] = g2`
/// - `grad_src[1] = grad_out[idx[1]] = grad_out[0] = g0`
/// - `grad_src[2] = grad_out[idx[2]] = grad_out[2] = g2` (both colliding
///   sources receive the SAME destination's gradient — `d(out[2])/d(src[0])
///   = d(out[2])/d(src[2]) = 1` for an `Add` fold, so the chain rule hands
///   both `dL/d(out[2])` verbatim)
/// - `grad_src[3] = grad_out[idx[3]] = grad_out[1] = g1`
///
/// So `grad_src = grad_out` GATHERED at `idx` — no scatter needed to
/// *compute* the adjoint, symmetric to how this module's own doc already
/// explains a *forward* gather's adjoint needs no scatter to compute either.
/// [`IndexMap::as_gather_from_output`] builds exactly that gather map by
/// reusing `out_map`'s own `indices`/`index_map`/`gathered_dim` and every
/// non-scattered `base` axis, with `gathered_dim`'s own axis reset from "the
/// destination extent" (the write convention) back to the ordinary read
/// convention (`map.rs`'s own doc has the full accounting of that reuse).
///
/// Only `Add` is covered: see [`AutogradError::ScatterOutputUnsupported`]'s
/// own doc for why `Maximum`/`Minimum`/`Multiply` do not reduce to this same
/// "gather the upstream gradient back" shape.
#[allow(clippy::too_many_arguments)]
fn differentiate_scatter(
    program: &mut Vec<Op>,
    grad_of: &mut [Option<NodeId>],
    original_program: &[Op],
    shapes: &Shapes,
    node: NodeId,
    reduce: &Reduce,
    gradient: NodeId,
    wanted: Option<&BTreeSet<NodeId>>,
) -> Result<(), AutogradError> {
    if reduce.body != ScalarOp::Add {
        return Err(AutogradError::ScatterOutputUnsupported {
            node,
            body: reduce.body,
        });
    }
    if reduce.in_map.is_data_dependent() {
        return Err(AutogradError::ReduceOverGatherUnsupported {
            node,
            operand: reduce.operand,
        });
    }
    if is_unwanted_input(original_program, wanted, reduce.operand) {
        return Ok(());
    }
    let iteration_extents = expr::reduce_iteration_extents(shapes, node, reduce).ok_or(
        AutogradError::NonProjectionOperandMap {
            node,
            operand: reduce.operand,
        },
    )?;
    let gather_map =
        reduce
            .out_map
            .as_gather_from_output()
            .ok_or(AutogradError::ScatterOutputUnsupported {
                node,
                body: reduce.body,
            })?;
    let contribution = expr::unary(
        program,
        reduce.dtype,
        ScalarOp::Identity,
        (gradient, gather_map),
    );

    let operand_dtype = original_program[reduce.operand.0 as usize].dtype();
    // Same "skip the reduce wrapper for a one-to-one map" shortcut
    // `differentiate_reduce`'s own tail already documents: `in_map == full`
    // means no source position ever shares an iteration point with another,
    // so `contribution` is already `grad_of[operand]` verbatim.
    let routed = route_through_in_map(
        program,
        shapes,
        node,
        reduce,
        contribution,
        &iteration_extents,
        operand_dtype,
    )?;
    let operand_rank = shapes.of(reduce.operand).len() as u16;
    accumulate(
        program,
        grad_of,
        operand_dtype,
        operand_rank,
        reduce.operand.0 as usize,
        routed,
    );
    Ok(())
}

/// The adjoint of a `Keep::Scan` reduce.
///
/// Only `ScalarOp::Add` (cumulative sum) over a plain rank-1 identity
/// `in_map`/`out_map` — exactly the shape every `Keep::Scan` construction
/// site in this workspace uses today (`proxima-tensor/src/cpu.rs:15056-15086`'s
/// `cumsum_matches_a_running_sum_reference`) — is covered; anything wider
/// (a non-`Add` body, a non-identity or higher-rank map) is named-rejected
/// via [`AutogradError::ScanAdjointUnsupported`] rather than attempted.
///
/// The derivation: `y_i = sum_{j<=i} x_j`, so `dy_i/dx_j = 1` for `j <= i`
/// and `0` otherwise, giving `grad_x_j = sum_{i>=j} grad_y_i` — a REVERSED
/// prefix sum, i.e. a suffix sum. Composed from existing primitives only
/// (no new `Op`/`ScalarOp`/`IndexMap`):
///
/// 1. [`expr::reverse_1d`] reads `gradient` back-to-front, anchored to its
///    real extent via the same `broadcast_anchor` + `full` idiom
///    `differentiate_reduce`'s own `Maximum`/`Multiply` arms already use to
///    fix an otherwise-unconstrained axis.
/// 2. [`expr::scan`] cumsums that reversed read — `suffix_reversed_i =
///    sum_{k<=i} gradient_{N-1-k}`.
/// 3. Reading `suffix_reversed` back-to-front again lands exactly on the
///    suffix sum: `routed_j = suffix_reversed_{N-1-j} = sum_{k<=N-1-j}
///    gradient_{N-1-k} = sum_{m>=j} gradient_m` (substituting `m = N-1-k`).
///
/// See `differentiate_scan_add_matches_the_hand_derived_suffix_sum` and
/// `differentiate_scan_add_matches_central_difference` (this module's own
/// tests) for the worked numeric example and the numeric oracle.
#[allow(clippy::too_many_arguments)]
fn differentiate_scan(
    program: &mut Vec<Op>,
    grad_of: &mut [Option<NodeId>],
    original_program: &[Op],
    shapes: &Shapes,
    node: NodeId,
    reduce: &Reduce,
    gradient: NodeId,
    wanted: Option<&BTreeSet<NodeId>>,
) -> Result<(), AutogradError> {
    if reduce.body != ScalarOp::Add {
        return Err(AutogradError::ScanAdjointUnsupported { node });
    }
    let full = expr::identity(1);
    if reduce.in_map != full || reduce.out_map != full {
        return Err(AutogradError::ScanAdjointUnsupported { node });
    }
    if is_unwanted_input(original_program, wanted, reduce.operand) {
        return Ok(());
    }

    let extent = shapes.of(node)[0];
    if extent == 0 {
        return Ok(());
    }
    let reversed =
        expr::reverse_1d(extent).ok_or(AutogradError::ScanAdjointUnsupported { node })?;
    let anchor = expr::broadcast_anchor(program, reduce.dtype, &[extent], 0.0);

    let reversed_gradient = expr::binary(
        program,
        reduce.dtype,
        ScalarOp::Add,
        (gradient, reversed.clone()),
        (anchor, full.clone()),
    );
    let suffix_reversed = expr::scan(
        program,
        reduce.dtype,
        ScalarOp::Add,
        ReduceInit::Zero,
        reversed_gradient,
        full.clone(),
        full.clone(),
    );
    let routed = expr::binary(
        program,
        reduce.dtype,
        ScalarOp::Add,
        (suffix_reversed, reversed),
        (anchor, full),
    );

    let operand_dtype = original_program[reduce.operand.0 as usize].dtype();
    let operand_rank = shapes.of(reduce.operand).len() as u16;
    accumulate(
        program,
        grad_of,
        operand_dtype,
        operand_rank,
        reduce.operand.0 as usize,
        routed,
    );
    Ok(())
}

/// [`differentiate`] wearing this workspace's uniform algebra shape — see
/// this module's own doc for the exact relationship to
/// `proxima_tensor::shape::ShapeTable`'s own `Pipe` impl. Zero-sized: unlike
/// [`crate::optimizer::AdamStep`] (which holds an `AdamConfig` and a
/// program under construction across many calls), `differentiate` runs
/// once and needs no persistent state between calls, so there is nothing
/// to hold in `&self`.
#[derive(Debug, Clone, Copy, Default)]
pub struct Differentiate;

impl Pipe for Differentiate {
    /// Owned rather than `&[Op]`: `Pipe::call` takes `Self::In` by value
    /// with no lifetime tying it to `&self`, so a borrowed program would
    /// need a lifetime parameter on the impl itself for no benefit here —
    /// this crate's own `differentiate` free function still only borrows
    /// internally.
    type In = (Vec<Op>, NodeId, Shapes);
    type Out = Differentiated;
    type Err = AutogradError;

    fn call(
        &self,
        (program, loss, shapes): Self::In,
    ) -> impl Future<Output = Result<Self::Out, Self::Err>> {
        async move { differentiate(&program, loss, &shapes) }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod pipe_tests {
    use proxima_tensor::op::Extent;

    use super::*;

    /// `Pipe::call`'s returned future has no `Send` bound (that is the
    /// entire point of the base rung vs `SendPipe`) — `#[proxima::test]`'s
    /// harness requires `Send`, so a plain `#[test]` polling this
    /// single-state-machine future once (it never returns `Pending`, there
    /// is no `.await` inside the `async move` body) is the correct tool
    /// here, not a workaround.
    fn block_on_once<F: Future>(future: F) -> F::Output {
        let mut future = core::pin::pin!(future);
        let mut context = core::task::Context::from_waker(core::task::Waker::noop());
        match future.as_mut().poll(&mut context) {
            core::task::Poll::Ready(output) => output,
            core::task::Poll::Pending => panic!("test future must be ready on first poll"),
        }
    }

    #[test]
    fn the_pipe_form_agrees_with_the_free_function() {
        let mut program = Vec::new();
        let x = proxima_tensor::op::append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: vec![Extent::Static(3)],
                name: Some("x".into()),
            },
        );
        let loss = proxima_tensor::op::append(
            &mut program,
            Op::Reduce(Reduce {
                dtype: DType::FLOAT32,
                body: ScalarOp::Add,
                init: ReduceInit::Zero,
                operand: x,
                in_map: expr::identity(1),
                out_map: IndexMap::Affine(proxima_tensor::map::projection(1, &[])),
                keep: Keep::Reduce,
                name: None,
            }),
        );

        let shapes = proxima_tensor::shape::infer(&program, &[]).expect("the program infers");
        let via_pipe = block_on_once(Differentiate.call((program.clone(), loss, shapes.clone())))
            .expect("pipe form differentiates");
        let via_function =
            differentiate(&program, loss, &shapes).expect("free function differentiates");

        assert_eq!(
            via_pipe.gradient_of_named("x"),
            via_function.gradient_of_named("x"),
            "the Pipe wrapper must delegate to the exact same transform"
        );
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod differentiate_wanted_tests {
    use alloc::vec;

    use proxima_tensor::op::Extent;

    use super::inferred::{differentiate, differentiate_wanted};
    use super::*;

    fn leaf(program: &mut Vec<Op>, name: &str, shape: Vec<Extent>) -> NodeId {
        proxima_tensor::op::append(
            program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape,
                name: Some(name.into()),
            },
        )
    }

    fn identity(rank: u16) -> IndexMap {
        IndexMap::Affine(proxima_tensor::map::projection(
            rank,
            &(0..rank).collect::<Vec<u16>>(),
        ))
    }

    fn axes(rank: u16, selected: &[u16]) -> IndexMap {
        IndexMap::Affine(proxima_tensor::map::projection(rank, selected))
    }

    /// `matmul[i,k] = sum_j x[i,j] * w[j,k]`, `loss = sum(matmul)` -- the
    /// same `Elementwise(Multiply)` -> `Reduce(Add)` shape
    /// `train_step_lane.rs`'s `batched_dense` builds for each MLP layer, so
    /// the same `differentiate_reduce`/`differentiate_elementwise`/
    /// `route_contribution` path ROW 161/162 characterized is what this
    /// fixture exercises, not a simplified stand-in. `x` and `w` share the
    /// same `product` intermediate node (the un-reduce/broadcast materialize
    /// ROW 161 found expensive), so this is exactly the "shared upstream
    /// node feeding both a wanted and an unwanted input" case the design
    /// constraint calls out.
    fn build_matmul_loss() -> (Vec<Op>, NodeId, NodeId, NodeId) {
        let mut program = Vec::new();
        let x = leaf(
            &mut program,
            "x",
            vec![Extent::Static(2), Extent::Static(3)],
        );
        let w = leaf(
            &mut program,
            "w",
            vec![Extent::Static(3), Extent::Static(4)],
        );
        let product = proxima_tensor::op::append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Multiply,
                operands: vec![(w, axes(3, &[1, 2])), (x, axes(3, &[0, 1]))],
                name: None,
            },
        );
        let matmul = expr::reduce(
            &mut program,
            DType::FLOAT32,
            ScalarOp::Add,
            ReduceInit::Zero,
            product,
            identity(3),
            axes(3, &[0, 2]),
        );
        let loss = expr::reduce(
            &mut program,
            DType::FLOAT32,
            ScalarOp::Add,
            ReduceInit::Zero,
            matmul,
            identity(2),
            axes(2, &[]),
        );
        (program, x, w, loss)
    }

    #[test]
    fn shapes_inferred_from_a_shorter_prefix_are_refused_with_both_lengths() {
        let (program, x, _w, loss) = build_matmul_loss();
        let covered = program.len() - 1;
        let short =
            proxima_tensor::shape::infer(&program[..covered], &[]).expect("the prefix infers");
        let expected = AutogradError::ShapesShort {
            program: program.len(),
            shapes: covered,
        };

        let full = super::differentiate(&program, loss, &short).map(|_| ());
        let wanted = super::differentiate_wanted(&program, loss, &[x], &short).map(|_| ());

        assert_eq!(full, Err(expected.clone()));
        assert_eq!(wanted, Err(expected));
    }

    /// The load-bearing correctness proof: `differentiate_wanted`'s own
    /// `grad_w` is bit-identical to plain `differentiate`'s `grad_w` on the
    /// exact same fixture — the pruning this function does for `x` (not in
    /// `wanted`) must not perturb `w`'s own gradient by even one ULP, since
    /// both reach `w` through the same shared `product` node's un-reduce.
    #[proxima::test]
    async fn wanted_scoped_gradient_is_bit_identical_to_the_full_differentiate() {
        let (program, _x, w, loss) = build_matmul_loss();
        let x_values = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let w_values = [
            0.5f32, -1.0, 2.0, 0.25, 1.5, -0.75, 3.0, 0.1, -2.0, 4.0, 0.0, 1.0,
        ];

        let full = differentiate(&program, loss).expect("full differentiate");
        let grad_w_full = full.gradient_of_named("w").expect("w feeds the loss");
        let full_evaluated = proxima_tensor::cpu::evaluate_named(
            &full.program,
            &[],
            &[("x", &x_values), ("w", &w_values)],
            &[grad_w_full],
        )
        .expect("full adjoint program evaluates");
        let full_grad_w = full_evaluated.get(grad_w_full).expect("requested").0;

        let wanted =
            differentiate_wanted(&program, loss, &[w]).expect("wanted-scoped differentiate");
        let grad_w_wanted = wanted.gradient_of_named("w").expect("w feeds the loss");
        let wanted_evaluated = proxima_tensor::cpu::evaluate_named(
            &wanted.program,
            &[],
            &[("x", &x_values), ("w", &w_values)],
            &[grad_w_wanted],
        )
        .expect("wanted-scoped adjoint program evaluates");
        let wanted_grad_w = wanted_evaluated.get(grad_w_wanted).expect("requested").0;

        assert_eq!(
            full_grad_w, wanted_grad_w,
            "wanted-scoped grad_w must be bit-identical to the full differentiate's own grad_w"
        );

        assert!(
            wanted.gradient_of_named("x").is_none(),
            "x was not in `wanted`, so its gradient must not be routed at all"
        );
        assert!(
            full.gradient_of_named("x").is_some(),
            "sanity: plain differentiate still computes grad_x, unaffected by the wanted-scoped path"
        );
        assert!(
            wanted.program.len() < full.program.len(),
            "the wanted-scoped program must be strictly smaller: it never emits x's own final routing/un-reduce node ({} vs {})",
            wanted.program.len(),
            full.program.len()
        );
    }

    /// A caller-side documented consequence of the pruning, not merely
    /// asserted internally: with `x` unrequested, no plausible
    /// evaluation of the wanted-scoped program can hand back a gradient for
    /// it — `gathered_gradients_of_named`/`gradient_of_named` both agree
    /// there is nothing there to ask for.
    #[proxima::test]
    async fn unwanted_gradient_of_named_is_none_on_the_wanted_scoped_path() {
        let (program, _x, w, loss) = build_matmul_loss();
        let wanted =
            differentiate_wanted(&program, loss, &[w]).expect("wanted-scoped differentiate");
        assert!(wanted.gradient_of_named("x").is_none());
        assert!(wanted.gradient_of_named("w").is_some());
    }

    /// ROW 237: `build_matmul_loss`'s `grad_w` is the exact transposed-A
    /// shape `train_step_lane`'s real `grad_w1` node hits (`x`'s own
    /// backward-product operand carries the reduce's contracted axis as a
    /// genuine broadcast, not a materialized copy) -- this is the
    /// regression test for `expr::eliminate_broadcast_anchor_adds`
    /// (`proxima-autograd/src/expr.rs`), on the smallest fixture that
    /// reproduces the same `differentiate_reduce`/product-rule composition
    /// as the real MLP's node 87/88/90.
    #[proxima::test]
    async fn broadcast_anchor_elimination_keeps_grad_w_correct_and_drops_the_anchor() {
        let (program, _x, _w, loss) = build_matmul_loss();
        let x_values = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let w_values = [0.0f32; 12];

        let differentiated = differentiate(&program, loss).expect("full differentiate");
        let grad_w = differentiated
            .gradient_of_named("w")
            .expect("w feeds the loss");

        // idempotence proof: a second pass over the already-differentiated
        // program finds nothing left to rewrite -- `differentiate_core`
        // already ran this pass to a fixed point, so the same defining
        // `Multiply` no longer references a materialized zero-anchor `Add`.
        let mut rerun = differentiated.program.clone();
        expr::eliminate_broadcast_anchor_adds(&mut rerun);
        assert_eq!(
            rerun, differentiated.program,
            "eliminate_broadcast_anchor_adds must be a no-op on an already-rewritten program"
        );

        // closed-form oracle, independent of central-difference machinery:
        // `loss = sum_i sum_k sum_j x[i,j] * w[j,k]`, so
        // `d(loss)/d(w[j,k]) = sum_i x[i,j]` for every `k` -- `x` row-major
        // `[2,3]` gives column sums `[5, 7, 9]`, broadcast across all 4
        // columns of `w`'s own `[3,4]` shape.
        let evaluated = proxima_tensor::cpu::evaluate_named(
            &differentiated.program,
            &[],
            &[("x", &x_values), ("w", &w_values)],
            &[grad_w],
        )
        .expect("differentiated program evaluates");
        let grad_w_values = &evaluated.get(grad_w).expect("requested").0;
        let expected_row_sums = [5.0f32, 7.0, 9.0];
        for row in 0..3usize {
            for col in 0..4usize {
                let actual = grad_w_values[row * 4 + col];
                assert!(
                    (actual - expected_row_sums[row]).abs() < 1e-6,
                    "grad_w[{row}][{col}]: expected {} (closed-form column sum), got {actual}",
                    expected_row_sums[row]
                );
            }
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod select_broadcast_condition_tests {
    use alloc::vec;

    use proxima_tensor::op::Extent;

    use super::inferred::differentiate;
    use super::*;

    fn leaf(program: &mut Vec<Op>, name: &str, shape: Vec<Extent>) -> NodeId {
        proxima_tensor::op::append(
            program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape,
                name: Some(name.into()),
            },
        )
    }

    fn elementwise(
        program: &mut Vec<Op>,
        body: ScalarOp,
        operands: Vec<(NodeId, IndexMap)>,
    ) -> NodeId {
        proxima_tensor::op::append(
            program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body,
                operands,
                name: None,
            },
        )
    }

    fn relative_error(analytic: f32, numeric: f32) -> f32 {
        (analytic - numeric).abs() / (analytic.abs().max(numeric.abs()) + 1e-6)
    }

    /// A `Select` whose condition operand broadcasts over an axis (`h`, a
    /// stand-in for an attention head) that the true/false branches do
    /// NOT broadcast over -- `proxima-autograd/tests/language_model.rs`'s
    /// causal mask hit exactly this shape (`is_future[s,t]` selecting
    /// across every `h`) and failed shape inference with
    /// `TensorError::UnconstrainedDim` before this rule anchored `one` at
    /// the consumer's own full extents (`shapes.of(node)`) instead of a
    /// bare rank-0 broadcast. Central difference against the real forward
    /// program is the oracle: it does not know or care that `condition`
    /// broadcasts, so it is a correct check for this shape regardless.
    #[proxima::test]
    async fn select_with_a_condition_broadcast_over_an_axis_the_branches_do_not_share_gradient_checks()
     {
        let mut program = Vec::new();
        let a = leaf(
            &mut program,
            "a",
            vec![Extent::Static(2), Extent::Static(3)],
        );
        let b = leaf(
            &mut program,
            "b",
            vec![Extent::Static(2), Extent::Static(3)],
        );
        let condition = elementwise(
            &mut program,
            ScalarOp::Greater,
            vec![(a, expr::identity(2)), (b, expr::identity(2))],
        );
        let true_branch = leaf(
            &mut program,
            "true_branch",
            vec![Extent::Static(2), Extent::Static(3), Extent::Static(2)],
        );
        let false_branch = leaf(
            &mut program,
            "false_branch",
            vec![Extent::Static(2), Extent::Static(3), Extent::Static(2)],
        );
        let condition_broadcast_over_h =
            IndexMap::Affine(proxima_tensor::map::projection(3, &[0, 1]));
        let selected = elementwise(
            &mut program,
            ScalarOp::Select,
            vec![
                (condition, condition_broadcast_over_h),
                (true_branch, expr::identity(3)),
                (false_branch, expr::identity(3)),
            ],
        );
        let loss = proxima_tensor::op::append(
            &mut program,
            Op::Reduce(Reduce {
                dtype: DType::FLOAT32,
                body: ScalarOp::Add,
                init: ReduceInit::Zero,
                operand: selected,
                in_map: expr::identity(3),
                out_map: IndexMap::Affine(proxima_tensor::map::projection(3, &[])),
                keep: Keep::Reduce,
                name: None,
            }),
        );

        let differentiated = differentiate(&program, loss).expect(
            "differentiates without TensorError::UnconstrainedDim -- this is the regression this test guards",
        );
        let grad_true = differentiated
            .gradient_of_named("true_branch")
            .expect("true_branch feeds the loss");
        let grad_false = differentiated
            .gradient_of_named("false_branch")
            .expect("false_branch feeds the loss");

        let a_values = [3.0f32, 1.0, 5.0, 0.0, 2.0, 4.0];
        let b_values = [1.0f32, 1.0, 2.0, 2.0, 2.0, 1.0];
        let true_values: alloc::vec::Vec<f32> =
            (0..12).map(|index| (index as f32 - 5.0) / 2.0).collect();
        let false_values: alloc::vec::Vec<f32> = (0..12)
            .map(|index| (index as f32 * 2.0 - 3.0) / 3.0)
            .collect();

        let evaluated = proxima_tensor::cpu::evaluate_named(
            &differentiated.program,
            &[],
            &[
                ("a", &a_values),
                ("b", &b_values),
                ("true_branch", &true_values),
                ("false_branch", &false_values),
            ],
            &[grad_true, grad_false],
        )
        .expect("adjoint program lowers and evaluates");
        let analytic_true = evaluated.get(grad_true).expect("requested").0.to_vec();
        let analytic_false = evaluated.get(grad_false).expect("requested").0.to_vec();

        let step = 1e-3f32;
        let mut worst = (0.0f32, "", 0usize);
        for (label, values, analytic) in [
            ("true_branch", true_values.clone(), &analytic_true),
            ("false_branch", false_values.clone(), &analytic_false),
        ] {
            let mut perturbed = values;
            for index in 0..perturbed.len() {
                let original = perturbed[index];
                let evaluate_loss = |perturbed: &[f32]| {
                    let (true_input, false_input) = if label == "true_branch" {
                        (perturbed, false_values.as_slice())
                    } else {
                        (true_values.as_slice(), perturbed)
                    };
                    proxima_tensor::cpu::evaluate_named(
                        &program,
                        &[],
                        &[
                            ("a", &a_values),
                            ("b", &b_values),
                            ("true_branch", true_input),
                            ("false_branch", false_input),
                        ],
                        &[loss],
                    )
                    .expect("forward program lowers and evaluates")
                    .get(loss)
                    .expect("loss requested")
                    .0[0]
                };
                perturbed[index] = original + step;
                let plus = evaluate_loss(&perturbed);
                perturbed[index] = original - step;
                let minus = evaluate_loss(&perturbed);
                perturbed[index] = original;

                let numeric = (plus - minus) / (2.0 * step);
                let relative = relative_error(analytic[index], numeric);
                if relative > worst.0 {
                    worst = (relative, label, index);
                }
            }
        }
        assert!(
            worst.0 < 5e-3,
            "select adjoint disagreed with central difference: {worst:?}"
        );
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod reduce_multiply_tests {
    use alloc::vec;

    use proxima_tensor::op::Extent;

    use super::inferred::differentiate;
    use super::*;

    fn leaf(program: &mut Vec<Op>, name: &str, extent: usize) -> NodeId {
        proxima_tensor::op::append(
            program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: vec![Extent::Static(extent as u32)],
                name: Some(name.into()),
            },
        )
    }

    /// `loss = prod(x)` for `x = [2, 3, -1, 4]`, no zero anywhere in `x`, so
    /// the divide-form rule (`differentiate_reduce`'s `ScalarOp::Multiply`
    /// arm) is well-defined everywhere it is evaluated. Central difference
    /// against the real forward program is the oracle -- it has no notion
    /// of "divide-form adjoint", it simply differentiates the actual
    /// product function.
    #[proxima::test]
    async fn reduce_multiply_gradient_matches_central_difference() {
        let x_values = [2.0f32, 3.0, -1.0, 4.0];
        let mut program = Vec::new();
        let x = leaf(&mut program, "x", x_values.len());
        let loss = proxima_tensor::op::append(
            &mut program,
            Op::Reduce(Reduce {
                dtype: DType::FLOAT32,
                body: ScalarOp::Multiply,
                init: ReduceInit::One,
                operand: x,
                in_map: expr::identity(1),
                out_map: expr::broadcast(1),
                keep: Keep::Reduce,
                name: None,
            }),
        );

        let differentiated =
            differentiate(&program, loss).expect("Reduce(Multiply) differentiates");
        let grad_x = differentiated
            .gradient_of_named("x")
            .expect("x feeds the loss");
        let evaluated = proxima_tensor::cpu::evaluate_named(
            &differentiated.program,
            &[],
            &[("x", &x_values)],
            &[grad_x],
        )
        .expect("adjoint program lowers and evaluates");
        let analytic = evaluated.get(grad_x).expect("grad_x requested").0;

        let loss_at = |perturbed: &[f32]| {
            proxima_tensor::cpu::evaluate_named(&program, &[], &[("x", perturbed)], &[loss])
                .expect("forward program lowers and evaluates")
                .get(loss)
                .expect("loss requested")
                .0[0]
        };

        let step = 1e-3f32;
        let mut perturbed = x_values.to_vec();
        for index in 0..x_values.len() {
            let original = perturbed[index];
            perturbed[index] = original + step;
            let plus = loss_at(&perturbed);
            perturbed[index] = original - step;
            let minus = loss_at(&perturbed);
            perturbed[index] = original;

            let numeric = (plus - minus) / (2.0 * step);
            let relative = (analytic[index] - numeric).abs()
                / (analytic[index].abs().max(numeric.abs()) + 1e-6);
            assert!(
                relative < 5e-3,
                "index {index}: analytic={} numeric={numeric}",
                analytic[index]
            );
        }
    }

    /// Closed-form check independent of central difference: `x = [2, 5]`,
    /// `prod(x) = 10`, so `grad = [10/2, 10/5] = [5, 2]` exactly -- the
    /// same "known, hand-computable adjoint" shape
    /// `training_loop.rs`'s `maximum_reduce_adjoint_routes_the_full_gradient_to_the_unique_argmax_only`
    /// uses for `Reduce(Maximum)`.
    #[proxima::test]
    async fn reduce_multiply_gradient_matches_the_exact_divide_form() {
        let x_values = [2.0f32, 5.0];
        let mut program = Vec::new();
        let x = leaf(&mut program, "x", x_values.len());
        let loss = proxima_tensor::op::append(
            &mut program,
            Op::Reduce(Reduce {
                dtype: DType::FLOAT32,
                body: ScalarOp::Multiply,
                init: ReduceInit::One,
                operand: x,
                in_map: expr::identity(1),
                out_map: expr::broadcast(1),
                keep: Keep::Reduce,
                name: None,
            }),
        );

        let differentiated =
            differentiate(&program, loss).expect("Reduce(Multiply) differentiates");
        let grad_x = differentiated
            .gradient_of_named("x")
            .expect("x feeds the loss");
        let evaluated = proxima_tensor::cpu::evaluate_named(
            &differentiated.program,
            &[],
            &[("x", &x_values)],
            &[grad_x],
        )
        .expect("adjoint program lowers and evaluates");
        let analytic = evaluated.get(grad_x).expect("grad_x requested").0;

        assert!((analytic[0] - 5.0).abs() < 1e-5, "got {analytic:?}");
        assert!((analytic[1] - 2.0).abs() < 1e-5, "got {analytic:?}");
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod scatter_tests {
    use alloc::vec;

    use proxima_tensor::map;
    use proxima_tensor::op::Extent;

    use super::inferred::differentiate;
    use super::*;

    fn f32_leaf(program: &mut Vec<Op>, name: &str, extent: usize) -> NodeId {
        proxima_tensor::op::append(
            program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: vec![Extent::Static(extent as u32)],
                name: Some(name.into()),
            },
        )
    }

    fn int_leaf(program: &mut Vec<Op>, name: &str, extent: usize) -> NodeId {
        proxima_tensor::op::append(
            program,
            Op::Input {
                dtype: DType::INT32,
                shape: vec![Extent::Static(extent as u32)],
                name: Some(name.into()),
            },
        )
    }

    /// `x -> scatter_add(x, idx) -> y (extent 3) -> loss = sum(y)`, `idx =
    /// [2, 0, 2, 1]` — the exact hand-worked example
    /// `proxima_tensor::cpu`'s `scatter_add_matches_the_hand_worked_example`
    /// test proves forward, differentiated end to end.
    fn scatter_sum_program(idx_values: [f32; 4]) -> (Vec<Op>, NodeId, NodeId, NodeId, [f32; 4]) {
        let mut program = Vec::new();
        let x = f32_leaf(&mut program, "x", 4);
        let idx = int_leaf(&mut program, "idx", 4);
        let out_map = IndexMap::scatter(idx, map::projection(1, &[0]), 1, &[], 0, 3);
        let scattered = proxima_tensor::op::append(
            &mut program,
            Op::Reduce(Reduce {
                dtype: DType::FLOAT32,
                body: ScalarOp::Add,
                init: ReduceInit::Zero,
                operand: x,
                in_map: expr::identity(1),
                out_map,
                keep: Keep::Reduce,
                name: Some("scatter_add".into()),
            }),
        );
        let loss = proxima_tensor::op::append(
            &mut program,
            Op::Reduce(Reduce {
                dtype: DType::FLOAT32,
                body: ScalarOp::Add,
                init: ReduceInit::Zero,
                operand: scattered,
                in_map: expr::identity(1),
                out_map: expr::broadcast(1),
                keep: Keep::Reduce,
                name: None,
            }),
        );
        (program, x, idx, loss, idx_values)
    }

    /// The hand-worked collision case: `idx = [2, 0, 2, 1]` sends source
    /// positions 0 and 2 to the SAME destination (2), so
    /// `differentiate_scatter`'s doc claim -- both colliding sources receive
    /// `grad_out[2]` verbatim -- is exercised, not just asserted. `loss =
    /// sum(scattered)` makes `grad_out` the all-ones vector, so the closed
    /// form is exact: `grad_x[s] = grad_out[idx[s]] = 1` for every `s`,
    /// collision or not.
    #[proxima::test]
    async fn scatter_add_gradient_routes_grad_out_at_idx_to_every_colliding_source() {
        let (program, _x, _idx, loss, idx_values) = scatter_sum_program([2.0, 0.0, 2.0, 1.0]);
        let x_values = [10.0f32, 20.0, 30.0, 40.0];

        let differentiated =
            differentiate(&program, loss).expect("scatter-add (Add body) differentiates");
        let grad_x = differentiated
            .gradient_of_named("x")
            .expect("x feeds the loss");
        let evaluated = proxima_tensor::cpu::evaluate_named(
            &differentiated.program,
            &[],
            &[("x", &x_values), ("idx", &idx_values)],
            &[grad_x],
        )
        .expect("scatter adjoint program lowers and evaluates");
        let analytic = evaluated.get(grad_x).expect("grad_x requested").0;

        assert_eq!(
            analytic,
            &[1.0, 1.0, 1.0, 1.0],
            "loss = sum(scattered) makes grad_out all-ones, so every source position (collision \
             or not) receives grad_out[idx[s]] = 1"
        );
    }

    /// `x -> sq = x*x -> g = sq[idx] (a gather of a NON-leaf) -> loss =
    /// sum(g)` with `idx = [2, 0, 2, 1]`: the gather's transpose must carry
    /// the gradient on into `x` (`d loss / dx = [2*x0, 2*x1, 4*x2, 0]`, row 2
    /// read twice), checked against central difference on the forward
    /// program. The program is `scatter_sum_program`'s, extended.
    #[proxima::test]
    async fn gather_of_a_non_leaf_carries_gradient_to_the_leaf_by_central_difference() {
        let (mut program, x, idx, _scatter_loss, idx_values) =
            scatter_sum_program([2.0, 0.0, 2.0, 1.0]);
        let dtype = program[x.0 as usize].dtype();
        let squared = expr::binary(
            &mut program,
            dtype,
            ScalarOp::Multiply,
            (x, expr::identity(1)),
            (x, expr::identity(1)),
        );
        let gather_map = IndexMap::Computed {
            indices: idx,
            index_map: map::projection(1, &[0]),
            base: map::IndexPattern {
                iter_rank: 1,
                axes: vec![map::AxisIndex::default()],
            },
            gathered_dim: 0,
        };
        let gathered = expr::unary(
            &mut program,
            dtype,
            ScalarOp::Identity,
            (squared, gather_map),
        );
        let loss = expr::reduce(
            &mut program,
            dtype,
            ScalarOp::Add,
            ReduceInit::Zero,
            gathered,
            expr::identity(1),
            expr::broadcast(1),
        );
        let x_values = [0.5, -1.25, 2.0, 0.75];

        let differentiated =
            differentiate(&program, loss).expect("gather of a non-leaf differentiates");
        let grad_x = differentiated
            .gradient_of_named("x")
            .expect("x feeds the loss through the gather's transpose");
        let evaluated = proxima_tensor::cpu::evaluate_named(
            &differentiated.program,
            &[],
            &[("x", &x_values), ("idx", &idx_values)],
            &[grad_x],
        )
        .expect("gather adjoint program evaluates");
        let analytic = evaluated.get(grad_x).expect("grad_x requested").0;

        let loss_at = |perturbed: &[_]| {
            let evaluated = proxima_tensor::cpu::evaluate_named(
                &program,
                &[],
                &[("x", perturbed), ("idx", &idx_values)],
                &[loss],
            )
            .expect("forward program evaluates");
            evaluated.get(loss).expect("loss requested").0[0]
        };
        let step = 0.01;
        for position in 0..x_values.len() {
            let mut up = x_values;
            up[position] += step;
            let mut down = x_values;
            down[position] -= step;
            let numeric = (loss_at(&up) - loss_at(&down)) / (2.0 * step);
            assert!(
                (analytic[position] - numeric).abs() < 1e-2,
                "x[{position}]: analytic {} vs central difference {numeric}",
                analytic[position]
            );
        }
    }

    /// Same forward program, checked against the model-agnostic oracle:
    /// central difference on the real forward `sum(scatter_add(x, idx))`
    /// function, which has no notion of "gather the upstream gradient at
    /// idx" -- it simply differentiates the actual composed program.
    #[proxima::test]
    async fn scatter_add_gradient_matches_central_difference() {
        let (program, _x, _idx, loss, idx_values) = scatter_sum_program([2.0, 0.0, 2.0, 1.0]);
        let x_values = [10.0f32, 20.0, 30.0, 40.0];

        let differentiated = differentiate(&program, loss).expect("scatter-add differentiates");
        let grad_x = differentiated
            .gradient_of_named("x")
            .expect("x feeds the loss");
        let evaluated = proxima_tensor::cpu::evaluate_named(
            &differentiated.program,
            &[],
            &[("x", &x_values), ("idx", &idx_values)],
            &[grad_x],
        )
        .expect("scatter adjoint program lowers and evaluates");
        let analytic = evaluated.get(grad_x).expect("grad_x requested").0;

        let loss_at = |perturbed: &[f32]| {
            proxima_tensor::cpu::evaluate_named(
                &program,
                &[],
                &[("x", perturbed), ("idx", &idx_values)],
                &[loss],
            )
            .expect("forward program lowers and evaluates")
            .get(loss)
            .expect("loss requested")
            .0[0]
        };

        let step = 1e-3f32;
        let mut perturbed = x_values.to_vec();
        for index in 0..x_values.len() {
            let original = perturbed[index];
            perturbed[index] = original + step;
            let plus = loss_at(&perturbed);
            perturbed[index] = original - step;
            let minus = loss_at(&perturbed);
            perturbed[index] = original;

            let numeric = (plus - minus) / (2.0 * step);
            let relative = (analytic[index] - numeric).abs()
                / (analytic[index].abs().max(numeric.abs()) + 1e-6);
            assert!(
                relative < 5e-3,
                "index {index}: analytic={} numeric={numeric}",
                analytic[index]
            );
        }
    }

    /// `body: Maximum` has no derived scatter adjoint (this module's own
    /// `differentiate_scatter` doc, and `AutogradError::ScatterOutputUnsupported`'s):
    /// named-rejected, not silently misderived.
    #[proxima::test]
    async fn scatter_maximum_stays_named_rejected() {
        let (mut program, x, idx, _loss, _idx_values) = scatter_sum_program([2.0, 0.0, 2.0, 1.0]);
        // drop the `sum` wrapper `scatter_sum_program` appended and rebuild
        // the scatter node itself with `body: Maximum`.
        program.pop();
        let scattered_maximum_out_map =
            IndexMap::scatter(idx, map::projection(1, &[0]), 1, &[], 0, 3);
        let scattered_maximum = proxima_tensor::op::append(
            &mut program,
            Op::Reduce(Reduce {
                dtype: DType::FLOAT32,
                body: ScalarOp::Maximum,
                init: ReduceInit::NegativeInfinity,
                operand: x,
                in_map: expr::identity(1),
                out_map: scattered_maximum_out_map,
                keep: Keep::Reduce,
                name: None,
            }),
        );
        let loss = proxima_tensor::op::append(
            &mut program,
            Op::Reduce(Reduce {
                dtype: DType::FLOAT32,
                body: ScalarOp::Add,
                init: ReduceInit::Zero,
                operand: scattered_maximum,
                in_map: expr::identity(1),
                out_map: expr::broadcast(1),
                keep: Keep::Reduce,
                name: None,
            }),
        );

        let error = differentiate(&program, loss)
            .err()
            .expect("Reduce(Maximum) with a scatter out_map has no derived adjoint");
        assert!(
            matches!(
                error,
                AutogradError::ScatterOutputUnsupported {
                    body: ScalarOp::Maximum,
                    ..
                }
            ),
            "{error:?}"
        );
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod scan_add_tests {
    use alloc::vec;

    use proxima_tensor::op::Extent;

    use super::inferred::differentiate;
    use super::*;

    fn leaf(program: &mut Vec<Op>, name: &str, extent: usize) -> NodeId {
        proxima_tensor::op::append(
            program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: vec![Extent::Static(extent as u32)],
                name: Some(name.into()),
            },
        )
    }

    /// `loss = sum(cumsum(x) * w)`: `x = [1, 2, 3, 4]`, so `cumsum(x) = [1,
    /// 3, 6, 10]`. `w = [5, -2, 3, 0.5]` stands in for an arbitrary
    /// upstream gradient -- `differentiate_elementwise`'s own `Multiply`
    /// rule (`grad_a = gradient * b`) means the `Reduce(Add, Keep::Scan)`
    /// node's own incoming gradient is exactly `gradient_of_product * w =
    /// 1 * w = w`, so `w`'s chosen values ARE the hand-picked upstream
    /// gradient `differentiate_scan`'s own doc calls `grad_y`.
    ///
    /// By hand: `loss = sum_i cumsum(x)_i * w_i = sum_i w_i * sum_{j<=i}
    /// x_j`. Swapping the sum order, `loss = sum_j x_j * sum_{i>=j} w_i`,
    /// so `dLoss/dx_j = suffix_w[j] = sum_{i>=j} w_i`:
    ///
    /// ```text
    /// suffix_w[0] = 5 + (-2) + 3 + 0.5 = 6.5
    /// suffix_w[1] =      -2  + 3 + 0.5 = 1.5
    /// suffix_w[2] =            3 + 0.5 = 3.5
    /// suffix_w[3] =                0.5 = 0.5
    /// ```
    ///
    /// so `grad_x = [6.5, 1.5, 3.5, 0.5]` exactly -- verified in
    /// [`scan_add_gradient_matches_the_hand_derived_suffix_sum`]. `loss`
    /// itself is `1*5 + 3*(-2) + 6*3 + 10*0.5 = 5 - 6 + 18 + 5 = 22` (not
    /// asserted directly, but the arithmetic anyone re-deriving this by
    /// hand would check first).
    fn build_scan_add_loss() -> (Vec<Op>, NodeId, NodeId, NodeId) {
        let mut program = Vec::new();
        let x = leaf(&mut program, "x", 4);
        let w = leaf(&mut program, "w", 4);
        let cumsum = proxima_tensor::op::append(
            &mut program,
            Op::Reduce(Reduce {
                dtype: DType::FLOAT32,
                body: ScalarOp::Add,
                init: ReduceInit::Zero,
                operand: x,
                in_map: expr::identity(1),
                out_map: expr::identity(1),
                keep: Keep::Scan,
                name: None,
            }),
        );
        let product = proxima_tensor::op::append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Multiply,
                operands: vec![(cumsum, expr::identity(1)), (w, expr::identity(1))],
                name: None,
            },
        );
        let loss = expr::reduce(
            &mut program,
            DType::FLOAT32,
            ScalarOp::Add,
            ReduceInit::Zero,
            product,
            expr::identity(1),
            expr::broadcast(1),
        );
        (program, x, w, loss)
    }

    #[proxima::test]
    async fn scan_add_gradient_matches_the_hand_derived_suffix_sum() {
        let (program, x, _w, loss) = build_scan_add_loss();
        let x_values = [1.0f32, 2.0, 3.0, 4.0];
        let w_values = [5.0f32, -2.0, 3.0, 0.5];

        let differentiated = differentiate(&program, loss).expect("Keep::Scan(Add) differentiates");
        let grad_x = differentiated
            .gradient_of(x)
            .expect("x feeds the loss through the scan");
        let evaluated = proxima_tensor::cpu::evaluate_named(
            &differentiated.program,
            &[],
            &[("x", &x_values), ("w", &w_values)],
            &[grad_x],
        )
        .expect("scan adjoint program lowers and evaluates");
        let analytic = evaluated.get(grad_x).expect("grad_x requested").0;

        let expected = [6.5f32, 1.5, 3.5, 0.5];
        for (index, (&found, &wanted)) in analytic.iter().zip(expected.iter()).enumerate() {
            assert!(
                (found - wanted).abs() < 1e-5,
                "index {index}: got {found}, hand-derived {wanted}"
            );
        }
    }

    /// The numeric oracle: `loss` is linear in `x` (cumsum is linear, and
    /// `w` never multiplies against another function of `x`), so central
    /// difference has no curvature to blur -- a tight tolerance is a real
    /// check, not luck.
    #[proxima::test]
    async fn scan_add_gradient_matches_central_difference() {
        let (program, _x, _w, loss) = build_scan_add_loss();
        let x_values = [1.0f32, 2.0, 3.0, 4.0];
        let w_values = [5.0f32, -2.0, 3.0, 0.5];

        let differentiated = differentiate(&program, loss).expect("Keep::Scan(Add) differentiates");
        let grad_x = differentiated
            .gradient_of_named("x")
            .expect("x feeds the loss");
        let evaluated = proxima_tensor::cpu::evaluate_named(
            &differentiated.program,
            &[],
            &[("x", &x_values), ("w", &w_values)],
            &[grad_x],
        )
        .expect("scan adjoint program lowers and evaluates");
        let analytic = evaluated.get(grad_x).expect("grad_x requested").0;

        let loss_at = |perturbed: &[f32]| {
            proxima_tensor::cpu::evaluate_named(
                &program,
                &[],
                &[("x", perturbed), ("w", &w_values)],
                &[loss],
            )
            .expect("forward program lowers and evaluates")
            .get(loss)
            .expect("loss requested")
            .0[0]
        };

        let step = 1e-3f32;
        let mut perturbed = x_values.to_vec();
        for index in 0..x_values.len() {
            let original = perturbed[index];
            perturbed[index] = original + step;
            let plus = loss_at(&perturbed);
            perturbed[index] = original - step;
            let minus = loss_at(&perturbed);
            perturbed[index] = original;

            let numeric = (plus - minus) / (2.0 * step);
            let relative = (analytic[index] - numeric).abs()
                / (analytic[index].abs().max(numeric.abs()) + 1e-6);
            assert!(
                relative < 5e-3,
                "index {index}: analytic={} numeric={numeric}",
                analytic[index]
            );
        }
    }

    /// A `Reduce(Maximum, Keep::Scan)` (running max) has no adjoint here --
    /// [`AutogradError::ScanAdjointUnsupported`] is named, not silently
    /// mishandled.
    #[proxima::test]
    async fn scan_maximum_stays_named_rejected() {
        let mut program = Vec::new();
        let x = leaf(&mut program, "x", 4);
        let running_max = proxima_tensor::op::append(
            &mut program,
            Op::Reduce(Reduce {
                dtype: DType::FLOAT32,
                body: ScalarOp::Maximum,
                init: ReduceInit::NegativeInfinity,
                operand: x,
                in_map: expr::identity(1),
                out_map: expr::identity(1),
                keep: Keep::Scan,
                name: None,
            }),
        );
        let loss = expr::reduce(
            &mut program,
            DType::FLOAT32,
            ScalarOp::Add,
            ReduceInit::Zero,
            running_max,
            expr::identity(1),
            expr::broadcast(1),
        );

        let error = differentiate(&program, loss)
            .err()
            .expect("running-max scan has no adjoint rule here");
        assert!(
            matches!(error, AutogradError::ScanAdjointUnsupported { .. }),
            "{error:?}"
        );
    }
}

/// The unit tests' own shape step: infer the program once, then differentiate against it.
#[cfg(test)]
#[allow(clippy::expect_used)]
pub(crate) mod inferred {
    use proxima_tensor::op::{NodeId, Op};

    use super::{
        Differentiated, differentiate as differentiate_over,
        differentiate_wanted as differentiate_wanted_over,
    };
    use crate::error::AutogradError;

    pub(crate) fn differentiate(
        program: &[Op],
        loss: NodeId,
    ) -> Result<Differentiated, AutogradError> {
        let shapes = proxima_tensor::shape::infer(program, &[]).expect("the program infers");
        differentiate_over(program, loss, &shapes)
    }

    pub(crate) fn differentiate_wanted(
        program: &[Op],
        loss: NodeId,
        wanted: &[NodeId],
    ) -> Result<Differentiated, AutogradError> {
        let shapes = proxima_tensor::shape::infer(program, &[]).expect("the program infers");
        differentiate_wanted_over(program, loss, wanted, &shapes)
    }
}
