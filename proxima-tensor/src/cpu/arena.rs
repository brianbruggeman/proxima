use super::compute_element::ComputeElement;
use super::*;
use crate::op::ConstantLiteral;

pub(super) type MatmulCohort = ThreadCohort<TensorError>;
pub(super) type MatmulSession<'a> = CohortSession<'a, TensorError>;

/// The result of running a tensor program: every requested output's data
/// and shape, plus the peak number of live intermediate buffers the run
/// held at once, where that backend tracks it.
///
/// One type shared by every backend this crate and `omega` ship — a CPU run
/// and a Metal run report the identical shape, so a parity test compares
/// them directly with no adapter on either side. `peak_live_buffers` is
/// `Some` only where a backend actually counts it: [`evaluate_with_binder`] and
/// [`evaluate_parallel_with_binder`] track it against their own `Vec<Option<Vec<f32>>>`
/// buffer table (see [`Evaluated::peak_live_buffers`]'s own doc); a device
/// backend whose buffer lifetime is managed by its own allocator (Metal's
/// retain/release) reports `None` rather than a number that would not mean
/// the same thing.
#[derive(Debug)]
pub struct Evaluated {
    pub(super) root: NodeId,
    pub(super) results: Vec<(NodeId, Vec<u64>, TypedBuffer)>,
    pub(super) peak_live_buffers: Option<usize>,
    pub(super) placed: BTreeSet<NodeId>,
}

impl Evaluated {
    /// Builds a result directly from a backend's own bookkeeping. Public so
    /// a sibling backend (`omega`'s Metal driver) can report through this
    /// same type instead of minting its own — see the type's own doc for
    /// why one shared shape matters here.
    #[must_use]
    pub fn from_parts(
        root: NodeId,
        results: Vec<(NodeId, Vec<u64>, Vec<f32>)>,
        peak_live_buffers: Option<usize>,
    ) -> Self {
        Self::from_parts_with_placed(root, results, peak_live_buffers, BTreeSet::new())
    }

    /// Same contract as [`Evaluated::from_parts`], plus `placed`: the set of
    /// requested output nodes a backend deliberately skipped copying into
    /// `results` because their bytes already live in the caller's own
    /// buffer (`omega`'s `execute_plan_with_placements`) — [`Evaluated::get`]
    /// still reports `None` for one of these (there is no owned data here to
    /// hand back), but [`Evaluated::is_placed`] tells a caller that `None`
    /// meant "ask the placement, not the evaluator" rather than "this node
    /// was never computed at all".
    #[must_use]
    pub fn from_parts_with_placed(
        root: NodeId,
        results: Vec<(NodeId, Vec<u64>, Vec<f32>)>,
        peak_live_buffers: Option<usize>,
        placed: BTreeSet<NodeId>,
    ) -> Self {
        let typed = results
            .into_iter()
            .map(|(node, shape, data)| (node, shape, Element::wrap(data)))
            .collect();
        Self::from_typed_parts(root, typed, peak_live_buffers, placed)
    }

    /// The typed counterpart of [`Evaluated::from_parts_with_placed`]: each
    /// result is a [`TypedBuffer`], so an int64 or bool output keeps its
    /// element type. The f32 constructors wrap into this one; read a result
    /// back with [`Evaluated::get_typed`].
    #[must_use]
    pub const fn from_typed_parts(
        root: NodeId,
        results: Vec<(NodeId, Vec<u64>, TypedBuffer)>,
        peak_live_buffers: Option<usize>,
        placed: BTreeSet<NodeId>,
    ) -> Self {
        Self {
            root,
            results,
            peak_live_buffers,
            placed,
        }
    }

    /// The typed data and shape of a requested output, `None` under the same
    /// conditions as [`Evaluated::get`] minus the dtype one.
    #[must_use]
    pub fn get_typed(&self, node: NodeId) -> Option<(&TypedBuffer, &[u64])> {
        self.results
            .iter()
            .find(|(candidate, _, _)| *candidate == node)
            .map(|(_, shape, data)| (data, shape.as_slice()))
    }

    /// The element type of a requested output; use it to learn why
    /// [`Evaluated::get`] returned `None` for a non-f32 result.
    #[must_use]
    pub fn dtype_of(&self, node: NodeId) -> Option<DType> {
        self.get_typed(node).map(|(data, _)| data.dtype())
    }

    #[must_use]
    pub fn root(&self) -> &[f32] {
        self.get(self.root).map_or(&[], |(data, _)| data)
    }

    #[must_use]
    pub fn shape(&self) -> &[u64] {
        self.get(self.root).map_or(&[], |(_, shape)| shape)
    }

    /// The data and shape of a specific requested output, or `None` if
    /// `node` was not in the `outputs` passed to [`evaluate_with_binder`] — or, on a
    /// backend that reports placements (see [`Evaluated::is_placed`]), if
    /// `node`'s bytes were placed straight into a caller-owned buffer
    /// instead of being copied here. Call [`Evaluated::is_placed`] first to
    /// tell those two `None` cases apart. A third `None`: the result is not
    /// float32; [`Evaluated::dtype_of`] names its type and
    /// [`Evaluated::get_typed`] reads it.
    #[must_use]
    pub fn get(&self, node: NodeId) -> Option<(&[f32], &[u64])> {
        self.results
            .iter()
            .find(|(candidate, _, _)| *candidate == node)
            .and_then(|(_, shape, data)| Some((Element::unwrap_block(data)?, shape.as_slice())))
    }

    /// `true` if `node` was a requested output whose bytes a backend placed
    /// directly into the caller's own buffer rather than copying into this
    /// `Evaluated` — see [`Evaluated::from_parts_with_placed`]. A `false`
    /// return means either `node` was copied normally (check [`Evaluated::get`])
    /// or it was never a requested output at all.
    #[must_use]
    pub fn is_placed(&self, node: NodeId) -> bool {
        self.placed.contains(&node)
    }

    /// The most buffers ([`Op::Input`] inputs and computed intermediates)
    /// held live at any one point during the run, on a backend that counts
    /// it — `None` otherwise (see this type's own doc). The one number that
    /// proves streaming buffer lifetime is doing something: a long unary
    /// chain should hold a small constant, not one buffer per op.
    #[must_use]
    pub const fn peak_live_buffers(&self) -> Option<usize> {
        self.peak_live_buffers
    }

    /// Surrenders every result's storage into `scratch` instead of letting
    /// it drop, so a caller done reading this result can hand the same
    /// memory to [`evaluate_with_scratch_with_binder`]'s next call — the counterpart to
    /// that function's pool, letting a caller that already called it once
    /// avoid that function's per-call output allocation on every call after
    /// the first. A caller that never calls this just lets `Evaluated` drop
    /// normally, exactly as today.
    pub fn into_scratch(self, scratch: &mut Vec<Vec<f32>>) {
        scratch.extend(
            self.results
                .into_iter()
                .filter_map(|(_, _, data)| Element::unwrap_owned(data).ok()),
        );
    }
}

/// Everything [`evaluate_with_binder`] and [`evaluate_parallel_with_binder`] must agree on before
/// either one is free to choose how a single nest actually runs.
///
/// Each buffer-table slot is a [`Cow`]: `Borrowed` for an [`Op::Input`]
/// slice straight out of the caller's `blocks` (never written, never
/// retired — see [`prepare`]), `Owned` for a computed intermediate this
/// evaluator holds. `Cow<[f32]>`'s `Owned` associate is `Vec<f32>` (`[T]:
/// ToOwned<Owned = Vec<T>>`), so this is exactly the borrowed-or-owned shape
/// this table needs, with `Clone`/`Deref`/`into_owned` already provided —
/// no hand-rolled type earns a place next to it.
pub(super) struct Prepared<'block> {
    pub(super) root: NodeId,
    pub(super) shapes: shape::Shapes,
    pub(super) effective_outputs: Vec<NodeId>,
    pub(super) buffers: Vec<Option<Cow<'block, [f32]>>>,
    pub(super) resolved: Vec<BoundOp>,
    pub(super) retires: Vec<Vec<NodeId>>,
}

/// The preamble [`evaluate_with_binder`] and [`evaluate_parallel_with_binder`] share: shape
/// inference, output resolution, block binding, stride resolution, and
/// per-node buffer retirement. Neither evaluator's own body decides any of
/// this — the two diverge only in how one already-resolved [`BoundOp`]
/// node gets executed.
///
/// Stride resolution (and the fusion it decides) runs over the whole
/// program at once — see `bind::bind`'s docs. Buffer retirement below
/// is a separate, finer-grained liveness question over the *emitted* node
/// sequence: a held zip's own consumption is deferred to whenever its
/// consumer materializes it, which can be well after the expression
/// position `live::annotate` reasons about, so retirement here is computed
/// fresh over `resolved`, not reused from the fusion pass's liveness.
pub(super) fn prepare<'block>(
    program: &[Op],
    symbols: &[u64],
    blocks: &[&'block [f32]],
    outputs: &[NodeId],
    binder: StageBinder,
) -> Result<Prepared<'block>, TensorError> {
    let shapes = shape::infer(program, symbols)?;
    // `evaluate`/`evaluate_parallel`'s own `blocks: &[&[f32]]` is f32-only,
    // so neither has a quantized weight to offer this gate yet — see
    // `reject_non_float32`'s doc for what the empty set here is standing in
    // for and what `matmul_q4k_f32` covers instead.
    reject_non_float32(program, &BTreeSet::new())?;

    let root = program
        .len()
        .checked_sub(1)
        .map(|last| NodeId(last as u32))
        .ok_or(TensorError::Empty)?;
    for output in outputs {
        if output.0 as usize >= program.len() {
            return Err(TensorError::UnknownOutput(*output));
        }
    }
    let effective_outputs: Vec<NodeId> = if outputs.is_empty() {
        vec![root]
    } else {
        outputs.to_vec()
    };
    // a node the structural pass above exempted as an unreferenced dead leaf
    // can still be exactly what THIS call asked to get back — see
    // `reject_non_float32_outputs`'s own doc for why that stays a separate,
    // always-run, per-call check rather than folding `outputs` into the
    // cached pass above.
    reject_non_float32_outputs(program, &BTreeSet::new(), &effective_outputs)?;

    let block_nodes = block_node_ids(program);
    if blocks.len() != block_nodes.len() {
        return Err(TensorError::InputCountMismatch {
            expected: block_nodes.len(),
            found: blocks.len(),
        });
    }

    let mut buffers: Vec<Option<Cow<'block, [f32]>>> = vec![None; program.len()];
    for (node, data) in block_nodes.iter().zip(blocks.iter()) {
        let expected = element_count(shapes.of(*node));
        if data.len() != expected {
            return Err(TensorError::InputSizeMismatch {
                node: *node,
                expected,
                found: data.len(),
            });
        }
        buffers[node.0 as usize] = Some(Cow::Borrowed(data));
    }

    let resolved = bind_step(
        program,
        &shapes,
        &effective_outputs,
        &bind::LeafFormats::none(),
        binder,
    )?;
    let retires = node_retirement(&resolved, &effective_outputs);
    Ok(Prepared {
        root,
        shapes,
        effective_outputs,
        buffers,
        resolved,
        retires,
    })
}

/// Both evaluators reach the same [`Evaluated`] the same way once their
/// execution loop is done: read each requested output's shape and data
/// back out of the (by-then-retired-down) buffer table.
///
/// Takes `buffers` by value — both callers own the table and drop it right
/// after this returns — so the common case (each output node named once)
/// moves its data out instead of cloning it. A node named twice in
/// `effective_outputs` cannot be moved out twice: `repeats_later` detects
/// that and puts a clone back for the later occurrence to take instead, so
/// duplicate outputs still resolve correctly, just without the free move.
pub(super) fn finish(
    shapes: &shape::Shapes,
    effective_outputs: &[NodeId],
    mut buffers: Vec<Option<Cow<'_, [f32]>>>,
    exact: &[Option<TypedBuffer>],
    root: NodeId,
    peak_live_buffers: usize,
) -> Result<Evaluated, TensorError> {
    let mut results = Vec::with_capacity(effective_outputs.len());
    for (position, node) in effective_outputs.iter().enumerate() {
        let shape = shapes.of(*node).to_vec();
        let repeats_later = effective_outputs[position + 1..].contains(node);
        let data = match (
            exact[node.0 as usize].clone(),
            buffers[node.0 as usize].take(),
        ) {
            (Some(held), _) => held,
            (None, Some(buffer)) => {
                if repeats_later {
                    buffers[node.0 as usize] = Some(buffer.clone());
                }
                Element::wrap(buffer.into_owned())
            }
            (None, None) => return Err(TensorError::SlotMissing { node: *node }),
        };
        results.push((*node, shape, data));
    }

    Ok(Evaluated::from_typed_parts(
        root,
        results,
        Some(peak_live_buffers),
        BTreeSet::new(),
    ))
}

pub use crate::gdn::{GdnPrefillScan, GdnPrefillShape, run_gdn_prefill_scan};

/// Run a tensor program to f32 data.
///
/// `blocks` binds [`Op::Input`] inputs positionally, in the order they
/// appear in `program` — the local, single-partition case; a distributed
/// evaluator would instead resolve blocks by
/// [`name`](Op::name). `outputs` selects which nodes to return data for;
/// an empty slice means the root (the program's last expression) only.
///
/// Every call starts and ends with an empty reuse pool — see
/// [`evaluate_with_scratch_with_binder`] for the same contract with a caller-carried
/// pool that survives across calls.
pub fn evaluate_with_binder(
    program: &[Op],
    symbols: &[u64],
    blocks: &[&[f32]],
    outputs: &[NodeId],
    binder: StageBinder,
) -> Result<Evaluated, TensorError> {
    let mut pools = BufferPools::default();
    evaluate_pooled(program, symbols, blocks, outputs, &mut pools, binder)
}

/// Same contract as [`evaluate_with_binder`], but binds [`Op::Input`] inputs by
/// [`Op::name`] instead of position — the counterpart [`evaluate_with_binder`]'s own doc
/// promises for the distributed case: a partition crossing a wire
/// (`partition::partition_at`) renumbers a program, so positional order is
/// gone by the time a consumer half receives its inputs, and only `name`
/// survives the cut.
///
/// Every `named` entry here is float32 by construction (this function's own
/// signature), so this is `evaluate_named_via_arena` — [`StaticArena`]'s
/// buffer reuse, law 6∘5 weight packing, and dead/static-node skip, all
/// reached through a bounded process-wide cache (`ARENA_CACHE`/
/// `checkout_arena`, both private) rather than a caller-owned handle.
/// `evaluate_quantized_named`/`evaluate_quantized_with_scratch` remain the
/// entry point for a caller that mixes in real quantized weight blocks — a
/// capability [`StaticArena`] does not carry — but this function never
/// reaches that loop, since it never has anything but `Float32` blocks to
/// hand it.
///
/// `peak_live_buffers()` on the result is the plan's retirement-schedule
/// high-water mark, counted the way `evaluate_quantized_named` counts it,
/// so the f32 and packed loops report the same number for one program.
///
/// `binder` is the [`StageBinder`] every evaluator entry takes as its trailing parameter, so one
/// stage means one bind with one fusion policy.
pub fn evaluate_named_with_binder(
    program: &[Op],
    symbols: &[u64],
    named: &[(&str, &[f32])],
    outputs: &[NodeId],
    binder: StageBinder,
) -> Result<Evaluated, TensorError> {
    evaluate_named_via_arena(program, symbols, named, (&[], outputs), binder)
}

/// [`evaluate_named_with_binder`] with some inputs fed as exact [`TypedBuffer`]s: an input named in `exact`
/// is held in its own element row of the exact table, never narrowed to a word, so an integer
/// past the word's significand width reaches an integer row as it is. A word reader of such an
/// input is refused by [`TensorError::FormatMismatch`] naming the input node; a value the word
/// holds exactly is also readable as a word. An `exact` buffer whose dtype is not its input
/// node's, or whose length is not the node's element count, is refused naming the node.
///
/// # Errors
/// [`TensorError::UnboundInputName`] for a name no input leaf carries,
/// [`TensorError::FormatMismatch`] for a dtype that is not the leaf's, and every error
/// [`evaluate_named_with_binder`] raises.
pub fn evaluate_named_exact_with_binder(
    program: &[Op],
    symbols: &[u64],
    named: &[(&str, &[ConstantLiteral])],
    (exact, outputs): (&[(&str, &TypedBuffer)], &[NodeId]),
    binder: StageBinder,
) -> Result<Evaluated, TensorError> {
    let mut narrowed = Vec::with_capacity(exact.len());
    for (name, buffer) in exact {
        let node = exact_input_node(program, name, buffer)?;
        let words = buffer.to_words().ok_or(TensorError::SlotMissing { node })?;
        narrowed.push((*name, words));
    }
    let mut all: Vec<(&str, &[ConstantLiteral])> = named.to_vec();
    all.extend(
        narrowed
            .iter()
            .map(|(name, words)| (*name, words.as_slice())),
    );
    evaluate_named_via_arena(program, symbols, &all, (exact, outputs), binder)
}

pub(super) fn exact_input_node(
    program: &[Op],
    name: &str,
    buffer: &TypedBuffer,
) -> Result<NodeId, TensorError> {
    let node =
        node_named(program, name).ok_or_else(|| TensorError::UnboundInputName(name.to_string()))?;
    let expected = program[node.0 as usize].dtype();
    match buffer.dtype() == expected {
        true => Ok(node),
        false => Err(TensorError::FormatMismatch {
            node,
            expected,
            found: buffer.dtype(),
        }),
    }
}

/// [`evaluate_named_with_binder`] with every input carried as a [`QuantizedBlock`]: an
/// `f32` slice borrowed from the caller, an `i32` index tensor, or a packed
/// operand with its [`Codec`] layout. The plan, the plan cache and the loop
/// are [`evaluate_named_with_binder`]'s own -- a packed program is keyed into the same
/// `ARENA_CACHE` beside its packed node set, so its second call hits exactly
/// as an `f32` program's does. Exists because `evaluate_named`'s
/// `&[(&str, &[f32])]` parameter is what lets a call site pass arrays of
/// differing lengths in one literal; widening it to a generic operand broke
/// 80 such sites in this crate's own tests.
///
/// # Errors
/// The errors [`evaluate_named_with_binder`] raises, plus [`TensorError::NotLowerable`]
/// for a packed operand that no matmul or gather in `program` reads.
pub fn evaluate_named_operands_with_binder(
    program: &[Op],
    symbols: &[u64],
    named: &[(&str, QuantizedBlock<'_>)],
    outputs: &[NodeId],
    binder: StageBinder,
) -> Result<Evaluated, TensorError> {
    evaluate_named_via_arena(program, symbols, named, (&[], outputs), binder)
}

/// One output-set-dependent decision the planner made while building
/// `resolved` from `program` -- never evaluation state, only what
/// [`bind::bind`], [`dead_resolved_nodes`], [`node_retirement`],
/// `epilogue_fuse_plan` and `layer_norm_cluster_plan` decided given the
/// requested output set. `into` names the [`BoundOp`] the decision folded
/// `node` into, or the resolved position it retired against; `consumers`
/// is the fused-form consumer count at the moment of the decision, where
/// known (`0` where the underlying pass does not track it, e.g. `dead`/`retired`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlanDecision {
    pub node: NodeId,
    pub kind: &'static str,
    pub decision: &'static str,
    pub into: Option<NodeId>,
    pub consumers: u32,
}

/// Same admission pipeline [`evaluate_named_with_binder`] runs -- [`shape::infer`],
/// [`bind::bind`], [`dead_resolved_nodes`], [`node_retirement`], and the
/// epilogue/layer-norm rewrite worklist -- but returns every decision those
/// passes made instead of allocating buffers and interpreting `resolved`.
/// `named` is accepted only for signature parity with [`evaluate_named_with_binder`]:
/// every decision here depends on `program`/`symbols`/`outputs` alone, never
/// on tensor bytes, so a caller comparing two output sets on the identical
/// program can call this twice and diff the two `Vec<PlanDecision>` directly
/// -- built for a downstream consumer whose own test harness cannot easily
/// enable this crate's `instrument` feature to read the equivalent `debug!`
/// events `epilogue_fuse_plan`/`layer_norm_cluster_plan`/
/// [`dead_resolved_nodes`]/[`node_retirement`] already emit at the identical
/// decision points.
///
/// # Errors
/// The same errors [`evaluate_named_with_binder`] raises during planning: shape
/// inference failure, a non-`Float32` node, or an out-of-range output.
pub fn plan_trace_named_with_binder(
    program: &[Op],
    symbols: &[u64],
    named: &[(&str, &[f32])],
    outputs: &[NodeId],
    binder: StageBinder,
) -> Result<Vec<PlanDecision>, TensorError> {
    let _ = named;
    let shapes = shape::infer(program, symbols)?;
    reject_non_float32(program, &BTreeSet::new())?;
    let root = program
        .len()
        .checked_sub(1)
        .map(|last| NodeId(last as u32))
        .ok_or(TensorError::Empty)?;
    for output in outputs {
        if output.0 as usize >= program.len() {
            return Err(TensorError::UnknownOutput(*output));
        }
    }
    let effective_outputs: Vec<NodeId> = if outputs.is_empty() {
        vec![root]
    } else {
        outputs.to_vec()
    };
    reject_non_float32_outputs(program, &BTreeSet::new(), &effective_outputs)?;

    let resolved = bind_step(
        program,
        &shapes,
        &effective_outputs,
        &bind::LeafFormats::none(),
        binder,
    )?;
    let mut decisions = Vec::new();

    let bound_nodes: BTreeSet<NodeId> = resolved.iter().map(|computed| computed.node).collect();
    for index in 0..program.len() {
        let node = NodeId(index as u32);
        if bound_nodes.contains(&node) {
            continue;
        }
        let into = resolved
            .iter()
            .find(|computed| {
                computed
                    .operands()
                    .iter()
                    .any(|(operand, ..)| *operand == node)
            })
            .map(|computed| computed.node);
        decisions.push(PlanDecision {
            node,
            kind: "raw_op",
            decision: "absorbed",
            into,
            consumers: 0,
        });
    }

    for node in dead_resolved_nodes(&resolved, &effective_outputs) {
        decisions.push(PlanDecision {
            node,
            kind: "resolved_node",
            decision: "dead",
            into: None,
            consumers: 0,
        });
    }

    for (position, retired_here) in node_retirement(&resolved, &effective_outputs)
        .iter()
        .enumerate()
    {
        for &node in retired_here {
            decisions.push(PlanDecision {
                node,
                kind: "resolved_node",
                decision: "retired",
                into: resolved.get(position).map(|computed| computed.node),
                consumers: 0,
            });
        }
    }

    let (epilogue_fuse, layer_norm_cluster, _fires) = run_rewrite_worklist(
        &resolved,
        program.len(),
        &effective_outputs,
        &BTreeMap::new(),
    );
    for (&reduce_node, &(index, ..)) in &epilogue_fuse {
        decisions.push(PlanDecision {
            node: reduce_node,
            kind: "epilogue_fuse",
            decision: "fused",
            into: resolved.get(index).map(|computed| computed.node),
            consumers: 1,
        });
    }
    for (&r2_node, cluster) in &layer_norm_cluster {
        decisions.push(PlanDecision {
            node: r2_node,
            kind: "layer_norm_cluster",
            decision: "fused",
            into: resolved
                .get(cluster.tail_index)
                .map(|computed| computed.node),
            consumers: 1,
        });
    }

    Ok(decisions)
}

/// Same contract as [`evaluate_with_binder`], plus one capability a caller cannot get
/// from that function: `scratch` seeds this run's buffer-reuse pool instead
/// of starting it empty, and receives back whatever the pool held once the
/// run finished — most usefully, whatever a prior call's
/// [`Evaluated::into_scratch`] deposited into it. A caller that runs the
/// same program (or same-shaped programs) repeatedly and feeds each
/// result's storage back through `into_scratch` skips `evaluate`'s per-call
/// output allocation on every call after the first, without this crate ever
/// exposing an allocator or a persistent handle — the caller still decides
/// `scratch`'s lifetime, this function only ever borrows it. `evaluate`
/// itself is exactly this function with `scratch` starting, and ending,
/// empty.
pub fn evaluate_with_scratch_with_binder(
    program: &[Op],
    symbols: &[u64],
    blocks: &[&[f32]],
    outputs: &[NodeId],
    pools: &mut BufferPools,
    binder: StageBinder,
) -> Result<Evaluated, TensorError> {
    evaluate_pooled(program, symbols, blocks, outputs, pools, binder)
}

/// A [`bind::bind`]-shaped execution plan whose per-node output storage is
/// allocated exactly once and reused, unchanged in size, across every call
/// to [`evaluate_named_with_arena`] against the SAME `program` — the
/// static-arena counterpart to [`evaluate_named_with_binder`]. [`evaluate_named_with_binder`] itself
/// now reaches this SAME machinery by default, through a bounded process
/// cache (`ARENA_CACHE`) rather than a caller-held handle — see that
/// function's own doc. What a caller still gets ONLY by holding a
/// `StaticArena` directly: a GUARANTEED warm arena regardless of how many
/// OTHER distinct `(program, symbols, outputs)` shapes the process is
/// currently evaluating (the cache's own bound, `ARENA_CACHE_CAPACITY`,
/// can evict a shape `evaluate_named` alone would otherwise have to rebuild
/// on the next call), no mutex checkout/checkin per call, and the
/// in-place rebind lever ([`evaluate_named_with_arena_in_place`]) a shared
/// cache cannot offer since a rebind aliases buffers the caller alone
/// still owns identity of.
///
/// A caller running an identically-shaped program hundreds of times in a
/// row (a training loop, per `docs/discipline.md` ROW 164) that wants that
/// guarantee, rather than betting on the shared cache staying warm, still
/// builds and holds its own arena — the ONLY thing THIS type exists to buy
/// beyond what `evaluate_named` already does for free, per this crate's own
/// binary-question gate (`AGENTS.md`,
/// guiding-principles §1: "what can a caller do that they could not
/// before").
pub struct StaticArena {
    pub(super) elements: Box<[ComputeElement]>,
    /// One element per program node, input leaves included, from the program's own dtypes
    /// ([`ComputeElement::plan_nodes`]); a bitcast reads its source's row here.
    pub(super) node_elements: Box<[ComputeElement]>,
    pub(super) resolved: Vec<BoundOp>,
    pub(super) shapes: shape::Shapes,
    pub(super) effective_outputs: Vec<NodeId>,
    pub(super) root: NodeId,
    pub(super) input_names: Vec<(NodeId, String)>,
    pub(super) buffers: Vec<Option<Vec<f32>>>,
    /// The exact sibling of `buffers`, indexed by node: a node held here is in
    /// no word slot, except an integer input, which keeps its word slot for
    /// word readers while its exact buffer serves index readers.
    pub(super) exact: Vec<Option<TypedBuffer>>,
    /// Every [`input_names`] node [`build_static_arena_with_constants`]'s own
    /// `constant_inputs` loop already bound with real data before this arena
    /// was handed back — `bind_named_inputs_into_arena`'s own `require_all`
    /// check reads this so a caller who stops re-passing an already-bound
    /// weight every call is not an unbound-input error: the byte compare
    /// this field lets a caller skip is the same 132 MB memcmp
    /// `docs/discipline.md`'s rebind-identity task measured at ~4.46 ms/call
    /// of BGE's sealed evaluate. A name absent here still goes through the
    /// full bind-and-compare path the instant a caller DOES re-pass it
    /// (`bind_named_inputs_into_arena`'s `Some(data)` arm never consults
    /// this set), so a re-sent constant is exactly as safe as before.
    pub(super) constant_bound: BTreeSet<NodeId>,
    /// Nodes in `resolved` with zero consumers among every other resolved
    /// node's own operands and no membership in `effective_outputs` —
    /// `docs/discipline.md` ROW 166's own dead node (`bind`'s
    /// `differentiate_elementwise` builds both a `Multiply`'s operand
    /// contributions before `route_contribution`'s `is_unwanted_input` gate
    /// ever runs, so the unwanted one is bound but never read). Computed
    /// once here, against `BoundOp::operands()` — which already carries
    /// every source a fused/composed body absorbed, since fusion moves a
    /// source node into the fusing op's own physical operand list rather
    /// than leaving a separate reference behind — so a node consumed only
    /// inside a composed body is correctly counted live. `run_resolved_nodes_in_arena`
    /// skips these; every other field above (`resolved`, `shapes`,
    /// `effective_outputs`, `bind::bind`'s own fusion decisions) is
    /// untouched, which is what keeps every fusion/eligibility decision
    /// exactly as ROW 166's graph-level attempt found it, before either the
    /// node it deleted or the sibling that regressed once it was gone
    /// existed as candidates to remove.
    pub(super) dead: BTreeSet<NodeId>,
    /// `resolved` nodes whose [`BoundOpKind`] is `Constant` or `Iota` —
    /// `docs/discipline.md` ROW 174's own found lever: a `Constant`'s value
    /// is a literal baked into the `BoundOp` at `bind::bind` time
    /// (`run_constant`'s whole body is `output.fill(value)`, no operand
    /// read) and an `Iota`'s output is derived purely from its own position
    /// in `BoundOp::extents` (`run_iota`, also no operand read) — both are
    /// call-invariant by construction, since neither `BoundOpKind::operands()`
    /// entry exists for either variant (`bind.rs`'s own `operands()` match
    /// returns `&[]` for `Iota | Constant`). Run once inside
    /// `build_static_arena`, then skipped forever by
    /// `run_resolved_nodes_in_arena`, the same "computed once, cheap to
    /// consult" shape `dead` above already uses. Never overlaps `dead`: a
    /// node here is either a requested output (kept, still run once) or
    /// consumed by a live sibling (kept, still run once) — `dead_resolved_nodes`
    /// only drops nodes with zero consumers and no output membership, which
    /// this field does not gate on.
    pub(super) static_nodes: BTreeSet<NodeId>,
    /// Law 6∘5 weight packing (`docs/rewrite-algebra.md` section 6): every
    /// width-tile [`Keep::Reduce`] node whose `b` operand was named in
    /// [`build_static_arena_with_constants`]'s own `constant_inputs`, keyed
    /// by the REDUCE node's [`NodeId`] (not the weight's), since
    /// [`run_resolved_nodes_in_arena`] looks this map up per resolved node
    /// on its way to deciding whether to route through
    /// [`run_reduce`]'s packed arm. Always empty off `aarch64` or with the
    /// bench/test escape valve `set_pack_at_plan_time_enabled` (aarch64-only)
    /// flipped off -- [`build_packed_width_panels`] is the only populator and it checks
    /// the valve before scanning.
    pub(super) packed_width_panels: BTreeMap<NodeId, PackedWidthPanels>,
    /// `run_rewrite_worklist`'s law 1/2 admission (`docs/rewrite-algebra.md`
    /// §8), computed exactly once here rather than per
    /// [`evaluate_named_with_arena`] call -- the entire point of an arena is
    /// amortizing work that would otherwise repeat every step, and a
    /// fusion plan is call-invariant for exactly the same reason
    /// `resolved`/`shapes` are: it is derived purely from `resolved`'s own
    /// structure, which never changes across calls against this arena.
    /// Reduce `NodeId` -> (consumer's `resolved` index, fire position,
    /// kind, hoist axis), identical shape to
    /// [`evaluate_quantized_with_scratch`]'s own local of the same name.
    pub(super) epilogue_fuse_plan: SingleHopEpiloguePlan,
    /// `run_rewrite_worklist`'s law 2 cluster upgrade, same call-invariance
    /// argument as `epilogue_fuse_plan` above.
    pub(super) layer_norm_cluster_plan: BTreeMap<NodeId, LayerNormClusterPlan>,
    /// Union of every node `epilogue_fuse_plan`/`layer_norm_cluster_plan`
    /// makes dead weight -- `run_resolved_nodes_in_arena` skips these
    /// exactly like `dead`/`static_nodes`, except the skip is a fusion
    /// decision rather than a liveness one: the node IS a real,
    /// non-dead operand elsewhere in `resolved` (so it stays out of
    /// `dead`), its buffer is simply filled by a fused kernel at
    /// `epilogue_fuse_fire_at`/`layer_norm_cluster_fire_at`'s own
    /// position instead of by `run_node_into` at its own natural position.
    pub(super) epilogue_fuse_skip: BTreeSet<NodeId>,
    /// `epilogue_fuse_plan` grouped by `fire_position`, same shape and
    /// same reasoning as `evaluate_quantized_with_scratch`'s own local:
    /// lets the arena's per-position loop ask "does anything fire here"
    /// in O(1) instead of scanning the whole plan every position.
    pub(super) epilogue_fuse_fire_at: BTreeMap<usize, Vec<NodeId>>,
    /// `layer_norm_cluster_plan` grouped by `fire_position`, sibling to
    /// `epilogue_fuse_fire_at` above.
    pub(super) layer_norm_cluster_fire_at: BTreeMap<usize, Vec<NodeId>>,
    /// Per `resolved` position, the recyclable nodes whose last reader is
    /// that position (cluster operands deferred to their fire position):
    /// `run_resolved_nodes_in_arena` moves each one's buffer into
    /// `free_buffers` there. Inputs, static and dead nodes, and requested
    /// outputs never appear, so they stay resident across calls.
    pub(super) retires: Vec<Vec<NodeId>>,
    /// Buffers retired by `retires`, handed back out by `take_or_allocate`
    /// to the next node that needs an output; persists across calls, so a
    /// steady-state call allocates nothing.
    pub(super) free_buffers: Vec<Vec<f32>>,
    /// Retired typed buffers ([`float64_island`]'s f64 accumulation and the
    /// exact table's Int32 index nodes), reused by the next call the way
    /// `free_buffers` serves the f32 ones — one list matched by dtype and
    /// capacity instead of a per-format `Vec<Vec<f64>>`.
    pub(super) typed_pool: Vec<TypedBuffer>,
    /// The f64 island's per-node wide table, sized once on the first FLOAT64
    /// node and reused across calls so a steady-state call reallocates nothing.
    pub(super) wide: Vec<Option<Cow<'static, [f64]>>>,
    /// The most buffers the retirement schedule holds live at once, counted
    /// the way `evaluate_quantized_with_scratch` counts them (inputs live
    /// from the start, one per produced node, one per fused fire, one less
    /// per retirement), call-invariant so derived once at build time.
    pub(super) peak_live_buffers: usize,
    /// Input nodes bound as packed operands: the plan identity that
    /// [`checkout_arena`] keys on beside `(program, symbols, outputs)`, so a
    /// packed program and the same program in f32 are two plans in the one cache.
    pub(super) packed_nodes: BTreeSet<NodeId>,
    /// Packed nodes some resolved node reads as a plain f32 operand or a
    /// caller requested as an output; dequantized into their resident slot
    /// once per call. Every other packed node has no f32 slot at all.
    pub(super) materialize_packed: BTreeSet<NodeId>,
}

// `StaticArena::dead`'s own computation -- every `resolved` node neither
// consumed by another resolved node nor named in `effective_outputs`
// (`docs/discipline.md` ROW 166/167) -- now lives at
// [`bind::dead_resolved_nodes`] so a stateless GPU backend can reuse the
// identical scan to drop a dead node from its own dispatch list outright,
// instead of this arena's own execution-time skip path (which a driver with
// no persistent arena has no analogue for).

/// `StaticArena::static_nodes` documents: every LIVE `resolved` node whose
/// [`BoundOpKind`] is `Constant` or `Iota` — excludes anything already in
/// `dead` (no reason to run a dead constant even once) since callers pass
/// `dead` alongside this set to build the union `run_resolved_nodes_in_arena`
/// skips. See `docs/discipline.md` ROW 174.
///
/// Also closes over [`BoundOpKind::Elementwise`]: a node every one of whose
/// read sources (operands, gather index nodes, per [`read_nodes`]) is already
/// static computes the same values on every call, so it is static too. This is
/// what the lowered `Reshape` split is: `Iota * stride + Iota` building a flat
/// index table that only `Lookup` reads ever consume. `resolved` is in
/// execution order, so one forward pass sees every producer before its reader.
pub(super) fn static_resolved_nodes(
    resolved: &[BoundOp],
    dead: &BTreeSet<NodeId>,
) -> BTreeSet<NodeId> {
    let mut static_nodes = BTreeSet::new();
    for computed in resolved {
        if computed.dtype == DType::FLOAT64 || dead.contains(&computed.node) {
            continue;
        }
        let leaf = matches!(
            computed.kind,
            BoundOpKind::Constant { .. } | BoundOpKind::Iota
        );
        let folds = matches!(computed.kind, BoundOpKind::Elementwise { .. })
            && read_nodes(computed)
                .iter()
                .all(|read| static_nodes.contains(read));
        if leaf || folds {
            static_nodes.insert(computed.node);
        }
    }
    static_nodes
}

/// Builds a [`StaticArena`] for `program`: runs shape inference and
/// [`bind::bind`] once, then pre-sizes the buffer of every [`Op::Input`], every
/// static or dead node and every requested output at its final,
/// call-invariant length; those live at a fixed index for the arena's whole
/// lifetime. Every other computed node takes its output from `free_buffers`
/// and returns it there at its last read per the plan's retirement schedule,
/// so a steady-state [`evaluate_named_with_arena`] call does no
/// `shape::infer`, no `bind::bind` and no `Vec` allocation, and the arena
/// holds the schedule's peak instead of one buffer per node.
///
/// # Errors
/// The same shape/dtype/output errors [`evaluate_named_with_binder`] itself raises,
/// since this runs the identical `prepare`-shaped validation once up front
/// instead of on every call.
pub fn build_static_arena_with_binder(
    program: &[Op],
    symbols: &[u64],
    outputs: &[NodeId],
    binder: StageBinder,
) -> Result<StaticArena, TensorError> {
    build_static_arena_with_constants_and_binder(program, symbols, outputs, &[], binder)
}

/// [`build_static_arena_with_binder`], plus one capability it does not have: `constant_inputs`
/// binds a set of [`Op::Input`] names with their real, call-invariant data
/// (a weight tensor loaded once from a checkpoint, never re-derived per
/// step) BEFORE the static pass runs, and every width-tile [`Keep::Reduce`]
/// node reading one of them as its 2-D `b` operand gets that operand
/// packed once, right here, into a panel layout the width-tile kernel reads
/// sequentially (law 6∘5, `docs/rewrite-algebra.md` section 6, private
/// `PackedWidthPanels`/`build_packed_width_panels` within this module).
/// `constant_inputs` entries are bound exactly like an initial
/// [`evaluate_named_with_arena`] call's `named` would bind them; a caller
/// that later re-sends the SAME name via `evaluate_named_with_arena`
/// overwrites the identical bytes (weights do not change across BGE
/// sentences), so the packed panel built here stays valid for the arena's
/// whole lifetime without needing to be rebuilt.
///
/// Default-on since `docs/discipline.md` ROW 207's promotion, `aarch64`
/// only — off aarch64, or with the bench/test escape valve
/// `set_pack_at_plan_time_enabled` (aarch64-only) flipped off, this is
/// byte-for-byte [`build_static_arena_with_binder`] plus binding `constant_inputs` into
/// the arena's input buffers, no packing performed.
///
/// # Errors
/// The same errors [`build_static_arena_with_binder`] raises, plus
/// [`TensorError::UnboundInputName`] if a `constant_inputs` name is not one
/// of `program`'s [`Op::Input`] names, and [`TensorError::InputSizeMismatch`]
/// if its data does not match that input's inferred shape.
pub fn build_static_arena_with_constants_and_binder(
    program: &[Op],
    symbols: &[u64],
    outputs: &[NodeId],
    constant_inputs: &[(&str, &[f32])],
    binder: StageBinder,
) -> Result<StaticArena, TensorError> {
    build_static_arena_with_packed(
        program,
        symbols,
        outputs,
        constant_inputs,
        &BTreeMap::new(),
        binder,
    )
}

pub(super) fn build_static_arena_with_packed(
    program: &[Op],
    symbols: &[u64],
    outputs: &[NodeId],
    constant_inputs: &[(&str, &[f32])],
    packed: &BTreeMap<NodeId, QuantizedBlock<'_>>,
    binder: StageBinder,
) -> Result<StaticArena, TensorError> {
    let packed_nodes: BTreeSet<NodeId> = packed.keys().copied().collect();
    let shapes = shape::infer(program, symbols)?;
    reject_non_float32(program, &packed_nodes)?;

    let root = program
        .len()
        .checked_sub(1)
        .map(|last| NodeId(last as u32))
        .ok_or(TensorError::Empty)?;
    for output in outputs {
        if output.0 as usize >= program.len() {
            return Err(TensorError::UnknownOutput(*output));
        }
    }
    let effective_outputs: Vec<NodeId> = if outputs.is_empty() {
        vec![root]
    } else {
        outputs.to_vec()
    };
    reject_non_float32_outputs(program, &packed_nodes, &effective_outputs)?;

    let block_nodes = block_node_ids(program);
    let mut input_names = Vec::with_capacity(block_nodes.len());
    let mut buffers: Vec<Option<Vec<f32>>> = vec![None; program.len()];
    for node in &block_nodes {
        let name = program[node.0 as usize]
            .name()
            .ok_or(TensorError::UnnamedInput(*node))?;
        input_names.push((*node, String::from(name)));
        buffers[node.0 as usize] = Some(vec![0.0f32; element_count(shapes.of(*node))]);
    }

    let planning_outputs = quantized_gather_planning_outputs(program, packed, &effective_outputs);
    let resolved = bind_step(
        program,
        &shapes,
        &planning_outputs,
        &bind::LeafFormats::from_block_map(packed),
        binder,
    )?;
    let dead = dead_resolved_nodes(&resolved, &effective_outputs);
    super::run_int8_activation_dot::refuse_live_quantized_activation_readers(&resolved, &dead)?;
    let static_nodes = static_resolved_nodes(&resolved, &dead);
    let recyclable = recyclable_nodes(&resolved, &dead, &static_nodes, &effective_outputs);
    for computed in &resolved {
        if !recyclable.contains(&computed.node) {
            buffers[computed.node.0 as usize] = Some(vec![0.0f32; computed.output_len()]);
        }
        // `state_out` (ROW 547, `docs/discipline.md`): `GatedDeltaNet`'s own
        // second output never appears as any resolved node's `.node`, so the
        // loop above never sizes its slot -- size it here, once, the same
        // way every other resolved node's own buffer is pre-sized.
        if let BoundOpKind::GatedDeltaNet {
            state_out,
            head_k_dim,
            head_v_dim,
            num_v_heads,
            ..
        } = &computed.kind
        {
            let state_len = (*head_k_dim * *head_v_dim * *num_v_heads) as usize;
            buffers[state_out.0 as usize] = Some(vec![0.0f32; state_len]);
        }
        // ROW 569: `MoeTopK`'s own `2 * top_k` extra outputs never appear as
        // any resolved node's `.node` either, for the same reason `state_out`
        // does not -- size every one of them here, one scalar slot apiece
        // (`moe_topk_extra_outputs` names each one's length).
        for (extra_node, length) in computed
            .kind
            .moe_topk_extra_outputs(computed.extents.iter().product::<u64>() as usize)
        {
            buffers[extra_node.0 as usize] = Some(vec![0.0f32; length]);
        }
        // Candidate B's integration (`R9/PROGRESS.md`'s own "Candidate B"
        // sections): `cached_weight_sum`/`new_weight_sum` never appear as
        // any resolved node's own `.node` (one scalar per attention row,
        // the same "extra output" shape `MoeTopK`'s own routes/weights
        // establish); `new_attended` is `attention_rows * head_dim` values.
        // Sized here, once, so `run_resolved_nodes_in_arena`'s own
        // persistence write below has a pre-sized slot to land in.
        if let BoundOpKind::CachedSoftmaxWeights {
            attention_rows,
            head_dim,
            cached_weight_sum,
            new_weight_sum,
            new_attended,
            ..
        } = &computed.kind
        {
            let row_count = *attention_rows as usize;
            buffers[cached_weight_sum.0 as usize] = Some(vec![0.0f32; row_count]);
            buffers[new_weight_sum.0 as usize] = Some(vec![0.0f32; row_count]);
            buffers[new_attended.0 as usize] = Some(vec![0.0f32; row_count * *head_dim as usize]);
        }
        // `round_outputs[1..]` (ROW 569's own shape, generalized): the k-1
        // round-sibling nodes this fusion dropped from `resolved` never
        // appear as any resolved node's own `.node` either -- size each
        // one's slot here, same length as `round_outputs[0]`'s own
        // `BoundOp::output_len` (every round shares one output shape).
        if let BoundOpKind::RoundBatchedReduce { round_outputs, .. } = &computed.kind {
            let round_len = computed.output_len();
            for extra_node in round_outputs.iter().skip(1) {
                buffers[extra_node.0 as usize] = Some(vec![0.0f32; round_len]);
            }
        }
    }
    let materialize_packed = packed_nodes_to_materialize(&resolved, &effective_outputs, packed);
    for node in packed_nodes
        .iter()
        .filter(|node| !materialize_packed.contains(node))
    {
        buffers[node.0 as usize] = None;
    }

    // Computed exactly once, here, never inside `run_resolved_nodes_in_arena`
    // -- fusion is call-invariant over `resolved`'s own structure, the same
    // amortization argument this arena already applies to `shapes`/`resolved`
    // themselves. `quantized_weights` is always empty: a `StaticArena` is
    // f32-only (`reject_non_float32` above), so `epilogue_fuse_plan`'s own
    // quantized-weight exclusion guard is a no-op here, matching
    // `evaluate_named`'s own all-`Float32` call into this same machinery.
    let (epilogue_fuse_plan, layer_norm_cluster_plan, rewrite_fires) =
        run_rewrite_worklist(&resolved, program.len(), &effective_outputs, packed);
    record_rewrite_engine_fires(&rewrite_fires);
    let (epilogue_fuse_skip, epilogue_fuse_fire_at, layer_norm_cluster_fire_at) =
        fusion_schedule(&resolved, &epilogue_fuse_plan, &layer_norm_cluster_plan);
    let logical_retires = retirement_schedule(
        &resolved,
        &effective_outputs,
        &layer_norm_cluster_plan,
        &epilogue_fuse_skip,
    );
    let retires = physical_retires(&logical_retires, &recyclable);

    // bound before the static pass so a `Constant`/`Iota` node consuming one
    // of these (unlikely for a weight but not disallowed) sees the real
    // value too — matches `bind_named_inputs_into_arena`'s own per-slot
    // copy, just against the zero-initialized buffer this function itself
    // just built above.
    let mut constant_bound = BTreeSet::new();
    for (name, data) in constant_inputs {
        let (node, _) = input_names
            .iter()
            .find(|(_, candidate)| candidate == name)
            .ok_or_else(|| TensorError::UnboundInputName(String::from(*name)))?;
        let slot = buffers[node.0 as usize].as_mut().ok_or(TensorError::NotLowerable {
            node: *node,
            reason: "static arena has no pre-sized slot for this constant input -- build_static_arena did not size it",
        })?;
        if slot.len() != data.len() {
            return Err(TensorError::InputSizeMismatch {
                node: *node,
                expected: slot.len(),
                found: data.len(),
            });
        }
        slot.copy_from_slice(data);
        constant_bound.insert(*node);
    }

    let elements = ComputeElement::plan(&resolved);
    let node_elements = ComputeElement::plan_nodes(program);
    let mut exact = vec![None; buffers.len()];
    for (position, computed) in resolved.iter().enumerate() {
        if !static_nodes.contains(&computed.node) {
            continue;
        }
        let node_index = computed.node.0 as usize;
        let mut output = buffers[node_index].take().ok_or(TensorError::NotLowerable {
            node: computed.node,
            reason: "static arena has no pre-sized slot for this resolved node -- build_static_arena did not size it",
        })?;
        run_node_into(
            computed,
            &buffers,
            None,
            None,
            None,
            &mut output,
        )?;
        let mut build_pool = Vec::new();
        exact_store::step(
            computed,
            elements[position],
            &mut output,
            (&mut exact, &mut build_pool),
        )?;
        buffers[node_index] = Some(output);
    }

    #[cfg(target_arch = "aarch64")]
    let packed_width_panels =
        build_packed_width_panels(&resolved, &shapes, &buffers, &input_names, constant_inputs);
    #[cfg(not(target_arch = "aarch64"))]
    let packed_width_panels = BTreeMap::new();

    let mut arena = StaticArena {
        elements,
        node_elements,
        resolved,
        shapes,
        effective_outputs,
        root,
        input_names,
        exact,
        buffers,
        constant_bound,
        dead,
        static_nodes,
        packed_width_panels,
        epilogue_fuse_plan,
        layer_norm_cluster_plan,
        epilogue_fuse_skip,
        epilogue_fuse_fire_at,
        layer_norm_cluster_fire_at,
        packed_nodes,
        materialize_packed,
        retires,
        free_buffers: Vec::new(),
        typed_pool: Vec::new(),
        wide: Vec::new(),
        peak_live_buffers: 0,
    };
    arena.peak_live_buffers = arena.peak_live_under(&logical_retires);
    Ok(arena)
}

fn recyclable_nodes(
    resolved: &[BoundOp],
    dead: &BTreeSet<NodeId>,
    static_nodes: &BTreeSet<NodeId>,
    effective_outputs: &[NodeId],
) -> BTreeSet<NodeId> {
    resolved
        .iter()
        .map(|computed| computed.node)
        .filter(|node| {
            !dead.contains(node)
                && !static_nodes.contains(node)
                && !effective_outputs.contains(node)
        })
        .collect()
}

fn physical_retires(
    logical_retires: &[Vec<NodeId>],
    recyclable: &BTreeSet<NodeId>,
) -> Vec<Vec<NodeId>> {
    logical_retires
        .iter()
        .map(|nodes| {
            nodes
                .iter()
                .copied()
                .filter(|node| recyclable.contains(node))
                .collect()
        })
        .collect()
}

fn extra_output_slots(computed: &BoundOp) -> Vec<(NodeId, bool)> {
    let token_count = computed.extents.iter().product::<u64>() as usize;
    let topk = computed
        .kind
        .moe_topk_extra_outputs(token_count)
        .into_iter()
        .map(|(node, _)| (node, true));
    let others: Vec<(NodeId, bool)> = match &computed.kind {
        BoundOpKind::GatedDeltaNet { state_out, .. } => vec![(*state_out, false)],
        BoundOpKind::CachedSoftmaxWeights {
            cached_weight_sum,
            new_weight_sum,
            new_attended,
            ..
        } => vec![
            (*cached_weight_sum, true),
            (*new_weight_sum, true),
            (*new_attended, true),
        ],
        BoundOpKind::RoundBatchedReduce { round_outputs, .. } => round_outputs
            .iter()
            .skip(1)
            .map(|node| (*node, false))
            .collect(),
        _ => Vec::new(),
    };
    topk.chain(others).collect()
}

pub(super) fn output_buffer(
    slot: &mut Option<Vec<f32>>,
    pool: &mut Vec<Vec<f32>>,
    length: usize,
) -> Vec<f32> {
    slot.take()
        .unwrap_or_else(|| take_or_allocate(pool, length))
}

impl StaticArena {
    fn produced_at(&self, position: usize) -> Vec<(NodeId, bool)> {
        let computed = &self.resolved[position];
        let mut produced = Vec::new();
        if !self.epilogue_fuse_skip.contains(&computed.node) {
            produced.extend(extra_output_slots(computed));
            produced.push((computed.node, true));
        }
        for reduce_node in self
            .epilogue_fuse_fire_at
            .get(&position)
            .into_iter()
            .flatten()
        {
            if let Some(&(consumer_index, ..)) = self.epilogue_fuse_plan.get(reduce_node) {
                produced.push((self.resolved[consumer_index].node, true));
            }
        }
        for reduce_node in self
            .layer_norm_cluster_fire_at
            .get(&position)
            .into_iter()
            .flatten()
        {
            if let Some(cluster) = self.layer_norm_cluster_plan.get(reduce_node) {
                produced.push((self.resolved[cluster.tail_index].node, true));
            }
        }
        produced
    }

    fn peak_live_under(&self, retires: &[Vec<NodeId>]) -> usize {
        let mut live = vec![false; self.buffers.len()];
        for (node, _) in &self.input_names {
            live[node.0 as usize] = true;
        }
        let mut count = self.input_names.len();
        let mut peak = count;
        for (position, retired_here) in retires.iter().enumerate() {
            for (node, counted) in self.produced_at(position) {
                live[node.0 as usize] = true;
                count += usize::from(counted);
                peak = peak.max(count);
            }
            for retired in retired_here {
                if core::mem::take(&mut live[retired.0 as usize]) {
                    count = count.saturating_sub(1);
                }
            }
        }
        peak
    }
}

pub(super) fn packed_nodes_to_materialize(
    resolved: &[BoundOp],
    effective_outputs: &[NodeId],
    packed: &BTreeMap<NodeId, QuantizedBlock<'_>>,
) -> BTreeSet<NodeId> {
    non_primary_operand_reads(resolved, packed)
        .map(|(_, operand)| operand)
        .chain(effective_outputs.iter().copied())
        .filter(|node| packed.contains_key(node))
        .collect()
}

/// Runs `arena`'s already-[`bind::bind`]-resolved program once against this
/// step's `named` host buffers, writing every input and every computed
/// node's output into the SAME per-node storage [`build_static_arena_with_binder`]
/// sized once. The only allocation on this call's own path is the small,
/// output-count-sized clone [`Evaluated`] needs to hand results back to a
/// caller that runs another step against the same arena immediately after
/// — the arena's own buffers must survive this call, so results are copied
/// out, never moved out (unlike `evaluate_pooled`'s one-shot table).
///
/// # Errors
/// [`TensorError::UnboundInputName`] if `named` has no entry for one of
/// the program's [`Op::Input`] names; [`TensorError::InputSizeMismatch`] if
/// a bound buffer's length no longer matches the size [`build_static_arena_with_binder`]
/// fixed for it (a genuinely different-shaped call, not a training step).
pub fn evaluate_named_with_arena(
    arena: &mut StaticArena,
    named: &[(&str, &[f32])],
) -> Result<Evaluated, TensorError> {
    bind_named_inputs_into_arena(arena, named, true)?;
    run_resolved_nodes_in_arena(arena, &BTreeMap::new())?;

    let results = arena_results(arena)?;

    Ok(Evaluated::from_typed_parts(
        arena.root,
        results,
        Some(arena.peak_live_buffers),
        BTreeSet::new(),
    ))
}

/// Every requested output as an exact buffer: the exact table first, then the
/// word table; a node in neither is `SlotMissing`.
fn arena_results(arena: &StaticArena) -> Result<Vec<(NodeId, Vec<u64>, TypedBuffer)>, TensorError> {
    arena
        .effective_outputs
        .iter()
        .map(|node| {
            let shape = arena.shapes.of(*node).to_vec();
            let data = slot_typed(&arena.buffers, &arena.exact, *node)?;
            Ok((*node, shape, data))
        })
        .collect()
}

/// Reinterprets `slice` as raw bytes, no copy -- `f32` has no padding and
/// `u8` has alignment 1, so any valid `&[f32]` pointer/length is a valid
/// `&[u8]` view of the identical `size_of_val(slice)` bytes.
///
/// # Safety
/// None required beyond `slice` itself being a valid `&[f32]`, which the
/// caller already has by construction -- this is a pointer-cast view, never
/// a mutation, so no aliasing or lifetime hazard beyond what `slice` already
/// carries.
pub(super) fn f32_slice_as_bytes(slice: &[f32]) -> &[u8] {
    // SAFETY: `f32` is `Copy`, has no padding bytes, and `u8`'s alignment
    // (1) never exceeds `f32`'s -- reinterpreting the same backing memory as
    // `size_of_val(slice)` bytes is always valid.
    unsafe {
        core::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), core::mem::size_of_val(slice))
    }
}

/// [`evaluate_named_with_arena`]'s own input-binding loop, factored out so
/// [`evaluate_named_with_arena_in_place`] can reuse it with `require_all =
/// false`: a name absent from `named` is treated as "already correct in
/// the arena" (the in-place rebind lever put it there) rather than an
/// error, instead of duplicating the loop body.
pub(super) fn bind_named_inputs_into_arena<'operand, Operand>(
    arena: &mut StaticArena,
    named: &[(&str, Operand)],
    require_all: bool,
) -> Result<(), TensorError>
where
    Operand: Into<QuantizedBlock<'operand>> + Copy,
{
    #[cfg(feature = "instrument")]
    let compare_started = instrument::read_ticks();
    for (node, name) in &arena.input_names {
        let found = named
            .iter()
            .find(|(candidate, _)| candidate == name)
            .map(|(_, operand)| (*operand).into());
        let data = match found {
            Some(QuantizedBlock::Float32(data)) => data,
            Some(QuantizedBlock::Int32(values)) => {
                fill_integer_input(
                    *node,
                    arena.buffers[node.0 as usize].as_mut(),
                    &mut arena.exact[node.0 as usize],
                    values,
                )?;
                continue;
            }
            Some(QuantizedBlock::Packed { .. } | QuantizedBlock::PackedStrided { .. }) => continue,
            // A name `build_static_arena_with_constants`'s own `constant_inputs`
            // loop already bound is correct in the arena right now without
            // being re-passed -- `require_all` asks "is every genuine input
            // satisfied", not "is every name present in `named`", and a
            // constant-bound weight satisfies the former by construction.
            None if require_all && arena.constant_bound.contains(node) => continue,
            None if require_all => return Err(TensorError::UnboundInputName(name.clone())),
            None => continue,
        };
        let slot = arena.buffers[node.0 as usize].as_mut().ok_or(TensorError::NotLowerable {
            node: *node,
            reason: "static arena has no pre-sized slot for this input node -- build_static_arena did not size it",
        })?;
        if slot.len() != data.len() {
            return Err(TensorError::InputSizeMismatch {
                node: *node,
                expected: slot.len(),
                found: data.len(),
            });
        }
        // `checkout_arena` derives `constant_inputs` from `program` structure
        // alone, so a name it treats as call-invariant is a STRUCTURAL guess
        // (an `Op::Input` leaf, no more), never a caller promise -- this is
        // the guess's own soundness check. A rebind that changes the bytes
        // proves the guess wrong for this node, so every panel packed from it
        // is dropped here, before `run_resolved_nodes_in_arena` ever reads
        // one -- the arena falls back to `run_node_into`'s unpacked path for
        // that node for the rest of its life. A rebind that repeats the same
        // bytes (every real BGE weight, every call) leaves `packed_width_panels`
        // untouched, so the amortized packing gain survives.
        //
        // Compared as raw BYTES (`f32_slice_as_bytes`), not `f32::eq` --
        // this loop's own contract is "did the bytes change", the exact
        // question a byte compare answers and `[f32]::eq` does not: IEEE
        // `NaN != NaN` would report "changed" for a bit-identical resend,
        // and `-0.0 == 0.0` would report "unchanged" for a genuine sign-bit
        // flip, missing a real change the buffer needed. Byte comparison
        // also lets `[u8]::eq` take the stdlib's memcmp fast path instead of
        // a scalar per-element float compare -- measured 11.4ms/call of a
        // ~19ms step for BGE's 132MB of initializers before this change
        // (`docs/discipline.md`, hit-cost regression task, 2026-09-01).
        if f32_slice_as_bytes(slot.as_slice()) != f32_slice_as_bytes(data) {
            slot.copy_from_slice(data);
            if !arena.packed_width_panels.is_empty() {
                arena
                    .packed_width_panels
                    .retain(|_, panel| panel.source != *node);
            }
        }
    }
    #[cfg(feature = "instrument")]
    instrument::record_bind_rebind_compare_ticks(instrument::elapsed_ticks(compare_started));
    Ok(())
}

fn fill_integer_input(
    node: NodeId,
    slot: Option<&mut Vec<f32>>,
    exact: &mut Option<TypedBuffer>,
    values: &[i32],
) -> Result<(), TensorError> {
    let slot = slot.ok_or(TensorError::NotLowerable {
            node,
            reason: "static arena has no pre-sized slot for this integer input node -- build_static_arena did not size it",
        })?;
    if slot.len() != values.len() {
        return Err(TensorError::InputSizeMismatch {
            node,
            expected: slot.len(),
            found: values.len(),
        });
    }
    slot.iter_mut()
        .zip(values)
        .for_each(|(cell, value)| *cell = *value as f32);
    hold_integer_exact(exact, values);
    Ok(())
}

/// Keeps an integer input's exact values beside its word slot, reusing the entry's allocation
/// across calls: an index reader takes these, a word reader takes the slot.
fn hold_integer_exact(entry: &mut Option<TypedBuffer>, values: &[i32]) {
    match entry.get_or_insert_with(|| TypedBuffer::Int32(Vec::new())) {
        TypedBuffer::Int32(buffer) => {
            buffer.clear();
            buffer.extend_from_slice(values);
        }
        other => *other = TypedBuffer::Int32(values.to_vec()),
    }
}

fn materialize_packed_inputs(
    arena: &mut StaticArena,
    packed: &BTreeMap<NodeId, QuantizedBlock<'_>>,
) -> Result<(), TensorError> {
    for node in &arena.materialize_packed {
        let block = packed.get(node).ok_or_else(|| {
            TensorError::UnboundInputName(format!(
                "packed node {} named by the plan has no packed operand this call",
                node.0
            ))
        })?;
        let slot = arena.buffers[node.0 as usize]
            .as_mut()
            .ok_or(TensorError::NotLowerable {
                node: *node,
                reason: "static arena has no f32 slot for this packed node -- the plan did not list it for materialization",
            })?;
        dequantize_weight_into(*node, block, slot)?;
    }
    Ok(())
}

/// `docs/discipline.md` ROW 174/234's own per-node profile: a coarse,
/// four-way label distinguishing [`BoundOpKind`] variants, not the
/// finer `Path::{DotFast,WidthFast,ConvTile,Generic}` route census
/// [`instrument::reduce_path_totals`]/[`instrument::reduce_gemm_path_totals`]
/// already answer for reduce-shaped nodes specifically -- this label is
/// keyed by [`NodeId`] instead, the axis nothing else in this module covers.
#[cfg(feature = "instrument")]
pub(super) fn arena_node_kind_label(kind: &BoundOpKind) -> &'static str {
    match kind {
        BoundOpKind::Elementwise { .. } => "elementwise",
        BoundOpKind::ElementwiseTwin { .. } => "elementwise_twin",
        BoundOpKind::Reduce { .. } => "reduce",
        BoundOpKind::RoundBatchedReduce { .. } => "round_batched_reduce",
        BoundOpKind::BlockQuantize { .. } => "block_quantize",
        BoundOpKind::Iota => "iota",
        BoundOpKind::Constant { .. } => "constant",
        BoundOpKind::CachedAttention { .. } => "cached_attention",
        // Candidate B's kind (`R9/PROGRESS.md`'s own "Candidate B"
        // sections) -- mechanical addition to keep this match total; not in
        // this task's isolation grant (`arena.rs` is outside the listed
        // writable set), landed anyway for the same reason `identity.rs`'s
        // own arm was: no way to keep `proxima-tensor` compiling under
        // `instrument` otherwise. Reported as a deviation.
        BoundOpKind::CachedSoftmaxWeights { .. } => "cached_softmax_weights",
        BoundOpKind::GatedDeltaNet { .. } => "gated_delta_net",
        BoundOpKind::MoeTopK { .. } => "moe_topk",
        BoundOpKind::TopFractionSelect { .. } => "top_fraction_select",
    }
}

/// [`evaluate_named_with_arena`]'s own resolved-node execution loop,
/// factored out so [`evaluate_named_with_arena_in_place`] shares the
/// identical execution path rather than a second copy of it.
pub(super) fn run_resolved_nodes_in_arena(
    arena: &mut StaticArena,
    packed: &BTreeMap<NodeId, QuantizedBlock<'_>>,
) -> Result<(), TensorError> {
    materialize_packed_inputs(arena, packed)?;
    let quantized = (!packed.is_empty()).then_some(packed);
    let session = quantized
        .and_then(|_| nest_cohort())
        .and_then(|cohort| cohort.enter().ok());
    #[cfg(feature = "epilogue-profile-probe")]
    let reduce_nodes = epilogue_profile_reduce_flags(&arena.resolved, arena.buffers.len());
    for position in 0..arena.resolved.len() {
        let computed = &arena.resolved[position];
        let node = computed.node;
        if !arena.dead.contains(&node) {
            match float64_island::step(
                computed,
                arena.elements[position],
                &mut arena.buffers,
                &mut arena.exact,
                &mut arena.wide,
                &mut arena.typed_pool,
                &mut arena.free_buffers,
                &arena.node_elements,
            )? {
                float64_island::IslandStep::NotIsland => {}
                float64_island::IslandStep::Wide => {
                    float64_island::retire(
                        &mut arena.wide,
                        &mut arena.typed_pool,
                        &arena.retires[position],
                        |_| false,
                    );
                    retire_arena_buffers(arena, position);
                    continue;
                }
                float64_island::IslandStep::Narrowed(values)
                | float64_island::IslandStep::WideWithCopy(values) => {
                    if let Some(presized) = arena.buffers[node.0 as usize].replace(values) {
                        arena.free_buffers.push(presized);
                    }
                    float64_island::retire(
                        &mut arena.wide,
                        &mut arena.typed_pool,
                        &arena.retires[position],
                        |_| false,
                    );
                    retire_arena_buffers(arena, position);
                    continue;
                }
            }
        }
        // `arena.epilogue_fuse_skip` sits alongside `dead`/`static_nodes` as
        // a third reason this position's own `run_node_into` never runs --
        // unlike the other two, the skipped node is neither dead nor
        // call-invariant: its buffer is filled below, by a fused kernel, at
        // this SAME plan's own `fire_position` (which may be this position
        // or an earlier one, never later -- `epilogue_fuse_plan`/
        // `layer_norm_cluster_plan`'s own `fire_position >= index` guard).
        let skip_compute = arena.dead.contains(&node)
            || arena.static_nodes.contains(&node)
            || arena.epilogue_fuse_skip.contains(&node);
        if !skip_compute {
            let node_index = node.0 as usize;
            let mut output = output_buffer(
                &mut arena.buffers[node_index],
                &mut arena.free_buffers,
                computed.output_len(),
            );
            #[cfg(feature = "epilogue-profile-probe")]
            let profile_start = std::time::Instant::now();
            #[cfg(feature = "instrument")]
            let node_profile_started = instrument::read_ticks();
            // law 6∘5: a node with a plan-time-packed `b` operand skips
            // `run_node_into`'s dispatch entirely and calls `run_reduce`
            // directly with the packed panel -- `run_node_into`'s own
            // signature stays untouched (13 other call sites, `docs/
            // rewrite-algebra.md` admission rule scopes this lever to the
            // arena's own execution loop, not a crate-wide dispatch change).
            // Always `None`/never-taken off `aarch64` or with the bench/test
            // escape valve `set_pack_at_plan_time_enabled(false)`, since
            // `packed_width_panels` is always empty there.
            // `state_out` (ROW 547, `docs/discipline.md`): kept empty and
            // unread for every kind but `GatedDeltaNet`. `moe_topk_extra`
            // (ROW 569) is the same shape, generalized: kept empty and
            // unread for every kind but `MoeTopK`.
            let mut gdn_state = Vec::new();
            let mut moe_topk_extra = Vec::new();
            let mut round_extra: Vec<Vec<f32>> = Vec::new();
            match arena.packed_width_panels.get(&node) {
                Some(packed) => run_reduce(
                    computed,
                    &arena.buffers,
                    &arena.exact,
                    &mut output,
                    Some(packed),
                    UNPLANNED_KERNEL_POLICY,
                )?,
                None => run_node_into_with_round_sink(
                    computed,
                    &arena.buffers,
                    &arena.exact,
                    quantized,
                    None,
                    session.as_ref(),
                    &mut output,
                    Some(&mut gdn_state),
                    Some(&mut moe_topk_extra),
                    Some(&mut round_extra),
                    UNPLANNED_KERNEL_POLICY,
                )?,
            }
            #[cfg(feature = "epilogue-profile-probe")]
            epilogue_profile_record(
                computed,
                &reduce_nodes,
                profile_start.elapsed().as_nanos() as u64,
            );
            // `docs/discipline.md` ROW 174/234: the only counter in this
            // loop keyed by NodeId rather than kind/phase -- see
            // `instrument::record_arena_node_ticks`'s own doc for why this
            // is a cached-bool no-op unless a caller has explicitly opted
            // into `PROXIMA_ARENA_PER_NODE=1`.
            #[cfg(feature = "instrument")]
            instrument::record_arena_node_ticks(
                node,
                arena_node_kind_label(&computed.kind),
                &computed.extents,
                instrument::elapsed_ticks(node_profile_started),
            );
            exact_store::step(
                computed,
                arena.elements[position],
                &mut output,
                (&mut arena.exact, &mut arena.typed_pool),
            )?;
            arena.buffers[node_index] = Some(output);
            if let BoundOpKind::GatedDeltaNet { state_out, .. } = &computed.kind {
                arena.buffers[state_out.0 as usize] = Some(gdn_state);
            }
            if let Some(extras) = moe_topk_extras(
                computed.node,
                &computed.kind,
                computed.extents.iter().product::<u64>() as usize,
                &moe_topk_extra,
            )? {
                for (extra_node, values) in extras {
                    arena.buffers[extra_node.0 as usize] = Some(values.to_vec());
                }
            }
            // Candidate B's integration (`R9/PROGRESS.md`'s own "Candidate
            // B" sections): `moe_topk_extra` is the SAME sink slot
            // `run_cached_softmax_weights` fills for THIS kind (mutually
            // exclusive with `MoeTopK`, `cpu::run_node`'s own dispatcher
            // doc) -- `cached_softmax_weights_extras` pairs that sink with its three
            // nodes in the order `run_cached_softmax_weights` filled it.
            if let Some(extras) =
                cached_softmax_weights_extras(computed.node, &computed.kind, &moe_topk_extra)?
            {
                for (extra_node, values) in extras {
                    arena.buffers[extra_node.0 as usize] = Some(values.to_vec());
                }
            }
            if let BoundOpKind::RoundBatchedReduce { round_outputs, .. } = &computed.kind {
                for (extra_node, value) in round_outputs.iter().skip(1).zip(round_extra) {
                    arena.buffers[extra_node.0 as usize] = Some(value);
                }
            }
        }
        // `evaluate_quantized_with_scratch`'s own identical fire blocks,
        // ported verbatim onto arena buffers: same maps, same admission,
        // same monomorphic kernels, only the buffer type (`Vec<f32>`
        // in-place instead of `take_or_allocate`'s pooled `Cow::Owned`)
        // differs, since an arena's own consumer slot is already pre-sized
        // and never freed -- `take()` it, write into it, put it back, no
        // allocation on this call's own path.
        if let Some(reduce_nodes) = arena.epilogue_fuse_fire_at.get(&position) {
            for reduce_node in reduce_nodes.clone() {
                let Some(&(consumer_index, _, kind, hoist_axis, epilogue_slots)) =
                    arena.epilogue_fuse_plan.get(&reduce_node)
                else {
                    continue;
                };
                let consumer_node = arena.resolved[consumer_index].node;
                check_word_operands(
                    &arena.resolved[consumer_index],
                    epilogue_read_slots(kind, epilogue_slots),
                    &arena.buffers,
                    &arena.exact,
                )?;
                let mut output = output_buffer(
                    &mut arena.buffers[consumer_node.0 as usize],
                    &mut arena.free_buffers,
                    arena.resolved[consumer_index].output_len(),
                );
                let reduce_values = slot_words(&arena.buffers, &arena.exact, reduce_node)?;
                let fuse_started = std::time::Instant::now();
                apply_epilogue_fused_monomorphic(
                    EpilogueFuseKernel {
                        kind,
                        hoist_axis,
                        slots: epilogue_slots,
                    },
                    &arena.resolved[consumer_index],
                    reduce_node,
                    reduce_values,
                    &arena.buffers,
                    &mut output,
                );
                EPILOGUE_FUSE_NANOS.fetch_add(
                    fuse_started.elapsed().as_nanos() as u64,
                    EpilogueFuseOrdering::Relaxed,
                );
                EPILOGUE_FUSE_HITS.fetch_add(1, EpilogueFuseOrdering::Relaxed);
                EPILOGUE_FUSE_ELEMENTS
                    .fetch_add(output.len() as u64, EpilogueFuseOrdering::Relaxed);
                arena.buffers[consumer_node.0 as usize] = Some(output);
            }
        }
        if let Some(reduce_nodes) = arena.layer_norm_cluster_fire_at.get(&position) {
            for reduce_node in reduce_nodes.clone() {
                let Some(cluster) = arena.layer_norm_cluster_plan.get(&reduce_node) else {
                    continue;
                };
                let tail_node = arena.resolved[cluster.tail_index].node;
                slot_words(&arena.buffers, &arena.exact, cluster.x_node)?;
                check_word_operands(
                    &arena.resolved[cluster.tail_index],
                    [
                        cluster.tail_reciprocal_n_slot,
                        cluster.tail_epsilon_slot,
                        cluster.tail_gamma_slot,
                        cluster.tail_beta_slot,
                    ],
                    &arena.buffers,
                    &arena.exact,
                )?;
                let mut output = output_buffer(
                    &mut arena.buffers[tail_node.0 as usize],
                    &mut arena.free_buffers,
                    arena.resolved[cluster.tail_index].output_len(),
                );
                let fuse_started = std::time::Instant::now();
                apply_layer_norm_cluster_fused(
                    &arena.resolved[cluster.tail_index],
                    cluster.x_node,
                    cluster.row_axis,
                    LayerNormTailSlots {
                        reciprocal_n: cluster.tail_reciprocal_n_slot,
                        epsilon: cluster.tail_epsilon_slot,
                        gamma: cluster.tail_gamma_slot,
                        beta: cluster.tail_beta_slot,
                    },
                    &arena.buffers,
                    &mut output,
                );
                LAYER_NORM_CLUSTER_NANOS.fetch_add(
                    fuse_started.elapsed().as_nanos() as u64,
                    EpilogueFuseOrdering::Relaxed,
                );
                LAYER_NORM_CLUSTER_HITS.fetch_add(1, EpilogueFuseOrdering::Relaxed);
                LAYER_NORM_CLUSTER_ELEMENTS
                    .fetch_add(output.len() as u64, EpilogueFuseOrdering::Relaxed);
                arena.buffers[tail_node.0 as usize] = Some(output);
            }
        }
        float64_island::retire(
            &mut arena.wide,
            &mut arena.typed_pool,
            &arena.retires[position],
            |_| false,
        );
        retire_arena_buffers(arena, position);
    }
    exact_store::hand_back(&arena.wide, &arena.effective_outputs, &mut arena.exact);
    Ok(())
}

fn retire_arena_buffers(arena: &mut StaticArena, position: usize) {
    for retired in &arena.retires[position] {
        if let Some(buffer) = arena.buffers[retired.0 as usize].take() {
            arena.free_buffers.push(buffer);
        }
    }
}

/// One [`evaluate_named_with_binder`] call's worth of graph identity: the SAME
/// `(program, symbols, outputs)` triple [`build_static_arena_with_binder`] itself
/// binds. `program`/`symbols`/`outputs` are cloned once, at
/// [`checkin_arena`] time, so a later [`checkout_arena`] call can prove a
/// hit by FULL VALUE equality (`Op` and `NodeId` both derive `PartialEq`)
/// rather than by pointer identity alone — a freed-and-reallocated
/// `Vec<Op>` could otherwise alias a stale entry's address and hand back
/// the wrong arena for a same-address, different-graph call.
pub(super) struct CachedArena {
    pub(super) program: Vec<Op>,
    pub(super) symbols: Vec<u64>,
    pub(super) outputs: Vec<NodeId>,
    /// the binder that built `arena`; a hit needs the same one or the cached ops would be another stage's
    pub(super) binder: StageBinder,
    pub(super) arena: StaticArena,
}

/// [`ARENA_CACHE`]'s own bound: the most distinct `(program, symbols,
/// outputs)` shapes this process keeps a warm [`StaticArena`] for at once.
/// A caller cycling through more distinct shapes than this evicts the
/// least-recently-checked-in entry (index 0, a FIFO queue) rather than
/// growing without limit — see [`checkin_arena`].
pub(super) const ARENA_CACHE_CAPACITY: usize = 8;

/// Bounded, process-wide memoization of a [`StaticArena`] by graph
/// identity, so [`evaluate_named_with_binder`]'s own default path reaches
/// [`run_resolved_nodes_in_arena`] — this module's ONE loop over a resolved
/// graph — without a caller ever building or owning an arena itself. Owned
/// by this ONE static, bounded by [`ARENA_CACHE_CAPACITY`] entries (never
/// an unbounded map keyed by pointer identity).
///
/// Guarded by a plain `std::sync::Mutex`, matching this workspace's own
/// established pattern for exactly this shape of state (`proxima-http`,
/// `proxima-intercept`, `proxima-net` all guard synchronous shared state
/// the same way; there is no separate lock-tier crate in this workspace to
/// route through instead). The lock is held only for a checkout/checkin —
/// a linear scan plus a `Vec::remove`/`push` over at most
/// [`ARENA_CACHE_CAPACITY`] entries — NEVER across the run itself: an
/// arena's buffers are mutated in place across a call, so sharing one
/// arena INSTANCE between two overlapping callers would be unsound
/// regardless of locking, and [`checkout_arena`] instead hands out
/// exclusive ownership for the call's duration. Two callers racing the
/// SAME key each get their own private arena and duplicate one build; both
/// check back in afterward, so the cache is warm again for the next call —
/// wasted work under first-use concurrency, never a data race or a wrong
/// answer.
#[cfg(not(test))]
pub(super) static ARENA_CACHE: ArenaCache = ArenaCache::new();

/// One plan cache: the warm-arena entries plus the engagement counters
/// that describe THEM, so a reader of one cache's totals never sees
/// another cache's traffic. Same "a gate that cannot report its N is not a
/// gate" shape [`epilogue_fuse_totals`] serves for the fusion laws.
///
/// Production has one instance, [`ARENA_CACHE`], process-wide. Under
/// `cfg(test)` each test thread gets its own instance (see
/// [`with_arena_cache`]), so a test's entries and `(builds, hits)` are its
/// own and the parallel test runner cannot move them.
pub(super) struct ArenaCache {
    entries: Mutex<Vec<CachedArena>>,
    builds: EpilogueFuseAtomicU64,
    hits: EpilogueFuseAtomicU64,
}

impl ArenaCache {
    const fn new() -> Self {
        Self {
            entries: Mutex::new(Vec::new()),
            builds: EpilogueFuseAtomicU64::new(0),
            hits: EpilogueFuseAtomicU64::new(0),
        }
    }

    /// Recovered rather than propagated on poisoning
    /// (`instrument::worker_busy_snapshot`'s own pattern in this crate): every
    /// mutation under this lock is a whole-`Vec` `remove`/`push`, so a panic
    /// while held never leaves a torn entry.
    fn lock(&self) -> MutexGuard<'_, Vec<CachedArena>> {
        self.entries.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn totals(&self) -> (u64, u64) {
        (
            self.builds.load(EpilogueFuseOrdering::Relaxed),
            self.hits.load(EpilogueFuseOrdering::Relaxed),
        )
    }

    fn reset(&self) {
        self.lock().clear();
        self.builds.store(0, EpilogueFuseOrdering::Relaxed);
        self.hits.store(0, EpilogueFuseOrdering::Relaxed);
    }
}

#[cfg(test)]
std::thread_local! {
    static THREAD_ARENA_CACHE: ArenaCache = const { ArenaCache::new() };
}

/// Runs `body` against the cache this call belongs to: [`ARENA_CACHE`] in
/// production, the calling thread's own cache under `cfg(test)`.
fn with_arena_cache<Out>(body: impl FnOnce(&ArenaCache) -> Out) -> Out {
    #[cfg(test)]
    {
        THREAD_ARENA_CACHE.with(body)
    }
    #[cfg(not(test))]
    {
        body(&ARENA_CACHE)
    }
}

/// `(builds, hits)` of this call's cache since process start (this test
/// thread's start under `cfg(test)`) or the last [`arena_cache_reset`].
#[must_use]
pub fn arena_cache_totals() -> (u64, u64) {
    with_arena_cache(ArenaCache::totals)
}

/// Test/bench-only reset: empties the cache and zeroes
/// [`arena_cache_totals`], so a re-prove command measuring "N arenas built
/// over M calls" gets a clean count instead of whatever an earlier pass in
/// the same process already warmed.
#[doc(hidden)]
pub fn arena_cache_reset() {
    with_arena_cache(ArenaCache::reset);
}

/// [`arena_packed_node_count`], summed over every [`StaticArena`] currently
/// checked into [`ARENA_CACHE`] — the engagement number law 6∘5 packing
/// promises on [`evaluate_named_with_binder`]'s own default path, readable without a
/// caller holding any arena itself.
#[doc(hidden)]
#[must_use]
pub fn arena_cache_packed_node_count() -> usize {
    with_arena_cache(|cache| {
        cache
            .lock()
            .iter()
            .map(|entry| arena_packed_node_count(&entry.arena))
            .sum()
    })
}

/// Checks a [`StaticArena`] matching `(program, symbols, outputs)` out of
/// [`ARENA_CACHE`], building one via [`build_static_arena_with_constants`] on
/// a miss. See [`ARENA_CACHE`]'s own doc for the lock discipline and the
/// concurrent-miss case.
///
/// `named` is [`evaluate_named_with_binder`]'s own binding data, threaded in here so a
/// miss can derive `constant_inputs` from it directly -- `program` alone
/// never carries which of its [`Op::Input`] leaves are call-invariant
/// weights (an ONNX initializer and a graph runtime input both lower to the
/// same `Op::Input` shape, `proxima-onnx/src/lower.rs`'s own module doc:
/// "Initializers become named `Op::Input` leaves"), so `named` -- the one
/// place actual data is present -- is the only thing this function CAN
/// derive from without widening [`evaluate_named_with_binder`]'s own public signature or
/// asking a caller to say which name is which.
///
/// Every genuine `Op::Input` name in `named` (never a stray extra --
/// filtered against [`block_node_ids`] so an unrelated `named` entry can
/// never trip [`build_static_arena_with_constants`]'s own `UnboundInputName`
/// check) is offered as a `constant_inputs` candidate. This is a STRUCTURAL
/// guess, not a promise: [`build_packed_width_panels`] only actually packs
/// the subset that is ALSO the 2-D `b` operand of a width-tile-eligible
/// `Reduce`, and [`bind_named_inputs_into_arena`]'s own rebind check drops
/// any packed panel the instant a later call proves the guess wrong for that
/// node (see that function's own doc) -- so a name that turns out to vary
/// call-to-call never serves stale data, it just stops being packed.
///
/// `proxima_autograd::train::fit` never reaches this function at all: it
/// holds its own arena via a direct [`build_static_arena_with_binder`] call (empty
/// `constant_inputs`, `docs/discipline.md` ROW 207's own training-safety
/// invariant), so a trainable parameter is never even offered as a
/// candidate here, structurally, regardless of anything below.
pub(super) fn checkout_arena<'operand, Operand>(
    program: &[Op],
    symbols: &[u64],
    outputs: &[NodeId],
    named: &[(&str, Operand)],
    packed: &BTreeMap<NodeId, QuantizedBlock<'operand>>,
    binder: StageBinder,
) -> Result<CachedArena, TensorError>
where
    Operand: Into<QuantizedBlock<'operand>> + Copy,
{
    let hit = with_arena_cache(|arena_cache| {
        let mut cache = arena_cache.lock();
        #[cfg(feature = "instrument")]
        let compare_started = instrument::read_ticks();
        let found = cache.iter().position(|entry| {
            entry.program == program
                && entry.symbols == symbols
                && entry.outputs == outputs
                && core::ptr::fn_addr_eq(entry.binder, binder)
                && entry.arena.packed_nodes.iter().eq(packed.keys())
        });
        #[cfg(feature = "instrument")]
        instrument::record_checkout_arena_key_compare_ticks(instrument::elapsed_ticks(
            compare_started,
        ));
        let entry = found.map(|index| cache.remove(index));
        let counter = if entry.is_some() {
            &arena_cache.hits
        } else {
            &arena_cache.builds
        };
        counter.fetch_add(1, EpilogueFuseOrdering::Relaxed);
        entry
    });
    if let Some(entry) = hit {
        return Ok(entry);
    }
    let input_names = block_node_ids(program);
    let constant_inputs: Vec<(&str, &[f32])> = named
        .iter()
        .filter(|(name, _)| {
            input_names
                .iter()
                .any(|node| program[node.0 as usize].name() == Some(*name))
        })
        .filter_map(|(name, operand)| match (*operand).into() {
            QuantizedBlock::Float32(data) => Some((*name, data)),
            QuantizedBlock::Int32(_)
            | QuantizedBlock::Packed { .. }
            | QuantizedBlock::PackedStrided { .. } => None,
        })
        .collect();
    let arena = build_static_arena_with_packed(
        program,
        symbols,
        outputs,
        &constant_inputs,
        packed,
        binder,
    )?;
    Ok(CachedArena {
        program: program.to_vec(),
        symbols: symbols.to_vec(),
        outputs: outputs.to_vec(),
        binder,
        arena,
    })
}

/// Returns a checked-out [`CachedArena`] to [`ARENA_CACHE`] for the next
/// [`checkout_arena`] call against the same `(program, symbols, outputs)`
/// key. The entry carries its own key from checkout to here, so a hit moves
/// the cloned `program`/`symbols`/`outputs` straight back instead of
/// re-cloning them every call. Never called after a failed bind/run: an
/// arena `run_resolved_nodes_in_arena` errored out of partway through may
/// hold a `take()`n slot that was never restored, and re-offering that arena
/// for reuse would turn one call's failure into every later call's —
/// dropping it and rebuilding fresh on the next miss is the safe,
/// self-healing choice (see [`checkout_arena`]'s own callers).
pub(super) fn checkin_arena(entry: CachedArena) {
    with_arena_cache(|arena_cache| {
        let mut cache = arena_cache.lock();
        if cache.len() >= ARENA_CACHE_CAPACITY {
            cache.remove(0);
        }
        cache.push(entry);
    });
}

/// [`evaluate_named_with_binder`]'s own body: binds `named` into a cached
/// [`StaticArena`] (see [`checkout_arena`]/[`checkin_arena`]) and runs it
/// through [`run_resolved_nodes_in_arena`] — this module's one loop over a
/// resolved graph. A caller gets arena buffer reuse, law 6∘5 weight packing
/// ([`StaticArena::packed_width_panels`]), and the dead/static-node skip
/// that loop already carries, without ever building or owning an arena
/// itself, and without [`evaluate_named_with_binder`]'s own signature changing to carry
/// one.
pub(super) fn evaluate_named_via_arena<'operand, Operand>(
    program: &[Op],
    symbols: &[u64],
    named: &[(&str, Operand)],
    (exact, outputs): (&[(&str, &TypedBuffer)], &[NodeId]),
    binder: StageBinder,
) -> Result<Evaluated, TensorError>
where
    Operand: Into<QuantizedBlock<'operand>> + Copy,
{
    let root = program
        .len()
        .checked_sub(1)
        .map(|last| NodeId(last as u32))
        .ok_or(TensorError::Empty)?;
    for output in outputs {
        if output.0 as usize >= program.len() {
            return Err(TensorError::UnknownOutput(*output));
        }
    }
    let effective_outputs: Vec<NodeId> = if outputs.is_empty() {
        vec![root]
    } else {
        outputs.to_vec()
    };

    let packed = packed_blocks_of(program, named);
    let mut entry = checkout_arena(program, symbols, &effective_outputs, named, &packed, binder)?;
    let arena = &mut entry.arena;
    let mut fed = Vec::new();
    let run = require_every_input_named(arena, named)
        .and_then(|()| bind_named_inputs_into_arena(arena, named, true))
        .and_then(|()| bind_exact_inputs(arena, exact, &mut fed))
        .and_then(|()| run_resolved_nodes_in_arena(arena, &packed));
    match run {
        Ok(()) => {
            let results = arena_results(arena)?;
            release_exact_inputs(arena, &fed);
            let evaluated = Evaluated::from_typed_parts(
                arena.root,
                results,
                Some(arena.peak_live_buffers),
                BTreeSet::new(),
            );
            checkin_arena(entry);
            Ok(evaluated)
        }
        Err(error) => Err(error),
    }
}

fn bind_exact_inputs(
    arena: &mut StaticArena,
    exact: &[(&str, &TypedBuffer)],
    fed: &mut Vec<FedInput>,
) -> Result<(), TensorError> {
    let names = &arena.input_names;
    let node_of = |name: &str| {
        names
            .iter()
            .find(|(_, candidate)| candidate == name)
            .map(|(node, _)| *node)
    };
    let tables = (
        arena.buffers.as_mut_slice(),
        arena.exact.as_mut_slice(),
        &mut arena.wide,
    );
    bind_typed_inputs(tables, node_of, exact, fed)
}

/// Puts every exact-fed input's word slot back and empties its exact slot, so the cached arena
/// the next call checks out binds words exactly as it did before this call.
fn release_exact_inputs(arena: &mut StaticArena, fed: &[FedInput]) {
    for (node, given_up) in fed {
        let index = node.0 as usize;
        arena.exact[index] = None;
        if let Some(slot) = arena.wide.get_mut(index) {
            *slot = None;
        }
        if let Some(length) = given_up {
            arena.buffers[index] = Some(vec![0.0; *length]);
        }
    }
    if arena.wide.iter().all(Option::is_none) {
        arena.wide.clear();
    }
}

/// The process-wide cache is keyed by graph shape, not by caller, so an input
/// an earlier caller bound as a call-invariant constant is still sitting in a
/// checked-in arena; honoring `constant_bound` here would hand this caller
/// that other caller's data in place of an [`TensorError::UnboundInputName`].
fn require_every_input_named<Operand>(
    arena: &StaticArena,
    named: &[(&str, Operand)],
) -> Result<(), TensorError> {
    match arena
        .input_names
        .iter()
        .find(|(_, name)| !named.iter().any(|(candidate, _)| candidate == name))
    {
        Some((_, name)) => Err(TensorError::UnboundInputName(name.clone())),
        None => Ok(()),
    }
}

pub(super) fn packed_blocks_of<'operand, Operand>(
    program: &[Op],
    named: &[(&str, Operand)],
) -> BTreeMap<NodeId, QuantizedBlock<'operand>>
where
    Operand: Into<QuantizedBlock<'operand>> + Copy,
{
    let carries_packed = named.iter().any(|(_, operand)| {
        matches!(
            (*operand).into(),
            QuantizedBlock::Packed { .. } | QuantizedBlock::PackedStrided { .. }
        )
    });
    if !carries_packed {
        return BTreeMap::new();
    }
    block_node_ids(program)
        .into_iter()
        .filter_map(|node| {
            let name = program[node.0 as usize].name()?;
            let (_, operand) = named.iter().find(|(candidate, _)| *candidate == name)?;
            match (*operand).into() {
                block @ (QuantizedBlock::Packed { .. } | QuantizedBlock::PackedStrided { .. }) => {
                    Some((node, block))
                }
                QuantizedBlock::Float32(_) | QuantizedBlock::Int32(_) => None,
            }
        })
        .collect()
}

/// `docs/discipline.md` ROW 181's profile-gate probe: a flat bitmap over
/// `arena.buffers`' own node-index space marking every `Keep::Reduce` fold
/// -- built once per [`run_resolved_nodes_in_arena`] call from
/// `arena.resolved`, execution-level only (reads what `bind::bind` already
/// produced, never calls it). Feeds [`is_post_reduce_epilogue`]'s lookup.
pub(super) fn epilogue_profile_reduce_flags(resolved: &[BoundOp], node_count: usize) -> Vec<bool> {
    let mut flags = vec![false; node_count];
    for computed in resolved {
        if matches!(
            computed.kind,
            BoundOpKind::Reduce {
                keep: Keep::Reduce,
                ..
            }
        ) {
            flags[computed.node.0 as usize] = true;
        }
    }
    flags
}

/// ROW 181's own structural detector: an `Elementwise` node is a
/// post-reduce epilogue when exactly one operand is a non-broadcast,
/// non-gathered reference to a `Keep::Reduce` fold's output and every
/// other operand is rank-0/broadcast (ANY stride zero, per real mnist
/// evidence below -- not ALL strides zero) -- the shape a bias-add,
/// batchnorm-scale-shift, or clip-after-matmul epilogue always takes. A
/// non-broadcast operand that is NOT a reduce output (a residual add
/// between two full tensors, say) rules the node out immediately.
///
/// The broadcast test was first written as "every stride is zero" (true
/// rank-0 only) and measured ZERO epilogue hits on the real mnist graph --
/// `examples/epilogue_dump_shapes.rs`'s dump showed the real per-channel
/// bias operand feeding node 25 carries `strides=[0, 1, 0, 0]` (zero on
/// batch/H/W, nonzero on the channel axis it varies over), which the
/// all-zero test rejected as "some other elementwise shape" -- a detection
/// bug, not an absence of epilogues. "ANY stride zero" is the correct
/// broadcast test: it accepts both a true rank-0 scalar (every stride
/// zero) and a per-axis broadcast operand (bias, batchnorm params) that
/// varies over fewer axes than the reduce operand it accompanies, while
/// still rejecting a second full-shape tensor (a residual add) whose
/// strides are nonzero on every axis the reduce operand's are.
pub(super) fn is_post_reduce_epilogue(computed: &BoundOp, reduce_nodes: &[bool]) -> bool {
    let BoundOpKind::Elementwise { operands, .. } = &computed.kind else {
        return false;
    };
    let mut reduce_operand_count = 0usize;
    for (node, layout, gather, _) in operands {
        let is_broadcast = layout.strides.contains(&0);
        if is_broadcast {
            continue;
        }
        let is_reduce_output = reduce_nodes.get(node.0 as usize).copied().unwrap_or(false);
        if is_reduce_output && gather.is_none() {
            reduce_operand_count += 1;
        } else {
            return false;
        }
    }
    reduce_operand_count == 1
}

/// `docs/discipline.md` ROW 190's own widened admission: [`is_post_reduce_epilogue`]
/// requires the reduce operand to be the element-for-element walked one (a
/// non-broadcast layout) — structurally true for the mnist conv/matmul-bias
/// shape, structurally FALSE for a `LayerNormalization` tail, whose
/// mean/variance reduce is read through a keepdims BROADCAST instead (see
/// [`EpilogueKind::LayerNorm`]'s own doc). This is the consumer-side-only
/// widening the map called for: same admission QUESTION ("is this node a
/// sole consumer of exactly one reduce, plus broadcasts") answered by a
/// second, disjoint shape test rather than by loosening the first — a
/// candidate this function accepts can never ALSO satisfy
/// [`is_post_reduce_epilogue`] (that function demands the reduce be
/// non-broadcast; this one demands it be broadcast), so trying both in
/// sequence never double-admits one candidate under two kinds.
///
/// Returns `(primary_slot, reduce_slot)`: `primary_slot` is the sole
/// non-broadcast operand (the element-for-element walked one — `centered`,
/// never itself a reduce); `reduce_slot` is the sole BROADCAST operand whose
/// node is a `Keep::Reduce` output. Every other operand is either a
/// non-reduce broadcast (`gamma`/`beta`/scalars) or absent.
pub(super) fn is_post_reduce_epilogue_broadcast_reduce(
    computed: &BoundOp,
    reduce_nodes: &[bool],
) -> Option<(usize, usize)> {
    let BoundOpKind::Elementwise { operands, .. } = &computed.kind else {
        return None;
    };
    let mut primary_slot: Option<usize> = None;
    let mut reduce_slot: Option<usize> = None;
    for (slot, (node, layout, gather, _)) in operands.iter().enumerate() {
        let is_broadcast = layout.strides.contains(&0);
        let is_reduce_output =
            gather.is_none() && reduce_nodes.get(node.0 as usize).copied().unwrap_or(false);
        if is_broadcast {
            if is_reduce_output {
                if reduce_slot.is_some() {
                    return None;
                }
                reduce_slot = Some(slot);
            }
        } else {
            if is_reduce_output || primary_slot.is_some() {
                return None;
            }
            primary_slot = Some(slot);
        }
    }
    primary_slot.zip(reduce_slot)
}

/// Is `layout` a `LayerNorm` reduce operand's own keepdims-broadcast
/// addressing of `extents` — zero stride on the LAST axis (the reduced,
/// hidden/feature axis, broadcast back over it) and standard row-major
/// addressing over every OTHER axis, matching the reduce's own smaller
/// physical buffer (kept axes only, contiguous). Sibling to
/// [`epilogue_is_contiguous_row_major`], which validates the DIFFERENT
/// shape the other three [`EpilogueKind`]s need (full-rank contiguous, no
/// dropped axis).
pub(super) fn epilogue_reduce_operand_matches_leading_axes(
    layout: &bind::Layout,
    extents: &[u64],
) -> bool {
    if layout.base != 0 || layout.strides.len() != extents.len() {
        return false;
    }
    let Some(leading_extents) = extents.len().checked_sub(1).map(|last| &extents[..last]) else {
        return false;
    };
    if layout.strides.last().copied().unwrap_or(0) != 0 {
        return false;
    }
    let mut expected = 1i64;
    for (axis, &extent) in leading_extents.iter().enumerate().rev() {
        if layout.strides.get(axis).copied().unwrap_or(0) != expected {
            return false;
        }
        expected *= extent as i64;
    }
    true
}

/// Is `layout` a `LayerNorm` `gamma`/`beta` operand's own broadcast: zero
/// stride on every axis except the LAST (contiguous, stride 1 — a plain
/// `[hidden]`-shaped tensor broadcast over every leading axis).
pub(super) fn epilogue_broadcast_operand_matches_last_axis(layout: &bind::Layout) -> bool {
    let Some((&last_stride, leading_strides)) = layout.strides.split_last() else {
        return false;
    };
    layout.base == 0 && last_stride == 1 && leading_strides.iter().all(|&stride| stride == 0)
}

/// Is `layout` a pure rank-0 scalar broadcast — every stride zero. Used for
/// `LayerNorm`'s `1/N` and `eps` operands, both lower-time constants.
pub(super) fn epilogue_is_scalar_broadcast(layout: &bind::Layout) -> bool {
    layout.strides.iter().all(|&stride| stride == 0)
}

/// `docs/discipline.md` ROW 184 Phase 3: the three exact op-sequence +
/// operand-wiring shapes a real diagnostic dump (`epilogue_fuse_plan`'s own
/// insertion site, temporarily instrumented, reverted before commit) found
/// among the real mnist model's 5 [`is_post_reduce_epilogue`]-matched
/// consumers -- `NodeId(25)`/`(32)`/`(55)` (bias-add then relu-clip,
/// 2-step), `NodeId(46)` (bias-add + relu-clip + batchnorm, 8-step),
/// `NodeId(69)` (bias-add + batchnorm, no relu, 7-step). A structural
/// match, never a `NodeId`/name lookup -- the same discipline
/// `detect_adam_update_roles` (this module) already established for a
/// differently-shaped fused chain. Anything NOT matching one of these three
/// exact shapes returns `None`, which [`epilogue_fuse_plan`] treats as "do
/// not fuse this node at all" -- the UNFUSED two-pass path runs instead,
/// never ROW 183's own interpreted `apply_body`-per-element evaluator
/// (measured +17.4% e2e slower).
/// `docs/discipline.md` ROW 190: `LayerNorm` is a fourth, structurally
/// distinct shape from `Clip`/`ClipNorm`/`Norm` — a real BERT-style ONNX
/// export's `LayerNormalization` unrolling, confirmed against BGE-small's
/// own 25 LayerNorm sites via `epilogue_dump_shapes`-style instrumentation
/// (run and reverted, never landed):
/// `((centered) / sqrt(reduce * (1/N) + eps)) * gamma + beta`. The other
/// three kinds all walk the REDUCE operand element-for-element (it IS the
/// per-position accumulator, bias-added at every output position); here the
/// reduce (a `ReduceMean`-derived sum-of-squared-centered-values) is instead
/// consumed through a KEEPDIMS broadcast — one value per row, re-read for
/// every column in that row — while the operand walked element-for-element
/// is `centered` (`x - mean`), itself an ordinary prior elementwise node,
/// never a reduce. `gamma`/`beta` compound this: they vary over the LAST
/// (hidden/feature) axis, the opposite axis from the one the reduce
/// broadcasts over — the one shape this kind's own kernel arm hard-codes,
/// verified structurally at admission (`epilogue_reduce_operand_matches_leading_axes`
/// / `epilogue_broadcast_operand_matches_last_axis` below), never assumed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum EpilogueKind {
    /// `max(reduce + bias, zero)`.
    Clip,
    /// `((max(reduce + bias, zero) - mean) / sqrt(var + eps)) * gamma + beta`.
    ClipNorm,
    /// `((reduce + bias - mean) / sqrt(var + eps)) * gamma + beta`, no relu.
    Norm,
    /// `(centered / sqrt(reduce * (1/N) + eps)) * gamma + beta` — BERT-style
    /// `LayerNormalization`'s own unrolled tail; see this variant's own doc.
    LayerNorm,
}

/// `arg`, resolved one edge: `Some((op, args))` when `arg` is a
/// [`StepArg::Step`] pointing at a real entry in `body.steps`, `None` for a
/// [`StepArg::Operand`] (a leaf — nothing upstream to walk) or a dangling
/// index. The one primitive [`match_epilogue`]'s per-kind matchers below
/// build on: walking `StepArg::Step` edges rather than reading `steps[i]` by
/// position is what makes recognition invariant to how many steps upstream
/// canonicalization folded away (`push_canonical_step`, `bind.rs`) — the
/// defect `cpu.rs:2570-2626`'s "hidden=1 confluence gap" doc names.
pub(super) fn edge(body: &ComposedBody, arg: StepArg) -> Option<(ScalarOp, &[StepArg])> {
    match arg {
        StepArg::Step(index) => {
            let step = body.steps.get(index as usize)?;
            Some((step.op, step.args.as_slice()))
        }
        StepArg::Operand(_) => None,
    }
}

/// `edge`, specialized to a binary op — `Clip`/`ClipNorm`/`Norm`/`LayerNorm`
/// are all built entirely from unary (`SquareRoot`) and binary
/// (`Add`/`Subtract`/`Multiply`/`Divide`/`Maximum`) scalar steps, never a
/// three-arg `Select`.
pub(super) fn binary_edge(
    body: &ComposedBody,
    arg: StepArg,
) -> Option<(ScalarOp, StepArg, StepArg)> {
    let (op, args) = edge(body, arg)?;
    let [left, right] = args else { return None };
    Some((op, *left, *right))
}

pub(super) fn unary_edge(body: &ComposedBody, arg: StepArg) -> Option<(ScalarOp, StepArg)> {
    let (op, args) = edge(body, arg)?;
    let [only] = args else { return None };
    Some((op, *only))
}

/// `arg` is `expected_op(Operand(left), Operand(right))` — OR, when
/// `push_canonical_step` eliminated that step because one side was
/// `expected_op`'s own identity element, `arg` is directly whichever operand
/// survived the fold. Both are the same algebraic value; a matcher that only
/// accepted the first shape is exactly the positional brittleness this
/// module replaces. Used for the `reduce + bias` step every kind but
/// `LayerNorm` opens with, and reused by `LayerNorm`'s `reduce * (1/N)` step
/// — the concrete case `docs/discipline.md`'s hidden=1 confluence note
/// names, generalized here to any identity-eliminable binary step.
pub(super) fn matches_binary_or_eliminated(
    body: &ComposedBody,
    arg: StepArg,
    expected_op: ScalarOp,
    left_operand: u16,
    right_operand: u16,
) -> bool {
    match binary_edge(body, arg) {
        Some((op, StepArg::Operand(left), StepArg::Operand(right))) => {
            op == expected_op && left == left_operand && right == right_operand
        }
        Some(_) => false,
        None => arg == StepArg::Operand(left_operand) || arg == StepArg::Operand(right_operand),
    }
}

/// `Maximum(reduce + bias, zero)` — the `max(reduce + bias, 0)` shape every
/// `Clip`-carrying kind opens with, structural over which arg feeds
/// `Maximum` AND over which operand slot each of `bias`/`zero` landed at.
///
/// `push_canonical_step`'s own commutative canonicalization
/// (`bind.rs:1882-1932`) sorts a 2-operand `Add`/`Maximum` pair by
/// `step_arg_sort_key`, and `compose_body`'s leaf presort
/// (`bind.rs:1959-1961`) sorts the SOURCE `(NodeId, IndexMap)` pairs by
/// `NodeId` before that -- together these guarantee canonical STEP shape
/// but never promise `bias` lands at operand slot 1 or `zero` at slot 2 (the
/// literal indices this function required before ROW NNN). The only anchor
/// this function can trust is `reduce_slot`, independently established by
/// [`is_post_reduce_epilogue`] before `match_epilogue` is ever called --
/// every other operand's SLOT is discovered here, never assumed. Returns
/// `(bias_slot, zero_slot)`.
pub(super) fn matches_clip_head(
    body: &ComposedBody,
    arg: StepArg,
    reduce_slot: usize,
) -> Option<(usize, usize)> {
    let (op, left, right) = binary_edge(body, arg)?;
    if op != ScalarOp::Maximum {
        return None;
    }
    let (head, zero_slot) = split_step_operand(left, right)?;
    let bias_slot = resolve_other_operand(body, head, ScalarOp::Add, reduce_slot)?;
    Some((bias_slot, zero_slot))
}

/// Splits a canonical binary edge's two args into "the recursed side" (a
/// [`StepArg::Step`]) and "the leaf operand slot" (a [`StepArg::Operand`]),
/// regardless of which side `push_canonical_step`'s sort put first --
/// tries both orders rather than assuming Step-before-Operand, so this
/// stays correct even if the canonicalization rule ever changes.
pub(super) fn split_step_operand(left: StepArg, right: StepArg) -> Option<(StepArg, usize)> {
    match (left, right) {
        (step @ StepArg::Step(_), StepArg::Operand(operand)) => Some((step, operand as usize)),
        (StepArg::Operand(operand), step @ StepArg::Step(_)) => Some((step, operand as usize)),
        _ => None,
    }
}

/// `arg` is `expected_op(known, other)` in either operand order, OR (when
/// `push_canonical_step` eliminated the whole step because `known`'s
/// sibling was `expected_op`'s own identity element) `arg` IS `known`
/// directly -- the same "authored or eliminated" duality
/// [`matches_binary_or_eliminated`] documents, generalized to discover
/// `other`'s slot instead of checking it against a literal. Returns `None`
/// (never a guess) when the eliminated survivor is `known` itself: the
/// role's own operand no longer exists in the composed body, so a caller
/// depending on reading it (every current kernel arm does) cannot safely
/// fuse this shape -- structurally unreachable under
/// `NumericPolicy::bit_exact` today, since `identity_element_signed_zero_nan`
/// never fires there, but handled as a rejection rather than an assumption.
pub(super) fn resolve_other_operand(
    body: &ComposedBody,
    arg: StepArg,
    expected_op: ScalarOp,
    known_slot: usize,
) -> Option<usize> {
    let known = StepArg::Operand(u16::try_from(known_slot).ok()?);
    if arg == known {
        return None;
    }
    let (op, left, right) = binary_edge(body, arg)?;
    if op != expected_op {
        return None;
    }
    if left == known {
        operand_index(right)
    } else if right == known {
        operand_index(left)
    } else {
        None
    }
}

/// `arg` as a plain leaf operand slot, or `None` when it is a [`StepArg::Step`].
pub(super) fn operand_index(arg: StepArg) -> Option<usize> {
    match arg {
        StepArg::Operand(index) => Some(index as usize),
        StepArg::Step(_) => None,
    }
}

/// `((relu_result - mean) / sqrt(var + eps)) * gamma + beta` — the norm tail
/// shared by `ClipNorm`/`Norm`, parameterized over the operand slots each
/// carries the clipped/unclipped reduce at, since that is the only place the
/// two kinds' operand numbering diverges.
pub(super) fn matches_norm_tail(
    body: &ComposedBody,
    result: StepArg,
    mean_operand: u16,
    var_operand: u16,
    eps_operand: u16,
    gamma_operand: u16,
    beta_operand: u16,
) -> Option<StepArg> {
    let (ScalarOp::Add, scaled, StepArg::Operand(beta)) = binary_edge(body, result)? else {
        return None;
    };
    if beta != beta_operand {
        return None;
    }
    let (ScalarOp::Multiply, normalized, StepArg::Operand(gamma)) = binary_edge(body, scaled)?
    else {
        return None;
    };
    if gamma != gamma_operand {
        return None;
    }
    let (ScalarOp::Divide, centered, std) = binary_edge(body, normalized)? else {
        return None;
    };
    let (ScalarOp::SquareRoot, var_eps) = unary_edge(body, std)? else {
        return None;
    };
    if !matches_binary_or_eliminated(body, var_eps, ScalarOp::Add, var_operand, eps_operand) {
        return None;
    }
    let (ScalarOp::Subtract, reduce_head, StepArg::Operand(mean)) = binary_edge(body, centered)?
    else {
        return None;
    };
    if mean != mean_operand {
        return None;
    }
    Some(reduce_head)
}

/// Structural epilogue recognizer: walks backward from `body.steps.last()`
/// through [`StepArg::Step`] edges, matching each of the four kinds by which
/// step feeds which and what op it applies — never `steps.len() == N` or
/// `steps[i]`. Invariant to how many steps upstream canonicalization folded
/// (`push_canonical_step`, `bind.rs`) in the same bind call; same signature
/// as the `detect_epilogue_kind` this replaces, so `epilogue_fuse_plan`'s
/// call sites are unchanged.
/// Recognizes one of the four [`EpilogueKind`]s and, for `Clip`/`Norm` (the
/// two kinds this crate currently fuses through a landed law test),
/// discovers the `(bias_slot, zero_slot)` `Clip`'s own kernel arm needs
/// rather than assuming a literal position -- `zero_slot` is `None` for
/// `Norm` (no relu clamp). `ClipNorm`/`LayerNorm`'s tail operands
/// (`mean`/`variance`/`epsilon`/`gamma`/`beta`) still assume the
/// pre-canonicalization literal slots this row did not touch -- see ROW
/// NNN's residual note; neither kind has a landed rewrite-law test today.
/// Discovered non-reduce operand slots a kernel arm needs to read, keyed by
/// which [`EpilogueKind`] found them -- `ClipNorm` carries none today (ROW
/// NNN's residual: its kernel arm still reads the pre-canonicalization
/// literal slots `apply_epilogue_fused_monomorphic` always used).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum EpilogueSlots {
    Clip {
        bias: usize,
        zero: usize,
    },
    LayerNorm {
        primary: usize,
        /// `None` when `reduce * (1/N)` folded away because `1/N == 1.0`
        /// exactly (`hidden == 1`) -- `eliminate_identity_multiply` always
        /// fires for this (bit-exact under every `NumericPolicy`, unlike
        /// the `Add`/`Maximum` identity folds), so the kernel substitutes
        /// the literal `1.0` rather than reading a slot that does not exist.
        reciprocal_n: Option<usize>,
        epsilon: usize,
        gamma: usize,
        beta: usize,
    },
    Other,
}

pub(super) fn match_epilogue(
    body: &ComposedBody,
    reduce_slot: usize,
    primary_slot: Option<usize>,
) -> Option<(EpilogueKind, EpilogueSlots)> {
    let last_index = u16::try_from(body.steps.len().checked_sub(1)?).ok()?;
    let result = StepArg::Step(last_index);

    if let Some((bias, zero)) = matches_clip_head(body, result, reduce_slot) {
        return Some((EpilogueKind::Clip, EpilogueSlots::Clip { bias, zero }));
    }

    if let Some(reduce_head) = matches_norm_tail(body, result, 3, 4, 5, 6, 7)
        && matches_clip_head(body, reduce_head, reduce_slot).is_some()
    {
        return Some((EpilogueKind::ClipNorm, EpilogueSlots::Other));
    }

    if let Some(reduce_head) = matches_norm_tail(body, result, 2, 3, 4, 5, 6)
        && resolve_other_operand(body, reduce_head, ScalarOp::Add, reduce_slot).is_some()
    {
        return Some((EpilogueKind::Norm, EpilogueSlots::Other));
    }

    // `LayerNorm`: `((primary) / sqrt(reduce * reciprocal_n + epsilon)) *
    // gamma + beta`. `primary_slot` is already discovered by
    // `is_post_reduce_epilogue_broadcast_reduce` before `match_epilogue` is
    // ever called (the raw `BoundOp` operand array, unaffected by
    // `compose_body`'s commutative reordering); every other slot here is
    // discovered against that anchor and against `reduce_slot`, never
    // assumed literal -- `compose_body`'s leaf presort places `gamma`,
    // `epsilon`, `reduce`/`reciprocal_n` at whatever slot their relative
    // `NodeId` earns them, whichever kind's chain they belong to.
    let primary_slot = primary_slot?;
    let (op, left, right) = binary_edge(body, result)?;
    if op != ScalarOp::Add {
        return None;
    }
    let (scaled, beta) = split_step_operand(left, right)?;

    let (op, left, right) = binary_edge(body, scaled)?;
    if op != ScalarOp::Multiply {
        return None;
    }
    let (normalized, gamma) = split_step_operand(left, right)?;

    let (op, left, right) = binary_edge(body, normalized)?;
    if op != ScalarOp::Divide {
        return None;
    }
    // `Divide` is never canonical-reordered (not in `ScalarOp::is_associative`),
    // so its authored (numerator, denominator) order survives intact.
    if left != StepArg::Operand(u16::try_from(primary_slot).ok()?) {
        return None;
    }
    let std = right;

    let (op, var_eps) = unary_edge(body, std)?;
    if op != ScalarOp::SquareRoot {
        return None;
    }

    let (op, left, right) = binary_edge(body, var_eps)?;
    if op != ScalarOp::Add {
        return None;
    }
    // `var_arg` (the `reduce * reciprocal_n` sub-expression) is a `Step` in
    // the ordinary case, but a bare `Operand(reduce_slot)` when `hidden==1`
    // makes `reciprocal_n == 1.0` exactly and `push_canonical_step`'s
    // ALWAYS-ON `Multiply`-by-one fold (`identity_element_bitexact`, unlike
    // the policy-gated `Add`/`Maximum` folds) eliminates the multiply --
    // `split_step_operand` cannot disambiguate that case (both sides are
    // then plain `Operand`s), so the reduce anchor is checked FIRST.
    let reduce_operand = StepArg::Operand(u16::try_from(reduce_slot).ok()?);
    let (var_arg, epsilon) = if left == reduce_operand || matches!(left, StepArg::Step(_)) {
        (left, operand_index(right)?)
    } else if right == reduce_operand || matches!(right, StepArg::Step(_)) {
        (right, operand_index(left)?)
    } else {
        return None;
    };

    let reciprocal_n = if var_arg == reduce_operand {
        None
    } else {
        Some(resolve_other_operand(
            body,
            var_arg,
            ScalarOp::Multiply,
            reduce_slot,
        )?)
    };
    Some((
        EpilogueKind::LayerNorm,
        EpilogueSlots::LayerNorm {
            primary: primary_slot,
            reciprocal_n,
            epsilon,
            gamma,
            beta,
        },
    ))
}

/// Is `layout` the reduce operand's own contiguous row-major addressing of
/// `extents` -- `strides[axis] == extents[axis+1..].product()`, the standard
/// row-major stride formula -- confirmed structurally before the monomorphized
/// kernel is allowed to walk the reduce's own buffer as a flat,
/// monotonically-incrementing slice instead of re-deriving
/// [`bind::Layout::offset_of`] every element. `false` sends the candidate
/// back to the unfused path (never the interpreted one).
pub(super) fn epilogue_is_contiguous_row_major(layout: &bind::Layout, extents: &[u64]) -> bool {
    if layout.base != 0 || layout.strides.len() != extents.len() {
        return false;
    }
    let mut expected = 1i64;
    for (axis, &extent) in extents.iter().enumerate().rev() {
        if layout.strides.get(axis).copied().unwrap_or(0) != expected {
            return false;
        }
        expected *= extent as i64;
    }
    true
}

/// The single axis every non-reduce operand's own broadcast varies over, or
/// `None` when every one is a true rank-0 scalar -- [`is_post_reduce_epilogue`]
/// already established every non-reduce operand carries at least one zero
/// stride; this asks the stronger, kernel-specific question the monomorphized
/// loop below needs: is there EXACTLY one such varying axis, shared by every
/// operand that varies at all, so hoisting can read each broadcast operand
/// once per outer-loop column instead of once per element. `Err(())` means
/// two operands disagree on which axis they vary over -- an unsupported shape,
/// sent back to the unfused path.
pub(super) fn epilogue_hoist_axis(
    operands: &[bind::BoundOperand],
    reduce_slot: usize,
) -> Result<Option<usize>, ()> {
    let mut axis: Option<usize> = None;
    for (slot, (_, layout, _, _)) in operands.iter().enumerate() {
        if slot == reduce_slot {
            continue;
        }
        for (candidate, stride) in layout.strides.iter().enumerate() {
            if *stride != 0 {
                match axis {
                    None => axis = Some(candidate),
                    Some(existing) if existing != candidate => return Err(()),
                    Some(_) => {}
                }
            }
        }
    }
    Ok(axis)
}

/// `docs/discipline.md` ROW 183 Phase 2: which `Keep::Reduce` producers can
/// have their sole [`is_post_reduce_epilogue`]-matched consumer's own body
/// evaluated early, keyed by the reduce's own [`NodeId`] to `(consumer's
/// `resolved` index, the position at which every input the fused write
/// needs is finally available)`. Eligibility, each a real correctness
/// requirement, not a style choice:
/// - the reduce has EXACTLY one real (non-gather) consumer among every
///   `resolved` node's own operands — otherwise fusing would still leave a
///   second reader needing the reduce's own unfused value, so both the raw
///   store and the fused write are required regardless, buying nothing.
/// - the reduce is not itself a requested output — an un-fused caller still
///   needs to read its own buffer.
/// - the producer is a plain (`out_scatter: None`) `Keep::Reduce` fold, and
///   no operand the fused write reads is a `quantized_weights` entry — a
///   quantized weight node never occupies a `buffers` slot at all (it lives
///   in the caller's own `quantized_weights` map instead, per
///   `evaluate_quantized_with_scratch`'s own `QuantizedBlock` match), and a
///   scatter reduce's output is not a plain row-major walk of `output_axes`,
///   so [`apply_epilogue_fused_monomorphic`]'s hoisted-column addressing does
///   not apply to either shape.
/// - `fire_position`, the max over the producer's own `resolved` position
///   and every OTHER operand's own `resolved` position (a `NodeId` absent
///   from `resolved` — a `block_node`/`Op::Input` — is always ready, so it
///   contributes nothing to the max). **This is NOT simply the producer's
///   own position.** A first build of this row fired eagerly at the
///   producer's own position and required every broadcast operand's
///   `resolved` position to be strictly earlier — real mnist measured
///   ZERO fusion hits under that rule (`epilogue_fuse_totals() ==
///   (0, 0)`, an N==0 tripwire per the "evidence" section: a probe that
///   never fires is not evidence of anything), because a bias/scale
///   `Constant` is commonly lowered by ONNX one program position AFTER the
///   reduce it feeds, not before — the SAME reordering-vs-`NodeId` gap the
///   MoE FFN fixture's own NaN already caught for `NodeId` MAGNITUDE
///   (`docs/discipline.md`'s note above this one), reproduced here as a
///   second, distinct instance for `resolved` POSITION ORDER itself: `NodeId`
///   backward-reference order guarantees an operand is ready by its
///   CONSUMER's own original position, never by an arbitrary EARLIER
///   position this row chooses to fire at. Firing at `fire_position`
///   instead of the producer's own position is what makes both facts true
///   at once.
pub(super) fn epilogue_fuse_plan(
    resolved: &[BoundOp],
    node_count: usize,
    effective_outputs: &[NodeId],
    quantized_weights: &BTreeMap<NodeId, QuantizedBlock>,
) -> SingleHopEpiloguePlan {
    if !EPILOGUE_FUSE_ENABLED.load(EpilogueFuseOrdering::Relaxed) {
        return BTreeMap::new();
    }
    let reduce_nodes = epilogue_profile_reduce_flags(resolved, node_count);
    let mut consumer_counts: BTreeMap<NodeId, u32> = BTreeMap::new();
    let mut node_position: BTreeMap<NodeId, usize> = BTreeMap::new();
    for (index, computed) in resolved.iter().enumerate() {
        node_position.insert(computed.node, index);
        for (operand, _layout, gather, _) in computed.operands() {
            if gather.is_none() {
                *consumer_counts.entry(*operand).or_insert(0) += 1;
            }
        }
    }
    let mut plan = BTreeMap::new();
    for (index, computed) in resolved.iter().enumerate() {
        let BoundOpKind::Elementwise { operands, body } = &computed.kind else {
            continue;
        };
        if exact_store::admits(computed.dtype) {
            continue;
        }
        // Two disjoint admission shapes (`docs/discipline.md` ROW 190's own
        // widening): [`is_post_reduce_epilogue`] admits Clip/ClipNorm/Norm,
        // where the reduce is the element-for-element walked operand;
        // [`is_post_reduce_epilogue_broadcast_reduce`] admits `LayerNorm`,
        // where the reduce is read through a keepdims broadcast instead and
        // a DIFFERENT, non-reduce operand (`centered`) is walked
        // element-for-element. A candidate can satisfy at most one — see
        // that function's own doc for why.
        let (reduce_slot, primary_slot) = if is_post_reduce_epilogue(computed, &reduce_nodes) {
            let Some(reduce_slot) = operands.iter().position(|(node, layout, gather, _)| {
                gather.is_none()
                    && !layout.strides.contains(&0)
                    && reduce_nodes.get(node.0 as usize).copied().unwrap_or(false)
            }) else {
                continue;
            };
            (reduce_slot, None)
        } else if let Some((primary_slot, reduce_slot)) =
            is_post_reduce_epilogue_broadcast_reduce(computed, &reduce_nodes)
        {
            (reduce_slot, Some(primary_slot))
        } else {
            continue;
        };
        let Some((kind, epilogue_slots)) = match_epilogue(body, reduce_slot, primary_slot) else {
            continue;
        };
        // the monomorphized kernels below encode a FIXED operand wiring per
        // `kind` (verified against the real diagnostic dump) — a candidate
        // that structurally matches admission but wires operands into
        // different slots is real, just not a shape this row builds a
        // kernel for, so it falls back to unfused rather than risk
        // misreading the wrong slot. `Clip`/`Norm`/`LayerNorm` verify this
        // dynamically inside `match_epilogue` itself (`reduce_slot`/
        // `primary_slot` are the anchors `matches_clip_head`/
        // `resolve_other_operand`/the `Divide` check matched against), so
        // this check is a tautology for them; `ClipNorm` still assumes the
        // pre-canonicalization literal slot (ROW NNN's residual).
        let expected_reduce_slot = match kind {
            EpilogueKind::Clip | EpilogueKind::Norm | EpilogueKind::LayerNorm => reduce_slot,
            EpilogueKind::ClipNorm => 0,
        };
        if reduce_slot != expected_reduce_slot {
            continue;
        }
        let reduce_node = operands[reduce_slot].0;
        if consumer_counts.get(&reduce_node).copied().unwrap_or(0) != 1 {
            continue;
        }
        if effective_outputs.contains(&reduce_node) {
            #[cfg(feature = "instrument")]
            debug!(
                node = reduce_node.0,
                kind = "epilogue_fuse",
                decision = "rejected_requested_output",
                consumers = consumer_counts.get(&reduce_node).copied().unwrap_or(0),
                "epilogue fuse admission rejected -- reduce node is a requested output"
            );
            continue;
        }
        let Some(&producer_position) = node_position.get(&reduce_node) else {
            continue;
        };
        let producer = &resolved[producer_position];
        // A producer `bind::bind`'s own `reduce-epilogue-fusion` already gave
        // a non-identity `epilogue_body` (e.g. a sigmoid/silu gate folded
        // onto the fold) must be declined here, not just admitted as "plain":
        // `run_resolved_nodes_in_arena` skips `run_node_into` entirely for
        // whatever this function marks as a fusion SOURCE and instead reads
        // its RAW pre-epilogue value inside `apply_epilogue_fused_monomorphic`
        // -- silently dropping `bind::bind`'s own epilogue with no error, the
        // exact double-fusion collision this crate's docs/discipline.md
        // reduce-epilogue-fusion ROW never anticipated a SECOND, independent
        // epilogue-fusion pass existing at all.
        let is_plain_reduce = matches!(
            &producer.kind,
            BoundOpKind::Reduce {
                keep: Keep::Reduce,
                out_scatter: None,
                epilogue_body,
                epilogue_operands,
                accumulator,
                ..
            } if reduce_epilogue_is_identity(epilogue_body, epilogue_operands)
                && *accumulator == DType::FLOAT32
        );
        if !is_plain_reduce {
            continue;
        }
        if operands
            .iter()
            .any(|(node, ..)| *node != reduce_node && quantized_weights.contains_key(node))
        {
            continue;
        }
        let hoist_axis = if kind == EpilogueKind::LayerNorm {
            // `LayerNorm`'s own geometry (see [`EpilogueKind::LayerNorm`]'s
            // doc): the reduce broadcasts over the LAST axis (hidden), so the
            // (before, at, after) split hoists at the SECOND-TO-LAST axis —
            // `at` walks rows, `after` walks the hidden axis `gamma`/`beta`
            // vary over (handled by a dedicated inner-axis read in
            // [`apply_epilogue_fused_monomorphic`], never this function's
            // single-axis `epilogue_hoist_axis`, which cannot express two
            // disjoint broadcast axes at once).
            let Some(row_axis) = computed.extents.len().checked_sub(2) else {
                continue;
            };
            let EpilogueSlots::LayerNorm {
                primary: primary_slot_index,
                reciprocal_n: reciprocal_n_slot,
                epsilon: epsilon_slot,
                gamma: gamma_slot,
                beta: beta_slot,
            } = epilogue_slots
            else {
                continue;
            };
            let (Some(primary), Some(epsilon), Some(gamma), Some(beta)) = (
                operands.get(primary_slot_index),
                operands.get(epsilon_slot),
                operands.get(gamma_slot),
                operands.get(beta_slot),
            ) else {
                continue;
            };
            if !epilogue_reduce_operand_matches_leading_axes(
                &operands[reduce_slot].1,
                &computed.extents,
            ) {
                continue;
            }
            if !epilogue_is_contiguous_row_major(&primary.1, &computed.extents) {
                continue;
            }
            // `reciprocal_n_slot` is `None` at `hidden == 1` (the multiply
            // folded away, `EpilogueSlots::LayerNorm`'s own doc) -- nothing
            // to validate structurally in that case since the kernel
            // substitutes the literal `1.0` rather than reading a slot.
            let reciprocal_n_ok = reciprocal_n_slot.is_none_or(|slot| {
                operands
                    .get(slot)
                    .is_some_and(|(_, layout, _, _)| epilogue_is_scalar_broadcast(layout))
            });
            let scalar_slots_ok = reciprocal_n_ok && epilogue_is_scalar_broadcast(&epsilon.1);
            let affine_slots_ok = epilogue_broadcast_operand_matches_last_axis(&gamma.1)
                && epilogue_broadcast_operand_matches_last_axis(&beta.1);
            if !scalar_slots_ok || !affine_slots_ok {
                continue;
            }
            Some(row_axis)
        } else {
            if !epilogue_is_contiguous_row_major(&operands[reduce_slot].1, &computed.extents) {
                continue;
            }
            let Ok(hoist_axis) = epilogue_hoist_axis(operands, reduce_slot) else {
                continue;
            };
            hoist_axis
        };
        let fire_position = operands
            .iter()
            .filter(|(node, ..)| *node != reduce_node)
            .map(|(node, ..)| {
                node_position
                    .get(node)
                    .copied()
                    .unwrap_or(producer_position)
            })
            .chain(core::iter::once(producer_position))
            .max()
            .unwrap_or(producer_position);
        // defensive: a valid topological program always has every operand
        // ready strictly before its consumer's own original position, so
        // this should never actually trip -- kept as a real guard rather
        // than an assumption, per this row's own two already-caught
        // ordering surprises above.
        if fire_position >= index {
            continue;
        }
        #[cfg(feature = "instrument")]
        debug!(
            node = reduce_node.0,
            kind = "epilogue_fuse",
            decision = "fused",
            into = computed.node.0,
            consumers = consumer_counts.get(&reduce_node).copied().unwrap_or(0),
            "epilogue fuse admitted -- reduce node folded into consumer's epilogue"
        );
        plan.insert(
            reduce_node,
            (index, fire_position, kind, hoist_axis, epilogue_slots),
        );
    }
    plan
}

/// `docs/discipline.md` ROW 183's own re-provable hit counter — how many
/// times [`apply_epilogue_fused_monomorphic`] actually ran, over how many elements,
/// snapshot-and-reset per call so a caller running several forward passes
/// back to back gets one pass's own count, not a running total. Exists so a
/// re-prove command can assert N > 0 rather than trust that the plan built
/// above actually fired (principle "evidence": a gate that cannot report
/// its N is not a gate).
pub(super) static EPILOGUE_FUSE_HITS: EpilogueFuseAtomicU64 = EpilogueFuseAtomicU64::new(0);
pub(super) static EPILOGUE_FUSE_ELEMENTS: EpilogueFuseAtomicU64 = EpilogueFuseAtomicU64::new(0);
pub(super) static EPILOGUE_FUSE_NANOS: EpilogueFuseAtomicU64 = EpilogueFuseAtomicU64::new(0);

/// `docs/discipline.md` ROW 186's own paired-bench escape: a process-wide
/// switch [`epilogue_fuse_plan`] consults once per `evaluate_quantized_with_scratch`
/// call (never per element -- this is a plan-build-time gate, not a hot-path
/// branch), defaulting to `true` now that the fusion this crate's default
/// build runs is `EpilogueKind`'s monomorphized kernel. A future paired
/// bench/test needing the pre-ROW-184 unfused two-pass arm for comparison
/// calls [`set_epilogue_fuse_enabled`] rather than rebuilding the crate under
/// a separate cargo feature -- the same in-process toggle
/// `real_mnist_accuracy.rs`/`epilogue_fuse_alloc.rs` already reset counters
/// through ([`epilogue_fuse_reset`]), extended to also gate the plan itself.
pub(super) static EPILOGUE_FUSE_ENABLED: EpilogueFuseAtomicBool = EpilogueFuseAtomicBool::new(true);

/// Bench/test-only escape valve (see [`EPILOGUE_FUSE_ENABLED`]'s own doc):
/// flips whether [`epilogue_fuse_plan`] fires at all, process-wide, for
/// every `evaluate_named`/`evaluate_quantized_with_scratch` call from this
/// point forward. Not part of this crate's taught public surface -- a
/// caller composing tensor programs never needs this; a paired bench
/// comparing the fused default against the unfused arm does.
#[doc(hidden)]
pub fn set_epilogue_fuse_enabled(enabled: bool) {
    EPILOGUE_FUSE_ENABLED.store(enabled, EpilogueFuseOrdering::Relaxed);
}

/// `docs/discipline.md` ROW 188's own paired-bench escape, same shape as
/// [`EPILOGUE_FUSE_ENABLED`]: a process-wide switch [`run_reduce`] consults
/// once per bound op (never per element) before routing a
/// [`neon_tile_plan`]-shaped GEMM to Accelerate's `cblas_sgemm` instead of
/// the explicit NEON 6x4 microkernel. Defaults to DISABLED, unlike
/// `EPILOGUE_FUSE_ENABLED` -- ROW 188's own gate run found this route
/// (default-on) intercepting `neon_tile_full_output`'s own NEON-targeted
/// tolerance tests (sizes 257/260: sgemm's different summation order pushed
/// RMS error past the naive-f32 comparison those tests assert), so the
/// route stays opt-in via this toggle (or the paired bench's own process)
/// until either those tests are re-scoped to the active route or the
/// e2e/accuracy gate earns the production default -- gate 1's own "default
/// off until the full stack wins" discipline, applied to a platform-cfg
/// route rather than a Cargo feature.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub(super) static ACCELERATE_GEMM_ENABLED: EpilogueFuseAtomicBool =
    EpilogueFuseAtomicBool::new(false);
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub(super) static ACCELERATE_GEMM_HITS: EpilogueFuseAtomicU64 = EpilogueFuseAtomicU64::new(0);
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub(super) static ACCELERATE_GEMM_DECLINED: EpilogueFuseAtomicU64 = EpilogueFuseAtomicU64::new(0);

/// Bench/test-only escape valve (see `ACCELERATE_GEMM_ENABLED`'s own doc).
#[doc(hidden)]
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub fn set_accelerate_gemm_enabled(enabled: bool) {
    ACCELERATE_GEMM_ENABLED.store(enabled, EpilogueFuseOrdering::Relaxed);
}

/// Runtime evidence the Accelerate route actually fired, not just compiled:
/// `(hits, declined)` where `declined` counts a `neon_tile_plan` gate pass
/// that fell through to NEON anyway (non-contiguous output row or a
/// non-zero reduce seed). Snapshot-only; a re-prove command resets via
/// process restart, same as `neon_tile_counters` (behind `instrument`).
#[must_use]
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub fn accelerate_gemm_totals() -> (u64, u64) {
    (
        ACCELERATE_GEMM_HITS.load(EpilogueFuseOrdering::Relaxed),
        ACCELERATE_GEMM_DECLINED.load(EpilogueFuseOrdering::Relaxed),
    )
}

#[must_use]
pub fn epilogue_fuse_totals() -> (u64, u64, u64) {
    (
        EPILOGUE_FUSE_HITS.load(EpilogueFuseOrdering::Relaxed),
        EPILOGUE_FUSE_ELEMENTS.load(EpilogueFuseOrdering::Relaxed),
        EPILOGUE_FUSE_NANOS.load(EpilogueFuseOrdering::Relaxed),
    )
}

pub fn epilogue_fuse_reset() {
    EPILOGUE_FUSE_HITS.store(0, EpilogueFuseOrdering::Relaxed);
    EPILOGUE_FUSE_ELEMENTS.store(0, EpilogueFuseOrdering::Relaxed);
    EPILOGUE_FUSE_NANOS.store(0, EpilogueFuseOrdering::Relaxed);
}
