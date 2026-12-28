use super::*;

#[cfg(feature = "cached-attention-streaming")]
use alloc::collections::BinaryHeap;
#[cfg(feature = "cached-attention-streaming")]
use core::cmp::Reverse;

pub(super) fn bind_cached_attention_fusion(
    program: &[Op],
    shapes: &Shapes,
    outputs: &[NodeId],
    fuse_cached_attention: bool,
    numeric_policy: NumericPolicy,
) -> Result<Vec<BoundOp>, TensorError> {
    bind_cached_attention_fusion_with_leaf_formats(
        program,
        shapes,
        outputs,
        fuse_cached_attention,
        numeric_policy,
        &LeafFormats::none(),
        &Executes::CPU,
    )
}

/// [`bind_cached_attention_fusion`] with the caller's packed-leaf set, which
/// [`bind_plain_with_fusion_packed`] hands the builder -- see
/// [`BoundOpBuilder::leaf_formats`].
pub(super) fn bind_cached_attention_fusion_with_leaf_formats(
    program: &[Op],
    shapes: &Shapes,
    outputs: &[NodeId],
    fuse_cached_attention: bool,
    numeric_policy: NumericPolicy,
    leaf_formats: &LeafFormats,
    executes: &Executes,
) -> Result<Vec<BoundOp>, TensorError> {
    #[cfg(not(feature = "cached-attention-streaming"))]
    {
        let _ = (fuse_cached_attention, executes);
        bind_plain_with_fusion_packed(program, shapes, outputs, numeric_policy, true, leaf_formats)
    }

    #[cfg(feature = "cached-attention-streaming")]
    {
        if !fuse_cached_attention {
            return bind_plain_with_fusion_packed(
                program,
                shapes,
                outputs,
                numeric_policy,
                true,
                leaf_formats,
            );
        }
        // Only the separate softmax-weights form needs resolved operands
        // during discovery. Split-capable numerics exclude that form even
        // on a target that supports both. Recheck real layouts after pinning.
        let discovery = !needs_attention_discovery_bind(numeric_policy, executes);
        let built = if discovery {
            None
        } else {
            Some(bind_plain_with_fusion_packed(
                program,
                shapes,
                outputs,
                numeric_policy,
                true,
                leaf_formats,
            )?)
        };
        let discovery_resolved: &[BoundOp] = built.as_deref().unwrap_or(&[]);
        // `false`: this discovery pass finds anchors `bind_plain` has already
        // folded into their single consumer (the recurrent-interval family's own `attended` tap,
        // `bind.rs:993`'s `elementwise_operand_fuse`) precisely so their node
        // id can be pinned into `planning_outputs` below and survive the
        // rebuild -- requiring a resolved binding here would make discovery
        // depend on the very materialization it exists to produce.
        let mut initial_candidates = cached_attention_candidates(
            program,
            shapes,
            discovery_resolved,
            outputs,
            false,
            (numeric_policy, executes),
            discovery,
        );
        initial_candidates.extend(cached_attention_single_range_candidates(
            program,
            shapes,
            discovery_resolved,
            outputs,
            numeric_policy,
            discovery,
        ));
        // the whole-attention anchor feeds the out-projection, so plain binding folds it, and its
        // q/k/v sources, into their readers; only a layout-free candidate can name them for the
        // rebuild's `planning_outputs`, whose own pass reads the real layouts back
        initial_candidates.extend(cached_attention_non_causal_candidates(
            program,
            shapes,
            discovery_resolved,
            outputs,
            numeric_policy,
            executes,
            true,
        ));
        if initial_candidates.is_empty() {
            return match built {
                Some(built) => Ok(built),
                None => bind_plain_with_fusion_packed(
                    program,
                    shapes,
                    outputs,
                    numeric_policy,
                    true,
                    leaf_formats,
                ),
            };
        }
        let mut planning_outputs = outputs.to_vec();
        if planning_outputs.is_empty() {
            let root = program
                .len()
                .checked_sub(1)
                .map(|position| NodeId(position as u32))
                .ok_or(TensorError::Empty)?;
            planning_outputs.push(root);
        }
        for (fused, _) in &initial_candidates {
            match &fused.kind {
                BoundOpKind::CachedAttention { operands, .. } => {
                    // the anchor itself (the recurrent-interval family's own `attended` tap, single-
                    // consumer into the per-head gate multiply) must be
                    // pinned alongside its sources -- `bind_plain`'s single-
                    // consumer elementwise fusion folds an unrequested
                    // single-consumer node into its consumer before this
                    // function ever sees it (`bind.rs:993`'s own
                    // `elementwise_operand_fuse`), so without this the anchor
                    // never gets a standalone `BoundOp` for the second pass
                    // below to find
                    // (`qwen35_partial_rotary_cached_attention_fuses_and_matches_the_unfused_layer`'s
                    // own comment names the same requirement for its
                    // fixture's outputs).
                    if !planning_outputs.contains(&fused.node) {
                        planning_outputs.push(fused.node);
                    }
                    for (source, _, _, _) in operands {
                        if !planning_outputs.contains(source) {
                            planning_outputs.push(*source);
                        }
                    }
                }
                // Candidate B's gemma-arm softmax op (`R9/PROGRESS.md`'s own
                // "Candidate B" sections): pin its own node (154) plus its
                // three operands (142/149/127) -- the same shape
                // `CachedAttention`'s own arm just pinned, so `bind_plain`
                // cannot fold either the anchor or its sources away before
                // the second pass' `resolved.iter().find(..)` lookups run.
                BoundOpKind::CachedSoftmaxWeights { operands, .. } => {
                    if !planning_outputs.contains(&fused.node) {
                        planning_outputs.push(fused.node);
                    }
                    for (source, _, _, _) in operands {
                        if !planning_outputs.contains(source) {
                            planning_outputs.push(*source);
                        }
                    }
                }
                // Candidate B's gemma-arm combine op (166, replacing 162's
                // own node): pin the combine's own node, its epilogue
                // operands (157/158/164), and its base fold operands (82,
                // 154) -- the coordinator's own explicit pin list.
                BoundOpKind::Reduce {
                    operands,
                    epilogue_operands,
                    ..
                } if !epilogue_operands.is_empty() => {
                    if !planning_outputs.contains(&fused.node) {
                        planning_outputs.push(fused.node);
                    }
                    for (source, _, _, _) in operands.iter().chain(epilogue_operands.iter()) {
                        if !planning_outputs.contains(source) {
                            planning_outputs.push(*source);
                        }
                    }
                }
                _ => {}
            }
        }
        let rebuilt = bind_plain_with_fusion_packed(
            program,
            shapes,
            &planning_outputs,
            numeric_policy,
            true,
            leaf_formats,
        )?;
        let mut candidates = cached_attention_candidates(
            program,
            shapes,
            &rebuilt,
            outputs,
            true,
            (numeric_policy, executes),
            false,
        );
        candidates.extend(cached_attention_single_range_candidates(
            program,
            shapes,
            &rebuilt,
            outputs,
            numeric_policy,
            false,
        ));
        candidates.extend(cached_attention_non_causal_candidates(
            program,
            shapes,
            &rebuilt,
            outputs,
            numeric_policy,
            executes,
            false,
        ));
        if candidates.is_empty() {
            return match built {
                Some(built) => Ok(built),
                None => bind_plain_with_fusion_packed(
                    program,
                    shapes,
                    outputs,
                    numeric_policy,
                    true,
                    leaf_formats,
                ),
            };
        }
        let fused_by_node = candidates
            .iter()
            .map(|(fused, _)| (fused.node, fused))
            .collect::<BTreeMap<_, _>>();
        let absorbed = candidates
            .iter()
            .flat_map(|(_, absorbed)| absorbed.iter().copied())
            .collect::<BTreeSet<_>>();
        let mut rewritten = Vec::with_capacity(rebuilt.len());
        for bound in rebuilt {
            if let Some(fused) = fused_by_node.get(&bound.node) {
                rewritten.push((*fused).clone());
            } else if !absorbed.contains(&bound.node) {
                rewritten.push(bound);
            }
        }
        Ok(topological_order_by_read_sources(rewritten))
    }
}

/// Restores a valid topological order after fusion substitutes a node
/// in-place (`bind_cached_attention_fusion`'s own `rewritten` loop above):
/// splicing a fused op at the SAME array position the node it replaces held
/// is only safe when the fused op's own [`BoundOp::all_read_sources`] is a
/// SUBSET of what that node needed. It is not, for a fused op whose new
/// operand was only needed LATER in the unfused graph (`R9/PROGRESS.md`'s
/// own "Root cause of bug 5" section: `CachedSoftmaxWeights` also reads the
/// raw value tensor, which the unfused graph only needed downstream, at a
/// later position -- the fused op ran before its own operand was computed).
///
/// Kahn's algorithm, ties broken by ORIGINAL index (a min-heap over ready
/// positions): every ready node is emitted in the same relative order
/// `bind_plain` gave it, so a `nodes` slice that already satisfies every
/// dependency -- every existing `CachedAttention`/166-into-162 splice,
/// which always replaces the LAST node in its own subgraph and therefore
/// never widens a dependency past an already-computed position -- passes
/// through completely UNCHANGED. This is a pure widening of legality, never
/// a repositioning of anything that did not need to move (see
/// `bind/tests.rs`'s own `topological_order_by_read_sources_*` cases).
///
/// A genuine cycle is impossible for this caller: every new operand a
/// fusion pass introduces here is a real upstream node the ORIGINAL,
/// already-acyclic unfused graph also depended on (never the fused op's own
/// downstream), so `order.len() != nodes.len()` is unreachable in practice
/// -- handled by returning `nodes` unchanged rather than panicking, since a
/// pass-through is never less correct than a partial reorder would be.
#[cfg(feature = "cached-attention-streaming")]
pub(super) fn topological_order_by_read_sources(nodes: Vec<BoundOp>) -> Vec<BoundOp> {
    let position_of: BTreeMap<NodeId, usize> = nodes
        .iter()
        .enumerate()
        .map(|(index, bound)| (bound.node, index))
        .collect();
    let node_count = nodes.len();
    let mut dependents: Vec<Vec<usize>> = vec![Vec::new(); node_count];
    let mut in_degree = vec![0usize; node_count];
    for (index, bound) in nodes.iter().enumerate() {
        let mut producers = BTreeSet::new();
        for (source, _, lookup, _) in bound.all_read_sources() {
            producers.insert(*source);
            if let Some(lookup) = lookup {
                producers.insert(lookup.indices);
            }
        }
        if let BoundOpKind::Reduce {
            out_scatter: Some(lookup),
            ..
        } = &bound.kind
        {
            producers.insert(lookup.indices);
        }
        for source in producers {
            if let Some(&producer_index) = position_of.get(&source)
                && producer_index != index
            {
                dependents[producer_index].push(index);
                in_degree[index] += 1;
            }
        }
    }
    let mut ready: BinaryHeap<Reverse<usize>> = (0..node_count)
        .filter(|&index| in_degree[index] == 0)
        .map(Reverse)
        .collect();
    let mut order = Vec::with_capacity(node_count);
    while let Some(Reverse(index)) = ready.pop() {
        order.push(index);
        for &dependent in &dependents[index] {
            in_degree[dependent] -= 1;
            if in_degree[dependent] == 0 {
                ready.push(Reverse(dependent));
            }
        }
    }
    if order.len() != node_count {
        return nodes;
    }
    let mut slots: Vec<Option<BoundOp>> = nodes.into_iter().map(Some).collect();
    order
        .into_iter()
        .filter_map(|index| slots.get_mut(index).and_then(Option::take))
        .collect()
}

/// Is `bound` a still-un-scattered `Keep::Reduce` fold — the only
/// [`BoundOpKind`] a consumer's epilogue can ever absorb (`out_scatter`'s own
/// doc: a scatter's destination is data-dependent, never a plain identity or
/// broadcast projection a consumer could read through).
pub(super) fn is_epilogue_fusable_reduce(bound: &BoundOp) -> bool {
    matches!(
        bound.kind,
        BoundOpKind::Reduce {
            keep: Keep::Reduce,
            out_scatter: None,
            ..
        }
    )
}

/// One flag per [`NodeId`] this program can name, `true` exactly for a
/// [`is_epilogue_fusable_reduce`] node — [`find_epilogue_source`]'s own
/// lookup table, sized once per [`reduce_epilogue_fusion`] pass rather than
/// re-scanned per candidate.
pub(super) fn reduce_epilogue_source_flags(resolved: &[BoundOp]) -> Vec<bool> {
    let node_count = resolved
        .iter()
        .map(|bound| bound.node.0 as usize + 1)
        .max()
        .unwrap_or(0);
    let mut flags = vec![false; node_count];
    for bound in resolved {
        if is_epilogue_fusable_reduce(bound) {
            flags[bound.node.0 as usize] = true;
        }
    }
    flags
}

/// Keep only what fusion needs. Repeated reads by one consumer (SiLU)
/// remain exclusive. Gather indices count toward liveness but an index
/// alone cannot supply a direct narrowing operand.
#[derive(Clone, Copy, Default)]
enum Reader<'a> {
    #[default]
    Unused,
    One(&'a BoundOp, bool),
    Shared,
}

impl<'a> Reader<'a> {
    fn record(&mut self, consumer: &'a BoundOp, direct: bool) {
        *self = match *self {
            Self::Unused => Self::One(consumer, direct),
            Self::One(prior, seen) if core::ptr::eq(prior, consumer) => {
                Self::One(prior, seen || direct)
            }
            _ => Self::Shared,
        };
    }

    fn sole_direct(self) -> Option<&'a BoundOp> {
        match self {
            Self::One(consumer, true) => Some(consumer),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct FoldUse<'a> {
    producer: Option<&'a BoundOp>,
    reader: Reader<'a>,
}

fn fold_uses<'a>(resolved: &'a [BoundOp], outputs: &[NodeId], slots: usize) -> Vec<FoldUse<'a>> {
    let mut uses = vec![FoldUse::default(); slots];
    for output in outputs {
        if let Some(slot) = uses.get_mut(output.0 as usize) {
            slot.reader = Reader::Shared;
        }
    }
    for bound in resolved {
        uses[bound.node.0 as usize].producer = Some(bound);
        for (source, _, gather, _) in bound.all_read_sources() {
            if let Some(slot) = uses.get_mut(source.0 as usize) {
                slot.reader.record(bound, true);
            }
            if let Some(lookup) = gather
                && let Some(slot) = uses.get_mut(lookup.indices.0 as usize)
            {
                slot.reader.record(bound, false);
            }
        }
    }
    uses
}

/// The one reduce-fold operand `consumer` can absorb into its epilogue, if
/// any: the first operand among `consumer.operands()` — no gather (a
/// gathered read is data-dependent, `apply_reduce_epilogue`'s own doc names
/// this unsupported) — whose node is [`reduce_epilogue_source_flags`]-true.
/// Structural over [`BoundOp`]/[`Layout`] only, at the RESOLVED level — this
/// is what lets the match see straight through however many raw `Op` steps
/// ordinary chain-fusion already folded into `consumer`'s own
/// [`ComposedBody`], the exact one-hop limitation a raw-`Op`-level scan hits
/// (a multi-step tail between the fold and its real, final consumer is
/// already ONE [`BoundOp`] by the time this runs, keyed at the final
/// consumer's own [`NodeId`], not at whichever raw op happened to sit
/// directly after the reduce).
///
/// Multiple `operands` slots naming the SAME reduce are not automatically a
/// conflict: production SiLU reads its reduce-derived `gate` operand once
/// directly and once more inside `exp(-gate)`, and chain composition
/// preserves both as separate slots reading the SAME [`Layout`] (identical
/// projection) — that is ONE logical read repeated, not two. Two slots
/// naming the same reduce through DIFFERENT [`Layout`]s is the real
/// conflict this declines (see below).
pub(super) fn find_epilogue_source(consumer: &BoundOp, reduce_flags: &[bool]) -> Option<NodeId> {
    let BoundOpKind::Elementwise { operands, .. } = &consumer.kind else {
        return None;
    };
    if operands.iter().any(|(_, _, gather, _)| gather.is_some()) {
        return None; // no renderer/evaluator supports a gathered epilogue read.
    }
    let mut found: Option<(NodeId, &Layout)> = None;
    for (node, layout, _, _) in operands {
        if !reduce_flags.get(node.0 as usize).copied().unwrap_or(false) {
            continue;
        }
        match found {
            None => found = Some((*node, layout)),
            // The SAME slot (same node, same projection) read again — the
            // production-SiLU shape (`gate` used both bare and inside
            // `exp(-gate)`). One logical read; nothing more to record.
            Some((existing_node, existing_layout))
                if existing_node == *node && existing_layout == layout => {}
            // The SAME reduce read through a DIFFERENT projection — a
            // parity-selecting split like "gate = paired[..,0,..]" /
            // "up = paired[..,1,..]" both landing in one consumer.
            // `compose_reduce_epilogue`'s own "implicit fold-result slot"
            // model has room for exactly ONE such read; absorbing the fold
            // here would silently drop whichever occurrence isn't picked as
            // the sentinel while still trying to read the fold's now-gone
            // standalone buffer for the other one. Decline the whole
            // consumer rather than guess which read wins.
            Some((existing_node, _)) if existing_node == *node => return None,
            Some(_) => {}
        }
    }
    found.map(|(node, _)| node)
}

/// Every reduce-fold operand `consumer` could absorb, in first-occurrence
/// operand order: [`find_epilogue_source`] widened from "the first flagged
/// operand" to "every flagged operand". A projection output read by several
/// ops is flagged too and sits ahead of the sum-of-squares reduce in an
/// RMSNorm tail's operand list, so the first-operand rule stops at a source
/// that has other readers and never reaches the reduce behind it. A node read
/// through two different [`Layout`]s is excluded (the same conflict
/// [`find_epilogue_source`] declines); a gathered operand disqualifies the
/// whole consumer. Gated by [`NumericRewrite::WidenedReduceEpilogueFusion`].
pub(super) fn find_epilogue_sources(consumer: &BoundOp, reduce_flags: &[bool]) -> Vec<NodeId> {
    let BoundOpKind::Elementwise { operands, .. } = &consumer.kind else {
        return Vec::new();
    };
    if operands.iter().any(|(_, _, gather, _)| gather.is_some()) {
        return Vec::new();
    }
    let mut seen: Vec<(NodeId, &Layout, bool)> = Vec::new();
    for (node, layout, _, _) in operands {
        if !reduce_flags.get(node.0 as usize).copied().unwrap_or(false) {
            continue;
        }
        match seen.iter_mut().find(|(existing, _, _)| existing == node) {
            None => seen.push((*node, layout, true)),
            Some((_, existing_layout, consistent)) => {
                *consistent &= *existing_layout == layout;
            }
        }
    }
    seen.into_iter()
        .filter_map(|(node, _, consistent)| consistent.then_some(node))
        .collect()
}

/// One (consumer, reduce) pair a single [`reduce_epilogue_fusion`] pass will
/// merge: `consumer` is a resolved [`BoundOpKind::Elementwise`] whose sole
/// reduce-fold operand (per [`find_epilogue_source`]) is `source`, `source`
/// has no OTHER reader anywhere in `resolved` and is not itself a required
/// output. Whether that operand is read broadcast (the `[s,d]`-shaped
/// "broadcast-reduce" epilogue an RMSNorm-shaped `x * inv_rms` tail needs) or
/// at plain identity (the pre-existing bias/residual epilogue shape) is
/// immaterial here — [`compose_reduce_epilogue`] widens correctly either way
/// from the two [`BoundOp`]s' own recorded extents, never from a name or
/// shape special-cased in this match.
fn reduce_epilogue_candidates<'a>(
    resolved: &'a [BoundOp],
    outputs: &[NodeId],
    program: &[Op],
    widened: bool,
) -> Vec<(&'a BoundOp, &'a BoundOp)> {
    let reduce_flags = reduce_epilogue_source_flags(resolved);
    let uses = fold_uses(resolved, outputs, reduce_flags.len());
    let mut candidates = Vec::new();
    for bound in resolved {
        let first = (!widened)
            .then(|| find_epilogue_source(bound, &reduce_flags))
            .flatten();
        let others = widened.then(|| find_epilogue_sources(bound, &reduce_flags));
        for source in first.into_iter().chain(others.into_iter().flatten()) {
            let slot = &uses[source.0 as usize];
            let Some(source_bound) = slot.producer else {
                continue;
            };
            if slot.reader.sole_direct().is_none() {
                continue;
            }
            // A fused epilogue reads side buffers at the output width. Keep
            // the typed elementwise read when a side input needs conversion.
            // The fold itself may still narrow under the norm rule below.
            if bound.dtype == source_bound.dtype && bound.operands().iter().any(|(node, ..)| {
                *node != source
                    && uses.get(node.0 as usize)
                        .and_then(|entry| entry.producer)
                        .map(|producer| producer.dtype)
                        .or_else(|| program.get(node.0 as usize).map(Op::dtype))
                        != Some(bound.dtype)
            }) {
                continue;
            }
            if !admits_epilogue_dtypes(
                bound,
                source_bound,
                uses[bound.node.0 as usize].reader.sole_direct(),
                program,
            ) {
                continue; // a merged op crosses dtypes only at a widened norm's narrow.
            }
            candidates.push((bound, source_bound));
        }
    }
    candidates
}

/// Whether `consumer` may merge onto `source`'s fold given their dtypes. A
/// merge evaluates in one dtype, with exactly one exception: a fold over f32
/// elements that accumulates in f64 (the widen it absorbed,
/// ggml-cpu/ops.cpp:3957-3960) takes its f64 divide, then the f32 chain that
/// opens with the narrowing identity. The divide merges only when that narrow
/// is its sole reader, so no f64 epilogue is ever left without its narrow:
/// nothing else in f64 has a kernel.
pub(super) fn admits_epilogue_dtypes(
    consumer: &BoundOp,
    source: &BoundOp,
    consumer_reader: Option<&BoundOp>,
    program: &[Op],
) -> bool {
    if consumer.dtype == source.dtype && consumer.dtype != DType::FLOAT64 {
        return true;
    }
    let BoundOpKind::Reduce {
        accumulator: DType::FLOAT64,
        operands: fold_operands,
        epilogue_body,
        epilogue_operands,
        ..
    } = &source.kind
    else {
        return false;
    };
    let BoundOpKind::Elementwise { body, operands } = &consumer.kind else {
        return false;
    };
    let fresh = reduce_epilogue_is_identity_leaf(epilogue_body, epilogue_operands);
    match (source.dtype, consumer.dtype) {
        (DType::FLOAT64, DType::FLOAT64) => {
            fresh
                && fold_operands.iter().all(|(node, ..)| {
                    program
                        .get(node.0 as usize)
                        .is_some_and(|op| op.dtype() == DType::FLOAT32)
                })
                && divides_source(body, operands, source.node)
                && consumer_reader.is_some_and(|reader| {
                    reader.dtype == DType::FLOAT32
                        && matches!(&reader.kind, BoundOpKind::Elementwise { body, operands }
                            if opens_with_narrow(body, operands, consumer.node))
                })
        }
        (DType::FLOAT64, DType::FLOAT32) => {
            !fresh && opens_with_narrow(body, operands, source.node)
        }
        _ => false,
    }
}

fn source_slots(operands: &BoundOperands, source: NodeId) -> Vec<u16> {
    operands
        .iter()
        .enumerate()
        .filter(|(_, (node, _, _, _))| *node == source)
        .map(|(index, _)| index as u16)
        .collect()
}

fn reads_any(args: &[StepArg], slots: &[u16]) -> bool {
    args.iter()
        .any(|arg| matches!(arg, StepArg::Operand(slot) if slots.contains(slot)))
}

fn divides_source(body: &ComposedBody, operands: &BoundOperands, source: NodeId) -> bool {
    let slots = source_slots(operands, source);
    matches!(body.steps.as_slice(), [step] if step.op == ScalarOp::Divide
        && matches!(step.args.as_slice(), [StepArg::Operand(slot), divisor]
            if slots.contains(slot) && !reads_any(core::slice::from_ref(divisor), &slots)))
}

fn opens_with_narrow(body: &ComposedBody, operands: &BoundOperands, source: NodeId) -> bool {
    let slots = source_slots(operands, source);
    body.steps
        .first()
        .is_some_and(|step| step.op == ScalarOp::Identity && reads_any(&step.args, &slots))
        && body
            .steps
            .iter()
            .skip(1)
            .all(|step| !reads_any(&step.args, &slots))
}

fn reduce_epilogue_is_identity_leaf(body: &ComposedBody, operands: &BoundOperands) -> bool {
    operands.is_empty()
        && matches!(body.steps.as_slice(), [step] if step.op == ScalarOp::Identity
            && matches!(step.args.as_slice(), [StepArg::Operand(0)]))
}

/// The bind-time rewrite [`bind_with_fusion`] runs whenever
/// the backend's `Executes` grants `Form::ReduceEpilogue`: every
/// [`reduce_epilogue_candidates`] match becomes one merged [`BoundOp`] whose
/// `node` is the CONSUMER's id (see [`BoundOpKind::Reduce::epilogue_body`]'s
/// own doc for why), replacing both the standalone reduce and the standalone
/// consumer `resolved` already held. Runs to a FIXPOINT (bounded by
/// `resolved.len()`, so it always terminates — each round strictly shrinks
/// the op count or stops) because an RMSNorm-shaped tail needs TWO rounds:
/// round one absorbs the plain `mean/eps/sqrt/reciprocal` chain into the
/// fold itself (a PLAIN epilogue, output shape unchanged); only after that
/// does the fold's own `NodeId` carry `Keep::Reduce` for
/// [`find_epilogue_source`] to match `x * inv_rms`'s BROADCAST read in round
/// two. A backend with no epilogue renderer must reject a non-default
/// `epilogue_body`/`epilogue_operands` at bind time rather than call this at
/// all with the feature compiled in against data it cannot render — the same
/// capability contract `fuse_cached_attention: false` already gives
/// wgpu/cuda for `CachedAttention`.
pub(super) fn reduce_epilogue_fusion(
    resolved: Vec<BoundOp>,
    outputs: &[NodeId],
    program: &[Op],
    numeric_policy: NumericPolicy,
    widened: bool,
) -> Result<Vec<BoundOp>, TensorError> {
    // a widened norm's divide and narrow fold first, so its f32 result is a
    // fold by the round its tail is matched in -- the same round an f32 norm's
    // fold already is, which is what the first-flagged-source rule depends on
    let narrowed =
        fuse_epilogues_to_fixpoint(resolved, outputs, program, numeric_policy, widened, true)?;
    fuse_epilogues_to_fixpoint(narrowed, outputs, program, numeric_policy, widened, false)
}

fn fuse_epilogues_to_fixpoint(
    mut resolved: Vec<BoundOp>,
    outputs: &[NodeId],
    program: &[Op],
    numeric_policy: NumericPolicy,
    widened: bool,
    wide_sources_only: bool,
) -> Result<Vec<BoundOp>, TensorError> {
    for _ in 0..resolved.len() {
        let wide = |bound: &BoundOp| bound.dtype == DType::FLOAT64;
        if wide_sources_only && !resolved.iter().any(wide) {
            return Ok(resolved);
        }
        let candidates = reduce_epilogue_candidates(&resolved, outputs, program, widened);
        let mut fused_by_consumer: BTreeMap<NodeId, BoundOp> = BTreeMap::new();
        let mut absorbed: BTreeSet<NodeId> = BTreeSet::new();
        for (consumer_bound, reduce_bound) in candidates {
            if wide_sources_only && !wide(reduce_bound) {
                continue;
            }
            let consumer = consumer_bound.node;
            let source = reduce_bound.node;
            if absorbed.contains(&consumer)
                || absorbed.contains(&source)
                || fused_by_consumer.contains_key(&consumer)
            {
                continue; // already spoken for by another pair this same round.
            }
            let BoundOpKind::Reduce {
                element_body,
                reduce_op,
                init,
                keep,
                operands,
                output_axes,
                out_layout,
                out_scatter: None,
                epilogue_body: inner_epilogue_body,
                epilogue_operands: inner_epilogue_operands,
                accumulator,
                ..
            } = &reduce_bound.kind
            else {
                continue; // window-elimination or a prior pass already rewrote this reduce away.
            };
            let Some(broadcast_axes) = epilogue_broadcast_axes_for(
                output_axes,
                &reduce_bound.extents,
                &consumer_bound.extents,
            ) else {
                continue; // (a): consumer must either preserve the fold's own output shape or re-broadcast the WHOLE pre-reduction shape, nothing in between.
            };
            let BoundOpKind::Elementwise {
                operands: consumer_operands,
                ..
            } = &consumer_bound.kind
            else {
                continue;
            };
            let Some((_, source_layout, source_gather, _)) = consumer_operands
                .iter()
                .find(|(node, _, _, _)| *node == source)
            else {
                continue;
            };
            if source_gather.is_some()
                || !reads_reduce_output_identically(source_layout, out_layout, output_axes)
            {
                continue; // (a): the fold's own output must be read at genuine identity/broadcast, never gathered or permuted.
            }
            let Some((epilogue_body, epilogue_operands)) = compose_reduce_epilogue(
                output_axes,
                reduce_bound.extents.len(),
                inner_epilogue_body,
                inner_epilogue_operands,
                consumer_bound,
                source,
                numeric_policy,
            ) else {
                continue;
            };
            // Metal exposes buffer indices 0..=30. Count the signature this
            // fused op actually produces rather than capping only its
            // epilogue: fold operands, epilogue operands, one index buffer
            // per gather, output, uniforms, and the shared gather-fault
            // buffer. If it does not fit, leaving the consumer materialized
            // preserves the same algebra with two legal kernels.
            let buffer_binding_count = metal_buffer_binding_count(operands, &epilogue_operands);
            if buffer_binding_count > METAL_MAX_BUFFER_BINDINGS {
                continue;
            }
            let fused = BoundOp::new(
                consumer,
                consumer_bound.dtype,
                reduce_bound.extents.clone(),
                BoundOpKind::Reduce {
                    element_body: element_body.clone(),
                    reduce_op: *reduce_op,
                    init: *init,
                    keep: *keep,
                    operands: operands.clone(),
                    output_axes: output_axes.clone(),
                    out_layout: out_layout.clone(),
                    out_scatter: None,
                    epilogue_body,
                    epilogue_operands,
                    epilogue_broadcast_axes: broadcast_axes,
                    accumulator: *accumulator,
                },
            );
            fused_by_consumer.insert(consumer, fused);
            absorbed.insert(source);
        }
        if fused_by_consumer.is_empty() {
            return Ok(resolved);
        }
        let mut rewritten = Vec::with_capacity(resolved.len());
        for bound in resolved {
            if let Some(fused) = fused_by_consumer.remove(&bound.node) {
                rewritten.push(fused);
            } else if !absorbed.contains(&bound.node) {
                rewritten.push(bound);
            }
        }
        resolved = rewritten;
    }
    Ok(resolved)
}

/// Metal's per-kernel buffer argument table holds indices `0..=30`.
pub(super) const METAL_MAX_BUFFER_BINDINGS: usize = 31;

pub(super) fn metal_buffer_binding_count(
    operands: &BoundOperands,
    epilogue: &BoundOperands,
) -> usize {
    let gather_count = operands
        .iter()
        .chain(epilogue.iter())
        .filter(|(_, _, gather, _)| gather.is_some())
        .count();
    metal_binding_slots(operands.len() + epilogue.len(), gather_count)
}

/// Each gather binds an index buffer and all gathers share a table.
pub(super) fn metal_binding_slots(inputs: usize, gathers: usize) -> usize {
    let output_and_uniforms = 2;
    inputs + gathers + output_and_uniforms + usize::from(gathers != 0)
}

/// Which [`BoundOpKind::Reduce::epilogue_broadcast_axes`] value `consumer`'s
/// own fusion needs, or `None` to reject the whole candidate: `Some(empty)`
/// when `consumer_extents` already equals the fold's own OUTPUT shape (the
/// pre-existing, shape-preserving PLAIN epilogue — `output_axes`'s own
/// projection of `reduce_extents`, no axis to re-broadcast over); `Some` of
/// every axis `output_axes` excludes when `consumer_extents` equals the
/// fold's FULL pre-reduction shape instead (the broadcast-reduce shape an
/// RMSNorm-style `x * inv_rms` tail needs); `None` for anything else (a
/// shape this rule was never meant to admit — e.g. a consumer that reads a
/// PARTIAL sub-broadcast of the reduced axes).
pub(super) fn epilogue_broadcast_axes_for(
    output_axes: &[u16],
    reduce_extents: &[u64],
    consumer_extents: &[u64],
) -> Option<SmallVec<[u16; MAX_INLINE_RANK]>> {
    let projected: Vec<u64> = output_axes
        .iter()
        .map(|&axis| reduce_extents[axis as usize])
        .collect();
    if consumer_extents == projected.as_slice() {
        return Some(SmallVec::new());
    }
    if consumer_extents == reduce_extents && reduce_extents.len() > output_axes.len() {
        let broadcast_axes = (0..reduce_extents.len() as u16)
            .filter(|axis| !output_axes.contains(axis))
            .collect();
        return Some(broadcast_axes);
    }
    None
}

/// Is `consumer_layout` a genuine identity-or-broadcast read of `source`'s
/// own materialized output — same per-axis stride as `out_layout` on every
/// `output_axes` entry, and stride `0` (a true broadcast, never a permuted
/// or reversed walk) on every OTHER axis `consumer_layout` names. Rejects
/// exactly the shape `a_strided_consumer_map_does_not_fuse` proves: a
/// same-SHAPE but reversed/offset read (`coeff: -1`) has the right rank and
/// element count but the WRONG stride, so [`epilogue_broadcast_axes_for`]'s
/// shape-only check alone would wrongly admit it.
pub(super) fn reads_reduce_output_identically(
    consumer_layout: &Layout,
    out_layout: &Layout,
    output_axes: &[u16],
) -> bool {
    if consumer_layout.base != out_layout.base {
        return false;
    }
    if consumer_layout.strides.len() == output_axes.len() {
        // A plain (shape-preserving) read: `consumer_layout` is compact,
        // rank `output_axes.len()`, LOCAL-indexed in `output_axes`'s own
        // order — compare position `index` against `out_layout`'s (full-
        // rank) stride at the GLOBAL axis `output_axes[index]` names.
        return output_axes
            .iter()
            .enumerate()
            .all(|(index, &axis)| consumer_layout.stride(index as u16) == out_layout.stride(axis));
    }
    // A broadcast-reduce read: `consumer_layout` is full rank, GLOBAL-indexed
    // the same as `out_layout` itself — every `output_axes` entry must carry
    // `out_layout`'s own real stride, every OTHER axis must be a genuine
    // broadcast (stride `0`), never a permuted or reversed walk.
    (0..consumer_layout.strides.len() as u16).all(|axis| {
        if output_axes.contains(&axis) {
            consumer_layout.stride(axis) == out_layout.stride(axis)
        } else {
            consumer_layout.stride(axis) == 0
        }
    })
}

/// Re-addresses `layout` (recorded at `output_axes.len()` rank, the reduce's
/// own OUTPUT-axis coordinate space) into `full_rank` coordinates: every
/// axis in `output_axes` keeps its own stride at its real position, every
/// OTHER axis (the reduce's own reduced axis, among others) gets stride `0`
/// — a genuine broadcast, since the fold's OWN result never varied along
/// that axis in the first place. A no-op when
/// `layout.strides.len() == full_rank` already. Only a BROADCAST epilogue
/// walks `full_rank` coordinates; a PLAIN one walks `output_axes`'s own
/// coordinates, so [`compose_reduce_epilogue`] extends an inner operand only
/// for a consumer that spans `full_rank`.
pub(super) fn broadcast_extend_operand(
    layout: &Layout,
    output_axes: &[u16],
    full_rank: usize,
) -> Layout {
    if layout.strides.len() == full_rank {
        return layout.clone();
    }
    let mut strides = SmallVec::<[i64; MAX_INLINE_RANK]>::from_elem(0, full_rank);
    for (index, &axis) in output_axes.iter().enumerate() {
        if let Some(&stride) = layout.strides.get(index) {
            strides[axis as usize] = stride;
        }
    }
    Layout {
        base: layout.base,
        strides,
    }
}

/// Grafts `consumer`'s own body onto `source`'s fold, composing through
/// whatever epilogue `source` already carries (`inner_epilogue_body`/
/// `inner_epilogue_operands` — the default identity leaf over zero operands
/// on a fold's first fusion, per [`BoundOpKind::Reduce::epilogue_body`]'s own
/// "no epilogue" convention, or a real prior epilogue on a SECOND round —
/// see [`reduce_epilogue_fusion`]'s own doc for why RMSNorm needs both).
/// `full_rank` is the FUSED op's own `extents.len()` (always `source`'s own
/// pre-reduction rank, per [`BoundOp::extents`]'s own doc). A broadcast-
/// reduce round (`consumer`'s own extents equal to `full_rank`, e.g.
/// RMSNorm's `[s, d]`) walks `full_rank` coordinates, so every inner operand
/// is broadcast-extended to it via [`broadcast_extend_operand`]. A plain
/// round (`consumer`'s own extents equal to `output_axes`'s smaller
/// projected shape) walks `output_axes`'s coordinates, so the inner operands
/// stay in the coordinate space they were recorded in. Either way every
/// [`Layout`] an executor reads is expressed in the SAME coordinate space
/// `consumer` itself walks, so [`crate::cpu::apply_body`] never needs to know
/// which round produced them.
pub(super) fn compose_reduce_epilogue(
    output_axes: &[u16],
    full_rank: usize,
    inner_epilogue_body: &ComposedBody,
    inner_epilogue_operands: &BoundOperands,
    consumer: &BoundOp,
    source: NodeId,
    numeric_policy: NumericPolicy,
) -> Option<(ComposedBody, BoundOperands)> {
    let BoundOpKind::Elementwise {
        body: outer_body,
        operands: outer_operands,
    } = &consumer.kind
    else {
        return None;
    };
    // Every slot naming `source`, not just the first — [`find_epilogue_source`]
    // already guarantees any repeat is the SAME projection (production SiLU
    // reads `gate` once bare, once inside `exp(-gate)`, both slots naming the
    // same source), so every one of them, not only the first, must be
    // redirected to the fold's own implicit result below. Leaving a later
    // occurrence pointed at `source` would reference a producer this fusion
    // is about to remove (`source` is folded into `absorbed`, never emitted
    // as its own `BoundOp`), silently reading a buffer that no longer exists.
    let source_indices: Vec<usize> = outer_operands
        .iter()
        .enumerate()
        .filter(|(_, (node, _, _, _))| *node == source)
        .map(|(index, _)| index)
        .collect();
    if source_indices.is_empty() {
        return None;
    }

    let mut new_operands = BoundOperands::new();
    let mut outer_remap: Vec<u16> = vec![0; outer_operands.len()];
    for (index, operand) in outer_operands.iter().enumerate() {
        if source_indices.contains(&index) {
            continue; // replaced below by the inner fold's own implicit result.
        }
        outer_remap[index] = new_operands.len() as u16;
        new_operands.push(operand.clone());
    }
    let outer_len = new_operands.len();

    let inner_remap: Vec<u16> = (0..inner_epilogue_operands.len())
        .map(|index| (outer_len + index) as u16)
        .collect();
    let walks_full_rank = consumer.extents.len() == full_rank;
    for (node, layout, gather, _) in inner_epilogue_operands {
        let inner_layout = if walks_full_rank {
            broadcast_extend_operand(layout, output_axes, full_rank)
        } else {
            layout.clone()
        };
        new_operands.push((*node, inner_layout, gather.clone(), None));
    }
    let raw_fold_slot = new_operands.len() as u16;
    let inner_step_count = inner_epilogue_body.steps.len() as u16;

    // Every BodyStep this graft produces mints through `push_canonical_step`
    // (`proxima-tensor/src/bind.rs`'s own one mint point), not a bare
    // `steps.push(BodyStep { .. })` — a remap can flip an arg from
    // `StepArg::Operand` to `StepArg::Step` (the fold's own implicit result
    // taking the place of a raw operand read), which can leave a commutative
    // step's args in non-canonical order even though both `inner_epilogue_body`
    // and `outer_body` were themselves minted canonically before this graft
    // ever saw them. No constant table survives into this post-composition
    // pass (`reduce_epilogue_fusion` runs over already-`BoundOp`-resolved
    // data, not the original `Op` program), so identity elimination never
    // fires here regardless of `numeric_policy` (an empty `values` slice
    // makes `step_arg_constant` always return `None`) — harmless, since a
    // remap only changes which slot an arg names, never introduces a new
    // literal identity value, so `push_canonical_step` always appends exactly
    // one step here and the `inner_step_count`/`outer_remap` index arithmetic
    // below still lines up with the pushed order. `numeric_policy` is still
    // threaded through (rather than hard-coding a policy here) so this call
    // site tracks whatever a future constant-aware version of this graft
    // would need, instead of silently diverging from the caller's own
    // policy.
    let constants = Constants {
        ones: &[],
        values: &[],
        numeric_policy,
    };
    let mut steps: Vec<BodyStep> = Vec::new();
    let mut absorbed: Vec<NodeId> = Vec::new();
    let mut state = ComposeState {
        steps: &mut steps,
        operands: &mut new_operands,
        absorbed: &mut absorbed,
    };
    for step in &inner_epilogue_body.steps {
        let args = step
            .args
            .iter()
            .map(|arg| match arg {
                StepArg::Operand(index) => {
                    let old = *index as usize;
                    if old == inner_epilogue_operands.len() {
                        StepArg::Operand(raw_fold_slot)
                    } else {
                        StepArg::Operand(inner_remap[old])
                    }
                }
                StepArg::Step(step_index) => StepArg::Step(*step_index),
            })
            .collect();
        push_canonical_step(&mut state, step.op, args, constants);
    }
    for step in &outer_body.steps {
        let args = step
            .args
            .iter()
            .map(|arg| match arg {
                StepArg::Operand(index) => {
                    let old = *index as usize;
                    if source_indices.contains(&old) {
                        StepArg::Step(inner_step_count - 1)
                    } else {
                        StepArg::Operand(outer_remap[old])
                    }
                }
                StepArg::Step(step_index) => StepArg::Step(*step_index + inner_step_count),
            })
            .collect();
        push_canonical_step(&mut state, step.op, args, constants);
    }
    Some((ComposedBody { steps }, new_operands))
}

/// The single choke point every [`bind`]/[`bind_with_fusion`]/
/// [`bind_without_reduce_epilogue_fusion`] route eventually calls (ROW 541,
/// `docs/discipline.md`). Binds only the ops [`live::reachable`] reaches
/// from `outputs` through operands, gather indices, and reduce `out_map`
/// indices — a program built for a wider caller (a shared spec module
/// producing both a prefill and a decode graph, say) never dispatches the
/// prefill-only tail decode's own `outputs` do not reach. Node ids stay
/// exactly [`program`]'s own positions: an unreachable position is skipped
/// via [`BoundOpBuilder::skip`], never renumbered, since every backward
/// reference elsewhere in the program is a raw index into this same slice.
/// [`bind_plain_with_fusion`] at fusion enabled -- the plain elementwise/reduce
/// chain every caller that wants no cached-attention splice binds, and the
/// reference shape the fusion passes' own tests compare against.
///
/// NOT the choke point every `bind` route passes through any more:
/// [`bind_plain_with_fusion_packed`] is, because it is the one that carries the
/// caller's packed-leaf set (ROW 431's materialization depends on it). This
/// wrapper keeps the plain call sites and their tests reading the same name.
//
// Only reference tests request the plain chain.
#[cfg(test)]
pub(super) fn bind_plain(
    program: &[Op],
    shapes: &Shapes,
    outputs: &[NodeId],
    numeric_policy: NumericPolicy,
) -> Result<Vec<BoundOp>, TensorError> {
    bind_plain_with_fusion(program, shapes, outputs, numeric_policy, true)
}

pub(super) fn bind_plain_with_fusion(
    program: &[Op],
    shapes: &Shapes,
    outputs: &[NodeId],
    numeric_policy: NumericPolicy,
    allow_fusion: bool,
) -> Result<Vec<BoundOp>, TensorError> {
    bind_plain_with_fusion_packed(
        program,
        shapes,
        outputs,
        numeric_policy,
        allow_fusion,
        &LeafFormats::none(),
    )
}

/// [`bind_plain_with_fusion`] carrying the caller's [`BoundOpBuilder::leaf_formats`]
/// -- the set of `Op::Input` leaves this caller binds as packed blocks.
pub(super) fn bind_plain_with_fusion_packed(
    program: &[Op],
    shapes: &Shapes,
    outputs: &[NodeId],
    numeric_policy: NumericPolicy,
    allow_fusion: bool,
    leaf_formats: &LeafFormats,
) -> Result<Vec<BoundOp>, TensorError> {
    let retires = live::annotate(program, outputs);
    let reachable = live::reachable_mask(program, outputs);
    let building = BoundOpBuilder::new(retires, numeric_policy)
        .with_fusion(allow_fusion)
        .with_leaf_formats(leaf_formats.clone());
    let mut built = Vec::new();
    let mut ready = ReadyBatch::new();
    for (expr, needed) in program.iter().zip(reachable) {
        if needed {
            building.push_into(expr, shapes, &mut ready)?;
            built.append(&mut ready);
        } else {
            building.skip();
        }
    }
    built.extend(building.finish(shapes)?);
    Ok(built)
}

/// Every `program` position holding an [`Op::Input`] — the block-input node
/// order [`bind`]'s own caller binds real data against. Backend-neutral (a
/// pure scan over `&[Op]`), so any executor consuming this module's
/// [`BoundOp`]s reads the SAME node order [`crate::cpu`]'s own evaluators do
/// rather than re-deriving it — before this function was `pub`, `cpu.rs` and
/// `omega/src/metal.rs` each carried a byte-identical private copy (the
/// exact "second, parallel emitter" [`BoundOp::dtype`]'s own doc says this
/// module exists to avoid).
#[must_use]
pub fn block_node_ids(program: &[Op]) -> Vec<NodeId> {
    iter_block_node_ids(program).collect()
}

/// Stream input IDs in ascending program order. Plans retaining the
/// result of [`block_node_ids`] can binary-search it without a side table.
pub fn iter_block_node_ids(program: &[Op]) -> impl DoubleEndedIterator<Item = NodeId> + '_ {
    program
        .iter()
        .enumerate()
        .filter(|(_, expr)| matches!(expr, Op::Input { .. }))
        .map(|(position, _)| NodeId(position as u32))
}

/// Every node referenced as a gather's `indices` anywhere in `program` — the
/// one class of non-float32 node a float-only executor's own dtype gate must
/// exempt (an index value is an exact integer carried in a float buffer, per
/// [`crate::map::IndexMap::Computed`]'s own doc). Same reuse argument as
/// [`block_node_ids`]: this was a byte-identical private copy in both
/// `cpu.rs` and `omega/src/metal.rs`.
#[must_use]
pub fn index_node_ids(program: &[Op]) -> BTreeSet<NodeId> {
    let mut nodes = BTreeSet::new();
    for expr in program {
        match expr {
            Op::Input { .. } | Op::Iota { .. } | Op::Constant { .. } => {}
            Op::Elementwise { operands, .. } => {
                for (_, map) in operands {
                    push_indices_node(map, &mut nodes);
                }
            }
            Op::Reduce(reduce) => {
                push_indices_node(&reduce.in_map, &mut nodes);
                push_indices_node(&reduce.out_map, &mut nodes);
            }
        }
    }
    nodes
}

/// `pub(crate)`, not private: [`crate::cpu`]'s own `referenced_node_ids`
/// walks the identical `Elementwise`/`Reduce` operand-map shape as
/// [`index_node_ids`] above, over a different node set, so it shares this
/// helper rather than carrying a third copy.
pub(crate) fn push_indices_node(map: &IndexMap, nodes: &mut BTreeSet<NodeId>) {
    if let IndexMap::Computed { indices, .. } = map {
        nodes.insert(*indices);
    }
}

fn data_operand_edges(program: &[Op]) -> Vec<(NodeId, NodeId)> {
    let mut edges = Vec::new();
    for (position, expr) in program.iter().enumerate() {
        let reader = NodeId(position as u32);
        match expr {
            Op::Elementwise { operands, .. } => {
                edges.extend(operands.iter().map(|(operand, _)| (reader, *operand)));
            }
            Op::Reduce(fold) => edges.push((reader, fold.operand)),
            Op::Input { .. } | Op::Iota { .. } | Op::Constant { .. } => {}
        }
    }
    edges
}

/// The gather's index subgraph: every [`index_node_ids`] node plus the
/// operands its elementwise nodes read transitively (a negative-index wrap's
/// compare, add and select over an index input), minus any node some node
/// outside the subgraph also reads as data. A non-float32 input outside this
/// set feeds ordinary arithmetic and stays rejected by a float-only executor's dtype gate.
#[must_use]
pub fn index_subgraph_ids(program: &[Op]) -> BTreeSet<NodeId> {
    let edges = data_operand_edges(program);
    let mut members = index_node_ids(program);
    grow_through_elementwise(program, &edges, &mut members);
    prune_escaping(&edges, &mut members);
    members
}

fn grow_through_elementwise(
    program: &[Op],
    edges: &[(NodeId, NodeId)],
    members: &mut BTreeSet<NodeId>,
) {
    loop {
        let grown: Vec<NodeId> = edges
            .iter()
            .filter(|(reader, operand)| {
                members.contains(reader)
                    && !members.contains(operand)
                    && matches!(program.get(reader.0 as usize), Some(Op::Elementwise { .. }))
            })
            .map(|(_, operand)| *operand)
            .collect();
        if grown.is_empty() {
            return;
        }
        members.extend(grown);
    }
}

fn prune_escaping(edges: &[(NodeId, NodeId)], members: &mut BTreeSet<NodeId>) {
    loop {
        let escaping: Vec<NodeId> = edges
            .iter()
            .filter(|(reader, operand)| !members.contains(reader) && members.contains(operand))
            .map(|(_, operand)| *operand)
            .collect();
        if escaping.is_empty() {
            return;
        }
        for operand in escaping {
            members.remove(&operand);
        }
    }
}
/// Per-node retire sets over the *emitted* (post-fusion) node sequence:
/// `result[p]` is every node whose last read is `resolved[p]`. Distinct from
/// [`live::annotate`], which computes liveness over the PROGRAM's own
/// timeline before fusion has decided which zips never materialize at all —
/// this one runs after [`bind`], over [`BoundOp::operands`] directly, so it
/// sees the fused shape an executor actually walks. Same reuse argument as
/// [`block_node_ids`]/[`index_node_ids`]: `cpu.rs`'s private `node_retirement`
/// and `omega/src/metal.rs`'s private `bound_op_retirement` were the
/// identical computation under two names.
/// The one read-source walk both [`node_retirement`] and [`node_last_reader`]
/// need, so the two never drift into "identical computation under two names"
/// (the exact defect this module's own doc says it exists to end).
pub(super) fn walk_last_reads<F: FnMut(NodeId, usize)>(resolved: &[BoundOp], mut record: F) {
    for (position, node) in resolved.iter().enumerate() {
        op_read_nodes(node, |read| record(read, position));
    }
}

/// Every node one op reads: operand sources, gather and scatter indices, and
/// every `RoundBatchedReduce` route. The one read set `walk_last_reads` (so
/// retirement) and a dependency graph over `resolved` both consume.
pub fn op_read_nodes<F: FnMut(NodeId)>(node: &BoundOp, mut record: F) {
    for (source, _, gather, _) in node.all_read_sources() {
        record(*source);
        if let Some(gather_access) = gather {
            record(gather_access.indices);
        }
    }
    if let BoundOpKind::Reduce {
        out_scatter: Some(lookup),
        ..
    } = &node.kind
    {
        record(lookup.indices);
    }
    // `round_routes[0]` is already the SAME `NodeId` `all_read_sources`
    // just recorded (it is `operands`'s own gather `Lookup::indices` for
    // round 0), so re-recording it here is a harmless duplicate insert.
    // `round_routes[1..]` are NOT reachable through `operands` at all --
    // a `RoundBatchedReduce` carries only round 0's own operand Lookup,
    // per [`BoundOpKind::RoundBatchedReduce::round_routes`]'s own doc --
    // so without this, a round-1..k route's own producer chain (and, on
    // a real MoE graph, everything upstream of it) is invisible to this
    // walk and gets retired before this op ever reads it.
    if let BoundOpKind::RoundBatchedReduce { round_routes, .. } = &node.kind {
        for route in round_routes {
            record(*route);
        }
    }
}

/// Output nodes an op writes besides its own `bound.node`, each with its
/// element count: the dispatch writes them through extra buffer bindings that
/// `bindings` does not name, so the arena gives each a dedicated slot and
/// `encode_op` falls back to a fresh allocation only when the caller did not
/// resolve them.
pub fn extra_output_nodes(bound: &BoundOp) -> impl Iterator<Item = (NodeId, usize)> + '_ {
    let token_count = bound.extents.iter().product::<u64>() as usize;
    let softmax = match &bound.kind {
        BoundOpKind::CachedSoftmaxWeights {
            cached_weight_sum,
            new_weight_sum,
            new_attended,
            attention_rows,
            head_dim,
            ..
        } => Some([
            (*cached_weight_sum, *attention_rows as usize),
            (*new_weight_sum, *attention_rows as usize),
            (*new_attended, (*attention_rows * *head_dim) as usize),
        ]),
        _ => None,
    };
    let twin = match &bound.kind {
        BoundOpKind::ElementwiseTwin { twin_node, .. } => Some((*twin_node, bound.output_len())),
        _ => None,
    };
    bound
        .kind
        .moe_topk_extra_outputs_iter(token_count)
        .chain(softmax.into_iter().flatten())
        .chain(twin)
}

#[must_use]
pub fn node_retirement(resolved: &[BoundOp], outputs: &[NodeId]) -> Vec<Vec<NodeId>> {
    let outputs: BTreeSet<NodeId> = outputs.iter().copied().collect();
    let mut last_use: BTreeMap<NodeId, usize> = BTreeMap::new();
    walk_last_reads(resolved, |node, position| {
        last_use.insert(node, position);
    });

    let mut retires = vec![Vec::new(); resolved.len()];
    for (node, position) in last_use {
        if !outputs.contains(&node) {
            #[cfg(feature = "instrument")]
            debug!(
                node = node.0,
                kind = "node_retirement",
                decision = "retired",
                into = resolved[position].node.0,
                "node retired -- last consumer read it at this resolved position"
            );
            retires[position].push(node);
        }
    }
    retires
}

/// Dense node -> last-reader-position table over the same emitted sequence
/// [`node_retirement`] walks, indexed by `NodeId.0`, `u32::MAX` where a node
/// is never read. An executor's per-op retirement decision is then a single
/// array read (`last_reader[node] == position`) instead of a scan over
/// remaining ops or the current op's own operand list — see
/// `omega/src/metal.rs`'s `execute_plan_inner` for the consumer this replaced
/// a per-op `iter().any()` forward scan in.
#[must_use]
pub fn node_last_reader(resolved: &[BoundOp], node_count: usize) -> Vec<u32> {
    let mut last_reader = vec![u32::MAX; node_count];
    walk_last_reads(resolved, |node, position| {
        last_reader[node.0 as usize] = position as u32;
    });
    last_reader
}

#[cfg(feature = "cached-attention-streaming")]
fn needs_attention_discovery_bind(policy: NumericPolicy, executes: &Executes) -> bool {
    executes.forms.contains(Form::CachedSoftmaxWeights) && !split_decode_admitted(policy)
}

#[cfg(all(test, feature = "cached-attention-streaming"))]
#[test]
fn only_reachable_softmax_weights_require_a_discovery_bind() {
    let both = Executes::CPU.with(Form::CachedSoftmaxWeights);
    let without = both.without(Form::CachedSoftmaxWeights);
    assert!(needs_attention_discovery_bind(NumericPolicy::bit_exact(), &both));
    assert!(!needs_attention_discovery_bind(NumericPolicy::bit_exact(), &without));
    assert!(!needs_attention_discovery_bind(NumericPolicy::llama_relaxed(), &both));
    assert!(!needs_attention_discovery_bind(NumericPolicy::llama_relaxed(), &without));
}
