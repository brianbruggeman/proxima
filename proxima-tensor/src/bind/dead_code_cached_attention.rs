use super::*;
#[cfg(feature = "cached-attention-streaming")]
use crate::op::Extent;

/// Rewrites a packed matmul weight operand's [`Layout`] from `layout_of`'s
/// default -- row-major over the operand's own DECLARED axis order -- to the
/// layout its packed bytes actually have on disk.
///
/// `layout_of` has no way to get this right on its own: it sees only the
/// operand's declared shape, the axis order every OTHER consumer of that
/// node agrees the buffer is stored in. For a plain `f32` operand that
/// agreement is real, because the buffer was transposed at bind time to
/// match it (`proxima-model-interop::bind_matmul_weight`'s `F32` fallback,
/// `transpose_out_in_to_in_out`). A packed `Q4_K`/`Q5_K`/`Q6_K` weight is the
/// one case that cannot be transposed to match: a k-quant super-block spans
/// 256 contiguous elements of the contraction axis, so transposing it would
/// mean dequantizing first -- defeating the entire reason to keep it packed.
/// So its declared shape and its physical bytes disagree, and the `Layout`
/// must be rebuilt to describe the bytes, not the declaration.
///
/// GGUF's own on-disk convention for any 2-D weight is `[out_dim, in_dim]`
/// row-major (`out_dim` rows, each a contiguous run of `in_dim` elements) --
/// true of a packed operand regardless of how many logical axes either side
/// is split into on the consuming einsum (`wq`'s `heads`/`head_dim` split is
/// still one flat `embedding x (heads*head_dim)` buffer underneath).
/// `output_axes` on a bound reduce already names which of `extents`'s
/// iteration axes are the "out" side; the complement is "in". Within each
/// side, axes nest in the order the declared layout strides them -- only
/// which side sits inside (contiguous) and which sits outside flips.
///
/// A formatted operand a `Reduce` reads directly is rewritten in place. A
/// formatted operand read by an `Elementwise` that a `Reduce` consumes
/// (directly or through a chain of `Elementwise` producers) takes its roles
/// from that `Reduce`: each producer axis is matched to the consumer axis with
/// the same extent whose [`Layout`] stride equals the producer's own
/// row-major stride, and the producer axes whose match is a consumer output
/// axis are the producer's output axes. A producer axis of extent above one
/// that matches no consumer axis, or matches axes that disagree on being an
/// output axis, has no derivable role and is refused.
///
/// A no-op for any operand that carries no format and for any `BoundOp` that
/// is neither a `Reduce` nor an `Elementwise` feeding one.
///
/// # Errors
/// [`TensorError::NotLowerable`] naming the producer node whose axis roles
/// cannot be derived.
#[must_use = "a refusal means a packed operand keeps its declared layout"]
pub fn correct_packed_matmul_layouts(resolved: &mut [BoundOp]) -> Result<(), TensorError> {
    let positions: BTreeMap<NodeId, usize> = resolved
        .iter()
        .enumerate()
        .map(|(position, bound)| (bound.node, position))
        .collect();
    for position in 0..resolved.len() {
        let extents = resolved[position].extents.clone();
        let BoundOpKind::Reduce {
            operands,
            output_axes,
            ..
        } = &mut resolved[position].kind
        else {
            continue;
        };
        let output_axes = output_axes.clone();
        let mut producers = Vec::new();
        for (producer, layout, lookup, format) in operands.iter_mut() {
            if format.is_some() {
                *layout = native_packed_layout(&extents, output_axes.as_slice(), layout);
            } else if lookup.is_none() {
                producers.push((*producer, layout.clone()));
            }
        }
        for (producer, layout) in producers {
            address_producer(
                resolved,
                &positions,
                producer,
                (extents.as_slice(), output_axes.as_slice()),
                &layout,
            )?;
        }
    }
    Ok(())
}

fn reads_packed_leaf(
    resolved: &[BoundOp],
    positions: &BTreeMap<NodeId, usize>,
    node: NodeId,
) -> bool {
    let Some(&position) = positions.get(&node) else {
        return false;
    };
    let BoundOpKind::Elementwise { operands, .. } = &resolved[position].kind else {
        return false;
    };
    operands.iter().any(|(source, _, lookup, format)| {
        lookup.is_none() && (format.is_some() || reads_packed_leaf(resolved, positions, *source))
    })
}

fn address_producer(
    resolved: &mut [BoundOp],
    positions: &BTreeMap<NodeId, usize>,
    producer: NodeId,
    consumer: (&[u64], &[u16]),
    layout: &Layout,
) -> Result<(), TensorError> {
    let Some(&position) = positions.get(&producer) else {
        return Ok(());
    };
    if !reads_packed_leaf(resolved, positions, producer) {
        return Ok(());
    }
    let extents = resolved[position].extents.clone();
    let output_axes = producer_output_axes(producer, &extents, consumer, layout)?;
    let BoundOpKind::Elementwise { operands, .. } = &mut resolved[position].kind else {
        return Ok(());
    };
    let mut sources = Vec::new();
    for (source, source_layout, lookup, format) in operands.iter_mut() {
        if lookup.is_some() {
            continue;
        }
        if format.is_some() {
            *source_layout = native_packed_layout(&extents, &output_axes, source_layout);
        } else {
            sources.push((*source, source_layout.clone()));
        }
    }
    for (source, source_layout) in sources {
        address_producer(
            resolved,
            positions,
            source,
            (extents.as_slice(), output_axes.as_slice()),
            &source_layout,
        )?;
    }
    Ok(())
}

fn producer_output_axes(
    producer: NodeId,
    extents: &[u64],
    consumer: (&[u64], &[u16]),
    layout: &Layout,
) -> Result<Vec<u16>, TensorError> {
    let (consumer_extents, consumer_output) = consumer;
    let refuse = |reason: &'static str| TensorError::NotLowerable {
        node: producer,
        reason,
    };
    let mut output_axes = Vec::new();
    for (axis, (extent, stride)) in extents.iter().zip(row_major_strides(extents)).enumerate() {
        if *extent <= 1 {
            continue;
        }
        let mut roles = (0..consumer_extents.len() as u16)
            .filter(|matched| {
                consumer_extents[*matched as usize] == *extent && layout.stride(*matched) == stride
            })
            .map(|matched| consumer_output.contains(&matched));
        let first = roles
            .next()
            .ok_or_else(|| refuse("packed operand axis matches no axis of its consuming reduce"))?;
        if roles.any(|role| role != first) {
            return Err(refuse(
                "packed operand axis matches both an output and a reduction axis of its consuming reduce",
            ));
        }
        if first {
            output_axes.push(axis as u16);
        }
    }
    Ok(output_axes)
}

/// The stride computation [`correct_packed_matmul_layouts`] applies per
/// operand: `extents`/`output_axes` come from the containing `Reduce`, and
/// `declared` is `layout_of`'s original (wrong-for-packed) `Layout`, read
/// only for its `base` and for which axes it left at stride 0 (a batch axis
/// this operand broadcasts across, e.g. sequence position -- must stay
/// broadcast rather than gain a stride from this reconstruction).
pub(super) fn native_packed_layout(
    extents: &[u64],
    output_axes: &[u16],
    declared: &Layout,
) -> Layout {
    let rank = extents.len();
    let mut strides = SmallVec::<[i64; MAX_INLINE_RANK]>::from_elem(0, rank);
    let broadcasts = |axis: u16| declared.stride(axis) == 0;

    let outermost_first = |mut axes: Vec<u16>| {
        axes.sort_by_key(|&axis| core::cmp::Reverse(declared.stride(axis)));
        axes
    };
    let reduction_axes = outermost_first(
        (0..rank as u16)
            .filter(|axis| !output_axes.contains(axis) && !broadcasts(*axis))
            .collect(),
    );
    let row_axes = outermost_first(
        output_axes
            .iter()
            .copied()
            .filter(|axis| !broadcasts(*axis))
            .collect(),
    );

    // the reduction ("in") axes: innermost group, nested in the order the declared layout
    // strides them (a checkpoint may nest them differently from the iteration order, as
    // `ssm_out`'s head axes do), the LAST one contiguous. An axis the operand never varies
    // along (a sequence batch, or the selected-expert axis of a gathered fold, whose expert
    // comes from the route) holds no bytes of the weight, so it widens no row.
    let mut in_dim = 1i64;
    for axis in reduction_axes.iter().rev() {
        strides[*axis as usize] = in_dim;
        in_dim *= extents[*axis as usize] as i64;
    }

    // the output axes: outermost group, scaled by the whole reduction group's flat width
    // since it sits inside them.
    let mut accumulator = in_dim;
    for axis in row_axes.iter().rev() {
        strides[*axis as usize] = accumulator;
        accumulator *= extents[*axis as usize] as i64;
    }

    Layout {
        base: declared.base,
        strides,
    }
}

/// Every node `computed` physically reads, each once: operands, epilogue
/// operands, gather index nodes, and a reduce's scatter index node.
pub(crate) fn read_nodes(computed: &BoundOp) -> BTreeSet<NodeId> {
    let mut reads = BTreeSet::new();
    for (operand, _layout, lookup, _) in computed.all_read_sources() {
        reads.insert(*operand);
        if let Some(lookup) = lookup {
            reads.insert(lookup.indices);
        }
    }
    if let BoundOpKind::Reduce {
        out_scatter: Some(lookup),
        ..
    } = &computed.kind
    {
        reads.insert(lookup.indices);
    }
    reads
}

/// Every `resolved` node nothing live reads and `effective_outputs` does not
/// name — dead weight [`bind`]'s own fusion can leave behind
/// (`eliminate_identity_multiply` dropping a [`BoundOpKind::Constant`] from a
/// fused body once its last reader absorbed it is one source; a fused-away
/// [`BoundOpKind::Elementwise`] chain is another; the `key_index`/`query_index`
/// iotas of a `causal_mask_merged` whose mask a fused cached-attention op
/// absorbed are a third).
///
/// The set is transitive: a node whose only readers are themselves dead is
/// dead too, so one call removes a whole orphaned chain (the absorbed mask's
/// iota is read only by mask ops that are themselves unread). Computed by
/// retiring readers, one pass: count each node's distinct readers, seed the
/// worklist with the unread non-outputs, and each removal decrements the
/// counts of what that node read.
///
/// [`crate::cpu::StaticArena`] computes this same set to build its own
/// execution-time skip list — see that type's own `dead` field doc — which
/// hides a real cost from every OTHER backend: a driver with no persistent
/// arena (every GPU backend today) has no skip list to consult, so it
/// dispatches a kernel for a node this function would already tell it nobody
/// reads.
#[must_use]
pub fn dead_resolved_nodes(resolved: &[BoundOp], effective_outputs: &[NodeId]) -> BTreeSet<NodeId> {
    let outputs: BTreeSet<NodeId> = effective_outputs.iter().copied().collect();
    let reads: Vec<BTreeSet<NodeId>> = resolved.iter().map(read_nodes).collect();
    let produced: Vec<Vec<NodeId>> = resolved.iter().map(output_nodes).collect();
    let mut readers: BTreeMap<NodeId, usize> = BTreeMap::new();
    for node in reads.iter().flatten() {
        *readers.entry(*node).or_insert(0) += 1;
    }
    let mut owners: BTreeMap<NodeId, Vec<usize>> = BTreeMap::new();
    for (position, nodes) in produced.iter().enumerate() {
        for node in nodes {
            owners.entry(*node).or_default().push(position);
        }
    }
    let is_dead = |position: usize, readers: &BTreeMap<NodeId, usize>| {
        produced[position]
            .iter()
            .all(|node| !outputs.contains(node) && readers.get(node).copied().unwrap_or(0) == 0)
    };
    let mut queued: Vec<bool> = (0..resolved.len())
        .map(|position| is_dead(position, &readers))
        .collect();
    let mut pending: Vec<usize> = (0..resolved.len())
        .filter(|position| queued[*position])
        .collect();
    let mut dead = BTreeSet::new();
    while let Some(position) = pending.pop() {
        dead.insert(resolved[position].node);
        for read in &reads[position] {
            if let Some(count) = readers.get_mut(read) {
                *count -= 1;
            }
            for owner in owners.get(read).into_iter().flatten().copied() {
                if !queued[owner] && is_dead(owner, &readers) {
                    queued[owner] = true;
                    pending.push(owner);
                }
            }
        }
    }
    #[cfg(feature = "instrument")]
    for node in &dead {
        debug!(
            node = node.0,
            kind = "dead_resolved_node",
            decision = "dead",
            "resolved node has zero consumers and is not a requested output"
        );
    }
    dead
}

/// Every node `computed` writes: its own, plus the extra outputs of the kinds
/// that write more than one. An op is live while any of them is read or
/// requested, so a consumer that reads only an extra output (the stacked
/// route and weight pair of a fused top-k, whose primary route nothing reads)
/// keeps the op that writes it.
fn output_nodes(computed: &BoundOp) -> Vec<NodeId> {
    let mut nodes = vec![computed.node];
    match &computed.kind {
        BoundOpKind::MoeTopK { .. } => {
            nodes.extend(
                computed
                    .kind
                    .moe_topk_extra_outputs_iter(0)
                    .map(|(node, _)| node),
            );
        }
        BoundOpKind::CachedSoftmaxWeights {
            cached_weight_sum,
            new_weight_sum,
            new_attended,
            ..
        } => nodes.extend([*cached_weight_sum, *new_weight_sum, *new_attended]),
        BoundOpKind::GatedDeltaNet { state_out, .. } => nodes.push(*state_out),
        BoundOpKind::RoundBatchedReduce { round_outputs, .. } => {
            nodes.extend(round_outputs.iter().skip(1).copied());
        }
        BoundOpKind::ElementwiseTwin { twin_node, .. } => nodes.push(*twin_node),
        _ => {}
    }
    nodes
}

/// Drops every [`dead_resolved_nodes`] entry from `resolved` — the one
/// GPU-facing counterpart [`crate::cpu::StaticArena`]'s own skip-at-execution
/// trick has no analogue for. A stateless driver (Metal/CUDA/wgpu today) has
/// no persistent arena to skip a slot inside between calls, so the only way
/// to avoid dispatching a dead node's kernel is to never hand it to the
/// driver's own dispatch list at all. A no-op (identity on `resolved`,
/// zero-cost when nothing is dead) unless [`dead_resolved_nodes`] finds
/// something to drop.
#[must_use]
pub fn prune_dead(resolved: Vec<BoundOp>, effective_outputs: &[NodeId]) -> Vec<BoundOp> {
    let dead = dead_resolved_nodes(&resolved, effective_outputs);
    if dead.is_empty() {
        return resolved;
    }
    resolved
        .into_iter()
        .filter(|computed| !dead.contains(&computed.node))
        .collect()
}

#[cfg(feature = "cached-attention-streaming")]
pub(super) fn elementwise_operands(
    program: &[Op],
    node: NodeId,
    body: ScalarOp,
) -> Option<&[(NodeId, IndexMap)]> {
    match program.get(node.0 as usize)? {
        Op::Elementwise {
            body: actual_body,
            operands,
            ..
        } if *actual_body == body => Some(operands),
        _ => None,
    }
}

#[cfg(feature = "cached-attention-streaming")]
pub(super) fn binary_elementwise(
    program: &[Op],
    node: NodeId,
    body: ScalarOp,
) -> Option<[NodeId; 2]> {
    let operands = elementwise_operands(program, node, body)?;
    let [(left, _), (right, _)] = operands else {
        return None;
    };
    Some([*left, *right])
}

#[cfg(feature = "cached-attention-streaming")]
pub(super) fn unary_elementwise(program: &[Op], node: NodeId, body: ScalarOp) -> Option<NodeId> {
    let operands = elementwise_operands(program, node, body)?;
    let [(source, _)] = operands else {
        return None;
    };
    Some(*source)
}

#[cfg(feature = "cached-attention-streaming")]
pub(super) fn reduced_source(
    program: &[Op],
    node: NodeId,
    body: ScalarOp,
    init: ReduceInit,
) -> Option<NodeId> {
    match program.get(node.0 as usize)? {
        Op::Reduce(reduce)
            if reduce.body == body && reduce.init == init && reduce.keep == Keep::Reduce =>
        {
            Some(reduce.operand)
        }
        _ => None,
    }
}

#[cfg(feature = "cached-attention-streaming")]
pub(super) fn constant_value(program: &[Op], node: NodeId) -> Option<f32> {
    match program.get(node.0 as usize)? {
        Op::Constant { value, .. } => Some(*value),
        _ => None,
    }
}

/// The real [`Layout`] `reader`'s own resolved operand list already carries
/// for `source` — a plain lookup, never reconstructed by hand. Candidate B's
/// integration (`R9/PROGRESS.md`'s own "Candidate B" sections) uses this to
/// copy a materialized node's read-side addressing VERBATIM from whichever
/// still-standing resolved consumer already reads it correctly, rather than
/// re-deriving a stride convention that risks disagreeing with the real one
/// (the mistake this same module's own CPU evaluator caught last slice: a
/// naive row-major guess for `cached_scores` had the key/row axes swapped
/// relative to the real R9 dump).
#[cfg(feature = "cached-attention-streaming")]
pub(super) fn find_operand_layout(reader: &BoundOp, source: NodeId) -> Option<Layout> {
    reader
        .operands()
        .iter()
        .find(|(node, _, _, _)| *node == source)
        .map(|(_, layout, _, _)| layout.clone())
}

/// [`find_operand_layout`]'s own reader's [`Layout`] for `source`, collapsed
/// from `reader`'s full iteration-space rank down to exactly `wanted_axes`
/// — one output axis per entry, in STRUCTURAL POSITION order (never by
/// matching a SIZE, which risks picking the wrong axis whenever two axes
/// coincide numerically — `cached_key_rows == attention_rows` is a real
/// collision this fusion hit on a small synthetic fixture's own later
/// decode step, caught by `two_range_cached_gemma4_all_positions_one_shot_
/// matches_incremental_single_position_decode`) — reads the REAL stride
/// recorded at each named axis (never assumed dense, since a broadcast axis
/// legitimately carries stride `0` — the exact shape
/// [`BoundOpKind::CachedSoftmaxWeights`]'s own `new_value` operand needs
/// whenever `query_groups > 1`: V has no per-group copy, so `reader`'s own
/// recorded stride at the attention-row axis is genuinely `0`, not
/// `head_dim`). Every node in this family (`139`/`142`/`146`/`149`/`151`/
/// `152`/`154`/`156`/`157`/`158`/`162`/`164` in the design's own numbering)
/// shares ONE fixed axis convention (`build_reduce_op`'s own consistent
/// ordering): `[batch, cached_key_rows_or_1, new_key_rows_or_1, attention_
/// rows, head_dim_or_pair_dim]` — axis 1 is always the key axis, axis 3 is
/// always the attention-row axis, axis 4 (when present) is always head_dim,
/// regardless of their runtime SIZES. Returns `None` if `source` is not one
/// of `reader`'s own operands, or if a wanted axis does not exist at
/// `reader`'s own rank (a shape this fusion was never meant to admit —
/// declined by the caller, not guessed).
#[cfg(feature = "cached-attention-streaming")]
pub(super) fn collapsed_operand_layout(
    reader: &BoundOp,
    source: NodeId,
    wanted_axes: &[u16],
) -> Option<Layout> {
    let full = find_operand_layout(reader, source)?;
    if wanted_axes
        .iter()
        .any(|&axis| axis as usize >= reader.extents.len())
    {
        return None;
    }
    let strides = wanted_axes.iter().map(|&axis| full.stride(axis)).collect();
    Some(Layout {
        base: full.base,
        strides,
    })
}

/// The axes of the unfused chain's iteration space that the three
/// [`BoundOpKind::CachedSoftmaxWeights`] operand layouts are collapsed to, as
/// `(cached_scores, new_scores, new_value)`, for `query_rows` new query rows.
/// The chain's axes are `[query row, cached key, kv head, group, head_dim]`
/// for the cached scores (`stug`) and `[query row, new key, kv head, group,
/// head_dim]` for the new scores and value (`swug`/`swugd`): axis 0 is the
/// query row, axis 1 the key, axis 3 the group, axis 4 the head dim. One
/// query row has extent-1 row and new-key axes, which the layouts drop, so
/// the K=1 collapse is `[key, row]` / `[row]` / `[row, dim]`; K rows keep both
/// axes, `[row, key, group]` / `[row, new key, group]` / `[new key, group,
/// dim]`. Axis 2 (the kv head) is not collapsed in, as at K=1: the row is
/// addressed by the group stride alone, which is exact for the one-kv-head
/// shape the E2B checkpoint binds.
#[cfg(feature = "cached-attention-streaming")]
pub(super) const fn softmax_weights_axes(
    query_rows: u64,
) -> (&'static [u16], &'static [u16], &'static [u16]) {
    if query_rows == 1 {
        (&[1, 3], &[3], &[3, 4])
    } else {
        (&[0, 1, 3], &[0, 1, 3], &[1, 3, 4])
    }
}

#[cfg(feature = "cached-attention-streaming")]
pub(super) fn decode_rotary_terms(
    program: &[Op],
    terms: [NodeId; 2],
) -> Option<(NodeId, NodeId, NodeId, NodeId)> {
    let even_product = reduced_source(program, terms[0], ScalarOp::Add, ReduceInit::Zero)?;
    let odd_product = reduced_source(program, terms[1], ScalarOp::Add, ReduceInit::Zero)?;
    let even_operands = binary_elementwise(program, even_product, ScalarOp::Multiply)?;
    let odd_operands = binary_elementwise(program, odd_product, ScalarOp::Multiply)?;
    Some((
        even_operands[0],
        odd_operands[0],
        even_operands[1],
        odd_operands[1],
    ))
}

/// One un-rotated pass-plane term (the recurrent-interval family's `score_cached_pass`/
/// `score_new_pass`, `spec.rs:4910-4927,5035-5049`): a bare
/// `reduced(query_pass_grouped * key_pass)`, no even/odd split because the
/// pass plane is never rotated. Returns `(query_pass_grouped, key_pass)`.
#[cfg(feature = "cached-attention-streaming")]
pub(super) fn decode_pass_term(program: &[Op], node: NodeId) -> Option<(NodeId, NodeId)> {
    let pass_product = reduced_source(program, node, ScalarOp::Add, ReduceInit::Zero)?;
    let pass_operands = binary_elementwise(program, pass_product, ScalarOp::Multiply)?;
    Some((pass_operands[0], pass_operands[1]))
}

/// `score = Multiply(Add(rotary_sum, pass_sum), scale)` when a partial-rotary
/// pass plane is present (the recurrent-interval family's chain, `spec.rs`'s own `score_cached`/
/// `score_new`), `score = Multiply(Add(even, odd), scale)` otherwise (every
/// other caller today, `rotary_dim == head_dim`). Both shapes share the outer
/// `Multiply`-by-`scale`; only the sum operand's own shape differs, so this
/// tries the nested three-term interpretation first and falls back to the
/// flat two-term one. Returns
/// `(query_even_grouped, query_odd_grouped, key_even, key_odd, pass)`, where
/// `pass` is `Some((query_pass_grouped, key_pass))` only for the nested shape.
#[cfg(feature = "cached-attention-streaming")]
pub(super) fn attention_score_sources(
    program: &[Op],
    score: NodeId,
    scale: NodeId,
) -> Option<AttentionScoreSources> {
    let scaled = binary_elementwise(program, score, ScalarOp::Multiply)?;
    if constant_value(program, scaled[1]) != constant_value(program, scale)
        || constant_value(program, scaled[1]).is_none()
    {
        return None;
    }
    let outer = binary_elementwise(program, scaled[0], ScalarOp::Add)?;
    if let Some(rotary_terms) = binary_elementwise(program, outer[0], ScalarOp::Add)
        && let Some(rotary) = decode_rotary_terms(program, rotary_terms)
        && let Some(pass) = decode_pass_term(program, outer[1])
    {
        return Some((rotary.0, rotary.1, rotary.2, rotary.3, Some(pass)));
    }
    let rotary = decode_rotary_terms(program, outer)?;
    Some((rotary.0, rotary.1, rotary.2, rotary.3, None))
}

/// The even and odd score terms (the two `Reduce` nodes `decode_rotary_terms` reads) under
/// `score`, in the same order [`attention_score_sources`] reports its even and odd sources.
#[cfg(feature = "cached-attention-streaming")]
pub(super) fn rotary_term_nodes(program: &[Op], score: NodeId) -> Option<[NodeId; 2]> {
    let scaled = binary_elementwise(program, score, ScalarOp::Multiply)?;
    let outer = binary_elementwise(program, scaled[0], ScalarOp::Add)?;
    if let Some(rotary_terms) = binary_elementwise(program, outer[0], ScalarOp::Add)
        && decode_rotary_terms(program, rotary_terms).is_some()
        && decode_pass_term(program, outer[1]).is_some()
    {
        return Some(rotary_terms);
    }
    decode_rotary_terms(program, outer)?;
    Some(outer)
}

/// The operand entry `source` has in the resolved op that computes one score `term` (the reduce,
/// or the multiply a fusion folded into it). A key read through two halves of one node has a
/// different layout per half, so a slot's layout is taken from its own term, never node-keyed.
#[cfg(feature = "cached-attention-streaming")]
pub(super) fn term_operand<'a>(
    resolved: &'a [BoundOp],
    program: &[Op],
    term: NodeId,
    source: NodeId,
) -> Option<&'a BoundOperand> {
    let product = reduced_source(program, term, ScalarOp::Add, ReduceInit::Zero);
    resolved
        .iter()
        .filter(|bound| bound.node == term || Some(bound.node) == product)
        .find_map(|bound| bound.operands().iter().find(|operand| operand.0 == source))
}

/// `true` when `node` is exactly [`Op::Iota`] -- the raw key/query index a
/// causal or padding mask compares against.
#[cfg(feature = "cached-attention-streaming")]
pub(super) fn is_iota(program: &[Op], node: NodeId) -> bool {
    matches!(program.get(node.0 as usize), Some(Op::Iota { .. }))
}

/// The `cached_len` bound a padding predicate excludes rows at-or-past, when
/// `node` is exactly `Greater(Iota, Subtract(cached_len, one))` -- `x > n - 1`
/// excludes exactly `x >= n`, and the recurrent-interval family's own builder (`spec.rs:4973-4987`,
/// `is_cached_padding`) emits precisely this shape. Anything else returns
/// `None` -- the caller declines the fusion rather than guessing at an
/// unfamiliar predicate.
#[cfg(feature = "cached-attention-streaming")]
pub(super) fn cached_len_padding_bound(program: &[Op], node: NodeId) -> Option<NodeId> {
    let operands = binary_elementwise(program, node, ScalarOp::Greater)?;
    if !is_iota(program, operands[0]) {
        return None;
    }
    let shifted = binary_elementwise(program, operands[1], ScalarOp::Subtract)?;
    (constant_value(program, shifted[1]) == Some(1.0)).then_some(shifted[0])
}

/// Walks past the recurrent-interval family's own padding mask (`spec.rs:4979-4997`,
/// `is_cached_padding` selecting `-inf` for `key_index >= cached_len`) to the
/// unmasked scaled score underneath, returning `None` (decline the fusion)
/// unless `node` is exactly `Select(padding_predicate, -inf, inner)` AND the
/// predicate's own bound is the SAME `cached_len` leaf the fused op's runtime
/// `cached_key_rows` clip already reads (`cpu.rs:6944-6974`) -- that clip
/// excludes exactly the rows this mask would have scored `-inf`, which is
/// what makes dropping the mask node sound rather than a silent behavior
/// change.
#[cfg(feature = "cached-attention-streaming")]
pub(super) fn unwrap_cached_padding_select(
    program: &[Op],
    node: NodeId,
    cached_len: Option<NodeId>,
) -> Option<NodeId> {
    let operands = elementwise_operands(program, node, ScalarOp::Select)?;
    let [(predicate, _), (negative_infinity, _), (inner, _)] = operands else {
        return None;
    };
    if constant_value(program, *negative_infinity) != Some(f32::NEG_INFINITY) {
        return None;
    }
    let bound = cached_len_padding_bound(program, *predicate)?;
    (Some(bound) == cached_len).then_some(*inner)
}

/// `node`'s (key, query) [`NodeId`] pair when `node` is exactly
/// `Greater(Iota_t, Iota_s)` with the affine projections
/// [`is_exact_causal_mask`] itself checks -- factored out so
/// [`local_causal_mask_new_row_bound`]'s windowed arm can confirm its own
/// `too_old` term subtracts the SAME two `Iota`s `is_future` compares,
/// rather than merely matching the same shape twice over unrelated nodes.
#[cfg(feature = "cached-attention-streaming")]
fn causal_greater_iota_pair(program: &[Op], node: NodeId) -> Option<(NodeId, NodeId)> {
    let operands = elementwise_operands(program, node, ScalarOp::Greater)?;
    let [(key, key_map), (query, query_map)] = operands else {
        return None;
    };
    if *key_map != IndexMap::Affine(map::projection(2, &[1]))
        || *query_map != IndexMap::Affine(map::projection(2, &[0]))
    {
        return None;
    }
    if !matches!(program.get(key.0 as usize), Some(Op::Iota { .. }))
        || !matches!(program.get(query.0 as usize), Some(Op::Iota { .. }))
    {
        return None;
    }
    Some((*key, *query))
}

/// The new-row-count bound a local causal mask admits: `u64::MAX` for the
/// bare causal form ([`causal_mask`]'s own shape, unbounded), `Some(W)` for
/// [`causal_mask_windowed`]'s own shape -- `Maximum(is_future, too_old)`
/// where `too_old = Greater(Subtract(Iota_s, Iota_t), window_ceiling)` and
/// `too_old`'s two `Iota`s are the SAME NodeIds `is_future` compares (this
/// is what makes `too_old` a real restatement of "too far behind THIS
/// mask's own query/key", not an unrelated window pasted alongside it).
/// `W = window_ceiling + 1`; declines (`None`) unless `window_ceiling` is a
/// finite non-negative integral constant and `W` fits `1..=2^24`
/// (`cached_len_precision`'s own f32-exactness bound, restated for the
/// window itself).
#[cfg(feature = "cached-attention-streaming")]
pub(super) fn local_causal_mask_new_row_bound(program: &[Op], node: NodeId) -> Option<u64> {
    if is_exact_causal_mask(program, node) {
        return Some(u64::MAX);
    }
    let masked = binary_elementwise(program, node, ScalarOp::Maximum)?;
    let (future_key, future_query) = causal_greater_iota_pair(program, masked[0])?;
    let too_old = binary_elementwise(program, masked[1], ScalarOp::Greater)?;
    let distance = binary_elementwise(program, too_old[0], ScalarOp::Subtract)?;
    if distance[0] != future_query || distance[1] != future_key {
        return None;
    }
    let window_ceiling = constant_value(program, too_old[1])?;
    if !window_ceiling.is_finite() || window_ceiling < 0.0 || window_ceiling.fract() != 0.0 {
        return None;
    }
    let window = window_ceiling as u64 + 1;
    (1..=(1u64 << 24)).contains(&window).then_some(window)
}

/// `W` of an end-aligned `too_old` ceiling constant `W - 1`; the same
/// finite, non-negative, integral, `1..=2^24` admission
/// [`local_causal_mask_new_row_bound`] applies to a block-local window.
#[cfg(feature = "cached-attention-streaming")]
fn window_from_ceiling(program: &[Op], ceiling: NodeId) -> Option<u64> {
    let window_ceiling = constant_value(program, ceiling)?;
    if !window_ceiling.is_finite() || window_ceiling < 0.0 || window_ceiling.fract() != 0.0 {
        return None;
    }
    let window = window_ceiling as u64 + 1;
    (1..=(1u64 << 24)).contains(&window).then_some(window)
}

/// `(query_absolute, key_iota)` when `node` is exactly the end-aligned
/// query anchor [`crate::spec::causal_mask_end_aligned`] builds:
/// `Add(Iota[Static(1)], Reduce(Maximum, -inf, key_iota))`, a one-row query
/// standing for the last new row `N - 1`.
#[cfg(feature = "cached-attention-streaming")]
fn end_aligned_query_anchor(program: &[Op], node: NodeId) -> Option<(NodeId, NodeId)> {
    let [query_index, last_row] = binary_elementwise(program, node, ScalarOp::Add)?;
    let single_row = matches!(
        program.get(query_index.0 as usize),
        Some(Op::Iota {
            extent: Extent::Static(1),
            ..
        })
    );
    let key_index = reduced_source(
        program,
        last_row,
        ScalarOp::Maximum,
        ReduceInit::NegativeInfinity,
    )?;
    (single_row && is_iota(program, key_index)).then_some((node, key_index))
}

/// `(key_iota, query_absolute)` when `node` is `Greater(key, query_absolute)`
/// over an end-aligned query anchor whose max-reduce reads that same key iota.
#[cfg(feature = "cached-attention-streaming")]
fn end_aligned_greater(program: &[Op], node: NodeId) -> Option<(NodeId, NodeId)> {
    let operands = elementwise_operands(program, node, ScalarOp::Greater)?;
    let [(key, key_map), (query_absolute, query_map)] = operands else {
        return None;
    };
    if *key_map != IndexMap::Affine(map::projection(2, &[1]))
        || *query_map != IndexMap::Affine(map::projection(2, &[0]))
    {
        return None;
    }
    let (anchor, anchor_key) = end_aligned_query_anchor(program, *query_absolute)?;
    (anchor_key == *key).then_some((*key, anchor))
}

/// [`local_causal_mask_new_row_bound`]'s counterpart for
/// [`crate::spec::causal_mask_end_aligned`]: `u64::MAX` for the bare
/// `is_future` form, `Some(W)` for `Maximum(is_future, too_old)` whose
/// `too_old` subtracts the SAME query-absolute and key nodes. Today's masks
/// never match (their query side is a bare `Iota`), so recognition of them is
/// untouched.
#[cfg(feature = "cached-attention-streaming")]
pub(super) fn end_aligned_new_row_bound(program: &[Op], node: NodeId) -> Option<u64> {
    if end_aligned_greater(program, node).is_some() {
        return Some(u64::MAX);
    }
    let masked = binary_elementwise(program, node, ScalarOp::Maximum)?;
    let (key, query_absolute) = end_aligned_greater(program, masked[0])?;
    let too_old = binary_elementwise(program, masked[1], ScalarOp::Greater)?;
    let distance = binary_elementwise(program, too_old[0], ScalarOp::Subtract)?;
    if distance[0] != query_absolute || distance[1] != key {
        return None;
    }
    window_from_ceiling(program, too_old[1])
}

/// The row offset an end-aligned query adds to every bound: its absolute row
/// `N - 1` for `N` bound new-key rows, `0` for an ordinary mask. `None` when
/// `N` is `0` or does not fit an `i64`.
#[cfg(feature = "cached-attention-streaming")]
pub(super) fn end_aligned_offset(end_aligned: bool, new_key_rows: u64) -> Option<i64> {
    if !end_aligned {
        return Some(0);
    }
    new_key_rows
        .checked_sub(1)
        .and_then(|last_row| i64::try_from(last_row).ok())
}

/// `cached_lower_inclusive.saturating_add(offset)`, except that the
/// `i64::MIN` "unbounded" sentinel stays `i64::MIN`: other readers test
/// `!= i64::MIN` to mean "windowed".
#[cfg(feature = "cached-attention-streaming")]
pub(super) fn shift_lower_bound(lower: i64, offset: i64) -> i64 {
    if lower == i64::MIN {
        return lower;
    }
    lower.saturating_add(offset)
}

/// [`scheduled_cached::causal_mask_cached_windowed`]'s own
/// `is_padding` shape: `Greater(Iota_t, Subtract(Subtract(Add(Iota_s, C),
/// Iota_s), 1.0))`, value-equal to [`cached_len_padding_bound`]'s bare
/// `Greater(Iota_t, Subtract(C, 1.0))` (`(s+c)-s == c` bit-exact in f32
/// while `s+c < 2^24`, asserted by `cached_len_precision` at the call
/// site) but structurally different because the query-absolute term is
/// carried explicitly. Returns `(C, query_absolute, Iota_t)` -- the
/// caller needs `query_absolute`'s own [`NodeId`] to confirm a windowed
/// `too_old` term subtracts the SAME query-absolute and key-index nodes
/// this predicate already walked, not an unrelated pair.
#[cfg(feature = "cached-attention-streaming")]
fn cached_len_padding_template(program: &[Op], node: NodeId) -> Option<(NodeId, NodeId, NodeId)> {
    let padding = elementwise_operands(program, node, ScalarOp::Greater)?;
    let [(key_index, key_map), (ceiling_source, ceiling_map)] = padding else {
        return None;
    };
    if *key_map != IndexMap::Affine(map::projection(2, &[1]))
        || *ceiling_map != IndexMap::Affine(map::projection(2, &[0]))
    {
        return None;
    }
    let key_index = *key_index;
    let ceiling_source = *ceiling_source;
    if !is_iota(program, key_index) {
        return None;
    }
    let ceiling = binary_elementwise(program, ceiling_source, ScalarOp::Subtract)?;
    if constant_value(program, ceiling[1]) != Some(1.0) {
        return None;
    }
    let cached_len_row = binary_elementwise(program, ceiling[0], ScalarOp::Subtract)?;
    let query_index = cached_len_row[1];
    if !is_iota(program, query_index) {
        return None;
    }
    let query_absolute = binary_elementwise(program, cached_len_row[0], ScalarOp::Add)?;
    if query_absolute[0] != query_index {
        return None;
    }
    Some((query_absolute[1], cached_len_row[0], key_index))
}

/// [`unwrap_cached_padding_select`]'s sliding-pattern-shaped counterpart: walks past
/// `Select(pred, -inf, inner)` where `pred` is either
/// [`cached_len_padding_template`]'s bare `is_padding` (unwindowed --
/// `cached_lower_inclusive = i64::MIN`) or `Maximum(is_padding, too_old)`
/// (windowed -- `causal_mask_cached_windowed`'s own shape,
/// `cached_lower_inclusive = 1 - W`), and `too_old`'s `Subtract` reads the
/// SAME `query_absolute`/key-index [`NodeId`]s `is_padding` walked.
/// [`unwrap_cached_padding_select`] is tried FIRST and unconditionally, so
/// the recurrent-interval family's own bare shape is untouched by this function's existence.
#[cfg(feature = "cached-attention-streaming")]
pub(super) fn cached_padding_mask_lower_bound(
    program: &[Op],
    node: NodeId,
    cached_len: Option<NodeId>,
) -> Option<(NodeId, i64, bool)> {
    if let Some(inner) = unwrap_cached_padding_select(program, node, cached_len) {
        return Some((inner, i64::MIN, false));
    }
    let select_operands = elementwise_operands(program, node, ScalarOp::Select)?;
    let [(predicate, _), (negative_infinity, _), (inner, _)] = select_operands else {
        return None;
    };
    if constant_value(program, *negative_infinity) != Some(f32::NEG_INFINITY) {
        return None;
    }
    if let Some((cached_len_candidate, _, _)) = cached_len_padding_template(program, *predicate)
        && Some(cached_len_candidate) == cached_len
    {
        return Some((*inner, i64::MIN, true));
    }
    let parts = binary_elementwise(program, *predicate, ScalarOp::Maximum)?;
    let (cached_len_candidate, query_absolute, key_index) =
        cached_len_padding_template(program, parts[0])?;
    if Some(cached_len_candidate) != cached_len {
        return None;
    }
    let too_old = binary_elementwise(program, parts[1], ScalarOp::Greater)?;
    let distance = binary_elementwise(program, too_old[0], ScalarOp::Subtract)?;
    if distance[0] != query_absolute || distance[1] != key_index {
        return None;
    }
    let window_ceiling = constant_value(program, too_old[1])?;
    if !window_ceiling.is_finite() || window_ceiling < 0.0 || window_ceiling.fract() != 0.0 {
        return None;
    }
    let window = window_ceiling as i64 + 1;
    if !(1..=(1i64 << 24)).contains(&window) {
        return None;
    }
    Some((*inner, 1 - window, true))
}

/// [`cached_padding_mask_lower_bound`]'s counterpart for
/// [`crate::spec::causal_mask_cached_end_aligned`]: the windowed predicate
/// `Maximum(is_padding, too_old)` whose `too_old` distance reads
/// `Add(query_absolute, Reduce(Maximum, -inf, new_key_iota))` -- the query's
/// absolute row `cached_len + N - 1` -- instead of `query_absolute`. Returns
/// `(inner, 1 - W)`; the caller adds `N - 1` from the bound new-key extent.
/// [`cached_padding_mask_lower_bound`] returns `None` on this shape
/// (`distance[0] != query_absolute`), so today's masks never reach here.
#[cfg(feature = "cached-attention-streaming")]
pub(super) fn cached_padding_mask_end_aligned_lower_bound(
    program: &[Op],
    node: NodeId,
    cached_len: Option<NodeId>,
) -> Option<(NodeId, i64)> {
    let select_operands = elementwise_operands(program, node, ScalarOp::Select)?;
    let [(predicate, _), (negative_infinity, _), (inner, _)] = select_operands else {
        return None;
    };
    if constant_value(program, *negative_infinity) != Some(f32::NEG_INFINITY) {
        return None;
    }
    let parts = binary_elementwise(program, *predicate, ScalarOp::Maximum)?;
    let (cached_len_candidate, query_absolute, key_index) =
        cached_len_padding_template(program, parts[0])?;
    if Some(cached_len_candidate) != cached_len {
        return None;
    }
    let too_old = binary_elementwise(program, parts[1], ScalarOp::Greater)?;
    let distance = binary_elementwise(program, too_old[0], ScalarOp::Subtract)?;
    let end_absolute = binary_elementwise(program, distance[0], ScalarOp::Add)?;
    let new_key_index = reduced_source(
        program,
        end_absolute[1],
        ScalarOp::Maximum,
        ReduceInit::NegativeInfinity,
    )?;
    if distance[1] != key_index
        || end_absolute[0] != query_absolute
        || !is_iota(program, new_key_index)
    {
        return None;
    }
    let window = window_from_ceiling(program, too_old[1])?;
    Some((*inner, 1 - window as i64))
}

#[cfg(feature = "cached-attention-streaming")]
pub(super) fn is_exact_causal_mask(program: &[Op], node: NodeId) -> bool {
    let Some(operands) = elementwise_operands(program, node, ScalarOp::Greater) else {
        return false;
    };
    let [(key, key_map), (query, query_map)] = operands else {
        return false;
    };
    if *key_map != IndexMap::Affine(map::projection(2, &[1]))
        || *query_map != IndexMap::Affine(map::projection(2, &[0]))
    {
        return false;
    }
    matches!(
        (program.get(key.0 as usize), program.get(query.0 as usize)),
        (Some(Op::Iota { .. }), Some(Op::Iota { .. }),)
    )
}

/// [`is_exact_causal_mask`]'s counterpart for
/// [`crate::spec::causal_mask_merged`]'s shape: the key side is still a bare
/// `Iota`, but the query side is `query_index + cached_len` (an
/// [`ScalarOp::Add`]) rather than a bare `Iota`, because a single-range
/// query at local position `s` sits at absolute position `cached_len + s`
/// once its own new keys are folded into the one merged range. `cached_len`
/// itself is a per-call [`crate::op::Op::Input`] (`causal_mask_merged`'s own
/// doc), never structurally checked here — only that the query side is a
/// shift of an `Iota`, which is what makes the mask exact causal rather than
/// an arbitrary comparison.
/// Returns the `cached_len` [`Op::Input`] node the mask's query side shifts
/// an `Iota` by, when `node` is exactly
/// [`crate::spec::causal_mask_merged`]'s shape — `None` for anything else.
/// The caller needs this NodeId, not just a bool: `cached_len` is a per-call
/// runtime scalar (see this function's own doc below), and the fused
/// [`BoundOpKind::CachedAttention`] this feeds must read the band bound from
/// that scalar at execution time rather than baking a value derived from
/// bound EXTENTS, which drifts from the true `cached_len` whenever the KV
/// extent is padded past the merged length (`kv-capacity-bucket`).
#[cfg(feature = "cached-attention-streaming")]
pub(super) fn exact_merged_causal_mask_cached_len(program: &[Op], node: NodeId) -> Option<NodeId> {
    let operands = elementwise_operands(program, node, ScalarOp::Greater)?;
    let [(key, key_map), (query_absolute, query_map)] = operands else {
        return None;
    };
    if *key_map != IndexMap::Affine(map::projection(2, &[1]))
        || *query_map != IndexMap::Affine(map::projection(2, &[0]))
        || !matches!(program.get(key.0 as usize), Some(Op::Iota { .. }))
    {
        return None;
    }
    let shift_operands = elementwise_operands(program, *query_absolute, ScalarOp::Add)?;
    let [(query_index, _), (cached_len, _)] = shift_operands else {
        return None;
    };
    if !matches!(program.get(query_index.0 as usize), Some(Op::Iota { .. })) {
        return None;
    }
    matches!(program.get(cached_len.0 as usize), Some(Op::Input { .. })).then_some(*cached_len)
}

/// The rank-0 [`Op::Input`] leaf named `name`, found by NAME rather than by
/// arithmetic shape — the precedent [`Op::Input`]'s own doc states
/// (`"name is identity, not decoration"`): a distributed cut edge delivers a
/// tensor over a wire keyed by name, and this is the same lookup, run
/// locally. [`cached_attention_candidates`]'s own `cached_len` operand needs
/// this rather than [`exact_merged_causal_mask_cached_len`]'s mask-arithmetic
/// walk because a two-range program's cached-range attention feeds no
/// arithmetic from `cached_len` at all — the bucket's padding is excluded by
/// a runtime BOUND on the fused op, never by a mask node in this graph, so
/// there is no expression here to walk backward from.
#[cfg(feature = "cached-attention-streaming")]
pub(super) fn find_named_input(program: &[Op], name: &str) -> Option<NodeId> {
    program.iter().enumerate().find_map(|(position, op)| {
        let is_named = matches!(op, Op::Input { .. }) && op.name() == Some(name);
        is_named.then_some(NodeId(position as u32))
    })
}

/// The attention-sink addend of a softmax denominator, peeled off:
/// `Add(Add(sum_cached, sum_new), Exp(Subtract(sink, Maximum(row_max, sink))))`
/// is what `spec::append_attention_sink_addend` +
/// `spec::add_attention_sink_weight` emit, and the scores subtract that same
/// widened `Maximum`.
#[cfg(feature = "cached-attention-streaming")]
pub(super) struct AttentionSinkTerm {
    /// the `[query_heads]` input leaf, the fused op's trailing operand
    pub(super) leaf: NodeId,
    /// the `Maximum(row_max, sink)` node every score subtracts
    pub(super) widened_max: NodeId,
    /// the cached/new weight sums, `Add`'s operands once the sink addend is removed
    pub(super) sum_parts: [NodeId; 2],
    head_map: IndexMap,
}

#[cfg(feature = "cached-attention-streaming")]
impl AttentionSinkTerm {
    /// whether the leaf is read as `leaf[groups * kv_head + group]` over the
    /// `[row, kv_head, group]` iteration space `append_attention_sink_addend` spells.
    pub(super) fn addresses_query_heads(&self, query_groups: u64) -> bool {
        let pattern = self.head_map.affine();
        let [axis] = pattern.axes.as_slice() else {
            return false;
        };
        let Ok(groups) = i32::try_from(query_groups) else {
            return false;
        };
        pattern.iter_rank == 3
            && axis.offset == 0
            && axis.len.is_none()
            && axis.terms.len() == 2
            && axis.terms.contains(&AxisTerm::scaled(1, groups))
            && axis.terms.contains(&AxisTerm::projection(2))
    }
}

#[cfg(feature = "cached-attention-streaming")]
pub(super) fn peel_attention_sink(
    program: &[Op],
    denominator_parts: [NodeId; 2],
) -> Option<AttentionSinkTerm> {
    let sum_parts = binary_elementwise(program, denominator_parts[0], ScalarOp::Add)?;
    let shifted = unary_elementwise(program, denominator_parts[1], ScalarOp::Exponential)?;
    let [(leaf, leaf_map), (widened_max, _)] =
        elementwise_operands(program, shifted, ScalarOp::Subtract)?
    else {
        return None;
    };
    let [_, (maximum_leaf, maximum_leaf_map)] =
        elementwise_operands(program, *widened_max, ScalarOp::Maximum)?
    else {
        return None;
    };
    (matches!(program.get(leaf.0 as usize)?, Op::Input { .. })
        && maximum_leaf == leaf
        && maximum_leaf_map == leaf_map)
        .then(|| AttentionSinkTerm {
            leaf: *leaf,
            widened_max: *widened_max,
            sum_parts,
            head_map: leaf_map.clone(),
        })
}

#[cfg(feature = "cached-attention-streaming")]
pub(super) fn cached_attention_candidates(
    program: &[Op],
    shapes: &Shapes,
    resolved: &[BoundOp],
    effective_outputs: &[NodeId],
    require_output_resolved: bool,
    target: (NumericPolicy, &Executes),
    discovery: bool,
) -> Vec<(BoundOp, BTreeSet<NodeId>)> {
    let (numeric_policy, executes) = target;
    let mut candidates = Vec::new();
    let consumers = core::cell::OnceCell::new();
    let first_readers = core::cell::OnceCell::new();
    // resolved once: every caller supplies this leaf unconditionally
    // (`find_named_input`'s own doc), and both the padding-select walk below
    // and the ninth-operand push near the end of this loop need the SAME
    // node identity to agree it is the one true `cached_len`.
    let named_cached_len = find_named_input(program, "cached_len");
    // a sliding-ring program (`crate::op::SLIDING_CACHED_LEN_INPUT`) bounds
    // its windowed layers by their own live-row count, a second rank-0 leaf;
    // a layer's mask names whichever of the two it reads, and that same node
    // is what its ninth operand must bind.
    let named_cached_lens: Vec<NodeId> = [
        named_cached_len,
        find_named_input(program, crate::op::SLIDING_CACHED_LEN_INPUT),
    ]
    .into_iter()
    .flatten()
    .collect();
    for output_position in (0..program.len()).rev() {
        let output = NodeId(output_position as u32);
        let Some(attended_sum) = binary_elementwise(program, output, ScalarOp::Multiply) else {
            continue;
        };
        let Some(attended_parts) = binary_elementwise(program, attended_sum[0], ScalarOp::Add)
        else {
            #[cfg(feature = "instrument")]
            debug!(
                node = output.0,
                stage = "not_online_softmax_add",
                "cached_attention decline -- weighted-value numerator is not an Add"
            );
            continue;
        };
        let Some(inverse_sum) = unary_elementwise(program, attended_sum[1], ScalarOp::Reciprocal)
        else {
            #[cfg(feature = "instrument")]
            debug!(
                node = output.0,
                stage = "not_reciprocal_denominator",
                "cached_attention decline -- weighted-value denominator is not a Reciprocal"
            );
            continue;
        };
        let Some(denominator_parts) = binary_elementwise(program, inverse_sum, ScalarOp::Add)
        else {
            #[cfg(feature = "instrument")]
            debug!(
                node = output.0,
                stage = "not_denominator_add",
                "cached_attention decline -- reciprocal source is not an Add"
            );
            continue;
        };
        let attention_sink_term = peel_attention_sink(program, denominator_parts);
        let sum_parts = attention_sink_term
            .as_ref()
            .map_or(denominator_parts, |term| term.sum_parts);
        let Some(cached_weights) =
            reduced_source(program, sum_parts[0], ScalarOp::Add, ReduceInit::Zero)
        else {
            #[cfg(feature = "instrument")]
            debug!(
                node = output.0,
                stage = "not_cached_weight_reduce",
                "cached_attention decline -- cached-side denominator term is not a zero-init Add reduce"
            );
            continue;
        };
        let Some(new_weights) =
            reduced_source(program, sum_parts[1], ScalarOp::Add, ReduceInit::Zero)
        else {
            #[cfg(feature = "instrument")]
            debug!(
                node = output.0,
                stage = "not_new_weight_reduce",
                "cached_attention decline -- new-side denominator term is not a zero-init Add reduce"
            );
            continue;
        };
        let Some(cached_shift) = unary_elementwise(program, cached_weights, ScalarOp::Exponential)
        else {
            #[cfg(feature = "instrument")]
            debug!(
                node = output.0,
                stage = "not_cached_shift_exp",
                "cached_attention decline -- cached-side weight is not an Exponential"
            );
            continue;
        };
        let Some(new_shift) = unary_elementwise(program, new_weights, ScalarOp::Exponential) else {
            #[cfg(feature = "instrument")]
            debug!(
                node = output.0,
                stage = "not_new_shift_exp",
                "cached_attention decline -- new-side weight is not an Exponential"
            );
            continue;
        };
        let Some(cached_score_parts) =
            binary_elementwise(program, cached_shift, ScalarOp::Subtract)
        else {
            #[cfg(feature = "instrument")]
            debug!(
                node = output.0,
                stage = "not_cached_score_subtract",
                "cached_attention decline -- cached-side shift source is not a Subtract"
            );
            continue;
        };
        let Some(new_score_parts) = binary_elementwise(program, new_shift, ScalarOp::Subtract)
        else {
            #[cfg(feature = "instrument")]
            debug!(
                node = output.0,
                stage = "not_new_score_subtract",
                "cached_attention decline -- new-side shift source is not a Subtract"
            );
            continue;
        };
        if cached_score_parts[1] != new_score_parts[1] {
            #[cfg(feature = "instrument")]
            debug!(
                node = output.0,
                stage = "score_denominator_mismatch",
                "cached_attention decline -- cached/new score denominators diverge"
            );
            continue;
        }
        if attention_sink_term
            .as_ref()
            .is_some_and(|term| term.widened_max != cached_score_parts[1])
        {
            #[cfg(feature = "instrument")]
            debug!(
                node = output.0,
                stage = "sink_max_mismatch",
                "cached_attention decline -- the sink-widened maximum is not the maximum the scores subtract"
            );
            continue;
        }
        let new_masked = new_score_parts[0];
        let Some(mask_parts) = elementwise_operands(program, new_masked, ScalarOp::Select) else {
            #[cfg(feature = "instrument")]
            debug!(
                node = output.0,
                stage = "mask_select_shape",
                "cached_attention decline -- new score is not a Select mask node"
            );
            continue;
        };
        let [(mask, _), (negative_infinity, _), (new_scaled, _)] = mask_parts else {
            #[cfg(feature = "instrument")]
            debug!(
                node = output.0,
                stage = "mask_select_arity",
                "cached_attention decline -- mask Select does not carry exactly 3 operands"
            );
            continue;
        };
        let negative_infinity_ok =
            constant_value(program, *negative_infinity) == Some(f32::NEG_INFINITY);
        let plain_row_bound = negative_infinity_ok
            .then(|| local_causal_mask_new_row_bound(program, *mask))
            .flatten();
        let end_aligned_row_bound = plain_row_bound
            .is_none()
            .then(|| negative_infinity_ok.then(|| end_aligned_new_row_bound(program, *mask)))
            .flatten()
            .flatten();
        let local_end_aligned = end_aligned_row_bound.is_some();
        let local_row_bound = plain_row_bound.or(end_aligned_row_bound);
        let Some(local_row_bound) = local_row_bound else {
            #[cfg(feature = "instrument")]
            debug!(
                node = output.0,
                stage = "mask_form",
                is_causal = is_exact_causal_mask(program, *mask),
                "cached_attention decline -- mask is not the exact causal form"
            );
            continue;
        };
        // the recurrent-interval family's own chain masks cached-range padding with a `Select`
        // right here (`spec.rs:4979-4997`, `is_cached_padding`) before the
        // online-softmax subtract this matcher already walked past above --
        // the fused op's own runtime `cached_key_rows` clip
        // (`cpu.rs:6944-6974`) excludes exactly those rows, so dropping the
        // mask node is sound whenever its bound is the SAME `cached_len`
        // leaf the ninth operand below reads.
        let (
            cached_scaled_source,
            cached_lower_inclusive,
            cached_padding_matched,
            via_gemma_template,
            matched_cached_len,
            cached_end_aligned,
        ) = match named_cached_lens.iter().find_map(|&candidate| {
            let plain =
                cached_padding_mask_lower_bound(program, cached_score_parts[0], Some(candidate))
                    .map(|(inner, bound, via_gemma)| (inner, bound, via_gemma, false));
            let end_aligned = || {
                cached_padding_mask_end_aligned_lower_bound(
                    program,
                    cached_score_parts[0],
                    Some(candidate),
                )
                .map(|(inner, bound)| (inner, bound, false, true))
            };
            plain.or_else(end_aligned).map(|found| (found, candidate))
        }) {
            Some(((inner, bound, via_gemma_template, end_aligned), matched)) => (
                inner,
                bound,
                true,
                via_gemma_template,
                Some(matched),
                end_aligned,
            ),
            None => (cached_score_parts[0], i64::MIN, false, false, None, false),
        };
        if cached_end_aligned != local_end_aligned && cached_lower_inclusive != i64::MIN {
            #[cfg(feature = "instrument")]
            debug!(
                node = output.0,
                stage = "end_alignment_mismatch",
                cached_end_aligned,
                local_end_aligned,
                "cached_attention decline -- cached and local masks disagree on the query's row alignment"
            );
            continue;
        }
        let bound_cached_len = matched_cached_len.or(named_cached_len);
        let Some(cached_scaled_parts) =
            binary_elementwise(program, cached_scaled_source, ScalarOp::Multiply)
        else {
            #[cfg(feature = "instrument")]
            debug!(
                node = output.0,
                stage = "cached_scale_shape",
                "cached_attention decline -- cached padding-unwrapped score is not a scale Multiply"
            );
            continue;
        };
        let scale = cached_scaled_parts[1];
        let Some(new_scaled_parts) = binary_elementwise(program, *new_scaled, ScalarOp::Multiply)
        else {
            #[cfg(feature = "instrument")]
            debug!(
                node = output.0,
                stage = "new_scale_shape",
                "cached_attention decline -- masked new score is not a scale Multiply"
            );
            continue;
        };
        if new_scaled_parts[1] != scale {
            #[cfg(feature = "instrument")]
            debug!(
                node = output.0,
                stage = "scale_mismatch",
                "cached_attention decline -- cached and new score use different scale constants"
            );
            continue;
        }
        let Some((
            query_even_grouped,
            query_odd_grouped,
            cached_key_even,
            cached_key_odd,
            cached_pass,
        )) = attention_score_sources(program, cached_scaled_source, scale)
        else {
            #[cfg(feature = "instrument")]
            debug!(
                node = output.0,
                stage = "cached_score_sources",
                "cached_attention decline -- cached score does not decompose into the hybrid-attention q.k score-source shape"
            );
            continue;
        };
        let Some((
            new_query_even_grouped,
            new_query_odd_grouped,
            new_key_even,
            new_key_odd,
            new_pass,
        )) = attention_score_sources(program, *new_scaled, scale)
        else {
            #[cfg(feature = "instrument")]
            debug!(
                node = output.0,
                stage = "new_score_sources",
                "cached_attention decline -- new score does not decompose into the hybrid-attention q.k score-source shape"
            );
            continue;
        };
        if new_query_even_grouped != query_even_grouped
            || new_query_odd_grouped != query_odd_grouped
        {
            #[cfg(feature = "instrument")]
            debug!(
                node = output.0,
                stage = "query_identity_mismatch",
                "cached_attention decline -- cached and new score read different query nodes"
            );
            continue;
        }
        let Some(query_even_parts) =
            binary_elementwise(program, query_even_grouped, ScalarOp::Multiply)
        else {
            #[cfg(feature = "instrument")]
            debug!(
                node = output.0,
                stage = "query_even_group_shape",
                "cached_attention decline -- grouped query-even is not a Multiply (group broadcast) node"
            );
            continue;
        };
        let Some(query_odd_parts) =
            binary_elementwise(program, query_odd_grouped, ScalarOp::Multiply)
        else {
            #[cfg(feature = "instrument")]
            debug!(
                node = output.0,
                stage = "query_odd_group_shape",
                "cached_attention decline -- grouped query-odd is not a Multiply (group broadcast) node"
            );
            continue;
        };
        if query_even_parts[1] != query_odd_parts[1] {
            #[cfg(feature = "instrument")]
            debug!(
                node = output.0,
                stage = "group_broadcast_mismatch",
                "cached_attention decline -- query-even/odd use different group-broadcast operands"
            );
            continue;
        }
        let query_even = query_even_parts[0];
        let query_odd = query_odd_parts[0];
        // A pass plane must appear on BOTH the cached and new score, or not
        // at all -- the recurrent-interval family's own builder always emits it on both sides
        // (`spec.rs:4910-4927,5035-5049`), so a mismatch here means this
        // program is not that shape.
        if cached_pass.is_some() != new_pass.is_some() {
            #[cfg(feature = "instrument")]
            debug!(
                node = output.0,
                stage = "pass_presence_mismatch",
                cached_has_pass = cached_pass.is_some(),
                new_has_pass = new_pass.is_some(),
                "cached_attention decline -- pass plane present on one side of cached/new score only"
            );
            continue;
        }
        let pass = match (cached_pass, new_pass) {
            (
                Some((cached_query_pass_grouped, cached_key_pass)),
                Some((new_query_pass_grouped, new_key_pass)),
            ) => {
                if cached_query_pass_grouped != new_query_pass_grouped {
                    #[cfg(feature = "instrument")]
                    debug!(
                        node = output.0,
                        stage = "pass_query_identity_mismatch",
                        "cached_attention decline -- cached and new score read different pass-plane query nodes"
                    );
                    continue;
                }
                let Some(query_pass_parts) =
                    binary_elementwise(program, cached_query_pass_grouped, ScalarOp::Multiply)
                else {
                    #[cfg(feature = "instrument")]
                    debug!(
                        node = output.0,
                        stage = "pass_query_group_shape",
                        "cached_attention decline -- grouped pass-plane query is not a Multiply (group broadcast) node"
                    );
                    continue;
                };
                if query_pass_parts[1] != query_even_parts[1] {
                    #[cfg(feature = "instrument")]
                    debug!(
                        node = output.0,
                        stage = "pass_group_broadcast_mismatch",
                        "cached_attention decline -- pass-plane query uses a different group-broadcast operand than q_even"
                    );
                    continue;
                }
                Some((query_pass_parts[0], cached_key_pass, new_key_pass))
            }
            _ => None,
        };
        let Some(cached_value_source) =
            reduced_source(program, attended_parts[0], ScalarOp::Add, ReduceInit::Zero)
        else {
            #[cfg(feature = "instrument")]
            debug!(
                node = output.0,
                stage = "cached_value_reduce_shape",
                "cached_attention decline -- cached attended-value term is not a zero-init Add reduce"
            );
            continue;
        };
        let Some(new_value_source) =
            reduced_source(program, attended_parts[1], ScalarOp::Add, ReduceInit::Zero)
        else {
            #[cfg(feature = "instrument")]
            debug!(
                node = output.0,
                stage = "new_value_reduce_shape",
                "cached_attention decline -- new attended-value term is not a zero-init Add reduce"
            );
            continue;
        };
        let Some(cached_value_product) =
            binary_elementwise(program, cached_value_source, ScalarOp::Multiply)
        else {
            #[cfg(feature = "instrument")]
            debug!(
                node = output.0,
                stage = "cached_value_product_shape",
                "cached_attention decline -- cached value-weight term is not a Multiply node"
            );
            continue;
        };
        let Some(new_value_product) =
            binary_elementwise(program, new_value_source, ScalarOp::Multiply)
        else {
            #[cfg(feature = "instrument")]
            debug!(
                node = output.0,
                stage = "new_value_product_shape",
                "cached_attention decline -- new value-weight term is not a Multiply node"
            );
            continue;
        };
        let cached_value = cached_value_product[1];
        let new_value = new_value_product[1];
        if cached_value_product[0] != cached_weights || new_value_product[0] != new_weights {
            #[cfg(feature = "instrument")]
            debug!(
                node = output.0,
                stage = "value_weight_identity_mismatch",
                "cached_attention decline -- value product does not multiply against this branch's own softmax weight"
            );
            continue;
        }
        let mut source_nodes = vec![
            query_even,
            query_odd,
            cached_key_even,
            cached_key_odd,
            new_key_even,
            new_key_odd,
            cached_value,
            new_value,
        ];
        if let Some((pass_query, pass_cached_key, pass_new_key)) = pass {
            source_nodes.extend([pass_query, pass_cached_key, pass_new_key]);
        }
        let (Some(cached_terms), Some(new_terms)) = (
            rotary_term_nodes(program, cached_scaled_source),
            rotary_term_nodes(program, *new_scaled),
        ) else {
            #[cfg(feature = "instrument")]
            debug!(
                node = output.0,
                stage = "key_slot_terms_not_found",
                "cached_attention decline -- the even/odd score terms of a key slot are not identifiable"
            );
            continue;
        };
        let key_slot_terms = [
            None,
            None,
            Some(cached_terms[0]),
            Some(cached_terms[1]),
            Some(new_terms[0]),
            Some(new_terms[1]),
        ];
        let mut operands = Vec::with_capacity(source_nodes.len());
        for (slot, source) in source_nodes.iter().enumerate() {
            if discovery {
                operands.push((
                    *source,
                    Layout {
                        base: 0,
                        strides: SmallVec::new(),
                    },
                    None,
                    None,
                ));
                continue;
            }
            let entry = match key_slot_terms.get(slot).copied().flatten() {
                Some(term) => term_operand(resolved, program, term, *source),
                None => first_readers
                    .get_or_init(|| first_reader_operands(resolved, program.len()))
                    .get(source.0 as usize)
                    .copied()
                    .flatten(),
            };
            let Some((_, layout, lookup, _)) = entry else {
                #[cfg(feature = "instrument")]
                debug!(
                    node = output.0,
                    stage = "source_not_found",
                    source = source.0,
                    "cached_attention decline -- a score/value source node is not an operand of any resolved op"
                );
                operands.clear();
                break;
            };
            if lookup.is_some() || layout.strides.iter().any(|stride| *stride < 0) {
                #[cfg(feature = "instrument")]
                debug!(
                    node = output.0,
                    stage = "source_indirect_or_negative_stride",
                    source = source.0,
                    has_lookup = lookup.is_some(),
                    "cached_attention decline -- a score/value source is gathered indirectly or carries a negative stride"
                );
                operands.clear();
                break;
            }
            operands.push((*source, layout.clone(), None, None));
        }
        if operands.len() != source_nodes.len() {
            continue;
        }
        let Some(scale_value) = constant_value(program, scale) else {
            #[cfg(feature = "instrument")]
            debug!(
                node = output.0,
                stage = "scale_not_constant",
                "cached_attention decline -- the score scale operand is not a compile-time constant"
            );
            continue;
        };
        let query_shape = shapes.of(query_even_grouped);
        let cached_key_shape = shapes.of(cached_key_even);
        // a rows-layout new key is one node [w, u, 2, P] read at its half; the rank-3 [w, u, P] a plane gives
        let new_key_rows_shape;
        let new_key_shape = match *shapes.of(new_key_even) {
            [rows, heads, 2, pair] if pair == query_shape[3] => {
                new_key_rows_shape = [rows, heads, pair];
                &new_key_rows_shape[..]
            }
            _ => shapes.of(new_key_even),
        };
        let cached_value_shape = shapes.of(cached_value);
        let new_value_shape = shapes.of(new_value);
        let Some(end_offset) = end_aligned_offset(local_end_aligned, new_key_shape[0]) else {
            #[cfg(feature = "instrument")]
            debug!(
                node = output.0,
                stage = "end_aligned_empty_new_range",
                "cached_attention decline -- an end-aligned query needs at least one new key row"
            );
            continue;
        };
        // Eligibility guards for the sliding-pattern-shaped windowed/padded masks
        // `local_row_bound`/`cached_lower_inclusive` above may have matched.
        let softmax_weights_eligible;
        {
            // the split-KV forms need both reassociations: the cross-threadgroup
            // merge and the in-block tree reduce; `bit_exact` keeps the
            // byte-exact `CachedSoftmaxWeights` lowering.
            let split_decode_admitted = split_decode_admitted(numeric_policy);
            // a window that cuts the new range is carried by `cached_lower_inclusive`
            // on the two-range `CachedAttention` op alone; the softmax-weights
            // lowering and the single-range form do not read it for new keys.
            let window_cut_carried =
                local_end_aligned || (split_decode_admitted && cached_key_shape[0] > 0);
            if local_row_bound != u64::MAX
                && new_key_shape[0] > local_row_bound
                && !window_cut_carried
            {
                #[cfg(feature = "instrument")]
                debug!(
                    node = output.0,
                    stage = "local_window_not_vacuous",
                    window = local_row_bound,
                    new_key_rows = new_key_shape[0],
                    "cached_attention decline -- new range exceeds the local sliding window"
                );
                continue;
            }
            let precision_ok = new_key_shape[0]
                .checked_sub(1)
                .and_then(|max_new_index| max_new_index.checked_add(cached_key_shape[0]))
                .map(|bound| bound < (1u64 << 24))
                .unwrap_or(cached_key_shape[0] < (1u64 << 24));
            if !precision_ok {
                #[cfg(feature = "instrument")]
                debug!(
                    node = output.0,
                    stage = "cached_len_precision",
                    new_key_rows = new_key_shape[0],
                    cached_key_rows = cached_key_shape[0],
                    "cached_attention decline -- new_key_rows + cached_key_rows exceeds the f32-exact integer bound"
                );
                continue;
            }
            let ninth_operand_available = bound_cached_len
                .map(|node| shapes.of(node).is_empty())
                .unwrap_or(false);
            if cached_padding_matched && cached_key_shape[0] > 0 && !ninth_operand_available {
                #[cfg(feature = "instrument")]
                debug!(
                    node = output.0,
                    stage = "cached_len_operand_required",
                    "cached_attention decline -- a matched cached padding mask has no rank-0 cached_len input to bind"
                );
                continue;
            }
            if cached_key_shape[0] > 0 {
                let window_cached = (cached_lower_inclusive != i64::MIN)
                    .then(|| 1 - cached_lower_inclusive)
                    .map(|window| window as u64);
                let window_local = (local_row_bound != u64::MAX).then_some(local_row_bound);
                if window_cached != window_local {
                    #[cfg(feature = "instrument")]
                    debug!(
                        node = output.0,
                        stage = "window_mismatch",
                        ?window_cached,
                        ?window_local,
                        "cached_attention decline -- cached and local windows disagree"
                    );
                    continue;
                }
            }
            // sliding-pattern arm only (`via_gemma_template`, the THIRD element
            // `cached_padding_mask_lower_bound` now returns -- `true` only
            // when the gemma-shaped `cached_len_padding_template` matched,
            // `false` when `unwrap_cached_padding_select`'s qwen bare-Select
            // arm matched first; `cached_padding_matched` alone conflated
            // the two and wrongly gated these declines on qwen's own
            // accepted shape too). The softmax-weights arm
            // (`BoundOpKind::CachedSoftmaxWeights`, built below) is proven
            // byte-exact against a real two-step incremental decode
            // (`two_range_cached_gemma4_all_positions_one_shot_matches_
            // incremental_single_position_decode`) for decode
            // (`new_key_rows == 1`) at unity scale only -- a gemma
            // candidate that fails either check DECLINES here (its
            // surrounding ops stay fully unfused, byte-exact by
            // construction), rather than falling back to the online-
            // softmax kernel, which was never re-verified against this
            // mask/window shape. `via_gemma_template` being `false` (a dense or hybrid
            // builder, or no match at all) skips both declines entirely --
            // those candidates are untouched by this feature, exactly as
            // before. A K-row candidate binds `CachedSoftmaxWeights` (byte-exact
            // policy) or the row-tiled `CachedAttention` (relaxed policy).
            // a sink candidate never takes the softmax-weights arm (it needs the decode split form,
            // checked below), so the unity-scale proof of that arm does not bind it
            // a non-unity scale only keeps the candidate off the softmax-weights arm (proven at
            // unity only); it still fuses into the plain CachedAttention, which carries the scale
            let softmax_weights_scale_unity = scale_value == 1.0;
            #[cfg(feature = "instrument")]
            if via_gemma_template && !softmax_weights_scale_unity {
                debug!(
                    node = output.0,
                    stage = "softmax_weights_scale_not_unity",
                    scale_value,
                    "cached_attention plain fusion -- softmax-weights arm is proven at unity scale only"
                );
            }
            // the Metal renderers draw a sink in the decode split form alone (omega's
            // `decode_split_shape` shape: one decode row, a bound cached range, a full-rotary head of
            // whole float4 lanes, the split-merge policy); every other shape stays unfused rather
            // than bind an op no kernel can render. The CPU executors take any shape.
            let row_tiled_admits_rows = query_shape[0] >= 2;
            if attention_sink_term.is_some()
                && !(executes.forms.contains(Form::AttentionSink)
                    && split_decode_admitted
                    && (query_shape[0] == 1 || row_tiled_admits_rows)
                    && decode_split_shape_fits(
                        query_shape[0],
                        new_key_shape[0],
                        query_shape[3] * 2,
                        query_shape[3] * 2,
                    )
                    && cached_key_shape[0] > 0
                    && pass.is_none()
                    && ninth_operand_available)
            {
                #[cfg(feature = "instrument")]
                debug!(
                    node = output.0,
                    stage = "sink_needs_kernel_form",
                    "cached_attention decline -- a sink fuses only where a kernel renders it: the decode split form (one row) or the row-tiled form (a query-row tile)"
                );
                continue;
            }
            // the kernel addresses a row by the group stride alone, so a value shared across groups reads
            // kv head 0 for every head: exact for one kv head only (`softmax_weights_axes`)
            softmax_weights_eligible = via_gemma_template
                && !split_decode_admitted
                && softmax_weights_scale_unity
                && query_shape.get(1) == Some(&1)
                && executes.forms.contains(Form::CachedSoftmaxWeights);
        }
        let Some(rotary_width) = query_shape[3].checked_mul(2) else {
            continue;
        };
        // `total_head_dim` is `rotary_width` whenever no pass plane is
        // present (every non-recurrent-interval caller today) -- V is never rotated, so
        // its own width is the one place the pass plane's extra columns
        // surface even when the rotary planes alone would say `rotary_width`
        // (`BoundOpKind::CachedAttention`'s own doc).
        let total_head_dim = match pass {
            Some((pass_query, _, _)) => {
                let Some(&pass_dim) = shapes.of(pass_query).last() else {
                    continue;
                };
                let Some(total) = rotary_width.checked_add(pass_dim) else {
                    continue;
                };
                total
            }
            None => rotary_width,
        };
        if query_shape.len() != 4
            || cached_key_shape.len() != 3
            || new_key_shape.len() != 3
            || cached_value_shape.len() != 3
            || new_value_shape.len() != 3
            || query_shape[1] != cached_key_shape[1]
            || query_shape[1] != new_key_shape[1]
            || cached_key_shape[1] != cached_value_shape[1]
            || new_key_shape[1] != new_value_shape[1]
            || cached_key_shape[0] != cached_value_shape[0]
            || new_key_shape[0] != new_value_shape[0]
            || cached_value_shape[2] != total_head_dim
            || new_value_shape[2] != total_head_dim
            || shapes.of(output)
                != [
                    query_shape[0],
                    query_shape[1],
                    query_shape[2],
                    total_head_dim,
                ]
        {
            #[cfg(feature = "instrument")]
            debug!(
                node = output.0,
                stage = "shape_checks",
                ?query_shape,
                ?cached_key_shape,
                ?new_key_shape,
                ?cached_value_shape,
                ?new_value_shape,
                total_head_dim,
                output_shape = ?shapes.of(output),
                "cached_attention decline -- query/key/value/output shapes do not agree on kv_heads/head_dim"
            );
            continue;
        }
        let attention_sink = match &attention_sink_term {
            Some(term)
                if term.addresses_query_heads(query_shape[2])
                    && shapes.of(term.leaf) == [query_shape[1] * query_shape[2]] =>
            {
                Some(term.leaf)
            }
            Some(_) => {
                #[cfg(feature = "instrument")]
                debug!(
                    node = output.0,
                    stage = "sink_head_addressing",
                    "cached_attention decline -- the sink leaf is not one scalar per query head indexed kv_head * groups + group"
                );
                continue;
            }
            None => None,
        };
        let pair_dim = query_shape[3];
        let query_strides = [
            (query_shape[1] * query_shape[2] * pair_dim) as i64,
            (query_shape[2] * pair_dim) as i64,
            pair_dim as i64,
            1i64,
        ];
        let key_strides = [
            0i64,
            (query_shape[1] * pair_dim) as i64,
            pair_dim as i64,
            0,
            1,
        ];
        let value_strides = [
            0i64,
            (query_shape[1] * total_head_dim) as i64,
            total_head_dim as i64,
            0,
            1,
        ];
        // a rows-layout key reads one half of a 2P-wide row, so its row and head strides span 2P
        let row_key_strides = [
            0i64,
            (query_shape[1] * pair_dim * 2) as i64,
            (pair_dim * 2) as i64,
            0,
            1,
        ];
        let key_slot_ok = |slot: usize| {
            let strides = operands[slot].1.strides.as_slice();
            strides == key_strides || strides == row_key_strides
        };
        if !discovery
            && (operands[0].1.strides.as_slice() != query_strides
                || operands[1].1.strides.as_slice() != query_strides
                || !key_slot_ok(2)
                || !key_slot_ok(3)
                || !key_slot_ok(4)
                || !key_slot_ok(5)
                || operands[6].1.strides.as_slice() != value_strides
                || operands[7].1.strides.as_slice() != value_strides)
        {
            #[cfg(feature = "instrument")]
            debug!(
                node = output.0,
                stage = "base_strides",
                ?query_strides,
                ?key_strides,
                ?value_strides,
                got = ?operands[..8].iter().map(|(_, layout, _, _)| layout.strides.clone()).collect::<Vec<_>>(),
                "cached_attention decline -- the base 8 operands do not carry the fused kernel's assumed GEMM strides"
            );
            continue;
        }
        // Candidate B's integration (`R9/PROGRESS.md`'s own "Candidate B"
        // sections): on this SAME gemma decode-only, unity-scale arm, push
        // the partial-fusion pair instead of the monolithic online-softmax
        // `CachedAttention` the code below this branch still builds for
        // every OTHER arm (recurrent-interval/dense/prefill/non-unity-scale sliding-pattern).
        // Reuses every local this walk already validated above -- no
        // separate re-derivation of the mask/scale/shape checks, so this
        // branch shares 100% of the existing matcher's own correctness
        // instead of risking a second, independently-wrong copy.
        //
        // LIVE (`R9/PROGRESS.md`'s own "Root cause of bug 5, PROVEN"
        // section): `two_range_cached_gemma4_all_positions_one_shot_
        // matches_incremental_single_position_decode` (a real, multi-step,
        // growing-cache CPU-eval test) caught a genuine, non-NaN numerical
        // divergence at decode position 1 (~0.078 max abs) that traced to
        // `bind_cached_attention_fusion`'s own splice-at-replaced-position
        // rewrite (`cached_attention_epilogue_liveness.rs`): this arm's
        // fused softmax op reads `new_value` (V), an operand the node it
        // replaced (152/`cached_weights`) never needed, so the splice left
        // it scheduled BEFORE V's own producer ever ran, reading a
        // zero-initialized buffer. Fixed by routing `rewritten` through
        // `topological_order_by_read_sources` before returning it — the
        // ordering violation this arm was the first fusion in this file to
        // trigger.
        if softmax_weights_eligible {
            if pass.is_some() {
                #[cfg(feature = "instrument")]
                debug!(
                    node = output.0,
                    stage = "softmax_weights_pass_plane_unsupported",
                    "cached_softmax_weights decline -- partial-rotary pass plane not supported"
                );
                continue;
            }
            // An empty cache (`cached_key_shape[0] == 0`, the very first
            // decode step before any token is cached — the same edge case
            // `cached_attention_candidates`'s own ninth-operand push
            // guards against elsewhere in this file) folds 152's own real
            // reduce from `NegativeInfinity` over ZERO elements, staying
            // at `NegativeInfinity` — `new_weight_sum = exp(new_score -
            // (-inf)) = exp(+inf) = +inf`, an Infinity this op's own math
            // would carry forward byte-for-byte identically to what
            // production's unfused 152/156 already do, but downstream
            // arithmetic (`166`'s own `1 / (157+158)`) can turn that into
            // a NaN this fusion has no way to verify against a real R9
            // capture yet. Declines here — the unfused path is byte-exact
            // by construction regardless.
            if cached_key_shape[0] == 0 {
                #[cfg(feature = "instrument")]
                debug!(
                    node = output.0,
                    stage = "softmax_weights_empty_cache",
                    "cached_softmax_weights decline -- empty cache (cached_key_rows == 0) not yet verified"
                );
                continue;
            }
            if query_shape[0] != new_key_shape[0] {
                #[cfg(feature = "instrument")]
                debug!(
                    node = output.0,
                    stage = "softmax_weights_rows_mismatch",
                    query_rows = query_shape[0],
                    new_key_rows = new_key_shape[0],
                    "cached_softmax_weights decline -- the new range is not one key per query row"
                );
                continue;
            }
            let attention_rows = query_shape[0] * query_shape[1] * query_shape[2];
            let Some(softmax_node) = resolved.iter().find(|bound| bound.node == cached_weights)
            else {
                #[cfg(feature = "instrument")]
                debug!(
                    node = output.0,
                    stage = "softmax_weights_node_unresolved",
                    "cached_softmax_weights decline -- node 154's own role is not separately resolved"
                );
                continue;
            };
            let Some(new_shift_node) = resolved.iter().find(|bound| bound.node == new_weights)
            else {
                continue;
            };
            let Some(new_av_node) = resolved
                .iter()
                .find(|bound| bound.node == attended_parts[1])
            else {
                continue;
            };
            let Some(cached_av_node) = resolved
                .iter()
                .find(|bound| bound.node == attended_parts[0])
            else {
                continue;
            };
            let Some(combine_node) = resolved.iter().find(|bound| bound.node == output) else {
                continue;
            };
            let BoundOpKind::Reduce {
                element_body: av_element_body,
                reduce_op: av_reduce_op,
                init: av_init,
                keep: av_keep,
                operands: av_operands,
                output_axes: av_output_axes,
                out_layout: av_out_layout,
                out_scatter: av_out_scatter,
                ..
            } = &cached_av_node.kind
            else {
                continue;
            };
            // Axis 1 = key, axis 3 = attention-row, axis 4 = head_dim --
            // fixed STRUCTURAL positions (`collapsed_operand_layout`'s own
            // doc), never a value-matched search: `cached_key_rows ==
            // attention_rows` is a real collision at some real decode
            // step, and matching by size alone silently picks the wrong
            // axis on that step.
            let (cached_scores_axes, new_scores_axes, new_value_axes) =
                softmax_weights_axes(query_shape[0]);
            let Some(cached_scores_layout) =
                collapsed_operand_layout(softmax_node, cached_score_parts[0], cached_scores_axes)
            else {
                continue;
            };
            let Some(new_scores_layout) =
                collapsed_operand_layout(new_shift_node, new_masked, new_scores_axes)
            else {
                continue;
            };
            let Some(new_value_layout) =
                collapsed_operand_layout(new_av_node, new_value, new_value_axes)
            else {
                continue;
            };
            let Some(sum_a_layout) = find_operand_layout(combine_node, sum_parts[0]) else {
                continue;
            };
            let Some(sum_b_layout) = find_operand_layout(combine_node, sum_parts[1]) else {
                continue;
            };
            let Some(attended_layout) = find_operand_layout(combine_node, attended_parts[1]) else {
                continue;
            };

            let softmax_op = BoundOp::new(
                cached_weights,
                DType::FLOAT32,
                softmax_node.extents.clone(),
                BoundOpKind::CachedSoftmaxWeights {
                    operands: vec![
                        (cached_score_parts[0], cached_scores_layout, None, None),
                        (new_masked, new_scores_layout, None, None),
                        (new_value, new_value_layout, None, None),
                    ],
                    cached_weight_sum: sum_parts[0],
                    new_weight_sum: sum_parts[1],
                    new_attended: attended_parts[1],
                    cached_key_rows: cached_key_shape[0],
                    new_key_rows: new_key_shape[0],
                    query_rows: query_shape[0],
                    attention_rows,
                    head_dim: total_head_dim,
                },
            );

            // 166's own real operand/statement order (verified against the
            // real R9 dump's own entry name,
            // `omega_elementwise_r4_n4_fused_add_o0_o1__reciprocal_s0__add_o2_o3__multiply_s1_s2`):
            // step0 = Add(157, 158); step1 = Reciprocal(step0);
            // step2 = Add(<162's own fold result>, 164); step3 (result) =
            // Multiply(step1, step2). `epilogue_operands` carries [157, 158,
            // 164] — 162's own result is the implicit slot at index 3
            // (`BoundOpKind::Reduce::epilogue_body`'s own doc).
            let epilogue_operands: BoundOperands = vec![
                (sum_parts[0], sum_a_layout, None, None),
                (sum_parts[1], sum_b_layout, None, None),
                (attended_parts[1], attended_layout, None, None),
            ];
            let epilogue_body = ComposedBody {
                steps: vec![
                    BodyStep {
                        op: ScalarOp::Add,
                        args: vec![StepArg::Operand(0), StepArg::Operand(1)],
                    },
                    BodyStep {
                        op: ScalarOp::Reciprocal,
                        args: vec![StepArg::Step(0)],
                    },
                    BodyStep {
                        op: ScalarOp::Add,
                        args: vec![StepArg::Operand(3), StepArg::Operand(2)],
                    },
                    BodyStep {
                        op: ScalarOp::Multiply,
                        args: vec![StepArg::Step(1), StepArg::Step(2)],
                    },
                ],
            };
            let combine_op = BoundOp::new(
                output,
                DType::FLOAT32,
                cached_av_node.extents.clone(),
                BoundOpKind::Reduce {
                    element_body: av_element_body.clone(),
                    reduce_op: *av_reduce_op,
                    init: *av_init,
                    keep: *av_keep,
                    operands: av_operands.clone(),
                    output_axes: av_output_axes.clone(),
                    out_layout: av_out_layout.clone(),
                    out_scatter: av_out_scatter.clone(),
                    epilogue_body,
                    epilogue_operands,
                    epilogue_broadcast_axes: SmallVec::new(),
                    accumulator: DType::FLOAT32,
                },
            );

            // absorbed = {151, 152, 156, 157, 158, 164} for the softmax op
            // (151 is 152's own epilogue operand, if 152 carries one --
            // both die once nothing reads 152's buffer anymore) plus {162}
            // for the combine op -- 7 nodes total, per the coordinator's
            // own count.
            let mut softmax_absorbed: BTreeSet<NodeId> = [
                cached_score_parts[1],
                new_weights,
                sum_parts[0],
                sum_parts[1],
                attended_parts[1],
            ]
            .into_iter()
            .collect();
            if let Some(max_bound) = resolved
                .iter()
                .find(|bound| bound.node == cached_score_parts[1])
                && let BoundOpKind::Reduce {
                    epilogue_operands, ..
                } = &max_bound.kind
            {
                for (node, _, _, _) in epilogue_operands {
                    softmax_absorbed.insert(*node);
                }
            }
            let combine_absorbed: BTreeSet<NodeId> = core::iter::once(attended_parts[0]).collect();
            #[cfg(feature = "instrument")]
            debug!(
                node = output.0,
                softmax_node = cached_weights.0,
                combine_node = output.0,
                "cached_softmax_weights candidate accepted"
            );
            candidates.push((softmax_op, softmax_absorbed));
            candidates.push((combine_op, combine_absorbed));
            continue;
        }
        if let Some((_, pass_cached_key, pass_new_key)) = pass {
            let pass_dim = total_head_dim - rotary_width;
            let pass_query_strides = [
                (query_shape[1] * query_shape[2] * pass_dim) as i64,
                (query_shape[2] * pass_dim) as i64,
                pass_dim as i64,
                1i64,
            ];
            let pass_key_strides = [
                0i64,
                (query_shape[1] * pass_dim) as i64,
                pass_dim as i64,
                0,
                1,
            ];
            let cached_key_pass_shape = shapes.of(pass_cached_key);
            let new_key_pass_shape = shapes.of(pass_new_key);
            if cached_key_pass_shape.len() != 3
                || new_key_pass_shape.len() != 3
                || cached_key_pass_shape[1] != query_shape[1]
                || new_key_pass_shape[1] != query_shape[1]
                || cached_key_pass_shape[2] != pass_dim
                || new_key_pass_shape[2] != pass_dim
                || cached_key_pass_shape[0] != cached_key_shape[0]
                || new_key_pass_shape[0] != new_key_shape[0]
                || (!discovery
                    && (operands[8].1.strides.as_slice() != pass_query_strides
                        || operands[9].1.strides.as_slice() != pass_key_strides
                        || operands[10].1.strides.as_slice() != pass_key_strides))
            {
                #[cfg(feature = "instrument")]
                debug!(
                    node = output.0,
                    stage = "pass_strides",
                    ?pass_query_strides,
                    ?pass_key_strides,
                    got = ?operands[8..11].iter().map(|(_, layout, _, _)| layout.strides.clone()).collect::<Vec<_>>(),
                    ?cached_key_pass_shape,
                    ?new_key_pass_shape,
                    "cached_attention decline -- the pass-plane operands do not carry the fused kernel's assumed strides"
                );
                continue;
            }
        }
        // The pass triple is set aside here and re-appended AFTER the
        // optional `cached_len` push below -- `cpu.rs:6913-6917`'s own
        // `pass_start` reads the pass plane at index 8 when `cached_len` is
        // absent and index 9 when present, never at a fixed offset from the
        // base eight.
        let pass_operands = if pass.is_some() {
            Some(operands.split_off(8))
        } else {
            None
        };
        let stop_nodes: Vec<NodeId> = source_nodes.into_iter().chain(attention_sink).collect();
        let dependencies = attention_dependencies(program, output, &stop_nodes);
        let dependencies = dependencies
            .difference(&stop_nodes.into_iter().collect())
            .copied()
            .collect::<BTreeSet<_>>();
        if dependencies
            .iter()
            .any(|node| effective_outputs.contains(node))
        {
            #[cfg(feature = "instrument")]
            for node in &dependencies {
                if effective_outputs.contains(node) {
                    debug!(
                        node = node.0,
                        kind = "cached_attention_absorption",
                        decision = "rejected_requested_output",
                        into = output.0,
                        "attention mask dependency not absorbed -- it is a requested output"
                    );
                }
            }
            continue;
        }
        let absorbed = removable_attention_dependencies(
            program,
            consumers.get_or_init(|| program_consumers(program)),
            &dependencies,
            output,
        );
        if absorbed.is_empty() {
            #[cfg(feature = "instrument")]
            debug!(
                node = output.0,
                stage = "no_removable_dependencies",
                "cached_attention decline -- no intermediate ops become dead once this fusion absorbs its sources"
            );
            continue;
        }
        if require_output_resolved && !resolved.iter().any(|bound| bound.node == output) {
            #[cfg(feature = "instrument")]
            debug!(
                node = output.0,
                stage = "output_not_resolved",
                "cached_attention decline -- the candidate output node has no resolved binding"
            );
            continue;
        }
        // Every caller of `gqa_cached_forward_program_with_experts`
        // supplies a rank-0 "cached_len" `Op::Input` unconditionally
        // (`find_named_input`'s own doc) -- when a program predates that
        // (a hand-built test fixture with no such leaf), fall back to the
        // eight-operand, unbounded shape rather than erroring: today's
        // behavior for every caller that never opted into bucketing.
        // `cached_key_shape[0] == 0` (the very first decode step, before any
        // token is cached) is skipped even when the leaf exists: an empty
        // cached range has no padding to exclude, and giving it the ninth
        // operand anyway would make its `cached_key_rows == 0` collide with
        // `single_range_dynamic`'s own discriminator (`BoundOpKind::
        // CachedAttention`'s own doc) -- the two shapes are structurally
        // indistinguishable at that value, so this is the one case that
        // must stay eight-operand regardless of bucketing.
        if cached_key_shape[0] > 0
            && let Some(cached_len_node) = bound_cached_len
            && shapes.of(cached_len_node).is_empty()
        {
            operands.push((
                cached_len_node,
                Layout {
                    base: 0,
                    strides: SmallVec::new(),
                },
                None,
                None,
            ));
        }
        if let Some(pass_operands) = pass_operands {
            operands.extend(pass_operands);
        }
        if let Some(sink_leaf) = attention_sink {
            operands.push((
                sink_leaf,
                Layout {
                    base: 0,
                    strides: SmallVec::from_slice(&[1]),
                },
                None,
                None,
            ));
        }
        // Reached only when `softmax_weights_eligible` is `false` (every
        // branch above that sets it `true` also `continue`s, accepted or
        // declined, before falling through here) -- this is the plain
        // online-softmax `CachedAttention` kernel, unconditionally, for
        // every caller the softmax-weights arm does not claim (recurrent-interval,
        // dense, prefill, non-unity-scale sliding-pattern).
        let fused = BoundOp::new(
            output,
            DType::FLOAT32,
            shapes.of(output).to_vec(),
            BoundOpKind::CachedAttention {
                operands,
                query_rows: query_shape[0],
                cached_key_rows: cached_key_shape[0],
                new_key_rows: new_key_shape[0],
                kv_heads: query_shape[1],
                query_groups: query_shape[2],
                head_dim: total_head_dim,
                // `rotary_width` whenever no pass plane matched (every
                // non-recurrent-interval caller, `total_head_dim == rotary_width`);
                // the recurrent-interval family's own partial-rotary chain sets this strictly
                // below `head_dim` (`attention_score_sources`'s own doc).
                rotary_dim: rotary_width,
                scale: scale_value,
                cached_lower_inclusive: shift_lower_bound(cached_lower_inclusive, end_offset),
                new_upper_inclusive: end_offset,
                arithmetic: cached_attention_arithmetic(numeric_policy, program, query_even),
                attention_sink: attention_sink.is_some(),
                planes: ScorePlanes::Paired,
            },
        );
        #[cfg(feature = "instrument")]
        debug!(
            node = output.0,
            require_output_resolved,
            kv_heads = query_shape[1],
            head_dim = total_head_dim,
            "cached_attention candidate accepted"
        );
        candidates.push((fused, absorbed));
    }
    candidates
}

/// [`cached_attention_candidates`]'s counterpart for
/// [`crate::spec::append_gqa_single_range_cached_layer`]'s output shape:
/// one merged key/value range instead of a cached/new pair, so there is no
/// online-softmax combine to unwind — `attended` is a plain single-pass
/// softmax over one masked score matrix
/// (`score_even+score_odd` -> mask -> max -> sub+exp -> sum -> reciprocal ->
/// multiply -> weight the one value range), the same eight-step chain
/// [`crate::spec::append_gqa_layer`] emits for a from-scratch (no cache)
/// forward pass. The fused [`BoundOpKind::CachedAttention`] still declares
/// two key/value ranges (its only shape today, per this module's own
/// `no new BoundOpKind` constraint): the single merged range is placed in
/// the "new" slot, which already carries the causal band restricting it to
/// non-future positions, and the "cached" slot is declared with
/// `cached_key_rows: 0` rather than duplicating the merged range into it —
/// an empty range, not a live range neutered by an unreachable band. Both
/// [`crate::physical::stream_cached_attention_split_gqa`] and the Metal
/// kernel ([`crate::msl`]'s cached-attention render) treat a zero-length
/// cached range as a first-class case: nothing iterates it, rather than
/// iterating it and skipping every row via a dead-band `continue`.
#[cfg(feature = "cached-attention-streaming")]
pub(super) fn cached_attention_single_range_candidates(
    program: &[Op],
    shapes: &Shapes,
    resolved: &[BoundOp],
    effective_outputs: &[NodeId],
    numeric_policy: NumericPolicy,
    discovery: bool,
) -> Vec<(BoundOp, BTreeSet<NodeId>)> {
    let mut candidates = Vec::new();
    let consumers = core::cell::OnceCell::new();
    let first_readers = core::cell::OnceCell::new();
    for output_position in (0..program.len()).rev() {
        let output = NodeId(output_position as u32);
        let Some(tail) = softmax_tail(program, output) else {
            continue;
        };
        let scores_masked = tail.scores;
        let Some(mask_parts) = elementwise_operands(program, scores_masked, ScalarOp::Select)
        else {
            continue;
        };
        let [(mask, _), (negative_infinity, _), (scores_scaled, _)] = mask_parts else {
            continue;
        };
        let cached_len_node = exact_merged_causal_mask_cached_len(program, *mask);
        if cached_len_node.is_none() && !is_exact_causal_mask(program, *mask) {
            continue;
        }
        if constant_value(program, *negative_infinity) != Some(f32::NEG_INFINITY) {
            continue;
        }
        let Some(scaled_operands) = binary_elementwise(program, *scores_scaled, ScalarOp::Multiply)
        else {
            continue;
        };
        let scale = scaled_operands[1];
        // the dense single-range chain never carries a pass plane -- this
        // matcher's own shape is full-rotary only, per its module doc.
        let Some((query_even_grouped, query_odd_grouped, key_even, key_odd, None)) =
            attention_score_sources(program, *scores_scaled, scale)
        else {
            continue;
        };
        let Some(query_even_parts) =
            binary_elementwise(program, query_even_grouped, ScalarOp::Multiply)
        else {
            continue;
        };
        let Some(query_odd_parts) =
            binary_elementwise(program, query_odd_grouped, ScalarOp::Multiply)
        else {
            continue;
        };
        if query_even_parts[1] != query_odd_parts[1] {
            continue;
        }
        let query_even = query_even_parts[0];
        let query_odd = query_odd_parts[0];
        let value = tail.value;
        let source_nodes = [
            query_even, query_odd, key_even, key_odd, key_even, key_odd, value, value,
        ];
        let Some(terms) = rotary_term_nodes(program, *scores_scaled) else {
            continue;
        };
        let key_slot_terms = [
            None,
            None,
            Some(terms[0]),
            Some(terms[1]),
            Some(terms[0]),
            Some(terms[1]),
        ];
        let mut operands = Vec::with_capacity(source_nodes.len());
        for (slot, source) in source_nodes.into_iter().enumerate() {
            if discovery {
                operands.push((
                    source,
                    Layout {
                        base: 0,
                        strides: SmallVec::new(),
                    },
                    None,
                    None,
                ));
                continue;
            }
            let entry = match key_slot_terms.get(slot).copied().flatten() {
                Some(term) => term_operand(resolved, program, term, source),
                None => first_readers
                    .get_or_init(|| first_reader_operands(resolved, program.len()))
                    .get(source.0 as usize)
                    .copied()
                    .flatten(),
            };
            let Some((_, layout, lookup, _)) = entry else {
                operands.clear();
                break;
            };
            if lookup.is_some() || layout.strides.iter().any(|stride| *stride < 0) {
                operands.clear();
                break;
            }
            operands.push((source, layout.clone(), None, None));
        }
        if operands.len() != source_nodes.len() {
            continue;
        }
        let Some(scale_value) = constant_value(program, scale) else {
            continue;
        };
        let query_shape = shapes.of(query_even_grouped);
        let key_shape = shapes.of(key_even);
        let value_shape = shapes.of(value);
        let Some(head_dim) = query_shape[3].checked_mul(2) else {
            continue;
        };
        if query_shape.len() != 4
            || key_shape.len() != 3
            || value_shape.len() != 3
            || query_shape[1] != key_shape[1]
            || key_shape[1] != value_shape[1]
            || key_shape[0] != value_shape[0]
            || value_shape[2] != head_dim
            || shapes.of(output) != [query_shape[0], query_shape[1], query_shape[2], head_dim]
            || key_shape[0] < query_shape[0]
        {
            continue;
        }
        // `key_shape[0]` (`t`, the whole merged range) minus `query_shape[0]`
        // (`s`, this call's own new positions) equals `cached_len` only when
        // `t` is exactly the merged length -- true for a plain evaluate, but
        // `kv-capacity-bucket` widens `t` to `ceil(merged_len /
        // bucket_tokens) * bucket_tokens`, so this difference silently
        // becomes `bucket - new_count`, larger than the real `cached_len` by
        // the padding. The band this feeds must therefore come from the
        // `cached_len` VALUE itself -- the same per-call `Op::Input`
        // `causal_mask_merged`'s query side already adds
        // (`exact_merged_causal_mask_cached_len` captured it above as
        // `cached_len_node`) -- carried through as this op's ninth operand
        // and read at execution time, never baked from a shape difference.
        if cached_len_node.is_some_and(|node| !shapes.of(node).is_empty()) {
            continue;
        }
        let cached_len_operand = cached_len_node.map(|node| {
            (
                node,
                Layout {
                    base: 0,
                    strides: SmallVec::new(),
                },
                None,
                None,
            )
        });
        let pair_dim = query_shape[3];
        // Rank 5, matching `key_strides`/`value_strides` below: the fused
        // reduce's own iteration space is `[s, t, kv_heads, query_groups,
        // pair_dim]`, and query -- which carries no `t` axis of its own --
        // reads it broadcast (stride 0) at index 1, the same way key/value
        // already declare their own missing axes (`s` at index 0,
        // `query_groups` at index 3) as explicit zero strides rather than
        // omitting them from the array.
        let query_strides = [
            (query_shape[1] * query_shape[2] * pair_dim) as i64,
            0i64,
            (query_shape[2] * pair_dim) as i64,
            pair_dim as i64,
            1i64,
        ];
        let key_strides = [
            0i64,
            (query_shape[1] * pair_dim) as i64,
            pair_dim as i64,
            0,
            1,
        ];
        let value_strides = [
            0i64,
            (query_shape[1] * query_shape[3] * 2) as i64,
            (query_shape[3] * 2) as i64,
            0,
            1,
        ];
        if !discovery
            && (operands[0].1.strides.as_slice() != query_strides
                || operands[1].1.strides.as_slice() != query_strides
                || operands[2].1.strides.as_slice() != key_strides
                || operands[3].1.strides.as_slice() != key_strides
                || operands[4].1.strides.as_slice() != key_strides
                || operands[5].1.strides.as_slice() != key_strides
                || operands[6].1.strides.as_slice() != value_strides
                || operands[7].1.strides.as_slice() != value_strides)
        {
            continue;
        }
        let dependencies = attention_dependencies(program, output, &source_nodes);
        // `cached_len_node` sits on the same mask-chain path `source_nodes`
        // already gets excluded from -- it is about to become this op's own
        // ninth operand, so it must never be classified as absorbed
        // (removed) the way the rest of the mask arithmetic is.
        let dependencies = dependencies
            .difference(&source_nodes.into_iter().collect())
            .copied()
            .filter(|node| Some(*node) != cached_len_node)
            .collect::<BTreeSet<_>>();
        if dependencies
            .iter()
            .any(|node| effective_outputs.contains(node))
        {
            #[cfg(feature = "instrument")]
            for node in &dependencies {
                if effective_outputs.contains(node) {
                    debug!(
                        node = node.0,
                        kind = "cached_attention_absorption",
                        decision = "rejected_requested_output",
                        into = output.0,
                        "attention mask dependency not absorbed -- it is a requested output"
                    );
                }
            }
            continue;
        }
        let absorbed = removable_attention_dependencies(
            program,
            consumers.get_or_init(|| program_consumers(program)),
            &dependencies,
            output,
        );
        if absorbed.is_empty() {
            continue;
        }
        if !discovery && !resolved.iter().any(|bound| bound.node == output) {
            continue;
        }
        operands.extend(cached_len_operand);
        let fused = BoundOp::new(
            output,
            DType::FLOAT32,
            shapes.of(output).to_vec(),
            BoundOpKind::CachedAttention {
                operands,
                query_rows: query_shape[0],
                // no separate cached range exists for a merged buffer -- see
                // this function's own doc; `cached_key_rows: 0` makes the
                // kernel's cached half a first-class empty range instead of
                // a live range neutered by an unreachable band sentinel.
                cached_key_rows: 0,
                new_key_rows: key_shape[0],
                kv_heads: query_shape[1],
                query_groups: query_shape[2],
                head_dim,
                // this matcher recognizes only the flat two-term score
                // (`attention_score_sources`'s own doc) -- full rotary,
                // never a pass plane.
                rotary_dim: head_dim,
                scale: scale_value,
                cached_lower_inclusive: i64::MIN,
                new_upper_inclusive: 0,
                arithmetic: cached_attention_arithmetic(numeric_policy, program, query_even),
                attention_sink: false,
                planes: ScorePlanes::Paired,
            },
        );
        candidates.push((fused, absorbed));
    }
    candidates
}

/// What [`softmax_tail`] finds under an attended reduce: the value node the probabilities weight,
/// and the score node the softmax normalizes.
#[cfg(feature = "cached-attention-streaming")]
struct SoftmaxTail {
    value: NodeId,
    scores: NodeId,
}

/// The softmax-and-weight walk both single-range matchers share, from the attended reduce down:
/// `attended = sum(probabilities * value)`, `probabilities = weights * reciprocal(sum(weights))`,
/// `weights = exp(scores - max(scores))`. Everything above `scores` (mask, scale, the score
/// product) is the caller's own shape, so this stops there.
#[cfg(feature = "cached-attention-streaming")]
fn softmax_tail(program: &[Op], attended: NodeId) -> Option<SoftmaxTail> {
    let attended_product = reduced_source(program, attended, ScalarOp::Add, ReduceInit::Zero)?;
    let attended_parts = binary_elementwise(program, attended_product, ScalarOp::Multiply)?;
    let probabilities_parts = binary_elementwise(program, attended_parts[0], ScalarOp::Multiply)?;
    let weight_sum = unary_elementwise(program, probabilities_parts[1], ScalarOp::Reciprocal)?;
    let weights = reduced_source(program, weight_sum, ScalarOp::Add, ReduceInit::Zero)?;
    if weights != probabilities_parts[0] {
        return None;
    }
    let shifted = unary_elementwise(program, weights, ScalarOp::Exponential)?;
    let shifted_parts = binary_elementwise(program, shifted, ScalarOp::Subtract)?;
    let scores_from_max = reduced_source(
        program,
        shifted_parts[1],
        ScalarOp::Maximum,
        ReduceInit::NegativeInfinity,
    )?;
    (scores_from_max == shifted_parts[0]).then_some(SoftmaxTail {
        value: attended_parts[1],
        scores: shifted_parts[0],
    })
}

/// Whether `layout` reads a `[rows, heads, width]` plane either as that natural row-major tensor
/// (`natural`) or through the `[heads, query rows, key rows, width]` iteration space the fused
/// score reduce declares (`iteration`), starting at element zero.
#[cfg(feature = "cached-attention-streaming")]
fn reads_whole_plane(layout: &Layout, natural: [i64; 3], iteration: [i64; 4]) -> bool {
    layout.base == 0
        && (layout.strides.as_slice() == natural || layout.strides.as_slice() == iteration)
}

/// [`cached_attention_single_range_candidates`]'s counterpart for
/// [`crate::spec::non_causal_attention_heads`] with one `(q, k)` term: an encoder's
/// self-attention, no mask and no rotation. The anchor is the trailing `Identity` permute that
/// restores `[s, heads, d]`; under it sits the shared [`softmax_tail`] and a bare
/// `Reduce(Add)` of `(q * inv) * k`, whose `inv` constant becomes the op's `scale`.
///
/// Binds as one [`BoundOpKind::CachedAttention`] with [`ScorePlanes::Whole`]: the query, key and
/// value each appear twice (slots 0/1, 2..6, 6/7), `cached_key_rows` is `0` and every one of the
/// `t` keys is in the new range. `new_upper_inclusive` is `t`, never `i64::MAX`, because a
/// row-tiled kernel computes `last_row + new_upper + 1`.
///
/// Three data gates, no model or backend branch: the policy must grant `flash_narrowing`, the
/// backend's [`Executes`] must hold [`Form::WholeAttention`], and every non-constant node of the
/// chain must be absorbable. A chain whose scores or probabilities have a reader outside it
/// (what a backward pass keeps) is declined whole, so a training-shaped program stays unfused.
#[cfg(feature = "cached-attention-streaming")]
pub(super) fn cached_attention_non_causal_candidates(
    program: &[Op],
    shapes: &Shapes,
    resolved: &[BoundOp],
    effective_outputs: &[NodeId],
    numeric_policy: NumericPolicy,
    executes: &Executes,
    discovery: bool,
) -> Vec<(BoundOp, BTreeSet<NodeId>)> {
    let mut candidates = Vec::new();
    if !numeric_policy.flash_narrowing || !executes.forms.contains(Form::WholeAttention) {
        return candidates;
    }
    let consumers = core::cell::OnceCell::new();
    let first_readers = core::cell::OnceCell::new();
    for output_position in (0..program.len()).rev() {
        let output = NodeId(output_position as u32);
        let Some(attended) = unary_elementwise(program, output, ScalarOp::Identity) else {
            continue;
        };
        let Some(tail) = softmax_tail(program, attended) else {
            continue;
        };
        let Some(product) = reduced_source(program, tail.scores, ScalarOp::Add, ReduceInit::Zero)
        else {
            continue;
        };
        let Some([scaled_query, key]) = binary_elementwise(program, product, ScalarOp::Multiply)
        else {
            continue;
        };
        let Some([query, inverse]) = binary_elementwise(program, scaled_query, ScalarOp::Multiply)
        else {
            continue;
        };
        let Some(scale_value) = constant_value(program, inverse) else {
            continue;
        };
        let value = tail.value;
        let (query_shape, key_shape, value_shape) =
            (shapes.of(query), shapes.of(key), shapes.of(value));
        let [rows, heads, head_dim] = *query_shape else {
            continue;
        };
        let [key_rows, key_heads, key_dim] = *key_shape else {
            continue;
        };
        let [value_rows, value_heads, value_dim] = *value_shape else {
            continue;
        };
        if key_heads != heads
            || value_heads != heads
            || key_dim != head_dim
            || value_dim != head_dim
            || value_rows != key_rows
            || head_dim == 0
            || shapes.of(attended) != [heads, rows, head_dim]
            || shapes.of(output) != [rows, heads, head_dim]
        {
            continue;
        }
        let Ok(new_upper) = i64::try_from(key_rows) else {
            continue;
        };
        let source_nodes = [query, query, key, key, key, key, value, value];
        let width = (heads * head_dim) as i64;
        let unit = head_dim as i64;
        let natural = [width, unit, 1];
        let query_iteration = [unit, width, 0, 1];
        let key_iteration = [unit, 0, width, 1];
        let mut operands = Vec::with_capacity(source_nodes.len());
        for (slot, source) in source_nodes.into_iter().enumerate() {
            let layout = if discovery {
                Layout {
                    base: 0,
                    strides: SmallVec::new(),
                }
            } else {
                let entry = match slot {
                    0 | 1 => first_readers
                        .get_or_init(|| first_reader_operands(resolved, program.len()))
                        .get(source.0 as usize)
                        .copied()
                        .flatten(),
                    2..=5 => term_operand(resolved, program, tail.scores, source),
                    _ => term_operand(resolved, program, attended, source),
                };
                let iteration = if slot < 2 {
                    query_iteration
                } else {
                    key_iteration
                };
                match entry {
                    Some((_, layout, None, _)) if reads_whole_plane(layout, natural, iteration) => {
                        layout.clone()
                    }
                    _ => break,
                }
            };
            operands.push((source, layout, None, None));
        }
        if operands.len() != source_nodes.len() {
            continue;
        }
        let dependencies = attention_dependencies(program, output, &source_nodes);
        let dependencies = dependencies
            .difference(&source_nodes.into_iter().collect())
            .copied()
            .collect::<BTreeSet<_>>();
        if dependencies
            .iter()
            .any(|node| effective_outputs.contains(node))
        {
            continue;
        }
        let absorbed = removable_attention_dependencies(
            program,
            consumers.get_or_init(|| program_consumers(program)),
            &dependencies,
            output,
        );
        // a shared constant (the scale every layer reads) may stay; any other reader outside the
        // chain means the intermediates are needed elsewhere, so fusing would only duplicate them
        let kept_by_others = dependencies.iter().any(|node| {
            !absorbed.contains(node)
                && !matches!(program.get(node.0 as usize), Some(Op::Constant { .. }))
        });
        if absorbed.is_empty() || kept_by_others {
            continue;
        }
        if !discovery && !resolved.iter().any(|bound| bound.node == output) {
            continue;
        }
        let fused = BoundOp::new(
            output,
            program[output_position].dtype(),
            shapes.of(output).to_vec(),
            BoundOpKind::CachedAttention {
                operands,
                query_rows: rows,
                cached_key_rows: 0,
                new_key_rows: key_rows,
                kv_heads: heads,
                query_groups: 1,
                head_dim,
                rotary_dim: head_dim,
                scale: scale_value,
                cached_lower_inclusive: i64::MIN,
                new_upper_inclusive: new_upper,
                arithmetic: CachedAttentionArithmetic::default(),
                attention_sink: false,
                planes: ScorePlanes::Whole,
            },
        );
        candidates.push((fused, absorbed));
    }
    candidates
}

/// For every node some resolved op reads, the first operand entry (in
/// `resolved` order) that reads it -- what a linear `find` over every op's
/// operands would return, built once. Each fusion candidate looks up eight
/// to eleven sources this way, and the scan it replaces walked every operand
/// of every resolved op per source per candidate.
#[cfg(feature = "cached-attention-streaming")]
fn first_reader_operands(resolved: &[BoundOp], nodes: usize) -> Vec<Option<&BoundOperand>> {
    let mut first = alloc::vec![None; nodes];
    for operand in resolved.iter().flat_map(|bound| bound.operands().iter()) {
        if let Some(slot) = first.get_mut(operand.0.0 as usize) {
            slot.get_or_insert(operand);
        }
    }
    first
}

#[cfg(feature = "cached-attention-streaming")]
pub(super) fn attention_dependencies(
    program: &[Op],
    output: NodeId,
    sources: &[NodeId],
) -> BTreeSet<NodeId> {
    let source_set: BTreeSet<NodeId> = sources.iter().copied().collect();
    let mut visited = BTreeSet::new();
    let mut pending = vec![output];
    while let Some(node) = pending.pop() {
        if !visited.insert(node) || source_set.contains(&node) {
            continue;
        }
        match program.get(node.0 as usize) {
            Some(Op::Elementwise { operands, .. }) => {
                pending.extend(operands.iter().map(|(source, _)| *source));
            }
            Some(Op::Reduce(reduce)) => pending.push(reduce.operand),
            Some(Op::Input { .. }) | Some(Op::Iota { .. }) | Some(Op::Constant { .. }) | None => {}
        }
    }
    visited.remove(&output);
    visited
}

#[cfg(feature = "cached-attention-streaming")]
pub(super) fn has_external_attention_consumer(
    consumers: &ProgramConsumers,
    dependencies: &BTreeSet<NodeId>,
    dependency: NodeId,
    output: NodeId,
) -> bool {
    consumers
        .get(&dependency)
        .unwrap_or_default()
        .iter()
        .any(|consumer| !dependencies.contains(consumer) && *consumer != output)
}

/// Reverse edges in program order. Repeated reads are retained so the
/// routing matcher sees every use. Attention asks only whether any reader
/// is external. Both borrow a slice without allocating per source node.
pub(super) struct ProgramConsumers {
    offsets: Vec<usize>,
    readers: Vec<NodeId>,
}

impl ProgramConsumers {
    pub(super) fn get(&self, node: &NodeId) -> Option<&[NodeId]> {
        let [start, end, ..] = self.offsets.get(node.0 as usize..)? else {
            return None;
        };
        (start != end).then(|| &self.readers[*start..*end])
    }
}

pub(super) fn program_consumers(program: &[Op]) -> ProgramConsumers {
    // Prefix sums give exclusive ends. Fill backwards so each end becomes
    // the start of the same row, leaving the final sentinel unchanged.
    let mut offsets = alloc::vec![0usize; program.len() + 1];
    for source in program.iter().flat_map(Op::iter_dependencies) {
        if let Some(count) = offsets[..program.len()].get_mut(source.0 as usize) {
            *count += 1;
        }
    }
    let mut total = 0;
    for end in &mut offsets {
        total += *end;
        *end = total;
    }
    let mut readers = alloc::vec![NodeId(0); total];
    for (position, op) in program.iter().enumerate().rev() {
        for source in op.iter_dependencies() {
            if let Some(cursor) = offsets[..program.len()].get_mut(source.0 as usize) {
                *cursor -= 1;
                readers[*cursor] = NodeId(position as u32);
            }
        }
    }
    ProgramConsumers { offsets, readers }
}

#[cfg(feature = "cached-attention-streaming")]
pub(super) fn removable_attention_dependencies(
    program: &[Op],
    consumers: &ProgramConsumers,
    dependencies: &BTreeSet<NodeId>,
    output: NodeId,
) -> BTreeSet<NodeId> {
    let mut retained = dependencies
        .iter()
        .copied()
        .filter(|node| has_external_attention_consumer(consumers, dependencies, *node, output))
        .collect::<BTreeSet<_>>();
    let mut changed = true;
    while changed {
        changed = false;
        for node in retained.clone() {
            let ancestors = match program.get(node.0 as usize) {
                Some(Op::Elementwise { operands, .. }) => {
                    operands.iter().map(|(source, _)| *source).collect()
                }
                Some(Op::Reduce(reduce)) => vec![reduce.operand],
                Some(Op::Input { .. })
                | Some(Op::Iota { .. })
                | Some(Op::Constant { .. })
                | None => Vec::new(),
            };
            for ancestor in ancestors {
                if dependencies.contains(&ancestor) && retained.insert(ancestor) {
                    changed = true;
                }
            }
        }
    }
    dependencies.difference(&retained).copied().collect()
}

/// Whether every reader of the K/V cache inputs `is_kv_input` accepts is a fused
/// [`BoundOpKind::CachedAttention`], whose runtime bound excludes the pad rows of a bucketed
/// range. A program with no such input, no fused reader, a reader of another kind, or a K/V
/// input that is itself an output must bind its cached range exact. Backend independent: every
/// backend that renders the fused op asks this one question to decide KV padding.
pub fn kv_read_only_by_fused_attention(
    program: &[Op],
    resolved: &[BoundOp],
    outputs: &[NodeId],
    is_kv_input: impl Fn(&str) -> bool,
) -> bool {
    let kv_nodes: BTreeSet<NodeId> = program
        .iter()
        .enumerate()
        .filter_map(|(index, op)| match op {
            Op::Input {
                name: Some(name), ..
            } if is_kv_input(name) => Some(NodeId(index as u32)),
            _ => None,
        })
        .collect();
    let is_fused = |bound: &&BoundOp| matches!(bound.kind, BoundOpKind::CachedAttention { .. });
    let fused_readers = resolved.iter().filter(is_fused).count();
    let other_reader = resolved
        .iter()
        .filter(|bound| !is_fused(bound))
        .flat_map(BoundOp::all_read_sources)
        .any(|(node, _, _, _)| kv_nodes.contains(node));
    let kv_is_output = outputs.iter().any(|node| kv_nodes.contains(node));
    !kv_nodes.is_empty() && fused_readers > 0 && !other_reader && !kv_is_output
}

/// [`kv_read_only_by_fused_attention`] decided from the program alone, without binding it: the
/// fusion candidates are the ones discovery finds, and a reader is any program op the fusion does
/// not absorb. An op that bind would drop as dead still counts as a reader, so the answer can only
/// be more conservative (exact binding), never grant padding the bound graph would refuse.
#[cfg(feature = "cached-attention-streaming")]
pub fn kv_read_only_by_fused_attention_in_program(
    program: &[Op],
    shapes: &Shapes,
    outputs: &[NodeId],
    numeric_policy: NumericPolicy,
    is_kv_input: impl Fn(&str) -> bool,
) -> bool {
    kv_read_only_by_fused_attention_for_target(
        program,
        shapes,
        outputs,
        numeric_policy,
        &Executes::CPU,
        is_kv_input,
    )
}

/// [`kv_read_only_by_fused_attention_in_program`] against the forms one driver actually
/// executes. A target that does not grant [`Form::CachedAttention`] has no fused reader to
/// absorb a KV input, so its answer is `false` before discovery runs: padding a range a HIP
/// or wgpu plan will read through the unfused chain is never safe.
#[cfg(feature = "cached-attention-streaming")]
pub fn kv_read_only_by_fused_attention_for_target(
    program: &[Op],
    shapes: &Shapes,
    outputs: &[NodeId],
    numeric_policy: NumericPolicy,
    executes: &Executes,
    is_kv_input: impl Fn(&str) -> bool,
) -> bool {
    if !executes.forms.contains(Form::CachedAttention) {
        return false;
    }
    let kv_nodes: BTreeSet<NodeId> = program
        .iter()
        .enumerate()
        .filter_map(|(index, op)| match op {
            Op::Input {
                name: Some(name), ..
            } if is_kv_input(name) => Some(NodeId(index as u32)),
            _ => None,
        })
        .collect();
    let mut candidates = cached_attention_candidates(
        program,
        shapes,
        &[],
        outputs,
        false,
        (numeric_policy, executes),
        true,
    );
    candidates.extend(cached_attention_single_range_candidates(
        program,
        shapes,
        &[],
        outputs,
        numeric_policy,
        true,
    ));
    let covered: BTreeSet<NodeId> = candidates
        .iter()
        .flat_map(|(fused, absorbed)| absorbed.iter().copied().chain([fused.node]))
        .collect();
    let other_reader = program.iter().enumerate().any(|(index, op)| {
        !covered.contains(&NodeId(index as u32))
            && op.dependencies().iter().any(|node| kv_nodes.contains(node))
    });
    let kv_is_output = outputs.iter().any(|node| kv_nodes.contains(node));
    !kv_nodes.is_empty() && !candidates.is_empty() && !other_reader && !kv_is_output
}

/// llama.cpp's default flash arithmetic unless the policy grants the f32 online kernel.
#[cfg(feature = "cached-attention-streaming")]
fn cached_attention_arithmetic(
    numeric_policy: NumericPolicy,
    program: &[Op],
    rotated_query: NodeId,
) -> CachedAttentionArithmetic {
    if numeric_policy.flash_narrowing {
        CachedAttentionArithmetic::OnlineF32
    } else {
        CachedAttentionArithmetic::LlamaFlash {
            interleaved: rope_pairs_are_interleaved(program, rotated_query),
        }
    }
}

/// RoPE's first output reads its source through `2*i` for interleaved pairs and `i` for split halves
/// (`RopePairing::offsets`), so the index map says which order the head vector lies in memory.
#[cfg(feature = "cached-attention-streaming")]
fn rope_pairs_are_interleaved(program: &[Op], rotated_first: NodeId) -> bool {
    let Some(difference) = binary_elementwise(program, rotated_first, ScalarOp::Subtract) else {
        return false;
    };
    let Some([(_, source_map), ..]) =
        elementwise_operands(program, difference[0], ScalarOp::Multiply)
    else {
        return false;
    };
    source_map
        .affine()
        .axes
        .last()
        .is_some_and(|axis| axis.terms.iter().any(|term| term.coeff == 2))
}

#[cfg(test)]
mod kv_padding_tests {
    use super::*;

    fn kv_program() -> Vec<Op> {
        ["kv_cache.0.k_even", "kv_cache.0.v", "token_embedding"]
            .map(|name| Op::Input {
                dtype: DType::FLOAT32,
                shape: Vec::new(),
                name: Some(name.to_string()),
            })
            .to_vec()
    }

    fn reader(kind: BoundOpKind, node: u32) -> BoundOp {
        BoundOp::new(NodeId(node), DType::FLOAT32, vec![1], kind)
    }

    fn operands_over(nodes: &[u32]) -> Vec<BoundOperand> {
        nodes
            .iter()
            .map(|index| {
                let layout = Layout {
                    base: 0,
                    strides: vec![1_i64].into(),
                };
                (NodeId(*index), layout, None, None)
            })
            .collect()
    }

    fn fused_attention(node: u32, nodes: &[u32]) -> BoundOp {
        reader(
            BoundOpKind::CachedAttention {
                operands: operands_over(nodes),
                query_rows: 1,
                cached_key_rows: 32,
                new_key_rows: 1,
                kv_heads: 1,
                query_groups: 8,
                head_dim: 256,
                rotary_dim: 256,
                scale: 1.0,
                cached_lower_inclusive: i64::MIN,
                new_upper_inclusive: 0,
                arithmetic: CachedAttentionArithmetic::OnlineF32,
                attention_sink: false,
                planes: ScorePlanes::Paired,
            },
            node,
        )
    }

    fn unfused_reader(node: u32, nodes: &[u32]) -> BoundOp {
        reader(
            BoundOpKind::Elementwise {
                body: ComposedBody { steps: Vec::new() },
                operands: operands_over(nodes),
            },
            node,
        )
    }

    fn is_kv(name: &str) -> bool {
        name.starts_with("kv_cache.")
    }

    #[test]
    fn padding_is_granted_when_only_fused_attention_reads_the_kv_inputs() {
        let resolved = vec![fused_attention(3, &[0, 1, 2]), unfused_reader(4, &[2, 3])];

        assert!(kv_read_only_by_fused_attention(
            &kv_program(),
            &resolved,
            &[NodeId(4)],
            is_kv
        ));
    }

    #[test]
    fn padding_is_refused_when_an_unfused_op_reads_a_kv_input() {
        let resolved = vec![fused_attention(3, &[0, 1, 2]), unfused_reader(4, &[1, 3])];

        assert!(!kv_read_only_by_fused_attention(
            &kv_program(),
            &resolved,
            &[NodeId(4)],
            is_kv
        ));
    }

    #[test]
    fn padding_is_refused_when_no_fused_attention_reads_the_kv_inputs() {
        let resolved = vec![unfused_reader(4, &[2])];

        assert!(!kv_read_only_by_fused_attention(
            &kv_program(),
            &resolved,
            &[NodeId(4)],
            is_kv
        ));
    }

    #[test]
    fn padding_is_refused_when_a_kv_input_is_a_plan_output() {
        let resolved = vec![fused_attention(3, &[0, 1, 2])];

        assert!(!kv_read_only_by_fused_attention(
            &kv_program(),
            &resolved,
            &[NodeId(0)],
            is_kv
        ));
    }
}

#[cfg(all(test, feature = "std"))]
mod packed_addressing_tests {
    use super::*;
    use crate::Executes;
    use crate::cpu::QuantizedBlock;
    use crate::op::{Extent, append};
    use proxima_numeric::Numerics;

    const TOKENS: u32 = 2;
    const IN_DIM: u32 = 256;
    const ROWS: u32 = 3;

    fn packed_formats() -> Vec<NumericFormat> {
        NumericFormat::ALL
            .into_iter()
            .filter(|format| format.block_layout().is_some())
            .collect()
    }

    fn formats_with_packed(program: &[Op], packed: NodeId, format: NumericFormat) -> LeafFormats {
        let blocks: Vec<QuantizedBlock> = crate::block_node_ids(program)
            .iter()
            .map(|node| {
                if *node == packed {
                    QuantizedBlock::Packed {
                        codec: format,
                        bytes: &[],
                    }
                } else {
                    QuantizedBlock::Int32(&[])
                }
            })
            .collect();
        LeafFormats::from_blocks(program, &blocks)
    }

    fn view_of(program: &mut Vec<Op>, dtype: DType, source: NodeId, body: ScalarOp) -> NodeId {
        append(
            program,
            Op::Elementwise {
                dtype,
                body,
                operands: vec![(source, IndexMap::Affine(map::projection(2, &[0, 1])))],
                name: None,
            },
        )
    }

    fn contraction_over(program: &mut Vec<Op>, dense: DType, weight_side: NodeId) -> NodeId {
        let activation = append(
            program,
            Op::Input {
                dtype: dense,
                shape: vec![Extent::Static(TOKENS), Extent::Static(IN_DIM)],
                name: None,
            },
        );
        let product = append(
            program,
            Op::Elementwise {
                dtype: dense,
                body: ScalarOp::Multiply,
                operands: vec![
                    (weight_side, IndexMap::Affine(map::projection(3, &[1, 2]))),
                    (activation, IndexMap::Affine(map::projection(3, &[0, 1]))),
                ],
                name: None,
            },
        );
        append(
            program,
            Op::Reduce(Reduce {
                dtype: dense,
                body: ScalarOp::Add,
                init: ReduceInit::Zero,
                operand: product,
                in_map: IndexMap::Affine(map::projection(3, &[0, 1, 2])),
                out_map: IndexMap::Affine(map::projection(3, &[0, 2])),
                keep: Keep::Reduce,
                name: None,
            }),
        )
    }

    fn contraction_weight(program: &mut Vec<Op>, leaf: DType) -> NodeId {
        append(
            program,
            Op::Input {
                dtype: leaf,
                shape: vec![Extent::Static(IN_DIM), Extent::Static(ROWS)],
                name: None,
            },
        )
    }

    fn weight_layout_in(bound: &[BoundOp], reader: NodeId, weight: NodeId) -> Option<Layout> {
        let (_, layout, ..) = bound
            .iter()
            .find(|op| op.node == reader)?
            .operands()
            .iter()
            .find(|(node, ..)| *node == weight)?;
        Some(layout.clone())
    }

    fn reference_dtypes() -> Option<(DType, DType)> {
        let numerics = Numerics::default();
        Some((
            numerics.activation.to_dtype()?,
            numerics.weights.to_dtype()?,
        ))
    }

    #[test]
    fn a_materialized_packed_product_addresses_its_leaf_at_the_native_packed_strides() {
        let (dense, leaf) = reference_dtypes().expect("the reference numerics name scalar formats");
        let mut checked = 0;
        for format in packed_formats() {
            let mut program = Vec::new();
            let weight = contraction_weight(&mut program, leaf);
            let view = view_of(&mut program, dense, weight, ScalarOp::Identity);
            let sum = contraction_over(&mut program, dense, view);
            let shapes = shape::infer(&program, &[]).expect("the contraction infers");
            let formats = formats_with_packed(&program, weight, format);
            let mut bound = bind_with_fusion_and_leaf_formats(
                &program,
                &shapes,
                &[view, sum],
                false,
                NumericPolicy::bit_exact(),
                &formats,
                &Executes::CPU,
            )
            .expect("the contraction binds");

            correct_packed_matmul_layouts(&mut bound).expect("the roles are derivable");

            let layout =
                weight_layout_in(&bound, view, weight).expect("the view reads the packed leaf");
            assert_eq!(
                layout.stride(0),
                1,
                "{format:?}: the contraction axis is contiguous"
            );
            assert_eq!(
                layout.stride(1),
                i64::from(IN_DIM),
                "{format:?}: a row is one whole contraction run"
            );
            checked += 1;
        }
        assert!(checked > 0, "some numeric format has a block layout");
    }

    #[test]
    fn the_roles_reach_a_packed_leaf_through_a_chain_of_elementwise_producers() {
        let (dense, leaf) = reference_dtypes().expect("the reference numerics name scalar formats");
        let mut program = Vec::new();
        let weight = contraction_weight(&mut program, leaf);
        let view = view_of(&mut program, dense, weight, ScalarOp::Identity);
        let negated = view_of(&mut program, dense, view, ScalarOp::Negate);
        let sum = contraction_over(&mut program, dense, negated);
        let shapes = shape::infer(&program, &[]).expect("the chain infers");
        let format = packed_formats()[0];
        let formats = formats_with_packed(&program, weight, format);
        let mut bound = bind_unfused(
            &program,
            &shapes,
            &[sum],
            NumericPolicy::bit_exact(),
            &formats,
        )
        .expect("the chain binds");

        correct_packed_matmul_layouts(&mut bound).expect("the roles are derivable");

        let layout =
            weight_layout_in(&bound, view, weight).expect("the view reads the packed leaf");
        assert_eq!(layout.stride(0), 1, "the contraction axis is contiguous");
        assert_eq!(
            layout.stride(1),
            i64::from(IN_DIM),
            "a row is one whole contraction run"
        );
    }

    #[test]
    fn a_sliding_window_read_of_a_packed_leaf_is_refused_because_its_roles_are_not_derivable() {
        let (dense, leaf) = reference_dtypes().expect("the reference numerics name scalar formats");
        let mut program = Vec::new();
        let weight = append(
            &mut program,
            Op::Input {
                dtype: leaf,
                shape: vec![Extent::Static(6)],
                name: None,
            },
        );
        let window = append(
            &mut program,
            Op::Elementwise {
                dtype: dense,
                body: ScalarOp::Identity,
                operands: vec![(weight, IndexMap::Affine(map::projection(1, &[0])))],
                name: None,
            },
        );
        let activation = append(
            &mut program,
            Op::Input {
                dtype: dense,
                shape: vec![Extent::Static(3), Extent::Static(4)],
                name: None,
            },
        );
        let sliding = IndexMap::Affine(map::affine(
            2,
            &[(&[AxisTerm::scaled(0, 1), AxisTerm::scaled(1, 1)], 0)],
        ));
        let product = append(
            &mut program,
            Op::Elementwise {
                dtype: dense,
                body: ScalarOp::Multiply,
                operands: vec![
                    (window, sliding),
                    (activation, IndexMap::Affine(map::projection(2, &[0, 1]))),
                ],
                name: None,
            },
        );
        let sum = append(
            &mut program,
            Op::Reduce(Reduce {
                dtype: dense,
                body: ScalarOp::Add,
                init: ReduceInit::Zero,
                operand: product,
                in_map: IndexMap::Affine(map::projection(2, &[0, 1])),
                out_map: IndexMap::Affine(map::projection(2, &[0])),
                keep: Keep::Reduce,
                name: None,
            }),
        );
        let shapes = shape::infer(&program, &[]).expect("the window infers");
        let formats = formats_with_packed(&program, weight, packed_formats()[0]);
        let mut bound = bind_unfused(
            &program,
            &shapes,
            &[sum],
            NumericPolicy::bit_exact(),
            &formats,
        )
        .expect("the window binds");

        let refusal = correct_packed_matmul_layouts(&mut bound)
            .expect_err("an axis matching nothing in its consumer has no role");

        assert!(
            matches!(refusal, TensorError::NotLowerable { node, .. } if node == window),
            "the refusal names the producer node: {refusal:?}"
        );
    }
}

#[cfg(feature = "cached-attention-streaming")]
pub(super) fn split_decode_admitted(policy: NumericPolicy) -> bool {
    admit(policy, NumericRewrite::ContextSplitMerge).is_ok()
        && admit(policy, NumericRewrite::TreeReduce).is_ok()
}
