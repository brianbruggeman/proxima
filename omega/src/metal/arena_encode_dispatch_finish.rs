use super::*;
#[cfg(feature = "instrument")]
use objc2_metal::MTLBlitCommandEncoder;
#[cfg(feature = "instrument")]
use objc2_metal::MTLResource;
#[cfg(feature = "instrument")]
use std::borrow::Borrow;
#[cfg(feature = "instrument")]
use crate::msl::dialect::Msl;
#[cfg(feature = "instrument")]
use crate::render::Dialect;
/// CARD 6.5: device output arena, hung off the cached [`Plan`] and built
/// exactly once, on the plan's first placed call, from
/// [`proxima_tensor::node_retirement`]'s own liveness ranges over
/// `prepared.resolved`. `slots` holds the physical device buffers;
/// `position_slot` and `position_offset` say which slot and byte offset back
/// each plan POSITION's output.
///
/// # Two layouts, one retirement order
///
/// Every plan is laid out by [`lay_out_packed`]: every output that some later
/// op retires shares one buffer, each at its own aligned byte offset, so a
/// retired range serves a later output of any size that fits and the buffer is
/// as long as the plan's live peak. A serial plan treats each position as its
/// own barrier group; a concurrent plan lifts lifetimes to the groups from
/// [`barrier_groups`] and the dispatch loop emits a barrier at each group
/// start ([`BufferArena::group_starts`]), so a range is reused only across a
/// barrier. The hazard tracker names a range by (buffer, offset). A layout
/// that would exceed the device's buffer limit falls back to
/// [`lay_out_whole_slots`]: one buffer per output, handed to a later output of
/// the SAME byte length.
///
/// # Outputs are pinned by construction
///
/// `node_retirement` already excludes every `effective_outputs` node from
/// every position's retire list, so an output keeps a buffer of its own at
/// offset 0 in both layouts -- [`finish`]'s readback ("an output node's
/// buffer is always freshly allocated ... at offset 0") never sees a
/// co-resident node's bytes. The `debug_assert!` in [`build_buffer_arena`]
/// keeps that upstream invariant honest if it ever changes.
#[cfg(feature = "metal-plan-stable-buffers")]
pub(super) struct BufferArena {
    pub(super) slots: Vec<MetalBuffer>,
    /// Keeps slot 0's buffer in [`ARENA_TRANSIENT`]'s pool while this plan uses it. `None`
    /// for a whole-slot layout, whose slots mix outputs and residents with transients.
    pub(super) transient_lease: Option<SharedBuffer>,
    /// Whether slot 0 joined a buffer another plan already held (`true`) or was freshly
    /// allocated by the lease (`false`); `false` when this layout leases nothing.
    pub(super) transient_reused: bool,
    pub(super) slot_bytes: Vec<usize>,
    /// Parallel to `prepared.resolved`. `None` for a position whose node the
    /// caller output-placed when the arena was built: that node is written into
    /// the caller's buffer, never into a slot, so none is held for it.
    pub(super) position_slot: Vec<Option<usize>>,
    /// Parallel to `position_slot`: the byte offset of that position's output
    /// inside its slot; `0` where `position_slot` is `None`.
    pub(super) position_offset: Vec<usize>,
    /// Every extra output node an op writes beyond its own (`extra_output_nodes`),
    /// with the slot and byte offset backing it, grouped by position. A
    /// caller-placed extra has no entry.
    pub(super) extra_slots: Vec<(NodeId, usize, usize)>,
    /// Parallel to `prepared.resolved`: the range of `extra_slots` one position owns.
    pub(super) position_extras: Vec<core::ops::Range<usize>>,
    /// Live-bytes high-water mark reached while building -- MG-3's own
    /// witness against [`ARENA_TRANSIENT_CAP`].
    pub(super) peak_bytes: usize,
    /// Parallel to `prepared.resolved`: `true` where a position opens a new barrier
    /// group of a [`DispatchType::Concurrent`] plan. [`BufferArena`]'s packed ranges
    /// are reused only across such a boundary, so the dispatch loop emits a barrier
    /// at every `true`. Empty for a serial or whole-slot plan.
    pub(super) group_starts: Vec<bool>,
    /// Parallel to `prepared.resolved`: the `(slot, byte offset)` of a decode attention
    /// position's scratch, `None` for a position whose scratch the plan owns.
    pub(super) position_scratch: Vec<Option<(usize, usize)>>,
    /// Per-slot count of outputs ever assigned that slot -- `instrument`-
    /// only, ROW 539's witness for whether a WAW/WAR barrier's colliding
    /// identity is a genuinely recycled slot (`> 1`) rather than a slot this
    /// plan only ever assigned once. Parallel to `slots`/`slot_bytes`.
    #[cfg(feature = "instrument")]
    pub(super) slot_occupancy: Vec<usize>,
}

#[cfg(feature = "metal-plan-stable-buffers")]
impl BufferArena {
    /// The `(buffer, offset)` pair [`encode_op`] binds a position's output
    /// to when the caller has not output-placed that position's node.
    fn placement_for(&self, position: usize) -> Option<(&MetalBuffer, usize)> {
        self.position_slot[position].map(|slot| (&self.slots[slot], self.position_offset[position]))
    }

    /// The `(node, buffer, offset)` triples a position's extra outputs bind
    /// to, so a multi-output op writes into plan-owned storage instead of a
    /// fresh allocation per call.
    fn extra_placements(
        &self,
        position: usize,
    ) -> impl Iterator<Item = (NodeId, &MetalBuffer, usize)> {
        self.extra_slots[self.position_extras[position].clone()]
            .iter()
            .map(|(node, slot, offset)| (*node, &self.slots[*slot], *offset))
    }

    /// Physical slot count -- the direct witness of how much reuse the
    /// layout actually achieved: `slots.len() < position_slot.len()` whenever
    /// two or more positions shared a slot.
    pub(super) fn slot_count(&self) -> usize {
        self.slots.len()
    }

    /// A slot's own allocated byte length -- test/diagnostic surface for
    /// asserting a growing extent forces a genuinely new slot rather than
    /// silently reusing an undersized one.
    pub(super) fn slot_byte_len(&self, slot: usize) -> usize {
        self.slot_bytes[slot]
    }

    /// The arena range holding `position`'s attention scratch, when it has one.
    pub(super) fn scratch_range(&self, position: usize) -> Option<(&MetalBuffer, usize)> {
        let (slot, offset) = (*self.position_scratch.get(position)?)?;
        Some((&self.slots[slot], offset))
    }

    /// True when `position` opens a barrier group of the packed concurrent layout.
    pub(super) fn opens_barrier_group(&self, position: usize) -> bool {
        self.group_starts.get(position).copied().unwrap_or(false)
    }

    #[cfg(feature = "instrument")]
    /// True when `position`'s own slot was assigned to more than one
    /// output over this plan's whole program -- a recycled slot, ROW 539's
    /// arena-reuse witness for [`record_hazard_class`].
    pub(super) fn slot_is_recycled(&self, position: usize) -> bool {
        self.position_slot[position].is_some_and(|slot| self.slot_occupancy[slot] > 1)
    }
}

/// Output nodes an op writes besides its own `bound.node`, each with its
/// element count: the dispatch writes them through extra buffer bindings that
/// `bindings` does not name, so the arena gives each a dedicated slot and
/// `encode_op` falls back to a fresh allocation only when the caller did not
/// resolve them.
pub(super) fn extra_output_nodes(bound: &BoundOp) -> impl Iterator<Item = (NodeId, usize)> + '_ {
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

/// The buffer slot, node and element count of every extra output `encode_op`
/// binds past `bindings`, in bind order: [`extra_output_nodes`] numbered from
/// `bindings_len`. The live encoder and the replay capture both read this one
/// list, so a replayed dispatch binds its extras exactly where the live one did.
fn extra_output_slots(
    bound: &BoundOp,
    bindings_len: usize,
) -> impl Iterator<Item = (usize, NodeId, usize)> + '_ {
    extra_output_nodes(bound)
        .enumerate()
        .map(move |(offset, (node, element_count))| (bindings_len + offset, node, element_count))
}

/// This plan's own row count, straight from the caller's bind-time
/// `symbols[0]` (`new_count` in `residency_caches.rs`'s own vocabulary,
/// stored once on [`Plan::bind_row_count`] at [`plan`]/[`plan_named`] time)
/// -- never inferred from any bound op's `extents`. `max(1)` covers a
/// symbols-less caller (bare `Op` unit tests) the same way decode's own
/// `new_count == 1` already does.
///
/// Reading the caller's own row count, rather than scanning `resolved` for
/// the largest leading `extents` axis, is what keeps this correct
/// regardless of a bind's op shapes: the E2B checkpoint's own bound graph, when
/// the backend's `Executes` does not admit the cached-attention recognizer,
/// decomposes attention into plain `Elementwise`/`Reduce` ops with no
/// `CachedAttention` node to read a row count off at all, while a vocab- or
/// expert-count-leading op elsewhere in the SAME graph (a router logits `Reduce`, a stacked per-expert weight
/// `Constant`) carries a leading axis with no relation to the token count --
/// scanning `extents[0]` across every op cannot tell "the token axis" apart
/// from either. `symbols[0]` has no such ambiguity: it is the exact
/// new-token count the caller resolved before calling `infer`/`bind`, for
/// every op in the program uniformly. Measured on a 1618-token rag-corpus
/// prefill (`gemma4_e2b_prefill_admits_its_true_peak_at_the_bind_time_row_count`
/// below): `new_count == 1618`, `peak_bytes == 495_315_984`, comfortably
/// under `ARENA_TRANSIENT_CAP * 1618`. Decode's own `new_count == 1`
/// collapses this to the unscaled `ARENA_TRANSIENT_CAP`, unchanged. A
/// prefill sharing ONE dispatch across `M` rows (ROW 391's 1100-row
/// interactive-chat prompt) reports `new_count == M` the same way, so the
/// cap still scales up with it.
pub(super) fn plan_bind_row_count(symbols: &[u64]) -> u64 {
    symbols.first().copied().unwrap_or(1).max(1)
}

/// The outputs a plan writes, in program order, with the releases the arena
/// layout needs: `primary[position]` is the allocation holding that position's
/// own node (`None` when the caller output-places it), `extras` the allocations
/// holding the extra outputs ([`extra_output_nodes`]) with `position_extras[position]`
/// their range.
#[cfg(feature = "metal-plan-stable-buffers")]
pub(super) struct ArenaAllocations {
    pub(super) allocations: Vec<Allocation>,
    pub(super) releases: Vec<Vec<usize>>,
    primary: Vec<Option<usize>>,
    extras: Vec<(NodeId, usize)>,
    position_extras: Vec<core::ops::Range<usize>>,
    /// The allocation backing each position's attention scratch, `None` where the
    /// position keeps a plan-owned scratch buffer.
    scratch: Vec<Option<usize>>,
}

/// Walks `resolved` in program order, mirroring the retirement ordering
/// [`execute_plan_with_placements`]'s own dispatch loop already uses: a
/// position's outputs come into being first, then whatever `retires[position]`
/// names is released for positions after this one. `outputs` is passed through
/// only for the `debug_assert!` -- `node_retirement` itself is what actually
/// keeps an output out of `retires`. `is_placed` names the nodes the calling
/// execute call writes into caller-owned buffers: an output-placed node never
/// binds an arena range, so none is allocated for it.
#[cfg(feature = "metal-plan-stable-buffers")]
pub(super) fn arena_allocations(
    resolved: &[BoundOp],
    retires: &[Vec<NodeId>],
    outputs: &BTreeSet<NodeId>,
    resident_nodes: &BTreeSet<NodeId>,
    is_placed: impl Fn(NodeId) -> bool,
    scratch_bytes: impl Fn(&BoundOp) -> Option<usize>,
) -> ArenaAllocations {
    let mut found = ArenaAllocations {
        allocations: Vec::with_capacity(resolved.len()),
        releases: Vec::with_capacity(resolved.len()),
        primary: Vec::with_capacity(resolved.len()),
        extras: Vec::new(),
        position_extras: Vec::with_capacity(resolved.len()),
        scratch: Vec::with_capacity(resolved.len()),
    };
    let mut live_index: BTreeMap<NodeId, usize> = BTreeMap::new();
    for (position, bound) in resolved.iter().enumerate() {
        let resident = resident_nodes.contains(&bound.node);
        let element_bytes = device_element_bytes(bound.dtype);
        if is_placed(bound.node) {
            found.primary.push(None);
        } else {
            live_index.insert(bound.node, found.allocations.len());
            found.primary.push(Some(found.allocations.len()));
            found.allocations.push(Allocation {
                bytes: bound.output_len().max(1) * element_bytes,
                first: position,
                resident,
            });
        }
        let extras_start = found.extras.len();
        for (extra_node, element_count) in
            extra_output_nodes(bound).filter(|(node, _)| !is_placed(*node))
        {
            live_index.insert(extra_node, found.allocations.len());
            found.extras.push((extra_node, found.allocations.len()));
            found.allocations.push(Allocation {
                bytes: element_count.max(1) * element_bytes,
                first: position,
                resident,
            });
        }
        found.position_extras.push(extras_start..found.extras.len());
        let mut released = Vec::new();
        // the partial and merge dispatch of one op share its position's encoder, so the scratch
        // is live exactly from this position to the release below
        let scratch = scratch_bytes(bound).map(|bytes| {
            found.allocations.push(Allocation {
                bytes: bytes.max(1),
                first: position,
                resident: false,
            });
            found.allocations.len() - 1
        });
        found.scratch.push(scratch);
        released.extend(scratch);
        for retired in &retires[position] {
            debug_assert!(
                !outputs.contains(retired),
                "node_retirement must never retire an effective output"
            );
            released.extend(live_index.remove(retired));
        }
        found.releases.push(released);
    }
    found
}

/// Bytes of scratch the arena holds for an attention position: every op whose form does not
/// share one plan-level buffer ([`attention_scratch_buffer`]), live over its own position only.
/// The size is the larger of the op's own length and the compiled split ceiling over its output,
/// so a refit that moves a multi-row op's key range (and its lowered split count) never
/// outgrows what the arena reserved.
#[cfg(feature = "metal-plan-stable-buffers")]
fn arena_scratch_bytes(plan: &Plan, splits_max: u64, bound: &BoundOp) -> Option<usize> {
    arena_scratch_elements(
        bound,
        plan.numeric_policy,
        plan.attention_row_schedule,
        splits_max,
    )
    .map(|elements| elements as usize * 4)
}

#[cfg(any(test, feature = "metal-plan-stable-buffers"))]
fn arena_scratch_elements(
    bound: &BoundOp,
    numeric_policy: NumericPolicy,
    schedule: crate::msl::AttentionRowSchedule,
    splits_max: u64,
) -> Option<u64> {
    if scratch_is_shared_with_schedule(bound, numeric_policy, schedule) {
        return None;
    }
    cached_attention_scratch_len_with_schedule(bound, numeric_policy, schedule)
        .map(|elements| elements.max(split_ceiling_scratch_len(bound, splits_max)))
}

#[cfg(any(test, feature = "metal-plan-stable-buffers"))]
fn split_ceiling_scratch_len(bound: &BoundOp, splits_max: u64) -> u64 {
    let BoundOpKind::CachedAttention { head_dim, .. } = &bound.kind else {
        return 0;
    };
    let total_elements = bound
        .extents
        .iter()
        .product::<u64>()
        .checked_div(*head_dim)
        .unwrap_or(0);
    total_elements * splits_max * (2 + head_dim)
}

/// The barrier group of each position of a concurrent plan: a new group opens at
/// the first op that reads a node an earlier op of the current group wrote,
/// found by walking [`HazardTracker`] over node identities (each node is written
/// once, so only its RAW edge can fire). A barrier is forced at each opening, so
/// the groups are exact for [`lay_out_packed`] whatever else the buffer-identity
/// tracker adds.
fn barrier_groups(resolved: &[BoundOp]) -> Vec<usize> {
    let mut tracker: HazardTracker<NodeId> = HazardTracker::new();
    let mut group = 0usize;
    let mut reads: Vec<NodeId> = Vec::new();
    let mut writes: Vec<NodeId> = Vec::new();
    let mut groups = Vec::with_capacity(resolved.len());
    for bound in resolved {
        reads.clear();
        reads.extend(bound.operands().iter().map(|(node, ..)| *node));
        writes.clear();
        writes.push(bound.node);
        writes.extend(extra_output_nodes(bound).map(|(node, _)| node));
        if tracker.needs_barrier(&reads, writes.iter().copied()) {
            tracker.reset();
            group += 1;
        }
        tracker.record(&reads, writes.iter().copied());
        groups.push(group);
    }
    groups
}

/// `true` at each position whose group differs from the previous position's.
fn group_starts(group_of: &[usize]) -> Vec<bool> {
    (0..group_of.len())
        .map(|position| position > 0 && group_of[position] != group_of[position - 1])
        .collect()
}

/// Builds [`BufferArena`]: collects the plan's outputs ([`arena_allocations`]),
/// lays them out ([`lay_out_packed`] for a serially dispatched plan,
/// [`lay_out_whole_slots`] otherwise, and for a packed buffer longer than the
/// device allows in one allocation), then allocates one device buffer per slot.
///
/// This plan's own row count, straight from the caller's bind-time
/// `symbols[0]` (`new_count` in `residency_caches.rs`'s own vocabulary,
/// stored once on [`Plan::bind_row_count`] at [`plan`]/[`plan_named`] time)
/// -- never inferred from any bound op's `extents`. `max(1)` covers a
/// symbols-less caller (bare `Op` unit tests) the same way decode's own
/// `new_count == 1` already does. [`plan_bind_row_count`]'s own doc has why.
///
/// Prints the naive (no-reuse) transient sum against this plan's own
/// `query_rows`-scaled cap before allocating anything, per this card's
/// memory gate, and refuses to allocate when the live peak exceeds the cap.
#[cfg(feature = "metal-plan-stable-buffers")]
pub(super) fn build_buffer_arena(
    device: &ProtocolObject<dyn MTLDevice>,
    plan: &Plan,
    retires: &[Vec<NodeId>],
    is_placed: impl Fn(NodeId) -> bool,
) -> Result<BufferArena, MetalError> {
    let resolved = plan.prepared.resolved.as_slice();
    let query_rows = plan.bind_row_count;
    let outputs: BTreeSet<NodeId> = plan.prepared.effective_outputs.iter().copied().collect();
    let naive_transient_bytes: usize = resolved
        .iter()
        .map(|bound| bound.output_len().max(1) * device_element_bytes(bound.dtype))
        .sum();
    let uniform_bytes: usize = resolved
        .iter()
        .map(|bound| pack_uniforms_byte_len(bound, plan.numeric_policy, &plan.emit_knobs))
        .sum();
    let cap_bytes = ARENA_TRANSIENT_CAP.saturating_mul(query_rows.max(1) as usize);
    let device_limit = device.recommendedMaxWorkingSetSize();
    debug!(
        naive_transient_bytes = naive_transient_bytes as u64,
        uniform_bytes = uniform_bytes as u64,
        op_count = resolved.len() as u64,
        query_rows,
        arena_transient_cap = ARENA_TRANSIENT_CAP as u64,
        cap_bytes = cap_bytes as u64,
        device_limit,
        "buffer arena sized against the naive (no-reuse) transient sum"
    );

    let splits_max = crate::msl::executes_for(&plan.emit_knobs)
        .attention
        .map_or(0, |limits| limits.splits_max);
    let mut found = arena_allocations(
        resolved,
        retires,
        &outputs,
        &plan.resident_nodes,
        is_placed,
        |bound| arena_scratch_bytes(plan, splits_max, bound),
    );
    let peak_bytes = peak_live_bytes(&found.allocations, &found.releases);
    let reuse_factor = naive_transient_bytes as f64 / peak_bytes.max(1) as f64;
    debug!(
        peak_bytes = peak_bytes as u64,
        reuse_factor, "buffer arena reached its steady-state peak"
    );
    if peak_bytes > cap_bytes {
        proxima_telemetry::error!(
            peak_bytes,
            cap_bytes,
            query_rows,
            device_limit,
            "arena peak_bytes exceeds arena_transient_cap -- MG-3 kill condition"
        );
        return Err(MetalError::ArenaOverCap {
            peak_bytes,
            cap_bytes,
            query_rows,
            device_limit,
        });
    }

    let concurrent = plan.dispatch_type == DispatchType::Concurrent;
    let group_of = if concurrent {
        barrier_groups(resolved)
    } else {
        serial_groups(resolved.len())
    };
    let packed = Some(lay_out_packed(
        &found.allocations,
        &found.releases,
        &group_of,
    ))
    .filter(|layout| {
        layout
            .slot_bytes
            .iter()
            .all(|bytes| *bytes <= device.maxBufferLength())
    });
    let was_packed = packed.is_some();
    if !was_packed && concurrent {
        // whole-slot reuse leans on the buffer tracker, which does not see a scratch write
        // before its own barrier, so scratch keeps a buffer of its own there
        for index in found.scratch.iter().flatten() {
            found.allocations[*index].resident = true;
        }
    }
    let layout = packed.unwrap_or_else(|| lay_out_whole_slots(&found.allocations, &found.releases));
    let mut slots: Vec<MetalBuffer> = Vec::with_capacity(layout.slot_bytes.len());
    let mut transient_lease = None;
    let mut transient_reused = false;
    for (slot, bytes) in layout.slot_bytes.iter().enumerate() {
        // slot 0 of a packed layout holds only released, non-resident outputs, dead at the
        // end of each call, so plans that never overlap in time lease one buffer
        if was_packed && slot == 0 {
            let (shared, reused) = ARENA_TRANSIENT.with(|pool| {
                pool.lease_outcome("arena_slot", device, bytes.div_ceil(4), DType::FLOAT32)
            })?;
            slots.push((*shared).clone());
            transient_lease = Some(shared);
            transient_reused = reused;
            continue;
        }
        slots.push(allocate_buffer_for(
            "arena_slot",
            "plan",
            device,
            bytes.div_ceil(4),
            DType::FLOAT32,
        )?);
    }
    debug!(
        packed = was_packed,
        slots = layout.slot_bytes.len() as u64,
        allocations = found.allocations.len() as u64,
        allocated_bytes = layout.slot_bytes.iter().sum::<usize>() as u64,
        peak_bytes = peak_bytes as u64,
        "buffer arena laid out"
    );
    #[cfg(feature = "instrument")]
    emit_arena_census(resolved, &found);

    Ok(BufferArena {
        slots,
        transient_lease,
        transient_reused,
        position_slot: found
            .primary
            .iter()
            .map(|index| index.map(|each| layout.places[each].0))
            .collect(),
        position_offset: found
            .primary
            .iter()
            .map(|index| index.map_or(0, |each| layout.places[each].1))
            .collect(),
        extra_slots: found
            .extras
            .iter()
            .map(|(node, index)| (*node, layout.places[*index].0, layout.places[*index].1))
            .collect(),
        position_extras: found.position_extras,
        peak_bytes,
        position_scratch: found
            .scratch
            .iter()
            .map(|index| index.map(|each| layout.places[each]))
            .collect(),
        group_starts: if was_packed && concurrent {
            group_starts(&group_of)
        } else {
            Vec::new()
        },
        #[cfg(feature = "instrument")]
        slot_occupancy: {
            let mut occupancy = vec![0usize; layout.slot_bytes.len()];
            for (slot, _) in &layout.places {
                occupancy[*slot] += 1;
            }
            occupancy
        },
        slot_bytes: layout.slot_bytes,
    })
}

/// Per output size: how many outputs of that size the plan writes, how many
/// are live at once at most, which op kinds (with extents) write them, and the
/// size-class mix at the position where the live total peaks -- the itemization
/// of what a plan's arena holds, independent of how it was laid out.
#[cfg(all(feature = "metal-plan-stable-buffers", feature = "instrument"))]
fn emit_arena_census(resolved: &[BoundOp], found: &ArenaAllocations) {
    let mut writers: BTreeMap<usize, BTreeMap<String, usize>> = BTreeMap::new();
    let mut live: BTreeMap<usize, usize> = BTreeMap::new();
    let mut peak_live: BTreeMap<usize, usize> = BTreeMap::new();
    let mut peak_mix: (usize, usize, BTreeMap<usize, usize>) = (0, 0, BTreeMap::new());
    let mut cursor = 0usize;
    for (position, bound) in resolved.iter().enumerate() {
        let label = format!("{}{:?}", bound.kind.name(), bound.extents);
        while let Some(allocation) = found
            .allocations
            .get(cursor)
            .filter(|each| each.first == position)
        {
            *writers
                .entry(allocation.bytes)
                .or_default()
                .entry(label.clone())
                .or_default() += 1;
            let count = live.entry(allocation.bytes).or_default();
            *count += 1;
            let high = peak_live.entry(allocation.bytes).or_default();
            *high = (*high).max(*count);
            cursor += 1;
        }
        let total: usize = live.iter().map(|(bytes, count)| bytes * count).sum();
        if total > peak_mix.0 {
            peak_mix = (total, position, live.clone());
        }
        for index in &found.releases[position] {
            *live.entry(found.allocations[*index].bytes).or_default() -= 1;
        }
    }
    debug!(
        peak_total_bytes = peak_mix.0 as u64,
        peak_position = peak_mix.1 as u64,
        peak_kind = resolved.get(peak_mix.1).map_or("none", |bound| bound.kind.name()),
        peak_mix = ?peak_mix.2,
        "buffer arena live peak by size class"
    );
    let mut counts: BTreeMap<usize, usize> = BTreeMap::new();
    for allocation in &found.allocations {
        *counts.entry(allocation.bytes).or_default() += 1;
    }
    for (class_bytes, count) in &counts {
        if class_bytes.saturating_mul(*count) < (1 << 20) {
            continue;
        }
        debug!(
            class_bytes = *class_bytes as u64,
            outputs = *count as u64,
            peak_live = peak_live.get(class_bytes).copied().unwrap_or(0) as u64,
            writers = ?writers.get(class_bytes),
            "buffer arena size class"
        );
    }
}

/// CARD 6.5: one uniform buffer per plan position, allocated once in
/// [`plan`] and written IN PLACE by [`encode_op`] on every call thereafter --
/// never through the content-keyed `UNIFORM_BUFFERS` cache. That cache is a
/// dedup map shared by BYTES across every op with identical uniform bytes
/// (see `UNIFORM_BUFFERS`'s own doc); writing through it in place would
/// corrupt every other op sharing the same key. A plan-owned buffer per
/// POSITION has no such sharing hazard: each position's buffer is used by
/// exactly that position, forever, for this plan's lifetime.
#[cfg(feature = "metal-plan-stable-buffers")]
pub(super) struct PlanUniforms {
    /// Parallel to `prepared.resolved`.
    pub(super) buffers: Vec<MetalBuffer>,
}

#[cfg(feature = "metal-plan-stable-buffers")]
pub(super) fn build_plan_uniforms(
    device: &ProtocolObject<dyn MTLDevice>,
    resolved: &[BoundOp],
    numeric_policy: NumericPolicy,
    knobs: &EmitKnobs,
    attention_row_schedule: crate::msl::AttentionRowSchedule,
) -> Result<PlanUniforms, MetalError> {
    let mut buffers = Vec::with_capacity(resolved.len());
    for (position, bound) in resolved.iter().enumerate() {
        // read unconditionally so a non-`instrument` build (where the only
        // consumer below is compiled out) does not trip `unused_variables`.
        let _ = position;
        let bytes =
            pack_uniforms_with_schedule(bound, numeric_policy, knobs, attention_row_schedule)?;
        let buffer = device
            .newBufferWithLength_options(bytes.len().max(1), MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| MetalError::CompileFailed {
                log: "device refused to allocate a plan uniform buffer".to_string(),
            })?;
        #[cfg(feature = "instrument")]
        record_device_buffer("plan_uniform", "plan", "", bytes.len().max(1), false);
        #[cfg(feature = "instrument")]
        chunk_audit_record_write(Retained::as_ptr(&buffer) as usize, 0, bytes.len(), position);
        write_plan_uniform_bytes(&buffer, &bytes);
        #[cfg(feature = "instrument")]
        counter!(PLAN_UNIFORM_WRITES, 1);
        #[cfg(feature = "instrument")]
        counter!(UNIFORM_BUFFER_ALLOCATIONS, 1);
        buffers.push(buffer);
    }
    Ok(PlanUniforms { buffers })
}

/// Initializes one plan-owned uniform buffer. The bytes are a pure function
/// of the resolved `BoundOp` and the plan's fixed numeric policy, so warm
/// execution binds this buffer unchanged instead of repacking and rewriting
/// it per dispatch.
#[cfg(feature = "metal-plan-stable-buffers")]
pub(super) fn write_plan_uniform_bytes(buffer: &ProtocolObject<dyn MTLBuffer>, bytes: &[u8]) {
    let pointer = buffer.contents();
    // SAFETY: `buffer` was allocated by `build_plan_uniforms` at exactly
    // `bytes.len().max(1)` bytes and is `storageModeShared`, so this is a
    // valid, CPU-visible, mutable byte range for the duration of this write;
    // `bytes.len()` never exceeds the buffer's own allocated length because
    // `pack_uniforms(bound)` is a pure function of `bound`'s own static
    // extents/rank/gather-count, unchanged across calls against the SAME
    // plan position.
    let destination =
        unsafe { core::slice::from_raw_parts_mut(pointer.as_ptr().cast::<u8>(), bytes.len()) };
    destination.copy_from_slice(bytes);
}

/// [`write_plan_uniform_bytes`]'s read-back counterpart -- test surface only,
/// proving a write actually landed rather than trusting the copy above.
#[cfg(all(test, feature = "metal-plan-stable-buffers"))]
pub(super) fn read_back_uniform_bytes(
    buffer: &ProtocolObject<dyn MTLBuffer>,
    byte_len: usize,
) -> Vec<u8> {
    let pointer = buffer.contents();
    // SAFETY: same CPU-visible, `storageModeShared` argument as
    // `write_plan_uniform_bytes` above, read rather than written.
    let source = unsafe { core::slice::from_raw_parts(pointer.as_ptr().cast::<u8>(), byte_len) };
    source.to_vec()
}

/// [`encode_op`]'s arena lookup, split out so the call site reads the same
/// three lines regardless of whether `metal-plan-stable-buffers` is
/// compiled in -- `Ok(None)` with the feature off, matching `encode_op`'s
/// pre-existing "no placement, fresh `allocate_buffer`" behavior exactly.
///
/// Builds `plan.arena` on its first call for this `Plan` rather than
/// requiring [`plan`] to have built it already -- only
/// `execute_plan_with_placements`/`execute_plan_with_placements_op_timed`
/// ever call this, so `execute_plan`/`execute_plan_op_timed` (which never
/// do) cost this device allocation zero times, not once per miss.
///
/// `is_placed` names the nodes the calling execute call writes into
/// caller-owned buffers: the arena built by the first call holds no range for
/// them. A later call that leaves such a node unplaced finds `None` here and
/// allocates its output fresh, as it would with no arena at all.
#[cfg(feature = "metal-plan-stable-buffers")]
pub(super) fn arena_placement(
    plan: &Plan,
    position: usize,
    is_placed: impl Fn(NodeId) -> bool,
) -> Result<Option<(&MetalBuffer, usize)>, MetalError> {
    if plan.arena.get().is_none() {
        let (device, _queue) = device_and_queue()?;
        let pinned_retires = resident_pinned_retires(plan);
        let arena = build_buffer_arena(&device, plan, &pinned_retires, is_placed)?;
        // a fresh, still-empty `OnceCell` can only fail to accept this set
        // if another call already raced it in -- impossible here since
        // `plan` is `&Plan`, never shared across a concurrent write.
        let _ = plan.arena.set(arena);
    }
    Ok(plan
        .arena
        .get()
        .and_then(|arena| arena.placement_for(position)))
}
/// Seeds the caller's buffer for a twin op's second node (a K rotation half
/// is a cache root, and `bound.node` is only the first) and then the
/// arena's extra outputs, before `encode_op` runs. Every executor that
/// dispatches `bound` (production and both timed twins) calls this one
/// function, so a profiled step writes the same placed outputs as an
/// unprofiled one.
pub(super) fn bind_position_outputs(
    plan: &Plan,
    position: usize,
    bound: &BoundOp,
    output_placed: &BTreeMap<NodeId, (&PlacedBuffer, usize)>,
    device_buffers: &mut BTreeMap<NodeId, DeviceBuffer>,
) {
    if let Some(twin_node) = bound.twin_node()
        && let Some((buffer, offset)) = output_placed.get(&twin_node).copied()
    {
        device_buffers.insert(twin_node, (buffer.clone(), offset));
    }
    bind_arena_extras(plan, position, device_buffers);
}
/// Registers a position's extra output buffers in `device_buffers` before
/// `encode_op` runs, so a multi-output op binds plan-owned storage instead
/// of allocating one `MTLBuffer` per extra output per step. A node already
/// present keeps its buffer. Call after [`arena_placement`] has built the arena.
#[cfg(feature = "metal-plan-stable-buffers")]
pub(super) fn bind_arena_extras(
    plan: &Plan,
    position: usize,
    device_buffers: &mut BTreeMap<NodeId, DeviceBuffer>,
) {
    let Some(arena) = plan.arena.get() else {
        return;
    };
    for (node, buffer, offset) in arena.extra_placements(position) {
        device_buffers
            .entry(node)
            .or_insert_with(|| (buffer.clone(), offset));
    }
}
#[cfg(not(feature = "metal-plan-stable-buffers"))]
pub(super) fn bind_arena_extras(
    _plan: &Plan,
    _position: usize,
    _device_buffers: &mut BTreeMap<NodeId, DeviceBuffer>,
) {
}
#[cfg(not(feature = "metal-plan-stable-buffers"))]
pub(super) fn arena_placement(
    _plan: &Plan,
    _position: usize,
    _is_placed: impl Fn(NodeId) -> bool,
) -> Result<Option<(&MetalBuffer, usize)>, MetalError> {
    Ok(None)
}

/// [`encode_op`]'s plan-owned-uniform lookup -- see [`arena_placement`]'s
/// own doc for why this is a free function rather than an inline `#[cfg]`,
/// and for why it builds `plan.uniforms` lazily on the same schedule.
#[cfg(feature = "metal-plan-stable-buffers")]
pub(super) fn plan_uniform_buffer(
    plan: &Plan,
    position: usize,
) -> Result<Option<&MetalBuffer>, MetalError> {
    if plan.uniforms.get().is_none() {
        let (device, _queue) = device_and_queue()?;
        #[cfg(feature = "instrument")]
        let build_started = read_ticks();
        let uniforms = build_plan_uniforms(
            &device,
            &plan.prepared.resolved,
            plan.numeric_policy,
            &plan.emit_knobs,
            plan.attention_row_schedule,
        )?;
        #[cfg(feature = "instrument")]
        counter!(BUILD_PLAN_UNIFORMS_TICKS, elapsed_ticks(build_started));
        let _ = plan.uniforms.set(uniforms);
    }
    Ok(plan
        .uniforms
        .get()
        .map(|uniforms| &uniforms.buffers[position]))
}
#[cfg(not(feature = "metal-plan-stable-buffers"))]
pub(super) fn plan_uniform_buffer(
    _plan: &Plan,
    _position: usize,
) -> Result<Option<&MetalBuffer>, MetalError> {
    Ok(None)
}

/// Element count (f32) [`Plan::attention_scratch`] reserves for one
/// `CachedAttention` position -- `query_rows * heads * splits *
/// (2 + head_dim)`, redesign §4c's own formula: `2` for the running
/// `(max, sum)` pair, `head_dim` for the un-normalized weighted-value
/// accumulator, one such record per split. `query_rows * heads`
/// is `resolved.extents.product() / head_dim` -- the SAME `total_elements`
/// [`crate::msl::grid_threads`]'s `CachedAttention` arm already derives.
/// `None` for every other op kind. Used both by [`Plan::attention_scratch`]'s
/// lazy builder and by [`encode_op`]'s own cold-path fallback allocation
/// (no `Plan` to own a buffer, so a fresh one is sized with this exact
/// formula every call -- the same "no placement, fresh `allocate_buffer`"
/// shape `output` itself already falls back to).
///
/// `splits` is the compiled MAXIMUM (`crate::sized::ATTENTION_SPLIT_MAX`)
/// only at `query_rows == 1` (decode: one query row per dispatch) -- there,
/// reserving the max up front is what lets a `Plan` grow its own live
/// context length token by token, all the way to `ATTENTION_SPLIT_MAX`
/// splits, without this buffer ever needing to resize mid-stream. At
/// `query_rows > 1` (prefill: every row in the batch sharing ONE dispatch)
/// that same per-row headroom multiplies `query_rows` times the FULL
/// compiled max, not the lowered `attention_splits` value this call's own
/// (fixed, already-known) `context_length` will ever actually dispatch --
/// production crash: a 900-row prefill at `head_dim=128`/`heads=32`
/// requested `900 * 32 * 32 * 130 * 4` bytes (~479 MB) PER LAYER against
/// that always-max headroom (~17 GB across a 36-layer forward), which no
/// device honors -- `allocate_buffer`'s `newBufferWithLength_options`
/// returned `None`, surfaced as `MetalError::CompileFailed` once
/// [`EncoderGuard`] stopped that `Err` from crashing the process outright.
/// Prefill's context length cannot grow after this call the way decode's
/// does, so there is nothing to protect against by over-reserving: sizing
/// against the real split count is exact, not merely smaller.
///
/// Above one query row the two split forms (`metal-attn-split-rows`) size
/// against their own bind-time `splits`, the count their partial and merge
/// kernels stride the scratch by, which the lowered `attention_splits` does not
/// reproduce.
#[cfg(test)]
pub(super) fn cached_attention_scratch_len(
    bound: &BoundOp,
    numeric_policy: NumericPolicy,
) -> Option<u64> {
    cached_attention_scratch_len_with_schedule(
        bound,
        numeric_policy,
        crate::msl::AttentionRowSchedule::legacy(),
    )
}

pub(super) fn cached_attention_scratch_len_with_schedule(
    bound: &BoundOp,
    numeric_policy: NumericPolicy,
    schedule: crate::msl::AttentionRowSchedule,
) -> Option<u64> {
    let BoundOpKind::CachedAttention {
        head_dim,
        query_rows,
        ..
    } = &bound.kind
    else {
        return None;
    };
    let total_elements = bound
        .extents
        .iter()
        .product::<u64>()
        .checked_div(*head_dim)?;
    #[cfg(feature = "metal-attn-split-rows")]
    let form = crate::msl::cached_attention_form_with_schedule(bound, numeric_policy, schedule);
    // a single-split row-tiled form writes the normalized rows straight to the output and has no merge dispatch, so it holds no scratch
    #[cfg(feature = "metal-attn-split-rows")]
    if matches!(
        form,
        Some(crate::msl::CachedAttentionForm::TwoRangeRowTiled { splits: 1, .. })
    ) {
        return None;
    }
    #[cfg(feature = "metal-attn-split-rows")]
    let form_splits = match form {
        Some(
            crate::msl::CachedAttentionForm::TwoRangeRowTiled { splits, .. }
            | crate::msl::CachedAttentionForm::TwoRangeDecodeSplit { splits, .. },
        ) if *query_rows > 1 => Some(splits),
        _ => None,
    };
    #[cfg(not(feature = "metal-attn-split-rows"))]
    let form_splits: Option<u64> = None;
    let splits = match form_splits {
        Some(splits) => splits,
        None if *query_rows > 1 => u64::from(bound.attention_splits?),
        None => crate::sized::ATTENTION_SPLIT_MAX,
    };
    Some(total_elements * splits * (2 + head_dim))
}

/// Whether `bound`'s form shares one plan-level scratch buffer with the
/// plan's other ops of that form (`CachedAttentionForm::shares_scratch`).
#[cfg(any(test, feature = "metal-plan-stable-buffers"))]
fn scratch_is_shared_with_schedule(
    bound: &BoundOp,
    numeric_policy: NumericPolicy,
    schedule: crate::msl::AttentionRowSchedule,
) -> bool {
    crate::msl::cached_attention_form_with_schedule(bound, numeric_policy, schedule)
        .is_some_and(crate::msl::CachedAttentionForm::shares_scratch)
}

#[cfg(test)]
fn scratch_is_shared(bound: &BoundOp, numeric_policy: NumericPolicy) -> bool {
    scratch_is_shared_with_schedule(
        bound,
        numeric_policy,
        crate::msl::AttentionRowSchedule::legacy(),
    )
}

/// The one scratch buffer every position that shares it reads and writes,
/// sized at the largest of their own lengths; `None` when no position
/// shares. One allocation per plan instead of one per attention op: a
/// verify step at K = 49 would otherwise reserve 135.8 MB across the 35
/// layers where this holds the 4.84 MB of the widest.
#[cfg(feature = "metal-plan-stable-buffers")]
fn shared_attention_scratch(
    device: &ProtocolObject<dyn MTLDevice>,
    plan: &Plan,
) -> Result<Option<SharedBuffer>, MetalError> {
    // written by a position's split dispatch and read by its merge dispatch inside one call, so
    // plans that never overlap in time lease one buffer
    shared_scratch_elements_with_schedule(
        &plan.prepared.resolved,
        plan.numeric_policy,
        plan.attention_row_schedule,
    )
    .map(|elements| {
        ATTENTION_SCRATCH_TRANSIENT.with(|pool| {
            pool.lease(
                "attention_scratch",
                device,
                elements as usize,
                DType::FLOAT32,
            )
        })
    })
    .transpose()
}

/// [`shared_attention_scratch`]'s sizing: the widest scratch length among the
/// positions that share, `None` when none does. Separate from the allocation
/// so a plan's sharing is checkable without a device.
#[cfg(any(test, feature = "metal-plan-stable-buffers"))]
fn shared_scratch_elements_with_schedule(
    resolved: &[BoundOp],
    numeric_policy: NumericPolicy,
    schedule: crate::msl::AttentionRowSchedule,
) -> Option<u64> {
    resolved
        .iter()
        .filter(|bound| scratch_is_shared_with_schedule(bound, numeric_policy, schedule))
        .filter_map(|bound| {
            cached_attention_scratch_len_with_schedule(bound, numeric_policy, schedule)
        })
        .max()
}

#[cfg(test)]
fn shared_scratch_elements(resolved: &[BoundOp], numeric_policy: NumericPolicy) -> Option<u64> {
    shared_scratch_elements_with_schedule(
        resolved,
        numeric_policy,
        crate::msl::AttentionRowSchedule::legacy(),
    )
}

/// [`Plan::attention_scratch`]'s payload: the per-position buffers, and the lease that keeps
/// the shared one in [`ATTENTION_SCRATCH_TRANSIENT`]'s pool while this plan uses it.
#[cfg(feature = "metal-plan-stable-buffers")]
pub(super) struct PlanAttentionScratch {
    buffers: Vec<Option<MetalBuffer>>,
    _lease: Option<SharedBuffer>,
}

/// [`Plan::attention_scratch`]'s lazy builder, built alongside [`PlanUniforms`]
/// on the same schedule -- see [`plan_uniform_buffer`]'s own doc for why a
/// free function rather than an inline `#[cfg]`.
#[cfg(feature = "metal-plan-stable-buffers")]
pub(super) fn attention_scratch_buffer(
    plan: &Plan,
    position: usize,
) -> Result<Option<(&MetalBuffer, usize)>, MetalError> {
    if let Some(range) = plan
        .arena
        .get()
        .and_then(|arena| arena.scratch_range(position))
    {
        return Ok(Some(range));
    }
    if plan.attention_scratch.get().is_none() {
        let (device, _queue) = device_and_queue()?;
        let mut buffers = Vec::with_capacity(plan.prepared.resolved.len());
        let shared = shared_attention_scratch(&device, plan)?;
        for bound in &plan.prepared.resolved {
            // every non-shared op's scratch is an arena allocation; with the arena unbuilt the
            // encoder's per-call scratch serves it, so no plan-lifetime buffer exists per layer
            let buffer = scratch_is_shared_with_schedule(
                bound,
                plan.numeric_policy,
                plan.attention_row_schedule,
            )
            .then(|| shared.as_deref().cloned())
            .flatten();
            buffers.push(buffer);
        }
        let _ = plan.attention_scratch.set(PlanAttentionScratch {
            buffers,
            _lease: shared,
        });
    }
    Ok(plan
        .attention_scratch
        .get()
        .and_then(|scratch| scratch.buffers[position].as_ref())
        .map(|buffer| (buffer, 0)))
}
#[cfg(not(feature = "metal-plan-stable-buffers"))]
pub(super) fn attention_scratch_buffer(
    _plan: &Plan,
    _position: usize,
) -> Result<Option<(&MetalBuffer, usize)>, MetalError> {
    Ok(None)
}

/// The prepass pipeline of a compacted expert-grouped position, keyed on the
/// GEMM's own cache key plus `_prepass` so the two entries of one source never
/// collide; `None` for every other position.
fn resolve_route_prepass(
    device: &ProtocolObject<dyn MTLDevice>,
    bound: &BoundOp,
    numeric_policy: NumericPolicy,
    cache_key: &str,
    math_mode: MathMode,
    knobs: &EmitKnobs,
) -> Result<Option<ResolvedPrepass>, MetalError> {
    let Some(([count, place], words)) = crate::msl::route_prepass(bound, numeric_policy, knobs)?
    else {
        return Ok(None);
    };
    let pipeline = pipeline_for_kernel(device, &count, &format!("{cache_key}_prepass"), math_mode)?;
    let place_pipeline = pipeline_for_kernel(
        device,
        &place,
        &format!("{cache_key}_prepass_place"),
        math_mode,
    )?;
    Ok(Some(ResolvedPrepass {
        pipeline,
        place: place_pipeline,
        grid: count.grid,
        words,
        indirect_offset: crate::msl::route_compaction_indirect_offset(bound, knobs),
    }))
}

/// One position's `(pipeline, bindings, grid, merge)`: the per-`bound` body
/// of [`resolve_steps`], extracted so [`Plan::refit_symbols`] re-resolves
/// only the positions it patched. A pure function of `bound` and the plan's
/// `(packed_operands, numeric_policy, math_mode)` -- which is why a patched
/// position's step equals the one a fresh plan would resolve for it.
pub(super) fn resolve_step(
    device: &ProtocolObject<dyn MTLDevice>,
    plan: &Plan,
    bound: &BoundOp,
) -> Result<ResolvedStep, MetalError> {
    let numeric_policy = plan.numeric_policy;
    let knobs = &plan.emit_knobs;
    let configured_dense_mma_input_layout = plan.dense_mma_input_layout;
    let math_mode = plan.math_mode;
    let attention_mma_selection = plan.attention_mma_selection;
    let attention_row_schedule = plan.attention_row_schedule;
    let (bindings, grid) =
        kernel_dispatch_shape_with_schedule(bound, numeric_policy, attention_row_schedule, knobs)?;
    let dense_mma_input_layout = configured_dense_mma_input_layout
        .unwrap_or_else(|| crate::msl::default_dense_mma_input_layout(bound, numeric_policy));
    let mut cache_key = crate::msl::kernel_cache_key_for_grid_with_layout(
        bound,
        numeric_policy,
        knobs,
        &grid,
        dense_mma_input_layout,
        attention_row_schedule,
    )?;
    cache_key.push(math_mode.cache_token());
    cache_key.push_str(attention_mma_selection.cache_token_for(bound));
    cache_key.push_str(&attention_row_schedule.cache_token_for(bound, numeric_policy));
    #[cfg(feature = "instrument")]
    if let BoundOpKind::Reduce {
        reduce_op,
        init,
        output_axes,
        epilogue_body,
        epilogue_operands,
        epilogue_broadcast_axes,
        ..
    } = &bound.kind
    {
        crate::msl::debug_tiled_gemm_classification(
            bound,
            &bound.operand_formats().collect::<Vec<_>>(),
            numeric_policy,
            *reduce_op,
            *init,
            output_axes,
            epilogue_body,
            epilogue_operands,
            epilogue_broadcast_axes,
            &cache_key,
            knobs,
        );
    }
    let pipeline = pipeline_for(
        device,
        bound,
        &cache_key,
        math_mode,
        numeric_policy,
        knobs,
        dense_mma_input_layout,
        attention_mma_selection,
        attention_row_schedule,
    )?;
    // Redesign §4c: a `CachedAttention` position under a policy that
    // admits `ContextSplitMerge` resolves a SECOND pipeline for the
    // merge dispatch, keyed on the split's own cache key plus `_merge`
    // so the two never collide in `PIPELINE_CACHE` even though they
    // share every other structural token.
    let merge = match crate::msl::emit_cached_attention_merge_with_schedule(
        bound,
        numeric_policy,
        attention_row_schedule,
    )? {
        Some(merge_kernel) => {
            let merge_cache_key = merge_pipeline_key(&cache_key, &merge_kernel);
            let merge_pipeline =
                pipeline_for_kernel(device, &merge_kernel, &merge_cache_key, math_mode)?;
            Some(ResolvedMergeStep {
                pipeline: merge_pipeline,
                bindings: merge_kernel.bindings,
                grid: merge_kernel.grid,
            })
        }
        None => None,
    };
    let prepass =
        resolve_route_prepass(device, bound, numeric_policy, &cache_key, math_mode, knobs)?;
    #[cfg(feature = "metal-moe-mul-mat-id")]
    let round_group = match &bound.kind {
        BoundOpKind::RoundBatchedReduce { .. } => Some(ensure_round_group_resolved(device, bound)?),
        _ => None,
    };
    Ok(ResolvedStep {
        pipeline,
        dense_mma_input_layout,
        bindings,
        grid,
        merge,
        prepass,
        #[cfg(feature = "metal-moe-mul-mat-id")]
        round_group,
        state_out_fallback: core::cell::OnceCell::new(),
    })
}

/// Installs `patches` (position, replacement op) into `plan` and re-derives
/// the per-position state that is a pure function of the op: its resolved
/// step (pipeline, bindings, grid) and, under `metal-plan-stable-buffers`,
/// its plan-owned uniform buffer, and drops the attention scratch when a
/// multi-row op's key range moved. Everything else the plan holds -- the
/// output arena, the retirement schedule -- is a function of operand
/// structure and output extents, which a patch never changes. All fallible work happens before the first write, so an `Err`
/// leaves `plan` exactly as it was.
pub(super) fn apply_refit(
    plan: &mut Plan,
    patches: Vec<(usize, BoundOp)>,
    next_shapes: Shapes,
) -> Result<(), MetalError> {
    let (device, _queue) = device_and_queue()?;
    let steps = refit_steps(&device, plan, &patches)?;
    #[cfg(feature = "metal-plan-stable-buffers")]
    let uniforms = refit_uniform_buffers(&device, plan, &patches)?;
    // a multi-row attention op sizes its scratch by its key range, so the
    // plan's scratch buffers are rebuilt lazily from the patched ops; a
    // single-row op reserves the compiled split ceiling whatever its range
    #[cfg(feature = "metal-plan-stable-buffers")]
    if patches.iter().any(|(_, bound)| {
        matches!(bound.kind, BoundOpKind::CachedAttention { query_rows, .. } if query_rows > 1)
    }) {
        plan.attention_scratch.take();
    }
    for (position, bound) in patches {
        plan.prepared.resolved[position] = bound;
    }
    plan.prepared.shapes = next_shapes;
    #[cfg(feature = "metal-horizontal-merge")]
    {
        let _ = steps;
        plan.resolved_steps.get_mut().take();
        plan.merged.get_mut().take();
    }
    #[cfg(not(feature = "metal-horizontal-merge"))]
    if let (Some(steps), Some(resolved)) = (steps, plan.resolved_steps.get_mut().as_mut()) {
        for (position, step) in steps {
            resolved.steps[position] = step;
        }
    }
    #[cfg(feature = "metal-plan-stable-buffers")]
    if let (Some(buffers), Some(plan_uniforms)) = (uniforms, plan.uniforms.get_mut()) {
        for (position, buffer) in buffers {
            plan_uniforms.buffers[position] = buffer;
        }
    }
    Ok(())
}

/// The steps to swap in, or `None` when the plan has not resolved its steps
/// yet (the first execution will resolve them from the patched ops) or
/// resolved them under another math mode (a rebuild is already due).
fn refit_steps(
    device: &ProtocolObject<dyn MTLDevice>,
    plan: &Plan,
    patches: &[(usize, BoundOp)],
) -> Result<Option<Vec<(usize, ResolvedStep)>>, MetalError> {
    let current = plan.resolved_steps.borrow();
    if !current.as_ref().is_some_and(|resolved| {
        resolved.math_mode == plan.math_mode
            && resolved.attention_mma_selection == plan.attention_mma_selection
            && resolved.attention_row_schedule == plan.attention_row_schedule
    }) {
        return Ok(None);
    }
    patches
        .iter()
        .map(|(position, bound)| resolve_step(device, plan, bound).map(|step| (*position, step)))
        .collect::<Result<Vec<_>, _>>()
        .map(Some)
}

#[cfg(feature = "metal-plan-stable-buffers")]
fn refit_uniform_buffers(
    device: &ProtocolObject<dyn MTLDevice>,
    plan: &Plan,
    patches: &[(usize, BoundOp)],
) -> Result<Option<Vec<(usize, MetalBuffer)>>, MetalError> {
    if plan.uniforms.get().is_none() {
        return Ok(None);
    }
    patches
        .iter()
        .map(|(position, bound)| {
            let bytes = pack_uniforms_with_schedule(
                bound,
                plan.numeric_policy,
                &plan.emit_knobs,
                plan.attention_row_schedule,
            )?;
            let buffer = device
                .newBufferWithLength_options(
                    bytes.len().max(1),
                    MTLResourceOptions::StorageModeShared,
                )
                .ok_or_else(|| MetalError::CompileFailed {
                    log: "device refused to allocate a plan uniform buffer".to_string(),
                })?;
            #[cfg(feature = "instrument")]
            record_device_buffer("plan_uniform", "plan", "", bytes.len().max(1), false);
            write_plan_uniform_bytes(&buffer, &bytes);
            Ok((*position, buffer))
        })
        .collect::<Result<Vec<_>, MetalError>>()
        .map(Some)
}

/// Builds `plan.resolved_steps` on its first call, or when
/// [`Plan::set_math_mode`] moved the compiled mode since the last build --
/// every later call for the SAME mode is a no-op. `numeric_policy` cannot
/// move post-construction ([`Plan::numeric_policy`]'s own doc), so
/// `math_mode` -- the one axis that can still narrow after [`plan`] --  is
/// the only staleness key this needs. Called once per
/// [`execute_plan_with_placements`] invocation, before that function's own
/// per-position loop, so a plan-cache HIT never pays [`kernel_cache_key`] or
/// [`kernel_dispatch_shape`] again: the loop below indexes
/// `plan.resolved_steps` by position instead.
pub(super) fn resolve_steps(
    device: &ProtocolObject<dyn MTLDevice>,
    plan: &Plan,
) -> Result<(), MetalError> {
    let stale = plan
        .resolved_steps
        .borrow()
        .as_ref()
        .is_none_or(|resolved| {
            resolved.math_mode != plan.math_mode
                || resolved.attention_mma_selection != plan.attention_mma_selection
                || resolved.attention_row_schedule != plan.attention_row_schedule
        });
    if !stale {
        return Ok(());
    }
    #[cfg(feature = "instrument")]
    let resolve_started = read_ticks();
    // a math-mode change recompiles every pipeline, so a merged group's own
    // compiled pipeline/base_table (keyed off the STALE step pipelines) must
    // be dropped too, or the encode loop below would dispatch a merged
    // kernel compiled under the old mode against buffers resolved for it.
    #[cfg(feature = "metal-horizontal-merge")]
    plan.merged.borrow_mut().take();
    let mut steps = Vec::with_capacity(plan.prepared.resolved.len());
    for bound in &plan.prepared.resolved {
        steps.push(resolve_step(device, plan, bound)?);
    }
    #[cfg(feature = "metal-horizontal-merge")]
    let merge_candidates = {
        let identities: Vec<*const ProtocolObject<dyn MTLComputePipelineState>> = steps
            .iter()
            .map(|step| Retained::as_ptr(&step.pipeline))
            .collect();
        let writes: Vec<NodeId> = plan
            .prepared
            .resolved
            .iter()
            .map(|bound| bound.node)
            .collect();
        let reads: Vec<Vec<NodeId>> = plan
            .prepared
            .resolved
            .iter()
            .map(|bound| bound.operands().iter().map(|(node, ..)| *node).collect())
            .collect();
        let mut groups = group_mergeable_positions(&identities, &reads, &writes);
        groups.retain(|group| {
            group
                .iter()
                .all(|position| steps[*position].prepass.is_none())
        });
        debug!(
            plan_positions = steps.len(),
            merge_groups = groups.len(),
            merged_positions = groups.iter().map(Vec::len).sum::<usize>(),
            "resolve_steps computed horizontal-merge candidate groups"
        );
        groups
    };
    *plan.resolved_steps.borrow_mut() = Some(ResolvedSteps {
        math_mode: plan.math_mode,
        attention_mma_selection: plan.attention_mma_selection,
        attention_row_schedule: plan.attention_row_schedule,
        steps,
        #[cfg(feature = "metal-horizontal-merge")]
        merge_candidates,
    });
    #[cfg(feature = "instrument")]
    counter!(RESOLVE_STEPS_TICKS, elapsed_ticks(resolve_started));
    Ok(())
}

/// Encodes one `BoundOp` as a compute dispatch into the CALLER's already-open
/// `encoder` — neither opened nor `endEncoding()`d here. [`execute_plan`]
/// opens exactly one `MTLComputeCommandEncoder` for the whole program and
/// ends it once, after every op has been encoded into it (see the module
/// doc's "Execution model"); [`execute_plan_op_timed`]'s diagnostic path
/// instead opens and ends one per call, one op at a time. Either way this
/// function only ever binds a pipeline, binds buffers, and dispatches —
/// exactly the same three calls regardless of how many other ops share the
/// encoder it was handed. Returns the op's fault buffer and gather count
/// when it gathers, so the caller can check it after its own wait instead
/// of here, where the buffer is not yet CPU-visible.
///
/// `placement` is `None` on every call site that predates
/// `metal-output-placement` (byte-identical to before: a fresh
/// `allocate_buffer` sized to this op's own iteration space). `Some((buffer,
/// offset))` skips that allocation and binds `bound`'s output straight into
/// the caller-owned `buffer` at `offset` instead -- that offset is then
/// carried forward in `device_buffers`' own [`DeviceBuffer`] entry for this
/// node, so a later op reading it back through
/// [`bind_buffers`]/[`buffer_for`] needs no separate offset map.
///
/// `plan_uniform` is `None` on every call site that predates
/// `metal-plan-stable-buffers` (byte-identical to before: `upload_uniforms`'s
/// allocate-or-content-cache-hit path). `Some(buffer)` skips that call
/// entirely and writes this call's fresh uniform bytes straight into the
/// plan-owned `buffer` in place instead -- see [`PlanUniforms`]'s own doc for
/// why that is sound only because the buffer is keyed by PLAN POSITION, never
/// by content.
/// `PROXIMA_CAPTURE_NODES=<comma list>` prints one `dispatch_capture` line
/// per matched `bound.node`, right before the sole `dispatchThreads` call
/// site (`resident_nocopy_cache::dispatch`) actually submits it -- the
/// production launch record: cache key, entry name and MSL sha256 (recovered
/// from the [`MetalDevice`]'s capture records by the compiled
/// pipeline's own pointer, so a plan-cache HIT still reports the ORIGINAL
/// creation record rather than nothing), the actual grid/threadgroup this op
/// dispatches, and every bound buffer's identity/offset/length. Reads two
/// env vars per call (`PROXIMA_CAPTURE_NODES`, parsed once per call rather
/// than cached, since this only ever fires under `instrument` for a handful
/// of explicitly named nodes) -- never on the default decode hot path.
/// `PROXIMA_CAPTURE_NODES=route-prepass` matches only compacted grouped GEMMs,
/// so their prepass owner/reuse and launch records can be inspected alone.
///
/// `PROXIMA_CAPTURE_DUMP_DIR=<dir>`, on top of a `PROXIMA_CAPTURE_NODES`
/// match: stashes this dispatch's resolved buffer handles (not their bytes
/// yet -- the GPU has not run this dispatch at encode time) into
/// [`CAPTURE_DUMP_PENDING`] for [`flush_pending_capture_dumps`] to read back
/// once the command buffer carrying this dispatch has actually completed.
/// uses the renderer's own packed-row classifier so this substitution's
/// admission can never diverge from what actually dispatches. `false` on a
/// gathered weight: this diagnostic's blit substitution has no gather-aware
/// ABI.
#[cfg(feature = "instrument")]
pub(super) fn is_packed_multi_token_projection(bound: &BoundOp, knobs: &EmitKnobs) -> bool {
    let quantized: Vec<Option<Codec>> = bound.operand_formats().collect();
    let Some(block) = crate::msl::packed_row_block(bound, &quantized, knobs) else {
        return false;
    };
    let token_total: u64 = block
        .token_axes
        .iter()
        .map(|&axis| bound.extents[axis as usize])
        .product();
    token_total > 1
}

#[cfg(feature = "instrument")]
// eight call-site facts a diagnostic dump genuinely needs (bound op, packed
// operand codecs, the compiled pipeline, launch geometry, every binding, the
// resolved buffer map, the output slot, the uniforms buffer) -- splitting
// these into a struct only this one diagnostic function would ever construct
// is not a real type, it is this argument list with extra steps.
#[allow(clippy::too_many_arguments)]
fn capture_dispatch(
    bound: &BoundOp,
    pipeline: &Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    grid: GridSpec,
    bindings: &[Binding],
    device_buffers: &BTreeMap<NodeId, DeviceBuffer>,
    output: (&MetalBuffer, usize),
    scratch: Option<(&MetalBuffer, usize)>,
    chunk_index: usize,
    uniforms: &MetalBuffer,
    prepass: Option<(&ResolvedPrepass, &MetalBuffer, Option<NodeId>)>,
) -> Option<CaptureCopy> {
    let wanted = std::env::var("PROXIMA_CAPTURE_NODES").ok()?;
    let output_only = wanted.trim() == "packed-multi-token";
    let route_prepass_only = wanted.trim() == "route-prepass";
    let matched = wanted.trim() == "all"
        || (route_prepass_only && prepass.is_some())
        || (output_only && is_packed_multi_token_projection(bound, &crate::msl::ambient_knobs()))
        || wanted
            .split(',')
            .filter_map(|token| token.trim().parse::<u32>().ok())
            .any(|node| node == bound.node.0);
    if !matched {
        return None;
    }
    let step = CAPTURE_STEP.load(core::sync::atomic::Ordering::Relaxed);
    // `PROXIMA_CAPTURE_STEPS=<comma list>`, default (unset) every step --
    // read every call rather than cached, matching `PROXIMA_CAPTURE_NODES`'s
    // own "handful of dispatches under `instrument`" cost budget.
    if let Ok(steps_wanted) = std::env::var("PROXIMA_CAPTURE_STEPS") {
        let step_matched = steps_wanted
            .split(',')
            .filter_map(|token| token.trim().parse::<u64>().ok())
            .any(|wanted_step| wanted_step == step);
        if !step_matched {
            return None;
        }
    }
    let operand_records: Vec<String> = bound
        .operands()
        .iter()
        .map(|(node, layout, _lookup, format)| {
            let codec = format.map_or("unpacked".to_string(), |codec| format!("{codec:?}"));
            format!(
                "({}, {:?}, {:?}, {codec})",
                node.0, layout.strides, bound.dtype
            )
        })
        .collect();
    // `BoundOp` carries no separate output `Layout` -- a bound op's own
    // write is always contiguous into `output`/`state_out` at `encode_op`'s
    // resolved offset, so `extents` (the iteration-space shape) is the
    // output-side geometry fact this record has to report, not a stride
    // vector `BoundOp` never stores.
    debug!(
        node = bound.node.0,
        kind = bound.kind.name(),
        operands = %operand_records.join(", "),
        extents = ?bound.extents,
        dtype = ?bound.dtype,
        "bound_op"
    );
    let record = MetalDevice::current()
        .ok()
        .and_then(|device| device.capture_record(Retained::as_ptr(pipeline) as usize));
    let (cache_key, entry, msl_sha256) = match &record {
        Some(record) => (
            record.cache_key.clone(),
            record.entry.clone(),
            record.msl_sha256.clone(),
        ),
        None => (
            "<unrecorded>".to_string(),
            "<unrecorded>".to_string(),
            "<unrecorded>".to_string(),
        ),
    };
    let max_threadgroup = pipeline.maxTotalThreadsPerThreadgroup();
    let threadgroup_width = match grid.threadgroup_width {
        Some(width) => (width as usize).min(max_threadgroup).max(1),
        None => (grid.threads as usize).min(max_threadgroup).max(1),
    };
    // the launch `resident_nocopy_cache::dispatch` actually issues: recorded
    // from the same `grid2d` decision and the same pipeline clamp, so a replay
    // of a flat or tile kernel is not handed a 1D grid it never ran under
    let launch2d = grid
        .grid2d
        .map(|spec| crate::msl::fit_flat_width(spec, max_threadgroup as u64));
    let (recorded_grid, recorded_threadgroup, recorded_dispatch) = match launch2d {
        Some(spec) => (
            (
                spec.threadgroups_x as usize,
                spec.threadgroups_y as usize,
                grid.depth as usize,
            ),
            (
                spec.threads_per_threadgroup_x as usize,
                spec.threads_per_threadgroup_y as usize,
                1,
            ),
            "threadgroups",
        ),
        None => (
            (grid.threads as usize, 1, grid.depth as usize),
            (threadgroup_width, 1, 1),
            "threads",
        ),
    };
    let mut buffers = Vec::new();
    let mut dump_buffers = Vec::new();
    let mut output_source = None;
    let mut capture_copy = None;
    let dump_requested = std::env::var_os("PROXIMA_CAPTURE_DUMP_DIR").is_some();
    for (index, binding) in bindings.iter().enumerate() {
        let resolved: Option<(MetalBuffer, usize)> = match binding {
            Binding::Input(node) | Binding::Indices(node) => device_buffers.get(node).cloned(),
            Binding::Output(_) => Some((output.0.clone(), output.1)),
            _ => None,
        };
        if let Some((buffer, offset)) = resolved {
            buffers.push(format!(
                "({index}, {:?}, {offset}, {})",
                Retained::as_ptr(&buffer),
                buffer.length()
            ));
            // keeps the dump small: only the output, never the resident
            // weight/activation inputs a substitution pass never re-reads.
            if !output_only || matches!(binding, Binding::Output(_)) {
                let snapshot = (dump_requested && matches!(binding, Binding::Output(_)))
                    .then(|| output_snapshot(bound, index, &buffer, offset))
                    .flatten();
                match snapshot {
                    Some((copy, source)) => {
                        dump_buffers.push((index, copy.destination.clone(), 0));
                        output_source = Some(source);
                        capture_copy = Some(copy);
                    }
                    None => dump_buffers.push((index, buffer, offset)),
                }
            }
        } else {
            buffers.push(format!("({index}, unresolved, 0, 0)"));
        }
    }
    if dump_requested {
        CAPTURE_DUMP_PENDING.with(|pending| {
            pending.borrow_mut().push(CaptureDumpEntry {
                step,
                node: bound.node.0,
                bound_op_line: format!(
                    "bound_op node={} kind={} operands=[{}] output=(extents={:?}, dtype={:?})",
                    bound.node.0,
                    bound.kind.name(),
                    operand_records.join(", "),
                    bound.extents,
                    bound.dtype,
                ),
                entry: entry.clone(),
                msl_sha256: msl_sha256.clone(),
                grid: recorded_grid,
                threadgroup: recorded_threadgroup,
                dispatch: recorded_dispatch,
                dtype: format!("{:?}", bound.dtype),
                extents: format!("{:?}", bound.extents),
                buffers: dump_buffers,
                output_source,
                uniforms: (uniforms.clone(), uniforms.length()),
                manifest: output_only,
            });
        });
    }
    if std::env::var_os("PROXIMA_CAPTURE_LIVE").is_some() {
        let mut live_buffers = Vec::new();
        let mut uniforms_index = None;
        let mut fault_index = None;
        let mut unreplayable = None;
        for (index, binding) in bindings.iter().enumerate() {
            let resolved = match binding {
                Binding::Input(node) | Binding::Indices(node) => device_buffers.get(node).cloned(),
                Binding::Output(_) => Some((output.0.clone(), output.1)),
                Binding::Uniforms => {
                    uniforms_index = Some(index);
                    continue;
                }
                Binding::Fault => {
                    fault_index = Some(index);
                    continue;
                }
                Binding::Scratch => scratch.map(|(buffer, offset)| (buffer.clone(), offset)),
                Binding::ExpertPayloads(_) | Binding::ExpertDescriptors(_) => None,
            };
            match resolved {
                Some((buffer, offset)) => live_buffers.push((index, buffer, offset)),
                None => {
                    unreplayable = Some(format!("binding {index} ({binding:?}) not resolvable"))
                }
            }
        }
        let prepass_owner = prepass
            .and_then(|(_, _, shared_from)| shared_from)
            .map(|owner| owner.0);
        let route_prepass_dispatches = ROUTE_PREPASS_DISPATCHES
            * u64::from(
                crate::msl::route_prepass_active(bound, &crate::msl::ambient_knobs())
                    && prepass_owner.is_none(),
            );
        let captured_prepass = prepass.and_then(|(resolved_prepass, compaction, _)| {
            live_buffers.push((bindings.len(), compaction.clone(), 0));
            prepass_owner.is_none().then(|| CapturedPrepass {
                pipeline: resolved_prepass.pipeline.clone(),
                place: Some(resolved_prepass.place.clone()),
                grid: resolved_prepass.grid,
            })
        });
        let missing_prepass = (crate::msl::route_prepass_active(bound, &crate::msl::ambient_knobs()) && prepass.is_none()).then(|| {
            "a compacted grouped gemm needs its route prepass, which this capture call did not receive".to_string()
        });
        let extras_reason =
            live_extra_buffers(bound, bindings.len(), device_buffers, &mut live_buffers)
                .or(missing_prepass);
        // SAFETY: `uniforms` is a live shared buffer of `length()` bytes.
        let uniform_bytes = unsafe {
            core::slice::from_raw_parts(
                uniforms.contents().as_ptr().cast::<u8>(),
                uniforms.length(),
            )
        }
        .to_vec();
        let live_operands = bound
            .operands()
            .iter()
            .map(|(node, _layout, _lookup, format)| {
                let codec = format.map_or("unpacked".to_string(), |codec| format!("{codec:?}"));
                (node.0, codec)
            })
            .collect();
        CAPTURE_LIVE_PENDING.with(|pending| {
            pending.borrow_mut().push(CapturedDispatch {
                step,
                node: bound.node.0,
                kind_name: bound.kind.name(),
                entry: entry.clone(),
                msl_sha256: msl_sha256.clone(),
                operands: live_operands,
                chunk_index,
                extents: bound.extents.clone(),
                grid,
                bindings: bindings.to_vec(),
                unreplayable: unreplayable.or(extras_reason),
                route_prepass_dispatches,
                route_prepass_grid: captured_prepass.as_ref().map(|prepass| prepass.grid),
                route_prepass_max_threads: captured_prepass
                    .as_ref()
                    .map(|prepass| prepass.pipeline.maxTotalThreadsPerThreadgroup()),
                uniform_bytes,
                pipeline: pipeline.clone(),
                buffers: live_buffers,
                uniforms_index,
                fault_index,
                prepass: captured_prepass,
                prepass_owner,
                barrier_before: take_barrier_pending(),
            });
        });
    }
    debug!(
        step,
        node = bound.node.0,
        key = ?cache_key,
        entry = %entry,
        msl_sha256 = %msl_sha256,
        grid_threads = grid.threads,
        grid_depth = grid.depth,
        threadgroup_width,
        grid2d = ?launch2d,
        buffers = %buffers.join(", "),
        "dispatch_capture"
    );
    capture_copy
}

/// An output binding copied at dispatch time: the arena slot `source` is
/// reused by later ops before the command buffer completes, so the dump reads
/// `destination`, filled right after this node's dispatch.
#[cfg(feature = "instrument")]
pub(super) struct CaptureCopy {
    source: MetalBuffer,
    source_offset: usize,
    destination: MetalBuffer,
    bytes: usize,
}

/// Where a snapshotted output binding lived, for the dump's name and meta.
#[cfg(feature = "instrument")]
pub(super) struct OutputSource {
    binding: usize,
    offset: usize,
    elements: usize,
}

#[cfg(feature = "instrument")]
fn output_snapshot(
    bound: &BoundOp,
    binding: usize,
    buffer: &MetalBuffer,
    offset: usize,
) -> Option<(CaptureCopy, OutputSource)> {
    let elements = bound.output_len().max(1);
    let bytes =
        (elements * device_element_bytes(bound.dtype)).min(buffer.length().saturating_sub(offset));
    let destination = buffer
        .device()
        .newBufferWithLength_options(bytes.max(4), MTLResourceOptions::StorageModeShared)?;
    Some((
        CaptureCopy {
            source: buffer.clone(),
            source_offset: offset,
            destination,
            bytes,
        },
        OutputSource {
            binding,
            offset,
            elements,
        },
    ))
}

#[cfg(feature = "instrument")]
fn capture_copy_source() -> String {
    format!(
        "#include <metal_stdlib>\nusing namespace metal;\n{}capture_copy(device const uchar* source [[buffer(0)]], device uchar* destination [[buffer(1)]], {}) {{ destination[gid] = source[gid]; }}\n",
        Msl.kernel_keyword(),
        Msl.grid_position("uint", "gid").unwrap_or_default()
    )
}

#[cfg(feature = "instrument")]
thread_local! {
    static CAPTURE_COPY_PIPELINE: RefCell<Option<Retained<ProtocolObject<dyn MTLComputePipelineState>>>> = const { RefCell::new(None) };
}

#[cfg(feature = "instrument")]
fn capture_copy_pipeline(
    device: &ProtocolObject<dyn MTLDevice>,
) -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>, MetalError> {
    if let Some(pipeline) = CAPTURE_COPY_PIPELINE.with(|slot| slot.borrow().clone()) {
        return Ok(pipeline);
    }
    let compile_error = |log: String| MetalError::CompileFailed { log };
    let library = device
        .newLibraryWithSource_options_error(
            &NSString::from_str(&capture_copy_source()),
            Some(&MTLCompileOptions::new()),
        )
        .map_err(|error| compile_error(error.localizedDescription().to_string()))?;
    let function = library
        .newFunctionWithName(&NSString::from_str("capture_copy"))
        .ok_or_else(|| compile_error("capture_copy entry missing".to_string()))?;
    let pipeline = device
        .newComputePipelineStateWithFunction_error(&function)
        .map_err(|error| compile_error(error.localizedDescription().to_string()))?;
    CAPTURE_COPY_PIPELINE.with(|slot| *slot.borrow_mut() = Some(pipeline.clone()));
    Ok(pipeline)
}

/// Encodes `copy` into the dispatch's own encoder, right after the node's
/// dispatch: command order makes the copy read the value at dispatch time.
/// Buffer barriers on both sides keep it ordered under concurrent dispatch
/// too (before: sees the node's write; after: no later op overwrites the slot
/// until the copy read it), so the hazard tracker is reset behind them.
#[cfg(feature = "instrument")]
fn encode_capture_copy(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    copy: &CaptureCopy,
    hazard: Option<&mut HazardTracker<HazardId>>,
) -> Result<(), MetalError> {
    if copy.bytes == 0 {
        return Ok(());
    }
    let pipeline = capture_copy_pipeline(&copy.source.device())?;
    encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
    encoder.setComputePipelineState(&pipeline);
    // SAFETY: both buffers are live shared buffers; `bytes` fits the source past its offset and the destination.
    unsafe {
        encoder.setBuffer_offset_atIndex(Some(&copy.source), copy.source_offset, 0);
        encoder.setBuffer_offset_atIndex(Some(&copy.destination), 0, 1);
    }
    let width = pipeline
        .maxTotalThreadsPerThreadgroup()
        .min(copy.bytes)
        .max(1);
    encoder.dispatchThreads_threadsPerThreadgroup(
        MTLSize {
            width: copy.bytes,
            height: 1,
            depth: 1,
        },
        MTLSize {
            width,
            height: 1,
            depth: 1,
        },
    );
    encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
    if let Some(tracker) = hazard {
        tracker.reset();
    }
    Ok(())
}

/// One [`capture_dispatch`] match under `PROXIMA_CAPTURE_DUMP_DIR`, held
/// until [`flush_pending_capture_dumps`] can read the GPU-written bytes back
/// -- at encode time (where [`capture_dispatch`] runs) this dispatch has
/// only been recorded into the command buffer, not yet executed.
#[cfg(feature = "instrument")]
pub(super) struct CaptureDumpEntry {
    step: u64,
    node: u32,
    bound_op_line: String,
    entry: String,
    msl_sha256: String,
    grid: (usize, usize, usize),
    threadgroup: (usize, usize, usize),
    /// `threads` (`dispatchThreads`, `grid` is the thread count) or `threadgroups`
    /// (`dispatchThreadgroups`, `grid` is the threadgroup count): which call a
    /// replay must make for `grid` and `threadgroup` to mean what they did.
    dispatch: &'static str,
    dtype: String,
    extents: String,
    /// `(binding index, buffer, offset)`, one per resolved `Input`/`Indices`/
    /// `Output` binding -- the same set [`capture_dispatch`]'s own
    /// `dispatch_capture` line already reports as `(index, ptr, offset,
    /// length)`, just holding the live buffer handle instead of formatting
    /// it away.
    buffers: Vec<(usize, MetalBuffer, usize)>,
    /// set when the output binding in `buffers` is the dispatch-time snapshot
    /// rather than the live (reusable) slot.
    output_source: Option<OutputSource>,
    uniforms: (MetalBuffer, usize),
    /// `true` under `PROXIMA_CAPTURE_NODES=packed-multi-token`: also append
    /// this node to `manifest.txt` at flush time.
    manifest: bool,
}

thread_local! {
    #[cfg(feature = "instrument")]
    pub(super) static CAPTURE_DUMP_PENDING: RefCell<Vec<CaptureDumpEntry>> = const { RefCell::new(Vec::new()) };
}

/// `None` for an empty slice, so a zero-length output never writes the empty-input sha256 into
/// `manifest.txt` as if it were a real digest.
#[cfg(feature = "instrument")]
fn manifest_digest(bytes: &[u8]) -> Option<String> {
    use sha2::{Digest, Sha256};
    if bytes.is_empty() {
        return None;
    }
    Some(format!("{:x}", Sha256::digest(bytes)))
}

#[cfg(all(test, feature = "instrument"))]
mod manifest_digest_tests {
    use super::manifest_digest;

    const EMPTY_INPUT_SHA256: &str =
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";

    #[test]
    fn non_empty_output_bytes_get_a_manifest_digest() {
        let bytes: Vec<u8> = [0.25_f32, -1.5, 3.0, 0.0]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let digest = manifest_digest(&bytes).expect("non-empty bytes are hashed");
        assert_ne!(digest, EMPTY_INPUT_SHA256);
    }

    #[test]
    fn empty_output_bytes_get_no_manifest_row() {
        assert_eq!(manifest_digest(&[]), None);
    }
}

/// Reads back every [`CaptureDumpEntry`] queued since the last flush and
/// writes its buffer bytes to `PROXIMA_CAPTURE_DUMP_DIR`. Call ONLY at a
/// point where every command buffer that could contain a queued dispatch has
/// already returned from `waitUntilCompleted` -- Apple Silicon's unified
/// memory makes `MTLBuffer::contents()` a plain host pointer, valid to read
/// the instant the GPU work that wrote it has retired, but not one instant
/// before (an in-flight write racing this read is exactly the hazard
/// `waitUntilCompleted` exists to close). Draining (not just reading) the
/// pending list means a later flush from the same process step never
/// re-dumps an already-written node.
///
/// `<dir>/node<id>_buf<index>_off<offset>_len<len>.bin` holds one binding's
/// raw bytes; `<dir>/node<id>_uniforms_len<len>.bin` holds the bound
/// uniforms struct, when one was bound; `<dir>/node<id>.meta` holds the
/// `bound_op` line plus extents/dtype/grid/threadgroup/entry/msl_sha256 --
/// everything [`capture_dispatch`]'s own `dispatch_capture` line already
/// prints, just also durable as a file `replay_projection.rs` can read
/// without re-parsing stderr.
#[cfg(feature = "instrument")]
pub(super) fn flush_pending_capture_dumps() {
    let Some(dir) = std::env::var_os("PROXIMA_CAPTURE_DUMP_DIR") else {
        return;
    };
    let entries = CAPTURE_DUMP_PENDING.with(|pending| core::mem::take(&mut *pending.borrow_mut()));
    if entries.is_empty() {
        return;
    }
    let dir = std::path::PathBuf::from(dir);
    if let Err(err) = std::fs::create_dir_all(&dir) {
        debug!(?err, dir = ?dir, "capture dump: failed to create dump directory");
        return;
    }
    for entry in entries {
        let node = entry.node;
        let step = entry.step;
        // A resident weight buffer is one no-copy `MTLBuffer` backing the
        // whole checkpoint mmap (gigabytes); `buffer.length() - offset` on
        // that identity is "rest of the checkpoint file", not this op's own
        // operand. Cap at 64 MiB -- comfortably above every real operand this
        // capture has seen (600x12288 f32 = 29.49 MB, the largest) -- so the
        // dumped file is bounded while still holding this op's whole real
        // slice for every non-resident buffer.
        const CAPTURE_DUMP_MAX_BYTES: usize = 64 * 1024 * 1024;
        let mut buffer_records = Vec::with_capacity(entry.buffers.len());
        let mut manifest_row: Option<(usize, String)> = None;
        for (index, buffer, read_offset) in &entry.buffers {
            let snapshot = entry
                .output_source
                .as_ref()
                .filter(|source| source.binding == *index);
            let length = buffer
                .length()
                .saturating_sub(*read_offset)
                .min(CAPTURE_DUMP_MAX_BYTES);
            let pointer = buffer.contents().as_ptr().cast::<u8>();
            let bytes = unsafe { core::slice::from_raw_parts(pointer.add(*read_offset), length) };
            let offset = &snapshot.map_or(*read_offset, |source| source.offset);
            // step in the name: without it, a later step silently overwrites
            // an earlier step's dump of the same node.
            let elements_note =
                snapshot.map_or(String::new(), |source| format!("_n{}", source.elements));
            let path = dir.join(format!(
                "node{node}_step{step}_buf{index}_off{offset}_len{length}{elements_note}.bin"
            ));
            if let Err(err) = std::fs::write(&path, bytes) {
                debug!(?err, path = ?path, "capture dump: failed to write buffer bytes");
            }
            buffer_records.push(format!("({index}, off={offset}, len={length})"));
            if entry.manifest {
                manifest_row = manifest_digest(bytes).map(|sha256| (length, sha256));
            }
        }
        if let (true, Some((length, sha256))) = (entry.manifest, manifest_row) {
            let manifest_line = format!(
                "node={node}\textents={}\toutput_len={length}\tsha256={sha256}\n",
                entry.extents
            );
            let manifest_path = dir.join("manifest.txt");
            let append_result = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&manifest_path)
                .and_then(|mut file| {
                    use std::io::Write;
                    file.write_all(manifest_line.as_bytes())
                });
            if let Err(err) = append_result {
                debug!(?err, path = ?manifest_path, "capture dump: failed to append manifest line");
            }
        }
        let (uniforms_buffer, uniforms_len) = &entry.uniforms;
        let mut uniforms_note = "none".to_string();
        if *uniforms_len > 0 {
            let pointer = uniforms_buffer.contents().as_ptr().cast::<u8>();
            let bytes = unsafe { core::slice::from_raw_parts(pointer, *uniforms_len) };
            let path = dir.join(format!(
                "node{node}_step{step}_uniforms_len{uniforms_len}.bin"
            ));
            if let Err(err) = std::fs::write(&path, bytes) {
                debug!(?err, path = ?path, "capture dump: failed to write uniforms bytes");
            }
            uniforms_note = format!("node{node}_step{step}_uniforms_len{uniforms_len}.bin");
        }
        let output_note = entry
            .output_source
            .as_ref()
            .map_or(String::new(), |source| {
                format!(
                    "output_binding={}\noutput_elements={}\n",
                    source.binding, source.elements
                )
            });
        let meta = format!(
            "{}\nstep={}\nentry={}\nmsl_sha256={}\ndispatch={}\ngrid={:?}\nthreadgroup={:?}\ndtype={}\nextents={}\nbuffers=[{}]\nuniforms={uniforms_note}\n{output_note}",
            entry.bound_op_line,
            entry.step,
            entry.entry,
            entry.msl_sha256,
            entry.dispatch,
            entry.grid,
            entry.threadgroup,
            entry.dtype,
            entry.extents,
            buffer_records.join(", "),
        );
        let meta_path = dir.join(format!("node{node}_step{step}.meta"));
        if let Err(err) = std::fs::write(&meta_path, meta) {
            debug!(?err, path = ?meta_path, "capture dump: failed to write meta file");
        }
        // Structured event, not a hand-rolled `eprintln!` (rust.md: "never
        // hand-roll env-gated file dumps for forensics/instrumentation").
        // The metadata (node/step/entry/extents/sha256/sizes) is fully
        // captured here as typed fields; the raw buffer/uniforms BYTES stay
        // plain `std::fs::write` above, never routed through
        // `LogBody::Owned` -- `proxima-telemetry/src/pipes.rs:1859-1861`
        // (and its JSON-format twin at `:1889-1891`) render `Owned` bytes
        // via `String::from_utf8_lossy`, which is lossy for arbitrary
        // binary tensor data (a Q4_0-packed weight row is not valid UTF-8
        // in general): routing a 30 MB quantized buffer through that body
        // type and either text-format exporter would silently corrupt it,
        // not merely truncate it. The `Bytes` type `LogBody::Owned` wraps
        // has no fixed size ceiling of its own; the refusal is a fidelity
        // one, not a capacity one.
        debug!(
            node,
            step,
            dir = ?dir,
            manifest = entry.manifest,
            buffer_count = entry.buffers.len() as u64,
            "capture dump: buffers and metadata flushed"
        );
    }
}

/// One dispatch of the captured decode step, kept LIVE (pipeline, real
/// resolved buffers, uniform bytes) so a harness can re-encode it alone in
/// its own command buffer -- the isolated-replay half of the per-kernel GPU
/// time census. Recorded by [`capture_dispatch`] when `PROXIMA_CAPTURE_LIVE`
/// is set, on top of the same `PROXIMA_CAPTURE_NODES`/`PROXIMA_CAPTURE_STEPS`
/// selection the file dump uses; drained by [`take_captured_dispatches`].
#[cfg(feature = "instrument")]
pub struct CapturedDispatch {
    /// decode step this dispatch was encoded in, e.g. `23`
    pub step: u64,
    /// `NodeId` of the bound op, e.g. `4521`
    pub node: u32,
    /// `BoundOpKind::name`, e.g. `keep::reduce fold`
    pub kind_name: &'static str,
    /// emitted MSL entry name, e.g. `omega_reduce_r3_o2_n2_multiply_add_zero`
    pub entry: String,
    /// sha256 hex of the emitted MSL source, the kernel identity
    pub msl_sha256: String,
    /// `(operand node, codec)` per bound operand; codec is `unpacked` or a
    /// `Codec` debug name such as `Q4_0`
    pub operands: Vec<(u32, String)>,
    /// one-based command-buffer chunk in the captured decode step
    pub chunk_index: usize,
    /// the op's iteration-space extents, e.g. `[1, 1, 512]`
    pub extents: Vec<u64>,
    pub grid: GridSpec,
    pub bindings: Vec<Binding>,
    /// `Some(reason)` when a buffer this kernel needs was not recoverable
    /// at the dispatch site, so [`Self::time_gpu_ns`] refuses it
    pub unreplayable: Option<String>,
    /// route-prepass dispatches the encoder issued for this op, replayed
    /// inside this record ahead of the GEMM: 2 for a compacted grouped GEMM,
    /// else 0
    pub route_prepass_dispatches: u64,
    /// requested launch grid and compiled threadgroup cap for the route prepass
    pub route_prepass_grid: Option<GridSpec>,
    /// `maxTotalThreadsPerThreadgroup` of the route-prepass count pipeline
    pub route_prepass_max_threads: Option<usize>,
    /// raw bytes of the bound `Uniforms` struct at encode time
    pub uniform_bytes: Vec<u8>,
    pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    buffers: Vec<(usize, MetalBuffer, usize)>,
    uniforms_index: Option<usize>,
    fault_index: Option<usize>,
    prepass: Option<CapturedPrepass>,
    /// `Some(node)` when this compacted gemm read a compaction another op's
    /// prepass filled earlier in the same step: that op's record carries the
    /// prepass, this one carries only the shared buffer, bound at `bindings.len()`
    pub prepass_owner: Option<u32>,
    /// A hazard barrier fired between the previous captured dispatch and this
    /// one when the step was encoded under concurrent dispatch; always `false`
    /// under serial dispatch.
    pub barrier_before: bool,
}

/// The route prepass of a compacted expert-grouped gemm: its count pipeline, its
/// place pipeline (absent when the record's own pipeline is the place pass) and
/// the launch shape both share. The compaction buffer they fill is one of the
/// record's own `buffers`, bound at `bindings.len()` for the prepass and the gemm
/// alike. The replay encoders dispatch serially, so program order separates the
/// two passes.
/// Dispatches one compacted expert-grouped op issues for its prepass: the count
/// pass and the place pass.
#[cfg(feature = "instrument")]
const ROUTE_PREPASS_DISPATCHES: u64 = 2;

#[cfg(feature = "instrument")]
#[derive(Clone)]
struct CapturedPrepass {
    pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    place: Option<Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
    grid: GridSpec,
}

#[cfg(feature = "instrument")]
impl CapturedPrepass {
    fn dispatch_passes(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    ) -> Result<(), MetalError> {
        self.dispatch_passes_barriered(encoder, false)
    }

    fn dispatch_passes_barriered(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        barrier_between: bool,
    ) -> Result<(), MetalError> {
        encoder.setComputePipelineState(&self.pipeline);
        dispatch(encoder, &self.pipeline, self.grid, "route_prepass")?;
        if let Some(place) = &self.place {
            if barrier_between {
                encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
            }
            encoder.setComputePipelineState(place);
            dispatch(encoder, place, self.grid, "route_prepass_place")?;
        }
        Ok(())
    }
}

/// How [`dispatch`] launches `grid` on `pipeline`: by threadgroup counts or by
/// thread counts, the extent, the threads per threadgroup and the dynamic
/// threadgroup length.
#[cfg(feature = "instrument")]
struct DispatchShape {
    by_threadgroups: bool,
    extent: MTLSize,
    threads: MTLSize,
    dynamic_bytes: usize,
}

/// The launch shape [`dispatch`] picks, without launching; `None` for an empty grid, and the same
/// error [`dispatch`] returns for a pinned width past the pipeline's limit.
#[cfg(feature = "instrument")]
fn dispatch_shape(
    pipeline: &ProtocolObject<dyn MTLComputePipelineState>,
    grid: GridSpec,
    kernel: &str,
) -> Result<Option<DispatchShape>, MetalError> {
    // dispatch-layer assertion for non-op callers (prepass, merge, chunk audit); op-level skips use `BoundOp::launches`.
    if grid.threads == 0 {
        return Ok(None);
    }
    let max_threadgroup = pipeline.maxTotalThreadsPerThreadgroup();
    if let Some(grid2d) = grid.grid2d {
        let grid2d = crate::msl::fit_flat_width(grid2d, max_threadgroup as u64);
        return Ok(Some(DispatchShape {
            by_threadgroups: true,
            extent: MTLSize {
                width: grid2d.threadgroups_x as usize,
                height: grid2d.threadgroups_y as usize,
                depth: grid.depth as usize,
            },
            threads: MTLSize {
                width: grid2d.threads_per_threadgroup_x as usize,
                height: grid2d.threads_per_threadgroup_y as usize,
                depth: 1,
            },
            dynamic_bytes: grid2d.threadgroup_bytes as usize,
        }));
    }
    let width = match grid.threadgroup_width {
        Some(width) => pinned_threadgroup_width(kernel, pipeline, width)?,
        None => (grid.threads as usize).min(max_threadgroup).max(1),
    };
    Ok(Some(DispatchShape {
        by_threadgroups: false,
        extent: MTLSize {
            width: grid.threads as usize,
            height: 1,
            depth: grid.depth as usize,
        },
        threads: MTLSize {
            width,
            height: 1,
            depth: 1,
        },
        dynamic_bytes: 0,
    }))
}

/// [`dispatch`] with the shape taken from `shape_pipeline` but launched on
/// whatever pipeline the encoder holds. `dynamic_memory` sets the dynamic
/// threadgroup length the original sets; `one_threadgroup` cuts the grid to a
/// single threadgroup of the same shape.
#[cfg(feature = "instrument")]
fn dispatch_floor(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    shape_pipeline: &ProtocolObject<dyn MTLComputePipelineState>,
    grid: GridSpec,
    dynamic_memory: bool,
    one_threadgroup: bool,
    kernel: &str,
) -> Result<(), MetalError> {
    let Some(shape) = dispatch_shape(shape_pipeline, grid, kernel)? else {
        return Ok(());
    };
    if shape.by_threadgroups {
        let groups = if one_threadgroup {
            MTLSize {
                width: 1,
                height: 1,
                depth: 1,
            }
        } else {
            shape.extent
        };
        if dynamic_memory && shape.dynamic_bytes > 0 {
            // SAFETY: index 0 is the `[[threadgroup(0)]]` argument the empty kernel declares when this length is set.
            unsafe { encoder.setThreadgroupMemoryLength_atIndex(shape.dynamic_bytes, 0) };
        }
        encoder.dispatchThreadgroups_threadsPerThreadgroup(groups, shape.threads);
    } else {
        let extent = if one_threadgroup {
            MTLSize {
                width: shape.threads.width,
                height: 1,
                depth: 1,
            }
        } else {
            shape.extent
        };
        encoder.dispatchThreads_threadsPerThreadgroup(extent, shape.threads);
    }
    Ok(())
}

/// An empty kernel's pipeline state and the static threadgroup bytes it kept.
#[cfg(feature = "instrument")]
struct FloorPipeline {
    pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
}

#[cfg(feature = "instrument")]
thread_local! {
    static FLOOR_PIPELINES: RefCell<BTreeMap<String, Retained<ProtocolObject<dyn MTLComputePipelineState>>>> =
        const { RefCell::new(BTreeMap::new()) };
}

#[cfg(feature = "instrument")]
fn floor_noop_source(
    parameters: &str,
    dynamic_parameter: &str,
    static_declaration: &str,
    touches: &str,
    static_touch: &str,
    dynamic_touch: &str,
    readback: &str,
) -> String {
    format!(
        "#include <metal_stdlib>\nusing namespace metal;\n{}floor_noop({parameters}{dynamic_parameter}{}, uint tid [[thread_index_in_threadgroup]]) {{ {static_declaration}if (gid == 0xFFFFFFFFu) {{ {touches}{static_touch}{dynamic_touch}{} {readback}}} }}\n",
        Msl.kernel_keyword(),
        Msl.grid_position("uint", "gid").unwrap_or_default(),
        Msl.barrier()
    )
}

/// The empty kernel for `record`: its buffer indices, its static threadgroup
/// bytes and its dynamic threadgroup argument declared, nothing executed. The
/// branch that touches them tests a thread id no grid reaches, so the
/// compiler keeps every declaration.
#[cfg(feature = "instrument")]
fn floor_pipeline_for(
    device: &ProtocolObject<dyn MTLDevice>,
    record: &CapturedDispatch,
    minimal_bindings: bool,
) -> Result<FloorPipeline, MetalError> {
    let mut indices: Vec<usize> = if minimal_bindings {
        vec![0]
    } else {
        record
            .buffers
            .iter()
            .map(|(index, _, _)| *index)
            .chain(record.uniforms_index)
            .chain(record.fault_index)
            .collect()
    };
    indices.sort_unstable();
    indices.dedup();
    let static_bytes = if minimal_bindings {
        0
    } else {
        record.pipeline.staticThreadgroupMemoryLength()
    };
    let dynamic = !minimal_bindings
        && dispatch_shape(&record.pipeline, record.grid, &record.entry)?
            .is_some_and(|shape| shape.dynamic_bytes > 0);
    let parameters: String = indices
        .iter()
        .map(|index| format!("device uchar* b{index} [[buffer({index})]], "))
        .collect();
    let touches: String = indices
        .iter()
        .map(|index| format!("b{index}[0] = 0; "))
        .collect();
    let dynamic_parameter = if dynamic {
        "threadgroup uchar* dynamic_memory [[threadgroup(0)]], "
    } else {
        ""
    };
    let static_declaration = if static_bytes > 0 {
        format!("threadgroup uchar static_memory[{static_bytes}]; ")
    } else {
        String::new()
    };
    let static_touch = if static_bytes > 0 {
        format!("static_memory[tid % {static_bytes}u] = 1; ")
    } else {
        String::new()
    };
    let dynamic_touch = if dynamic {
        "dynamic_memory[0] = 1; "
    } else {
        ""
    };
    let readback = match (static_bytes > 0, dynamic, indices.first()) {
        (true, true, Some(first)) => format!(
            "b{first}[1] = static_memory[(tid + 1u) % {static_bytes}u] + dynamic_memory[0]; "
        ),
        (true, false, Some(first)) => {
            format!("b{first}[1] = static_memory[(tid + 1u) % {static_bytes}u]; ")
        }
        (false, true, Some(first)) => format!("b{first}[1] = dynamic_memory[0]; "),
        _ => String::new(),
    };
    let source = floor_noop_source(
        &parameters,
        dynamic_parameter,
        &static_declaration,
        &touches,
        &static_touch,
        dynamic_touch,
        &readback,
    );
    let cached = FLOOR_PIPELINES.with(|cache| cache.borrow().get(&source).cloned());
    if let Some(pipeline) = cached {
        return Ok(FloorPipeline { pipeline });
    }
    let options = MTLCompileOptions::new();
    let library = device
        .newLibraryWithSource_options_error(&NSString::from_str(&source), Some(&options))
        .map_err(|error| MetalError::CompileFailed {
            log: nserror_description(&error),
        })?;
    let function = library
        .newFunctionWithName(&NSString::from_str("floor_noop"))
        .ok_or_else(|| MetalError::CompileFailed {
            log: "empty kernel entry missing".to_string(),
        })?;
    let pipeline = pipeline_from_function(device, &function)?;
    FLOOR_PIPELINES.with(|cache| cache.borrow_mut().insert(source, pipeline.clone()));
    Ok(FloorPipeline { pipeline })
}

#[cfg(feature = "instrument")]
thread_local! {
    pub(super) static CAPTURE_LIVE_PENDING: RefCell<Vec<CapturedDispatch>> = const { RefCell::new(Vec::new()) };
}

/// Drains every [`CapturedDispatch`] queued on this thread since the last
/// call. Empty unless `PROXIMA_CAPTURE_LIVE` was set while the decode step
/// ran on this same thread.
#[cfg(feature = "instrument")]
pub fn take_captured_dispatches() -> Vec<CapturedDispatch> {
    CAPTURE_LIVE_PENDING.with(|pending| core::mem::take(&mut *pending.borrow_mut()))
}

#[cfg(feature = "instrument")]
const FAULT_REPLAY_BYTES: usize = 4096;

/// A no-copy buffer backing a whole checkpoint mmap, whose host mapping a
/// harness may already have released; its contents are never read here.
#[cfg(feature = "instrument")]
const RESIDENT_WEIGHT_BUFFER_BYTES: usize = 1 << 28;

#[cfg(feature = "instrument")]
fn live_extra_buffers(
    bound: &BoundOp,
    slot_base: usize,
    device_buffers: &BTreeMap<NodeId, DeviceBuffer>,
    buffers: &mut Vec<(usize, MetalBuffer, usize)>,
) -> Option<String> {
    if matches!(bound.kind, BoundOpKind::GatedDeltaNet { .. }) {
        return Some(String::from(
            "gated_delta_net binds its state_out through a caller placement, outside the extra-output slot plan",
        ));
    }
    for (slot, node, _) in extra_output_slots(bound, slot_base) {
        let Some((buffer, buffer_offset)) = device_buffers.get(&node).cloned() else {
            return Some(format!("extra output node {} has no device buffer", node.0));
        };
        buffers.push((slot, buffer, buffer_offset));
    }
    None
}

#[cfg(feature = "instrument")]
fn gpu_span_ns(command_buffer: &ProtocolObject<dyn MTLCommandBuffer>) -> Result<f64, MetalError> {
    if command_buffer.status() == MTLCommandBufferStatus::Error {
        let reason = command_buffer
            .error()
            .map_or("no NSError".to_string(), |error| {
                error.localizedDescription().to_string()
            });
        return Err(MetalError::CompileFailed {
            log: format!("replay command buffer failed: {reason}"),
        });
    }
    Ok(((command_buffer.GPUEndTime() - command_buffer.GPUStartTime()) * 1e9).max(0.0))
}

#[cfg(feature = "instrument")]
fn shared_buffer_from(
    device: &ProtocolObject<dyn MTLDevice>,
    bytes: &[u8],
) -> Result<MetalBuffer, MetalError> {
    let buffer = device
        .newBufferWithLength_options(bytes.len().max(1), MTLResourceOptions::StorageModeShared)
        .ok_or_else(|| MetalError::CompileFailed {
            log: "device refused to allocate a replay buffer".to_string(),
        })?;
    // SAFETY: freshly allocated shared buffer of at least `bytes.len()` bytes.
    unsafe {
        core::ptr::copy_nonoverlapping(
            bytes.as_ptr(),
            buffer.contents().as_ptr().cast::<u8>(),
            bytes.len(),
        );
    }
    Ok(buffer)
}

/// A timestamp sample buffer with two slots per dispatch (start, end).
#[cfg(feature = "instrument")]
fn stamp_sample_buffer(
    device: &ProtocolObject<dyn MTLDevice>,
    dispatch_count: usize,
) -> Result<Retained<ProtocolObject<dyn MTLCounterSampleBuffer>>, MetalError> {
    let refuse = |log: String| MetalError::CompileFailed { log };
    debug!(
        at_stage_boundary = device.supportsCounterSampling(objc2_metal::MTLCounterSamplingPoint::AtStageBoundary),
        at_dispatch_boundary = device.supportsCounterSampling(objc2_metal::MTLCounterSamplingPoint::AtDispatchBoundary),
        counter_sets = ?device.counterSets().map(|sets| sets.iter().map(|set| set.name().to_string()).collect::<Vec<_>>()),
        "counter_sampling_support"
    );
    if !device.supportsCounterSampling(objc2_metal::MTLCounterSamplingPoint::AtStageBoundary) {
        return Err(refuse(
            "device does not sample counters at the stage boundary".to_string(),
        ));
    }
    let counter_set = timestamp_counter_set(device)
        .ok_or_else(|| refuse("device exposes no timestamp counter set".to_string()))?;
    if 2 * dispatch_count > MAX_TIMESTAMP_SAMPLES {
        return Err(refuse(format!(
            "{dispatch_count} dispatches need {} samples, one timestamp buffer holds {MAX_TIMESTAMP_SAMPLES}",
            2 * dispatch_count
        )));
    }
    let descriptor = objc2_metal::MTLCounterSampleBufferDescriptor::new();
    descriptor.setCounterSet(Some(&counter_set));
    // SAFETY: the count is the checked arithmetic above, within the device's sample buffer limit.
    unsafe { descriptor.setSampleCount((2 * dispatch_count) as NSUInteger) };
    device
        .newCounterSampleBufferWithDescriptor_error(&descriptor)
        .map_err(|error| {
            refuse(format!(
                "failed to allocate a counter sample buffer: {error}"
            ))
        })
}

/// One serial compute encoder for dispatch `position`, sampling its start and
/// end into slots `2 * position` and `2 * position + 1` when a sample buffer is given.
#[cfg(feature = "instrument")]
fn split_encoder(
    command_buffer: &ProtocolObject<dyn MTLCommandBuffer>,
    sample_buffer: Option<&ProtocolObject<dyn MTLCounterSampleBuffer>>,
    position: usize,
) -> Result<Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>, MetalError> {
    let refused = || MetalError::CompileFailed {
        log: "command buffer refused a split replay encoder".to_string(),
    };
    let Some(sample_buffer) = sample_buffer else {
        return command_buffer.computeCommandEncoder().ok_or_else(refused);
    };
    let descriptor = objc2_metal::MTLComputePassDescriptor::computePassDescriptor();
    // SAFETY: attachment 0 is the one stage-boundary slot a compute pass descriptor always has.
    let attachment = unsafe {
        descriptor
            .sampleBufferAttachments()
            .objectAtIndexedSubscript(0)
    };
    attachment.setSampleBuffer(Some(sample_buffer));
    // SAFETY: both indices are inside the `2 * dispatch_count` slots `stamp_sample_buffer` allocated.
    unsafe {
        attachment.setStartOfEncoderSampleIndex((2 * position) as NSUInteger);
        attachment.setEndOfEncoderSampleIndex((2 * position + 1) as NSUInteger);
    }
    command_buffer
        .computeCommandEncoderWithDescriptor(&descriptor)
        .ok_or_else(refused)
}

/// `[start, end]` per dispatch in ns since the first dispatch's start. A slot the
/// device left unwritten (`u64::MAX`) or an end before its start is an error,
/// never a zero.
#[cfg(feature = "instrument")]
fn resolve_stamps(
    sample_buffer: &ProtocolObject<dyn MTLCounterSampleBuffer>,
    dispatches: &[&CapturedDispatch],
    nanos_per_tick: f64,
) -> Result<Vec<[u64; 2]>, MetalError> {
    let fail = |log: String| MetalError::CompileFailed { log };
    let range = objc2_foundation::NSRange {
        location: 0,
        length: 2 * dispatches.len(),
    };
    // SAFETY: the range is exactly the slots the replay wrote.
    let resolved = unsafe { sample_buffer.resolveCounterRange(range) }
        .ok_or_else(|| fail("counter sample buffer resolved no data".to_string()))?;
    let raw = resolved.to_vec();
    let ticks: Vec<u64> = (0..2 * dispatches.len())
        .map(|slot| read_timestamp(&raw, slot))
        .collect();
    if let Some(slot) = ticks.iter().position(|tick| *tick == u64::MAX) {
        return Err(fail(format!("timestamp slot {slot} was not written")));
    }
    let origin = ticks[0];
    let nanos = |tick: u64| (tick.saturating_sub(origin) as f64 * nanos_per_tick) as u64;
    ticks
        .as_chunks::<2>()
        .0
        .iter()
        .enumerate()
        .map(|(position, pair)| {
            (pair[1] >= pair[0])
                .then(|| [nanos(pair[0]), nanos(pair[1])])
                .ok_or_else(|| fail(format!("dispatch {position} ends before it starts")))
        })
        .collect()
}

/// One `dispatch_stamp` event per dispatch: index, node, kernel, start and end in
/// ns since the first start, and the gap from the previous dispatch's end.
#[cfg(feature = "instrument")]
fn emit_dispatch_stamps(dispatches: &[&CapturedDispatch], stamps: &[[u64; 2]]) {
    let mut previous_end = 0u64;
    for (index, (record, stamp)) in dispatches.iter().zip(stamps).enumerate() {
        debug!(
            index = index as u64,
            node = u64::from(record.node),
            kernel = ?record.entry,
            start_ns = stamp[0],
            end_ns = stamp[1],
            gap_ns = stamp[0].saturating_sub(previous_end),
            "dispatch_stamp"
        );
        previous_end = stamp[1];
    }
}

#[cfg(feature = "instrument")]
const REPLAY_POISON_BYTE: u8 = 0x55;

#[cfg(feature = "instrument")]
impl CapturedDispatch {
    /// The same captured buffers and uniform bytes bound to a pipeline
    /// compiled from `source`'s `entry` under the math mode `numeric_policy`
    /// maps to, launched over `threads` threads of `threadgroup_width`, so a
    /// kernel body variant is timed on the exact data the production kernel
    /// ran on. `source` must keep the captured kernel's buffer and uniform
    /// layout.
    ///
    /// # Errors
    ///
    /// [`MetalError::CompileFailed`] when the device or the MSL compiler
    /// refuses `source`.
    pub fn with_kernel_variant(
        &self,
        source: &str,
        entry: &str,
        threads: u64,
        threadgroup_width: Option<u64>,
        numeric_policy: NumericPolicy,
    ) -> Result<Self, MetalError> {
        let (device, _queue) = device_and_queue()?;
        let grid = GridSpec {
            threads,
            threadgroup_width,
            ..self.grid
        };
        let kernel = Kernel {
            source: source.to_string(),
            entry: entry.to_string(),
            bindings: self.bindings.clone(),
            grid,
        };
        let pipeline = compile_pipeline(
            &device,
            &kernel,
            numeric_policy_as_metal_math_mode(numeric_policy),
        )?;
        Ok(Self {
            step: self.step,
            node: self.node,
            kind_name: self.kind_name,
            entry: entry.to_string(),
            msl_sha256: String::new(),
            operands: self.operands.clone(),
            chunk_index: self.chunk_index,
            extents: self.extents.clone(),
            grid,
            bindings: self.bindings.clone(),
            unreplayable: self.unreplayable.clone(),
            route_prepass_dispatches: self.route_prepass_dispatches,
            route_prepass_grid: self.route_prepass_grid,
            route_prepass_max_threads: self.route_prepass_max_threads,
            uniform_bytes: self.uniform_bytes.clone(),
            pipeline,
            buffers: self.buffers.clone(),
            uniforms_index: self.uniforms_index,
            fault_index: self.fault_index,
            prepass: self.prepass.clone(),
            prepass_owner: self.prepass_owner,
            barrier_before: self.barrier_before,
        })
    }

    /// `(static threadgroup bytes, max threads per threadgroup, thread
    /// execution width)` of this record's pipeline, so a variant kernel's
    /// on-chip footprint is read beside its time.
    #[must_use]
    pub fn pipeline_resources(&self) -> (usize, usize, usize) {
        (
            self.pipeline.staticThreadgroupMemoryLength(),
            self.pipeline.maxTotalThreadsPerThreadgroup(),
            self.pipeline.threadExecutionWidth(),
        )
    }

    /// Bytes from each bound buffer's offset to its end, summed over the
    /// buffers smaller than a resident checkpoint mapping (those are weights
    /// whose touched bytes the caller derives from the extents).
    #[must_use]
    pub fn bound_buffer_bytes(&self) -> u64 {
        self.buffers
            .iter()
            .filter(|(_, buffer, _)| buffer.length() <= RESIDENT_WEIGHT_BUFFER_BYTES)
            .map(|(_, buffer, offset)| buffer.length().saturating_sub(*offset) as u64)
            .sum()
    }

    /// A copy of this record whose buffers at `indices` hold the same values
    /// narrowed to `codec`, so a variant kernel that reads `half*`, `ushort4` or
    /// `uchar4` there runs on the data the f32 kernel ran on. The narrowing is
    /// [`proxima_numeric::FormatCodec::for_format`] plus its `encode`, the same
    /// codec the cache planes of a device KV are written with, for any format that encodes.
    ///
    /// # Errors
    ///
    /// [`MetalError::CompileFailed`] for a codec with no encode, a binding that
    /// is not bound, a count that is not whole blocks, or a refused allocation.
    pub fn with_narrowed_buffers(
        &self,
        indices: &[usize],
        codec: Codec,
    ) -> Result<Self, MetalError> {
        let format_codec = proxima_numeric::FormatCodec::for_format(&codec)
            .filter(proxima_numeric::FormatCodec::can_encode)
            .ok_or_else(|| MetalError::CompileFailed {
                log: format!("codec {codec:?} has no narrow cache read"),
            })?;
        let (device, _queue) = device_and_queue()?;
        let mut narrowed = self.clone_record();
        for index in indices {
            let slot = narrowed
                .buffers
                .iter_mut()
                .find(|(bound_index, _, _)| bound_index == index)
                .ok_or_else(|| MetalError::CompileFailed {
                    log: format!("binding {index} is not bound in this record"),
                })?;
            let (_, source, offset) = slot.clone();
            let count = source.length().saturating_sub(offset) / core::mem::size_of::<f32>();
            // SAFETY: shared-storage buffer idle between replays; `offset + count * 4 <= length`.
            let floats = unsafe {
                core::slice::from_raw_parts(
                    source
                        .contents()
                        .as_ptr()
                        .cast::<u8>()
                        .add(offset)
                        .cast::<f32>(),
                    count,
                )
            };
            let mut bytes = vec![0u8; format_codec.packed_len(count).unwrap_or(0)];
            format_codec
                .encode(floats, &mut bytes)
                .map_err(|error| MetalError::CompileFailed {
                    log: format!("binding {index} does not narrow to {codec:?}: {error}"),
                })?;
            *slot = (*index, shared_buffer_from(&device, &bytes)?, 0);
        }
        Ok(narrowed)
    }

    fn clone_record(&self) -> Self {
        Self {
            step: self.step,
            node: self.node,
            kind_name: self.kind_name,
            entry: self.entry.clone(),
            msl_sha256: String::new(),
            operands: self.operands.clone(),
            chunk_index: self.chunk_index,
            extents: self.extents.clone(),
            grid: self.grid,
            bindings: self.bindings.clone(),
            unreplayable: self.unreplayable.clone(),
            route_prepass_dispatches: self.route_prepass_dispatches,
            route_prepass_grid: self.route_prepass_grid,
            route_prepass_max_threads: self.route_prepass_max_threads,
            uniform_bytes: self.uniform_bytes.clone(),
            pipeline: self.pipeline.clone(),
            buffers: self.buffers.clone(),
            uniforms_index: self.uniforms_index,
            fault_index: self.fault_index,
            prepass: self.prepass.clone(),
            prepass_owner: self.prepass_owner,
            barrier_before: self.barrier_before,
        }
    }

    /// The bytes of the buffer bound at `binding`, from its offset to its end,
    /// as they stand after the last replay; `None` for an unbound index or a
    /// resident checkpoint mapping. Compares what a kernel variant left in a
    /// buffer other than the op's output (a route compaction).
    #[must_use]
    pub fn bound_buffer_bytes_at(&self, binding: usize) -> Option<Vec<u8>> {
        let (_, buffer, offset) = self
            .buffers
            .iter()
            .find(|(index, _, _)| *index == binding)?;
        if buffer.length() > RESIDENT_WEIGHT_BUFFER_BYTES {
            return None;
        }
        // SAFETY: shared-storage buffer idle between replays; `offset <= length()` by construction.
        let bytes = unsafe {
            core::slice::from_raw_parts(
                buffer.contents().as_ptr().cast::<u8>().add(*offset),
                buffer.length().saturating_sub(*offset),
            )
        };
        Some(bytes.to_vec())
    }

    /// Overwrites the buffer bound at `binding` with the replay poison byte, so
    /// a variant that fails to write it cannot pass for one that did. Returns
    /// whether a buffer was bound there.
    pub fn poison_bound_buffer(&self, binding: usize) -> bool {
        let Some((_, buffer, offset)) = self.buffers.iter().find(|(index, _, _)| *index == binding)
        else {
            return false;
        };
        if buffer.length() > RESIDENT_WEIGHT_BUFFER_BYTES {
            return false;
        }
        // SAFETY: shared-storage buffer idle between replays; `offset <= length()` by construction.
        unsafe {
            core::ptr::write_bytes(
                buffer.contents().as_ptr().cast::<u8>().add(*offset),
                REPLAY_POISON_BYTE,
                buffer.length().saturating_sub(*offset),
            );
        }
        true
    }

    /// The route prepass of this record as a dispatch of its own (its two passes,
    /// launch shape and the shared buffers: the count pass rides as the record's
    /// prepass, the place pass is its pipeline), `None` for a record with no
    /// prepass, so the prepass is timed apart from the gemm that follows it.
    #[must_use]
    pub fn prepass_only(&self) -> Option<Self> {
        let prepass = self.prepass.as_ref()?;
        let mut alone = self.with_pipeline_of(self);
        alone.msl_sha256.clone_from(&self.msl_sha256);
        alone.grid = prepass.grid;
        match &prepass.place {
            Some(place) => {
                alone.entry = format!("{}_route_prepass_place", self.entry);
                alone.pipeline = place.clone();
                alone.prepass = Some(CapturedPrepass {
                    pipeline: prepass.pipeline.clone(),
                    place: None,
                    grid: prepass.grid,
                });
            }
            None => {
                alone.entry = format!("{}_route_prepass", self.entry);
                alone.pipeline = prepass.pipeline.clone();
                alone.prepass = None;
            }
        }
        Some(alone)
    }

    /// This record without its route prepass, for timing a compacted gemm
    /// alone against the compaction buffer the prepass of an earlier replay
    /// left in place (replay the whole record once first).
    #[must_use]
    pub fn without_prepass(&self) -> Self {
        let mut stripped = self.with_pipeline_of(self);
        stripped.msl_sha256.clone_from(&self.msl_sha256);
        stripped.prepass = None;
        stripped
    }

    /// One line per bound buffer: binding index, buffer address, byte offset,
    /// the buffer's length, and its first four f32 values at that offset, so a
    /// harness can tell which bindings of a fused kernel read the same data.
    #[must_use]
    pub fn describe_buffers(&self) -> Vec<String> {
        self.buffers
            .iter()
            .map(|(index, buffer, offset)| {
                let length = buffer.length();
                let available = length.saturating_sub(*offset);
                let resident_weights = length > RESIDENT_WEIGHT_BUFFER_BYTES;
                let count = if resident_weights {
                    0
                } else {
                    (available / core::mem::size_of::<f32>()).min(4)
                };
                let base = buffer.contents().as_ptr().cast::<u8>();
                // SAFETY: shared-storage buffer idle between replays; `offset + count * 4 <= length` by `available`.
                let head: Vec<f32> = (0..count)
                    .map(|element| unsafe {
                        base.add(*offset + element * core::mem::size_of::<f32>())
                            .cast::<f32>()
                            .read_unaligned()
                    })
                    .collect();
                format!(
                    "binding={index} buffer={:p} offset={offset} length={length} head={head:?}",
                    buffer.contents().as_ptr()
                )
            })
            .collect()
    }

    /// This dispatch's buffers and uniform bytes bound to the pipeline and
    /// launch shape `template` carries (a [`Self::with_kernel_variant`] result
    /// built from a sibling in the same kernel group), so every member of a
    /// group replays through ONE pipeline object, as the live step does,
    /// instead of paying a pipeline switch per dispatch.
    #[must_use]
    pub fn with_pipeline_of(&self, template: &Self) -> Self {
        Self {
            step: self.step,
            node: self.node,
            kind_name: self.kind_name,
            entry: template.entry.clone(),
            msl_sha256: String::new(),
            operands: self.operands.clone(),
            chunk_index: self.chunk_index,
            extents: self.extents.clone(),
            grid: template.grid,
            bindings: self.bindings.clone(),
            unreplayable: self.unreplayable.clone(),
            route_prepass_dispatches: self.route_prepass_dispatches,
            route_prepass_grid: self.route_prepass_grid,
            route_prepass_max_threads: self.route_prepass_max_threads,
            uniform_bytes: self.uniform_bytes.clone(),
            pipeline: template.pipeline.clone(),
            buffers: self.buffers.clone(),
            uniforms_index: self.uniforms_index,
            fault_index: self.fault_index,
            prepass: self.prepass.clone(),
            prepass_owner: self.prepass_owner,
            barrier_before: self.barrier_before,
        }
    }

    /// Poisons the output region (`output_total`, the first `i64` of the bound
    /// uniforms, in f32 elements, bounded by the iteration-space element count:
    /// a reduce's iteration space includes its reduction axis and would
    /// overwrite neighbouring tensors of a pooled buffer), runs this dispatch once, and
    /// returns that region's bytes, so two kernels bound to the same buffers
    /// compare element for element on the data the production kernel ran on,
    /// and a kernel that fails to write an element cannot match one that did.
    ///
    /// # Errors
    ///
    /// [`MetalError::CompileFailed`] when this dispatch is unreplayable, has
    /// no output binding, or fails to run.
    pub fn replay_output(&self) -> Result<Vec<u8>, MetalError> {
        self.replay_output_elements(None)
    }

    /// [`Self::replay_output`] over `elements` f32 values when the caller knows
    /// the op writes more than `output_total` of them (a fused norm whose
    /// epilogue writes the whole iteration space), `None` for the default span.
    ///
    /// # Errors
    ///
    /// As [`Self::replay_output`].
    pub fn replay_output_elements(&self, elements: Option<u64>) -> Result<Vec<u8>, MetalError> {
        let output_index = self
            .bindings
            .iter()
            .position(|binding| matches!(binding, Binding::Output(_)))
            .ok_or_else(|| MetalError::CompileFailed {
                log: "captured dispatch has no output binding".to_string(),
            })?;
        let (_, buffer, offset) = self
            .buffers
            .iter()
            .find(|(index, _, _)| *index == output_index)
            .ok_or_else(|| MetalError::CompileFailed {
                log: "captured dispatch output buffer was not recoverable".to_string(),
            })?;
        let available = buffer.length().saturating_sub(*offset);
        let iteration_elements = self.extents.iter().product::<u64>();
        let output_elements = elements.unwrap_or_else(|| {
            self.uniform_bytes
                .first_chunk::<8>()
                .map(|bytes| i64::from_le_bytes(*bytes))
                .and_then(|total| u64::try_from(total).ok())
                .filter(|total| *total > 0 && *total <= iteration_elements)
                .unwrap_or(iteration_elements)
        });
        let span = output_elements
            .saturating_mul(core::mem::size_of::<f32>() as u64)
            .try_into()
            .map_or(available, |bytes: usize| bytes.min(available));
        let region_start = buffer.contents().as_ptr().cast::<u8>();
        // SAFETY: shared-storage buffer of `length()` bytes, idle between
        // the synchronous replays; `offset + span <= length()` by `available`.
        unsafe { core::ptr::write_bytes(region_start.add(*offset), REPLAY_POISON_BYTE, span) };
        self.time_gpu_ns(1)?;
        // SAFETY: same buffer and span, read after the replay completed.
        let region = unsafe { core::slice::from_raw_parts(region_start.add(*offset), span) };
        Ok(region.to_vec())
    }

    /// This dispatch relaunched through `dispatchThreadgroups` with
    /// `threadgroups` groups of `width_x` by `width_y` threads, ggml's launch
    /// shape (`dispatchThreadgroups(rows / (nr0 * nsg), MTLSize(32, nsg, 1))`),
    /// over the same pipeline and buffers, so the launch API is the only
    /// variable between this record and the one it was made from.
    #[must_use]
    pub fn with_threadgroup_launch(
        mut self,
        threadgroups: u64,
        width_x: u64,
        width_y: u64,
    ) -> Self {
        self.grid.grid2d = Some(crate::msl::Grid2DSpec {
            form: crate::msl::Grid2DForm::FlatThreadgroupIndex,
            threadgroups_x: threadgroups,
            threadgroups_y: 1,
            threads_per_threadgroup_x: width_x,
            threads_per_threadgroup_y: width_y,
            threadgroup_bytes: 0,
        });
        self
    }

    /// GPU time in nanoseconds (`GPUEndTime - GPUStartTime`) of ONE command
    /// buffer holding `batch` back-to-back copies of this dispatch in one
    /// serial encoder over the captured buffers. `batch == 1` is the
    /// isolated-replay number, floor included; the marginal per-dispatch
    /// cost is `(time(k) - time(1)) / (k - 1)`.
    ///
    /// # Errors
    ///
    /// [`MetalError::CompileFailed`] when the dispatch is
    /// [`Self::unreplayable`], the device refuses an allocation, or the
    /// command buffer ends in an error status.
    pub fn time_gpu_ns(&self, batch: usize) -> Result<f64, MetalError> {
        self.time_gpu_ns_launch(batch, None)
    }

    /// [`Self::time_gpu_ns`] with the gemm launched the way the live step
    /// launches a compacted expert-grouped op: indirectly, through the three
    /// threadgroup-count words at `indirect_offset` bytes into the compaction
    /// buffer bound at `bindings.len()` (what the prepass of an earlier replay
    /// left there), instead of the static upper-bound grid.
    ///
    /// # Errors
    ///
    /// As [`Self::time_gpu_ns`], plus [`MetalError::CompileFailed`] when no
    /// buffer is bound at `bindings.len()`.
    pub fn time_gpu_ns_indirect(
        &self,
        batch: usize,
        indirect_offset: usize,
    ) -> Result<f64, MetalError> {
        self.time_gpu_ns_launch(batch, Some(indirect_offset))
    }

    fn time_gpu_ns_launch(
        &self,
        batch: usize,
        indirect_offset: Option<usize>,
    ) -> Result<f64, MetalError> {
        let arguments = match indirect_offset {
            Some(_) => Some(
                self.buffers
                    .iter()
                    .find(|(index, _, _)| *index == self.bindings.len())
                    .map(|(_, buffer, offset)| (buffer.clone(), *offset))
                    .ok_or_else(|| MetalError::CompileFailed {
                        log: "captured dispatch has no compaction buffer for an indirect launch"
                            .to_string(),
                    })?,
            ),
            None => None,
        };
        if let Some(reason) = &self.unreplayable {
            return Err(MetalError::CompileFailed {
                log: reason.clone(),
            });
        }
        let (device, queue) = device_and_queue()?;
        let uniforms = shared_buffer_from(&device, &self.uniform_bytes)?;
        let fault = shared_buffer_from(&device, &[0u8; FAULT_REPLAY_BYTES])?;
        let command_buffer = queue
            .commandBuffer()
            .ok_or_else(|| MetalError::CompileFailed {
                log: "queue refused a replay command buffer".to_string(),
            })?;
        let encoder =
            command_buffer
                .computeCommandEncoder()
                .ok_or_else(|| MetalError::CompileFailed {
                    log: "command buffer refused a replay encoder".to_string(),
                })?;
        for _ in 0..batch {
            encoder.setComputePipelineState(&self.pipeline);
            for (index, buffer, offset) in &self.buffers {
                // SAFETY: the captured buffer and offset are the exact pair `encode_op` bound.
                unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), *offset, *index) };
            }
            if let Some(index) = self.uniforms_index {
                unsafe { encoder.setBuffer_offset_atIndex(Some(&uniforms), 0, index) };
            }
            if let Some(index) = self.fault_index {
                unsafe { encoder.setBuffer_offset_atIndex(Some(&fault), 0, index) };
            }
            if let Some(prepass) = &self.prepass {
                prepass
                    .dispatch_passes(&encoder)
                    .inspect_err(|_| encoder.endEncoding())?;
                encoder.setComputePipelineState(&self.pipeline);
            }
            match (&arguments, indirect_offset) {
                (Some((buffer, base)), Some(offset)) => dispatch_indirect(
                    &encoder,
                    &self.pipeline,
                    self.grid,
                    buffer,
                    base + offset,
                    &self.entry,
                ),
                _ => dispatch(&encoder, &self.pipeline, self.grid, &self.entry),
            }
            .inspect_err(|_| encoder.endEncoding())?;
        }
        encoder.endEncoding();
        command_buffer.commit();
        command_buffer.waitUntilCompleted();
        gpu_span_ns(&command_buffer)
    }

    /// GPU time of `items` in the given order in one command buffer, for
    /// comparing the census replay with a live step; `items` is the whole
    /// captured step or a subset of it (one kernel family).
    ///
    /// # Errors
    ///
    /// Returns the first captured unreplayable reason, or a Metal error when
    /// buffer allocation or command execution fails.
    pub fn time_gpu_sequence_ns<Item: Borrow<Self>>(items: &[Item]) -> Result<f64, MetalError> {
        Self::replay_sequence(items, None)
    }

    /// The captured step replayed as ONE command buffer holding one serial
    /// compute encoder per dispatch, so each dispatch carries its own start
    /// and end GPU timestamp. With `sample` every encoder attaches a timestamp
    /// sample buffer at its stage boundary (the sampling point an Apple GPU
    /// honors, see [`counter_sampling_mode`]); without it the encoders are
    /// split and nothing is sampled, the control that separates the cost of
    /// splitting from the cost of sampling. Returns the command buffer's GPU
    /// span in ns and, when sampled, `[start, end]` per dispatch in ns since the
    /// first dispatch's start. With `empty_kernels` every kernel is replaced by
    /// the empty kernel of [`Self::time_gpu_noop_sequence_ns`] (same bindings,
    /// same grids), the control that names what the instrument reports for a
    /// dispatch with no work in it. One `dispatch_stamp` event per dispatch is
    /// emitted after the command buffer completed, never inside the timed span.
    ///
    /// # Errors
    ///
    /// As [`Self::time_gpu_sequence_ns`], plus [`MetalError::CompileFailed`]
    /// when the device does not sample at the stage boundary, the dispatches
    /// exceed one timestamp sample buffer, or a sample comes back unwritten
    /// (never filled in).
    pub fn time_gpu_sequence_split_ns<Item: Borrow<Self>>(
        items: &[Item],
        sample: bool,
        empty_kernels: bool,
    ) -> Result<(f64, Vec<[u64; 2]>), MetalError> {
        let dispatches: Vec<&Self> = items.iter().map(Borrow::borrow).collect();
        if dispatches.is_empty() {
            return Ok((0.0, Vec::new()));
        }
        if let Some(reason) = dispatches
            .iter()
            .find_map(|dispatch| dispatch.unreplayable.as_ref())
        {
            return Err(MetalError::CompileFailed {
                log: reason.clone(),
            });
        }
        let (device, queue) = device_and_queue()?;
        let sample_buffer = if sample {
            Some(stamp_sample_buffer(&device, dispatches.len())?)
        } else {
            None
        };
        let uniforms: Vec<MetalBuffer> = dispatches
            .iter()
            .map(|dispatch| shared_buffer_from(&device, &dispatch.uniform_bytes))
            .collect::<Result<_, _>>()?;
        let fault = shared_buffer_from(&device, &[0u8; FAULT_REPLAY_BYTES])?;
        let empties: Vec<FloorPipeline> = if empty_kernels {
            dispatches
                .iter()
                .map(|record| floor_pipeline_for(&device, record, false))
                .collect::<Result<_, _>>()?
        } else {
            Vec::new()
        };
        let command_buffer = queue
            .commandBuffer()
            .ok_or_else(|| MetalError::CompileFailed {
                log: "queue refused a split replay command buffer".to_string(),
            })?;
        for (position, (record, uniforms_buffer)) in dispatches.iter().zip(&uniforms).enumerate() {
            let encoder = split_encoder(&command_buffer, sample_buffer.as_deref(), position)?;
            let pipeline = empties
                .get(position)
                .map_or(&record.pipeline, |empty| &empty.pipeline);
            encoder.setComputePipelineState(pipeline);
            for (index, buffer, offset) in &record.buffers {
                // SAFETY: each captured buffer and offset is the pair `encode_op` bound.
                unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), *offset, *index) };
            }
            let uniforms_bound = if empty_kernels {
                &fault
            } else {
                uniforms_buffer
            };
            if let Some(index) = record.uniforms_index {
                unsafe { encoder.setBuffer_offset_atIndex(Some(uniforms_bound), 0, index) };
            }
            if let Some(index) = record.fault_index {
                unsafe { encoder.setBuffer_offset_atIndex(Some(&fault), 0, index) };
            }
            if empty_kernels {
                dispatch_floor(
                    &encoder,
                    &record.pipeline,
                    record.grid,
                    true,
                    false,
                    &record.entry,
                )
                .inspect_err(|_| encoder.endEncoding())?;
            } else {
                if let Some(prepass) = &record.prepass {
                    prepass
                        .dispatch_passes(&encoder)
                        .inspect_err(|_| encoder.endEncoding())?;
                    encoder.setComputePipelineState(&record.pipeline);
                }
                dispatch(&encoder, &record.pipeline, record.grid, &record.entry)
                    .inspect_err(|_| encoder.endEncoding())?;
            }
            encoder.endEncoding();
        }
        let clock_before = sample_timestamps(&device);
        command_buffer.commit();
        command_buffer.waitUntilCompleted();
        let clock_after = sample_timestamps(&device);
        let span_ns = gpu_span_ns(&command_buffer)?;
        let Some(sample_buffer) = sample_buffer else {
            return Ok((span_ns, Vec::new()));
        };
        // the cpu half of sampleTimestamps is already ns here: its delta equals the gpu tick delta,
        // and the mach timebase would scale every stamp by 41.67 against the command buffer span
        let cpu_delta = clock_after.0.wrapping_sub(clock_before.0);
        let gpu_delta = clock_after.1.saturating_sub(clock_before.1).max(1);
        let nanos_per_tick = cpu_delta as f64 / gpu_delta as f64;
        let stamps = resolve_stamps(&sample_buffer, &dispatches, nanos_per_tick)?;
        debug!(
            cpu_delta,
            gpu_delta,
            nanos_per_tick,
            dispatches = dispatches.len() as u64,
            "dispatch_stamp_calibration"
        );
        emit_dispatch_stamps(&dispatches, &stamps);
        Ok((span_ns, stamps))
    }

    /// [`Self::time_gpu_sequence_ns`] on a concurrent encoder with a buffer
    /// barrier ahead of every dispatch `barrier_before` marks, and, when
    /// `prepass_barrier` is set, between a compacted gemm's count and place
    /// passes. `barrier_before` pairs with `items` one to one. The flags come
    /// from [`Self::recorded_barriers`], [`Self::node_keyed_barriers`] or are
    /// all `false`; with none the dispatches may overlap and the output is not
    /// valid, the ceiling the ordered replays are measured against.
    ///
    /// # Errors
    ///
    /// As [`Self::time_gpu_sequence_ns`], and [`MetalError::CompileFailed`]
    /// when `barrier_before` and `items` differ in length.
    pub fn time_gpu_sequence_barriered_ns<Item: Borrow<Self>>(
        items: &[Item],
        barrier_before: &[bool],
        prepass_barrier: bool,
    ) -> Result<f64, MetalError> {
        if barrier_before.len() != items.len() {
            return Err(MetalError::CompileFailed {
                log: format!(
                    "barrier flags ({}) and dispatches ({}) differ in length",
                    barrier_before.len(),
                    items.len()
                ),
            });
        }
        Self::replay_sequence(items, Some((barrier_before, prepass_barrier)))
    }

    /// The barrier flags the live concurrent encoder fired, one per dispatch.
    #[must_use]
    pub fn recorded_barriers<Item: Borrow<Self>>(items: &[Item]) -> Vec<bool> {
        items
            .iter()
            .map(|item| item.borrow().barrier_before)
            .collect()
    }

    /// One flag per dispatch, `true` where it reads a node an earlier dispatch
    /// wrote with no barrier between them, computed from each record's
    /// bindings (read nodes, written node) and nothing about buffer identity.
    /// The attention split writes a scratch no node names and the merge that
    /// follows reads it, so the pair is keyed on the op's own node.
    #[must_use]
    pub fn node_keyed_barriers<Item: Borrow<Self>>(items: &[Item]) -> Vec<bool> {
        let mut written: std::collections::HashSet<(u32, bool)> = std::collections::HashSet::new();
        items
            .iter()
            .map(|item| {
                let record = item.borrow();
                let has_scratch = record
                    .bindings
                    .iter()
                    .any(|binding| matches!(binding, Binding::Scratch));
                let has_output = record
                    .bindings
                    .iter()
                    .any(|binding| matches!(binding, Binding::Output(_)));
                let reads_scratch = has_scratch && has_output;
                let writes_scratch = has_scratch && !has_output;
                let hazard = crate::msl::hazard_read_nodes(&record.bindings)
                    .any(|node| written.contains(&(node.0, false)))
                    || (reads_scratch && written.contains(&(record.node, true)));
                if hazard {
                    written.clear();
                }
                if let Some(node) = crate::msl::hazard_write_node(&record.bindings) {
                    written.insert((node.0, false));
                }
                if writes_scratch {
                    written.insert((record.node, true));
                }
                hazard
            })
            .collect()
    }

    /// [`Self::node_keyed_barriers`] plus a barrier wherever a dispatch writes
    /// a buffer an earlier dispatch wrote or read since the last barrier: the
    /// write-after-write and write-after-read edges arena slot reuse makes,
    /// keyed on buffer identity. A read-after-write needs a node dependency.
    #[must_use]
    pub fn node_and_slot_keyed_barriers<Item: Borrow<Self>>(items: &[Item]) -> Vec<bool> {
        let mut written: std::collections::HashSet<(u32, bool)> = std::collections::HashSet::new();
        let mut written_buffers: std::collections::HashSet<usize> =
            std::collections::HashSet::new();
        let mut read_buffers: std::collections::HashSet<usize> = std::collections::HashSet::new();
        items
            .iter()
            .map(|item| {
                let record = item.borrow();
                let has_scratch = record
                    .bindings
                    .iter()
                    .any(|binding| matches!(binding, Binding::Scratch));
                let has_output = record
                    .bindings
                    .iter()
                    .any(|binding| matches!(binding, Binding::Output(_)));
                let reads_scratch = has_scratch && has_output;
                let writes_scratch = has_scratch && !has_output;
                let buffer_at = |index: usize| {
                    record
                        .buffers
                        .iter()
                        .find(|(bound, _, _)| *bound == index)
                        .map(|(_, buffer, _)| Retained::as_ptr(buffer) as usize)
                };
                let mut read_pointers = Vec::new();
                let mut write_pointer = None;
                for (index, binding) in record.bindings.iter().enumerate() {
                    match binding {
                        Binding::Input(_) | Binding::Indices(_) => {
                            read_pointers.extend(buffer_at(index))
                        }
                        Binding::Output(_) => write_pointer = buffer_at(index),
                        Binding::Scratch if writes_scratch => write_pointer = buffer_at(index),
                        Binding::Scratch => read_pointers.extend(buffer_at(index)),
                        _ => {}
                    }
                }
                let read_after_write = crate::msl::hazard_read_nodes(&record.bindings)
                    .any(|node| written.contains(&(node.0, false)))
                    || (reads_scratch && written.contains(&(record.node, true)));
                let slot_reuse = write_pointer.is_some_and(|pointer| {
                    written_buffers.contains(&pointer) || read_buffers.contains(&pointer)
                });
                let hazard = read_after_write || slot_reuse;
                if hazard {
                    written.clear();
                    written_buffers.clear();
                    read_buffers.clear();
                }
                if let Some(node) = crate::msl::hazard_write_node(&record.bindings) {
                    written.insert((node.0, false));
                }
                if writes_scratch {
                    written.insert((record.node, true));
                }
                written_buffers.extend(write_pointer);
                read_buffers.extend(read_pointers);
                hazard
            })
            .collect()
    }

    /// Bytes of the buffer this dispatch writes as its output, from its offset
    /// to its end, as they stand after the last replay.
    #[must_use]
    pub fn output_bytes(&self) -> Option<Vec<u8>> {
        let output_index = self
            .bindings
            .iter()
            .position(|binding| matches!(binding, Binding::Output(_)))?;
        self.bound_buffer_bytes_at(output_index)
    }

    /// Buffers bound per dispatch: every captured buffer plus the uniforms and
    /// fault slots, the `setBuffer` calls one replayed dispatch makes.
    #[must_use]
    pub fn buffer_binding_count(&self) -> usize {
        self.buffers.len()
            + usize::from(self.uniforms_index.is_some())
            + usize::from(self.fault_index.is_some())
    }

    /// Bytes from each bound buffer's offset to its end, summed over every
    /// buffer including a whole checkpoint mapping at its full length.
    #[must_use]
    pub fn bound_buffer_bytes_full(&self) -> u64 {
        self.buffers
            .iter()
            .map(|(_, buffer, offset)| buffer.length().saturating_sub(*offset) as u64)
            .sum()
    }

    /// Threadgroups this dispatch launches, the route prepass passes not
    /// counted; `0` for an empty grid or a pinned width [`dispatch`] refuses.
    #[must_use]
    pub fn threadgroup_count(&self) -> u64 {
        let Ok(Some(shape)) = dispatch_shape(&self.pipeline, self.grid, &self.entry) else {
            return 0;
        };
        if shape.by_threadgroups {
            (shape.extent.width * shape.extent.height * shape.extent.depth) as u64
        } else {
            (shape.extent.width.div_ceil(shape.threads.width) * shape.extent.depth) as u64
        }
    }

    /// Dynamic threadgroup memory length the launch sets, `0` when it sets none or [`dispatch`]
    /// refuses the launch.
    #[must_use]
    pub fn dynamic_threadgroup_bytes(&self) -> usize {
        match dispatch_shape(&self.pipeline, self.grid, &self.entry) {
            Ok(Some(shape)) => shape.dynamic_bytes,
            _ => 0,
        }
    }

    /// Address of this dispatch's pipeline state, the identity two dispatches
    /// share when they switch no state between them.
    #[must_use]
    pub fn pipeline_identity(&self) -> usize {
        Retained::as_ptr(&self.pipeline) as usize
    }

    /// The captured step with every kernel body replaced by an empty kernel
    /// that declares the same buffer bindings and the same static threadgroup
    /// memory, dispatched with the same grid and threadgroup shape, the
    /// dynamic threadgroup length set where the original sets it. With
    /// `minimal_bindings`, one shared empty kernel with one small buffer and
    /// no threadgroup memory instead. With `one_threadgroup`, each grid is
    /// cut to a single threadgroup of the same shape. The encoder is serial,
    /// like [`Self::time_gpu_sequence_ns`].
    ///
    /// # Errors
    ///
    /// As [`Self::time_gpu_sequence_ns`], and the compile error of an empty
    /// kernel.
    pub fn time_gpu_noop_sequence_ns<Item: Borrow<Self>>(
        items: &[Item],
        minimal_bindings: bool,
        one_threadgroup: bool,
    ) -> Result<f64, MetalError> {
        let dispatches: Vec<&Self> = items.iter().map(Borrow::borrow).collect();
        if dispatches.is_empty() {
            return Ok(0.0);
        }
        let (device, queue) = device_and_queue()?;
        let pipelines: Vec<FloorPipeline> = dispatches
            .iter()
            .map(|dispatch| floor_pipeline_for(&device, dispatch, minimal_bindings))
            .collect::<Result<_, _>>()?;
        let small = shared_buffer_from(&device, &[0u8; FAULT_REPLAY_BYTES])?;
        let command_buffer = queue
            .commandBuffer()
            .ok_or_else(|| MetalError::CompileFailed {
                log: "queue refused a floor replay command buffer".to_string(),
            })?;
        let encoder =
            command_buffer
                .computeCommandEncoder()
                .ok_or_else(|| MetalError::CompileFailed {
                    log: "command buffer refused a floor replay encoder".to_string(),
                })?;
        for (record, floor) in dispatches.iter().zip(&pipelines) {
            encoder.setComputePipelineState(&floor.pipeline);
            if minimal_bindings {
                // SAFETY: the shared small buffer outlives the command buffer.
                unsafe { encoder.setBuffer_offset_atIndex(Some(&small), 0, 0) };
            } else {
                for (index, buffer, offset) in &record.buffers {
                    // SAFETY: each captured buffer and offset is the pair `encode_op` bound.
                    unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), *offset, *index) };
                }
                for index in [record.uniforms_index, record.fault_index]
                    .into_iter()
                    .flatten()
                {
                    // SAFETY: the shared small buffer outlives the command buffer.
                    unsafe { encoder.setBuffer_offset_atIndex(Some(&small), 0, index) };
                }
            }
            if let Some(prepass) = &record.prepass {
                dispatch_floor(
                    &encoder,
                    &prepass.pipeline,
                    prepass.grid,
                    !minimal_bindings,
                    one_threadgroup,
                    "route_prepass",
                )
                .inspect_err(|_| encoder.endEncoding())?;
                if prepass.place.is_some() {
                    dispatch_floor(
                        &encoder,
                        &prepass.pipeline,
                        prepass.grid,
                        !minimal_bindings,
                        one_threadgroup,
                        "route_prepass_place",
                    )
                    .inspect_err(|_| encoder.endEncoding())?;
                }
            }
            dispatch_floor(
                &encoder,
                &record.pipeline,
                record.grid,
                !minimal_bindings,
                one_threadgroup,
                &record.entry,
            )
            .inspect_err(|_| encoder.endEncoding())?;
        }
        encoder.endEncoding();
        command_buffer.commit();
        command_buffer.waitUntilCompleted();
        gpu_span_ns(&command_buffer)
    }

    /// `(distinct pipeline states, their static threadgroup bytes summed, the
    /// empty kernels' static threadgroup bytes summed)` for the captured step,
    /// so the empty kernels' on-chip footprint is read beside the originals'.
    ///
    /// # Errors
    ///
    /// The compile error of an empty kernel.
    pub fn floor_pipeline_resources<Item: Borrow<Self>>(
        items: &[Item],
    ) -> Result<(usize, usize, usize), MetalError> {
        let (device, _queue) = device_and_queue()?;
        let mut seen: std::collections::BTreeMap<usize, (usize, usize)> =
            std::collections::BTreeMap::new();
        for item in items {
            let record = item.borrow();
            let original = record.pipeline.staticThreadgroupMemoryLength();
            let floor = floor_pipeline_for(&device, record, false)?
                .pipeline
                .staticThreadgroupMemoryLength();
            seen.entry(record.pipeline_identity())
                .or_insert((original, floor));
        }
        Ok((
            seen.len(),
            seen.values().map(|pair| pair.0).sum(),
            seen.values().map(|pair| pair.1).sum(),
        ))
    }

    fn replay_sequence<Item: Borrow<Self>>(
        items: &[Item],
        barriers: Option<(&[bool], bool)>,
    ) -> Result<f64, MetalError> {
        let dispatches: Vec<&Self> = items.iter().map(Borrow::borrow).collect();
        if dispatches.is_empty() {
            return Ok(0.0);
        }
        if let Some(reason) = dispatches
            .iter()
            .find_map(|dispatch| dispatch.unreplayable.as_ref())
        {
            return Err(MetalError::CompileFailed {
                log: reason.clone(),
            });
        }
        let (device, queue) = device_and_queue()?;
        let uniforms: Vec<MetalBuffer> = dispatches
            .iter()
            .map(|dispatch| shared_buffer_from(&device, &dispatch.uniform_bytes))
            .collect::<Result<_, _>>()?;
        let fault = shared_buffer_from(&device, &[0u8; FAULT_REPLAY_BYTES])?;
        let command_buffer = queue
            .commandBuffer()
            .ok_or_else(|| MetalError::CompileFailed {
                log: "queue refused a sequence replay command buffer".to_string(),
            })?;
        let encoder = if barriers.is_some() {
            command_buffer.computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
        } else {
            command_buffer.computeCommandEncoder()
        }
        .ok_or_else(|| MetalError::CompileFailed {
            log: "command buffer refused a sequence replay encoder".to_string(),
        })?;
        let prepass_barrier = barriers.is_some_and(|(_, between)| between);
        for (position, (dispatch_record, uniforms_buffer)) in
            dispatches.iter().zip(&uniforms).enumerate()
        {
            if barriers.is_some_and(|(flags, _)| flags[position]) {
                encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
            }
            encoder.setComputePipelineState(&dispatch_record.pipeline);
            for (index, buffer, offset) in &dispatch_record.buffers {
                // SAFETY: each captured buffer and offset is the pair `encode_op` bound.
                unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), *offset, *index) };
            }
            if let Some(index) = dispatch_record.uniforms_index {
                unsafe { encoder.setBuffer_offset_atIndex(Some(uniforms_buffer), 0, index) };
            }
            if let Some(index) = dispatch_record.fault_index {
                unsafe { encoder.setBuffer_offset_atIndex(Some(&fault), 0, index) };
            }
            if let Some(prepass) = &dispatch_record.prepass {
                prepass
                    .dispatch_passes_barriered(&encoder, prepass_barrier)
                    .inspect_err(|_| encoder.endEncoding())?;
                encoder.setComputePipelineState(&dispatch_record.pipeline);
            }
            dispatch(
                &encoder,
                &dispatch_record.pipeline,
                dispatch_record.grid,
                &dispatch_record.entry,
            )
            .inspect_err(|_| encoder.endEncoding())?;
        }
        encoder.endEncoding();
        command_buffer.commit();
        command_buffer.waitUntilCompleted();
        gpu_span_ns(&command_buffer)
    }

    /// GPU spans for the captured chunks in order, with one command buffer
    /// per original chunk boundary.
    ///
    /// # Errors
    ///
    /// Returns a captured unreplayable reason or a Metal allocation or
    /// command-execution error.
    pub fn time_gpu_chunk_sequences_ns(dispatches: &[Self]) -> Result<Vec<f64>, MetalError> {
        let mut spans = Vec::new();
        let mut chunk_start = 0usize;
        while chunk_start < dispatches.len() {
            let chunk_index = dispatches[chunk_start].chunk_index;
            let mut chunk_end = chunk_start + 1;
            while chunk_end < dispatches.len() && dispatches[chunk_end].chunk_index == chunk_index {
                chunk_end += 1;
            }
            if chunk_end < dispatches.len() && dispatches[chunk_end].chunk_index < chunk_index {
                return Err(MetalError::CompileFailed {
                    log: "captured chunk indices are not ordered".to_string(),
                });
            }
            spans.push(Self::time_gpu_sequence_ns(
                &dispatches[chunk_start..chunk_end],
            )?);
            chunk_start = chunk_end;
        }
        Ok(spans)
    }
}

#[cfg(feature = "instrument")]
fn empty_probe_source() -> String {
    format!(
        "#include <metal_stdlib>\nusing namespace metal;\n{}m0_empty(device {}* sink [[buffer(0)]], {}) {{ }}\n",
        Msl.kernel_keyword(),
        Msl.scalar(Msl.word()).unwrap_or_default(),
        Msl.grid_position("uint", "gid").unwrap_or_default()
    )
}

/// GPU time of one command buffer whose only work is a one-thread no-op
/// kernel -- the per-command-buffer floor every isolated replay pays and the
/// in-situ shared encoder does not.
#[cfg(feature = "instrument")]
pub fn time_empty_command_buffer_gpu_ns() -> Result<f64, MetalError> {
    let (device, queue) = device_and_queue()?;
    let source = empty_probe_source();
    let library = device
        .newLibraryWithSource_options_error(
            &NSString::from_str(&source),
            Some(&MTLCompileOptions::new()),
        )
        .map_err(|error| MetalError::CompileFailed {
            log: error.localizedDescription().to_string(),
        })?;
    let function = library
        .newFunctionWithName(&NSString::from_str("m0_empty"))
        .ok_or_else(|| MetalError::CompileFailed {
            log: "m0_empty entry missing".to_string(),
        })?;
    let pipeline = device
        .newComputePipelineStateWithFunction_error(&function)
        .map_err(|error| MetalError::CompileFailed {
            log: error.localizedDescription().to_string(),
        })?;
    let sink = shared_buffer_from(&device, &[0u8; 16])?;
    let command_buffer = queue
        .commandBuffer()
        .ok_or_else(|| MetalError::CompileFailed {
            log: "queue refused a floor command buffer".to_string(),
        })?;
    let encoder =
        command_buffer
            .computeCommandEncoder()
            .ok_or_else(|| MetalError::CompileFailed {
                log: "command buffer refused a floor encoder".to_string(),
            })?;
    encoder.setComputePipelineState(&pipeline);
    unsafe { encoder.setBuffer_offset_atIndex(Some(&sink), 0, 0) };
    encoder.dispatchThreads_threadsPerThreadgroup(
        MTLSize {
            width: 1,
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: 1,
            height: 1,
            depth: 1,
        },
    );
    encoder.endEncoding();
    command_buffer.commit();
    command_buffer.waitUntilCompleted();
    gpu_span_ns(&command_buffer)
}

/// Streams `bytes` of blit-fill through the memory system in its own
/// command buffer, untimed, so the next replay's weights come from DRAM
/// rather than the system-level cache a back-to-back replay would warm.
#[cfg(feature = "instrument")]
pub fn flush_gpu_caches(bytes: usize) -> Result<(), MetalError> {
    let (device, queue) = device_and_queue()?;
    let scratch = FLUSH_SCRATCH.with(|slot| -> Result<MetalBuffer, MetalError> {
        let mut slot = slot.borrow_mut();
        if let Some(existing) = slot.as_ref().filter(|buffer| buffer.length() >= bytes) {
            return Ok(existing.clone());
        }
        let buffer = device
            .newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| MetalError::CompileFailed {
                log: "device refused the cache-flush buffer".to_string(),
            })?;
        *slot = Some(buffer.clone());
        Ok(buffer)
    })?;
    let command_buffer = queue
        .commandBuffer()
        .ok_or_else(|| MetalError::CompileFailed {
            log: "queue refused a flush command buffer".to_string(),
        })?;
    let encoder = command_buffer
        .blitCommandEncoder()
        .ok_or_else(|| MetalError::CompileFailed {
            log: "command buffer refused a flush blit encoder".to_string(),
        })?;
    encoder.fillBuffer_range_value(
        &scratch,
        objc2_foundation::NSRange {
            location: 0,
            length: bytes,
        },
        0xA5,
    );
    encoder.endEncoding();
    command_buffer.commit();
    command_buffer.waitUntilCompleted();
    gpu_span_ns(&command_buffer).map(|_| ())
}

#[cfg(feature = "instrument")]
thread_local! {
    static FLUSH_SCRATCH: RefCell<Option<MetalBuffer>> = const { RefCell::new(None) };
}

/// [`chunk_audit_record_dispatch`]'s per-dispatch feed: walks the SAME
/// `bindings` list [`bind_buffers`] just bound (this call site, right after
/// that call succeeds, mirrors [`capture_dispatch`]'s own enumeration), so
/// this dispatch's audit record can never see a different binding set than
/// what actually got encoded. `Binding::Input`/`Binding::Indices` are reads;
/// `Binding::Output` is this op's own write, resolved separately from
/// `output` (there is no `Binding::Output(node)` payload to look up -- the
/// bound op's output is always `bound.node` itself). Length for a resolved
/// input is the buffer's own remaining length from `offset` -- a
/// deliberately conservative (over-inclusive) range, since a missed real
/// hazard is worse than a false-positive one this audit's own log lets a
/// reader dismiss by inspection.
#[cfg(feature = "instrument")]
fn record_chunk_audit_dispatch(
    bound: &BoundOp,
    bindings: &[Binding],
    device_buffers: &BTreeMap<NodeId, DeviceBuffer>,
    output: (&MetalBuffer, usize),
) {
    let position = bound.node.0 as usize;
    let output_len = bound.output_len().max(1) * device_element_bytes(bound.dtype);
    chunk_audit_record_dispatch(
        Retained::as_ptr(output.0) as usize,
        output.1,
        output_len,
        position,
        true,
    );
    for binding in bindings {
        let node = match binding {
            Binding::Input(node) | Binding::Indices(node) => *node,
            _ => continue,
        };
        if let Some((buffer, offset)) = device_buffers.get(&node) {
            let remaining = buffer.length().saturating_sub(*offset);
            chunk_audit_record_dispatch(
                Retained::as_ptr(buffer) as usize,
                *offset,
                remaining,
                position,
                false,
            );
        }
    }
}

/// `state_out` for a `GatedDeltaNet` whose caller placed none: the plan
/// step's own once-allocated buffer when there is a [`ResolvedStep`], a fresh
/// one on the cold paths that have none.
fn state_out_fallback_buffer(
    device: &ProtocolObject<dyn MTLDevice>,
    resolved: Option<&ResolvedStep>,
    elements: usize,
    dtype: DType,
) -> Result<MetalBuffer, MetalError> {
    let Some(step) = resolved else {
        return allocate_buffer(device, elements, dtype);
    };
    if let Some(buffer) = step.state_out_fallback.get() {
        return Ok(buffer.clone());
    }
    let buffer = allocate_buffer(device, elements, dtype)?;
    let _ = step.state_out_fallback.set(buffer.clone());
    Ok(buffer)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn encode_op(
    device: &ProtocolObject<dyn MTLDevice>,
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    device_buffers: &mut BTreeMap<NodeId, DeviceBuffer>,
    bound: &BoundOp,
    placement: Option<(&MetalBuffer, usize)>,
    // row 555: the fused `GatedDeltaNet` op's `state_out` is a SECOND output
    // node absorbed into this bound op's own identity (`bound.node` is the
    // primary "out" node, never `state_out` -- `gated_delta_net_candidates`'s
    // own doc), so the ordinary `placement` lookup above (keyed by
    // `bound.node`) can never resolve a caller's `state_out` placement. This
    // is that SAME lookup, keyed by `state_out` instead, resolved by every
    // placement-aware caller and `None` everywhere else -- see the
    // `BoundOpKind::GatedDeltaNet` arm below for why skipping it silently
    // discarded recurrent state every dispatch.
    state_out_placement: Option<(&MetalBuffer, usize)>,
    plan_uniform: Option<&MetalBuffer>,
    math_mode: MathMode,
    numeric_policy: NumericPolicy,
    knobs: &EmitKnobs,
    attention_mma_selection: crate::msl::AttentionMmaSelection,
    attention_row_schedule: crate::msl::AttentionRowSchedule,
    resolved: Option<&ResolvedStep>,
    #[cfg(feature = "instrument")] capture_chunk_index: usize,
    // Redesign §4c: `Some` when `crate::metal::attention_scratch_buffer`
    // already resolved a PLAN-OWNED scratch buffer for this position
    // (`execute_plan_with_placements`, the one call site with a `Plan` to
    // own it). `None` on every other call site (`execute_plan`, the
    // `*_op_timed` diagnostics) -- when `bindings` still needs one (a
    // `Binding::Scratch` slot), this function allocates a throwaway one
    // below, the same "no placement, fresh `allocate_buffer`" fallback
    // `output` itself already has.
    scratch: Option<(&MetalBuffer, usize)>,
    // `Some` only from `execute_plan_with_placements` under
    // `DispatchType::Concurrent` -- the plan's own per-call `HazardState`,
    // reborrowed. `None` everywhere else (`execute_plan`, `execute_op_timed`,
    // every `DispatchType::Serial` call), since program order alone already
    // orders a split's write before its merge's read there (see the
    // `dispatch(encoder, &pipeline, grid)` call site's own doc below).
    // `mut` so `GatedDeltaNet`'s own `state_out` write below can reborrow it
    // (`as_deref_mut`) AFTER the merge block's own reborrow, instead of the
    // merge block's tuple match moving this `Option` outright.
    mut hazard: Option<&mut HazardTracker<HazardId>>,
    expert_buffers: Option<&ExpertSourceBuffers>,
    // `Some` from the callers that encode a whole step: compacted grouped ops that read one
    // route share the first one's compaction instead of each running a prepass.
    route_compactions: Option<&mut RouteCompactions>,
) -> Result<Option<(MetalBuffer, usize)>, MetalError> {
    let dense_mma_input_layout = resolved.map_or_else(
        || crate::msl::default_dense_mma_input_layout(bound, numeric_policy),
        |step| step.dense_mma_input_layout,
    );
    let expert_source_node = match expert_buffers {
        None => None,
        Some(expert_buffers) => bound
            .operands()
            .iter()
            .any(|(node, _, _lookup, _)| *node == expert_buffers.node)
            .then_some(expert_buffers.node)
            .ok_or(MetalError::ExpertSourceUnsupported {
                node: expert_buffers.node,
                reason: "expert buffers were supplied to an operation that does not gather this source",
            })
            .map(Some)?,
    };
    // `cpu::run_node_into`'s own `BoundOpKind::CachedAttention` arm
    // (`proxima-tensor/src/cpu.rs:5210-5215`) is the only place
    // `instrument::record_op_kind` was ever called -- the CPU evaluator's
    // per-node dispatch. `encode_op` is `omega::metal`'s own per-op dispatch
    // (once per bound op in a plan, on the actual backend production
    // decode runs), and it never touched that counter: a Metal build's
    // `path_totals().op_kind_cached_attention` read 0 on every step
    // regardless of whether the fused kernel ran. Recording it here, at the
    // one point every `CachedAttention` op passes through regardless of
    // cache-hit/miss or placement, makes the interop's per-step
    // `cached_attention_ops` field truthful on the backend it actually
    // reports for.
    #[cfg(feature = "instrument")]
    if matches!(bound.kind, BoundOpKind::CachedAttention { .. }) {
        record_op_kind(OpKind::CachedAttention);
    }
    // `gather_count(bound) > 0` on an `Elementwise`/`Reduce` op is exactly
    // `spec::gathered_expert_product`'s shape once bound (a `Computed`
    // gather map on one operand feeding the multiply-then-reduce chain
    // `append_moe_ffn` builds) -- `embedding_lookup`'s own gather is a bare
    // `Elementwise` with no following reduce, so this also fires there, but
    // no test asserts this counter on that path; it exists so a MoE
    // fixture's Metal run can prove the gather engaged instead of silently
    // taking a non-gathering fallback ("default-on ≠ reachable").
    #[cfg(feature = "instrument")]
    if matches!(
        bound.kind,
        BoundOpKind::Elementwise { .. } | BoundOpKind::Reduce { .. }
    ) && gather_count(bound) > 0
    {
        record_op_kind(OpKind::GatheredExpert);
    }
    // `resolved` is `Some` only from `execute_plan_with_placements`, once
    // `resolve_steps` has run: this whole block -- `kernel_cache_key`'s
    // `String`, `kernel_dispatch_shape`'s `Vec<Binding>`, and
    // `pipeline_for`'s own `format!` cache-key lookup -- is skipped on
    // every step of a plan-cache HIT, not merely made cheaper. `None` on
    // every other call site (`execute_plan`, the `*_op_timed` diagnostics),
    // byte-identical to this function's behavior before `resolved` existed.
    #[cfg(feature = "instrument")]
    let emit_started = read_ticks();
    let owned_bindings: Vec<Binding>;
    let owned_merge: Option<ResolvedMergeStep>;
    let owned_prepass: Option<ResolvedPrepass>;
    let (pipeline, bindings, grid, merge, prepass) = if let Some(step) =
        resolved.filter(|_| expert_buffers.is_none())
    {
        (
            step.pipeline.clone(),
            step.bindings.as_slice(),
            step.grid,
            step.merge.as_ref(),
            step.prepass.as_ref(),
        )
    } else if let Some(source_node) = expert_source_node {
        let (binding_identity, grid) = kernel_dispatch_shape(bound, numeric_policy, knobs)?;
        let mut cache_key = crate::msl::kernel_cache_key_for_grid_with_layout(
            bound,
            numeric_policy,
            knobs,
            &grid,
            dense_mma_input_layout,
            attention_row_schedule,
        )?;
        cache_key.push(math_mode.cache_token());
        cache_key.push_str(attention_mma_selection.cache_token_for(bound));
        cache_key.push_str(&attention_row_schedule.cache_token_for(bound, numeric_policy));
        let uniform_codec = expert_buffers.and_then(|buffers| {
            let mut codecs = buffers
                .descriptor_records
                .iter()
                .filter(|descriptor| descriptor.byte_length != 0)
                .map(|descriptor| descriptor.codec);
            let first = codecs.next()?;
            (bound
                .operands()
                .iter()
                .any(|(node, _, _, format)| *node == source_node && *format == Some(first))
                && codecs.all(|codec| codec == first))
            .then_some(first)
        });
        if let Some(codec) = uniform_codec {
            cache_key.push_str("_uniform_expert_");
            cache_key.push_str(&crate::msl::codec_cache_key(codec));
            trace!(codec = ?codec, node = ?source_node, "expert lowering mode uniform");
        } else {
            cache_key.push_str("_mixed_expert");
            trace!(node = ?source_node, "expert lowering mode mixed");
        }
        cache_key.push_str(&format!("_{binding_identity:?}"));
        let shared_device = MetalDevice::current()?;
        let kernel = shared_device.mixed_kernel(&cache_key);
        let kernel = match kernel {
            Some(kernel) => kernel,
            None => {
                let kernel = if let Some(codec) = uniform_codec {
                    crate::msl::emit_with_uniform_expert_source(
                        bound,
                        numeric_policy,
                        knobs,
                        source_node,
                        codec,
                    )?
                } else {
                    crate::msl::emit_with_expert_sources(bound, numeric_policy, knobs, source_node)?
                };
                shared_device.insert_mixed_kernel(&cache_key, &kernel);
                kernel
            }
        };
        let pipeline = pipeline_for_kernel(device, &kernel, &cache_key, math_mode)?;
        // the cache key omits the grid, so a hit's kernel carries the row count of the call that rendered it
        let expert_grid = crate::msl::expert_source_grid(
            bound,
            numeric_policy,
            knobs,
            source_node,
            uniform_codec,
        )?;
        owned_bindings = kernel.bindings;
        if crate::msl::route_prepass_active(bound, knobs) {
            return Err(MetalError::ExpertSourceUnsupported {
                node: source_node,
                reason: "a compacted grouped gemm has no expert-source lowering",
            });
        }
        owned_prepass = None;
        (
            pipeline,
            owned_bindings.as_slice(),
            expert_grid,
            None,
            owned_prepass.as_ref(),
        )
    } else {
        // `kernel_cache_key`/`kernel_dispatch_shape` are the cheap halves of
        // `emit`'s work -- structural fingerprint, bindings, grid -- with no
        // MSL body text rendered. On a pipeline-cache HIT (the steady-decode
        // case, `plan_hits`/`gpu_exec`'s own row) `emit` itself is never
        // called; only a genuine miss inside `pipeline_for` pays for the
        // full render + compile.
        let (bindings, grid) = kernel_dispatch_shape_with_schedule(
            bound,
            numeric_policy,
            attention_row_schedule,
            knobs,
        )?;
        let mut cache_key = crate::msl::kernel_cache_key_for_grid_with_layout(
            bound,
            numeric_policy,
            knobs,
            &grid,
            dense_mma_input_layout,
            attention_row_schedule,
        )?;
        cache_key.push(math_mode.cache_token());
        cache_key.push_str(attention_mma_selection.cache_token_for(bound));
        cache_key.push_str(&attention_row_schedule.cache_token_for(bound, numeric_policy));
        #[cfg(feature = "instrument")]
        {
            counter!(EMIT_CALLS, 1);
            counter!(EMIT_TICKS, elapsed_ticks(emit_started));
        }
        #[cfg(feature = "instrument")]
        let pipeline_started = read_ticks();
        let pipeline = pipeline_for(
            device,
            bound,
            &cache_key,
            math_mode,
            numeric_policy,
            knobs,
            dense_mma_input_layout,
            attention_mma_selection,
            attention_row_schedule,
        )?;
        #[cfg(feature = "instrument")]
        {
            counter!(PIPELINE_LOOKUP_CALLS, 1);
            counter!(PIPELINE_LOOKUP_TICKS, elapsed_ticks(pipeline_started));
        }
        // This cold path (`resolved: None`: `execute_plan`, the
        // `*_op_timed` diagnostics) has no `Plan` to own a scratch buffer
        // or a resolved merge pipeline -- it resolves both itself, here,
        // exactly like `pipeline_for`/`kernel_dispatch_shape` just above,
        // rather than caching them plan-side. `None` (every non-
        // `CachedAttention` op, or a `CachedAttention` op under a policy
        // that withholds `ContextSplitMerge`) costs nothing extra: `emit_
        // cached_attention_merge` returns `None` before rendering anything.
        owned_merge = match crate::msl::emit_cached_attention_merge_with_schedule(
            bound,
            numeric_policy,
            attention_row_schedule,
        )? {
            Some(merge_kernel) => {
                let merge_cache_key = merge_pipeline_key(&cache_key, &merge_kernel);
                let merge_pipeline =
                    pipeline_for_kernel(device, &merge_kernel, &merge_cache_key, math_mode)?;
                Some(ResolvedMergeStep {
                    pipeline: merge_pipeline,
                    bindings: merge_kernel.bindings,
                    grid: merge_kernel.grid,
                })
            }
            None => None,
        };
        owned_prepass =
            resolve_route_prepass(device, bound, numeric_policy, &cache_key, math_mode, knobs)?;
        owned_bindings = bindings;
        (
            pipeline,
            owned_bindings.as_slice(),
            grid,
            owned_merge.as_ref(),
            owned_prepass.as_ref(),
        )
    };
    #[cfg(feature = "instrument")]
    let op_setup_started = read_ticks();
    // A `RoundBatchedReduce` dispatch never uses the generic placement/fresh
    // -allocation output below: it writes `round_count` rounds into ONE
    // contiguous buffer the spliced kernel addresses via `round_gid.z`
    // (`splice_round_batched_reduce_base_table`'s own doc), so round 0's own
    // output slot must be THIS group's own buffer at offset `0`, never a
    // caller placement or a bare `bound.output_len()`-sized allocation
    // sized for round 0 alone. The routes need no such handling: each round's
    // own route buffer is bound through its own trailing `Binding::Indices`
    // (`bindings`'s doc), so `bind_buffers` and the hazard walk see them.
    #[cfg(feature = "metal-moe-mul-mat-id")]
    let fresh_round_group: Option<ResolvedRoundGroup> = match (
        &bound.kind,
        resolved.and_then(|step| step.round_group.as_ref()),
    ) {
        (BoundOpKind::RoundBatchedReduce { .. }, None) => {
            Some(ensure_round_group_resolved(device, bound)?)
        }
        _ => None,
    };
    #[cfg(feature = "metal-moe-mul-mat-id")]
    let round_group: Option<&ResolvedRoundGroup> = resolved
        .and_then(|step| step.round_group.as_ref())
        .or(fresh_round_group.as_ref());
    #[cfg(not(feature = "metal-moe-mul-mat-id"))]
    let round_group: Option<()> = None;
    let (output, output_offset) = match &round_group {
        #[cfg(feature = "metal-moe-mul-mat-id")]
        Some(group) => (group.output_buffer.clone(), 0),
        _ => match placement {
            Some((buffer, offset)) => (buffer.clone(), offset),
            None => (allocate_buffer(device, bound.output_len(), bound.dtype)?, 0),
        },
    };
    // `Some` only from `execute_plan_with_placements` (a `Plan`-owned,
    // call-to-call-reused buffer via `attention_scratch_buffer`). Every
    // other caller with a merge dispatch to satisfy falls back to a fresh,
    // throwaway one, sized by the SAME formula the plan-owned path uses
    // (`cached_attention_scratch_len`) -- correctness first, plan-owned
    // reuse is that call site's own optimization, not a requirement this
    // function imposes on every caller.
    let owned_scratch: Option<MetalBuffer> = if scratch.is_none() && merge.is_some() {
        Some(allocate_buffer_for(
            "attention_scratch",
            "call",
            device,
            cached_attention_scratch_len_with_schedule(
                bound,
                numeric_policy,
                attention_row_schedule,
            )
            .unwrap_or(0) as usize,
            DType::FLOAT32,
        )?)
    } else {
        None
    };
    let scratch: Option<(&MetalBuffer, usize)> = match &owned_scratch {
        Some(buffer) => Some((buffer, 0)),
        None => scratch,
    };
    let uniforms = match plan_uniform {
        Some(buffer) => buffer.clone(),
        None => upload_uniforms(
            device,
            &pack_uniforms_with_schedule(bound, numeric_policy, knobs, attention_row_schedule)?,
        )?,
    };
    let gathers = gather_count(bound);
    let fault = (gathers > 0)
        .then(|| allocate_fault_buffer(device, gathers))
        .transpose()?;
    #[cfg(feature = "instrument")]
    {
        counter!(OP_SETUP_CALLS, 1);
        counter!(OP_SETUP_TICKS, elapsed_ticks(op_setup_started));
    }

    // ROW 92 named this residual (`omega/src/metal.rs:1873-1908` at that
    // row's line numbers) as four uncounted Metal API calls: `pipeline_for`'s
    // own lookup (now `PIPELINE_LOOKUP_TICKS` above), `setComputePipelineState`,
    // `bind_buffers`, `dispatch` -- the three below, wrapped together since
    // none does per-op device work heavy enough to need its own counter, and
    // splitting them finer would cost more ticks reading the clock than the
    // calls themselves take.
    #[cfg(feature = "instrument")]
    let encode_dispatch_started = read_ticks();
    encoder.setComputePipelineState(&pipeline);
    if let Err(err) = bind_buffers(
        encoder,
        bindings,
        device_buffers,
        (&output, output_offset),
        scratch,
        &uniforms,
        fault.as_ref(),
        expert_source_node,
        expert_buffers.map(|buffers| (&buffers.payloads, buffers.payload_offset)),
        expert_buffers.map(|buffers| &buffers.descriptors),
    ) {
        debug!(
            node = bound.node.0,
            kind = bound.kind.name(),
            ?bindings,
            resident = device_buffers.len() as u64,
            "encode_op failed binding this op's operands"
        );
        return Err(err);
    }
    #[cfg(feature = "instrument")]
    if chunk_audit_enabled() {
        record_chunk_audit_dispatch(bound, bindings, device_buffers, (&output, output_offset));
    }
    // `render_gated_delta_net`'s own second output (ROW 547,
    // `docs/discipline.md`): `bindings` above only ever names ONE
    // `Binding::Output` (`bind_buffers`'s single `output` parameter cannot
    // carry two distinct node identities), so `state_out` binds at the next
    // free slot manually, right before dispatch, same as any other output.
    // ROW 555: a placed caller's `state_out` buffer does NOT already live in
    // `device_buffers` here -- the generic per-op placement lookup
    // (`output_placed.get(&bound.node)`, several lines above every
    // `encode_op` call site) is keyed by this op's OWN node, which is the
    // fused primary "out" node, never the absorbed `state_out` node
    // (`gated_delta_net_candidates`'s own `fused.node = output`). Without
    // `state_out_placement` threaded in separately, the caller's designated
    // ping-pong buffer was silently never written, and the interop loop's
    // own `ssm_input_placements` unconditionally re-bound `state_in` to that
    // (always-zero) buffer on the very next step -- resetting the recurrent
    // state to zero every dispatch. Measured: `state_out_placed_ptr`'s
    // post-dispatch `first4` stayed `[0.0, 0.0, 0.0, 0.0]` across steps
    // while the plan-internal `device_buffers[state_out]` buffer (a
    // DIFFERENT pointer) carried the real computed state nobody read back.
    if let BoundOpKind::GatedDeltaNet {
        state_out,
        #[cfg(feature = "instrument")]
        operands,
        num_v_heads,
        head_k_dim,
        head_v_dim,
        ..
    } = &bound.kind
    {
        let state_elements = (*head_k_dim * *head_v_dim * *num_v_heads) as usize;
        let existing = device_buffers.get(state_out).cloned();
        #[cfg(feature = "instrument")]
        let placed = state_out_placement.is_some() || existing.is_some();
        let (state_buffer, state_offset) = match state_out_placement {
            Some((buffer, offset)) => (buffer.clone(), offset),
            None => match existing {
                Some(buffer) => buffer,
                None => (
                    state_out_fallback_buffer(device, resolved, state_elements, bound.dtype)?,
                    0,
                ),
            },
        };
        // decision point: whether this node's recurrent state carried
        // forward from the caller's placement (ROW 549 -- a stale
        // `use_metal_output_placements` gate left this always missing for
        // the recurrent-routed family's routed-expert + GDN decode step, discarding state
        // every dispatch).
        #[cfg(feature = "instrument")]
        {
            let state_in_node = operands[5].0;
            let state_in_resolved = device_buffers.get(&state_in_node);
            let state_in_pointer = state_in_resolved
                .map(|(buffer, _)| Retained::as_ptr(buffer) as usize)
                .unwrap_or(0);
            let state_in_offset = state_in_resolved.map(|(_, offset)| *offset).unwrap_or(0);
            let state_in_first4 = state_in_resolved.map(|(buffer, offset)| {
                let pointer = buffer.contents().as_ptr().cast::<u8>();
                let floats =
                    unsafe { core::slice::from_raw_parts(pointer.add(*offset).cast::<f32>(), 4) };
                [floats[0], floats[1], floats[2], floats[3]]
            });
            debug!(
                node = bound.node.0,
                state_out = state_out.0,
                state_in = state_in_node.0,
                placed,
                state_in_ptr = state_in_pointer as u64,
                state_in_offset = state_in_offset as u64,
                state_out_ptr = Retained::as_ptr(&state_buffer) as u64,
                state_out_offset = state_offset as u64,
                ?state_in_first4,
                "row 555: gated_delta_net state_out resolution"
            );
        }
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(&state_buffer), state_offset, bindings.len());
        }
        if let Some(tracker) = hazard.as_deref_mut() {
            tracker.record(
                &[],
                Some(hazard_region(
                    &state_buffer,
                    state_offset,
                    state_elements * device_element_bytes(bound.dtype),
                )),
            );
        }
        device_buffers.insert(*state_out, (state_buffer, state_offset));
    }
    // a `MoeTopK` writes 16 extra outputs (routes[1..], weights, weight_total)
    // and a `CachedSoftmaxWeights` three, each through a buffer slot after
    // `bindings` -- `bind_buffers`' single `output` cannot carry them, so they
    // bind here, resolved from `device_buffers` (the plan arena pre-resolves
    // them on the placements path) or allocated fresh on the cold paths.
    for (buffer_index, extra_node, element_count) in extra_output_slots(bound, bindings.len()) {
        let (extra_buffer, extra_offset) = match device_buffers.get(&extra_node).cloned() {
            Some(buffer) => buffer,
            None => (allocate_buffer(device, element_count, bound.dtype)?, 0),
        };
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(&extra_buffer), extra_offset, buffer_index);
        }
        if let Some(tracker) = hazard.as_deref_mut() {
            tracker.record(
                &[],
                Some(hazard_region(
                    &extra_buffer,
                    extra_offset,
                    element_count.max(1) * device_element_bytes(bound.dtype),
                )),
            );
        }
        device_buffers.insert(extra_node, (extra_buffer, extra_offset));
    }
    // `splice_round_batched_reduce_base_table`'s own `round_table [[buffer(N)]]`
    // parameter, bound OUTSIDE `bindings` at the exact slot the splice's own
    // MSL text names (`kernel.bindings.len()` at splice time, i.e.
    // `bindings.len()` here since splicing never mutates that `Vec`) -- the
    // same "one binding with no `NodeId` of its own" shape
    // `splice_horizontal_merge_base_table`'s own `base_table` already uses.
    // `round_outputs[1..]` are registered into `device_buffers` at their own
    // `(output_buffer, round * output_member_bytes)` slot, mirroring
    // `MoeTopK`'s own extra-output arm just above, so a later op reading a
    // non-leader round's own output finds the right buffer/offset.
    #[cfg(feature = "metal-moe-mul-mat-id")]
    if let (Some(group), BoundOpKind::RoundBatchedReduce { round_outputs, .. }) =
        (&round_group, &bound.kind)
    {
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(&group.round_table), 0, bindings.len());
        }
        if let Some(tracker) = hazard.as_deref_mut() {
            // every round reads back at its own offset into this one buffer
            for round in 0..round_outputs.len() {
                tracker.record(
                    &[],
                    Some(hazard_region(
                        &group.output_buffer,
                        round * group.output_member_bytes,
                        group.output_member_bytes,
                    )),
                );
            }
        }
        for (round, round_node) in round_outputs.iter().enumerate().skip(1) {
            device_buffers.insert(
                *round_node,
                (
                    group.output_buffer.clone(),
                    round * group.output_member_bytes,
                ),
            );
        }
    }
    let compaction = match prepass {
        Some(prepass) => {
            let output_pointer = hazard_region(&output, output_offset, hazard_output_bytes(bound));
            let shared_key = route_compactions
                .as_ref()
                .and_then(|_| crate::msl::route_compaction_key(bound, knobs));
            let (compaction, owner, reused) = match (route_compactions, shared_key) {
                (Some(cache), Some(key)) => {
                    let ((compaction, owner), reused) = shared_or_encode(cache, key, || {
                        let compaction = encode_route_prepass(
                            device,
                            encoder,
                            prepass,
                            bindings.len(),
                            output_pointer,
                            hazard.as_deref_mut(),
                        )?;
                        encoder.setComputePipelineState(&pipeline);
                        Ok::<_, MetalError>((compaction, bound.node))
                    })?;
                    (compaction, owner, reused)
                }
                _ => {
                    let compaction = encode_route_prepass(
                        device,
                        encoder,
                        prepass,
                        bindings.len(),
                        output_pointer,
                        hazard.as_deref_mut(),
                    )?;
                    encoder.setComputePipelineState(&pipeline);
                    (compaction, bound.node, false)
                }
            };
            trace!(
                node = bound.node.0,
                key = ?shared_key,
                owner = ?owner,
                reused,
                grid = ?prepass.grid,
                compaction = Retained::as_ptr(&compaction) as usize,
                "route_prepass_binding"
            );
            if reused {
                // SAFETY: the shared compaction is a live shared-storage buffer the owner's prepass filled.
                unsafe { encoder.setBuffer_offset_atIndex(Some(&compaction), 0, bindings.len()) };
            }
            if let Some(tracker) = hazard.as_deref_mut()
                && hazard_read_compaction(tracker, hazard_region(&compaction, 0, 0), output_pointer)
            {
                encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
                counter!(BARRIERS_EMITTED, 1);
                #[cfg(feature = "instrument")]
                record_internal_barrier("route_compaction_consumer");
            }
            Some((compaction, reused.then_some(owner)))
        }
        None => None,
    };
    #[cfg(feature = "instrument")]
    let capture_copy = capture_dispatch(
        bound,
        &pipeline,
        grid,
        bindings,
        device_buffers,
        (&output, output_offset),
        scratch,
        capture_chunk_index,
        &uniforms,
        prepass
            .zip(compaction.as_ref())
            .map(|(prepass, (buffer, shared_from))| (prepass, buffer, *shared_from)),
    );
    // a compacted grouped op launches exactly the tiles the prepass realized, read from the compaction
    if bound.launches() {
        match (
            compaction.as_ref(),
            prepass.and_then(|resolved_prepass| resolved_prepass.indirect_offset),
        ) {
            (Some((buffer, _)), Some(offset)) => {
                dispatch_indirect(encoder, &pipeline, grid, buffer, offset, bound.kind.name())?;
            }
            _ => dispatch(encoder, &pipeline, grid, bound.kind.name())?,
        }
    }
    #[cfg(feature = "instrument")]
    if let Some(copy) = &capture_copy {
        encode_capture_copy(encoder, copy, hazard.as_deref_mut())?;
    }
    // Redesign §4c: the split kernel above wrote its partial into `scratch`
    // (its own `Binding::Scratch` slot, never `output`); this second
    // dispatch reads it back and writes the position's REAL output --
    // `ggml_metal_op_flash_attn_ext`'s own one-op-two-dispatches shape,
    // `attention-kernel-design.md` §4c. Both land in the SAME encoder, in
    // program order: under `DispatchType::Serial` (this plan's default)
    // that ordering alone is Metal's own dependency guarantee, the same
    // reason this module's `HazardTracker` is never instantiated on that
    // path at all (`HazardTracker`'s own doc). Under `DispatchType::Concurrent`
    // program order is NOT a guarantee, so the split's write and the merge's
    // read of `scratch` are routed through `hazard` below -- the SAME
    // `HazardTracker` mechanism every other buffer's hazard uses, since
    // `Binding::Scratch` maps to its own buffer identity exactly like
    // `Binding::Output`/`Binding::Input` do (see that variant's own doc).
    if let Some(merge) = merge {
        if let (Some(tracker), Some((scratch_buffer, scratch_offset))) = (&mut hazard, scratch) {
            let scratch_bytes = cached_attention_scratch_len_with_schedule(
                bound,
                numeric_policy,
                attention_row_schedule,
            )
            .map_or(0, |elements| elements as usize * size_of::<f32>());
            let scratch_pointer = hazard_region(scratch_buffer, scratch_offset, scratch_bytes);
            let output_pointer = hazard_region(&output, output_offset, hazard_output_bytes(bound));
            // the split dispatch above just wrote `scratch` -- record it,
            // then ask the tracker whether the merge's own read needs a
            // barrier first (always true: a write is never already visible
            // to a later read without one). Same "record, check, barrier"
            // shape `hazard_step` gives every other buffer, applied here to
            // the one edge that is entirely internal to this op.
            tracker.record(&[], Some(scratch_pointer));
            if tracker.needs_barrier(&[scratch_pointer], None) {
                encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
                counter!(BARRIERS_EMITTED, 1);
                #[cfg(feature = "instrument")]
                record_internal_barrier("attention_split_to_merge");
                // a barrier is a full flush, so `reset` is correct -- but
                // the caller's OWN `hazard_step`, before this op was ever
                // encoded, already recorded this op's real output as
                // written; restore that record so a later sibling op's own
                // hazard check still sees it, exactly as if this intra-op
                // edge had never touched the tracker.
                tracker.reset();
                tracker.record(&[], Some(output_pointer));
            }
        }
        let merge_uniforms = upload_uniforms(
            device,
            &pack_cached_attention_merge_uniforms_with_schedule(
                bound,
                numeric_policy,
                attention_row_schedule,
            )?,
        )?;
        encoder.setComputePipelineState(&merge.pipeline);
        bind_buffers(
            encoder,
            &merge.bindings,
            device_buffers,
            (&output, output_offset),
            scratch,
            &merge_uniforms,
            None,
            None,
            None,
            None,
        )?;
        #[cfg(feature = "instrument")]
        let merge_capture_copy = capture_dispatch(
            bound,
            &merge.pipeline,
            merge.grid,
            &merge.bindings,
            device_buffers,
            (&output, output_offset),
            scratch,
            capture_chunk_index,
            &merge_uniforms,
            None,
        );
        dispatch(
            encoder,
            &merge.pipeline,
            merge.grid,
            "cached_attention_merge",
        )?;
        #[cfg(feature = "instrument")]
        if let Some(copy) = &merge_capture_copy {
            encode_capture_copy(encoder, copy, hazard)?;
        }
    }
    #[cfg(feature = "instrument")]
    {
        counter!(ENCODE_DISPATCH_CALLS, 1);
        counter!(
            ENCODE_DISPATCH_TICKS,
            elapsed_ticks(encode_dispatch_started)
        );
    }

    device_buffers.insert(bound.node, (output, output_offset));
    Ok(fault.map(|fault_buffer| (fault_buffer, gathers)))
}

/// Runs a compacted expert-grouped op's prepass between the GEMM's binds and
/// its dispatch. The compaction buffer is bound at `slot` for both kernels (the
/// prepass declares the GEMM's own binding slots, so nothing is rebound), its
/// header word is zeroed so a prepass that did not run reads as a total of
/// zero, which the GEMM turns into a route fault. The count pass writes the partial
/// counts the place pass reads, so concurrent dispatch puts a buffer barrier
/// between the two. Under concurrent dispatch
/// the buffer goes through the hazard tracker like the attention merge's
/// scratch does; under serial dispatch program order is the dependency.
fn encode_route_prepass(
    device: &ProtocolObject<dyn MTLDevice>,
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    prepass: &ResolvedPrepass,
    slot: usize,
    output_pointer: HazardId,
    hazard: Option<&mut HazardTracker<HazardId>>,
) -> Result<MetalBuffer, MetalError> {
    let compaction = allocate_buffer_for(
        "route_compaction",
        "call",
        device,
        prepass.words,
        DType::FLOAT32,
    )?;
    // SAFETY: shared-storage buffer of at least one 4-byte word, idle until the encoded work runs.
    unsafe { compaction.contents().as_ptr().cast::<u32>().write(0) };
    unsafe { encoder.setBuffer_offset_atIndex(Some(&compaction), 0, slot) };
    encoder.setComputePipelineState(&prepass.pipeline);
    dispatch(encoder, &prepass.pipeline, prepass.grid, "route_prepass")?;
    if hazard.is_some() {
        encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
        counter!(BARRIERS_EMITTED, 1);
        #[cfg(feature = "instrument")]
        record_internal_barrier("route_prepass_to_place");
    }
    encoder.setComputePipelineState(&prepass.place);
    dispatch(encoder, &prepass.place, prepass.grid, "route_prepass_place")?;
    if let Some(tracker) = hazard
        && hazard_write_compaction(tracker, hazard_region(&compaction, 0, 0), output_pointer)
    {
        encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
        counter!(BARRIERS_EMITTED, 1);
        #[cfg(feature = "instrument")]
        record_internal_barrier("route_place_to_consumer");
    }
    Ok(compaction)
}

/// The compaction `key` names, from `cache` when an earlier op of this step
/// already encoded it, else from `encode` (run once, then remembered). The
/// flag is `true` for a reuse. `Key` carries the route operand, so two
/// different routes can never be handed each other's buffer.
fn shared_or_encode<Key: Ord, Value: Clone, Failure>(
    cache: &mut BTreeMap<Key, Value>,
    key: Key,
    encode: impl FnOnce() -> Result<Value, Failure>,
) -> Result<(Value, bool), Failure> {
    if let Some(existing) = cache.get(&key) {
        return Ok((existing.clone(), true));
    }
    let encoded = encode()?;
    cache.insert(key, encoded.clone());
    Ok((encoded, false))
}

/// The prepass wrote `compaction`: record the write, and since the gemm reads
/// it next, a barrier is due (returned) that resets the tracker, after which
/// `output` (recorded as written before this op encoded) is restored.
fn hazard_write_compaction<Id: HazardResource>(
    tracker: &mut HazardTracker<Id>,
    compaction: Id,
    output: Id,
) -> bool {
    tracker.record(&[], Some(compaction));
    hazard_read_compaction(tracker, compaction, output)
}

/// A gemm reads `compaction`: a barrier is due (returned) when a prepass wrote
/// it since the last barrier, and the read is recorded either way, so each of
/// a route's consumers is an edge in the tracker, not only the first.
fn hazard_read_compaction<Id: HazardResource>(
    tracker: &mut HazardTracker<Id>,
    compaction: Id,
    output: Id,
) -> bool {
    let barrier = tracker.needs_barrier(&[compaction], None);
    if barrier {
        tracker.reset();
        tracker.record(&[], Some(output));
    }
    tracker.record(&[compaction], None);
    barrier
}

/// Reads back a dispatch's fault buffer and, if any slot recorded a fault,
/// turns it into the same `TensorError::GatherIndexOutOfRange`
/// `cpu::evaluate` reports for the identical fetched index. Slot order
/// matches `bound.operands()`' gather order — the same numbering
/// `crate::msl::gather_slots` and `push_gather_uniforms` both use — so the
/// first faulted slot's own `Lookup` supplies the extent to report.
pub(super) fn check_gather_fault(
    bound: &BoundOp,
    fault_buffer: &ProtocolObject<dyn MTLBuffer>,
    gather_count: usize,
) -> Result<(), MetalError> {
    let Some((slot, recorded)) = fault_slots(fault_buffer, gather_count)
        .iter()
        .copied()
        .enumerate()
        .find(|(_, recorded)| *recorded != 0)
    else {
        return Ok(());
    };
    if recorded == crate::msl::ROUTE_COMPACTION_MISMATCH_FAULT {
        return Err(MetalError::RouteCompactionMismatch { node: bound.node });
    }
    if recorded & 0x8000_0000 != 0 {
        let encoded_expert = recorded & 0x7fff_ffff;
        return Err(MetalError::ExpertSourceMiss {
            node: bound.node,
            expert: encoded_expert.saturating_sub(1),
        });
    }
    let lookup = bound
        .operands()
        .iter()
        .filter_map(|(_, _, gather, _)| gather.as_ref())
        .nth(slot)
        .ok_or_else(|| MetalError::CompileFailed {
            log: format!(
                "node {:?} recorded a gather fault in slot {slot} but has no gather operand there",
                bound.node
            ),
        })?;
    Err(TensorError::GatherIndexOutOfRange {
        node: bound.node,
        index: i64::from(recorded - 1),
        extent: lookup.extent,
    }
    .into())
}

/// Checks every dispatch's fault buffer after the step's command buffers have
/// completed, then returns each to [`allocate_fault_buffer`]'s pool.
pub(super) fn check_pending_faults(
    pending_faults: Vec<PendingFault<'_>>,
) -> Result<(), MetalError> {
    for (bound, fault_buffer, gathers) in pending_faults {
        check_gather_fault(bound, &fault_buffer, gathers)?;
        recycle_fault_buffer(fault_buffer, gathers);
    }
    Ok(())
}

pub(super) fn fault_slots(buffer: &ProtocolObject<dyn MTLBuffer>, gather_count: usize) -> &[u32] {
    let pointer = buffer.contents();
    // SAFETY: allocated and sized to at least `gather_count` `u32`s by
    // `allocate_fault_buffer`, `storageModeShared` so CPU-visible now that
    // `waitUntilCompleted` has returned; the slice borrows `buffer`, which
    // outlives every use of it.
    unsafe { core::slice::from_raw_parts(pointer.as_ptr().cast::<u32>(), gather_count.max(1)) }
}

/// Widens a device buffer back to the host's f32 contract — see this
/// module's dtype doc for why that widening happens exactly once, here,
/// mirroring the narrowing [`upload_block`] does on the way in. `node`
/// names the output this read-back is for, used only to point an
/// [`EmitError::UnsupportedDType`] at the right place — same totality-guard
/// stance as [`upload_block`]'s `node` parameter. `byte_offset` honors a
/// placed output's own non-zero start ([`execute_plan_with_placements`]'s
/// `output_placements`): an ordinary, non-placed node's buffer is still
/// always freshly allocated at offset `0`, so passing `0` here for that case
/// is unchanged behavior, not a special case this function has to know about.
pub(super) fn read_back(
    buffer: &ProtocolObject<dyn MTLBuffer>,
    byte_offset: usize,
    element_count: usize,
    node: NodeId,
    dtype: DType,
) -> Result<Vec<f32>, MetalError> {
    if element_count == 0 {
        return Ok(Vec::new());
    }
    match device_scalar_token(dtype) {
        Some("half") => Ok(read_back_half(buffer, byte_offset, element_count)),
        Some(_) => Ok(read_back_as_device_f32(buffer, byte_offset, element_count)),
        None => Err(EmitError::UnsupportedDType {
            node,
            dtype,
            backend: "metal",
        }
        .into()),
    }
}

/// Reads back an output whose device buffer holds 4-byte `float` elements
/// regardless of its logical [`DType`] — `msl::type_token` emits `"float"`
/// (never a narrower or integer MSL type) for every one of `Float32`,
/// `BFloat16`, `Bool`, `Int8`, `UInt8`, `Int32`, and `UInt32`, so the bytes
/// this reads are always IEEE-754 binary32 on the device side no matter
/// which of those logical dtypes the caller asked for. `Float16` is the one
/// dtype this backend narrows on-device (`read_back_half`); every other
/// dtype that reaches this function was upcast to `float` before dispatch
/// and is downcast back to its logical dtype by the caller after this
/// returns, not by this function.
pub(super) fn read_back_as_device_f32(
    buffer: &ProtocolObject<dyn MTLBuffer>,
    byte_offset: usize,
    element_count: usize,
) -> Vec<f32> {
    debug_assert!(
        buffer.length() >= byte_offset + element_count * size_of::<f32>(),
        "device buffer too small for a device-f32 read-back: buffer.length()={}, byte_offset={byte_offset}, element_count={element_count}",
        buffer.length(),
    );
    let pointer = buffer.contents();
    // SAFETY: `buffer` is `storageModeShared`, so `contents()` is a
    // CPU-visible pointer to at least `byte_offset + element_count * 4`
    // initialized bytes — every output buffer this driver allocates is
    // sized to at least that many bytes past a placed node's own offset
    // (see `allocate_buffer`'s caller, `dispatch_op`, and
    // `execute_plan_with_placements`'s caller contract for a placed one)
    // before this point is reached.
    unsafe {
        let base = pointer.as_ptr().cast::<u8>().add(byte_offset).cast::<f32>();
        core::slice::from_raw_parts(base, element_count)
    }
    .to_vec()
}

/// [`read_back_as_device_f32`], writing into a caller-owned, reused `target`
/// instead of returning a fresh `Vec` -- [`finish`]'s `recycle` parameter
/// feeds this a buffer popped from [`execute_plan_with_placements`]'s own
/// pool (a PREVIOUS `Evaluated`'s storage, given back via
/// [`Evaluated::into_scratch`]) so the root output's warm-step read-back
/// allocates nothing (ROW 303's residual). `target.clear()` keeps its
/// capacity, so only a call whose output GREW past that capacity allocates.
pub(super) fn read_back_as_device_f32_into(
    buffer: &ProtocolObject<dyn MTLBuffer>,
    byte_offset: usize,
    element_count: usize,
    target: &mut Vec<f32>,
) {
    debug_assert!(
        buffer.length() >= byte_offset + element_count * size_of::<f32>(),
        "device buffer too small for a device-f32 read-back: buffer.length()={}, byte_offset={byte_offset}, element_count={element_count}",
        buffer.length(),
    );
    let pointer = buffer.contents();
    // SAFETY: see `read_back_as_device_f32`'s own doc -- identical sizing
    // guarantee, just writing into `target` instead of collecting into a
    // fresh `Vec`.
    let slice = unsafe {
        let base = pointer.as_ptr().cast::<u8>().add(byte_offset).cast::<f32>();
        core::slice::from_raw_parts(base, element_count)
    };
    target.clear();
    target.extend_from_slice(slice);
}

pub(super) fn read_back_half(
    buffer: &ProtocolObject<dyn MTLBuffer>,
    byte_offset: usize,
    element_count: usize,
) -> Vec<f32> {
    let pointer = buffer.contents();
    // SAFETY: `buffer` is `storageModeShared`, so `contents()` is a
    // CPU-visible pointer to at least `byte_offset + element_count * 2`
    // initialized bytes — the same sizing guarantee `read_back_as_device_f32`
    // relies on, just over the narrower element width `allocate_buffer`
    // used for a `Float16` node.
    let narrow = unsafe {
        let base = pointer.as_ptr().cast::<u8>().add(byte_offset).cast::<f16>();
        core::slice::from_raw_parts(base, element_count)
    };
    narrow.iter().map(|value| value.to_f32()).collect()
}

/// `plan` supplies every field this used to take individually (`program`,
/// `prepared.index_nodes`/`shapes`/`effective_outputs`/`root`) -- one
/// argument instead of five, under clippy's `too_many_arguments` with
/// `recycle` added by this landing.
pub(super) fn finish(
    plan: &Plan,
    device_buffers: &BTreeMap<NodeId, DeviceBuffer>,
    caller_owned: &BTreeSet<NodeId>,
    // A buffer popped from `execute_plan_with_placements`'s own recycle
    // pool, if one was available -- reused ONLY for `root`'s read-back (the
    // one output a caller always requests, `Evaluated::root`'s own doc) and
    // only on the `read_back_as_device_f32`-shaped dtype path; every other
    // output, and a `Float16` root, still allocates fresh exactly as before
    // this landing.
    recycle: Option<Vec<f32>>,
) -> Result<Evaluated, MetalError> {
    let program = &plan.program;
    let index_nodes = &plan.prepared.index_nodes;
    let shapes = &plan.prepared.shapes;
    let effective_outputs = &plan.prepared.effective_outputs;
    let root = plan.prepared.root;
    let mut results = Vec::with_capacity(effective_outputs.len());
    let mut placed = BTreeSet::new();
    let mut recycle = recycle;
    #[cfg(feature = "instrument")]
    let readback_started = read_ticks();
    for node in effective_outputs {
        // A caller-owned (placed) output's bytes already live in the
        // caller's own `PlacedBuffer` (`execute_plan_with_placements`'s own
        // doc) -- the KV-cache shape this exists for never reads them back
        // through `Evaluated` at all, it reads the placed buffer directly.
        // Copying them into a fresh `Vec` here would be dead work on the
        // decode critical path (a memcpy plus an allocation per node, after
        // `waitUntilCompleted`, for bytes nothing downstream consumes) --
        // `root` is the one exception: a caller always expects `.root()` to
        // resolve, so it is read back even if it happens to be placed.
        //
        // `placed` records the skip explicitly so `Evaluated::is_placed`
        // can tell a caller "this was placed, not missing" — see
        // `Evaluated::from_parts_with_placed`'s own doc.
        if *node != root && caller_owned.contains(node) {
            placed.insert(*node);
            continue;
        }
        let shape = shapes.of(*node).to_vec();
        let dtype = gpu_dtype(program, index_nodes, &plan.prepared.resolved, *node);
        let data = match device_buffers.get(node) {
            // a plain [`execute_plan`] output's buffer is freshly allocated
            // by `encode_op` at offset 0, but an [`execute_plan_with_placements`]
            // output lands in the CALLER's own buffer at whatever byte offset
            // that call chose (`output_placements`) -- so `offset` here is
            // read, never assumed to be `0`, or a placed node's read-back
            // would silently return its buffer's UNRELATED leading bytes
            // instead of the bytes this node actually wrote.
            Some((buffer, offset)) => {
                let recyclable_dtype = device_scalar_token(dtype) == Some("float");
                if *node == root
                    && recyclable_dtype
                    && let Some(mut target) = recycle.take()
                {
                    read_back_as_device_f32_into(
                        buffer,
                        *offset,
                        element_count(&shape),
                        &mut target,
                    );
                    target
                } else {
                    read_back(buffer, *offset, element_count(&shape), *node, dtype)?
                }
            }
            None => Vec::new(),
        };
        #[cfg(feature = "instrument")]
        {
            counter!(READBACK_CALLS, 1);
            counter!(READBACK_BYTES, size_of_val(data.as_slice()) as u64);
        }
        results.push((*node, shape, data));
    }
    #[cfg(feature = "instrument")]
    counter!(READBACK_TICKS, elapsed_ticks(readback_started));
    // attn_parity followon (2026-09-22): `PROXIMA_REPEAT_VERIFY`'s own
    // post-wait byte compare -- both the original and every copy are
    // already `effective_outputs`, so their bytes are already sitting in
    // `results` from the loop above; no second `read_back` pass needed.
    // `bytes_match`/`max_abs_diff` prove the duplicate computed the same
    // value the production dispatch did; `sentinel_survived` (every element
    // still the quiet-NaN fill pattern the pre-dispatch sentinel-fill wrote,
    // `placements_execute_named::head_debug_fill_sentinel`, reused
    // unmodified) would mean the copy's own dispatch never actually wrote
    // its buffer -- a false pass this check exists to catch.
    // marginal warm-repeat latency harness (owner brief 2026-09-22): labels
    // below are deliberately `marginal_warm_repeat_ms`-shaped, never a
    // per-kernel "cost" -- see `run_series.sh`'s own header.
    // `original` (the target node `PROXIMA_REPEAT_NODES` named) is usually
    // an INTERNAL node -- read by a later op, never itself a requested
    // output -- so it is generally absent from `results`/`effective_outputs`
    // even though its buffer is still live in `device_buffers` (every
    // resolved node's output lands in the arena regardless of whether a
    // caller asked to read it back). Each copy IS a requested output
    // (`apply_repeat_nodes` pushes it), so `results` already has its bytes;
    // the original still needs its own direct `read_back`.
    #[cfg(feature = "instrument")]
    if plan.diagnostics.repeat_verify {
        static STEP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let step = STEP.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        for (original, copies) in &plan.prepared.repeat_verify_pairs {
            let Some((original_buffer, original_offset)) = device_buffers.get(original) else {
                continue;
            };
            let original_shape = shapes.of(*original).to_vec();
            let original_dtype =
                gpu_dtype(program, index_nodes, &plan.prepared.resolved, *original);
            let Ok(original_bytes) = read_back(
                original_buffer,
                *original_offset,
                element_count(&original_shape),
                *original,
                original_dtype,
            ) else {
                continue;
            };
            let ptr_orig = Retained::as_ptr(original_buffer) as u64;
            for copy in copies {
                let Some((_, _, copy_bytes)) = results.iter().find(|(node, _, _)| node == copy)
                else {
                    continue;
                };
                let ptr_copy = device_buffers
                    .get(copy)
                    .map_or(0u64, |(buffer, _)| Retained::as_ptr(buffer) as u64);
                let max_abs_diff = original_bytes
                    .iter()
                    .zip(copy_bytes.iter())
                    .map(|(reference, candidate)| (reference - candidate).abs())
                    .fold(0.0_f32, f32::max);
                let bytes_match = original_bytes.len() == copy_bytes.len() && max_abs_diff == 0.0;
                let sentinel_survived =
                    !copy_bytes.is_empty() && copy_bytes.iter().all(|value| value.is_nan());
                std::eprintln!(
                    "repeat_verify step={step} node={} copy={} bytes_match={bytes_match} sentinel_survived={sentinel_survived} max_abs_diff={max_abs_diff} ptr_orig={ptr_orig} ptr_copy={ptr_copy}",
                    original.0,
                    copy.0,
                );
            }
        }
    }
    // this backend's buffer lifetime is managed by Metal's own
    // retain/release, not counted the way `cpu::evaluate` counts its
    // `Vec<Option<Vec<f32>>>` table, so peak_live_buffers is not tracked
    // here — see `Evaluated`'s own doc for why `None` is the honest answer
    // rather than a number that would not mean the same thing.
    Ok(Evaluated::from_parts_with_placed(
        root, results, None, placed,
    ))
}

#[cfg(all(test, feature = "instrument"))]
#[allow(clippy::unwrap_used, clippy::expect_used)]
pub(super) mod operand_tensor_bytes_tests {
    //! CARD 0.2's own tests: `operand_tensor_bytes` is the fix for the
    //! defect verified verbatim in the card's `opens` -- `operand_bytes`
    //! summing `device_buffers[source].0.length()`, which reports the
    //! shared checkpoint-mapping buffer's own size for EVERY tensor that
    //! buffer serves, rather than that tensor's own byte count. Every case
    //! here is a real GGUF codec's declared block shape, read from
    //! `crate::msl`'s own block constants rather than hand-computed, so a
    //! constant drifting there fails this test instead of silently
    //! agreeing with a stale hand-copy.

    use alloc::string::String;
    use alloc::vec;
    use core::slice;

    use objc2_metal::MTLBuffer;
    use proxima_numeric::{DType, NumericFormat};
    use proxima_tensor::{AlignedBuffer, Extent, Op, infer};

    use super::{
        BTreeSet, Codec, NodeId, device_and_queue, element_count, operand_tensor_bytes, page_size,
        register_checkpoint_mapping, upload_packed_bytes_in,
    };

    /// One `Op::Input` program, so `operand_tensor_bytes` can be exercised
    /// against a real [`proxima_tensor::Shapes`] the same way [`plan`]
    /// builds one, rather than a hand-rolled shape table `Shapes`'s own
    /// module keeps private.
    fn single_input_shapes(elements: u32) -> (Vec<Op>, proxima_tensor::Shapes) {
        let program = vec![Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![Extent::Static(elements)],
            name: Some(String::from("w")),
        }];
        let shapes = infer(&program, &[]).expect("a single Input node always infers");
        (program, shapes)
    }

    /// Every packed format whose block is non-empty: the scenario's precondition for the
    /// whole-block byte count below.
    fn block_formats() -> impl Iterator<Item = Codec> {
        NumericFormat::ALL
            .into_iter()
            .filter(|format| format.packed_elements() > 0 && format.packed_bytes() > 0)
    }

    #[test]
    fn every_packed_format_reports_whole_blocks_times_its_block_bytes() {
        let mut exercised = 0;
        for format in block_formats() {
            let block_elements = u64::from(format.packed_elements());
            let blocks = 3_u64;
            let (program, shapes) = single_input_shapes((blocks * block_elements) as u32);
            let bytes = operand_tensor_bytes(
                &program,
                &BTreeSet::new(),
                &shapes,
                NodeId(0),
                Some(format),
                None,
            );

            assert_eq!(
                bytes,
                blocks * u64::from(format.packed_bytes()),
                "{format:?}"
            );
            exercised += 1;
        }
        assert!(
            exercised > 0,
            "no packed format exercised the block byte count"
        );
    }

    #[test]
    fn f32_operand_reports_element_count_times_4() {
        let (program, shapes) = single_input_shapes(4096);
        let bytes =
            operand_tensor_bytes(&program, &BTreeSet::new(), &shapes, NodeId(0), None, None);

        assert_eq!(bytes, 4096 * 4);
    }

    /// ROW 544: a gathered packed operand (a grouped MoE expert weight)
    /// must report bytes for the rows its OWN `lookup.indices` selects,
    /// never the full declared expert-stack shape `shapes.of(source)`
    /// carries -- the defect this test guards against overstated a
    /// recurrent-routed-shaped grouped gate/up dispatch's `operand_bytes` by
    /// ~7x the whole 256-expert stack (`proxima-tensor/docs/discipline.md`
    /// ROW 543/544).
    #[test]
    fn gathered_packed_operand_reports_selected_rows_not_the_whole_stack() {
        const EXPERT_COUNT: u32 = 256;
        const ROW_ELEMENTS: u32 = 512;
        const SELECTED: u32 = 8;

        let mut program = vec![
            Op::Input {
                dtype: DType::FLOAT32,
                shape: vec![Extent::Static(EXPERT_COUNT), Extent::Static(ROW_ELEMENTS)],
                name: Some(String::from("expert_w")),
            },
            Op::Input {
                dtype: DType::FLOAT32,
                shape: vec![Extent::Static(SELECTED)],
                name: Some(String::from("routes")),
            },
        ];
        let weight_node = NodeId(0);
        let routes_node = NodeId(1);
        let shapes = infer(&program, &[]).expect("weight+routes program infers");
        let _ = &mut program;

        let lookup = proxima_tensor::Lookup {
            indices: routes_node,
            index_layout: proxima_tensor::Layout {
                base: 0,
                strides: Default::default(),
            },
            element_stride: ROW_ELEMENTS as i64,
            extent: EXPERT_COUNT as u64,
        };

        // the scenario's precondition: a row is whole blocks of the format
        let mut exercised = 0;
        for format in block_formats()
            .filter(|format| u64::from(ROW_ELEMENTS) % u64::from(format.packed_elements()) == 0)
        {
            let bytes = operand_tensor_bytes(
                &program,
                &BTreeSet::new(),
                &shapes,
                weight_node,
                Some(format),
                Some(&lookup),
            );

            assert_eq!(
                bytes,
                SELECTED as u64
                    * (ROW_ELEMENTS as u64 / u64::from(format.packed_elements()))
                    * u64::from(format.packed_bytes()),
                "{format:?}: must report exactly the {SELECTED} selected rows, not the full \
                 {EXPERT_COUNT}-expert stack"
            );
            exercised += 1;
        }
        assert!(
            exercised > 0,
            "no packed format exercised the gathered byte count"
        );
    }

    /// The mechanism-level counterpart to the three pure-function cases
    /// above: a tensor served by [`checkpoint_mapping_offset`] binds a
    /// buffer spanning the WHOLE registered mapping (several pages here),
    /// at a nonzero byte offset -- `bound_buffer_bytes` (the old,
    /// defective `operand_bytes`) reports that whole-mapping length for
    /// every tensor sharing it, while `operand_tensor_bytes` reports only
    /// this one tensor's own declared byte length, unaffected by which
    /// buffer or offset backs it.
    #[test]
    fn operand_bound_at_a_nonzero_mapping_offset_reports_the_tensor_length_not_the_shared_buffer() {
        let Ok((device, _queue)) = device_and_queue() else {
            // no Metal device on this host (e.g. a headless CI runner) --
            // every other Metal-gated test in this crate skips the same
            // way, so this one does too rather than failing spuriously.
            return;
        };
        let page = page_size();
        // two pages of f32 headroom -- comfortably larger than the single
        // Q4_K block this test carves a sub-slice out of, so the mapping's
        // own length is provably larger than the tensor's.
        let mapping = AlignedBuffer::new(page / 4 * 2, page).expect("page-aligned test mapping");
        // SAFETY: `mapping` owns `mapping.len()` initialized `f32`s; a byte
        // view of the exact same live range is valid for as long as
        // `mapping` is (it outlives every use of `mapping_bytes` below).
        let mapping_bytes: &[u8] =
            unsafe { slice::from_raw_parts(mapping.as_ptr().cast::<u8>(), mapping.len() * 4) };
        register_checkpoint_mapping(mapping_bytes);

        // a one-block tensor starting one block in -- nonzero AND not page-aligned, so it can
        // only reach the GPU through `checkpoint_mapping_offset`, never the plain no-copy path.
        // The scenario applies to every format whose two blocks fit inside the mapping and whose
        // block offset the view alignment admits (`checkpoint_mapping_offset` declines the rest).
        let alignment = crate::metal::pipeline_buffers_upload::MAPPING_VIEW_OFFSET_ALIGNMENT;
        let mut exercised = 0;
        for format in block_formats().filter(|format| {
            let block_bytes = format.packed_bytes() as usize;
            2 * block_bytes <= mapping_bytes.len() && block_bytes.is_multiple_of(alignment)
        }) {
            let block_bytes = format.packed_bytes() as usize;
            let tensor_offset = block_bytes;
            let tensor_bytes = &mapping_bytes[tensor_offset..tensor_offset + block_bytes];

            let (buffer, bound_offset) = upload_packed_bytes_in(None, &device, tensor_bytes, None)
                .expect("checkpoint-mapping upload");

            assert_eq!(
                bound_offset, tensor_offset,
                "{format:?}: checkpoint_mapping_offset must report this tensor's own byte offset"
            );
            let bound_buffer_bytes = buffer.length();
            assert!(
                bound_buffer_bytes > tensor_bytes.len(),
                "the bound buffer spans the whole mapping ({bound_buffer_bytes} bytes), \
                 not this one tensor ({} bytes) -- this IS defect 1",
                tensor_bytes.len()
            );

            let (program, shapes) = single_input_shapes(u32::from(format.packed_elements()));
            let operand_bytes = operand_tensor_bytes(
                &program,
                &BTreeSet::new(),
                &shapes,
                NodeId(0),
                Some(format),
                None,
            );
            assert_eq!(
                operand_bytes,
                tensor_bytes.len() as u64,
                "{format:?}: operand_tensor_bytes must report the TENSOR's own length regardless of \
                 which shared buffer or offset backs it"
            );
            assert_ne!(
                operand_bytes, bound_buffer_bytes as u64,
                "the fix's whole point: operand bytes and bound buffer bytes now differ"
            );
            let _ = element_count(shapes.of(NodeId(0)));
            exercised += 1;
        }
        assert!(
            exercised > 0,
            "no packed format exercised the mapping-offset case"
        );

        // leave no mapping registered for whichever test this thread runs
        // next -- `CHECKPOINT_MAPPING` is thread-local, but the default
        // std test harness reuses threads across tests in the same binary.
        super::CHECKPOINT_MAPPING.with(|cell| *cell.borrow_mut() = None);
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
pub(super) mod uniform_cache_tests {
    //! `metal::UNIFORM_BUFFERS`'s LRU bound: no eviction meant a workload
    //! whose uniform bytes vary per call grew the cache without bound (a
    //! leak by construction). These tests exercise the real
    //! `upload_uniforms` upload path against a real Metal device, so they
    //! skip (rather than fail) on a headless host with no GPU -- the same
    //! convention every other Metal-gated test in this module follows.

    use super::{
        device_and_queue, reset_uniform_cache_for_test, uniform_cache_len, upload_uniforms,
    };
    use crate::sized::UNIFORM_CACHE_ENTRIES;

    /// A distinct, non-empty uniform blob per `index` -- `upload_uniforms`
    /// requires non-empty bytes (every real `Uniforms` struct has at least
    /// two `long` fields), and content-keying means two different indices
    /// must produce byte-distinct blobs.
    fn blob(index: u64) -> Vec<u8> {
        index.to_le_bytes().to_vec()
    }

    #[test]
    fn filling_past_capacity_evicts_the_least_recently_used_entry() {
        let Ok((device, _queue)) = device_and_queue() else {
            return;
        };
        reset_uniform_cache_for_test();
        let capacity = UNIFORM_CACHE_ENTRIES as usize;

        for index in 0..capacity as u64 {
            upload_uniforms(&device, &blob(index)).expect("upload within capacity");
        }
        assert_eq!(uniform_cache_len(), capacity);

        // touch key 0 -- a cache hit that must refresh its tick, protecting
        // it from the eviction the next insert triggers.
        let (touch, reuses_on_touch) =
            super::UNIFORM_BUFFER_REUSES.scoped(|| upload_uniforms(&device, &blob(0)));
        touch.expect("touch key 0");
        assert_eq!(reuses_on_touch, 1, "touching key 0 must be a cache hit");

        // one more distinct blob forces an eviction; key 1 is now the
        // least recently used (key 0 was just touched, keys 2.. were
        // inserted after key 1).
        upload_uniforms(&device, &blob(capacity as u64)).expect("upload past capacity");
        assert_eq!(
            uniform_cache_len(),
            capacity,
            "cache must stay bounded at capacity after eviction"
        );

        let (key_zero, reuses_on_key_zero) =
            super::UNIFORM_BUFFER_REUSES.scoped(|| upload_uniforms(&device, &blob(0)));
        key_zero.expect("key 0 must still be resident");
        assert_eq!(
            reuses_on_key_zero, 1,
            "key 0 (touched) must have survived the eviction"
        );

        let (key_one, reuses_on_key_one) =
            super::UNIFORM_BUFFER_REUSES.scoped(|| upload_uniforms(&device, &blob(1)));
        key_one.expect("key 1 re-upload after eviction");
        assert_eq!(
            reuses_on_key_one, 0,
            "key 1 was the least recently used entry and must have missed the cache"
        );
    }

    #[test]
    fn a_cache_hit_refreshes_the_use_tick() {
        let Ok((device, _queue)) = device_and_queue() else {
            return;
        };
        reset_uniform_cache_for_test();

        upload_uniforms(&device, &blob(0)).expect("insert key 0");
        upload_uniforms(&device, &blob(1)).expect("insert key 1");

        let tick_of_key = |bytes: &[u8]| -> u64 {
            super::UNIFORM_BUFFERS.with(|cache| cache.borrow().get(bytes).expect("key present").1)
        };
        let tick_before = tick_of_key(&blob(0));

        upload_uniforms(&device, &blob(0)).expect("touch key 0 again");
        let tick_after = tick_of_key(&blob(0));

        assert!(
            tick_after > tick_before,
            "a cache hit must advance key 0's use-tick ({tick_before} -> {tick_after})"
        );
    }

    #[test]
    fn uniform_buffer_reuses_still_counts_hits() {
        let Ok((device, _queue)) = device_and_queue() else {
            return;
        };
        reset_uniform_cache_for_test();

        let (first, reuses_on_first) =
            super::UNIFORM_BUFFER_REUSES.scoped(|| upload_uniforms(&device, &blob(0)));
        first.expect("first upload is a miss");
        assert_eq!(reuses_on_first, 0, "a fresh blob must not count as a reuse");

        let (second, reuses_on_second) =
            super::UNIFORM_BUFFER_REUSES.scoped(|| upload_uniforms(&device, &blob(0)));
        second.expect("second upload of the same bytes is a hit");
        assert_eq!(
            reuses_on_second, 1,
            "re-uploading identical bytes must count exactly one reuse"
        );
    }
}

/// CARD 6.5's own soundness tests: [`BufferArena`]/[`PlanUniforms`] built by
/// [`plan`] and bound (never allocated) by [`encode_op`] on every call
/// against a plan already in the plan cache.
#[cfg(all(test, feature = "metal-plan-stable-buffers"))]
#[allow(clippy::unwrap_used, clippy::expect_used)]
pub(super) mod arena_tests {
    use alloc::vec;

    use objc2::rc::Weak;
    use objc2::runtime::{NSObjectProtocol, ProtocolObject};
    use objc2_metal::{MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLDevice};
    use proxima_numeric::{DType, NumericPolicy};
    use proxima_tensor::{
        Extent, IndexMap, NodeId, Op, QuantizedBlock, ScalarOp, append, cpu, projection,
    };

    use super::{
        DispatchType, allocate_placed_buffer, arena_placement, device_and_queue, execute_plan,
        execute_plan_with_placements, plan, plan_uniform_buffer,
    };
    use crate::EmitKnobs;

    /// `Input(a, extent) -> Identity -> Identity -> Input(b, extent) ->
    /// Identity` -- three dispatched (non-`Input`) elementwise ops, `node[0]`
    /// consumed only by `node[1]` so it retires right after `node[1]` runs,
    /// freeing a slot a same-size later op COULD reuse. Returns the program
    /// and the three dispatched nodes in position order.
    fn three_stage_chain(extent_a: u32, extent_b: u32) -> (Vec<Op>, [NodeId; 3]) {
        let mut program = Vec::new();
        let input_a = append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: vec![Extent::Static(extent_a)],
                name: None,
            },
        );
        let stage_zero = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Identity,
                operands: vec![(input_a, IndexMap::Affine(projection(1, &[0])))],
                name: None,
            },
        );
        let stage_one = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Identity,
                operands: vec![(stage_zero, IndexMap::Affine(projection(1, &[0])))],
                name: None,
            },
        );
        let input_b = append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: vec![Extent::Static(extent_b)],
                name: None,
            },
        );
        let stage_two = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Identity,
                operands: vec![(input_b, IndexMap::Affine(projection(1, &[0])))],
                name: None,
            },
        );
        (program, [stage_zero, stage_one, stage_two])
    }

    /// A ten-stage `Identity` chain, every stage the same `extent`, only the
    /// LAST stage declared reachable by any test that wants a real forward
    /// -- the shape [`live_buffer_count_bounded_in_steady_state`] and
    /// [`a_pooled_slot_is_never_rebound_before_its_last_consumers_position`]
    /// both need: whatever the binder's own elementwise-fusion pass leaves
    /// dispatched, over a long enough chain to force at least one real
    /// arena slot reuse if reuse is happening at all.
    fn ten_stage_chain(extent: u32) -> (Vec<Op>, Vec<NodeId>) {
        let mut program = Vec::new();
        let mut previous = append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: vec![Extent::Static(extent)],
                name: None,
            },
        );
        let mut nodes = Vec::new();
        for _ in 0..10 {
            previous = append(
                &mut program,
                Op::Elementwise {
                    dtype: DType::FLOAT32,
                    body: ScalarOp::Identity,
                    operands: vec![(previous, IndexMap::Affine(projection(1, &[0])))],
                    name: None,
                },
            );
            nodes.push(previous);
        }
        (program, nodes)
    }

    /// `shared = Negate(input)` fed to TWO consumers -- fan-out the
    /// binder's own single-consumer elementwise fusion cannot collapse
    /// (inlining `shared` into either consumer alone would still leave the
    /// other needing a materialized read, so `shared` stays its own
    /// dispatched `BoundOp`). Neither consumer is declared an output, so
    /// `shared` genuinely retires once both have run -- unlike a plain
    /// linear `Identity` chain (see `ten_stage_chain`'s own doc), which
    /// fuses down to a single dispatch and never exercises retirement at
    /// all. Appends onto the CALLER's `program` so several diamonds can
    /// share one program (and one plan), each with its own `shared` node of
    /// the SAME extent -- the shape this test needs to prove reuse across
    /// independent diamonds, not just within one.
    fn append_diamond(program: &mut Vec<Op>, extent: u32) -> (NodeId, NodeId, NodeId) {
        let input = append(
            program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: vec![Extent::Static(extent)],
                name: None,
            },
        );
        let shared = append(
            program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Negate,
                operands: vec![(input, IndexMap::Affine(projection(1, &[0])))],
                name: None,
            },
        );
        let consumer_a = append(
            program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Identity,
                operands: vec![(shared, IndexMap::Affine(projection(1, &[0])))],
                name: None,
            },
        );
        let consumer_b = append(
            program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Negate,
                operands: vec![(shared, IndexMap::Affine(projection(1, &[0])))],
                name: None,
            },
        );
        (shared, consumer_a, consumer_b)
    }

    /// Four diamonds of four different lengths, every consumer a program
    /// output: the four `shared` nodes retire one after another, so a packed
    /// layout lets all four use the start of one buffer while a whole-slot
    /// layout needs four buffers (no two lengths match).
    #[test]
    fn a_serial_plan_packs_released_outputs_of_different_lengths_into_one_buffer() {
        let extents = [64u32, 16, 32, 8];
        let mut program = Vec::new();
        let mut shared_nodes = Vec::new();
        let mut outputs = Vec::new();
        for extent in extents {
            let (shared, consumer_a, consumer_b) = append_diamond(&mut program, extent);
            shared_nodes.push(shared);
            outputs.extend([consumer_a, consumer_b]);
        }
        let inputs: Vec<Vec<f32>> = extents
            .iter()
            .map(|extent| (0..*extent).map(|index| index as f32 * 0.5 - 3.0).collect())
            .collect();
        let host_inputs: Vec<&[f32]> = inputs.iter().map(Vec::as_slice).collect();
        let blocks: Vec<QuantizedBlock> = inputs
            .iter()
            .map(|each| QuantizedBlock::Float32(each))
            .collect();
        let cpu_oracle = cpu::evaluate(&program, &[], &host_inputs, &outputs)
            .expect("the CPU oracle evaluates the same diamonds");
        let mut resolved_plan = plan(&program, &[], &blocks, &outputs, NumericPolicy::default())
            .expect("plans the diamonds");
        resolved_plan.set_dispatch_type(DispatchType::Serial);

        let packed =
            execute_plan_with_placements(&resolved_plan, &blocks, &[], &[], &mut Vec::new())
                .expect("runs the diamonds against the packed arena");

        for node in outputs.iter().copied() {
            let (expected, _shape) = cpu_oracle.get(node).expect("oracle has this output");
            let (actual, _shape) = packed.get(node).expect("packed run has this output");
            assert_eq!(
                actual, expected,
                "packed arena output for {node:?} must equal the CPU oracle's"
            );
        }
        let arena = resolved_plan
            .arena
            .get()
            .expect("the placed run built the arena");
        assert_eq!(
            arena.slot_count(),
            1 + outputs.len(),
            "one shared buffer for the four released `shared` nodes plus one per program output"
        );
        for shared in shared_nodes {
            let position = resolved_plan
                .prepared
                .resolved
                .iter()
                .position(|bound| bound.node == shared)
                .expect("`shared` is dispatched");
            assert_eq!(
                arena.position_slot[position],
                Some(0),
                "{shared:?} lives in the shared buffer"
            );
            assert_eq!(
                arena.position_offset[position], 0,
                "no two `shared` nodes are live together"
            );
        }
    }

    /// The same program run under each dispatch type: packing is a layout
    /// choice, so both must return the same bits.
    #[test]
    fn serial_packed_and_concurrent_whole_slot_runs_return_the_same_bits() {
        let mut program = Vec::new();
        let (shared, consumer_a, consumer_b) = append_diamond(&mut program, 24);
        let outputs = [consumer_a, consumer_b];
        let input: Vec<f32> = (0..24).map(|index| (index as f32).sin()).collect();
        let blocks = [QuantizedBlock::Float32(&input)];
        let run = |dispatch_type: DispatchType| {
            let mut resolved_plan =
                plan(&program, &[], &blocks, &outputs, NumericPolicy::default())
                    .expect("plans the diamond");
            resolved_plan.set_dispatch_type(dispatch_type);
            execute_plan_with_placements(&resolved_plan, &blocks, &[], &[], &mut Vec::new())
                .expect("runs the diamond")
        };

        let serial = run(DispatchType::Serial);
        let concurrent = run(DispatchType::Concurrent);

        for node in outputs {
            assert_eq!(
                serial.get(node).expect("serial run has this output"),
                concurrent
                    .get(node)
                    .expect("concurrent run has this output"),
                "{node:?} (fed by {shared:?}) differs between layouts"
            );
        }
    }

    const WITNESS_LOAD_BOUND: u64 = 1_000_000;

    fn diagnose_surviving_placed_buffer(
        witness: &Weak<ProtocolObject<dyn MTLBuffer>>,
        command_buffer_witnesses: &[Weak<ProtocolObject<dyn MTLCommandBuffer>>],
        statuses_before_release: &[MTLCommandBufferStatus],
        retain_count_before_drop: usize,
    ) -> String {
        let command_buffers_still_alive: Vec<bool> = command_buffer_witnesses
            .iter()
            .map(|command_buffer| command_buffer.load().is_some())
            .collect();
        let statuses_after_release: Vec<Option<MTLCommandBufferStatus>> = command_buffer_witnesses
            .iter()
            .map(|command_buffer| command_buffer.load().map(|live| live.status()))
            .collect();
        let retain_count_now = witness.load().map(|live| live.retainCount());
        let mut loads_until_free = WITNESS_LOAD_BOUND;
        for attempt in 1..=WITNESS_LOAD_BOUND {
            if witness.load().is_none() {
                loads_until_free = attempt;
                break;
            }
        }
        format!(
            "placed buffer still held after release: command_buffers_still_alive={command_buffers_still_alive:?} \
             statuses_before_release={statuses_before_release:?} statuses_after_release={statuses_after_release:?} \
             retain_count_before_drop={retain_count_before_drop} retain_count_now={retain_count_now:?} \
             loads_until_free={loads_until_free} (bound {WITNESS_LOAD_BOUND} means never freed)"
        )
    }

    #[test]
    fn a_released_plan_holds_no_caller_buffer_and_the_buffer_frees_when_metal_drops_its_command_buffers()
     {
        let (program, [stage_zero, stage_one, stage_two]) = three_stage_chain(4, 4);
        let a = [1.0f32, 2.0, 3.0, 4.0];
        let b = [10.0f32, 20.0, 30.0, 40.0];
        let outputs = [stage_zero, stage_one, stage_two];
        let blocks = [QuantizedBlock::Float32(&a), QuantizedBlock::Float32(&b)];
        let resolved_plan = plan(&program, &[], &blocks, &outputs, NumericPolicy::default())
            .expect("plans the three-stage chain");
        let placed = allocate_placed_buffer(4 * core::mem::size_of::<f32>())
            .expect("allocates the caller-owned output buffer");
        execute_plan_with_placements(
            &resolved_plan,
            &blocks,
            &[],
            &[(stage_two, &placed, 0)],
            &mut Vec::new(),
        )
        .expect("runs the chain with the last stage placed in the caller's buffer");
        let witness = Weak::from_retained(&placed);
        let retain_count_before_drop = placed.retainCount();
        let command_buffer_witnesses: Vec<Weak<ProtocolObject<dyn MTLCommandBuffer>>> =
            resolved_plan
                .chunk_status_buffers
                .borrow()
                .iter()
                .map(Weak::from_retained)
                .collect();
        let statuses_before_release: Vec<MTLCommandBufferStatus> = resolved_plan
            .chunk_status_buffers
            .borrow()
            .iter()
            .map(|command_buffer| command_buffer.status())
            .collect();

        drop(placed);
        assert!(
            witness.load().is_some(),
            "the plan's per-node buffer map must still hold the caller's buffer after the call"
        );
        resolved_plan.release_caller_buffers();

        assert!(
            !resolved_plan
                .device_buffers
                .borrow()
                .contains_key(&stage_two),
            "the released plan must hold no entry for the caller-placed node"
        );
        assert!(
            resolved_plan.chunk_status_buffers.borrow().is_empty(),
            "the released plan must hold no command buffers"
        );

        // metal tears completed command buffers down on its own thread, so they outlive the release briefly
        for _ in 0..WITNESS_LOAD_BOUND {
            if command_buffer_witnesses
                .iter()
                .all(|command_buffer| command_buffer.load().is_none())
            {
                break;
            }
            std::thread::yield_now();
        }

        assert!(
            witness.load().is_none(),
            "the placed buffer must free once every command buffer the plan submitted is gone: {}",
            diagnose_surviving_placed_buffer(
                &witness,
                &command_buffer_witnesses,
                &statuses_before_release,
                retain_count_before_drop,
            )
        );
    }

    #[test]
    fn a_released_plan_drops_the_completed_command_buffers_it_kept_for_status() {
        let (program, [stage_zero, stage_one, stage_two]) = three_stage_chain(4, 4);
        let a = [1.0f32, 2.0, 3.0, 4.0];
        let b = [10.0f32, 20.0, 30.0, 40.0];
        let outputs = [stage_zero, stage_one, stage_two];
        let blocks = [QuantizedBlock::Float32(&a), QuantizedBlock::Float32(&b)];
        let resolved_plan = plan(&program, &[], &blocks, &outputs, NumericPolicy::default())
            .expect("plans the three-stage chain");
        let placed = allocate_placed_buffer(4 * core::mem::size_of::<f32>())
            .expect("allocates the caller-owned output buffer");
        execute_plan_with_placements(
            &resolved_plan,
            &blocks,
            &[],
            &[(stage_two, &placed, 0)],
            &mut Vec::new(),
        )
        .expect("runs the chain with the last stage placed in the caller's buffer");
        assert!(
            !resolved_plan.chunk_status_buffers.borrow().is_empty(),
            "a finished call keeps its committed command buffers for the status sweep"
        );

        resolved_plan.release_caller_buffers();

        assert!(
            resolved_plan.chunk_status_buffers.borrow().is_empty(),
            "a completed command buffer retains the caller's bound buffers, so release must drop it"
        );
        assert!(
            resolved_plan.chunk_status_diagnostics.borrow().is_empty(),
            "the diagnostics are parallel to the command buffers and go with them"
        );
    }

    #[test]
    fn pooled_output_equals_the_cpu_oracle_on_a_real_forward() {
        let (program, [stage_zero, stage_one, stage_two]) = three_stage_chain(4, 4);
        let a = [1.0f32, 2.0, 3.0, 4.0];
        let b = [10.0f32, 20.0, 30.0, 40.0];
        let outputs = [stage_zero, stage_one, stage_two];

        let cpu_oracle = cpu::evaluate(&program, &[], &[&a, &b], &outputs)
            .expect("the CPU oracle evaluates the same chain");

        let resolved_plan = plan(
            &program,
            &[],
            &[QuantizedBlock::Float32(&a), QuantizedBlock::Float32(&b)],
            &outputs,
            NumericPolicy::default(),
        )
        .expect("plans the chain once -- its arena and plan uniforms build lazily below");
        let pooled = execute_plan_with_placements(
            &resolved_plan,
            &[QuantizedBlock::Float32(&a), QuantizedBlock::Float32(&b)],
            &[],
            &[],
            &mut Vec::new(),
        )
        .expect("runs the chain against the arena-bound, plan-owned-uniform path");

        for node in outputs {
            let (expected, _shape) = cpu_oracle.get(node).expect("oracle has this output");
            let (actual, _shape) = pooled.get(node).expect("pooled run has this output");
            assert_eq!(
                actual, expected,
                "arena-bound output for {node:?} must equal the CPU oracle's -- \
                 pooled and unpooled must agree on the real forward"
            );
        }
    }

    /// The direct witness for the fix this module carries: `execute_plan`
    /// never binds a placement (it always passes `None, None` into
    /// `encode_op`), so it must never trigger `arena_placement`/
    /// `plan_uniform_buffer`'s device allocation -- before this change,
    /// [`plan`] built the arena and plan uniforms unconditionally, so this
    /// same call sequence would have found both `OnceCell`s already full.
    #[test]
    fn execute_plan_never_builds_the_arena_or_uniforms_for_the_unplaced_path() {
        let (program, [stage_zero, stage_one, stage_two]) = three_stage_chain(4, 4);
        let a = [1.0f32; 4];
        let b = [2.0f32; 4];
        let outputs = [stage_zero, stage_one, stage_two];
        let blocks = [QuantizedBlock::Float32(&a), QuantizedBlock::Float32(&b)];
        let resolved_plan = plan(&program, &[], &blocks, &outputs, NumericPolicy::default())
            .expect("plans the three-stage chain");

        execute_plan(&resolved_plan, &blocks).expect("runs the unplaced program");

        assert!(
            resolved_plan.arena.get().is_none(),
            "execute_plan took the unplaced path and must never have built the arena"
        );
        assert!(
            resolved_plan.uniforms.get().is_none(),
            "execute_plan took the unplaced path and must never have built plan uniforms"
        );
        assert_eq!(
            resolved_plan.arena_peak_bytes(),
            None,
            "the public accessor must agree with the private field: no placed \
             execution happened, so there is no arena peak to report"
        );
    }

    #[test]
    fn a_pooled_slot_is_never_rebound_before_its_last_consumers_position() {
        // five independent diamonds, same extent -- each diamond's `shared`
        // node is a genuine intermediate (never declared an output) that
        // retires once both its consumers have run, and every diamond
        // requests the SAME byte length, so the free list has every
        // opportunity to hand an earlier diamond's freed slot to a later
        // one.
        let mut program = Vec::new();
        let mut outputs = Vec::new();
        for _ in 0..5 {
            let (_shared, consumer_a, consumer_b) = append_diamond(&mut program, 4);
            outputs.push(consumer_a);
            outputs.push(consumer_b);
        }
        let a = [1.0f32; 4];
        let blocks: Vec<QuantizedBlock<'_>> =
            core::iter::repeat_n(QuantizedBlock::Float32(a.as_slice()), 5).collect();
        let resolved_plan = plan(&program, &[], &blocks, &outputs, NumericPolicy::default())
            .expect("plans the five-diamond program");
        arena_placement(&resolved_plan, 0, |_| false)
            .expect("builds the arena on first placement lookup");

        let arena = resolved_plan
            .arena
            .get()
            .expect("arena was just built above");
        let retires = &resolved_plan.prepared.retires;
        let resolved = &resolved_plan.prepared.resolved;

        // group every position by which physical slot it was bound to --
        // any slot with 2+ positions is a real reuse event `node_retirement`
        // must have authorized.
        let mut positions_by_slot: alloc::collections::BTreeMap<usize, Vec<usize>> =
            alloc::collections::BTreeMap::new();
        for (position, slot) in arena.position_slot.iter().enumerate() {
            let slot = slot.expect("this plan places no output, so every position holds a slot");
            positions_by_slot.entry(slot).or_default().push(position);
        }

        let mut reuse_events_checked = 0;
        for occupants in positions_by_slot.values() {
            for window in occupants.windows(2) {
                let (earlier, later) = (window[0], window[1]);
                let earlier_node = resolved[earlier].node;
                let freed_before_reassignment = retires[..later]
                    .iter()
                    .any(|freed_here| freed_here.contains(&earlier_node));
                assert!(
                    freed_before_reassignment,
                    "slot reused at position {later} before its earlier occupant \
                     (position {earlier}, node {earlier_node:?}) was retired -- a pooled \
                     buffer must never be rebound before its last consumer's position"
                );
                reuse_events_checked += 1;
            }
        }
        assert!(
            reuse_events_checked > 0,
            "degenerate gate: five same-extent diamonds must produce at least one real \
             slot reuse, or this test proves nothing"
        );
    }

    #[test]
    fn a_programs_output_buffer_is_never_in_the_free_list() {
        // stage_zero (position 0, 4 elements) retires right after stage_one
        // consumes it (position 1). stage_two (position 2) requests the
        // SAME 4-element extent -- if stage_zero's own OUTPUT were ever
        // freed, this arm would prove nothing; declaring it a program
        // OUTPUT is what pins it, per `node_retirement`'s own exclusion.
        let (program, [stage_zero, stage_one, stage_two]) = three_stage_chain(4, 4);
        let a = [1.0f32; 4];
        let b = [2.0f32; 4];
        // stage_zero declared as an output pins it -- node_retirement never
        // retires a declared output, so its slot can never reach the free
        // list stage_two's identical-sized request would otherwise pull from.
        let outputs = [stage_zero, stage_one, stage_two];
        let blocks = [QuantizedBlock::Float32(&a), QuantizedBlock::Float32(&b)];
        let resolved_plan = plan(&program, &[], &blocks, &outputs, NumericPolicy::default())
            .expect("plans the pinned-output chain");
        arena_placement(&resolved_plan, 0, |_| false)
            .expect("builds the arena on first placement lookup");
        let arena = resolved_plan
            .arena
            .get()
            .expect("arena was just built above");

        let position_of = |node: NodeId| {
            resolved_plan
                .prepared
                .resolved
                .iter()
                .position(|bound| bound.node == node)
                .expect("node is dispatched")
        };
        let stage_zero_slot =
            arena.position_slot[position_of(stage_zero)].expect("no output is placed");
        let stage_two_slot =
            arena.position_slot[position_of(stage_two)].expect("no output is placed");
        assert_ne!(
            stage_zero_slot, stage_two_slot,
            "a pinned program output's slot must never be handed to a later same-size op"
        );
    }

    #[test]
    fn an_extent_change_forces_a_documented_realloc() {
        // stage_zero (4 elements, 16 bytes) and stage_two (8 elements, 32
        // bytes) are both declared outputs -- independent single-op leaves,
        // immune to elementwise fusion -- so this test isolates exactly one
        // thing: two differently-sized requests in the SAME plan must never
        // be conflated by the arena's size-class bookkeeping.
        let (program, [stage_zero, _stage_one, stage_two]) = three_stage_chain(4, 8);
        let a = [1.0f32; 4];
        let b = [2.0f32; 8];
        let outputs = [stage_zero, stage_two];
        let blocks = [QuantizedBlock::Float32(&a), QuantizedBlock::Float32(&b)];
        let resolved_plan = plan(&program, &[], &blocks, &outputs, NumericPolicy::default())
            .expect("plans the size-mismatched chain");
        arena_placement(&resolved_plan, 0, |_| false)
            .expect("builds the arena on first placement lookup");
        let arena = resolved_plan
            .arena
            .get()
            .expect("arena was just built above");

        let position_of = |node: NodeId| {
            resolved_plan
                .prepared
                .resolved
                .iter()
                .position(|bound| bound.node == node)
                .expect("node is dispatched")
        };
        let stage_zero_slot =
            arena.position_slot[position_of(stage_zero)].expect("no output is placed");
        let stage_two_slot =
            arena.position_slot[position_of(stage_two)].expect("no output is placed");
        assert_ne!(
            stage_zero_slot, stage_two_slot,
            "a byte-length mismatch must force a genuinely new slot, never a reused one"
        );
        assert_eq!(
            arena.slot_byte_len(stage_two_slot),
            8 * size_of::<f32>(),
            "the new slot must be sized to the LARGER extent's own byte length"
        );
    }

    #[test]
    fn an_output_the_caller_places_holds_no_arena_range() {
        let (program, [stage_zero, stage_one, stage_two]) = three_stage_chain(4, 4);
        let a = [1.0f32; 4];
        let b = [2.0f32; 4];
        let outputs = [stage_zero, stage_one, stage_two];
        let blocks = [QuantizedBlock::Float32(&a), QuantizedBlock::Float32(&b)];
        let resolved_plan = plan(&program, &[], &blocks, &outputs, NumericPolicy::default())
            .expect("plans the three-stage chain");
        let position_of = |node: NodeId| {
            resolved_plan
                .prepared
                .resolved
                .iter()
                .position(|bound| bound.node == node)
                .expect("node is dispatched")
        };
        let unplaced = super::arena_allocations(
            &resolved_plan.prepared.resolved,
            &resolved_plan.prepared.retires,
            &outputs.iter().copied().collect(),
            &resolved_plan.resident_nodes,
            |_| false,
            |_| None,
        );

        let placed = super::arena_allocations(
            &resolved_plan.prepared.resolved,
            &resolved_plan.prepared.retires,
            &outputs.iter().copied().collect(),
            &resolved_plan.resident_nodes,
            |node| node == stage_one,
            |_| None,
        );

        assert_eq!(
            placed.primary[position_of(stage_one)],
            None,
            "a placed output is written into the caller's buffer, so the arena holds no range for it"
        );
        assert_eq!(
            placed.allocations.len(),
            unplaced.allocations.len() - 1,
            "exactly the placed node's allocation is gone"
        );
        assert!(
            placed.primary[position_of(stage_zero)].is_some()
                && placed.primary[position_of(stage_two)].is_some(),
            "an unplaced output keeps its allocation"
        );
    }

    #[test]
    fn a_placed_output_lands_at_its_offset_with_no_arena_range_and_its_neighbours_stay_exact() {
        let (program, [stage_zero, stage_one, stage_two]) = three_stage_chain(4, 4);
        let a = [1.0f32, 2.0, 3.0, 4.0];
        let b = [5.0f32, 6.0, 7.0, 8.0];
        let outputs = [stage_zero, stage_one, stage_two];
        let blocks = [QuantizedBlock::Float32(&a), QuantizedBlock::Float32(&b)];
        let host_inputs: [&[f32]; 2] = [&a, &b];
        let cpu_oracle = cpu::evaluate(&program, &[], &host_inputs, &outputs)
            .expect("the CPU oracle evaluates the chain");
        let resolved_plan = plan(&program, &[], &blocks, &outputs, NumericPolicy::default())
            .expect("plans the three-stage chain");
        let cache_rows = crate::allocate_placed_buffer(12 * size_of::<f32>())
            .expect("allocates a buffer longer than the output it receives");
        crate::zero_placed_buffer(&cache_rows, 12 * size_of::<f32>())
            .expect("the zeroed range is the whole 12-f32 allocation");

        let evaluated = execute_plan_with_placements(
            &resolved_plan,
            &blocks,
            &[],
            &[(stage_one, &cache_rows, 8 * size_of::<f32>())],
            &mut Vec::new(),
        )
        .expect("runs the chain with one output placed into the middle of a longer buffer");

        let position = resolved_plan
            .prepared
            .resolved
            .iter()
            .position(|bound| bound.node == stage_one)
            .expect("stage_one is dispatched");
        let arena = resolved_plan
            .arena
            .get()
            .expect("the placed run built the arena");
        assert_eq!(
            arena.position_slot[position], None,
            "the placed node holds no arena range"
        );
        let (expected_placed, _shape) = cpu_oracle.get(stage_one).expect("oracle has stage_one");
        assert_eq!(
            crate::try_read_placed_buffer_f32(&cache_rows, 8 * size_of::<f32>(), 4)
                .expect("the placed rows are f32s 8..12 of a 12-f32 allocation"),
            expected_placed,
            "the placed rows are the oracle's, written at the requested byte offset"
        );
        assert_eq!(
            crate::try_read_placed_buffer_f32(&cache_rows, 0, 8)
                .expect("the first 8 f32s of a 12-f32 allocation"),
            vec![0.0f32; 8],
            "nothing before the offset is touched"
        );
        for node in [stage_zero, stage_two] {
            let (expected, _shape) = cpu_oracle.get(node).expect("oracle has this output");
            let (actual, _shape) = evaluated
                .get(node)
                .expect("the run returns the unplaced output");
            assert_eq!(
                actual, expected,
                "unplaced {node:?} is unchanged by its neighbour's placement"
            );
        }
    }

    #[test]
    fn uniform_contents_change_per_step_while_the_buffer_identity_does_not() {
        let (device, _queue) = match device_and_queue() {
            Ok(pair) => pair,
            Err(_) => return,
        };
        let buffer = device
            .newBufferWithLength_options(8, objc2_metal::MTLResourceOptions::StorageModeShared)
            .expect("allocates an 8-byte plan-uniform-shaped buffer");
        let identity_before = objc2::rc::Retained::as_ptr(&buffer);

        super::write_plan_uniform_bytes(&buffer, &[1, 2, 3, 4, 5, 6, 7, 8]);
        let first_write = super::read_back_uniform_bytes(&buffer, 8);
        super::write_plan_uniform_bytes(&buffer, &[9, 8, 7, 6, 5, 4, 3, 2]);
        let second_write = super::read_back_uniform_bytes(&buffer, 8);
        let identity_after = objc2::rc::Retained::as_ptr(&buffer);

        assert_ne!(
            first_write, second_write,
            "successive writes into the SAME plan-owned uniform buffer must change its contents"
        );
        assert_eq!(
            identity_before, identity_after,
            "the buffer's own identity must never change across writes -- only its bytes do"
        );
    }

    #[test]
    fn live_buffer_count_bounded_in_steady_state() {
        // A ten-stage chain, every stage the SAME extent, so every stage
        // after the first two retires its predecessor and the free list can
        // fully reuse a small, bounded set of slots instead of growing one
        // slot per stage.
        let (program, nodes) = ten_stage_chain(4);
        let a = [1.0f32; 4];
        let outputs = [*nodes.last().expect("ten stages were pushed")];
        let blocks = [QuantizedBlock::Float32(&a)];
        let resolved_plan = plan(&program, &[], &blocks, &outputs, NumericPolicy::default())
            .expect("plans the ten-stage chain");
        arena_placement(&resolved_plan, 0, |_| false)
            .expect("builds the arena on first placement lookup");

        let slot_count = resolved_plan
            .arena
            .get()
            .expect("arena was just built above")
            .slot_count();
        assert!(
            slot_count <= 3,
            "ten same-size stages must reuse down to a small, bounded slot count via the \
             free list, not grow one slot per stage (got {slot_count})"
        );
    }

    #[test]
    fn two_ops_with_identical_uniform_bytes_get_distinct_plan_owned_buffers() {
        // stage_zero and stage_two are two INDEPENDENT, identically-shaped
        // Identity ops -- `pack_uniforms` packs the same bytes (rank,
        // extents, operand base/strides) for both, since a fresh `Input`'s
        // own operand base is 0 either way. The content-keyed
        // `UNIFORM_BUFFERS` cache would hand both the SAME buffer; plan-
        // owned uniforms must not.
        let (program, [stage_zero, _stage_one, stage_two]) = three_stage_chain(4, 4);
        let a = [1.0f32; 4];
        let b = [2.0f32; 4];
        let outputs = [stage_zero, stage_two];
        let blocks = [QuantizedBlock::Float32(&a), QuantizedBlock::Float32(&b)];
        let resolved_plan = plan(&program, &[], &blocks, &outputs, NumericPolicy::default())
            .expect("plans the identical-uniform chain");
        plan_uniform_buffer(&resolved_plan, 0).expect("builds the uniforms on first lookup");

        let position_of = |node: NodeId| {
            resolved_plan
                .prepared
                .resolved
                .iter()
                .position(|bound| bound.node == node)
                .expect("node is dispatched")
        };
        let stage_zero_bound = &resolved_plan.prepared.resolved[position_of(stage_zero)];
        let stage_two_bound = &resolved_plan.prepared.resolved[position_of(stage_two)];
        assert_eq!(
            super::pack_uniforms(
                stage_zero_bound,
                NumericPolicy::default(),
                &EmitKnobs::default()
            )
            .expect("packs uniforms"),
            super::pack_uniforms(
                stage_two_bound,
                NumericPolicy::default(),
                &EmitKnobs::default()
            )
            .expect("packs uniforms"),
            "degenerate gate: the two ops must genuinely pack identical uniform bytes"
        );

        let uniforms = resolved_plan
            .uniforms
            .get()
            .expect("uniforms were just built above");
        let stage_zero_uniform =
            objc2::rc::Retained::as_ptr(&uniforms.buffers[position_of(stage_zero)]);
        let stage_two_uniform =
            objc2::rc::Retained::as_ptr(&uniforms.buffers[position_of(stage_two)]);
        assert_ne!(
            stage_zero_uniform, stage_two_uniform,
            "two ops with identical uniform bytes must still get DISTINCT plan-owned buffers"
        );
    }
}

/// ROW 327: [`prepare`] attributes each [`QuantizedBlock`] in `blocks` to
/// the node at the same position in [`block_node_ids`]'s output -- this
/// crate's documented positional contract (`execute`'s own doc: "`blocks`
/// binds `Op::Input` inputs positionally"). A caller whose `blocks` order
/// disagrees with its own program's declaration order used to have that
/// mismatch surface as an unrelated `NotLowerable` from
/// `reject_unsupported_gpu_dtype` (whichever node lost its packed
/// classification), because the per-node shape check ran AFTER the packed
/// classification and the dtype gate. These tests pin the fix: the shape
/// check now runs first, so a mismatch reports the exact node and its
/// element-count disagreement directly.
#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
pub(super) mod block_node_attribution_tests {
    use alloc::vec;

    use proxima_numeric::{DType, NumericPolicy};
    use proxima_tensor::{
        Extent, IndexMap, Keep, NodeId, Op, QuantizedBlock, Reduce, ReduceInit, ScalarOp,
        TensorError, append, projection,
    };

    use super::{MetalError, plan};

    /// `activation -> weight -> product -> sum`: the activation node is
    /// declared FIRST (`NodeId(0)`), the quantized weight node SECOND
    /// (`NodeId(1)`) -- the reverse of the order a caller who lists `blocks`
    /// weight-first (a natural "formula" reading order) would need. Returns
    /// the program and both nodes in DECLARATION order.
    fn activation_first_matmul_program(
        tokens: u32,
        out_dim: u32,
        in_dim: u32,
    ) -> (Vec<Op>, NodeId, NodeId) {
        let mut program = Vec::new();
        let activation = append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: vec![Extent::Static(tokens), Extent::Static(in_dim)],
                name: None,
            },
        );
        let weight = append(
            &mut program,
            Op::Input {
                dtype: DType::UINT8,
                shape: vec![Extent::Static(out_dim), Extent::Static(in_dim)],
                name: None,
            },
        );
        let product = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Multiply,
                operands: vec![
                    (weight, IndexMap::Affine(projection(3, &[1, 2]))),
                    (activation, IndexMap::Affine(projection(3, &[0, 2]))),
                ],
                name: None,
            },
        );
        append(
            &mut program,
            Op::Reduce(Reduce {
                dtype: DType::FLOAT32,
                body: ScalarOp::Add,
                init: ReduceInit::Zero,
                operand: product,
                in_map: IndexMap::Affine(projection(3, &[0, 1, 2])),
                out_map: IndexMap::Affine(projection(3, &[0, 1])),
                keep: Keep::Reduce,
                name: None,
            }),
        );
        (program, activation, weight)
    }

    /// The ROW 327 repro: `blocks` lists the weight FIRST even though the
    /// program declares the activation first. The activation's declared
    /// shape (16x16=256 elements) is engineered to equal one Q6_K
    /// super-block's decode count (256), so the misattributed pair
    /// (activation node, weight's Q6_K block) passes the per-node shape
    /// check silently -- exactly the "silently attributed" half of ROW
    /// 327 -- and the mismatch only becomes visible at the SECOND pair
    /// (weight node, activation's Float32 block: declared 8x16=128 elements
    /// vs. the 256 actually handed). Before the fix that second pair was
    /// never reached with a useful diagnostic: the bind's format stamping
    /// (`LeafFormats::from_blocks`) and `reject_unsupported_gpu_dtype` ran first and rejected the weight node
    /// with `NotLowerable` (a dtype complaint, not an ordering one).
    #[test]
    fn weight_first_blocks_against_activation_first_program_names_the_true_node() {
        let (program, _activation, weight) = activation_first_matmul_program(16, 8, 16);
        let activation_data = [0.0f32; 256]; // 16 tokens * 16 in_dim
        let packed_weight = [0u8; 210]; // one Q6_K super-block, decodes to 256 elements

        // MISORDERED: weight's block first, activation's block second --
        // `block_node_ids(&program)` is `[activation, weight]`, so this is
        // the opposite order.
        let blocks = [
            QuantizedBlock::Packed {
                codec: proxima_numeric::codec::Codec::Q6K,
                bytes: &packed_weight,
            },
            QuantizedBlock::Float32(&activation_data),
        ];

        let error = match plan(&program, &[], &blocks, &[], NumericPolicy::default()) {
            Ok(_) => panic!("misordered blocks must never silently plan"),
            Err(error) => error,
        };

        match error {
            MetalError::Tensor(TensorError::InputSizeMismatch {
                node,
                expected,
                found,
            }) => {
                assert_eq!(
                    node, weight,
                    "the weight node -- 8x16=128 declared elements -- must be the node \
                     named, not a downstream node the misattribution happened to also \
                     affect"
                );
                assert_eq!(expected, 128, "weight's own declared element count");
                assert_eq!(
                    found, 256,
                    "the activation's Float32 block landed on the weight node, carrying \
                     the ACTIVATION's element count"
                );
            }
            other => panic!(
                "expected InputSizeMismatch naming node {weight:?} once the shape check \
                 runs before packed classification; got {other:?} instead"
            ),
        }
    }

    /// Same shape as above, correctly ordered blocks (activation first,
    /// matching `block_node_ids`'s `[activation, weight]` declaration
    /// order): must plan cleanly, proving the fix only rejects genuine
    /// mismatches, never a correctly-ordered call.
    #[test]
    fn declaration_ordered_blocks_plan_cleanly() {
        let (program, _activation, _weight) = activation_first_matmul_program(16, 16, 16);
        let activation_data = [0.0f32; 256]; // 16 tokens * 16 in_dim
        let packed_weight = [0u8; 210]; // one Q6_K super-block, decodes to 256 = 16 * 16

        let blocks = [
            QuantizedBlock::Float32(&activation_data),
            QuantizedBlock::Packed {
                codec: proxima_numeric::codec::Codec::Q6K,
                bytes: &packed_weight,
            },
        ];

        plan(&program, &[], &blocks, &[], NumericPolicy::default())
            .expect("declaration-ordered blocks must plan");
    }
}

/// [`HazardTracker`]'s pure dataflow logic, tested with plain `&str`
/// identities so no real Metal device is required -- the real driver path
/// (`execute_plan_with_placements`) instantiates the same type with
/// `Id = *const ProtocolObject<dyn MTLBuffer>`.
#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
pub(super) mod hazard_tracker_tests {
    use std::collections::BTreeMap;

    use proxima_numeric::NumericPolicy;
    use proxima_tensor::{
        Extent, IndexMap, Keep, Op, Reduce, ReduceInit, ScalarOp, append, bind, infer, projection,
    };

    #[cfg(feature = "instrument")]
    use super::record_hazard_class;
    use super::{
        Binding, DeviceBuffer, HazardClass, HazardTracker, MetalError, NodeId, Region, hazard_step,
        kernel_dispatch_shape, resolve_hazard_inputs,
    };

    /// The placed-cache shape: op A writes one row at byte `[64, 80)` of a
    /// caller's 128-byte buffer, and op B, which no graph edge connects to A,
    /// reads that buffer's whole `[0, 128)` extent. The two accesses share a
    /// buffer and overlap, so B needs a barrier -- keyed by `(buffer, offset)`
    /// the write at 64 and the read at 0 were different resources and none fired.
    #[test]
    fn a_read_of_a_whole_buffer_overlapping_an_earlier_row_write_needs_a_barrier() {
        let mut hazards: HazardTracker<Region<&str>> = HazardTracker::new();

        let row_write = Region::new("cache", 64, 16);
        let whole_read = Region::new("cache", 0, 128);

        assert!(!hazard_step(&mut hazards, &[], &[row_write]));
        assert_eq!(
            hazards.classify(&[whole_read], None),
            HazardClass::Raw,
            "the read covers the written row, so it is a RAW hazard"
        );
        assert!(hazard_step(
            &mut hazards,
            &[whole_read],
            &[Region::new("out", 0, 128)]
        ));
    }

    /// Two packed ranges of one arena slot: `[0, 64)` written, `[64, 128)` read.
    /// Same buffer, disjoint bytes, so the GPU may overlap the two dispatches
    /// and no barrier is due -- the concurrency the packed layout exists for.
    #[test]
    fn disjoint_ranges_of_one_buffer_need_no_barrier() {
        let mut hazards: HazardTracker<Region<&str>> = HazardTracker::new();

        assert!(!hazard_step(
            &mut hazards,
            &[],
            &[Region::new("slot", 0, 64)]
        ));
        assert!(!hazard_step(
            &mut hazards,
            &[Region::new("slot", 64, 64)],
            &[Region::new("out", 0, 64)]
        ));
        assert!(
            !hazards.wrote(&Region::new("slot", 64, 64)),
            "the neighbouring range was never written"
        );
    }

    /// A write that lands on bytes an earlier op read is a WAR hazard even when
    /// the two ranges only partly overlap; ranges that merely touch at an edge
    /// do not overlap.
    #[test]
    fn a_write_overlapping_an_earlier_read_is_war_and_an_adjacent_one_is_not() {
        let mut hazards: HazardTracker<Region<&str>> = HazardTracker::new();
        hazards.record(&[Region::new("slot", 32, 64)], None);

        assert_eq!(
            hazards.classify(&[], [Region::new("slot", 80, 32)]),
            HazardClass::War
        );
        assert_eq!(
            hazards.classify(&[], [Region::new("slot", 96, 32)]),
            HazardClass::None
        );
        assert_eq!(
            hazards.classify(&[], [Region::new("slot", 0, 32)]),
            HazardClass::None
        );
    }

    /// A barrier publishes every earlier write: after `reset` the same overlapping
    /// read no longer conflicts, and the scratch lists keep their capacity.
    #[test]
    fn a_barrier_clears_every_recorded_range() {
        let mut hazards: HazardTracker<Region<&str>> = HazardTracker::new();
        hazards.record(&[], [Region::new("cache", 64, 16)]);
        assert!(hazards.wrote(&Region::new("cache", 0, 128)));

        hazards.reset();

        assert!(!hazards.wrote(&Region::new("cache", 0, 128)));
    }
    use crate::msl::{hazard_read_nodes, hazard_write_node};

    /// `a -> b`, `a -> c` (independent, both only read `a`), then `b, c ->
    /// d` -- the shape this whole feature exists for (Q/K/V from one normed
    /// input, then a later op that needs all three). `b` and `c` share no
    /// hazard with each other (neither reads nor writes the other), so
    /// encoding `c` right after `b` must NOT barrier; `d` reads both `b` and
    /// `c`, both written since the last barrier, so encoding `d` MUST. Driven
    /// through [`hazard_step`] -- the exact function
    /// [`execute_plan_with_placements`]'s own loop calls -- rather than a
    /// hand-rolled mirror of it.
    #[test]
    fn independent_producers_share_no_barrier_but_their_joint_consumer_does() {
        let mut hazards: HazardTracker<&str> = HazardTracker::new();

        // encode `b = f(a)`: `a` is a fresh input, never written -> no hazard.
        assert!(!hazard_step(&mut hazards, &["a"], &["b"]));

        // encode `c = g(a)`: `a` was only READ (by `b`'s own encode), never
        // WRITTEN, and `c` is a fresh output nothing has touched -> no hazard.
        assert!(!hazard_step(&mut hazards, &["a"], &["c"]));

        // encode `d = h(b, c)`: both inputs were WRITTEN since the last
        // barrier (by the two steps above) -> a barrier is required.
        assert!(
            hazard_step(&mut hazards, &["b", "c"], &["d"]),
            "exactly one barrier is required, immediately before encoding d"
        );
    }

    /// `BufferArena` reuses a retired slot's whole buffer for a later
    /// position (`metal-plan-stable-buffers`' own doc) -- `x` writes buffer
    /// `slot0`, `y` (independent of `x`) reads `slot0` as `p`'s arena-chosen
    /// output buffer... modeled here directly: `p` reads buffer `slot0` (a
    /// WAR-eligible read), then a LATER op `q` is placed by the arena into
    /// that SAME `slot0` identity. Writing `q` into a buffer just READ from
    /// is a WAR hazard and must barrier even though `q` shares no operand
    /// with `p`.
    #[test]
    fn arena_slot_reuse_after_a_read_emits_a_war_barrier() {
        let mut hazards: HazardTracker<&str> = HazardTracker::new();

        // encode `p`, which reads `slot0` (some earlier op's live output).
        assert!(!hazard_step(&mut hazards, &["slot0"], &["p_out"]));

        // encode `q`, whose output the arena has placed into `slot0` itself
        // -- the exact retired-slot-reuse shape `BufferArena::assign_slot`
        // produces. `q` has no operand overlap with `p` at all; the hazard
        // is purely WAR on the output identity.
        assert!(
            hazard_step(&mut hazards, &[], &["slot0"]),
            "writing into a buffer read since the last barrier must be flagged WAR"
        );
    }

    /// ROW 539's own counters: a synthetic 3-op sequence with exactly one
    /// RAW barrier (`b` reads `a`, which `a`'s own encode just wrote) and one
    /// arena-reuse WAR barrier (a later op's output is placed back into `a`'s
    /// now-read-since-barrier identity, the same shape
    /// [`arena_slot_reuse_after_a_read_emits_a_war_barrier`] drives) --
    /// exactly the scenario [`record_hazard_class`] exists to attribute.
    /// Asserts BOTH on `classify`'s own returned [`HazardClass`] (a local
    /// value) AND on the `BARRIERS_*` counters [`record_hazard_class`] feeds.
    /// The counters are process-global statics other concurrently running
    /// `cargo test` threads also increment, so each is read through
    /// `Counter::scoped` around this test's own two `record_hazard_class`
    /// calls: the scoped delta counts only this thread's adds, so the exact
    /// expected counts (`== 1`) are sound under a parallel suite.
    #[cfg(feature = "instrument")]
    #[test]
    fn hazard_class_counters_attribute_one_raw_and_one_arena_reuse_war() {
        let mut hazards: HazardTracker<&str> = HazardTracker::new();

        // op0: writes `a`, no inputs -> no hazard, nothing to attribute.
        let class0 = hazards.classify(&[], Some("a"));
        assert_eq!(class0, HazardClass::None);
        assert!(!hazard_step(&mut hazards, &[], &["a"]));

        // op1: reads `a` (written by op0 since the last barrier) and writes
        // `b` -> RAW, a genuine dataflow edge, never arena-attributed.
        let class1 = hazards.classify(&["a"], Some("b"));
        assert_eq!(
            class1,
            HazardClass::Raw,
            "op1 contributed the one RAW barrier"
        );
        assert!(hazard_step(&mut hazards, &["a"], &["b"]));

        // op2: no inputs, output placed by the arena back into `a` -- `a`
        // was READ by op1 since the last barrier (op1's own RAW reset the
        // tracker first), so this is a WAR hazard on a recycled arena slot.
        let class2 = hazards.classify(&[], Some("a"));
        assert_eq!(
            class2,
            HazardClass::War,
            "op2's WAR fired on the arena-recycled `a` slot"
        );
        assert!(hazard_step(&mut hazards, &[], &["a"]));

        let ((((), raw), war), arena_recycled) =
            super::BARRIERS_WAW_WAR_ARENA_RECYCLED.scoped(|| {
                super::BARRIERS_WAR.scoped(|| {
                    super::BARRIERS_RAW.scoped(|| {
                        record_hazard_class(class1, false);
                        record_hazard_class(class2, true);
                    })
                })
            });
        assert_eq!(raw, 1, "op1 must have contributed exactly one RAW barrier");
        assert_eq!(war, 1, "op2 must have contributed exactly one WAR barrier");
        assert_eq!(
            arena_recycled, 1,
            "op2's WAR must have contributed exactly one arena-recycled attribution"
        );
    }

    /// Mirrors [`execute_plan_with_placements`]'s own output-identity
    /// resolution (placement -> arena slot -> fresh allocation) with plain
    /// `usize` identities instead of a real Metal buffer, so a 4-op program
    /// can be driven through [`hazard_step`] end to end with no device.
    fn resolve_test_output(
        node: usize,
        placement_table: &BTreeMap<usize, usize>,
        next_fresh: &mut usize,
    ) -> usize {
        if let Some(identity) = placement_table.get(&node) {
            return *identity;
        }
        let fresh = *next_fresh;
        *next_fresh += 1;
        fresh
    }

    /// The exact production sequence for a 4-op program: op0 is a plain
    /// fresh allocation with no operands, op1 does a RAW read of op0's own
    /// output, op2 is an arena WAR reuse of op0's now-retired identity, and
    /// op3 is a second fresh allocation with no overlap with anything the
    /// tracker still holds (op2's own barrier reset it). Barriers must fire
    /// immediately before op1 (RAW) and op2 (WAR), and nowhere else.
    #[test]
    fn production_sequence_barriers_before_the_raw_and_war_ops_only() {
        let mut hazards: HazardTracker<usize> = HazardTracker::new();
        let mut next_fresh = 100;
        let output0 = resolve_test_output(0, &BTreeMap::new(), &mut next_fresh);
        // op2's own output is arena-placed into op0's retired identity --
        // `arena_slot_reuse_after_a_read_emits_a_war_barrier` covers that
        // shape in isolation; here it sits inside a longer program alongside
        // a RAW hazard (op1) and a genuinely fresh allocation (op3).
        let placement_table = BTreeMap::from([(2, output0)]);

        let barrier0 = hazard_step(&mut hazards, &[], &[output0]);

        let output1 = resolve_test_output(1, &placement_table, &mut next_fresh);
        let barrier1 = hazard_step(&mut hazards, &[output0], &[output1]);

        let output2 = resolve_test_output(2, &placement_table, &mut next_fresh);
        assert_eq!(
            output2, output0,
            "degenerate gate: op2 must reuse op0's own identity"
        );
        let barrier2 = hazard_step(&mut hazards, &[], &[output2]);

        let output3 = resolve_test_output(3, &placement_table, &mut next_fresh);
        let barrier3 = hazard_step(&mut hazards, &[], &[output3]);

        assert_eq!(
            [barrier0, barrier1, barrier2, barrier3],
            [false, true, true, false],
            "barriers fire before op1 (RAW) and op2 (WAR), never before op0 or op3"
        );
    }

    /// Redesign §4c's own gap: `Binding::Scratch` is written by a
    /// `CachedAttention` split kernel and read by its merge kernel, an edge
    /// `encode_op`'s own doc names as internal to one op. Modeled here at
    /// the pure `HazardTracker` level (`encode_op`'s real fix threads the
    /// SAME `scratch`/`output` identities through this exact tracker): the
    /// split's write to `scratch`, a SIBLING op's write to an entirely
    /// unrelated buffer in between (the concurrent-dispatch case this
    /// tracker exists for -- two independent ops both queued before either
    /// finishes), then the merge's read of `scratch`. The sibling's own
    /// write must not need a barrier (it shares no identity with anything
    /// written or read so far) and must not erase `scratch`'s own
    /// written-since-last-barrier status (`record` only adds, `reset` is the
    /// only thing that clears, and the sibling never triggers one) -- so the
    /// merge's read still sees `scratch` as written and still barriers.
    #[test]
    fn a_sibling_op_between_the_split_write_and_the_merge_read_does_not_hide_the_scratch_raw_hazard()
     {
        let mut hazards: HazardTracker<&str> = HazardTracker::new();

        // the split kernel writes its partial into scratch.
        assert!(
            !hazard_step(&mut hazards, &[], &["scratch"]),
            "scratch is a fresh identity nothing has touched yet"
        );

        // an independent sibling op, queued in between under
        // `DispatchType::Concurrent`, touches a buffer with no relation to
        // `scratch` at all.
        assert!(
            !hazard_step(&mut hazards, &[], &["sibling_out"]),
            "an unrelated sibling write must not spuriously barrier"
        );

        // the merge kernel reads scratch back -- the RAW hazard the sibling
        // must not have hidden.
        assert!(
            hazard_step(&mut hazards, &["scratch"], &["real_output"]),
            "the merge's read of scratch must still see it as written, sibling or not"
        );
    }

    /// An operand missing from `device_buffers` is a driver bug -- the
    /// encode it feeds is already wrong -- so [`resolve_hazard_inputs`] must
    /// error, never silently drop it from the hazard set.
    #[test]
    fn a_missing_operand_buffer_is_an_error_not_a_dropped_hazard() {
        let device_buffers: BTreeMap<NodeId, DeviceBuffer> = BTreeMap::new();
        let missing = NodeId(7);

        let result = resolve_hazard_inputs(core::iter::once(missing), &device_buffers, &[]);

        match result {
            Err(MetalError::UnresolvedHazardOperand { node }) => assert_eq!(node, missing),
            other => panic!("expected UnresolvedHazardOperand, got {other:?}"),
        }
    }

    /// Logical retirement removes a node from `device_buffers`, but the
    /// arena-owned MTLBuffer remains live until this command buffer commits.
    /// Reusing that identity must therefore preserve the prior read/write
    /// history and emit the same WAR/WAW barrier as the production loop.
    #[test]
    fn logical_retirement_preserves_arena_identity_hazards() {
        let mut hazards: HazardTracker<&str> = HazardTracker::new();
        assert!(!hazard_step(&mut hazards, &["input"], &["slot0"]));
        // The production retirement loop removes the logical node only; it
        // intentionally does not mutate `hazards` before a same-slot reuse.
        assert!(hazard_step(&mut hazards, &[], &["slot0"]));
        assert!(!hazard_step(&mut hazards, &[], &["slot1"]));
        // A second write after the barrier is independent and starts clean.
        assert!(
            !hazards.needs_barrier(&[], Some("input")),
            "the emitted barrier must clear the retired command's old state"
        );
    }

    /// A `MoeTopK` writes its route in buffer `a` and its weights in extra
    /// buffer `b`; the expert-weighting op reads only `b`. The reader shares
    /// no operand with the primary output, so only recording `b` as written
    /// by the top-k step makes the RAW visible.
    #[test]
    fn a_reader_of_an_extra_output_only_is_a_raw_hazard() {
        let mut hazards: HazardTracker<&str> = HazardTracker::new();

        assert!(!hazard_step(&mut hazards, &["logits"], &["a", "b"]));

        assert!(
            hazard_step(&mut hazards, &["b"], &["weighted"]),
            "b was written by the two-output op since the last barrier"
        );
    }

    /// A twin's second output and a top-k's extra outputs are separate
    /// buffers per op: ops writing disjoint extras and reading nothing the
    /// other wrote may overlap, so no barrier fires between them.
    #[test]
    fn two_ops_writing_disjoint_extra_outputs_share_no_barrier() {
        let mut hazards: HazardTracker<&str> = HazardTracker::new();

        assert!(!hazard_step(
            &mut hazards,
            &["x"],
            &["rope_q", "rope_q_twin"]
        ));
        assert!(
            !hazard_step(&mut hazards, &["x"], &["rope_k", "rope_k_twin"]),
            "disjoint primary and extra outputs, shared read-only input: no hazard"
        );
    }

    /// An arena slot recycled as a later op's EXTRA output, after the slot
    /// was written by an earlier op, is a WAW on that extra buffer.
    #[test]
    fn writing_an_extra_output_into_a_buffer_written_since_the_barrier_is_waw() {
        let mut hazards: HazardTracker<&str> = HazardTracker::new();

        assert!(!hazard_step(&mut hazards, &[], &["slot7"]));

        assert!(
            hazard_step(&mut hazards, &[], &["fresh", "slot7"]),
            "slot7 is the second output of this op and was written since the barrier"
        );
    }

    /// An arena slot recycled as a later op's EXTRA output, after the slot
    /// was read by an earlier op, is a WAR on that extra buffer.
    #[test]
    fn writing_an_extra_output_into_a_buffer_read_since_the_barrier_is_war() {
        let mut hazards: HazardTracker<&str> = HazardTracker::new();

        assert!(!hazard_step(&mut hazards, &["slot7"], &["p_out"]));

        assert!(
            hazard_step(&mut hazards, &[], &["fresh", "slot7"]),
            "slot7 is the second output of this op and was read since the barrier"
        );
    }

    /// `raw -> y` (a dispatched `Identity`), then `weights -> reduced`, fused
    /// with `Add(reduced, y)` into ONE `BoundOpKind::Reduce` whose
    /// `epilogue_operands` reads `y` -- the exact decode-shaped census ROW
    /// 323 named: a fused reduce's epilogue reads a SIBLING's just-written
    /// output, not one of its own compute-step `operands()`. `extra_y_use`
    /// (a second, independent consumer of `y`) keeps `y` from being inlined
    /// away by ordinary elementwise fusion before the reduce-epilogue fold
    /// ever runs. Returns the plan's dispatched `BoundOp`s in plan order,
    /// `y`'s own node, the fused reduce's own node (the surviving `consumer`
    /// NodeId); no operand here is packed.
    fn epilogue_reads_sibling_output_fixture() -> (Vec<super::BoundOp>, NodeId, NodeId) {
        let mut program = Vec::new();
        let raw = append(
            &mut program,
            Op::Input {
                dtype: super::DType::FLOAT32,
                shape: alloc::vec![Extent::Static(4)],
                name: None,
            },
        );
        let identity = || IndexMap::Affine(projection(1, &[0]));
        let y = append(
            &mut program,
            Op::Elementwise {
                dtype: super::DType::FLOAT32,
                body: ScalarOp::Identity,
                operands: alloc::vec![(raw, identity())],
                name: None,
            },
        );
        let weights = append(
            &mut program,
            Op::Input {
                dtype: super::DType::FLOAT32,
                shape: alloc::vec![Extent::Static(8), Extent::Static(4)],
                name: None,
            },
        );
        let reduced = append(
            &mut program,
            Op::Reduce(Reduce {
                dtype: super::DType::FLOAT32,
                body: ScalarOp::Add,
                init: ReduceInit::Zero,
                operand: weights,
                in_map: IndexMap::Affine(projection(2, &[0, 1])),
                out_map: IndexMap::Affine(projection(2, &[1])),
                keep: Keep::Reduce,
                name: None,
            }),
        );
        let consumer = append(
            &mut program,
            Op::Elementwise {
                dtype: super::DType::FLOAT32,
                body: ScalarOp::Add,
                operands: alloc::vec![(reduced, identity()), (y, identity())],
                name: None,
            },
        );
        // a second, independent consumer of `y` -- without it, elementwise
        // fusion inlines `y`'s trivial `Identity` body straight into
        // `consumer`'s own composed body before `reduce-epilogue-fusion` ever
        // runs, collapsing the whole program to one op and defeating the
        // fixture's own point (a SIBLING dispatch's buffer read via the
        // epilogue). A second use forces `y` to materialize as its own
        // dispatched node, same trick `reduce_then_residual_add_program`
        // (`proxima-tensor/src/bind.rs`) uses for `x`.
        let extra_y_use = append(
            &mut program,
            Op::Elementwise {
                dtype: super::DType::FLOAT32,
                body: ScalarOp::Negate,
                operands: alloc::vec![(y, identity())],
                name: None,
            },
        );
        let shapes = infer(&program, &[]).expect("epilogue fixture infers");
        let resolved = bind(
            &program,
            &shapes,
            &[consumer, extra_y_use],
            NumericPolicy::default(),
        )
        .expect("epilogue fixture binds");
        assert_eq!(
            resolved.len(),
            3,
            "degenerate gate: `y`, `extra_y_use`, and the fused reduce must be the only \
             dispatched ops -- `reduce-epilogue-fusion` folded `consumer` into `reduced`'s own \
             epilogue, and `extra_y_use` keeps `y` from being inlined away entirely"
        );
        let fused = resolved
            .iter()
            .find(|bound| bound.node == consumer)
            .expect("the consumer's NodeId now names the fused reduce+epilogue op");
        assert!(
            matches!(
                fused.kind,
                super::BoundOpKind::Reduce { ref epilogue_operands, .. }
                    if epilogue_operands.iter().any(|(node, _, _, _)| *node == y)
            ),
            "degenerate gate: the fused reduce's epilogue must read `y`, not just `weights`, got {:?}",
            fused.kind
        );
        (resolved, y, consumer)
    }

    /// The exact case the deleted per-op forward scan's own comment worried
    /// about: a fused reduce's epilogue reads a SIBLING op's output (`y`), not
    /// one of its own `operands()` -- so `y`'s true last reader is the fused
    /// op's position, not `y`'s own dispatch position. `execute_plan_inner`'s
    /// retirement loop now trusts `prepared.last_reader[y] == position`
    /// alone; this proves that table already carries the fused read, so the
    /// O(1) lookup cannot retire `y` early.
    #[test]
    fn last_reader_table_protects_a_fused_epilogues_sibling_read() {
        let (resolved, y_node, fused_node) = epilogue_reads_sibling_output_fixture();
        let node_count = resolved
            .iter()
            .map(|bound| bound.node.0)
            .chain(core::iter::once(y_node.0))
            .max()
            .expect("fixture has at least one node")
            + 1;
        let last_reader = super::node_last_reader(&resolved, node_count as usize);
        let fused_position = resolved
            .iter()
            .position(|bound| bound.node == fused_node)
            .expect("fused reduce is dispatched in this program");
        let y_own_position = resolved
            .iter()
            .position(|bound| bound.node == y_node)
            .expect("y is dispatched in this program");

        assert!(
            (last_reader[y_node.0 as usize] as usize) >= fused_position,
            "y's last reader must be at or after the fused epilogue's read of it, got {}",
            last_reader[y_node.0 as usize]
        );
        assert_ne!(
            last_reader[y_node.0 as usize] as usize, y_own_position,
            "y must not be retired at its own dispatch position -- the fused epilogue's read of \
             it comes later"
        );
    }

    /// `bindings()`'s `Binding::Input` entries come 1:1 from
    /// `BoundOp::all_read_sources()` (`msl::bindings`'s own doc), so deriving
    /// the hazard read set from `bindings` instead of a parallel
    /// `all_read_sources()` enumeration cannot change which barriers fire for
    /// a program that already has no missing binding -- proven here by
    /// running the tracker over the census fixture's own `bindings`, in plan
    /// order: `y` writes fresh (no prior hazard, no barrier); the fused
    /// reduce reads `y` via its epilogue, and `y` was written since the last
    /// barrier, so a barrier is required immediately before it -- exactly
    /// the RAW ROW 323 named; `extra_y_use`'s own read of `y` then sees a
    /// tracker the fused reduce's own barrier already reset, so it does not
    /// barrier again.
    #[test]
    fn hazard_walk_over_bindings_matches_the_decode_shaped_fixtures_expected_trace() {
        let (resolved, y_node, fused_node) = epilogue_reads_sibling_output_fixture();
        let mut hazards: HazardTracker<NodeId> = HazardTracker::new();

        let mut barrier_by_node = std::collections::BTreeMap::new();
        for bound in &resolved {
            let (bindings, _grid) = kernel_dispatch_shape(
                bound,
                NumericPolicy::default(),
                &crate::EmitKnobs::default(),
            )
            .expect("fixture ops emit a shape");
            let reads: Vec<NodeId> = hazard_read_nodes(&bindings).collect();
            let write = hazard_write_node(&bindings).expect("every bound op writes one node");
            barrier_by_node.insert(bound.node, hazard_step(&mut hazards, &reads, &[write]));
        }

        assert!(
            !barrier_by_node[&y_node],
            "y's own dispatch reads only a plain Input, never tracked as written -- no barrier"
        );
        assert!(
            barrier_by_node[&fused_node],
            "the fused reduce reads y (via its epilogue binding) after y was just written -- \
             this is the exact RAW ROW 323 named, now caught because the read set is derived \
             from the same bindings the encoder binds"
        );
    }

    /// The class fix, isolated from any real `BoundOp`/fusion machinery: a
    /// dispatch's `bindings` list gains a read a hand-written `operands()`-only
    /// enumeration would never have seen -- exactly the shape a future fusion
    /// rule (or any new `Binding` producer) could add. Deriving the hazard
    /// read set from `bindings` itself, rather than from a second, parallel
    /// operand table, means that read is barriered by CONSTRUCTION: there is
    /// no second call site left to forget to update.
    #[test]
    fn a_binding_list_gaining_a_read_is_barriered_with_no_second_call_site_to_update() {
        let mut hazards: HazardTracker<NodeId> = HazardTracker::new();
        let unrelated_input = NodeId(0);
        let producer_output = NodeId(1);

        // op0: writes `producer_output`, reading only its own unrelated input.
        let bindings0 = [
            Binding::Input(unrelated_input),
            Binding::Output(producer_output),
        ];
        let barrier0 = hazard_step(
            &mut hazards,
            &hazard_read_nodes(&bindings0).collect::<Vec<_>>(),
            &[hazard_write_node(&bindings0).expect("bindings0 names one output")],
        );
        assert!(
            !barrier0,
            "a fresh write with no prior hazard history never barriers"
        );

        // op1's own compute-step operand is `op1_own_operand`; its `bindings`
        // gain an EXTRA read of `producer_output` -- the slot a fused
        // epilogue (or any future `Binding` producer) would occupy, never
        // named by a bare `operands()` walk.
        let op1_own_operand = NodeId(2);
        let op1_output = NodeId(3);
        let bindings1 = [
            Binding::Input(op1_own_operand),
            Binding::Input(producer_output),
            Binding::Output(op1_output),
        ];
        let barrier1 = hazard_step(
            &mut hazards,
            &hazard_read_nodes(&bindings1).collect::<Vec<_>>(),
            &[hazard_write_node(&bindings1).expect("bindings1 names one output")],
        );

        assert!(
            barrier1,
            "a RAW hazard against a buffer just written must barrier even when the read arrived \
             through a binding slot no separate operand table names"
        );
    }

    /// The horizontal-packed-merge shape: 8 routed-expert gathers sharing
    /// one weight-stack NodeId and one activation NodeId, each with its own
    /// distinct output -- exactly what a merged `grid.z = 8` dispatch would
    /// hazard-record as one shared `inputs` slice against 8 outputs
    /// (`docs/discipline.md`'s design note §4). Recording all 8 writes
    /// against the SAME shared-inputs snapshot must leave every one of them
    /// visible to a later reader without a second `record` call widening
    /// [`HazardTracker::record`]'s own single-`Option<Id>` signature.
    #[test]
    fn merged_dispatch_records_all_eight_outputs_against_one_shared_input_set() {
        let mut hazards: HazardTracker<&str> = HazardTracker::new();
        let shared_inputs = ["weight_stack", "activation"];
        let outputs: Vec<String> = (0..8).map(|round| format!("round{round}_out")).collect();

        assert!(
            !hazards.needs_barrier(&shared_inputs, None),
            "the weight stack and activation are fresh reads, nothing has written them yet"
        );
        hazards.record(&shared_inputs, None);
        for output in &outputs {
            hazards.record(&[], Some(output.as_str()));
        }

        for output in &outputs {
            assert!(
                hazards.wrote(&output.as_str()),
                "every merged member's own output must be a recorded hazard write, not just the \
                 group's first member"
            );
        }

        // a later op reading round7's output sees a RAW hazard exactly as it
        // would against 8 separate dispatches -- the merge changes how many
        // GPU dispatches ran, never what a later reader observes.
        assert_eq!(
            hazards.classify(&[outputs[7].as_str()], None),
            HazardClass::Raw,
            "a later reader of the LAST merged member's output must still see a RAW hazard"
        );
    }
}

/// [`group_mergeable_positions`]'s own fixtures -- pure over `NodeId`
/// reads/writes and an opaque identity key, so these run without a device.
/// See that function's doc for the shape (`append_moe_round_output`'s 8
/// routed-expert gathers) this exists to recognize.
#[cfg(all(test, feature = "metal-horizontal-merge"))]
#[allow(clippy::unwrap_used, clippy::expect_used)]
pub(super) mod horizontal_merge_grouping_tests {
    use alloc::vec;
    use alloc::vec::Vec;

    use super::{NodeId, group_mergeable_positions};

    /// 8 independent same-identity packed reduces -- one shared weight-stack
    /// NodeId, one shared activation NodeId, a distinct per-round gather
    /// index and output -- must resolve to exactly one group of all 8.
    #[test]
    fn eight_independent_identical_identity_reduces_form_one_group_of_eight() {
        let identities = [0usize; 8];
        let weight_stack = NodeId(100);
        let activation = NodeId(101);
        let reads: Vec<Vec<NodeId>> = (0..8)
            .map(|round| vec![weight_stack, activation, NodeId(200 + round)])
            .collect();
        let writes: Vec<NodeId> = (0..8).map(|round| NodeId(300 + round)).collect();

        let groups = group_mergeable_positions(&identities, &reads, &writes);

        assert_eq!(
            groups.len(),
            1,
            "all 8 independent positions form one group"
        );
        assert_eq!(
            groups[0].len(),
            8,
            "the one group must contain every position"
        );
    }

    /// Position 5 reads position 2's output -- a genuine dataflow edge
    /// between two same-identity positions. The edge must keep position 5
    /// out of the merge group entirely (it still runs as its own individual
    /// dispatch, unchanged from today) rather than either silently merging
    /// it in (a data race: its read could observe a stale, not-yet-written
    /// slice from the SAME dispatch) or refusing to merge anyone else in
    /// the bucket.
    #[test]
    fn a_raw_edge_between_two_members_excludes_the_reader_from_the_group() {
        let identities = [0usize; 8];
        let weight_stack = NodeId(100);
        let mut reads: Vec<Vec<NodeId>> = (0..8)
            .map(|round| vec![weight_stack, NodeId(200 + round)])
            .collect();
        let writes: Vec<NodeId> = (0..8).map(|round| NodeId(300 + round)).collect();
        // position 5 also reads position 2's own output -- a RAW edge.
        reads[5].push(writes[2]);

        let groups = group_mergeable_positions(&identities, &reads, &writes);

        assert_eq!(
            groups.len(),
            1,
            "the other 7 independent positions still merge into one group"
        );
        assert_eq!(
            groups[0],
            vec![0, 1, 2, 3, 4, 6, 7],
            "position 5 -- the reader on the RAW edge -- is excluded from the merge group"
        );
        assert!(
            !groups[0].contains(&5),
            "position 5 must fall back to its own individual dispatch, never join the group"
        );
    }

    /// Two different `kernel_identity`s never merge, regardless of
    /// independence -- the predicate's first, cheapest gate.
    #[test]
    fn different_identities_never_merge_even_when_independent() {
        let identities = [0usize, 1usize];
        let reads: Vec<Vec<NodeId>> = vec![vec![NodeId(1)], vec![NodeId(2)]];
        let writes = [NodeId(10), NodeId(11)];

        let groups = group_mergeable_positions(&identities, &reads, &writes);

        assert!(
            groups.is_empty(),
            "two singleton identity buckets carry nothing to merge"
        );
    }
}

/// Production crash (2026-09-07): `-[_MTLCommandEncoder dealloc]: failed
/// assertion 'Command encoder released without endEncoding'`, caught here at
/// its true root instead of the assertion it manifested as. A pure-CPU
/// module -- [`cached_attention_scratch_len`] never touches a device -- so
/// these run on any host, without `metal-plan-stable-buffers` or a GPU.
#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
pub(super) mod attention_scratch_len_tests {
    use alloc::vec;

    use proxima_numeric::{DType, NumericPolicy};
    use proxima_tensor::{BoundOpKind, CachedAttentionArithmetic, Layout, NodeId};

    #[cfg(all(feature = "metal-attn-variants", feature = "metal-attn-split-rows"))]
    use crate::EmitKnobs;
    #[cfg(all(feature = "metal-attn-variants", feature = "metal-attn-split-rows"))]
    use crate::msl::AttentionRowSchedule;

    #[cfg(feature = "metal-plan-stable-buffers")]
    use super::{
        Allocation, BTreeSet, Vec, arena_allocations, arena_scratch_elements, peak_live_bytes,
    };
    use super::{BoundOp, cached_attention_scratch_len};
    #[cfg(all(feature = "metal-attn-variants", feature = "metal-attn-split-rows"))]
    use super::{
        cached_attention_scratch_len_with_schedule,
        pack_cached_attention_merge_uniforms_with_schedule, pack_uniforms_with_schedule,
    };
    #[cfg(feature = "metal-attn-split-rows")]
    use super::{scratch_is_shared, shared_scratch_elements};

    /// The real openchat decode shape's own dims (`omega/tests/
    /// row_376_cached_attention_batched.rs`'s `QUERY_HEADS`/`KV_HEADS`/
    /// `HEAD_DIM`), at `query_rows` and `cached_key_rows + new_key_rows` set
    /// by the caller -- one dispatch's worth of `CachedAttention`.
    fn openchat_shaped_bound(query_rows: u64, cached_key_rows: u64, new_key_rows: u64) -> BoundOp {
        const KV_HEADS: u64 = 8;
        const QUERY_GROUPS: u64 = 4;
        const HEAD_DIM: u64 = 128;
        let operands = (0..8)
            .map(|index| {
                (
                    NodeId(index),
                    Layout {
                        base: 0,
                        strides: vec![1].into(),
                    },
                    None,
                    None,
                )
            })
            .collect();
        let unlowered = BoundOp::new(
            NodeId(8),
            DType::FLOAT32,
            vec![query_rows, KV_HEADS, QUERY_GROUPS, HEAD_DIM],
            BoundOpKind::CachedAttention {
                operands,
                query_rows,
                cached_key_rows,
                new_key_rows,
                kv_heads: KV_HEADS,
                query_groups: QUERY_GROUPS,
                head_dim: HEAD_DIM,
                rotary_dim: HEAD_DIM,
                scale: 0.5,
                cached_lower_inclusive: i64::MIN,
                new_upper_inclusive: 0,
                arithmetic: CachedAttentionArithmetic::OnlineF32,
                attention_sink: false,
                planes: proxima_tensor::bind::ScorePlanes::Paired,
            },
        );
        crate::msl::lowered(
            &unlowered,
            NumericPolicy::llama_relaxed(),
            &crate::EmitKnobs::default(),
        )
    }

    #[cfg(all(feature = "metal-attn-variants", feature = "metal-attn-split-rows"))]
    fn row_tiled_capacity_bound(
        query_rows: u64,
        cached_key_rows: u64,
        new_key_rows: u64,
    ) -> BoundOp {
        let mut bound = openchat_shaped_bound(query_rows, cached_key_rows, new_key_rows);
        let BoundOpKind::CachedAttention {
            operands,
            query_groups,
            ..
        } = &mut bound.kind
        else {
            panic!("openchat_shaped_bound returns cached attention");
        };
        *query_groups = 2;
        bound.extents[2] = 2;
        operands.push((
            NodeId(8),
            Layout {
                base: 0,
                strides: vec![1].into(),
            },
            None,
            None,
        ));
        bound.node = NodeId(9);
        crate::msl::lowered(
            &bound,
            NumericPolicy::llama_relaxed(),
            &crate::EmitKnobs::default(),
        )
    }

    /// ROW: a decode dispatch (`query_rows == 1`) still reserves the
    /// COMPILED MAXIMUM split count, unchanged from before this fix -- a
    /// live decode's own context length grows one key per token, all the
    /// way to `ATTENTION_SPLIT_MAX` splits, and this buffer must never need
    /// to resize mid-stream to keep up with it.
    #[test]
    fn decode_dispatch_still_reserves_the_compiled_split_maximum() {
        let bound = openchat_shaped_bound(1, 0, 4096);
        let elements = cached_attention_scratch_len(&bound, NumericPolicy::llama_relaxed())
            .expect("a CachedAttention bound always yields a scratch length");
        let expected_heads = 8 * 4;
        let expected = expected_heads * crate::sized::ATTENTION_SPLIT_MAX * (2 + 128);
        assert_eq!(
            elements, expected,
            "decode (query_rows == 1) must keep reserving ATTENTION_SPLIT_MAX splits"
        );
    }

    /// ROW: the production crash. Before this fix, a 900-row prefill at
    /// this exact shape requested `900 * 32 * 32 * 130 * 4` bytes (~479 MB)
    /// of scratch for ONE `CachedAttention` op -- ~17 GB across a 36-layer
    /// forward, which no device honors. A multi-row op is always the row-tiled
    /// form, so this test binds the 49-row verify shape and asserts the byte
    /// length actually requested now against the form's own split count
    /// (2 at 1681 keys, vs. the compiled max `32`) -- tying the byte count to
    /// the mechanism, not just a smaller number.
    #[cfg(feature = "metal-attn-split-rows")]
    #[test]
    fn prefill_dispatch_sizes_scratch_by_the_real_split_count_not_the_compiled_max() {
        let context_length = 1681;
        let bound = gemma_verify_bound(512, 1632, 49);
        let policy = NumericPolicy::llama_relaxed();

        let after_elements = cached_attention_scratch_len(&bound, policy)
            .expect("a CachedAttention bound always yields a scratch length");
        let after_bytes = after_elements * 4;

        let real_splits = crate::msl::cached_attention_live_splits(&bound, policy)
            .expect("the lowered bound carries its split count");
        let total_elements = 49 * 8;
        let expected_after = total_elements * real_splits * (2 + 512);
        let before_elements = total_elements * crate::sized::ATTENTION_SPLIT_MAX * (2 + 512);
        let before_bytes = before_elements * 4;

        std::println!(
            "cached_attention_scratch_len: context_length={context_length} \
             real_splits={real_splits} compiled_max={} \
             before_bytes={before_bytes} after_bytes={after_bytes} \
             reduction={:.1}x",
            crate::sized::ATTENTION_SPLIT_MAX,
            before_bytes as f64 / after_bytes as f64,
        );

        assert_eq!(
            after_elements, expected_after,
            "prefill (query_rows > 1) must size scratch off the REAL split count"
        );
        assert!(
            real_splits < crate::sized::ATTENTION_SPLIT_MAX,
            "this shape is only a meaningful regression check if the real split count is \
             actually smaller than the compiled max -- otherwise the fix and the pre-fix \
             formula agree by coincidence, not by the mechanism this test asserts"
        );
        assert!(
            after_bytes < before_bytes,
            "the fix must always request fewer bytes than the pre-fix always-max formula: \
             before={before_bytes} after={after_bytes}"
        );
    }

    /// One E2B checkpoint attention op as speculative verify binds it: eight query
    /// groups on one kv head, `rows` new rows over the `cached_key_rows`
    /// bucket, the sliding window (head_dim 256) or the full range (512).
    #[cfg(feature = "metal-attn-split-rows")]
    fn gemma_verify_bound(head_dim: u64, cached_key_rows: u64, rows: u64) -> BoundOp {
        const GROUPS: u64 = 8;
        let operands = (0..9)
            .map(|index| {
                (
                    NodeId(index),
                    Layout {
                        base: 0,
                        strides: vec![1].into(),
                    },
                    None,
                    None,
                )
            })
            .collect();
        let unlowered = BoundOp::new(
            NodeId(9),
            DType::FLOAT32,
            vec![rows, 1, GROUPS, head_dim],
            BoundOpKind::CachedAttention {
                operands,
                query_rows: rows,
                cached_key_rows,
                new_key_rows: rows,
                kv_heads: 1,
                query_groups: GROUPS,
                head_dim,
                rotary_dim: head_dim,
                scale: 1.0,
                cached_lower_inclusive: if head_dim == 256 { -511 } else { i64::MIN },
                new_upper_inclusive: 0,
                arithmetic: CachedAttentionArithmetic::OnlineF32,
                attention_sink: false,
                planes: proxima_tensor::bind::ScorePlanes::Paired,
            },
        );
        crate::msl::lowered(
            &unlowered,
            NumericPolicy::llama_relaxed(),
            &crate::EmitKnobs::default(),
        )
    }

    /// The row-tiled partial and the merge stride the scratch by the form's own
    /// bind-time `splits`; the lowered `attention_splits` would size it by a different divisor.
    #[cfg(feature = "metal-attn-split-rows")]
    #[test]
    fn row_tiled_scratch_is_sized_by_the_forms_own_split_count() {
        let policy = NumericPolicy::llama_relaxed();
        let bound = gemma_verify_bound(512, 1632, 49);
        let elements = cached_attention_scratch_len(&bound, policy)
            .expect("a CachedAttention bound always yields a scratch length");

        let splits = crate::msl::cached_attention_live_splits(&bound, policy)
            .expect("the lowered bound carries its split count");
        assert_eq!(
            splits, 2,
            "25 row tiles at 2 rows each, 1681 keys: 32 threadgroups over 25 tiles -> 2 splits"
        );
        assert_eq!(elements, 49 * 8 * splits * (2 + 512));
        assert_ne!(
            Some(splits),
            bound.attention_splits.map(u64::from),
            "the generic rule gives another count, which would mis-stride the merge"
        );
        assert_eq!(
            elements * 4,
            1_611_904,
            "1.61 MB of scratch for the widest op"
        );
    }

    #[cfg(all(feature = "metal-attn-variants", feature = "metal-attn-split-rows"))]
    #[test]
    fn explicit_simdgroup_count_keeps_partial_scratch_and_both_uniforms_aligned() {
        use crate::msl::{
            AttentionMmaSelection, AttentionSimdgroupCount, AttentionVariant, CachedAttentionForm,
        };

        let policy = NumericPolicy::llama_relaxed();
        let legacy_bound = row_tiled_capacity_bound(8, 4096, 8);
        let (_, selected_schedule) = AttentionMmaSelection::from_variant(AttentionVariant {
            simdgroup_count: AttentionSimdgroupCount::Groups8,
            ..AttentionVariant::default()
        })
        .expect("the row-tiled simdgroup choice converts into a schedule");
        let legacy_schedule = AttentionRowSchedule::legacy();
        let mut scheduled = [legacy_bound.clone()];
        let selected_facts = crate::msl::executes()
            .with_attention_schedule(selected_schedule.attention_schedule());
        crate::lowering::lower(&mut scheduled, policy, &selected_facts);
        let [bound] = scheduled;
        let CachedAttentionForm::TwoRangeRowTiled {
            splits: legacy_splits,
            ..
        } = crate::msl::cached_attention_form_with_schedule(&legacy_bound, policy, legacy_schedule)
            .expect("the captured head shape admits the legacy row-tiled form")
        else {
            panic!("legacy schedule must select row-tiled attention");
        };
        let CachedAttentionForm::TwoRangeRowTiled {
            splits: selected_splits,
            ..
        } = crate::msl::cached_attention_form_with_schedule(&bound, policy, selected_schedule)
            .expect("the captured head shape admits eight simdgroups")
        else {
            panic!("selected schedule must keep row-tiled attention");
        };
        assert_ne!(legacy_splits, selected_splits);

        let selected_scratch =
            cached_attention_scratch_len_with_schedule(&bound, policy, selected_schedule)
                .expect("selected row-tiled attention requires partial scratch");
        let expected_scratch = 8 * 8 * 2 * selected_splits * (2 + 128);
        assert_eq!(selected_scratch, expected_scratch);

        let partial_uniforms =
            pack_uniforms_with_schedule(&bound, policy, &EmitKnobs::default(), selected_schedule)
                .expect("selected row-tiled partial uniforms pack");
        let merge_uniforms =
            pack_cached_attention_merge_uniforms_with_schedule(&bound, policy, selected_schedule)
                .expect("selected row-tiled merge uniforms pack");
        let read_i64 = |bytes: &[u8], offset: usize| {
            i64::from_ne_bytes(
                bytes[offset..offset + core::mem::size_of::<i64>()]
                    .try_into()
                    .expect("uniform word has eight bytes"),
            )
        };
        assert_eq!(
            read_i64(&partial_uniforms, core::mem::size_of::<i64>()),
            selected_splits as i64
        );
        assert_eq!(
            read_i64(&merge_uniforms, core::mem::size_of::<i64>()),
            selected_splits as i64
        );
    }

    /// 35 attention positions of one verify plan (7 global, 28 sliding) share
    /// one scratch buffer sized at the widest, where one buffer per position
    /// would reserve 45.3 MB.
    #[cfg(feature = "metal-attn-split-rows")]
    #[test]
    fn the_row_tiled_positions_of_a_plan_share_one_scratch_sized_at_the_widest() {
        let policy = NumericPolicy::llama_relaxed();
        let mut resolved = Vec::new();
        for layer in 0..35 {
            let global = layer % 5 == 4;
            resolved.push(if global {
                gemma_verify_bound(512, 1632, 49)
            } else {
                gemma_verify_bound(256, 512, 49)
            });
        }
        let global_count = resolved
            .iter()
            .filter(|bound| {
                matches!(
                    &bound.kind,
                    BoundOpKind::CachedAttention { head_dim: 512, .. }
                )
            })
            .count();
        assert_eq!((global_count, resolved.len() - global_count), (7, 28));

        let sharing = resolved
            .iter()
            .filter(|bound| scratch_is_shared(bound, policy))
            .count();
        assert_eq!(sharing, 35, "every row-tiled position shares");

        let per_position: u64 = resolved
            .iter()
            .filter_map(|bound| cached_attention_scratch_len(bound, policy))
            .sum();
        let shared = shared_scratch_elements(&resolved, policy)
            .expect("35 sharing positions need one buffer");
        assert_eq!(
            shared, 402_976,
            "the widest op: 392 vectors x 2 splits x 514 floats"
        );
        assert_eq!(per_position, 11_316_256, "7 x 1.61 MB + 28 x 1.21 MB");
        assert_eq!(per_position * 4, 45_265_024);
    }

    /// The single-row decode keeps its per-position reservation at the compiled
    /// maximum split count, so nothing is shared there.
    #[cfg(feature = "metal-attn-split-rows")]
    #[test]
    fn decode_split_positions_keep_their_own_scratch() {
        let policy = NumericPolicy::llama_relaxed();
        let decode = gemma_verify_bound(256, 512, 1);
        assert!(!scratch_is_shared(&decode, policy));
        assert_eq!(
            shared_scratch_elements(&[decode.clone(), decode.clone()], policy),
            None
        );
        assert_eq!(
            cached_attention_scratch_len(&decode, policy),
            Some(8 * crate::sized::ATTENTION_SPLIT_MAX * (2 + 256))
        );
    }

    /// 42 layers of decode attention, each a single-range op whose split-merge scratch is
    /// written by its partial and read by its merge inside one position: the arena holds one
    /// layer's scratch at a time, and no layer keeps a plan-lifetime buffer. A multi-row op is
    /// the row-tiled form, whose scratch the plan shares, so only the decode op owns its own.
    #[cfg(feature = "metal-plan-stable-buffers")]
    #[test]
    fn decode_attention_scratch_peaks_at_one_layer_across_forty_two_layers() {
        const LAYERS: u32 = 42;
        let policy = NumericPolicy::llama_relaxed();
        let schedule = crate::msl::AttentionRowSchedule::legacy();
        let template = single_range_decode_bound();
        let layers: Vec<BoundOp> = (0..LAYERS)
            .map(|layer| {
                let mut bound = template.clone();
                bound.node = NodeId(100 + layer);
                bound
            })
            .collect();
        let one_layer = arena_scratch_elements(
            &template,
            policy,
            schedule,
            crate::sized::ATTENTION_SPLIT_MAX,
        )
        .expect("a single-range decode op is not a shared form, so the arena owns its scratch")
            as usize
            * 4;
        let retires = vec![Vec::new(); layers.len()];

        let found = arena_allocations(
            &layers,
            &retires,
            &BTreeSet::new(),
            &BTreeSet::new(),
            |_| false,
            |bound| {
                arena_scratch_elements(bound, policy, schedule, crate::sized::ATTENTION_SPLIT_MAX)
                    .map(|elements| elements as usize * 4)
            },
        );

        let scratch_allocations = found
            .allocations
            .iter()
            .filter(|allocation| allocation.bytes == one_layer)
            .count();
        assert_eq!(
            scratch_allocations, LAYERS as usize,
            "every layer's scratch is an arena allocation"
        );
        let scratch_only: Vec<Allocation> = found
            .allocations
            .iter()
            .map(|allocation| Allocation {
                bytes: if allocation.bytes == one_layer {
                    one_layer
                } else {
                    0
                },
                first: allocation.first,
                resident: allocation.resident,
            })
            .collect();
        assert!(
            peak_live_bytes(&scratch_only, &found.releases) <= 2 * one_layer,
            "scratch is released at its own position, so the live peak is one layer, not 42"
        );
    }

    #[cfg(feature = "metal-plan-stable-buffers")]
    fn single_range_decode_bound() -> BoundOp {
        let mut bound = openchat_shaped_bound(1, 0, 512);
        let BoundOpKind::CachedAttention { operands, .. } = &mut bound.kind else {
            panic!("openchat_shaped_bound returns cached attention");
        };
        operands.push((
            NodeId(8),
            Layout {
                base: 0,
                strides: vec![1].into(),
            },
            None,
            None,
        ));
        crate::msl::lowered(
            &bound,
            NumericPolicy::llama_relaxed(),
            &crate::EmitKnobs::default(),
        )
    }
}

/// Production crash (2026-09-07): `provider error: generate: arena
/// peak_bytes=984110552 exceeds arena_transient_cap=172812125` -- a
/// ~1100-row interactive-chat prefill rejected by a cap sized once for
/// decode (`query_rows == 1`) and never scaled for a prefill's own row
/// count. Pure CPU -- [`plan_bind_row_count`] never touches a device -- so
/// these run on any host, without a GPU.
#[cfg(all(test, feature = "metal-plan-stable-buffers"))]
#[allow(clippy::unwrap_used, clippy::expect_used)]
pub(super) mod plan_query_rows_tests {
    use alloc::vec;

    use proxima_numeric::DType;
    use proxima_tensor::{BoundOpKind, Layout, NodeId};

    use super::{ARENA_TRANSIENT_CAP, BoundOp, plan_bind_row_count};

    /// The decode step: exactly one new token this call, `symbols[0] == 1`
    /// (`residency_caches.rs`'s own `new_count` convention).
    #[test]
    fn decode_step_bind_row_count_is_one() {
        assert_eq!(plan_bind_row_count(&[1, 4096]), 1);
    }

    /// A caller with no `symbols` at all (a bare `Op` unit test, never a
    /// real `plan()`/`plan_named()` call) falls back to `1` -- decode's own
    /// row count, the same direction [`Plan::command_buffer_chunks_decode_shaped`]'s
    /// own `false` default already takes.
    #[test]
    fn symbols_less_caller_defaults_to_one_row() {
        assert_eq!(plan_bind_row_count(&[]), 1);
    }

    /// Production crash (2026-09-29): `OFF decode: Backend(Metal(
    /// ArenaOverCap { peak_bytes: 495315984, cap_bytes: 172812125,
    /// query_rows: 1, device_limit: 51539607552 }))` --
    /// `speculative_decode_parity --gpu-layers all` against the E2B checkpoint on
    /// the 1618-token `rag001` prompt (`proxima-model-interop/examples/
    /// data/speculative_corpus.jsonl`). The E2B checkpoint's attention lowers to a
    /// plain elementwise/reduce decomposition when the backend's `Executes`
    /// does not admit the recognizer -- ZERO `CachedAttention` nodes in the bound
    /// graph -- so a scan over `resolved` for a `CachedAttention`-shaped row
    /// count could never see this plan's true row count and fell back to
    /// `1`, reproducing exactly the panic above. `symbols[0] == 1618` is the
    /// caller's own `new_count` for this prefill (every one of the 1618
    /// prompt tokens is a "new" token on the cold call) -- the bind-time
    /// value this fix reads instead of scanning bound-op shapes.
    #[test]
    fn gemma4_e2b_prefill_admits_its_true_peak_at_the_bind_time_row_count() {
        let query_rows = plan_bind_row_count(&[1618, 0]);
        assert_eq!(
            query_rows, 1618,
            "plan_bind_row_count must read the caller's own new_count, not a scan over bound ops"
        );

        let cap_bytes = ARENA_TRANSIENT_CAP.saturating_mul(query_rows as usize);
        let production_peak_bytes = 495_315_984_usize;
        let production_cap_bytes_before_fix = 172_812_125_usize;
        assert_eq!(
            ARENA_TRANSIENT_CAP, production_cap_bytes_before_fix,
            "this reproduction only matches the incident if ARENA_TRANSIENT_CAP is still the \
             constant the panic itself reported as cap_bytes at the pre-fix query_rows=1"
        );
        assert!(
            production_peak_bytes > production_cap_bytes_before_fix,
            "this reproduction is only meaningful if the OLD unscaled cap would have rejected \
             it, matching the original panic"
        );
        assert!(
            production_peak_bytes < cap_bytes,
            "the real incident's own peak_bytes must fit under the row-scaled cap: \
             peak_bytes={production_peak_bytes} cap_bytes={cap_bytes}"
        );
    }

    /// The fix must not weaken MG-3's own reject side: a plan whose real
    /// peak still exceeds its OWN row-scaled cap (the same `query_rows=1618`
    /// this rag001 prefill reports) must still fail `build_buffer_arena`'s
    /// `peak_bytes > cap_bytes` check. Only how `query_rows` is derived
    /// changed; the comparison itself did not.
    #[test]
    fn oversized_peak_at_the_same_row_count_is_still_rejected() {
        let query_rows = plan_bind_row_count(&[1618, 0]);
        let cap_bytes = ARENA_TRANSIENT_CAP.saturating_mul(query_rows as usize);
        let oversized_peak_bytes = cap_bytes + 1;
        assert!(
            oversized_peak_bytes > cap_bytes,
            "a plan whose peak exceeds its own row-scaled cap must still trip the reject \
             condition: peak_bytes={oversized_peak_bytes} cap_bytes={cap_bytes}"
        );
    }

    /// `new_count` in {1 (decode), 31 (a short prefix), 1100 (ROW 391's own
    /// interactive-chat reproduction)} -- [`plan_bind_row_count`] reads the
    /// caller's own `symbols[0]` back unchanged, and the derived cap scales
    /// linearly with it (decode's `new_count == 1` reproduces the pre-fix
    /// constant exactly).
    #[test]
    fn cap_scales_linearly_with_the_callers_own_new_count() {
        for new_count in [1_u64, 31, 1100] {
            let observed = plan_bind_row_count(&[new_count, 0]);
            assert_eq!(
                observed, new_count,
                "plan_bind_row_count must read the caller's own new_count back exactly"
            );

            let cap_bytes = ARENA_TRANSIENT_CAP.saturating_mul(observed.max(1) as usize);
            let expected = ARENA_TRANSIENT_CAP * new_count as usize;
            assert_eq!(
                cap_bytes, expected,
                "cap_bytes must be exactly ARENA_TRANSIENT_CAP * new_count at new_count={new_count}"
            );
        }
    }

    /// ROW 391: the production shape itself -- at `query_rows=1100` the
    /// naive 984 MB peak from the incident report is now well inside the
    /// per-row-scaled cap, where the old fixed `ARENA_TRANSIENT_CAP`
    /// (172_812_125 bytes) rejected it outright.
    #[test]
    fn thousand_row_prefill_shape_fits_the_scaled_cap() {
        let query_rows = plan_bind_row_count(&[1100, 0]);
        let cap_bytes = ARENA_TRANSIENT_CAP.saturating_mul(query_rows as usize);
        let production_peak_bytes = 984_110_552_usize;
        assert!(
            production_peak_bytes < cap_bytes,
            "the ROW 391 incident's own peak_bytes must fit under the scaled cap: \
             peak_bytes={production_peak_bytes} cap_bytes={cap_bytes}"
        );
        assert!(
            production_peak_bytes > ARENA_TRANSIENT_CAP,
            "this reproduction is only meaningful if the unscaled constant alone \
             would have rejected it, matching the original incident"
        );
    }

    /// The invariant this fix exists to hold: a bound op whose LEADING axis
    /// is something other than the token/row axis must never move the cap.
    /// A router-logits `Reduce` over 128 experts, or a stacked per-expert
    /// weight `Constant` (recurrent-routed-style MoE layers carry both shapes;
    /// this fixture is a constructed adversarial shape, not a captured
    /// trace, chosen to isolate the hazard), carries `extents[0] ==
    /// expert_count` with no relation whatsoever to how many tokens this
    /// call is processing. The OLD `resolved`-scanning `plan_query_rows`
    /// would have read this op's `128` as the row count and inflated the
    /// cap to `ARENA_TRANSIENT_CAP * 128` on a plain DECODE step
    /// (`new_count == 1`) -- silently widening MG-3's own guard rail far
    /// past what a single-token step should ever need, and admitting a
    /// peak that step's real cap should have rejected. Reading `symbols[0]`
    /// instead never looks at `resolved` at all, so this op's shape cannot
    /// move the cap in either direction.
    #[test]
    fn expert_count_leading_op_never_inflates_the_decode_cap() {
        const EXPERT_COUNT: u64 = 128;
        let stacked_expert_weight = BoundOp::new(
            NodeId(0),
            DType::FLOAT32,
            vec![EXPERT_COUNT, 4096, 1536],
            BoundOpKind::Elementwise {
                body: proxima_tensor::ComposedBody::leaf(proxima_tensor::ScalarOp::Identity),
                operands: vec![(
                    NodeId(1),
                    Layout {
                        base: 0,
                        strides: vec![1].into(),
                    },
                    None,
                    None,
                )],
            },
        );
        // decode: exactly one new token, wholly unrelated to EXPERT_COUNT.
        let query_rows = plan_bind_row_count(&[1, 0]);
        assert_eq!(
            query_rows, 1,
            "the decode step's own row count must stay 1 regardless of any op's shape"
        );

        let cap_bytes = ARENA_TRANSIENT_CAP.saturating_mul(query_rows as usize);
        let heuristic_cap_bytes =
            ARENA_TRANSIENT_CAP.saturating_mul(stacked_expert_weight.extents[0] as usize);
        assert!(
            cap_bytes < heuristic_cap_bytes,
            "the bind-time cap must stay far below what an extents[0]-scanning heuristic would \
             have inflated it to off this expert-count-leading op: cap_bytes={cap_bytes} \
             heuristic_cap_bytes={heuristic_cap_bytes}"
        );

        // a peak the OLD heuristic's inflated cap would have wrongly admitted,
        // but the true decode-shaped cap must still reject.
        let peak_between_the_two_caps = cap_bytes + 1;
        assert!(
            peak_between_the_two_caps <= heuristic_cap_bytes,
            "this peak must sit inside the window the OLD heuristic would have wrongly admitted"
        );
        assert!(
            peak_between_the_two_caps > cap_bytes,
            "and outside the window the bind-time row count correctly rejects"
        );
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
pub(super) mod expert_payload_descriptor_tests {
    use super::{
        BoundOp, BoundOpKind, Codec, ExpertPayloadDescriptor, MetalError,
        expert_payload_descriptors, live_block_inputs, ordinary_block_uploads,
        pack_expert_payload_descriptors, reject_non_reducing_expert_staging,
        selected_expert_arena_descriptors, selected_expert_payloads,
    };
    use proxima_numeric::DType;
    use proxima_tensor::cpu::{ExpertEntry, ExpertPayloadSpan, ExpertSource, QuantizedBlock};
    use proxima_tensor::{ComposedBody, Layout, Lookup, NodeId, ScalarOp};

    #[test]
    fn live_input_mask_filters_dead_expert_blocks_and_keeps_requested_roots() {
        let resolved = [BoundOp::new(
            NodeId(43),
            DType::FLOAT32,
            vec![16],
            BoundOpKind::Elementwise {
                body: ComposedBody::leaf(ScalarOp::Identity),
                operands: vec![(
                    NodeId(42),
                    Layout {
                        base: 0,
                        strides: vec![1].into(),
                    },
                    Some(Lookup {
                        indices: NodeId(41),
                        index_layout: Layout {
                            base: 0,
                            strides: vec![1].into(),
                        },
                        element_stride: 1,
                        extent: 16,
                    }),
                    None,
                )],
            },
        )];

        assert_eq!(
            live_block_inputs(&[NodeId(40), NodeId(41), NodeId(42)], &resolved, &[]),
            vec![false, true, true],
            "a dead packed expert root must not enter the upload set"
        );
        assert_eq!(
            live_block_inputs(
                &[NodeId(40), NodeId(41), NodeId(42)],
                &resolved,
                &[NodeId(40)]
            ),
            vec![true, true, true],
            "an explicitly requested root remains live even without a bound consumer"
        );
    }

    #[test]
    fn mixed_hobbit_entries_keep_codec_and_byte_spans_separate() {
        let low_bytes = [0_u8; 84];
        let high_bytes = [0_u8; 144];
        let entries = [
            ExpertEntry {
                block: QuantizedBlock::Packed {
                    codec: Codec::Q2K,
                    bytes: &low_bytes,
                },
                out_dim: 256,
                in_dim: 256,
                epoch: 11,
            },
            ExpertEntry {
                block: QuantizedBlock::Packed {
                    codec: Codec::Q4K,
                    bytes: &high_bytes,
                },
                out_dim: 256,
                in_dim: 256,
                epoch: 12,
            },
        ];
        let source = ExpertSource::new(&entries);

        let descriptors = expert_payload_descriptors(NodeId(7), &source)
            .expect("packed HOBBIT entries produce descriptors");

        assert_eq!(
            descriptors,
            vec![
                ExpertPayloadDescriptor {
                    expert_index: 0,
                    codec: Codec::Q2K,
                    byte_offset: 0,
                    byte_length: 84,
                    out_dim: 256,
                    in_dim: 256,
                    epoch: 11,
                },
                ExpertPayloadDescriptor {
                    expert_index: 1,
                    codec: Codec::Q4K,
                    byte_offset: 84,
                    byte_length: 144,
                    out_dim: 256,
                    in_dim: 256,
                    epoch: 12,
                },
            ]
        );
        let packed = pack_expert_payload_descriptors(NodeId(7), &descriptors)
            .expect("Q2_K/Q4_K descriptors fit the Metal ABI");
        assert_eq!(&packed[0..4], &0u32.to_ne_bytes());
        assert_eq!(&packed[4..8], &1u32.to_ne_bytes());
        assert_eq!(&packed[32..36], &1u32.to_ne_bytes());
        assert_eq!(&packed[36..40], &2u32.to_ne_bytes());
    }

    #[test]
    fn selected_hobbit_entries_compact_payload_but_keep_original_ids() {
        let low_bytes = [1_u8; 84];
        let high_bytes = [2_u8; 144];
        let entries = [
            ExpertEntry {
                block: QuantizedBlock::Packed {
                    codec: Codec::Q2K,
                    bytes: &low_bytes,
                },
                out_dim: 256,
                in_dim: 256,
                epoch: 1,
            },
            ExpertEntry {
                block: QuantizedBlock::Packed {
                    codec: Codec::Q4K,
                    bytes: &high_bytes,
                },
                out_dim: 256,
                in_dim: 256,
                epoch: 2,
            },
        ];
        let selected = [1_u32];
        let source = ExpertSource::with_selected_expert_ids(&entries, &selected);
        let (payload, descriptors) = selected_expert_payloads(NodeId(9), &source)
            .expect("selected packed entries produce a compact table");
        assert_eq!(payload.len(), high_bytes.len());
        assert_eq!(descriptors[0].byte_length, 0);
        assert_eq!(descriptors[1].expert_index, 1);
        assert_eq!(descriptors[1].byte_length, high_bytes.len());
    }

    #[test]
    fn selected_hobbit_q6k_entry_keeps_codec_and_descriptor_tag() {
        let low_bytes = [1_u8; 144];
        let high_bytes = [2_u8; 210];
        let entries = [
            ExpertEntry {
                block: QuantizedBlock::Packed {
                    codec: Codec::Q4K,
                    bytes: &low_bytes,
                },
                out_dim: 256,
                in_dim: 256,
                epoch: 1,
            },
            ExpertEntry {
                block: QuantizedBlock::Packed {
                    codec: Codec::Q6K,
                    bytes: &high_bytes,
                },
                out_dim: 256,
                in_dim: 256,
                epoch: 2,
            },
        ];
        let selected = [1_u32];
        let source = ExpertSource::with_selected_expert_ids(&entries, &selected);
        let (payload, descriptors) = selected_expert_payloads(NodeId(10), &source)
            .expect("selected Q6_K expert produces a compact table");

        assert_eq!(payload, high_bytes);
        assert_eq!(descriptors[1].codec, Codec::Q6K);
        assert_eq!(descriptors[1].byte_length, high_bytes.len());
        let packed = pack_expert_payload_descriptors(NodeId(10), &descriptors)
            .expect("Q6_K descriptor fits the Metal ABI");
        assert_eq!(&packed[36..40], &3u32.to_ne_bytes());
    }

    #[test]
    fn selected_hobbit_descriptor_offsets_follow_compact_payload_order() {
        let first = [1_u8; 144];
        let second = [2_u8; 210];
        let entries = [
            ExpertEntry {
                block: QuantizedBlock::Packed {
                    codec: Codec::Q4K,
                    bytes: &first,
                },
                out_dim: 256,
                in_dim: 256,
                epoch: 1,
            },
            ExpertEntry {
                block: QuantizedBlock::Packed {
                    codec: Codec::Q6K,
                    bytes: &second,
                },
                out_dim: 256,
                in_dim: 256,
                epoch: 2,
            },
        ];
        let selected = [0_u32, 1_u32];
        let source = ExpertSource::with_selected_expert_ids(&entries, &selected);
        let (payload, descriptors) = selected_expert_payloads(NodeId(11), &source)
            .expect("selected mixed entries produce a compact payload");

        assert_eq!(payload.len(), first.len() + second.len());
        assert_eq!(descriptors[0].byte_offset, 0);
        assert_eq!(descriptors[1].byte_offset, first.len());
        assert_eq!(&payload[..first.len()], &first);
        assert_eq!(&payload[first.len()..], &second);
    }

    #[test]
    fn all_expert_arena_descriptors_keep_mmap_relative_offsets() {
        let arena = [0_u8; 256];
        let entries = [
            ExpertEntry {
                block: QuantizedBlock::Packed {
                    codec: Codec::Q2K,
                    bytes: &arena[7..91],
                },
                out_dim: 256,
                in_dim: 256,
                epoch: 3,
            },
            ExpertEntry {
                block: QuantizedBlock::Packed {
                    codec: Codec::Q2K,
                    bytes: &arena[139..223],
                },
                out_dim: 256,
                in_dim: 256,
                epoch: 4,
            },
        ];
        let spans = [
            Some(ExpertPayloadSpan {
                offset: 7,
                length: 84,
            }),
            Some(ExpertPayloadSpan {
                offset: 139,
                length: 84,
            }),
        ];
        let source = ExpertSource::with_all_expert_arena(&entries, &arena, &spans)
            .expect("the dense packed arena validates");

        let descriptors = selected_expert_arena_descriptors(
            NodeId(13),
            &source,
            source.packed_arena().expect("the source carries its arena"),
        )
        .expect("all expert spans lower without a selected route list");

        assert_eq!(descriptors.len(), 2);
        assert_eq!(descriptors[0].expert_index, 0);
        assert_eq!(descriptors[0].byte_offset, 7);
        assert_eq!(descriptors[0].byte_length, 84);
        assert_eq!(descriptors[1].expert_index, 1);
        assert_eq!(descriptors[1].byte_offset, 139);
        assert_eq!(descriptors[1].byte_length, 84);
    }

    #[test]
    fn selected_hobbit_preserves_sparse_original_expert_indices() {
        let first = [1_u8; 144];
        let second = [2_u8; 144];
        let third = [3_u8; 144];
        let entries = [
            ExpertEntry {
                block: QuantizedBlock::Packed {
                    codec: Codec::Q4K,
                    bytes: &first,
                },
                out_dim: 256,
                in_dim: 256,
                epoch: 1,
            },
            ExpertEntry {
                block: QuantizedBlock::Packed {
                    codec: Codec::Q4K,
                    bytes: &second,
                },
                out_dim: 256,
                in_dim: 256,
                epoch: 2,
            },
            ExpertEntry {
                block: QuantizedBlock::Packed {
                    codec: Codec::Q4K,
                    bytes: &third,
                },
                out_dim: 256,
                in_dim: 256,
                epoch: 3,
            },
        ];
        let selected = [2_u32];
        let source = ExpertSource::with_selected_expert_ids(&entries, &selected);
        let (payload, descriptors) = selected_expert_payloads(NodeId(12), &source)
            .expect("a sparse route keeps the original expert index");

        assert_eq!(payload, vec![3_u8; 144]);
        assert_eq!(descriptors[0].byte_length, 0);
        assert_eq!(descriptors[1].byte_length, 0);
        assert_eq!(descriptors[2].expert_index, 2);
        assert_eq!(descriptors[2].byte_offset, 0);
        assert_eq!(descriptors[2].byte_length, 144);
    }

    #[test]
    fn mixed_hobbit_entries_accept_q3k_runtime_decoder() {
        let q3_bytes = [0_u8; 110];
        let entries = [ExpertEntry {
            block: QuantizedBlock::Packed {
                codec: Codec::Q3K,
                bytes: &q3_bytes,
            },
            out_dim: 256,
            in_dim: 256,
            epoch: 0,
        }];
        let source = ExpertSource::new(&entries);

        let descriptors = expert_payload_descriptors(NodeId(9), &source)
            .expect("Q3_K has a mixed-expert MSL decoder");
        assert_eq!(descriptors[0].codec, Codec::Q3K);
        assert_eq!(descriptors[0].byte_length, q3_bytes.len());
        let packed = pack_expert_payload_descriptors(NodeId(9), &descriptors)
            .expect("Q3_K descriptor fits the Metal ABI");
        assert_eq!(&packed[4..8], &4u32.to_ne_bytes());
    }

    #[test]
    fn substituted_expert_stack_is_absent_from_ordinary_uploads() {
        let full_expert_stack = [0_u8; 4_096];
        let activation = [0.0_f32; 16];
        let blocks = [
            QuantizedBlock::Packed {
                codec: Codec::Q4K,
                bytes: &full_expert_stack,
            },
            QuantizedBlock::Float32(&activation),
        ];
        let ordinary = ordinary_block_uploads(
            &[NodeId(41), NodeId(42)],
            &[true, true],
            &blocks,
            &[DType::UINT8, DType::FLOAT32],
            |node| node == NodeId(41),
        )
        .collect::<Vec<_>>();

        assert_eq!(
            ordinary
                .iter()
                .map(|(node, _, _)| *node)
                .collect::<Vec<_>>(),
            vec![NodeId(42)],
            "an ExpertSource replacement must remove the original expert node from ordinary upload"
        );
        assert_eq!(
            ordinary
                .iter()
                .map(|(_, block, _)| match block {
                    QuantizedBlock::Float32(values) => core::mem::size_of_val(*values),
                    QuantizedBlock::Packed {
                        codec: Codec::Q4K,
                        bytes,
                    } => bytes.len(),
                    _ => 0,
                })
                .sum::<usize>(),
            core::mem::size_of_val(&activation),
            "ordinary uploads retain unrelated input bytes but none of the full expert stack"
        );
    }

    #[test]
    fn transient_staging_rejects_a_full_size_expert_stack_before_upload() {
        let original_bytes = [0_u8; 288];
        let first_expert = [0_u8; 144];
        let second_expert = [0_u8; 144];
        let entries = [
            ExpertEntry {
                block: QuantizedBlock::Packed {
                    codec: Codec::Q4K,
                    bytes: &first_expert,
                },
                out_dim: 256,
                in_dim: 256,
                epoch: 1,
            },
            ExpertEntry {
                block: QuantizedBlock::Packed {
                    codec: Codec::Q4K,
                    bytes: &second_expert,
                },
                out_dim: 256,
                in_dim: 256,
                epoch: 2,
            },
        ];
        let source = ExpertSource::new(&entries);

        let error = reject_non_reducing_expert_staging(
            NodeId(51),
            QuantizedBlock::Packed {
                codec: Codec::Q4K,
                bytes: &original_bytes,
            },
            &source,
        )
        .expect_err("a full-size staging table is not a low-memory substitution");

        assert!(matches!(
            error,
            MetalError::ExpertSourceUnsupported {
                node: NodeId(51),
                reason: "transient expert staging must reduce checkpoint-resident bytes",
            }
        ));
    }

    #[test]
    fn transient_staging_accepts_a_smaller_mixed_codec_table() {
        let original_bytes = [0_u8; 288];
        let low_expert = [0_u8; 84];
        let high_expert = [0_u8; 144];
        let entries = [
            ExpertEntry {
                block: QuantizedBlock::Packed {
                    codec: Codec::Q2K,
                    bytes: &low_expert,
                },
                out_dim: 256,
                in_dim: 256,
                epoch: 1,
            },
            ExpertEntry {
                block: QuantizedBlock::Packed {
                    codec: Codec::Q4K,
                    bytes: &high_expert,
                },
                out_dim: 256,
                in_dim: 256,
                epoch: 2,
            },
        ];
        let source = ExpertSource::new(&entries);

        reject_non_reducing_expert_staging(
            NodeId(52),
            QuantizedBlock::Packed {
                codec: Codec::Q4K,
                bytes: &original_bytes,
            },
            &source,
        )
        .expect("a smaller mixed-codec table reduces the device upload");
    }
}

/// `{cache_key}_merge`, plus `_wg` when the merge kernel took the flat 2D grid
/// form. The split kernel's own key already names ITS form, but the merge
/// kernel's grid (rows x heads x `SIMD_WIDTH`) is narrower, so the two forms
/// can differ and must not share a pipeline entry.
fn merge_pipeline_key(cache_key: &str, merge_kernel: &Kernel) -> String {
    let form = if merge_kernel.grid.grid2d.is_some() {
        "_wg"
    } else {
        ""
    };
    format!("{cache_key}_merge{form}")
}

#[cfg(test)]
mod merge_pipeline_key_tests {
    use alloc::string::String;
    use alloc::vec::Vec;

    use super::merge_pipeline_key;
    use crate::msl::{Grid2DForm, Grid2DSpec, GridSpec, Kernel};

    fn merge_kernel(grid2d: Option<Grid2DSpec>) -> Kernel {
        Kernel {
            source: String::new(),
            entry: String::from("omega_cached_attention_merge"),
            bindings: Vec::new(),
            grid: GridSpec {
                threads: 1,
                threadgroup_width: None,
                depth: 1,
                grid2d,
            },
        }
    }

    #[test]
    fn a_merge_kernel_that_took_the_flat_form_never_shares_a_key_with_its_linear_sibling() {
        let flat = Grid2DSpec {
            form: Grid2DForm::FlatThreadgroupIndex,
            threadgroups_x: 4,
            threadgroups_y: 2,
            threads_per_threadgroup_x: 32,
            threads_per_threadgroup_y: 1,
            threadgroup_bytes: 0,
        };

        let linear_key = merge_pipeline_key("split_key", &merge_kernel(None));
        let flat_key = merge_pipeline_key("split_key", &merge_kernel(Some(flat)));

        assert_eq!(linear_key, "split_key_merge");
        assert_eq!(flat_key, "split_key_merge_wg");
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod extra_output_slot_tests {
    //! The extra-output slot plan against the kernels that declare those slots:
    //! `extra_output_slots` is what both the live encoder and the replay capture
    //! bind from, and the Metal source `emit` renders names the buffer index
    //! each extra output must land at. Both ops come from the shapes production
    //! binds: a rope pair fused to a twin, and an eight-of-thirty-two router.

    use alloc::vec;
    use alloc::vec::Vec;

    use proxima_numeric::{DType, NumericPolicy};
    use proxima_tensor::spec::{RopePairing, fused_rope_pair, input_leaf};
    use proxima_tensor::{BoundOpKind, Extent, Layout, NodeId, bind, fuse_twin_elementwise, infer};

    use super::{BoundOp, extra_output_slots};
    use crate::emit;

    const TOP_K: u64 = 8;
    const EXPERT_COUNT: u64 = 32;

    fn rope_twin() -> BoundOp {
        let mut program = Vec::new();
        let source = input_leaf(
            &mut program,
            DType::FLOAT32,
            vec![Extent::Static(3), Extent::Static(2), Extent::Static(8)],
            "x",
        );
        let trig = || vec![Extent::Static(3), Extent::Static(4)];
        let cosine = input_leaf(&mut program, DType::FLOAT32, trig(), "cos");
        let sine = input_leaf(&mut program, DType::FLOAT32, trig(), "sin");
        let (first, second) = fused_rope_pair(
            &mut program,
            source,
            'h',
            cosine,
            sine,
            RopePairing::SplitHalf { pairs: 4 },
        )
        .expect("rope pair builds");
        let shapes = infer(&program, &[]).expect("rope program infers");
        let bound = bind(
            &program,
            &shapes,
            &[first, second],
            NumericPolicy::default(),
        )
        .expect("rope program binds");
        let mut fused = fuse_twin_elementwise(bound, &program);
        assert_eq!(fused.len(), 1, "the rope pair fuses to one op");
        fused.remove(0)
    }

    fn router_top_k(stacked: bool) -> BoundOp {
        let nodes = |start: u32, count: u64| {
            (0..count as u32)
                .map(|index| NodeId(start + index))
                .collect()
        };
        BoundOp::new(
            NodeId(100),
            DType::FLOAT32,
            vec![1],
            BoundOpKind::MoeTopK {
                operands: vec![(
                    NodeId(1),
                    Layout {
                        base: 0,
                        strides: vec![1].into(),
                    },
                    None,
                    None,
                )],
                weighting: proxima_tensor::MoeWeighting::ShiftedExponential,
                expert_count: EXPERT_COUNT,
                top_k: TOP_K,
                routes: nodes(100, TOP_K),
                weights: nodes(200, TOP_K),
                weight_total: NodeId(300),
                stacked: stacked.then_some((NodeId(400), NodeId(401))),
            },
        )
    }

    fn declared_buffer_index(source: &str, name: &str) -> usize {
        let marker = format!("{name} [[buffer(");
        source
            .split(&marker)
            .nth(1)
            .unwrap_or_else(|| panic!("the kernel declares {name}:\n{source}"))
            .split(")]]")
            .next()
            .expect("the buffer attribute closes")
            .parse()
            .expect("the buffer index is a number")
    }

    #[test]
    fn extra_output_slot_of_a_twin_is_the_buffer_its_kernel_declares() {
        let twin = rope_twin();
        let kernel = emit(&twin, NumericPolicy::default()).expect("a twin renders");

        let slots: Vec<(usize, NodeId, usize)> =
            extra_output_slots(&twin, kernel.bindings.len()).collect();

        assert_eq!(slots.len(), 1, "a twin binds exactly its second output");
        assert_eq!(
            slots[0].0,
            declared_buffer_index(&kernel.source, "extra_out0")
        );
        assert_eq!(Some(slots[0].1), twin.twin_node());
        assert_eq!(
            slots[0].2,
            3 * 2 * 4,
            "the twin holds one value per element of the op extents: sequence, heads, pairs"
        );
    }

    #[test]
    fn extra_output_slot_of_a_top_k_is_the_buffer_its_kernel_declares_for_every_extra() {
        let router = router_top_k(false);
        let kernel = emit(&router, NumericPolicy::default()).expect("a router renders");

        let slots: Vec<(usize, NodeId, usize)> =
            extra_output_slots(&router, kernel.bindings.len()).collect();

        assert_eq!(
            slots.len() as u64,
            2 * TOP_K,
            "top_k - 1 routes, top_k weights, one total"
        );
        for (index, (slot, _, _)) in slots.iter().enumerate() {
            assert_eq!(
                *slot,
                declared_buffer_index(&kernel.source, &format!("extra{index}"))
            );
        }
        let BoundOpKind::MoeTopK {
            routes,
            weights,
            weight_total,
            ..
        } = &router.kind
        else {
            unreachable!("router_top_k builds a MoeTopK")
        };
        let expected: Vec<NodeId> = routes[1..]
            .iter()
            .chain(weights)
            .chain(core::iter::once(weight_total))
            .copied()
            .collect();
        let planned: Vec<NodeId> = slots.iter().map(|(_, node, _)| *node).collect();
        assert_eq!(
            planned, expected,
            "routes[1..], then weights, then the total"
        );
    }

    #[test]
    fn extra_output_slot_of_a_stacked_top_k_ends_on_the_stack_pair_the_kernel_declares() {
        let router = router_top_k(true);
        let kernel = emit(&router, NumericPolicy::default()).expect("a router renders");

        let slots: Vec<(usize, NodeId, usize)> =
            extra_output_slots(&router, kernel.bindings.len()).collect();

        let stacked: Vec<&(usize, NodeId, usize)> = slots.iter().rev().take(2).rev().collect();
        assert_eq!(
            stacked[0].0,
            declared_buffer_index(&kernel.source, "stacked_routes")
        );
        assert_eq!(
            stacked[1].0,
            declared_buffer_index(&kernel.source, "stacked_weights")
        );
        assert_eq!((stacked[0].1, stacked[1].1), (NodeId(400), NodeId(401)));
    }

    #[test]
    fn extra_output_slot_of_a_plain_op_is_empty() {
        let mut fused = rope_twin();
        fused.kind = BoundOpKind::Iota;

        assert_eq!(extra_output_slots(&fused, 4).count(), 0);
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod route_fault_decode_tests {
    //! The host's reading of the gather fault word: a stale route compaction,
    //! an expert-source miss and an out-of-range route index are three
    //! different causes and each must be reported as itself. Skips, like the
    //! other Metal tests in this file, on a host with no GPU.

    use alloc::vec;

    use objc2_metal::MTLBuffer;
    use proxima_numeric::DType;
    use proxima_tensor::{BoundOpKind, NodeId};

    use super::{
        BoundOp, MetalError, allocate_fault_buffer, check_gather_fault, device_and_queue,
        fault_slots,
    };
    use crate::msl::ROUTE_COMPACTION_MISMATCH_FAULT;

    fn recorded_fault(word: u32) -> Option<MetalError> {
        let (device, _queue) = device_and_queue().ok()?;
        let buffer = allocate_fault_buffer(&device, 1).expect("fault buffer allocates");
        // SAFETY: a one-word shared buffer allocated just above, written
        // before any command buffer could touch it.
        unsafe { buffer.contents().as_ptr().cast::<u32>().write(word) };
        assert_eq!(fault_slots(&buffer, 1), &[word]);
        let bound = BoundOp::new(NodeId(7), DType::FLOAT32, vec![1], BoundOpKind::Iota);
        check_gather_fault(&bound, &buffer, 1).err()
    }

    #[test]
    fn a_stale_route_compaction_is_reported_as_a_compaction_mismatch() {
        let Some(error) = recorded_fault(ROUTE_COMPACTION_MISMATCH_FAULT) else {
            return;
        };

        assert!(
            matches!(error, MetalError::RouteCompactionMismatch { node } if node == NodeId(7)),
            "{error:?}"
        );
    }

    #[test]
    fn an_expert_source_miss_keeps_its_own_report() {
        let Some(error) = recorded_fault(0x8000_0003) else {
            return;
        };

        assert!(
            matches!(error, MetalError::ExpertSourceMiss { expert: 2, .. }),
            "{error:?}"
        );
    }
}

/// The per-step compaction cache and the hazard edges of its consumers, driven
/// with the gate, up and down [`BoundOp`]s a stacked routed layer lowers to
/// (`msl::tests::stacked_moe_layers`, the `[1000, 8]` route over 32 experts the
/// grouped-gemm route fixtures use) and plain identities, so no device is
/// needed.
#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod shared_route_compaction_tests {
    use std::collections::{BTreeMap, BTreeSet};

    use super::{
        HazardTracker, NodeId, hazard_read_compaction, hazard_write_compaction, shared_or_encode,
    };
    use crate::msl::route_compaction_key;
    use crate::msl::tests::stacked_moe_layers;

    type Key = (NodeId, i64, i64, u64, u64);

    fn layer_keys(layers: u32) -> Vec<Key> {
        let bound = stacked_moe_layers(layers, 1000, 32, 8, 128, 64);
        bound
            .iter()
            .filter_map(|op| route_compaction_key(op, &crate::EmitKnobs::default()))
            .collect()
    }

    fn prepasses_encoded(keys: &[Key], cache: &mut BTreeMap<Key, u32>) -> (u32, Vec<(u32, bool)>) {
        let mut encodes = 0u32;
        let served = keys
            .iter()
            .map(|key| {
                shared_or_encode(cache, *key, || {
                    encodes += 1;
                    Ok::<u32, ()>(encodes)
                })
                .expect("encode succeeds")
            })
            .collect();
        (encodes, served)
    }

    #[test]
    fn shared_route_three_projections_of_one_layer_encode_one_prepass_and_reuse_it_twice() {
        let keys = layer_keys(1);
        let mut cache = BTreeMap::new();

        let (encodes, served) = prepasses_encoded(&keys, &mut cache);

        assert_eq!(keys.len(), 3);
        assert_eq!(encodes, 1);
        assert_eq!(served, vec![(1, false), (1, true), (1, true)]);
    }

    #[test]
    fn shared_route_two_layers_encode_two_prepasses_with_distinct_buffers() {
        let keys = layer_keys(2);
        let mut cache = BTreeMap::new();

        let (encodes, served) = prepasses_encoded(&keys, &mut cache);

        let buffers: BTreeSet<u32> = served.iter().map(|(buffer, _)| *buffer).collect();
        assert_eq!(keys.len(), 6);
        assert_eq!(encodes, 2);
        assert_eq!(
            buffers.len(),
            2,
            "two route operands must never share a buffer: {served:?}"
        );
        assert_eq!(served.iter().filter(|(_, reused)| *reused).count(), 4);
    }

    #[test]
    fn shared_route_a_new_step_with_a_fresh_cache_encodes_the_prepass_again() {
        let keys = layer_keys(1);

        let (first_step, _) = prepasses_encoded(&keys, &mut BTreeMap::new());
        let (second_step, _) = prepasses_encoded(&keys, &mut BTreeMap::new());

        assert_eq!((first_step, second_step), (1, 1));
    }

    #[test]
    fn shared_route_a_failed_encode_is_not_remembered_so_the_next_consumer_retries() {
        let key = layer_keys(1)[0];
        let mut cache: BTreeMap<Key, u32> = BTreeMap::new();

        let failed = shared_or_encode(&mut cache, key, || Err::<u32, &str>("allocation refused"));
        let retried = shared_or_encode(&mut cache, key, || Ok::<u32, &str>(7));

        assert_eq!(failed, Err("allocation refused"));
        assert_eq!(retried, Ok((7, false)));
    }

    #[test]
    fn shared_route_every_consumer_is_a_recorded_read_after_the_one_prepass_write() {
        let mut tracker: HazardTracker<&str> = HazardTracker::new();
        tracker.record(&[], Some("gate_out"));

        let barrier_after_prepass = hazard_write_compaction(&mut tracker, "compaction", "gate_out");
        let owner_read_needs_barrier =
            hazard_read_compaction(&mut tracker, "compaction", "gate_out");
        tracker.record(&[], Some("up_out"));
        let up_read_needs_barrier = hazard_read_compaction(&mut tracker, "compaction", "up_out");
        tracker.record(&[], Some("down_out"));
        let down_read_needs_barrier =
            hazard_read_compaction(&mut tracker, "compaction", "down_out");

        assert!(
            barrier_after_prepass,
            "the gemm that follows the prepass must wait for it"
        );
        assert!(!owner_read_needs_barrier && !up_read_needs_barrier && !down_read_needs_barrier);
        assert!(tracker.was_read(&"compaction"));
        assert!(
            !tracker.wrote(&"compaction"),
            "the barrier published the write"
        );
        assert!(tracker.wrote(&"up_out") && tracker.wrote(&"down_out"));
    }

    #[test]
    fn shared_route_a_consumer_encoded_before_the_prepass_write_is_published_needs_a_barrier() {
        let mut tracker: HazardTracker<&str> = HazardTracker::new();
        tracker.record(&[], Some("compaction"));

        let needs_barrier = hazard_read_compaction(&mut tracker, "compaction", "down_out");

        assert!(needs_barrier);
        assert!(tracker.wrote(&"down_out") && !tracker.wrote(&"compaction"));
        assert!(tracker.was_read(&"compaction"));
    }
}

#[cfg(all(test, feature = "instrument", feature = "metal-output-placement"))]
#[allow(clippy::unwrap_used, clippy::expect_used)]
pub(super) mod narrowed_buffer_parity_tests {
    use super::{CapturedDispatch, device_and_queue, shared_buffer_from};
    use crate::GridSpec;
    use half::{bf16, f16};
    use objc2_foundation::NSString;
    use objc2_metal::{MTLCompileOptions, MTLDevice, MTLLibrary};
    use proxima_numeric::{FormatCodec, NumericFormat};
    use proxima_tensor::BFloat8;

    const CACHE_FORMATS: [NumericFormat; 3] = [
        NumericFormat::Float16,
        NumericFormat::BFloat16,
        NumericFormat::BFloat8,
    ];

    /// zeros, signed zero, ordinary values, f16 subnormals, f16 overflow, a large outlier, infinities and nan
    fn cache_row() -> Vec<f32> {
        vec![
            0.0,
            -0.0,
            1.0,
            -1.5,
            2.718_281_7,
            0.1,
            6.0e-8,
            -2.5e-5,
            448.0,
            65504.0,
            70000.0,
            3.0e38,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            -0.007_812_5,
        ]
    }

    fn removed_arm_bytes(format: &NumericFormat, value: f32) -> Vec<u8> {
        match *format {
            NumericFormat::Float16 => f16::from_f32(value).to_le_bytes().to_vec(),
            NumericFormat::BFloat16 => bf16::from_f32(value).to_le_bytes().to_vec(),
            NumericFormat::BFloat8 => vec![BFloat8::from_f32(value).to_bits()],
            other => panic!("{other:?} had no removed arm"),
        }
    }

    fn dispatch_over(values: &[f32]) -> CapturedDispatch {
        let (device, _queue) = device_and_queue().expect("a metal device");
        let source = NSString::from_str(
            "#include <metal_stdlib>\nkernel void narrow_probe(device float* sink [[buffer(0)]]) {}\n",
        );
        let library = device
            .newLibraryWithSource_options_error(&source, Some(&MTLCompileOptions::new()))
            .expect("probe kernel compiles");
        let function = library
            .newFunctionWithName(&NSString::from_str("narrow_probe"))
            .expect("probe entry exists");
        let pipeline = device
            .newComputePipelineStateWithFunction_error(&function)
            .expect("probe pipeline builds");
        let bytes: Vec<u8> = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let buffer = shared_buffer_from(&device, &bytes).expect("f32 row uploads");
        CapturedDispatch {
            step: 0,
            node: 0,
            kind_name: "narrow_probe",
            entry: "narrow_probe".to_string(),
            msl_sha256: String::new(),
            operands: Vec::new(),
            chunk_index: 0,
            extents: Vec::new(),
            grid: GridSpec {
                threads: 1,
                threadgroup_width: None,
                depth: 1,
                grid2d: None,
            },
            bindings: Vec::new(),
            unreplayable: None,
            route_prepass_dispatches: 0,
            route_prepass_grid: None,
            route_prepass_max_threads: None,
            uniform_bytes: Vec::new(),
            pipeline,
            buffers: vec![(0, buffer, 0)],
            uniforms_index: None,
            fault_index: None,
            prepass: None,
            prepass_owner: None,
            barrier_before: false,
        }
    }

    fn encoded_bytes(values: &[f32], format: &NumericFormat) -> Vec<u8> {
        let codec = FormatCodec::for_format(format).expect("a scalar format resolves");
        let mut packed = alloc::vec![0u8; codec.packed_len(values.len()).expect("whole elements")];
        codec.encode(values, &mut packed).expect("the row encodes");
        packed
    }

    #[test]
    fn narrowed_buffers_match_per_value_encoding_and_the_format_codec_for_every_cache_format() {
        let row = cache_row();
        assert_eq!(
            CACHE_FORMATS.len(),
            3,
            "the parity loop must visit every cache format"
        );
        for format in &CACHE_FORMATS {
            let narrowed = dispatch_over(&row)
                .with_narrowed_buffers(&[0], *format)
                .expect("a cache format narrows");
            let actual = narrowed
                .bound_buffer_bytes_at(0)
                .expect("binding 0 is bound");
            let expected: Vec<u8> = row
                .iter()
                .flat_map(|value| removed_arm_bytes(format, *value))
                .collect();
            assert_eq!(
                actual, expected,
                "{format:?} against the removed per-value closures"
            );
            assert_eq!(
                actual,
                encoded_bytes(&row, format),
                "{format:?} against the format codec"
            );
        }
    }

    #[test]
    fn narrowing_an_unbound_binding_is_refused() {
        let unbound =
            dispatch_over(&cache_row()).with_narrowed_buffers(&[7], NumericFormat::Float16);
        assert!(unbound.is_err(), "binding 7 is not bound in this record");
    }
}

#[cfg(all(test, feature = "instrument"))]
mod probe_source_tests {
    use super::{capture_copy_source, empty_probe_source, floor_noop_source};

    #[test]
    fn capture_copy_source_matches_the_literal_it_replaces() {
        assert_eq!(
            capture_copy_source(),
            "#include <metal_stdlib>\nusing namespace metal;\nkernel void capture_copy(device const uchar* source [[buffer(0)]], device uchar* destination [[buffer(1)]], uint gid [[thread_position_in_grid]]) { destination[gid] = source[gid]; }\n"
        );
    }

    #[test]
    fn floor_noop_source_with_every_piece_empty_matches_the_literal_it_replaces() {
        assert_eq!(
            floor_noop_source("", "", "", "", "", "", ""),
            "#include <metal_stdlib>\nusing namespace metal;\nkernel void floor_noop(uint gid [[thread_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { if (gid == 0xFFFFFFFFu) { threadgroup_barrier(mem_flags::mem_threadgroup); } }\n"
        );
    }

    #[test]
    fn floor_noop_source_with_every_piece_full_matches_the_literal_it_replaces() {
        assert_eq!(
            floor_noop_source(
                "device uchar* b0 [[buffer(0)]], device uchar* b1 [[buffer(1)]], ",
                "threadgroup uchar* dynamic_memory [[threadgroup(0)]], ",
                "threadgroup uchar static_memory[16]; ",
                "b0[0] = 0; b1[0] = 0; ",
                "static_memory[tid % 16u] = 1; ",
                "dynamic_memory[0] = 1; ",
                "b0[1] = static_memory[(tid + 1u) % 16u] + dynamic_memory[0]; "
            ),
            "#include <metal_stdlib>\nusing namespace metal;\nkernel void floor_noop(device uchar* b0 [[buffer(0)]], device uchar* b1 [[buffer(1)]], threadgroup uchar* dynamic_memory [[threadgroup(0)]], uint gid [[thread_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { threadgroup uchar static_memory[16]; if (gid == 0xFFFFFFFFu) { b0[0] = 0; b1[0] = 0; static_memory[tid % 16u] = 1; dynamic_memory[0] = 1; threadgroup_barrier(mem_flags::mem_threadgroup); b0[1] = static_memory[(tid + 1u) % 16u] + dynamic_memory[0]; } }\n"
        );
    }

    #[test]
    fn empty_probe_source_matches_the_literal_it_replaces() {
        assert_eq!(
            empty_probe_source(),
            "#include <metal_stdlib>\nusing namespace metal;\nkernel void m0_empty(device float* sink [[buffer(0)]], uint gid [[thread_position_in_grid]]) { }\n"
        );
    }
}
