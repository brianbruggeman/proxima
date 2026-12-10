use proxima_numeric::block_layout::BlockLayout;
use smallvec::SmallVec;

use super::*;

/// The policy an entry point with no plan hands its kernels: reassociation
/// granted because those entry points have always run the reordering NEON dot
/// tile, so their results do not move. A [`CpuStepPlan`] hands its own policy.
pub(super) const UNPLANNED_KERNEL_POLICY: NumericPolicy =
    NumericPolicy::bit_exact().with_reassociation(true);

#[cfg(test)]
pub(super) fn run_node(
    resolved: &BoundOp,
    buffers: &[Option<Vec<f32>>],
) -> Result<Vec<f32>, TensorError> {
    let mut output = vec![0.0f32; resolved.output_len()];
    run_node_into(
        resolved,
        buffers,
        None,
        None,
        None,
        cpu_executes(false),
        &mut output,
    )?;
    Ok(output)
}

/// Evaluates one already-bound dense operation against caller-supplied f32
/// operand snapshots. This is the narrow CPU oracle used by device
/// diagnostics: it executes the exact [`BoundOp`] the device encoded without
/// rebinding the graph or retaining unrelated intermediates.
///
/// # Errors
/// Rejects packed and gathered operands explicitly because their device
/// buffers are not dense f32 tensors. Also rejects an output slice whose
/// length differs from the bound operation's resolved output length.
pub fn evaluate_bound_f32_into(
    resolved: &BoundOp,
    buffers: &[Option<&[f32]>],
    packed_operands: &[NodeId],
    output: &mut [f32],
) -> Result<(), TensorError> {
    for (operand, _, lookup, _) in resolved.all_read_sources() {
        if lookup.is_some() {
            return Err(TensorError::BoundF32GatherOperand {
                node: resolved.node,
                operand: *operand,
            });
        }
        if packed_operands.contains(operand) {
            return Err(TensorError::BoundF32PackedOperand {
                node: resolved.node,
                operand: *operand,
            });
        }
    }
    let expected = resolved.output_len();
    if output.len() != expected {
        return Err(TensorError::InputSizeMismatch {
            node: resolved.node,
            expected,
            found: output.len(),
        });
    }
    run_node_into(
        resolved,
        buffers,
        None,
        None,
        None,
        cpu_executes(true),
        output,
    )
}

/// Runs `resolved`, writing its output into a caller-provided slice instead
/// of allocating one. This is the primitive [`run_node`] (sequential) and
/// [`evaluate_parallel`] (one call per chunk, each writing a disjoint
/// sub-slice of the same parent buffer) both drive — the loop nests below
/// are written once, here.
pub(super) fn run_node_into<B: Deref<Target = [f32]> + Sync>(
    resolved: &BoundOp,
    buffers: &[Option<B>],
    quantized_weights: Option<&BTreeMap<NodeId, QuantizedBlock>>,
    expert_sources: Option<&BTreeMap<NodeId, ExpertSource<'_>>>,
    session: Option<&MatmulSession<'_>>,
    executes: Executes,
    output: &mut [f32],
) -> Result<(), TensorError> {
    run_node_into_with_gdn_state(
        resolved,
        buffers,
        quantized_weights,
        expert_sources,
        session,
        executes,
        output,
        None,
        None,
    )
}

/// [`run_node_into`]'s own body, plus the two extra seams
/// [`BoundOpKind::GatedDeltaNet`]/[`BoundOpKind::MoeTopK`] dispatch need:
/// `gdn_state_sink` and `moe_topk_extra_sink`, each `Some` only at the call
/// sites that must persist the op's own extra outputs
/// (`run_gated_delta_net`'s/[`run_moe_topk`]'s own doc) -- `Interpreter::fold`,
/// `evaluate_quantized_with_scratch_impl`'s own loop, and
/// `run_resolved_nodes_in_arena`. Every other caller reaches
/// [`run_node_into`] above, which always passes `None` for both -- correct
/// because none of them can ever hand this a resolved `GatedDeltaNet`/
/// `MoeTopK` node (the typed executors reject both kinds before dispatch).
///
/// `clippy::too_many_arguments`: this mirrors [`run_node_into`]'s own seven,
/// plus the three seams this function adds -- splitting it further would just
/// relocate the same dispatch one level down.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_node_into_with_gdn_state<B: Deref<Target = [f32]> + Sync>(
    resolved: &BoundOp,
    buffers: &[Option<B>],
    quantized_weights: Option<&BTreeMap<NodeId, QuantizedBlock>>,
    expert_sources: Option<&BTreeMap<NodeId, ExpertSource<'_>>>,
    session: Option<&MatmulSession<'_>>,
    executes: Executes,
    output: &mut [f32],
    gdn_state_sink: Option<&mut Vec<f32>>,
    moe_topk_extra_sink: Option<&mut Vec<f32>>,
) -> Result<(), TensorError> {
    run_node_into_with_round_sink(
        resolved,
        buffers,
        &[],
        quantized_weights,
        expert_sources,
        session,
        executes,
        output,
        gdn_state_sink,
        moe_topk_extra_sink,
        None,
        UNPLANNED_KERNEL_POLICY,
    )
}

/// [`run_node_into_with_gdn_state`]'s own body, plus the fourth seam
/// [`BoundOpKind::RoundBatchedReduce`] dispatch needs: `round_sink`, `Some`
/// only at [`run_resolved_nodes_in_arena`]'s own call site -- the sole caller
/// that can ever hand this a resolved `RoundBatchedReduce` node (every other
/// caller reaches [`run_node_into_with_gdn_state`] above, which always passes
/// `None`, matching that function's own `gdn_state_sink`/`moe_topk_extra_sink`
/// convention). Kept as a separate function, rather than a fourth parameter on
/// `run_node_into_with_gdn_state` itself, so that function's own signature --
/// already threaded through more than a dozen call sites -- never changes.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_node_into_with_round_sink<B: Deref<Target = [f32]> + Sync>(
    resolved: &BoundOp,
    buffers: &[Option<B>],
    exact: &[Option<TypedBuffer>],
    quantized_weights: Option<&BTreeMap<NodeId, QuantizedBlock>>,
    expert_sources: Option<&BTreeMap<NodeId, ExpertSource<'_>>>,
    session: Option<&MatmulSession<'_>>,
    executes: Executes,
    output: &mut [f32],
    gdn_state_sink: Option<&mut Vec<f32>>,
    moe_topk_extra_sink: Option<&mut Vec<f32>>,
    round_sink: Option<&mut Vec<Vec<f32>>>,
    numeric_policy: NumericPolicy,
) -> Result<(), TensorError> {
    if !resolved.launches() {
        return Ok(());
    }
    if let BoundOpKind::Reduce {
        accumulator: DType::FLOAT64,
        keep: Keep::Reduce,
        ..
    } = &resolved.kind
        && resolved.dtype == DType::FLOAT32
    {
        return super::float64_island::run_widened_fold_into(resolved, buffers, exact, output);
    }
    let result = match &resolved.kind {
        BoundOpKind::CachedAttention { .. } => {
            #[cfg(feature = "instrument")]
            instrument::record_op_kind(instrument::OpKind::CachedAttention);
            run_cached_attention(resolved, buffers, exact, output)
        }
        BoundOpKind::CachedSoftmaxWeights { .. } => {
            // Reuses the SAME `moe_topk_extra_sink` slot every call site
            // already threads through unconditionally (`cpu::arena`'s own
            // `run_resolved_nodes_in_arena` always passes `Some`) — never
            // both `MoeTopK` and `CachedSoftmaxWeights` on the same node, so
            // sharing the one sink parameter is sound rather than adding a
            // fourth seam next to `gdn_state_sink`/`moe_topk_extra_sink`/
            // `round_sink`.
            run_cached_softmax_weights(resolved, buffers, exact, output, moe_topk_extra_sink)
        }
        BoundOpKind::GatedDeltaNet { .. } => {
            run_gated_delta_net(resolved, buffers, exact, output, gdn_state_sink)
        }
        BoundOpKind::MoeTopK { .. } => {
            run_moe_topk(resolved, buffers, exact, output, moe_topk_extra_sink)
        }
        BoundOpKind::TopFractionSelect { .. } => {
            run_top_fraction_select(resolved, buffers, exact, output)
        }
        BoundOpKind::ElementwiseTwin { .. } => Err(TensorError::NotLowerable {
            node: resolved.node,
            reason: "elementwise twin binding has no CPU interpreter; BoundOp::twin_halves runs it as two plain ops",
        }),
        BoundOpKind::Elementwise { .. } => {
            #[cfg(feature = "instrument")]
            instrument::record_op_kind(instrument::OpKind::Elementwise);
            match packed_gather_read(resolved, quantized_weights) {
                Some((lookup, block)) => {
                    if let Some(source) = expert_sources.and_then(|sources| {
                        quantized_gather_operand(resolved)
                            .and_then(|(node, _)| sources.get(&node).copied())
                    }) {
                        run_embedding_gather_expert_source(
                            resolved, buffers, exact, &lookup, source, output,
                        )
                    } else {
                        run_embedding_gather_quantized(
                            resolved, buffers, exact, &lookup, block, output,
                        )
                    }
                }
                None => run_elementwise_dispatch(
                    resolved,
                    buffers,
                    exact,
                    session,
                    output,
                    numeric_policy,
                ),
            }
        }
        BoundOpKind::Reduce {
            keep: Keep::Reduce,
            out_scatter: Some(_),
            ..
        } => {
            #[cfg(feature = "instrument")]
            instrument::record_op_kind(instrument::OpKind::Reduce);
            run_reduce_scatter(resolved, buffers, exact, output)
        }
        BoundOpKind::Reduce {
            keep: Keep::Reduce,
            out_scatter: None,
            ..
        } => {
            #[cfg(feature = "instrument")]
            instrument::record_op_kind(instrument::OpKind::Reduce);
            match quantized_weights {
                Some(quantized_weights) => run_reduce_with_quantized_weights(
                    resolved,
                    buffers,
                    exact,
                    quantized_weights,
                    expert_sources,
                    session,
                    executes,
                    output,
                    numeric_policy,
                ),
                None => run_reduce(resolved, buffers, exact, output, None, numeric_policy),
            }
        }
        BoundOpKind::Reduce {
            keep: Keep::Scan, ..
        } => {
            #[cfg(feature = "instrument")]
            instrument::record_op_kind(instrument::OpKind::Scan);
            run_scan(resolved, buffers, exact, output)
        }
        BoundOpKind::BlockQuantize { .. } => {
            super::run_block_quantize::run_block_quantize(resolved, buffers, exact, output)
        }
        BoundOpKind::Iota => run_iota(output),
        BoundOpKind::Constant { value } => run_constant(*value, output),
        BoundOpKind::RoundBatchedReduce { .. } => run_round_batched_reduce(
            resolved,
            buffers,
            exact,
            quantized_weights,
            expert_sources,
            session,
            executes,
            output,
            round_sink,
            numeric_policy,
        ),
    };
    result?;
    apply_reduce_epilogue(resolved, buffers, exact, output, numeric_policy)
}

/// [`BoundOpKind::RoundBatchedReduce`]'s CPU interpreter: for each round `z`
/// in `0..round_count`, re-runs the EXACT [`BoundOpKind::Reduce`] instruction
/// sequence the fusion admission (`bind::apply_moe_round_group_fusion`)
/// collapsed away, with the stack operand's gather
/// [`bind::Lookup::indices`] swapped to `round_routes[z]` -- never reading
/// round 0's own route `k` times. Round 0 writes straight into `output` (the
/// same slot the caller pre-sized for this op's own primary `node`, matching
/// [`BoundOpKind::RoundBatchedReduce::round_outputs`]`[0]`'s own doc); rounds
/// `1..round_count` write into a fresh scratch buffer apiece, pushed onto
/// `round_sink` in round order -- the caller (`run_resolved_nodes_in_arena`)
/// is the one place that can place each scratch buffer at its own
/// `round_outputs[z]` slot in the arena's buffer table, since only it holds
/// that table.
///
/// Delegating to [`run_node_into_with_round_sink`] per round -- rather than
/// hand-rolling a parallel reduce loop here -- is what makes this BIT-EXACT
/// with the k separate `Reduce`s this collapse replaces: every round runs
/// the identical dispatch (`out_scatter`/quantized-weights branch/epilogue)
/// a standalone `Reduce` node would have run for that round.
///
/// `clippy::too_many_arguments`: mirrors `run_node_into_with_round_sink`'s
/// own seven [`Deref`]/buffer/session/output parameters, plus `round_sink`
/// -- the same shape that function's own doc already justifies.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_round_batched_reduce<B: Deref<Target = [f32]> + Sync>(
    resolved: &BoundOp,
    buffers: &[Option<B>],
    exact: &[Option<TypedBuffer>],
    quantized_weights: Option<&BTreeMap<NodeId, QuantizedBlock>>,
    expert_sources: Option<&BTreeMap<NodeId, ExpertSource<'_>>>,
    session: Option<&MatmulSession<'_>>,
    executes: Executes,
    output: &mut [f32],
    mut round_sink: Option<&mut Vec<Vec<f32>>>,
    numeric_policy: NumericPolicy,
) -> Result<(), TensorError> {
    let BoundOpKind::RoundBatchedReduce {
        element_body,
        reduce_op,
        init,
        keep,
        operands,
        output_axes,
        out_layout,
        out_scatter,
        epilogue_body,
        epilogue_operands,
        epilogue_broadcast_axes,
        round_count,
        round_routes,
        round_outputs: _,
    } = &resolved.kind
    else {
        unreachable!("run_round_batched_reduce is only called for a RoundBatchedReduce fold")
    };
    let stack_operand_index = operands
        .iter()
        .position(|(_, _, lookup, _)| lookup.is_some())
        .ok_or(TensorError::NotLowerable {
            node: resolved.node,
            reason: "round-batched reduce has no gathered stack operand to re-route per round",
        })?;
    for round in 0..*round_count as usize {
        let mut round_operands = operands.clone();
        let route = *round_routes.get(round).ok_or(TensorError::NotLowerable {
            node: resolved.node,
            reason: "round-batched reduce round_routes is shorter than round_count",
        })?;
        let Some(lookup) = &mut round_operands[stack_operand_index].2 else {
            unreachable!("stack_operand_index was found by locating a Some(lookup) above")
        };
        lookup.indices = route;
        let round_bound = BoundOp::new(
            resolved.node,
            resolved.dtype,
            resolved.extents.clone(),
            BoundOpKind::Reduce {
                element_body: element_body.clone(),
                reduce_op: *reduce_op,
                init: *init,
                keep: *keep,
                operands: round_operands,
                output_axes: output_axes.clone(),
                out_layout: out_layout.clone(),
                out_scatter: out_scatter.clone(),
                epilogue_body: epilogue_body.clone(),
                epilogue_operands: epilogue_operands.clone(),
                epilogue_broadcast_axes: epilogue_broadcast_axes.clone(),
                accumulator: resolved.dtype,
            },
        );
        if round == 0 {
            run_node_into_with_round_sink(
                &round_bound,
                buffers,
                exact,
                quantized_weights,
                expert_sources,
                session,
                executes,
                output,
                None,
                None,
                None,
                numeric_policy,
            )?;
        } else {
            let mut round_output = vec![0.0f32; output.len()];
            run_node_into_with_round_sink(
                &round_bound,
                buffers,
                exact,
                quantized_weights,
                expert_sources,
                session,
                executes,
                &mut round_output,
                None,
                None,
                None,
                numeric_policy,
            )?;
            if let Some(sink) = round_sink.as_deref_mut() {
                sink.push(round_output);
            }
        }
    }
    Ok(())
}

/// Applies [`BoundOpKind::Reduce::epilogue_body`] over
/// [`BoundOpKind::Reduce::epilogue_operands`] to each already-folded output
/// element, once per element in [`BoundOpKind::Reduce::output_axes`]
/// coordinate space — the mirror of how [`BoundOp::element_body`] combines
/// operands once per PRE-reduction step (`element_body`'s own doc in
/// `bind.rs`). Runs after every `Reduce` arm above regardless of which
/// internal fast path wrote `output`, since every one of them writes through
/// the same `out_layout` addressing this reads back. A no-op for every other
/// `BoundOpKind` and for the untouched default epilogue (`ComposedBody::leaf
/// (ScalarOp::Identity)` over zero operands — [`bind::BoundOpBuilder`]'s own
/// convention when reduce-epilogue fusion never fired or the `Form::ReduceEpilogue`
/// grant was withheld), so this never costs a scan over `output` on a plain reduce.
pub(super) fn apply_reduce_epilogue<B: Deref<Target = [f32]>>(
    resolved: &BoundOp,
    buffers: &[Option<B>],
    exact: &[Option<TypedBuffer>],
    output: &mut [f32],
    numeric_policy: NumericPolicy,
) -> Result<(), TensorError> {
    let BoundOpKind::Reduce {
        output_axes,
        out_layout,
        epilogue_body,
        epilogue_operands,
        epilogue_broadcast_axes,
        ..
    } = &resolved.kind
    else {
        return Ok(());
    };
    if reduce_epilogue_is_identity(epilogue_body, epilogue_operands) {
        return Ok(());
    }
    let operand_buffers: Vec<&[f32]> = epilogue_operands
        .iter()
        .map(|(node, _, lookup, _)| {
            if lookup.is_some() {
                return Err(TensorError::NotLowerable {
                    node: resolved.node,
                    reason: "reduce epilogue does not support a gathered operand",
                });
            }
            slot_words(buffers, exact, *node)
        })
        .collect::<Result<_, _>>()?;

    if epilogue_broadcast_axes.is_empty() {
        apply_plain_reduce_epilogue(
            resolved,
            output_axes,
            out_layout,
            epilogue_body,
            epilogue_operands,
            &operand_buffers,
            output,
            numeric_policy,
        );
    } else {
        apply_broadcast_reduce_epilogue(
            resolved,
            output_axes,
            out_layout,
            epilogue_body,
            epilogue_operands,
            &operand_buffers,
            output,
            numeric_policy,
        );
    }
    Ok(())
}

/// The pre-existing, shape-preserving epilogue: walks
/// [`BoundOpKind::Reduce::output_axes`]'s own (smaller) iteration space,
/// reading and writing the SAME `output` slot the fold itself wrote —
/// unchanged from before `epilogue_broadcast_axes` existed.
// the node, its fold addressing, the fused body, its operands and buffers, and the policy are eight independent inputs; bundling them would only rename the same eight
#[allow(clippy::too_many_arguments)]
pub(super) fn apply_plain_reduce_epilogue(
    resolved: &BoundOp,
    output_axes: &[u16],
    out_layout: &bind::Layout,
    epilogue_body: &ComposedBody,
    epilogue_operands: &[bind::BoundOperand],
    operand_buffers: &[&[f32]],
    output: &mut [f32],
    numeric_policy: NumericPolicy,
) {
    let extents_local: Vec<u64> = output_axes
        .iter()
        .map(|&axis| resolved.extents[axis as usize])
        .collect();
    let rank = extents_local.len();
    let row_len = extents_local.last().copied().unwrap_or(1) as usize;
    let outer_rank = rank.saturating_sub(1);
    // `out_layout` is full rank and indexed by full axis, while the row walks
    // the LAST LOCAL axis, which is full axis `output_axes[rank - 1]`
    let out_stride = output_axes
        .last()
        .map_or(0, |&axis| out_layout.stride(axis));
    let operand_strides: Vec<i64> = epilogue_operands
        .iter()
        .map(|(_, layout, _, _)| last_axis_stride(layout, &extents_local))
        .collect();

    // the fold wrote `output` in place and each row overwrites it, so a row's
    // fold values are copied into this one row-sized scratch first
    let mut fold_row = vec![Default::default(); row_len];
    let mut strides = operand_strides;
    strides.push(1);
    let (reversed, mut reversed_rows) = reversed_operand_rows(&mut strides, row_len);
    let mut running = vec![0i64; epilogue_operands.len() + 1];
    let mut step_values =
        vec![Default::default(); epilogue_body.steps.len() * row_len.min(GENERIC_WIDTH_TILE)];
    let mut row_out = vec![Default::default(); if out_stride == 1 { 0 } else { row_len }];
    let mut local_coordinate = vec![0u64; rank];
    let mut full_coordinate = vec![0u64; resolved.extents.len()];

    for row in 0..odometer_len(&extents_local[..outer_rank]) {
        unflatten_into(
            row,
            &extents_local[..outer_rank],
            &mut local_coordinate[..outer_rank],
        );
        full_coordinate.fill(0);
        for (index, &axis) in output_axes.iter().enumerate() {
            full_coordinate[axis as usize] = local_coordinate[index];
        }
        let base = out_layout.offset_of(&full_coordinate);
        for (slot, (_, layout, _, _)) in epilogue_operands.iter().enumerate() {
            running[slot] = layout.offset_of(&local_coordinate);
        }
        for (position, slot) in fold_row.iter_mut().enumerate() {
            *slot = output[(base + position as i64 * out_stride) as usize];
        }
        // rebuilt per row because `fold_row` is mutated between rows; inline
        // storage keeps it off the heap for up to seven operands plus the fold row
        let mut raw: SmallVec<[_; 8]> = SmallVec::new();
        raw.extend(operand_buffers.iter().copied());
        raw.push(fold_row.as_slice());
        stage_reversed_operands(&reversed, &mut reversed_rows, &mut raw, &mut running);
        let approximate_exp = numeric_policy.approx_functions;
        if out_stride == 1 {
            let start = base as usize;
            let target = &mut output[start..start + row_len];
            elementwise_width_generic(
                epilogue_body,
                &raw,
                &running,
                &strides,
                target,
                &mut step_values,
                approximate_exp,
            );
        } else {
            elementwise_width_generic(
                epilogue_body,
                &raw,
                &running,
                &strides,
                &mut row_out,
                &mut step_values,
                approximate_exp,
            );
            for (position, value) in row_out.iter().enumerate() {
                output[(base + position as i64 * out_stride) as usize] = *value;
            }
        }
    }
}

/// The slots whose last-axis stride is negative, each with its original
/// stride and one row-sized scratch. The width kernels' spans are unsigned
/// (`OperandSpan`), so a reversed operand is read through its scratch at
/// stride `1`; `strides` is rewritten to match.
fn reversed_operand_rows<Value: Default + Clone>(
    strides: &mut [i64],
    row_len: usize,
) -> (Vec<(usize, i64)>, Vec<Vec<Value>>) {
    let reversed: Vec<(usize, i64)> = strides
        .iter()
        .enumerate()
        .filter(|(_, stride)| **stride < 0)
        .map(|(slot, stride)| (slot, *stride))
        .collect();
    for &(slot, _) in &reversed {
        strides[slot] = 1;
    }
    let rows = reversed
        .iter()
        .map(|_| vec![Value::default(); row_len])
        .collect();
    (reversed, rows)
}

/// Copies each reversed slot's current row into its scratch, then points
/// `raw[slot]` at the scratch with base `0` (see [`reversed_operand_rows`]).
fn stage_reversed_operands<'row, Value: Copy>(
    reversed: &[(usize, i64)],
    rows: &'row mut [Vec<Value>],
    raw: &mut [&'row [Value]],
    running: &mut [i64],
) {
    for (&(slot, stride), row) in reversed.iter().zip(rows.iter_mut()) {
        let source = raw[slot];
        let base = running[slot];
        for (position, value) in row.iter_mut().enumerate() {
            *value = source[(base + position as i64 * stride) as usize];
        }
        running[slot] = 0;
        raw[slot] = row.as_slice();
    }
}

/// `layout`'s stride on the last axis of a `extents`-shaped iteration space
/// (`0` for a rank-0 space, whose single position needs no stride).
fn last_axis_stride(layout: &bind::Layout, extents: &[u64]) -> i64 {
    extents
        .len()
        .checked_sub(1)
        .map_or(0, |axis| layout.stride(axis as u16))
}

/// The "broadcast-reduce" epilogue (`epilogue_broadcast_axes`'s own doc): the
/// fold's own scalar result — materialized by `run_reduce`/`run_scan` into
/// exactly the first `fold_len` slots of `output`, per `out_layout`'s own
/// (smaller) addressing — is copied into `fold_values` FIRST, since the
/// write loop below overwrites `output` in place at a DIFFERENT (larger)
/// stride and would otherwise clobber a not-yet-read fold value out from
/// under a later coordinate sharing its physical slot. After the copy, this
/// walks the CONSUMER's own full `resolved.extents` space (RMSNorm's own
/// `[s, d]`, not the fold's smaller `[s]`), re-reading the fold's value at
/// each position via `out_layout` projected onto `output_axes` alone — a
/// genuine broadcast over every `epilogue_broadcast_axes` entry, since that
/// projection ignores them entirely.
// same eight independent inputs as `apply_plain_reduce_epilogue`
#[allow(clippy::too_many_arguments)]
pub(super) fn apply_broadcast_reduce_epilogue(
    resolved: &BoundOp,
    output_axes: &[u16],
    out_layout: &bind::Layout,
    epilogue_body: &ComposedBody,
    epilogue_operands: &[bind::BoundOperand],
    operand_buffers: &[&[f32]],
    output: &mut [f32],
    numeric_policy: NumericPolicy,
) {
    let fold_extents: Vec<u64> = output_axes
        .iter()
        .map(|&axis| resolved.extents[axis as usize])
        .collect();
    let fold_len = odometer_len(&fold_extents) as usize;
    let fold_values = output[..fold_len].to_vec();

    let extents = &resolved.extents;
    let row_len = extents.last().copied().unwrap_or(1) as usize;
    let outer_extents = &extents[..extents.len().saturating_sub(1)];
    let mut strides: Vec<i64> = epilogue_operands
        .iter()
        .map(|(_, layout, _, _)| last_axis_stride(layout, extents))
        .collect();
    strides.push(last_axis_stride(out_layout, extents));
    let (reversed, mut reversed_rows) = reversed_operand_rows(&mut strides, row_len);
    let mut running = vec![0i64; epilogue_operands.len() + 1];
    let mut step_values =
        vec![Default::default(); epilogue_body.steps.len() * row_len.min(GENERIC_WIDTH_TILE)];
    let mut coordinate = vec![0u64; extents.len()];

    // `out_layout` is full rank with stride `0` on every axis NOT in
    // `output_axes`, so reading it at the full coordinate lands on the compact
    // `[0, fold_len)` range the fold wrote, whatever a broadcast axis holds.
    let total = odometer_len(extents) as usize;
    if total == 0 {
        return;
    }
    for (row, target) in output[..total].chunks_exact_mut(row_len).enumerate() {
        unflatten_into(
            row as u64,
            outer_extents,
            &mut coordinate[..outer_extents.len()],
        );
        for (slot, (_, layout, _, _)) in epilogue_operands.iter().enumerate() {
            running[slot] = layout.offset_of(&coordinate);
        }
        running[epilogue_operands.len()] = out_layout.offset_of(&coordinate);
        let mut raw: SmallVec<[_; 8]> = SmallVec::new();
        raw.extend(operand_buffers.iter().copied());
        raw.push(fold_values.as_slice());
        stage_reversed_operands(&reversed, &mut reversed_rows, &mut raw, &mut running);
        elementwise_width_generic(
            epilogue_body,
            &raw,
            &running,
            &strides,
            target,
            &mut step_values,
            numeric_policy.approx_functions,
        );
    }
}

/// The untouched default an executor must treat as "no epilogue": a leaf
/// [`ScalarOp::Identity`] reading its own sole implicit slot, over zero real
/// operands — [`BoundOpKind::Reduce::epilogue_body`]'s own doc names this the
/// same convention `element_body` already uses for "nothing fused into the
/// prologue either".
pub(super) fn reduce_epilogue_is_identity(
    body: &ComposedBody,
    operands: &[bind::BoundOperand],
) -> bool {
    operands.is_empty()
        && body.steps.len() == 1
        && body.steps[0].op == ScalarOp::Identity
        && body.steps[0].args == [StepArg::Operand(0)]
}

pub(super) fn run_cached_attention<B: Deref<Target = [f32]> + Sync>(
    resolved: &BoundOp,
    buffers: &[Option<B>],
    exact: &[Option<TypedBuffer>],
    output: &mut [f32],
) -> Result<(), TensorError> {
    let BoundOpKind::CachedAttention {
        operands,
        query_rows,
        cached_key_rows,
        new_key_rows,
        kv_heads,
        query_groups,
        head_dim,
        rotary_dim,
        scale,
        cached_lower_inclusive,
        new_upper_inclusive,
        arithmetic,
        attention_sink,
        planes,
    } = &resolved.kind
    else {
        return Err(TensorError::NotLowerable {
            node: resolved.node,
            reason: "cached attention runner received another bound operation",
        });
    };
    // `ScorePlanes::Whole`: the query, key and value are each ONE whole-head buffer (slots 0, 2
    // and 6; the odd slots alias them), streamed with no rotation and no cached range, so the
    // paired-plane staging below never applies.
    if *planes == crate::bind::ScorePlanes::Whole {
        let refused = |reason: &'static str| TensorError::NotLowerable {
            node: resolved.node,
            reason,
        };
        if operands.len() != 8
            || *attention_sink
            || *cached_key_rows != 0
            || rotary_dim != head_dim
            || matches!(
                arithmetic,
                crate::bind::CachedAttentionArithmetic::LlamaFlash { .. }
            )
            || operands.iter().any(|(_, layout, lookup, _)| {
                lookup.is_some() || layout.base != 0 || layout.strides.last().copied() != Some(1)
            })
        {
            return Err(refused(
                "whole attention needs eight zero-based operands, no cached range, no sink, full width and the online arithmetic",
            ));
        }
        let query = slot_words(buffers, exact, operands[0].0)?;
        let key = slot_words(buffers, exact, operands[2].0)?;
        let value = slot_words(buffers, exact, operands[6].0)?;
        let band = crate::physical::CausalBand {
            lower_inclusive: *cached_lower_inclusive,
            upper_inclusive: *new_upper_inclusive,
        };
        let streamed = crate::physical::stream_cached_attention_split_gqa(
            [query, query],
            [[key, key], [key, key]],
            [value, value],
            output,
            crate::physical::AttentionExtents {
                query_rows: *query_rows,
                cached_key_rows: 0,
                new_key_rows: *new_key_rows,
                kv_heads: *kv_heads,
                query_groups: *query_groups,
                head_dim: *head_dim,
            },
            crate::physical::CachedAttentionRotary {
                rotary_dim: *rotary_dim,
                pass: None,
                planes: *planes,
            },
            crate::physical::CachedAttentionScore {
                sinks: None,
                scale: *scale,
                bands: [band, band],
            },
        );
        return if streamed {
            Ok(())
        } else {
            Err(refused(
                "whole attention source or output extents do not match its bound domain",
            ))
        };
    }
    // `rotary_dim < head_dim` (`BoundOpKind::CachedAttention`'s own doc) is
    // the discriminator for the trailing three-operand pass plane -- never
    // the operand count alone, since the optional ninth `cached_len` slot
    // already varies independently of it. The sink, when present, is the one
    // operand after all of those.
    let pass_present = rotary_dim < head_dim;
    let (sink_operand, operands_before_sink) = match (*attention_sink, operands.split_last()) {
        (true, Some((sink, rest))) => (Some(sink), rest),
        (true, None) => (None, operands.as_slice()),
        (false, _) => (None, operands.as_slice()),
    };
    let expected_lengths: &[usize] = if pass_present { &[11, 12] } else { &[8, 9] };
    if !expected_lengths.contains(&operands_before_sink.len())
        || (*attention_sink && sink_operand.is_none())
        || operands.iter().any(|(_, _, lookup, _)| lookup.is_some())
    {
        return Err(TensorError::NotLowerable {
            node: resolved.node,
            reason: "cached attention requires eight or nine base operands, plus three more \
                     when a partial-rotary pass plane is present, plus one when an attention \
                     sink is bound",
        });
    }
    let cached_len_index = if pass_present {
        (operands_before_sink.len() == 12).then_some(8)
    } else {
        (operands_before_sink.len() == 9).then_some(8)
    };
    // The optional ninth operand shares its slot between two DIFFERENT
    // runtime scalars, discriminated by `cached_key_rows`
    // (`BoundOpKind::CachedAttention`'s own doc): `cached_key_rows == 0`
    // (single-range fusion) is the real `new_upper_inclusive`; `cached_key_
    // rows != 0` (two-range fusion, `cached_attention_candidates`) is the
    // CACHED range's own live row count, substituted for the compiled
    // (bucket-padded) `cached_key_rows` below. Read here, not looped over
    // with the eight Q/K/V sources below, since it is a bare rank-0 value
    // rather than a contiguous tensor tail.
    let dynamic_ninth = match cached_len_index.and_then(|index| operands.get(index)) {
        Some((node, layout, _, _)) => {
            if layout.base != 0 || !layout.strides.is_empty() {
                return Err(TensorError::NotLowerable {
                    node: resolved.node,
                    reason: "cached attention's cached_len operand must be a bare scalar",
                });
            }
            let cached_len_buffer = slot_words(buffers, exact, *node)?;
            let cached_len_value = *cached_len_buffer.first().ok_or(TensorError::NotLowerable {
                node: resolved.node,
                reason: "cached attention's cached_len operand is empty",
            })?;
            Some(live_cached_len(cached_len_value, resolved.node)?)
        }
        None => None,
    };
    let (new_upper_inclusive, live_cached_key_rows) = match dynamic_ninth {
        Some(cached_len_value) if *cached_key_rows == 0 => {
            let dynamic_new_upper_inclusive = i64::try_from(cached_len_value).unwrap_or(i64::MAX);
            // The runtime `cached_len` value is a live position count, never
            // larger than the compiled buffer extent it indexes into -- a
            // value at or past `new_key_rows` means the caller handed a
            // stale or wrong-bucket length.
            if dynamic_new_upper_inclusive >= *new_key_rows as i64 {
                return Err(TensorError::NotLowerable {
                    node: resolved.node,
                    reason: "cached attention's runtime cached_len operand exceeds its buffer extent",
                });
            }
            (dynamic_new_upper_inclusive, *cached_key_rows)
        }
        Some(cached_len_value) => {
            let live = cached_len_value;
            // The live cached length a `kv-capacity-bucket` caller rounded
            // UP to the compiled `cached_key_rows` -- never past it, or the
            // caller handed a length that does not fit the bucket this
            // `BoundOp` was compiled for.
            if live > *cached_key_rows {
                return Err(TensorError::NotLowerable {
                    node: resolved.node,
                    reason: "cached attention's runtime cached_len operand exceeds its buffer extent",
                });
            }
            (*new_upper_inclusive, live)
        }
        None => (*new_upper_inclusive, *cached_key_rows),
    };
    let mut sources = operands
        .iter()
        .take(8)
        .enumerate()
        .map(|(slot, (node, layout, _, _))| {
            if !(2..6).contains(&slot) && layout.base != 0
                || layout.strides.last().copied() != Some(1)
            {
                return Err(TensorError::NotLowerable {
                    node: resolved.node,
                    reason: "cached attention requires zero-based contiguous source tails",
                });
            }
            slot_words(buffers, exact, *node)
        });
    let query_even = sources.next().ok_or(TensorError::NotLowerable {
        node: resolved.node,
        reason: "cached attention query source is missing",
    })??;
    let query_odd = sources.next().ok_or(TensorError::NotLowerable {
        node: resolved.node,
        reason: "cached attention query source is missing",
    })??;
    let cached_key_even = sources.next().ok_or(TensorError::NotLowerable {
        node: resolved.node,
        reason: "cached attention cached-key source is missing",
    })??;
    let cached_key_odd = sources.next().ok_or(TensorError::NotLowerable {
        node: resolved.node,
        reason: "cached attention cached-key source is missing",
    })??;
    let new_key_even = sources.next().ok_or(TensorError::NotLowerable {
        node: resolved.node,
        reason: "cached attention new-key source is missing",
    })??;
    let new_key_odd = sources.next().ok_or(TensorError::NotLowerable {
        node: resolved.node,
        reason: "cached attention new-key source is missing",
    })??;
    let cached_value = sources.next().ok_or(TensorError::NotLowerable {
        node: resolved.node,
        reason: "cached attention cached-value source is missing",
    })??;
    let new_value = sources.next().ok_or(TensorError::NotLowerable {
        node: resolved.node,
        reason: "cached attention new-value source is missing",
    })??;
    // `two_range_cached_bound` (`live_cached_key_rows < *cached_key_rows`)
    // takes only the LIVE prefix of each cached-range buffer: every padded
    // row a `kv-capacity-bucket` caller rounded `cached_key_rows` up past
    // lives at `[live_cached_key_rows, *cached_key_rows)`
    // (`proxima_tensor::bind::BoundOpKind::CachedAttention`'s own doc) --
    // slicing the prefix here, rather than passing the full compiled-size
    // buffer through, is what lets `AttentionExtents.cached_key_rows` below
    // carry the live count without `stream_cached_attention_split_gqa`'s own
    // exact-length shape check rejecting the mismatch.
    let pair_dim = (*rotary_dim / 2) as usize;
    let live_cached_key_rows_usize = live_cached_key_rows as usize;
    let key_rows = [live_cached_key_rows_usize, *new_key_rows as usize];
    let dense_keys = [
        dense_key(
            cached_key_even,
            &operands[2].1,
            key_rows[0],
            *kv_heads as usize,
            pair_dim,
            resolved.node,
        )?,
        dense_key(
            cached_key_odd,
            &operands[3].1,
            key_rows[0],
            *kv_heads as usize,
            pair_dim,
            resolved.node,
        )?,
        dense_key(
            new_key_even,
            &operands[4].1,
            key_rows[1],
            *kv_heads as usize,
            pair_dim,
            resolved.node,
        )?,
        dense_key(
            new_key_odd,
            &operands[5].1,
            key_rows[1],
            *kv_heads as usize,
            pair_dim,
            resolved.node,
        )?,
    ];
    let [cached_key_even, cached_key_odd, new_key_even, new_key_odd] = [
        &*dense_keys[0],
        &*dense_keys[1],
        &*dense_keys[2],
        &*dense_keys[3],
    ];
    let live_pair_len = live_cached_key_rows_usize * *kv_heads as usize * pair_dim;
    let live_value_len = live_cached_key_rows_usize * *kv_heads as usize * *head_dim as usize;
    let out_of_range = TensorError::NotLowerable {
        node: resolved.node,
        reason: "cached attention's live cached_key_rows exceeds its own buffer length",
    };
    let cached_key_even = cached_key_even
        .get(..live_pair_len)
        .ok_or_else(|| out_of_range.clone())?;
    let cached_key_odd = cached_key_odd
        .get(..live_pair_len)
        .ok_or_else(|| out_of_range.clone())?;
    let cached_value = cached_value
        .get(..live_value_len)
        .ok_or_else(|| out_of_range.clone())?;
    // The trailing pass-plane triple (`pass_query`, `pass_cached_key`,
    // `pass_new_key` -- `BoundOpKind::CachedAttention`'s own doc) sits right
    // after the base eight and the optional `cached_len` scalar; `pair_dim`
    // above already used `rotary_dim`, not `head_dim`, so this is the ONLY
    // other place partial rotary changes this executor's shape.
    let pass = if pass_present {
        let pass_start = if cached_len_index.is_some() { 9 } else { 8 };
        let pass_dim = (*head_dim - *rotary_dim) as usize;
        let mut pass_sources = operands[pass_start..pass_start + 3].iter().map(
            |(node, layout, _, _)| -> Result<&[f32], TensorError> {
                if layout.base != 0 || layout.strides.last().copied() != Some(1) {
                    return Err(TensorError::NotLowerable {
                        node: resolved.node,
                        reason: "cached attention requires zero-based contiguous source tails",
                    });
                }
                slot_words(buffers, exact, *node)
            },
        );
        let pass_query = pass_sources.next().ok_or(TensorError::NotLowerable {
            node: resolved.node,
            reason: "cached attention pass-plane query source is missing",
        })??;
        let pass_cached_key = pass_sources.next().ok_or(TensorError::NotLowerable {
            node: resolved.node,
            reason: "cached attention pass-plane cached-key source is missing",
        })??;
        let pass_new_key = pass_sources.next().ok_or(TensorError::NotLowerable {
            node: resolved.node,
            reason: "cached attention pass-plane new-key source is missing",
        })??;
        let live_pass_len = live_cached_key_rows_usize * *kv_heads as usize * pass_dim;
        let pass_cached_key = pass_cached_key.get(..live_pass_len).ok_or(out_of_range)?;
        Some(crate::physical::CachedAttentionPassPlane {
            query: pass_query,
            cached_key: pass_cached_key,
            new_key: pass_new_key,
        })
    } else {
        None
    };
    #[cfg(feature = "instrument")]
    debug!(
        node = resolved.node.0,
        query_rows = *query_rows,
        cached_key_rows = live_cached_key_rows,
        new_key_rows = *new_key_rows,
        kv_heads = *kv_heads,
        query_groups = *query_groups,
        head_dim = *head_dim,
        rotary_dim = *rotary_dim,
        scale = *scale,
        cached_lower_inclusive = *cached_lower_inclusive,
        new_upper_inclusive,
        query_even_node = operands[0].0.0,
        new_value_node = operands[7].0.0,
        "cached attention bound extents"
    );
    let extents = crate::physical::AttentionExtents {
        query_rows: *query_rows,
        cached_key_rows: live_cached_key_rows,
        new_key_rows: *new_key_rows,
        kv_heads: *kv_heads,
        query_groups: *query_groups,
        head_dim: *head_dim,
    };
    let rotary = crate::physical::CachedAttentionRotary {
        rotary_dim: *rotary_dim,
        pass,
        planes: *planes,
    };
    let sinks = match sink_operand {
        Some((node, layout, _, _)) => {
            if layout.base != 0 || layout.strides.as_slice() != [1] {
                return Err(TensorError::NotLowerable {
                    node: resolved.node,
                    reason: "cached attention's sink operand must be a contiguous per-head vector",
                });
            }
            Some(slot_words(buffers, exact, *node)?)
        }
        None => None,
    };
    let score = crate::physical::CachedAttentionScore {
        sinks,
        scale: *scale,
        bands: [
            crate::physical::CausalBand {
                lower_inclusive: *cached_lower_inclusive,
                upper_inclusive: i64::MAX,
            },
            crate::physical::CausalBand {
                lower_inclusive: *cached_lower_inclusive,
                upper_inclusive: new_upper_inclusive,
            },
        ],
    };
    let planes = [query_even, query_odd];
    let key_planes = [
        [cached_key_even, cached_key_odd],
        [new_key_even, new_key_odd],
    ];
    let value_planes = [cached_value, new_value];
    let streamed = match arithmetic {
        crate::bind::CachedAttentionArithmetic::OnlineF32 => {
            crate::physical::stream_cached_attention_split_gqa(
                planes,
                key_planes,
                value_planes,
                output,
                extents,
                rotary,
                score,
            )
        }
        crate::bind::CachedAttentionArithmetic::LlamaFlash { interleaved } => {
            crate::physical::stream_cached_attention_llama_flash(
                planes,
                key_planes,
                value_planes,
                output,
                &extents,
                &rotary,
                &score,
                *interleaved,
            )
        }
    };
    if streamed {
        Ok(())
    } else {
        Err(TensorError::NotLowerable {
            node: resolved.node,
            reason: "cached attention source or output extents do not match its bound domain",
        })
    }
}

/// [`BoundOpKind::CachedSoftmaxWeights`]'s whole computation, in the SAME
/// fold order the unfused chain the recognizer absorbed uses (candidate B's
/// integration design, `R9/PROGRESS.md`'s own "Candidate B" sections) — so
/// the CPU evaluator stays self-consistent with whatever GPU kernel text a
/// renderer emits for the identical bound op:
///
/// 1. `group_max[row] = max(max_k cached_scores[row, k], new_scores[row])`
///    (152's own reduce over `cached_scores` ALONE, fold from
///    `NegativeInfinity`, combined with node 151's own `max(new_scores)`
///    via 152's own EPILOGUE — `attn_partial_fusion_chain.rs:968`'s own
///    reference stage, `epi_step2 = max(epi_step1, epi0_value)` where
///    `epi0_value = out151[row]` — the harness's own byte-exact production
///    oracle, proven against a real captured payload:
///    `candidate_b/c512_head/ctx3_l0_c512/{142,149,154}.bits`, row 1,
///    `cached_only_max=9.406132` at key 0, `new_score=9.509211`,
///    `production_group_max=9.509211` (== `new_score`, since it exceeds
///    `cached_only_max`), `reference_out_key0=exp(9.406132-9.509211)=
///    0.902056` — `gate3/REPORT.md`/`gate3/row_max_table.txt`, the omega
///    renderer's own root-cause session for the SAME divergence in the GPU
///    kernel text). An earlier draft of this doc (and this function's own
///    prior computation) wrongly excluded `new_scores[row]` from the max,
///    reading node 151 as having "zero readers" from a census snapshot
///    that did not account for it being 152's own epilogue operand.
/// 2. `node[row, k] = exp(cached_scores[row, k] - group_max[row])` for every
///    cached key `k` — this op's own primary output (154).
/// 3. `new_shifted[row, w] = exp(new_scores[row, w] - group_max[row])` for each
///    new key `w` (156).
/// 4. `cached_weight_sum[row] = sum_k node[row, k]` (157).
/// 5. `new_weight_sum[row] = sum_w new_shifted[row, w]` (158; a one-element sum
///    at one query row).
/// 6. `new_attended[row, d] = sum_w new_shifted[row, w] * new_value[w, row, d]`
///    for every head-dim column `d` (164; plain elementwise at one query row,
///    where the new range is a single key).
///
/// At `query_rows` > 1 `row` is the `(query row, kv head, group)` triple and
/// the new range is the causal triangle the upstream masked `new_scores`
/// already carries as `-inf`, so the sums over `w` fold in new-key order and
/// every exact-zero weight adds exactly zero. The weighted-value sum is the
/// unfused reduce's own fold: the first term is the plain product, each later
/// term a fused multiply-add where the target has one (`FUSED_MULTIPLY_ADD`),
/// so the two agree bit for bit.
///
/// `extra_sink`, when `Some`, is filled in this fixed order:
/// [`BoundOpKind::CachedSoftmaxWeights::cached_weight_sum`] (157, one value
/// per attention row) then `new_weight_sum` (158, one value per row) then
/// `new_attended` (164, `attention_rows * head_dim` values) — the same
/// "extra output sink" shape [`run_moe_topk`]'s own `extra_sink`
/// establishes. No caller in this
/// crate threads a real sink through yet: `cpu::arena`'s buffer table
/// (`arena.rs:753-769,1121-1134`, not in this task's isolation grant) would
/// need the same `moe_topk_extra_node_order`-style wiring `GatedDeltaNet`/
/// `MoeTopK` already got, to persist these into per-`NodeId` buffers a
/// downstream consumer (162's epilogue) can read — reported as the concrete
/// next step, not silently dropped.
///
/// Operand addressing: `operands`' three [`bind::Layout`]s are read
/// generically via [`bind::Layout::offset_of`] rather than assumed
/// contiguous — the recognizer that constructs this op copies each
/// [`bind::Layout`] VERBATIM from the real resolved reader it is replacing
/// (`cached_softmax_weights_candidates`'s own doc), and the real R9 dump
/// (`157.grid.txt`/`162.grid.txt`, cross-checked) proves `cached_scores`'
/// (142) storage is KEY-outer/ROW-inner (`stride(key) == attention_rows`,
/// `stride(row) == 1`) — the opposite of a naive row-major-by-query-row
/// guess. `cached_layout`/`new_layout`/`value_layout` are each collapsed to
/// exactly the axes this op iterates (`[key, row]`, `[row]`, `[row, dim]`
/// respectively at one query row; `[query row, key, row]`, `[query row, new
/// key, row]`, `[new key, row, dim]` above it) by the recognizer, so this
/// function addresses them at THOSE ranks, not the original wider
/// iteration-space rank. This op's own
/// OUTPUT (node 154) is written in the ordinary DENSE convention every
/// other [`BoundOpKind`] uses (row-major over `resolved.extents`, last axis
/// fastest) — unaffected by the read-side layout question, and verified
/// against the same two real dumps: `key * attention_rows + row` is exactly
/// what `157`/`162`'s own recorded `Layout::stride(key) == attention_rows`,
/// `Layout::stride(row) == 1` addresses when reading 154 back. Above one
/// query row the dense form is `(query row * cached_key_rows + key) *
/// rows_per_query + row`, which that formula specializes to.
pub(super) fn run_cached_softmax_weights<B: Deref<Target = [f32]> + Sync>(
    resolved: &BoundOp,
    buffers: &[Option<B>],
    exact: &[Option<TypedBuffer>],
    output: &mut [f32],
    extra_sink: Option<&mut Vec<f32>>,
) -> Result<(), TensorError> {
    let BoundOpKind::CachedSoftmaxWeights {
        operands,
        cached_key_rows,
        new_key_rows,
        query_rows,
        attention_rows,
        head_dim,
        ..
    } = &resolved.kind
    else {
        return Err(TensorError::NotLowerable {
            node: resolved.node,
            reason: "cached softmax weights runner received another bound operation",
        });
    };
    let [
        (cached_scores_node, cached_layout, cached_lookup, _),
        (new_scores_node, new_layout, new_lookup, _),
        (new_value_node, value_layout, value_lookup, _),
    ] = operands.as_slice()
    else {
        return Err(TensorError::NotLowerable {
            node: resolved.node,
            reason: "cached softmax weights requires exactly three operands",
        });
    };
    if cached_lookup.is_some() || new_lookup.is_some() || value_lookup.is_some() {
        return Err(TensorError::NotLowerable {
            node: resolved.node,
            reason: "cached softmax weights requires gather-free operands",
        });
    }
    let single_row = *query_rows == 1;
    let expected_ranks = if single_row { (2, 1, 2) } else { (3, 3, 3) };
    if (
        cached_layout.strides.len(),
        new_layout.strides.len(),
        value_layout.strides.len(),
    ) != expected_ranks
    {
        return Err(TensorError::NotLowerable {
            node: resolved.node,
            reason: "cached softmax weights requires operand layouts collapsed to [key,row]/[row]/[row,dim] at one query row and [query row,key,row]/[query row,new key,row]/[new key,row,dim] above it",
        });
    }
    if *new_key_rows != *query_rows {
        return Err(TensorError::NotLowerable {
            node: resolved.node,
            reason: "cached softmax weights requires one new key per query row",
        });
    }
    let attention_rows = *attention_rows as usize;
    let rows_per_query = attention_rows / (*query_rows as usize).max(1);
    let new_keys = *new_key_rows as usize;
    let cached_key_rows = *cached_key_rows as usize;
    let head_dim = *head_dim as usize;
    let cached_scores = slot_words(buffers, exact, *cached_scores_node)?;
    let new_scores = slot_words(buffers, exact, *new_scores_node)?;
    let new_value = slot_words(buffers, exact, *new_value_node)?;
    if output.len() != attention_rows * cached_key_rows {
        return Err(TensorError::NotLowerable {
            node: resolved.node,
            reason: "cached softmax weights source or output extents do not match its bound domain",
        });
    }
    let read = |buffer: &[f32], offset: i64, reason: &'static str| -> Result<f32, TensorError> {
        buffer
            .get(usize::try_from(offset).unwrap_or(usize::MAX))
            .copied()
            .ok_or(TensorError::NotLowerable {
                node: resolved.node,
                reason,
            })
    };
    let cached_at = |query: usize, key: usize, row: usize| -> Result<f32, TensorError> {
        let offset = if single_row {
            cached_layout.offset_of(&[key as u64, row as u64])
        } else {
            cached_layout.offset_of(&[query as u64, key as u64, row as u64])
        };
        read(
            cached_scores,
            offset,
            "cached softmax weights cached_scores read is out of bounds",
        )
    };
    let new_score_at = |query: usize, new_key: usize, row: usize| -> Result<f32, TensorError> {
        let offset = if single_row {
            new_layout.offset_of(&[row as u64])
        } else {
            new_layout.offset_of(&[query as u64, new_key as u64, row as u64])
        };
        read(
            new_scores,
            offset,
            "cached softmax weights new_scores read is out of bounds",
        )
    };
    let value_at = |new_key: usize, row: usize, dim: usize| -> Result<f32, TensorError> {
        let offset = if single_row {
            value_layout.offset_of(&[row as u64, dim as u64])
        } else {
            value_layout.offset_of(&[new_key as u64, row as u64, dim as u64])
        };
        read(
            new_value,
            offset,
            "cached softmax weights new_value read is out of bounds",
        )
    };
    let mut cached_sums = Vec::with_capacity(attention_rows);
    let mut new_sums = Vec::with_capacity(attention_rows);
    let mut attended = Vec::with_capacity(attention_rows * head_dim);
    for flat_row in 0..attention_rows {
        let query = flat_row / rows_per_query;
        let row = flat_row % rows_per_query;
        // `group_max` folds `cached_scores` (152's own reduce) THEN every new
        // score (151's own max, folded in via 152's own epilogue in
        // production) -- this function's own doc, proven against the harness's
        // byte-exact production oracle (`gate3/REPORT.md`).
        let mut group_max = f32::NEG_INFINITY;
        for key in 0..cached_key_rows {
            group_max = group_max.max(cached_at(query, key, row)?);
        }
        for new_key in 0..new_keys {
            group_max = group_max.max(new_score_at(query, new_key, row)?);
        }
        let mut cached_weight_sum = 0.0f32;
        for key in 0..cached_key_rows {
            let shifted = (cached_at(query, key, row)? - group_max).exp();
            // dense row-major write over `resolved.extents` (query row, key,
            // row) -- this function's own doc, cross-checked against the real
            // 157/162 dumps' own read strides for node 154.
            output[(query * cached_key_rows + key) * rows_per_query + row] = shifted;
            cached_weight_sum += shifted;
        }
        let mut new_weight_sum = 0.0f32;
        let mut new_weights = Vec::with_capacity(new_keys);
        for new_key in 0..new_keys {
            let weight = (new_score_at(query, new_key, row)? - group_max).exp();
            new_weight_sum += weight;
            new_weights.push(weight);
        }
        cached_sums.push(cached_weight_sum);
        new_sums.push(new_weight_sum);
        for dim in 0..head_dim {
            let mut accumulated: Option<f32> = None;
            for (new_key, weight) in new_weights.iter().enumerate() {
                let value = value_at(new_key, row, dim)?;
                accumulated = Some(match accumulated {
                    None => value * weight,
                    Some(sum) if FUSED_MULTIPLY_ADD => value.mul_add(*weight, sum),
                    Some(sum) => sum + value * weight,
                });
            }
            attended.push(accumulated.unwrap_or(0.0));
        }
    }
    if let Some(sink) = extra_sink {
        sink.clear();
        sink.extend(cached_sums);
        sink.extend(new_sums);
        sink.extend(attended);
    }
    Ok(())
}

/// [`BoundOpKind::GatedDeltaNet`]'s whole computation: unpack the bound
/// shape into [`gdn::GdnPrefillShape`]/[`gdn::GdnPrefillScan`] and call
/// [`gdn::run_gdn_prefill_scan`] directly — no reimplementation
/// (`BoundOpKind::GatedDeltaNet`'s own doc, and the design's own §2/§4). This
/// slice's matched shape (single physical head axis OR the real recurrent-routed
/// `kv_heads`/`group` split, `heads` innermost — [`gated_delta_net_candidates`]'s
/// own doc states the scope) happens to already match [`gdn::run_gdn_prefill_scan`]'s own
/// operand layout convention exactly, so every operand is read as a plain
/// contiguous slice with no gather/scatter reshape — REJECTED here (not
/// silently reshaped) if a caller ever binds a non-natural stride, since
/// that would mean this slice's scope assumption stopped holding.
///
/// `state` is a scratch copy of `state_in`, mutated by
/// [`run_gdn_prefill_scan`] into this step's updated recurrence state, then
/// handed back to `state_sink` (ROW 547, `docs/discipline.md`) whenever a
/// caller supplies one -- the second, state-shaped output
/// [`BoundOpKind::GatedDeltaNet::state_out`] declares. `state_sink` is
/// `None` at every call site that cannot reach a `GatedDeltaNet` node at
/// runtime (the typed executors reject the kind outright before dispatch);
/// the two real dispatch points ([`Interpreter::fold`] and
/// [`evaluate_quantized_with_scratch_impl`]'s own loop) always pass `Some`.
/// One heap allocation per call, sized `head_k_dim * head_v_dim * heads`
/// (the state's own size) — a documented, scoped exception to the
/// zero-alloc hot-path default, not an oversight.
pub(super) fn run_gated_delta_net<B: Deref<Target = [f32]> + Sync>(
    resolved: &BoundOp,
    buffers: &[Option<B>],
    exact: &[Option<TypedBuffer>],
    output: &mut [f32],
    state_sink: Option<&mut Vec<f32>>,
) -> Result<(), TensorError> {
    let BoundOpKind::GatedDeltaNet {
        operands,
        n_tokens,
        kv_heads,
        num_v_heads,
        head_k_dim,
        head_v_dim,
        query_key_head_stride,
        query_key_dim_stride,
        inv_sqrt_key_dim,
        state_out: _,
    } = &resolved.kind
    else {
        return Err(TensorError::NotLowerable {
            node: resolved.node,
            reason: "gated delta net runner received another bound operation",
        });
    };
    if *n_tokens != 1 || num_v_heads % kv_heads != 0 {
        return Err(TensorError::NotLowerable {
            node: resolved.node,
            reason: "gated delta net executor only supports this slice's decode shape",
        });
    }
    let [query, key, value, gate, beta, state_in] = operands.as_slice() else {
        return Err(TensorError::NotLowerable {
            node: resolved.node,
            reason: "gated delta net requires exactly six affine, gather-free operands",
        });
    };
    for (_, layout, lookup, _) in [query, key, value, gate, beta, state_in] {
        if lookup.is_some() || layout.base != 0 || layout.strides.last().copied() != Some(1) {
            return Err(TensorError::NotLowerable {
                node: resolved.node,
                reason: "gated delta net requires zero-based contiguous natural-order operands",
            });
        }
    }
    let shape = GdnPrefillShape {
        positions: *n_tokens as usize,
        key_dim: *head_k_dim as usize,
        value_dim: *head_v_dim as usize,
        heads: *num_v_heads as usize,
        kv_heads: *kv_heads as usize,
    };
    let mut state = slot_words(buffers, exact, state_in.0)?.to_vec();
    run_gdn_prefill_scan(GdnPrefillScan {
        shape,
        query: slot_words(buffers, exact, query.0)?,
        key: slot_words(buffers, exact, key.0)?,
        query_key_head_stride: *query_key_head_stride as usize,
        query_key_dim_stride: *query_key_dim_stride as usize,
        value: slot_words(buffers, exact, value.0)?,
        gate: slot_words(buffers, exact, gate.0)?,
        beta: slot_words(buffers, exact, beta.0)?,
        inv_sqrt_key_dim: *inv_sqrt_key_dim,
        state: &mut state,
        output,
    })?;
    if let Some(sink) = state_sink {
        *sink = state;
    }
    Ok(())
}

type MoeTopKExtras<'sink> = Vec<(NodeId, &'sink [f32])>;

/// [`BoundOpKind::moe_topk_extra_outputs`] applied to the sink [`run_moe_topk`] filled:
/// every extra node paired with its slice. `Ok(None)` for every other kind.
///
/// # Errors
/// [`TensorError::NotLowerable`] when `kind` is a top-k op and `extra` is not
/// exactly the length its layout implies: a downstream reader would otherwise
/// find its operand buffer missing and report the wrong node.
pub(super) fn moe_topk_extras<'sink>(
    node: NodeId,
    kind: &BoundOpKind,
    token_count: usize,
    extra: &'sink [f32],
) -> Result<Option<MoeTopKExtras<'sink>>, TensorError> {
    if !matches!(kind, BoundOpKind::MoeTopK { .. }) {
        return Ok(None);
    }
    let layout = kind.moe_topk_extra_outputs(token_count);
    let total: usize = layout.iter().map(|(_, length)| *length).sum();
    if extra.len() != total {
        return Err(TensorError::NotLowerable {
            node,
            reason: "moe top-k extra outputs have the wrong length",
        });
    }
    let mut rest = extra;
    Ok(Some(
        layout
            .into_iter()
            .map(|(extra_node, length)| {
                let (block, remaining) = rest.split_at(length);
                rest = remaining;
                (extra_node, block)
            })
            .collect(),
    ))
}

type CachedSoftmaxWeightsExtras<'sink> = [(NodeId, &'sink [f32]); 3];

/// The three extra outputs [`run_cached_softmax_weights`] leaves in its
/// `extra_sink`, paired with the nodes that own them, in the sink's fixed
/// order (`cached_weight_sum`, `new_weight_sum`, `new_attended`) -- the
/// [`moe_topk_extra_node_order`] counterpart for
/// [`BoundOpKind::CachedSoftmaxWeights`], so every evaluator loop places
/// them into its own buffer table the same way. `Ok(None)` for every other
/// kind.
///
/// # Errors
/// [`TensorError::NotLowerable`] when `kind` is a cached softmax weights op
/// and `extra` is not `2 * attention_rows + attention_rows * head_dim` long:
/// a downstream reader would otherwise find its operand buffer missing and
/// report the wrong node.
pub(super) fn cached_softmax_weights_extras<'sink>(
    node: NodeId,
    kind: &BoundOpKind,
    extra: &'sink [f32],
) -> Result<Option<CachedSoftmaxWeightsExtras<'sink>>, TensorError> {
    let BoundOpKind::CachedSoftmaxWeights {
        cached_weight_sum,
        new_weight_sum,
        new_attended,
        attention_rows,
        head_dim,
        ..
    } = kind
    else {
        return Ok(None);
    };
    let row_count = *attention_rows as usize;
    let attended_len = row_count * *head_dim as usize;
    if extra.len() != 2 * row_count + attended_len {
        return Err(TensorError::NotLowerable {
            node,
            reason: "cached softmax weights extra outputs have the wrong length",
        });
    }
    let (cached_sum, rest) = extra.split_at(row_count);
    let (new_sum, attended) = rest.split_at(row_count);
    Ok(Some([
        (*cached_weight_sum, cached_sum),
        (*new_weight_sum, new_sum),
        (*new_attended, attended),
    ]))
}

/// [`BoundOpKind::MoeTopK`]'s whole computation, once per token row of
/// `scores`: `top_k` rounds of take-the-maximum-with-exclusion, ties broken
/// toward the HIGHER index (ROW 569, `docs/discipline.md`'s own census fixture
/// proves this is what `mask * expert_index -> reduce(Maximum)` implements, so
/// the `>=` comparison below -- which keeps advancing to a later index on an
/// exact tie -- is the bit-exact match for that construction, not an
/// arbitrary choice). `weight_r = exp(max_r - max_0)`
/// (`ExpertGatingFunc::Softmax`'s own softmax-restricted-to-top-k shape,
/// [`crate::spec::append_moe_ffn`]'s own doc), `weight_total =
/// sum(weight_0..weight_{top_k-1})` -- the caller's own final
/// `output * (1 / weight_total)` renormalization is unaffected either way,
/// since `weight_total` is this op's own third kind of output, not
/// recomputed downstream.
///
/// `scores` holds `output.len()` rows of `expert_count` values; the sink is
/// laid out as [`BoundOpKind::moe_topk_extra_outputs`] describes.
pub(super) fn run_moe_topk<B: Deref<Target = [f32]> + Sync>(
    resolved: &BoundOp,
    buffers: &[Option<B>],
    exact: &[Option<TypedBuffer>],
    output: &mut [f32],
    extra_sink: Option<&mut Vec<f32>>,
) -> Result<(), TensorError> {
    let BoundOpKind::MoeTopK {
        operands,
        weighting,
        expert_count,
        top_k,
        stacked,
        ..
    } = &resolved.kind
    else {
        return Err(TensorError::NotLowerable {
            node: resolved.node,
            reason: "moe top-k runner received another bound operation",
        });
    };
    let (scores_node, weight_scores_node) = match (weighting, operands.as_slice()) {
        (MoeWeighting::ShiftedExponential, [(scores, _, None, _)]) => (*scores, None),
        (MoeWeighting::SelectedScore, [(scores, _, None, _), (weight_scores, _, None, _)]) => {
            (*scores, Some(*weight_scores))
        }
        _ => {
            return Err(TensorError::NotLowerable {
                node: resolved.node,
                reason: "moe top-k requires one gather-free scores operand, plus the weight scores operand for selected-score weighting",
            });
        }
    };
    let scores = slot_words(buffers, exact, scores_node)?;
    let weight_scores = weight_scores_node
        .map(|node| slot_words(buffers, exact, node))
        .transpose()?;
    let expert_count = *expert_count as usize;
    let top_k = *top_k as usize;
    let token_count = output.len();
    if token_count == 0
        || scores.len() != token_count * expert_count
        || weight_scores
            .as_ref()
            .is_some_and(|weight_scores| weight_scores.len() != scores.len())
    {
        return Err(TensorError::NotLowerable {
            node: resolved.node,
            reason: "moe top-k scores are not one row of expert_count values per output token",
        });
    }
    let layout = resolved.kind.moe_topk_extra_outputs(token_count);
    let total: usize = layout.iter().map(|(_, length)| *length).sum();
    let mut extra = vec![0.0_f32; total];
    let route_block = |round: usize| (round - 1) * token_count;
    let weight_block = |round: usize| (top_k - 1 + round) * token_count;
    let total_block = (2 * top_k - 1) * token_count;
    let stacked_routes_block = (2 * top_k) * token_count;
    let stacked_weights_block = stacked_routes_block + token_count * top_k;
    for (token, scores_row) in scores.chunks_exact(expert_count).enumerate() {
        let mut live = scores_row.to_vec();
        let mut max_selection_0 = 0.0_f32;
        let mut weight_total = 0.0_f32;
        for round in 0..top_k {
            let mut best_index = 0_usize;
            let mut best_value = f32::NEG_INFINITY;
            for (index, value) in live.iter().enumerate() {
                if *value >= best_value {
                    best_value = *value;
                    best_index = index;
                }
            }
            if round == 0 {
                max_selection_0 = best_value;
                output[token] = best_index as f32;
            } else {
                extra[route_block(round) + token] = best_index as f32;
            }
            let weight = match weight_scores.as_ref() {
                None => (best_value - max_selection_0).exp(),
                Some(weight_scores) => live
                    .iter()
                    .zip(&weight_scores[token * expert_count..][..expert_count])
                    .map(|(value, score)| if *value == best_value { *score } else { 0.0 })
                    .sum(),
            };
            extra[weight_block(round) + token] = weight;
            weight_total += weight;
            if stacked.is_some() {
                extra[stacked_routes_block + token * top_k + round] = best_index as f32;
                extra[stacked_weights_block + token * top_k + round] = weight;
            }
            // ROW 569: the graph's own exclusion is `mask = Equal(selection_scores,
            // max_selection)` then `Select(mask, neg_infinity, selection_scores)`
            // -- `mask` is `true` at EVERY position tied with this round's own
            // max, not only the winning (highest) index, so an exact tie excludes
            // every tied expert in the SAME round, not just the one reported as
            // `route`. A single-index exclusion here silently diverges from the
            // unfused chain the moment two experts tie (this executor's own
            // parity test caught it: unfused round 1 = 255, a naive single-index
            // exclusion gave 12).
            for value in live.iter_mut() {
                if *value == best_value {
                    *value = f32::NEG_INFINITY;
                }
            }
        }
        extra[total_block + token] = weight_total;
    }
    if let Some(sink) = extra_sink {
        *sink = extra;
    }
    Ok(())
}

/// [`BoundOpKind::Constant`]'s whole computation: every element is the same
/// literal. Even simpler than [`run_iota`] — no operand reads, no body, and
/// not even a dependence on position.
pub(super) fn run_constant(value: f32, output: &mut [f32]) -> Result<(), TensorError> {
    output.fill(value);
    Ok(())
}

/// [`BoundOpKind::Iota`]'s whole computation: `output[i] = i`, exact in f32
/// up to `GATHER_EXTENT_EXACT_FLOAT_LIMIT` (`shape.rs`'s own doc) the same
/// way a gather index is — no operand reads, no per-step body, just the
/// position itself.
pub(super) fn run_iota(output: &mut [f32]) -> Result<(), TensorError> {
    for (index, slot) in output.iter_mut().enumerate() {
        *slot = index as f32;
    }
    Ok(())
}

/// The execution stage: a [`Pipe`] over a batch of ready [`BoundOp`]
/// nodes — exactly the batch one upstream [`crate::bind::BoundOpBuilder`]
/// push readies.
///
/// `In = Vec<BoundOp>`, `Out = ()`: the buffer table this stage writes into
/// is interior state, borrowed from the caller at construction rather than
/// allocated here or threaded through `In`/`Out` — `Out = ()` is literal,
/// not a value smuggled through mutation and reported via a nonempty `Out`.
/// That borrow is what lets a caller run this against its own
/// no-alloc scratch. `RefCell` is the same interior-mutability idiom
/// [`shape::ShapeTable`] and [`crate::bind::BoundOpBuilder`] already use for
/// their own per-record state, applied to the buffer table that already
/// existed here rather than to a wrapper minted to host the impl. Taking
/// the batch as `In` (rather than one `BoundOp` at a time) is what makes
/// `Second::In = First::Out` hold against `BoundOpBuilder::Out =
/// Vec<BoundOp>`, so this stage composes into the full
/// `shapes.and_then(builder).and_then(interpreter)` chain with no adapter.
pub struct Interpreter<'buffers, B: Deref<Target = [f32]> + Sync> {
    pub(super) buffers: RefCell<&'buffers mut [Option<B>]>,
    /// The f64 values of a norm's widened accumulation, beside the f32
    /// table, so an f64 island evaluates in f64 here as in every other loop.
    wide: RefCell<Vec<Option<Cow<'static, [f64]>>>>,
    /// The exact table beside the f32 table: a node whose element has an exact row is held here.
    exact: RefCell<Vec<Option<TypedBuffer>>>,
    /// Every int8 `BlockQuantize` node this interpreter has folded so far, keyed by the node whose
    /// buffer holds its packed bytes: a later batch's reader is refused against it, since the
    /// interpreter has no int8 dot and would read those bytes as f32.
    activation_layouts: RefCell<BTreeMap<NodeId, BlockLayout>>,
}

impl<'buffers, B: Deref<Target = [f32]> + Sync + From<Vec<f32>>> Interpreter<'buffers, B> {
    /// `buffers` is caller-owned scratch, one slot per program node — the
    /// same shape `prepare` already builds locally for [`evaluate`].
    /// `Interpreter` never allocates it, resizes it, or takes ownership of
    /// it. Generic over `B` (matching `run_node_into`'s bound) so the same
    /// interpreter drives both [`evaluate`]'s `Cow`-backed table (no
    /// redundant copy of an `Op::Input` block) and a plain `Vec<f32>` table.
    #[must_use]
    pub fn new(buffers: &'buffers mut [Option<B>]) -> Self {
        let exact = vec![None; buffers.len()];
        Self {
            buffers: RefCell::new(buffers),
            wide: RefCell::new(Vec::new()),
            exact: RefCell::new(exact),
            activation_layouts: RefCell::new(BTreeMap::new()),
        }
    }

    /// Reads a node's computed data back out of the buffer table. Separate
    /// from `Pipe::Out` on purpose: what this stage produced for the algebra
    /// (nothing — `Out = ()`) and what a caller later wants to read out of
    /// its own state are different questions, and this crate's algebra only
    /// answers the first one through `Pipe::call`.
    #[must_use]
    pub fn get(&self, node: NodeId) -> Option<Vec<f32>> {
        self.buffers.borrow()[node.0 as usize]
            .as_deref()
            .map(<[f32]>::to_vec)
    }

    /// The element count of a node's slot, whichever table holds it: the word
    /// table here, or `exact` (the sibling table a caller owns beside it).
    #[must_use]
    pub fn slot_len(&self, exact: &[Option<TypedBuffer>], node: NodeId) -> Option<usize> {
        exact[node.0 as usize]
            .as_ref()
            .map(TypedBuffer::len)
            .or_else(|| {
                self.buffers.borrow()[node.0 as usize]
                    .as_deref()
                    .map(|words| words.len())
            })
    }

    /// The actual fold: written once, against a borrowed `&[BoundOp]` rather
    /// than an owned `Vec`, so a caller driving one node at a time (like
    /// [`evaluate`]) can pass a one-element slice (`core::slice::from_ref`)
    /// with no batch allocation at all — `Pipe::call` below is the only
    /// other caller, and it just hands this its owned `Vec` by reference
    /// (`&ready`), so the streaming chain's batch contract (`In =
    /// Vec<BoundOp>`, required for `Second::In = First::Out` against
    /// [`crate::bind::BoundOpBuilder`]'s `Out`) and `evaluate`'s no-alloc
    /// per-node path both bottom out in this one written-once loop.
    fn fold(&self, ready: &[BoundOp]) -> Result<(), TensorError> {
        for resolved in ready {
            super::run_int8_activation_dot::refuse_quantized_activation_reader(
                resolved,
                &self.activation_layouts.borrow(),
            )?;
            self.activation_layouts.borrow_mut().extend(
                super::run_int8_activation_dot::quantized_activation_layouts(
                    core::slice::from_ref(resolved),
                ),
            );
            if self.fold_island(resolved)? {
                continue;
            }
            let mut output = vec![0.0f32; resolved.output_len()];
            // `state_out` (ROW 547, `docs/discipline.md`): `GatedDeltaNet`'s
            // own second output. `Vec::new()` costs nothing until
            // `run_gated_delta_net` actually fills it (every other kind
            // leaves it untouched), and the resolved kind decides whether the
            // sink is read below, not the allocation itself.
            let mut gdn_state = Vec::new();
            let mut moe_topk_extra = Vec::new();
            let mut round_extra: Vec<Vec<f32>> = Vec::new();
            {
                let buffers = self.buffers.borrow();
                run_node_into_with_round_sink(
                    resolved,
                    *buffers,
                    &self.exact.borrow(),
                    None,
                    None,
                    None,
                    cpu_executes(false),
                    &mut output,
                    Some(&mut gdn_state),
                    Some(&mut moe_topk_extra),
                    Some(&mut round_extra),
                    UNPLANNED_KERNEL_POLICY,
                )?;
                #[cfg(feature = "instrument")]
                record_bound_op_operand_access(resolved, *buffers);
            }
            let mut buffers = self.buffers.borrow_mut();
            let element = super::compute_element::ComputeElement::of(resolved.dtype);
            super::exact_store::step(resolved, element, &mut output, &mut self.exact.borrow_mut())?;
            (*buffers)[resolved.node.0 as usize] = Some(B::from(output));
            if let BoundOpKind::GatedDeltaNet { state_out, .. } = &resolved.kind {
                (*buffers)[state_out.0 as usize] = Some(B::from(gdn_state));
            }
            if let Some(extras) = moe_topk_extras(
                resolved.node,
                &resolved.kind,
                resolved.extents.iter().product::<u64>() as usize,
                &moe_topk_extra,
            )? {
                for (extra_node, values) in extras {
                    (*buffers)[extra_node.0 as usize] = Some(B::from(values.to_vec()));
                }
            }
            if let Some(extras) =
                cached_softmax_weights_extras(resolved.node, &resolved.kind, &moe_topk_extra)?
            {
                for (extra_node, values) in extras {
                    (*buffers)[extra_node.0 as usize] = Some(B::from(values.to_vec()));
                }
            }
            if let BoundOpKind::RoundBatchedReduce { round_outputs, .. } = &resolved.kind {
                for (extra_node, value) in round_outputs.iter().skip(1).zip(round_extra) {
                    (*buffers)[extra_node.0 as usize] = Some(B::from(value));
                }
            }
        }
        Ok(())
    }

    /// Runs `resolved` through the f64 island when it is one, reporting
    /// whether it did; the interpreter keeps every buffer, so nothing
    /// retires and the pools only ever hand out fresh storage.
    fn fold_island(&self, resolved: &BoundOp) -> Result<bool, TensorError> {
        let mut buffers = self.buffers.borrow_mut();
        let program_len = buffers.len();
        let island = float64_island::step(
            resolved,
            super::compute_element::ComputeElement::of(resolved.dtype),
            &buffers,
            &self.exact.borrow(),
            &mut self.wide.borrow_mut(),
            &mut Vec::new(),
            &mut Vec::new(),
            program_len,
        )?;
        let handled = island.live_buffers() > 0;
        if let Some(values) = island.into_f32() {
            (*buffers)[resolved.node.0 as usize] = Some(B::from(values));
        }
        Ok(handled)
    }
}

impl<B: Deref<Target = [f32]> + Sync + From<Vec<f32>>> Pipe for Interpreter<'_, B> {
    type In = ReadyBatch;
    type Out = ();
    type Err = TensorError;

    /// Folds a batch of ready nodes into the buffer table, in order — the
    /// same fold the buffer table already does one write at a time, just
    /// driven for every element of `ready` inside one call instead of one
    /// call per element. An empty `ready` is a no-op, not a special case.
    ///
    /// `In` stays `ReadyBatch` (owned) because that is what
    /// `BoundOpBuilder::Out` already is — changing it would break the
    /// `Second::In = First::Out` composition law the streaming chain relies
    /// on — but the owned batch is only ever borrowed from here down; see
    /// `Interpreter::fold`.
    fn call(&self, ready: ReadyBatch) -> impl Future<Output = Result<(), TensorError>> {
        async move { self.fold(&ready) }
    }
}

/// A fold's `output_axes`, split into the leading (outer) dims and the
/// innermost one (if any) — shared by [`run_reduce`] and `BoundOp::output_len`
/// so the two agree on shape by construction.
pub(super) fn output_axes_split(output_axes: &[u16]) -> (&[u16], Option<u16>) {
    match output_axes.split_last() {
        Some((last, leading)) => (leading, Some(*last)),
        None => (&[], None),
    }
}

/// Closed-form reads/distinct-touched accounting for one operand across a
/// bound op's own iteration space, given that operand's per-axis strides
/// (`Layout::stride` against `resolved.extents`, the same rank both share
/// throughout this module). An axis this operand broadcasts over
/// (`stride == 0`) is still visited by every position along it — the loop
/// nest re-reads the same element — so it contributes its full extent to
/// `reads` but only `1` (not `extent`) to `distinct`, since the same offset
/// resolves every time. A non-broadcast axis contributes its full extent to
/// both. `distinct` is therefore exact for an ordinary (gather-free)
/// operand, since a real tensor `Layout`'s strides never alias two distinct
/// coordinates onto the same offset outside of an explicit `stride == 0`
/// broadcast.
///
/// `O(rank)`, never `O(elements)` — every caller invokes this once per
/// bound-op evaluation (`cpu::record_bound_op_operand_access`), against the
/// UNSPLIT op's own extents, so a `BoundOp::split` chunk fan-out under
/// `evaluate_parallel` never re-derives this per chunk (that would double
/// count a broadcast operand's footprint once per chunk instead of once for
/// the whole node — see `instrument.rs`'s module comment on
/// `OperandAccess`).
#[cfg(any(feature = "instrument", test))]
pub(super) fn operand_access_footprint(extents: &[u64], strides: &[i64]) -> (u64, u64) {
    let mut reads: u64 = 1;
    let mut distinct: u64 = 1;
    for (&extent, &stride) in extents.iter().zip(strides) {
        reads *= extent;
        if stride != 0 {
            distinct *= extent;
        }
    }
    (reads, distinct)
}

/// Attributes one bound op's operand reads to their own source `NodeId`s,
/// once the op has finished running. Called from `evaluate_pooled`,
/// `evaluate_node_parallel`, and `Interpreter::fold` — the three places that
/// hold the UNSPLIT `BoundOp` right after `run_node_into`/`run_chunks_threaded`
/// returns — never from inside a per-chunk or per-element loop.
///
/// A gathered operand (`Some(lookup)`) cannot get its distinct-element count
/// from `operand_access_footprint`: which table row a gather touches is a
/// runtime index value, not a function of loop coordinate alone. Its real
/// count instead comes from the row-level witness `fill_gather_cursors`
/// already builds during execution (`instrument::commit_gather_operand_access`
/// reads it back), scaled by the table's own row width
/// (`Lookup::element_stride`) to report elements rather than rows.
#[cfg(feature = "instrument")]
pub(super) fn record_bound_op_operand_access<B: Deref<Target = [f32]>>(
    resolved: &BoundOp,
    buffers: &[Option<B>],
) {
    for (source, layout, gather, _) in resolved.operands() {
        let strides: Vec<i64> = (0..resolved.extents.len() as u16)
            .map(|axis| layout.stride(axis))
            .collect();
        let (reads, distinct) = operand_access_footprint(&resolved.extents, &strides);
        let total_elements = buffer_of(buffers, *source).map(<[f32]>::len).unwrap_or(0) as u64;
        match gather {
            Some(lookup) => {
                let row_width = lookup.element_stride.unsigned_abs();
                instrument::commit_gather_operand_access(*source, reads, row_width, total_elements);
            }
            None => {
                instrument::record_operand_access(*source, reads, distinct, total_elements);
            }
        }
    }
}

pub(super) fn operand_buffers<'a, B: Deref<Target = [f32]>>(
    resolved: &BoundOp,
    buffers: &'a [Option<B>],
    exact: &'a [Option<TypedBuffer>],
) -> Result<Vec<&'a [f32]>, TensorError> {
    resolved
        .operands()
        .iter()
        .map(|(source, _, _, _)| slot_words(buffers, exact, *source))
        .collect()
}

/// Per-step gather state for one operand: an incrementally-advanced offset
/// into the `indices` buffer (mirroring how a normal operand's own running
/// offset advances by a precomputed stride each step), plus what to do with
/// a fetched value once read. `E` is the index buffer's own element width
/// ([`Element::to_index`]); it defaults to `f32`, the f32 pipeline's only
/// width, so every existing call site naming `GatherCursor<'a>` keeps
/// compiling unchanged. [`fill_gather_cursors_typed`] is the only source of
/// `GatherCursor<'a, i64>`.
pub(super) struct GatherCursor<'a, E: Element = f32> {
    pub(super) source: IndexSource<'a, E>,
    pub(super) offset: i64,
    pub(super) stride: i64,
    pub(super) element_stride: i64,
    pub(super) extent: u64,
    /// the index run `collapse_gather_row` reads at `offset` was already
    /// checked to be an arithmetic progression for the previous row of a
    /// block sweep, which this row's cursor re-reads unchanged
    pub(super) progression_checked: bool,
}

/// Where a [`GatherCursor`] reads its index values from, picked once per
/// node from the index node's own table entry by [`index_source`]: the word
/// buffer (read through the cursor's element), or an exact table entry
/// (a [`TypedBuffer::Int32`] is read at its own width). Composes the word
/// table of [`buffer_of`] and the exact table of [`slot_words`]/[`slot_typed`].
#[derive(Clone, Copy)]
pub(super) enum IndexSource<'a, E: Element> {
    Words(&'a [E]),
    Exact(&'a TypedBuffer),
}

impl<E: Element> IndexSource<'_, E> {
    /// Reads the row `position` names through [`gathered_row`]'s checks on either source;
    /// `None` when `position` lies past the end of the index buffer.
    pub(super) fn gathered(
        &self,
        position: usize,
        nodes: (NodeId, NodeId),
        extent: u64,
    ) -> Result<Option<usize>, TensorError> {
        let raw = match self {
            Self::Words(words) => words.get(position).map(|word| word.to_index()),
            Self::Exact(TypedBuffer::Int32(values)) => {
                values.get(position).map(|value| value.to_index())
            }
            Self::Exact(held) => {
                return Err(TensorError::FormatMismatch {
                    node: nodes.0,
                    expected: E::DTYPE,
                    found: held.dtype(),
                });
            }
        };
        raw.map(|index| row_of_index(index, position, nodes, extent))
            .transpose()
    }

    fn read(&self, position: usize, node: NodeId) -> Result<Option<i64>, TensorError> {
        match self {
            Self::Words(words) => Ok(words[position].to_index()),
            Self::Exact(TypedBuffer::Int32(values)) => Ok(values[position].to_index()),
            Self::Exact(held) => Err(TensorError::FormatMismatch {
                node,
                expected: E::DTYPE,
                found: held.dtype(),
            }),
        }
    }
}

/// Picks the index source for `node` from its own table entry: an exact
/// [`TypedBuffer::Int32`] is read exactly, a word entry through the word
/// cursor, and any other exact element is `FormatMismatch` (expected: the
/// word reader's own element, as [`slot_words`] reports it). A node in neither
/// table is `NotLowerable`, as [`buffer_of`] reports it.
pub(super) fn index_source<'a, E: Element, B: Deref<Target = [E]>>(
    words: &'a [Option<B>],
    exact: &'a [Option<TypedBuffer>],
    node: NodeId,
) -> Result<IndexSource<'a, E>, TensorError> {
    match exact.get(node.0 as usize).and_then(Option::as_ref) {
        Some(held @ TypedBuffer::Int32(_)) => Ok(IndexSource::Exact(held)),
        Some(held) if words.get(node.0 as usize).is_none_or(Option::is_none) => {
            Err(TensorError::FormatMismatch {
                node,
                expected: E::DTYPE,
                found: held.dtype(),
            })
        }
        _ => buffer_of(words, node).map(IndexSource::Words),
    }
}

impl<E: Element> GatherCursor<'_, E> {
    /// Reads the next index, advances the cursor, and returns the offset
    /// contribution that index adds to the operand's own running offset — a
    /// real error, not a clamp or a wraparound, when the fetched index falls
    /// outside the gathered dim's extent.
    pub(super) fn fetch_and_advance(&mut self, node: NodeId) -> Result<i64, TensorError> {
        let contribution = self.contribution_at(self.offset, node)?;
        self.offset += self.stride;
        Ok(contribution)
    }

    /// The offset contribution the index `steps` positions past this cursor's start adds,
    /// read without advancing; the same checks as [`Self::fetch_and_advance`].
    fn peek(&self, steps: i64, node: NodeId) -> Result<i64, TensorError> {
        self.contribution_at(self.offset + steps * self.stride, node)
    }

    fn contribution_at(&self, position: i64, node: NodeId) -> Result<i64, TensorError> {
        let index = self.source.read(position as usize, node)?.ok_or(
            TensorError::GatherIndexNotIntegral {
                node,
                position: position as u64,
            },
        )?;
        if index < 0 || index as u64 >= self.extent {
            return Err(TensorError::GatherIndexOutOfRange {
                node,
                index,
                extent: self.extent,
            });
        }
        Ok(index * self.element_stride)
    }
}

/// Rewrites one output row's gather operands as plain affine spans when every gather operand's
/// fetched offsets across the `width` positions advance by one constant step: the operand then
/// reads `row_running + position * row_strides`, which the width kernels take, instead of one
/// cursor fetch per element. An index that is constant along the row (an embedding row, a
/// broadcast) is the zero-step case; a unit-step index run (a split of a trailing axis read back
/// through its own flat index) is the step-one case. Returns `false`, leaving the outputs
/// unspecified, when some operand's offsets are not an arithmetic progression, or any operand's
/// resulting base or stride is negative (the width kernels index with `usize`), so the caller
/// keeps its per-element cursor walk. An index out
/// of range is an error exactly as the cursor walk reports it.
///
/// A cursor with [`GatherCursor::progression_checked`] set reads the very index run the previous
/// row of a block sweep already had checked, so the width-long scan is skipped and only the first
/// two indices are re-read for the step.
pub(super) fn collapse_gather_row(
    node: NodeId,
    cursors: &[Option<GatherCursor<'_>>],
    running: &[i64],
    strides: &[i64],
    width: usize,
    row_running: &mut [i64],
    row_strides: &mut [i64],
) -> Result<bool, TensorError> {
    for (slot, cursor) in cursors.iter().enumerate() {
        let Some(cursor) = cursor else {
            if strides[slot] < 0 || running[slot] < 0 {
                return Ok(false);
            }
            row_running[slot] = running[slot];
            row_strides[slot] = strides[slot];
            continue;
        };
        let first = cursor.peek(0, node)?;
        let step = if cursor.stride == 0 || width < 2 {
            0
        } else {
            cursor.peek(1, node)? - first
        };
        if cursor.stride != 0 && !cursor.progression_checked {
            let mut previous = first + step;
            for position in 2..width as i64 {
                let current = cursor.peek(position, node)?;
                if current - previous != step {
                    return Ok(false);
                }
                previous = current;
            }
        }
        if strides[slot] + step < 0 || running[slot] + first < 0 {
            return Ok(false);
        }
        row_running[slot] = running[slot] + first;
        row_strides[slot] = strides[slot] + step;
    }
    Ok(true)
}

/// Fills one [`GatherCursor`] per operand that gathers (`None` for the
/// rest) into a caller-owned buffer, each initialized at `coordinate` and
/// advancing by `stride_dim`'s stride per step — `stride_dim` is `None`
/// where there is no per-step dimension at all (a scalar reduction's single
/// accumulator).
///
/// Writes into `cursors` in place rather than returning a fresh `Vec`: this
/// runs once per reduction step (up to ~1e6 times for a 1024^3 GEMM), and
/// `cursors` is the caller's reused scratch buffer, sized once to operand
/// count outside the hot loop (`proxima-tensor/docs/discipline.md` ROW 2).
///
/// Under the `instrument` feature, this is also the row-level witness point
/// for [`instrument::record_gather_row`]: seeding a cursor already reads
/// this row's index value's OFFSET into the indices tensor
/// (`gather_access.index_layout.offset_of(coordinate)`) as part of normal,
/// already-paid-for addressing, so reading the raw index value itself here
/// too — once per row, never per element `fetch_and_advance` steps through —
/// piggybacks on that instead of adding a second traversal.
pub(super) fn fill_gather_cursors<'a, B: Deref<Target = [f32]>>(
    resolved: &BoundOp,
    buffers: &'a [Option<B>],
    exact: &'a [Option<TypedBuffer>],
    coordinate: &[u64],
    stride_dim: Option<u16>,
    cursors: &mut [Option<GatherCursor<'a>>],
) -> Result<(), TensorError> {
    for (slot, (source, _, gather, _)) in cursors.iter_mut().zip(resolved.operands()) {
        #[cfg(not(feature = "instrument"))]
        let _ = source;
        *slot = gather
            .as_ref()
            .map(|gather_access| -> Result<GatherCursor<'a>, TensorError> {
                let index_source = index_source(buffers, exact, gather_access.indices)?;
                let offset = gather_access.index_layout.offset_of(coordinate);
                #[cfg(feature = "instrument")]
                {
                    if let Some(row_index) = index_source
                        .read(offset as usize, gather_access.indices)?
                        .filter(|row| *row >= 0)
                    {
                        instrument::record_gather_row(*source, row_index as u64);
                    }
                }
                Ok(GatherCursor {
                    source: index_source,
                    offset,
                    stride: stride_dim.map_or(0, |dim| gather_access.index_layout.stride(dim)),
                    element_stride: gather_access.element_stride,
                    extent: gather_access.extent,
                    progression_checked: false,
                })
            })
            .transpose()?;
    }
    Ok(())
}

/// [`fill_gather_cursors`]'s typed counterpart: sources each cursor's raw
/// index values from `index_buffers` — the canonical `i64` table
/// [`canonical_index_buffers`] builds once at execution start — rather than
/// the operand buffer table `fill_gather_cursors` reads from. The typed
/// evaluator's index nodes carry their own integer dtype, never the
/// program's compute dtype, so they cannot live in the same `buffers: &[T]`
/// table a gathered operand's own values do.
pub(super) fn fill_gather_cursors_typed<'a>(
    resolved: &BoundOp,
    index_buffers: &'a [Option<Vec<i64>>],
    coordinate: &[u64],
    stride_dim: Option<u16>,
    cursors: &mut [Option<GatherCursor<'a, i64>>],
) -> Result<(), TensorError> {
    for (slot, (source, _, gather, _)) in cursors.iter_mut().zip(resolved.operands()) {
        #[cfg(not(feature = "instrument"))]
        let _ = source;
        *slot = gather
            .as_ref()
            .map(
                |gather_access| -> Result<GatherCursor<'a, i64>, TensorError> {
                    let buffer = index_buffers[gather_access.indices.0 as usize]
                        .as_deref()
                        .ok_or(TensorError::NotLowerable {
                            node: gather_access.indices,
                            reason: "gather index buffer missing at evaluation time",
                        })?;
                    let offset = gather_access.index_layout.offset_of(coordinate);
                    #[cfg(feature = "instrument")]
                    {
                        let row_index = buffer[offset as usize];
                        if row_index >= 0 {
                            instrument::record_gather_row(*source, row_index as u64);
                        }
                    }
                    Ok(GatherCursor {
                        source: IndexSource::Words(buffer),
                        offset,
                        stride: stride_dim.map_or(0, |dim| gather_access.index_layout.stride(dim)),
                        element_stride: gather_access.element_stride,
                        extent: gather_access.extent,
                        progression_checked: false,
                    })
                },
            )
            .transpose()?;
    }
    Ok(())
}

/// Recomputes each operand's running byte offset for a fresh coordinate,
/// writing into the caller's reused `running` buffer instead of collecting a
/// new `Vec` — the per-position counterpart of [`fill_gather_cursors`].
pub(super) fn fill_running_offsets(resolved: &BoundOp, coordinate: &[u64], running: &mut [i64]) {
    for (slot, (_, view, _, _)) in running.iter_mut().zip(resolved.operands()) {
        *slot = view.offset_of(coordinate);
    }
}

/// A gather over exactly one operand whose body is a bare `Identity` and
/// whose operand is an outer-indexed, row-major slab (a 2-D embedding table
/// read by row, or an expert stack `[experts, out, in]` read as
/// `[tokens, out, in]`). Returns the source node and its lookup; any other
/// shape (second operand, extra body step, strided slab) falls back to the
/// ordinary f32 [`run_elementwise_dispatch`] path.
///
/// Shape only: whether the source is actually packed is
/// [`packed_gather_read`]'s question.
pub(super) fn quantized_gather_operand(resolved: &BoundOp) -> Option<(NodeId, bind::Lookup)> {
    if !matches!(resolved.kind, BoundOpKind::Elementwise { .. }) {
        return None;
    }
    let body = resolved.element_body();
    if body.steps.len() != 1 || body.steps[0].op != ScalarOp::Identity {
        return None;
    }
    let [(source, layout, Some(lookup), _)] = resolved.operands() else {
        return None;
    };
    let [_, slab_extents @ ..] = resolved.extents.as_slice() else {
        return None;
    };
    let slab_width: u64 = slab_extents.iter().product();
    if slab_extents.is_empty()
        || layout.base != 0
        || !is_row_major_slab(&layout.strides, slab_extents)
        || lookup.element_stride <= 0
        || slab_width != lookup.element_stride as u64
        || lookup.index_layout.strides.len() != resolved.extents.len()
        || lookup.index_layout.strides[1..]
            .iter()
            .any(|stride| *stride != 0)
    {
        return None;
    }
    Some((*source, lookup.clone()))
}

/// Whether `strides` walks one outer index per contiguous, row-major slab of
/// `slab_extents`: a zero outer stride (the lookup, not the layout, picks
/// the slab) followed by the row-major strides of the trailing extents. A
/// 2-D embedding table is the one-trailing-axis case; an expert stack
/// gathered into `[tokens, out, in]` is the two-trailing-axis case.
fn is_row_major_slab(strides: &[i64], slab_extents: &[u64]) -> bool {
    let Some((outer_stride, slab_strides)) = strides.split_first() else {
        return false;
    };
    let mut expected = 1i64;
    let row_major = slab_extents
        .iter()
        .rev()
        .zip(slab_strides.iter().rev())
        .all(|(extent, stride)| {
            let matches = *stride == expected;
            expected = expected.saturating_mul(*extent as i64);
            matches
        });
    *outer_stride == 0 && slab_strides.len() == slab_extents.len() && row_major
}

/// Accepts a [`quantized_gather_operand`] consumer whose source is a packed
/// weight in `quantized_weights` and whose slab width lands on the codec's
/// block boundary; returns the lookup and that weight's block.
///
/// This is the single definition shared by [`run_node_into`], which
/// dispatches such a consumer to the packed executor, and
/// [`non_primary_operand_reads`], which leaves exactly these consumers'
/// operands unmaterialized. Two definitions could disagree, leaving an
/// operand neither read packed nor dequantized.
pub(super) fn packed_gather_read<'weights, 'block>(
    resolved: &BoundOp,
    quantized_weights: Option<&'weights BTreeMap<NodeId, QuantizedBlock<'block>>>,
) -> Option<(bind::Lookup, &'weights QuantizedBlock<'block>)> {
    let (source, lookup) = quantized_gather_operand(resolved)?;
    let block = quantized_weights?.get(&source)?;
    quantized_gather_row_is_aligned(&lookup, block).then_some((lookup, block))
}

pub(super) fn quantized_gather_row_is_aligned(
    lookup: &bind::Lookup,
    block: &QuantizedBlock<'_>,
) -> bool {
    lookup.element_stride > 0
        && block
            .block_layout()
            .is_some_and(|(_, elements)| elements != 0)
}

/// Reads one fetched gather index as a row number through [`Element::to_index`], so a
/// fractional value is a typed error naming `nodes.0` and the buffer `position`, and a negative
/// or past-`extent` index is a [`TensorError::GatherIndexOutOfRange`] naming `nodes.1`, never a
/// truncating or saturating cast.
#[cfg(test)]
pub(super) fn gathered_row<E: Element>(
    raw: E,
    position: usize,
    nodes: (NodeId, NodeId),
    extent: u64,
) -> Result<usize, TensorError> {
    row_of_index(raw.to_index(), position, nodes, extent)
}

fn row_of_index(
    index: Option<i64>,
    position: usize,
    nodes: (NodeId, NodeId),
    extent: u64,
) -> Result<usize, TensorError> {
    let (index_node, range_node) = nodes;
    let index = index.ok_or(TensorError::GatherIndexNotIntegral {
        node: index_node,
        position: position as u64,
    })?;
    usize::try_from(index)
        .ok()
        .filter(|row| (*row as u64) < extent)
        .ok_or(TensorError::GatherIndexOutOfRange {
            node: range_node,
            index,
            extent,
        })
}

/// Reads the cached-attention `cached_len` operand as a live position count through
/// [`Element::to_index`]. No existing variant fits both failures: `NotRepresentable` needs a
/// dtype and `GatherIndexNotIntegral` names a gather position, so a fractional, non-finite or
/// negative value is a [`TensorError::NotLowerable`] naming `node`, never a wrapped `u64`.
fn live_cached_len<E: Element>(raw: E, node: NodeId) -> Result<u64, TensorError> {
    let index = raw.to_index().ok_or(TensorError::NotLowerable {
        node,
        reason: "cached attention's cached_len operand is not a whole number",
    })?;
    u64::try_from(index).map_err(|_| TensorError::NotLowerable {
        node,
        reason: "cached attention's cached_len operand is negative",
    })
}

/// [`quantized_gather_operand`]'s executor: one embedding row per output
/// row, decoded straight out of `block`'s own packed bytes into `output`'s
/// row slice — [`dequantize_row`] never sees, and never allocates, anything
/// but the [`bind::Lookup::element_stride`]-wide row a given index selects.
/// This is what keeps `token_embd.weight` off the owned-`Vec<f32>` path
/// `proxima_model_interop::bind::bind_dense_as`'s own doc used to require:
/// the full table stays exactly as packed as every other `Q4_K`/`Q5_K`/
/// `Q6_K`/`Q8_0` weight this crate already keeps resident, and only the rows
/// a real decode step actually asks for are ever turned into f32.
pub(super) fn run_embedding_gather_quantized<B: Deref<Target = [f32]>>(
    resolved: &BoundOp,
    buffers: &[Option<B>],
    exact: &[Option<TypedBuffer>],
    lookup: &bind::Lookup,
    block: &QuantizedBlock<'_>,
    output: &mut [f32],
) -> Result<(), TensorError> {
    let shape_error = || TensorError::NotLowerable {
        node: resolved.node,
        reason: "quantized embedding gather row width does not divide the output buffer evenly",
    };
    let dim = usize::try_from(lookup.element_stride).map_err(|_| shape_error())?;
    if dim == 0 || !output.len().is_multiple_of(dim) {
        return Err(shape_error());
    }
    let indices = index_source(buffers, exact, lookup.indices)?;
    #[cfg(feature = "instrument")]
    debug!(
        node = resolved.node.0,
        extent = lookup.extent,
        element_stride = dim,
        output_len = output.len(),
        "quantized embedding gather addressing"
    );
    let mut coordinate = vec![0u64; resolved.extents.len().max(1)];
    for (row, out_row) in output.chunks_exact_mut(dim).enumerate() {
        coordinate[0] = row as u64;
        let index_offset = usize::try_from(lookup.index_layout.offset_of(&coordinate))
            .map_err(|_| shape_error())?;
        let row_index = indices
            .gathered(index_offset, (resolved.node, resolved.node), lookup.extent)?
            .ok_or_else(shape_error)?;
        dequantize_row(resolved.node, block, row_index, dim, out_row).map_err(|_| shape_error())?;
        #[cfg(feature = "instrument")]
        if row == 0 {
            debug!(
                node = resolved.node.0,
                row_index,
                first = out_row.first().copied().unwrap_or(0.0),
                second = out_row.get(1).copied().unwrap_or(0.0),
                third = out_row.get(2).copied().unwrap_or(0.0),
                fourth = out_row.get(3).copied().unwrap_or(0.0),
                "quantized embedding gather first row"
            );
        }
    }
    Ok(())
}

pub(super) fn run_embedding_gather_expert_source<B: Deref<Target = [f32]>>(
    resolved: &BoundOp,
    buffers: &[Option<B>],
    exact: &[Option<TypedBuffer>],
    lookup: &bind::Lookup,
    source: ExpertSource<'_>,
    output: &mut [f32],
) -> Result<(), TensorError> {
    let dim = usize::try_from(lookup.element_stride).map_err(|_| TensorError::NotLowerable {
        node: resolved.node,
        reason: "expert gather element width does not fit host usize",
    })?;
    if dim == 0 || !output.len().is_multiple_of(dim) {
        return Err(TensorError::NotLowerable {
            node: resolved.node,
            reason: "expert gather output is not a whole number of expert rows",
        });
    }
    let indices = index_source(buffers, exact, lookup.indices)?;
    let coordinate_len = resolved.extents.len().max(1);
    let mut coordinate = vec![0u64; coordinate_len];
    let source_node = resolved
        .operands()
        .iter()
        .find_map(|(node, _, gather, _)| gather.as_ref().map(|_| *node))
        .unwrap_or(resolved.node);
    for (row, output_row) in output.chunks_exact_mut(dim).enumerate() {
        coordinate[0] = row as u64;
        let index_offset =
            usize::try_from(lookup.index_layout.offset_of(&coordinate)).map_err(|_| {
                TensorError::NotLowerable {
                    node: resolved.node,
                    reason: "expert gather index offset does not fit host usize",
                }
            })?;
        let expert_index = indices
            .gathered(
                index_offset,
                (resolved.node, source_node),
                source.entries().len() as u64,
            )?
            .ok_or(TensorError::NotLowerable {
                node: resolved.node,
                reason: "expert gather index buffer is shorter than its declared layout",
            })?;
        let entry =
            source
                .entries()
                .get(expert_index)
                .copied()
                .ok_or(TensorError::NotLowerable {
                    node: source_node,
                    reason: "expert index passed its extent check but names no entry",
                })?;
        let expected_elements = usize::try_from(entry.out_dim)
            .ok()
            .and_then(|out| {
                usize::try_from(entry.in_dim)
                    .ok()
                    .and_then(|input| out.checked_mul(input))
            })
            .ok_or(TensorError::NotLowerable {
                node: resolved.node,
                reason: "expert entry shape overflows host usize",
            })?;
        if expected_elements != dim {
            return Err(TensorError::ExpertSourceShapeMismatch {
                node: source_node,
                expert: expert_index as u32,
                entry_out: entry.out_dim,
                entry_in: entry.in_dim,
                expected_out: dim as u32,
                expected_in: 1,
            });
        }
        dequantize_row(resolved.node, &entry.block, 0, dim, output_row).map_err(|_| {
            TensorError::NotLowerable {
                node: resolved.node,
                reason: "expert gather entry cannot decode its declared row width",
            }
        })?;
    }
    Ok(())
}

/// One row's worth of dequantized elements, decoded directly from `block`'s
/// packed bytes at `row_index`'s byte offset — no allocation, no table-wide
/// pass. `dim` must be a multiple of the codec's own block width (`QK_K`
/// for the K-quant family, `QK8_0` for `Q8_0`); every real GGUF embedding
/// width this crate has bound (Qwen3's 1024 and 2560, both multiples of
/// 256) satisfies this, and a checkpoint whose embedding width does not is
/// reported here rather than silently mis-decoded.
pub(super) fn dequantize_row(
    node: NodeId,
    block: &QuantizedBlock<'_>,
    row_index: usize,
    dim: usize,
    output: &mut [f32],
) -> Result<(), TensorError> {
    let unaligned_row = || TensorError::NotLowerable {
        node,
        reason: "quantized embedding row width does not divide the codec's own block width",
    };
    if let QuantizedBlock::Int32(_) = block {
        unreachable!("integer index blocks never enter quantized dot")
    }
    if matches!(block, QuantizedBlock::Float32(_)) {
        return Err(unaligned_row());
    }
    let data = block.packed_bytes().ok_or_else(unaligned_row)?;
    let (block_bytes, block_elements) = block.block_layout().ok_or_else(unaligned_row)?;
    if block_elements == 0 || output.len() != dim {
        return Err(unaligned_row());
    }
    // decode the whole blocks the row spans, then take the row's own elements
    let first_element = row_index * dim;
    let first_block = first_element / block_elements;
    let end_block = (first_element + dim).div_ceil(block_elements);
    let span = data
        .get(first_block * block_bytes..end_block * block_bytes)
        .ok_or_else(unaligned_row)?;
    let offset = first_element - first_block * block_elements;
    let decoded = if offset == 0 && dim.is_multiple_of(block_elements) {
        block.dequantize(span, output)
    } else {
        let mut spanned = vec![0.0; (end_block - first_block) * block_elements];
        let outcome = block.dequantize(span, &mut spanned);
        output.copy_from_slice(&spanned[offset..offset + dim]);
        outcome
    };
    decoded
        .ok_or_else(unaligned_row)?
        .map(|_| ())
        .map_err(|_| unaligned_row())
}

/// A packed weight operand's own logical shape CAN be declared with its
/// contraction axis (or axes -- `wo`'s own `"ugdo->sugdo"` contracts THREE,
/// `u`,`g`,`d`, at once) declared FIRST (`spec.rs`'s `"ihd->shdi"`-style GQA
/// projections declare `wq` as `[embedding, heads, head_dim]`; `wo` as
/// `[u, g, d, embedding_out]`), in which case its physical GGUF bytes pack
/// the opposite way round: `row_count` whole rows back to back, each
/// `contraction_width` contiguous elements wide (`run_reduce_quantized`'s
/// own doc: "the physical weight row a given (h, d) pair needs is
/// h * head_dim + d, exactly GGUF's own on-disk row order"). An embedding
/// table declared `[vocab, embedding]`, or any weight declared with its
/// contraction axis LAST, has NO such mismatch -- that axis's canonical
/// stride is already 1, matching physical order exactly. Picking
/// "whichever axis has the largest stride" cannot tell these two
/// conventions apart GLOBALLY (confirmed the hard way: an early version of
/// this fix always treated the largest-stride axis as the contraction axis
/// and broke embedding-gather materialization, which declares `vocab`
/// first with the largest stride but needs NO conversion at all) -- the
/// robust source of truth is EVERY axis where this operand AND at least one
/// other operand of the SAME consumer both vary (the shared, dotted
/// dimensions a Multiply's own two operands agree on), not stride
/// magnitude. WITHIN that known set, canonical row-major composition
/// guarantees the group's own outermost (largest-stride) member's stride
/// IS the true combined `row_count` -- that narrower, axis-scoped use of
/// "largest stride" is sound precisely because the set was already proven
/// correct, not guessed. `contraction_width` is the PRODUCT of every
/// shared axis's own extent, read straight out of `computed.extents` since
/// each is one of the consumer's own iteration axes. `None` when this
/// operand has no consumer to derive a split from (a raw weight requested
/// directly as an output), no shared axis exists, or the resulting
/// `row_count` is `<= 1` (already physically contiguous there).
pub(super) fn packed_operand_row_shape(
    computed: &BoundOp,
    operand_index: usize,
) -> Option<(usize, usize)> {
    let operands = computed.operands();
    let (_, weight_layout, _, _) = operands.get(operand_index)?;
    let shared_axes: Vec<u16> = (0..computed.extents.len() as u16)
        .filter(|&axis| {
            computed.extents[axis as usize] > 1
                && weight_layout.stride(axis) != 0
                && operands
                    .iter()
                    .enumerate()
                    .any(|(other_index, (_, other_layout, _, _))| {
                        other_index != operand_index && other_layout.stride(axis) != 0
                    })
        })
        .collect();
    if shared_axes.is_empty() {
        return None;
    }
    let contraction_width: i64 = shared_axes
        .iter()
        .map(|&axis| computed.extents[axis as usize] as i64)
        .product();
    if contraction_width <= 1 {
        return None;
    }
    // Discriminator for "does this operand need converting AT ALL": the
    // contraction group's own innermost member's stride. Already `1` means
    // the group already sits at the physically fast/inner position (the
    // ordinary contraction-last convention every OTHER packed weight in
    // this crate uses) -- nothing to convert. Dropping this check when
    // generalizing from one contraction axis to a group regressed
    // `quantized_embedding_gather_matches_dequantized_reference_*` the hard
    // way: `row_count` reached via division is not automatically a safe
    // no-op just because it comes out `<= 1`, so this must be checked
    // BEFORE that division runs, not inferred from its result.
    let min_contraction_stride = shared_axes
        .iter()
        .map(|&axis| weight_layout.stride(axis))
        .min()
        .unwrap_or(1);
    if min_contraction_stride <= 1 {
        return None;
    }
    // NOT the largest stride among `shared_axes` -- see `omega::wgsl::
    // packed_row_shape`'s own doc for why that coincidence only holds for a
    // single-axis contraction group (`wq`/`wk`) and double-counts a
    // multi-axis group's own inner extents (`wo`'s real `u`,`g`,`d` group).
    // The general, correct derivation: every axis this operand actually
    // varies over (nonzero stride) is either part of the contraction group
    // or the row/output group, so `total_real_elements / contraction_width`
    // is exactly the row count regardless of which side is declared first.
    let total_real_elements: i64 = (0..computed.extents.len() as u16)
        .filter(|&axis| weight_layout.stride(axis) != 0)
        .map(|axis| computed.extents[axis as usize] as i64)
        .product();
    let row_count = total_real_elements / contraction_width;
    (row_count > 1).then_some((row_count as usize, contraction_width as usize))
}

/// [`evaluate_quantized_with_scratch`]'s own pre-materialization pass: if
/// `node` names a still-unbound (`buffers[node] == None`) entry in
/// `quantized_weights`, dequantizes its WHOLE buffer via [`dequantize_row`]
/// (`row_index: 0`, `dim` the node's own total element count -- a single
/// "row" spanning the entire tensor, exactly [`dequantize_row`]'s own
/// `row_bytes = (dim / block_elements) * block_bytes` arithmetic collapsed
/// to one call) and stores it. A no-op whenever `node` already has a
/// buffer or is not a quantized weight at all. Callers use this for requested
/// raw weights and consumers whose executors require floating point buffers.
///
/// `row_shape`, from [`packed_operand_row_shape`], is `Some((row_count,
/// contraction_width))` when a consumer's own [`Layout`] proves this
/// buffer's physical byte order is transposed relative to its declared
/// canonical shape (`wq`/`wk`/`wv`'s own case, see that function's doc) --
/// dequantizing row by row and scattering each row into its canonical
/// `[contraction, row]` position corrects it, matching what the consumer
/// (the elementwise/reduce interpreters, `bind.rs`'s own canonical
/// `Layout`) already assumes. `run_reduce_quantized`'s own fast path never
/// needs this: it only ever asks whether a `Layout::stride` is zero or not
/// (to classify batch vs. row axes), never its numeric value, so the
/// mismatched strides are invisible there -- this function is the one place
/// that materializes such a weight as an ordinary dense `f32` buffer, so
/// this is the one place the transpose belongs. `None` dequantizes flat, in
/// physical byte order unchanged -- this function's original, correct
/// behavior for anything (an embedding table, or a weight with no live
/// consumer at all) whose declared shape already matches its physical
/// layout.
pub(super) fn materialize_quantized_weight_output(
    node: NodeId,
    shapes: &shape::Shapes,
    quantized_weights: &BTreeMap<NodeId, QuantizedBlock>,
    row_shape: Option<(usize, usize)>,
    buffers: &mut [Option<Cow<'_, [f32]>>],
    pool: &mut Vec<Vec<f32>>,
) -> Result<(), TensorError> {
    if buffers[node.0 as usize].is_some() {
        return Ok(());
    }
    let Some(block) = quantized_weights.get(&node) else {
        return Ok(());
    };
    #[cfg(feature = "instrument")]
    debug!(
        node = node.0,
        elements = element_count(shapes.of(node)),
        "materializing quantized weight for requested output"
    );
    let mut dequantized = take_or_allocate(pool, element_count(shapes.of(node)));
    dequantize_weight_into(node, block, row_shape, &mut dequantized)?;
    buffers[node.0 as usize] = Some(Cow::Owned(dequantized));
    Ok(())
}

pub(super) fn dequantize_weight_into(
    node: NodeId,
    block: &QuantizedBlock<'_>,
    row_shape: Option<(usize, usize)>,
    output: &mut [f32],
) -> Result<(), TensorError> {
    let total = output.len();
    match row_shape {
        Some((row_count, contraction_width)) if row_count * contraction_width == total => {
            let mut row_values = vec![0.0f32; contraction_width];
            for row in 0..row_count {
                dequantize_row(node, block, row, contraction_width, &mut row_values)?;
                for (contraction_index, &value) in row_values.iter().enumerate() {
                    output[contraction_index * row_count + row] = value;
                }
            }
            Ok(())
        }
        _ => dequantize_row(node, block, 0, total, output),
    }
}

pub(super) fn run_top_fraction_select<B: Deref<Target = [f32]> + Sync>(
    resolved: &BoundOp,
    buffers: &[Option<B>],
    exact: &[Option<TypedBuffer>],
    output: &mut [f32],
) -> Result<(), TensorError> {
    let BoundOpKind::TopFractionSelect {
        operands,
        rows,
        has_keep_rows,
    } = &resolved.kind
    else {
        return Err(TensorError::NotLowerable {
            node: resolved.node,
            reason: "top-fraction select runner received another bound operation",
        });
    };
    let mut sources = operands
        .iter()
        .map(|(node, _, _, _)| slot_words(buffers, exact, *node));
    let scores = sources.next().ok_or(TensorError::Empty)??;
    let keep_count = sources.next().ok_or(TensorError::Empty)??;
    let keep_rows = if *has_keep_rows {
        Some(sources.next().ok_or(TensorError::Empty)??)
    } else {
        None
    };
    if scores.len() != *rows as usize || output.len() != scores.len() {
        return Err(TensorError::NotLowerable {
            node: resolved.node,
            reason: "top-fraction select operand length differs from its row count",
        });
    }
    let count = keep_count.first().copied().unwrap_or(0.0) as usize;
    rank_select_mask(scores, count, keep_rows, output);
    Ok(())
}

fn rank_select_mask(
    scores: &[f32],
    keep_count: usize,
    keep_rows: Option<&[f32]>,
    output: &mut [f32],
) {
    let canonical = |value: f32| if value == 0.0 { 0.0 } else { value };
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|left, right| {
        canonical(scores[*right])
            .total_cmp(&canonical(scores[*left]))
            .then(left.cmp(right))
    });
    output.fill(0.0);
    for index in order.into_iter().take(keep_count.min(scores.len())) {
        output[index] = 1.0;
    }
    if let Some(keep) = keep_rows {
        for (slot, flag) in output.iter_mut().zip(keep) {
            *slot = slot.max(*flag);
        }
    }
}

#[cfg(test)]
mod rank_select_tests {
    use crate::Layout;
    use smallvec::SmallVec;

    use super::*;

    const TWELVE_SCORES: [f32; 12] = [0.5, 3.0, 1.5, 3.0, 0.1, 2.5, 0.9, 4.0, 1.1, 2.0, 0.3, 5.0];

    fn selected(scores: &[f32], keep_count: usize, keep_rows: Option<&[f32]>) -> Vec<usize> {
        let mut output = vec![0.0_f32; scores.len()];
        rank_select_mask(scores, keep_count, keep_rows, &mut output);
        output
            .iter()
            .enumerate()
            .filter(|(_, value)| **value == 1.0)
            .map(|(index, _)| index)
            .collect()
    }

    #[test]
    fn rank_select_reference_twelve_scores() {
        let mut keep_first = [0.0_f32; 12];
        keep_first[0] = 1.0;
        assert_eq!(selected(&TWELVE_SCORES[..11], 3, None), vec![1, 3, 7]);
        assert_eq!(selected(&TWELVE_SCORES, 3, None), vec![1, 7, 11]);
        assert_eq!(
            selected(&TWELVE_SCORES, 3, Some(&keep_first)),
            vec![0, 1, 7, 11]
        );
        assert_eq!(selected(&TWELVE_SCORES, 0, None), Vec::<usize>::new());
        assert_eq!(
            selected(&TWELVE_SCORES, 99, None),
            (0..12).collect::<Vec<_>>()
        );
        assert_eq!(selected(&[1.0, -0.0, 0.0, -1.0], 2, None), vec![0, 1]);
    }

    #[test]
    fn rank_select_runner_reads_scores_then_keep_count() {
        let select = BoundOp::new(
            NodeId(9),
            DType::FLOAT32,
            vec![12],
            BoundOpKind::TopFractionSelect {
                operands: vec![
                    (
                        NodeId(0),
                        Layout {
                            base: 0,
                            strides: SmallVec::from_slice(&[1]),
                        },
                        None,
                        None,
                    ),
                    (
                        NodeId(1),
                        Layout {
                            base: 0,
                            strides: SmallVec::new(),
                        },
                        None,
                        None,
                    ),
                ],
                rows: 12,
                has_keep_rows: false,
            },
        );
        let mut buffers: Vec<Option<Vec<f32>>> = vec![None; 10];
        buffers[0] = Some(TWELVE_SCORES.to_vec());
        buffers[1] = Some(vec![3.0]);
        let Ok(mask) = run_node(&select, &buffers) else {
            panic!("the top-fraction select runs");
        };
        assert_eq!(mask.len(), 12, "a vacuous mask proves nothing");
        let chosen: Vec<usize> = (0..12).filter(|row| mask[*row] == 1.0).collect();
        assert_eq!(chosen, vec![1, 7, 11]);
    }
}

#[cfg(test)]
mod collapse_gather_row_tests {
    use super::*;

    const NODE: NodeId = NodeId(7);
    const HEAD_DIM: usize = 32;

    type CollapsedRow = (Vec<i64>, Vec<i64>);

    fn cursor(indices: &[f32], stride: i64, element_stride: i64, extent: u64) -> GatherCursor<'_> {
        GatherCursor {
            source: IndexSource::Words(indices),
            offset: 0,
            stride,
            element_stride,
            extent,
            progression_checked: false,
        }
    }

    fn collapse(
        cursors: &[Option<GatherCursor<'_>>],
        running: &[i64],
        strides: &[i64],
        width: usize,
    ) -> Result<Option<CollapsedRow>, TensorError> {
        let mut row_running = vec![0; running.len()];
        let mut row_strides = vec![0; running.len()];
        let collapsed = collapse_gather_row(
            NODE,
            cursors,
            running,
            strides,
            width,
            &mut row_running,
            &mut row_strides,
        )?;
        Ok(collapsed.then_some((row_running, row_strides)))
    }

    #[test]
    fn head_split_flat_index_becomes_a_unit_stride_span() {
        let flat_index: Vec<f32> = (0..384).map(|position| position as f32).collect();
        let head_five = &flat_index[5 * HEAD_DIM..];
        let cursors = [Some(cursor(head_five, 1, 1, 384))];

        let collapsed = collapse(&cursors, &[3072], &[0], HEAD_DIM).expect("indices are in range");

        assert_eq!(collapsed, Some((vec![3072 + 160], vec![1])));
    }

    #[test]
    fn embedding_row_index_constant_along_the_row_keeps_the_layout_stride() {
        let token_ids = [101.0_f32, 1996.0, 4937.0];
        let mut row = cursor(&token_ids, 0, 384, 30522);
        row.offset = 1;

        let collapsed = collapse(&[Some(row)], &[0], &[1], 384).expect("token id is in range");

        assert_eq!(collapsed, Some((vec![1996 * 384], vec![1])));
    }

    #[test]
    fn transposed_key_read_adds_the_layout_stride_to_a_constant_index() {
        let flat_index: Vec<f32> = (0..384).map(|position| position as f32).collect();
        let head_two_dim_nine = &flat_index[2 * HEAD_DIM + 9..];
        let cursors = [Some(cursor(head_two_dim_nine, 0, 1, 384))];

        let collapsed = collapse(&cursors, &[0], &[384], 8).expect("index is in range");

        assert_eq!(collapsed, Some((vec![73], vec![384])));
    }

    #[test]
    fn operand_without_a_gather_passes_through_unchanged() {
        let flat_index: Vec<f32> = (0..HEAD_DIM).map(|position| position as f32).collect();
        let cursors = [None, Some(cursor(&flat_index, 1, 1, 384))];

        let collapsed = collapse(&cursors, &[11, 0], &[1, 0], HEAD_DIM).expect("in range");

        assert_eq!(collapsed, Some((vec![11, 0], vec![1, 1])));
    }

    #[test]
    fn irregular_index_run_keeps_the_per_element_walk() {
        let shuffled = [0.0_f32, 1.0, 3.0, 4.0];
        let cursors = [Some(cursor(&shuffled, 1, 1, 8))];

        assert_eq!(collapse(&cursors, &[0], &[0], 4).expect("in range"), None);
    }

    #[test]
    fn descending_index_run_would_wrap_the_stride_so_it_is_not_collapsed() {
        let descending = [3.0_f32, 2.0, 1.0, 0.0];
        let cursors = [Some(cursor(&descending, 1, 1, 8))];

        assert_eq!(collapse(&cursors, &[0], &[0], 4).expect("in range"), None);
    }

    #[test]
    fn index_past_the_extent_is_reported_not_clamped() {
        let past_the_end = [382.0_f32, 383.0, 384.0];
        let cursors = [Some(cursor(&past_the_end, 1, 1, 384))];

        let error = collapse(&cursors, &[0], &[0], 3).expect_err("index 384 is out of range");

        assert!(matches!(
            error,
            TensorError::GatherIndexOutOfRange {
                node: NODE,
                index: 384,
                extent: 384
            }
        ));
    }
}

/// One key operand of a cached attention as the dense `[rows, kv_heads, pair_dim]` buffer the
/// streaming kernels take: borrowed when its layout already is that, gathered through the
/// layout's own base and strides when it is a half of a wider row. A non-unit innermost stride
/// is refused, since the kernels read each pair contiguously.
fn dense_key<'a>(
    buffer: &'a [f32],
    layout: &bind::Layout,
    rows: usize,
    kv_heads: usize,
    pair_dim: usize,
    node: NodeId,
) -> Result<Cow<'a, [f32]>, TensorError> {
    let refused = |reason: &'static str| TensorError::NotLowerable { node, reason };
    let [_, row_stride, head_stride, _, pair_stride] = layout.strides[..] else {
        return if layout.base == 0 && layout.strides.last().copied() == Some(1) {
            Ok(Cow::Borrowed(buffer))
        } else {
            Err(refused(
                "cached attention key operand is not a zero-based contiguous tail or a rank-5 score read",
            ))
        };
    };
    if pair_stride != 1 || row_stride < 0 || head_stride < 0 || layout.base < 0 {
        return Err(refused(
            "cached attention requires unit innermost, non-negative key strides",
        ));
    }
    if layout.base == 0
        && head_stride as usize == pair_dim
        && row_stride as usize == kv_heads * pair_dim
    {
        return Ok(Cow::Borrowed(buffer));
    }
    let out_of_range = refused("cached attention key operand reads past its own buffer");
    let mut dense = Vec::with_capacity(rows * kv_heads * pair_dim);
    for row in 0..rows {
        for head in 0..kv_heads {
            let start =
                layout.base as usize + row * row_stride as usize + head * head_stride as usize;
            dense.extend_from_slice(
                buffer
                    .get(start..start + pair_dim)
                    .ok_or(out_of_range.clone())?,
            );
        }
    }
    Ok(Cow::Owned(dense))
}

#[cfg(test)]
mod gather_cursor_element_tests {
    use super::*;

    const NODE: NodeId = NodeId(3);
    const ROW_WIDTH: i64 = 4;
    const TABLE_ROWS: u64 = 6;

    fn cursor_over<E: Element>(indices: &[E]) -> GatherCursor<'_, E> {
        GatherCursor {
            source: IndexSource::Words(indices),
            offset: 0,
            stride: 1,
            element_stride: ROW_WIDTH,
            extent: TABLE_ROWS,
            progression_checked: false,
        }
    }

    fn walk<E: Element>(
        mut cursor: GatherCursor<'_, E>,
        count: usize,
    ) -> Result<Vec<i64>, TensorError> {
        (0..count).map(|_| cursor.fetch_and_advance(NODE)).collect()
    }

    #[test]
    fn the_default_float_width_gathers_the_rows_it_names() {
        let cursor: GatherCursor<'_> = cursor_over(&[5.0, 0.0, 2.0]);

        assert_eq!(walk(cursor, 3).expect("in range"), vec![20, 0, 8]);
    }

    #[test]
    fn i32_indices_gather_the_rows_they_name() {
        assert_eq!(
            walk(cursor_over(&[5_i32, 0, 2]), 3).expect("in range"),
            vec![20, 0, 8]
        );
    }

    #[test]
    fn i64_indices_gather_the_rows_they_name() {
        assert_eq!(
            walk(cursor_over(&[5_i64, 0, 2]), 3).expect("in range"),
            vec![20, 0, 8]
        );
    }

    #[test]
    fn a_fractional_quantized_embedding_row_index_is_a_typed_error_naming_node_and_position() {
        let error = gathered_row(1.5, 6, (NODE, NODE), TABLE_ROWS).expect_err("1.5 is not a row");

        assert!(matches!(
            error,
            TensorError::GatherIndexNotIntegral {
                node: NODE,
                position: 6
            }
        ));
    }

    #[test]
    fn a_fractional_expert_index_is_a_typed_error_naming_node_and_position() {
        let error = gathered_row(1.5, 2, (NODE, NodeId(9)), 4).expect_err("1.5 is not an expert");

        assert!(matches!(
            error,
            TensorError::GatherIndexNotIntegral {
                node: NODE,
                position: 2
            }
        ));
    }

    #[test]
    fn a_negative_expert_index_is_out_of_range_not_expert_zero() {
        let error = gathered_row(-1.0, 3, (NODE, NodeId(9)), 4).expect_err("-1 names no expert");

        assert!(matches!(
            error,
            TensorError::GatherIndexOutOfRange {
                node: NodeId(9),
                index: -1,
                extent: 4
            }
        ));
        assert_eq!(
            gathered_row(3.0, 0, (NODE, NodeId(9)), 4).expect("expert 3 of 4"),
            3
        );
    }

    #[test]
    fn an_integral_cached_len_reads_as_the_same_position_count() {
        assert_eq!(live_cached_len(7.0, NODE).expect("7 positions"), 7);
        assert_eq!(live_cached_len(0.0, NODE).expect("empty cache"), 0);
    }

    #[test]
    fn a_fractional_cached_len_is_a_typed_error_naming_the_node() {
        let error = live_cached_len(2.5, NODE).expect_err("2.5 is not a position count");

        assert!(matches!(
            error,
            TensorError::NotLowerable { node: NODE, reason }
                if reason.contains("not a whole number")
        ));
    }

    #[test]
    fn a_negative_cached_len_is_a_typed_error_not_a_huge_count() {
        let error = live_cached_len(-1.0, NODE).expect_err("-1 positions is no length");

        assert!(matches!(
            error,
            TensorError::NotLowerable { node: NODE, reason } if reason.contains("negative")
        ));
    }

    #[test]
    fn a_fractional_float_index_is_a_typed_error_naming_node_and_position() {
        let cursor: GatherCursor<'_> = cursor_over(&[1.0, 1.5, 2.0]);

        let error = walk(cursor, 3).expect_err("1.5 is not a row");

        assert!(matches!(
            error,
            TensorError::GatherIndexNotIntegral {
                node: NODE,
                position: 1
            }
        ));
    }
}

#[cfg(test)]
mod exact_index_gather_tests {
    use super::*;
    use crate::bind::{BodyStep, ComposedBody, Layout, Lookup, StepArg};

    const TABLE_NODE: NodeId = NodeId(0);
    const INDEX_NODE: NodeId = NodeId(1);
    const ROUNDED_AWAY: usize = 16_777_217;
    const TABLE_ROWS: usize = ROUNDED_AWAY + 1;

    /// a table whose row `n` holds `n % 1000`, so rows 16_777_216 and 16_777_217 read 216 and 217
    fn row_labelled_table<E: Element>() -> Vec<E> {
        (0..TABLE_ROWS)
            .map(|row| E::from_index(row % 1000))
            .collect()
    }

    fn element_dtype<E: Element>(_witness: &[E]) -> DType {
        E::DTYPE
    }

    /// the output the table's label `label` produces, in the element type of `shape_of`
    fn labelled<E: Element>(label: usize, shape_of: &[E]) -> Vec<E> {
        vec![E::from_index(label); shape_of.len()]
    }

    /// one output element reading `table[indices[0]]`, the index node being `INDEX_NODE`
    fn gather_one_row(table_dtype: DType) -> BoundOp {
        let layout = Layout {
            base: 0,
            strides: smallvec::smallvec![0],
        };
        let lookup = Lookup {
            indices: INDEX_NODE,
            index_layout: layout.clone(),
            element_stride: 1,
            extent: TABLE_ROWS as u64,
        };
        let body = ComposedBody {
            steps: vec![BodyStep {
                op: ScalarOp::Identity,
                args: vec![StepArg::Operand(0)],
            }],
        };
        let operands = vec![(TABLE_NODE, layout, Some(lookup), None)];
        BoundOp::new(
            NodeId(2),
            table_dtype,
            vec![1],
            BoundOpKind::Elementwise { body, operands },
        )
    }

    #[test]
    fn an_exact_int32_index_above_the_word_mantissa_reads_its_own_row() {
        let table = row_labelled_table();
        let resolved = gather_one_row(element_dtype(&table));
        let words = vec![Some(table), None];
        let exact = vec![None, Some(TypedBuffer::Int32(vec![ROUNDED_AWAY as _]))];
        let mut output = vec![Default::default(); resolved.output_len()];

        run_node_into_with_round_sink(
            &resolved,
            &words,
            &exact,
            None,
            None,
            None,
            cpu_executes(false),
            &mut output,
            None,
            None,
            None,
            UNPLANNED_KERNEL_POLICY,
        )
        .expect("an exact Int32 index is a row index");

        assert_eq!(output, labelled(217, &output));
    }

    #[test]
    fn a_word_index_at_the_same_value_reads_the_row_it_rounds_to() {
        let table = row_labelled_table();
        let resolved = gather_one_row(element_dtype(&table));
        let words = vec![Some(table), Some(vec![Element::from_index(ROUNDED_AWAY)])];
        let exact = vec![None, None];
        let mut output = vec![Default::default(); resolved.output_len()];

        run_node_into_with_round_sink(
            &resolved,
            &words,
            &exact,
            None,
            None,
            None,
            cpu_executes(false),
            &mut output,
            None,
            None,
            None,
            UNPLANNED_KERNEL_POLICY,
        )
        .expect("the word index is in range");

        assert_eq!(output, labelled(216, &output));
    }
}
