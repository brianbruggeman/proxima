pub(crate) mod cache;
#[cfg(any(feature = "cuda-driver", test))]
pub(crate) mod gather_window;
use alloc::collections::BTreeMap;
use alloc::vec::Vec;
use crate::attention_geometry::{
    attention_form, attention_row_decision, effective_context_chunk_cap,
};

use proxima_numeric::DType;
use proxima_numeric::block_layout::BlockLayout;
pub use proxima_numeric::codec::Codec;
use proxima_numeric::int8_dot::{Int8DotShape, int8_dot_shape, level_exact_in};
use proxima_numeric::lane_run::LaneRun;
use proxima_numeric::row_block::{one_byte_codes, row_block_shape};
use proxima_numeric::run_plan::run_admits;
use proxima_numeric::{NumericPolicy, NumericRewrite, admit};
use proxima_tensor::Op;
#[cfg(feature = "instrument")]
use proxima_tensor::contraction_form_cause;
use proxima_tensor::{
    BoundOp, BoundOpKind, ContractionForm, ContractionLimits, ContractionTile, Executes, Form,
    Keep, Layout, Missing, NodeId, ProductContraction, ReduceInit, ReduceLimits, ScalarOp,
    StageGeometry, StagedMatvecOperands,
    Staging, StepArg, axis_ownership, contraction_form, dense_batched_contraction,
    gathered_operand_count, granted_limits, is_int8_run_layout, is_product_of,
    packed_dot_schedule, product_contraction,
    quantize_rule_is_served, unit_batched_product_contraction,
};

use crate::render::lowers;

use crate::epilogue::{broadcast_reduce_takes_block, reduce_block_width};
pub(crate) mod block_launch;
pub(crate) mod packed_row;
pub(crate) mod token_split;
pub(crate) mod tiled_tile;

use tiled_tile::{dense_batched_contraction_tile_for, tiled_contraction_tile_for};

use packed_row::{
    NO_PACKED_ROWS_REFUSAL, PackedRowBlock, PackedRowBlockRejection, Q4K_BLOCK_ELEMENTS,
    classify_packed_row_block_facts, level_reads_per_lane, level_stage_words, packed_row_body,
    packed_row_block_token_total, packed_row_header_hoist, scalar_run_read, typed_field_planned,
};

/// What buffer index `n` in `Kernel::bindings` is for, in dispatch order:
/// index `0..operands.len()` are inputs, then one `Indices` buffer per
/// gathered operand (in operand order), then the output, then the uniforms
/// blob (extents/strides/bases for this dispatch — see the module doc), then
/// — only when the op gathers — the fault buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Binding {
    Input(NodeId),
    /// Codec-specific payload bytes for a mixed expert source. The matching
    /// [`Self::ExpertDescriptors`] binding selects the byte span and decoder
    /// for each routed expert index.
    ExpertPayloads(NodeId),
    /// Per-expert codec and byte-span records for a mixed expert source.
    /// Kept separate from [`Self::ExpertPayloads`] so the payloads remain
    /// borrowed mapped ranges rather than one concatenated staging
    /// allocation.
    ExpertDescriptors(NodeId),
    /// The `indices` buffer a gathered operand fetches from.
    Indices(NodeId),
    Output(NodeId),
    Uniforms,
    /// Present only when `gather_count` is nonzero: a `gather_count`-long
    /// zero-initialized `atomic_uint` array. The kernel `atomic_fetch_max`s
    /// an out-of-range fetched index (plus one, so zero means "no fault")
    /// into its gathered operand's slot; the driver reads this back after
    /// dispatch and turns a nonzero slot into the same
    /// `TensorError::GatherIndexOutOfRange` `cpu::evaluate` would report —
    /// see `push_gather_fetch`'s doc for how the check is emitted.
    Fault,
    /// `CachedAttention`'s cross-threadgroup key-split scratch — present
    /// only when `cached_attention_merge_needed` admits
    /// `NumericRewrite::ContextSplitMerge`. The split kernel WRITES it
    /// (this binding replaces `Binding::Output` in that kernel's own
    /// `bindings` list, since the split no longer writes the op's real
    /// output directly); the merge kernel READS it. Not `NodeId`-keyed —
    /// unlike every other binding, this buffer has no program node of its
    /// own, so the identity a hazard tracker needs comes from
    /// `crate::metal`'s own scratch-buffer pointer, resolved outside
    /// `device_buffers` (see that crate's `BufferArena` scratch slot).
    Scratch,
}

pub fn is_cooperative_reduce_op(op: ScalarOp) -> bool {
    matches!(
        op,
        ScalarOp::Add | ScalarOp::Multiply | ScalarOp::Maximum | ScalarOp::Minimum
    )
}

pub fn reduction_dims(resolved: &BoundOp, output_axes: &[u16]) -> Vec<u16> {
    (0..resolved.extents.len() as u16)
        .filter(|dim| !output_axes.contains(dim))
        .collect()
}

const INLINE_REDUCTION_RANK: usize = 16;

/// [`reduction_dims`] without the heap allocation, for the per-dispatch
/// shape and cache-key paths that run once per encoded op: the axes live in
/// a stack array for any rank up to [`INLINE_REDUCTION_RANK`].
pub fn with_reduction_dims<Output>(
    resolved: &BoundOp,
    output_axes: &[u16],
    visit: impl FnOnce(&[u16]) -> Output,
) -> Output {
    let rank = resolved.extents.len();
    if rank > INLINE_REDUCTION_RANK {
        return visit(&reduction_dims(resolved, output_axes));
    }
    let mut axes = [0u16; INLINE_REDUCTION_RANK];
    let mut count = 0;
    for dim in (0..rank as u16).filter(|dim| !output_axes.contains(dim)) {
        axes[count] = dim;
        count += 1;
    }
    visit(&axes[..count])
}

pub fn gather_count(resolved: &BoundOp) -> usize {
    gathered_operand_count(resolved)
}

/// Resolve one gather binding without materializing the entire slot table.
pub(crate) fn gather_slot(resolved: &BoundOp, index: usize) -> Option<usize> {
    let operands = resolved.operands();
    operands.get(index)?.2.as_ref()?;
    Some(
        operands[..index]
            .iter()
            .filter(|operand| operand.2.is_some())
            .count(),
    )
}

/// For each operand, `Some(slot)` if it gathers: `slot` is its position
/// among only the gathered operands, matching the order [`dispatch_bindings`]
/// appends `Indices` buffers and the order the `Uniforms` gather arrays are
/// packed in.
pub fn gather_slots(resolved: &BoundOp) -> Vec<Option<usize>> {
    let mut next = 0usize;
    resolved
        .operands()
        .iter()
        .map(|(_, _, gather, _)| {
            gather.as_ref().map(|_| {
                let slot = next;
                next += 1;
                slot
            })
        })
        .collect()
}

/// A route selected by the token axis has zero stride in contracted
/// dimensions, so one fetched expert index can be shared by all lanes. Any
/// nonzero stride would select different experts during the reduction and is
/// therefore kept on the serial path.
pub fn gather_is_reduction_invariant(resolved: &BoundOp, output_axes: &[u16]) -> bool {
    with_reduction_dims(resolved, output_axes, |reduce_dims| {
        resolved.operands().iter().all(|(_, _, lookup, _)| {
            lookup.as_ref().is_none_or(|lookup| {
                reduce_dims
                    .iter()
                    .all(|&dim| lookup.index_layout.stride(dim) == 0)
            })
        })
    })
}

/// The fold fields `lower` reads, shared by `Reduce` and `RoundBatchedReduce` (a batched reduce
/// is scheduled as its per-round fold: its extents and axes are round 0's own).
fn fold_fields(resolved: &BoundOp) -> Option<(Keep, ScalarOp, &[u16])> {
    match &resolved.kind {
        BoundOpKind::Reduce {
            keep,
            reduce_op,
            output_axes,
            ..
        }
        | BoundOpKind::RoundBatchedReduce {
            keep,
            reduce_op,
            output_axes,
            ..
        } => Some((*keep, *reduce_op, output_axes)),
        _ => None,
    }
}

/// Whether `resolved` is a `Keep::Reduce` fold (a `Reduce`, or a `RoundBatchedReduce` read as its
/// per-round fold) whose op is associative and commutative and whose gathered operands are
/// invariant over the reduction: the shape a cooperative lane fold may take.
pub(crate) fn reduce_shape_is_cooperative(resolved: &BoundOp) -> bool {
    match fold_fields(resolved) {
        Some((Keep::Reduce, reduce_op, output_axes)) => {
            is_cooperative_reduce_op(reduce_op)
                && gather_is_reduction_invariant(resolved, output_axes)
        }
        _ => false,
    }
}

/// Picks each op's reduce schedule (serial or tree) from its shape, `policy` and the device's `executes`; runs once after bind, on every backend.
///
/// Writes the reduce schedule onto every op in `ops`:[`BoundOp::reduce_admits_tree`] from the
/// shape and the device's fold-length limits, [`BoundOp::reduce_folds_as_tree`] from that plus
/// `policy`, tree width and the cost of splitting short strided sums across lanes.
/// A `RoundBatchedReduce` is scheduled as its per-round fold
/// (round 0's extents and axes), so a backend that renders it as round 0's `Reduce` copies the
/// two fields. Pure in its inputs and idempotent; run it after the last
/// rewrite of `ops`' extents, or the stored decision goes stale.
pub fn lower(ops: &mut [BoundOp], policy: NumericPolicy, executes: &Executes) {
    let limits = executes.reduce;
    let granted = admit(policy, NumericRewrite::TreeReduce).is_ok();
    for op in ops {
        let admits = reduce_shape_is_cooperative(op) && fold_length_admits(op, limits.as_ref());
        op.reduce_admits_tree = admits;
        op.reduce_folds_as_tree = admits
            && granted
            && tree_width_admits(limits.as_ref())
            && !prefer_adjacent_outputs(op, executes);
        op.reduce_width = reduce_width(op, executes, admits);
        op.reduce_unit_stride = op.reduce_is_unit_stride();
        op.reduce_unroll = reduce_unroll(op, limits.as_ref());
        op.reduce_epilogue_unroll = reduce_epilogue_unroll(op, limits.as_ref());
        op.reduce_lane_run = reduce_lane_run(op, executes);
        op.reduce_width = lane_run_width(op, executes);
        op.reduce_lane_major = block_launch::reduce_lane_major(op, executes);
        op.reduce_width = block_launch::lane_major_width(op, executes);
        if let BoundOpKind::GatedDeltaNet { head_k_dim, head_v_dim, .. } = &op.kind {
            // A partition holds one stripe of the state across all time steps.
            // Strict math and incomplete waves retain the scalar recurrence.
            const KEY_PARTS: u32 = 8;
            op.reduce_width = executes.wave_width.and_then(|width| {
                let wave = u64::from(width);
                (granted && width >= KEY_PARTS && width.is_power_of_two()
                    && *head_k_dim >= wave && head_k_dim.is_multiple_of(u64::from(KEY_PARTS))
                    && head_v_dim.is_multiple_of(wave))
                    .then_some(KEY_PARTS)
            });
        }
        op.attention_tile_rows = block_launch::attention_tile_rows(op, policy, executes);
        let staged = staged_matvec_schedule(op, policy, executes);
        op.staged_matvec_rows = staged.as_ref().map(|(rows, _, _, _)| *rows);
        op.staged_matvec_in_group_memory =
            staged.as_ref().is_some_and(|(_, in_group, _, _)| *in_group);
        op.staged_matvec_per_gather_slot =
            staged.as_ref().is_some_and(|(_, _, per_slot, _)| *per_slot);
        op.staged_matvec_operands = staged.map(|(_, _, _, operands)| operands);
        op.activation_rows_per_fold = executes
            .activation_rows_per_fold
            .and_then(|limit| packed_row_activation_rows(op, limit, executes.contraction));
        op.attention_per_query_head_grid = attention_per_query_head_grid(op, executes);
        op.attention_splits = attention_splits(op, policy, executes);
        op.attention_form = attention_form(op, policy, executes);
        op.attention_row_decision = attention_row_decision(op, executes);
        write_block_quantize_schedule(op, executes);
        let slot = contraction_slot(op);
        let product = slot.and_then(|slot| unit_batched_product_contraction(op, slot));
        op.contraction_form = product
            .as_ref()
            .map(|facts| contraction_form(facts, executes));
        op.contraction_weight_stage =
            slot.and_then(|slot| contraction_weight_stage(op, slot, policy, executes));
        let batched = dense_batched_tile(op);
        op.batched_contraction_form = batched
            .as_ref()
            .map(|tile| contraction_form(tile, executes));
        write_contraction_tile(op, policy, executes);
        debug_rowwise_contraction(op, "contraction_form", product.as_ref(), executes);
        write_row_tile(op, executes);
        if batched.is_some() {
            debug_rowwise_contraction(op, "batched_contraction_form", batched.as_ref(), executes);
        }
        let (k_split, k_split_rows, lane_run_bytes) = packed_row_schedule(op, policy, executes);
        op.packed_row_k_split = k_split;
        op.packed_row_lane_run_bytes = lane_run_bytes;
        let (rows, block, refusal) = packed_row_admission(op, executes);
        op.packed_row_rows = rows.map(|preferred| {
            // Every feature adds an accumulator for each live activation.
            // Keep narrow byte runs spread across at least two waves of work.
            let (Some(block), Some(wave), Some(_)) =
                (block.as_ref(), executes.wave_width, lane_run_bytes)
            else {
                return preferred;
            };
            let features = block.feature_axes.iter().fold(1_u64, |count, &axis| {
                count.saturating_mul(op.extents[axis as usize])
            });
            const MIN_WAVES: u64 = 2;
            const PAIRED_FEATURES: u32 = 2;
            if features <= u64::from(wave) * u64::from(preferred) * MIN_WAVES {
                1
            } else if packed_row_block_token_total(block, &op.extents) > 1 {
                preferred.min(PAIRED_FEATURES)
            } else {
                preferred
            }
        });
        op.packed_row_block = block;
        op.cooperative_dispatch = cooperative_dispatch(op, executes);
        op.packed_row_header_hoist = packed_row_header_hoist(op, executes);
        op.packed_row_body = op.packed_row_block.as_ref()
            .map(|block| packed_row_body(op, block, executes));
        op.packed_row_simdgroup_rows = op.packed_row_rows.map(|rows| k_split_rows.unwrap_or(rows));
        if let Some(split) = multi_run_split(op, executes) {
            op.packed_row_k_split = Some(split);
            op.packed_row_rows = Some(1);
            op.packed_row_simdgroup_rows = Some(1);
        } else if let (Some(block), Some(lanes), Some(rows)) =
            (op.packed_row_block.as_ref(), executes.wave_width, op.packed_row_rows)
            && packed_row_block_token_total(block, &op.extents) == PAIRED_ACTIVATIONS
            && paired_affine_sweep(op, op.extents[block.reduce_dim], lanes).is_some()
        {
            // Two unpacked vectors per feature increase live register demand.
            let rows = rows.min(AFFINE_PAIR_FEATURES);
            op.packed_row_rows = Some(rows);
            op.packed_row_simdgroup_rows = Some(rows);
        } else if let Some(rows) = routed_prefill_rows(op, executes) {
            (op.packed_row_rows, op.packed_row_simdgroup_rows) = (Some(rows), Some(rows));
        }
        op.packed_row_refusal = refusal;
        op.packed_row_level_stage_words = packed_row_level_stage_words(op, executes);
        op.cpu_packed_dot = packed_dot_schedule(op, policy, executes);
        write_elementwise_plan(op, executes);
        write_static_reduce_extents(op, executes);
    }
}

/// Whether a `Reduce` takes the cooperative kernel structure: a dense contraction tile always
/// does (its tile launch never reads the generic fold's length rules), a tiled tile, a packed-row
/// block, a broadcast epilogue or a mixed-source expert read does when the shape admits a tree
/// fold, and any other reduce when it folds as a tree. A tiled tile counts only when its weight
/// stage (the override, else the lowered stage) is a layout the device computes in
/// ([`Executes::computes_in`]), the check the tiled reader makes after the tile is written. `None`
/// for every other op. Reads the tile, the packed-row block and the schedule fields written above
/// it in [`lower`].
fn cooperative_dispatch(op: &BoundOp, executes: &Executes) -> Option<bool> {
    let (BoundOpKind::Reduce {
        epilogue_broadcast_axes,
        ..
    }
    | BoundOpKind::RoundBatchedReduce {
        epilogue_broadcast_axes,
        ..
    }) = &op.kind
    else {
        return None;
    };
    let tile = op.contraction_tile;
    if tile.is_some_and(|tile| tile.plain_weight) {
        return Some(true);
    }
    let override_stage = executes
        .contraction
        .and_then(|limits| limits.tiled.weight_stage_override);
    let stage = override_stage.or(match op.contraction_weight_stage {
        Some(Codec::Scalar(layout)) => Some(layout),
        _ => None,
    });
    let tile_stages =
        tile.is_some() && stage.is_some_and(|layout| executes.computes_in(&layout).is_some());
    let special = tile_stages
        || !epilogue_broadcast_axes.is_empty()
        || op.packed_row_block.is_some()
        || op.mixed_expert_source;
    Some(if special {
        op.reduce_admits_tree
    } else {
        op.reduce_folds_as_tree
    })
}

/// For a sum using at most a quarter of a wave, let adjacent lanes own
/// adjacent outputs when the trailing axis supplies at least one full
/// wave of outputs per lane. This avoids a cross-lane sum for each output.
fn prefer_adjacent_outputs(op: &BoundOp, executes: &Executes) -> bool {
    const MAX_ACTIVE_LANE_FRACTION_DENOMINATOR: u64 = 4;
    let Some(wave) = executes.wave_width.map(u64::from) else {
        return false;
    };
    let Some(limits) = executes.reduce else {
        return false;
    };
    let &[_, fold, width] = op.extents.as_slice() else {
        return false;
    };
    if limits.serial_min_outputs == 0
        || fold == 0
        || fold >= limits.serial_below_len
        || fold > wave / MAX_ACTIVE_LANE_FRACTION_DENOMINATOR
        || width < wave * wave
    {
        return false;
    }
    let Some((Keep::Reduce, ScalarOp::Add, [0, 2])) = fold_fields(op) else {
        return false;
    };
    let (BoundOpKind::Reduce {
        init: ReduceInit::Zero,
        out_scatter: None,
        out_layout,
        epilogue_broadcast_axes,
        ..
    }
    | BoundOpKind::RoundBatchedReduce {
        init: ReduceInit::Zero,
        out_scatter: None,
        out_layout,
        epilogue_broadcast_axes,
        ..
    }) = &op.kind
    else {
        return false;
    };
    epilogue_broadcast_axes.is_empty()
        && out_layout.stride(2) == 1
        && op.operands().iter().all(|(_, layout, gather, format)| {
            gather.is_none() && format.is_none() && matches!(layout.stride(2), 0 | 1)
        })
}

/// Lanes that cooperate on one output of an admitted `Keep::Reduce` fold or one attention row of
/// a `CachedSoftmaxWeights`: the device's wave width, widened by [`reduce_block_width`] to one
/// lane per `reduce_elements_per_lane` reduced elements (the softmax's `cached_key_rows`) within
/// the cap the device states for the op's shape (the broadcast cap for a single-row
/// broadcast-epilogue reduce, the wide cap otherwise). `None` for any other op or a device that
/// states no wave width.
fn reduce_width(op: &BoundOp, executes: &Executes, admits: bool) -> Option<u32> {
    let (wave, cap, total) = match &op.kind {
        BoundOpKind::Reduce {
            keep: Keep::Reduce,
            output_axes,
            ..
        } => {
            let wave = executes.wave_width.filter(|_| admits)?;
            let cap = if broadcast_reduce_takes_block(op) {
                executes.reduce_broadcast_cap
            } else {
                executes.reduce_wide_cap
            };
            let total = (0..op.extents.len() as u16)
                .filter(|dim| !output_axes.contains(dim))
                .map(|dim| op.extents[usize::from(dim)])
                .product();
            (wave, cap, total)
        }
        BoundOpKind::CachedSoftmaxWeights {
            cached_key_rows, ..
        } => (
            executes.wave_width?,
            executes.reduce_wide_cap,
            *cached_key_rows,
        ),
        BoundOpKind::MoeTopK { .. } => return block_launch::moe_block_width(op, executes),
        BoundOpKind::TopFractionSelect { .. } => return executes.selection_width,
        BoundOpKind::CachedAttention { .. } => {
            return block_launch::attention_block_width(op, executes);
        }
        _ => return None,
    };
    let per_lane = executes.reduce_elements_per_lane.filter(|per| *per > 0);
    let (Some(cap), Some(per_lane)) = (cap, per_lane) else {
        return Some(wave);
    };
    let width = reduce_block_width(total, u64::from(per_lane), u64::from(wave), u64::from(cap));
    u32::try_from(width).ok()
}

/// Elements per lane the cooperative accumulate loop batches: the device's
/// `ReduceLimits::cooperative_unroll` when it is above 1, for an admitted cooperative reduce whose
/// operands all load plain (no format, no gather); `None` keeps the one-load-per-trip loop.
fn reduce_unroll(op: &BoundOp, limits: Option<&ReduceLimits>) -> Option<u32> {
    let plain = op.operand_formats().all(|format| format.is_none()) && gather_count(op) == 0;
    reduce_epilogue_unroll(op, limits).filter(|_| plain)
}

/// The same device unroll for an admitted cooperative reduce regardless of its main operands'
/// formats or gathers: the broadcast epilogue prefetch reads only the epilogue's operands.
fn reduce_epilogue_unroll(op: &BoundOp, limits: Option<&ReduceLimits>) -> Option<u32> {
    let unroll = limits
        .and_then(|limits| limits.cooperative_unroll)
        .filter(|unroll| *unroll > 1)?;
    let is_reduce = matches!(op.kind, BoundOpKind::Reduce { .. });
    op.reduce_width
        .filter(|_| is_reduce)
        .and_then(|_| u32::try_from(unroll).ok())
}

/// Elements one lane decodes per step of the lone block-format operand of a cooperative reduce:
/// the block's elements over the device's wave width, when the op is a unit-stride fold with no
/// broadcast epilogue whose operand is contiguous over a whole number of blocks
/// ([`BoundOp::reduce_lane_block_elements`]), the device takes no mixed expert sources, and the
/// run divides the block, exceeds 1 and stays inside one scale run and sub-block of the format
/// (`run_admits`). `None` keeps the per-element decode.
fn reduce_lane_run(op: &BoundOp, executes: &Executes) -> Option<u32> {
    let wave = executes
        .wave_width
        .filter(|_| !executes.unsafe_expert_sources)?;
    let elements = u32::from(
        op.reduce_lane_block_elements()
            .filter(|_| op.reduce_unit_stride)?,
    );
    let run = elements
        .checked_div(wave)
        .filter(|run| run * wave == elements && *run > 1)?;
    let format = op
        .operand_formats()
        .flatten()
        .find(|format| format.block_layout().is_some())?;
    run_admits(&format, u16::try_from(run).ok()?).then_some(run)
}

/// The width a lane-run op reduces at: the device's wave, one lane per run so the wave spans one
/// block. Any other op keeps the width [`reduce_width`] chose.
fn lane_run_width(op: &BoundOp, executes: &Executes) -> Option<u32> {
    match (op.reduce_lane_run, op.reduce_width) {
        (Some(_), Some(_)) => executes.wave_width,
        _ => op.reduce_width,
    }
}

/// Writes `reduce_static_extents` and `reduce_static_unrolled` onto a seeded, ungathered `Reduce`
/// that folds serially, when the device states `ReduceLimits::static_fold_unroll_below`: every
/// output extent but the outermost, then every reduced extent, each at least 1; a broadcast
/// epilogue is written by the cooperative kernel only, so it keeps the runtime fold. Any other op, and
/// a device that states none, keeps the runtime-extent fold.
fn write_static_reduce_extents(op: &mut BoundOp, executes: &Executes) {
    op.reduce_static_extents = None;
    op.reduce_static_unrolled = false;
    let Some(unroll_below) = executes
        .reduce
        .and_then(|limits| limits.static_fold_unroll_below)
    else {
        return;
    };
    let BoundOpKind::Reduce {
        init,
        output_axes,
        epilogue_broadcast_axes,
        ..
    } = &op.kind
    else {
        return;
    };
    if matches!(init, ReduceInit::FirstElement)
        || !epilogue_broadcast_axes.is_empty()
        || op.reduce_folds_as_tree
        || gather_count(op) != 0
    {
        return;
    }
    let Some(extents) = op.static_fold_extents() else {
        return;
    };
    let reduced_total: u64 = extents
        .get(output_axes.len().saturating_sub(1)..)
        .unwrap_or_default()
        .iter()
        .product();
    op.reduce_static_unrolled = reduced_total < unroll_below;
    op.reduce_static_extents = Some(extents);
}

/// Whether a cached attention launches one threadgroup per query head; `false` for any other op.
///
/// Holds below the split-at-scale knee, and past it when the shared form's
/// `query_groups * effective_context_chunk_cap * SIMD_WIDTH` lanes exceed the device's
/// [`Executes::attention_group_threads_max`] (a device stating none is never width-limited).
fn attention_per_query_head_grid(op: &BoundOp, executes: &Executes) -> bool {
    match &op.kind {
        BoundOpKind::CachedAttention {
            query_groups,
            head_dim,
            cached_key_rows,
            new_key_rows,
            ..
        } => {
            let below_knee = executes
                .attention_keys_per_split_at_scale
                .is_some_and(|knee| *cached_key_rows + *new_key_rows < u64::from(knee));
            let width_limited =
                executes
                    .attention
                    .zip(executes.wave_width)
                    .is_some_and(|(limits, wave_width)| {
                        let shared_width = *query_groups
                            * effective_context_chunk_cap(&limits, *query_groups, *head_dim)
                            * u64::from(wave_width);
                        executes
                            .attention_group_threads_max
                            .is_some_and(|limit| shared_width > u64::from(limit))
                    });
            below_knee || width_limited
        }
        _ => false,
    }
}

/// How many splits a cached attention's key range (`cached_key_rows + new_key_rows`, both bound
/// extents) is cut into, from the device's [`Executes::attention_keys_per_split`],
/// [`Executes::attention_keys_per_split_at_scale`] and `AttentionLimits::splits_max` (via [`Executes::attention`]): keys per
/// split rounded up, clamped to `1..=max`, with the small divisor below the at-scale knee. `Some(1)`
/// when `policy` does not admit `ContextSplitMerge`; `None` for any other op or a device stating
/// any of the three facts as `None`.
fn attention_splits(op: &BoundOp, policy: NumericPolicy, executes: &Executes) -> Option<u32> {
    let BoundOpKind::CachedAttention {
        cached_key_rows,
        new_key_rows,
        ..
    } = &op.kind
    else {
        return None;
    };
    if block_launch::states_split_fill(executes) {
        return block_launch::fill_splits(op, executes);
    }
    let small = u64::from(executes.attention_keys_per_split?);
    let at_scale = u64::from(executes.attention_keys_per_split_at_scale?);
    let max = executes.attention?.splits_max.max(1);
    if admit(policy, NumericRewrite::ContextSplitMerge).is_err() {
        return Some(1);
    }
    let keys = *cached_key_rows + *new_key_rows;
    let keys_per_split = if keys < at_scale { small } else { at_scale };
    u32::try_from(keys.div_ceil(keys_per_split.max(1)).clamp(1, max)).ok()
}

/// Why a block quantize cannot produce an activation in `layout`.
pub(crate) fn producer_missing(layout: &BlockLayout) -> Result<(), Missing> {
    if !is_int8_run_layout(layout) {
        return Err(Missing {
            piece: "a CUDA quantize device function rendered from this layout's EncodeRule: quantize_device writes the peak/127 rule for int8 byte runs as literals",
            file: file!(),
            line: line!(),
        });
    }
    if quantize_rule_is_served(layout) {
        return Ok(());
    }
    Err(Missing {
        piece: "a quantize device function for this layout's scale rule: quantize_device divides the peak by 127 and stores the sum",
        file: file!(),
        line: line!(),
    })
}

/// Writes the block-quantize schedule (`quantize_groups`, `quantize_block_width`,
/// `quantize_refusal`) onto a `BlockQuantize` op: the layout must be one a quantize device
/// function serves, its block bytes a whole number of the device's word bytes, and its source
/// dense; `quantize_refusal` names the first failed check. An admitted op takes the device's
/// `block_quantize_width`; a device stating none leaves the schedule unwritten.
fn write_block_quantize_schedule(op: &mut BoundOp, executes: &Executes) {
    op.quantize_groups = None;
    op.quantize_block_width = None;
    op.quantize_refusal = None;
    let BoundOpKind::BlockQuantize {
        layout, operands, ..
    } = &op.kind
    else {
        return;
    };
    let dense_source = operands
        .first()
        .is_some_and(|(_, layout, _, _)| layout.base == 0 && layout.strides.last() == Some(&1));
    // no word size stated: the output is f32 words, so `% 4`
    let word_bytes = executes
        .word_layout
        .map(|word| u64::from(word.width()) / 8)
        .filter(|bytes| *bytes > 0);
    let word_sized =
        word_bytes.map_or_else(|| layout.block_bytes % 4 == 0, |bytes| u64::from(layout.block_bytes).is_multiple_of(bytes));
    let refusal = if producer_missing(layout).is_err() {
        Some("block_quantize_layout")
    } else if !word_sized {
        Some("block_quantize_block_bytes_not_word_sized")
    } else if !dense_source {
        Some("block_quantize_source_not_dense")
    } else {
        None
    };
    if let Some(kind) = refusal {
        op.quantize_refusal = Some(kind);
        return;
    }
    let Some(width) = executes.block_quantize_width else {
        return;
    };
    let blocks = op.extents.iter().product::<u64>() / u64::from(layout.block_bytes);
    op.quantize_groups = Some(blocks * u64::from(layout.runs()));
    op.quantize_block_width = Some(width);
}

/// Writes the row tile (`row_tile_position`, `row_tile_rows`) onto an op: the last output
/// position every packed operand ignores, some unpacked operand varies along, and whose
/// extent is above 1, for a `Keep::Reduce` with no broadcast epilogue, no gather, a packed
/// operand, a non-empty reduction and flat packed rows that folds as a tree. The rows come
/// from `Executes::row_tile_rows`; a device stating none writes nothing.
fn write_row_tile(op: &mut BoundOp, executes: &Executes) {
    op.row_tile_position = None;
    op.row_tile_rows = None;
    let Some(rows) = executes.row_tile_rows else {
        return;
    };
    let BoundOpKind::Reduce {
        keep: Keep::Reduce,
        output_axes,
        epilogue_broadcast_axes,
        ..
    } = &op.kind
    else {
        return;
    };
    let quantized: Vec<Option<Codec>> = op.operand_formats().collect();
    let eligible = epilogue_broadcast_axes.is_empty()
        && gather_count(op) == 0
        && quantized.iter().any(Option::is_some)
        && !reduction_dims(op, output_axes).is_empty()
        && flat_packed_rows(op, &quantized)
        && op.reduce_folds_as_tree;
    if !eligible {
        return;
    }
    let operands = op.operands();
    let position = output_axes.iter().rposition(|&axis| {
        let packed_ignores = quantized
            .iter()
            .zip(operands)
            .filter(|(codec, _)| codec.is_some())
            .all(|(_, (_, layout, _, _))| layout.stride(axis) == 0);
        let unpacked_varies = quantized
            .iter()
            .zip(operands)
            .filter(|(codec, _)| codec.is_none())
            .any(|(_, (_, layout, _, _))| layout.stride(axis) != 0);
        packed_ignores && unpacked_varies && op.extents[axis as usize] > 1
    });
    op.row_tile_position = position.and_then(|position| u16::try_from(position).ok());
    if op.row_tile_position.is_some() {
        op.row_tile_rows = Some(rows);
    }
}

/// Whether `layout` reads element `gid` at `base + gid`: a non-negative base and strides that are
/// the row-major strides of `extents`, so the kernel needs no decoded coordinate for it.
pub(crate) fn dense_layout(layout: &Layout, extents: &[u64]) -> bool {
    if layout.base < 0 || layout.strides.len() != extents.len() {
        return false;
    }
    let mut expected_stride = 1_i64;
    for (extent, stride) in extents.iter().zip(layout.strides.iter()).rev() {
        if *stride != expected_stride {
            return false;
        }
        expected_stride = expected_stride.saturating_mul(*extent as i64);
    }
    true
}

/// The axes an elementwise kernel decodes its thread index into: every axis when an operand
/// gathers (the fetch reads every coordinate), else the axes a non-dense operand strides over,
/// leaving out extent-1 axes.
fn elementwise_decoded_axes(op: &BoundOp) -> Vec<usize> {
    let mut axes: Vec<usize> = if gather_count(op) > 0 {
        (0..op.extents.len()).collect()
    } else {
        op.operands()
            .iter()
            .filter(|(_, layout, _, _)| !dense_layout(layout, &op.extents))
            .flat_map(|(_, layout, _, _)| {
                layout
                    .strides
                    .iter()
                    .enumerate()
                    .filter_map(|(axis, stride)| (*stride != 0).then_some(axis))
            })
            .filter(|&axis| op.extents.get(axis) != Some(&1))
            .collect()
    };
    axes.sort_unstable();
    axes.dedup();
    axes
}

/// Whether the decode walks the axes by reciprocal multiply: there is an axis to decode and the
/// grid sits inside the device's `[min, max]` element window; a device stating no window never does.
fn elementwise_reciprocal_walk(total: u64, decoded: &[usize], executes: &Executes) -> bool {
    match (
        executes.elementwise_reciprocal_min,
        executes.elementwise_reciprocal_max,
    ) {
        (Some(min), Some(max)) => !decoded.is_empty() && (min..=max).contains(&total),
        _ => false,
    }
}

/// The coordinate width the grid decodes in: the device's narrow width while every element index
/// fits it, else eight bytes.
fn elementwise_coordinate_width(total: u64, narrow: u8) -> u8 {
    let capacity = 1_u128
        .checked_shl(u32::from(narrow) * 8)
        .unwrap_or(u128::MAX);
    if u128::from(total) < capacity {
        narrow
    } else {
        8
    }
}

/// A narrow grid alone cannot bound a strided view into a larger buffer.
/// Prove that the entire affine offset, including every partial sum, fits
/// the planned unsigned coordinate. Gathers add data-dependent offsets.
pub(crate) fn elementwise_narrow_offset(op: &BoundOp, position: usize) -> bool {
    if op.elementwise_coordinate_bytes != Some(size_of::<u32>() as u8)
        || op.elementwise_decoded_axes.is_none()
        || op.elementwise_dense_operands.get(position) != Some(&false)
    {
        return false;
    }
    let Some((_, layout, None, _)) = op.operands().get(position) else {
        return false;
    };
    let Ok(base) = u32::try_from(layout.base) else {
        return false;
    };
    layout.strides.len() == op.extents.len()
        && layout
            .strides
            .iter()
            .zip(&op.extents)
            .try_fold(base, |offset, (&stride, &extent)| {
                let stride = u32::try_from(stride).ok()?;
                let last = u32::try_from(extent.checked_sub(1)?).ok()?;
                offset.checked_add(last.checked_mul(stride)?)
            })
            .is_some()
}

/// Writes the elementwise plan (`elementwise_decoded_axes`, `elementwise_dense_operands`,
/// `elementwise_coordinate_bytes`, `elementwise_divmod_reciprocal`) onto an `Elementwise` or
/// `ElementwiseTwin` op when the device states a coordinate width; any other op, and a device that
/// states none, leaves the op unplanned.
fn write_elementwise_plan(op: &mut BoundOp, executes: &Executes) {
    op.elementwise_decoded_axes = None;
    op.elementwise_dense_operands = Vec::new();
    op.elementwise_coordinate_bytes = None;
    op.elementwise_divmod_reciprocal = false;
    let planned = matches!(
        op.kind,
        BoundOpKind::Elementwise { .. } | BoundOpKind::ElementwiseTwin { .. }
    );
    let Some(narrow) = executes.elementwise_coordinate_bytes.filter(|_| planned) else {
        return;
    };
    let decoded = elementwise_decoded_axes(op);
    let Ok(axes) = decoded
        .iter()
        .map(|&axis| u16::try_from(axis))
        .collect::<Result<Vec<u16>, _>>()
    else {
        return;
    };
    let total: u64 = op.extents.iter().product();
    op.elementwise_dense_operands = op
        .operands()
        .iter()
        .map(|(_, layout, _, _)| dense_layout(layout, &op.extents))
        .collect();
    op.elementwise_coordinate_bytes = Some(elementwise_coordinate_width(total, narrow));
    op.elementwise_divmod_reciprocal = elementwise_reciprocal_walk(total, &decoded, executes);
    op.elementwise_decoded_axes = Some(axes);
}


/// The weight slot and format of a two-operand `Reduce` with exactly one packed operand.
pub(crate) fn lone_packed_weight(op: &BoundOp) -> Option<(usize, Codec)> {
    match operand_pair(op)? {
        [Some(codec), None] => Some((0, codec)),
        [None, Some(codec)] => Some((1, codec)),
        _ => None,
    }
}

/// Whether `dtype` is a float the device computes in at least as wide as its word row, wider than
/// the narrow scalar-run layouts: the real-float activations the flat bodies render.
pub(crate) fn is_full_width_float(dtype: DType, executes: &Executes) -> bool {
    let (DType::Layout(layout), Some(word)) = (dtype, executes.word_layout) else {
        return false;
    };
    executes
        .computes_in(&layout)
        .is_some_and(|row| row.width() >= word.width())
}

/// Whether the layout is a whole-byte-code block read one block per lane: the pure checks of the
/// flat-block form's admission (`one_byte_codes`, and a scale that loads as one native value).
fn flat_byte_run_admitted(layout: &BlockLayout, executes: &Executes) -> bool {
    one_byte_codes(layout).is_ok() && typed_field_planned(&layout.scale, executes)
}

/// The K split and its rows per simdgroup for a packed-row matvec whose lane owns a scalar run:
/// `k_split_for(K / run, wave width, ceiling)`, `Some` only above 1.
fn packed_row_k_split(
    op: &BoundOp,
    output_axes: &[u16],
    codec: &Codec,
    executes: &Executes,
) -> Option<(u32, u32)> {
    let layout = scalar_run_read(*codec, executes)?;
    let run = u64::from(executes.packed_scalar_run?);
    let whole_bytes = run > 0 && (run * u64::from(layout.width())).is_multiple_of(8);
    let reduce_dim = *reduction_dims(op, output_axes).last()?;
    let units = op.extents[usize::from(reduce_dim)].checked_div(run)?;
    let split = k_split_for(
        units,
        u64::from(executes.wave_width?),
        executes.packed_k_split_max?,
    );
    let split = u32::try_from(split).ok().filter(|&split| split > 1)?;
    whole_bytes.then_some((split, executes.packed_rows_ksplit?))
}

// Long, narrow projections expose too few independent outputs. Split
// admitted lane runs only when the reduction permits a tree sum.
fn multi_run_split(op: &BoundOp, executes: &Executes) -> Option<u32> {
    let block = op.packed_row_block.as_ref()?;
    if !op.reduce_folds_as_tree || op.packed_row_simdgroup_rows.is_none() {
        return None;
    }
    // Count logical elements per lane. Packed affine runs can span a
    // fractional number of bytes per code, for both decode and verification.
    let run = match op.packed_row_body? {
        proxima_tensor::PackedRowBody::Planes => {
            let plan = proxima_numeric::run_plan::AffineRun::derive(block.codec, |_| true)?;
            plan.shifts.len() as u64
        }
        proxima_tensor::PackedRowBody::FlatByteRun
            if packed_row_block_token_total(block, &op.extents) > 1 =>
        {
            u64::from(op.packed_row_lane_run_bytes?)
        }
        _ => return None,
    };
    projection_split(op, executes, &block.feature_axes, block.reduce_dim, run)
}

fn projection_split(
    op: &BoundOp,
    executes: &Executes,
    feature_axes: &[u16],
    reduce_dim: usize,
    run: u64,
) -> Option<u32> {
    const SWEEPS_PER_GROUP: u64 = 8;
    let wave = u64::from(executes.wave_width?);
    let features = feature_axes.iter().try_fold(1_u64, |count, &axis| {
        count.checked_mul(op.extents[axis as usize])
    })?;
    let k = op.extents[reduce_dim];
    if features > k / SWEEPS_PER_GROUP || features > wave * wave / 2 {
        return None;
    }
    let sweeps = k.checked_div(run)?.checked_div(wave)?;
    let split = k_split_for(sweeps, SWEEPS_PER_GROUP, executes.packed_k_split_max?);
    u32::try_from(split).ok().filter(|&groups| groups > 1)
}

/// The K split, its rows per simdgroup and the lane-run bytes of a two-operand `Reduce` with one
/// packed operand, from the weight's own layout, the policy and the device's packed-row knobs.
/// The body must render a plain float product at one activation row; a lane run additionally
/// needs both numeric grants, no K split, and a layout `LaneRun::derive` accepts.
fn packed_row_schedule(
    op: &BoundOp,
    policy: NumericPolicy,
    executes: &Executes,
) -> (Option<u32>, Option<u32>, Option<u32>) {
    let BoundOpKind::Reduce {
        keep: Keep::Reduce,
        reduce_op,
        output_axes,
        out_layout,
        ..
    } = &op.kind
    else {
        return (None, None, None);
    };
    let Some((weight, codec)) = lone_packed_weight(op) else {
        return (None, None, None);
    };
    let tokens = token_split::packed_row_token_total(
        op,
        output_axes,
        out_layout,
        weight,
        executes.contraction,
    );
    let plain = is_full_width_float(op.dtype, executes)
        && is_plain_product_reduce(op, *reduce_op, weight, 1 - weight);
    if !plain {
        return (None, None, None);
    }
    if tokens > 1 {
        // Only share codes across a single dense tile. Routes may read
        // different weights per activation, even with identical strides.
        let run = packed_row_lane_run(&codec, policy, executes).filter(|&bytes| {
            let Some(layout) = codec.block_layout() else {
                return false;
            };
            let width = i64::from(layout.elements);
            let address = &op.operands()[weight].1;
            // At full activation width, share codes only when a split
            // distributes the reduction across waves. Otherwise retain
            // the existing wide prefill schedule.
            if executes.activation_rows_per_fold.map(u64::from) == Some(tokens) {
                let Some((_, features)) = token_split::split_token_feature_axes(
                    output_axes,
                    address,
                    &op.operands()[1 - weight].1,
                    out_layout,
                    &op.extents,
                ) else {
                    return false;
                };
                let split = with_reduction_dims(op, output_axes, |dims| {
                    let &[axis] = dims else { return None };
                    projection_split(op, executes, features, usize::from(axis), u64::from(bytes))
                });
                if !op.reduce_folds_as_tree || split.is_none() {
                    return false;
                }
            }
            gather_count(op) == 0
                // The resolved fold is clamped to the device limit. Equality
                // proves one tile even when it fills every available slot.
                && op.activation_rows_per_fold.map(u64::from) == Some(tokens)
                && width > 0
                && address.base % width == 0
                && output_axes
                    .iter()
                    .all(|&axis| address.stride(axis) % width == 0)
        });
        return (None, None, run);
    }
    if let Some((split, rows)) = packed_row_k_split(op, output_axes, &codec, executes) {
        return (Some(split), Some(rows), None);
    }
    (None, None, packed_row_lane_run(&codec, policy, executes))
}

/// Whether the row-blocked packed matvec serves `op`, and the rows one simdgroup folds there:
/// the shape checks of [`classify_packed_row_block_facts`] read against `executes`, so the verdict
/// is the op's own and not a knob read at emit. An op with no packed operand gets no verdict and
/// no log line; a declined op logs its reason once. `(None, None, None)` for a device that states no
/// packed-row facts (`activation_rows_per_fold`). The second member is the refusal: the missing
/// fit, written only when the op is a lone-packed `Keep::Reduce` no other lowered form serves
/// ([`packed_row_unserved`]) and the row-blocked body declines it for a reason that names a fit
/// it lacks ([`PackedRowBlockRejection::refusal`]) or the device lists no packed rows.
fn packed_row_admission(
    op: &BoundOp,
    executes: &Executes,
) -> (Option<u32>, Option<PackedRowBlock>, Option<&'static str>) {
    if executes.activation_rows_per_fold.is_none() {
        return (None, None, None);
    }
    let Some(formats) = packed_pair_for_admission(op) else {
        return (None, None, None);
    };
    let missing_fit = match classify_packed_row_block_facts(op, &formats, executes) {
        Ok(block) => match packed_rows_for(&block.codec, executes) {
            Some(rows) => return (Some(rows), Some(block), None),
            None => Some(NO_PACKED_ROWS_REFUSAL),
        },
        Err(reason) => {
            debug_packed_row_block_decline(op.node, &reason);
            reason.refusal()
        }
    };
    let refusal = missing_fit.filter(|_| packed_row_unserved(op));
    if let Some(text) = refusal {
        debug_packed_row_refusal(op.node, text);
    }
    (None, None, refusal)
}

/// Whether `op` is a lone-packed `Keep::Reduce` that no other lowered form serves: its
/// contraction is not tiled or grouped, and no lane run, K split or staged matvec was lowered for it.
/// Reads fields `lower` wrote earlier in the same pass.
pub(crate) fn packed_row_unserved(op: &BoundOp) -> bool {
    let lone_packed_reduce = matches!(
        op.kind,
        BoundOpKind::Reduce {
            keep: Keep::Reduce,
            ..
        }
    ) && lone_packed_weight(op).is_some();
    lone_packed_reduce
        && matches!(op.contraction_form, None | Some(ContractionForm::Rowwise))
        && op.reduce_lane_run.is_none()
        && op.staged_matvec_rows.is_none()
        && op.packed_row_k_split.is_none()
        && op.packed_row_lane_run_bytes.is_none()
}

fn packed_row_level_stage_words(op: &BoundOp, executes: &Executes) -> Option<u32> {
    let rows = usize::try_from(op.packed_row_rows?).ok()?;
    let budget = usize::try_from(executes.stage_budget_bytes?).ok()?;
    let lanes = usize::try_from(executes.wave_width?).ok()?;
    let simdgroups = usize::try_from(executes.packed_row_simdgroups?).ok()?;
    if op.packed_row_k_split.is_some() {
        return None;
    }
    // Admission already classified the block with this target's capabilities.
    let block = op.packed_row_block.as_ref()?;
    let Codec::Levels(format) = block.codec else {
        return None;
    };
    let flat_body = block
        .codec
        .block_layout()
        .is_some_and(|layout| flat_byte_run_admitted(&layout, executes));
    if flat_body || packed_row_block_token_total(block, &op.extents) > 1 {
        return None;
    }
    let reads = level_reads_per_lane(&format, rows, lanes)?;
    level_stage_words(
        format.levels.table_bytes(),
        0,
        reads,
        simdgroups * lanes,
        budget,
    )
    .and_then(|words| u32::try_from(words).ok())
}

/// Rows one simdgroup folds for `codec`: the device's entry for the codec's bound layout when it
/// lists one, else its base count. `None` when the device states no base count. The format is
/// matched by its layout value, never by name.
pub(crate) fn packed_rows_for(codec: &Codec, executes: &Executes) -> Option<u32> {
    let base = executes.packed_rows?;
    let listed = codec.block_layout().and_then(|layout| {
        executes
            .packed_rows_by_layout
            .iter()
            .find(|(keyed, _)| *keyed == layout)
            .and_then(|(_, rows)| u32::try_from(*rows).ok())
    });
    Some(listed.unwrap_or(base))
}

#[cfg(feature = "instrument")]
fn debug_packed_row_block_decline(node: NodeId, reason: &PackedRowBlockRejection) {
    proxima_telemetry::debug!(
        node = node.0,
        reason = ?reason,
        "packed-row-block admission declined; reduce falls back to cooperative dispatch"
    );
}

#[cfg(not(feature = "instrument"))]
fn debug_packed_row_block_decline(_node: NodeId, _reason: &PackedRowBlockRejection) {}

#[cfg(feature = "instrument")]
fn debug_packed_row_refusal(node: NodeId, missing_fit: &'static str) {
    proxima_telemetry::debug!(
        node = node.0,
        missing_fit = missing_fit,
        "packed-row refusal: no lowered form serves the op and the row-blocked body cannot, so emit refuses it"
    );
}

#[cfg(not(feature = "instrument"))]
fn debug_packed_row_refusal(_node: NodeId, _missing_fit: &'static str) {}

#[cfg(feature = "instrument")]
fn debug_rowwise_contraction(
    op: &BoundOp,
    site: &'static str,
    facts: Option<&ProductContraction>,
    executes: &Executes,
) {
    let Some(cause) = contraction_form_cause(facts, executes) else {
        return;
    };
    let is_product_reduce = matches!(
        &op.kind,
        BoundOpKind::Reduce { keep: Keep::Reduce, operands, .. } if operands.len() == 2
    );
    if facts.is_none() && !is_product_reduce {
        return;
    }
    let minimum = facts.zip(executes.contraction).map(|(facts, limits)| {
        if facts.gathered_operands > 0 {
            limits.grouped_min_tokens
        } else {
            limits.tiled_min_tokens_for(facts.weight_format.as_ref())
        }
    });
    let compared = facts.map(|facts| {
        if facts.gathered_operands > 0 {
            facts.expected_tokens_per_expert()
        } else {
            facts.token_total
        }
    });
    proxima_telemetry::debug!(
        node = op.node.0,
        site = site,
        cause = cause,
        token_total = ?facts.map(|facts| facts.token_total),
        compared_tokens = ?compared,
        min_tokens = ?minimum,
        "contraction form lowered rowwise; cause names the decline"
    );
}

#[cfg(not(feature = "instrument"))]
fn debug_rowwise_contraction(
    _op: &BoundOp,
    _site: &'static str,
    _facts: Option<&ProductContraction>,
    _executes: &Executes,
) {
}

/// The lane-run bytes the flat byte-run body renders under: the knob, when both numeric rewrites
/// it rests on are granted and the layout tiles into whole lane runs.
fn packed_row_lane_run(codec: &Codec, policy: NumericPolicy, executes: &Executes) -> Option<u32> {
    let run_bytes = executes.packed_lane_run_bytes.filter(|&bytes| bytes > 0)?;
    let granted = admit(policy, NumericRewrite::DequantScaleFactoring).is_ok()
        && admit(policy, NumericRewrite::TreeReduce).is_ok();
    let layout = codec.block_layout()?;
    let selectable = granted && flat_byte_run_admitted(&layout, executes);
    selectable
        .then(|| LaneRun::derive(&layout, usize::try_from(run_bytes).ok()?))
        .flatten()
        .map(|_| run_bytes)
}

/// The token total `lower` decided `op`'s contraction form from: the unit-batched reading's, or
/// the dense-batched tile's when that is the reading present.
#[cfg(any(
    all(feature = "cuda-driver", feature = "instrument"),
    all(feature = "metal", feature = "instrument", target_os = "macos")
))]
pub(crate) fn contraction_token_total(op: &BoundOp) -> Option<u64> {
    contraction_slot(op)
        .and_then(|slot| unit_batched_product_contraction(op, slot))
        .or_else(|| dense_batched_tile(op))
        .map(|facts| facts.token_total)
}

/// The per-matrix contraction of two unpacked operands: the dense-batched reading, whose token
/// total is the extent of its one tile token axis.
fn dense_batched_tile(op: &BoundOp) -> Option<ProductContraction> {
    let (BoundOpKind::Reduce {
        keep: Keep::Reduce,
        output_axes,
        ..
    }
    | BoundOpKind::RoundBatchedReduce {
        keep: Keep::Reduce,
        output_axes,
        ..
    }) = &op.kind
    else {
        return None;
    };
    if op
        .operand_formats()
        .flatten()
        .any(|format| format.one_element_float_layout().is_none())
    {
        return None;
    }
    let (_, contraction) = dense_batched_contraction(op)?;
    let token_axis = *output_axes.get(contraction.tile_token()?)?;
    Some(ProductContraction {
        token_total: *op.extents.get(usize::from(token_axis))?,
        ..contraction
    })
}

/// The weight slot of a two-operand product reduce: the packed operand, or for two unpacked
/// operands the slot whose rows are flat. `None` for any other op.
pub(crate) fn contraction_slot(op: &BoundOp) -> Option<usize> {
    let (Keep::Reduce, _, output_axes) = fold_fields(op)? else {
        return None;
    };
    let mut formats = op.operand_formats();
    let (Some(first), Some(second), None) = (formats.next(), formats.next(), formats.next()) else {
        return None;
    };
    match weight_slot(first, second) {
        Some((slot, _, _)) => Some(slot),
        None if first.is_none() && second.is_none() => plain_weight_slot(op, output_axes),
        None => None,
    }
}

/// The node a contraction reads as its weight when that operand carries no format slot (a plain
/// float read), whose producer dtype then names the weight's own format.
pub(crate) fn plain_weight_node(op: &BoundOp) -> Option<NodeId> {
    contraction_slot(op)
        .and_then(|slot| op.operands().get(slot))
        .filter(|(_, _, _, format)| format.is_none())
        .map(|(node, _, _, _)| *node)
}

/// The format the contraction's weight stages at, read from the bound weight's own format
/// (`BoundOperand`'s format slot, or `BoundOp::contraction_weight_dtype` for a plain float read):
/// its decoded element, replaced by the device's MMA operand only when the policy grants input
/// rounding and rounding the decoded element to that operand is a narrowing
/// (`NumericFormat::narrows_to`), so a weight the operand cannot hold keeps its own stage. `None`
/// when the weight has neither a format slot nor a recorded dtype.
fn contraction_weight_stage(
    op: &BoundOp,
    slot: usize,
    policy: NumericPolicy,
    executes: &Executes,
) -> Option<Codec> {
    let own = match op.operand_formats().nth(slot)? {
        Some(format) => format,
        None => op.contraction_weight_dtype?.format()?,
    };
    let decoded = own.decoded_element();
    let rounds = admit(policy, NumericRewrite::InputRounding).is_ok();
    let operand = executes.contraction.and_then(|limits| limits.mma_operand);
    match operand {
        Some(operand) if rounds && decoded.narrows_to(&operand) => Some(operand),
        _ => Some(decoded),
    }
}

/// The operand an activation-by-constant contraction reads as its weight: the slot whose rows
/// the tile can stage, one flat reduction run per feature row at a row stride of the reduction
/// total. The other operand keeps its strides (conv1's overlapping windows); the staging loop
/// walks them coordinate by coordinate.
pub(crate) fn plain_weight_slot(resolved: &BoundOp, output_axes: &[u16]) -> Option<usize> {
    let operands = resolved.operands();
    [0usize, 1].into_iter().find(|&slot| {
        let Some(facts) = unit_batched_product_contraction(resolved, slot) else {
            return false;
        };
        let layout = &operands[slot].1;
        let mut expected = facts.reduction_extent as i64;
        let rows_flat = facts.feature_positions.iter().rev().all(|&position| {
            let axis = output_axes[position];
            let matches = layout.stride(axis) == expected;
            expected *= resolved.extents[axis as usize] as i64;
            matches
        });
        rows_flat && packed_reduction_in_order(layout, output_axes, resolved)
    })
}

/// The weight slot, its codec, and whether the other slot is an activation a `BlockQuantize`
/// already produced (a `Q8_1` byte operand beside a non-`Q8_1` weight).
pub(crate) fn weight_slot(
    first: Option<Codec>,
    second: Option<Codec>,
) -> Option<(usize, Codec, Option<Codec>)> {
    match (first, second) {
        (Some(codec), None) => Some((0, codec, None)),
        (None, Some(codec)) => Some((1, codec, None)),
        (Some(codec), Some(activation))
            if activation.is_quantized_activation() && !codec.is_quantized_activation() =>
        {
            Some((0, codec, Some(activation)))
        }
        (Some(activation), Some(codec))
            if activation.is_quantized_activation() && !codec.is_quantized_activation() =>
        {
            Some((1, codec, Some(activation)))
        }
        _ => None,
    }
}

const FALLBACK_HALF_STAGE: u16 = 16;
const FALLBACK_FRAGMENT_BYTES: u16 = 2;
const FALLBACK_STAGE_K: u64 = 32;
const FALLBACK_SLAB_CHUNKS: u32 = 4;

/// Whether a tensor-core tile stages a weight of `format` under `grant`: the tiled contraction
/// is granted, and the weight is a scalar the lowering renders or a packed format whose
/// half-stage run stays inside one scale unit and sub-block under the packed position grant.
#[must_use]
pub fn mma_admits(format: &Codec, grant: &Executes) -> bool {
    grant.forms.contains(Form::TiledContraction)
        && match format {
            Codec::Scalar(_) => lowers(format),
            _ => {
                let half_stage = grant
                    .contraction
                    .and_then(|limits| limits.stage)
                    .map_or(FALLBACK_HALF_STAGE, |stage| stage.half_stage);
                grant.forms.contains(Form::PositionTiledPacked) && run_admits(format, half_stage)
            }
        }
}

/// Which route stages `format` against the device's mma operand: a scalar equal to the operand
/// is copied, levels exact in the operand keep their scale outside, anything else is split.
pub(crate) fn staging_for(
    format: &Codec,
    operand: Option<&Codec>,
    stage: Option<StageGeometry>,
) -> Staging {
    let fragment_bytes = stage.map_or(FALLBACK_FRAGMENT_BYTES, |stage| stage.fragment_bytes);
    let stored_as_operand = operand == Some(format)
        && format.packed_bytes() == fragment_bytes * format.packed_elements();
    if stored_as_operand && matches!(format, Codec::Scalar(_)) {
        Staging::Raw
    } else if operand.is_some_and(|operand| level_exact_in(format, operand)) {
        Staging::Levels
    } else {
        Staging::Values
    }
}

/// Elements a weight row's base must be a multiple of: whole blocks of the format and whole stages.
pub(crate) fn weight_alignment(format: &Codec, stage: Option<StageGeometry>) -> i64 {
    let unit = i64::from(format.packed_elements()).max(1);
    let stage_k = stage.map_or(FALLBACK_STAGE_K, |stage| stage.stage_k);
    let stage_value = i64::try_from(stage_k).unwrap_or(i64::MAX);
    let (mut high, mut low) = (unit.max(stage_value), unit.min(stage_value));
    while low > 0 {
        (high, low) = (low, high % low);
    }
    unit / high * stage_value
}

/// 32-element chunks per int8 slab: the largest stated count dividing the reduction, then half
/// of it, else one chunk.
#[must_use]
pub(crate) fn chunks_per_slab(reduction: u64, stage: Option<StageGeometry>) -> u32 {
    let maximum = stage.map_or(FALLBACK_SLAB_CHUNKS, |stage| stage.int8_slab_chunks);
    for chunks in [maximum, maximum / 2] {
        if chunks > 0 && reduction.is_multiple_of(u64::from(chunks) * DOT_GROUP_ELEMENTS) {
            return chunks;
        }
    }
    1
}

/// The int8 slab chunks for `codec` over a pre-quantized activation, by shape alone: the int8
/// dot shape is present and not radix-centered, its block bytes are even, and the activation is
/// a flat int8 run read from its buffer start.
fn int8_tile_chunks(
    op: &BoundOp,
    codec: Codec,
    activation_layout: &Layout,
    output_axes: &[u16],
    prequantized: Option<Codec>,
    stage: StageGeometry,
) -> Option<u32> {
    if activation_layout.base != 0 {
        return None;
    }
    let activation = prequantized?.block_layout()?;
    if !is_int8_run_layout(&activation) {
        return None;
    }
    let weight_layout = codec.block_layout()?;
    let shape = int8_dot_shape(&weight_layout)?;
    if matches!(shape, Int8DotShape::Radix { .. }) || weight_layout.block_bytes % 2 != 0 {
        return None;
    }
    let reduction: u64 = reduction_dims(op, output_axes)
        .iter()
        .map(|&dim| op.extents[usize::from(dim)])
        .product();
    Some(chunks_per_slab(reduction, Some(stage)))
}

/// The contraction tile for `form`, or `None` when the tile cannot serve the op.
fn contraction_tile_for(
    op: &BoundOp,
    policy: NumericPolicy,
    grant: &Executes,
    form: ContractionForm,
    stage: StageGeometry,
) -> Option<ContractionTile> {
    let BoundOpKind::Reduce {
        keep: Keep::Reduce,
        reduce_op: ScalarOp::Add,
        init: ReduceInit::Zero,
        output_axes,
        epilogue_broadcast_axes,
        ..
    } = &op.kind
    else {
        return None;
    };
    let quantized: Vec<Option<Codec>> = op.operand_formats().collect();
    let [first, second] = quantized.as_slice() else {
        return None;
    };
    if form == ContractionForm::Grouped {
        let (grouped_weight, _, _) = weight_slot(*first, *second)?;
        product_contraction(op, grouped_weight)?;
        op.operands().get(grouped_weight)?.2.as_ref()?;
        gather_slot(op, grouped_weight)?;
    }
    let (weight, codec, prequantized, plain_weight) = match weight_slot(*first, *second) {
        Some((weight, codec, prequantized)) => (weight, codec, prequantized, false),
        None if form == ContractionForm::Tiled && first.is_none() && second.is_none() => {
            let weight = plain_weight_slot(op, output_axes)?;
            let codec = grant.contraction.and_then(|limits| limits.mma_operand)?;
            (weight, codec, None, true)
        }
        None => return None,
    };
    let mut weights_only = [*first, *second];
    weights_only[1 - weight] = None;
    if !plain_weight && !mma_admits(&codec, grant) {
        return None;
    }
    let operand = grant.contraction.and_then(|limits| limits.mma_operand);
    let staging = if plain_weight {
        Staging::Values
    } else {
        staging_for(&codec, operand.as_ref(), Some(stage))
    };
    let activation = 1 - weight;
    let contraction = unit_batched_product_contraction(op, weight)?;
    let weight_layout = &op.operands()[weight].1;
    let reduction_granule = if codec.packed_elements() == 1 {
        stage.whole_segment
    } else {
        stage.stage_k
    };
    let eligible = op.dtype.is_float() && op.dtype.bits() == ACTIVATION_FLOAT_BITS
        && epilogue_broadcast_axes.is_empty()
        && (contraction.gathered_operands == 0) == (form == ContractionForm::Tiled)
        && (form == ContractionForm::Tiled
            || (contraction.gathered_operands == 1 && contraction.weight_gathered))
        && flat_packed_rows(op, &weights_only)
        && op.reduce_folds_as_tree
        && !reduction_dims(op, output_axes).is_empty()
        && contraction.reduction_extent.is_multiple_of(reduction_granule)
        && weight_layout
            .base
            .rem_euclid(weight_alignment(&codec, Some(stage)))
            == 0;
    if !eligible {
        return None;
    }
    let activation_layout = &op.operands()[activation].1;
    let tiled = op.contraction_form == Some(form);
    let int8_slab_chunks = granted_limits(policy, grant)
        .and_then(|_| int8_tile_chunks(op, codec, activation_layout, output_axes, prequantized, stage));
    let served = prequantized.is_none() || int8_slab_chunks.is_some();
    let tiled_form = form == ContractionForm::Tiled;
    let several_tokens = tiled || (tiled_form && prequantized.is_some());
    (served
        && !contraction.feature_positions.is_empty()
        && !contraction.token_positions.is_empty()
        && several_tokens)
        .then(|| ContractionTile {
            form,
            weight_slot: weight,
            weight_format: codec,
            staging,
            plain_weight,
            single_activation: tiled_form && admit(policy, NumericRewrite::InputRounding).is_ok(),
            int8_slab_chunks,
        })
}

/// Writes the contraction tile onto `op` from its shape, the policy and what the device states:
/// stage geometry admits the tensor-core tile, tiled facts (with no stage) admit the simdgroup
/// tile; a device stating neither gets no tile.
fn write_contraction_tile(op: &mut BoundOp, policy: NumericPolicy, grant: &Executes) {
    op.contraction_tile = None;
    let Some(stage) = grant.contraction.and_then(|limits| limits.stage) else {
        op.contraction_tile = tiled_contraction_tile_for(op, grant)
            .ok()
            .or_else(|| dense_batched_contraction_tile_for(op, policy, grant).ok());
        return;
    };
    op.contraction_tile = contraction_tile_for(op, policy, grant, ContractionForm::Tiled, stage)
        .or_else(|| contraction_tile_for(op, policy, grant, ContractionForm::Grouped, stage));
}

/// Keep the minimum number of weight reads, then minimize the accumulator
/// width for that many groups. For nine rows at a limit of eight, two
/// groups of five need only one padded slot. Each dot keeps its fold order.
pub(crate) fn activation_rows_for(token_total: u64, limit: u32) -> u32 {
    let rows = token_total.max(1);
    if limit == 0 {
        return 0;
    }
    if rows <= u64::from(limit) {
        return u32::try_from(rows).unwrap_or(limit);
    }
    let groups = rows.div_ceil(u64::from(limit));
    u32::try_from(rows.div_ceil(groups)).unwrap_or(limit)
}

#[test]
fn packed_folds_minimize_padding_without_extra_weight_reads() {
    assert_eq!(activation_rows_for(9, 8), 5);
    assert_eq!(activation_rows_for(17, 8), 6);
    assert_eq!(activation_rows_for(0, 8), 1);
    assert_eq!(activation_rows_for(7, 0), 0);
    for cap in 1..=32 {
        for rows in (1..=1024_u64).chain([u64::MAX]) {
            let width = u64::from(activation_rows_for(rows, cap));
            let groups = rows.div_ceil(u64::from(cap));
            assert!(width <= u64::from(cap));
            assert_eq!(rows.div_ceil(width), groups);
            assert!(width == 1 || rows.div_ceil(width - 1) > groups);
        }
    }
}

/// The rows per fold for every two-operand `Reduce` with exactly one packed operand. A backend's
/// own admission (codec table, block multiples, knobs) narrows which of these ops it serves with a
/// row-blocked kernel; the value is written for all of them so no backend re-derives it.
fn packed_row_activation_rows(
    op: &BoundOp,
    limit: u32,
    contraction: Option<ContractionLimits>,
) -> Option<u32> {
    let BoundOpKind::Reduce {
        keep: Keep::Reduce,
        output_axes,
        out_layout,
        ..
    } = &op.kind
    else {
        return None;
    };
    let (weight, _) = lone_packed_weight(op)?;
    let tokens =
        token_split::packed_row_token_total(op, output_axes, out_layout, weight, contraction);
    Some(activation_rows_for(tokens, limit))
}

/// Warps in one group of the staged matvec; the group's rows are this many times the rows per warp.
const STAGED_WARPS: u64 = 8;
/// Groups per multiprocessor a small output should still launch so the device stays fed.
const TARGET_WAVES: u64 = 3;
/// A radix decode spends enough ALU per weight that fewer rows per warp lets more groups overlap.
const RADIX_ROWS_PER_WARP: u32 = 2;
const LINEAR_ROWS_PER_WARP: u32 = 4;
/// Elements a packed operand must decode in one run for a gathered weight to stay on the lean path.
const GATHER_RUN_ELEMENTS: u16 = 8;
const BYTES_PER_SCALE: u64 = 4;
const DOT_GROUP_ELEMENTS: u64 = 32;
const ACTIVATION_FLOAT_BITS: usize = 32;

fn preferred_rows_per_warp(shape: Int8DotShape) -> u32 {
    match shape {
        Int8DotShape::Radix { .. } => RADIX_ROWS_PER_WARP,
        _ => LINEAR_ROWS_PER_WARP,
    }
}

fn wave_filled_rows(preferred: u32, output_total: u64, multiprocessors: u32) -> u32 {
    let wanted = u64::from(multiprocessors) * TARGET_WAVES;
    let groups = |rows: u32| output_total.div_ceil(STAGED_WARPS * u64::from(rows));
    (1..=preferred)
        .rev()
        .find(|rows| groups(*rows) >= wanted)
        .unwrap_or(1)
}

pub(crate) fn reduced_run_is_contiguous(
    layout: &Layout,
    reduce_dims: &[u16],
    reduce_extents: &[u64],
) -> bool {
    let mut expected = 1i64;
    for (dim, extent) in reduce_dims.iter().zip(reduce_extents).rev() {
        if layout.stride(*dim) != expected {
            return false;
        }
        expected *= i64::try_from(*extent).unwrap_or(i64::MAX);
    }
    layout.base.rem_euclid(4) == 0
}

/// A short packed reduction can use twice as many lanes per block if a
/// full-width wave would leave at least half of its block slots empty.
/// Regrouping additions requires the numeric policy's tree-fold grant.
pub(crate) fn short_packed_reduction(
    op: &BoundOp,
    length: Option<u64>,
    lanes: usize,
    lanes_per_block: usize,
) -> bool {
    let Some(block) = op.packed_row_block.as_ref() else { return false };
    let Some(layout) = block.codec.block_layout() else { return false };
    let Some(k) = length else { return false };
    let elements = u64::from(layout.elements);
    op.reduce_folds_as_tree
        && op.packed_row_k_split.is_none()
        && elements != 0
        && k != 0
        && k.is_multiple_of(elements)
        && lanes_per_block != 0
        && lanes.is_multiple_of(lanes_per_block)
        && k / elements <= (lanes / lanes_per_block / 2) as u64
}

pub(crate) fn packed_reduction_in_order(
    layout: &Layout,
    output_axes: &[u16],
    resolved: &BoundOp,
) -> bool {
    let mut expected = 1i64;
    (0..resolved.extents.len())
        .filter(|axis| !output_axes.contains(&(*axis as u16)) && layout.stride(*axis as u16) != 0)
        .rev()
        .all(|axis| {
            let matches = layout.stride(axis as u16) == expected;
            expected *= resolved.extents[axis] as i64;
            matches
        })
}

/// Whether every packed operand's row holds the reduction in flat iteration order, the
/// contract every body that addresses a packed weight as `row + r` relies on.
pub(crate) fn flat_packed_rows(resolved: &BoundOp, quantized: &[Option<Codec>]) -> bool {
    let BoundOpKind::Reduce { output_axes, .. } = &resolved.kind else {
        return false;
    };
    quantized
        .iter()
        .zip(resolved.operands())
        .filter(|(codec, _)| codec.is_some())
        .all(|(_, (_, layout, _, _))| packed_reduction_in_order(layout, output_axes, resolved))
}

fn activation_follows_gather(
    resolved: &BoundOp,
    varying_axes: &[u16],
    weight_slot: usize,
    activation: &Layout,
    held: Option<&BlockLayout>,
) -> bool {
    let (Some(held), Some((_, _, Some(lookup), _))) = (held, resolved.operands().get(weight_slot))
    else {
        return false;
    };
    let block_elements = i64::from(held.elements);
    varying_axes.iter().all(|axis| {
        let stride = activation.stride(*axis);
        lookup.index_layout.stride(*axis) != 0 && stride > 0 && stride % block_elements == 0
    })
}

/// A single packed gather may move outside the fold if its index is constant
/// along every reduction axis. Stop at the second gather.
pub(crate) fn lean_gather_admits<const RUN: u16>(
    resolved: &BoundOp,
    codecs: &[Option<Codec>],
    output_axes: &[u16],
) -> bool {
    let mut gathered = resolved
        .operands()
        .iter()
        .enumerate()
        .filter_map(|(index, operand)| operand.2.as_ref().map(|_| index));
    let Some(index) = gathered.next() else {
        return true;
    };
    gathered.next().is_none()
        && codecs
            .get(index)
            .copied()
            .flatten()
            .is_some_and(|format| run_admits(&format, RUN))
        && gather_is_reduction_invariant(resolved, output_axes)
}

/// The packed int8 staged matvec's schedule for `op`, when the op, the numeric policy and the
/// device's facts admit it: `(rows per warp, activation staged in group memory, activation per
/// gather slot, operand slots)`. The activation stages in group memory when its int8 codes and scales fit
/// `executes.stage_budget_bytes`; a longer one is quantized by a pre-pass into global scratch,
/// and an activation a `BlockQuantize` already produced is read in place.
fn staged_matvec_schedule(
    op: &BoundOp,
    policy: NumericPolicy,
    executes: &Executes,
) -> Option<(u32, bool, bool, StagedMatvecOperands)> {
    let limits = granted_limits(policy, executes)?;
    let budget = executes.stage_budget_bytes?;
    if !op.dtype.is_float() || op.dtype.bits() != ACTIVATION_FLOAT_BITS {
        return None;
    }
    let BoundOpKind::Reduce {
        reduce_op: ScalarOp::Add,
        init: ReduceInit::Zero,
        keep: Keep::Reduce,
        output_axes,
        epilogue_broadcast_axes,
        operands,
        ..
    } = &op.kind
    else {
        return None;
    };
    let [only_step] = op.element_body().steps.as_slice() else {
        return None;
    };
    let is_product = only_step.op == ScalarOp::Multiply
        && only_step.args == [StepArg::Operand(0), StepArg::Operand(1)];
    let formats = operand_pair(op)?;
    let readable = |activation: &Codec| activation.block_layout().filter(is_int8_run_layout);
    let (weight_slot, activation_slot, codec, external) = match formats.as_slice() {
        [Some(codec), None] => (0, 1, *codec, None),
        [None, Some(codec)] => (1, 0, *codec, None),
        [Some(codec), Some(activation)]
            if activation.is_quantized_activation() && !codec.is_quantized_activation() =>
        {
            (0, 1, *codec, Some(readable(activation)?))
        }
        [Some(activation), Some(codec)]
            if activation.is_quantized_activation() && !codec.is_quantized_activation() =>
        {
            (1, 0, *codec, Some(readable(activation)?))
        }
        _ => return None,
    };
    let weight_layout = codec.block_layout()?;
    let shape = int8_dot_shape(&weight_layout)?;
    let elements = u64::from(weight_layout.elements);
    let reduce_dims = reduction_dims(op, output_axes);
    if reduce_dims.is_empty() {
        return None;
    }
    let reduce_extents: Vec<u64> = reduce_dims
        .iter()
        .map(|dim| op.extents.get(usize::from(*dim)).copied())
        .collect::<Option<_>>()?;
    let reduction: u64 = reduce_extents.iter().product();
    let (_, activation_layout, _, _) = operands.get(activation_slot)?;
    let varying_axes = axis_ownership(op, weight_slot)?
        .plain_roles()?
        .activation_varying_axes(&op.extents, output_axes, activation_layout);
    let shared_by_every_row = varying_axes.is_empty();
    let per_slot = !shared_by_every_row
        && activation_follows_gather(
            op,
            &varying_axes,
            weight_slot,
            activation_layout,
            external.as_ref(),
        );
    let contiguous = reduced_run_is_contiguous(activation_layout, &reduce_dims, &reduce_extents);
    let readable_activation = external.is_none() || (contiguous && activation_layout.base == 0);
    let weight_only: Vec<Option<Codec>> = formats
        .iter()
        .enumerate()
        .map(|(slot, format)| {
            if slot == activation_slot {
                None
            } else {
                *format
            }
        })
        .collect();
    let output_total: u64 = output_axes
        .iter()
        .map(|axis| op.extents[usize::from(*axis)])
        .product();
    let gather = gather_slot(op, weight_slot);
    let gather_served = if gather_count(op) == 0 {
        true
    } else {
        gather.is_some() && lean_gather_admits::<GATHER_RUN_ELEMENTS>(op, &weight_only, output_axes)
    };
    let flat_rows = weight_only
        .iter()
        .zip(op.operands())
        .filter(|(format, _)| format.is_some())
        .all(|(_, (_, layout, _, _))| packed_reduction_in_order(layout, output_axes, op));
    let stageable = reduction > 0
        && output_total <= limits.output_total_max
        && reduction <= limits.max_reduction
        && reduction.is_multiple_of(elements);
    (is_product
        && stageable
        && (shared_by_every_row || per_slot)
        && epilogue_broadcast_axes.is_empty()
        && readable_activation
        && gather_served
        && flat_rows)
        .then(|| {
            let staged_bytes = reduction + reduction / DOT_GROUP_ELEMENTS * BYTES_PER_SCALE;
            let in_group = external.is_none() && staged_bytes <= budget;
            let rows = wave_filled_rows(
                preferred_rows_per_warp(shape),
                output_total,
                executes.multiprocessors.unwrap_or(0),
            );
            let operands = StagedMatvecOperands {
                weight: weight_slot,
                activation: activation_slot,
                external,
            };
            (rows, in_group, per_slot, operands)
        })
}

fn tree_width_admits(limits: Option<&ReduceLimits>) -> bool {
    limits.is_none_or(|limits| limits.tree_width.is_some() && !limits.serial_only)
}

fn fold_length_admits(resolved: &BoundOp, limits: Option<&ReduceLimits>) -> bool {
    let (Some(limits), Some((_, _, output_axes))) = (limits, fold_fields(resolved)) else {
        return true;
    };
    let length = with_reduction_dims(resolved, output_axes, |dims| {
        dims.iter()
            .map(|&dim| resolved.extents[dim as usize])
            .product::<u64>()
    });
    let outputs: u64 = output_axes
        .iter()
        .map(|&dim| resolved.extents[dim as usize])
        .product();
    let short = limits.serial_min_outputs != 0
        && length < limits.serial_below_len
        && outputs >= limits.serial_min_outputs;
    length >= limits.min_fold_len && !short
}

/// The buffer list every backend binds: reads (including fused epilogue
/// operands), one `Indices` buffer per gathered operand, the output, the
/// uniforms blob, and the fault buffer when the op gathers.
pub fn dispatch_bindings(resolved: &BoundOp) -> Vec<Binding> {
    let mut bindings: Vec<Binding> = resolved
        .all_read_sources()
        .map(|(node, _, _, _)| Binding::Input(*node))
        .collect();
    for (_, _, gather, _) in resolved.operands() {
        if let Some(gather_access) = gather {
            bindings.push(Binding::Indices(gather_access.indices));
        }
    }
    bindings.push(Binding::Output(resolved.node));
    bindings.push(Binding::Uniforms);
    if gather_count(resolved) > 0 {
        bindings.push(Binding::Fault);
    }
    bindings
}

/// The dtype each plain operand's buffer holds, keyed by the node that wrote it: the one table
/// every emitter reads to convert an elementwise operand whose dtype differs from the op's own.
/// An absent node reads in the op's own dtype ([`operand_dtype`]). Build it with
/// [`operand_dtypes`]; the backend supplies only how it names a node's dtype.
pub type OperandDtypes = BTreeMap<NodeId, DType>;

/// The table for `resolved`: every operand whose fourth slot carries no format (an operand with a
/// format is read through it, [`BoundOp::operand_formats`]), mapped to `dtype_of(node)` when that names one. Backend-neutral; Metal, CUDA and
/// WGSL differ only in the closure they pass.
pub fn operand_dtypes(
    resolved: &[BoundOp],
    mut dtype_of: impl FnMut(NodeId) -> Option<DType>,
) -> OperandDtypes {
    resolved
        .iter()
        .flat_map(|bound| bound.operands().iter())
        .filter(|(_, _, _, format)| format.is_none())
        .map(|(node, _, _, _)| *node)
        .filter_map(|node| dtype_of(node).map(|dtype| (node, dtype)))
        .collect()
}

/// The dtype `node` is read in, or `fallback` for a node `table` never recorded.
#[must_use]
pub fn operand_dtype(table: &OperandDtypes, node: NodeId, fallback: DType) -> DType {
    table.get(&node).copied().unwrap_or(fallback)
}

/// Resolve plain buffer reads before a backend picks scalar names. Packed slots
/// keep their codec and use the operation scalar for the decoded value.
pub(crate) fn operand_storage_types<'a>(
    op: &'a BoundOp,
    table: &'a OperandDtypes,
) -> impl ExactSizeIterator<Item = (NodeId, DType)> + 'a {
    op.operands().iter().map(move |(node, _, _, format)| {
        let dtype = if format.is_some() {
            op.dtype
        } else {
            operand_dtype(table, *node, op.dtype)
        };
        (*node, dtype)
    })
}

/// Read host leaves from the program, but consume the actual dtype of every bound producer.
pub(crate) fn bound_operand_dtypes(program: &[Op], resolved: &[BoundOp]) -> OperandDtypes {
    let mut dtypes = operand_dtypes(resolved, |node| program.get(node.0 as usize).map(Op::dtype));
    let formatted = |node: NodeId| {
        resolved
            .iter()
            .flat_map(|bound| bound.operands().iter())
            .any(|(operand, _, _, format)| *operand == node && format.is_some())
    };
    for bound in resolved {
        if let Some(dtype) = dtypes.get_mut(&bound.node) {
            *dtype = bound.dtype;
        } else if bound.node.0 as usize >= program.len() && !formatted(bound.node) {
            // a bind rewrite may introduce a producer with no source-program node
            dtypes.insert(bound.node, bound.dtype);
        }
    }
    dtypes
}

/// The producer table on a refreshed CUDA bind, where only a replacement ops slice is held.
#[cfg(feature = "cuda")]
pub fn program_operand_dtypes(
    program: &[Op],
    resolved: &[BoundOp],
    numeric_policy: NumericPolicy,
    executes: &Executes,
) -> OperandDtypes {
    let policy = crate::bind_plan::binding_policy(numeric_policy, executes);
    let program = proxima_tensor::bind::narrow_accumulations(program, policy);
    bound_operand_dtypes(&program, resolved)
}

/// Whether `codec`'s row-blocked body addresses one 256-element super-block span per step, so its
/// reduce extent must be a multiple of 256. Decided by the block layout's super-block geometry,
/// never by a format name: the sub-blocked K-quant family (one 256-element block of sub-blocks) and
/// the flat scaled blocks the super-element readers serve (a signed byte run, nibbles, straddling
/// fields, eight 32-element blocks per span). A format the layout-rendered block body serves is
/// `block_rendered_elements`'s to admit, never this arm.
pub(crate) fn legacy_super_block_arm(codec: Codec) -> bool {
    let Codec::Block(layout) = codec else {
        return false;
    };
    let elements = usize::from(layout.elements);
    if elements == 0 || !Q4K_BLOCK_ELEMENTS.is_multiple_of(elements) {
        return false;
    }
    // the sub-blocked K-quant super-block: `row_block_shape` refuses it and the generic arm reads
    // it one sub-block at a time.
    if layout.sub.is_some() {
        return true;
    }
    // a flat block the super-element readers serve: 32 elements, no min, no high plane, no run
    // scales, codes starting right after the scale, and either an integer code (the plain block,
    // or the signed byte run) or a code `row_block_shape` cannot plane-read (the straddling fp6
    // fields). the plane body reads the other flat blocks one block at a time.
    let codes_after_scale = layout.element.low.base_bits
        == u32::from(layout.scale.byte_offset) * 8 + u32::from(layout.scale.layout.width());
    elements == 32
        && layout.scale_runs.is_none()
        && layout.min.is_none()
        && layout.element.high.is_none()
        && codes_after_scale
        && (layout.element.code.is_integer() || row_block_shape(&codec).is_none())
}

/// Simdgroups worth launching on a reduction of `units` whole units read by `lanes` lanes:
/// `ceil(units / lanes)` held to `1..=max` and rounded DOWN to a power of two, so every simdgroup
/// owns at least one unit per lane sweep and `lanes * split` divides the dispatch.
pub(crate) fn k_split_for(units: u64, lanes: u64, max: u64) -> u64 {
    let wanted = units.div_ceil(lanes.max(1)).clamp(1, max.max(1));
    1 << wanted.ilog2()
}

/// Whether the reduction is a plain sum of products: `reduce_op == Add` AND the fused element
/// body is exactly `scratch[weight] * scratch[other]`, no other steps. A deferred scale or min
/// (`sum_j (scale*code_j - min)*act_j == scale*sum(code_j*act_j) - min*sum(act_j)`) holds only
/// then; `Multiply`/`Maximum`/`Minimum` reduces and fused bodies with extra `ScalarOp`s break it.
pub(crate) fn is_plain_product_reduce(
    resolved: &BoundOp,
    reduce_op: ScalarOp,
    weight: usize,
    other: usize,
) -> bool {
    if reduce_op != ScalarOp::Add {
        return false;
    }
    is_product_of(resolved.element_body(), weight as u16, other as u16)
}

/// Read a binary operator's format tags directly from its borrowed inputs.
fn operand_pair(op: &BoundOp) -> Option<[Option<Codec>; 2]> {
    let [left, right] = op.operands() else {
        return None;
    };
    Some([left.3, right.3])
}

fn packed_pair_for_admission(op: &BoundOp) -> Option<[Option<Codec>; 2]> {
    match operand_pair(op) {
        Some([None, None]) => None,
        Some(pair) => Some(pair),
        None => {
            if op.operand_formats().any(|tag| tag.is_some()) {
                debug_packed_row_block_decline(op.node, &PackedRowBlockRejection::OperandCountNotTwo);
            }
            None
        }
    }
}

/// Flatten a feature group only when every addressed view admits the same
/// linear coordinate. Token coordinates keep their independent pitches.
pub(crate) fn flat_feature_axis(op: &BoundOp) -> Option<u16> {
    let BoundOpKind::Reduce {
        keep: Keep::Reduce,
        output_axes,
        out_layout,
        epilogue_operands,
        epilogue_broadcast_axes,
        out_scatter: None,
        ..
    } = &op.kind else {
        return None;
    };
    let block = op.packed_row_block.as_ref()?;
    let features = block.feature_axes.as_slice();
    let start = block.token_axes.len();
    if features.len() < 2
        || packed_row_block_token_total(block, &op.extents) <= 1
        || !epilogue_broadcast_axes.is_empty()
        || output_axes.get(start..) != Some(features)
    {
        return None;
    }
    let axis = out_layout.flat_axis(features, &op.extents)?;
    if op.operands().get(block.weight)?.1.flat_axis(features, &op.extents) != Some(axis) {
        return None;
    }
    for (_, layout, lookup, _) in epilogue_operands {
        if lookup.is_some() || layout.strides.len() != output_axes.len() {
            return None;
        }
        let folded = proxima_tensor::bind::flat_coordinate(features, &op.extents, |i, _| {
            layout.strides[start + i]
        });
        if folded != Some(axis) {
            return None;
        }
    }
    Some(axis)
}

/// A complete feature group shares its route and activation. Only the leading
/// coordinate may have a non-power-of-two extent. The caller can decode the
/// other coordinates with masks and shifts and reuse one checked lookup.
pub(crate) fn shared_route_axes(op: &BoundOp) -> Option<&[u16]> {
    let BoundOpKind::Reduce { output_axes, operands, .. } = &op.kind else {
        return None;
    };
    let block = op.packed_row_block.as_ref()?;
    let rows = u64::from(op.packed_row_simdgroup_rows?);
    let last = *output_axes.last()?;
    let lookup = operands.get(block.weight)?.2.as_ref()?;
    let (_, activation, other_lookup, _) = operands.get(block.other)?;
    if rows == 0
        || output_axes.len() < 3
        || op.contraction_tile.is_some()
        || !op.extents[last as usize].is_multiple_of(rows)
        || packed_row_block_token_total(block, &op.extents) != 1
        || lookup.index_layout.stride(last) != 0
        || other_lookup.is_some()
        || activation.stride(last) != 0
        || !output_axes[1..].iter().all(|&axis| op.extents[axis as usize].is_power_of_two())
    {
        return None;
    }
    Some(output_axes)
}

// Keep the paired tile bounded. Wider tiles and split reductions retain
// the single-run schedule, which leaves more lanes available per output.
const PAIRED_ACTIVATIONS: u64 = 3;
const AFFINE_PAIR_FEATURES: u32 = 3;

fn paired_affine_sweep(
    op: &BoundOp,
    depth: u64,
    lanes: u32,
) -> Option<proxima_numeric::run_plan::AffineSweep> {
    use proxima_numeric::run_plan::{AffineRun, AffineSweep};
    let block = op.packed_row_block.as_ref()?;
    let tokens = packed_row_block_token_total(block, &op.extents);
    if op.packed_row_body != Some(proxima_tensor::PackedRowBody::Planes)
        || !op.reduce_folds_as_tree
        || op.packed_row_k_split.is_some()
        || !(2..=PAIRED_ACTIVATIONS).contains(&tokens)
        || op.activation_rows_per_fold.map(u64::from) != Some(tokens)
        || gather_slot(op, block.weight).is_some()
    {
        return None;
    }
    let layout = block.codec.block_layout()?;
    let run = AffineRun::derive(block.codec, |_| true)?;
    if !run.paired_word(layout.elements, layout.block_bytes) {
        return None;
    }
    AffineSweep::derive(block.codec, depth, lanes, 2 * run.shifts.len() as u32, 1)
}

/// Select complete affine waves using the target's lane count. The proof
/// covers every partition, even when the trip count comes from a uniform.
pub(crate) fn affine_row_sweep(
    op: &BoundOp,
    depth: u64,
    lanes: u32,
) -> Option<proxima_numeric::run_plan::AffineSweep> {
    use proxima_numeric::run_plan::{AffineRun, AffineSweep};
    let block = op.packed_row_block.as_ref()?;
    let layout = AffineRun::layout(block.codec)?;
    let run = AffineRun::derive(block.codec, |_| true)?;
    let groups = op.packed_row_k_split.unwrap_or(1);
    let basic = run.shifts.len() as u32;
    let sweep = |width| AffineSweep::derive(block.codec, depth, lanes, width, groups);
    // Dense rows share a code stream. Pair aligned runs only when reassociation
    // is permitted. A single run keeps the scalar loop's lane and fold order
    // while moving the block addressing out of the reduction.
    let tokens = packed_row_block_token_total(block, &op.extents);
    if tokens != 1 {
        if gather_slot(op, block.weight).is_some() {
            return None;
        }
        if let Some(plan) = paired_affine_sweep(op, depth, lanes) {
            return Some(plan);
        }
        if op.reduce_folds_as_tree
            && layout.contiguous_byte_codes().is_some_and(|codes| codes.code_bytes == 1)
            && let Some(plan) = sweep(basic * 2)
        {
            return Some(plan);
        }
        // The activation group is local to a tile. Its final inactive
        // slots use the last live input and suppress their stores. Reuse
        // each activation vector across features in every dense tile.
        return op.activation_rows_per_fold.filter(|&rows| rows > 1).and_then(|_| sweep(basic));
    }
    // Four runs occupy three or four words. Unequal partitions and short
    // rows fall back to individual runs or the checked scalar tail.
    if groups == 1
        && (run.four_run_words(layout.elements, layout.block_bytes) || run.unit.bytes == 4)
        && let Some(plan) = sweep(basic * 4)
    {
        return Some(plan);
    }
    sweep(basic)
}

/// A gathered projection with one activation per route can amortize its
/// lookup and activation reads across a second group of adjacent features.
/// Require enough independent routes to fill two waves and a whole number
/// of widened groups. Keep dense tiles and split reductions unchanged.
fn routed_prefill_rows(op: &BoundOp, executes: &Executes) -> Option<u32> {
    let &[positions, ranks, features] = shared_route_axes(op)? else { return None };
    let routes = op.extents[positions as usize].checked_mul(op.extents[ranks as usize])?;
    let wave = executes.wave_width?;
    let rows = op.packed_row_simdgroup_rows?.checked_mul(2)?;
    if op.packed_row_k_split.is_some()
        || routes <= u64::from(wave) * 2
        || !op.extents[features as usize].is_multiple_of(u64::from(rows))
        || op.packed_row_body != Some(proxima_tensor::PackedRowBody::Planes)
    {
        return None;
    }
    let run = proxima_numeric::run_plan::AffineRun::derive(op.packed_row_block.as_ref()?.codec, |_| true)?;
    // Bound live feature accumulators to one wave of codes per lane.
    (rows.checked_mul(run.shifts.len() as u32)? <= wave).then_some(rows)
}

/// Distribute the shared activation sum over adjacent affine features only
/// when both the addressing proof and the numeric rewrite grant hold.
pub(crate) fn factor_routed_affine(op: &BoundOp, policy: NumericPolicy) -> bool {
    use proxima_numeric::run_plan::AffineRun;
    op.packed_row_simdgroup_rows.is_some_and(|rows| rows > 1)
        && shared_route_axes(op).is_some()
        && op.packed_row_block.as_ref().is_some_and(|block| {
            AffineRun::layout(block.codec).is_some()
        })
        && AffineRun::permits_factoring(policy)
}

/// Physical distance between adjacent features within one proven route.
/// A partial block changes phase, so it cannot use pointer increments.
pub(crate) fn routed_row_bytes(op: &BoundOp) -> Option<u64> {
    let &feature = shared_route_axes(op)?.last()?;
    let block = op.packed_row_block.as_ref()?;
    let layout = block.codec.block_layout_ref()?;
    let width = u64::from(layout.elements);
    let stride = u64::try_from(op.operands()[block.weight].1.stride(feature)).ok()?;
    if stride == 0 || width == 0 || !stride.is_multiple_of(width) {
        return None;
    }
    let bytes = (stride / width).checked_mul(u64::from(layout.block_bytes))?;
    bytes.checked_mul(u64::from(op.packed_row_simdgroup_rows?))?;
    Some(bytes)
}

/// Order complete feature tiles across routes before moving to the next
/// feature range. The offsets themselves stay in the original address space.
pub(crate) fn routed_feature_tile(op: &BoundOp) -> Option<(u32, u32, u32)> {
    // Bound the bytes spanned by one sweep using the packed physical stride.
    const SWEEP_BYTES: u64 = 1 << 20;
    const MAX_ROUTES: u64 = 64;
    let &[position, rank, feature] = shared_route_axes(op)? else {
        return None;
    };
    let positions = op.extents[position as usize];
    let routes = positions.checked_mul(op.extents[rank as usize])?;
    let features = op.extents[feature as usize];
    let rows = u64::from(op.packed_row_simdgroup_rows?);
    if positions < 2 || !(2..=MAX_ROUTES).contains(&routes)
        || op.packed_row_k_split.is_some() || rows < 2
    {
        return None;
    }
    u32::try_from(routes.checked_mul(features)?).ok()?;
    let bytes = routed_row_bytes(op)?;
    let limit = SWEEP_BYTES.checked_div(routes.checked_mul(bytes)?)?;
    if rows > limit || features <= limit {
        return None;
    }
    let mut tile = rows;
    while tile <= limit / 2 && features.is_multiple_of(tile * 2) {
        tile *= 2;
    }
    Some((routes as u32, features as u32, tile as u32))
}

/// Single-axis folds small enough to unroll independently per lane.
/// Only change grouping where the numeric policy already allows a tree.
/// All trailing output extents become divisors in the target program.
pub(crate) fn short_fold_axis(op: &BoundOp) -> Option<u16> {
    let BoundOpKind::Reduce {
        keep: Keep::Reduce,
        output_axes,
        reduce_op: ScalarOp::Add,
        init: ReduceInit::Zero,
        out_scatter: None,
        operands,
        epilogue_operands,
        epilogue_body,
        epilogue_broadcast_axes,
        accumulator,
        ..
    } = &op.kind else { return None };
    if !op.reduce_folds_as_tree
        || op.extents.len() != output_axes.len() + 1
        || output_axes.is_empty()
        || op.packed_row_block.is_some()
        || *accumulator != op.dtype
        // Keep unary sums under the existing serial_min_outputs policy.
        || operands.len() < 2
        || operands.iter().any(|(_, _, gather, format)| gather.is_some() || format.is_some())
        || !epilogue_broadcast_axes.is_empty()
        || !crate::identity::reduce_epilogue_is_identity(epilogue_body, epilogue_operands)
        || output_axes.iter().any(|&d| op.extents[d as usize] == 0)
    {
        return None;
    }
    let axis = (0..op.extents.len() as u16).find(|d| !output_axes.contains(d))?;
    const MAX_UNROLLED_TERMS: u64 = 16;
    (2..=MAX_UNROLLED_TERMS).contains(&op.extents[axis as usize]).then_some(axis)
}

/// Logical elements in a vector of adjacent output columns.
pub(crate) const COLUMN_COMPONENTS: u64 = 4;

/// A dense contraction whose output columns are adjacent in memory.
/// Interleaving columns can regroup terms, so require a tree reduction.
pub(crate) fn adjacent_columns(op: &BoundOp) -> Option<usize> {
    const MIN_VECTOR_DEPTH: u64 = 128;
    let BoundOpKind::Reduce {
        keep: Keep::Reduce,
        output_axes,
        reduce_op,
        init: ReduceInit::Zero,
        out_scatter: None,
        operands,
        epilogue_operands,
        epilogue_body,
        epilogue_broadcast_axes,
        accumulator,
        ..
    } = &op.kind
    else {
        return None;
    };
    let &[_, k, n] = op.extents.as_slice() else {
        return None;
    };
    if !op.reduce_folds_as_tree
        || op.dtype != *accumulator
        || output_axes.as_slice() != [0, 2]
        || n < COLUMN_COMPONENTS
        || !n.is_multiple_of(COLUMN_COMPONENTS)
        || k < MIN_VECTOR_DEPTH
        || operands.len() != 2
        || operands
            .iter()
            .any(|(_, _, gather, format)| gather.is_some() || format.is_some())
        || !epilogue_broadcast_axes.is_empty()
        || !crate::identity::reduce_epilogue_is_identity(epilogue_body, epilogue_operands)
        || !is_plain_product_reduce(op, *reduce_op, 0, 1)
    {
        return None;
    }
    (0..2).find(|&w| {
        let matrix = &operands[w].1.strides;
        let x = &operands[1 - w].1.strides;
        matches!(matrix.as_slice(), [0, stride, 1] if *stride >= 4)
            && matches!(x.as_slice(), [_, 1, 0])
    })
}

/// Interleave four vectors so neighboring lanes read a contiguous
/// cache line. Leave enough independent tiles for short projections.
pub(crate) fn column_vectors_per_group(op: &BoundOp) -> u64 {
    const VECTORS: u64 = 4;
    const TILE: u64 = COLUMN_COMPONENTS * VECTORS;
    const MIN_TILES: u64 = 16;
    match op.extents.as_slice() {
        &[_, _, n] if n >= MIN_TILES * TILE && n.is_multiple_of(TILE) => VECTORS,
        _ => 1,
    }
}

/// A single token tile writes complete rows in dispatch order. The input
/// may still need separate feature and route coordinates. A split writes
/// partial results, so its store is not covered by the output layout.
pub(crate) fn flat_store_axis(op: &BoundOp) -> Option<u16> {
    let block = op.packed_row_block.as_ref()?;
    if op.packed_row_k_split.is_some() || packed_row_block_token_total(block, &op.extents) != 1 {
        return None;
    }
    op.flat_reduce_axis()
}

/// A surface can be small and still address a large strided view. Include
/// the gathered row and the lookup itself. The epilogue keeps its own wide
/// addressing, and negative views stay on signed arithmetic.
pub(crate) fn serial_offsets_fit(op: &BoundOp) -> bool {
    use proxima_tensor::{Layout, gathered_reach, index32_reach_fits};

    let BoundOpKind::Reduce { out_layout, .. } = &op.kind else {
        return false;
    };
    let forward = |layout: &Layout| {
        layout.base >= 0 && layout.strides.iter().all(|&stride| stride >= 0)
    };
    forward(out_layout)
        && out_layout.reach(&op.extents).is_some_and(index32_reach_fits)
        && op.operands().iter().all(|(_, layout, lookup, _)| {
            forward(layout)
                && lookup.as_ref().is_none_or(|read| read.element_stride >= 0)
                && gathered_reach(layout, lookup.as_ref(), &op.extents)
                    .is_some_and(index32_reach_fits)
        })
}

#[cfg(test)]
pub(crate) mod tests {
    use proxima_numeric::{NumericPolicy, NumericRewrite, admit};
    use proxima_tensor::{AttentionLimits, CachedAttentionForm, Executes};
    #[cfg(feature = "metal-attn-split-rows")]
    use proxima_tensor::{AttentionSchedule, FlashSchedule};

    use super::{k_split_for, lower};
    use crate::msl::METAL_ATTENTION;
    use crate::msl::attn_golden_tests::attention_op;

    fn split_facts() -> Executes {
        Executes::BASE
            .with_attention(AttentionLimits {
                splits_max: 32,
                ..METAL_ATTENTION
            })
            .with_attention_splits(Some(16), Some(128))
    }

    #[proxima::test]
    #[case::one_key_is_one_split(1, 1)]
    #[case::below_knee_127_over_16_rounds_up_to_8(127, 8)]
    #[case::knee_128_over_128_is_one(128, 1)]
    #[case::past_knee_129_over_128_is_two(129, 2)]
    #[case::minicpm_prompt_2064_over_128_is_17(2064, 17)]
    #[case::keys_3969_over_128_is_32(3969, 32)]
    #[case::keys_4141_over_128_is_33_clamped_to_32(4141, 32)]
    #[case::keys_10000_over_128_is_79_clamped_to_32(10_000, 32)]
    async fn attention_splits_are_keys_over_16_below_128_else_over_128_clamped_to_32(
        #[case] keys: u64,
        #[case] expected: u32,
    ) {
        let mut ops = vec![attention_op(9, 4, 128, 0, keys, i64::MIN)];

        lower(&mut ops, NumericPolicy::llama_relaxed(), &split_facts());

        assert_eq!(ops[0].attention_splits, Some(expected), "{keys} keys");
    }

    #[test]
    fn attention_splits_count_cached_and_new_keys_together() {
        let mut ops = vec![attention_op(9, 4, 128, 2063, 1, i64::MIN)];

        lower(&mut ops, NumericPolicy::llama_relaxed(), &split_facts());

        assert_eq!(ops[0].attention_splits, Some(17));
    }

    #[test]
    fn attention_splits_are_one_when_the_policy_admits_no_split_merge() {
        let mut ops = vec![attention_op(9, 4, 128, 0, 4141, i64::MIN)];

        lower(&mut ops, NumericPolicy::bit_exact(), &split_facts());

        assert_eq!(ops[0].attention_splits, Some(1));
    }

    #[test]
    fn attention_splits_are_none_when_the_device_states_no_facts() {
        let mut ops = vec![attention_op(9, 4, 128, 0, 4141, i64::MIN)];

        lower(&mut ops, NumericPolicy::llama_relaxed(), &Executes::BASE);

        assert_eq!(ops[0].attention_splits, None);
    }

    #[test]
    fn attention_splits_are_none_when_the_device_states_no_split_ceiling() {
        let mut ops = vec![attention_op(9, 4, 128, 0, 4141, i64::MIN)];
        let facts = Executes::BASE.with_attention_splits(Some(16), Some(128));

        lower(&mut ops, NumericPolicy::llama_relaxed(), &facts);

        assert_eq!(ops[0].attention_splits, None);
    }

    #[test]
    fn attention_form_is_none_when_the_device_states_no_attention_facts() {
        let mut ops = vec![attention_op(9, 4, 128, 0, 4141, i64::MIN)];

        lower(&mut ops, NumericPolicy::llama_relaxed(), &Executes::BASE);

        assert_eq!(ops[0].attention_form, None);
    }

    #[test]
    fn attention_form_is_the_single_range_merge_when_the_device_states_attention_facts() {
        let mut ops = vec![attention_op(9, 4, 128, 0, 4141, i64::MIN)];

        lower(&mut ops, NumericPolicy::llama_relaxed(), &split_facts());

        assert_eq!(
            ops[0].attention_form,
            Some(CachedAttentionForm::SingleRangeDynamic { merge: true })
        );
    }

    #[cfg(feature = "metal-attn-split-rows")]
    fn metal_row_tiled_op(
        kv_heads_count: u64,
        groups: u64,
        head_dim: u64,
    ) -> proxima_tensor::BoundOp {
        let mut op = crate::msl::attn_golden_tests::attention_rows_op(
            9,
            groups,
            head_dim,
            608,
            536,
            i64::MIN,
        );
        let proxima_tensor::BoundOpKind::CachedAttention { kv_heads, .. } = &mut op.kind else {
            unreachable!("attention_rows_op always builds a CachedAttention kind");
        };
        *kv_heads = kv_heads_count;
        op
    }

    #[cfg(feature = "metal-attn-split-rows")]
    #[test]
    fn attention_form_at_g4_d128_doubles_two_simdgroups_to_four_and_the_block_follows() {
        let mut ops = vec![metal_row_tiled_op(8, 4, 128)];

        lower(
            &mut ops,
            NumericPolicy::llama_relaxed(),
            &crate::msl::executes(),
        );

        let Some(CachedAttentionForm::TwoRangeRowTiled {
            rows_per_threadgroup,
            simdgroups,
            block,
            ..
        }) = ops[0].attention_form
        else {
            panic!(
                "g4 d128 must lower row-tiled, got {:?}",
                ops[0].attention_form
            );
        };
        assert_eq!(
            (simdgroups, block, rows_per_threadgroup),
            (4, 128, 8),
            "2 simdgroups hold (128/8/2) * 4 = 32 fragments over the 16 budget; 4 hold 16; block min(128, 32 * 4); one 8-row unit"
        );
    }

    #[cfg(feature = "metal-attn-split-rows")]
    #[test]
    fn attention_form_at_g8_d128_keeps_two_simdgroups_and_a_64_key_block() {
        let mut ops = vec![metal_row_tiled_op(8, 8, 128)];

        lower(
            &mut ops,
            NumericPolicy::llama_relaxed(),
            &crate::msl::executes(),
        );

        let Some(CachedAttentionForm::TwoRangeRowTiled {
            simdgroups, block, ..
        }) = ops[0].attention_form
        else {
            panic!(
                "g8 d128 must lower row-tiled, got {:?}",
                ops[0].attention_form
            );
        };
        assert_eq!(
            (simdgroups, block),
            (2, 64),
            "g8 holds (128/8/2) * 1 = 8 fragments at 2 simdgroups, within 16; block min(128, 32 * 2)"
        );
    }

    #[cfg(feature = "metal-attn-split-rows")]
    fn metal_flash_op(groups: u64, rows: u64) -> proxima_tensor::BoundOp {
        let mut op =
            crate::msl::attn_golden_tests::attention_rows_op(10, groups, 128, 2048, rows, i64::MIN);
        let proxima_tensor::BoundOpKind::CachedAttention {
            attention_sink,
            new_upper_inclusive,
            ..
        } = &mut op.kind
        else {
            unreachable!("attention_rows_op always builds a CachedAttention kind");
        };
        *attention_sink = true;
        *new_upper_inclusive = 0;
        op
    }

    #[cfg(feature = "metal-attn-split-rows")]
    fn lowered_form_under(
        op: proxima_tensor::BoundOp,
        schedule: AttentionSchedule,
    ) -> Option<CachedAttentionForm> {
        let facts = crate::msl::executes().with_attention_schedule(schedule);
        let mut ops = vec![op];
        lower(&mut ops, NumericPolicy::llama_relaxed(), &facts);
        ops[0].attention_form
    }

    #[cfg(feature = "metal-attn-split-rows")]
    #[test]
    fn attention_form_under_an_explicit_four_simdgroup_schedule_takes_four_and_keeps_the_legacy_block()
     {
        let legacy = lowered_form_under(metal_row_tiled_op(8, 8, 128), AttentionSchedule::NEUTRAL);
        let four = lowered_form_under(
            metal_row_tiled_op(8, 8, 128),
            AttentionSchedule {
                simdgroups: Some(4),
                ..AttentionSchedule::NEUTRAL
            },
        );

        let (
            Some(CachedAttentionForm::TwoRangeRowTiled {
                simdgroups: legacy_count,
                block: legacy_block,
                ..
            }),
            Some(CachedAttentionForm::TwoRangeRowTiled {
                simdgroups: four_count,
                block: four_block,
                ..
            }),
        ) = (legacy, four)
        else {
            panic!(
                "g8 d128 must lower row-tiled under both schedules, got {legacy:?} and {four:?}"
            );
        };
        assert_eq!(
            (legacy_count, four_count),
            (2, 4),
            "the explicit count overrides the Legacy search"
        );
        assert_eq!(
            (legacy_block, four_block),
            (64, 64),
            "the key block stays the Legacy block, not min(128, 32 * 4)"
        );
    }

    #[cfg(feature = "metal-attn-split-rows")]
    #[test]
    fn attention_form_under_flash_always_takes_the_one_split_flash_shape_where_admitted() {
        let always = AttentionSchedule {
            flash: FlashSchedule::Always,
            ..AttentionSchedule::NEUTRAL
        };

        let admitted = lowered_form_under(metal_flash_op(8, 512), always);

        let Some(CachedAttentionForm::TwoRangeRowTiled {
            splits,
            rows_per_threadgroup,
            simdgroups,
            ..
        }) = admitted
        else {
            panic!("an admitted flash op must lower row-tiled, got {admitted:?}");
        };
        assert_eq!(
            (splits, rows_per_threadgroup, simdgroups),
            (1, 1, crate::sized::ATTENTION_ROWS_FLASH_SIMDGROUPS),
            "flash is one split of one-row tiles over the flash simdgroup count"
        );
    }

    #[cfg(feature = "metal-attn-split-rows")]
    #[test]
    fn attention_form_under_flash_where_admitted_keeps_legacy_for_the_op_flash_refuses() {
        let where_admitted = AttentionSchedule {
            flash: FlashSchedule::WhereAdmitted,
            ..AttentionSchedule::NEUTRAL
        };

        let admitted = lowered_form_under(metal_flash_op(8, 512), where_admitted);
        let refused = lowered_form_under(metal_flash_op(16, 512), where_admitted);
        let refused_legacy =
            lowered_form_under(metal_flash_op(16, 512), AttentionSchedule::NEUTRAL);

        assert_eq!(
            admitted,
            lowered_form_under(
                metal_flash_op(8, 512),
                AttentionSchedule {
                    flash: FlashSchedule::Always,
                    ..AttentionSchedule::NEUTRAL
                }
            ),
            "where flash admits the op, WhereAdmitted is Always"
        );
        assert_eq!(
            refused, refused_legacy,
            "sixteen query groups are refused, so the form is Legacy's"
        );
    }

    #[cfg(feature = "metal-attn-split-rows")]
    #[test]
    fn attention_form_of_a_whole_plane_op_follows_the_whole_plane_gate() {
        let mut op = metal_row_tiled_op(8, 8, 128);
        let proxima_tensor::BoundOpKind::CachedAttention {
            planes,
            cached_key_rows,
            operands,
            ..
        } = &mut op.kind
        else {
            unreachable!("attention_rows_op always builds a CachedAttention kind");
        };
        *planes = proxima_tensor::bind::ScorePlanes::Whole;
        *cached_key_rows = 0;
        operands.truncate(8);
        let refused = AttentionSchedule {
            whole_plane_row_tiled: false,
            ..AttentionSchedule::NEUTRAL
        };

        let allowed = lowered_form_under(op.clone(), AttentionSchedule::NEUTRAL);
        let withheld = lowered_form_under(op, refused);

        assert!(
            matches!(allowed, Some(CachedAttentionForm::TwoRangeRowTiled { .. })),
            "a neutral schedule reads a whole plane row-tiled, got {allowed:?}"
        );
        assert!(
            !matches!(withheld, Some(CachedAttentionForm::TwoRangeRowTiled { .. })),
            "a schedule that is not Legacy keeps the per-row form, got {withheld:?}"
        );
    }

    #[cfg(feature = "metal-attn-split-rows")]
    #[test]
    fn attention_form_at_g12_d256_fits_no_count_up_to_eight_and_is_refused() {
        let mut ops = vec![metal_row_tiled_op(8, 12, 256)];

        lower(
            &mut ops,
            NumericPolicy::llama_relaxed(),
            &crate::msl::executes(),
        );

        assert_eq!(
            ops[0].attention_form, None,
            "g12 puts 4 * 8 * 12 * (128 + 6) = 51456 bytes in an 8-row unit over the 32768 budget at every count, and 536 rows is multi-row"
        );
    }

    #[cfg(feature = "metal-attn-split-rows")]
    fn metal_merged_op(rows: u64, bucket_keys: u64) -> proxima_tensor::BoundOp {
        let mut op =
            crate::msl::attn_golden_tests::attention_rows_op(9, 4, 128, 0, bucket_keys, i64::MIN);
        let proxima_tensor::BoundOpKind::CachedAttention {
            kv_heads,
            query_rows,
            ..
        } = &mut op.kind
        else {
            unreachable!("attention_rows_op always builds a CachedAttention kind");
        };
        *kv_heads = 8;
        *query_rows = rows;
        op.extents = vec![rows, 8, 4, 128];
        op
    }

    #[cfg(feature = "metal-attn-split-rows")]
    #[test]
    fn attention_form_of_a_multi_row_merged_range_is_row_tiled_with_the_range_based_at_the_live_count()
     {
        let mut ops = vec![metal_merged_op(536, 608)];

        lower(
            &mut ops,
            NumericPolicy::llama_relaxed(),
            &crate::msl::executes(),
        );

        let Some(CachedAttentionForm::TwoRangeRowTiled {
            rows_per_threadgroup,
            simdgroups,
            block,
            merged_range,
            ..
        }) = ops[0].attention_form
        else {
            panic!(
                "a q536 merged range must lower row-tiled, got {:?}",
                ops[0].attention_form
            );
        };
        assert_eq!(
            (simdgroups, block, rows_per_threadgroup, merged_range),
            (4, 128, 8, true),
            "q536 <= the 608-key bucket; g4 d128 takes four simdgroups, a 128-key block, one 8-row unit as the two-range op does"
        );
    }

    #[cfg(feature = "metal-attn-split-rows")]
    #[test]
    fn attention_form_of_an_eight_operand_multi_row_op_is_row_tiled_and_not_a_merged_range() {
        let mut ops = vec![crate::msl::attn_golden_tests::attention_rows_op(
            8,
            4,
            128,
            0,
            536,
            i64::MIN,
        )];
        let proxima_tensor::BoundOpKind::CachedAttention { kv_heads, .. } = &mut ops[0].kind else {
            unreachable!("attention_rows_op always builds a CachedAttention kind");
        };
        *kv_heads = 8;

        lower(
            &mut ops,
            NumericPolicy::llama_relaxed(),
            &crate::msl::executes(),
        );

        let Some(CachedAttentionForm::TwoRangeRowTiled { merged_range, .. }) =
            ops[0].attention_form
        else {
            panic!(
                "an eight-operand q536 op must lower row-tiled, got {:?}",
                ops[0].attention_form
            );
        };
        assert!(
            !merged_range,
            "no ninth operand means no live count to base a merged range at"
        );
    }

    #[cfg(feature = "metal-attn-split-rows")]
    #[test]
    fn attention_form_of_an_eight_operand_multi_row_op_is_refused_under_bit_exact() {
        let mut ops = vec![crate::msl::attn_golden_tests::attention_rows_op(
            8,
            4,
            128,
            0,
            536,
            i64::MIN,
        )];

        lower(
            &mut ops,
            NumericPolicy::bit_exact(),
            &crate::msl::executes(),
        );

        assert_eq!(
            ops[0].attention_form, None,
            "no MMA form admits it without the merge and tree reduce"
        );
    }

    #[cfg(feature = "metal-attn-split-rows")]
    #[test]
    fn attention_form_of_a_single_row_merged_range_stays_the_single_range_dynamic_form() {
        let mut ops = vec![metal_merged_op(1, 608)];

        lower(
            &mut ops,
            NumericPolicy::llama_relaxed(),
            &crate::msl::executes(),
        );

        assert!(
            matches!(
                ops[0].attention_form,
                Some(CachedAttentionForm::SingleRangeDynamic { .. })
            ),
            "{:?}",
            ops[0].attention_form
        );
    }

    #[cfg(feature = "metal-attn-split-rows")]
    #[test]
    fn attention_form_of_a_multi_row_merged_range_is_refused_under_bit_exact() {
        let mut ops = vec![metal_merged_op(536, 608)];

        lower(
            &mut ops,
            NumericPolicy::bit_exact(),
            &crate::msl::executes(),
        );

        assert_eq!(
            ops[0].attention_form, None,
            "bit_exact grants neither the split merge nor the tree reduce, so no MMA form admits 536 rows"
        );
    }

    #[cfg(feature = "metal-attn-split-rows")]
    #[test]
    fn attention_form_of_a_merged_range_with_fewer_keys_than_rows_is_refused() {
        let mut ops = vec![metal_merged_op(536, 512)];

        lower(
            &mut ops,
            NumericPolicy::llama_relaxed(),
            &crate::msl::executes(),
        );

        assert_eq!(
            ops[0].attention_form, None,
            "q536 over a 512-key bucket reads past the range"
        );
    }

    #[cfg(feature = "metal-attn-split-rows")]
    #[test]
    fn attention_form_of_a_four_row_verify_at_g4_is_the_decode_split_below_the_eight_row_unit() {
        let mut ops = vec![metal_verify_op(4, 4, 128, 608)];

        lower(
            &mut ops,
            NumericPolicy::llama_relaxed(),
            &crate::msl::executes(),
        );

        assert!(
            matches!(
                ops[0].attention_form,
                Some(CachedAttentionForm::TwoRangeDecodeSplit { .. })
            ),
            "a g4 tile unit is eight rows, so four rows replicate the decode split: {:?}",
            ops[0].attention_form
        );
    }

    #[cfg(feature = "metal-attn-split-rows")]
    fn metal_verify_op(
        rows: u64,
        groups: u64,
        head_dim: u64,
        cached_key_rows: u64,
    ) -> proxima_tensor::BoundOp {
        let mut op = crate::msl::attn_golden_tests::attention_rows_op(
            9,
            groups,
            head_dim,
            cached_key_rows,
            rows,
            i64::MIN,
        );
        let proxima_tensor::BoundOpKind::CachedAttention { kv_heads, .. } = &mut op.kind else {
            unreachable!("attention_rows_op always builds a CachedAttention kind");
        };
        *kv_heads = 1;
        op
    }

    #[cfg(feature = "metal-attn-split-rows")]
    #[proxima::test]
    #[case::speculative_verify_q3_g1_d16(3, 1, 16, 32)]
    #[case::speculative_verify_q3_g1_d256(3, 1, 256, 8)]
    #[case::one_row_below_the_g1_unit(7, 1, 64, 32)]
    async fn attention_form_of_a_verify_below_the_g1_tile_unit_is_the_decode_split(
        #[case] rows: u64,
        #[case] groups: u64,
        #[case] head_dim: u64,
        #[case] cached_key_rows: u64,
    ) {
        let mut ops = vec![metal_verify_op(rows, groups, head_dim, cached_key_rows)];

        lower(
            &mut ops,
            NumericPolicy::llama_relaxed(),
            &crate::msl::executes(),
        );

        assert!(
            matches!(
                ops[0].attention_form,
                Some(CachedAttentionForm::TwoRangeDecodeSplit { .. })
            ),
            "q{rows} g{groups} d{head_dim} is below the eight-row unit: {:?}",
            ops[0].attention_form
        );
    }

    #[cfg(feature = "metal-attn-split-rows")]
    #[test]
    fn attention_form_of_an_eight_row_verify_at_g1_d16_is_row_tiled() {
        let mut ops = vec![metal_verify_op(8, 1, 16, 32)];

        lower(
            &mut ops,
            NumericPolicy::llama_relaxed(),
            &crate::msl::executes(),
        );

        assert!(
            matches!(
                ops[0].attention_form,
                Some(CachedAttentionForm::TwoRangeRowTiled { .. })
            ),
            "q8 fills the g1 eight-row unit: {:?}",
            ops[0].attention_form
        );
    }

    #[proxima::test]
    #[case::two_sweeps_feed_two_simdgroups(64, 4, 2)]
    #[case::two_sweeps_stay_two_under_a_wide_ceiling(64, 8, 2)]
    #[case::four_sweeps_feed_four_simdgroups(128, 4, 4)]
    #[case::router_k2048_run8_capped(256, 4, 4)]
    #[case::router_k2048_run8_uncapped(256, 8, 8)]
    #[case::under_one_sweep_clamps_to_one(24, 4, 1)]
    #[case::empty_reduction_is_one(0, 4, 1)]
    #[case::three_sweeps_round_down_to_two(96, 8, 2)]
    #[case::two_sweeps_with_max_one(64, 1, 1)]
    #[case::four_sweeps_with_max_one(128, 1, 1)]
    #[case::router_with_max_one(256, 1, 1)]
    async fn k_split_for_holds_units_over_lanes_to_a_power_of_two(
        #[case] units: u64,
        #[case] max: u64,
        #[case] expected: u64,
    ) {
        let split = k_split_for(units, 32, max);

        assert_eq!(
            split, expected,
            "{units} units over 32 lanes with max {max}"
        );
    }

    fn policy_from_bits(bits: u8) -> NumericPolicy {
        NumericPolicy::bit_exact()
            .with_contraction(bits & 0b0000_0001 != 0)
            .with_reassociation(bits & 0b0000_0010 != 0)
            .with_nan_assumptions(bits & 0b0000_0100 != 0)
            .with_signed_zero(bits & 0b0000_1000 != 0)
            .with_approx_functions(bits & 0b0001_0000 != 0)
            .with_epilogue_sources(bits & 0b0010_0000 != 0)
            .with_activation_quantization(bits & 0b0100_0000 != 0)
            .with_input_rounding(bits & 0b1000_0000 != 0)
    }

    #[test]
    fn reassociating_rewrites_are_admitted_exactly_when_reassociation_is_granted() {
        let rewrites = [
            NumericRewrite::TreeReduce,
            NumericRewrite::ContextChunkMerge,
            NumericRewrite::ContextSplitMerge,
        ];
        for bits in 0..=u8::MAX {
            let policy = policy_from_bits(bits);
            for rewrite in rewrites {
                assert_eq!(
                    admit(policy, rewrite).is_ok(),
                    policy.reassociation,
                    "{rewrite:?} under {policy:?}"
                );
            }
        }
    }

    #[test]
    fn cuda_build_policies_agree_between_admit_and_the_reassociation_flag() {
        let policies = [
            NumericPolicy::default(),
            NumericPolicy::bit_exact(),
            NumericPolicy::bit_exact().with_activation_quantization(true),
            NumericPolicy::llama_relaxed(),
            NumericPolicy::llama_relaxed().with_activation_quantization(true),
            NumericPolicy::fast(),
        ];
        for policy in policies {
            assert_eq!(
                admit(policy, NumericRewrite::TreeReduce).is_ok(),
                policy.reassociation,
                "{policy:?}"
            );
        }
    }

    #[cfg(feature = "metal-tiled-gemm")]
    mod contraction_form_table {
        use proxima_numeric::DType;
        use proxima_numeric::NumericPolicy;
        use proxima_tensor::spec::{
            elementwise, input_leaf, non_causal_attention_heads, reduce_like, scalar_constant_like,
        };
        use proxima_tensor::{
            BoundOp, BoundOpKind, ContractionForm, ContractionLimits, Executes, Extent, Form,
            NodeId, Op, ProductContraction, ReduceInit, ScalarOp, bind, contraction_form,
            dense_batched_contraction, infer, unit_batched_product_contraction,
        };

        use crate::fixture_format::reading_packed;
        use crate::lowering::tests::reduce_schedule::round_batched;
        use crate::lowering::{Codec, contraction_slot, dense_batched_tile, lower};
        use crate::msl::tests::{gathered_matmul_op, tiled_gemm_op};
        use crate::msl::{EmitKnobs, with_contraction_grants_for};

        fn packed(op: BoundOp) -> BoundOp {
            let weight = op.operands()[0].0;
            let format = Codec::ALL
                .into_iter()
                .find(|format| !format.is_quantized_activation())
                .expect("the codec table holds a weight format");
            reading_packed(op, weight, format)
        }

        fn programs() -> Vec<(&'static str, BoundOp, usize)> {
            vec![
                ("dense_decode", packed(tiled_gemm_op(1, 256, 4)), 0),
                (
                    "dense_at_minimum",
                    packed(tiled_gemm_op(
                        crate::sized::TILED_GEMM_MIN_TOKENS as u32,
                        256,
                        4,
                    )),
                    0,
                ),
                ("dense_prefill", packed(tiled_gemm_op(4096, 256, 4)), 0),
                (
                    "gathered_prefill",
                    packed(gathered_matmul_op(4096, 4, 8, 256)),
                    0,
                ),
                (
                    "gathered_decode",
                    packed(gathered_matmul_op(2, 4, 8, 256)),
                    0,
                ),
            ]
        }

        fn lowered(op: &BoundOp, facts: &Executes) -> Option<ContractionForm> {
            let mut ops = [op.clone()];
            lower(&mut ops, NumericPolicy::default(), facts);
            let [op] = ops;
            op.contraction_form
        }

        fn decided(op: &BoundOp, weight: usize, facts: &Executes) -> ContractionForm {
            let contraction = unit_batched_product_contraction(op, weight)
                .expect("each program is a unit-batched product");
            contraction_form(&contraction, facts)
        }

        #[test]
        fn lower_writes_the_form_each_backend_decided_before() {
            let metal = with_contraction_grants_for(Executes::BASE, &EmitKnobs::default());
            let mut checked = 0;
            for (name, op, weight) in programs() {
                assert_eq!(
                    lowered(&op, &metal),
                    Some(decided(&op, weight, &metal)),
                    "{name} under metal facts"
                );
                #[cfg(feature = "cuda")]
                {
                    let cuda = crate::cuda::executes(&crate::cuda::target::Target::CUDA);
                    assert_eq!(
                        lowered(&op, &cuda),
                        Some(decided(&op, weight, &cuda)),
                        "{name} under cuda facts"
                    );
                }
                checked += 1;
            }
            assert_eq!(checked, 5);
        }

        #[test]
        fn lower_reads_tiled_for_dense_and_grouped_for_gathered_prefill() {
            let facts = Executes::BASE
                .with(Form::TiledContraction)
                .with(Form::GroupedContraction)
                .with_contraction(ContractionLimits::new(2, 2));
            let ops = programs();
            let form = |name: &str| {
                let (_, op, _) = ops
                    .iter()
                    .find(|(label, _, _)| *label == name)
                    .expect("named program");
                lowered(op, &facts)
            };
            assert_eq!(form("dense_prefill"), Some(ContractionForm::Tiled));
            assert_eq!(form("gathered_prefill"), Some(ContractionForm::Grouped));
            assert_eq!(form("dense_decode"), Some(ContractionForm::Rowwise));
        }

        /// One row of the weight-stage truth table: a weight format, a policy, the device's
        /// MMA-operand fact, and the stage `lower` must write.
        struct WeightStageCase {
            name: String,
            op: BoundOp,
            policy: NumericPolicy,
            facts: Executes,
            expected: Option<Codec>,
        }

        fn is_float_scalar(codec: &Codec) -> bool {
            matches!(codec, Codec::Scalar(layout) if layout.is_float())
        }

        /// Whether rounding `codec` to `operand` narrows it, read from the two layouts' own fields
        /// (never through `narrows_to`, which `lower` uses): the operand's exponent range and
        /// mantissa are both no larger, and it is a different layout.
        fn fields_narrow(codec: &Codec, operand: &Codec) -> bool {
            match (codec, operand) {
                (Codec::Scalar(wide), Codec::Scalar(narrow)) => {
                    wide.is_float()
                        && narrow.is_float()
                        && narrow.exponent_bits <= wide.exponent_bits
                        && narrow.mantissa_bits <= wide.mantissa_bits
                        && !wide.same_format(narrow)
                }
                _ => false,
            }
        }

        fn weight_stage_cases() -> Vec<WeightStageCase> {
            let base = tiled_gemm_op(crate::sized::TILED_GEMM_MIN_TOKENS as u32, 256, 4);
            let weight = base.operands()[0].0;
            let granted = NumericPolicy::bit_exact().with_input_rounding(true);
            let denied = NumericPolicy::bit_exact();
            let present = with_contraction_grants_for(Executes::BASE, &EmitKnobs::default());
            let limits = present
                .contraction
                .expect("metal grants carry contraction limits");
            let operand = limits.mma_operand.expect("metal states an mma operand");
            let absent = present.with_contraction(ContractionLimits {
                mma_operand: None,
                ..limits
            });
            let host = Codec::host_element();
            let mut cases = vec![WeightStageCase {
                name: String::from("an unformatted read has no format slot"),
                op: base.clone(),
                policy: granted,
                facts: present,
                expected: None,
            }];
            for codec in Codec::every() {
                let own = if is_float_scalar(&codec) { codec } else { host };
                let rounded = if fields_narrow(&own, &operand) {
                    operand
                } else {
                    own
                };
                let mut reads = vec![("packed", reading_packed(base.clone(), weight, codec))];
                if is_float_scalar(&codec) {
                    reads.push(("plain", plain_read(base.clone(), &codec)));
                }
                for (read, op) in reads {
                    for (label, policy, facts, expected) in [
                        ("granted with fact", granted, present, rounded),
                        ("granted without fact", granted, absent, own),
                        ("denied with fact", denied, present, own),
                        ("denied without fact", denied, absent, own),
                    ] {
                        cases.push(WeightStageCase {
                            name: format!("{codec:?} {read} {label}"),
                            op: op.clone(),
                            policy,
                            facts,
                            expected: Some(expected),
                        });
                    }
                }
            }
            cases
        }

        fn plain_read(mut op: BoundOp, codec: &Codec) -> BoundOp {
            op.contraction_weight_dtype = codec.to_dtype();
            op
        }

        fn lowered_stage(op: BoundOp, policy: NumericPolicy, facts: Executes) -> Option<Codec> {
            let mut ops = [op];
            lower(&mut ops, policy, &facts);
            let [op] = ops;
            op.contraction_weight_stage
        }

        fn stage_of(codec: Codec, policy: NumericPolicy, facts: Executes) -> Option<Codec> {
            let base = tiled_gemm_op(crate::sized::TILED_GEMM_MIN_TOKENS as u32, 256, 4);
            let weight = base.operands()[0].0;
            lowered_stage(reading_packed(base, weight, codec), policy, facts)
        }

        #[test]
        fn lower_writes_the_weight_stage_from_the_bound_weight_format() {
            let mut checked = 0;
            for WeightStageCase {
                name,
                op,
                policy,
                facts,
                expected,
            } in weight_stage_cases()
            {
                assert_eq!(lowered_stage(op, policy, facts), expected, "{name}");
                checked += 1;
            }
            assert!(checked > Codec::every().count(), "every codec ran");
        }

        #[test]
        fn a_float_weight_the_operand_cannot_hold_keeps_its_own_stage_under_a_grant() {
            let granted = NumericPolicy::bit_exact().with_input_rounding(true);
            let present = with_contraction_grants_for(Executes::BASE, &EmitKnobs::default());
            let operand = present
                .contraction
                .and_then(|limits| limits.mma_operand)
                .expect("metal states an mma operand");
            let mut same_width = 0;
            for codec in Codec::every().filter(|codec| {
                is_float_scalar(codec) && !fields_narrow(codec, &operand) && *codec != operand
            }) {
                assert_eq!(stage_of(codec, granted, present), Some(codec), "{codec:?}");
                same_width += usize::from(codec.bits() == operand.bits());
            }
            assert!(same_width > 0, "a layout as wide as the operand but not it");
        }

        #[test]
        fn a_float_weight_wider_than_the_operand_rounds_to_it_only_under_a_grant() {
            let granted = NumericPolicy::bit_exact().with_input_rounding(true);
            let denied = NumericPolicy::bit_exact();
            let present = with_contraction_grants_for(Executes::BASE, &EmitKnobs::default());
            let operand = present
                .contraction
                .and_then(|limits| limits.mma_operand)
                .expect("metal states an mma operand");
            let mut wider = 0;
            for codec in Codec::every().filter(|codec| fields_narrow(codec, &operand)) {
                assert_eq!(
                    stage_of(codec, granted, present),
                    Some(operand),
                    "{codec:?}"
                );
                assert_eq!(stage_of(codec, denied, present), Some(codec), "{codec:?}");
                wider += 1;
            }
            assert!(wider > 0, "a layout wider than the operand exists");
        }

        #[test]
        fn the_weight_stage_control_differs_under_an_altered_expected() {
            let mut moved = 0;
            for WeightStageCase {
                name,
                op,
                policy,
                facts,
                expected,
            } in weight_stage_cases()
            {
                let altered = expected.map_or(Some(Codec::host_element()), |_| None);
                assert_ne!(lowered_stage(op, policy, facts), altered, "{name}");
                moved += 1;
            }
            assert!(moved > 0);
        }

        fn dense_program(
            dtype: DType,
            activation: &[u32],
            weight: &[u32],
            maps: (&str, &str, &str),
        ) -> Vec<Op> {
            let mut program = Vec::new();
            let leaf = |program: &mut Vec<Op>, shape: &[u32]| {
                input_leaf(
                    program,
                    dtype,
                    shape.iter().map(|&size| Extent::Static(size)).collect(),
                    "x",
                )
            };
            let activation = leaf(&mut program, activation);
            let weight = leaf(&mut program, weight);
            let product = elementwise(
                &mut program,
                dtype,
                ScalarOp::Multiply,
                &[(weight, maps.0), (activation, maps.1)],
            )
            .expect("product appends");
            reduce_like(
                &mut program,
                ScalarOp::Add,
                ReduceInit::Zero,
                product,
                &format!("{0}->{0}", maps.0.rsplit("->").next().unwrap_or_default()),
                maps.2,
            )
            .expect("reduce appends");
            program
        }

        fn attention_program(dtype: DType) -> Vec<Op> {
            let mut program = Vec::new();
            let mut leaf = |name: &str, shape: &[u32]| {
                input_leaf(
                    &mut program,
                    dtype,
                    shape.iter().map(|&size| Extent::Static(size)).collect(),
                    name,
                )
            };
            let (query, key, value) = (
                leaf("q", &[3, 3, 2]),
                leaf("k", &[5, 3, 2]),
                leaf("v", &[5, 3, 2]),
            );
            let scale = scalar_constant_like(&mut program, 0.5, query).expect("scale builds");
            non_causal_attention_heads(&mut program, &[(query, key)], value, scale, "u", "i", "d")
                .expect("attention builds");
            program
        }

        fn dense_batched_programs(dtype: DType) -> Vec<(&'static str, Vec<Op>)> {
            let maps = ("ok->abok", "abk->abok", "abo->abok");
            vec![
                (
                    "one activation-only token axis",
                    dense_program(
                        dtype,
                        &[64, 16],
                        &[8, 16],
                        ("ok->tok", "tk->tok", "to->tok"),
                    ),
                ),
                (
                    "two activation-only token axes",
                    dense_program(dtype, &[2, 3, 16], &[8, 16], maps),
                ),
                (
                    "two wide activation-only token axes",
                    dense_program(dtype, &[40, 3, 16], &[8, 16], maps),
                ),
                ("attention heads", attention_program(dtype)),
            ]
        }

        fn metal_old_decision(op: &BoundOp, facts: &Executes) -> Option<ContractionForm> {
            let (_, contraction) = dense_batched_contraction(op)?;
            let BoundOpKind::Reduce { output_axes, .. } = &op.kind else {
                return None;
            };
            let axis = output_axes[contraction.tile_token()?];
            let tile = ProductContraction {
                token_total: op.extents[axis as usize],
                ..contraction
            };
            Some(contraction_form(&tile, facts))
        }

        #[test]
        fn lower_writes_the_dense_batched_form_metal_decided_before() {
            let dtype = tiled_gemm_op(1, 16, 1).dtype;
            let low = Executes::BASE
                .with(Form::TiledContraction)
                .with_contraction(ContractionLimits::new(2, 2));
            let mut checked = 0;
            let mut tiled = 0;
            for (name, program) in dense_batched_programs(dtype) {
                let shapes = infer(&program, &[]).expect("program infers");
                let outputs = [NodeId((program.len() - 1) as u32)];
                let bound = bind(&program, &shapes, &outputs, NumericPolicy::default())
                    .expect("program binds");
                for facts in [with_contraction_grants_for(Executes::BASE, &EmitKnobs::default()), low] {
                    let mut ops = bound.clone();
                    lower(&mut ops, NumericPolicy::default(), &facts);
                    for op in &ops {
                        let unpacked = op
                            .operand_formats()
                            .flatten()
                            .all(|format| format.one_element_float_layout().is_some());
                        let expected = metal_old_decision(op, &facts).filter(|_| unpacked);
                        assert_eq!(op.batched_contraction_form, expected, "{name}");
                        checked += usize::from(expected.is_some());
                        tiled += usize::from(expected == Some(ContractionForm::Tiled));
                    }
                }
            }
            assert!(
                checked >= 8,
                "every program lowers a dense batched form: {checked}"
            );
            assert!(tiled > 0, "one program reaches the tiled form: {tiled}");
        }

        fn contraction_cells() -> Vec<(String, BoundOp)> {
            let minimum = crate::sized::TILED_GEMM_MIN_TOKENS as u32;
            let activation = Codec::every()
                .find(|codec| codec.is_quantized_activation())
                .expect("the codec table holds a quantized activation format");
            let mut cells = Vec::new();
            for codec in Codec::every().filter(|codec| !codec.is_quantized_activation()) {
                for tokens in [1_u32, 8, minimum - 1, minimum, 64, 512] {
                    let dense = tiled_gemm_op(tokens, 256, 4);
                    let other = dense.operands()[1].0;
                    let weight = dense.operands()[0].0;
                    let mut broadcast = reading_packed(dense.clone(), weight, codec);
                    if let BoundOpKind::Reduce {
                        output_axes,
                        epilogue_broadcast_axes,
                        ..
                    } = &mut broadcast.kind
                    {
                        *epilogue_broadcast_axes = output_axes.clone();
                    }
                    let pair = reading_packed(
                        reading_packed(dense.clone(), weight, codec),
                        other,
                        activation,
                    );
                    let gathered = gathered_matmul_op(tokens, 8, 8, 256);
                    let gathered =
                        reading_packed(gathered.clone(), gathered.operands()[0].0, codec);
                    cells.push((
                        format!("{codec:?} dense {tokens}"),
                        packed_weight(dense, codec),
                    ));
                    cells.push((format!("{codec:?} broadcast {tokens}"), broadcast));
                    cells.push((format!("{codec:?} pair {tokens}"), pair));
                    cells.push((format!("{codec:?} gathered {tokens}"), gathered));
                }
            }
            let dtype = tiled_gemm_op(1, 16, 1).dtype;
            for (name, program) in dense_batched_programs(dtype) {
                let shapes = infer(&program, &[]).expect("program infers");
                let outputs = [NodeId((program.len() - 1) as u32)];
                let bound = bind(&program, &shapes, &outputs, NumericPolicy::default())
                    .expect("program binds");
                cells.extend(bound.into_iter().map(|op| (String::from(name), op)));
            }
            cells
        }

        fn packed_weight(op: BoundOp, codec: Codec) -> BoundOp {
            let weight = op.operands()[0].0;
            reading_packed(op, weight, codec)
        }

        #[test]
        fn lowered_tiled_form_implies_dense_facts_and_grouped_form_gathered_facts_at_their_minimums()
         {
            let facts = with_contraction_grants_for(Executes::BASE, &EmitKnobs::default());
            let limits = facts
                .contraction
                .expect("the grants carry contraction limits");
            let (mut checked, mut tiled, mut grouped, mut batched_tiled) = (0, 0, 0, 0);
            for (name, op) in contraction_cells() {
                let mut ops = [op];
                lower(&mut ops, NumericPolicy::default(), &facts);
                let [op] = ops;
                let product = contraction_slot(&op)
                    .and_then(|slot| unit_batched_product_contraction(&op, slot));
                match op.contraction_form {
                    Some(ContractionForm::Tiled) => {
                        let product = product.expect("a tiled form rests on contraction facts");
                        assert_eq!(product.gathered_operands, 0, "{name}: tiled is dense");
                        assert!(
                            product.token_total
                                >= limits.tiled_min_tokens_for(product.weight_format.as_ref()),
                            "{name}: {} tokens under the tiled minimum",
                            product.token_total
                        );
                        tiled += 1;
                    }
                    Some(ContractionForm::Grouped) => {
                        let product = product.expect("a grouped form rests on contraction facts");
                        assert_eq!(product.gathered_operands, 1, "{name}: grouped is gathered");
                        assert!(
                            product.expected_tokens_per_expert() >= limits.grouped_min_tokens,
                            "{name}: {} expected tokens per expert under the grouped minimum",
                            product.expected_tokens_per_expert()
                        );
                        grouped += 1;
                    }
                    Some(ContractionForm::Rowwise) | None => {}
                }
                if op.batched_contraction_form == Some(ContractionForm::Tiled) {
                    let tile =
                        dense_batched_tile(&op).expect("a batched tiled form rests on a tile");
                    assert!(
                        tile.token_total >= limits.tiled_min_tokens,
                        "{name}: batched tile of {} tokens under the tiled minimum",
                        tile.token_total
                    );
                    batched_tiled += 1;
                }
                checked += 1;
            }
            assert!(checked > 0, "cells lowered: {checked}");
            assert!(tiled > 0, "a cell reaches the tiled form: {tiled}");
            assert!(grouped > 0, "a cell reaches the grouped form: {grouped}");
            assert!(
                batched_tiled > 0,
                "a cell reaches the batched tiled form: {batched_tiled}"
            );
        }

        #[test]
        fn a_round_batched_fold_lowers_rowwise_where_its_per_round_reduce_takes_a_form() {
            let minimum = crate::sized::TILED_GEMM_MIN_TOKENS;
            let facts = Executes::BASE
                .with(Form::TiledContraction)
                .with(Form::GroupedContraction)
                .with_contraction(ContractionLimits::new(minimum, minimum));
            let (mut checked, mut grouped, mut tiled) = (0, 0, 0);
            for codec in Codec::every().filter(|codec| !codec.is_quantized_activation()) {
                for tokens in [1_u32, 8, 63, 64, 65, 512] {
                    let sources = [
                        ("gathered", gathered_matmul_op(tokens, 4, 8, 256)),
                        ("dense", tiled_gemm_op(tokens, 256, 4)),
                    ];
                    for (name, source) in sources {
                        let weight = source.operands()[0].0;
                        let per_round = reading_packed(source, weight, codec);
                        let rolled = round_batched(per_round.clone());
                        let plain = lowered(&per_round, &facts);
                        assert_eq!(
                            lowered(&rolled, &facts),
                            plain.map(|_| ContractionForm::Rowwise),
                            "{name} at {tokens} tokens"
                        );
                        let reaches = u64::from(tokens) >= minimum;
                        grouped += usize::from(
                            plain == Some(ContractionForm::Grouped)
                                && name == "gathered"
                                && reaches,
                        );
                        tiled += usize::from(plain == Some(ContractionForm::Tiled));
                        checked += usize::from(plain.is_some());
                    }
                }
            }
            assert!(checked > 0, "cells lowered: {checked}");
            assert!(
                grouped > 0,
                "a per-round reduce reaches the grouped form: {grouped}"
            );
            assert!(
                tiled > 0,
                "a per-round reduce reaches the tiled form: {tiled}"
            );
        }

        #[test]
        fn a_granted_round_axis_lets_the_round_fold_take_the_form_of_its_per_round_reduce() {
            let minimum = crate::sized::TILED_GEMM_MIN_TOKENS;
            let facts = Executes::BASE
                .with(Form::TiledContraction)
                .with(Form::GroupedContraction)
                .with(Form::RoundBatchedContraction)
                .with_contraction(ContractionLimits::new(minimum, minimum));
            let codec = Codec::every()
                .find(|codec| !codec.is_quantized_activation())
                .expect("the codec table holds a weight codec");
            let tokens = u32::try_from(minimum).expect("the tiled minimum fits a token extent");
            let mut checked = 0;
            for source in [
                gathered_matmul_op(tokens, 4, 8, 256),
                tiled_gemm_op(tokens, 256, 4),
            ] {
                let weight = source.operands()[0].0;
                let per_round = reading_packed(source, weight, codec);
                let rolled = round_batched(per_round.clone());
                let plain = lowered(&per_round, &facts);
                assert_eq!(lowered(&rolled, &facts), plain);
                checked += usize::from(plain.is_some());
            }
            assert!(checked > 0, "no cell lowered a contraction form: {checked}");
        }

        #[test]
        fn facts_without_contraction_limits_lower_every_program_rowwise() {
            let mut checked = 0;
            for (name, op, _) in programs() {
                assert_eq!(
                    lowered(&op, &Executes::BASE),
                    Some(ContractionForm::Rowwise),
                    "{name}"
                );
                checked += 1;
            }
            assert_eq!(checked, 5);
        }
    }

    mod reduce_schedule {
        use proxima_numeric::run_plan::run_admits;
        use proxima_numeric::{NumericPolicy, NumericRewrite, admit};
        use proxima_tensor::{
            BoundOp, BoundOpKind, Executes, NodeId, PackedDotSchedule, PositionFold, ReduceLimits,
            ScalarOp,
        };

        use crate::fixture_format::reading_packed;
        use crate::lowering::{Codec, lower, reduce_shape_is_cooperative};
        use crate::msl::tests::{
            elementwise_tanh_op, gathered_matmul_op, matmul_op_with_reduce, plane_sum_op,
            rowwise_sum_op, selection_folded_matmul_op, single_axis_sum_op, tiled_gemm_op,
        };

        fn metal_facts() -> Executes {
            Executes::BASE.with_reduce(ReduceLimits {
                tree_width: Some(32),
                min_fold_len: 2,
                serial_below_len: 32,
                serial_min_outputs: 65_536,
                serial_only: false,
                static_fold_unroll_below: Some(32),
                cooperative_unroll: Some(8),
            })
        }

        struct Case {
            name: &'static str,
            op: BoundOp,
            admits_tree: bool,
            folds_under_relaxed: bool,
        }

        fn case(name: &'static str, op: BoundOp, admits_tree: bool, folds: bool) -> Case {
            Case {
                name,
                op,
                admits_tree,
                folds_under_relaxed: folds,
            }
        }

        pub(super) fn round_batched(reduce: BoundOp) -> BoundOp {
            let BoundOpKind::Reduce {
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
                ..
            } = reduce.kind
            else {
                unreachable!("the fixture is a reduce")
            };
            BoundOp {
                kind: BoundOpKind::RoundBatchedReduce {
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
                    round_count: 2,
                    round_routes: vec![NodeId(0), NodeId(0)],
                    round_outputs: vec![NodeId(1), NodeId(1)],
                },
                ..reduce
            }
        }

        fn round_batched_sources() -> Vec<Case> {
            vec![
                case(
                    "round_batched_long_sum",
                    single_axis_sum_op(4096),
                    true,
                    true,
                ),
                case(
                    "round_batched_short_fold_many_outputs_prefers_serial",
                    rowwise_sum_op(1_024_000, 8),
                    false,
                    false,
                ),
                case(
                    "round_batched_gathered_route_moves_along_reduction",
                    selection_folded_matmul_op(512, 8, 32, 128, 256),
                    false,
                    false,
                ),
                case(
                    "round_batched_subtract_is_not_associative",
                    matmul_op_with_reduce(4, 8, 3, ScalarOp::Subtract),
                    false,
                    false,
                ),
            ]
        }

        fn representative_ops() -> Vec<Case> {
            let batched = round_batched_sources().into_iter().map(|source| Case {
                op: round_batched(source.op),
                ..source
            });
            let mut cases = unbatched_ops();
            cases.extend(batched);
            cases
        }

        #[test]
        fn a_round_batched_reduce_lowers_to_the_fields_of_its_unbatched_fold() {
            let mut checked = 0;
            for source in round_batched_sources() {
                let batched = round_batched(source.op.clone());
                for policy in [NumericPolicy::default(), NumericPolicy::llama_relaxed()] {
                    for executes in [metal_facts(), Executes::BASE] {
                        let plain = lowered(source.op.clone(), policy, &executes);
                        let rolled = lowered(batched.clone(), policy, &executes);
                        assert_eq!(
                            (rolled.reduce_admits_tree, rolled.reduce_folds_as_tree),
                            (plain.reduce_admits_tree, plain.reduce_folds_as_tree),
                            "{} under {policy:?}",
                            source.name
                        );
                        checked += 1;
                    }
                }
            }
            assert_eq!(checked, 16);
        }

        fn unbatched_ops() -> Vec<Case> {
            vec![
                case("long_sum", single_axis_sum_op(4096), true, true),
                case(
                    "unit_axis_sum_below_min_fold_len",
                    single_axis_sum_op(1),
                    false,
                    false,
                ),
                case(
                    "short_fold_many_outputs_prefers_serial",
                    rowwise_sum_op(1_024_000, 8),
                    false,
                    false,
                ),
                case(
                    "short_fold_few_outputs_stays_tree",
                    rowwise_sum_op(1024, 8),
                    true,
                    true,
                ),
                case(
                    "output_threshold_edge_prefers_serial",
                    rowwise_sum_op(65_536, 8),
                    false,
                    false,
                ),
                case(
                    "long_fold_many_outputs_stays_tree",
                    rowwise_sum_op(1_024_000, 64),
                    true,
                    true,
                ),
                case(
                    "max",
                    matmul_op_with_reduce(4, 256, 5, ScalarOp::Maximum),
                    true,
                    true,
                ),
                case(
                    "subtract_is_not_associative",
                    matmul_op_with_reduce(4, 8, 3, ScalarOp::Subtract),
                    false,
                    false,
                ),
                case(
                    "gathered_route_moves_along_reduction",
                    selection_folded_matmul_op(512, 8, 32, 128, 256),
                    false,
                    false,
                ),
                case(
                    "elementwise_has_no_reduce",
                    elementwise_tanh_op(8),
                    false,
                    false,
                ),
            ]
        }

        fn lowered(mut op: BoundOp, policy: NumericPolicy, executes: &Executes) -> BoundOp {
            lower(std::slice::from_mut(&mut op), policy, executes);
            op
        }

        #[test]
        fn lower_is_idempotent() {
            for case in representative_ops() {
                for policy in [NumericPolicy::default(), NumericPolicy::llama_relaxed()] {
                    let once = lowered(case.op.clone(), policy, &metal_facts());
                    let twice = lowered(once.clone(), policy, &metal_facts());
                    assert_eq!(once, twice, "{} under {policy:?}", case.name);
                }
            }
        }

        #[test]
        fn lower_with_metal_facts_matches_the_expected_schedule_truth_table() {
            for case in representative_ops() {
                let relaxed = lowered(
                    case.op.clone(),
                    NumericPolicy::llama_relaxed(),
                    &metal_facts(),
                );
                assert_eq!(
                    relaxed.reduce_admits_tree, case.admits_tree,
                    "{} admits",
                    case.name
                );
                assert_eq!(
                    relaxed.reduce_folds_as_tree, case.folds_under_relaxed,
                    "{} folds under relaxed",
                    case.name
                );
                let exact = lowered(case.op.clone(), NumericPolicy::default(), &metal_facts());
                assert_eq!(
                    exact.reduce_admits_tree, case.admits_tree,
                    "{} admits",
                    case.name
                );
                assert!(
                    !exact.reduce_folds_as_tree,
                    "{} folds under bit-exact",
                    case.name
                );
            }
        }

        #[test]
        fn lower_without_reduce_limits_matches_the_shared_cuda_predicates() {
            for case in representative_ops() {
                for policy in [NumericPolicy::default(), NumericPolicy::llama_relaxed()] {
                    let bound = lowered(case.op.clone(), policy, &Executes::BASE);
                    assert_eq!(
                        bound.reduce_admits_tree,
                        reduce_shape_is_cooperative(&case.op),
                        "{}",
                        case.name
                    );
                    assert_eq!(
                        bound.reduce_folds_as_tree,
                        reduce_shape_is_cooperative(&case.op)
                            && admit(policy, NumericRewrite::TreeReduce).is_ok(),
                        "{} under {policy:?}",
                        case.name
                    );
                }
            }
        }

        #[test]
        fn lower_keeps_every_fold_serial_under_a_bit_exact_policy() {
            for case in representative_ops() {
                for executes in [metal_facts(), Executes::BASE] {
                    let bound = lowered(case.op.clone(), NumericPolicy::bit_exact(), &executes);
                    assert!(!bound.reduce_folds_as_tree, "{}", case.name);
                }
            }
        }

        #[test]
        fn lower_keeps_a_fold_serial_when_the_device_has_no_tree_width_or_forces_serial() {
            let op = single_axis_sum_op(4096);
            let relaxed = NumericPolicy::llama_relaxed();
            let base = metal_facts();
            let limits = base.reduce.expect("metal facts carry reduce limits");
            let no_width = base.with_reduce(ReduceLimits {
                tree_width: None,
                ..limits
            });
            let forced = base.with_reduce(ReduceLimits {
                serial_only: true,
                ..limits
            });
            for executes in [no_width, forced] {
                let bound = lowered(op.clone(), relaxed, &executes);
                assert!(bound.reduce_admits_tree);
                assert!(!bound.reduce_folds_as_tree);
            }
        }

        #[cfg(any(feature = "cuda", feature = "wgpu-backend"))]
        #[test]
        fn short_middle_sum_uses_adjacent_outputs_only_with_enough_parallel_work() {
            use crate::reduce_golden_cases_tests::middle_axis_sum;

            let facts = metal_facts().with_wave_width(Some(32));
            for (fold, width, cooperative) in [(8, 1024, false), (9, 1024, true), (8, 1023, true)] {
                let op = middle_axis_sum(proxima_numeric::NumericFormat::host_element().to_dtype().unwrap(), 2, fold, width);
                for source in [round_batched(op.clone()), op] {
                    let bound = lowered(source, NumericPolicy::llama_relaxed(), &facts);
                    assert_eq!(bound.reduce_folds_as_tree, cooperative);
                    assert_eq!(bound.cooperative_dispatch, Some(cooperative));
                }
            }
        }

        #[test]
        fn lower_writes_unit_stride_only_for_a_one_axis_cooperative_reduce_within_32_bit_reach() {
            let relaxed = NumericPolicy::llama_relaxed();
            let serial_policy = NumericPolicy::default();
            let metal_wide = metal_facts()
                .with_wave_width(Some(32))
                .with_reduce_widening(Some(4), Some(256), Some(1024));
            let table: [(&str, BoundOp, NumericPolicy, bool); 5] = [
                (
                    "rank-1 matvec row of 4096",
                    single_axis_sum_op(4096),
                    relaxed,
                    true,
                ),
                (
                    "rank-2 reduce folds two axes",
                    plane_sum_op(64, 4096),
                    relaxed,
                    false,
                ),
                (
                    "gathered expert projection in reach",
                    gathered_matmul_op(8, 16, 2048, 4096),
                    relaxed,
                    true,
                ),
                (
                    "operand reach past 2^30",
                    single_axis_sum_op(1 << 31),
                    relaxed,
                    false,
                ),
                (
                    "serial policy keeps the width and the walk",
                    single_axis_sum_op(4096),
                    serial_policy,
                    true,
                ),
            ];
            for (name, op, policy, expected) in table {
                let bound = lowered(op, policy, &metal_wide);
                assert_eq!(bound.reduce_unit_stride, expected, "{name}");
            }
        }

        #[test]
        fn lower_writes_no_unit_stride_where_no_cooperative_width_exists() {
            let relaxed = NumericPolicy::llama_relaxed();
            let bound = lowered(single_axis_sum_op(4096), relaxed, &metal_facts());
            assert_eq!(bound.reduce_width, None);
            assert!(!bound.reduce_unit_stride);
        }

        fn packed(op: BoundOp) -> BoundOp {
            let weight = op.operands()[0].0;
            let format = Codec::ALL
                .into_iter()
                .find(|format| !format.is_quantized_activation())
                .expect("the codec table holds a weight format");
            reading_packed(op, weight, format)
        }

        fn unroll_facts(unroll: Option<u64>) -> Executes {
            let facts = metal_facts().with_wave_width(Some(32));
            let limits = facts.reduce.expect("metal facts carry reduce limits");
            facts.with_reduce(ReduceLimits {
                cooperative_unroll: unroll,
                ..limits
            })
        }

        #[test]
        fn lower_writes_the_device_unroll_for_a_plain_cooperative_reduce() {
            let relaxed = NumericPolicy::llama_relaxed();
            let bound = lowered(single_axis_sum_op(4096), relaxed, &unroll_facts(Some(8)));
            assert!(bound.reduce_width.is_some());
            assert_eq!(bound.reduce_unroll, Some(8));
            assert_eq!(bound.reduce_epilogue_unroll, Some(8));
        }

        #[test]
        fn lower_writes_no_unroll_for_a_packed_weight_row() {
            let relaxed = NumericPolicy::llama_relaxed();
            let facts = unroll_facts(Some(8));
            let plain = lowered(tiled_gemm_op(1, 256, 4), relaxed, &facts);
            assert_eq!(plain.reduce_unroll, Some(8));
            let bound = lowered(packed(tiled_gemm_op(1, 256, 4)), relaxed, &facts);
            assert!(bound.operand_formats().any(|format| format.is_some()));
            assert_eq!(bound.reduce_unroll, None);
            assert_eq!(bound.reduce_epilogue_unroll, Some(8));
        }

        #[test]
        fn gather_binding_matches_dispatch_order() {
            let op = gathered_matmul_op(8, 16, 2048, 4096);
            let slots = crate::lowering::gather_slots(&op);
            for (index, slot) in slots.iter().enumerate() {
                assert_eq!(crate::lowering::gather_slot(&op, index), *slot);
            }
            assert_eq!(crate::lowering::gather_slot(&op, slots.len()), None);
        }

        #[test]
        fn lower_writes_no_unroll_for_a_gathered_row() {
            let relaxed = NumericPolicy::llama_relaxed();
            let bound = lowered(
                gathered_matmul_op(8, 16, 2048, 4096),
                relaxed,
                &unroll_facts(Some(8)),
            );
            assert!(bound.reduce_width.is_some());
            assert_eq!(bound.reduce_unroll, None);
            assert_eq!(bound.reduce_epilogue_unroll, Some(8));
        }

        #[test]
        fn lower_writes_no_unroll_where_the_device_states_none_or_one() {
            let relaxed = NumericPolicy::llama_relaxed();
            for unroll in [None, Some(1), Some(0)] {
                let bound = lowered(single_axis_sum_op(4096), relaxed, &unroll_facts(unroll));
                assert!(bound.reduce_width.is_some());
                assert_eq!(bound.reduce_unroll, None, "{unroll:?}");
                assert_eq!(bound.reduce_epilogue_unroll, None, "{unroll:?}");
            }
        }

        #[test]
        fn lower_writes_no_unroll_for_a_reduce_the_device_does_not_admit() {
            let relaxed = NumericPolicy::llama_relaxed();
            let bound = lowered(single_axis_sum_op(1), relaxed, &unroll_facts(Some(8)));
            assert_eq!(bound.reduce_width, None);
            assert_eq!(bound.reduce_unroll, None);
            assert_eq!(bound.reduce_epilogue_unroll, None);
        }

        fn lane_run_of(
            format: Codec,
            k: u32,
            unsafe_sources: bool,
            broadcast: bool,
        ) -> Option<u32> {
            let weight = tiled_gemm_op(1, k, 4);
            let node = weight.operands()[0].0;
            let mut op = reading_packed(weight, node, format);
            if let BoundOpKind::Reduce {
                epilogue_broadcast_axes,
                ..
            } = &mut op.kind
                && broadcast
            {
                epilogue_broadcast_axes.push(2);
            }
            let facts = unroll_facts(Some(8)).with_unsafe_expert_sources(unsafe_sources);
            lowered(op, NumericPolicy::llama_relaxed(), &facts).reduce_lane_run
        }

        #[test]
        fn narrow_multi_run_splits_only_long_reductions() {
            let facts = crate::msl::executes()
                .with_activation_rows_per_fold(Some(8))
                .with_packed_lane_run_bytes(Some(4))
                .with_packed_k_split_max(Some(8));
            for (k, features, expected) in [(4096, 256, Some(4)), (256, 256, None), (4096, 2048, None)] {
                let op = tiled_gemm_op(3, k, features);
                let weight = op.operands()[0].0;
                let packed = reading_packed(op, weight, Codec::Block(proxima_numeric::block_layout::BlockLayout::Q8_0));
                let plan = lowered(packed, NumericPolicy::llama_relaxed(), &facts);
                assert_eq!(plan.packed_row_k_split, expected);
            }
        }

        #[test]
        fn packed_lane_run_accepts_one_complete_tile_but_not_a_second() {
            let facts = crate::msl::executes()
                .with_activation_rows_per_fold(Some(3))
                .with_packed_lane_run_bytes(Some(8))
                .with_packed_k_split_max(Some(8));
            for (tokens, features, expected) in [
                (2, 64, Some(8)),
                (3, 64, Some(8)),
                (3, 2048, None),
                (4, 64, None),
            ] {
                let op = tiled_gemm_op(tokens, 4096, features);
                let weight = op.operands()[0].0;
                let packed = reading_packed(op, weight, Codec::Block(proxima_numeric::block_layout::BlockLayout::Q8_0));
                let plan = lowered(packed, NumericPolicy::llama_relaxed(), &facts);
                assert_eq!(plan.packed_row_lane_run_bytes, expected);
            }
        }

        #[test]
        fn packed_lane_run_bounds_live_features_before_dispatch() {
            let facts = crate::msl::executes()
                .with_activation_rows_per_fold(Some(8))
                .with_packed_lane_run_bytes(Some(4));
            for (features, expected) in [(64, 1), (2048, 2)] {
                let op = tiled_gemm_op(3, 256, features);
                let weight = op.operands()[0].0;
                let packed = reading_packed(op, weight, Codec::Block(proxima_numeric::block_layout::BlockLayout::Q8_0));
                let plan = lowered(packed, NumericPolicy::llama_relaxed(), &facts);
                assert_eq!(plan.packed_row_rows, Some(expected));
                assert_eq!(plan.packed_row_simdgroup_rows, Some(expected));
            }
        }

        #[test]
        fn packed_lane_run_requires_reassociation_and_an_enabled_width() {
            let bytes = u32::BITS / u8::BITS;
            let facts = crate::msl::executes()
                .with_activation_rows_per_fold(Some(8))
                .with_packed_lane_run_bytes(Some(bytes));
            let schedule = |policy, facts: &Executes| {
                let op = tiled_gemm_op(3, 256, 64);
                let weight = op.operands()[0].0;
                let packed = reading_packed(op, weight, Codec::Block(proxima_numeric::block_layout::BlockLayout::Q8_0));
                lowered(packed, policy, facts).packed_row_lane_run_bytes
            };
            let relaxed = NumericPolicy::llama_relaxed();
            assert_eq!(schedule(relaxed, &facts), Some(bytes));
            assert_eq!(schedule(NumericPolicy::bit_exact(), &facts), None);
            assert_eq!(
                schedule(relaxed, &facts.with_packed_lane_run_bytes(Some(0))),
                None
            );
        }

        fn lowered_packed_row(format: Codec, k: u32, facts: &Executes) -> BoundOp {
            let weight = tiled_gemm_op(1, k, 4);
            let node = weight.operands()[0].0;
            let op = reading_packed(weight, node, format);
            lowered(op, NumericPolicy::llama_relaxed(), facts)
        }

        fn widening_facts() -> Executes {
            unroll_facts(Some(8)).with_reduce_widening(Some(4), Some(256), Some(1024))
        }

        fn weight_formats_of(elements: u16) -> Vec<Codec> {
            Codec::ALL
                .into_iter()
                .filter(|format| !format.is_quantized_activation())
                .filter(|format| {
                    format
                        .block_layout()
                        .is_some_and(|layout| layout.elements == elements)
                })
                .collect()
        }

        fn super_block_formats() -> Vec<Codec> {
            weight_formats_of(256)
                .into_iter()
                .filter(|format| run_admits(format, 8))
                .collect()
        }

        #[test]
        fn lower_writes_run_8_for_every_256_element_format_run_admits_accepts_at_wave_32() {
            let formats = super_block_formats();
            assert!(formats.len() >= 3, "{} super-block formats", formats.len());
            for format in formats {
                for k in [256, 1024] {
                    assert_eq!(
                        lane_run_of(format, k, false, false),
                        Some(8),
                        "{format:?} {k}"
                    );
                }
            }
        }

        #[test]
        fn lower_writes_the_packed_dot_schedule_for_a_packed_reduce_only_under_cpu_facts() {
            let format = *super_block_formats()
                .first()
                .expect("a 256-element format exists");
            let bound = lowered_packed_row(format, 256, &Executes::CPU);
            assert_eq!(
                bound.cpu_packed_dot,
                Some(PackedDotSchedule {
                    activation: None,
                    fused_decode: true,
                    positions: PositionFold {
                        tiled: format
                            .block_layout()
                            .is_some_and(|layout| Executes::CPU.position_tiled_by_layout.contains(&layout)),
                        wide: true,
                    },
                })
            );
            #[cfg(feature = "cuda")]
            let fact_sets = vec![
                crate::msl::executes(),
                crate::cuda::executes(&crate::cuda::target::Target::CUDA),
            ];
            #[cfg(not(feature = "cuda"))]
            let fact_sets = vec![crate::msl::executes()];
            for facts in &fact_sets {
                let bound = lowered_packed_row(format, 256, facts);
                assert_eq!(bound.cpu_packed_dot, None, "{facts:?}");
            }
        }

        #[test]
        fn lower_pins_a_lane_run_ops_width_to_the_wave_even_where_the_device_widens() {
            let facts = widening_facts();
            let wave = facts.wave_width.expect("the facts state a wave width");
            let formats = super_block_formats();
            assert!(
                !formats.is_empty(),
                "the codec table holds super-block formats"
            );
            for format in formats {
                let bound = lowered_packed_row(format, 256, &facts);
                assert!(bound.reduce_lane_run.is_some(), "{format:?}");
                assert_eq!(bound.reduce_width, Some(wave), "{format:?}");
            }
        }

        #[test]
        fn lower_keeps_the_widened_width_where_expert_sources_switch_the_lane_run_off() {
            let facts = widening_facts().with_unsafe_expert_sources(true);
            let wave = facts.wave_width.expect("the facts state a wave width");
            let format = *super_block_formats()
                .first()
                .expect("a 256-element format takes a run of 8");
            let bound = lowered_packed_row(format, 256, &facts);
            assert_eq!(bound.reduce_lane_run, None);
            assert!(bound.reduce_width > Some(wave));
        }

        #[test]
        fn lower_writes_no_lane_run_for_a_32_element_block_format_since_its_run_is_one() {
            let formats = weight_formats_of(32);
            assert!(
                !formats.is_empty(),
                "the codec table holds 32-element blocks"
            );
            for format in formats {
                assert_eq!(lane_run_of(format, 256, false, false), None, "{format:?}");
            }
        }

        #[test]
        fn lower_leaves_a_32_element_block_formats_width_as_the_widening_rule_chose() {
            let facts = widening_facts();
            let dense = lowered(
                tiled_gemm_op(1, 256, 4),
                NumericPolicy::llama_relaxed(),
                &facts,
            );
            let widened = dense
                .reduce_width
                .expect("the dense row reduces cooperatively");
            assert!(Some(widened) > facts.wave_width);
            for format in weight_formats_of(32) {
                let bound = lowered_packed_row(format, 256, &facts);
                assert_eq!(bound.reduce_width, Some(widened), "{format:?}");
            }
        }

        #[proxima::test]
        #[case::expert_sources_keep_per_entry_codecs(256, true, false)]
        #[case::ragged_extent_is_not_whole_blocks(300, false, false)]
        #[case::broadcast_epilogue_is_not_the_lane_run_body(256, false, true)]
        async fn lower_writes_no_lane_run_when_the_shape_or_the_device_rules_it_out(
            #[case] k: u32,
            #[case] unsafe_sources: bool,
            #[case] broadcast: bool,
        ) {
            let format = *super_block_formats()
                .first()
                .expect("a 256-element format takes a run of 8");
            assert_eq!(lane_run_of(format, k, unsafe_sources, broadcast), None);
        }

        #[test]
        fn lower_writes_no_lane_run_for_a_reduce_over_two_axes() {
            let format = *super_block_formats()
                .first()
                .expect("a 256-element format takes a run of 8");
            let plane = plane_sum_op(64, 4096);
            let node = plane.operands()[0].0;
            let op = reading_packed(plane, node, format);
            let bound = lowered(op, NumericPolicy::llama_relaxed(), &unroll_facts(Some(8)));
            assert_eq!(bound.reduce_lane_run, None);
        }

        #[test]
        fn lower_writes_no_lane_run_for_a_dense_reduce_or_a_device_without_a_wave_width() {
            let relaxed = NumericPolicy::llama_relaxed();
            let dense = lowered(tiled_gemm_op(1, 256, 4), relaxed, &unroll_facts(Some(8)));
            assert_eq!(dense.reduce_lane_run, None);
            let format = *super_block_formats()
                .first()
                .expect("a 256-element format takes a run of 8");
            let weight = tiled_gemm_op(1, 256, 4);
            let node = weight.operands()[0].0;
            let packed_op = reading_packed(weight, node, format);
            let no_wave = metal_facts();
            assert_eq!(no_wave.wave_width, None);
            assert_eq!(lowered(packed_op, relaxed, &no_wave).reduce_lane_run, None);
        }

        #[test]
        fn lower_writes_the_width_each_backends_old_rule_chose() {
            let relaxed = NumericPolicy::llama_relaxed();
            let wave_only = metal_facts().with_wave_width(Some(32));
            let metal_wide = wave_only.with_reduce_widening(Some(4), Some(256), Some(1024));
            let cuda = wave_only.with_reduce_widening(Some(4), None, Some(1024));
            let table: [(&str, &Executes, u32, Option<u32>); 8] = [
                ("metal 4096 caps at 256", &metal_wide, 4096, Some(256)),
                ("metal 256 takes 64", &metal_wide, 256, Some(64)),
                ("metal 64 stays one simdgroup", &metal_wide, 64, Some(32)),
                ("cuda 4096 stays one warp", &cuda, 4096, Some(32)),
                ("wgsl 4096 is the subgroup", &wave_only, 4096, Some(32)),
                ("cuda 64 stays one warp", &cuda, 64, Some(32)),
                ("metal below the min fold", &metal_wide, 1, None),
                ("no wave width states none", &metal_facts(), 4096, None),
            ];
            for (name, executes, reduce_len, expected) in table {
                let bound = lowered(single_axis_sum_op(reduce_len), relaxed, executes);
                assert_eq!(bound.reduce_width, expected, "{name}");
            }
        }
    }

    pub(crate) mod elementwise_plan {
        use alloc::vec;

        use proxima_tensor::{Executes, Layout};

        use super::super::{
            dense_layout, elementwise_coordinate_width, elementwise_reciprocal_walk,
        };
        use crate::msl::executes;

        #[test]
        fn the_reciprocal_walk_is_planned_exactly_inside_the_devices_window() {
            let facts = executes();
            let min = facts
                .elementwise_reciprocal_min
                .expect("metal states a minimum");
            let max = facts
                .elementwise_reciprocal_max
                .expect("metal states a maximum");

            let table = [(min - 1, false), (min, true), (max, true), (max + 1, false)];

            for (total, expected) in table {
                assert_eq!(elementwise_reciprocal_walk(total, &[0], &facts), expected);
            }
            assert!(
                !elementwise_reciprocal_walk(min, &[], &facts),
                "rank 0 decodes nothing"
            );
            assert!(!elementwise_reciprocal_walk(min, &[0], &Executes::CPU));
            assert!(!elementwise_reciprocal_walk(min, &[0], &Executes::BASE));
        }

        #[test]
        fn the_coordinate_widens_to_eight_bytes_past_the_narrow_width() {
            let narrow = u64::from(u32::MAX);

            let widths = vec![
                elementwise_coordinate_width(0, 4),
                elementwise_coordinate_width(narrow, 4),
                elementwise_coordinate_width(narrow + 1, 4),
            ];

            assert_eq!(widths, vec![4, 4, 8]);
        }

        #[test]
        fn a_dense_layout_reads_row_major_and_a_broadcast_does_not() {
            let dense = Layout {
                base: 0,
                strides: vec![8_i64, 4, 1].into(),
            };
            let broadcast = Layout {
                base: 0,
                strides: vec![0_i64, 4, 1].into(),
            };

            assert!(dense_layout(&dense, &[2, 2, 4]));
            assert!(!dense_layout(&broadcast, &[2, 2, 4]));
        }
    }
}
