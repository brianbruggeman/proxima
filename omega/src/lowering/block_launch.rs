//! The launch fields of a device that runs one block per output and states its block shape as
//! plain [`Executes`] facts: the lane-major reduce layout, the MoE and attention block widths, the
//! row-tiled attention tile and the multiprocessor-fill attention split. `lower` writes each onto
//! the op ([`BoundOp::reduce_lane_major`], [`BoundOp::reduce_width`],
//! [`BoundOp::attention_tile_rows`], [`BoundOp::attention_splits`]); a device that states none of
//! the facts gets `None` / `false`, never a guessed shape.

use proxima_numeric::{NumericPolicy, NumericRewrite, admit};
use proxima_tensor::{
    BoundOp, BoundOpKind, Executes, Keep, ScorePlanes, index32_reach_fits,
};

use crate::identity::reduce_epilogue_is_identity;

use super::{gather_count, reduction_dims};

const MMA_HEAD_DIMS: core::ops::RangeInclusive<u64> = 64..=256;

const MMA_HEAD_DIM_STEP: u64 = 16;

/// Floats one lane moves per vector load of a staged tile row.
const LANE_VECTOR_FLOATS: u64 = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AttentionClass {
    Static,
    CachedBound,
}

fn attention_class(kind: &BoundOpKind) -> Option<AttentionClass> {
    let BoundOpKind::CachedAttention {
        operands,
        cached_key_rows,
        head_dim,
        rotary_dim,
        attention_sink,
        planes,
        ..
    } = kind
    else {
        return None;
    };
    if *attention_sink {
        return None;
    }
    if *planes == ScorePlanes::Whole {
        let fits = operands.len() == 8 && *cached_key_rows == 0 && rotary_dim == head_dim;
        return fits.then_some(AttentionClass::Static);
    }
    let (static_operands, bound_operands) = if rotary_dim < head_dim {
        (11, 12)
    } else {
        (8, 9)
    };
    match operands.len() {
        count if count == static_operands => Some(AttentionClass::Static),
        count if count == bound_operands && *cached_key_rows > 0 => {
            Some(AttentionClass::CachedBound)
        }
        _ => None,
    }
}

/// Whether a tree-folded reduce lays its lanes along the last output axis: a broadcast-epilogue
/// reduce whose reduction axis is strided for every operand while the last output axis is the
/// contiguous one, so a warp's operand loads and epilogue stores land in one cache line and the
/// block's warps split the reduction. `false` for a device stating no lane-major warps or wave.
pub(super) fn reduce_lane_major(op: &BoundOp, executes: &Executes) -> bool {
    if executes.reduce_lane_major_warps.is_none() || executes.wave_width.is_none() {
        return false;
    }
    let BoundOpKind::Reduce {
        keep: Keep::Reduce,
        output_axes,
        epilogue_body,
        epilogue_operands,
        epilogue_broadcast_axes,
        ..
    } = &op.kind
    else {
        return false;
    };
    let reduce_dims = reduction_dims(op, output_axes);
    let (Some(&last_output), [reduce_dim]) = (output_axes.last(), reduce_dims.as_slice()) else {
        return false;
    };
    let operands = op.operands();
    let kept_rows: u64 = output_axes
        .iter()
        .map(|dim| op.extents[usize::from(*dim)])
        .product();
    op.reduce_folds_as_tree
        && !epilogue_broadcast_axes.is_empty()
        && kept_rows > 1
        && op.operand_formats().all(|format| format.is_none())
        && gather_count(op) == 0
        && !reduce_epilogue_is_identity(epilogue_body, epilogue_operands)
        && index32_reach_fits(op.extents[usize::from(*reduce_dim)])
        && operands
            .iter()
            .all(|(_, layout, _, _)| layout.stride(*reduce_dim) != 1)
        && operands
            .iter()
            .any(|(_, layout, _, _)| layout.stride(last_output) == 1)
}

/// Lanes of a lane-major reduce's block: the device's warps times its wave. Any other op keeps
/// the width `lower` already chose.
pub(super) fn lane_major_width(op: &BoundOp, executes: &Executes) -> Option<u32> {
    let lanes = executes
        .reduce_lane_major_warps
        .zip(executes.wave_width)
        .and_then(|(warps, wave)| warps.checked_mul(wave));
    if op.reduce_lane_major {
        lanes
    } else {
        op.reduce_width
    }
}

/// Block width of a `MoeTopK`: `expert_count` rounded up to whole waves, so every lane shuffle
/// reduces a full wave and the padding lanes past `expert_count` are masked rather than divergent.
/// `None` for any other op, a device stating no wave, and a device whose `MoeTopK` block is not
/// that width (`Executes::moe_block_rounds_to_wave`), so the op never states a width the
/// backend does not run.
pub(super) fn moe_block_width(op: &BoundOp, executes: &Executes) -> Option<u32> {
    let BoundOpKind::MoeTopK { expert_count, .. } = &op.kind else {
        return None;
    };
    if !executes.moe_block_rounds_to_wave {
        return None;
    }
    let wave = u64::from(executes.wave_width.filter(|wave| *wave > 0)?);
    u32::try_from(expert_count.div_ceil(wave).max(1) * wave).ok()
}

/// Block width of a `CachedAttention`: the device's attention warps times its wave. `None` for
/// any other op or a device stating no attention block.
pub(super) fn attention_block_width(op: &BoundOp, executes: &Executes) -> Option<u32> {
    if !matches!(op.kind, BoundOpKind::CachedAttention { .. }) {
        return None;
    }
    executes
        .attention_warps
        .zip(executes.wave_width)
        .and_then(|(warps, wave)| warps.checked_mul(wave))
}

fn rounds_operands(policy: NumericPolicy) -> bool {
    admit(policy, NumericRewrite::InputRounding).is_ok()
}

fn mma_head_dim_fits(head_dim: u64) -> bool {
    MMA_HEAD_DIMS.contains(&head_dim) && head_dim.is_multiple_of(MMA_HEAD_DIM_STEP)
}

fn head_dim_fits(
    head_dim: u64,
    planes: ScorePlanes,
    lane_floats: u64,
    policy: NumericPolicy,
) -> bool {
    match planes {
        ScorePlanes::Whole => {
            (head_dim > 0 && head_dim.is_multiple_of(4) && head_dim <= lane_floats)
                || (rounds_operands(policy) && mma_head_dim_fits(head_dim))
        }
        _ if rounds_operands(policy) => mma_head_dim_fits(head_dim),
        _ => head_dim == lane_floats,
    }
}

/// Query rows one block of a row-tiled cached attention covers: the device's tile items over
/// `query_groups`, when the op has at least the device's minimum rows, one to `items` query
/// groups, a head width the tiled body takes under `policy`, and plane widths whole vector loads.
/// `None` keeps one block per query vector, and for a device stating no tile facts or wave.
pub(super) fn attention_tile_rows(
    op: &BoundOp,
    policy: NumericPolicy,
    executes: &Executes,
) -> Option<u64> {
    let BoundOpKind::CachedAttention {
        query_rows,
        query_groups,
        head_dim,
        rotary_dim,
        planes,
        ..
    } = &op.kind
    else {
        return None;
    };
    let items = u64::from(executes.attention_tile_items?);
    let min_rows = u64::from(executes.attention_tile_min_rows?);
    let lane_floats = u64::from(executes.wave_width?) * LANE_VECTOR_FLOATS;
    let vector_planes = match planes {
        ScorePlanes::Whole => true,
        _ => {
            rotary_dim % 8 == 0
                && head_dim
                    .checked_sub(*rotary_dim)
                    .is_some_and(|rest| rest % 4 == 0)
        }
    };
    let fits = (1..=items).contains(query_groups)
        && head_dim_fits(*head_dim, *planes, lane_floats, policy)
        && vector_planes;
    (fits && *query_rows >= min_rows).then(|| items / query_groups)
}

/// Whether the device sizes attention splits by filling its multiprocessors rather than by keys
/// per split: it states the waves, the chunk ceiling and the least keys per chunk.
pub(crate) fn states_split_fill(executes: &Executes) -> bool {
    executes.attention_split_waves.is_some()
        && executes.attention_split_ceiling.is_some()
        && executes.attention_min_chunk_keys.is_some()
}

/// Chunks of the key range a decode vector is split across, or `None` when the kernel keeps one
/// block per vector. Only a runtime-length single-row query, or a whole-plane op below the
/// device's tiling rows, on a device with known multiprocessors splits: the grid is then too
/// small to fill them. A whole plane has no cached range, so its chunks are bounded by how many
/// least-keys chunks its keys fill.
pub(super) fn fill_splits(op: &BoundOp, executes: &Executes) -> Option<u32> {
    let BoundOpKind::CachedAttention {
        query_rows,
        new_key_rows,
        kv_heads,
        query_groups,
        planes,
        ..
    } = &op.kind
    else {
        return None;
    };
    let waves = u64::from(executes.attention_split_waves?);
    let cap = u64::from(executes.attention_split_ceiling?);
    let min_keys = u64::from(executes.attention_min_chunk_keys?.get());
    let tile_min_rows = u64::from(executes.attention_tile_min_rows?);
    let ceiling = match attention_class(&op.kind) {
        Some(AttentionClass::CachedBound) if *query_rows == 1 => cap,
        Some(AttentionClass::Static)
            if *planes == ScorePlanes::Whole && *query_rows < tile_min_rows =>
        {
            new_key_rows.div_ceil(min_keys).min(cap)
        }
        _ => return None,
    };
    let multiprocessors = executes.multiprocessors.filter(|count| *count > 0)?;
    let vectors = query_rows * kv_heads * query_groups;
    let chunks = (u64::from(multiprocessors) * waves)
        .div_ceil(vectors.max(1))
        .min(ceiling);
    u32::try_from(chunks).ok().filter(|chunks| *chunks >= 2)
}
