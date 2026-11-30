use proxima_numeric::{NumericPolicy, NumericRewrite, admit};
use proxima_tensor::{
    AttentionLimits, BoundOp, BoundOpKind, CachedAttentionForm, Executes, ScorePlanes,
    decode_split_shape_fits,
};

/// Threadgroups per query head for the decode split form: one per
/// `decode_keys_per_split` keys of the bucket capacity, capped at `splits_max`.
#[must_use]
pub fn decode_splits_for(limits: &AttentionLimits, context_capacity: u64) -> u64 {
    context_capacity
        .div_ceil(limits.decode_keys_per_split)
        .clamp(1, limits.splits_max)
}

/// Simdgroups per decode-split threadgroup: the live keys one threadgroup's split holds at the
/// bucket capacity over `decode_keys_per_simdgroup`, capped by [`decode_simdgroup_cap`].
#[must_use]
pub fn decode_chunks_for(limits: &AttentionLimits, context_capacity: u64, head_dim: u64) -> u64 {
    let splits = decode_splits_for(limits, context_capacity);
    context_capacity
        .div_ceil(splits)
        .div_ceil(limits.decode_keys_per_simdgroup)
        .clamp(1, decode_simdgroup_cap(limits, head_dim))
}

/// The most simdgroups one decode-split threadgroup may carry for `head_dim`:
/// `decode_simdgroups_max`, clamped so the merge arrays (`head_dim` floats per simdgroup, plus its
/// max and sum) stay inside `threadgroup_memory_bytes`.
#[must_use]
pub fn decode_simdgroup_cap(limits: &AttentionLimits, head_dim: u64) -> u64 {
    let bytes_per_simdgroup = 4 * (head_dim + 2);
    let budget_cap = limits.threadgroup_memory_bytes / bytes_per_simdgroup;
    limits.decode_simdgroups_max.min(budget_cap.max(1))
}

/// The plan-time chunk cap a single-range dynamic cached attention may declare:
/// `context_chunk_cap` clamped per shape to what the threadgroup-memory budget admits
/// (`4 * query_groups * (head_dim + 2)` bytes per chunk).
#[must_use]
pub fn effective_context_chunk_cap(
    limits: &AttentionLimits,
    query_groups: u64,
    head_dim: u64,
) -> u64 {
    let bytes_per_chunk = 4 * query_groups.max(1) * (head_dim + 2);
    let budget_cap = limits.threadgroup_memory_bytes / bytes_per_chunk;
    limits.context_chunk_cap.min(budget_cap.max(1))
}

/// The smallest tile the row-tiled kernel forms, as `(query rows, 8x8 vector blocks)`. Query groups
/// that fill whole 8-row MMA blocks put the eight heads of one query row in a block, so the unit is
/// one row; any other group count puts eight consecutive rows of one head in a block, so the unit
/// is eight rows of every head of the kv head.
#[must_use]
pub fn tile_unit(query_groups: u64) -> (u64, u64) {
    if query_groups.is_multiple_of(8) {
        (1, query_groups / 8)
    } else {
        (8, query_groups)
    }
}

/// Output fragments one simdgroup keeps in registers for one [`tile_unit`]: `head_dim / 8 /
/// simdgroups` columns of 8x8 fragments per vector block, over the unit's vector blocks.
#[must_use]
pub fn tile_unit_fragments_for(query_groups: u64, head_dim: u64, simdgroups: u64) -> u64 {
    let (_, unit_blocks) = tile_unit(query_groups);
    (head_dim / 8 / simdgroups).max(1) * unit_blocks
}

/// Threadgroup bytes of a row-tiled tile of `rows` query rows with a `block`-key score tile: per
/// query vector the score block (`block` f32), the running maximum, sum and rescale (three f32)
/// and the row, head and ownership of the vector (three i32).
#[must_use]
pub fn row_tile_bytes(rows: u64, query_groups: u64, block: u64) -> u64 {
    4 * rows * query_groups * (block + 6)
}

/// Simdgroups per row-tiled threadgroup: `head_dim` over `rows_head_dims_per_simdgroup`, within
/// `rows_min_simdgroups` to 8.
#[must_use]
pub fn row_tiled_simdgroups(limits: &AttentionLimits, head_dim: u64) -> u64 {
    head_dim
        .checked_div(limits.rows_head_dims_per_simdgroup)
        .unwrap_or(1)
        .clamp(limits.rows_min_simdgroups.min(8), 8)
}

/// Keys per staged block of the row-tiled partial: `rows_keys_per_block`, or one simd width per
/// simdgroup when the form has fewer than four, so no simdgroup scores more than four key
/// fragments per query fragment load.
#[must_use]
pub fn row_tiled_block(limits: &AttentionLimits, wave_width: u64, simdgroups: u64) -> u64 {
    limits.rows_keys_per_block.min(wave_width * simdgroups)
}

/// The row-tiled shape of a cached attention op under the Legacy schedule: the first simdgroup
/// count [`row_tiled_shape`] admits, trying [`row_tiled_simdgroups`] and then doubling it while the
/// count is at most 8. A shape the Legacy count admits keeps it; a wider tile unit (more query
/// groups) that overflows the register budget at that count gets the count that splits the head
/// width further.
#[must_use]
pub fn row_tiled_legacy_shape(
    executes: &Executes,
    kind: &BoundOpKind,
    policy: NumericPolicy,
) -> Option<(u64, u64, u64, u64)> {
    let limits = &executes.attention?;
    let BoundOpKind::CachedAttention { head_dim, .. } = kind else {
        return None;
    };
    let wave_width = u64::from(executes.wave_width?);
    let first = row_tiled_simdgroups(limits, *head_dim);
    core::iter::successors(Some(first), |count| count.checked_mul(2))
        .take_while(|count| *count <= 8)
        .find_map(|count| {
            let block = row_tiled_block(limits, wave_width, count);
            row_tiled_shape(executes, kind, policy, count, block, None, false)
        })
}

/// The key block the Legacy schedule walks for a cached attention op: the block of
/// [`row_tiled_legacy_shape`] when it admits the op, else [`row_tiled_block`] over
/// [`row_tiled_simdgroups`]. Every explicit schedule (flash, a fixed simdgroup count or tile
/// height) walks this block, because bit parity with Legacy needs the same block boundaries (the
/// online-softmax rescale lands per block); a schedule varies the count and the tile height, never
/// the block. `None` for any other op, or when `executes` states no attention limits or no
/// `wave_width`.
#[must_use]
pub fn row_tiled_legacy_block(
    executes: &Executes,
    kind: &BoundOpKind,
    policy: NumericPolicy,
) -> Option<u64> {
    let limits = &executes.attention?;
    let wave_width = u64::from(executes.wave_width?);
    let BoundOpKind::CachedAttention { head_dim, .. } = kind else {
        return None;
    };
    Some(
        row_tiled_legacy_shape(executes, kind, policy).map_or_else(
            || row_tiled_block(limits, wave_width, row_tiled_simdgroups(limits, *head_dim)),
            |(.., block)| block,
        ),
    )
}

/// Threadgroups the row-tiled kernel fills the device with: `rows_target_simdgroups` over the
/// form's `simdgroups` per threadgroup.
#[must_use]
pub fn row_tiled_target_threadgroups(limits: &AttentionLimits, simdgroups: u64) -> u64 {
    limits.rows_target_simdgroups.div_ceil(simdgroups.max(1))
}

/// Splits of the key range per row-tiled threadgroup column: one per `rows_keys_per_split` keys of
/// the bucket capacity, capped so `kv_heads * row_tiles * splits` reaches
/// [`row_tiled_target_threadgroups`] and no further, within `splits_max`.
#[must_use]
pub fn row_tiled_splits(
    limits: &AttentionLimits,
    context_capacity: u64,
    kv_heads: u64,
    row_tiles: u64,
    simdgroups: u64,
) -> u64 {
    let by_keys = context_capacity.div_ceil(limits.rows_keys_per_split);
    let by_occupancy =
        row_tiled_target_threadgroups(limits, simdgroups).div_ceil((kv_heads * row_tiles).max(1));
    by_keys.min(by_occupancy).clamp(1, limits.splits_max)
}

/// Query rows one row-tiled threadgroup carries: a whole number of [`tile_unit`]s, at most
/// `rows_vector_blocks_per_tile` vector blocks, within the `rows_accumulator_fragments` registers
/// and the `threadgroup_memory_bytes` a tile may use, and at least one unit. A taller tile also
/// halves the threadgroups, so it is taken only while `kv_heads * row tiles * splits` still reaches
/// [`row_tiled_target_threadgroups`]. `None` when `executes` states no attention limits or no
/// `wave_width`, the two facts the tile is sized from.
#[must_use]
pub fn rows_per_threadgroup_for(
    executes: &Executes,
    kind: &BoundOpKind,
    context_capacity: u64,
    simdgroups: u64,
    block: u64,
) -> Option<u64> {
    let limits = &executes.attention?;
    executes.wave_width?;
    let BoundOpKind::CachedAttention {
        query_rows,
        kv_heads,
        query_groups,
        head_dim,
        ..
    } = kind
    else {
        return None;
    };
    let (query_rows, kv_heads, query_groups, head_dim) =
        (*query_rows, *kv_heads, *query_groups, *head_dim);
    let (unit_rows, unit_blocks) = tile_unit(query_groups);
    let by_registers = limits.rows_accumulator_fragments
        / tile_unit_fragments_for(query_groups, head_dim, simdgroups);
    let by_memory = limits
        .threadgroup_memory_bytes
        .checked_div(row_tile_bytes(unit_rows, query_groups, block))
        .unwrap_or(1);
    let by_reuse = limits.rows_vector_blocks_per_tile / unit_blocks;
    let widest = by_registers.min(by_memory).min(by_reuse).max(1);
    let fills_the_gpu = |units: u64| {
        let tiles = query_rows.div_ceil(units * unit_rows);
        kv_heads * tiles * row_tiled_splits(limits, context_capacity, kv_heads, tiles, simdgroups)
            >= row_tiled_target_threadgroups(limits, simdgroups)
    };
    let units = (1..=widest)
        .rev()
        .find(|units| fills_the_gpu(*units))
        .unwrap_or(1);
    Some(units * unit_rows)
}

/// Whether a cached attention op carries the ninth operand (`new_upper` or the live cached row
/// count): the operand count, less the sink, is one past the base layout of 8 (11 with the
/// partial-rotary pass plane).
#[must_use]
pub fn has_ninth_operand(kind: &BoundOpKind) -> bool {
    let BoundOpKind::CachedAttention {
        operands,
        head_dim,
        rotary_dim,
        attention_sink,
        ..
    } = kind
    else {
        return false;
    };
    let base_operand_len = if rotary_dim < head_dim { 11 } else { 8 };
    operands.len().saturating_sub(usize::from(*attention_sink)) == base_operand_len + 1
}

/// Whether a single-range dynamic cached attention is sliced across threadgroups with a companion
/// merge dispatch: `lower` cut its key range into more than one split and the context reaches the
/// `executes` knee (`with_attention_splits`' keys-per-split-at-scale).
#[must_use]
pub fn single_range_merges(executes: &Executes, op: &BoundOp) -> bool {
    let BoundOpKind::CachedAttention {
        cached_key_rows,
        new_key_rows,
        ..
    } = &op.kind
    else {
        return false;
    };
    let Some(at_scale) = executes.attention_keys_per_split_at_scale else {
        return false;
    };
    op.attention_splits.is_some_and(|splits| splits > 1)
        && cached_key_rows + new_key_rows >= u64::from(at_scale)
}

fn merge_and_tree_admitted(policy: NumericPolicy) -> bool {
    admit(policy, NumericRewrite::ContextSplitMerge).is_ok()
        && admit(policy, NumericRewrite::TreeReduce).is_ok()
}

/// Whether the decode split serves `query_rows` new rows: the single decode row always, and where
/// `limits` states the device renders the row-tiled form also the rows below
/// `rows_mma_min_query_rows`, where each row stays its own set of threadgroups instead of a tile
/// of the row-tiled form.
#[must_use]
pub fn decode_split_serves_rows(limits: &AttentionLimits, query_rows: u64) -> bool {
    if limits.row_tiled {
        (1..limits.rows_mma_min_query_rows).contains(&query_rows)
    } else {
        query_rows == 1
    }
}

/// The decode split shape `(splits, chunks)` of a cached attention op, when the op and the policy
/// both admit it: one new key per query row and a row count [`decode_split_serves_rows`] admits, a
/// full-rotary head of whole float4 lanes, and a policy granting the cross-threadgroup merge and
/// the in-block tree reduce. A whole-plane op (eight operands, no cache, no sink) is admitted over
/// its empty cached range at any row count once its keys span more than one split or simdgroup.
/// `None` when `executes` states no attention limits, so a device without them has no split form.
#[must_use]
pub fn decode_split_shape(
    executes: &Executes,
    kind: &BoundOpKind,
    policy: NumericPolicy,
) -> Option<(u64, u64)> {
    let limits = &executes.attention?;
    let BoundOpKind::CachedAttention {
        query_rows,
        cached_key_rows,
        new_key_rows,
        head_dim,
        rotary_dim,
        planes,
        attention_sink,
        operands,
        ..
    } = kind
    else {
        return None;
    };
    let capacity = cached_key_rows + new_key_rows;
    let shape_fits = if *planes == ScorePlanes::Whole {
        *cached_key_rows == 0
            && !*attention_sink
            && operands.len() == 8
            && rotary_dim == head_dim
            && head_dim.is_multiple_of(8)
            && (decode_splits_for(limits, capacity) > 1
                || decode_chunks_for(limits, capacity, *head_dim) > 1)
    } else {
        decode_split_shape_fits(*query_rows, *new_key_rows, *rotary_dim, *head_dim)
            && decode_split_serves_rows(limits, *query_rows)
    };
    if !merge_and_tree_admitted(policy) || !shape_fits {
        return None;
    }
    Some((
        decode_splits_for(limits, capacity),
        decode_chunks_for(limits, capacity, *head_dim),
    ))
}

/// The row-tiled shape `(splits, rows_per_threadgroup, simdgroups, block)` of a cached attention op,
/// when the op and the policy both admit it: `K = query_rows = new_key_rows` rows from
/// `rows_mma_min_query_rows` up, a full-rotary head whose width is a whole number of 8-wide MMA
/// fragments per simdgroup, a key block of whole fragments per simdgroup, eight rows at least when
/// the query groups do not fill whole 8-row MMA blocks, one tile unit inside the register and
/// threadgroup memory budgets, and a policy granting the merge and the tree reduce.
///
/// `simdgroups` is the schedule's threadgroup width (the Legacy one is [`row_tiled_simdgroups`]),
/// `block` the key block, which a schedule takes from [`row_tiled_legacy_block`] so every schedule
/// walks the block boundaries Legacy does, `selected_rows` a tile height the schedule fixes (`None` sizes it by
/// [`rows_per_threadgroup_for`]), and `single_split` pins one split as the flash schedule does. A
/// whole-plane op must be eight operands with no cache and no sink and is always one split.
/// `None` when `executes` states no attention limits or no `wave_width`.
#[must_use]
pub fn row_tiled_shape(
    executes: &Executes,
    kind: &BoundOpKind,
    policy: NumericPolicy,
    simdgroups: u64,
    block: u64,
    selected_rows: Option<u64>,
    single_split: bool,
) -> Option<(u64, u64, u64, u64)> {
    let limits = &executes.attention?;
    executes.wave_width?;
    let BoundOpKind::CachedAttention {
        query_rows,
        cached_key_rows,
        new_key_rows,
        kv_heads,
        query_groups,
        head_dim,
        rotary_dim,
        planes,
        attention_sink,
        operands,
        ..
    } = kind
    else {
        return None;
    };
    let whole = *planes == ScorePlanes::Whole;
    if whole && (*cached_key_rows != 0 || *attention_sink || operands.len() != 8) {
        return None;
    }
    let (unit_rows, _) = tile_unit(*query_groups);
    let requested_rows = selected_rows.unwrap_or(unit_rows);
    let units = requested_rows.checked_div(unit_rows).unwrap_or(0);
    let unit_fragments = tile_unit_fragments_for(*query_groups, *head_dim, simdgroups);
    let requested_fits = selected_rows.is_none()
        || (units > 0
            && requested_rows.is_multiple_of(unit_rows)
            && requested_rows <= *query_rows
            && units * unit_fragments <= limits.rows_accumulator_fragments
            && row_tile_bytes(requested_rows, *query_groups, block)
                <= limits.threadgroup_memory_bytes);
    let shape_fits = *query_rows == *new_key_rows
        && *query_rows >= limits.rows_mma_min_query_rows
        && *query_rows >= unit_rows
        && requested_fits
        && rotary_dim == head_dim
        && head_dim.is_multiple_of(16)
        && head_dim.is_multiple_of(8 * simdgroups)
        && (block / 8).is_multiple_of(simdgroups)
        && unit_fragments <= limits.rows_accumulator_fragments
        && row_tile_bytes(unit_rows, *query_groups, block) <= limits.threadgroup_memory_bytes;
    if !merge_and_tree_admitted(policy) || !shape_fits {
        return None;
    }
    let capacity = cached_key_rows + new_key_rows;
    let rows_per_threadgroup = selected_rows.or_else(|| {
        rows_per_threadgroup_for(executes, kind, capacity, simdgroups, block)
    })?;
    let tiles = query_rows.div_ceil(rows_per_threadgroup);
    let splits = if single_split || whole {
        1
    } else {
        row_tiled_splits(limits, capacity, *kv_heads, tiles, simdgroups)
    };
    Some((splits, rows_per_threadgroup, simdgroups, block))
}

/// The dispatch form of a cached attention op under the Legacy row schedule, the first of: the
/// row-tiled or decode split shape of a whole-plane op, [`CachedAttentionForm::Static`] without a
/// ninth operand, [`CachedAttentionForm::SingleRangeDynamic`] on a single range, the row-tiled
/// shape, the decode split shape, [`CachedAttentionForm::TwoRangeCachedBound`]. A split shape is
/// taken only where `executes` states the device renders that form. `None` for any other op or when
/// `executes` states no attention limits.
#[must_use]
pub fn attention_form(
    op: &BoundOp,
    policy: NumericPolicy,
    executes: &Executes,
) -> Option<CachedAttentionForm> {
    let limits = executes.attention?;
    let kind = &op.kind;
    let BoundOpKind::CachedAttention {
        cached_key_rows,
        planes,
        ..
    } = kind
    else {
        return None;
    };
    let row_tiled = || {
        limits
            .row_tiled
            .then(|| row_tiled_legacy_shape(executes, kind, policy))
            .flatten()
            .map(|(splits, rows_per_threadgroup, simdgroups, block)| {
                CachedAttentionForm::TwoRangeRowTiled {
                    splits,
                    rows_per_threadgroup,
                    simdgroups,
                    block,
                }
            })
    };
    let decode_split = || {
        limits
            .decode_split
            .then(|| decode_split_shape(executes, kind, policy))
            .flatten()
            .map(|(splits, chunks)| CachedAttentionForm::TwoRangeDecodeSplit { splits, chunks })
    };
    if *planes == ScorePlanes::Whole
        && let Some(form) = row_tiled().or_else(decode_split)
    {
        return Some(form);
    }
    if !has_ninth_operand(kind) {
        return Some(CachedAttentionForm::Static);
    }
    if *cached_key_rows == 0 {
        let merge = single_range_merges(executes, op);
        return Some(CachedAttentionForm::SingleRangeDynamic { merge });
    }
    Some(
        row_tiled()
            .or_else(decode_split)
            .unwrap_or(CachedAttentionForm::TwoRangeCachedBound),
    )
}
