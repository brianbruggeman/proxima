use proxima_tensor::{AttentionLimits, Executes};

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
pub fn row_tiled_block(limits: &AttentionLimits, wave_width: u64, head_dim: u64) -> u64 {
    limits
        .rows_keys_per_block
        .min(wave_width * row_tiled_simdgroups(limits, head_dim))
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
    query_rows: u64,
    kv_heads: u64,
    query_groups: u64,
    head_dim: u64,
    context_capacity: u64,
    simdgroups: u64,
) -> Option<u64> {
    let limits = &executes.attention?;
    let wave_width = u64::from(executes.wave_width?);
    let (unit_rows, unit_blocks) = tile_unit(query_groups);
    let by_registers = limits.rows_accumulator_fragments
        / tile_unit_fragments_for(query_groups, head_dim, simdgroups);
    let by_memory = limits
        .threadgroup_memory_bytes
        .checked_div(row_tile_bytes(
            unit_rows,
            query_groups,
            row_tiled_block(limits, wave_width, head_dim),
        ))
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
