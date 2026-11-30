/// The dispatch shape one `BoundOpKind::CachedAttention` op takes, decided
/// once from the op's operand count, `cached_key_rows` discriminator and the
/// active numeric policy. Every site that used to recompute
/// `(operands == 9 || operands == 12) && cached_key_rows == 0` as a bool --
/// the renderer, `grid_threads`, `entry_name`, the threadgroup width, the
/// uniforms packer -- matches on this value instead, so a new form is a
/// compile error at every site rather than an out-of-bounds read at one.
/// Compose with `BoundOp::attention_splits` and `BoundOp::attention_form`, which answer the
/// per-form sizing questions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CachedAttentionForm {
    /// 8 or 11 operands: row counts compiled in, one dispatch.
    Static,
    /// 9 or 12 operands with `cached_key_rows == 0`: one merged range, the
    /// ninth operand is the runtime `new_upper`. `merge` is whether the
    /// key range is sliced across threadgroups and a companion merge
    /// dispatch follows.
    SingleRangeDynamic { merge: bool },
    /// 9 or 12 operands with `cached_key_rows != 0`: the ninth operand is the
    /// live cached row count, and the whole op runs in one dispatch.
    TwoRangeCachedBound,
    /// The two-range decode op (`query_rows == 1`, `new_key_rows == 1`)
    /// sliced into `splits` threadgroups per query head with `chunks`
    /// simdgroups each, both fixed at bind time from the bucket capacity.
    /// `splits == 1` writes the normalized row directly; above that a merge
    /// dispatch follows. On a device that renders the row-tiled form it also
    /// serves the K rows below `mma_min_query_rows`, one threadgroup per
    /// query row, the baseline the row-tiled form is measured against.
    TwoRangeDecodeSplit { splits: u64, chunks: u64 },
    /// The two-range op at `K = query_rows = new_key_rows` rows
    /// (`K >= mma_min_query_rows`, speculative verify through whole-prompt
    /// prefill) as one threadgroup per `(kv_head, row tile, split)`: each walks
    /// the cached range and then the new range in `keys_per_block` key blocks
    /// and scores every block against `rows_per_threadgroup * query_groups`
    /// query vectors with `simdgroup_matrix` MMA, where
    /// [`Self::TwoRangeDecodeSplit`] re-reads every K and V byte once per query
    /// row. `simdgroups` is the threadgroup width in simdgroups and `block` the staged
    /// key block width in keys (`keys_per_block`). `splits == 1`
    /// writes the normalized rows directly; above that the same merge dispatch
    /// as the decode split follows. `merged_range` marks a merged single-range op (ninth operand
    /// `cached_len`, `cached_key_rows == 0`): one key and value node fills both ranges, so the new
    /// range starts at the live count `cached_len` rather than at row 0, and its causal bound is 0.
    TwoRangeRowTiled {
        splits: u64,
        rows_per_threadgroup: u64,
        simdgroups: u64,
        block: u64,
        merged_range: bool,
    },
}

impl CachedAttentionForm {
    /// Whether a companion merge dispatch follows the main kernel, which also
    /// decides whether the main kernel's output binding is scratch.
    #[must_use]
    pub const fn needs_merge(self) -> bool {
        match self {
            Self::Static | Self::TwoRangeCachedBound => false,
            Self::SingleRangeDynamic { merge } => merge,
            Self::TwoRangeDecodeSplit { splits, .. } | Self::TwoRangeRowTiled { splits, .. } => {
                splits > 1
            }
        }
    }

    /// Whether every position of this form in one plan shares a single
    /// scratch buffer. Only attention ops of different layers do, and each
    /// layer's partial reads the previous layer's output, so no two are in
    /// flight together; the decode split keeps a buffer per position.
    #[must_use]
    pub const fn shares_scratch(self) -> bool {
        match self {
            Self::Static
            | Self::SingleRangeDynamic { .. }
            | Self::TwoRangeCachedBound
            | Self::TwoRangeDecodeSplit { .. } => false,
            Self::TwoRangeRowTiled { .. } => true,
        }
    }
}
