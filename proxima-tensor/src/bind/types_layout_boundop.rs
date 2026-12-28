use alloc::boxed::Box;

use super::*;

/// One operand's address into its own buffer, expressed directly in an
/// [`BoundOp`]'s iteration-axis space: `strides[axis]` is how far the linear
/// offset moves per step of iteration axis `axis`. An axis this operand
/// never varies along (broadcast) simply has stride 0.
///
/// This is the tensor-domain notion of memory layout (the same concept
/// `torch.Tensor.stride()` names) — the resolved counterpart of an
/// [`IndexPattern`], the same category as `IndexPattern` itself, not a rival
/// record kind, so it stays a small value type with its own accessors
/// rather than being folded away into bare tuple fields.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Layout {
    /// The element offset at the all-zero coordinate; every address adds to it.
    pub base: i64,
    pub strides: SmallVec<[i64; MAX_INLINE_RANK]>,
}

impl Layout {
    /// The address of one iteration-space point: `base + sum(index * stride)`.
    #[must_use]
    pub fn offset_of(&self, coordinate: &[u64]) -> i64 {
        self.base
            + coordinate
                .iter()
                .zip(&self.strides)
                .map(|(index, stride)| stride * (*index as i64))
                .sum::<i64>()
    }

    /// The stride along iteration axis `axis`; 0 past the stored axes, the same as a broadcast axis.
    #[must_use]
    pub fn stride(&self, axis: u16) -> i64 {
        self.strides.get(axis as usize).copied().unwrap_or(0)
    }

    /// The largest element offset this layout addresses over `extents`; `None` on overflow.
    #[must_use]
    pub fn reach(&self, extents: &[u64]) -> Option<u64> {
        self.strides.iter().zip(extents).try_fold(
            self.base.unsigned_abs(),
            |reach, (stride, extent)| {
                reach.checked_add(
                    extent
                        .saturating_sub(1)
                        .checked_mul(stride.unsigned_abs())?,
                )
            },
        )
    }
}

/// Largest element count a 32-bit index may address. The cooperative loops stride by the
/// block width, so an extent at the full u32 range would wrap `r += blockDim.x`; 2^30 leaves
/// room for any block width a backend takes.
pub const INDEX32_REACH_LIMIT: u64 = 1 << 30;

#[must_use]
pub fn index32_reach_fits(reach: u64) -> bool {
    reach <= INDEX32_REACH_LIMIT
}

/// [`Layout::reach`] plus, for a gathered operand, the fetched row and the index layout's own reach.
#[must_use]
pub fn gathered_reach(layout: &Layout, lookup: Option<&Lookup>, extents: &[u64]) -> Option<u64> {
    let direct = layout.reach(extents)?;
    let Some(lookup) = lookup else {
        return Some(direct);
    };
    let fetched = lookup
        .extent
        .saturating_sub(1)
        .checked_mul(lookup.element_stride.unsigned_abs())?;
    let index_reach = lookup.index_layout.reach(extents)?;
    direct.checked_add(fetched)?.checked_add(index_reach)
}

/// The extra addressing a gathered operand needs on top of its [`Layout`]:
/// where to fetch the index from, and how to turn a fetched index into an
/// offset once it lands — the same shape an embedding table lookup needs.
/// `element_stride` is the operand's own per-element stride along the
/// gathered axis (the table's row stride, for an embedding lookup) — an
/// executor's runtime read offset is
/// `layout.offset_of(coord) + fetched_index * element_stride`. `extent` is
/// the gathered axis's size, carried so an executor can reject an
/// out-of-range fetched index instead of reading past the buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Lookup {
    pub indices: NodeId,
    pub index_layout: Layout,
    pub element_stride: i64,
    pub extent: u64,
}

pub type BoundOperand = (NodeId, Layout, Option<Lookup>, Option<NumericFormat>);

pub(super) type BoundOperands = Vec<BoundOperand>;

/// [`attention_score_sources`]'s own return shape: the rotary even/odd
/// query+key sources, plus `Some((query_pass_grouped, key_pass))` only when
/// the recurrent-interval family's partial-rotary chain matched.
#[cfg(feature = "cached-attention-streaming")]
pub(super) type AttentionScoreSources = (NodeId, NodeId, NodeId, NodeId, Option<(NodeId, NodeId)>);

/// Preferred interpreter chunk size. A single push may produce several chunks.
///
/// Consumers may split a resolved sequence with `chunks(READY_BATCH_CAPACITY)`
/// as long as they preserve order across calls. A builder can release a
/// whole chain of held predecessors when a fusion fails, even for an op
/// with a single operand. Use the actual batch length when draining it.
/// Truncating at this size would lose the tail of that chain.
pub use crate::sized::READY_BATCH_CAPACITY;

/// The batch [`BoundOpBuilder::push`] readies for one `Op`: [`Pipe::Out`]
/// for [`BoundOpBuilder`] and, by the composition law, [`Pipe::In`] for
/// [`crate::cpu::Interpreter`]. A `Vec`: 24 bytes move per join, where an
/// inline array was over 100 KB and a debug build copies `Out` per await.
/// Empty batches allocate nothing. Whole-program binding reuses the buffer.
/// Growth failure propagates as [`TensorError::NotLowerable`].
pub type ReadyBatch = Vec<BoundOp>;

/// One argument to a [`BodyStep`]: a fresh read of one of the [`BoundOp`]'s
/// own physical operands, or the result of an earlier step in the same
/// body. Backwards-only, the same rule [`crate::op::Op`]'s own module doc
/// states for a whole program's [`NodeId`] references, recreated here at the
/// scalar granularity a fused body composes at — a plain index into a side
/// table (`ComposedBody::steps`), never a `Box<dyn>` recursive tree.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepArg {
    Operand(u16),
    Step(u16),
}

/// One scalar computation inside a [`ComposedBody`]: apply `op` to `args`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BodyStep {
    pub op: ScalarOp,
    pub args: Vec<StepArg>,
}

/// A fused elementwise body: an ordered sequence of [`BodyStep`]s whose last
/// entry is the body's result. An unfused op is the one-step case
/// ([`ComposedBody::leaf`]), so every `BoundOp` carries exactly one
/// `ComposedBody` whether or not it absorbed anything — an executor has one
/// shape to walk regardless of how many elementwise ops a chain fused away.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComposedBody {
    pub steps: Vec<BodyStep>,
}

impl ComposedBody {
    /// One scalar op applied directly to consecutive operand slots — the
    /// shape every body had before fusion existed.
    #[must_use]
    pub fn leaf(op: ScalarOp) -> Self {
        let args = (0..op.arity() as u16).map(StepArg::Operand).collect();
        Self {
            steps: vec![BodyStep { op, args }],
        }
    }
}

/// How a [`BoundOpKind::CachedAttention`]'s score reads its query and key operands. Part of the
/// bound op, so a backend admits it by data ([`crate::Form::WholeAttention`]), never by a branch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ScorePlanes {
    /// RoPE's even and odd halves: slots 0/1 are the query planes, 2/3 and 4/5 the key planes,
    /// and `score = q_even . k_even + q_odd . k_odd` (every decoder caller).
    #[default]
    Paired,
    /// One whole `head_dim` vector per head, no mask and no rotation (an encoder's
    /// self-attention, [`crate::spec::non_causal_attention_heads`]): the query is in slot 0, the
    /// key in slots 2 and 4, the value in slots 6 and 7, and the odd slots alias the even
    /// operands. `rotary_dim == head_dim`, `cached_key_rows == 0`, and there is no pass triple,
    /// so the operand count is the same eight.
    Whole,
}

/// The arithmetic a [`BoundOpKind::CachedAttention`] computes. Part of the bound op, so the plan
/// that executes it is keyed on it and it is never a runtime switch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum CachedAttentionArithmetic {
    /// Online softmax and value sum in f32, what the GPU kernels run.
    #[default]
    OnlineF32,
    /// llama.cpp's default flash attention on the CPU (`ggml-cpu/ops.cpp`
    /// `ggml_compute_forward_flash_attn_ext_f16_one_chunk`): f16 query, key and value, f16
    /// accumulator, f32 running sum.
    LlamaFlash {
        /// Whether the head vector lies in memory as interleaved pairs (`2i`, `2i+1`) rather than split halves.
        interleaved: bool,
    },
}

/// What a [`BoundOpKind::MoeTopK`] writes as each round's weight. Part of the bound op, so the
/// kernel that runs it is keyed on it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum MoeWeighting {
    /// `exp(max_r - max_0)` over the one scores operand: the softmax restricted to the selected
    /// experts ([`crate::spec::ExpertGatingFunc::Softmax`]).
    #[default]
    ShiftedExponential,
    /// The sum of the second operand over the positions the round's selection tied at its maximum:
    /// the gating score of the chosen expert, unbiased by the selection score the first operand
    /// carries ([`crate::spec::ExpertGatingFunc::Sigmoid`]).
    SelectedScore,
}

impl MoeWeighting {
    /// Whether the op reads a second `[tokens, expert_count]` operand, the scores it sums.
    #[must_use]
    pub const fn reads_weight_scores(self) -> bool {
        matches!(self, Self::SelectedScore)
    }
}

/// Whether a two-range cached-attention op has the shape the Metal decode split form serves, apart
/// from the policy and the row-count knob. Each half of the rotary section
/// needs whole vectors. Only row-tiled attention needs whole matrix fragments.
/// `omega`'s `decode_split_shape` and the recognizer's sink acceptance
/// both ask this one question, so a sink op is never bound where no kernel draws it.
#[must_use]
pub const fn decode_split_shape_fits(
    query_rows: u64,
    new_key_rows: u64,
    rotary_dim: u64,
    head_dim: u64,
) -> bool {
    const VECTOR_WIDTH: u64 = 4;
    const ROTARY_PLANES: u64 = 2;
    const HEAD_ALIGNMENT: u64 = 16;
    query_rows == new_key_rows
        && rotary_dim > 0
        && rotary_dim <= head_dim
        && rotary_dim.is_multiple_of(ROTARY_PLANES * VECTOR_WIDTH)
        && head_dim.is_multiple_of(HEAD_ALIGNMENT)
}

/// One tensor op with its addressing resolved: which buffers to read, at
/// what layout, combined by which scalar op — and, for a reduce, how the
/// reduction is shaped. Carries only what an executor needs, nothing about
/// *how* to execute it: [`cpu`](crate::cpu) interprets an `BoundOp` with nested
/// loops; a GPU backend could instead emit kernel source from the same
/// descriptor. Neither backend's shape belongs in this module.
///
/// It also carries the reduce schedule `lower` picked (`reduce_admits_tree`,
/// `reduce_folds_as_tree`), so an emitter, classifier or identity key reads one
/// recorded decision instead of re-deriving it. Both default to `false`, the
/// serial fold in the reference order, until `lower` writes them.
#[derive(Debug, Clone, PartialEq)]
pub struct BoundOp {
    /// The program op this one answers for: its position in the `Vec<Op>`, and the id other bound
    /// ops name it by in their operands.
    pub node: NodeId,
    /// This node's own element type, carried straight from the [`Op`] it
    /// was built from ([`Op::dtype`]) — an executor spells its buffers and
    /// scratch declarations from this rather than assuming `f32`, which is
    /// what lets a GPU backend emit a narrower kernel for a narrower node
    /// without a second, parallel emitter.
    pub dtype: DType,
    /// The iteration-space extents this op's loop walks. Equal to the
    /// output shape for an [`BoundOpKind::Elementwise`] or a `Keep::Scan` reduce
    /// (a scan drops no axis); wider than the output shape for a
    /// `Keep::Reduce` reduce, which walks the full pre-reduction space.
    pub extents: Vec<u64>,
    pub kind: BoundOpKind,
    /// Whether this op's shape and the device's fold-length limits admit a tree fold (a
    /// policy-free fact). Written by `lower`; stale if `extents` change after `lower` ran.
    /// `false` until `lower` runs.
    pub reduce_admits_tree: bool,
    /// Whether the reduce is lowered as a tree: it is admitted, the numeric policy grants
    /// `TreeReduce`, and the device has a tree width and is not serial-only. Written by `lower`;
    /// stale if `extents` change after `lower` ran. `false` is the serial fold, the reference order.
    pub reduce_folds_as_tree: bool,
    /// Lanes that cooperate on one output of a cooperative reduce, or on one attention row of a
    /// `CachedSoftmaxWeights` (over its `cached_key_rows`), e.g. `Some(32)` on a 32-wide
    /// subgroup, `Some(256)` where the device widens a long fold. `None` when the op is not a
    /// cooperative reduce or `lower` has not run. Written by `lower`; stale if `extents` change
    /// after `lower` ran.
    pub reduce_width: Option<u32>,
    /// Whether a cooperative reduce's lanes may walk its one reduced axis as a 32-bit unit-stride
    /// loop: the reduce is admitted, folds exactly one axis, and every operand's reach fits a 32-bit
    /// index. `false` until `lower` runs. Written by `lower`; stale if `extents` change after `lower` ran.
    pub reduce_unit_stride: bool,
    /// Whether a `Reduce` takes the cooperative kernel structure (lanes read the operands together) rather than
    /// the serial body: a dense tile launch always does, a tiled, packed-row, broadcast-epilogue or
    /// mixed-source op does when `reduce_admits_tree`, and any other reduce when it
    /// `reduce_folds_as_tree`, e.g. `Some(true)` for a dense batched score matmul and `Some(false)`
    /// for a short last-axis sum under the bit-exact policy. `None` for a non-`Reduce` or before
    /// `lower` runs. Written by `lower`; stale if `extents` change after `lower` ran.
    pub cooperative_dispatch: Option<bool>,
    /// Whether this op reads a mixed-codec expert source, one no single format describes: set by
    /// [`Self::without_source_format`], which strips the format the bind stamped. `lower` reads it
    /// into [`Self::cooperative_dispatch`]. `false` for every op the bind produces.
    pub mixed_expert_source: bool,
    /// Whether a tree-folded reduce lays its lanes along the last output axis and splits the
    /// reduction across the block's warps (the device's `Executes::reduce_lane_major_warps`): a
    /// broadcast-epilogue reduce over one strided reduction axis, every operand strided along it
    /// and an operand contiguous on the last output axis, with plain operands and no gather. Its
    /// `reduce_width` is then the warps times the wave. `false` until `lower` runs, and for a
    /// device that states no warps. Written by `lower`; stale if `extents` change after `lower` ran.
    pub reduce_lane_major: bool,
    /// Elements per lane a cooperative reduce's accumulate loop batches before its first fold, e.g.
    /// `Some(8)` where the device states an unroll: the reduce is admitted and no operand carries a
    /// format or reads through a gather. `None` is the one-load-per-trip loop. Written by `lower`;
    /// stale if `extents` change after `lower` ran.
    pub reduce_unroll: Option<u32>,
    /// Slots per lane a broadcast epilogue's write loop prefetches, e.g. `Some(8)` where the device
    /// states an unroll: the reduce is admitted, whatever its main operands' formats or gathers,
    /// since the epilogue's own operands are the ones prefetched. Written by `lower`; stale if
    /// `extents` change after `lower` ran.
    pub reduce_epilogue_unroll: Option<u32>,
    /// Elements one lane decodes per step of the lone block-format operand of a cooperative reduce,
    /// e.g. `Some(8)` for a 256-element super-block at a 32-wide subgroup: `block elements / wave
    /// width`. Every format `run_admits` accepts at that run gets it, so every 256-element
    /// super-block format does and a 32-element flat format (run 1) stays `None`. Written by
    /// `lower`; cleared by `coalesce_dims` when the shape no longer holds; stale if `extents`
    /// change after `lower` ran.
    pub reduce_lane_run: Option<u32>,
    /// Output rows one group folds against the shared activation in the packed int8 staged
    /// matvec, e.g. `Some(4)` for a bit-run block format on a device with many multiprocessors.
    /// `None` when the op is not that matvec (or `lower` has not run). Written by `lower`; stale
    /// if `extents` change after `lower` ran.
    pub staged_matvec_rows: Option<u32>,
    /// Whether the matvec's activation is quantized into group memory by every group, `false`
    /// when a global scratch pre-pass holds it or an already-quantized activation is read in place.
    /// Meaningless while `staged_matvec_rows` is `None`. Written by `lower`; `false` until then.
    pub staged_matvec_in_group_memory: bool,
    /// Whether each output row reads the activation row of its own gather slot instead of one
    /// activation shared by every row. Meaningless while `staged_matvec_rows` is `None`. Written
    /// by `lower`; `false` until then.
    pub staged_matvec_per_gather_slot: bool,
    /// The operand slots and external activation layout the staged matvec reads, e.g. weight 0,
    /// activation 1, no external layout for a plain f32 activation. `None` with
    /// `staged_matvec_rows`. Written by `lower`; stale if `extents` change after `lower` ran.
    pub staged_matvec_operands: Option<StagedMatvecOperands>,
    /// Activation (token) rows one fold of the packed-row matvec reads against a single streamed
    /// weight row, e.g. `Some(3)` for three verification rows. The live row count is
    /// capped at the device's `activation_rows_per_fold`. `None` when the op is
    /// not a two-operand reduce with one packed operand, or the device states no limit (or
    /// `lower` has not run). Written by `lower`; stale if `extents` change after `lower` ran.
    pub activation_rows_per_fold: Option<u32>,
    /// Whether a single-range cached attention launches one threadgroup per query head
    /// (`query_groups` becomes a threadgroup-count factor) instead of one per kv head with every
    /// query head of the group inside it: `true` below the split-at-scale key count, and at any
    /// key count when the shared form's `query_groups * chunk cap * 32` lanes would exceed the
    /// width limit one pipeline can run. Meaningless unless the op is a cached attention. Read by
    /// the kernel text, its cache key and the thread-group width alike. Written by `lower`; stale
    /// if the key extents change after `lower` ran; `false` until then.
    pub attention_per_query_head_grid: bool,
    /// How many splits a cached attention's key range (`cached_key_rows + new_key_rows`) is cut
    /// into, e.g. `Some(4)` at 512 keys: the keys over the keys-per-split the device states for
    /// that count, rounded up and clamped to `1..=` the device's split ceiling; `Some(1)` when the
    /// numeric policy admits no split. `None` when the op is not a cached attention or the device
    /// states no split facts. Read by the form, the scratch sizing and the uniforms packing alike.
    /// Written by `lower`; stale if the key extents change after `lower` ran; `None` until then.
    pub attention_splits: Option<u32>,
    /// Query rows one block of a row-tiled cached attention covers, e.g. `Some(32)` for one query
    /// group: the device's `attention_tile_items` over `query_groups`, when the head width and
    /// plane layout fit the tiled body and the op has at least `attention_tile_min_rows` rows.
    /// `None` keeps one block per query vector, and for a device that states no tile facts.
    /// Written by `lower`; stale if `query_rows` change after `lower` ran; `None` until then.
    pub attention_tile_rows: Option<u64>,
    /// The dispatch form a cached attention takes under the Legacy row schedule, decided from the
    /// op shape, the numeric policy and the device's `Executes::attention`, e.g.
    /// `Some(TwoRangeRowTiled { .. })` for an eight-row verify step. `None` when the op is not a
    /// cached attention or the device states no attention facts. Written by `lower` after
    /// `attention_splits`, which the single-range merge reads; stale if the key extents change
    /// after `lower` ran; `None` until then.
    pub attention_form: Option<CachedAttentionForm>,
    /// The flash and key/value reuse decision `lower` makes for a cached attention op from the
    /// plan's `Executes::attention_schedule`, e.g. `Some(AttentionRowDecision { flash: false,
    /// kv_reuse: KvReuse::Off })`. `None` when the op is not a cached attention or `lower` has not
    /// run. Written by `lower` after `attention_form`; stale if the key extents change after
    /// `lower` ran.
    pub attention_row_decision: Option<AttentionRowDecision>,
    /// 32-element groups a block quantize launches over: the extents product over the layout's
    /// block bytes, times its runs, e.g. `Some(2)` for two blocks of one run. `None` when the op
    /// is not a block quantize, the device runs no block quantize, or `lower` has not run.
    /// Written by `lower`; stale if `extents` change after `lower` ran.
    pub quantize_groups: Option<u64>,
    /// Threads per block the block quantize launches with, e.g. `Some(256)`. `None` with
    /// `quantize_groups`. Written by `lower`; stale if `extents` change after `lower` ran.
    pub quantize_block_width: Option<u32>,
    /// Why no block quantize can serve this op, e.g.
    /// `Some("block_quantize_block_bytes_not_word_sized")`: the refusal kind. `Some` only when
    /// `lower` ran and the layout, word size or source density refused the op. Written by
    /// `lower`; stale if `extents` change after `lower` ran.
    pub quantize_refusal: Option<&'static str>,
    /// Position in `output_axes` a cooperative packed reduce tiles rows along, e.g. `Some(1)`
    /// for the token axis of a batched packed matvec: the last output position every packed
    /// operand ignores (stride 0), some unpacked operand varies along, and whose extent is
    /// above 1. `None` when no position qualifies, the device states no row tile, or `lower`
    /// has not run. Written by `lower`; stale if `extents` change after `lower` ran.
    pub row_tile_position: Option<u16>,
    /// Rows one tile folds along `row_tile_position`, e.g. `Some(8)`. `None` with
    /// `row_tile_position`. Written by `lower`; stale if `extents` change after `lower` ran.
    pub row_tile_rows: Option<u32>,
    /// How a backend executes this op's product contraction, decided from the unit-batched
    /// reading and the device's `Executes`. `None` when the op is not a two-operand product
    /// with a weight slot (or `lower` has not run). Written by `lower`; stale if `extents`
    /// change after `lower` ran.
    pub contraction_form: Option<ContractionForm>,
    /// The tensor-core contraction tile `lower` admits for this op, e.g. a tiled tile over a
    /// packed weight. `None` when no tile serves it, the device states no stage geometry, or
    /// `lower` has not run. Written by `lower`; stale if `extents` change after `lower` ran.
    pub contraction_tile: Option<ContractionTile>,
    /// The format the contraction's weight stages at, read from the weight operand's own format
    /// slot, or from `contraction_weight_dtype` for a plain float read: its decoded element, or
    /// the device's MMA operand under a granted input rounding that narrows it. `None` with no
    /// weight slot, no dtype to read, or before `lower` ran. Written by `lower`; stale if
    /// `extents` change after `lower` ran.
    pub contraction_weight_stage: Option<NumericFormat>,
    /// The dtype of the contraction's weight operand when it carries no format slot (a plain
    /// float read): the producer's dtype from the bound program. `None` for a packed weight,
    /// an op with no weight slot, or a bind that did not record it. Written by `finish_bound`.
    pub contraction_weight_dtype: Option<DType>,
    /// The routed product activation producer's dtype, as the bound operand table states it.
    pub routed_activation_dtype: Option<DType>,
    /// How a backend executes the per-matrix contraction of this op's two unpacked operands:
    /// the dense-batched reading, whose token total is the extent of its tile token axis.
    /// `None` when the op is not such a product (or `lower` has not run). Written by `lower`;
    /// stale if `extents` change after `lower` ran.
    pub batched_contraction_form: Option<ContractionForm>,
    /// Simdgroups that split the reduction of a packed-row matvec whose lanes own scalar runs,
    /// e.g. `Some(4)`; `Some` only when above 1. `None` when the op is not a two-operand reduce
    /// with one packed operand, takes no split, or the device states no packed-row knobs (or
    /// `lower` has not run). Written by `lower`; stale if `extents` change after `lower` ran.
    pub packed_row_k_split: Option<u32>,
    /// Rows one simdgroup folds: the rows of the split when `packed_row_k_split` is `Some`, else
    /// `packed_row_rows`. Written by `lower`; stale if `extents` change after `lower` ran.
    pub packed_row_simdgroup_rows: Option<u32>,
    /// Bytes of a block's low code plane one lane owns in a packed-row matvec, e.g. `Some(8)`;
    /// `Some` only when a lane run is chosen. `None` when none is, or `lower` has not run.
    /// Written by `lower`; stale if `extents` change after `lower` ran.
    pub packed_row_lane_run_bytes: Option<u32>,
    /// Whether the row-blocked packed matvec serves this op, and the rows one simdgroup folds
    /// there, e.g. `Some(2)`; `Some` means admitted. `None` when the op is not a two-operand
    /// reduce with one packed operand, a shape check declines it, or the device states no
    /// packed-row facts (or `lower` has not run). Written by `lower`; stale if `extents` change
    /// after `lower` ran.
    pub packed_row_rows: Option<u32>,
    /// The packed-row block `lower` classified for this op, written beside `packed_row_rows`
    /// and `Some` exactly when it is. Written by `lower`; stale if `extents` change after
    /// `lower` ran.
    pub packed_row_block: Option<PackedRowBlock>,
    /// The single-row packed-row body `lower` selected for this op, written beside
    /// `packed_row_block` and `Some` exactly when it is. Written by `lower`; stale if
    /// `extents` change after `lower` ran.
    pub packed_row_body: Option<PackedRowBody>,
    /// The CPU packed-dot schedule for a two-operand packed reduce, e.g.
    /// `Some(PackedDotSchedule { activation: None, fused_decode: true, .. })`. `None` when the
    /// op is not such a reduce, the device reads no decoded operands, or `lower` has not
    /// run. Written by `lower`; stale if `extents` change after `lower` ran.
    pub cpu_packed_dot: Option<PackedDotSchedule>,
    /// Why the row-blocked packed matvec cannot serve this op and nothing else does, e.g.
    /// `Some("a reduce extent that is a whole number of codec blocks")`: the missing fit.
    /// `Some` only when `lower` ran on a device that states packed-row facts, the op is a
    /// lone-packed `Reduce { keep: Keep::Reduce }`, no tiled, lane-run or staged form serves it,
    /// and the row-blocked body declined it for a reason that names a fit the op lacks. `None`
    /// when the op is served, declined for a reason that leaves the cooperative kernel correct,
    /// the device states no packed-row facts, or `lower` has not run. A backend that states
    /// packed-row facts refuses the op with this text instead of falling back. Written by
    /// `lower`; stale if `extents` change after `lower` ran.
    pub packed_row_refusal: Option<&'static str>,
    /// The 32-bit words of the level table a packed-row level matvec copies into threadgroup
    /// memory once per threadgroup, e.g. `Some(512)`; `Some` only for an admitted single-row
    /// level-format matvec whose table the device's staging budget holds and whose per-lane reads
    /// cover the copy. `None` reads the table in place: a multi-row op, a K-split op, a format
    /// with no table, a device that states no staging budget, wave width or packed-row simdgroups,
    /// or `lower` has not run. Written by `lower`; stale if `extents` change after `lower` ran.
    pub packed_row_level_stage_words: Option<u32>,
    /// Whether the multi-row packed matvec decodes this op's block header once per block,
    /// written beside `packed_row_block` from `Executes::header_hoisted`; `false` when the
    /// device hoists no format for this op or `lower` has not run. Written by `lower`; stale
    /// if `extents` change after `lower` ran.
    pub packed_row_header_hoist: bool,
    /// The axes an elementwise kernel decodes its thread index into, ascending. `None` decodes
    /// every axis, the unplanned text. Written by `lower`; stale if `extents` change after
    /// `lower` ran.
    pub elementwise_decoded_axes: Option<Vec<u16>>,
    /// Per operand, whether it is dense over the extents and so reads `base + gid` without a
    /// decode. Empty until `lower` plans the op. Written by `lower`; stale if `extents` change
    /// after `lower` ran.
    pub elementwise_dense_operands: Vec<bool>,
    /// Bytes of the integer the thread index decodes in, e.g. `Some(4)` when the grid fits 32
    /// bits. `None` until `lower` plans the op. Written by `lower`; stale if `extents` change
    /// after `lower` ran.
    pub elementwise_coordinate_bytes: Option<u8>,
    /// Whether the decode walks the axes by reciprocal multiply instead of integer divide.
    /// Written by `lower`; `false` until then.
    pub elementwise_divmod_reciprocal: bool,
    /// The extents a serial reduce bakes as literals: every output extent but the outermost,
    /// then every reduced extent, e.g. `Some(vec![8, 64])`. `None` keeps the runtime-extent fold.
    /// Written by `lower`; stale if `extents` change after `lower` ran.
    pub reduce_static_extents: Option<Vec<u64>>,
    /// Whether the literal-extents fold unrolls its loops. Written by `lower`; `false` until then.
    pub reduce_static_unrolled: bool,
}

/// The packed-row block `lower` classified for a two-operand packed reduce.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackedRowBlock {
    /// operand index of the packed weight
    pub weight: usize,
    /// operand index of the single non-packed operand (the activation)
    pub other: usize,
    pub reduce_dim: usize,
    /// which codec `weight`'s bytes are packed as — decides the block byte
    /// width and which unpack function the emitted body calls.
    pub codec: NumericFormat,
    /// output axes the activation owns exclusively, outermost first --
    /// empty when the op's output axes do not split cleanly into a
    /// token/feature ownership partition (every axis then counts as a
    /// feature axis; see `push_packed_row_blocked_body`'s single-row arm).
    pub token_axes: Vec<u16>,
    /// output axes the weight owns exclusively, outermost first -- every
    /// output axis when `token_axes` is empty.
    pub feature_axes: Vec<u16>,
}

/// A reference packed-row body a device states for one bound layout, keyed by that layout in
/// [`Executes::packed_row_references`][super::Executes::packed_row_references]. Named by the
/// shape the body reads, never by a format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PackedRowReference {
    /// sub-blocks carry their own scales; the body is rendered from the layout's sub-blocks
    SubBlock,
    /// a transcribed port whose codes carry a high bit plane beside the low codes
    HighPlanePort,
    /// a flat block read in paired lanes, one word holding paired nibbles
    FlatPair,
}

/// The single-row packed-row body `lower` selected for a packed-row block: which matvec shape a
/// backend renders for the block, decided once in `lower` from the op and the device's
/// [`Executes::packed_row_references`][super::Executes::packed_row_references] table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PackedRowBody {
    /// a device-stated reference body for the block's layout
    Reference(PackedRowReference),
    /// a level-set matvec rendered from the format's block layout and level table
    Levels,
    /// a flat block whose codes are one whole byte each under one scale, one block per lane
    FlatByteRun,
    /// a unit-scale block whose codes are read through the layout's coded planes
    Planes,
    /// the generic lane-spread preamble plus its per-layout decode arms
    GenericLaneSpread,
}

/// The operand slots the packed int8 staged matvec reads, decided by `lower` from the
/// operands' own formats.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StagedMatvecOperands {
    /// operand index of the packed weight
    pub weight: usize,
    /// operand index of the activation
    pub activation: usize,
    /// block layout of an activation a `BlockQuantize` already produced, read in place;
    /// `None` when the activation is plain and staged or pre-passed instead
    pub external: Option<BlockLayout>,
}

/// The CPU packed-dot schedule for a two-operand packed reduce: how its activation is
/// staged and whether decode folds into the dot, decided by `lower` from the device facts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PackedDotSchedule {
    /// the format the activation stages at for the dot; `None` until a lowering stages it
    pub activation: Option<NumericFormat>,
    /// whether one packed weight row decodes block by block inside the dot kernel
    pub fused_decode: bool,
    /// how a packed weight shared by every position folds across them
    pub positions: PositionFold,
}

/// How one ungathered packed weight folds across a reduce's positions, decided by `lower` from
/// the device grant and the numeric policy. Both are denied whenever the activation stages
/// quantized, because that dot already shares the weight row across positions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PositionFold {
    /// the weight decodes once into exact f32 tiles that every position folds against
    pub tiled: bool,
    /// the first position's fused decode folds against every position and later positions read it
    pub wide: bool,
}

/// The resolved counterpart of [`Op`]'s `Elementwise`/`Reduce` variants —
/// `Input` has no counterpart because a leaf never computes anything to
/// resolve.
#[derive(Debug, Clone, PartialEq)]
pub enum BoundOpKind {
    /// One backend-neutral cached-attention step. The operands are the
    /// already-bound Q/K/V sources; CPU and GPU own only the kernel body.
    ///
    /// `operands` carries exactly eight Q/K/V sources when neither range is
    /// bucketed, and a NINTH, rank-0 runtime scalar in two shapes that share
    /// this one slot rather than each minting its own
    /// (`cached_key_rows != 0` is the discriminator both an executor and
    /// `entry_name` read to tell them apart — no tenth operand, because the
    /// two shapes are never both live on one op):
    ///
    /// - `cached_key_rows == 0` (`cached_attention_single_range_candidates`):
    ///   the whole context is folded into the "new" slot, and the ninth
    ///   operand is the real `cached_len` `causal_mask_merged`'s band
    ///   depends on — a VALUE, not a shape, because `kv-capacity-bucket`
    ///   widens the key extent past the merged length and a shape
    ///   difference alone would silently overstate it. `new_upper_inclusive`
    ///   is unused filler in this case; every executor reads the real bound
    ///   from `operands[8]` at run time instead.
    /// - `cached_key_rows != 0` (`cached_attention_candidates`'s own
    ///   two-range fusion): the cached and new ranges are still separate,
    ///   and the ninth operand is the CACHED range's own live row count —
    ///   a caller may round `cached_key_rows` up to a `kv_extent` bucket
    ///   boundary so one compiled `Plan` serves every real length inside
    ///   it, and every executor substitutes this runtime count for the
    ///   compiled `cached_key_rows` wherever it addresses or bounds the
    ///   cached range, excluding the bucket's own zero-padded tail rows
    ///   without a mask node anywhere in the graph
    ///   (`cached_attention_candidates`'s own doc on why no such node
    ///   exists). `cached_lower_inclusive`/`new_upper_inclusive` are
    ///   unaffected — this bound is query-independent, unlike the
    ///   single-range case's causal band.
    ///
    /// `cached_lower_inclusive` is the least `key position - query position`
    /// either range admits (`1 - window` for a sliding layer, `i64::MIN` for a
    /// global one), so a new key at row `j` is visible to query row `i` only
    /// when `cached_lower_inclusive <= j - i <= new_upper_inclusive`. A
    /// window that is at least `new_key_rows` makes the lower bound vacuous
    /// on the new range; a prefill past the window is where it cuts.
    ///
    /// `attention_sink` appends ONE more operand after every slot above (the
    /// optional ninth `cached_len` and the optional pass triple): a rank-1
    /// `[kv_heads * query_groups]` per-query-head scalar `s[h]`, indexed
    /// `h = kv_head * query_groups + group`. It joins the softmax as one extra
    /// key whose value is zero: the running maximum is `max(running_max,
    /// s[h])` and `exp(s[h] - max)` is added to the denominator, so a head
    /// may attend to nothing (llama.cpp `ggml_compute_forward_soft_max_f32`'s
    /// `sk` branch; `spec::append_attention_sink_addend` is the graph it
    /// replaces). When `false` the op has no such operand and every executor
    /// and kernel is byte-identical to the sink-less form.
    ///
    /// `rotary_dim` is the RoPE-rotated width per head (`head_dim` when
    /// every column rotates — every dense decoder today); when
    /// `rotary_dim < head_dim`, `operands` carries THREE more trailing
    /// entries beyond the base eight/nine described above — `pass_query`,
    /// `pass_cached_key`, `pass_new_key` — one un-rotated, non-split plane
    /// per side, laid out `[pass_query, pass_cached_key, pass_new_key]`
    /// immediately after the optional `cached_len` slot (so `operands.len()`
    /// is 8, 9, 11, or 12; the extra three are absent whenever `rotary_dim
    /// == head_dim`, which is every existing caller — the recurrent-interval family's partial-rotary
    /// dense attention (`rotary_dim` 64 of `head_dim` 256`,
    /// `proxima-model-interop/src/recurrent_interval.rs:37-38,142,179,182`) is the one
    /// caller that needs the wider shape, per `docs/discipline.md` ROW 556's
    /// residual). The pass plane contributes one extra additive term to the
    /// score (`score = rotary_dot * scale + pass_dot * scale`, `spec.rs`'s
    /// own `score_cached`/`score_new` — `q_pass . k_pass`, no even/odd split
    /// because the pass plane is never rotated) and is read over its own
    /// `head_dim - rotary_dim` width; `pass_cached_key`/`pass_new_key` share
    /// `cached_key_rows`/`new_key_rows` with the rotary planes. The value
    /// planes are unaffected — V is never rotated, so `cached_value`/
    /// `new_value` already carry the full `head_dim` width regardless of
    /// `rotary_dim`.
    CachedAttention {
        operands: BoundOperands,
        query_rows: u64,
        cached_key_rows: u64,
        new_key_rows: u64,
        kv_heads: u64,
        query_groups: u64,
        head_dim: u64,
        rotary_dim: u64,
        scale: f32,
        cached_lower_inclusive: i64,
        new_upper_inclusive: i64,
        arithmetic: CachedAttentionArithmetic,
        attention_sink: bool,
        /// Whether the score reads RoPE planes ([`ScorePlanes::Paired`], every existing caller)
        /// or one whole head vector ([`ScorePlanes::Whole`]); see [`ScorePlanes`].
        planes: ScorePlanes,
    },
    /// One backend-neutral gated-delta-net recurrence step
    /// ([`crate::spec::append_delta_net_step`]'s own ~12-op chain,
    /// collapsed): `operands` is exactly `[query, key, value, gate, beta,
    /// state_in]`, `query`/`key` bound PRE-[`crate::spec::repeat_kv_heads`]
    /// (the matcher walks past that op's two broadcast multiplies, the same
    /// move [`BoundOpKind::Reduce::epilogue_broadcast_axes`] already makes
    /// for a broadcast-reduce epilogue, and on the real program past its own
    /// decode-squeeze reduce first — `crate::bind`'s own
    /// `gdn_unwrap_decode_squeeze` doc) — an executor mod-broadcasts
    /// `key_index % kv_heads` itself, exactly llama.cpp's own fused Metal
    /// kernel (`gated_delta_net.metal:33-34`). `value`/`gate`/`beta`/
    /// `state_in` are natural row-major, last axis unit-stride, over the
    /// consumer's own un-permuted `j{head}`/`{head}` read (dim, where
    /// present, SLOWEST). `query`/`key` instead carry their own explicit
    /// per-axis strides (`query_key_head_stride`/`query_key_dim_stride`)
    /// rather than a single fixed axis order: whether a `repeat_kv_heads`
    /// broadcast actually sat above them changes which of `kv_heads`/
    /// `head_k_dim` is the program's own fast axis (`crate::bind`'s own
    /// `gated_delta_net_candidates` doc), and the executor
    /// (`crate::gdn::run_gdn_prefill_scan`) reads by stride instead of
    /// assuming one. A sequence scan reads contiguous positions and emits
    /// one final state. Intermediate checkpoints require individual steps.
    /// `kv_heads` may be less than `num_v_heads`
    /// (`num_v_heads = kv_heads * group`) -- the real recurrent-routed GQA shape,
    /// `query`/`key` still bound at `kv_heads` and `value`/`gate`/`beta`/
    /// `state_in` at `num_v_heads`; `group` itself is not a separate field,
    /// it is exactly `num_v_heads / kv_heads`.
    ///
    /// `state_out` is this op's own SECOND output (ROW 547,
    /// `docs/discipline.md`): the delta step's own updated recurrence state,
    /// shape identical to the `state_in` operand's leaf. Produced
    /// functionally by the same dispatch that produces `node`'s own value
    /// output -- no aliasing contract, no in-place write into `state_in`'s
    /// buffer. A backend writes it to whatever buffer `state_out` names, the
    /// same as any other resolved node's output.
    GatedDeltaNet {
        operands: BoundOperands,
        n_tokens: u64,
        kv_heads: u64,
        num_v_heads: u64,
        head_k_dim: u64,
        head_v_dim: u64,
        /// Elements between consecutive `kv_head` values in `query`/`key`.
        query_key_head_stride: u64,
        /// Elements between consecutive `head_k_dim` values in `query`/`key`.
        query_key_dim_stride: u64,
        /// Replay the broadcast multiply and singleton transpose fold on
        /// compact query/key reads to preserve signed zeros and NaNs.
        fold_query_key: bool,
        inv_sqrt_key_dim: f32,
        state_out: NodeId,
    },
    /// One recurrent-routed layer's whole top-k routing decision (ROW 569,
    /// `docs/discipline.md`), collapsing
    /// [`crate::spec::append_moe_ffn`]'s own `expert_used_count`
    /// unrolled argmax-with-exclusion rounds into one bound op: `operands`
    /// carries exactly one entry, `scores` (the gate logits under
    /// [`crate::spec::ExpertGatingFunc::Softmax`], `scores` aliased to
    /// `logits`, no `expert_bias` -- this slice's only matched shape, the one
    /// `proxima-model-interop/src/recurrent_routed_interval/program.rs`'s own
    /// `append_shared_expert_moe_ffn` builds). The scores are `[n_tokens,
    /// expert_count]` and every output is one value per token, so a prefill
    /// of `n_tokens` rows binds the same way a decode step of one row does.
    ///
    /// Each round picks the still-live expert with the MAXIMUM score
    /// (`mask = Equal(selection_scores, max_selection)`,
    /// `candidate = mask * expert_index`,
    /// `route = reduce(Maximum, Int32, candidate)`) -- an exact tie keeps the
    /// HIGHER index, because `reduce(Maximum, ...)` over `mask * expert_index`
    /// can only ever prefer the larger product (ROW 569's own census fixture
    /// proves this against a genuine tied-score pair). `weight_r =
    /// exp(max_selection_r - max_selection_0)` (the softmax-restricted-to-
    /// top-k shape [`crate::spec::append_moe_ffn`]'s own doc names),
    /// `weight_total = sum(weight_0..weight_{top_k-1})`; the caller's own
    /// `output = weighted_sum * (1 / weight_total)` renormalization
    /// [`crate::spec::append_moe_ffn`] builds AFTER this op is
    /// exactly the same consumer whether or not this kind fires, since
    /// `weight_total` is this op's own third kind of output, not
    /// recomputed.
    ///
    /// `routes`/`weights` are `top_k`-length, one entry per round, in round
    /// order — index `r` is round `r`'s own `route`/`weight` node, exactly
    /// the [`crate::spec::MoeSite::selected`]/[`crate::spec::MoeSite::weights`]
    /// entries the unfused chain already produces, so every downstream
    /// per-round `gathered_expert_product` consumer reads the identical
    /// `NodeId` whether or not this kind fired — this op only replaces how
    /// those values are PRODUCED, never what reads them. `routes[0]` is
    /// this op's own primary `node` (the same "first output is the bound
    /// op's own node, extra outputs are named fields" shape
    /// [`BoundOpKind::GatedDeltaNet::state_out`] established); `routes[1..]`,
    /// every `weights` entry, and `weight_total` are extra outputs, written
    /// by the same dispatch that writes `routes[0]`'s own buffer — ordinary
    /// `device_buffers`/interpreter-buffer-table entries, no placement
    /// threading, because none of them is cross-decode-step persistent
    /// recurrent state the way `GatedDeltaNet::state_out` is: every one of
    /// these 17 values is consumed entirely within the SAME forward
    /// evaluation that produced it.
    MoeTopK {
        /// `[selection_scores]` for [`MoeWeighting::ShiftedExponential`]; `[selection_scores,
        /// weight_scores]` for [`MoeWeighting::SelectedScore`], both `[tokens, expert_count]`.
        operands: BoundOperands,
        weighting: MoeWeighting,
        expert_count: u64,
        top_k: u64,
        routes: Vec<NodeId>,
        weights: Vec<NodeId>,
        weight_total: NodeId,
        /// `(routes, weights)` as `[n_tokens, top_k]` tensors, round `r` of
        /// token `t` at `t * top_k + r`: the
        /// [`crate::spec::MoeProjectionStrategy::Stacked`] strategy's route
        /// stack and weight stack, written by the same dispatch instead of by
        /// the `3 * top_k` small elementwise operations that build them.
        /// `None` for a program that does not stack its rounds.
        stacked: Option<(NodeId, NodeId)>,
    },
    /// The bound form of `spec::top_fraction_mask`: a 0/1 f32 mask over `rows` scores, 1.0 on the
    /// `keep_count` highest (lower index wins a tie). `operands` is `[scores, keep_count]`, plus
    /// `keep_rows` last when `has_keep_rows`. Scores must be finite; `-0.0` and `0.0` compare equal.
    /// Built only by the bind-time fusion that collapses the expression; nothing else produces it.
    TopFractionSelect {
        operands: BoundOperands,
        rows: u64,
        has_keep_rows: bool,
    },
    /// The general map: at every point of `extents`, read each operand at its [`Layout`] address,
    /// apply `body`, write one value. The bound form of [`Op::Elementwise`].
    Elementwise {
        body: ComposedBody,
        operands: BoundOperands,
    },
    /// Two [`BoundOpKind::Elementwise`] siblings that read one operand list, collapsed into one op
    /// by [`fuse_twin_elementwise`]: `body` writes this op's own `node`, `twin_body` writes
    /// `twin_node`. Both bodies index the shared `operands` and walk the same `extents`, so one
    /// dispatch reads each operand element once and stores two outputs, as llama.cpp's
    /// `kernel_rope_*` does for the two rotated halves of a RoPE pair. `twin_node` is the second
    /// output of the same shape as the first: it never appears as any op's `node`, the way
    /// [`BoundOpKind::GatedDeltaNet::state_out`] does not, and a backend binds it as an extra
    /// output. [`BoundOp::twin_halves`] splits it back into the two plain elementwise ops, which is
    /// the reference the fused form must match.
    ElementwiseTwin {
        body: ComposedBody,
        operands: BoundOperands,
        twin_node: NodeId,
        twin_body: ComposedBody,
    },
    /// The general fold: for each output point, combine `element_body` over the axes the output
    /// drops with `reduce_op`, starting from `init`. A matmul is this kind with a product
    /// `element_body` and `reduce_op: Add`. The bound form of [`Op::Reduce`].
    Reduce {
        /// The per-step combine of `operands` before reducing: the fused
        /// elementwise chain's own body when one or more were absorbed, a
        /// one-step [`ScalarOp::Identity`] body otherwise. Distinct from
        /// `reduce_op`, which is the reduce's own accumulation.
        element_body: ComposedBody,
        reduce_op: ScalarOp,
        init: ReduceInit,
        keep: Keep,
        operands: BoundOperands,
        /// Iteration axes that survive to the output, in the reduce's
        /// `out_map` operand-axis order. The last entry (if any) is the
        /// innermost loop. For a scatter this naturally excludes the
        /// scattered axis (its position is data-dependent, so it can never
        /// be a pure projection — see `pure_projection_axes` (private to
        /// this module)).
        output_axes: SmallVec<[u16; MAX_INLINE_RANK]>,
        out_layout: Layout,
        /// `Some` exactly when `out_map` was [`IndexMap::Computed`] — a
        /// scatter. Reuses [`Lookup`] itself (the read-side gather's own
        /// addressing record): the destination axis is fetched from
        /// `indices` at `index_layout`, bounds-checked against `extent`,
        /// then scaled by `element_stride` and added to `out_layout`'s own
        /// offset — the exact mirror of how a gathered *operand*'s `Lookup`
        /// already contributes to a *read* offset in the CPU interpreter's
        /// generic reduce path (`crate::cpu`'s own `run_reduce`). `None` for
        /// an ordinary (affine) reduce/scan.
        out_scatter: Option<Lookup>,
        /// An elementwise chain fused onto the OUTPUT side of this fold —
        /// `element_body`'s mirror image. `element_body` combines `operands`
        /// once per PRE-reduction step, before the fold; `epilogue_body` runs
        /// once per OUTPUT element, after it, reading `epilogue_operands`
        /// (addressed in output-axis order, the same order `output_axes`
        /// itself uses) plus one more implicit argument: this fold's own
        /// just-computed result at that output position. That result is
        /// [`StepArg::Operand`]`(epilogue_operands.len())` — one slot past
        /// the real operands, so `Identity` applied to the sole slot of an
        /// EMPTY `epilogue_operands` (index `0`) already reads it with no
        /// special case, which is exactly [`ComposedBody::leaf`]'s own shape
        /// for [`ScalarOp::Identity`]. "No epilogue" is that leaf body over
        /// zero real operands — not an `Option` — the same convention
        /// `element_body` already uses for "nothing fused into the prologue
        /// either" (`build_reduce_op`'s own default).
        ///
        /// This module's own fusion rule (reduce-epilogue fusion,
        /// decided by the `Form::ReduceEpilogue` grant): an `Elementwise` consumer of this fold absorbs into
        /// `epilogue_body`/`epilogue_operands` — and the fold's own `node`
        /// is REPLACED by the consumer's `NodeId` (the fused op now answers
        /// for the consumer's own identity, which is exactly what "a
        /// required-output consumer still fuses" needs) — when: (a) the
        /// consumer's own iteration space equals this fold's `output_axes`
        /// shape, with the fold's output read through a genuine identity
        /// projection (every axis, offset `0`, coefficient `1` — see
        /// `is_identity_projection`) and every OTHER consumer operand read
        /// through an identity-or-broadcast projection (the same predicate;
        /// broadcast is a projection over fewer axes, still admitted by
        /// `is_identity_projection`'s own per-axis walk); (b) this fold's
        /// output has no other consumer anywhere in the program and is not
        /// itself a requested output (so retiring it here loses nothing);
        /// (c) `out_scatter` is `None` (a scatter's destination is
        /// data-dependent, never a plain identity projection a consumer
        /// could read through). A backend with no epilogue renderer rejects
        /// at bind time (the same capability path `bind_with_fusion` already
        /// runs `fuse_cached_attention` through) rather than silently
        /// dropping the extra work.
        epilogue_body: ComposedBody,
        /// The epilogue's own real operands, in the SAME output-axis-order
        /// coordinate space `out_layout`/`output_axes` write in — see
        /// `epilogue_body`'s own doc for why the fold's result is an
        /// implicit, un-listed argument rather than an entry here.
        epilogue_operands: BoundOperands,
        /// Axes of `extents` this fold's own `output_axes` excludes but
        /// `epilogue_body` still walks — the "broadcast-reduce" epilogue
        /// shape an RMSNorm-style `x * inv_rms` tail needs, where the
        /// CONSUMER re-broadcasts the fold's scalar result back over the
        /// very axis the fold reduced away. Empty for the default identity
        /// epilogue and for the pre-existing PLAIN epilogue shape (a
        /// bias/residual/gate tail whose own iteration space already equals
        /// `output_axes`'s shape with no further axis to re-broadcast over):
        /// `output_axes` alone already names that epilogue's iteration
        /// space, so `BoundOp::output_len`/`apply_reduce_epilogue`
        /// (`crate::cpu`) walk it unchanged when this is empty. When
        /// non-empty, both instead walk `output_axes` UNION
        /// `epilogue_broadcast_axes` (i.e. `extents` in full), addressing
        /// the fold's own already-computed scalar through a genuine
        /// broadcast (stride `0`) on every axis named here. A backend with
        /// no broadcast-reduce renderer must reject a non-empty value at
        /// bind time rather than emit a wrong kernel (`omega::msl`'s own
        /// `EmitError` does this for Metal).
        epilogue_broadcast_axes: SmallVec<[u16; MAX_INLINE_RANK]>,
        /// The type the fold accumulates in. Equal to the element type except for
        /// a norm whose f32 squares the program widens to f64 before summing
        /// ([`crate::spec::mean_of_squares`]): the widen is absorbed here and the
        /// kernel sums in f64, ggml's `ggml_float` (`ggml-cpu/ops.cpp:3957-3960`);
        /// the epilogue then runs its leading f64 steps up to the narrowing
        /// identity in f64 and the rest in f32.
        accumulator: DType,
    },
    /// `k` round-sibling folds (the same [`ScalarOp`]/[`ReduceInit`]/
    /// `operands` shape, differing only in which route each round gathers)
    /// collapsed into one `BoundOp` by the `metal-moe-mul-mat-id` admission
    /// (`crate::bind::moe_round_group_candidates`) — a SEPARATE variant from
    /// [`BoundOpKind::Reduce`] rather than an `Option<u32>` field on it, so
    /// every backend match is forced to handle or explicitly decline this
    /// shape at compile time instead of silently falling through a `Reduce`
    /// catch-all and rendering round 0 only. `extents` are round 0's own
    /// (the round axis is not an extent; `round_count` carries it), and a
    /// renderer that understands it folds `thread_position_in_grid.z` into
    /// a per-round route and output selection. `lower` schedules it from
    /// those extents like a `Reduce`. Every other field mirrors
    /// [`BoundOpKind::Reduce`]'s own doc exactly — see that variant for what
    /// each one means.
    RoundBatchedReduce {
        element_body: ComposedBody,
        reduce_op: ScalarOp,
        init: ReduceInit,
        keep: Keep,
        operands: BoundOperands,
        output_axes: SmallVec<[u16; MAX_INLINE_RANK]>,
        out_layout: Layout,
        out_scatter: Option<Lookup>,
        epilogue_body: ComposedBody,
        epilogue_operands: BoundOperands,
        epilogue_broadcast_axes: SmallVec<[u16; MAX_INLINE_RANK]>,
        /// How many round-sibling folds were collapsed into this one op —
        /// always `>= 2` (a single round never fires this fusion; see
        /// `crate::bind::moe_round_groups`'s own `>= 2` admission filter).
        round_count: u32,
        /// `round_count`-length, one entry per round, in round order — round
        /// `z`'s own gather-index `NodeId` (`crate::bind::moe_round_reduce_operand`'s
        /// own `route`, the same value `operands`'s own stack `Lookup::indices`
        /// carries for round 0 ONLY). This is the information [`BoundOpKind::Reduce`]
        /// -> [`Self::RoundBatchedReduce`] collapse used to DROP (rounds `1..k`'s
        /// own route nodes, along with their `BoundOp`s) — carrying the whole
        /// array here, [`MoeTopK`](Self::MoeTopK)'s own `routes` shape, is what
        /// lets a renderer read `round_routes[z]` for round `z` instead of
        /// reading round 0's own `operands`'s `Lookup` `k` times. A renderer
        /// walks `thread_position_in_grid.z` (or an equivalent per-round loop
        /// index) into this array to pick the gather source for that round's
        /// own dispatch, swapping it into `operands`'s stack `Lookup::indices`
        /// before addressing.
        round_routes: Vec<NodeId>,
        /// `round_count`-length, one entry per round, in round order — round
        /// `z`'s own output `NodeId`. `round_outputs[0]` is this op's own
        /// primary `node` (the same "first output is the bound op's own node,
        /// extra outputs are named fields" shape [`GatedDeltaNet::state_out`](Self::GatedDeltaNet)/
        /// [`MoeTopK::routes`](Self::MoeTopK) already establish); `round_outputs[1..]`
        /// are the k-1 round-sibling reduce nodes this collapse used to drop
        /// entirely, now ordinary extra outputs written by the same dispatch
        /// that writes `round_outputs[0]`'s buffer — every downstream
        /// per-round consumer (`append_moe_round_output`'s own activation/
        /// weight-scale chain) still reads the identical `NodeId` it always
        /// did, unperturbed by whether this kind fired.
        round_outputs: Vec<NodeId>,
    },
    /// One backend-neutral fused softmax-normalization step for the sliding-pattern family's
    /// decode-only, unity-scale cached attention (`docs/candidate_b`'s own
    /// integration design): absorbs the online-softmax combine's register/
    /// threadgroup-only stages (151 max, 152 cooperative max, 156 trivial
    /// shift, 158 trivial weight-sum, 164 new-key AV) while leaving the QK
    /// score folds (139/142/146/149) and the cached-key AV fold (162) as
    /// separate, untouched production dispatches. `operands` is exactly
    /// `[cached_scores, new_scores, new_value]` — `cached_scores`/
    /// `new_scores` are the two already-bound `Reduce` folds' own outputs
    /// (the design's nodes 142/149), `new_value` is the raw V leaf (127).
    /// `node` is this op's own primary output: the cached-side normalized
    /// probability tensor (154 in the design's own layer-0 numbering) — the
    /// replacement for [`CachedAttention`](Self::CachedAttention)'s own
    /// removed `two_pass` field, which could only choose between two
    /// whole-kernel renderers, never keep the surrounding QK/AV folds alive;
    /// this kind answers the pipe question the field could not (a caller
    /// can now emit the fused softmax while keeping five production folds
    /// intact — an all-or-nothing `bool` cannot express that).
    ///
    /// `cached_weight_sum`/`new_weight_sum`/`new_attended` are this op's own
    /// extra outputs (157/158/164), the same "first output is `node`, extra
    /// outputs are named fields" shape `GatedDeltaNet::state_out` and
    /// `MoeTopK::routes` already establish — ordinary device buffers a
    /// renderer writes alongside `node`'s own, read downstream by the
    /// existing, unmodified 162-fold's epilogue (`cached_attention_epilogue_
    /// liveness.rs`'s own `epilogue_sources` extension).
    CachedSoftmaxWeights {
        operands: BoundOperands,
        cached_weight_sum: NodeId,
        new_weight_sum: NodeId,
        new_attended: NodeId,
        /// The compiled KV-capacity bucket this op's cached range was bound
        /// against — the reduced length `lower` widens into
        /// [`BoundOp::reduce_width`], so this kernel's cooperative width is the
        /// one every cooperative reduce gets from the device's facts.
        cached_key_rows: u64,
        /// `1` for decode; `query_rows` for a K-row verify or prefill chunk
        /// (`metal-attn-split-rows`), one new key per query row. Carried as a
        /// real field so a renderer sees which it is.
        new_key_rows: u64,
        /// New query rows: the unfused chain's row axis. The operand layouts
        /// carry that axis (and the new-key axis) only when this exceeds one
        /// (`bind::softmax_weights_axes`).
        query_rows: u64,
        /// `query_rows * kv_heads * query_groups` — the number of independent
        /// softmax rows this kernel's grid covers, one per threadgroup, in
        /// `(query row, kv head, group)` order. `attention_rows / query_rows`
        /// is the rows one query row carries.
        attention_rows: u64,
        head_dim: u64,
    },
    /// The resolved counterpart of [`Op::Iota`]: no operands, no body — an
    /// executor derives every output value straight from its own position
    /// in `BoundOp::extents`, which is why this variant carries no fields of
    /// its own.
    Iota,
    /// The resolved counterpart of [`Op::Constant`]: no operands, no body,
    /// and unlike [`BoundOpKind::Iota`] not even a dependence on position —
    /// an executor writes `value` to every element of `BoundOp::extents`.
    Constant { value: f32 },
    /// One dense `f32` source quantized along its last axis into `layout`'s blocks; `BoundOp::extents`
    /// is the output byte shape. No program op yields it: a backend derives it per plan.
    BlockQuantize {
        operands: BoundOperands,
        // boxed because the inline layout table makes every BoundOpKind 536 bytes
        layout: Box<BlockLayout>,
        /// How the quantize turns the group peak into scale and codes; the bind chooses it from the numeric policy and the row count.
        arithmetic: ScaleArithmetic,
    },
}

impl BoundOpKind {
    /// Every output a [`BoundOpKind::MoeTopK`] writes besides its primary
    /// `routes[0]`, each node with the number of values it holds for
    /// `token_count` tokens, in the order a backend binds them: the remaining
    /// `routes`, every `weights` entry and `weight_total` (one value per
    /// token each), then the `stacked` pair when present (`top_k` values per
    /// token each, round `r` of token `t` at `t * top_k + r`). Empty for every
    /// other kind. The CPU interpreter's extra-output sink and a device
    /// backend's extra buffers both follow this one list, so neither names the
    /// layout itself.
    #[must_use]
    pub fn moe_topk_extra_outputs(&self, token_count: usize) -> Vec<(NodeId, usize)> {
        self.moe_topk_extra_outputs_iter(token_count).collect()
    }

    /// [`BoundOpKind::moe_topk_extra_outputs`] without collecting: the same
    /// nodes, counts and order as a borrowing iterator, for a dispatch path
    /// that must not allocate per step.
    pub fn moe_topk_extra_outputs_iter(
        &self,
        token_count: usize,
    ) -> impl Iterator<Item = (NodeId, usize)> + '_ {
        let fields = match self {
            BoundOpKind::MoeTopK {
                top_k,
                routes,
                weights,
                weight_total,
                stacked,
                ..
            } => Some((*top_k, routes, weights, weight_total, stacked)),
            _ => None,
        };
        fields
            .into_iter()
            .flat_map(move |(top_k, routes, weights, weight_total, stacked)| {
                let per_token = routes
                    .iter()
                    .skip(1)
                    .chain(weights.iter())
                    .chain(core::iter::once(weight_total))
                    .map(move |node| (*node, token_count));
                let per_slot = stacked
                    .iter()
                    .flat_map(|(stacked_routes, stacked_weights)| {
                        [*stacked_routes, *stacked_weights]
                    })
                    .map(move |node| (node, token_count * top_k as usize));
                per_token.chain(per_slot)
            })
    }

    /// This variant's own discriminant name, used by every backend renderer
    /// (`omega::cuda`, `omega::wgsl`, `omega::wgpu_driver`) to report
    /// `EmitError::RenderKindMismatch { expected, found }` — the one place a
    /// backend needs to name what it actually got instead of what it matched
    /// on. Kept here, on the type itself, rather than restated per backend
    /// module.
    #[must_use]
    pub fn name(&self) -> &'static str {
        match self {
            BoundOpKind::CachedAttention { .. } => "cached_attention",
            BoundOpKind::CachedSoftmaxWeights { .. } => "cached_softmax_weights",
            BoundOpKind::GatedDeltaNet { .. } => "gated_delta_net",
            BoundOpKind::MoeTopK { .. } => "moe_topk",
            BoundOpKind::TopFractionSelect { .. } => "top_fraction_select",
            BoundOpKind::Elementwise { .. } => "elementwise",
            BoundOpKind::ElementwiseTwin { .. } => "elementwise_twin",
            BoundOpKind::Reduce {
                keep: Keep::Reduce, ..
            } => "keep::reduce fold",
            BoundOpKind::Reduce {
                keep: Keep::Scan, ..
            } => "keep::scan fold",
            BoundOpKind::RoundBatchedReduce { .. } => "round_batched_reduce fold",
            BoundOpKind::Iota => "iota",
            BoundOpKind::Constant { .. } => "constant",
            BoundOpKind::BlockQuantize { .. } => "block_quantize",
        }
    }
}

/// A fused body with zero steps — [`BoundOp::element_body`]'s answer for
/// [`BoundOpKind::Iota`], which has no combining body at all. Every real
/// caller (`cpu::run_elementwise`/`run_reduce`/`run_scan`,
/// `omega`'s renderers) only reaches `element_body()` from inside a branch
/// already matched on `Elementwise`/`Reduce`, so this is never actually
/// read; it exists so the accessor stays total over every `BoundOpKind`
/// instead of panicking on the one variant that has nothing to answer with.
pub(super) static EMPTY_BODY: ComposedBody = ComposedBody { steps: Vec::new() };

impl BoundOp {
    /// An unlowered op: both reduce decisions `false`, the serial fold in the reference order,
    /// until `lower` writes them.
    #[must_use]
    pub fn new(node: NodeId, dtype: DType, extents: Vec<u64>, kind: BoundOpKind) -> Self {
        Self {
            node,
            dtype,
            extents,
            kind,
            reduce_admits_tree: false,
            reduce_folds_as_tree: false,
            reduce_width: None,
            reduce_unit_stride: false,
            cooperative_dispatch: None,
            mixed_expert_source: false,
            reduce_lane_major: false,
            reduce_unroll: None,
            reduce_epilogue_unroll: None,
            reduce_lane_run: None,
            staged_matvec_rows: None,
            staged_matvec_in_group_memory: false,
            staged_matvec_per_gather_slot: false,
            staged_matvec_operands: None,
            activation_rows_per_fold: None,
            attention_per_query_head_grid: false,
            attention_splits: None,
            attention_tile_rows: None,
            attention_form: None,
            attention_row_decision: None,
            quantize_groups: None,
            quantize_block_width: None,
            quantize_refusal: None,
            row_tile_position: None,
            row_tile_rows: None,
            contraction_form: None,
            contraction_tile: None,
            contraction_weight_stage: None,
            contraction_weight_dtype: None,
            routed_activation_dtype: None,
            batched_contraction_form: None,
            packed_row_k_split: None,
            packed_row_simdgroup_rows: None,
            packed_row_lane_run_bytes: None,
            packed_row_rows: None,
            packed_row_block: None,
            packed_row_header_hoist: false,
            packed_row_body: None,
            cpu_packed_dot: None,
            packed_row_refusal: None,
            packed_row_level_stage_words: None,
            elementwise_decoded_axes: None,
            elementwise_dense_operands: Vec::new(),
            elementwise_coordinate_bytes: None,
            elementwise_divmod_reciprocal: false,
            reduce_static_extents: None,
            reduce_static_unrolled: false,
        }
    }

    /// The element count of this op's output buffer, in the op's own
    /// [`Self::dtype`] elements. The one definition every backend executor
    /// reads (CPU, Metal, CUDA, HIP, wgpu); none recomputes it.
    ///
    /// - `CachedAttention`: one `head_dim` vector per `(query row, kv head,
    ///   query group)`, read from the op's own fields.
    /// - A `Keep::Reduce` fold or round-batched fold with an `out_scatter`:
    ///   the surviving axes' product times `out_scatter.extent`, because the
    ///   scattered axis is excluded from `output_axes` (its position is
    ///   data-dependent) and its static width survives only there.
    /// - A `Keep::Reduce` fold or round-batched fold with a non-empty
    ///   `epilogue_broadcast_axes`: the full `extents` product, since the
    ///   epilogue re-broadcasts the scalar over the reduced axes.
    /// - Any other `Keep::Reduce` fold: the product of `output_axes`' extents
    ///   (one round's shape for a round-batched fold; `round_outputs` are
    ///   independent single-round buffers).
    /// - `BlockQuantize`: its `extents` are the packed output byte shape
    ///   (`[.., blocks * block_bytes]`, dtype `UINT8`), so the length is the
    ///   extents product in bytes. The op carries a `BlockLayout`
    ///   (`elements`, `block_bytes`) but no `NumericFormat`; the extents
    ///   already encode that geometry, and no host word size enters here.
    /// - Everything else (elementwise, `Keep::Scan`, `GatedDeltaNet`, ...):
    ///   the product of `extents`.
    #[must_use]
    pub fn output_len(&self) -> usize {
        match &self.kind {
            BoundOpKind::CachedAttention {
                query_rows,
                kv_heads,
                query_groups,
                head_dim,
                ..
            } => {
                *query_rows as usize
                    * *kv_heads as usize
                    * *query_groups as usize
                    * *head_dim as usize
            }
            BoundOpKind::Reduce {
                keep: Keep::Reduce,
                output_axes,
                out_scatter: Some(target),
                ..
            }
            | BoundOpKind::RoundBatchedReduce {
                keep: Keep::Reduce,
                output_axes,
                out_scatter: Some(target),
                ..
            } => self.axes_product(output_axes) * target.extent as usize,
            BoundOpKind::Reduce {
                keep: Keep::Reduce,
                output_axes,
                out_scatter: None,
                epilogue_broadcast_axes,
                ..
            }
            | BoundOpKind::RoundBatchedReduce {
                keep: Keep::Reduce,
                output_axes,
                out_scatter: None,
                epilogue_broadcast_axes,
                ..
            } if epilogue_broadcast_axes.is_empty() => self.axes_product(output_axes),
            _ => self.extents.iter().map(|extent| *extent as usize).product(),
        }
    }

    fn axes_product(&self, axes: &[u16]) -> usize {
        axes.iter()
            .map(|axis| self.extents[*axis as usize] as usize)
            .product()
    }

    /// Whether an executor launches anything for this op. A zero-extent op is
    /// a valid empty tensor but not a valid launch (CUDA and HIP reject a
    /// zero-block grid): it yields a zero-length output buffer and dispatches
    /// nothing, and a downstream reduction over the empty axis keeps its
    /// identity value. Every backend consults this one decision.
    #[must_use]
    pub fn launches(&self) -> bool {
        self.output_len() != 0
    }
}

impl BoundOp {
    /// The reach of every operand a reduce addresses (gathered ones through their lookup, then the
    /// output layout and epilogue operands), in order.
    #[must_use]
    pub fn operand_reaches(&self) -> Vec<Option<u64>> {
        let mut reaches: Vec<Option<u64>> = self
            .operands()
            .iter()
            .map(|(_, layout, lookup, _)| gathered_reach(layout, lookup.as_ref(), &self.extents))
            .collect();
        if let BoundOpKind::Reduce {
            out_layout,
            epilogue_operands,
            ..
        } = &self.kind
        {
            reaches.push(out_layout.reach(&self.extents));
            reaches.extend(epilogue_operands.iter().map(|(_, layout, lookup, _)| {
                gathered_reach(layout, lookup.as_ref(), &self.extents)
            }));
        }
        reaches
    }

    /// Whether an admitted cooperative reduce folds exactly one axis and every operand it touches
    /// (gathered ones through their lookup) reaches no further than a 32-bit index addresses.
    /// `lower` and `coalesce_dims` both write [`BoundOp::reduce_unit_stride`] from it.
    #[must_use]
    pub fn reduce_is_unit_stride(&self) -> bool {
        let BoundOpKind::Reduce { output_axes, .. } = &self.kind else {
            return false;
        };
        let reduced = (0..self.extents.len())
            .filter(|axis| u16::try_from(*axis).is_ok_and(|dim| !output_axes.contains(&dim)))
            .count();
        self.reduce_width.is_some()
            && reduced == 1
            && self
                .operand_reaches()
                .iter()
                .all(|reach| reach.is_some_and(index32_reach_fits))
    }

    /// The element count of the lone block-format operand of a `Reduce` that folds one axis with
    /// no broadcast epilogue, when that operand is contiguous along the axis and the axis extent
    /// is a whole number of blocks: the shape a lane run needs, whatever the format. `lower` and
    /// `coalesce_dims` both decide [`BoundOp::reduce_lane_run`] from it.
    #[must_use]
    pub fn reduce_lane_block_elements(&self) -> Option<u16> {
        let BoundOpKind::Reduce {
            output_axes,
            epilogue_broadcast_axes,
            ..
        } = &self.kind
        else {
            return None;
        };
        let mut reduced = (0..self.extents.len())
            .filter_map(|axis| u16::try_from(axis).ok())
            .filter(|dim| !output_axes.contains(dim));
        let (dim, None) = (reduced.next()?, reduced.next()) else {
            return None;
        };
        let mut blocks = self
            .operands()
            .iter()
            .filter_map(|(_, layout, _, format)| Some((layout, format.as_ref()?.block_layout()?)));
        let ((layout, block), None) = (blocks.next()?, blocks.next()) else {
            return None;
        };
        let extent = *self.extents.get(usize::from(dim))?;
        (epilogue_broadcast_axes.is_empty()
            && layout.stride(dim) == 1
            && block.elements > 0
            && extent.is_multiple_of(u64::from(block.elements)))
        .then_some(block.elements)
    }

    /// Every `(node, layout, lookup)` operand of this op, whichever kind it is; a leaf has none.
    #[must_use]
    pub fn operands(&self) -> &[BoundOperand] {
        match &self.kind {
            BoundOpKind::CachedAttention { operands, .. }
            | BoundOpKind::CachedSoftmaxWeights { operands, .. }
            | BoundOpKind::GatedDeltaNet { operands, .. }
            | BoundOpKind::MoeTopK { operands, .. }
            | BoundOpKind::TopFractionSelect { operands, .. }
            | BoundOpKind::Elementwise { operands, .. }
            | BoundOpKind::ElementwiseTwin { operands, .. }
            | BoundOpKind::Reduce { operands, .. }
            | BoundOpKind::RoundBatchedReduce { operands, .. }
            | BoundOpKind::BlockQuantize { operands, .. } => operands,
            BoundOpKind::Iota | BoundOpKind::Constant { .. } => &[],
        }
    }

    /// Every node a liveness pass must count as READ by this op: [`Self::operands`]
    /// (what an executor's compute step reads) plus, for a
    /// [`BoundOpKind::Reduce`], `epilogue_operands` too. Distinct from
    /// `operands()` on purpose — `run_reduce`/`run_elementwise`'s own operand
    /// tables must stay exactly the compute-step operands, nothing more, so
    /// this stays a SEPARATE accessor rather than folding epilogue operands
    /// into `operands()` itself and silently widening every existing caller's
    /// operand table by one entry it never asked for. A liveness pass that
    /// calls `operands()` alone treats an epilogue-only reader as no reader
    /// at all: `dead_resolved_nodes` would mark
    /// a reduce whose sole use is another fold's `epilogue_operands` entry as
    /// dead weight to skip, and `node_retirement` would free its buffer at
    /// its OWN position instead of the epilogue's later one — the exact
    /// `operand buffer missing at evaluation time` a real two-quantized-layer
    /// program (`cpu::tests::evaluate_quantized_two_layers_does_not_
    /// underflow_live_now`) hit the moment the CPU evaluator started
    /// actually reading `epilogue_operands` (`cpu::apply_reduce_epilogue`).
    pub fn all_read_sources(&self) -> impl Iterator<Item = &BoundOperand> {
        let epilogue: &[BoundOperand] = match &self.kind {
            BoundOpKind::Reduce {
                epilogue_operands, ..
            }
            | BoundOpKind::RoundBatchedReduce {
                epilogue_operands, ..
            } => epilogue_operands,
            BoundOpKind::CachedAttention { .. }
            | BoundOpKind::CachedSoftmaxWeights { .. }
            | BoundOpKind::GatedDeltaNet { .. }
            | BoundOpKind::MoeTopK { .. }
            | BoundOpKind::TopFractionSelect { .. }
            | BoundOpKind::Elementwise { .. }
            | BoundOpKind::ElementwiseTwin { .. }
            | BoundOpKind::BlockQuantize { .. }
            | BoundOpKind::Iota
            | BoundOpKind::Constant { .. } => &[],
        };
        self.operands().iter().chain(epilogue.iter())
    }

    pub(super) fn read_sources_mut(&mut self) -> impl Iterator<Item = &mut BoundOperand> {
        let (operands, epilogue): (Option<&mut BoundOperands>, Option<&mut BoundOperands>) =
            match &mut self.kind {
                BoundOpKind::Reduce {
                    operands,
                    epilogue_operands,
                    ..
                }
                | BoundOpKind::RoundBatchedReduce {
                    operands,
                    epilogue_operands,
                    ..
                } => (Some(operands), Some(epilogue_operands)),
                BoundOpKind::CachedAttention { operands, .. }
                | BoundOpKind::CachedSoftmaxWeights { operands, .. }
                | BoundOpKind::GatedDeltaNet { operands, .. }
                | BoundOpKind::MoeTopK { operands, .. }
                | BoundOpKind::TopFractionSelect { operands, .. }
                | BoundOpKind::Elementwise { operands, .. }
                | BoundOpKind::ElementwiseTwin { operands, .. }
                | BoundOpKind::BlockQuantize { operands, .. } => (Some(operands), None),
                BoundOpKind::Iota | BoundOpKind::Constant { .. } => (None, None),
            };
        operands
            .into_iter()
            .flatten()
            .chain(epilogue.into_iter().flatten())
    }

    /// This op with every operand reading `source` stripped to a raw read (format `None`): the
    /// expert-source emit's mixed-codec form, where no single format describes the gathered
    /// payloads. It only removes a format the bind stamped; no caller can supply one. It also marks
    /// the op [`Self::mixed_expert_source`], which `lower` reads into the cooperative dispatch.
    #[must_use]
    pub fn without_source_format(mut self, source: NodeId) -> Self {
        self.mixed_expert_source = true;
        for operand in self
            .read_sources_mut()
            .filter(|operand| operand.0 == source)
        {
            operand.3 = None;
        }
        self
    }

    /// The format each operand of [`Self::operands`] reads, in order: `Some` only for a packed leaf.
    pub fn operand_formats(&self) -> impl Iterator<Item = Option<NumericFormat>> + '_ {
        self.operands().iter().map(|operand| operand.3)
    }

    /// The composed body applied per step to build one combined value from
    /// `operands()`, before any reduction: an elementwise op's own
    /// (possibly fused) body, or a fused reduce's absorbed body (a one-step
    /// `Identity` body if nothing fused). See `EMPTY_BODY`'s doc for the
    /// [`BoundOpKind::Iota`] case.
    /// The extents a reduce's fold may bake as literals, every output extent but the outermost
    /// then every reduced extent: `None` for any other op, when no axis is reduced, or when an
    /// extent is zero. `lower` and `coalesce_dims` both write
    /// [`BoundOp::reduce_static_extents`] from it.
    #[must_use]
    pub fn static_fold_extents(&self) -> Option<Vec<u64>> {
        let BoundOpKind::Reduce { output_axes, .. } = &self.kind else {
            return None;
        };
        let extent = |axis: &u16| self.extents.get(usize::from(*axis)).copied();
        let reduced: Vec<u16> = (0..self.extents.len())
            .filter_map(|axis| u16::try_from(axis).ok())
            .filter(|axis| !output_axes.contains(axis))
            .collect();
        let extents: Option<Vec<u64>> = output_axes
            .iter()
            .skip(1)
            .chain(reduced.iter())
            .map(extent)
            .collect();
        let outer_ok = output_axes
            .first()
            .is_none_or(|axis| extent(axis).is_some_and(|value| value >= 1));
        extents.filter(|values| {
            !reduced.is_empty() && outer_ok && values.iter().all(|&value| value >= 1)
        })
    }

    #[must_use]
    pub fn element_body(&self) -> &ComposedBody {
        match &self.kind {
            BoundOpKind::CachedAttention { .. }
            | BoundOpKind::CachedSoftmaxWeights { .. }
            | BoundOpKind::GatedDeltaNet { .. }
            | BoundOpKind::MoeTopK { .. }
            | BoundOpKind::BlockQuantize { .. }
            | BoundOpKind::TopFractionSelect { .. } => &EMPTY_BODY,
            BoundOpKind::Elementwise { body, .. } | BoundOpKind::ElementwiseTwin { body, .. } => {
                body
            }
            BoundOpKind::Reduce { element_body, .. }
            | BoundOpKind::RoundBatchedReduce { element_body, .. } => element_body,
            BoundOpKind::Iota | BoundOpKind::Constant { .. } => &EMPTY_BODY,
        }
    }

    /// Splits this op along its outermost output-iteration axis into
    /// `parts` contiguous chunks so each chunk can execute independently:
    /// for an `Elementwise` op that axis is `extents[0]`; for a
    /// `Keep::Reduce` reduce it is the first entry of `output_axes` (the
    /// reduce's outermost surviving axis, per that field's own doc). This
    /// split is backend-neutral on purpose: a CPU driver runs chunks on
    /// worker threads, a GPU backend would tile the identical axis into
    /// threadgroups — neither belongs in this module, only the geometry
    /// does.
    ///
    /// Returns `None` when splitting is not sound or not useful:
    /// - a scalar reduction (`output_axes` is empty — nothing to split, the
    ///   whole op is one accumulator),
    /// - a `Keep::Scan` scan (each step reads the previous step's output,
    ///   so the extent is a sequential dependency, not parallel work),
    /// - the split axis's extent is smaller than `parts` (some chunk would
    ///   be empty),
    /// - `parts < 2` (nothing to split into).
    ///
    /// Chunk `k`'s output occupies the contiguous range
    /// `[chunk_start * inner_size, chunk_start * inner_size + chunk_len *
    /// inner_size)` of the parent output buffer, where `inner_size` is the
    /// product of the extents after the split axis. A caller relies on this
    /// to hand each chunk its own disjoint `&mut` sub-slice — via successive
    /// `split_at_mut` of one parent buffer — and run every chunk
    /// concurrently with no further coordination.
    ///
    /// The two layout kinds are rebased differently, which is *why* that
    /// works:
    /// - every **operand** layout's base is shifted by
    ///   `chunk_start * stride(split_axis)`, because operands are read from
    ///   the one full, unsplit source buffer shared by every chunk.
    /// - a reduce's `out_layout` is **not** shifted at all: the interpreter
    ///   already derives every write offset from a loop that iterates the
    ///   split axis's own (already-shrunk) extent starting at 0, for every
    ///   chunk alike, so an out_layout carrying the parent's unmodified
    ///   base already produces exactly the 0-based offsets a `split_at_mut`
    ///   sub-slice expects. Rebasing it too would double-count the offset.
    #[must_use]
    pub fn split(&self, parts: usize) -> Option<Vec<BoundOp>> {
        self.split_aligned(parts, 1)
    }

    /// Same contract as [`split`](Self::split), except each of the first
    /// `parts - 1` chunks is rounded down to a multiple of `alignment` rows
    /// (the remainder folds into the last, already-ragged chunk) instead of
    /// always taking `extent / parts` exactly. `alignment == 1` degenerates
    /// to [`split`](Self::split)'s behavior byte-for-byte.
    ///
    /// Exists because equal row counts are not equal wall-clock: a caller
    /// tiling its kernel in `alignment`-row blocks pays a narrower,
    /// measurably slower fallback path for every chunk boundary that does
    /// not land on a tile edge, and that count grows with chunk count (see
    /// `cpu::TILE_ROWS`'s doc for the measured spread).
    #[must_use]
    pub fn split_aligned(&self, parts: usize, alignment: u64) -> Option<Vec<BoundOp>> {
        if parts < 2 {
            return None;
        }
        let split_axis = self.split_axis()?;
        let extent = self.extents[split_axis as usize];
        if extent < parts as u64 {
            return None;
        }

        Some(
            chunk_ranges(extent, parts, alignment)
                .map(|(chunk_start, chunk_len)| {
                    self.rebase_chunk(split_axis, chunk_start, chunk_len)
                })
                .collect(),
        )
    }

    fn split_axis(&self) -> Option<u16> {
        match &self.kind {
            // decode-only shape (`n_tokens == 1` / `new_key_rows == 1`):
            // never worth splitting.
            BoundOpKind::CachedAttention { .. }
            | BoundOpKind::CachedSoftmaxWeights { .. }
            | BoundOpKind::GatedDeltaNet { .. }
            | BoundOpKind::MoeTopK { .. }
            | BoundOpKind::TopFractionSelect { .. } => None,
            // a round-merged fold is never split: `extents`' trailing round
            // axis has no `rebase_chunk` handling yet (this variant's own
            // doc), and every existing caller (`metal-moe-mul-mat-id`
            // decode-only) never chunks this op anyway.
            BoundOpKind::RoundBatchedReduce { .. } => None,
            BoundOpKind::Elementwise { .. } => (!self.extents.is_empty()).then_some(0),
            // the second output is a whole node of its own, so a chunk would need two sub-slices
            // per worker; only the Metal path renders this kind and it never chunks an op.
            BoundOpKind::ElementwiseTwin { .. } => None,
            // `out_scatter: Some(_)` is a scatter: conservatively
            // ineligible for splitting. A chunked run would need
            // `out_scatter`'s own `index_layout`/`extent` rebased per chunk
            // (the same treatment `rebase_operands` already gives every
            // gathered operand's `Lookup`), and every destination touched
            // by more than one chunk would need its fold synchronized across
            // chunk boundaries — real work this task's own scope named out
            // (parallel scatter stays sequential-only, named, not silently
            // wrong). `None` here just routes a scatter through the same
            // one-chunk path `Keep::Scan` already takes.
            BoundOpKind::Reduce {
                keep,
                output_axes,
                out_scatter: Some(_),
                ..
            } => {
                let _ = (keep, output_axes);
                None
            }
            BoundOpKind::Reduce {
                keep,
                output_axes,
                out_scatter: None,
                ..
            } => match keep {
                Keep::Scan => None,
                Keep::Reduce => output_axes.first().copied(),
            },
            // an `Iota` is cheap enough (one write per element, no operand
            // reads) that splitting it across workers is not worth the
            // bookkeeping; `None` here just means a caller runs it as one
            // chunk, the same as any other unsplittable op.
            BoundOpKind::Iota
            | BoundOpKind::Constant { .. }
            | BoundOpKind::BlockQuantize { .. } => None,
        }
    }

    fn rebase_chunk(&self, split_axis: u16, chunk_start: u64, chunk_len: u64) -> BoundOp {
        let mut extents = self.extents.clone();
        extents[split_axis as usize] = chunk_len;

        let kind = match &self.kind {
            BoundOpKind::CachedAttention {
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
            } => BoundOpKind::CachedAttention {
                operands: rebase_operands(operands, split_axis, chunk_start),
                query_rows: *query_rows,
                cached_key_rows: *cached_key_rows,
                new_key_rows: *new_key_rows,
                kv_heads: *kv_heads,
                query_groups: *query_groups,
                head_dim: *head_dim,
                rotary_dim: *rotary_dim,
                scale: *scale,
                cached_lower_inclusive: *cached_lower_inclusive,
                new_upper_inclusive: *new_upper_inclusive,
                arithmetic: *arithmetic,
                attention_sink: *attention_sink,
                planes: *planes,
            },
            BoundOpKind::Elementwise { body, operands } => BoundOpKind::Elementwise {
                body: body.clone(),
                operands: rebase_operands(operands, split_axis, chunk_start),
            },
            // unreachable in practice: `split_axis` returns `None` for
            // `GatedDeltaNet`/`MoeTopK`/`CachedSoftmaxWeights` (all
            // this-slice's decode-only shape, never worth chunking), kept
            // explicit for the same reason `Iota`/`Constant` below are.
            kind @ (BoundOpKind::GatedDeltaNet { .. }
            | BoundOpKind::BlockQuantize { .. }
            | BoundOpKind::MoeTopK { .. }
            | BoundOpKind::TopFractionSelect { .. }
            | BoundOpKind::CachedSoftmaxWeights { .. }
            | BoundOpKind::ElementwiseTwin { .. }) => kind.clone(),
            BoundOpKind::Reduce {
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
                accumulator,
            } => BoundOpKind::Reduce {
                element_body: element_body.clone(),
                reduce_op: *reduce_op,
                init: *init,
                keep: *keep,
                operands: rebase_operands(operands, split_axis, chunk_start),
                output_axes: output_axes.clone(),
                // unchanged from the parent: see this method's doc for why
                // an unshifted out_layout already yields 0-based write
                // offsets.
                out_layout: out_layout.clone(),
                // `split_axis` never returns `Some` for a scatter (see its
                // own doc), so this arm only ever runs with `out_scatter ==
                // None` in practice; cloned rather than asserted so a future
                // relaxation of that gate does not silently drop it.
                out_scatter: out_scatter.clone(),
                epilogue_body: epilogue_body.clone(),
                // `epilogue_operands` lives in OUTPUT-axis-order local
                // coordinates (`epilogue_body`'s own doc), not `self.extents`'
                // full-iteration numbering `split_axis` is expressed in —
                // but `split_axis` is always `output_axes[0]` (`split_axis`
                // above never returns anything else for a `Reduce`), and
                // `output_axes[0]` is ALWAYS local position `0` in that
                // output-axis-order space by construction. So the chunk
                // boundary this whole call is rebasing for is local axis `0`
                // here, regardless of which full-space axis `split_axis`
                // itself names.
                epilogue_operands: rebase_operands(epilogue_operands, 0, chunk_start),
                // `split_axis` never returns `Some` for a broadcast-reduce
                // epilogue (chunk-splitting a fold that ALSO re-broadcasts
                // over an axis is not implemented), so this stays a plain
                // clone rather than needing its own rebase.
                epilogue_broadcast_axes: epilogue_broadcast_axes.clone(),
                accumulator: *accumulator,
            },
            // unreachable in practice: `split_axis` returns `None` for
            // `RoundBatchedReduce` (see its own arm above), kept explicit
            // rather than a catch-all for the same reason `Iota`/`Constant`
            // below are.
            kind @ BoundOpKind::RoundBatchedReduce { .. } => kind.clone(),
            // unreachable in practice: `split_axis` returns `None` for
            // `Iota`, so `split`/`split_aligned` never call this for one —
            // kept explicit rather than a catch-all so a future change to
            // `split_axis` cannot silently start routing `Iota` here with no
            // rebase logic to run.
            BoundOpKind::Iota => BoundOpKind::Iota,
            // same reasoning as `Iota` above: `split_axis` returns `None`
            // for a `Constant`, so this arm is never reached in practice.
            BoundOpKind::Constant { value } => BoundOpKind::Constant { value: *value },
        };

        BoundOp {
            reduce_admits_tree: self.reduce_admits_tree,
            reduce_folds_as_tree: self.reduce_folds_as_tree,
            reduce_width: self.reduce_width,
            reduce_unit_stride: self.reduce_unit_stride,
            cooperative_dispatch: self.cooperative_dispatch,
            mixed_expert_source: self.mixed_expert_source,
            reduce_lane_major: self.reduce_lane_major,
            reduce_unroll: self.reduce_unroll,
            reduce_epilogue_unroll: self.reduce_epilogue_unroll,
            reduce_lane_run: self.reduce_lane_run,
            staged_matvec_rows: self.staged_matvec_rows,
            staged_matvec_in_group_memory: self.staged_matvec_in_group_memory,
            staged_matvec_per_gather_slot: self.staged_matvec_per_gather_slot,
            staged_matvec_operands: self.staged_matvec_operands.clone(),
            activation_rows_per_fold: self.activation_rows_per_fold,
            attention_per_query_head_grid: self.attention_per_query_head_grid,
            attention_splits: self.attention_splits,
            attention_tile_rows: self.attention_tile_rows,
            attention_form: self.attention_form,
            attention_row_decision: self.attention_row_decision,
            quantize_groups: self.quantize_groups,
            quantize_block_width: self.quantize_block_width,
            quantize_refusal: self.quantize_refusal,
            row_tile_position: self.row_tile_position,
            row_tile_rows: self.row_tile_rows,
            contraction_form: self.contraction_form,
            contraction_tile: self.contraction_tile,
            contraction_weight_stage: self.contraction_weight_stage,
            contraction_weight_dtype: self.contraction_weight_dtype,
            routed_activation_dtype: self.routed_activation_dtype,
            batched_contraction_form: self.batched_contraction_form,
            packed_row_k_split: self.packed_row_k_split,
            packed_row_simdgroup_rows: self.packed_row_simdgroup_rows,
            packed_row_lane_run_bytes: self.packed_row_lane_run_bytes,
            packed_row_rows: self.packed_row_rows,
            packed_row_block: self.packed_row_block.clone(),
            packed_row_header_hoist: self.packed_row_header_hoist,
            packed_row_body: self.packed_row_body,
            cpu_packed_dot: self.cpu_packed_dot,
            packed_row_refusal: self.packed_row_refusal,
            packed_row_level_stage_words: self.packed_row_level_stage_words,
            reduce_static_extents: self.reduce_static_extents.clone(),
            reduce_static_unrolled: self.reduce_static_unrolled,
            ..BoundOp::new(self.node, self.dtype, extents, kind)
        }
    }
}

pub(super) fn rebase_operands(
    operands: &BoundOperands,
    split_axis: u16,
    chunk_start: u64,
) -> BoundOperands {
    operands
        .iter()
        .map(|(node, layout, lookup, format)| {
            let rebased_lookup = lookup.as_ref().map(|lookup| Lookup {
                indices: lookup.indices,
                index_layout: rebase_layout(&lookup.index_layout, split_axis, chunk_start),
                element_stride: lookup.element_stride,
                extent: lookup.extent,
            });
            (
                *node,
                rebase_layout(layout, split_axis, chunk_start),
                rebased_lookup,
                *format,
            )
        })
        .collect()
}

/// `parts` contiguous `(start, len)` ranges covering `0..extent`: the first
/// `parts - 1` ranges are `extent / parts` wide, rounded down to a multiple
/// of `alignment` (unless that would zero them out, in which case the raw
/// unaligned width is kept), and the last absorbs whatever remains — the
/// only one that can be a different (ragged) size. `alignment <= 1` is a
/// no-op: the rounding step is skipped entirely.
pub(super) fn chunk_ranges(
    extent: u64,
    parts: usize,
    alignment: u64,
) -> impl Iterator<Item = (u64, u64)> {
    let raw_len = extent / parts as u64;
    let chunk_len = if alignment > 1 && raw_len >= alignment {
        raw_len - (raw_len % alignment)
    } else {
        raw_len
    };
    (0..parts).scan(0u64, move |start, index| {
        let chunk_start = *start;
        let len = if index + 1 == parts {
            extent - chunk_start
        } else {
            chunk_len
        };
        *start += len;
        Some((chunk_start, len))
    })
}

pub(super) fn rebase_layout(layout: &Layout, split_axis: u16, chunk_start: u64) -> Layout {
    Layout {
        base: layout.base + layout.stride(split_axis) * chunk_start as i64,
        strides: layout.strides.clone(),
    }
}

#[derive(Clone)]
pub(super) struct HeldElementwise {
    /// Longest pending operand path during streaming composition.
    pub(super) depth: usize,
    pub(super) dtype: DType,
    pub(super) body: ScalarOp,
    pub(super) operands: Vec<(NodeId, IndexMap)>,
}

/// The operands a cached attention op carries before its optional ninth `cached_len` slot and its
/// optional sink: 8, and 11 when only part of the head rotates (the pass-plane triple).
#[must_use]
pub const fn cached_attention_base_operands(rotary_dim: u64, head_dim: u64) -> usize {
    if rotary_dim < head_dim { 11 } else { 8 }
}

/// Whether the MMA attention forms (row-tiled and decode split) read a head of `head_dim` columns of
/// which `rotary_dim` rotate: the rotary pair planes are `rotary_dim / 2` wide and the pass plane
/// `head_dim - rotary_dim`, each a whole number of 8-wide fragments and float4 lanes, so both widths
/// must be multiples of 16 and the rotary width must be non-empty. A full-rotary head is the
/// `rotary_dim == head_dim` case.
#[must_use]
pub const fn partial_rotary_fits(rotary_dim: u64, head_dim: u64) -> bool {
    rotary_dim > 0
        && rotary_dim <= head_dim
        && rotary_dim.is_multiple_of(16)
        && head_dim.is_multiple_of(16)
}

#[path = "flat_coordinate.rs"]
mod coordinate;
pub use coordinate::flat_coordinate;

#[cfg(test)]
mod output_len_tests {
    use alloc::vec;
    use alloc::vec::Vec;

    use proxima_numeric::block_layout::BlockLayout;
    use proxima_numeric::{DType, NumericPolicy};

    use super::*;
    use crate::bind::bind;
    use crate::map::{self, IndexMap};
    use crate::op::{Extent, NodeId, Op, Reduce, ReduceInit, ScalarOp, append};
    use crate::shape::infer;

    fn bound_sum(keep: Keep) -> BoundOp {
        let mut program = Vec::new();
        let source = append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: vec![Extent::Static(4), Extent::Static(8)],
                name: None,
            },
        );
        let folded = append(
            &mut program,
            Op::Reduce(Reduce {
                dtype: DType::FLOAT32,
                body: ScalarOp::Add,
                init: ReduceInit::Zero,
                operand: source,
                in_map: IndexMap::Affine(map::projection(2, &[0, 1])),
                out_map: IndexMap::Affine(map::projection(2, &[0])),
                keep,
                name: None,
            }),
        );
        let shapes = infer(&program, &[]).expect("a static reduce infers");
        bind(&program, &shapes, &[folded], NumericPolicy::default())
            .expect("a static reduce binds")
            .pop()
            .expect("the reduce binds to one op")
    }

    fn scatter_target(extent: u64) -> Lookup {
        Lookup {
            indices: NodeId(0),
            index_layout: Layout {
                base: 0,
                strides: Default::default(),
            },
            element_stride: 1,
            extent,
        }
    }

    fn round_batched(reduce: BoundOp) -> BoundOp {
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
            panic!("the fixture is a reduce");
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

    fn set_reduce(bound: &mut BoundOp, scatter: Option<Lookup>, broadcast: &[u16]) {
        if let BoundOpKind::Reduce {
            out_scatter,
            epilogue_broadcast_axes,
            ..
        }
        | BoundOpKind::RoundBatchedReduce {
            out_scatter,
            epilogue_broadcast_axes,
            ..
        } = &mut bound.kind
        {
            *out_scatter = scatter;
            epilogue_broadcast_axes.clear();
            epilogue_broadcast_axes.extend_from_slice(broadcast);
        }
    }

    #[test]
    fn reduce_fold_is_the_surviving_axes_and_a_scan_is_the_whole_space() {
        assert_eq!(bound_sum(Keep::Reduce).output_len(), 4);
        assert_eq!(bound_sum(Keep::Scan).output_len(), 32);
    }

    #[test]
    fn broadcast_epilogue_widens_a_fold_back_to_the_whole_space() {
        let mut fold = bound_sum(Keep::Reduce);
        set_reduce(&mut fold, None, &[1]);
        assert_eq!(fold.output_len(), 32);
    }

    #[test]
    fn scattered_fold_carries_the_scatter_target_extent_not_the_dropped_axis() {
        let mut fold = bound_sum(Keep::Reduce);
        set_reduce(&mut fold, Some(scatter_target(16)), &[]);
        assert_eq!(
            fold.output_len(),
            4 * 16,
            "output_axes excludes the scattered axis; its width is out_scatter.extent"
        );
    }

    #[test]
    fn round_batched_fold_is_one_round_not_round_count_times() {
        let mut batched = round_batched(bound_sum(Keep::Reduce));
        assert_eq!(batched.output_len(), 4);
        set_reduce(&mut batched, Some(scatter_target(16)), &[]);
        assert_eq!(batched.output_len(), 64);
        set_reduce(&mut batched, None, &[1]);
        assert_eq!(batched.output_len(), 32);
    }

    #[test]
    fn cached_attention_is_rows_by_heads_by_groups_by_head_dim() {
        let attention = BoundOp::new(
            NodeId(0),
            DType::FLOAT32,
            vec![2, 3, 4, 8],
            BoundOpKind::CachedAttention {
                operands: Vec::new(),
                query_rows: 2,
                cached_key_rows: 5,
                new_key_rows: 2,
                kv_heads: 3,
                query_groups: 4,
                head_dim: 8,
                rotary_dim: 8,
                scale: 1.0,
                cached_lower_inclusive: i64::MIN,
                new_upper_inclusive: 0,
                arithmetic: crate::bind::CachedAttentionArithmetic::OnlineF32,
                attention_sink: false,
                planes: crate::bind::ScorePlanes::Paired,
            },
        );
        assert_eq!(attention.output_len(), 2 * 3 * 4 * 8);
    }

    #[test]
    fn block_quantize_is_the_packed_byte_count_of_its_layout() {
        let layout = BlockLayout::Q8_1;
        let blocks_per_row = 4_u64;
        let bytes = blocks_per_row * u64::from(layout.block_bytes);
        let quantize = BoundOp::new(
            NodeId(1),
            DType::UINT8,
            vec![3, bytes],
            BoundOpKind::BlockQuantize {
                operands: vec![(
                    NodeId(0),
                    Layout {
                        base: 0,
                        strides: [blocks_per_row as i64 * i64::from(layout.elements), 1]
                            .into_iter()
                            .collect(),
                    },
                    None,
                    None,
                )],
                layout: Box::new(layout),
                arithmetic: ScaleArithmetic::Quotient,
            },
        );
        assert_eq!(
            quantize.output_len(),
            3 * 4 * usize::from(layout.block_bytes)
        );
        assert!(quantize.launches());
    }

    #[test]
    fn zero_extent_op_does_not_launch() {
        let mut fold = bound_sum(Keep::Scan);
        fold.extents[0] = 0;
        assert_eq!(fold.output_len(), 0);
        assert!(!fold.launches());
    }
}
