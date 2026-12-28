//! One structural + compile-option fingerprint for the kernel a `BoundOp`
//! would render — shared by every renderer ([`crate::msl`], [`crate::wgsl`],
//! [`crate::cuda`]) instead of each deriving its own.
//!
//! Before this module: `msl::kernel_cache_key` (structural fingerprint plus
//! the cooperative-reduce width, the packed row-block shape/stride tokens,
//! and — folded in separately at `metal::pipeline_for` — the math-mode
//! token), `wgsl::entry_name`, and `cuda::entry_name` each derived their own
//! notion of "which BoundOps may share a compiled kernel." Three
//! derivations of one fact drift independently: ROW 290 (`proxima-tensor/
//! docs/discipline.md`) found `msl::kernel_cache_key` missing the
//! cooperative-reduce width; main 7312713 found `wgsl::entry_name`/
//! `cuda::entry_name` missing the fused reduce epilogue; this census found a
//! THIRD live gap neither of those landings touched — `wgsl::entry_name`/
//! `cuda::entry_name` render a different body per packed codec
//! (`q4k_element` vs `q5k_element`, ..., `crate::wgsl`'s own `packed_
//! element_fn`/`crate::cuda`'s `packed_element_expr`) but never folded the
//! codec into the name at all, so two operands differing only in codec would
//! share one cached WGSL pipeline (`wgpu_driver::pipeline_for` keys on the
//! entry string alone).

//!
//! [`kernel_identity`] is the one place that now folds in the WHOLE union of
//! axes any renderer's body text can vary on: op kind, rank, operand count,
//! element body, reduce op/init/keep, the reduce's exact output-axis
//! sequence, a fused epilogue, gather presence, dtype width class, and
//! packed codec per operand — every renderer needs all of these. A renderer
//! that ALSO varies on something none of the others do ([`KernelLanguage::
//! Metal`]'s cooperative-reduce width, packed row-block shape, and math
//! mode) passes it through [`MetalOnlyExtras`] rather than this module
//! growing a language-specific branch for it — the mask is a documented
//! per-language subset of one shared output, never a second derivation.
//!
//! Mirrors [`crate::epilogue`]'s own precedent: the walk every renderer does
//! identically lives in ONE place, and what differs per language is a
//! parameter, never a second copy of the walk.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use proxima_numeric::NumericPolicy;
use proxima_numeric::codec::Codec;
use proxima_numeric::float_layout::FloatLayout;
use proxima_tensor::{BoundOperand, ComposedBody, Keep, ReduceInit, ScalarOp, StepArg};

/// A proved name for a format or layout: FNV-1a over its `Debug` text, which prints every field of
/// the description, as 16 hex digits. Two descriptions that differ in any field get different
/// names, so a cache key or helper name built from it cannot let two formats share a kernel.
// only the kernel-rendering backends name kernels; a build with none of them has no caller
#[cfg_attr(
    not(any(
        test,
        all(feature = "metal", target_os = "macos"),
        feature = "wgpu-backend",
        feature = "cuda"
    )),
    allow(dead_code)
)]
pub(crate) fn description_fingerprint(description: &impl core::fmt::Debug) -> String {
    let hash = format!("{description:?}")
        .bytes()
        .fold(0xcbf2_9ce4_8422_2325_u64, |state, byte| {
            (state ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
        });
    format!("{hash:016x}")
}

/// Opens a format's identity token: this marker then the 16-hex-digit [`description_fingerprint`],
/// 17 characters, identifier-safe (the identity is the kernel entry name on every renderer). It
/// is no character `kernel_identity` appends after the operand tokens ('G'/'M'/'B'/'S'/'E'/'F'/
/// 'H'/'h', '1'/'N', `_`-led suffixes) nor [`DENSE_OPERAND_TOKEN`], and the fixed length makes
/// concatenated tokens parse left to right without a delimiter.
const FORMAT_MARKER: char = 'Y';

/// The token of an operand that carries no packed format (a dense activation).
const DENSE_OPERAND_TOKEN: &str = "f";

/// One operand's kernel-identity token: `FORMAT_MARKER` then the `description_fingerprint` of
/// its format, for every format and every renderer in one path, or `DENSE_OPERAND_TOKEN` for
/// `None`. Public so a test reads the token it expects in a kernel key through this function and
/// not through a spelling of its own.
#[must_use]
pub fn operand_format_token(format: Option<Codec>) -> String {
    match format {
        Some(format) => format!("{FORMAT_MARKER}{}", description_fingerprint(&format)),
        None => String::from(DENSE_OPERAND_TOKEN),
    }
}

/// Which renderer is asking [`kernel_identity`] for a fingerprint — selects
/// only the name prefix. Every other axis is computed the same way for
/// every language; see this module's doc for why a language tag, not three
/// copies, is how a per-renderer SUBSET of one shared fact is expressed
/// (Metal's own extra axes ride in [`MetalOnlyExtras`] instead).
// a build with only ONE of `metal-core`/`wgpu-backend`/`cuda` enabled
// constructs only that one variant -- each is genuinely reachable, just not
// from every feature combination this crate supports.
#[allow(
    dead_code,
    reason = "each variant is constructed by its own renderer, gated on that renderer's own feature"
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KernelLanguage {
    Metal,
    Wgsl,
    Cuda,
    Hip,
}

/// The axes ONLY [`KernelLanguage::Metal`] varies its compiled kernel on —
/// every field is `None` (the [`Default`]) for `Wgsl`/`Cuda`, which never
/// render a cooperative-reduce width, a packed row-block body shape, or a
/// math-mode compile option. Each field's own producer stays exactly where
/// it always lived (`msl.rs`'s `tiled_gemm_threadgroup_width`/`packed_row_
/// block`/`metal::MathMode`) — this only carries their ALREADY-COMPUTED
/// values across the module boundary into the one function that renders
/// them into text, so `metal::pipeline_for`'s own `format!` fold (see its
/// doc) has nothing left to do.
#[derive(Debug, Clone, Default)]
// every field below `cooperative_width` is written by `metal_specialization`
// unconditionally but read only by `kernel_identity`'s gated callers -- with
// none of them compiled in, the fields go unread, not unwritten.
#[cfg_attr(
    not(any(
        test,
        all(feature = "metal", target_os = "macos"),
        feature = "wgpu-backend",
        feature = "cuda"
    )),
    expect(dead_code, reason = "fields feed kernel_identity, absent on this tier")
)]
pub(crate) struct MetalOnlyExtras {
    /// Dense-MMA input layout that changes the generated operand fragments.
    pub dense_mma_input_layout: Option<FloatLayout>,
    /// `tiled_gemm_threadgroup_width`'s return for this op — bakes literally
    /// into `render_reduce`'s lane-index/stride/tail-fold source text, so
    /// two ops agreeing on every other axis but picking a different width
    /// must never share a cache entry (ROW 290).
    pub cooperative_width: Option<u64>,
    /// The row-blocked/tiled-GEMM structural shape ('G'/'M'/'B'/'S') a
    /// Metal `Reduce` renders — always `Some` for Metal (defaulting to 'S'
    /// for anything not row-blocked), `None` for a non-Metal call.
    pub packed_row_block_shape: Option<char>,
    /// Whether the packed row-block's non-weight operand reads unit stride
    /// on the reduce axis — `Some` only when `packed_row_block` matched at
    /// all (`push_packed_row_blocked_body`'s stride-free specialization).
    pub packed_row_block_stride_is_one: Option<bool>,
    /// The single non-unit output axis `push_packed_row_group_bases` used
    /// for direct row addressing (ROW 350/351), when it found exactly one —
    /// `None` when the generic N-D coordinate decomposition was rendered
    /// instead (no `packed_row_block` match, a multi-row `M` block, or more
    /// than one non-unit output axis). The axis index, not just a bool: two
    /// bindings sharing rank/`output_axes` but disagreeing on WHICH axis is
    /// non-unit render different literals baked into the row-base source
    /// text and must never share a cache entry.
    pub packed_row_block_direct_axis: Option<u16>,
    /// The `(selected, out)` axis pair `push_packed_row_group_bases` used
    /// for grouped two-axis direct addressing (ROW 545), when it found
    /// exactly two non-unit output axes AND `out` divided evenly by the
    /// codec's `rows_per_simdgroup` -- `None` when the generic decomposition
    /// rendered instead. Both axis indices, not just a bool, for the same
    /// reason [`Self::packed_row_block_direct_axis`] carries its axis: two
    /// bindings sharing rank/`output_axes` but disagreeing on which axis is
    /// "selected" vs "out" bake different literals into the row-base source.
    pub packed_row_block_grouped_axes: Option<(u16, u16)>,
    /// The elementwise address specialization rendered by Metal: coordinate
    /// width and decoded axes plus one dense/strided bit per operand. Metal
    /// omits div/mod work for dense operands, so two stride layouts may emit
    /// different source even when every backend-neutral axis above agrees.
    pub elementwise_addressing: Option<String>,
    /// Which epilogue operand slots of a reduce read the same data as an
    /// earlier slot, when any do. Metal loads such a slot once and reuses it,
    /// so two reduces equal on every other axis but repeating different
    /// epilogue operands render different loads and must not share a
    /// pipeline.
    pub operand_aliases: Option<String>,
    /// [`numeric_policy_cache_token`] for the `Plan` compiling this op —
    /// folded in here instead of `MathMode::cache_token()` (what this field
    /// held before): `NumericPolicy` is an independent permission set,
    /// not a total order, so no single `MathMode` value can stand in for
    /// it (`metal::numeric_policy_as_metal_math_mode` maps many distinct
    /// permission sets onto the same 3-rung `MathMode`). This subsumes the
    /// math-mode token for every axis `numeric_policy` FIXES for a `Plan`'s
    /// whole life (chunking, contraction, reassociation choices `emit`
    /// bakes into source text) — it does NOT subsume it completely:
    /// `Plan::set_math_mode` narrows `compile_pipeline`'s compiled
    /// `MTLCompileOptions.mathMode` for an UNCHANGED `numeric_policy`, so
    /// two resolutions can render byte-identical source through this
    /// identity yet need different compiled pipelines. `MathMode::
    /// cache_token` is folded back in, separately, at every
    /// `PIPELINE_CACHE` call site (`metal::resolve_steps`, `metal::
    /// encode_op`, `Plan::kernel_keys`) — never here, since this module has
    /// no dependency on the macOS-only `metal` module that defines
    /// `MathMode`.
    pub numeric_policy_token: Option<[u8; 2]>,
    /// Group size of a horizontal packed-row merge (`docs/discipline.md`'s
    /// horizontal-packed-merge design note, §5/§6) -- `Some(n)` only for the
    /// merged `mv_row_blocked_z` entry point splice, `n > 1` always (a
    /// singleton carries nothing to merge, see `split_into_independent_
    /// groups`'s own doc), `None` for every unmerged kernel. Folded in as a
    /// `_z{n}` suffix so the merged kernel's cache key can never collide with
    /// the unmerged N=1 kernel's, nor with a DIFFERENT group size's merged
    /// kernel (a future variable-`k` MoE routing).
    pub merged_z: Option<u32>,
    /// `EmitKnobs::packed_rows` (RUN.md, Intervention 5): `Some(rows)` only
    /// when the op's lowered rows differ from the device's rows with the override
    /// stripped, for this op's codec -- so the unset-env default folds no new token and the
    /// cache key, and every emitted byte, stays identical to before this
    /// field existed. `None` for a non-packed-row-blocked op too. Feeds the
    /// `_pr{rows}` suffix below so the 4-row and 8-row variants compile as
    /// two distinct pipelines and coexist in the same binary.
    pub packed_row_block_rows_override: Option<usize>,
    /// simdgroups of one threadgroup that split one packed matvec's reduction between them,
    /// `Some(k)` only when `lower` wrote a split `k > 1`. The count is a
    /// literal in the kernel text, so two ops that differ only in it must not share a pipeline,
    /// and the default `k == 1` folds no token. Carries `(split, rows_per_simdgroup)`: a split
    /// geometry's rows come from `EmitKnobs::packed_rows_ksplit` and are a literal in the kernel
    /// text too (`partial_sums[k][rows]`). Feeds the `_ks{k}r{rows}` suffix.
    pub packed_row_k_split: Option<(u8, u8)>,
    /// bytes of a block's low code plane one lane owns in the lane-run map, `Some(bytes)` only when
    /// `lower` wrote one and the flat byte-run body renders it. The run is a literal in the kernel text
    /// (the lane-per-block map, the activation stride), so two ops that differ only in it must not
    /// share a pipeline; off folds no token, keeping every existing key byte-identical. Feeds the
    /// `_lr{bytes}` suffix beside `_ks`.
    pub packed_row_lane_run: Option<u8>,
    /// activation rows one simdgroup folds against a streamed weight row,
    /// `Some(cap)` only when `lower` recorded fewer activation rows per fold
    /// than the device's `activation_rows_per_fold` for this op's concrete token
    /// extent -- the cap is baked into `sumf[cap][rows]`, the unrolled
    /// accumulator init and the dispatch grid, so two ops that differ only in
    /// token extent class must not share a pipeline. Full-group ops fold no
    /// token, keeping their key byte-identical. Feeds the `_ac{cap}` suffix.
    pub packed_row_activation_cap: Option<u64>,
    /// 32-bit words of the level table a packed matvec copies into threadgroup memory,
    /// `Some(words)` only when `lower` wrote
    /// `packed_row_level_stage_words` for a body Metal renders. The count is the staged array's literal length and the kernel
    /// signature gains the thread-position parameters the copy strides by, so a staged and an
    /// unstaged kernel must not share a pipeline. Feeds the `_lst{words}` suffix.
    pub packed_row_level_stage_words: Option<usize>,
    /// `PROXIMA_Q4_0_MULTI_ROW_HOIST=1` (`docs/discipline.md`, prefill
    /// header-decode hoist): `true` only when
    /// [`crate::msl::push_packed_row_multi_row_body`]'s `Codec::Q4_0` fast
    /// arm actually rendered for this op (env on AND every structural gate
    /// `push_packed_row_multi_row_body`'s own `fast_q4_0` checks passed) --
    /// so the unset-env default folds no new token and the cache key, and
    /// every emitted byte, stays identical to before this field existed.
    /// Feeds the `_q0h` suffix below so the hoisted and generic `Q4_0`
    /// variants compile as two distinct pipelines and coexist in the same
    /// binary, matching [`Self::packed_row_block_rows_override`]'s own
    /// same-binary A/B posture.
    pub q4_0_multi_row_hoist: bool,
    /// `PROXIMA_Q4_0_MULTI_ROW_PAIR_LANE` (default on): `true` only when
    /// [`crate::msl::push_packed_row_multi_row_body`] renders its `Q4_0`
    /// pair-lane arm for this op. Feeds the `_q0l` suffix below so the
    /// pair-lane and generic `Q4_0` multi-row variants compile as two
    /// distinct pipelines and coexist in the same binary.
    pub q4_0_multi_row_pair_lane: bool,
    /// literal `q`/`s` indices let the accumulator promote out of private
    /// memory. Feeds the `_u` suffix.
    pub multi_row_unroll: bool,
    /// narrows `weight_base[q] + k` to `uint` so the k-loop division is
    /// 32-bit, not 64-bit. Feeds the `_i32` suffix.
    /// admitted only when the max reachable byte offset fits `u32` and the
    /// operand base is block-aligned.
    pub multi_row_index32: bool,
    /// Numeric policy permits sharing the activation sum across feature rows.
    pub factor_affine: bool,
    /// Exact per-wave byte and element strides. Only literal kernels bake passes.
    pub affine_sweep: Option<proxima_numeric::run_plan::AffineSweep>,
    /// narrows the cooperative-reduce coordinate decomposition's divisors to
    /// `uint` only when every output extent fits `u32`. Feeds the `_c32`
    /// suffix.
    pub coord_index32: bool,
    /// `PROXIMA_SOFTMAX_RUNTIME_ROWS=1` (default off): [`BoundOpKind::
    /// CachedSoftmaxWeights`]'s `cached_key_rows` loop bound is read off the
    /// runtime `Uniforms` buffer (mirrors `render_cached_attention`'s own
    /// `6c48b22f` `in8[0]` precedent) instead of baked as a compiled
    /// `constexpr` literal. Only this kind's own [`kernel_identity`] arm
    /// reads the flag: it drops the `c{cached_key_rows}` token (no longer a
    /// real specialization axis once the value is runtime) and appends
    /// `_rtrows` so the runtime-rows pipeline can never collide with the
    /// per-bucket specialized one. `false` is a no-op for every other kind.
    pub softmax_runtime_rows: bool,
    /// `EmitKnobs::tiled_gemm_q4_0`: `true` when
    /// [`crate::msl::push_tiled_gemm_body`] actually rendered its `Codec::
    /// Q4_0` decode arm for this op (admission on AND `lowered_tiled_block`'s
    /// own admission passed). Default ON (unset admits; only explicit `"0"`
    /// disables), so the UNSET-env default now folds the `_tgq0` token below;
    /// the explicit-`"0"` default is what stays byte-identical to before this
    /// field existed. Feeds the `_tgq0` suffix below so the `Q4_0` and
    /// `Q4_K` tiled-GEMM variants compile as two distinct pipelines and
    /// coexist in the same binary, matching [`Self::q4_0_multi_row_hoist`]'s
    /// own same-binary A/B posture.
    pub tiled_gemm_q4_0: bool,
    /// `PROXIMA_REDUCTION_LITERAL=1` under the `metal-reduction-literal`
    /// feature (default off): `Some(reduction_len(resolved, output_axes))`
    /// only when a packed-row-blocked op's flattened reduction length is
    /// model-fixed for the life of the loaded weights, so a renderer may bake
    /// it as a compiled literal instead of reading the runtime `u.
    /// reduction_total` uniform (`c4-7-reduction-literal.md`'s own worked
    /// example). Lives on this record, not computed independently by each
    /// renderer, because a renderer may only bake a value the cache key
    /// itself already serializes -- see [`kernel_identity`]'s `_rl{n}` token.
    /// `None` for the unset-env/feature-off default and for every op
    /// `BoundOp::packed_row_block` is absent, so the unset default
    /// folds no new token and every emitted byte stays identical to before
    /// this field existed.
    pub reduction_literal: Option<u64>,
    /// the serial reduce body bakes these extents as literals so its fold has a
    /// constant trip count: every output extent but the outermost (the guard
    /// bounds that one) followed by every reduced extent. `None` keeps the
    /// runtime-extent body. Feeds the `_sf` suffix.
    pub serial_fold_extents: Option<Vec<u64>>,
    /// dense tiled source roles: feature axis, token axis, batch axes, weight
    /// operand index and activation operand index. The renderer bakes all five
    /// into addressing source, so operand-order changes must not share a cache
    /// entry even when codecs and axes are otherwise equal. `None` for every op
    /// [`crate::msl::lowered_dense_batched_block`] does not admit. Default ON
    /// (unset admits; only explicit `"0"` disables), so the UNSET-env default
    /// now folds this token; the explicit-`"0"` default is what stays
    /// byte-identical to before this field existed.
    pub dense_batched_gemm_axes: Option<(u16, u16, Vec<u16>, usize, usize)>,
    /// `EmitKnobs::tiled_gemm_wide_act_load`: `true` when
    /// [`crate::msl::push_tiled_gemm_body`] renders the vectorized
    /// `float4` activation-tile load for this op. Default ON (unset renders
    /// it; only explicit `"0"` falls back to the scalar load). Feeds the
    /// `_wal` suffix.
    pub tiled_gemm_wide_act_load: bool,
    /// `EmitKnobs::tiled_gemm_slim_tgmem` (phase 2, see `docs/model-interop/
    /// discipline.md` ROW C4.10):
    /// `true` when [`crate::msl::push_tiled_gemm_body`]/[`crate::msl::
    /// push_dense_batched_gemm_body`] alias `out_tile`'s epilogue-staging
    /// bytes onto the SAME backing `threadgroup` array `weight_tile`/
    /// `act_tile` already occupy (safe because the K-loop's own trailing
    /// `threadgroup_barrier` already fences every last read of
    /// `weight_tile`/`act_tile` before any thread can reach the aliased
    /// write) instead of declaring a third, separately-sized array --
    /// mirrors ggml's own `kernel_mul_mm` (`ggml-metal.metal:330`, `sa`/`sb`
    /// and its boundary-tile `temp_str` sharing one `shmem` allocation).
    /// Default ON (unset aliases; only explicit `"0"` keeps the three
    /// separately-sized arrays). Feeds the `_slim` suffix.
    pub tiled_gemm_slim_tgmem: bool,
    /// `EmitKnobs::tiled_gemm_direct_store` (see `docs/model-interop/
    /// discipline.md` ROW C4.11): `true`
    /// when [`crate::msl::push_tiled_gemm_body`]/[`crate::msl::
    /// push_dense_batched_gemm_body`] emit the device-direct
    /// `simdgroup_store` fast path for an interior output tile instead of
    /// always restaging through `out_tile` threadgroup memory. Default ON
    /// (unset admits; only explicit `"0"` keeps the restage path) -- unlike
    /// [`Self::tiled_gemm_wide_act_load`]/[`Self::tiled_gemm_slim_tgmem`],
    /// this changes accumulated bits nowhere (the fast path is chosen or not
    /// PER TILE at kernel run time, not baked into the source text), but the
    /// EMITTED SOURCE differs (an extra branch and device-pointer store path
    /// exist in the compiled kernel), so two ops agreeing on every other
    /// axis but disagreeing on this flag must still render, and cache,
    /// distinct kernels. Feeds the `_dstore` suffix.
    pub tiled_gemm_direct_store: bool,
    /// `EmitKnobs::tiled_gemm_wide_weight_stage` (see `docs/model-interop/
    /// discipline.md` ROW C4.12): `true`
    /// when [`crate::msl::push_tiled_gemm_body`]'s `Codec::Q4_0`/`Codec::Q4K`
    /// weight-tile staging loop spreads each row across TWO threads (one per
    /// nibble half, matching ggml's own `kernel_mul_mm` staging split)
    /// instead of one thread decoding the whole row serially while the other
    /// half of the threadgroup's 128 threads sit idle (`block_m`(64) < the
    /// threadgroup's own thread count), decodes every codec through its
    /// `tiled_decode` description (`Q4_0` reads its packed nibbles as `ushort`
    /// words), and carries a per-thread block pointer/slot across the
    /// `k0` reduction loop instead of re-deriving it from a division every
    /// step. Default ON (unset admits; only explicit `"0"` keeps the
    /// one-thread-per-row staging) -- this changes who computes which
    /// element and how its bytes are loaded/stored, never the decoded value
    /// (ROW C4.12's own byte-parity tables), so the on/off kernels
    /// are two distinct compiled pipelines and must never share a cache
    /// entry. Feeds the `_wws` suffix.
    pub tiled_gemm_wide_weight_stage: bool,
    /// `EmitKnobs::tiled_gemm_grid2d` (see `docs/model-interop/
    /// discipline.md` ROW C4.19, measured -4.20% on A2's
    /// own shape via the harness-only `S2_2d_index_attrs` ablation before
    /// this switch existed): `true` when [`crate::msl::push_tiled_gemm_body`]/
    /// [`crate::msl::push_dense_batched_gemm_body`] read the thread's tile
    /// coordinates from `threadgroup_position_in_grid`/`thread_index_in_
    /// threadgroup`/`simdgroup_index_in_threadgroup` (ggml's own `kernel_
    /// mul_mm` attribute set, `ggml-metal.metal:6490-6510`) and dispatch via
    /// `dispatchThreadgroups` instead of deriving `tiitg`/`sgitg`/`tile_index`
    /// from a flattened `uint gid [[thread_position_in_grid]]` under
    /// `dispatchThreads`. Also narrows the K-reduction loop counter from
    /// `long` to `int` (ROW C4.19's own `for (int k0 ...)` change).
    /// Default ON (unset admits; only explicit `"0"` keeps the flattened
    /// `gid` + `dispatchThreads` form) -- the harness proved this
    /// bit-identical to the flattened form on every validated shape, but the
    /// EMITTED SOURCE and the dispatch call both differ, so two ops
    /// agreeing on every other axis but disagreeing on this flag must still
    /// render, and dispatch, as distinct kernels. Feeds the `_grid2d`
    /// suffix.
    pub tiled_gemm_grid2d: bool,
    /// `EmitKnobs::tiled_gemm_mm_layout`: `true` when
    /// [`crate::msl::push_tiled_gemm_body`] stages and multiplies in ggml's
    /// own `kernel_mul_mm` tile layout (`mul_mm.metal:164-316`) instead of
    /// row-major tiles read through a transposed fragment load: the weight tile
    /// in 8x8 `[k][feature]` blocks, the activation tile in 8x8 `[token][k]`
    /// blocks, `token x feature` accumulators, and a Q4_0 half-block decoded
    /// with ggml's fused multiply-add form. Applies where the wide weight stage
    /// applies and the tile sizing is ggml's `64 x 32 x 32`. Never changes a
    /// decoded or accumulated value (every output is bit-identical to the
    /// row-major layout), only which threadgroup address each element lives
    /// at; the EMITTED SOURCE differs, so it must never share a cache entry
    /// with the row-major kernel. Default ON (unset admits; only explicit
    /// `"0"` keeps the row-major tile). Feeds the `_mml` suffix.
    pub tiled_gemm_mm_layout: bool,
    /// `EmitKnobs::tiled_gemm_dynamic_tgmem`: `true` when the packed tiled-GEMM
    /// kernel takes its slim threadgroup backing store as its `[[threadgroup(0)]]`
    /// argument instead of declaring the array, and the launch binds
    /// [`crate::msl::Grid2DSpec::threadgroup_bytes`] through
    /// `setThreadgroupMemoryLength` -- ggml's own provisioning of `kernel_mul_mm`'s
    /// `shmem`. Needs the slim store (one array to hand over) and the threadgroup
    /// grid launch (the spec the length rides on). Never changes a value; the
    /// EMITTED SOURCE and the launch both differ, so it must never share a cache
    /// entry with the static form. Default ON (unset admits; only explicit `"0"`
    /// keeps the declared array). Feeds the `_dyn` suffix.
    pub tiled_gemm_dynamic_tgmem: bool,
    /// The `(BLOCK_M, BLOCK_N, BLOCK_K)` tile this op dispatches with, `None`
    /// for an op that takes no tiled GEMM. Every edge is baked literally into
    /// the staged threadgroup arrays, the fragment loop bounds and the launch
    /// grid ([`crate::msl::TiledGemmTile::for_feature_extent`] picks them from the
    /// op's own output shape), so two ops agreeing on every other axis but
    /// picking different tiles must never share a compiled pipeline. Feeds the
    /// `_tg{m}x{n}x{k}` suffix.
    pub tiled_gemm_tile: Option<(u64, u64, u64)>,
    /// `true` when `msl::grid2d_for` chose the flat 2D form
    /// ([`crate::msl::Grid2DForm::FlatThreadgroupIndex`]) because the grid is
    /// wider than the 32 bits a `uint gid [[thread_position_in_grid]]` kernel
    /// can index: the emitted source rebuilds a 64-bit `gid` from
    /// threadgroup coordinates and is dispatched with `dispatchThreadgroups`,
    /// so it must never share a compiled pipeline with the 1D form of an op
    /// that agrees on every other axis. Feeds the `_wg` suffix.
    pub wide_grid: bool,
    /// The numeric format the tiled and expert-grouped GEMMs stage their
    /// activation tile and activation simdgroup matrix in, as a
    /// `proxima_numeric` description ([`FloatLayout::F16`] for a `half` tile).
    /// `None` is binary32 for the dense tiled GEMM and llama's half for the expert-grouped
    /// GEMM. Any `Some` layout, binary32 included, appends a `_stg` suffix naming it, so the
    /// grouped kernel's binary32 form never shares a pipeline with its default.
    pub tiled_gemm_staging_layout: Option<FloatLayout>,
    /// The nine stage formats of the expert-grouped GEMM, resolved from the emit knobs. Each stage
    /// that differs from what `tiled_gemm_staging_layout` alone selects appends a `_g<stage><name>`
    /// suffix, so two configs that render different grouped kernels never share a pipeline while
    /// the default and staging-only identities stay what they were.
    pub grouped_gemm_formats: Option<crate::msl::GroupedGemmFormats>,
    /// The layout of the device's MMA operand (`ContractionLimits::mma_operand`), the weight
    /// stage a granted policy lowers to. A weight lowered to any other stage appends `_g<stage>`
    /// suffixes against it; `None` when the device states none.
    pub mma_operand_layout: Option<FloatLayout>,
}

impl MetalOnlyExtras {
    /// The layout the GEMM renderers stage activations in: the configured one,
    /// else binary32.
    #[must_use]
    #[allow(
        dead_code,
        reason = "read by the metal-tiled-gemm renderers, absent in other builds"
    )]
    pub(crate) fn activation_staging(&self) -> FloatLayout {
        self.tiled_gemm_staging_layout.unwrap_or(FloatLayout::BF32)
    }
}

/// `numeric_policy`'s two-hex-digit identity token — one bit per
/// permission (`proxima_numeric::NumericPolicy`'s own eight `pub bool`
/// fields), rendered via a const lookup table (no `alloc`, no `format!`) so
/// two `Plan`s agreeing on every structural field but compiled under
/// different permission sets never share a `PIPELINE_CACHE` entry
/// ([`MetalOnlyExtras::numeric_policy_token`]'s own doc explains why this
/// replaced the coarser `MathMode` token).
#[must_use]
#[allow(
    dead_code,
    reason = "the shared cache-key helper is only reachable from renderer-specific builds"
)]
pub(crate) const fn numeric_policy_cache_token(policy: NumericPolicy) -> [u8; 2] {
    const HEX: [u8; 16] = *b"0123456789abcdef";
    let mut bits: u8 = 0;
    if policy.contraction {
        bits |= 0b0000_0001;
    }
    if policy.reassociation {
        bits |= 0b0000_0010;
    }
    if policy.nan_assumptions {
        bits |= 0b0000_0100;
    }
    if policy.signed_zero {
        bits |= 0b0000_1000;
    }
    if policy.approx_functions {
        bits |= 0b0001_0000;
    }
    if policy.epilogue_sources {
        bits |= 0b0010_0000;
    }
    if policy.activation_quantization {
        bits |= 0b0100_0000;
    }
    if policy.input_rounding {
        bits |= 0b1000_0000;
    }
    [HEX[(bits >> 4) as usize], HEX[(bits & 0x0f) as usize]]
}

fn is_leaf(body: &ComposedBody) -> bool {
    body.steps.len() == 1
        && body.steps[0].args.iter().enumerate().all(
            |(index, arg)| matches!(arg, StepArg::Operand(operand) if *operand as usize == index),
        )
}

fn body_fingerprint(body: &ComposedBody) -> String {
    body.steps
        .iter()
        .map(|step| {
            let mut token = String::from(op_token(step.op));
            for arg in &step.args {
                match arg {
                    StepArg::Operand(index) => token.push_str(&format!("_o{index}")),
                    StepArg::Step(index) => token.push_str(&format!("_s{index}")),
                }
            }
            token
        })
        .collect::<Vec<_>>()
        .join("__")
}

/// A `ComposedBody`'s own name — the single leaf op's token when it is
/// nothing but its own operands in order, `fused_{fingerprint}` otherwise.
pub(crate) fn body_token(body: &ComposedBody) -> String {
    if is_leaf(body) {
        op_token(body.steps[0].op).into()
    } else {
        format!("fused_{}", body_fingerprint(body))
    }
}

pub(crate) fn op_token(op: ScalarOp) -> &'static str {
    match op {
        ScalarOp::Identity => "identity",
        ScalarOp::Add => "add",
        ScalarOp::Subtract => "subtract",
        ScalarOp::Multiply => "multiply",
        ScalarOp::Divide => "divide",
        ScalarOp::Maximum => "maximum",
        ScalarOp::Minimum => "minimum",
        ScalarOp::Negate => "negate",
        ScalarOp::Reciprocal => "reciprocal",
        ScalarOp::Exponential => "exponential",
        ScalarOp::Logarithm => "logarithm",
        ScalarOp::SquareRoot => "square_root",
        ScalarOp::Tanh => "tanh",
        ScalarOp::Erf => "erf",
        ScalarOp::Floor => "floor",
        ScalarOp::Ceil => "ceil",
        ScalarOp::RoundEven => "round",
        ScalarOp::Trunc => "trunc",
        ScalarOp::Sin => "sin",
        ScalarOp::Cos => "cos",
        ScalarOp::Tan => "tan",
        ScalarOp::Asin => "asin",
        ScalarOp::Acos => "acos",
        ScalarOp::Atan => "atan",
        ScalarOp::Sinh => "sinh",
        ScalarOp::Cosh => "cosh",
        ScalarOp::Asinh => "asinh",
        ScalarOp::Acosh => "acosh",
        ScalarOp::Atanh => "atanh",
        ScalarOp::Greater => "greater",
        ScalarOp::Equal => "equal",
        ScalarOp::Select => "select",
        ScalarOp::And => "and",
        ScalarOp::Or => "or",
        ScalarOp::Xor => "xor",
        ScalarOp::Not => "not",
        ScalarOp::ShiftLeft => "shift_left",
        ScalarOp::ShiftRight => "shift_right",
        ScalarOp::BitCast => "bit_cast",
    }
}

pub(crate) fn keep_token(keep: Keep) -> &'static str {
    match keep {
        Keep::Reduce => "reduce",
        Keep::Scan => "scan",
    }
}

pub(crate) fn init_token(init: ReduceInit) -> &'static str {
    match init {
        ReduceInit::Zero => "zero",
        ReduceInit::One => "one",
        ReduceInit::NegativeInfinity => "negative_infinity",
        ReduceInit::PositiveInfinity => "positive_infinity",
        ReduceInit::FirstElement => "first_element",
    }
}

/// Whether a `Reduce`'s fused epilogue is the untouched identity default —
/// contributes nothing to [`kernel_identity`] when true, matching every
/// renderer's own "no fused epilogue anywhere names exactly what it always
/// did" posture.
pub(crate) fn reduce_epilogue_is_identity(body: &ComposedBody, operands: &[BoundOperand]) -> bool {
    operands.is_empty()
        && body.steps.len() == 1
        && body.steps[0].op == ScalarOp::Identity
        && body.steps[0].args == [StepArg::Operand(0)]
}

pub(crate) fn signed_name_part(value: i64) -> String {
    if value < 0 {
        format!("n{}", value.unsigned_abs())
    } else {
        format!("p{value}")
    }
}

// reachable only through `kernel_cache_key` (`test`/`metal-core`),
// `wgsl::entry_name`-adjacent renderers (`wgpu-backend`), or `cuda`'s own --
// the three production callers in `wgsl.rs`/`cuda.rs`/`emit_and_classify.rs`.
// With none of those active, nothing ever asks for a kernel identity
// string, so the whole group (the prefix lookup, the codec token, and the
// fingerprint function itself) is dropped as one unit rather than three.
#[cfg(any(
    test,
    all(feature = "metal", target_os = "macos"),
    feature = "wgpu-backend",
    feature = "cuda"
))]
mod gated {
    use alloc::string::ToString;

    use proxima_numeric::DType;
    use proxima_tensor::{BoundOp, BoundOpKind};

    use super::*;
    #[cfg(feature = "metal-attn-split-rows")]
    use crate::msl::CachedAttentionForm;

    impl KernelLanguage {
        const fn prefix(self) -> &'static str {
            match self {
                KernelLanguage::Metal => "omega",
                KernelLanguage::Wgsl => "omega_wgsl",
                KernelLanguage::Cuda => "omega_cuda",
                KernelLanguage::Hip => "omega_hip",
            }
        }
    }

    /// Appends `codec`'s identity token (see [`operand_format_token`]) — every renderer whose body
    /// text branches on the codec (`crate::msl`'s row-blocked/tiled bodies, `crate::wgsl`'s
    /// `packed_element_fn`, `crate::cuda`'s `packed_element_expr`) needs this in its cache
    /// identity, or two operands differing only in codec can share one compiled kernel.
    fn push_codec_token(identity: &mut String, codec: Option<Codec>) {
        identity.push_str(&operand_format_token(codec));
    }

    /// The one fingerprint every renderer's pipeline/name cache derives from —
    /// see this module's doc for the union of axes folded in and why
    /// [`MetalOnlyExtras`] carries the ones only [`KernelLanguage::Metal`]
    /// varies on.
    pub(crate) fn kernel_identity(
        language: KernelLanguage,
        resolved: &BoundOp,
        metal: MetalOnlyExtras,
        numeric_policy: NumericPolicy,
    ) -> String {
        let rank = resolved.extents.len();
        let operand_count = resolved.operands().len();
        let prefix = language.prefix();
        let mut identity = match &resolved.kind {
            BoundOpKind::CachedAttention {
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
                attention_sink,
                planes,
                ..
            } => {
                // `operand_count == 9` names a runtime ninth operand, but two
                // DIFFERENT scalars share that slot, discriminated by
                // `cached_key_rows` (`BoundOpKind::CachedAttention`'s own doc).
                // `cached_key_rows == 0` (single-range) means the ninth operand
                // IS the real `new_upper_inclusive`, so the identity names the
                // STRUCTURE ("dyn") rather than that filler value, which must
                // never appear to vary the key across calls whose real bound
                // differs. `cached_key_rows != 0` (two-range, cached-bound) bakes
                // `new_upper_inclusive` as a compiled `constexpr` instead (`omega::
                // msl::render_cached_attention`'s own doc) -- collapsing it to
                // "dyn" here would let two ops with different real bounds share
                // one compiled kernel with the WRONG bound baked in, so this path
                // keeps the real, varying token.
                let form = crate::msl::cached_attention_form(resolved, numeric_policy);
                let upper_token = if matches!(
                    form,
                    Some(crate::msl::CachedAttentionForm::SingleRangeDynamic { .. })
                ) {
                    String::from("dyn")
                } else {
                    signed_name_part(*new_upper_inclusive)
                };
                // `context_chunks` is already a deterministic function of
                // `cached_key_rows + new_key_rows` (`crate::msl::
                // context_chunks_for`), both already folded into this
                // identity above -- naming it explicitly here means a future
                // change to the sizing config's divisor/cap still shows up as
                // a distinct cache key rather than silently reusing a pipeline
                // compiled for the wrong chunk count.
                let context_chunks = crate::msl::context_chunks_for(
                    *cached_key_rows + *new_key_rows,
                    *query_groups,
                    *head_dim,
                    numeric_policy,
                );
                // `two_range_cached_bound` (nine operands, `cached_key_rows !=
                // 0`) renders a runtime `long cached_key_rows = (long)in8[0];`
                // read where the eight-operand form bakes the identical-looking
                // `c{cached_key_rows}` token as a compiled `constexpr` -- without
                // this marker the two would collide on one identity string
                // despite generating different kernel bodies.
                let cached_bound_token = match form {
                    Some(crate::msl::CachedAttentionForm::TwoRangeCachedBound) => "_cb",
                    Some(crate::msl::CachedAttentionForm::TwoRangeDecodeSplit { .. }) => "_cbds",
                    Some(crate::msl::CachedAttentionForm::TwoRangeRowTiled {
                        merged_range: true,
                        ..
                    }) => "_cbrtm",
                    Some(crate::msl::CachedAttentionForm::TwoRangeRowTiled { .. }) => "_cbrt",
                    Some(
                        crate::msl::CachedAttentionForm::Static
                        | crate::msl::CachedAttentionForm::SingleRangeDynamic { .. },
                    )
                    | None => "",
                };
                // `rotary_dim == head_dim` (every caller before the recurrent-interval family's
                // partial-rotary dense attention) is byte-identical to this
                // identity's pre-partial-rotary string -- the `_r{rotary_dim}`
                // token appears ONLY when the pass plane is present, since a
                // full-rotary op with the same `head_dim` would otherwise share
                // an identity with one that carries a different `rotary_dim`.
                let rotary_token = if rotary_dim == head_dim {
                    String::new()
                } else {
                    format!("_r{rotary_dim}")
                };
                let sink_token = if *attention_sink { "_sk" } else { "" };
                let plane_token = if *planes == proxima_tensor::bind::ScorePlanes::Whole {
                    "_wp"
                } else {
                    ""
                };
                // the row-tiled source reads its row count from `u.total_elements`
                // and the cached bound from `in8`, so the key names the tile class
                // (rows per threadgroup, simdgroups, block) instead of `q`/`c`/`n`/`x`:
                // two row counts in one class share one compiled pipeline.
                #[cfg(feature = "metal-attn-split-rows")]
                let row_tile_class = match form {
                    Some(CachedAttentionForm::TwoRangeRowTiled {
                        rows_per_threadgroup,
                        simdgroups,
                        block,
                        ..
                    }) => Some((rows_per_threadgroup, simdgroups, block)),
                    _ => None,
                };
                #[cfg(not(feature = "metal-attn-split-rows"))]
                let row_tile_class: Option<(u64, u64, u64)> = None;
                if let Some((rows_per_threadgroup, simdgroups, block)) = row_tile_class {
                    format!(
                        "{prefix}_cached_attention_h{kv_heads}_g{query_groups}_d{head_dim}{rotary_token}_s{:08x}_l{}_u{upper_token}_r{rows_per_threadgroup}_n{simdgroups}_b{block}{cached_bound_token}{sink_token}{plane_token}",
                        scale.to_bits(),
                        signed_name_part(*cached_lower_inclusive),
                    )
                } else {
                    format!(
                        "{prefix}_cached_attention_q{query_rows}_c{cached_key_rows}_n{new_key_rows}_h{kv_heads}_g{query_groups}_d{head_dim}{rotary_token}_s{:08x}_l{}_u{upper_token}_x{context_chunks}{cached_bound_token}{sink_token}{plane_token}",
                        scale.to_bits(),
                        signed_name_part(*cached_lower_inclusive),
                    )
                }
            }
            BoundOpKind::Elementwise { .. } => {
                let body = body_token(resolved.element_body());
                format!("{prefix}_elementwise_r{rank}_n{operand_count}_{body}")
            }
            BoundOpKind::ElementwiseTwin { twin_body, .. } => {
                let body = body_token(resolved.element_body());
                let twin = body_token(twin_body);
                format!("{prefix}_elementwise_twin_r{rank}_n{operand_count}_{body}_{twin}")
            }
            BoundOpKind::Reduce {
                reduce_op,
                init,
                keep,
                output_axes,
                epilogue_body,
                epilogue_operands,
                epilogue_broadcast_axes,
                ..
            } => {
                let body = body_token(resolved.element_body());
                let kind = keep_token(*keep);
                let reduce_body = op_token(*reduce_op);
                let init = init_token(*init);
                // The exact ORDERED axis sequence, not merely its length: two
                // folds sharing every other axis here but keeping a DIFFERENT
                // axis set (or the same set in a different order) still emit
                // different source (`render_reduce`/`render_reduce_cooperative`
                // bake the literal axis index into the uniform-slot addressing).
                let axes = output_axes
                    .iter()
                    .map(u16::to_string)
                    .collect::<Vec<_>>()
                    .join("_");
                let epilogue = if reduce_epilogue_is_identity(epilogue_body, epilogue_operands) {
                    String::new()
                } else {
                    // A non-empty `epilogue_broadcast_axes` widens every
                    // renderer's own write/operand addressing to full rank
                    // (`crate::msl::render_reduce`'s own doc) -- two folds
                    // sharing every other token here but disagreeing on the
                    // PLAIN-vs-BROADCAST epilogue shape must never share a
                    // pipeline entry, since they bake different array widths
                    // into the emitted source text.
                    let broadcast = if epilogue_broadcast_axes.is_empty() {
                        String::new()
                    } else {
                        let axes = epilogue_broadcast_axes
                            .iter()
                            .map(u16::to_string)
                            .collect::<Vec<_>>()
                            .join("_");
                        format!("_eb{axes}")
                    };
                    format!(
                        "_epi{}_{}{broadcast}",
                        epilogue_operands.len(),
                        body_token(epilogue_body)
                    )
                };
                format!(
                    "{prefix}_{kind}_r{rank}_ax{axes}_n{operand_count}_{body}_{reduce_body}_{init}{epilogue}"
                )
            }
            BoundOpKind::RoundBatchedReduce {
                reduce_op,
                init,
                keep,
                output_axes,
                round_count,
                ..
            } => {
                let body = body_token(resolved.element_body());
                let kind = keep_token(*keep);
                let reduce_body = op_token(*reduce_op);
                let init = init_token(*init);
                let axes = output_axes
                    .iter()
                    .map(u16::to_string)
                    .collect::<Vec<_>>()
                    .join("_");
                format!(
                    "{prefix}_{kind}_r{rank}_ax{axes}_n{operand_count}_{body}_{reduce_body}_{init}_k{round_count}"
                )
            }
            BoundOpKind::Iota => format!("{prefix}_iota_r{rank}"),
            // the literal is baked into the source, so it has to be part of the
            // identity too -- otherwise two constants of the same rank would
            // share one cached kernel and the second would run the first one's
            // value. Raw bits, not the decimal, so the name is exact and
            // identifier-safe.
            BoundOpKind::Constant { value } => {
                format!("{prefix}_constant_r{rank}_v{:08x}", value.to_bits())
            }
            BoundOpKind::GatedDeltaNet {
                kv_heads,
                num_v_heads,
                head_k_dim,
                head_v_dim,
                n_tokens,
                fold_query_key,
                query_key_head_stride,
                query_key_dim_stride,
                ..
            } => format!(
                "{prefix}_gated_delta_net_views_h{kv_heads}_v{num_v_heads}_k{head_k_dim}_d{head_v_dim}_qh{query_key_head_stride}_qd{query_key_dim_stride}_parts{}{}{}",
                resolved.reduce_width.unwrap_or(1),
                if *fold_query_key { "_fold" } else { "" },
                if resolved.reduce_width.is_some() && *n_tokens == 1 { "_step" } else { "" }
            ),
            BoundOpKind::MoeTopK {
                expert_count,
                top_k,
                stacked,
                weighting,
                ..
            } => format!(
                "{prefix}_moe_topk_e{expert_count}_k{top_k}{}{}",
                if stacked.is_some() { "_stacked" } else { "" },
                if weighting.reads_weight_scores() {
                    "_selected"
                } else {
                    ""
                }
            ),
            BoundOpKind::TopFractionSelect {
                rows,
                has_keep_rows,
                ..
            } => format!(
                "{prefix}_top_fraction_select_r{rows}_k{}",
                u8::from(*has_keep_rows)
            ),
            // Candidate B's kind (`R9/PROGRESS.md`'s own "Candidate B"
            // sections) -- mechanical addition to keep this match total; not in
            // this task's isolation grant (`identity.rs` is outside the listed
            // writable set), landed anyway because Rust's own exhaustiveness
            // check gives no way to keep `omega` compiling without it once
            // the new `BoundOpKind` variant exists -- reported as a deviation,
            // not silently done.
            BoundOpKind::CachedSoftmaxWeights {
                cached_key_rows,
                query_rows,
                attention_rows,
                head_dim,
                ..
            } => {
                let rows_token = crate::msl::softmax_weights_rows_token(*query_rows);
                if metal.softmax_runtime_rows {
                    format!(
                        "{prefix}_cached_softmax_weights_rtrows_a{attention_rows}{rows_token}_d{head_dim}"
                    )
                } else {
                    format!(
                        "{prefix}_cached_softmax_weights_c{cached_key_rows}_a{attention_rows}{rows_token}_d{head_dim}"
                    )
                }
            }
            BoundOpKind::BlockQuantize { layout, .. } => format!(
                "{prefix}_block_quantize_e{}_b{}",
                layout.elements, layout.block_bytes
            ),
        };

        let gather_bits: String = resolved
            .operands()
            .iter()
            .map(|(_, _, gather, _)| if gather.is_some() { '1' } else { '0' })
            .collect();
        if gather_bits.contains('1') {
            identity.push_str("_g");
            identity.push_str(&gather_bits);
        }

        // `type_token`'s own "half"/"float" (or "f16"/"f32", "__half"/"float")
        // split -- every dtype every renderer accepts collapses to one of these
        // two declarations, and only `DType::FLOAT16` ever takes the narrow one
        // (each renderer's own `type_token` match, byte-for-byte the same
        // partition).
        identity.push_str(if resolved.dtype == DType::FLOAT16 {
            "_half"
        } else {
            "_wide"
        });

        let quantized = resolved.operand_formats().collect::<Vec<_>>();
        if quantized.iter().any(Option::is_some) {
            identity.push_str("_c");
            for codec in &quantized {
                push_codec_token(&mut identity, *codec);
            }
        }

        if let Some(shape) = metal.packed_row_block_shape {
            identity.push(shape);
        }
        if let Some(stride_is_one) = metal.packed_row_block_stride_is_one {
            identity.push(if stride_is_one { '1' } else { 'N' });
        }
        if let Some(axis) = metal.packed_row_block_direct_axis {
            identity.push_str("_da");
            identity.push_str(&axis.to_string());
        }
        if let Some((selected_axis, out_axis)) = metal.packed_row_block_grouped_axes {
            identity.push_str("_dg");
            identity.push_str(&selected_axis.to_string());
            identity.push('_');
            identity.push_str(&out_axis.to_string());
        }
        if let Some(addressing) = metal.elementwise_addressing {
            identity.push_str(&addressing);
        }
        if let Some(aliases) = metal.operand_aliases {
            identity.push_str(&aliases);
        }
        if let Some(width) = metal.cooperative_width {
            identity.push_str("_w");
            identity.push_str(&width.to_string());
        }
        if let Some(token) = metal.numeric_policy_token {
            identity.push(token[0] as char);
            identity.push(token[1] as char);
        }
        if let Some(group_size) = metal.merged_z {
            identity.push_str("_z");
            identity.push_str(&group_size.to_string());
        }
        if let Some(rows) = metal.packed_row_block_rows_override {
            identity.push_str("_pr");
            identity.push_str(&rows.to_string());
        }
        if let Some((split, rows)) = metal.packed_row_k_split {
            identity.push_str("_ks");
            identity.push_str(&split.to_string());
            identity.push('r');
            identity.push_str(&rows.to_string());
        }
        if let Some(bytes) = metal.packed_row_lane_run {
            identity.push_str("_lr");
            identity.push_str(&bytes.to_string());
        }
        if let Some(cap) = metal.packed_row_activation_cap {
            identity.push_str("_ac");
            identity.push_str(&cap.to_string());
        }
        if let Some(words) = metal.packed_row_level_stage_words {
            identity.push_str("_lst");
            identity.push_str(&words.to_string());
        }
        if metal.q4_0_multi_row_hoist {
            identity.push_str("_q0h");
        }
        if metal.q4_0_multi_row_pair_lane {
            identity.push_str("_q0l");
        }
        if metal.tiled_gemm_q4_0 {
            identity.push_str("_tgq0");
        }
        if metal.multi_row_unroll {
            identity.push_str("_u");
        }
        if metal.multi_row_index32 {
            identity.push_str("_i32");
        }
        if metal.factor_affine {
            identity.push_str("_factor_affine");
        }
        if let Some(sweep) = metal.affine_sweep {
            identity.push_str("_affine_wave");
            identity.push_str(&sweep.elements.to_string());
        }
        if metal.coord_index32 {
            identity.push_str("_c32");
        }
        if let Some(literal) = metal.reduction_literal {
            identity.push_str("_rl");
            identity.push_str(&literal.to_string());
        }
        if let Some(extents) = &metal.serial_fold_extents {
            identity.push_str("_sf");
            identity.push_str(
                &extents
                    .iter()
                    .map(u64::to_string)
                    .collect::<Vec<_>>()
                    .join("x"),
            );
        }
        if let Some((feature_axis, token_axis, batch_axes, weight_operand, other_operand)) =
            metal.dense_batched_gemm_axes
        {
            identity.push_str("_dbg");
            identity.push_str(&feature_axis.to_string());
            identity.push('_');
            identity.push_str(&token_axis.to_string());
            for axis in batch_axes {
                identity.push('_');
                identity.push_str(&axis.to_string());
            }
            identity.push_str("_w");
            identity.push_str(&weight_operand.to_string());
            identity.push_str("_o");
            identity.push_str(&other_operand.to_string());
            if let Some(layout) = metal.dense_mma_input_layout {
                identity.push_str(match layout {
                    FloatLayout::BF32 => "_mma_f32",
                    FloatLayout::BF16 => "_mma_bf16",
                    _ => "_mma_other",
                });
            }
        }
        if metal.tiled_gemm_wide_act_load {
            identity.push_str("_wal");
        }
        if metal.tiled_gemm_slim_tgmem {
            identity.push_str("_slim");
        }
        if metal.tiled_gemm_direct_store {
            identity.push_str("_dstore");
        }
        if metal.tiled_gemm_wide_weight_stage {
            identity.push_str("_wws");
        }
        if metal.tiled_gemm_grid2d {
            identity.push_str("_grid2d");
        }
        if metal.tiled_gemm_mm_layout {
            identity.push_str("_mml");
        }
        if metal.tiled_gemm_dynamic_tgmem {
            identity.push_str("_dyn");
        }
        if let Some((block_m, block_n, block_k)) = metal.tiled_gemm_tile {
            identity.push_str("_tg");
            identity.push_str(&block_m.to_string());
            identity.push('x');
            identity.push_str(&block_n.to_string());
            identity.push('x');
            identity.push_str(&block_k.to_string());
        }
        if metal.wide_grid {
            identity.push_str("_wg");
        }
        if let Some(layout) = metal.tiled_gemm_staging_layout {
            identity.push_str("_stg");
            identity.push_str(layout.format_name().unwrap_or("custom"));
        }
        if let Some(formats) = metal.grouped_gemm_formats {
            push_grouped_gemm_tokens(
                &mut identity,
                (metal.tiled_gemm_staging_layout, metal.mma_operand_layout),
                formats,
            );
        }

        identity
    }

    /// One `_g<stage>_<layout>` suffix per grouped-GEMM stage that differs from the formats
    /// `tiled_gemm_staging_layout` alone selects with the weight staged at the device's configured
    /// MMA operand, so a default config's identity is unchanged and a weight lowered to any other
    /// stage never shares a pipeline with it.
    fn push_grouped_gemm_tokens(
        identity: &mut String,
        (staging, operand): (Option<FloatLayout>, Option<FloatLayout>),
        formats: crate::msl::GroupedGemmFormats,
    ) {
        let baseline = crate::msl::GroupedGemmFormats::from_staging(
            staging,
            operand.unwrap_or(formats.dequant_out),
        );
        for ((stage, layout), (_, base)) in formats.stages().into_iter().zip(baseline.stages()) {
            if layout != base {
                identity.push_str("_g");
                identity.push_str(stage);
                identity.push('_');
                identity.push_str(layout.format_name().unwrap_or("custom"));
            }
        }
    }

    #[cfg(test)]
    mod codec_token_tests {
        use proxima_numeric::codec::Codec;

        use super::*;

        fn token(codec: Codec) -> String {
            let mut identity = String::new();
            push_codec_token(&mut identity, Some(codec));
            identity
        }

        #[test]
        fn every_codec_gets_a_name_no_other_codec_shares() {
            let tokens: Vec<(Codec, String)> = Codec::ALL
                .iter()
                .map(|codec| (*codec, token(*codec)))
                .collect();

            let collisions: Vec<(Codec, Codec)> = tokens
                .iter()
                .enumerate()
                .flat_map(|(position, (first, first_token))| {
                    tokens[position + 1..]
                        .iter()
                        .filter(move |(_, second_token)| second_token == first_token)
                        .map(move |(second, _)| (*first, *second))
                })
                .collect();

            assert!(!tokens.is_empty(), "an empty codec list compares nothing");
            assert_eq!(
                collisions,
                Vec::new(),
                "two codecs share a kernel identity token"
            );
        }

        fn is_c_identifier(text: &str) -> bool {
            let mut characters = text.chars();
            let starts_well = characters
                .next()
                .is_some_and(|first| first.is_ascii_alphabetic() || first == '_');
            starts_well
                && text
                    .chars()
                    .all(|character| character.is_ascii_alphanumeric() || character == '_')
        }

        #[test]
        fn every_format_is_named_by_its_description_fingerprint() {
            for format in Codec::ALL {
                let expected = format!("{FORMAT_MARKER}{}", description_fingerprint(&format));
                assert_eq!(token(format), expected);
                assert_eq!(expected.len(), 17);
            }
            assert_eq!(Codec::ALL.len(), 36);
        }

        fn with_one_field_changed(format: Codec) -> Codec {
            match format {
                Codec::Scalar(mut layout) => {
                    layout.mantissa_bits = layout.mantissa_bits.wrapping_add(1);
                    Codec::Scalar(layout)
                }
                Codec::Block(mut layout) => {
                    layout.multiplier = layout.multiplier.wrapping_add(1);
                    Codec::Block(layout)
                }
                Codec::Levels(mut levels) => {
                    levels.layout.multiplier = levels.layout.multiplier.wrapping_add(1);
                    Codec::Levels(levels)
                }
            }
        }

        #[test]
        fn two_formats_differing_in_one_description_field_get_different_tokens() {
            let originals: Vec<String> = Codec::ALL.iter().map(|format| token(*format)).collect();
            let mut checked = 0;
            for format in Codec::ALL {
                let changed = with_one_field_changed(format);
                assert_ne!(changed, format, "the edit must change the description");
                let changed_token = token(changed);
                assert_ne!(changed_token, token(format));
                assert!(
                    !originals.contains(&changed_token),
                    "an edited format took a shipped format's token"
                );
                checked += 1;
            }
            assert_eq!(checked, 36);
            assert_eq!(checked, Codec::ALL.len());
        }

        #[test]
        fn a_dense_operand_token_is_not_a_format_token() {
            assert_eq!(operand_format_token(None), "f");
            assert!(
                Codec::ALL
                    .iter()
                    .all(|format| token(*format).starts_with(FORMAT_MARKER))
            );
        }

        #[test]
        fn every_codec_token_is_a_c_identifier_fragment_without_a_double_underscore() {
            let mut tokens: Vec<String> = Codec::ALL.iter().map(|codec| token(*codec)).collect();
            tokens.extend(Codec::UNTAGGED.iter().map(|(codec, _)| token(*codec)));
            let mut none_token = String::new();
            push_codec_token(&mut none_token, None);
            tokens.push(none_token);

            let offenders: Vec<&String> = tokens
                .iter()
                .filter(|text| !is_c_identifier(&format!("c{text}")) || text.contains("__"))
                .collect();

            assert_eq!(tokens.len(), Codec::ALL.len() + Codec::UNTAGGED.len() + 1);
            assert_eq!(
                offenders,
                Vec::<&String>::new(),
                "a codec token is not identifier-safe"
            );
        }

        #[test]
        fn a_full_kernel_identity_for_a_letterless_codec_is_a_c_identifier() {
            let bound = crate::msl::golden_support::matmul_op(4, 256, 5);
            let weight_node = bound.operands()[0].0;
            let bound = crate::fixture_format::reading_packed(bound, weight_node, Codec::Ptq1_0);

            for language in [
                KernelLanguage::Metal,
                KernelLanguage::Wgsl,
                KernelLanguage::Cuda,
                KernelLanguage::Hip,
            ] {
                let identity = kernel_identity(
                    language,
                    &bound,
                    MetalOnlyExtras::default(),
                    NumericPolicy::default(),
                );

                assert!(identity.contains(&token(Codec::Ptq1_0)), "{identity}");
                assert!(is_c_identifier(&identity), "{identity}");
                assert!(!identity.contains("__"), "{identity}");
            }
        }
    }
}

#[cfg(any(
    test,
    all(feature = "metal", target_os = "macos"),
    feature = "wgpu-backend",
    feature = "cuda"
))]
pub(crate) use gated::kernel_identity;

#[cfg(all(test, feature = "metal", target_os = "macos"))]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod numeric_policy_cache_token_tests {
    //! [`super::MetalOnlyExtras::numeric_policy_token`]'s cache-key fold
    //! depends on exactly one fact: distinct [`NumericPolicy`] permission
    //! sets never collide on their token, so two `Plan`s agreeing on every
    //! structural field [`super::kernel_identity`] checks still resolve to
    //! distinct `PIPELINE_CACHE` entries when they disagree on numeric
    //! policy -- this replaces `metal::math_mode_cache_key_tests`, which
    //! proved the same fact for the coarser, now-removed `MathMode` token.

    use proxima_numeric::NumericPolicy;

    use super::numeric_policy_cache_token;

    #[test]
    fn the_three_presets_produce_distinct_tokens() {
        let tokens = [
            numeric_policy_cache_token(NumericPolicy::bit_exact()),
            numeric_policy_cache_token(NumericPolicy::llama_relaxed()),
            numeric_policy_cache_token(NumericPolicy::fast()),
        ];
        for (left_index, left_token) in tokens.iter().enumerate() {
            for (right_index, right_token) in tokens.iter().enumerate() {
                if left_index != right_index {
                    assert_ne!(
                        left_token, right_token,
                        "NumericPolicy presets {left_index} and {right_index} must never \
                         share a cache token, or two Plans compiled under different \
                         policies could share one PIPELINE_CACHE entry"
                    );
                }
            }
        }
    }

    /// A single permission (`contraction` alone) must produce a token
    /// distinct from `bit_exact()` -- proves the token is keyed on the
    /// actual bit pattern, not just the three named presets.
    #[test]
    fn a_single_permission_differs_from_bit_exact() {
        let contraction_only = NumericPolicy::bit_exact().with_contraction(true);
        assert_ne!(
            numeric_policy_cache_token(contraction_only),
            numeric_policy_cache_token(NumericPolicy::bit_exact())
        );
    }

    #[test]
    fn input_rounding_permission_changes_the_cache_token() {
        let exact = NumericPolicy::llama_relaxed();
        let rounded = exact.with_input_rounding(true);
        assert_ne!(
            numeric_policy_cache_token(exact),
            numeric_policy_cache_token(rounded)
        );
    }
}
