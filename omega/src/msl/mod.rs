//! Metal Shading Language kernel emission.
//!
//! [`emit`] turns one lowered [`BoundOp`] into one [`Kernel`]: MSL source text,
//! an entry name, the buffer-index -> data [`Binding`] list a driver needs to
//! set up a dispatch, and the thread-count [`GridSpec`] for this invocation.
//!
//! # Runtime uniforms, not baked constants
//!
//! A `BoundOp` node's extents and strides are read out of a `constant
//! Uniforms&` buffer at kernel runtime — never spliced into the source text
//! as literal numbers. What *does* vary the source is the node's STRUCTURE:
//! rank (operand and output coordinate arity), operand count, which
//! [`ScalarOp`]s the body and (if present) the reduction use, and whether a
//! reduction is present at all and which [`Keep`] it is. Concrete extent and
//! stride values remain uniforms. Elementwise kernels additionally specialize
//! on the stride layout's dense/strided addressing class so dense operands can
//! skip coordinate decoding; `elementwise_addressing_cache_token` records
//! that class in the pipeline identity. This makes a kernel cacheable by the
//! exact source it emits rather than by node identity.
//!
//! # Execution model (v1: correctness parity with `cpu.rs`, not peak speed)
//!
//! - **Elementwise** (no reduction): one thread per output element. A
//!   thread's linear id decodes into a coordinate via the same row-major
//!   div/mod chain `cpu::unflatten` uses, each operand's read offset is
//!   `base + sum(coord[d] * stride[d])`, and the body writes directly to the
//!   dense output at its own linear id — matching `cpu::run_elementwise`.
//! - **Fused fold, `Keep::Reduce`** (reduce): one thread per OUTPUT element
//!   (matmul is one thread per `(i, j)`), with a serial loop over the
//!   reduction dims inside the kernel. `ReduceInit` seeding — including
//!   `FirstElement`'s seed-on-first-step behavior — matches
//!   `cpu::run_reduce` exactly: the accumulator is seeded from the *first*
//!   reduction step's value rather than combined into an `init` constant.
//! - **`Keep::Scan`** (scan): ONE thread, serial over every outer line and
//!   along the folded (innermost) dim, the accumulator restarted at each
//!   line, writing every prefix of that line through the output strides —
//!   matching `cpu::run_scan`.
//!
//! Parity extends to the sad path: `cpu.rs` returns
//! `TensorError::GatherIndexOutOfRange` for a fetched index outside
//! `[0, extent)` rather than clamping it, and a gather kernel here agrees —
//! it clamps for memory safety (a GPU kernel cannot propagate a `Result`)
//! but also records the fault into the `Fault` buffer `crate::metal` reads
//! back after dispatch and turns into the identical error. See
//! `push_gather_fetch`'s doc for where the check is emitted.
//!
//! # dtype
//!
//! `BoundOp` carries its own element type ([`proxima_tensor::BoundOp::dtype`],
//! read straight from the [`proxima_tensor::Op`] it was built from). Every
//! buffer/scratch/accumulator declaration this module renders is spelled
//! from `type_token` rather than hardcoding `float`, so a `Float16` node
//! emits a kernel of `half` declarations while a `Float32` node emits the
//! same `float` kernel this module always has. The *op logic* — which
//! `ScalarOp` token, which reduction init, how a body's steps chain — never
//! consults dtype at all: `op_token`, `scalar_op_expr`, `init_token`,
//! `Msl::fold_init` stay total over their enums exactly as before, and
//! only the declaration spelling varies. `cpu.rs`'s own evaluator remains
//! f32-only (`cpu::reject_non_float32`) — it is the reference oracle, not
//! this crate's dtype ceiling. `omega::execute` runs its own, narrower
//! upstream gate (`Float32` or `Float16` only) before a `BoundOp` ever
//! reaches [`emit`].

#[cfg(test)]
use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::error::EmitError;
use crate::grid::checked_product;
use crate::identity::{
    MetalOnlyExtras, body_token, init_token, keep_token, op_token, reduce_epilogue_is_identity,
    signed_name_part,
};
use crate::lowering::is_plain_product_reduce;
pub use crate::lowering::packed_row::PackedRowBlockRejection;
pub(crate) use crate::lowering::packed_row::{
    PackedRowBlock, packed_row_block_token_total, scalar_run_read,
};
#[cfg(test)]
pub(crate) use crate::lowering::packed_row::block_rendered_elements;
#[cfg(test)]
use crate::lowering::packed_row::classify_packed_row_block_with;
#[cfg(test)]
use crate::lowering::packed_row::row_block_extent_multiple;
pub use crate::lowering::{Binding, Codec};
pub(crate) use crate::lowering::{
    dispatch_bindings, gather_count, gather_slots, lower, reduction_dims, with_reduction_dims,
};
#[cfg(feature = "metal-packed-row-nsg2")]
use crate::sized::PACKED_ROW_NSG;
use crate::sized::SIMD_WIDTH;
use matmul_form::{FlatBlockForm, FlatLaunch, Fold};
pub use proxima_numeric::lane_run::LaneRun;
use proxima_numeric::{DType, NumericPolicy, NumericRewrite, admit};
#[cfg(test)]
use proxima_tensor::StepArg;
use proxima_tensor::{
    BoundOp, BoundOpKind, BoundOperand, ComposedBody, Keep, NodeId, ReduceInit, ScalarOp,
};
#[cfg(feature = "metal-tiled-gemm")]
use proxima_tensor::{
    ProductContraction, dense_batched_contraction, product_contraction,
};
#[cfg(test)]
use proxima_tensor::{Layout, Lookup};
use sub_block_assembled_matvec::{
    LevelCodes, assembled_multi_row_matvec_msl, level_matvec_msl, level_stage_msl,
};
#[cfg(test)]
use sub_block_assembled_matvec::level_reads_per_lane;
use sub_block_matvec::{SubBlockMatvecGeometry, sub_block_matvec_msl};

mod emit_knobs;
#[macro_use]
mod kernel_types_identity;
#[macro_use]
mod emit_and_classify;
#[macro_use]
mod signature_tokens_prelude;
#[macro_use]
mod cached_attention_render;
#[cfg(feature = "metal-attn-split-decode")]
mod cached_attention_decode_split;
#[cfg(feature = "metal-attn-split-rows")]
mod cached_attention_flash_tiled;
#[cfg(feature = "metal-attn-split-rows")]
mod cached_attention_row_tiled;
mod cached_softmax_weights_render;
mod selection_render;
#[macro_use]
mod elementwise_reduce_core;
#[macro_use]
mod packed_row_blocked_ggml;
#[cfg(feature = "metal-algebra-monomorph")]
mod packed_layout;
#[cfg(feature = "metal-q4_0-grouped")]
mod q4_0_planes;
#[macro_use]
mod tiled_gemm_cooperative_scan;
#[cfg(feature = "metal-tiled-gemm")]
mod contraction_grant;
pub mod dialect;
pub mod encode_render;
mod executes;
mod expert_grouped_gemm;
mod index_narrowing;
pub mod layout_render;
mod matmul_form;
mod scaled_float_render;
mod sub_block_assembled_matvec;
mod sub_block_matvec;
mod tiled_gemm_tile;
mod wide_grid;
#[cfg(all(test, feature = "metal-tiled-gemm"))]
pub(crate) use contraction_grant::with_contraction_grants_for;
#[cfg(all(feature = "metal", target_os = "macos"))]
pub(crate) use emit_and_classify::emit_inner_with_mma_selection_and_layout;
#[cfg(all(feature = "metal", target_os = "macos"))]
pub(crate) use emit_and_classify::has_dense_widening_mma_candidate;
#[cfg(any(
    all(test, feature = "metal-tiled-gemm"),
    all(feature = "metal", target_os = "macos")
))]
pub(crate) use emit_and_classify::kernel_cache_key_for_grid_with_layout;
#[cfg(all(
    feature = "metal-attn-variants",
    feature = "metal",
    target_os = "macos"
))]
pub(crate) use emit_and_classify::validate_attention_variant_storage;
pub use emit_and_classify::*;
pub use crate::lowering::tiled_tile::{DenseBatchedGemmRejection, TiledGemmRejection};
pub use emit_knobs::{EmitKnobs, ReductionLiteral};
pub(crate) use executes::{
    METAL_ATTENTION, default_packed_row_executes, stated_activation_rows_per_fold,
};
pub use executes::{executes, executes_for};
pub use expert_grouped_gemm::GroupedGemmFormats;
pub(crate) use dialect::scalar_op_expr;
pub use kernel_types_identity::*;
pub use proxima_tensor::CachedAttentionForm;
pub use signature_tokens_prelude::context_chunks_for;
pub(crate) use signature_tokens_prelude::*;
#[cfg(feature = "metal-attn-variants")]
pub use signature_tokens_prelude::{
    AttentionDecomposition, AttentionKvReuse, AttentionMmaPrecision, AttentionPrefetch,
    AttentionQueryParallelism, AttentionSimdTopology, AttentionSimdgroupCount, AttentionTileHeight,
    AttentionVariant,
};
pub(crate) use tiled_gemm_tile::TiledGemmTile;
// plain (non-pub) reexports: `render_cached_attention`/
// `render_cached_attention_merge` only need to reach `msl`'s own child
// modules (`emit_and_classify`'s and `tests`'s `use super::*`), which
// already see `msl`'s private items by the descendant-module visibility
// rule -- both are declared `pub(super)` on their own definitions, so a
// `pub(crate)` reexport would elevate past what they grant. Only
// `emit_cached_attention_merge` is `pub(crate)` on its own definition
// (`omega::metal`, a *sibling* of `msl` and gated identically, calls it via
// `crate::msl::emit_cached_attention_merge` outside this subtree), so only
// it is reexported at `pub(crate)`. `render_cached_attention_merge`'s own
// definition allows `cfg(any(test, all(feature = "metal", target_os =
// "macos")))`, but its ONLY external caller (outside its own defining file,
// where `emit_cached_attention_merge` calls it directly with no import
// needed) is `tests.rs`'s `#[cfg(test)]` module -- gating this `use` any
// wider leaves it unused in a plain (non-test) `metal`+macos lib build,
// since nothing else ever names it through `msl`'s namespace.
#[cfg(all(test, feature = "metal-attn-split-decode"))]
use cached_attention_decode_split::index_literal;
#[cfg(feature = "metal-attn-split-decode")]
use cached_attention_decode_split::render_cached_attention_decode_split;
#[cfg(feature = "metal-attn-variants")]
use cached_attention_render::cached_attention_kv_codec;
#[cfg(test)]
use cached_attention_render::render_cached_attention;
use cached_attention_render::{
    cached_attention_kv_codecs, render_cached_attention_with_mma_selection,
};
#[cfg(feature = "metal-attn-split-rows")]
use cached_attention_row_tiled::render_cached_attention_row_tiled;
// Same "plain reexport for descendant modules" shape as
// `render_cached_attention` immediately above -- `render_cached_softmax_
// weights` is `pub(super)` on its own definition (`cached_softmax_weights_
// render.rs`), and its only caller is `emit_and_classify::emit_inner`'s
// `use super::*`.
#[cfg(any(test, feature = "test-support"))]
pub(crate) use cached_attention_render::emit_cached_attention_merge;
#[cfg(any(
    all(test, feature = "metal-attn-variants"),
    all(feature = "metal", target_os = "macos")
))]
pub(crate) use cached_attention_render::emit_cached_attention_merge_with_schedule;
#[cfg(test)]
use cached_attention_render::render_cached_attention_merge;
#[cfg(feature = "metal-attn-split-rows")]
use cached_attention_render::{ROW_TILED_KV_REASON, row_tiled_cached_type};
pub use cached_attention_render::{
    cached_attention_key_codec_for, cached_attention_kv_codec_for, cached_attention_kv_codecs_for,
};
pub use cached_attention_render::{
    cached_attention_row_tiled_kv_codec_for, cached_attention_row_tiled_reads,
};
use cached_softmax_weights_render::render_cached_softmax_weights;
pub(crate) use elementwise_reduce_core::*;
#[cfg(any(
    all(test, feature = "metal-grouped-gemm"),
    all(feature = "metal", target_os = "macos")
))]
pub(crate) use expert_grouped_gemm::ROUTE_COMPACTION_MISMATCH_FAULT;
#[cfg(all(feature = "metal", target_os = "macos"))]
pub(crate) use expert_grouped_gemm::route_compaction_indirect_offset;
#[cfg(any(test, all(feature = "metal", target_os = "macos")))]
pub(crate) use expert_grouped_gemm::route_compaction_key;
use expert_grouped_gemm::*;
#[cfg(any(
    all(test, feature = "metal-grouped-gemm"),
    all(feature = "metal", target_os = "macos")
))]
pub(crate) use expert_grouped_gemm::{route_prepass, route_prepass_active};
use index_narrowing::*;
pub use layout_render::device_row_store_dtype;
use packed_row_blocked_ggml::*;
use scaled_float_render::*;
pub use scaled_float_render::{q4_0_unpack_msl, q5_0_unpack_msl, q5_1_unpack_msl, q8_0_unpack_msl};
use selection_render::render_top_fraction_select;
use tiled_gemm_cooperative_scan::*;
#[cfg(any(test, all(feature = "metal", target_os = "macos")))]
pub(crate) use wide_grid::fit_flat_width;
use wide_grid::*;

#[cfg(any(test, feature = "test-support"))]
#[allow(clippy::unwrap_used, clippy::expect_used)]
#[doc(hidden)]
pub mod attn_golden_tests;
#[cfg(all(test, feature = "metal-attn-split-rows"))]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod attn_rows_tests;
#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod attn_split_tests;
#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod cooperative_fold_tests;
#[cfg(test)]
mod elementwise_golden_tests;
#[cfg(test)]
mod encode_golden_tests;
#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod encode_render_tests;
#[cfg(any(test, feature = "test-support"))]
#[allow(clippy::unwrap_used, clippy::expect_used)]
#[doc(hidden)]
pub mod golden_support;
#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod index_narrowing_tests;
#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod layout_int_tests;
#[cfg(test)]
mod layout_render_identity_tests;
#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod layout_render_tests;
#[cfg(test)]
mod leaf_golden_tests;
#[cfg(test)]
mod reduce_golden_tests;
#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod scaled_e3m2_render_tests;
#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod serial_fold_index32_tests;
#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
pub(crate) mod tests;
#[cfg(all(test, feature = "metal-tiled-gemm", feature = "instrument"))]
mod contraction_pin_tests;
#[cfg(all(test, feature = "metal-tiled-gemm"))]
mod tiled_key_golden_tests;
#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod cooperative_dispatch_equivalence_tests;
#[cfg(all(test, feature = "metal-tiled-gemm"))]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod dense_tile_equivalence_tests;
#[cfg(all(test, feature = "metal-tiled-gemm"))]
mod tiled_tile_equivalence_tests;
#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod twin_elementwise_tests;
