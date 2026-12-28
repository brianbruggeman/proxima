//! The Metal emit A/B switches as one value.
//!
//! Teaching pointer: this is the data form of the `PROXIMA_*` environment reads that
//! `kernel_types_identity.rs` and `emit_and_classify.rs` still perform per call. It follows
//! `proxima_numeric::NumericPolicy`: one tier-1 struct, seeded from [`crate::sized`], with consuming
//! `with_*` setters, and under `std` serde plus `conflaguration::Settings` so
//! [`crate::config::RuntimeConfig`] nests it under the unchanged `PROXIMA_*` spellings. Compose it
//! through `RuntimeConfig::builder().with_emit(..)`, or read the environment once with
//! [`EmitKnobs::from_env`] and pass the value on.

use alloc::string::String;
use alloc::vec::Vec;

use proxima_numeric::DType;
use proxima_numeric::NumericFormat;
use proxima_numeric::float_layout::FloatLayout;
use proxima_tensor::{AttentionSchedule, NodeId};

use super::GroupedGemmFormats;
use crate::lowering::{OperandDtypes, operand_dtype};

#[cfg(feature = "std")]
use core::convert::Infallible;

#[cfg(test)]
use proxima_numeric::block_layout::BlockLayout;

/// Which packed-row ops may bake their reduction length as a compiled literal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(
    feature = "std",
    derive(serde::Serialize, serde::Deserialize),
    serde(rename_all = "snake_case")
)]
pub enum ReductionLiteral {
    /// Every op reads the runtime `u.reduction_total` uniform.
    #[default]
    Off,
    /// Every admitted op bakes its reduction length (`PROXIMA_REDUCTION_LITERAL=1`).
    All,
    /// Only single-token ops bake it (`PROXIMA_REDUCTION_LITERAL=decode`).
    DecodeOnly,
}

/// Every A/B switch the Metal emitter honours, resolved to a value.
///
/// Defaults are the production defaults: the three geometry counts come from
/// [`crate::sized`], the measured-win switches are on, the experiments are off.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(
    feature = "std",
    derive(serde::Serialize, serde::Deserialize, conflaguration::Settings),
    settings(prefix = "PROXIMA"),
    serde(default, deny_unknown_fields)
)]
pub struct EmitKnobs {
    /// Rows one simdgroup folds for non-`Q6_K` packed codecs, such as `Some(8)`; `None` keeps the per-codec default.
    #[cfg_attr(feature = "std", setting(default, resolve_with = "parse_packed_rows"))]
    pub packed_rows: Option<usize>,
    /// Ceiling on simdgroups cooperating on one row group, such as `4`.
    #[cfg_attr(
        feature = "std",
        setting(default_str = "sized", resolve_with = "parse_packed_k_split")
    )]
    pub packed_k_split: u64,
    /// Rows one simdgroup folds when the K split is above 1, such as `2`.
    #[cfg_attr(
        feature = "std",
        setting(default_str = "sized", resolve_with = "parse_packed_rows_ksplit")
    )]
    pub packed_rows_ksplit: usize,
    /// Bytes of a block's low code plane one lane owns, such as `16`; `0` is off.
    #[cfg_attr(
        feature = "std",
        setting(default_str = "sized", resolve_with = "parse_packed_lane_run_bytes")
    )]
    pub packed_lane_run_bytes: usize,
    /// Hoist the `Q4_0` multi-row header decode out of the per-element loop.
    #[cfg_attr(
        feature = "std",
        setting(default = false, resolve_with = "parse_off_unless_one")
    )]
    pub q4_0_multi_row_hoist: bool,
    /// Render the `Q4_0` multi-row pair-lane body.
    #[cfg_attr(
        feature = "std",
        setting(default = true, resolve_with = "parse_on_unless_zero")
    )]
    pub q4_0_multi_row_pair_lane: bool,
    /// Codec spellings kept off the row-blocked matvec, such as `["q4_0", "q8_0"]`.
    #[cfg_attr(feature = "std", setting(default, resolve_with = "parse_codec_list"))]
    pub packed_row_disable: Vec<String>,
    /// Formats kept off the tiled and expert-grouped GEMM, resolved from the
    /// `PROXIMA_TILED_GEMM_DISABLE` spellings once where the environment is read.
    #[cfg_attr(
        feature = "std",
        setting(default, resolve_with = "parse_tiled_gemm_disable")
    )]
    pub tiled_gemm_disable: Vec<NumericFormat>,
    /// Admit `Q4_0` onto the tiled GEMM.
    #[cfg_attr(
        feature = "std",
        setting(default = true, resolve_with = "parse_on_unless_zero")
    )]
    pub tiled_gemm_q4_0: bool,
    /// Admit dense batched matmul onto the tiled GEMM.
    #[cfg_attr(
        feature = "std",
        setting(default = true, resolve_with = "parse_on_unless_zero")
    )]
    pub tiled_gemm_dense: bool,
    /// Stage runtime group-affine weights in the tiled matrix kernel.
    #[cfg_attr(feature = "std", setting(default = false, resolve_with = "parse_off_unless_one"))]
    pub tiled_gemm_affine: bool,
    /// Load the interior activation tile one `float4` per thread.
    #[cfg_attr(
        feature = "std",
        setting(default = true, resolve_with = "parse_on_unless_zero")
    )]
    pub tiled_gemm_wide_act_load: bool,
    /// Alias the epilogue staging onto the weight and activation tiles.
    #[cfg_attr(
        feature = "std",
        setting(default = true, resolve_with = "parse_on_unless_zero")
    )]
    pub tiled_gemm_slim_tgmem: bool,
    /// Activation staging layout. `None` preserves the source layout for expert-grouped GEMM and uses binary32 for dense GEMM.
    #[cfg_attr(
        feature = "std",
        setting(default, resolve_with = "parse_staging_layout")
    )]
    pub tiled_gemm_staging: Option<FloatLayout>,
    /// Flash attention QK MMA operand layout, such as `float32`; `None` follows the K cache's storage layout (half for an f16 cache), `float32` stages Q and K in binary32. Accumulators stay binary32.
    #[cfg_attr(
        feature = "std",
        setting(default, resolve_with = "parse_staging_layout")
    )]
    pub flash_qk_operand: Option<FloatLayout>,
    /// Store interior output tiles straight to device memory.
    #[cfg_attr(
        feature = "std",
        setting(default = true, resolve_with = "parse_on_unless_zero")
    )]
    pub tiled_gemm_direct_store: bool,
    /// Stage weights with a wide cooperative loop.
    #[cfg_attr(
        feature = "std",
        setting(default = true, resolve_with = "parse_on_unless_zero")
    )]
    pub tiled_gemm_wide_weight_stage: bool,
    /// Dispatch the tiled GEMM on a 2D grid.
    #[cfg_attr(
        feature = "std",
        setting(default = true, resolve_with = "parse_on_unless_zero")
    )]
    pub tiled_gemm_grid2d: bool,
    /// Lay the tiles out in the `simdgroup_matrix` multiply layout.
    #[cfg_attr(
        feature = "std",
        setting(default = true, resolve_with = "parse_on_unless_zero")
    )]
    pub tiled_gemm_mm_layout: bool,
    /// Size the tiled GEMM threadgroup memory at dispatch.
    #[cfg_attr(
        feature = "std",
        setting(default = true, resolve_with = "parse_on_unless_zero")
    )]
    pub tiled_gemm_dynamic_tgmem: bool,
    /// Emit literal accumulator indices in the multi-row body.
    #[cfg_attr(
        feature = "std",
        setting(default = true, resolve_with = "parse_on_unless_zero")
    )]
    pub multi_row_unroll: bool,
    /// Narrow the multi-row k loop's index arithmetic to `uint` where it fits.
    #[cfg_attr(
        feature = "std",
        setting(default = true, resolve_with = "parse_on_unless_zero")
    )]
    pub multi_row_index32: bool,
    /// Narrow the coordinate decomposition to `uint` where every extent fits.
    #[cfg_attr(
        feature = "std",
        setting(default = true, resolve_with = "parse_on_unless_zero")
    )]
    pub coord_index32: bool,
    /// Which packed-row ops bake their reduction length.
    #[cfg_attr(
        feature = "std",
        setting(default, resolve_with = "parse_reduction_literal")
    )]
    pub reduction_literal: ReductionLiteral,
    /// Read the cached softmax row bound from the runtime uniforms instead of a literal.
    #[cfg_attr(
        feature = "std",
        setting(default = false, resolve_with = "parse_off_unless_one")
    )]
    pub softmax_runtime_rows: bool,
    /// Escape knob: admit expert sources the classifier would reject. Presence alone enables it, even set to the empty string.
    #[cfg_attr(
        feature = "std",
        setting(default = false, resolve_with = "parse_presence")
    )]
    pub enable_unsafe_metal_expert_sources: bool,
    /// Expert-grouped GEMM stage: what the codec decode function writes.
    /// `None` keeps the weight stage `lower` chose for the op; a name such as `float16`,
    /// `bfloat16` or `float32` sets it.
    #[cfg_attr(feature = "std", setting(default, resolve_with = "parse_stage_layout"))]
    pub grouped_gemm_dequant_out: Option<FloatLayout>,
    /// Expert-grouped GEMM stage: threadgroup weight tile element.
    /// `None` keeps the built-in default of `GroupedGemmFormats`; a name such as `float16`,
    /// `bfloat16` or `float32` sets it.
    #[cfg_attr(feature = "std", setting(default, resolve_with = "parse_stage_layout"))]
    pub grouped_gemm_weight_tile: Option<FloatLayout>,
    /// Expert-grouped GEMM stage: per-thread register type the decode lands in before the tile
    /// store.
    /// `None` keeps the built-in default of `GroupedGemmFormats`; a name such as `float16`,
    /// `bfloat16` or `float32` sets it.
    #[cfg_attr(feature = "std", setting(default, resolve_with = "parse_stage_layout"))]
    pub grouped_gemm_weight_regs: Option<FloatLayout>,
    /// Expert-grouped GEMM stage: device activation operand the kernel reads.
    /// `None` keeps the built-in default of `GroupedGemmFormats`; a name such as `float16`,
    /// `bfloat16` or `float32` sets it.
    #[cfg_attr(feature = "std", setting(default, resolve_with = "parse_stage_layout"))]
    pub grouped_gemm_activation_source: Option<FloatLayout>,
    /// Expert-grouped GEMM activation tile. An unspecified tile follows an explicit
    /// matrix B operand, then shared staging, then the activation source.
    #[cfg_attr(feature = "std", setting(default, resolve_with = "parse_stage_layout"))]
    pub grouped_gemm_activation_tile: Option<FloatLayout>,
    /// Expert-grouped GEMM stage: `simdgroup` matrix A (weight) operand element.
    /// `None` keeps the built-in default of `GroupedGemmFormats`; a name such as `float16`,
    /// `bfloat16` or `float32` sets it.
    #[cfg_attr(feature = "std", setting(default, resolve_with = "parse_stage_layout"))]
    pub grouped_gemm_mma_a: Option<FloatLayout>,
    /// Expert-grouped GEMM stage: `simdgroup` matrix B (activation) operand element; `None`
    /// follows the resolved activation tile.
    /// `None` keeps the built-in default of `GroupedGemmFormats`; a name such as `float16`,
    /// `bfloat16` or `float32` sets it.
    #[cfg_attr(feature = "std", setting(default, resolve_with = "parse_stage_layout"))]
    pub grouped_gemm_mma_b: Option<FloatLayout>,
    /// Expert-grouped GEMM stage: `simdgroup` accumulator element.
    /// `None` keeps the built-in default of `GroupedGemmFormats`; a name such as `float16`,
    /// `bfloat16` or `float32` sets it.
    #[cfg_attr(feature = "std", setting(default, resolve_with = "parse_stage_layout"))]
    pub grouped_gemm_accumulator: Option<FloatLayout>,
    /// Expert-grouped GEMM stage: threadgroup tile the accumulators leave through.
    /// `None` keeps the built-in default of `GroupedGemmFormats`; a name such as `float16`,
    /// `bfloat16` or `float32` sets it.
    #[cfg_attr(feature = "std", setting(default, resolve_with = "parse_stage_layout"))]
    pub grouped_gemm_out_tile: Option<FloatLayout>,
    /// Element type of every node a plan's elementwise ops read, keyed by producing node. Not a switch: `plan_from_prepared` fills it from the program so an operand is read in the dtype of the node that wrote it; an absent node reads in the op's own dtype.
    #[cfg_attr(feature = "std", serde(skip), setting(skip))]
    pub operand_dtypes: OperandDtypes,
    /// The form-changing part of the attention row schedule a plan renders under: `executes_for` writes it into the facts `lower` reads, so the form on each op and the kernel text agree. Not a switch: a plan's `Submission` attention variant and the attention-variant emit entries fill it from the selected variant; the neutral value is the Legacy schedule.
    #[cfg_attr(feature = "std", serde(skip), setting(skip))]
    pub attention_schedule: AttentionSchedule,
}

impl Default for EmitKnobs {
    fn default() -> Self {
        Self {
            packed_rows: None,
            packed_k_split: crate::sized::PACKED_ROW_KSPLIT_MAX,
            packed_rows_ksplit: crate::sized::PACKED_ROW_KSPLIT_ROWS,
            packed_lane_run_bytes: crate::sized::PACKED_ROW_LANE_RUN_BYTES,
            q4_0_multi_row_hoist: false,
            q4_0_multi_row_pair_lane: true,
            packed_row_disable: Vec::new(),
            tiled_gemm_disable: Vec::new(),
            tiled_gemm_q4_0: true,
            tiled_gemm_dense: true,
            tiled_gemm_affine: false,
            tiled_gemm_wide_act_load: true,
            tiled_gemm_slim_tgmem: true,
            tiled_gemm_staging: None,
            flash_qk_operand: None,
            tiled_gemm_direct_store: true,
            tiled_gemm_wide_weight_stage: true,
            tiled_gemm_grid2d: true,
            tiled_gemm_mm_layout: true,
            tiled_gemm_dynamic_tgmem: true,
            multi_row_unroll: true,
            multi_row_index32: true,
            coord_index32: true,
            reduction_literal: ReductionLiteral::Off,
            softmax_runtime_rows: false,
            enable_unsafe_metal_expert_sources: false,
            grouped_gemm_dequant_out: None,
            grouped_gemm_weight_tile: None,
            grouped_gemm_weight_regs: None,
            grouped_gemm_activation_source: None,
            grouped_gemm_activation_tile: None,
            grouped_gemm_mma_a: None,
            grouped_gemm_mma_b: None,
            grouped_gemm_accumulator: None,
            grouped_gemm_out_tile: None,
            operand_dtypes: OperandDtypes::new(),
            attention_schedule: AttentionSchedule::NEUTRAL,
        }
    }
}

impl EmitKnobs {
    // Matrix B loads directly from the activation tile. An explicit tile still
    // takes precedence so conflicting explicit settings fail the join check.
    fn grouped_activation_staging(&self) -> Option<FloatLayout> {
        self.grouped_gemm_activation_tile
            .or(self.grouped_gemm_mma_b)
            .or(self.tiled_gemm_staging)
    }

    /// Resolve expert-grouped GEMM formats using the lowered weight stage.
    #[must_use]
    pub fn grouped_gemm_formats(&self, weight_stage: FloatLayout) -> GroupedGemmFormats {
        let base = GroupedGemmFormats::staged_at(weight_stage);
        let activation_source = self
            .grouped_gemm_activation_source
            .unwrap_or(base.activation_source);
        let activation_tile = self.grouped_activation_staging().unwrap_or(activation_source);
        GroupedGemmFormats {
            dequant_out: self.grouped_gemm_dequant_out.unwrap_or(base.dequant_out),
            weight_tile: self.grouped_gemm_weight_tile.unwrap_or(base.weight_tile),
            weight_regs: self.grouped_gemm_weight_regs.unwrap_or(base.weight_regs),
            activation_source,
            activation_tile,
            mma_a: self.grouped_gemm_mma_a.unwrap_or(base.mma_a),
            mma_b: self.grouped_gemm_mma_b.unwrap_or(activation_tile),
            accumulator: self.grouped_gemm_accumulator.unwrap_or(base.accumulator),
            out_tile: self.grouped_gemm_out_tile.unwrap_or(base.out_tile),
        }
    }

    /// Every reason this record's `grouped_gemm_*` overrides cannot render, judged against the
    /// weight stage `grouped_gemm_dequant_out` names (the activation source when it names none),
    /// since a record alone has no weight to stage: a weight-side override that disagrees with it
    /// breaks the join, as it breaks it at emit.
    #[must_use]
    pub fn grouped_gemm_stage_faults(&self) -> Vec<(&'static str, &'static str)> {
        let stage = self
            .grouped_gemm_dequant_out
            .unwrap_or(GroupedGemmFormats::without_weight().dequant_out);
        self.grouped_gemm_formats(stage).stage_faults()
    }

    pub(super) fn grouped_gemm_formats_for(
        &self,
        input: crate::bind_plan::ContractionInput,
        weight_stage: FloatLayout,
    ) -> GroupedGemmFormats {
        let formats = self.grouped_gemm_formats(weight_stage);
        let tile = input.stage(self.grouped_activation_staging());
        let mma_b = self
            .grouped_gemm_mma_b
            .map_or(tile, |layout| input.stage(Some(layout)));
        GroupedGemmFormats {
            activation_source: input.source(),
            activation_tile: tile,
            mma_b,
            ..formats
        }
    }

    /// Set the producing-node dtype table elementwise operands are read in.
    #[must_use]
    pub fn with_operand_dtypes(mut self, value: OperandDtypes) -> Self {
        self.operand_dtypes = value;
        self
    }

    /// The dtype `node` is read in, or `fallback` for a node the plan never recorded.
    #[must_use]
    pub fn operand_dtype(&self, node: NodeId, fallback: DType) -> DType {
        operand_dtype(&self.operand_dtypes, node, fallback)
    }

    /// Set the packed rows-per-simdgroup override.
    #[must_use]
    pub fn with_packed_rows(mut self, value: Option<usize>) -> Self {
        self.packed_rows = value;
        self
    }

    /// Set the K-split ceiling.
    #[must_use]
    pub fn with_packed_k_split(mut self, value: u64) -> Self {
        self.packed_k_split = value;
        self
    }

    /// Set the rows folded per simdgroup when the K split is above 1.
    #[must_use]
    pub fn with_packed_rows_ksplit(mut self, value: usize) -> Self {
        self.packed_rows_ksplit = value;
        self
    }

    /// Set the bytes of the low code plane one lane owns.
    #[must_use]
    pub fn with_packed_lane_run_bytes(mut self, value: usize) -> Self {
        self.packed_lane_run_bytes = value;
        self
    }

    /// Set the `Q4_0` multi-row header-decode hoist.
    #[must_use]
    pub fn with_q4_0_multi_row_hoist(mut self, value: bool) -> Self {
        self.q4_0_multi_row_hoist = value;
        self
    }

    /// Set the `Q4_0` multi-row pair-lane body.
    #[must_use]
    pub fn with_q4_0_multi_row_pair_lane(mut self, value: bool) -> Self {
        self.q4_0_multi_row_pair_lane = value;
        self
    }

    /// Set the codec spellings kept off the row-blocked matvec.
    #[must_use]
    pub fn with_packed_row_disable(mut self, value: Vec<String>) -> Self {
        self.packed_row_disable = value;
        self
    }

    /// Set the formats kept off the tiled GEMM.
    #[must_use]
    pub fn with_tiled_gemm_disable(mut self, value: Vec<NumericFormat>) -> Self {
        self.tiled_gemm_disable = value;
        self
    }

    /// Set the `Q4_0` tiled GEMM admission.
    #[must_use]
    pub fn with_tiled_gemm_q4_0(mut self, value: bool) -> Self {
        self.tiled_gemm_q4_0 = value;
        self
    }

    /// Set the dense batched tiled GEMM admission.
    #[must_use]
    pub fn with_tiled_gemm_dense(mut self, value: bool) -> Self {
        self.tiled_gemm_dense = value;
        self
    }

    /// Set the vectorized activation-tile load.
    #[must_use]
    pub fn with_tiled_gemm_wide_act_load(mut self, value: bool) -> Self {
        self.tiled_gemm_wide_act_load = value;
        self
    }

    /// Set the aliased epilogue staging.
    #[must_use]
    pub fn with_tiled_gemm_slim_tgmem(mut self, value: bool) -> Self {
        self.tiled_gemm_slim_tgmem = value;
        self
    }

    /// Set the activation staging layout; `None` keeps binary32.
    #[must_use]
    pub fn with_tiled_gemm_staging(mut self, value: Option<FloatLayout>) -> Self {
        self.tiled_gemm_staging = value;
        self
    }

    /// Set the flash attention QK operand layout; `None` follows the K cache's storage layout.
    #[must_use]
    pub fn with_flash_qk_operand(mut self, value: Option<FloatLayout>) -> Self {
        self.flash_qk_operand = value;
        self
    }

    /// Set the attention row schedule `executes_for` states to `lower`.
    #[must_use]
    pub fn with_attention_schedule(mut self, value: AttentionSchedule) -> Self {
        self.attention_schedule = value;
        self
    }

    /// Set the direct device store of interior output tiles.
    #[must_use]
    pub fn with_tiled_gemm_direct_store(mut self, value: bool) -> Self {
        self.tiled_gemm_direct_store = value;
        self
    }

    /// Set the wide cooperative weight staging.
    #[must_use]
    pub fn with_tiled_gemm_wide_weight_stage(mut self, value: bool) -> Self {
        self.tiled_gemm_wide_weight_stage = value;
        self
    }

    /// Set the 2D tiled GEMM grid.
    #[must_use]
    pub fn with_tiled_gemm_grid2d(mut self, value: bool) -> Self {
        self.tiled_gemm_grid2d = value;
        self
    }

    /// Set the multiply tile layout.
    #[must_use]
    pub fn with_tiled_gemm_mm_layout(mut self, value: bool) -> Self {
        self.tiled_gemm_mm_layout = value;
        self
    }

    /// Set the dispatch-sized threadgroup memory.
    #[must_use]
    pub fn with_tiled_gemm_dynamic_tgmem(mut self, value: bool) -> Self {
        self.tiled_gemm_dynamic_tgmem = value;
        self
    }

    /// Set the multi-row literal-index unroll.
    #[must_use]
    pub fn with_multi_row_unroll(mut self, value: bool) -> Self {
        self.multi_row_unroll = value;
        self
    }

    /// Set the multi-row `uint` index narrowing.
    #[must_use]
    pub fn with_multi_row_index32(mut self, value: bool) -> Self {
        self.multi_row_index32 = value;
        self
    }

    /// Set the coordinate `uint` index narrowing.
    #[must_use]
    pub fn with_coord_index32(mut self, value: bool) -> Self {
        self.coord_index32 = value;
        self
    }

    /// Set which ops bake their reduction length.
    #[must_use]
    pub fn with_reduction_literal(mut self, value: ReductionLiteral) -> Self {
        self.reduction_literal = value;
        self
    }

    /// Set the runtime softmax row bound.
    #[must_use]
    pub fn with_softmax_runtime_rows(mut self, value: bool) -> Self {
        self.softmax_runtime_rows = value;
        self
    }

    /// Set the unsafe expert-source escape knob.
    #[must_use]
    pub fn with_enable_unsafe_metal_expert_sources(mut self, value: bool) -> Self {
        self.enable_unsafe_metal_expert_sources = value;
        self
    }

    /// Set the expert-grouped GEMM `dequant_out` stage layout.
    #[must_use]
    pub fn with_grouped_gemm_dequant_out(mut self, value: Option<FloatLayout>) -> Self {
        self.grouped_gemm_dequant_out = value;
        self
    }

    /// Set the expert-grouped GEMM `weight_tile` stage layout.
    #[must_use]
    pub fn with_grouped_gemm_weight_tile(mut self, value: Option<FloatLayout>) -> Self {
        self.grouped_gemm_weight_tile = value;
        self
    }

    /// Set the expert-grouped GEMM `weight_regs` stage layout.
    #[must_use]
    pub fn with_grouped_gemm_weight_regs(mut self, value: Option<FloatLayout>) -> Self {
        self.grouped_gemm_weight_regs = value;
        self
    }

    /// Set the expert-grouped GEMM `activation_source` stage layout.
    #[must_use]
    pub fn with_grouped_gemm_activation_source(mut self, value: Option<FloatLayout>) -> Self {
        self.grouped_gemm_activation_source = value;
        self
    }

    /// Set the expert-grouped GEMM `activation_tile` stage layout.
    #[must_use]
    pub fn with_grouped_gemm_activation_tile(mut self, value: Option<FloatLayout>) -> Self {
        self.grouped_gemm_activation_tile = value;
        self
    }

    /// Set the expert-grouped GEMM `mma_a` stage layout.
    #[must_use]
    pub fn with_grouped_gemm_mma_a(mut self, value: Option<FloatLayout>) -> Self {
        self.grouped_gemm_mma_a = value;
        self
    }

    /// Set the expert-grouped GEMM `mma_b` stage layout.
    #[must_use]
    pub fn with_grouped_gemm_mma_b(mut self, value: Option<FloatLayout>) -> Self {
        self.grouped_gemm_mma_b = value;
        self
    }

    /// Set the expert-grouped GEMM `accumulator` stage layout.
    #[must_use]
    pub fn with_grouped_gemm_accumulator(mut self, value: Option<FloatLayout>) -> Self {
        self.grouped_gemm_accumulator = value;
        self
    }

    /// Set the expert-grouped GEMM `out_tile` stage layout.
    #[must_use]
    pub fn with_grouped_gemm_out_tile(mut self, value: Option<FloatLayout>) -> Self {
        self.grouped_gemm_out_tile = value;
        self
    }

    /// Read every `PROXIMA_*` switch from the process environment once, with the lenient rules
    /// the per-call reads used: a value that does not parse keeps the default, it never errors.
    ///
    /// `std` only; the alloc tier consumes explicit values. The same parse functions back the
    /// `conflaguration::Settings` derive, so [`crate::config::RuntimeConfig`] resolves identically.
    #[cfg(feature = "std")]
    #[must_use]
    pub fn from_env() -> Self {
        let base = Self::default();
        Self {
            packed_rows: read_env("PROXIMA_PACKED_ROWS", parse_packed_rows, base.packed_rows),
            packed_k_split: read_env(
                "PROXIMA_PACKED_K_SPLIT",
                parse_packed_k_split,
                base.packed_k_split,
            ),
            packed_rows_ksplit: read_env(
                "PROXIMA_PACKED_ROWS_KSPLIT",
                parse_packed_rows_ksplit,
                base.packed_rows_ksplit,
            ),
            packed_lane_run_bytes: read_env(
                "PROXIMA_PACKED_LANE_RUN_BYTES",
                parse_packed_lane_run_bytes,
                base.packed_lane_run_bytes,
            ),
            q4_0_multi_row_hoist: read_env(
                "PROXIMA_Q4_0_MULTI_ROW_HOIST",
                parse_off_unless_one,
                base.q4_0_multi_row_hoist,
            ),
            q4_0_multi_row_pair_lane: read_env(
                "PROXIMA_Q4_0_MULTI_ROW_PAIR_LANE",
                parse_on_unless_zero,
                base.q4_0_multi_row_pair_lane,
            ),
            packed_row_disable: read_env(
                "PROXIMA_PACKED_ROW_DISABLE",
                parse_codec_list,
                base.packed_row_disable,
            ),
            tiled_gemm_disable: read_env(
                "PROXIMA_TILED_GEMM_DISABLE",
                parse_tiled_gemm_disable,
                base.tiled_gemm_disable,
            ),
            tiled_gemm_q4_0: read_env(
                "PROXIMA_TILED_GEMM_Q4_0",
                parse_on_unless_zero,
                base.tiled_gemm_q4_0,
            ),
            tiled_gemm_affine: read_env(
                "PROXIMA_TILED_GEMM_AFFINE",
                parse_off_unless_one,
                base.tiled_gemm_affine,
            ),
            tiled_gemm_dense: read_env(
                "PROXIMA_TILED_GEMM_DENSE",
                parse_on_unless_zero,
                base.tiled_gemm_dense,
            ),
            tiled_gemm_wide_act_load: read_env(
                "PROXIMA_TILED_GEMM_WIDE_ACT_LOAD",
                parse_on_unless_zero,
                base.tiled_gemm_wide_act_load,
            ),
            tiled_gemm_slim_tgmem: read_env(
                "PROXIMA_TILED_GEMM_SLIM_TGMEM",
                parse_on_unless_zero,
                base.tiled_gemm_slim_tgmem,
            ),
            tiled_gemm_staging: read_env(
                "PROXIMA_TILED_GEMM_STAGING",
                parse_staging_layout,
                base.tiled_gemm_staging,
            ),
            flash_qk_operand: read_env(
                "PROXIMA_FLASH_QK_OPERAND",
                parse_staging_layout,
                base.flash_qk_operand,
            ),
            tiled_gemm_direct_store: read_env(
                "PROXIMA_TILED_GEMM_DIRECT_STORE",
                parse_on_unless_zero,
                base.tiled_gemm_direct_store,
            ),
            tiled_gemm_wide_weight_stage: read_env(
                "PROXIMA_TILED_GEMM_WIDE_WEIGHT_STAGE",
                parse_on_unless_zero,
                base.tiled_gemm_wide_weight_stage,
            ),
            tiled_gemm_grid2d: read_env(
                "PROXIMA_TILED_GEMM_GRID2D",
                parse_on_unless_zero,
                base.tiled_gemm_grid2d,
            ),
            tiled_gemm_mm_layout: read_env(
                "PROXIMA_TILED_GEMM_MM_LAYOUT",
                parse_on_unless_zero,
                base.tiled_gemm_mm_layout,
            ),
            tiled_gemm_dynamic_tgmem: read_env(
                "PROXIMA_TILED_GEMM_DYNAMIC_TGMEM",
                parse_on_unless_zero,
                base.tiled_gemm_dynamic_tgmem,
            ),
            multi_row_unroll: read_env(
                "PROXIMA_MULTI_ROW_UNROLL",
                parse_on_unless_zero,
                base.multi_row_unroll,
            ),
            multi_row_index32: read_env(
                "PROXIMA_MULTI_ROW_INDEX32",
                parse_on_unless_zero,
                base.multi_row_index32,
            ),
            coord_index32: read_env(
                "PROXIMA_COORD_INDEX32",
                parse_on_unless_zero,
                base.coord_index32,
            ),
            reduction_literal: read_env(
                "PROXIMA_REDUCTION_LITERAL",
                parse_reduction_literal,
                base.reduction_literal,
            ),
            softmax_runtime_rows: read_env(
                "PROXIMA_SOFTMAX_RUNTIME_ROWS",
                parse_off_unless_one,
                base.softmax_runtime_rows,
            ),
            // var_os, not var: the original read counts a non-unicode value as present
            enable_unsafe_metal_expert_sources: std::env::var_os(
                "PROXIMA_ENABLE_UNSAFE_METAL_EXPERT_SOURCES",
            )
            .is_some(),
            grouped_gemm_dequant_out: read_env(
                "PROXIMA_GROUPED_GEMM_DEQUANT_OUT",
                parse_stage_layout,
                base.grouped_gemm_dequant_out,
            ),
            grouped_gemm_weight_tile: read_env(
                "PROXIMA_GROUPED_GEMM_WEIGHT_TILE",
                parse_stage_layout,
                base.grouped_gemm_weight_tile,
            ),
            grouped_gemm_weight_regs: read_env(
                "PROXIMA_GROUPED_GEMM_WEIGHT_REGS",
                parse_stage_layout,
                base.grouped_gemm_weight_regs,
            ),
            grouped_gemm_activation_source: read_env(
                "PROXIMA_GROUPED_GEMM_ACTIVATION_SOURCE",
                parse_stage_layout,
                base.grouped_gemm_activation_source,
            ),
            grouped_gemm_activation_tile: read_env(
                "PROXIMA_GROUPED_GEMM_ACTIVATION_TILE",
                parse_stage_layout,
                base.grouped_gemm_activation_tile,
            ),
            grouped_gemm_mma_a: read_env(
                "PROXIMA_GROUPED_GEMM_MMA_A",
                parse_stage_layout,
                base.grouped_gemm_mma_a,
            ),
            grouped_gemm_mma_b: read_env(
                "PROXIMA_GROUPED_GEMM_MMA_B",
                parse_stage_layout,
                base.grouped_gemm_mma_b,
            ),
            grouped_gemm_accumulator: read_env(
                "PROXIMA_GROUPED_GEMM_ACCUMULATOR",
                parse_stage_layout,
                base.grouped_gemm_accumulator,
            ),
            grouped_gemm_out_tile: read_env(
                "PROXIMA_GROUPED_GEMM_OUT_TILE",
                parse_stage_layout,
                base.grouped_gemm_out_tile,
            ),
            operand_dtypes: base.operand_dtypes,
            attention_schedule: base.attention_schedule,
        }
    }
}

#[cfg(feature = "std")]
fn read_env<T>(name: &str, parse: fn(&str) -> Result<T, Infallible>, fallback: T) -> T {
    std::env::var(name).ok().map_or(fallback, |raw| {
        parse(&raw).unwrap_or_else(|never| match never {})
    })
}

#[cfg(feature = "std")]
fn parse_on_unless_zero(raw: &str) -> Result<bool, Infallible> {
    Ok(raw.trim() != "0")
}

#[cfg(feature = "std")]
fn parse_off_unless_one(raw: &str) -> Result<bool, Infallible> {
    Ok(raw.trim() == "1")
}

#[cfg(feature = "std")]
fn parse_presence(_raw: &str) -> Result<bool, Infallible> {
    Ok(true)
}

#[cfg(feature = "std")]
fn parse_packed_rows(raw: &str) -> Result<Option<usize>, Infallible> {
    Ok((raw.trim() == "8").then_some(8))
}

#[cfg(feature = "std")]
fn geometry_count(raw: &str) -> Option<usize> {
    raw.trim()
        .parse::<usize>()
        .ok()
        .filter(|count| (1..=crate::backend::ProjectionTuning::MAX_SPLIT).contains(count))
}

#[cfg(feature = "std")]
fn parse_packed_k_split(raw: &str) -> Result<u64, Infallible> {
    Ok(geometry_count(raw).map_or(crate::sized::PACKED_ROW_KSPLIT_MAX, |split| split as u64))
}

#[cfg(feature = "std")]
fn parse_packed_rows_ksplit(raw: &str) -> Result<usize, Infallible> {
    Ok(geometry_count(raw).unwrap_or(crate::sized::PACKED_ROW_KSPLIT_ROWS))
}

#[cfg(feature = "std")]
fn parse_packed_lane_run_bytes(raw: &str) -> Result<usize, Infallible> {
    Ok(raw
        .trim()
        .parse::<usize>()
        .ok()
        .filter(|bytes| {
            *bytes == 0
                || (bytes.is_power_of_two()
                    && *bytes <= crate::backend::ProjectionTuning::MAX_LANE_BYTES)
        })
        .unwrap_or(crate::sized::PACKED_ROW_LANE_RUN_BYTES))
}

#[cfg(feature = "std")]
fn parse_codec_list(raw: &str) -> Result<Vec<String>, Infallible> {
    Ok(raw
        .split(',')
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .map(String::from)
        .collect())
}

#[cfg(feature = "std")]
fn parse_tiled_gemm_disable(raw: &str) -> Result<Vec<NumericFormat>, Infallible> {
    Ok(raw
        .split(',')
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .filter_map(|name| {
            NumericFormat::ALL
                .iter()
                .copied()
                .find(|format| super::codec_cache_key(*format) == name)
        })
        .collect())
}

#[cfg(feature = "std")]
fn parse_staging_layout(raw: &str) -> Result<Option<FloatLayout>, Infallible> {
    Ok(FloatLayout::from_name(raw.trim())
        .filter(|layout| super::layout_render::hardware_type(layout).is_some()))
}

#[cfg(feature = "std")]
fn parse_stage_layout(raw: &str) -> Result<Option<FloatLayout>, Infallible> {
    Ok(FloatLayout::from_name(raw.trim()))
}

#[cfg(feature = "std")]
fn parse_reduction_literal(raw: &str) -> Result<ReductionLiteral, Infallible> {
    Ok(match raw.trim() {
        "1" => ReductionLiteral::All,
        "decode" => ReductionLiteral::DecodeOnly,
        _ => ReductionLiteral::Off,
    })
}

/// A record with every field moved off its default: the fixture the parity tests and the
/// emit-independence tests (`msl/tests.rs`) share.
#[cfg(test)]
pub(crate) fn every_knob_moved_by_the_builder() -> EmitKnobs {
    let staging = FloatLayout::from_name("float16");
    assert!(staging.is_some(), "float16 is a named layout");
    EmitKnobs::default()
        .with_packed_rows(Some(8))
        .with_packed_k_split(2)
        .with_packed_rows_ksplit(3)
        .with_packed_lane_run_bytes(16)
        .with_q4_0_multi_row_hoist(true)
        .with_q4_0_multi_row_pair_lane(false)
        .with_packed_row_disable(alloc::vec![String::from("q4_0"), String::from("q8_0")])
        .with_tiled_gemm_disable(alloc::vec![NumericFormat::Block(BlockLayout::Q4_K)])
        .with_tiled_gemm_q4_0(false)
        .with_tiled_gemm_dense(false)
        .with_tiled_gemm_wide_act_load(false)
        .with_tiled_gemm_slim_tgmem(false)
        .with_tiled_gemm_staging(staging)
        .with_flash_qk_operand(FloatLayout::from_name("float32"))
        .with_tiled_gemm_direct_store(false)
        .with_tiled_gemm_wide_weight_stage(false)
        .with_tiled_gemm_grid2d(false)
        .with_tiled_gemm_mm_layout(false)
        .with_tiled_gemm_dynamic_tgmem(false)
        .with_multi_row_unroll(false)
        .with_multi_row_index32(false)
        .with_coord_index32(false)
        .with_reduction_literal(ReductionLiteral::DecodeOnly)
        .with_softmax_runtime_rows(true)
        .with_enable_unsafe_metal_expert_sources(true)
        .with_grouped_gemm_activation_source(FloatLayout::from_name("float16"))
        .with_grouped_gemm_activation_tile(FloatLayout::from_name("bfloat16"))
        .with_grouped_gemm_mma_b(FloatLayout::from_name("bfloat16"))
        .with_grouped_gemm_accumulator(FloatLayout::from_name("float16"))
        .with_grouped_gemm_out_tile(FloatLayout::from_name("float16"))
}

#[cfg(all(test, feature = "std"))]
mod tests {
    #[cfg(feature = "metal-reduction-literal")]
    use core::fmt::Debug;

    use super::super::*;
    use super::FloatLayout;
    use super::{EmitKnobs, ReductionLiteral, every_knob_moved_by_the_builder};
    use crate::config::RuntimeConfig;
    use crate::lowering::packed_rows_for;

    #[test]
    fn grouped_operand_only_overrides_implicit_activation_staging() {
        use proxima_numeric::float_layout::HARDWARE;

        let stages = || HARDWARE.into_iter().filter(|layout| {
            layout_render::hardware_stage_type(layout).is_some()
        });
        assert!(stages().count() > 1);
        for (dense, routed) in stages().flat_map(|a| {
            stages().filter(move |b| *b != a).map(move |b| (Some(a), Some(b)))
        }) {
            let mut knobs = EmitKnobs::default().with_tiled_gemm_staging(dense);
            assert_eq!(knobs.grouped_activation_staging(), dense);
            knobs.grouped_gemm_mma_b = routed;
            assert_eq!(knobs.grouped_activation_staging(), routed);
            assert_eq!(knobs.tiled_gemm_staging, dense);
            assert!(knobs.grouped_gemm_stage_faults().is_empty());
            knobs.grouped_gemm_activation_tile = dense;
            assert!(!knobs.grouped_gemm_stage_faults().is_empty());
        }
    }

    const ENV_NAMES: [&str; 34] = [
        "PROXIMA_PACKED_ROWS",
        "PROXIMA_PACKED_K_SPLIT",
        "PROXIMA_PACKED_ROWS_KSPLIT",
        "PROXIMA_PACKED_LANE_RUN_BYTES",
        "PROXIMA_Q4_0_MULTI_ROW_HOIST",
        "PROXIMA_Q4_0_MULTI_ROW_PAIR_LANE",
        "PROXIMA_PACKED_ROW_DISABLE",
        "PROXIMA_TILED_GEMM_DISABLE",
        "PROXIMA_TILED_GEMM_Q4_0",
        "PROXIMA_TILED_GEMM_DENSE",
        "PROXIMA_TILED_GEMM_WIDE_ACT_LOAD",
        "PROXIMA_TILED_GEMM_SLIM_TGMEM",
        "PROXIMA_TILED_GEMM_STAGING",
        "PROXIMA_FLASH_QK_OPERAND",
        "PROXIMA_TILED_GEMM_DIRECT_STORE",
        "PROXIMA_TILED_GEMM_WIDE_WEIGHT_STAGE",
        "PROXIMA_TILED_GEMM_GRID2D",
        "PROXIMA_TILED_GEMM_MM_LAYOUT",
        "PROXIMA_TILED_GEMM_DYNAMIC_TGMEM",
        "PROXIMA_MULTI_ROW_UNROLL",
        "PROXIMA_MULTI_ROW_INDEX32",
        "PROXIMA_COORD_INDEX32",
        "PROXIMA_REDUCTION_LITERAL",
        "PROXIMA_SOFTMAX_RUNTIME_ROWS",
        "PROXIMA_ENABLE_UNSAFE_METAL_EXPERT_SOURCES",
        "PROXIMA_GROUPED_GEMM_DEQUANT_OUT",
        "PROXIMA_GROUPED_GEMM_WEIGHT_TILE",
        "PROXIMA_GROUPED_GEMM_WEIGHT_REGS",
        "PROXIMA_GROUPED_GEMM_ACTIVATION_SOURCE",
        "PROXIMA_GROUPED_GEMM_ACTIVATION_TILE",
        "PROXIMA_GROUPED_GEMM_MMA_A",
        "PROXIMA_GROUPED_GEMM_MMA_B",
        "PROXIMA_GROUPED_GEMM_ACCUMULATOR",
        "PROXIMA_GROUPED_GEMM_OUT_TILE",
    ];

    #[cfg(feature = "metal-reduction-literal")]
    const COMMON_VALUES: [&str; 4] = ["0", "1", " 1 ", "garbage"];

    const CODECS: [Codec; 5] = [
        Codec::Q4_0,
        Codec::Q4K,
        Codec::Q6K,
        Codec::Q8_0,
        Codec::Float16,
    ];

    fn with_only<T>(name: &str, value: Option<&str>, body: impl FnOnce() -> T) -> T {
        let variables: Vec<(&str, Option<&str>)> = ENV_NAMES
            .iter()
            .map(|candidate| (*candidate, if *candidate == name { value } else { None }))
            .collect();
        temp_env::with_vars(variables, body)
    }

    fn with_all_unset<T>(body: impl FnOnce() -> T) -> T {
        let variables: Vec<(&str, Option<&str>)> =
            ENV_NAMES.iter().map(|name| (*name, None)).collect();
        temp_env::with_vars(variables, body)
    }

    #[cfg(feature = "metal-reduction-literal")]
    fn assert_parity<T: Debug + PartialEq>(
        name: &str,
        extra_values: &[&str],
        from_knobs: fn(&EmitKnobs) -> T,
        current_read: fn() -> T,
    ) {
        let values = core::iter::once(None)
            .chain(
                COMMON_VALUES
                    .iter()
                    .chain(extra_values)
                    .map(|value| Some(*value)),
            )
            .collect::<Vec<_>>();
        assert!(values.len() >= 5, "{name}: the value table shrank");
        for value in values {
            let (from_env, current) = with_only(name, value, || {
                (from_knobs(&EmitKnobs::from_env()), current_read())
            });
            assert_eq!(
                from_env, current,
                "{name}={value:?}: from_env disagrees with the current read function"
            );
        }
    }

    #[test]
    fn defaults_equal_the_sized_constants() {
        let knobs = EmitKnobs::default();

        assert_eq!(knobs.packed_k_split, crate::sized::PACKED_ROW_KSPLIT_MAX);
        assert_eq!(
            knobs.packed_rows_ksplit,
            crate::sized::PACKED_ROW_KSPLIT_ROWS
        );
        assert_eq!(
            knobs.packed_lane_run_bytes,
            crate::sized::PACKED_ROW_LANE_RUN_BYTES
        );
        assert_eq!(knobs, with_all_unset(EmitKnobs::from_env));
    }

    #[test]
    fn packed_rows_is_eight_only_when_the_variable_trims_to_eight() {
        let cases: [(Option<&str>, Option<usize>); 6] = [
            (None, None),
            (Some("8"), Some(8)),
            (Some(" 8 "), Some(8)),
            (Some("80"), None),
            (Some("4"), None),
            (Some(""), None),
        ];
        for (value, expected) in cases {
            let knobs = with_only("PROXIMA_PACKED_ROWS", value, EmitKnobs::from_env);
            assert_eq!(knobs.packed_rows, expected, "PROXIMA_PACKED_ROWS={value:?}");
            let executes = executes_for(&knobs);
            let rows = packed_rows_for(&Codec::Q4_0, &executes);
            let expected_rows = u32::try_from(expected.unwrap_or(PACKED_ROWS_PER_GROUP)).ok();
            assert_eq!(rows, expected_rows, "PROXIMA_PACKED_ROWS={value:?}");
            assert_eq!(
                packed_rows_for(&Codec::Q6K, &executes),
                u32::try_from(crate::sized::PACKED_ROWS_PER_GROUP_Q6K).ok(),
                "the override never moves Q6_K"
            );
        }
    }

    #[test]
    fn packed_k_split_takes_one_through_eight_else_the_sized_default() {
        let sized = crate::sized::PACKED_ROW_KSPLIT_MAX;
        let cases: [(Option<&str>, u64); 8] = [
            (None, sized),
            (Some("2"), 2),
            (Some(" 8 "), 8),
            (Some("1"), 1),
            (Some("9"), sized),
            (Some("0"), sized),
            (Some("-1"), sized),
            (Some(""), sized),
        ];
        for (value, expected) in cases {
            let knobs = with_only("PROXIMA_PACKED_K_SPLIT", value, EmitKnobs::from_env);
            assert_eq!(
                knobs.packed_k_split, expected,
                "PROXIMA_PACKED_K_SPLIT={value:?}"
            );
        }
    }

    #[test]
    fn packed_rows_ksplit_takes_one_through_eight_else_the_sized_default() {
        let sized = crate::sized::PACKED_ROW_KSPLIT_ROWS;
        let cases: [(Option<&str>, usize); 8] = [
            (None, sized),
            (Some("2"), 2),
            (Some(" 8 "), 8),
            (Some("1"), 1),
            (Some("9"), sized),
            (Some("0"), sized),
            (Some("-1"), sized),
            (Some(""), sized),
        ];
        for (value, expected) in cases {
            let knobs = with_only("PROXIMA_PACKED_ROWS_KSPLIT", value, EmitKnobs::from_env);
            assert_eq!(
                knobs.packed_rows_ksplit, expected,
                "PROXIMA_PACKED_ROWS_KSPLIT={value:?}"
            );
        }
    }

    #[test]
    fn packed_lane_run_bytes_takes_zero_or_a_power_of_two_to_thirty_two_else_the_sized_default() {
        let sized = crate::sized::PACKED_ROW_LANE_RUN_BYTES;
        let cases: [(Option<&str>, usize); 10] = [
            (None, sized),
            (Some("8"), 8),
            (Some(" 16 "), 16),
            (Some("32"), 32),
            (Some("0"), 0),
            (Some("3"), sized),
            (Some("64"), sized),
            (Some("-1"), sized),
            (Some("eight"), sized),
            (Some(""), sized),
        ];
        for (value, expected) in cases {
            let knobs = with_only("PROXIMA_PACKED_LANE_RUN_BYTES", value, EmitKnobs::from_env);
            assert_eq!(
                knobs.packed_lane_run_bytes, expected,
                "PROXIMA_PACKED_LANE_RUN_BYTES={value:?}"
            );
        }
    }

    #[test]
    fn packed_row_disable_names_exactly_the_listed_codecs() {
        let cases: [(&str, &[&str]); 6] = [
            ("q4_0", &["q4_0"]),
            (" q4_0 , q8_0 ", &["q4_0", "q8_0"]),
            ("q4_0,,", &["q4_0"]),
            ("Q4_0", &[]),
            ("q4k,q6k", &["q4k", "q6k"]),
            ("", &[]),
        ];
        for (value, listed) in cases {
            let knobs = with_only(
                "PROXIMA_PACKED_ROW_DISABLE",
                Some(value),
                EmitKnobs::from_env,
            );
            let disabled: Vec<bool> = CODECS
                .iter()
                .map(|codec| packed_row_codec_disabled(&knobs, *codec))
                .collect();
            let expected: Vec<bool> = CODECS
                .iter()
                .map(|codec| listed.contains(&codec_cache_key(*codec).as_ref()))
                .collect();
            assert_eq!(disabled, expected, "PROXIMA_PACKED_ROW_DISABLE={value:?}");
        }
    }

    #[test]
    fn an_empty_value_still_enables_the_unsafe_expert_sources() {
        let knobs = with_only(
            "PROXIMA_ENABLE_UNSAFE_METAL_EXPERT_SOURCES",
            Some(""),
            EmitKnobs::from_env,
        );

        assert!(knobs.enable_unsafe_metal_expert_sources);
        assert!(!with_all_unset(EmitKnobs::from_env).enable_unsafe_metal_expert_sources);
    }

    #[cfg(feature = "metal-tiled-gemm")]
    #[test]
    fn tiled_gemm_disable_names_exactly_the_listed_codecs() {
        let cases: [(&str, &[&str]); 7] = [
            ("q4_0", &["q4_0"]),
            (" q4k , q6k ", &["q4k", "q6k"]),
            ("q4k,,", &["q4k"]),
            ("Q4K", &[]),
            ("f16", &["f16"]),
            ("", &[]),
            ("not_a_codec", &[]),
        ];
        for (value, listed) in cases {
            let knobs = with_only(
                "PROXIMA_TILED_GEMM_DISABLE",
                Some(value),
                EmitKnobs::from_env,
            );
            let expected: Vec<Codec> = CODECS
                .iter()
                .copied()
                .filter(|codec| listed.contains(&codec_cache_key(*codec).as_ref()))
                .collect();
            assert_eq!(
                knobs.tiled_gemm_disable, expected,
                "PROXIMA_TILED_GEMM_DISABLE={value:?}"
            );
        }
    }

    #[cfg(feature = "metal-tiled-gemm")]
    #[test]
    fn tiled_gemm_staging_names_a_hardware_layout() {
        let float16 = FloatLayout::from_name("float16");
        let bfloat16 = FloatLayout::from_name("bfloat16");
        assert!(
            float16.is_some() && bfloat16.is_some() && float16 != bfloat16,
            "the layout names this table relies on"
        );
        let cases: [(Option<&str>, Option<FloatLayout>); 8] = [
            (None, None),
            (Some("float32"), Some(FloatLayout::BF32)),
            (Some("float16"), float16),
            (Some("bfloat16"), bfloat16),
            (Some(" float16 "), float16),
            (Some("Float16"), None),
            (Some("garbage"), None),
            (Some(""), None),
        ];
        for (value, expected) in cases {
            let knobs = with_only("PROXIMA_TILED_GEMM_STAGING", value, EmitKnobs::from_env);
            assert_eq!(
                knobs.tiled_gemm_staging, expected,
                "PROXIMA_TILED_GEMM_STAGING={value:?}"
            );
        }
    }

    #[cfg(feature = "metal-reduction-literal")]
    #[test]
    fn reduction_literal_matches_the_current_read_functions() {
        assert_parity(
            "PROXIMA_REDUCTION_LITERAL",
            &["decode", " decode ", "Decode", ""],
            |knobs| {
                (
                    knobs.reduction_literal != ReductionLiteral::Off,
                    knobs.reduction_literal == ReductionLiteral::DecodeOnly,
                )
            },
            || {
                (
                    reduction_literal_override(),
                    reduction_literal_decode_only(),
                )
            },
        );
    }

    #[test]
    fn reduction_literal_reads_one_decode_and_nothing_else() {
        let cases = [
            (None, ReductionLiteral::Off),
            (Some("0"), ReductionLiteral::Off),
            (Some("1"), ReductionLiteral::All),
            (Some(" 1 "), ReductionLiteral::All),
            (Some("decode"), ReductionLiteral::DecodeOnly),
            (Some(" decode "), ReductionLiteral::DecodeOnly),
            (Some("garbage"), ReductionLiteral::Off),
        ];

        for (value, expected) in cases {
            let knobs = with_only("PROXIMA_REDUCTION_LITERAL", value, EmitKnobs::from_env);
            assert_eq!(
                knobs.reduction_literal, expected,
                "PROXIMA_REDUCTION_LITERAL={value:?}"
            );
        }
    }

    #[test]
    fn every_boolean_switch_follows_its_named_rule() {
        type Field = fn(&EmitKnobs) -> bool;
        let on_unless_zero: [(&str, Field); 13] = [
            ("PROXIMA_Q4_0_MULTI_ROW_PAIR_LANE", |knobs| {
                knobs.q4_0_multi_row_pair_lane
            }),
            ("PROXIMA_TILED_GEMM_Q4_0", |knobs| knobs.tiled_gemm_q4_0),
            ("PROXIMA_TILED_GEMM_DENSE", |knobs| knobs.tiled_gemm_dense),
            ("PROXIMA_TILED_GEMM_WIDE_ACT_LOAD", |knobs| {
                knobs.tiled_gemm_wide_act_load
            }),
            ("PROXIMA_TILED_GEMM_SLIM_TGMEM", |knobs| {
                knobs.tiled_gemm_slim_tgmem
            }),
            ("PROXIMA_TILED_GEMM_DIRECT_STORE", |knobs| {
                knobs.tiled_gemm_direct_store
            }),
            ("PROXIMA_TILED_GEMM_WIDE_WEIGHT_STAGE", |knobs| {
                knobs.tiled_gemm_wide_weight_stage
            }),
            ("PROXIMA_TILED_GEMM_GRID2D", |knobs| knobs.tiled_gemm_grid2d),
            ("PROXIMA_TILED_GEMM_MM_LAYOUT", |knobs| {
                knobs.tiled_gemm_mm_layout
            }),
            ("PROXIMA_TILED_GEMM_DYNAMIC_TGMEM", |knobs| {
                knobs.tiled_gemm_dynamic_tgmem
            }),
            ("PROXIMA_MULTI_ROW_UNROLL", |knobs| knobs.multi_row_unroll),
            ("PROXIMA_MULTI_ROW_INDEX32", |knobs| knobs.multi_row_index32),
            ("PROXIMA_COORD_INDEX32", |knobs| knobs.coord_index32),
        ];
        let off_unless_one: [(&str, Field); 2] = [
            ("PROXIMA_Q4_0_MULTI_ROW_HOIST", |knobs| {
                knobs.q4_0_multi_row_hoist
            }),
            ("PROXIMA_SOFTMAX_RUNTIME_ROWS", |knobs| {
                knobs.softmax_runtime_rows
            }),
        ];
        let expectations = [
            (None, true),
            (Some("0"), false),
            (Some("1"), true),
            (Some(" 1 "), true),
            (Some(" 0 "), false),
            (Some("garbage"), true),
            (Some(""), true),
        ];

        for (name, field) in on_unless_zero {
            for (value, expected) in expectations {
                assert_eq!(
                    field(&with_only(name, value, EmitKnobs::from_env)),
                    expected,
                    "{name}={value:?}"
                );
            }
        }
        for (name, field) in off_unless_one {
            for (value, _) in expectations {
                let expected = value.is_some_and(|text| text.trim() == "1");
                assert_eq!(
                    field(&with_only(name, value, EmitKnobs::from_env)),
                    expected,
                    "{name}={value:?}"
                );
            }
        }
    }

    fn every_knob_moved_by_the_environment() -> Vec<(&'static str, Option<&'static str>)> {
        vec![
            ("PROXIMA_PACKED_ROWS", Some("8")),
            ("PROXIMA_PACKED_K_SPLIT", Some("2")),
            ("PROXIMA_PACKED_ROWS_KSPLIT", Some("3")),
            ("PROXIMA_PACKED_LANE_RUN_BYTES", Some("16")),
            ("PROXIMA_Q4_0_MULTI_ROW_HOIST", Some("1")),
            ("PROXIMA_Q4_0_MULTI_ROW_PAIR_LANE", Some("0")),
            ("PROXIMA_PACKED_ROW_DISABLE", Some("q4_0, q8_0")),
            ("PROXIMA_TILED_GEMM_DISABLE", Some("q4k")),
            ("PROXIMA_TILED_GEMM_Q4_0", Some("0")),
            ("PROXIMA_TILED_GEMM_DENSE", Some("0")),
            ("PROXIMA_TILED_GEMM_WIDE_ACT_LOAD", Some("0")),
            ("PROXIMA_TILED_GEMM_SLIM_TGMEM", Some("0")),
            ("PROXIMA_TILED_GEMM_STAGING", Some("float16")),
            ("PROXIMA_FLASH_QK_OPERAND", Some("float32")),
            ("PROXIMA_TILED_GEMM_DIRECT_STORE", Some("0")),
            ("PROXIMA_TILED_GEMM_WIDE_WEIGHT_STAGE", Some("0")),
            ("PROXIMA_TILED_GEMM_GRID2D", Some("0")),
            ("PROXIMA_TILED_GEMM_MM_LAYOUT", Some("0")),
            ("PROXIMA_TILED_GEMM_DYNAMIC_TGMEM", Some("0")),
            ("PROXIMA_MULTI_ROW_UNROLL", Some("0")),
            ("PROXIMA_MULTI_ROW_INDEX32", Some("0")),
            ("PROXIMA_COORD_INDEX32", Some("0")),
            ("PROXIMA_REDUCTION_LITERAL", Some("decode")),
            ("PROXIMA_SOFTMAX_RUNTIME_ROWS", Some("1")),
            ("PROXIMA_ENABLE_UNSAFE_METAL_EXPERT_SOURCES", Some("")),
            ("PROXIMA_GROUPED_GEMM_ACTIVATION_SOURCE", Some("float16")),
            ("PROXIMA_GROUPED_GEMM_ACTIVATION_TILE", Some("bfloat16")),
            ("PROXIMA_GROUPED_GEMM_MMA_B", Some("bfloat16")),
            ("PROXIMA_GROUPED_GEMM_ACCUMULATOR", Some("float16")),
            ("PROXIMA_GROUPED_GEMM_OUT_TILE", Some("float16")),
        ]
    }

    #[test]
    fn the_builder_and_the_environment_build_the_same_knobs() {
        let built = every_knob_moved_by_the_builder();
        let loaded =
            temp_env::with_vars(every_knob_moved_by_the_environment(), EmitKnobs::from_env);

        assert_eq!(built, loaded);
        assert_ne!(built, EmitKnobs::default());
        assert_ne!(built.packed_k_split, EmitKnobs::default().packed_k_split);
        assert_ne!(
            built.packed_rows_ksplit,
            EmitKnobs::default().packed_rows_ksplit
        );
        assert_ne!(
            built.packed_lane_run_bytes,
            EmitKnobs::default().packed_lane_run_bytes
        );
    }

    #[test]
    fn the_settings_derive_resolves_the_same_knobs_as_from_env() {
        let derived = temp_env::with_vars(every_knob_moved_by_the_environment(), || {
            <EmitKnobs as conflaguration::Settings>::from_env().ok()
        });

        assert_eq!(derived, Some(every_knob_moved_by_the_builder()));
        assert_eq!(
            with_all_unset(|| <EmitKnobs as conflaguration::Settings>::from_env().ok()),
            Some(EmitKnobs::default())
        );
    }

    #[test]
    fn runtime_config_nests_the_knobs_under_unchanged_proxima_spellings() {
        let mut variables = every_knob_moved_by_the_environment();
        variables.extend([("OMEGA_ENGINE", None), ("OMEGA_GPU_DRIVER", None)]);

        let loaded = temp_env::with_vars(variables, || RuntimeConfig::from_env().ok());

        assert_eq!(
            loaded.map(|config| config.emit),
            Some(every_knob_moved_by_the_builder())
        );
    }

    #[test]
    fn the_runtime_config_builder_carries_the_knobs() {
        let built = RuntimeConfig::builder()
            .with_emit(every_knob_moved_by_the_builder())
            .build()
            .ok();

        assert_eq!(
            built.map(|config| config.emit),
            Some(every_knob_moved_by_the_builder())
        );
        assert_eq!(RuntimeConfig::default().emit, EmitKnobs::default());
    }

    #[test]
    fn the_knobs_round_trip_through_toml_and_reject_unknown_fields() {
        let built = every_knob_moved_by_the_builder();

        let text = toml::to_string(&built).ok();
        let parsed = text
            .as_deref()
            .and_then(|text| toml::from_str::<EmitKnobs>(text).ok());
        let unknown = toml::from_str::<EmitKnobs>("not_a_knob = true");

        assert_eq!(parsed, Some(built));
        assert!(
            unknown.is_err(),
            "deny_unknown_fields must reject an unknown key"
        );
        assert_eq!(
            toml::from_str::<EmitKnobs>("").ok(),
            Some(EmitKnobs::default())
        );
    }

    fn validation_paths(knobs: EmitKnobs) -> Vec<String> {
        let config = RuntimeConfig::builder().with_emit(knobs).build();
        match config {
            Ok(_) => Vec::new(),
            Err(conflaguration::Error::Validation { errors }) => errors
                .into_iter()
                .map(|error| format!("{}: {}", error.path, error.message))
                .collect(),
            Err(other) => vec![format!("{other}")],
        }
    }

    #[test]
    fn the_default_and_the_renderable_overrides_validate() {
        assert!(validation_paths(EmitKnobs::default()).is_empty());
        assert!(validation_paths(every_knob_moved_by_the_builder()).is_empty());
    }

    #[test]
    fn a_dequant_out_override_alone_names_the_weight_stage_and_validates() {
        let bfloat16 = FloatLayout::from_name("bfloat16");
        let messages =
            validation_paths(EmitKnobs::default().with_grouped_gemm_dequant_out(bfloat16));

        assert!(
            messages.is_empty(),
            "the decoders follow dequant_out, and the join takes it as the stage: {messages:?}"
        );
    }

    #[test]
    fn a_stage_with_no_metal_type_or_a_broken_join_fails_validation() {
        let e4m3 = FloatLayout::from_name("float8_e4m3fn");
        let no_type = validation_paths(
            EmitKnobs::default()
                .with_grouped_gemm_accumulator(e4m3)
                .with_grouped_gemm_out_tile(e4m3),
        );
        assert!(
            no_type
                .iter()
                .any(|message| message.starts_with("emit.grouped_gemm.accumulator")),
            "{no_type:?}"
        );

        let unjoined = validation_paths(
            EmitKnobs::default().with_grouped_gemm_weight_tile(FloatLayout::from_name("bfloat16")),
        );
        assert!(
            unjoined
                .iter()
                .any(|message| message.starts_with("emit.grouped_gemm.stages")),
            "{unjoined:?}"
        );
    }

    #[test]
    fn the_grouped_stage_environment_resolves_through_runtime_config() {
        let variables = vec![
            ("PROXIMA_TILED_GEMM_STAGING", Some("float32")),
            ("PROXIMA_GROUPED_GEMM_ACTIVATION_SOURCE", Some("float16")),
            ("PROXIMA_GROUPED_GEMM_ACCUMULATOR", Some("float16")),
            ("PROXIMA_GROUPED_GEMM_OUT_TILE", Some("float16")),
            ("OMEGA_ENGINE", None),
            ("OMEGA_GPU_DRIVER", None),
        ];

        let loaded = temp_env::with_vars(variables, || RuntimeConfig::from_env().ok());

        let stage = GroupedGemmFormats::without_weight().dequant_out;
        let formats = loaded.map(|config| config.emit.grouped_gemm_formats(stage));
        assert_eq!(
            formats,
            Some(GroupedGemmFormats {
                activation_source: FloatLayout::F16,
                activation_tile: FloatLayout::BF32,
                mma_b: FloatLayout::BF32,
                accumulator: FloatLayout::F16,
                out_tile: FloatLayout::F16,
                ..GroupedGemmFormats::staged_at(stage)
            })
        );
    }

    #[test]
    fn the_legacy_staging_variable_alone_sets_the_activation_tile_and_mma_b() {
        let knobs = with_only(
            "PROXIMA_TILED_GEMM_STAGING",
            Some("float32"),
            EmitKnobs::from_env,
        );

        let stage = GroupedGemmFormats::without_weight().dequant_out;
        assert_eq!(
            knobs.grouped_gemm_formats(stage),
            GroupedGemmFormats::from_staging(Some(FloatLayout::BF32), stage)
        );
        assert_eq!(
            with_all_unset(EmitKnobs::from_env).grouped_gemm_formats(stage),
            GroupedGemmFormats::staged_at(stage)
        );
    }
}
