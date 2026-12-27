use core::num::NonZeroU32;

use proxima_numeric::NumericFormat;
use proxima_numeric::block_layout::BlockLayout;
use proxima_numeric::float_layout::{FloatLayout, HARDWARE, HARDWARE_COUNT};

use super::{BoundOp, BoundOpKind, PackedRowReference};
use crate::op::Keep;

/// One shape of bound op a backend may or may not render. A variant names a
/// [`BoundOpKind`] (or, for the epilogue forms, a fusion of one) and nothing
/// finer: limits inside a form belong to the form's own admission, not here.
#[non_exhaustive]
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Form {
    Elementwise,
    ElementwiseTwin,
    Reduce,
    Scan,
    ReduceEpilogue,
    ReduceBroadcastEpilogue,
    RoundBatchedReduce,
    Iota,
    Constant,
    BlockQuantize,
    CachedAttention,
    CachedSoftmaxWeights,
    AttentionSink,
    GatedDeltaNet,
    MoeTopK,
    TopFractionSelect,
    /// A [`Reduce`](Self::Reduce) of `Add` over a `Multiply` of a packed weight
    /// and a quantized activation, executed as an integer dot product over the
    /// weight codes and the q8_1 activation codes. A backend grants it only when
    /// its renderer executes that product as an integer dot; [`Self::BlockQuantize`]
    /// alone says only that the renderer produces the quantized activation, not
    /// that anything consumes it as an int8 dot.
    Int8DotReduce,
    /// A [`Reduce`](Self::Reduce) of `Add` over a plain product of a dense weight and an
    /// activation, executed as a tiled matrix-matrix kernel once enough token rows share the
    /// weight. Whether a given op qualifies is [`contraction_form`](super::contraction_form).
    TiledContraction,
    /// The same product over a gathered expert weight whose route follows the token axes,
    /// executed as one tiled kernel per expert over the tokens routed to it.
    GroupedContraction,
    /// A [`BoundOpKind::CachedAttention`] with [`ScorePlanes::Whole`](super::ScorePlanes::Whole):
    /// non-causal self-attention over one whole head vector, no mask and no rotation. A backend
    /// grants it only when its renderer executes that score; [`Self::CachedAttention`] alone
    /// says only that the RoPE-paired decoder form renders.
    WholeAttention,
    /// A packed weight dotted against a block-quantized copy of the activation, so the dot runs
    /// over integer codes (the q8_0 and q8_K activation kernels). It changes the arithmetic, not
    /// just the schedule: the unfused chain it replaces is `decode_blocks` of the weight against the
    /// f32 activation, which is also what a policy that wants exact activations selects.
    ActivationQuantizedDot,
    /// One packed weight row decoded block by block and folded against the f32 activation inside
    /// one kernel, never materializing the decoded row. The unfused chain is `decode_blocks` of the
    /// row followed by the dense dot.
    FusedDecodeDot,
    /// Several activation positions folded against each decoded weight tile, so a tile is decoded
    /// once and reused. Its per-output arithmetic order equals the single-position fused dot; the
    /// unfused chain is the per-position loop.
    PositionTiledPacked,
    /// The executor reads a packed operand by decoding its format on the host, so it admits any
    /// format the numeric decoder reads whether or not a dialect spells it. Only the host
    /// executor ([`Executes::CPU`]) grants it; a rendered backend extends [`FormSet::BASE`], which
    /// does not, so an intersection with one never admits a decoded-only format.
    DecodedOperands,
    /// A scalar-coded stream may hand the block contract fewer codes than its last storage unit
    /// has room for, so the element count it reports can exceed the node's by less than one
    /// unit. A backend that uploads whole storage units grants it; one that does not reads the
    /// exact count.
    PartialScalarUnit,
    /// The device buffers hold only float operands of at most 32 bits, so the block contract
    /// refuses any other node dtype unless it is a gather's index or a packed operand.
    FloatDeviceOperands,
    /// The block contract refuses a requested output that names no node before the bind runs. A
    /// backend without it binds such a program and refuses the output at its own plan stage.
    OutputIdsAtBind,
    /// The block contract refuses a block count that differs from the program's input-node count
    /// before the bind runs. A backend without it pairs the blocks it was given with the leading
    /// input nodes and refuses a missing block at its own plan stage.
    BlocksPairedAtBind,
    /// The planner binds under the caller's numeric policy as given, with the cached-attention
    /// fusion permission the caller states, and applies the configured dense MMA input layout when
    /// it renders, not when it binds. A backend without it binds under the layout-applied policy
    /// and lets the policy's reassociation grant decide cached-attention fusion. The host executor
    /// grants it: it binds under the step's own numeric policy and fusion switches.
    CallerKnobsAtBind,
    /// The row-blocked packed matvec serves an op whose packed weight is gathered per token and
    /// whose tokens span several rows. A backend without it keeps such an op on the generic
    /// cooperative gather path.
    GatheredPackedRows,
    /// The row-blocked packed matvec renders a body for a level-set codec: a plain-product f32
    /// reduce reads the format's block layout and level table. A backend without it runs every
    /// level-codec op on the cooperative kernel.
    LevelCodecRowBody,
    /// A [`RoundBatchedReduce`](Self::RoundBatchedReduce) whose per-round product takes the tiled
    /// or grouped form: the round axis composes with the tiled or grouped z axis. A backend that
    /// does not grant it renders every round of the fold row-wise whatever its per-round form.
    RoundBatchedContraction,
}

impl Form {
    const fn bit(self) -> u32 {
        1_u32 << (self as u8)
    }
}

/// A set of [`Form`]s as one `u32`: `Copy`, hashable, const-constructible, no heap.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FormSet(u32);

impl FormSet {
    pub const EMPTY: Self = Self(0);

    /// The unfused algebra: what every backend must render for a program to run at all.
    pub const BASE: Self = Self::EMPTY
        .with(Form::Elementwise)
        .with(Form::Reduce)
        .with(Form::Scan)
        .with(Form::Iota)
        .with(Form::Constant);

    #[must_use]
    pub const fn with(self, form: Form) -> Self {
        Self(self.0 | form.bit())
    }

    #[must_use]
    pub const fn without(self, form: Form) -> Self {
        Self(self.0 & !form.bit())
    }

    #[must_use]
    pub const fn contains(self, form: Form) -> bool {
        self.0 & form.bit() != 0
    }

    /// Whether `self` renders every form in `required`; the subset shape of
    /// `proxima_numeric::NumericPolicy::grants`.
    #[must_use]
    pub const fn grants(self, required: Self) -> bool {
        required.0 & !self.0 == 0
    }

    /// The forms in `required` that `self` does not render.
    #[must_use]
    pub const fn missing(self, required: Self) -> Self {
        Self(required.0 & !self.0)
    }

    #[must_use]
    pub const fn intersect(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

/// Why an [`Executes`] declined an op.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Refusal {
    Form(Form),
}

/// Whether a backend reads the host's memory in place or from its own.
///
/// Decides where a gather-only table may live: on [`Self::Separate`] memory a
/// table read only by a row gather can stay on the host (see
/// [`crate::partition::row_gathers`]), on [`Self::Unified`] it never needs to.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DeviceMemory {
    Unified,
    Separate,
}

/// Capacity facts about a backend's device, carried beside its [`FormSet`] in
/// [`Executes`] so plan identity hashes both.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DeviceLimits {
    pub memory: DeviceMemory,
}

impl DeviceLimits {
    pub const UNIFIED: Self = Self {
        memory: DeviceMemory::Unified,
    };

    /// The tighter of two limits: a pair is `Separate` if either side is.
    #[must_use]
    pub const fn intersect(self, other: Self) -> Self {
        let separate = matches!(self.memory, DeviceMemory::Separate)
            || matches!(other.memory, DeviceMemory::Separate);
        Self {
            memory: if separate {
                DeviceMemory::Separate
            } else {
                DeviceMemory::Unified
            },
        }
    }
}

/// Device bounds on an int8 dot over a q8_1 activation, carried beside the
/// [`Form::Int8DotReduce`] grant in [`Executes`] so plan identity hashes them.
///
/// Composes the same `Copy` value shape as [`DeviceLimits`]. The activation
/// block family is a predicate over the block layout, not data, so it is not here.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ActivationLimits {
    /// Largest reduction extent one dot may cover, e.g. 32768 on CUDA where the
    /// staged int8 codes and scales must fit 48 KiB of shared memory.
    pub max_reduction: u64,
    /// Largest total output element count the dot may produce, e.g. `u32::MAX`
    /// on CUDA where output indices are 32-bit.
    pub output_total_max: u64,
}

impl ActivationLimits {
    pub const UNLIMITED: Self = Self {
        max_reduction: u64::MAX,
        output_total_max: u64::MAX,
    };

    /// The tighter of two limits, field by field.
    #[must_use]
    pub const fn intersect(self, other: Self) -> Self {
        Self {
            max_reduction: if self.max_reduction < other.max_reduction {
                self.max_reduction
            } else {
                other.max_reduction
            },
            output_total_max: if self.output_total_max < other.output_total_max {
                self.output_total_max
            } else {
                other.output_total_max
            },
        }
    }
}

/// The tiled-contraction inputs a device states beyond [`ContractionLimits`]' token minimums, so
/// a tile admission reads them from [`Executes`] instead of from the backend's own tables and
/// knobs. [`Self::NONE`] is every backend that renders no such tile; it composes with
/// [`ContractionLimits::with_tiled`] the way [`ContractionLimits::with_stage`] does.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TiledContractionFacts {
    /// Elements one staged weight block spans, per format, e.g. `(Q4_0, 32)` or `(Float16, 32)`;
    /// a reduction extent must be a multiple of it. A format the list omits has no staged
    /// decode. Empty when the device states none.
    pub decode_block_extent: &'static [(NumericFormat, u32)],
    /// Whether an expert-gathered multi-row tile is granted without [`Form::GroupedContraction`].
    pub gathered_without_grouped: bool,
    /// The weight stage the device is told to widen to, replacing the one its matrix-multiply
    /// operand implies; `None` states no override.
    pub weight_stage_override: Option<FloatLayout>,
    /// Most token axes an expert-gathered tile decomposes a flat token index into; `None` when
    /// the device renders no gathered tile.
    pub max_grouped_token_axes: Option<u32>,
    /// Elements of the reduction one pass of the tile covers; `None` when the device states none.
    pub block_k: Option<u64>,
    /// Whether a dense batched matmul with no packed weight may take the tile.
    pub dense_admitted: bool,
    /// The target can stage runtime-described group-affine runs.
    pub affine_runs: bool,
    /// Output features one tile covers, e.g. `64`; `None` when the device states no dense tile.
    pub tile_feature_extent: Option<u64>,
    /// Output tokens one tile covers, e.g. `32`; `None` when the device states no dense tile.
    pub tile_token_extent: Option<u64>,
    /// Tiles (times batch depth) a dense dispatch needs to occupy the device; `None` when the
    /// device states no dense tile.
    pub dense_min_threadgroups: Option<u64>,
    /// Block layouts the device keeps off the tile, the same-binary A/B control for one layout;
    /// empty keeps none off.
    pub excluded_layouts: &'static [BlockLayout],
}

impl TiledContractionFacts {
    /// A device with no tiled contraction: nothing stated, nothing admitted.
    pub const NONE: Self = Self {
        decode_block_extent: &[],
        gathered_without_grouped: false,
        weight_stage_override: None,
        max_grouped_token_axes: None,
        block_k: None,
        dense_admitted: false,
        affine_runs: false,
        tile_feature_extent: None,
        tile_token_extent: None,
        dense_min_threadgroups: None,
        excluded_layouts: &[],
    };

    /// Canonical affine layouts outside the fixed codec table. Fixed formats
    /// keep their explicit target grants, including any exclusions.
    #[must_use]
    pub fn runtime_affine(format: NumericFormat) -> Option<BlockLayout> {
        let layout = proxima_numeric::run_plan::AffineRun::layout(format)?;
        (!NumericFormat::ALL.contains(&format)).then_some(layout)
    }

    /// The staged block extent of `format`, `None` when the device states none for it.
    #[must_use]
    pub fn block_extent(&self, format: &NumericFormat) -> Option<u32> {
        self.decode_block_extent
            .iter()
            .find(|(row, _)| row == format)
            .map(|(_, extent)| *extent)
            .or_else(|| {
                if !self.affine_runs {
                    return None;
                }
                let layout = Self::runtime_affine(*format)?;
                Some(u32::from(layout.elements))
            })
    }

    /// Whether the device keeps `layout` off the tile.
    #[must_use]
    pub fn excludes(&self, layout: &BlockLayout) -> bool {
        self.excluded_layouts.contains(layout)
    }

    /// The tighter of two facts. Both lists follow the [`Executes::packed_rows_by_layout`]
    /// precedent (a `'static` slice cannot be merged at runtime): the extents survive only when
    /// the other side states some; the exclusions are the non-empty side's, the left winning.
    #[must_use]
    pub const fn intersect(self, other: Self) -> Self {
        Self {
            decode_block_extent: if other.decode_block_extent.is_empty() {
                &[]
            } else {
                self.decode_block_extent
            },
            gathered_without_grouped: self.gathered_without_grouped
                && other.gathered_without_grouped,
            weight_stage_override: match (self.weight_stage_override, other.weight_stage_override) {
                (Some(left), Some(right)) if left.same_format(&right) => Some(left),
                _ => None,
            },
            max_grouped_token_axes: match (
                self.max_grouped_token_axes,
                other.max_grouped_token_axes,
            ) {
                (Some(left), Some(right)) => Some(if left < right { left } else { right }),
                _ => None,
            },
            block_k: match (self.block_k, other.block_k) {
                (Some(left), Some(right)) if left == right => Some(left),
                _ => None,
            },
            affine_runs: self.affine_runs && other.affine_runs,
            dense_admitted: self.dense_admitted && other.dense_admitted,
            tile_feature_extent: match (self.tile_feature_extent, other.tile_feature_extent) {
                (Some(left), Some(right)) if left == right => Some(left),
                _ => None,
            },
            tile_token_extent: match (self.tile_token_extent, other.tile_token_extent) {
                (Some(left), Some(right)) if left == right => Some(left),
                _ => None,
            },
            dense_min_threadgroups: match (
                self.dense_min_threadgroups,
                other.dense_min_threadgroups,
            ) {
                (Some(left), Some(right)) => Some(if left > right { left } else { right }),
                _ => None,
            },
            excluded_layouts: if self.excluded_layouts.is_empty() {
                other.excluded_layouts
            } else {
                self.excluded_layouts
            },
        }
    }
}

/// Token-row minimums below which a contraction stays row-wise, one per form, carried
/// in [`Executes`] so plan identity hashes them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ContractionLimits {
    /// Token rows sharing one dense weight.
    pub tiled_min_tokens: u64,
    /// Expected token rows sharing ONE expert's weight
    /// ([`ProductContraction::expected_tokens_per_expert`][crate::ProductContraction::expected_tokens_per_expert]), not the routed total: the grouped
    /// tile amortises a weight read only over the tokens that land on the same expert.
    pub grouped_min_tokens: u64,
    /// Bit `index` is set when `NumericFormat::ALL[index]` takes the tiled form from
    /// [`Self::early_tiled_min_tokens`] instead of [`Self::tiled_min_tokens`]: a format whose
    /// row-wise body loses to the tiled body at fewer rows than the shared minimum. `0` for
    /// none. Compare formats through [`Self::tiled_min_tokens_for`], never by spelling.
    pub early_tiled_formats: u64,
    /// Token rows sharing one dense weight of an early-tiled format.
    pub early_tiled_min_tokens: u64,
    /// The format the target's matrix-multiply unit takes as a weight operand; `None` when the
    /// device states none, which keeps a weight at its decoded layout.
    pub mma_operand: Option<NumericFormat>,
    /// The stage geometry the device's contraction tile stages in; `None` when the device
    /// renders no such tile, so `lower` writes no contraction tile for it.
    pub stage: Option<StageGeometry>,
    /// The tiled-contraction inputs the device states; [`TiledContractionFacts::NONE`] when it
    /// renders no such tile.
    pub tiled: TiledContractionFacts,
}

/// The geometry one stage of a device's contraction tile covers, stated by the device so
/// `lower` stages a weight without naming the backend that renders the stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StageGeometry {
    /// Elements one stage of the contraction, e.g. `32`.
    pub stage_k: u64,
    /// Elements a whole segment stages for a scalar format, e.g. `8`.
    pub whole_segment: u64,
    /// Elements one half-stage carries per scale, e.g. `16`.
    pub half_stage: u16,
    /// Bytes of one staged fragment element, e.g. `2`.
    pub fragment_bytes: u16,
    /// Most 32-element chunks one int8 slab stages, e.g. `4`.
    pub int8_slab_chunks: u32,
}

impl ContractionLimits {
    /// Limits with the one tiled minimum for every format.
    #[must_use]
    pub const fn new(tiled_min_tokens: u64, grouped_min_tokens: u64) -> Self {
        Self {
            tiled_min_tokens,
            grouped_min_tokens,
            early_tiled_formats: 0,
            early_tiled_min_tokens: 0,
            mma_operand: None,
            stage: None,
            tiled: TiledContractionFacts::NONE,
        }
    }

    /// Limits for a backend that grants only [`Form::TiledContraction`].
    #[must_use]
    pub const fn tiled_only(tiled_min_tokens: u64) -> Self {
        Self::new(tiled_min_tokens, u64::MAX)
    }

    /// Names the format the target's matrix-multiply unit takes as a weight operand.
    #[must_use]
    pub const fn with_mma_operand(self, mma_operand: Option<NumericFormat>) -> Self {
        Self {
            mma_operand,
            ..self
        }
    }

    /// Names the stage geometry the device's contraction tile stages in; `None` when the
    /// device renders no such tile.
    #[must_use]
    pub const fn with_stage(self, stage: Option<StageGeometry>) -> Self {
        Self { stage, ..self }
    }

    /// Names the tiled-contraction inputs the device states.
    #[must_use]
    pub const fn with_tiled(self, tiled: TiledContractionFacts) -> Self {
        Self { tiled, ..self }
    }

    /// Lets each of `formats` take the tiled form from `min_tokens` rows; a format outside
    /// `NumericFormat::ALL` has no bit and cannot be listed.
    #[must_use]
    pub fn with_early_tiled(self, formats: &[NumericFormat], min_tokens: u64) -> Self {
        let mask = formats
            .iter()
            .filter_map(|format| NumericFormat::ALL.iter().position(|row| row == format))
            .fold(0_u64, |mask, index| mask | (1_u64 << index));
        Self {
            early_tiled_formats: mask,
            early_tiled_min_tokens: min_tokens,
            ..self
        }
    }

    /// The token rows `format` needs to take the tiled form; `None` is a weight with no packed
    /// format, which reads the shared minimum.
    #[must_use]
    pub fn tiled_min_tokens_for(&self, format: Option<&NumericFormat>) -> u64 {
        let early = format
            .and_then(|format| NumericFormat::ALL.iter().position(|row| row == format))
            .is_some_and(|index| (self.early_tiled_formats >> index) & 1 == 1);
        if early {
            self.early_tiled_min_tokens
        } else {
            self.tiled_min_tokens
        }
    }

    /// The tighter of two limits, field by field. A format is early-tiled only when both limits
    /// say so, at the larger of their early minimums.
    #[must_use]
    pub const fn intersect(self, other: Self) -> Self {
        Self {
            tiled_min_tokens: if self.tiled_min_tokens > other.tiled_min_tokens {
                self.tiled_min_tokens
            } else {
                other.tiled_min_tokens
            },
            grouped_min_tokens: if self.grouped_min_tokens > other.grouped_min_tokens {
                self.grouped_min_tokens
            } else {
                other.grouped_min_tokens
            },
            early_tiled_formats: self.early_tiled_formats & other.early_tiled_formats,
            early_tiled_min_tokens: if self.early_tiled_min_tokens > other.early_tiled_min_tokens {
                self.early_tiled_min_tokens
            } else {
                other.early_tiled_min_tokens
            },
            mma_operand: match (self.mma_operand, other.mma_operand) {
                (Some(left), Some(right)) if left.is_identity_of(&right) => Some(left),
                _ => None,
            },
            stage: match (self.stage, other.stage) {
                (Some(left), Some(right))
                    if left.stage_k == right.stage_k
                        && left.whole_segment == right.whole_segment
                        && left.half_stage == right.half_stage
                        && left.fragment_bytes == right.fragment_bytes
                        && left.int8_slab_chunks == right.int8_slab_chunks =>
                {
                    Some(left)
                }
                _ => None,
            },
            tiled: self.tiled.intersect(other.tiled),
        }
    }
}

/// Device facts the cooperative-reduce decision reads, carried in [`Executes`] so plan
/// identity hashes them. A zero in a threshold disables that gate, so a value of zeros is
/// "no extra gate".
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ReduceLimits {
    /// Lane count of one cooperative tree fold, `Some(32)` for a 32-wide subgroup;
    /// `None` when the device confirms no fixed width, which keeps every fold serial.
    pub tree_width: Option<u32>,
    /// Shortest fold length that may fold as a tree, `2` on Apple GPUs; `0` admits any length.
    pub min_fold_len: u64,
    /// A fold shorter than this prefers the serial body when it also has at least
    /// `serial_min_outputs` outputs, `32` on Apple GPUs.
    pub serial_below_len: u64,
    /// Output count from which a short fold prefers the serial body, `65536` on Apple
    /// GPUs; `0` disables the short-fold serial rule.
    pub serial_min_outputs: u64,
    /// Forces every fold serial, the correctness diagnostic; `false` in normal use.
    pub serial_only: bool,
    /// A serial fold whose reduced extents `lower` writes as literals unrolls when its trip total
    /// is below this, `Some(32)` on Apple GPUs; `None` when the device renders the runtime-extent
    /// fold only.
    pub static_fold_unroll_below: Option<u64>,
    /// Elements per lane a cooperative fold over plain loads batches before its first accumulate,
    /// `Some(8)` on Apple GPUs; `None` when the device renders the one-load-per-trip loop only.
    pub cooperative_unroll: Option<u64>,
}

impl ReduceLimits {
    /// The stricter of two limits: the narrower tree, the longer minimum fold, the
    /// wider serial window, and serial when either forces it.
    #[must_use]
    pub const fn intersect(self, other: Self) -> Self {
        Self {
            tree_width: match (self.tree_width, other.tree_width) {
                (Some(left), Some(right)) => Some(if left < right { left } else { right }),
                _ => None,
            },
            min_fold_len: if self.min_fold_len > other.min_fold_len {
                self.min_fold_len
            } else {
                other.min_fold_len
            },
            serial_below_len: if self.serial_below_len > other.serial_below_len {
                self.serial_below_len
            } else {
                other.serial_below_len
            },
            serial_min_outputs: match (self.serial_min_outputs, other.serial_min_outputs) {
                (0, right) => right,
                (left, 0) => left,
                (left, right) => {
                    if left < right {
                        left
                    } else {
                        right
                    }
                }
            },
            serial_only: self.serial_only || other.serial_only,
            static_fold_unroll_below: match (
                self.static_fold_unroll_below,
                other.static_fold_unroll_below,
            ) {
                (Some(left), Some(right)) => Some(if left < right { left } else { right }),
                _ => None,
            },
            cooperative_unroll: match (self.cooperative_unroll, other.cooperative_unroll) {
                (Some(left), Some(right)) => Some(if left < right { left } else { right }),
                _ => None,
            },
        }
    }
}

/// Device facts the cached-attention geometry reads, carried in [`Executes`] so plan identity
/// hashes them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AttentionLimits {
    /// Bytes of threadgroup memory one attention threadgroup may use, e.g. `32768`.
    pub threadgroup_memory_bytes: u64,
    /// Most context chunks one single-range threadgroup carries before the memory budget clamps
    /// it, e.g. `8`.
    pub context_chunk_cap: u64,
    /// Keys one decode-split threadgroup holds, e.g. `256`.
    pub decode_keys_per_split: u64,
    /// Live keys one decode-split simdgroup is given before another simdgroup joins, e.g. `32`.
    pub decode_keys_per_simdgroup: u64,
    /// Most simdgroups one decode-split threadgroup carries, e.g. `8`.
    pub decode_simdgroups_max: u64,
    /// Fewest query rows that take the row-tiled form, e.g. `8`.
    pub rows_mma_min_query_rows: u64,
    /// Output fragments one simdgroup keeps in registers for a row tile, e.g. `32`.
    pub rows_accumulator_fragments: u64,
    /// Most 8x8 vector blocks one row tile carries, e.g. `4`.
    pub rows_vector_blocks_per_tile: u64,
    /// Head dims one row-tiled simdgroup covers, e.g. `64`.
    pub rows_head_dims_per_simdgroup: u64,
    /// Fewest simdgroups one row-tiled threadgroup carries, e.g. `2`.
    pub rows_min_simdgroups: u64,
    /// Keys per staged block of the row-tiled partial, e.g. `128`.
    pub rows_keys_per_block: u64,
    /// Keys one row-tiled split of the key range holds, e.g. `1024`.
    pub rows_keys_per_split: u64,
    /// Simdgroups the row-tiled kernel keeps resident across the device, e.g. `256`.
    pub rows_target_simdgroups: u64,
    /// Most splits a key range is cut into, e.g. `32`; the ceiling `lower` clamps a cached
    /// attention's `splits` to and the arena sizes split scratch by.
    pub splits_max: u64,
    /// Whether the device renders the row-tiled form.
    pub row_tiled: bool,
    /// Whether the device renders the decode split form.
    pub decode_split: bool,
    /// What the device's flash-decomposition kernel admits; `None` when the device renders none.
    pub flash: Option<FlashLimits>,
}

/// The shapes a device's flash-decomposition kernel is verified for, carried in
/// [`AttentionLimits::flash`] so `lower` can admit an op for flash without naming a backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FlashLimits {
    /// Head widths the kernel's lane map serves, e.g. `[128, 256, 512]`.
    pub head_dims: &'static [u64],
    /// Query heads per kv head the kernel's fragment map assumes, e.g. `8`.
    pub query_groups: u64,
    /// Simdgroups per flash threadgroup, e.g. `4`.
    pub simdgroups: u64,
}

impl FlashLimits {
    /// The limits both sides state, or `None` where they differ: two devices that disagree on a
    /// flash shape share no flash kernel.
    #[must_use]
    pub const fn intersect(self, other: Self) -> Option<Self> {
        if self.query_groups == other.query_groups
            && self.simdgroups == other.simdgroups
            && same_dims(self.head_dims, other.head_dims)
        {
            Some(self)
        } else {
            None
        }
    }
}

const fn same_dims(left: &[u64], right: &[u64]) -> bool {
    if left.len() != right.len() {
        return false;
    }
    let mut index = 0;
    while index < left.len() {
        if left[index] != right[index] {
            return false;
        }
        index += 1;
    }
    true
}

/// How a plan asks flash to replace the Legacy row schedule.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FlashSchedule {
    /// Every op keeps the Legacy schedule.
    Off,
    /// Every op runs flash; an op flash does not admit has no row-tiled form.
    Always,
    /// An op runs flash where [`AttentionLimits::flash`] admits it and Legacy where it refuses.
    WhereAdmitted,
}

/// Which cached keys and values the row-tiled form keeps resident across the query rows of a tile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KvReuse {
    /// Every row reads its own keys and values.
    Off,
    /// Rows share each key block.
    SharedK,
    /// Rows share each key block and each value block.
    SharedKv,
}

/// The part of a cached attention op's row schedule `lower` decides, written onto
/// [`BoundOp::attention_row_decision`]: whether the op runs flash, and the key/value reuse the op's
/// lowered form keeps.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AttentionRowDecision {
    /// Whether the plan's schedule runs the op as flash.
    pub flash: bool,
    /// The reuse requested through [`AttentionSchedule::kv_reuse`], kept only when the lowered form
    /// is the two-range row-tiled one; [`KvReuse::Off`] otherwise.
    pub kv_reuse: KvReuse,
}

/// The per-plan request that changes a cached attention op's form, as the `lower` stage reads it.
///
/// Teaching pointer: the form `lower` writes onto [`BoundOp::attention_form`] is a function of the
/// op, the policy and [`Executes`]. A schedule is a request the plan makes, not a capability the
/// device has, and the IR has no other carrier for one, so it rides in [`Executes`] where plan
/// identity already hashes it. It holds what moves the form or what `lower` resolves per op into
/// [`AttentionRowDecision`]; axes that change kernel text alone (prefetch, simd topology, query
/// parallelism, MMA precision) are not here.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AttentionSchedule {
    /// The key/value reuse the plan asks for; `lower` keeps it only where the form admits it.
    pub kv_reuse: KvReuse,
    /// Simdgroups per row-tiled threadgroup the plan fixes, e.g. `Some(4)`; `None` leaves the Legacy search.
    pub simdgroups: Option<u64>,
    /// Query rows per row-tiled threadgroup the plan fixes, e.g. `Some(8)`; `None` leaves the Legacy tile height.
    pub tile_rows: Option<u64>,
    /// Whether flash replaces the Legacy schedule.
    pub flash: FlashSchedule,
    /// Whether a whole-plane op may take the row-tiled form: true only while every other axis is Legacy.
    pub whole_plane_row_tiled: bool,
}

impl AttentionSchedule {
    /// The Legacy schedule: no override, no flash, whole planes row-tiled.
    pub const NEUTRAL: Self = Self {
        kv_reuse: KvReuse::Off,
        simdgroups: None,
        tile_rows: None,
        flash: FlashSchedule::Off,
        whole_plane_row_tiled: true,
    };

    /// The request both sides make, or the Legacy field where they differ.
    #[must_use]
    pub const fn intersect(self, other: Self) -> Self {
        Self {
            kv_reuse: match (self.kv_reuse, other.kv_reuse) {
                (KvReuse::SharedK, KvReuse::SharedK) => KvReuse::SharedK,
                (KvReuse::SharedKv, KvReuse::SharedKv) => KvReuse::SharedKv,
                _ => KvReuse::Off,
            },
            simdgroups: match (self.simdgroups, other.simdgroups) {
                (Some(left), Some(right)) if left == right => Some(left),
                _ => None,
            },
            tile_rows: match (self.tile_rows, other.tile_rows) {
                (Some(left), Some(right)) if left == right => Some(left),
                _ => None,
            },
            flash: match (self.flash, other.flash) {
                (FlashSchedule::Always, FlashSchedule::Always) => FlashSchedule::Always,
                (FlashSchedule::WhereAdmitted, FlashSchedule::WhereAdmitted) => {
                    FlashSchedule::WhereAdmitted
                }
                _ => FlashSchedule::Off,
            },
            whole_plane_row_tiled: self.whole_plane_row_tiled && other.whole_plane_row_tiled,
        }
    }
}

impl Default for AttentionSchedule {
    fn default() -> Self {
        Self::NEUTRAL
    }
}

impl AttentionLimits {
    /// The stricter of two limits: the smaller budget and cap, the larger floor.
    #[must_use]
    pub const fn intersect(self, other: Self) -> Self {
        Self {
            threadgroup_memory_bytes: min_of(
                self.threadgroup_memory_bytes,
                other.threadgroup_memory_bytes,
            ),
            context_chunk_cap: min_of(self.context_chunk_cap, other.context_chunk_cap),
            decode_keys_per_split: min_of(self.decode_keys_per_split, other.decode_keys_per_split),
            decode_keys_per_simdgroup: min_of(
                self.decode_keys_per_simdgroup,
                other.decode_keys_per_simdgroup,
            ),
            decode_simdgroups_max: min_of(self.decode_simdgroups_max, other.decode_simdgroups_max),
            rows_mma_min_query_rows: max_of(
                self.rows_mma_min_query_rows,
                other.rows_mma_min_query_rows,
            ),
            rows_accumulator_fragments: min_of(
                self.rows_accumulator_fragments,
                other.rows_accumulator_fragments,
            ),
            rows_vector_blocks_per_tile: min_of(
                self.rows_vector_blocks_per_tile,
                other.rows_vector_blocks_per_tile,
            ),
            rows_head_dims_per_simdgroup: max_of(
                self.rows_head_dims_per_simdgroup,
                other.rows_head_dims_per_simdgroup,
            ),
            rows_min_simdgroups: max_of(self.rows_min_simdgroups, other.rows_min_simdgroups),
            rows_keys_per_block: min_of(self.rows_keys_per_block, other.rows_keys_per_block),
            rows_keys_per_split: min_of(self.rows_keys_per_split, other.rows_keys_per_split),
            rows_target_simdgroups: min_of(
                self.rows_target_simdgroups,
                other.rows_target_simdgroups,
            ),
            splits_max: min_of(self.splits_max, other.splits_max),
            row_tiled: self.row_tiled && other.row_tiled,
            decode_split: self.decode_split && other.decode_split,
            flash: match (self.flash, other.flash) {
                (Some(left), Some(right)) => left.intersect(right),
                _ => None,
            },
        }
    }
}

const fn min_of(left: u64, right: u64) -> u64 {
    if left < right { left } else { right }
}

const fn max_of(left: u64, right: u64) -> u64 {
    if left > right { left } else { right }
}

/// What one backend renders, as a value.
///
/// Composes the same subset shape as `proxima_numeric::NumericPolicy::grants`
/// ([`FormSet::grants`]), so a backend's capability and a numeric policy are
/// read the same way. It is a value rather than a trait because a value can be
/// intersected ([`Executes::intersect`]), hashed into plan identity, and later
/// loaded from data, so a new target is a table and not a recompile; a trait
/// object can do none of those. Build one from [`Executes::BASE`] with
/// [`Executes::with`], ask it with [`Executes::admit`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Executes {
    pub forms: FormSet,
    pub limits: DeviceLimits,
    /// Bounds on [`Form::Int8DotReduce`]; `None` when the backend has no int8
    /// dot, so a neutral value never reads as "unlimited".
    pub activation: Option<ActivationLimits>,
    /// Minimum token rows for [`Form::TiledContraction`] and [`Form::GroupedContraction`];
    /// `None` when the backend renders neither.
    pub contraction: Option<ContractionLimits>,
    /// What the cooperative-reduce decision reads; `None` adds no gate beyond the op and
    /// numeric policy, so a neutral value never reads as a device that confirmed a width.
    pub reduce: Option<ReduceLimits>,
    /// What the cached-attention geometry reads; `None` when the backend states none, so a
    /// neutral value never reads as a device that confirmed a threadgroup budget.
    pub attention: Option<AttentionLimits>,
    /// The row schedule the plan asks of cached attention; [`AttentionSchedule::NEUTRAL`] is the
    /// Legacy schedule and every device's default.
    pub attention_schedule: AttentionSchedule,
    /// Lanes in one SIMD group, warp or subgroup, `Some(32)` on Apple GPUs and NVIDIA parts;
    /// `None` when the backend's probe does not know it.
    pub wave_width: Option<u32>,
    /// Multiprocessors the device runs blocks on, e.g. `Some(108)` on an A100; a runtime
    /// value, so only a probe that queried the device supplies it.
    pub multiprocessors: Option<u32>,
    /// Bytes of operand a kernel may stage in group (shared or threadgroup) memory,
    /// e.g. `Some(4096)` on CUDA.
    pub stage_budget_bytes: Option<u64>,
    /// Most activation (token) rows one fold of a packed matvec may read against a single
    /// streamed weight row, e.g. `Some(8)`; a power of two. `None` when the backend folds no
    /// activation rows together or its probe does not know the limit.
    pub activation_rows_per_fold: Option<u32>,
    /// Ceiling on the lane groups that may cooperate on one row group of a packed matvec,
    /// e.g. `Some(4)`; `None` when the backend splits no row's reduction across groups or
    /// its probe does not know the ceiling.
    pub packed_k_split_max: Option<u64>,
    /// Rows one lane group folds when a packed matvec splits its reduction across groups,
    /// e.g. `Some(2)`; `None` when the backend does not split or does not know the count.
    pub packed_rows_ksplit: Option<u32>,
    /// Rows one simdgroup folds in the row-blocked packed matvec for a format
    /// [`Self::packed_rows_by_layout`] does not list, e.g. `Some(4)`; `None` when the device
    /// states no row count, which leaves the row-blocked matvec unadmitted.
    pub packed_rows: Option<u32>,
    /// Rows one simdgroup folds for the formats whose per-element field reads cost more
    /// registers than the base count allows, keyed by the bound layout, e.g. one entry of `2`;
    /// empty when every format takes [`Self::packed_rows`].
    pub packed_rows_by_layout: &'static [(BlockLayout, usize)],
    /// Reference packed-row bodies the device states, one per bound layout it renders a
    /// transcribed or geometry port for; empty when the device states none, which leaves
    /// every packed-row block on the layout-rendered or generic bodies.
    pub packed_row_references: &'static [(BlockLayout, PackedRowReference)],
    /// The activation layout a weight layout's host dot quantizes its activation to, keyed by
    /// the weight layout, e.g. one entry per weight layout with an integer dot kernel; empty
    /// when the device quantizes no activation for a dot.
    pub activation_dot_by_layout: &'static [(BlockLayout, BlockLayout)],
    /// The weight layouts whose rows decode once into exact tiles that every position folds
    /// against ([`Form::PositionTiledPacked`] on a host that decodes packed operands); empty
    /// when the device tiles no packed layout.
    pub position_tiled_by_layout: &'static [BlockLayout],
    /// Simdgroups that cooperate on one threadgroup of the row-blocked packed matvec, e.g.
    /// `Some(2)`; `None` when the device states no packed-row launch.
    pub packed_row_simdgroups: Option<u32>,
    /// Bytes of a block's low code plane one lane owns in a packed matvec, e.g. `Some(16)`;
    /// `Some(0)` turns the lane run off and `None` leaves it unknown.
    pub packed_lane_run_bytes: Option<u32>,
    /// Weights one lane reads per step in a packed matvec's scalar fold, e.g. `Some(4)`;
    /// `None` when the backend has no scalar fold or does not know the run.
    pub packed_scalar_run: Option<u32>,
    /// Whether the device admits expert sources its classifier would otherwise reject, an escape
    /// hatch that is off unless the backend's knob turns it on.
    pub unsafe_expert_sources: bool,
    /// Bit `index` is set when the device keeps `NumericFormat::ALL[index]` off the row-blocked
    /// packed matvec, the same-binary A/B control for one format's rendered body; `0` disables
    /// nothing. Compare formats through [`Self::packed_row_disables`], never by spelling.
    pub packed_row_disabled: u64,
    /// Bit `index` is set when the device decodes `NumericFormat::ALL[index]`'s block header
    /// once per block in a multi-row packed matvec; `0` hoists nothing. Compare formats through
    /// [`Self::header_hoists`], never by spelling.
    pub header_hoisted: u64,
    /// Bit `index` is set when the device keeps `NumericFormat::ALL[index]` off the tiled and
    /// expert-grouped GEMM, the same-binary A/B control for one format's tiled form; `0`
    /// disables nothing. Compare formats through [`Self::tiled_gemm_disables`], never by spelling.
    pub tiled_gemm_disabled: u64,
    /// Most threads one threadgroup of the device's attention kernels may run, e.g. `Some(512)`;
    /// `None` when the shared-group form is never width-limited.
    pub attention_group_threads_max: Option<u32>,
    /// Bytes of the integer an elementwise kernel decodes its thread index into, e.g. `Some(4)`
    /// for a 32-bit coordinate; `None` when the device plans no elementwise decode.
    pub elementwise_coordinate_bytes: Option<u8>,
    /// Smallest element count at which an elementwise grid decodes by reciprocal multiply instead
    /// of integer divide, e.g. `Some(4096)`; `None` when the device has no reciprocal walk.
    pub elementwise_reciprocal_min: Option<u64>,
    /// Largest element count the reciprocal walk is exact for, e.g. `Some(4194304)`; `None` when
    /// the device has no reciprocal walk.
    pub elementwise_reciprocal_max: Option<u64>,
    /// Bit `index` is set when the device computes in row `index` of the shared hardware table
    /// (`proxima_numeric::float_layout::HARDWARE`); `0` for a device that has not said.
    pub hardware_rows: u32,
    /// Bit `index` is set when a device buffer holds row `index` of the shared hardware table at
    /// that row's own width; `0` for a device that has not said.
    pub buffer_rows: u32,
    /// The row a layout without a narrower row is computed in; `None` when the device has not
    /// said, so a neutral value never reads as a device that confirmed one.
    pub word_layout: Option<FloatLayout>,
    /// Elements each lane of a widened cooperative reduce folds serially before the lane
    /// combine, e.g. `Some(4)`; `None` when the device keeps every cooperative reduce one wave wide.
    pub reduce_elements_per_lane: Option<u32>,
    /// Most lanes a cooperative reduce widens to, e.g. `Some(256)`; `None` when the device has no
    /// widening for the general fold.
    pub reduce_wide_cap: Option<u32>,
    /// Most lanes a single-row broadcast-epilogue reduce widens to, e.g. `Some(1024)`; `None` when
    /// the device has no widening for it.
    pub reduce_broadcast_cap: Option<u32>,
    /// Keys one split of a cached attention's key range holds below the at-scale knee, e.g.
    /// `Some(16)`; `None` when the device splits no attention's key range.
    pub attention_keys_per_split: Option<u32>,
    /// Keys one split holds at or above the knee, which is also the key count the knee sits at,
    /// e.g. `Some(128)`; `None` when the device splits no attention's key range.
    pub attention_keys_per_split_at_scale: Option<u32>,
    /// Score rows at and above which a top-fraction selection collapses into one form where the
    /// grant renders it, e.g. `Some(8)`; `None` when the device collapses none.
    pub top_fraction_min_rows: Option<u64>,
    /// Threads per block a backend launches block quantize with, e.g. `Some(256)`; `None` when
    /// the backend does not run the kind.
    pub block_quantize_width: Option<u32>,
    /// Rows one tile folds when a backend tiles a cooperative packed reduce along an output
    /// axis, e.g. `Some(8)`; `None` when the backend keeps the one-warp-per-output body.
    pub row_tile_rows: Option<u32>,
    /// Warps a lane-major reduce splits its reduction across, e.g. `Some(4)`; `None` when the
    /// backend lays no reduce out lane-major.
    pub reduce_lane_major_warps: Option<u32>,
    /// Warps that share one cached-attention vector, so a block is this many waves wide, e.g.
    /// `Some(4)`; `None` when the backend states no attention block shape.
    pub attention_warps: Option<u32>,
    /// Query-group slots one tiled attention block holds, e.g. `Some(32)`; `None` when the
    /// backend renders no row-tiled attention.
    pub attention_tile_items: Option<u32>,
    /// Query rows at and above which a cached attention takes the tiled body, e.g. `Some(16)`.
    pub attention_tile_min_rows: Option<u32>,
    /// Blocks per multiprocessor a split attention pass launches, e.g. `Some(4)`; `None` when
    /// the backend sizes splits by key count instead.
    pub attention_split_waves: Option<u32>,
    /// Most chunks a split attention cuts a key range into, e.g. `Some(32)`.
    pub attention_split_ceiling: Option<u32>,
    /// Keys one split chunk holds at least, e.g. `Some(16)`.
    pub attention_min_chunk_keys: Option<NonZeroU32>,
    /// Whether the backend launches a `MoeTopK` block as `expert_count` rounded up to whole
    /// waves, so `lower` states that width on the op. A backend that sizes the block by
    /// `expert_count` itself leaves it `false` and its op carries no width it does not run.
    pub moe_block_rounds_to_wave: bool,
    /// Threads per block a backend launches a top-fraction selection with, e.g. `Some(1024)`;
    /// `None` when the backend does not run the kind. `lower` writes it onto the op's
    /// `reduce_width`, the way a `MoeTopK` states its block.
    pub selection_width: Option<u32>,
}

const _: () = assert!(HARDWARE_COUNT > 0 && HARDWARE_COUNT <= u32::BITS as usize);

/// Bit `index` set for every row of the shared hardware table; the CPU computes and buffers each.
const ALL_HARDWARE_ROWS: u32 = u32::MAX >> (u32::BITS as usize - HARDWARE_COUNT);

const CPU_ACTIVATION_DOTS: &[(BlockLayout, BlockLayout)] = &[
    #[cfg(feature = "q4k-int8-dot")]
    (BlockLayout::Q4_K, BlockLayout::Q8_K),
    #[cfg(feature = "q5k-int8-dot")]
    (BlockLayout::Q5_K, BlockLayout::Q8_K),
    #[cfg(feature = "q6k-int8-dot")]
    (BlockLayout::Q6_K, BlockLayout::Q8_K),
    (BlockLayout::Q8_0, BlockLayout::Q8_0),
    (BlockLayout::Q5_0, BlockLayout::Q8_0),
];

const CPU_POSITION_TILED: &[BlockLayout] = &[
    BlockLayout::Q4_K,
    BlockLayout::Q6_K,
    BlockLayout::Q5_0,
    BlockLayout::Q8_0,
];

impl Executes {
    /// The reference executor: every form.
    pub const CPU: Self = Self {
        forms: FormSet::BASE
            .with(Form::ElementwiseTwin)
            .with(Form::ReduceEpilogue)
            .with(Form::ReduceBroadcastEpilogue)
            .with(Form::RoundBatchedReduce)
            .with(Form::BlockQuantize)
            .with(Form::CachedAttention)
            .with(Form::CachedSoftmaxWeights)
            .with(Form::AttentionSink)
            .with(Form::GatedDeltaNet)
            .with(Form::MoeTopK)
            .with(Form::TopFractionSelect)
            .with(Form::WholeAttention)
            .with(Form::ActivationQuantizedDot)
            .with(Form::FusedDecodeDot)
            .with(Form::PositionTiledPacked)
            .with(Form::DecodedOperands)
            .with(Form::CallerKnobsAtBind),
        limits: DeviceLimits::UNIFIED,
        activation: None,
        contraction: None,
        reduce: None,
        attention: None,
        wave_width: None,
        multiprocessors: None,
        stage_budget_bytes: None,
        activation_rows_per_fold: None,
        packed_k_split_max: None,
        packed_rows_ksplit: None,
        packed_rows: None,
        packed_rows_by_layout: &[],
        packed_row_references: &[],
        activation_dot_by_layout: CPU_ACTIVATION_DOTS,
        position_tiled_by_layout: CPU_POSITION_TILED,
        packed_row_simdgroups: None,
        packed_lane_run_bytes: None,
        packed_scalar_run: None,
        unsafe_expert_sources: false,
        packed_row_disabled: 0,
        header_hoisted: 0,
        tiled_gemm_disabled: 0,
        attention_group_threads_max: None,
        elementwise_coordinate_bytes: None,
        elementwise_reciprocal_min: None,
        elementwise_reciprocal_max: None,
        hardware_rows: ALL_HARDWARE_ROWS,
        buffer_rows: ALL_HARDWARE_ROWS,
        word_layout: None,
        reduce_elements_per_lane: None,
        reduce_wide_cap: None,
        reduce_broadcast_cap: None,
        attention_keys_per_split: None,
        attention_keys_per_split_at_scale: None,
        top_fraction_min_rows: None,
        block_quantize_width: None,
        row_tile_rows: None,
        reduce_lane_major_warps: None,
        attention_warps: None,
        attention_tile_items: None,
        attention_tile_min_rows: None,
        attention_split_waves: None,
        attention_split_ceiling: None,
        attention_min_chunk_keys: None,
        moe_block_rounds_to_wave: false,
        attention_schedule: AttentionSchedule::NEUTRAL,
        selection_width: None,
    };

    /// The unfused algebra only.
    pub const BASE: Self = Self {
        forms: FormSet::BASE,
        limits: DeviceLimits::UNIFIED,
        activation: None,
        contraction: None,
        reduce: None,
        attention: None,
        wave_width: None,
        multiprocessors: None,
        stage_budget_bytes: None,
        activation_rows_per_fold: None,
        packed_k_split_max: None,
        packed_rows_ksplit: None,
        packed_rows: None,
        packed_rows_by_layout: &[],
        packed_row_references: &[],
        activation_dot_by_layout: &[],
        position_tiled_by_layout: &[],
        packed_row_simdgroups: None,
        packed_lane_run_bytes: None,
        packed_scalar_run: None,
        unsafe_expert_sources: false,
        packed_row_disabled: 0,
        header_hoisted: 0,
        tiled_gemm_disabled: 0,
        attention_group_threads_max: None,
        elementwise_coordinate_bytes: None,
        elementwise_reciprocal_min: None,
        elementwise_reciprocal_max: None,
        hardware_rows: 0,
        buffer_rows: 0,
        word_layout: None,
        reduce_elements_per_lane: None,
        reduce_wide_cap: None,
        reduce_broadcast_cap: None,
        attention_keys_per_split: None,
        attention_keys_per_split_at_scale: None,
        top_fraction_min_rows: None,
        block_quantize_width: None,
        row_tile_rows: None,
        reduce_lane_major_warps: None,
        attention_warps: None,
        attention_tile_items: None,
        attention_tile_min_rows: None,
        attention_split_waves: None,
        attention_split_ceiling: None,
        attention_min_chunk_keys: None,
        moe_block_rounds_to_wave: false,
        attention_schedule: AttentionSchedule::NEUTRAL,
        selection_width: None,
    };

    #[must_use]
    pub const fn with(self, form: Form) -> Self {
        Self {
            forms: self.forms.with(form),
            limits: self.limits,
            activation: self.activation,
            contraction: self.contraction,
            reduce: self.reduce,
            attention: self.attention,
            wave_width: self.wave_width,
            multiprocessors: self.multiprocessors,
            stage_budget_bytes: self.stage_budget_bytes,
            activation_rows_per_fold: self.activation_rows_per_fold,
            packed_k_split_max: self.packed_k_split_max,
            packed_rows_ksplit: self.packed_rows_ksplit,
            packed_rows: self.packed_rows,
            packed_rows_by_layout: self.packed_rows_by_layout,
            packed_row_references: self.packed_row_references,
            activation_dot_by_layout: self.activation_dot_by_layout,
            position_tiled_by_layout: self.position_tiled_by_layout,
            packed_row_simdgroups: self.packed_row_simdgroups,
            packed_lane_run_bytes: self.packed_lane_run_bytes,
            packed_scalar_run: self.packed_scalar_run,
            unsafe_expert_sources: self.unsafe_expert_sources,
            packed_row_disabled: self.packed_row_disabled,
            header_hoisted: self.header_hoisted,
            tiled_gemm_disabled: self.tiled_gemm_disabled,
            attention_group_threads_max: self.attention_group_threads_max,
            elementwise_coordinate_bytes: self.elementwise_coordinate_bytes,
            elementwise_reciprocal_min: self.elementwise_reciprocal_min,
            elementwise_reciprocal_max: self.elementwise_reciprocal_max,
            hardware_rows: self.hardware_rows,
            buffer_rows: self.buffer_rows,
            word_layout: self.word_layout,
            reduce_elements_per_lane: self.reduce_elements_per_lane,
            reduce_wide_cap: self.reduce_wide_cap,
            reduce_broadcast_cap: self.reduce_broadcast_cap,
            attention_keys_per_split: self.attention_keys_per_split,
            attention_keys_per_split_at_scale: self.attention_keys_per_split_at_scale,
            top_fraction_min_rows: self.top_fraction_min_rows,
            block_quantize_width: self.block_quantize_width,
            row_tile_rows: self.row_tile_rows,
            reduce_lane_major_warps: self.reduce_lane_major_warps,
            attention_warps: self.attention_warps,
            attention_tile_items: self.attention_tile_items,
            attention_tile_min_rows: self.attention_tile_min_rows,
            attention_split_waves: self.attention_split_waves,
            attention_split_ceiling: self.attention_split_ceiling,
            attention_min_chunk_keys: self.attention_min_chunk_keys,
            moe_block_rounds_to_wave: self.moe_block_rounds_to_wave,
            attention_schedule: self.attention_schedule,
            selection_width: self.selection_width,
        }
    }

    #[must_use]
    pub const fn without(self, form: Form) -> Self {
        Self {
            forms: self.forms.without(form),
            limits: self.limits,
            activation: self.activation,
            contraction: self.contraction,
            reduce: self.reduce,
            attention: self.attention,
            wave_width: self.wave_width,
            multiprocessors: self.multiprocessors,
            stage_budget_bytes: self.stage_budget_bytes,
            activation_rows_per_fold: self.activation_rows_per_fold,
            packed_k_split_max: self.packed_k_split_max,
            packed_rows_ksplit: self.packed_rows_ksplit,
            packed_rows: self.packed_rows,
            packed_rows_by_layout: self.packed_rows_by_layout,
            packed_row_references: self.packed_row_references,
            activation_dot_by_layout: self.activation_dot_by_layout,
            position_tiled_by_layout: self.position_tiled_by_layout,
            packed_row_simdgroups: self.packed_row_simdgroups,
            packed_lane_run_bytes: self.packed_lane_run_bytes,
            packed_scalar_run: self.packed_scalar_run,
            unsafe_expert_sources: self.unsafe_expert_sources,
            packed_row_disabled: self.packed_row_disabled,
            header_hoisted: self.header_hoisted,
            tiled_gemm_disabled: self.tiled_gemm_disabled,
            attention_group_threads_max: self.attention_group_threads_max,
            elementwise_coordinate_bytes: self.elementwise_coordinate_bytes,
            elementwise_reciprocal_min: self.elementwise_reciprocal_min,
            elementwise_reciprocal_max: self.elementwise_reciprocal_max,
            hardware_rows: self.hardware_rows,
            buffer_rows: self.buffer_rows,
            word_layout: self.word_layout,
            reduce_elements_per_lane: self.reduce_elements_per_lane,
            reduce_wide_cap: self.reduce_wide_cap,
            reduce_broadcast_cap: self.reduce_broadcast_cap,
            attention_keys_per_split: self.attention_keys_per_split,
            attention_keys_per_split_at_scale: self.attention_keys_per_split_at_scale,
            top_fraction_min_rows: self.top_fraction_min_rows,
            block_quantize_width: self.block_quantize_width,
            row_tile_rows: self.row_tile_rows,
            reduce_lane_major_warps: self.reduce_lane_major_warps,
            attention_warps: self.attention_warps,
            attention_tile_items: self.attention_tile_items,
            attention_tile_min_rows: self.attention_tile_min_rows,
            attention_split_waves: self.attention_split_waves,
            attention_split_ceiling: self.attention_split_ceiling,
            attention_min_chunk_keys: self.attention_min_chunk_keys,
            moe_block_rounds_to_wave: self.moe_block_rounds_to_wave,
            attention_schedule: self.attention_schedule,
            selection_width: self.selection_width,
        }
    }

    /// The same forms on the named memory kind.
    #[must_use]
    pub const fn with_memory(self, memory: DeviceMemory) -> Self {
        Self {
            forms: self.forms,
            limits: DeviceLimits { memory },
            activation: self.activation,
            contraction: self.contraction,
            reduce: self.reduce,
            attention: self.attention,
            wave_width: self.wave_width,
            multiprocessors: self.multiprocessors,
            stage_budget_bytes: self.stage_budget_bytes,
            activation_rows_per_fold: self.activation_rows_per_fold,
            packed_k_split_max: self.packed_k_split_max,
            packed_rows_ksplit: self.packed_rows_ksplit,
            packed_rows: self.packed_rows,
            packed_rows_by_layout: self.packed_rows_by_layout,
            packed_row_references: self.packed_row_references,
            activation_dot_by_layout: self.activation_dot_by_layout,
            position_tiled_by_layout: self.position_tiled_by_layout,
            packed_row_simdgroups: self.packed_row_simdgroups,
            packed_lane_run_bytes: self.packed_lane_run_bytes,
            packed_scalar_run: self.packed_scalar_run,
            unsafe_expert_sources: self.unsafe_expert_sources,
            packed_row_disabled: self.packed_row_disabled,
            header_hoisted: self.header_hoisted,
            tiled_gemm_disabled: self.tiled_gemm_disabled,
            attention_group_threads_max: self.attention_group_threads_max,
            elementwise_coordinate_bytes: self.elementwise_coordinate_bytes,
            elementwise_reciprocal_min: self.elementwise_reciprocal_min,
            elementwise_reciprocal_max: self.elementwise_reciprocal_max,
            hardware_rows: self.hardware_rows,
            buffer_rows: self.buffer_rows,
            word_layout: self.word_layout,
            reduce_elements_per_lane: self.reduce_elements_per_lane,
            reduce_wide_cap: self.reduce_wide_cap,
            reduce_broadcast_cap: self.reduce_broadcast_cap,
            attention_keys_per_split: self.attention_keys_per_split,
            attention_keys_per_split_at_scale: self.attention_keys_per_split_at_scale,
            top_fraction_min_rows: self.top_fraction_min_rows,
            block_quantize_width: self.block_quantize_width,
            row_tile_rows: self.row_tile_rows,
            reduce_lane_major_warps: self.reduce_lane_major_warps,
            attention_warps: self.attention_warps,
            attention_tile_items: self.attention_tile_items,
            attention_tile_min_rows: self.attention_tile_min_rows,
            attention_split_waves: self.attention_split_waves,
            attention_split_ceiling: self.attention_split_ceiling,
            attention_min_chunk_keys: self.attention_min_chunk_keys,
            moe_block_rounds_to_wave: self.moe_block_rounds_to_wave,
            attention_schedule: self.attention_schedule,
            selection_width: self.selection_width,
        }
    }

    /// Sets the token-row minimums the contraction forms are admitted at; the forms
    /// themselves are granted with [`Executes::with`].
    #[must_use]
    pub const fn with_contraction(self, limits: ContractionLimits) -> Self {
        Self {
            forms: self.forms,
            limits: self.limits,
            activation: self.activation,
            contraction: Some(limits),
            reduce: self.reduce,
            attention: self.attention,
            wave_width: self.wave_width,
            multiprocessors: self.multiprocessors,
            stage_budget_bytes: self.stage_budget_bytes,
            activation_rows_per_fold: self.activation_rows_per_fold,
            packed_k_split_max: self.packed_k_split_max,
            packed_rows_ksplit: self.packed_rows_ksplit,
            packed_rows: self.packed_rows,
            packed_rows_by_layout: self.packed_rows_by_layout,
            packed_row_references: self.packed_row_references,
            activation_dot_by_layout: self.activation_dot_by_layout,
            position_tiled_by_layout: self.position_tiled_by_layout,
            packed_row_simdgroups: self.packed_row_simdgroups,
            packed_lane_run_bytes: self.packed_lane_run_bytes,
            packed_scalar_run: self.packed_scalar_run,
            unsafe_expert_sources: self.unsafe_expert_sources,
            packed_row_disabled: self.packed_row_disabled,
            header_hoisted: self.header_hoisted,
            tiled_gemm_disabled: self.tiled_gemm_disabled,
            attention_group_threads_max: self.attention_group_threads_max,
            elementwise_coordinate_bytes: self.elementwise_coordinate_bytes,
            elementwise_reciprocal_min: self.elementwise_reciprocal_min,
            elementwise_reciprocal_max: self.elementwise_reciprocal_max,
            hardware_rows: self.hardware_rows,
            buffer_rows: self.buffer_rows,
            word_layout: self.word_layout,
            reduce_elements_per_lane: self.reduce_elements_per_lane,
            reduce_wide_cap: self.reduce_wide_cap,
            reduce_broadcast_cap: self.reduce_broadcast_cap,
            attention_keys_per_split: self.attention_keys_per_split,
            attention_keys_per_split_at_scale: self.attention_keys_per_split_at_scale,
            top_fraction_min_rows: self.top_fraction_min_rows,
            block_quantize_width: self.block_quantize_width,
            row_tile_rows: self.row_tile_rows,
            reduce_lane_major_warps: self.reduce_lane_major_warps,
            attention_warps: self.attention_warps,
            attention_tile_items: self.attention_tile_items,
            attention_tile_min_rows: self.attention_tile_min_rows,
            attention_split_waves: self.attention_split_waves,
            attention_split_ceiling: self.attention_split_ceiling,
            attention_min_chunk_keys: self.attention_min_chunk_keys,
            moe_block_rounds_to_wave: self.moe_block_rounds_to_wave,
            attention_schedule: self.attention_schedule,
            selection_width: self.selection_width,
        }
    }

    /// Sets the device facts the cooperative-reduce decision reads.
    #[must_use]
    pub const fn with_reduce(self, limits: ReduceLimits) -> Self {
        Self {
            forms: self.forms,
            limits: self.limits,
            activation: self.activation,
            contraction: self.contraction,
            reduce: Some(limits),
            attention: self.attention,
            wave_width: self.wave_width,
            multiprocessors: self.multiprocessors,
            stage_budget_bytes: self.stage_budget_bytes,
            activation_rows_per_fold: self.activation_rows_per_fold,
            packed_k_split_max: self.packed_k_split_max,
            packed_rows_ksplit: self.packed_rows_ksplit,
            packed_rows: self.packed_rows,
            packed_rows_by_layout: self.packed_rows_by_layout,
            packed_row_references: self.packed_row_references,
            activation_dot_by_layout: self.activation_dot_by_layout,
            position_tiled_by_layout: self.position_tiled_by_layout,
            packed_row_simdgroups: self.packed_row_simdgroups,
            packed_lane_run_bytes: self.packed_lane_run_bytes,
            packed_scalar_run: self.packed_scalar_run,
            unsafe_expert_sources: self.unsafe_expert_sources,
            packed_row_disabled: self.packed_row_disabled,
            header_hoisted: self.header_hoisted,
            tiled_gemm_disabled: self.tiled_gemm_disabled,
            attention_group_threads_max: self.attention_group_threads_max,
            elementwise_coordinate_bytes: self.elementwise_coordinate_bytes,
            elementwise_reciprocal_min: self.elementwise_reciprocal_min,
            elementwise_reciprocal_max: self.elementwise_reciprocal_max,
            hardware_rows: self.hardware_rows,
            buffer_rows: self.buffer_rows,
            word_layout: self.word_layout,
            reduce_elements_per_lane: self.reduce_elements_per_lane,
            reduce_wide_cap: self.reduce_wide_cap,
            reduce_broadcast_cap: self.reduce_broadcast_cap,
            attention_keys_per_split: self.attention_keys_per_split,
            attention_keys_per_split_at_scale: self.attention_keys_per_split_at_scale,
            top_fraction_min_rows: self.top_fraction_min_rows,
            block_quantize_width: self.block_quantize_width,
            row_tile_rows: self.row_tile_rows,
            reduce_lane_major_warps: self.reduce_lane_major_warps,
            attention_warps: self.attention_warps,
            attention_tile_items: self.attention_tile_items,
            attention_tile_min_rows: self.attention_tile_min_rows,
            attention_split_waves: self.attention_split_waves,
            attention_split_ceiling: self.attention_split_ceiling,
            attention_min_chunk_keys: self.attention_min_chunk_keys,
            moe_block_rounds_to_wave: self.moe_block_rounds_to_wave,
            attention_schedule: self.attention_schedule,
            selection_width: self.selection_width,
        }
    }

    /// Sets the device facts the cached-attention geometry reads.
    #[must_use]
    pub const fn with_attention(self, limits: AttentionLimits) -> Self {
        Self {
            attention: Some(limits),
            ..self
        }
    }

    /// Sets the row schedule the plan asks of cached attention; [`AttentionSchedule::NEUTRAL`]
    /// restores Legacy.
    #[must_use]
    pub const fn with_attention_schedule(self, schedule: AttentionSchedule) -> Self {
        Self {
            attention_schedule: schedule,
            ..self
        }
    }

    /// Sets the lanes in one SIMD group, warp or subgroup; `None` leaves it unknown.
    #[must_use]
    pub const fn with_wave_width(self, lanes: Option<u32>) -> Self {
        Self {
            wave_width: lanes,
            ..self
        }
    }

    /// Sets the multiprocessor count a device probe returned; `None` leaves it unknown.
    #[must_use]
    pub const fn with_multiprocessors(self, count: Option<u32>) -> Self {
        Self {
            multiprocessors: count,
            ..self
        }
    }

    /// Sets the bytes of operand a kernel may stage in group memory; `None` leaves it unknown.
    #[must_use]
    pub const fn with_stage_budget_bytes(self, bytes: Option<u64>) -> Self {
        Self {
            stage_budget_bytes: bytes,
            ..self
        }
    }

    /// Sets the most activation rows one packed-matvec fold may read at once; `None` leaves it unknown.
    #[must_use]
    pub const fn with_activation_rows_per_fold(self, rows: Option<u32>) -> Self {
        Self {
            activation_rows_per_fold: rows,
            ..self
        }
    }

    /// Sets the ceiling on lane groups cooperating on one packed row group; `None` leaves it unknown.
    #[must_use]
    pub const fn with_packed_k_split_max(self, groups: Option<u64>) -> Self {
        Self {
            packed_k_split_max: groups,
            ..self
        }
    }

    /// Sets the rows one lane group folds under a split packed reduction; `None` leaves it unknown.
    #[must_use]
    pub const fn with_packed_rows_ksplit(self, rows: Option<u32>) -> Self {
        Self {
            packed_rows_ksplit: rows,
            ..self
        }
    }

    /// Sets the rows one simdgroup folds in the row-blocked packed matvec and the formats that
    /// fold fewer, keyed by layout; `None` leaves the base count unknown.
    #[must_use]
    pub const fn with_packed_rows(
        self,
        rows: Option<u32>,
        by_layout: &'static [(BlockLayout, usize)],
    ) -> Self {
        Self {
            packed_rows: rows,
            packed_rows_by_layout: by_layout,
            ..self
        }
    }

    /// Sets the reference packed-row bodies the device states, keyed by bound layout.
    #[must_use]
    pub const fn with_packed_row_references(
        self,
        references: &'static [(BlockLayout, PackedRowReference)],
    ) -> Self {
        Self {
            packed_row_references: references,
            ..self
        }
    }

    /// Sets the activation layout each weight layout's host dot quantizes to, keyed by weight layout.
    #[must_use]
    pub const fn with_activation_dots(
        self,
        by_layout: &'static [(BlockLayout, BlockLayout)],
    ) -> Self {
        Self {
            activation_dot_by_layout: by_layout,
            ..self
        }
    }

    /// Sets the simdgroups that cooperate on one threadgroup of the row-blocked packed matvec;
    /// `None` leaves the launch unstated.
    #[must_use]
    pub const fn with_packed_row_simdgroups(self, simdgroups: Option<u32>) -> Self {
        Self {
            packed_row_simdgroups: simdgroups,
            ..self
        }
    }

    /// Sets the bytes of a block's low code plane one lane owns; `None` leaves it unknown.
    #[must_use]
    pub const fn with_packed_lane_run_bytes(self, bytes: Option<u32>) -> Self {
        Self {
            packed_lane_run_bytes: bytes,
            ..self
        }
    }

    /// Sets the weights one lane reads per step in the scalar fold; `None` leaves it unknown.
    #[must_use]
    pub const fn with_packed_scalar_run(self, weights: Option<u32>) -> Self {
        Self {
            packed_scalar_run: weights,
            ..self
        }
    }

    /// Sets whether the device admits expert sources its classifier would otherwise reject.
    #[must_use]
    pub const fn with_unsafe_expert_sources(self, admitted: bool) -> Self {
        Self {
            unsafe_expert_sources: admitted,
            ..self
        }
    }

    /// Keeps each of `formats` off the row-blocked packed matvec; a format outside
    /// `NumericFormat::ALL` has no bit and cannot be listed.
    #[must_use]
    pub fn with_packed_row_disabled(self, formats: &[NumericFormat]) -> Self {
        let mask = formats
            .iter()
            .filter_map(|format| NumericFormat::ALL.iter().position(|row| row == format))
            .fold(0_u64, |mask, index| mask | (1_u64 << index));
        Self {
            packed_row_disabled: mask,
            ..self
        }
    }

    /// Whether the device keeps `format` off the row-blocked packed matvec.
    #[must_use]
    pub fn packed_row_disables(&self, format: &NumericFormat) -> bool {
        NumericFormat::ALL
            .iter()
            .position(|row| row == format)
            .is_some_and(|index| (self.packed_row_disabled >> index) & 1 == 1)
    }

    /// Decodes each of `formats`' block header once per block in a multi-row packed matvec; a
    /// format outside `NumericFormat::ALL` has no bit and cannot be listed.
    #[must_use]
    pub fn with_header_hoisted(self, formats: &[NumericFormat]) -> Self {
        let mask = formats
            .iter()
            .filter_map(|format| NumericFormat::ALL.iter().position(|row| row == format))
            .fold(0_u64, |mask, index| mask | (1_u64 << index));
        Self {
            header_hoisted: mask,
            ..self
        }
    }

    /// Whether the device decodes `format`'s block header once per block in a multi-row packed
    /// matvec.
    #[must_use]
    pub fn header_hoists(&self, format: &NumericFormat) -> bool {
        NumericFormat::ALL
            .iter()
            .position(|row| row == format)
            .is_some_and(|index| (self.header_hoisted >> index) & 1 == 1)
    }

    /// Keeps each of `formats` off the tiled and expert-grouped GEMM; a format outside
    /// `NumericFormat::ALL` has no bit and cannot be listed.
    #[must_use]
    pub fn with_tiled_gemm_disabled(self, formats: &[NumericFormat]) -> Self {
        let mask = formats
            .iter()
            .filter_map(|format| NumericFormat::ALL.iter().position(|row| row == format))
            .fold(0_u64, |mask, index| mask | (1_u64 << index));
        Self {
            tiled_gemm_disabled: mask,
            ..self
        }
    }

    /// Whether the device keeps `format` off the tiled and expert-grouped GEMM.
    #[must_use]
    pub fn tiled_gemm_disables(&self, format: &NumericFormat) -> bool {
        NumericFormat::ALL
            .iter()
            .position(|row| row == format)
            .is_some_and(|index| (self.tiled_gemm_disabled >> index) & 1 == 1)
    }

    /// Sets the most threads one attention threadgroup may run; `None` leaves it unlimited.
    #[must_use]
    pub const fn with_attention_group_threads_max(self, threads: Option<u32>) -> Self {
        Self {
            attention_group_threads_max: threads,
            ..self
        }
    }

    /// Sets the bytes of the coordinate an elementwise kernel decodes in; `None` plans no decode.
    #[must_use]
    pub const fn with_elementwise_coordinate_bytes(self, bytes: Option<u8>) -> Self {
        Self {
            elementwise_coordinate_bytes: bytes,
            ..self
        }
    }

    /// Sets the element-count window the reciprocal elementwise decode is used in; `None` on
    /// either end means the device has no reciprocal walk.
    #[must_use]
    pub const fn with_elementwise_reciprocal_window(
        self,
        min_elements: Option<u64>,
        max_elements: Option<u64>,
    ) -> Self {
        Self {
            elementwise_reciprocal_min: min_elements,
            elementwise_reciprocal_max: max_elements,
            ..self
        }
    }

    /// Sets the rows of the hardware table the device computes in, one bit per row.
    #[must_use]
    pub const fn with_hardware_rows(self, rows: u32) -> Self {
        Self {
            hardware_rows: rows,
            ..self
        }
    }

    /// Sets the rows of the hardware table a device buffer holds at their own width, one bit per row.
    #[must_use]
    pub const fn with_buffer_rows(self, rows: u32) -> Self {
        Self {
            buffer_rows: rows,
            ..self
        }
    }

    /// Sets the facts `lower` sizes a cooperative reduce's lane width from: elements per lane,
    /// the general widening cap and the broadcast widening cap; `None` leaves that rule off.
    #[must_use]
    pub const fn with_reduce_widening(
        self,
        elements_per_lane: Option<u32>,
        wide_cap: Option<u32>,
        broadcast_cap: Option<u32>,
    ) -> Self {
        Self {
            reduce_elements_per_lane: elements_per_lane,
            reduce_wide_cap: wide_cap,
            reduce_broadcast_cap: broadcast_cap,
            ..self
        }
    }

    /// Sets the facts `lower` cuts a cached attention's key range into splits from: keys per split
    /// below the knee and keys per split at and above it (the knee itself); `None` for either
    /// leaves the key range uncut. The split ceiling is [`AttentionLimits::splits_max`].
    #[must_use]
    pub const fn with_attention_splits(
        self,
        keys_per_split: Option<u32>,
        keys_per_split_at_scale: Option<u32>,
    ) -> Self {
        Self {
            attention_keys_per_split: keys_per_split,
            attention_keys_per_split_at_scale: keys_per_split_at_scale,
            ..self
        }
    }

    /// Sets the score rows at and above which a top-fraction selection collapses; `None` leaves
    /// every selection uncollapsed.
    #[must_use]
    pub const fn with_top_fraction_min_rows(self, min_rows: Option<u64>) -> Self {
        Self {
            top_fraction_min_rows: min_rows,
            ..self
        }
    }

    /// Sets the threads per block block quantize launches with; `None` when the backend does not
    /// run the kind.
    #[must_use]
    pub const fn with_block_quantize_width(self, width: Option<u32>) -> Self {
        Self {
            block_quantize_width: width,
            ..self
        }
    }

    /// Sets the rows one tile folds along an output axis; `None` when the backend keeps the
    /// one-warp-per-output body.
    #[must_use]
    pub const fn with_row_tile_rows(self, rows: Option<u32>) -> Self {
        Self {
            row_tile_rows: rows,
            ..self
        }
    }

    /// Sets the warps a lane-major reduce splits its reduction across; `None` lays no reduce
    /// out lane-major.
    #[must_use]
    pub const fn with_reduce_lane_major_warps(self, warps: Option<u32>) -> Self {
        Self {
            reduce_lane_major_warps: warps,
            ..self
        }
    }

    /// Sets the warps sharing one cached-attention vector; `None` states no attention block.
    #[must_use]
    pub const fn with_attention_warps(self, warps: Option<u32>) -> Self {
        Self {
            attention_warps: warps,
            ..self
        }
    }

    /// Sets the row tiling of a cached attention: the query-group slots one block holds and the
    /// query rows at and above which the tiled body is taken; `None` renders no tiled body.
    #[must_use]
    pub const fn with_attention_tile(self, items: Option<u32>, min_rows: Option<u32>) -> Self {
        Self {
            attention_tile_items: items,
            attention_tile_min_rows: min_rows,
            ..self
        }
    }

    /// Sets the fill rule a split attention follows: blocks per multiprocessor, the most chunks
    /// a key range is cut into, and the fewest keys one chunk holds; `None` for any of the three
    /// leaves the fill rule unstated.
    #[must_use]
    pub const fn with_attention_split_fill(
        self,
        waves: Option<u32>,
        ceiling: Option<u32>,
        min_chunk_keys: Option<NonZeroU32>,
    ) -> Self {
        Self {
            attention_split_waves: waves,
            attention_split_ceiling: ceiling,
            attention_min_chunk_keys: min_chunk_keys,
            ..self
        }
    }

    /// Sets whether a `MoeTopK` block is `expert_count` rounded up to whole waves; `false` for a
    /// backend that sizes it by `expert_count` itself.
    #[must_use]
    pub const fn with_moe_block_rounded_to_wave(self, rounded: bool) -> Self {
        Self {
            moe_block_rounds_to_wave: rounded,
            ..self
        }
    }

    /// Sets the threads per block a top-fraction selection launches with; `None` when the
    /// backend does not run the kind.
    #[must_use]
    pub const fn with_selection_width(self, width: Option<u32>) -> Self {
        Self {
            selection_width: width,
            ..self
        }
    }

    /// Sets the row a layout without a narrower row is computed in; `None` leaves it unknown.
    #[must_use]
    pub const fn with_word_layout(self, word: Option<FloatLayout>) -> Self {
        Self {
            word_layout: word,
            ..self
        }
    }

    /// The first hardware row equal in format to `layout` that the device computes in, or `None`
    /// when it has none; the row, not `layout`, so a spelling of the same format differing only in
    /// a bias override answers with the table's own.
    #[must_use]
    pub fn computes_in(&self, layout: &FloatLayout) -> Option<FloatLayout> {
        HARDWARE
            .iter()
            .enumerate()
            .find(|(index, row)| (self.hardware_rows >> index) & 1 == 1 && row.same_format(layout))
            .map(|(_, row)| *row)
    }

    /// The row a device buffer of `layout` holds: the table's own row when the device keeps one at
    /// that width, else the word row; `None` when the device has stated no buffer rows.
    #[must_use]
    pub fn buffer_row(&self, layout: &FloatLayout) -> Option<FloatLayout> {
        if self.buffer_rows == 0 {
            return None;
        }
        HARDWARE
            .iter()
            .enumerate()
            .find(|(index, row)| (self.buffer_rows >> index) & 1 == 1 && row.same_format(layout))
            .map(|(_, row)| *row)
            .or(self.word_layout)
    }

    /// Whether `layout` is the row a layout without a narrower row is computed in.
    #[must_use]
    pub fn is_word(&self, layout: &FloatLayout) -> bool {
        self.word_layout
            .is_some_and(|word| word.same_format(layout))
    }

    /// Grants [`Form::Int8DotReduce`] with the given bounds.
    #[must_use]
    pub const fn with_int8_dot(self, limits: ActivationLimits) -> Self {
        Self {
            forms: self.forms.with(Form::Int8DotReduce),
            limits: self.limits,
            activation: Some(limits),
            contraction: self.contraction,
            reduce: self.reduce,
            attention: self.attention,
            wave_width: self.wave_width,
            multiprocessors: self.multiprocessors,
            stage_budget_bytes: self.stage_budget_bytes,
            activation_rows_per_fold: self.activation_rows_per_fold,
            packed_k_split_max: self.packed_k_split_max,
            packed_rows_ksplit: self.packed_rows_ksplit,
            packed_rows: self.packed_rows,
            packed_rows_by_layout: self.packed_rows_by_layout,
            packed_row_references: self.packed_row_references,
            activation_dot_by_layout: self.activation_dot_by_layout,
            position_tiled_by_layout: self.position_tiled_by_layout,
            packed_row_simdgroups: self.packed_row_simdgroups,
            packed_lane_run_bytes: self.packed_lane_run_bytes,
            packed_scalar_run: self.packed_scalar_run,
            unsafe_expert_sources: self.unsafe_expert_sources,
            packed_row_disabled: self.packed_row_disabled,
            header_hoisted: self.header_hoisted,
            tiled_gemm_disabled: self.tiled_gemm_disabled,
            attention_group_threads_max: self.attention_group_threads_max,
            elementwise_coordinate_bytes: self.elementwise_coordinate_bytes,
            elementwise_reciprocal_min: self.elementwise_reciprocal_min,
            elementwise_reciprocal_max: self.elementwise_reciprocal_max,
            hardware_rows: self.hardware_rows,
            buffer_rows: self.buffer_rows,
            word_layout: self.word_layout,
            reduce_elements_per_lane: self.reduce_elements_per_lane,
            reduce_wide_cap: self.reduce_wide_cap,
            reduce_broadcast_cap: self.reduce_broadcast_cap,
            attention_keys_per_split: self.attention_keys_per_split,
            attention_keys_per_split_at_scale: self.attention_keys_per_split_at_scale,
            top_fraction_min_rows: self.top_fraction_min_rows,
            block_quantize_width: self.block_quantize_width,
            row_tile_rows: self.row_tile_rows,
            reduce_lane_major_warps: self.reduce_lane_major_warps,
            attention_warps: self.attention_warps,
            attention_tile_items: self.attention_tile_items,
            attention_tile_min_rows: self.attention_tile_min_rows,
            attention_split_waves: self.attention_split_waves,
            attention_split_ceiling: self.attention_split_ceiling,
            attention_min_chunk_keys: self.attention_min_chunk_keys,
            moe_block_rounds_to_wave: self.moe_block_rounds_to_wave,
            attention_schedule: self.attention_schedule,
            selection_width: self.selection_width,
        }
    }

    #[must_use]
    pub const fn memory(&self) -> DeviceMemory {
        self.limits.memory
    }

    #[must_use]
    pub const fn intersect(self, other: Self) -> Self {
        Self {
            forms: self.forms.intersect(other.forms),
            limits: self.limits.intersect(other.limits),
            activation: match (self.activation, other.activation) {
                (Some(left), Some(right)) => Some(left.intersect(right)),
                _ => None,
            },
            contraction: match (self.contraction, other.contraction) {
                (Some(left), Some(right)) => Some(left.intersect(right)),
                _ => None,
            },
            reduce: match (self.reduce, other.reduce) {
                (Some(left), Some(right)) => Some(left.intersect(right)),
                _ => None,
            },
            attention: match (self.attention, other.attention) {
                (Some(left), Some(right)) => Some(left.intersect(right)),
                _ => None,
            },
            wave_width: match (self.wave_width, other.wave_width) {
                (Some(left), Some(right)) => Some(if left < right { left } else { right }),
                _ => None,
            },
            multiprocessors: match (self.multiprocessors, other.multiprocessors) {
                (Some(left), Some(right)) => Some(if left < right { left } else { right }),
                _ => None,
            },
            stage_budget_bytes: match (self.stage_budget_bytes, other.stage_budget_bytes) {
                (Some(left), Some(right)) => Some(if left < right { left } else { right }),
                _ => None,
            },
            activation_rows_per_fold: match (
                self.activation_rows_per_fold,
                other.activation_rows_per_fold,
            ) {
                (Some(left), Some(right)) => Some(if left < right { left } else { right }),
                _ => None,
            },
            packed_k_split_max: match (self.packed_k_split_max, other.packed_k_split_max) {
                (Some(left), Some(right)) => Some(if left < right { left } else { right }),
                _ => None,
            },
            packed_rows_ksplit: match (self.packed_rows_ksplit, other.packed_rows_ksplit) {
                (Some(left), Some(right)) => Some(if left < right { left } else { right }),
                _ => None,
            },
            packed_rows: match (self.packed_rows, other.packed_rows) {
                (Some(left), Some(right)) => Some(if left < right { left } else { right }),
                _ => None,
            },
            // a const fn cannot compare two tables, so the receiver's table stands
            packed_rows_by_layout: self.packed_rows_by_layout,
            packed_row_references: self.packed_row_references,
            activation_dot_by_layout: self.activation_dot_by_layout,
            position_tiled_by_layout: self.position_tiled_by_layout,
            packed_row_simdgroups: match (self.packed_row_simdgroups, other.packed_row_simdgroups) {
                (Some(left), Some(right)) => Some(if left < right { left } else { right }),
                _ => None,
            },
            packed_lane_run_bytes: match (self.packed_lane_run_bytes, other.packed_lane_run_bytes) {
                (Some(left), Some(right)) => Some(if left < right { left } else { right }),
                _ => None,
            },
            packed_scalar_run: match (self.packed_scalar_run, other.packed_scalar_run) {
                (Some(left), Some(right)) => Some(if left < right { left } else { right }),
                _ => None,
            },
            unsafe_expert_sources: self.unsafe_expert_sources || other.unsafe_expert_sources,
            packed_row_disabled: self.packed_row_disabled | other.packed_row_disabled,
            header_hoisted: self.header_hoisted & other.header_hoisted,
            tiled_gemm_disabled: self.tiled_gemm_disabled | other.tiled_gemm_disabled,
            attention_group_threads_max: match (
                self.attention_group_threads_max,
                other.attention_group_threads_max,
            ) {
                (Some(left), Some(right)) => Some(if left < right { left } else { right }),
                _ => None,
            },
            elementwise_coordinate_bytes: match (
                self.elementwise_coordinate_bytes,
                other.elementwise_coordinate_bytes,
            ) {
                (Some(left), Some(right)) => Some(if left < right { left } else { right }),
                _ => None,
            },
            elementwise_reciprocal_min: match (
                self.elementwise_reciprocal_min,
                other.elementwise_reciprocal_min,
            ) {
                (Some(left), Some(right)) => Some(if left > right { left } else { right }),
                _ => None,
            },
            elementwise_reciprocal_max: match (
                self.elementwise_reciprocal_max,
                other.elementwise_reciprocal_max,
            ) {
                (Some(left), Some(right)) => Some(if left < right { left } else { right }),
                _ => None,
            },
            hardware_rows: self.hardware_rows & other.hardware_rows,
            buffer_rows: self.buffer_rows & other.buffer_rows,
            word_layout: match (self.word_layout, other.word_layout) {
                (Some(left), Some(right)) if left.is_identity_of(&right) => Some(left),
                _ => None,
            },
            reduce_elements_per_lane: match (
                self.reduce_elements_per_lane,
                other.reduce_elements_per_lane,
            ) {
                (Some(left), Some(right)) if left == right => Some(left),
                _ => None,
            },
            reduce_wide_cap: match (self.reduce_wide_cap, other.reduce_wide_cap) {
                (Some(left), Some(right)) => Some(if left < right { left } else { right }),
                _ => None,
            },
            reduce_broadcast_cap: match (self.reduce_broadcast_cap, other.reduce_broadcast_cap) {
                (Some(left), Some(right)) => Some(if left < right { left } else { right }),
                _ => None,
            },
            attention_keys_per_split: match (
                self.attention_keys_per_split,
                other.attention_keys_per_split,
            ) {
                (Some(left), Some(right)) if left == right => Some(left),
                _ => None,
            },
            attention_keys_per_split_at_scale: match (
                self.attention_keys_per_split_at_scale,
                other.attention_keys_per_split_at_scale,
            ) {
                (Some(left), Some(right)) if left == right => Some(left),
                _ => None,
            },
            top_fraction_min_rows: match (self.top_fraction_min_rows, other.top_fraction_min_rows) {
                (Some(left), Some(right)) => Some(if left > right { left } else { right }),
                _ => None,
            },
            block_quantize_width: match (self.block_quantize_width, other.block_quantize_width) {
                (Some(left), Some(right)) if left == right => Some(left),
                _ => None,
            },
            row_tile_rows: match (self.row_tile_rows, other.row_tile_rows) {
                (Some(left), Some(right)) if left == right => Some(left),
                _ => None,
            },
            reduce_lane_major_warps: match (
                self.reduce_lane_major_warps,
                other.reduce_lane_major_warps,
            ) {
                (Some(left), Some(right)) if left == right => Some(left),
                _ => None,
            },
            attention_warps: match (self.attention_warps, other.attention_warps) {
                (Some(left), Some(right)) if left == right => Some(left),
                _ => None,
            },
            attention_tile_items: match (self.attention_tile_items, other.attention_tile_items) {
                (Some(left), Some(right)) if left == right => Some(left),
                _ => None,
            },
            attention_tile_min_rows: match (
                self.attention_tile_min_rows,
                other.attention_tile_min_rows,
            ) {
                (Some(left), Some(right)) if left == right => Some(left),
                _ => None,
            },
            attention_split_waves: match (self.attention_split_waves, other.attention_split_waves) {
                (Some(left), Some(right)) if left == right => Some(left),
                _ => None,
            },
            attention_split_ceiling: match (
                self.attention_split_ceiling,
                other.attention_split_ceiling,
            ) {
                (Some(left), Some(right)) if left == right => Some(left),
                _ => None,
            },
            attention_min_chunk_keys: match (
                self.attention_min_chunk_keys,
                other.attention_min_chunk_keys,
            ) {
                (Some(left), Some(right)) if left.get() == right.get() => Some(left),
                _ => None,
            },
            moe_block_rounds_to_wave: self.moe_block_rounds_to_wave
                && other.moe_block_rounds_to_wave,
            attention_schedule: self.attention_schedule.intersect(other.attention_schedule),
            selection_width: match (self.selection_width, other.selection_width) {
                (Some(left), Some(right)) if left == right => Some(left),
                _ => None,
            },
        }
    }

    /// # Errors
    /// [`Refusal::Form`] naming the form `op` needs and this value lacks.
    #[must_use = "a refusal that is dropped admits the op silently"]
    pub fn admit(&self, op: &BoundOp) -> Result<(), Refusal> {
        let form = form_of(&op.kind);
        if self.forms.contains(form) {
            Ok(())
        } else {
            Err(Refusal::Form(form))
        }
    }
}

fn form_of(kind: &BoundOpKind) -> Form {
    match kind {
        BoundOpKind::CachedAttention {
            attention_sink: true,
            ..
        } => Form::AttentionSink,
        BoundOpKind::CachedAttention {
            planes: super::ScorePlanes::Whole,
            ..
        } => Form::WholeAttention,
        BoundOpKind::CachedAttention { .. } => Form::CachedAttention,
        BoundOpKind::CachedSoftmaxWeights { .. } => Form::CachedSoftmaxWeights,
        BoundOpKind::GatedDeltaNet { .. } => Form::GatedDeltaNet,
        BoundOpKind::MoeTopK { .. } => Form::MoeTopK,
        BoundOpKind::TopFractionSelect { .. } => Form::TopFractionSelect,
        BoundOpKind::Elementwise { .. } => Form::Elementwise,
        BoundOpKind::ElementwiseTwin { .. } => Form::ElementwiseTwin,
        BoundOpKind::Reduce {
            keep: Keep::Reduce, ..
        } => Form::Reduce,
        BoundOpKind::Reduce {
            keep: Keep::Scan, ..
        } => Form::Scan,
        BoundOpKind::RoundBatchedReduce { .. } => Form::RoundBatchedReduce,
        BoundOpKind::Iota => Form::Iota,
        BoundOpKind::Constant { .. } => Form::Constant,
        BoundOpKind::BlockQuantize { .. } => Form::BlockQuantize,
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;

    use proxima_numeric::{DType, NumericPolicy};

    use super::*;
    use crate::bind::bind;
    use crate::map::{self, IndexMap};

    const APPLE_REDUCE: ReduceLimits = ReduceLimits {
        tree_width: Some(32),
        min_fold_len: 2,
        serial_below_len: 32,
        serial_min_outputs: 65536,
        serial_only: false,
        static_fold_unroll_below: Some(32),
        cooperative_unroll: Some(8),
    };

    const APPLE_ATTENTION: AttentionLimits = AttentionLimits {
        threadgroup_memory_bytes: 32768,
        context_chunk_cap: 8,
        decode_keys_per_split: 256,
        decode_keys_per_simdgroup: 32,
        decode_simdgroups_max: 8,
        rows_mma_min_query_rows: 8,
        rows_accumulator_fragments: 32,
        rows_vector_blocks_per_tile: 4,
        rows_head_dims_per_simdgroup: 64,
        rows_min_simdgroups: 2,
        rows_keys_per_block: 128,
        rows_keys_per_split: 1024,
        rows_target_simdgroups: 256,
        splits_max: 32,
        row_tiled: true,
        decode_split: true,
        flash: None,
    };

    const APPLE_FLASH: FlashLimits = FlashLimits {
        head_dims: &[128, 256, 512],
        query_groups: 8,
        simdgroups: 4,
    };

    #[test]
    fn executes_attention_schedule_defaults_to_neutral_and_separates_identity() {
        let asked = AttentionSchedule {
            simdgroups: Some(4),
            ..AttentionSchedule::NEUTRAL
        };

        assert_eq!(
            Executes::BASE.attention_schedule,
            AttentionSchedule::NEUTRAL
        );
        assert_eq!(Executes::CPU.attention_schedule, AttentionSchedule::NEUTRAL);
        assert_ne!(
            Executes::BASE,
            Executes::BASE.with_attention_schedule(asked)
        );
        assert_eq!(
            Executes::BASE
                .with_attention_schedule(asked)
                .with(Form::CachedAttention)
                .attention_schedule,
            asked
        );
    }

    #[test]
    fn executes_attention_schedule_intersect_keeps_agreement_and_falls_back_to_legacy() {
        let four_groups = AttentionSchedule {
            simdgroups: Some(4),
            flash: FlashSchedule::Always,
            ..AttentionSchedule::NEUTRAL
        };
        let eight_groups = AttentionSchedule {
            simdgroups: Some(8),
            whole_plane_row_tiled: false,
            ..four_groups
        };

        let both = four_groups.intersect(eight_groups);

        assert_eq!(both.simdgroups, None);
        assert_eq!(both.flash, FlashSchedule::Always);
        assert!(!both.whole_plane_row_tiled);
        assert_eq!(
            four_groups.intersect(AttentionSchedule::NEUTRAL).flash,
            FlashSchedule::Off
        );
    }

    #[test]
    fn executes_flash_limits_intersect_to_none_when_the_devices_disagree() {
        let wider = FlashLimits {
            head_dims: &[128, 256],
            ..APPLE_FLASH
        };

        assert_eq!(APPLE_FLASH.intersect(APPLE_FLASH), Some(APPLE_FLASH));
        assert_eq!(APPLE_FLASH.intersect(wider), None);
        let with_flash = AttentionLimits {
            flash: Some(APPLE_FLASH),
            ..APPLE_ATTENTION
        };
        assert_eq!(with_flash.intersect(APPLE_ATTENTION).flash, None);
    }

    #[test]
    fn executes_attention_facts_default_to_none_and_separate_identity() {
        assert_eq!(Executes::BASE.attention, None);
        assert_eq!(Executes::CPU.attention, None);
        let granted = Executes::BASE.with_attention(APPLE_ATTENTION);
        assert_eq!(granted.attention, Some(APPLE_ATTENTION));
        assert_ne!(Executes::BASE, granted);
    }

    #[test]
    fn executes_attention_intersect_takes_smaller_budget_larger_floor_and_none_when_either_is_none()
    {
        let tight = AttentionLimits {
            threadgroup_memory_bytes: 16384,
            rows_mma_min_query_rows: 16,
            splits_max: 16,
            ..APPLE_ATTENTION
        };

        let both = Executes::BASE
            .with_attention(APPLE_ATTENTION)
            .intersect(Executes::BASE.with_attention(tight));
        let one = Executes::BASE
            .with_attention(APPLE_ATTENTION)
            .intersect(Executes::BASE);

        assert_eq!(both.attention, Some(tight));
        assert_eq!(one.attention, None);
    }

    #[test]
    fn executes_reduce_facts_default_to_none_and_separate_identity() {
        assert_eq!(Executes::BASE.reduce, None);
        assert_eq!(Executes::CPU.reduce, None);
        assert_ne!(Executes::BASE, Executes::BASE.with_reduce(APPLE_REDUCE));
    }

    #[test]
    fn executes_reduce_intersect_takes_narrower_tree_and_keeps_zero_as_disabled() {
        let narrow = ReduceLimits {
            tree_width: Some(16),
            serial_min_outputs: 0,
            serial_only: true,
            ..APPLE_REDUCE
        };
        let both = APPLE_REDUCE.intersect(narrow);
        assert_eq!(both.tree_width, Some(16));
        assert_eq!(both.serial_min_outputs, 65536);
        assert!(both.serial_only);
        let none = Executes::BASE.intersect(Executes::BASE.with_reduce(APPLE_REDUCE));
        assert_eq!(none.reduce, None);
    }

    #[test]
    fn executes_schedule_facts_default_to_none_and_intersect_to_the_narrower_device() {
        let wide = Executes::BASE
            .with_wave_width(Some(64))
            .with_multiprocessors(Some(108))
            .with_stage_budget_bytes(Some(4096));
        let narrow = Executes::BASE
            .with_wave_width(Some(32))
            .with_stage_budget_bytes(Some(2048))
            .with_activation_rows_per_fold(Some(4));
        let wide = wide.with_activation_rows_per_fold(Some(8));
        let both = wide.intersect(narrow);
        assert_eq!(Executes::CPU.activation_rows_per_fold, None);
        assert_eq!(both.activation_rows_per_fold, Some(4));
        assert_eq!(Executes::CPU.wave_width, None);
        assert_eq!(Executes::CPU.multiprocessors, None);
        assert_eq!(Executes::CPU.stage_budget_bytes, None);
        assert_ne!(Executes::BASE, wide);
        assert_eq!(both.wave_width, Some(32));
        assert_eq!(both.multiprocessors, None);
        assert_eq!(both.stage_budget_bytes, Some(2048));
    }
    #[test]
    fn executes_packed_row_geometry_facts_default_to_none_and_intersect_to_the_smaller() {
        let wide = Executes::BASE
            .with_packed_k_split_max(Some(8))
            .with_packed_rows_ksplit(Some(4))
            .with_packed_row_simdgroups(Some(4))
            .with_packed_lane_run_bytes(Some(16))
            .with_packed_scalar_run(Some(8));
        let narrow = Executes::BASE
            .with_packed_k_split_max(Some(4))
            .with_packed_rows_ksplit(Some(2))
            .with_packed_row_simdgroups(Some(2))
            .with_packed_lane_run_bytes(Some(0))
            .with_packed_scalar_run(Some(4));
        let both = wide.intersect(narrow);
        assert_eq!(Executes::CPU.packed_k_split_max, None);
        assert_eq!(Executes::CPU.packed_rows_ksplit, None);
        assert_eq!(Executes::CPU.packed_row_simdgroups, None);
        assert_eq!(Executes::CPU.packed_lane_run_bytes, None);
        assert_eq!(Executes::CPU.packed_scalar_run, None);
        assert_ne!(Executes::BASE, wide);
        assert_eq!(both.packed_k_split_max, Some(4));
        assert_eq!(both.packed_rows_ksplit, Some(2));
        assert_eq!(both.packed_row_simdgroups, Some(2));
        assert_eq!(both.packed_lane_run_bytes, Some(0));
        assert_eq!(both.packed_scalar_run, Some(4));
        let unknown = wide.intersect(Executes::BASE);
        assert_eq!(unknown.packed_k_split_max, None);
        assert_eq!(unknown.packed_scalar_run, None);
        assert_eq!(unknown.packed_row_simdgroups, None);
        assert_eq!(wide.with(Form::Reduce).packed_rows_ksplit, Some(4));
        assert_eq!(wide.with(Form::Reduce).packed_row_simdgroups, Some(4));
    }

    #[test]
    fn executes_attention_group_threads_default_to_none_and_intersect_to_the_smaller() {
        let wide = Executes::BASE.with_attention_group_threads_max(Some(1024));
        let narrow = Executes::BASE.with_attention_group_threads_max(Some(512));

        let both = wide.intersect(narrow);

        assert_eq!(Executes::CPU.attention_group_threads_max, None);
        assert_eq!(Executes::BASE.attention_group_threads_max, None);
        assert_ne!(Executes::BASE, wide);
        assert_eq!(both.attention_group_threads_max, Some(512));
        assert_eq!(
            wide.intersect(Executes::BASE).attention_group_threads_max,
            None
        );
        assert_eq!(
            wide.with(Form::Reduce).attention_group_threads_max,
            Some(1024)
        );
    }

    #[test]
    fn executes_elementwise_plan_facts_default_to_none_and_intersect_to_the_narrower_window() {
        let wide = Executes::BASE
            .with_elementwise_coordinate_bytes(Some(8))
            .with_elementwise_reciprocal_window(Some(1024), Some(1 << 22));
        let narrow = Executes::BASE
            .with_elementwise_coordinate_bytes(Some(4))
            .with_elementwise_reciprocal_window(Some(4096), Some(1 << 20));
        let both = wide.intersect(narrow);
        assert_eq!(Executes::CPU.elementwise_coordinate_bytes, None);
        assert_eq!(Executes::CPU.elementwise_reciprocal_min, None);
        assert_eq!(Executes::CPU.elementwise_reciprocal_max, None);
        assert_ne!(Executes::BASE, wide);
        assert_eq!(both.elementwise_coordinate_bytes, Some(4));
        assert_eq!(both.elementwise_reciprocal_min, Some(4096));
        assert_eq!(both.elementwise_reciprocal_max, Some(1 << 20));
        let unknown = wide.intersect(Executes::BASE);
        assert_eq!(unknown.elementwise_coordinate_bytes, None);
        assert_eq!(unknown.elementwise_reciprocal_min, None);
        assert_eq!(
            wide.with(Form::Reduce).elementwise_reciprocal_max,
            Some(1 << 22)
        );
    }

    #[test]
    fn executes_intersect_keeps_a_refusal_from_either_side_for_unsafe_sources_and_tiled_formats() {
        let (first, second) = (NumericFormat::ALL[0], NumericFormat::ALL[1]);
        let cells = [(false, false), (false, true), (true, false), (true, true)];
        for (left_unsafe, right_unsafe) in cells {
            let left = Executes::BASE.with_unsafe_expert_sources(left_unsafe);
            let right = Executes::BASE.with_unsafe_expert_sources(right_unsafe);
            assert_eq!(
                left.intersect(right).unsafe_expert_sources,
                left_unsafe || right_unsafe,
                "unsafe left {left_unsafe} right {right_unsafe}"
            );
        }
        let sides = [&[][..], &[first][..], &[second][..], &[first, second][..]];
        for left_formats in sides {
            for right_formats in sides {
                let left = Executes::BASE.with_tiled_gemm_disabled(left_formats);
                let right = Executes::BASE.with_tiled_gemm_disabled(right_formats);
                let both = left.intersect(right);
                for format in [first, second] {
                    assert_eq!(
                        both.tiled_gemm_disables(&format),
                        left_formats.contains(&format) || right_formats.contains(&format),
                        "left {left_formats:?} right {right_formats:?} format {format:?}"
                    );
                }
            }
        }
        assert_eq!(Executes::BASE.tiled_gemm_disabled, 0);
    }

    #[test]
    fn executes_hardware_facts_default_empty_and_intersect_by_mask_and_word_equality() {
        let (first, second, third) = (HARDWARE[0], HARDWARE[1], HARDWARE[2]);
        let wide = Executes::BASE
            .with_hardware_rows(0b011)
            .with_word_layout(Some(first));
        let narrow = Executes::BASE
            .with_hardware_rows(0b110)
            .with_word_layout(Some(first));
        let other_word = narrow.with_word_layout(Some(third));
        assert_eq!(Executes::CPU.hardware_rows, ALL_HARDWARE_ROWS);
        assert_eq!(Executes::CPU.word_layout, None);
        assert_ne!(Executes::BASE, wide);
        assert_eq!(wide.intersect(narrow).hardware_rows, 0b010);
        assert_eq!(wide.intersect(narrow).word_layout, Some(first));
        assert_eq!(wide.intersect(other_word).word_layout, None);
        assert_eq!(wide.intersect(Executes::BASE).word_layout, None);
        assert_eq!(wide.with(Form::Reduce).hardware_rows, wide.hardware_rows);
        assert_ne!(first, second);
    }

    #[test]
    fn executes_buffer_facts_default_empty_and_intersect_by_mask() {
        let wide = Executes::BASE.with_buffer_rows(0b011);
        let narrow = Executes::BASE.with_buffer_rows(0b110);
        assert_eq!(Executes::CPU.buffer_rows, ALL_HARDWARE_ROWS);
        assert_eq!(Executes::BASE.buffer_rows, 0);
        assert_eq!(wide.intersect(narrow).buffer_rows, 0b010);
        assert_eq!(wide.intersect(Executes::BASE).buffer_rows, 0);
        assert_eq!(wide.with(Form::Reduce).buffer_rows, wide.buffer_rows);
    }

    #[test]
    fn executes_buffer_row_answers_its_own_row_else_the_word_and_nothing_when_unsaid() {
        let row = HARDWARE[1];
        let spelled = FloatLayout {
            bias_override: Some(row.bias()),
            ..row
        };
        let device = Executes::BASE
            .with_buffer_rows(0b010)
            .with_word_layout(Some(HARDWARE[0]));
        assert_ne!(spelled, row);
        assert_eq!(device.buffer_row(&spelled), Some(row));
        assert_eq!(device.buffer_row(&HARDWARE[2]), Some(HARDWARE[0]));
        assert_eq!(device.with_word_layout(None).buffer_row(&HARDWARE[2]), None);
        assert_eq!(
            Executes::BASE
                .with_word_layout(Some(HARDWARE[0]))
                .buffer_row(&row),
            None
        );
    }

    #[test]
    fn executes_computes_in_answers_the_table_row_for_a_row_the_device_has() {
        let row = HARDWARE[1];
        let spelled = FloatLayout {
            bias_override: Some(row.bias()),
            ..row
        };
        let device = Executes::BASE
            .with_hardware_rows(0b010)
            .with_word_layout(Some(HARDWARE[0]));
        assert_ne!(spelled, row);
        assert_eq!(device.computes_in(&spelled), Some(row));
        assert_eq!(device.computes_in(&HARDWARE[2]), None);
        assert_eq!(Executes::BASE.computes_in(&row), None);
        assert!(device.is_word(&HARDWARE[0]));
        assert!(!device.is_word(&row));
        assert!(!Executes::BASE.is_word(&HARDWARE[0]));
    }

    use crate::op::{Extent, NodeId, Op, Reduce, ReduceInit, ScalarOp, append};
    use crate::shape::infer;

    fn scalar_op(kind: BoundOpKind) -> BoundOp {
        BoundOp::new(NodeId(0), DType::FLOAT32, Vec::new(), kind)
    }

    fn bound_reduce(keep: Keep) -> BoundOp {
        let mut program = Vec::new();
        let source = append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: vec![Extent::Static(8)],
                name: None,
            },
        );
        let last = append(
            &mut program,
            Op::Reduce(Reduce {
                dtype: DType::FLOAT32,
                body: ScalarOp::Add,
                init: ReduceInit::Zero,
                operand: source,
                in_map: IndexMap::Affine(map::projection(1, &[0])),
                out_map: IndexMap::Affine(map::projection(1, &[0])),
                keep,
                name: None,
            }),
        );
        let shapes = infer(&program, &[]).expect("a static reduce infers");
        bind(&program, &shapes, &[last], NumericPolicy::default())
            .expect("a static reduce binds")
            .pop()
            .expect("the reduce binds to one op")
    }

    fn bound_elementwise() -> BoundOp {
        let mut program = Vec::new();
        let source = append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: vec![Extent::Static(64)],
                name: None,
            },
        );
        let activated = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Tanh,
                operands: vec![(source, IndexMap::Affine(map::projection(1, &[0])))],
                name: None,
            },
        );
        let shapes = infer(&program, &[]).expect("a static elementwise infers");
        bind(&program, &shapes, &[activated], NumericPolicy::default())
            .expect("a static elementwise binds")
            .pop()
            .expect("the elementwise binds to one op")
    }

    fn cached_attention() -> BoundOp {
        scalar_op(BoundOpKind::CachedAttention {
            operands: Vec::new(),
            query_rows: 1,
            cached_key_rows: 5,
            new_key_rows: 1,
            kv_heads: 1,
            query_groups: 8,
            head_dim: 256,
            rotary_dim: 256,
            scale: 1.0,
            cached_lower_inclusive: i64::MIN,
            new_upper_inclusive: 0,
            arithmetic: crate::bind::CachedAttentionArithmetic::OnlineF32,
            attention_sink: false,
            planes: crate::bind::ScorePlanes::Paired,
        })
    }

    fn whole_attention() -> BoundOp {
        scalar_op(BoundOpKind::CachedAttention {
            operands: Vec::new(),
            query_rows: 3,
            cached_key_rows: 0,
            new_key_rows: 5,
            kv_heads: 6,
            query_groups: 1,
            head_dim: 64,
            rotary_dim: 64,
            scale: 0.125,
            cached_lower_inclusive: i64::MIN,
            new_upper_inclusive: 5,
            arithmetic: crate::bind::CachedAttentionArithmetic::default(),
            attention_sink: false,
            planes: crate::bind::ScorePlanes::Whole,
        })
    }

    #[test]
    fn whole_attention_is_its_own_form_that_paired_only_backends_refuse() {
        assert_eq!(form_of(&whole_attention().kind), Form::WholeAttention);
        assert_eq!(Executes::CPU.admit(&whole_attention()), Ok(()));
        let paired_only = Executes::CPU.without(Form::WholeAttention);
        assert_eq!(
            paired_only.admit(&whole_attention()),
            Err(Refusal::Form(Form::WholeAttention))
        );
        assert_eq!(paired_only.admit(&cached_attention()), Ok(()));
    }

    fn constructible_ops() -> Vec<(Form, BoundOp)> {
        vec![
            (Form::Elementwise, bound_elementwise()),
            (Form::Reduce, bound_reduce(Keep::Reduce)),
            (Form::Scan, bound_reduce(Keep::Scan)),
            (Form::Iota, scalar_op(BoundOpKind::Iota)),
            (
                Form::Constant,
                scalar_op(BoundOpKind::Constant { value: 0.5 }),
            ),
            (Form::CachedAttention, cached_attention()),
        ]
    }

    #[test]
    fn form_set_grants_a_subset_and_names_what_is_missing() {
        let have = FormSet::BASE.with(Form::MoeTopK);
        let want = FormSet::EMPTY
            .with(Form::MoeTopK)
            .with(Form::CachedAttention);

        assert!(have.grants(FormSet::BASE));
        assert!(!have.grants(want));
        assert_eq!(
            have.missing(want),
            FormSet::EMPTY.with(Form::CachedAttention)
        );
        assert!(have.missing(FormSet::BASE).is_empty());
    }

    #[test]
    fn form_set_without_removes_only_the_named_form() {
        let trimmed = Executes::CPU.forms.without(Form::Scan);

        assert!(!trimmed.contains(Form::Scan));
        assert!(trimmed.contains(Form::Reduce));
        assert!(Executes::CPU.forms.grants(trimmed));
    }

    #[test]
    fn cpu_admits_every_constructible_kind_and_holds_every_form() {
        for (form, op) in constructible_ops() {
            assert_eq!(
                form_of(&op.kind),
                form,
                "{form:?} fixture maps to its own form"
            );
            assert_eq!(Executes::CPU.admit(&op), Ok(()), "{form:?}");
        }
        for form in [
            Form::ElementwiseTwin,
            Form::ReduceEpilogue,
            Form::ReduceBroadcastEpilogue,
            Form::RoundBatchedReduce,
            Form::BlockQuantize,
            Form::CachedSoftmaxWeights,
            Form::AttentionSink,
            Form::GatedDeltaNet,
            Form::MoeTopK,
            Form::TopFractionSelect,
        ] {
            assert!(Executes::CPU.forms.contains(form), "{form:?}");
        }
    }

    #[test]
    fn base_refuses_cached_attention_with_its_form() {
        assert_eq!(
            Executes::BASE.admit(&cached_attention()),
            Err(Refusal::Form(Form::CachedAttention))
        );
        assert_eq!(Executes::BASE.admit(&bound_elementwise()), Ok(()));
    }

    #[test]
    fn intersect_keeps_only_forms_both_sides_render() {
        let narrowed = Executes::CPU.intersect(Executes::BASE.with(Form::MoeTopK));

        assert!(narrowed.forms.contains(Form::MoeTopK));
        assert!(!narrowed.forms.contains(Form::CachedAttention));
    }

    #[test]
    fn unified_memory_executes_is_the_default() {
        assert_eq!(Executes::CPU.memory(), DeviceMemory::Unified);
        assert_eq!(Executes::BASE.memory(), DeviceMemory::Unified);

        let discrete = Executes::BASE
            .with(Form::MoeTopK)
            .with_memory(DeviceMemory::Separate);
        assert_eq!(discrete.memory(), DeviceMemory::Separate);
        assert!(discrete.forms.contains(Form::MoeTopK));
        assert_ne!(discrete, Executes::BASE.with(Form::MoeTopK));
        assert_eq!(
            discrete.intersect(Executes::CPU).memory(),
            DeviceMemory::Separate
        );
    }
}
