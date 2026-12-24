use alloc::format;
use alloc::vec::Vec;

use proxima_numeric::block_layout::{BlockLayout, Field};
use proxima_numeric::float_layout::FloatLayout;
use proxima_numeric::row_block::{native_field_admitted, one_byte_codes, plane_read_admitted};
use proxima_numeric::{DType, LevelFormat, LevelTable, RowBlockShape, row_block_shape};
use proxima_tensor::{
    BoundOp, BoundOpKind, ContractionLimits, Executes, Form, Keep, PackedRowBody,
    PackedRowReference,
};
pub use proxima_tensor::PackedRowBlock;

use super::token_split::{
    axes_fold_contiguously, routed_axes_leave_one_token_row, split_token_feature_axes,
};
use super::{
    Codec, gather_count, is_plain_product_reduce, legacy_super_block_arm, lone_packed_weight,
};
use crate::error::EmitError;

/// Elements one `Q4_K` super-block carries. Shared by `Q5_K`/`Q6_K` too —
/// the whole K-quant super-block family is 256 elements wide
/// (`proxima-tensor/src/cpu.rs`'s own doc on its `Q6K_BLOCK_BYTES` makes the
/// same point); only the packed BYTE width differs per codec.
pub const Q4K_BLOCK_ELEMENTS: usize = proxima_gguf::quant::q4_k::QK_K;

/// Product of `block.token_axes`' extents -- `1` when empty (no distinct
/// token axis, or the split did not apply), matching an ordinary product
/// over zero terms. `push_packed_row_blocked_body`'s own branch on
/// whether this exceeds `1` is the single decision point for which kernel
/// body shape gets emitted; `kernel_cache_key` and the dispatch-geometry
/// functions below all re-derive the identical value from the identical
/// block so none of them can drift from what the body actually emits.
pub(crate) fn packed_row_block_token_total(block: &PackedRowBlock, extents: &[u64]) -> u64 {
    block
        .token_axes
        .iter()
        .map(|&axis| extents[axis as usize])
        .product()
}

/// Why a given [`BoundOp`] did NOT take the row-blocked packed kernel —
/// `classify_packed_row_block`'s error arm, one variant per gate in that
/// function's own condition order. `#[non_exhaustive]` so a new gate added
/// later is a compile error at every match site instead of a silently
/// unmatched `_`. Always compiled (not feature-gated itself) so
/// `classify_packed_row_block` — called from the unconditional emit path
/// — never needs a second copy of these seven conditions; only the public
/// accessor `diagnose_packed_row_block` is gated behind `instrument`, this
/// crate's diagnostic-only feature (see
/// `crate::metal::execute_plan_op_timed`'s own doc for why diagnostics
/// live behind that gate).
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum PackedRowBlockRejection {
    /// `reduce_is_cooperative` is false — not `Add`/`Multiply`/`Maximum`/
    /// `Minimum`, or the op gathers.
    NotCooperativeReduce,
    /// Not a `Reduce { keep: Keep::Reduce, .. }` at all.
    NotReduceKeepReduce,
    /// `quantized.len() != 2` — not a two-operand (weight, activation) op.
    OperandCountNotTwo,
    /// Neither exactly zero nor exactly one operand is packed.
    NotExactlyOnePackedOperand,
    /// Gathered packed weights need the opt-in gathered row renderer; the
    /// default build keeps the generic cooperative gather-aware path until
    /// `metal-gathered-packed-row` has been enabled and measured.
    GatheredOperand,
    /// The packed operand's codec is not in the codec table of the path that
    /// asked: `row_block_extent_multiple` for the row-blocked kernel (the
    /// K-quant family plus [`Codec::Q8_0`]/[`Codec::Q4_0`], whose eight
    /// contiguous 32-element blocks span exactly one 256-element super-block, see
    /// `block_super_element_msl`), or the
    /// `tiled_decode` descriptions for the tiled and expert-grouped GEMM. Every
    /// other codec always takes the fully generic per-element path, which stays a decline: the
    /// cooperative kernel serves every 32-element block format outside the table. Checked by
    /// WHITELISTING the admitted variants rather than blacklisting one codec by
    /// `==` -- an equality check against one codec silently admits any OTHER
    /// codec whose extent happens to be a multiple of the block
    /// (`docs/discipline.md`'s own landmine: `Q8_0`'s addition was caught only
    /// because this was rewritten as a match).
    NotKQuantCodec,
    /// The reduce folds ZERO axes into its output — degenerate, never
    /// observed on a real matmul (kept so the match stays exhaustive over
    /// every way `reduce_dims` (`reduction_dims`) can come back empty).
    NotExactlyOneReduceDim { reduce_dims: Vec<u16> },
    /// More than one reduce dim, but they do NOT nest contiguously for both
    /// operands (see `classify_packed_row_block`'s own doc for the
    /// contiguous-fold check this fails) — cannot be treated as one
    /// flattened reduction, so the generic per-element path runs instead.
    ReduceDimsNotContiguous { reduce_dims: Vec<u16> },
    /// A level-set codec has a rendered single-row matvec only; an op that folds more than one
    /// token row takes the generic cooperative or tiled path.
    MultiRowBodyMissing,
    /// A level-set codec has a rendered row-blocked body only for a plain-product f32 reduce
    /// (`level_codec_row_body_rendered`); any other op, a negated product among them, stays a
    /// decline to the cooperative kernel.
    LevelBodyNotRendered,
    /// A unit-scale block codec has a rendered row-blocked body only for a plain-product f32
    /// reduce (`block_codec_row_body_rendered`); any other op runs on the cooperative kernel.
    BlockBodyNotRendered,
    /// `EmitKnobs::packed_row_disable` names the codec: the same-binary A/B control that keeps it on
    /// the generic cooperative kernel.
    RowBlockSwitchedOff,
    /// The packed row renderer binds its plain activation as a float buffer.
    NarrowActivation,
    /// The device admits expert sources its classifier would otherwise reject, which read through
    /// the descriptor-aware element reader the row-blocked pointer hoisting cannot share.
    UnsafeExpertSources,
    /// The packed operand's stride at the innermost reduce dim is not 1.
    NonUnitWeightStride { stride: i64 },
    /// The flattened extent across every reduce dim is not a whole
    /// multiple of the codec table's block: [`Q4K_BLOCK_ELEMENTS`] for the
    /// row-blocked kernel, the codec's `tiled_decode` block for the tiled
    /// and expert-grouped GEMM.
    ExtentNotBlockMultiple { extent: u64 },
}

impl PackedRowBlockRejection {
    /// The missing fit when this reason is one the row-blocked body refuses outright: `Some` for
    /// the one reason naming a shape the op lacks and the row-blocked body requires, `None` for
    /// the fifteen that leave the cooperative kernel correct (reduce dims that do not fold
    /// contiguously among them: it serves them with CPU parity, PROXNUM-775 FIX-36). Those stay
    /// declines until a row-blocked body exists for their shapes. Exhaustive, so a new gate must pick a side.
    #[must_use]
    pub(crate) const fn refusal(&self) -> Option<&'static str> {
        match self {
            Self::NonUnitWeightStride { .. } => {
                Some("a weight whose innermost reduce dim has stride 1")
            }
            Self::ReduceDimsNotContiguous { .. }
            | Self::LevelBodyNotRendered
            | Self::NotKQuantCodec
            | Self::ExtentNotBlockMultiple { .. }
            | Self::MultiRowBodyMissing
            | Self::BlockBodyNotRendered
            | Self::NotCooperativeReduce
            | Self::NotReduceKeepReduce
            | Self::OperandCountNotTwo
            | Self::NotExactlyOnePackedOperand
            | Self::NotExactlyOneReduceDim { .. }
            | Self::GatheredOperand
            | Self::RowBlockSwitchedOff
            | Self::UnsafeExpertSources
            | Self::NarrowActivation => None,
        }
    }
}

/// The missing fit when the device states packed-row facts but no packed rows per simdgroup for
/// the op's codec, so the row-blocked body has no count to fold with.
pub(crate) const NO_PACKED_ROWS_REFUSAL: &str = "device states no packed rows per simdgroup";

/// The error a backend raises for a packed matvec `lower` refused: the op's codec and extents
/// name which op, `reason` names the missing fit. Any other op kind is a render kind mismatch.
#[must_use]
pub(crate) fn packed_row_not_served(op: &BoundOp, reason: &'static str) -> EmitError {
    let Some((_, codec)) = lone_packed_weight(op) else {
        return EmitError::RenderKindMismatch {
            node: op.node,
            expected: "lone packed reduce",
            found: op.kind.name(),
        };
    };
    EmitError::PackedRowNotServed {
        node: op.node,
        codec: format!("{codec:?}"),
        extents: op.extents.clone(),
        reason,
    }
}

/// The row-blocked admission decision, read from the device's `Executes` facts alone: what
/// `lower` runs per op to write [`BoundOp::packed_row_rows`], and what
/// `diagnose_packed_row_block` reports. The unsafe-expert-sources escape hatch, the gathered
/// multi-row grant ([`Form::GatheredPackedRows`]), the word layout of the narrow-activation check
/// and the disabled formats all arrive as facts, never as knobs or cargo features.
pub(crate) fn classify_packed_row_block_facts(
    resolved: &BoundOp,
    quantized: &[Option<Codec>],
    executes: &Executes,
) -> Result<PackedRowBlock, PackedRowBlockRejection> {
    if executes.unsafe_expert_sources {
        return Err(PackedRowBlockRejection::UnsafeExpertSources);
    }
    let block = classify_packed_row_block_with(
        resolved,
        quantized,
        executes.forms.contains(Form::GatheredPackedRows),
        |codec| {
            let multiple = row_block_extent_multiple(codec, executes)?;
            // A dense lane run walks complete physical blocks. Its schedule
            // has already proved alignment for all weight row addresses.
            if resolved.packed_row_lane_run_bytes.is_some()
                && resolved.activation_rows_per_fold.is_some_and(|n| n > 1)
                && reference_for(codec, executes).is_none()
                && let Some(layout) = codec.block_layout()
                && one_byte_codes(&layout).is_ok()
                && typed_field_planned(&layout.scale, executes)
            {
                return Some(usize::from(layout.elements));
            }
            Some(multiple)
        },
        executes.contraction,
    )?;
    if crate::bind_plan::routed_product_activation(resolved).is_some()
        && !activation_buffer_is_word(
            resolved.routed_activation_dtype.unwrap_or(resolved.dtype),
            executes,
        )
    {
        return Err(PackedRowBlockRejection::NarrowActivation);
    }
    if matches!(block.codec, Codec::Levels(_))
        && packed_row_block_token_total(&block, &resolved.extents) > 1
    {
        return Err(PackedRowBlockRejection::MultiRowBodyMissing);
    }
    if matches!(block.codec, Codec::Levels(_))
        && !level_row_body_rendered(resolved, &block, executes)
    {
        return Err(PackedRowBlockRejection::LevelBodyNotRendered);
    }
    if block_rendered_elements(block.codec, executes).is_some() {
        if let Some(layout) = proxima_numeric::run_plan::AffineRun::layout(block.codec) {
            let (_, weight, lookup, ..) = &resolved.operands()[block.weight];
            let group = i64::from(layout.elements);
            let activation = &resolved.operands()[block.other];
            let shared = packed_row_block_token_total(&block, &resolved.extents) > 1;
            if !resolved.reduce_folds_as_tree
                || (shared && (lookup.is_some()
                    || block.feature_axes.iter().any(|&axis| activation.1.stride(axis) != 0)))
                || weight.base % group != 0
                || lookup.as_ref().is_some_and(|map| map.element_stride % group != 0)
                || block.feature_axes.iter().any(|&axis| weight.stride(axis) % group != 0)
                || activation.2.is_some()
                || activation.1.stride(block.reduce_dim as u16) != 1
            {
                return Err(PackedRowBlockRejection::BlockBodyNotRendered);
            }
        } else if packed_row_block_token_total(&block, &resolved.extents) > 1 {
            return Err(PackedRowBlockRejection::MultiRowBodyMissing);
        }
        if !block_row_body_rendered(resolved, &block, executes) {
            return Err(PackedRowBlockRejection::BlockBodyNotRendered);
        }
    }
    if executes.packed_row_disables(&block.codec) {
        return Err(PackedRowBlockRejection::RowBlockSwitchedOff);
    }
    Ok(block)
}

/// Whether a device buffer of the activation's dtype holds the word row (`Executes::buffer_row`,
/// `Executes::word_layout`): the packed row renderer binds its plain activation as a word buffer.
/// A device that has stated no buffer rows holds none.
pub(crate) fn activation_buffer_is_word(dtype: DType, executes: &Executes) -> bool {
    let layout = match dtype {
        DType::Layout(layout) => Some(layout),
        _ => executes.word_layout,
    };
    layout
        .and_then(|layout| executes.buffer_row(&layout))
        .is_some_and(|row| executes.is_word(&row))
}

/// Whether the multi-row packed matvec hoists this op's block header decode: a classified
/// multi-row packed block whose format the device hoists, over a word-buffered layout output,
/// an ungathered weight and an unformatted activation, in a plain product reduce.
pub(crate) fn packed_row_header_hoist(op: &BoundOp, executes: &Executes) -> bool {
    let Some(block) = &op.packed_row_block else {
        return false;
    };
    if packed_row_block_token_total(block, &op.extents) <= 1 {
        return false;
    }
    if !executes.header_hoists(&block.codec) {
        return false;
    }
    if !matches!(op.dtype, DType::Layout(_)) || !activation_buffer_is_word(op.dtype, executes) {
        return false;
    }
    if op.operands()[block.weight].2.is_some() {
        return false;
    }
    if op
        .operand_formats()
        .nth(block.other)
        .is_some_and(|format| format.is_some())
    {
        return false;
    }
    let BoundOpKind::Reduce { reduce_op, .. } = &op.kind else {
        return false;
    };
    is_plain_product_reduce(op, *reduce_op, block.weight, block.other)
}

fn dtype_is_word(dtype: DType, executes: &Executes) -> bool {
    matches!(dtype, DType::Layout(layout) if executes.is_word(&layout))
}

pub(crate) fn block_row_body_rendered(
    resolved: &BoundOp,
    block: &PackedRowBlock,
    executes: &Executes,
) -> bool {
    let BoundOpKind::Reduce { reduce_op, .. } = &resolved.kind else {
        return false;
    };
    block_codec_row_body_rendered(
        is_plain_product_reduce(resolved, *reduce_op, block.weight, block.other),
        dtype_is_word(resolved.dtype, executes),
    )
}

pub(crate) fn level_row_body_rendered(
    resolved: &BoundOp,
    block: &PackedRowBlock,
    executes: &Executes,
) -> bool {
    let BoundOpKind::Reduce { reduce_op, .. } = &resolved.kind else {
        return false;
    };
    level_codec_row_body_rendered(
        is_plain_product_reduce(resolved, *reduce_op, block.weight, block.other),
        dtype_is_word(resolved.dtype, executes),
        executes,
    )
}

/// The codec table of the row-blocked packed kernel: `Some(n)` when its lane
/// math serves the codec, `n` being the reduce-extent multiple that math needs.
/// Every admitted codec reads through the 256-element super-block addressing
/// span (`Q8_0` and `Q4_0` as eight real blocks), so `n` is
/// [`Q4K_BLOCK_ELEMENTS`] for all of them. Exhaustive over [`Codec`], so a new
/// codec forces a decision here instead of slipping through.
pub(crate) fn row_block_extent_multiple(codec: Codec, executes: &Executes) -> Option<usize> {
    match codec {
        Codec::Levels(format) if level_row_block_elements(&format).is_some() => {
            level_row_block_elements(&format)
        }
        _ if legacy_super_block_arm(codec) => Some(Q4K_BLOCK_ELEMENTS),
        _ => block_rendered_elements(codec, executes),
    }
}

/// The block elements of a codec the layout-rendered `CodeRead::Planes` body serves: a unit-scale
/// `RowBlockShape::Block` whose plane read `plane_read_planned` accepts, outside the legacy
/// arms and the level formats (which read through their level table, not the planes). The reduce
/// extent need only be a multiple of this, not of 256. Admission here and the emitted body both
/// derive from this one decision.
pub(crate) fn block_rendered_elements(codec: Codec, executes: &Executes) -> Option<usize> {
    if let Some(layout) = proxima_numeric::run_plan::AffineRun::layout(codec) {
        return (typed_field_planned(&layout.scale, executes)
            && layout.min.as_ref().is_some_and(|field| typed_field_planned(field, executes))
            && proxima_numeric::run_plan::AffineRun::derive(codec, |_| true).is_some())
            .then_some(usize::from(layout.elements));
    }
    if let Some(layout) = scalar_run_read(codec, executes) {
        let run = usize::try_from(executes.packed_scalar_run?).ok()?;
        return scalar_run_planned(layout, run, executes).then_some(run);
    }
    if legacy_super_block_arm(codec) || matches!(codec, Codec::Levels(_)) {
        return None;
    }
    let Some(RowBlockShape::Block { elements, .. }) = row_block_shape(&codec) else {
        return None;
    };
    let layout = codec.block_layout()?;
    plane_read_planned(&layout, executes).then_some(usize::from(elements))
}

/// Whether a lane can own `run_elements` consecutive weights of `layout`: a nonempty run of whole
/// bytes, in a layout the device computes in.
fn scalar_run_planned(layout: FloatLayout, run_elements: usize, executes: &Executes) -> bool {
    run_elements > 0
        && run_elements
            .checked_mul(usize::from(layout.width()))
            .is_some_and(|bits| bits.is_multiple_of(8))
        && executes.computes_in(&layout).is_some()
}

/// Whether the codes of a unit-scale block read through its planes: the plane read is admitted and
/// the scale, and the min when present, each load as one native value of a layout the device
/// computes in.
fn plane_read_planned(layout: &BlockLayout, executes: &Executes) -> bool {
    plane_read_admitted(layout).is_ok()
        && typed_field_planned(&layout.scale, executes)
        && layout
            .min
            .as_ref()
            .is_none_or(|min| typed_field_planned(min, executes))
}

/// Whether the device plans a native read of `field`: it states a word row, as the other typed-read
/// predicates require (`scalar_run_read`), and computes in the field's layout. A device that states
/// rows without a word row, as the CPU does, plans no typed read.
pub(crate) fn typed_field_planned(field: &Field, executes: &Executes) -> bool {
    native_field_admitted(field).is_ok()
        && executes.word_layout.is_some()
        && executes.computes_in(&field.layout).is_some()
}

/// The level table is one the rendered level matvec can resolve: an explicit or linear ladder, or
/// a signed grid whose sign is a plane bit. The same set as `layout_render`'s
/// `renderable_level_layout`, so admission and the renderer share one predicate.
pub(crate) const fn level_table_rendered(table: &LevelTable) -> bool {
    match table {
        LevelTable::Explicit(_) | LevelTable::Linear { .. } => true,
        LevelTable::SignedGrid {
            sign_table: None,
            lanes,
            ..
        } => *lanes > 0,
        _ => false,
    }
}

/// The scalar float layout the run body reads: `RowBlockShape::Scalar` from `row_block_shape`
/// whose layout the device computes in as a row narrower than its word row
/// (`Executes::computes_in`, `Executes::word_layout`). The run pointer is cast to that row's type,
/// so `Float16` and `BFloat16` take one arm. A scalar the device has no narrow row for stays on
/// the cooperative kernel.
pub(crate) fn scalar_run_read(codec: Codec, executes: &Executes) -> Option<FloatLayout> {
    let (Some(RowBlockShape::Scalar), Codec::Scalar(layout)) = (row_block_shape(&codec), codec)
    else {
        return None;
    };
    let word = executes.word_layout?;
    executes
        .computes_in(&layout)
        .is_some_and(|row| row.width() < word.width())
        .then_some(layout)
}

/// Whether the block body renders the op: a plain-product reduce over real f32 activations.
/// Evaluated by `classify_packed_row_block` (admission) and the packed-row body decision in
/// `packed_row_body` (emission), so a codec is admitted exactly where emission renders it.
pub(crate) const fn block_codec_row_body_rendered(
    plain_product_reduce: bool,
    real_float: bool,
) -> bool {
    plain_product_reduce && real_float
}

/// The reference body the device states for `codec`'s bound layout, matched by layout value.
fn reference_for(codec: Codec, executes: &Executes) -> Option<PackedRowReference> {
    codec.block_layout().and_then(|layout| {
        executes
            .packed_row_references
            .iter()
            .find(|(keyed, _reference)| *keyed == layout)
            .map(|(_keyed, reference)| *reference)
    })
}

/// Whether the flat byte-run body renders the op: a plain-product reduce over real f32
/// activations, not in expert source mode, whose layout is the whole-byte run the flat form
/// plans (one byte per code under one scale, the scale read as one planned native field).
fn flat_byte_run_rendered(
    codec: Codec,
    executes: &Executes,
    plain_product_reduce: bool,
    real_float: bool,
    expert_source_mode: bool,
) -> bool {
    codec
        .block_layout()
        .is_some_and(|layout| {
            one_byte_codes(&layout).is_ok() && typed_field_planned(&layout.scale, executes)
        })
        && plain_product_reduce
        && real_float
        && !expert_source_mode
}

/// The single-row body for a packed-row block: the reference kinds win on a plain product over
/// real f32 activations (the paired flat block keeps no expert veto), then the flat byte-run,
/// then the plane and level bodies, else the generic lane spread.
pub(crate) fn packed_row_body(
    resolved: &BoundOp,
    block: &PackedRowBlock,
    executes: &Executes,
) -> PackedRowBody {
    let BoundOpKind::Reduce { reduce_op, .. } = &resolved.kind else {
        return PackedRowBody::GenericLaneSpread;
    };
    let plain_product_reduce =
        is_plain_product_reduce(resolved, *reduce_op, block.weight, block.other);
    let real_float = executes
        .word_layout
        .is_some_and(|word| resolved.dtype == DType::Layout(word));
    let expert_source_mode = executes.unsafe_expert_sources;
    let reference = reference_for(block.codec, executes);
    let plain_reference = plain_product_reduce && real_float && !expert_source_mode;
    if plain_reference
        && let Some(kind) = reference
        && matches!(
            kind,
            PackedRowReference::SubBlock | PackedRowReference::HighPlanePort
        )
    {
        return PackedRowBody::Reference(kind);
    }
    let flat_pair = reference == Some(PackedRowReference::FlatPair)
        && plain_product_reduce
        && real_float;
    if !flat_pair
        && flat_byte_run_rendered(
            block.codec,
            executes,
            plain_product_reduce,
            real_float,
            expert_source_mode,
        )
    {
        return PackedRowBody::FlatByteRun;
    }
    if flat_pair {
        return PackedRowBody::Reference(PackedRowReference::FlatPair);
    }
    if block_rendered_elements(block.codec, executes).is_some()
        && block_codec_row_body_rendered(plain_product_reduce, real_float)
        && !expert_source_mode
    {
        return PackedRowBody::Planes;
    }
    if matches!(block.codec, Codec::Levels(_))
        && !expert_source_mode
        && level_codec_row_body_rendered(plain_product_reduce, real_float, executes)
    {
        return PackedRowBody::Levels;
    }
    PackedRowBody::GenericLaneSpread
}

/// The reduce-extent multiple of a level-set format the row-blocked kernel renders: one block of
/// its packed layout. Decided by the properties `level_matvec_msl` covers (an explicit ladder or a signed
/// grid with a per-element sign plane, sub-block scales, no block min) and never by a format name, so a refusal there is a refusal here.
const fn level_row_block_elements(format: &LevelFormat) -> Option<usize> {
    let layout = format.packing();
    let ladder = level_table_rendered(&format.levels);
    let scaled_sub_blocks = matches!(layout.sub, Some(sub) if sub.min.is_none());
    if ladder && scaled_sub_blocks && layout.min.is_none() && layout.scale_runs.is_none() {
        Some(layout.elements as usize)
    } else {
        None
    }
}

/// `classify_packed_row_block` with the multi-row gathered rejection
/// optionally lifted and the codec table swapped: `admit_gathered_rows` is only
/// ever `true` from `tiled_contraction_tile_for`, whose expert-grouped path selects
/// the tokens that share one expert itself and so never reuses a weight row
/// across tokens that route elsewhere, and `extent_multiple` is the calling
/// path's own codec table ([`row_block_extent_multiple`] here,
/// `tiled_gemm_extent_multiple` there): the structure checks below (one packed
/// operand, contiguous reduce, unit weight stride, token and feature split)
/// are the same for both, only which codecs and which extent multiple differ.
pub(crate) fn classify_packed_row_block_with(
    resolved: &BoundOp,
    quantized: &[Option<Codec>],
    admit_gathered_rows: bool,
    extent_multiple: impl Fn(Codec) -> Option<usize>,
    contraction: Option<ContractionLimits>,
) -> Result<PackedRowBlock, PackedRowBlockRejection> {
    if !resolved.reduce_admits_tree {
        return Err(PackedRowBlockRejection::NotCooperativeReduce);
    }
    let BoundOpKind::Reduce {
        keep: Keep::Reduce,
        output_axes,
        out_layout,
        ..
    } = &resolved.kind
    else {
        return Err(PackedRowBlockRejection::NotReduceKeepReduce);
    };
    let (weight, codec) = match quantized {
        [Some(codec), None] => (0, *codec),
        [None, Some(codec)] => (1, *codec),
        [_, _] => return Err(PackedRowBlockRejection::NotExactlyOnePackedOperand),
        _ => return Err(PackedRowBlockRejection::OperandCountNotTwo),
    };
    let Some(block_multiple) = extent_multiple(codec) else {
        return Err(PackedRowBlockRejection::NotKQuantCodec);
    };
    let other = 1 - weight;
    let axes = || (0..resolved.extents.len() as u16).filter(|dim| !output_axes.contains(dim));
    let mut dims = axes();
    let Some(mut innermost) = dims.next() else {
        return Err(PackedRowBlockRejection::NotExactlyOneReduceDim {
            reduce_dims: Vec::new(),
        });
    };
    // The kernel advances both operands with one stride each. Prove the
    // adjacent pitches as we walk, retaining axes only for a diagnostic.
    let mut extent = resolved.extents[usize::from(innermost)];
    for inner in dims {
        let pair = [innermost, inner];
        if ![weight, other].into_iter().all(|slot| {
            axes_fold_contiguously(&pair, &resolved.extents, &resolved.operands()[slot].1)
        }) {
            let mut reduce_dims = Vec::new();
            reduce_dims.extend(axes());
            return Err(PackedRowBlockRejection::ReduceDimsNotContiguous { reduce_dims });
        }
        extent *= resolved.extents[usize::from(inner)];
        innermost = inner;
    }
    // the packed operand must be contiguous along the INNERMOST (fastest)
    // reduce dim (its super-blocks run along `k`), and the flattened extent
    // across every folded reduce dim must be whole super-blocks.
    let stride = resolved.operands()[weight].1.stride(innermost);
    if stride != 1 {
        return Err(PackedRowBlockRejection::NonUnitWeightStride { stride });
    }

    if !(extent as usize).is_multiple_of(block_multiple) {
        return Err(PackedRowBlockRejection::ExtentNotBlockMultiple { extent });
    }
    let weight_layout = &resolved.operands()[weight].1;
    let other_layout = &resolved.operands()[other].1;
    let split = split_token_feature_axes(
        output_axes,
        weight_layout,
        other_layout,
        out_layout,
        &resolved.extents,
    );
    // a declined split reads one token row; the single-row body walks each output element
    let (candidate_token_axes, candidate_feature_axes) = match split {
        Some((token_axes, feature_axes)) => routed_axes_leave_one_token_row(
            resolved,
            weight,
            token_axes,
            feature_axes,
            output_axes,
            contraction,
        ),
        None => output_axes.split_at(0),
    };
    let gathered_token_total = candidate_token_axes
        .iter()
        .map(|&axis| resolved.extents[axis as usize])
        .product::<u64>();
    let gathered_multi_row = gather_count(resolved) != 0 && gathered_token_total > 1;
    if gathered_multi_row && !admit_gathered_rows {
        return Err(PackedRowBlockRejection::GatheredOperand);
    }
    // A routed row's weight IS different per token, so it cannot be shared
    // across the multi-row activation group the way the dense path shares
    // it -- but `push_packed_row_multi_row_body` now re-gathers the
    // expert base per token slot instead of hoisting it once, so a gathered
    // op takes the SAME token/feature split a dense op would: `selected`
    // (and `sequence`) as the token axis, `d_out` as the feature axis. Each
    // token still reads its own expert's slab exactly once -- no row is
    // shared, none is re-fetched per output element.
    let (token_axes, feature_axes) = (
        candidate_token_axes.to_vec(),
        candidate_feature_axes.to_vec(),
    );
    Ok(PackedRowBlock {
        weight,
        other,
        reduce_dim: innermost as usize,
        codec,
        token_axes,
        feature_axes,
    })
}

/// Whether the row-blocked kernel has a rendered body for a level-set codec: the reduce is a plain
/// product, the activations are real f32, and the device grants [`Form::LevelCodecRowBody`]. The one
/// predicate both `classify_packed_row_block` (admission) and the `packed_row_body` decision
/// (emission) evaluate, so a level codec is admitted exactly where emission renders it; every
/// other level-codec op runs on the cooperative kernel. `expert_source_mode` is not an input here:
/// that mode removes the packed operand before classification (`emit_with_expert_sources_mode`)
/// and the env knob is refused in `packed_row_block_admitted`.
pub(crate) const fn level_codec_row_body_rendered(
    plain_product_reduce: bool,
    real_float: bool,
    executes: &Executes,
) -> bool {
    plain_product_reduce && real_float && executes.forms.contains(Form::LevelCodecRowBody)
}

const LEVEL_STAGING_WORD_BYTES: usize = 4;

/// Stage a table when a lane-divergent table exists (`table_bytes > 0`), the copy is whole
/// 32-bit words (`table_bytes % 4 == 0`), the table plus the kernel's other threadgroup
/// memory fits `budget_bytes`, and one block step of reads (`reads_per_lane`) covers each
/// thread's share of the copy (`ceil(words / workgroup_threads)`). `Some(words)` is the
/// staged word count; `None` reads the table in place.
///
/// Worked by hand, at 32 threads, budget 32768, no other threadgroup memory:
/// - 2048 B, 512 words, share 16, reads 32 >= 16 => `Some(512)`
/// - 16 B, 4 words, share 1, reads 8 >= 1 => `Some(4)`
/// - 0 B, no table => `None`
/// - 2050 B, not whole words => `None`
/// - 40000 B, over the budget => `None`
///
/// Composes: [`proxima_numeric::LevelTable::table_bytes`] (the size),
/// [`Executes::stage_budget_bytes`] (the ceiling).
pub(crate) const fn level_stage_words(
    table_bytes: usize,
    other_workgroup_bytes: usize,
    reads_per_lane: usize,
    workgroup_threads: usize,
    budget_bytes: usize,
) -> Option<usize> {
    let words = table_bytes / LEVEL_STAGING_WORD_BYTES;
    let whole_words = table_bytes > 0 && table_bytes.is_multiple_of(LEVEL_STAGING_WORD_BYTES);
    let fits = table_bytes + other_workgroup_bytes <= budget_bytes;
    let amortised = workgroup_threads > 0 && reads_per_lane >= words.div_ceil(workgroup_threads);
    if whole_words && fits && amortised {
        Some(words)
    } else {
        None
    }
}

const LEVEL_RUN_ELEMENTS: usize = 8;
const LEVEL_THREADS_PER_BLOCK: usize = 16;
const SIGNED_GRID_THREADS_PER_BLOCK: usize = 8;
const COVER_BYTE_BITS: u32 = 8;

pub(crate) fn level_run_shape(table: &LevelTable) -> (usize, usize) {
    match table {
        LevelTable::SignedGrid { lanes, .. } => {
            (usize::from(*lanes), SIGNED_GRID_THREADS_PER_BLOCK)
        }
        _ => (LEVEL_RUN_ELEMENTS, LEVEL_THREADS_PER_BLOCK),
    }
}

pub(crate) fn sub_block_cover(
    layout: &BlockLayout,
    grid_lanes: Option<u8>,
    run: usize,
    threads_per_block: usize,
    lanes: usize,
) -> Result<(usize, usize, usize, usize), &'static str> {
    let sub = layout.sub.as_ref().ok_or("no sub-blocks")?;
    require_cover(
        layout.scale_runs.is_none() && layout.multiplier == 1,
        "plain code multiplier",
    )?;
    require_cover(layout.min.is_none() && sub.min.is_none(), "no min")?;
    require_cover(layout.element.packed_radix == 0, "plane coded element")?;
    let scale_plane = sub.scale.low;
    let scale_digit = scale_plane.digits[0];
    let signed_bytes = sub.scale.code.is_signed_integer();
    require_cover(
        !signed_bytes || sub.scale_multiplier == 1,
        "plain Q6_K scale",
    )?;
    if signed_bytes {
        require_cover(
            sub.scale.high.is_none() && sub.scale.bias == 0,
            "whole sub-block scale code",
        )?;
        require_cover(
            scale_plane.bits == 8
                && scale_digit.radix == sub.count
                && u32::from(scale_digit.stride_bits) == COVER_BYTE_BITS,
            "one scale byte per sub-block",
        )?;
        require_cover(
            scale_plane.base_bits.is_multiple_of(COVER_BYTE_BITS),
            "scale bytes are aligned",
        )?;
    }
    let lane_digit = layout.element.low.digits[0];
    match grid_lanes {
        Some(grid) => {
            require_cover(
                lane_digit.stride_bits == 0 && lane_digit.radix == u16::from(grid),
                "a grid code covers its lanes",
            )?;
            require_cover(run == usize::from(grid), "a grid run is its lanes")?;
        }
        None => require_cover(
            u32::from(lane_digit.stride_bits) == COVER_BYTE_BITS,
            "lane digit steps one byte",
        )?,
    }
    let lane_elements = usize::from(lane_digit.radix);
    require_cover(
        lane_elements.is_multiple_of(run),
        "run divides the lane digit",
    )?;
    let lane_runs = lane_elements / run;
    require_cover(
        threads_per_block.is_multiple_of(lane_runs) && lanes.is_multiple_of(threads_per_block),
        "threads tile the block",
    )?;
    let owned = threads_per_block / lane_runs;
    let elements = usize::from(layout.elements);
    let rest = elements / lane_elements;
    require_cover(
        rest.is_multiple_of(owned) && owned >= 1,
        "threads divide the rest digits",
    )?;
    let covered = rest / owned;
    let span = elements / usize::from(sub.count);
    require_cover(
        run <= span && span.is_multiple_of(run),
        "sub-blocks hold whole runs",
    )?;
    require_cover(
        !signed_bytes || lane_elements.is_multiple_of(span),
        "sub-blocks hold whole lane digits",
    )?;
    Ok((lane_elements, lane_runs, owned, covered))
}

fn require_cover(condition: bool, reason: &'static str) -> Result<(), &'static str> {
    if condition { Ok(()) } else { Err(reason) }
}

pub(crate) fn level_reads_per_lane(
    format: &LevelFormat,
    rows_per_simdgroup: usize,
    lanes: usize,
) -> Option<usize> {
    if !level_table_rendered(&format.levels) {
        return None;
    }
    let (run, threads_per_block) = level_run_shape(&format.levels);
    let grid_lanes = match &format.levels {
        LevelTable::SignedGrid { lanes: grid, .. } => Some(*grid),
        _ => None,
    };
    sub_block_cover(&format.packing(), grid_lanes, run, threads_per_block, lanes)
        .ok()
        .map(|(_, _, _, covered)| rows_per_simdgroup * covered)
}

#[cfg(test)]
mod tests {
    use super::level_stage_words;

    const STAGING_BUDGET_BYTES: usize = 32768;

    #[test]
    fn a_linear_ladder_with_no_table_stays_in_place() {
        assert_eq!(level_stage_words(0, 0, 32, 32, STAGING_BUDGET_BYTES), None);
    }

    #[test]
    fn a_table_over_the_threadgroup_budget_stays_in_place() {
        assert_eq!(
            level_stage_words(40000, 0, 1 << 20, 32, STAGING_BUDGET_BYTES),
            None
        );
        assert_eq!(
            level_stage_words(2048, 31000, 32, 32, STAGING_BUDGET_BYTES),
            None
        );
        assert_eq!(
            level_stage_words(2048, 0, 32, 32, STAGING_BUDGET_BYTES),
            Some(512)
        );
    }

    #[test]
    fn a_table_that_is_not_whole_words_stays_in_place() {
        assert_eq!(
            level_stage_words(2050, 0, 1 << 20, 32, STAGING_BUDGET_BYTES),
            None
        );
    }

    #[test]
    fn reads_that_do_not_cover_the_copy_share_stay_in_place() {
        assert_eq!(
            level_stage_words(2048, 0, 4, 32, STAGING_BUDGET_BYTES),
            None
        );
        assert_eq!(
            level_stage_words(2048, 0, 16, 32, STAGING_BUDGET_BYTES),
            Some(512)
        );
    }
}
