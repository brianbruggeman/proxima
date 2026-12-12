use alloc::vec::Vec;

use proxima_numeric::NumericFormat;
use proxima_numeric::float_layout::FloatLayout;
use proxima_tensor::{
    BoundOp, BoundOpKind, ContractionForm, ContractionTile, Executes, Keep, Staging,
    TiledContractionFacts, product_contraction,
};

use super::packed_row::{PackedRowBlockRejection, classify_packed_row_block_with};
use super::token_split::axes_fold_contiguously;
use super::{Codec, gather_count, gather_slots};

/// Why a device that states [`TiledContractionFacts`] renders no simdgroup contraction tile for an
/// op: one variant per condition [`tiled_contraction_tile_for`] checks, in the order it checks
/// them, so a caller printing `{rejection:?}` sees which condition gave up on a real op.
/// `NotPackedRowBlock` wraps the more basic packed-row gate's own rejection when that one fails
/// first, since the tile can only narrow that gate's `Ok`. `NotLowered` is the renderer's own
/// answer for an op `lower` never wrote a tile onto.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum TiledGemmRejection {
    /// The device renders no such tile: the `metal-tiled-gemm` feature is not compiled in, or it
    /// states no tiled facts.
    FeatureDisabled,
    /// `lower` wrote no contraction tile onto the op; the renderer never re-checks admission.
    NotLowered,
    /// The packed-row gate itself rejected first; the tile can only narrow its `Ok`.
    NotPackedRowBlock(PackedRowBlockRejection),
    /// The weight is a flat scalar array whose layout is not the granted weight stage, and
    /// either configuration names no compute layout (the widening decode runs only where one is
    /// named, so every other model keeps its route) or the weight is a gathered expert slab,
    /// whose grouped decode does not widen.
    ScalarWeightNotWidened { codec: &'static str },
    /// The granted weight stage has no hardware type, so the weight tile has no element type to
    /// be declared or sized in.
    WeightStageHasNoHardwareType,
    /// `lower` wrote no scalar weight stage onto the op, and configuration names none.
    WeightStageNotLowered,
    /// Every output axis partitions into a token group (activation-owned) and a feature group
    /// (weight-owned) by nonzero-stride ownership; an axis neither or both operands depend on,
    /// an empty group, or the two groups interleaving in the output axes is a shape this path
    /// has never been measured against.
    AxisOwnershipAmbiguous,
    /// The token or feature group has more than one axis, but they do not nest contiguously for
    /// the owning operand or for the op's own output layout.
    AxisGroupNotContiguous,
    /// `lower` decided the contraction form is `Rowwise`; its logged cause says why (limits,
    /// grant, token minimum or gather shape).
    LoweredFormRowwise,
    /// `epilogue_broadcast_axes` is non-empty: the broadcast-reduce epilogue has a renderer only
    /// on the plain cooperative-reduce path, never on the tile's write-back.
    BroadcastEpilogueNotSupported,
    /// The ACTIVATION is the gathered operand, not the weight.
    GatheredActivation,
    /// The token group holds more axes than the grouped kernel decomposes a flat token index
    /// into.
    GatheredTokenAxesTooMany { axes: usize },
    /// The activation is not unit-stride along the reduction axis, which the grouped kernel's
    /// vector loads of an activation row assume.
    GatheredActivationNotUnitStride,
}

/// The contraction tile a device that states [`TiledContractionFacts`] (and no stage geometry)
/// renders for `op`, or the reason the facts decline it. It reads only the op `lower` already
/// scheduled and the facts in `grant`, so a device that renders such a tile states them and no
/// backend table decides admission; the render-shape rows (route compaction, tile extents) stay
/// with the renderer.
pub(crate) fn tiled_contraction_tile_for(
    op: &BoundOp,
    grant: &Executes,
) -> Result<ContractionTile, TiledGemmRejection> {
    let limits = grant
        .contraction
        .ok_or(TiledGemmRejection::FeatureDisabled)?;
    let facts = limits.tiled;
    if limits.stage.is_some() || facts == TiledContractionFacts::NONE {
        return Err(TiledGemmRejection::FeatureDisabled);
    }
    let form = op
        .contraction_form
        .filter(|form| *form != ContractionForm::Rowwise)
        .ok_or(TiledGemmRejection::LoweredFormRowwise)?;
    let BoundOpKind::Reduce {
        keep: Keep::Reduce,
        output_axes,
        out_layout,
        epilogue_broadcast_axes,
        ..
    } = &op.kind
    else {
        return Err(TiledGemmRejection::NotPackedRowBlock(
            PackedRowBlockRejection::NotReduceKeepReduce,
        ));
    };
    let quantized: Vec<Option<Codec>> = op.operand_formats().collect();
    let block = classify_packed_row_block_with(
        op,
        &quantized,
        facts.gathered_without_grouped,
        |codec| facts.block_extent(&codec).map(|extent| extent as usize),
        grant.contraction,
    )
    .map_err(TiledGemmRejection::NotPackedRowBlock)?;
    let gathered = gather_count(op) != 0;
    if gathered
        && gather_slots(op)
            .get(block.weight)
            .copied()
            .flatten()
            .is_none()
    {
        return Err(TiledGemmRejection::GatheredActivation);
    }
    let widens = scalar_widens(block.codec, &facts, grant);
    if widens.is_some_and(|(admitted, widened)| !admitted || (gathered && widened)) {
        return Err(TiledGemmRejection::ScalarWeightNotWidened {
            codec: block.codec.name().unwrap_or("unnamed"),
        });
    }
    let contraction =
        product_contraction(op, block.weight).ok_or(TiledGemmRejection::AxisOwnershipAmbiguous)?;
    let axes_at = |positions: &[usize]| -> Vec<u16> {
        positions
            .iter()
            .map(|&position| output_axes[position])
            .collect()
    };
    let token_axes = axes_at(&contraction.token_positions);
    let feature_axes = axes_at(&contraction.feature_positions);
    if token_axes.is_empty() || feature_axes.is_empty() {
        return Err(TiledGemmRejection::AxisOwnershipAmbiguous);
    }
    let reassembled: Vec<u16> = token_axes
        .iter()
        .chain(feature_axes.iter())
        .copied()
        .collect();
    if reassembled.as_slice() != output_axes.as_slice() {
        return Err(TiledGemmRejection::AxisOwnershipAmbiguous);
    }
    if !epilogue_broadcast_axes.is_empty() {
        return Err(TiledGemmRejection::BroadcastEpilogueNotSupported);
    }
    let weight_layout = &op.operands()[block.weight].1;
    let other_layout = &op.operands()[block.other].1;
    let tokens_fold = gathered
        || (axes_fold_contiguously(&token_axes, &op.extents, other_layout)
            && axes_fold_contiguously(&token_axes, &op.extents, out_layout));
    let features_fold = axes_fold_contiguously(&feature_axes, &op.extents, weight_layout)
        && axes_fold_contiguously(&feature_axes, &op.extents, out_layout);
    if !(tokens_fold && features_fold) {
        return Err(TiledGemmRejection::AxisGroupNotContiguous);
    }
    if gathered {
        let fits = facts
            .max_grouped_token_axes
            .is_some_and(|most| token_axes.len() <= most as usize);
        if !fits {
            return Err(TiledGemmRejection::GatheredTokenAxesTooMany {
                axes: token_axes.len(),
            });
        }
        if other_layout.stride(block.reduce_dim as u16) != 1 {
            return Err(TiledGemmRejection::GatheredActivationNotUnitStride);
        }
    }
    if facts.weight_stage_override.is_none()
        && !matches!(op.contraction_weight_stage, Some(NumericFormat::Scalar(_)))
    {
        return Err(TiledGemmRejection::WeightStageNotLowered);
    }
    Ok(ContractionTile {
        form,
        weight_slot: block.weight,
        weight_format: block.codec,
        staging: Staging::Values,
        plain_weight: false,
        single_activation: form == ContractionForm::Tiled,
        int8_slab_chunks: None,
    })
}

/// For a flat scalar weight, `(admitted, widens)`: whether its stored layout is the granted weight
/// stage (the override, else the matrix-multiply operand) and whether staging converts each
/// element. `None` for a weight that is not a flat scalar array.
fn scalar_widens(
    codec: Codec,
    facts: &TiledContractionFacts,
    grant: &Executes,
) -> Option<(bool, bool)> {
    let NumericFormat::Scalar(stored) = codec else {
        return None;
    };
    let operand: Option<FloatLayout> = grant
        .contraction
        .and_then(|limits| limits.mma_operand)
        .and_then(|operand| match operand {
            NumericFormat::Scalar(layout) => Some(layout),
            _ => None,
        });
    let granted = facts.weight_stage_override.or(operand);
    let widens = granted.is_none_or(|stage| !stored.same_format(&stage));
    Some((!widens || facts.weight_stage_override.is_some(), widens))
}
