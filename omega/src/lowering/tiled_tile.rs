use alloc::vec::Vec;

use proxima_numeric::NumericFormat;
use proxima_numeric::float_layout::FloatLayout;
use proxima_tensor::{
    BoundOp, BoundOpKind, ContractionForm, ContractionTile, Executes, Keep, Staging,
    TiledContractionFacts, product_contraction,
};

use super::packed_row::classify_packed_row_block_with;
use super::token_split::axes_fold_contiguously;
use super::{Codec, gather_count, gather_slots};

/// The contraction tile a device that states [`TiledContractionFacts`] (and no stage geometry)
/// renders for `op`, or `None` when the facts decline it. It reads only the op `lower` already
/// scheduled and the facts in `grant`, so a device that renders such a tile states them and no
/// backend table decides admission; the render-shape rows (route compaction, tile extents) stay
/// with the renderer.
pub(super) fn tiled_contraction_tile_for(
    op: &BoundOp,
    grant: &Executes,
) -> Option<ContractionTile> {
    let limits = grant.contraction?;
    let facts = limits.tiled;
    if limits.stage.is_some() || facts == TiledContractionFacts::NONE {
        return None;
    }
    let form = op
        .contraction_form
        .filter(|form| *form != ContractionForm::Rowwise)?;
    let BoundOpKind::Reduce {
        keep: Keep::Reduce,
        output_axes,
        out_layout,
        epilogue_broadcast_axes,
        ..
    } = &op.kind
    else {
        return None;
    };
    if !epilogue_broadcast_axes.is_empty() {
        return None;
    }
    let quantized: Vec<Option<Codec>> = op.operand_formats().collect();
    let block = classify_packed_row_block_with(
        op,
        &quantized,
        facts.gathered_without_grouped,
        |codec| facts.block_extent(&codec).map(|extent| extent as usize),
        grant.contraction,
    )
    .ok()?;
    if block
        .codec
        .block_layout()
        .is_some_and(|layout| facts.excludes(&layout))
    {
        return None;
    }
    let gathered = gather_count(op) != 0;
    if gathered
        && gather_slots(op)
            .get(block.weight)
            .copied()
            .flatten()
            .is_none()
    {
        return None;
    }
    let widens = scalar_widens(block.codec, &facts, grant);
    if widens.is_some_and(|(admitted, widened)| !admitted || (gathered && widened)) {
        return None;
    }
    let contraction = product_contraction(op, block.weight)?;
    let axes_at = |positions: &[usize]| -> Vec<u16> {
        positions
            .iter()
            .map(|&position| output_axes[position])
            .collect()
    };
    let token_axes = axes_at(&contraction.token_positions);
    let feature_axes = axes_at(&contraction.feature_positions);
    if token_axes.is_empty() || feature_axes.is_empty() {
        return None;
    }
    let reassembled: Vec<u16> = token_axes
        .iter()
        .chain(feature_axes.iter())
        .copied()
        .collect();
    if reassembled.as_slice() != output_axes.as_slice() {
        return None;
    }
    let weight_layout = &op.operands()[block.weight].1;
    let other_layout = &op.operands()[block.other].1;
    let tokens_fold = gathered
        || (axes_fold_contiguously(&token_axes, &op.extents, other_layout)
            && axes_fold_contiguously(&token_axes, &op.extents, out_layout));
    let features_fold = axes_fold_contiguously(&feature_axes, &op.extents, weight_layout)
        && axes_fold_contiguously(&feature_axes, &op.extents, out_layout);
    if !(tokens_fold && features_fold) {
        return None;
    }
    if gathered {
        let fits = facts
            .max_grouped_token_axes
            .is_some_and(|most| token_axes.len() <= most as usize);
        if !fits || other_layout.stride(block.reduce_dim as u16) != 1 {
            return None;
        }
    }
    if facts.weight_stage_override.is_none()
        && !matches!(op.contraction_weight_stage, Some(NumericFormat::Scalar(_)))
    {
        return None;
    }
    Some(ContractionTile {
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
