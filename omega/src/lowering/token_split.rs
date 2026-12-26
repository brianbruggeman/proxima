#[cfg(test)]
use alloc::vec::Vec;

use proxima_tensor::{BoundOp, ContractionLimits, Layout};

use super::gather_count;

/// The token/feature ownership split a packed-row matvec needs to decide whether more than one
/// activation row can be folded per streamed weight row: every output axis partitions into a
/// token group (nonzero stride on `other`, zero on `weight`) and a feature group (the reverse),
/// each nesting contiguously in every layout that reads it. `None` when any of those conditions
/// fails -- a decline: the fold reads one token row per streamed weight row, so the caller
/// does not ask this split which axes are features.
pub(crate) fn split_token_feature_axes<'a>(
    output_axes: &'a [u16],
    weight_layout: &Layout,
    other_layout: &Layout,
    out_layout: &Layout,
    extents: &[u64],
) -> Option<(&'a [u16], &'a [u16])> {
    let mut tokens = 0;
    for (index, &axis) in output_axes.iter().enumerate() {
        match (
            weight_layout.stride(axis) == 0,
            other_layout.stride(axis) == 0,
        ) {
            (true, false) if tokens == index => tokens += 1,
            (false, true) => {}
            _ => return None,
        }
    }
    let (token_axes, feature_axes) = output_axes.split_at(tokens);
    (!feature_axes.is_empty()
        && axes_fold_contiguously(token_axes, extents, other_layout)
        && axes_fold_contiguously(feature_axes, extents, weight_layout)
        && axes_fold_contiguously(token_axes, extents, out_layout)
        && axes_fold_contiguously(feature_axes, extents, out_layout))
    .then_some((token_axes, feature_axes))
}

/// Whether `dims` (given OUTERMOST-first, i.e. `dims.last()` is the
/// fastest/innermost axis -- the same convention `reduction_dims`' own
/// callers already use) is one contiguous nested block in `layout`: each
/// outer axis's stride equals the extent of every axis nested inside it
/// times that inner axis's own stride. A single dim (or empty) trivially
/// passes (`windows(2)` yields nothing to check).
///
/// The one identity two independent folds both lean on: the packed-row reduce-dim fold and
/// the tiled token/feature-axis-group fold both need "a single flat index times the innermost
/// axis's stride addresses the same memory a full per-axis decomposition would" to be true, and
/// it is true exactly when this check passes -- never a special case for how many dims fold, or
/// for reduce vs. output axes.
pub(crate) fn axes_fold_contiguously(dims: &[u16], extents: &[u64], layout: &Layout) -> bool {
    dims.windows(2).all(|window| {
        let [outer, inner] = window else {
            return false;
        };
        i64::try_from(extents[usize::from(*inner)])
            .ok()
            .and_then(|n| n.checked_mul(layout.stride(*inner)))
            == Some(layout.stride(*outer))
    })
}

/// A stacked down projection reads its own activation row per selected expert,
/// so the selected axis looks like a token axis (the activation varies along it)
/// even though the route index varies along it too: each (sequence, selected)
/// pair is one matvec against one expert, not a row group sharing a weight row.
/// When removing the axes the route index varies along leaves a single token
/// row (a decode step or a speculative verify), the op is that many single-row
/// matvecs and takes the single-row body exactly as a shared-activation gate or
/// up does. Rows that fill the expert-grouped tiles keep the split as
/// classified, because the tiled path reads its own classification and a
/// packed-row identity here would replace it. The floor is the device's grouped
/// minimum from `Executes::contraction`, the one the gathered form uses, read against the
/// expected tokens per expert; a device with none has no tiled path, so nothing collapses.
pub(crate) fn routed_axes_leave_one_token_row<'a>(
    resolved: &BoundOp,
    weight: usize,
    token_axes: &'a [u16],
    feature_axes: &'a [u16],
    output_axes: &'a [u16],
    contraction: Option<ContractionLimits>,
) -> (&'a [u16], &'a [u16]) {
    let Some(limits) = contraction else {
        return (token_axes, feature_axes);
    };
    // The split already proved that exactly the token prefix has zero weight stride.
    let rows = token_axes
        .iter()
        .map(|&axis| resolved.extents[usize::from(axis)])
        .product::<u64>();
    if gather_count(resolved) == 0 {
        // Independent rows share one grid for a matrix product. Preserve the
        // split on higher ranks so feature flattening and padded strides
        // retain their separate addressing proofs.
        if resolved.reduce_folds_as_tree
            && token_axes.len() == 1
            && feature_axes.len() == 1
            && rows > 1
            && rows < limits.early_tiled_min_tokens
            && limits.early_tiled_min_tokens < limits.tiled_min_tokens
            && limits.tiled_min_tokens_for(resolved.operands()[weight].3.as_ref())
                == limits.early_tiled_min_tokens
            && let proxima_tensor::BoundOpKind::Reduce { reduce_op, .. } = &resolved.kind
            && super::is_plain_product_reduce(resolved, *reduce_op, weight, 1 - weight)
        {
            return output_axes.split_at(0);
        }
        return (token_axes, feature_axes);
    }
    let experts = weight_expert_count(resolved, weight);
    // Occupancy alone cannot reserve a grouped tile. If the target's
    // decode table omits this packed layout, keep the independent route
    // addresses even above the threshold. Unstaged targets keep their
    // own scheduling rules.
    let needs_rows = !limits.tiled.decode_block_extent.is_empty()
        && resolved.operands()[weight]
            .3
            .as_ref()
            .is_some_and(|format| {
                format.block_layout_ref().is_some() && limits.tiled.block_extent(format).is_none()
            });
    if rows <= 1 || (!needs_rows && rows.div_ceil(experts) >= limits.grouped_min_tokens) {
        return (token_axes, feature_axes);
    }
    let single_row = token_axes.iter().all(|&axis| {
        resolved.extents[usize::from(axis)] == 1 || expert_route_stride(resolved, weight, axis) != 0
    });
    if single_row {
        output_axes.split_at(0)
    } else {
        (token_axes, feature_axes)
    }
}

/// Experts the gathered weight operand `weight` picks among: the lookup's extent, `1` for an
/// operand with no gather. The same fact `ProductContraction::expert_count` carries.
fn weight_expert_count(resolved: &BoundOp, weight: usize) -> u64 {
    resolved.operands()[weight]
        .2
        .as_ref()
        .map_or(1, |lookup| lookup.extent.max(1))
}

/// The route index stride of output axis `axis` for the gathered weight
/// operand `weight`: nonzero when the expert a token names changes along that
/// axis. Zero for an operand with no gather.
fn expert_route_stride(resolved: &BoundOp, weight: usize, axis: u16) -> i64 {
    resolved.operands()[weight]
        .2
        .as_ref()
        .map_or(0, |lookup| lookup.index_layout.stride(axis))
}

/// Token rows a two-operand reduce with exactly one packed operand folds against each streamed
/// weight row: the product of the activation-owned output axes after the routed-expert collapse
/// (`1` when the split does not apply). The packed-row classifier splits the same way.
pub(crate) fn packed_row_token_total(
    resolved: &BoundOp,
    output_axes: &[u16],
    out_layout: &Layout,
    weight: usize,
    contraction: Option<ContractionLimits>,
) -> u64 {
    let weight_layout = &resolved.operands()[weight].1;
    let other_layout = &resolved.operands()[1 - weight].1;
    let Some((token_axes, feature_axes)) = split_token_feature_axes(
        output_axes,
        weight_layout,
        other_layout,
        out_layout,
        &resolved.extents,
    ) else {
        return 1;
    };
    let (token_axes, _) = routed_axes_leave_one_token_row(
        resolved,
        weight,
        token_axes,
        feature_axes,
        output_axes,
        contraction,
    );
    token_axes
        .iter()
        .map(|&axis| resolved.extents[axis as usize])
        .product()
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;
    use crate::msl::tests::gathered_matmul_op;

    const DECODE_ROUTED_ROWS: u32 = 8;

    #[test]
    fn split_borrows_ordered_axes_and_declines_interleaving_and_overflow() {
        let axes = [0, 1, 2];
        let layout = |steps: [i64; 3]| Layout {
            base: 0,
            strides: steps.as_slice().into(),
        };
        let weight = layout([0, 4, 1]);
        let activation = layout([1, 0, 0]);
        let output = layout([12, 4, 1]);
        let split =
            |axes| split_token_feature_axes(axes, &weight, &activation, &output, &[2, 3, 4]);
        let Some((tokens, features)) = split(&axes) else {
            panic!("contiguous split")
        };
        assert!(core::ptr::eq(tokens, &axes[..1]));
        assert!(core::ptr::eq(features, &axes[1..]));
        assert!(split(&[1, 0, 2]).is_none());
        assert!(split(&[0]).is_none());
        assert!(!axes_fold_contiguously(
            &[0, 1],
            &[1, u64::MAX],
            &layout([-1, 1, 0])
        ));
        assert!(!axes_fold_contiguously(
            &[0, 1],
            &[1, 2],
            &layout([-2, i64::MAX, 0])
        ));
    }

    fn limits(tiled_min_tokens: u64, grouped_min_tokens: u64) -> Option<ContractionLimits> {
        Some(ContractionLimits::new(tiled_min_tokens, grouped_min_tokens))
    }

    fn split_decode_down_exps(
        contraction: Option<ContractionLimits>,
    ) -> (&'static [u16], &'static [u16]) {
        let bound = gathered_matmul_op(DECODE_ROUTED_ROWS, 4, 512, 2048);
        routed_axes_leave_one_token_row(&bound, 0, &[0], &[1], &[0, 1], contraction)
    }

    #[test]
    fn gathered_eight_routed_rows_collapse_when_grouped_minimum_is_above_them() {
        let (token_axes, feature_axes) = split_decode_down_exps(limits(8, 64));

        assert_eq!(token_axes, Vec::<u16>::new());
        assert_eq!(feature_axes, vec![0, 1]);
    }

    #[test]
    fn gathered_eight_routed_rows_keep_the_split_when_each_expert_meets_the_grouped_minimum() {
        let (token_axes, feature_axes) = split_decode_down_exps(limits(64, 2));

        assert_eq!(token_axes, vec![0]);
        assert_eq!(feature_axes, vec![1]);
    }

    #[test]
    fn a_full_expert_tile_requires_a_decoder_for_the_bound_weight() {
        use crate::fixture_format::reading_packed;
        use proxima_numeric::{NumericFormat, block_layout::BlockLayout};
        use proxima_tensor::TiledContractionFacts;

        const STAGED: NumericFormat = NumericFormat::Block(BlockLayout::Q4_K);
        const ROW_ONLY: NumericFormat = NumericFormat::Block(BlockLayout::Q6_K);
        let limits = ContractionLimits::new(64, 2).with_tiled(TiledContractionFacts {
            decode_block_extent: &[(STAGED, BlockLayout::Q4_K.elements as u32)],
            ..TiledContractionFacts::NONE
        });
        for (format, expected_tokens) in [(STAGED, 1), (ROW_ONLY, 0)] {
            let bound = gathered_matmul_op(DECODE_ROUTED_ROWS, 4, 512, 2048);
            let weight = bound.operands()[0].0;
            let bound = reading_packed(bound, weight, format);
            let (tokens, features) =
                routed_axes_leave_one_token_row(&bound, 0, &[0], &[1], &[0, 1], Some(limits));
            assert_eq!(tokens.len(), expected_tokens);
            assert_eq!(features.len(), 2 - expected_tokens);
        }
    }

    #[test]
    fn gathered_eight_routed_rows_over_four_experts_collapse_just_above_two_per_expert() {
        let (token_axes, _) = split_decode_down_exps(limits(64, 3));

        assert_eq!(token_axes, Vec::<u16>::new());
    }

    #[test]
    fn gathered_eight_routed_rows_over_thirty_two_experts_collapse_though_eight_reaches_the_minimum()
     {
        let bound = gathered_matmul_op(DECODE_ROUTED_ROWS, 32, 512, 2048);
        let (token_axes, feature_axes) =
            routed_axes_leave_one_token_row(&bound, 0, &[0], &[1], &[0, 1], limits(64, 2));

        assert_eq!(token_axes, Vec::<u16>::new());
        assert_eq!(feature_axes, vec![0, 1]);
    }
}
