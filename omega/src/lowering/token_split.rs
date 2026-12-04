use alloc::vec::Vec;

use proxima_tensor::{BoundOp, ContractionLimits, Layout};

use super::gather_count;

/// The token/feature ownership split a packed-row matvec needs to decide whether more than one
/// activation row can be folded per streamed weight row: every output axis partitions into a
/// token group (nonzero stride on `other`, zero on `weight`) and a feature group (the reverse),
/// each nesting contiguously in every layout that reads it. `None` when any of those conditions
/// fails -- a decline: the fold reads one token row per streamed weight row, so the caller
/// does not ask this split which axes are features.
pub(crate) fn split_token_feature_axes(
    output_axes: &[u16],
    weight_layout: &Layout,
    other_layout: &Layout,
    out_layout: &Layout,
    extents: &[u64],
) -> Option<(Vec<u16>, Vec<u16>)> {
    let mut token_axes: Vec<u16> = Vec::new();
    let mut feature_axes: Vec<u16> = Vec::new();
    for &axis in output_axes {
        match (
            weight_layout.stride(axis) == 0,
            other_layout.stride(axis) == 0,
        ) {
            (true, false) => token_axes.push(axis),
            (false, true) => feature_axes.push(axis),
            _ => return None,
        }
    }
    if feature_axes.is_empty() {
        return None;
    }
    let reassembled: Vec<u16> = token_axes
        .iter()
        .chain(feature_axes.iter())
        .copied()
        .collect();
    if reassembled != output_axes {
        return None;
    }
    let groups_contiguous = axes_fold_contiguously(&token_axes, extents, other_layout)
        && axes_fold_contiguously(&feature_axes, extents, weight_layout)
        && axes_fold_contiguously(&token_axes, extents, out_layout)
        && axes_fold_contiguously(&feature_axes, extents, out_layout);
    if !groups_contiguous {
        return None;
    }
    Some((token_axes, feature_axes))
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
        let inner_extent = extents[*inner as usize] as i64;
        layout.stride(*outer) == inner_extent * layout.stride(*inner)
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
pub(crate) fn routed_axes_leave_one_token_row(
    resolved: &BoundOp,
    weight: usize,
    token_axes: Vec<u16>,
    feature_axes: Vec<u16>,
    output_axes: &[u16],
    contraction: Option<ContractionLimits>,
) -> (Vec<u16>, Vec<u16>) {
    let token_total = |axes: &[u16]| -> u64 {
        axes.iter()
            .map(|&axis| resolved.extents[axis as usize])
            .product()
    };
    let weight_layout = &resolved.operands()[weight].1;
    let routed_rows: Vec<u16> = output_axes
        .iter()
        .copied()
        .filter(|&axis| weight_layout.stride(axis) == 0)
        .collect();
    let experts = weight_expert_count(resolved, weight);
    if gather_count(resolved) == 0
        || token_total(&token_axes) <= 1
        || !contraction.is_some_and(|limits| {
            token_total(&routed_rows).div_ceil(experts) < limits.grouped_min_tokens
        })
    {
        return (token_axes, feature_axes);
    }
    let unrouted: Vec<u16> = token_axes
        .iter()
        .copied()
        .filter(|&axis| expert_route_stride(resolved, weight, axis) == 0)
        .collect();
    if token_total(&unrouted) == 1 {
        (Vec::new(), output_axes.to_vec())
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

    fn limits(tiled_min_tokens: u64, grouped_min_tokens: u64) -> Option<ContractionLimits> {
        Some(ContractionLimits::new(tiled_min_tokens, grouped_min_tokens))
    }

    fn split_decode_down_exps(contraction: Option<ContractionLimits>) -> (Vec<u16>, Vec<u16>) {
        let bound = gathered_matmul_op(DECODE_ROUTED_ROWS, 4, 512, 2048);
        routed_axes_leave_one_token_row(&bound, 0, vec![0], vec![1], &[0, 1], contraction)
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
    fn gathered_eight_routed_rows_over_four_experts_collapse_just_above_two_per_expert() {
        let (token_axes, _) = split_decode_down_exps(limits(64, 3));

        assert_eq!(token_axes, Vec::<u16>::new());
    }

    #[test]
    fn gathered_eight_routed_rows_over_thirty_two_experts_collapse_though_eight_reaches_the_minimum()
     {
        let bound = gathered_matmul_op(DECODE_ROUTED_ROWS, 32, 512, 2048);
        let (token_axes, feature_axes) =
            routed_axes_leave_one_token_row(&bound, 0, vec![0], vec![1], &[0, 1], limits(64, 2));

        assert_eq!(token_axes, Vec::<u16>::new());
        assert_eq!(feature_axes, vec![0, 1]);
    }
}
