use super::{BoundOp, BoundOpKind, Keep, Layout};

/// The innermost varying axis supplies the stride for a flat row number.
/// Singleton axes contribute zero even when the view carries arbitrary
/// padding there. Only multiply strides needed to check another axis.
/// The callback receives the compact slot and the original iteration axis.
#[must_use]
pub fn flat_coordinate(
    axes: &[u16],
    extents: &[u64],
    stride: impl Fn(usize, u16) -> i64,
) -> Option<u16> {
    let mut last = None;
    let mut previous = None;
    for (index, &axis) in axes.iter().enumerate() {
        let extent = *extents.get(usize::from(axis))?;
        if extent == 0 {
            return None;
        }
        if extent == 1 {
            continue;
        }
        let step = stride(index, axis);
        if let Some(outer) = previous
            && step.checked_mul(i64::try_from(extent).ok()?)? != outer
        {
            return None;
        }
        previous = Some(step);
        last = Some(axis);
    }
    last
}

#[test]
fn flat_coordinate_checks_only_varying_axes() {
    let fold =
        |shape: [u64; 4], steps: [i64; 4]| flat_coordinate(&[2, 0, 3, 1], &shape, |i, _| steps[i]);
    for (steps, expected) in [
        ([8, 97, 2, -99], Some(3)),
        ([-8, 0, -2, 1], Some(3)),
        ([0, 1, 0, 7], Some(3)),
        ([9, 0, 2, 0], None),
        ([0, 0, 2, 0], None),
        ([-4, 0, i64::MAX, 0], None),
    ] {
        assert_eq!(fold([1, 1, 3, 4], steps), expected);
        if expected.is_some() {
            for row in 0..12 {
                assert_eq!(row * steps[2], row / 4 * steps[0] + row % 4 * steps[2]);
            }
        }
    }
    assert_eq!(fold([1, 1, 3, 0], [0; 4]), None);
    assert_eq!(fold([1, 1, 3, u64::MAX], [0; 4]), None);
}

impl Layout {
    /// Return the axis whose stride advances one logical output element.
    /// Omitted axes are fixed at zero. The base remains a runtime offset.
    #[must_use]
    pub fn flat_axis(&self, axes: &[u16], extents: &[u64]) -> Option<u16> {
        flat_coordinate(axes, extents, |_, axis| self.stride(axis))
    }
}

impl BoundOp {
    /// One flat coordinate must address both the result and all fused inputs.
    /// Epilogue layouts use compact output order. Each may have a different
    /// pitch, including zero for a scalar broadcast.
    #[must_use]
    pub fn flat_reduce_axis(&self) -> Option<u16> {
        let BoundOpKind::Reduce {
            keep: Keep::Reduce,
            output_axes,
            out_layout,
            epilogue_operands,
            epilogue_broadcast_axes,
            out_scatter: None,
            ..
        } = &self.kind
        else {
            return None;
        };
        if !epilogue_broadcast_axes.is_empty() {
            return None;
        }
        let axis = out_layout.flat_axis(output_axes, &self.extents)?;
        epilogue_operands
            .iter()
            .all(|(_, layout, lookup, _)| {
                lookup.is_none()
                    && layout.strides.len() == output_axes.len()
                    && flat_coordinate(output_axes, &self.extents, |i, _| layout.strides[i])
                        == Some(axis)
            })
            .then_some(axis)
    }
}
