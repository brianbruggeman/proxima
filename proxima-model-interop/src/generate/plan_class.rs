//! Shape compatibility for in-request refits and cross-request reuse.
use alloc::vec::Vec;
use proxima_tensor::op::NodeId;

pub(super) type CudaPlanKey = (usize, usize, Vec<NodeId>, bool, u64);

/// Plans in different classes never evict each other and never refit into one
/// another: refresh refuses to cross the one-row boundary, the empty-cache
/// boundary (no cached attention to fuse) or a change of output set (the
/// last prefill chunk reads logits, the chunks before it read none), so a plan
/// moved across any of them rebinds in full.
pub(super) fn same_width_class(left: &CudaPlanKey, right: &CudaPlanKey) -> bool {
    plan_class(left) == plan_class(right)
}

/// Rows at which cached attention changes form: below it the untiled kernel, from it the tiled one.
const WIDE_PREFILL_ROWS: usize = 16;

fn plan_class(key: &CudaPlanKey) -> (bool, bool, bool, &[NodeId], u64) {
    (key.0 == 1, key.0 < WIDE_PREFILL_ROWS, key.1 == 0, key.2.as_slice(), key.4)
}
