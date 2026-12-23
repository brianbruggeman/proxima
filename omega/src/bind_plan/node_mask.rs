//! Reusable membership storage for a plan's dense source node IDs.

use alloc::vec::Vec;
use proxima_tensor::NodeId;

/// One bit per program node. Lowered nodes outside that domain use the
/// caller's sparse lookup, so a synthetic ID cannot size the allocation.
pub struct NodeMask {
    len: usize,
    words: Vec<usize>,
}

impl NodeMask {
    const BITS: usize = usize::BITS as usize;

    #[must_use]
    pub fn new(node_count: usize) -> Self {
        Self {
            len: node_count,
            words: alloc::vec![0; node_count.div_ceil(Self::BITS)],
        }
    }

    /// Replace membership in place, including when a call drops all bindings.
    pub fn reset(&mut self, nodes: impl IntoIterator<Item = NodeId>) {
        self.words.fill(0);
        for NodeId(id) in nodes {
            let index = id as usize;
            if index < self.len {
                self.words[index / Self::BITS] |= 1usize << (index % Self::BITS);
            }
        }
    }

    #[inline]
    #[must_use]
    pub fn contains_or(&self, node: NodeId, sparse: impl FnOnce(NodeId) -> bool) -> bool {
        let index = node.0 as usize;
        if index >= self.len {
            return sparse(node);
        }
        self.words[index / Self::BITS] & (1usize << (index % Self::BITS)) != 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeated_pins_and_sparse_nodes_do_not_change_plan_storage() {
        let boundary = usize::BITS;
        let mut mask = NodeMask::new(boundary as usize + 1);
        let storage = mask.words.as_ptr();
        let outside = NodeId(u32::MAX);
        mask.reset([
            NodeId(0),
            NodeId(boundary - 1),
            NodeId(boundary),
            NodeId(boundary),
            outside,
        ]);
        for id in 0..=boundary {
            assert_eq!(
                mask.contains_or(NodeId(id), |_| unreachable!()),
                id == 0 || id >= boundary - 1
            );
        }
        assert!(mask.contains_or(outside, |id| id == outside));
        assert!(mask.contains_or(NodeId(boundary + 1), |_| true));
        mask.reset([]);
        assert!(!mask.contains_or(NodeId(boundary), |_| unreachable!()));
        assert!(!mask.contains_or(outside, |_| false));
        assert_eq!(mask.words.as_ptr(), storage);
        assert_eq!(mask.words.len(), 2);
    }
}
