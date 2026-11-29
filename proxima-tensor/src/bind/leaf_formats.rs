use super::*;
#[cfg(feature = "std")]
use crate::cpu::QuantizedBlock;

/// The packed formats of a program's `Op::Input` leaves, read from the bound
/// blocks' own descriptions and nowhere else.
///
/// Built only by [`LeafFormats::from_blocks`] (the blocks a caller really
/// binds) or [`LeafFormats::none`] (no packed leaf). There is no insert and no
/// map constructor, so a driver cannot choose a format for a leaf: bind stamps
/// what the blocks say into every [`BoundOperand`] that reads the leaf, and
/// every backend reads it from the op ([`BoundOp::operand_formats`]).
///
/// Composes [`block_node_ids`] (which nodes are inputs) with
/// [`QuantizedBlock::format`] (what each block holds), the same join
/// `cpu::packed_leaf_nodes` did for the set this replaces.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LeafFormats {
    formats: BTreeMap<NodeId, NumericFormat>,
}

impl LeafFormats {
    /// No packed leaf: every bound operand keeps `None` for its format.
    #[must_use]
    pub fn none() -> Self {
        Self::default()
    }

    /// The formats of `blocks`, zipped with `program`'s input nodes in order. Needs `std`: the blocks are `crate::cpu` values.
    #[cfg(feature = "std")]
    #[must_use]
    pub fn from_blocks(program: &[Op], blocks: &[QuantizedBlock<'_>]) -> Self {
        let formats = block_node_ids(program)
            .into_iter()
            .zip(blocks)
            .filter_map(|(node, block)| block.format().map(|format| (node, format)))
            .collect();
        Self { formats }
    }

    /// The formats of a node-keyed block map (the pooled and arena evaluators' shape).
    #[cfg(feature = "std")]
    #[must_use]
    pub(crate) fn from_block_map(blocks: &BTreeMap<NodeId, QuantizedBlock<'_>>) -> Self {
        let formats = blocks
            .iter()
            .filter_map(|(node, block)| block.format().map(|format| (*node, format)))
            .collect();
        Self { formats }
    }

    /// The format `node`'s block declared, or `None` for a dense or unknown leaf.
    #[must_use]
    pub fn get(&self, node: NodeId) -> Option<NumericFormat> {
        self.formats.get(&node).copied()
    }

    pub(crate) fn is_packed(&self, node: NodeId) -> bool {
        self.formats.contains_key(&node)
    }
}

/// Last step of every bind entry: sets each operand's format to the one its
/// leaf's block declared.
pub(super) fn stamp_formats(mut resolved: Vec<BoundOp>, formats: &LeafFormats) -> Vec<BoundOp> {
    for bound in &mut resolved {
        for operand in bound.read_sources_mut() {
            operand.3 = formats.get(operand.0);
        }
    }
    resolved
}
