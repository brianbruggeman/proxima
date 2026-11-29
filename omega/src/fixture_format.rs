//! Test fixtures that describe a hand-built bound op whose weight operand reads a packed leaf: the
//! format sits in the operand's own slot, as a bind stamps it from a block's description. Production
//! code never calls this; a test that binds a program builds its formats with
//! [`proxima_tensor::bind::LeafFormats::from_blocks`] instead.

use proxima_tensor::{BoundOp, BoundOpKind, NodeId};

use crate::lowering::Codec;

/// `bound` with every operand that reads `node` holding `format`.
#[must_use]
pub(crate) fn reading_packed(mut bound: BoundOp, node: NodeId, format: Codec) -> BoundOp {
    let (BoundOpKind::Reduce { operands, .. }
    | BoundOpKind::Elementwise { operands, .. }
    | BoundOpKind::RoundBatchedReduce { operands, .. }
    | BoundOpKind::CachedAttention { operands, .. }) = &mut bound.kind
    else {
        // any other kind has no operand reading a fixture's packed leaf
        return bound;
    };
    operands
        .iter_mut()
        .filter(|operand| operand.0 == node)
        .for_each(|operand| operand.3 = Some(format));
    bound
}
