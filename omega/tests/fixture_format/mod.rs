//! Fixture shared by the integration tests, examples and benches that hand-build a bound op whose
//! operand reads a packed leaf: the format sits in the operand's own slot, as a bind stamps it from
//! a block's description. A caller that binds a program builds its formats with
//! `proxima_tensor::bind::LeafFormats::from_blocks` instead.

use omega::Codec;
use proxima_tensor::{BoundOp, BoundOpKind, NodeId};

/// `bound` with every operand that reads `node` holding `format`.
#[must_use]
pub fn reading_packed(mut bound: BoundOp, node: NodeId, format: Codec) -> BoundOp {
    let (BoundOpKind::Reduce { operands, .. }
    | BoundOpKind::Elementwise { operands, .. }
    | BoundOpKind::CachedAttention { operands, .. }) = &mut bound.kind
    else {
        return bound;
    };
    operands
        .iter_mut()
        .filter(|operand| operand.0 == node)
        .for_each(|operand| operand.3 = Some(format));
    bound
}

/// The cache renderer addresses each scalar by a whole number of bytes.
#[allow(dead_code)]
pub fn scalar_caches() -> impl Iterator<Item = Codec> {
    Codec::ALL.into_iter().filter(|format| {
        matches!(format, Codec::Scalar(layout) if layout.is_float() && layout.width().is_multiple_of(u8::BITS as u8))
    })
}
