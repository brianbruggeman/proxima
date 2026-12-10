//! Sequence ops over lower-time structure: a sequence is a `Vec<Value>` in
//! [`FoldState::sequences`], its elements ordinary tensor [`Value`]s, so no
//! op here emits an [`proxima_tensor::Op`]. A position or length that is not
//! known at lower time is refused by name, never truncated.
//!
//! Composes [`FoldState::sequences`] and [`lookup`].

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use super::extra::reject;
use super::{FoldState, LowerError, Value, lookup};
use crate::messages::NodeProto;

fn bind_sequence(
    fold: &mut FoldState,
    node: &NodeProto<'_>,
    elements: Vec<Value>,
) -> Result<(), LowerError> {
    let name = node
        .output
        .first()
        .ok_or_else(|| reject(node, "the node names no output".to_string()))?;
    fold.sequences.insert((*name).to_string(), elements);
    Ok(())
}

/// `SequenceConstruct`: the inputs, in order, become the elements.
pub(super) fn lower_construct(
    values: &BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let elements = (0..node.input.len())
        .map(|index| lookup(values, node, index).cloned())
        .collect::<Result<Vec<_>, _>>()?;
    if elements.is_empty() {
        return Err(reject(
            node,
            format!("{} needs at least one input tensor", node.op_type),
        ));
    }
    bind_sequence(fold, node, elements)
}
