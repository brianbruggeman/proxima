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
use super::{FoldState, LowerError, Value, folded_array, lookup, optional_input};
use crate::messages::NodeProto;

fn sequence_input(
    fold: &FoldState,
    node: &NodeProto<'_>,
    index: usize,
) -> Result<Vec<Value>, LowerError> {
    let name = node.input.get(index).copied().unwrap_or_default();
    fold.sequences.get(name).cloned().ok_or_else(|| {
        reject(
            node,
            format!("input {name:?} is not a sequence known at lower time"),
        )
    })
}

/// The position operand at `index` as an index into `length` elements:
/// negative counts from the end, and `extra` extends the valid range by one
/// for an insertion point. `None` when the operand is absent.
fn position_input(
    fold: &FoldState,
    node: &NodeProto<'_>,
    index: usize,
    (length, extra): (usize, usize),
) -> Result<Option<usize>, LowerError> {
    let Some(name) = optional_input(node, index) else {
        return Ok(None);
    };
    let literal = folded_array(fold, name)
        .and_then(|data| data.first().copied())
        .ok_or_else(|| {
            reject(
                node,
                format!(
                    "position {name:?} is a runtime value; a sequence position must be known at lower time"
                ),
            )
        })?;
    let count = length as i64;
    let given = literal as i64;
    let wrapped = if given < 0 { given + count } else { given };
    usize::try_from(wrapped)
        .ok()
        .filter(|&position| position < length + extra)
        .map(Some)
        .ok_or_else(|| {
            reject(
                node,
                format!("position {given} is out of range for a sequence of {length} elements"),
            )
        })
}

/// `SequenceInsert`: the tensor goes in at `position` (default the end;
/// negative counts from the end).
pub(super) fn lower_insert(
    values: &BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let mut elements = sequence_input(fold, node, 0)?;
    let tensor = lookup(values, node, 1)?.clone();
    let at = position_input(fold, node, 2, (elements.len(), 1))?.unwrap_or(elements.len());
    elements.insert(at, tensor);
    bind_sequence(fold, node, elements)
}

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
