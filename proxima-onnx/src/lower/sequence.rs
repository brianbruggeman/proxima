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
use proxima_tensor::op::ConstantLiteral;

use super::{
    FoldState, LowerError, Value, folded_array, lookup, onnx_dtype_to_op_dtype, optional_input,
};
use crate::messages::NodeProto;
use crate::types::DataType;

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

/// Records a rank-0 lower-time constant `name` of element type `kind`, the
/// way `Size` records its count.
fn fold_scalar(fold: &mut FoldState, name: &str, count: u64, kind: DataType) {
    fold.constant_arrays
        .insert(name.to_string(), alloc::vec![count as ConstantLiteral]);
    fold.constant_dtypes
        .insert(name.to_string(), onnx_dtype_to_op_dtype(kind as i32));
    fold.constant_tensor_shapes
        .insert(name.to_string(), Vec::new());
}

/// Whether the optional named `name` holds a value: bound as a tensor, a
/// sequence or folded data. An unbound name is an error, not "absent".
fn holds_value(
    values: &BTreeMap<String, Value>,
    fold: &FoldState,
    node: &NodeProto<'_>,
    name: &str,
) -> Result<bool, LowerError> {
    if fold.absent.contains(name) {
        return Ok(false);
    }
    let bound = values.contains_key(name)
        || fold.sequences.contains_key(name)
        || folded_array(fold, name).is_some();
    if bound {
        return Ok(true);
    }
    Err(reject(
        node,
        format!("input {name:?} is neither a value nor a known-absent optional"),
    ))
}

/// `OptionalHasElement`: a rank-0 bool, true when the input is present. An
/// omitted input (the empty name) is absent.
pub(super) fn lower_has_element(
    values: &BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let present = match optional_input(node, 0) {
        Some(name) => holds_value(values, fold, node, name)?,
        None => false,
    };
    let output = node
        .output
        .first()
        .ok_or_else(|| reject(node, "the node names no output".to_string()))?;
    fold_scalar(fold, output, u64::from(present), DataType::Bool);
    Ok(())
}

/// Rebinds the value or sequence named `from` under `to`; a known-absent
/// optional or an unbound name is an error naming the node and the input.
fn bind_payload(
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
    (from, to): (&str, &str),
) -> Result<(), LowerError> {
    if let Some(sequence) = fold.sequences.get(from).cloned() {
        fold.sequences.insert(to.to_string(), sequence);
        return Ok(());
    }
    let value = values
        .get(from)
        .cloned()
        .ok_or_else(|| reject(node, format!("input {from:?} holds no value at lower time")))?;
    values.insert(to.to_string(), value);
    Ok(())
}

/// `OptionalGetElement`: the payload of a present optional, which is the
/// optional's own value (a plain tensor or sequence is its own payload).
pub(super) fn lower_get_element(
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let input = optional_input(node, 0)
        .ok_or_else(|| reject(node, "the optional input is omitted".to_string()))?;
    let output = node
        .output
        .first()
        .ok_or_else(|| reject(node, "the node names no output".to_string()))?;
    bind_payload(values, fold, node, (input, output))
}

/// `Optional`: wraps its input; an omitted input makes the output a known
/// absent optional, so the element type comes from the `type` attribute and
/// binds nothing.
pub(super) fn lower_optional(
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let output = node
        .output
        .first()
        .ok_or_else(|| reject(node, "the node names no output".to_string()))?;
    match optional_input(node, 0) {
        Some(input) => bind_payload(values, fold, node, (input, output)),
        None => {
            fold.absent.insert((*output).to_string());
            Ok(())
        }
    }
}

/// `SequenceEmpty`: a sequence of no elements; its `dtype` attribute names
/// the element type, which no element here needs.
pub(super) fn lower_empty(fold: &mut FoldState, node: &NodeProto<'_>) -> Result<(), LowerError> {
    bind_sequence(fold, node, Vec::new())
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
