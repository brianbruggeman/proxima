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

use super::extra::{materialize_squeeze, normalized_axis, reject};
use proxima_tensor::Op;
use proxima_tensor::op::ConstantLiteral;

use super::{
    FoldState, LowerError, Value, attr_int, begin_body_iteration, branch_value, concat_pair,
    folded_array, lookup, lower_subgraph_nodes, materialize_view, onnx_dtype_to_op_dtype,
    optional_input, required_graph_attr, slice_axis_range,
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
    fold.constant_values.insert(name.to_string(), count as _);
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

/// `SequenceLength`: a rank-0 int64 folded to the element count, read by a
/// [`super::CONSTANT_SLOTS`] slot such as `Loop`'s trip count.
pub(super) fn lower_length(fold: &mut FoldState, node: &NodeProto<'_>) -> Result<(), LowerError> {
    let count = sequence_input(fold, node, 0)?.len();
    let output = node
        .output
        .first()
        .ok_or_else(|| reject(node, "the node names no output".to_string()))?;
    fold_scalar(fold, output, count as u64, DataType::Int64);
    Ok(())
}

/// `SequenceAt`: the element at a lower-time `position`, negative counting
/// from the end, rebound under the output name.
pub(super) fn lower_at(
    values: &mut BTreeMap<String, Value>,
    fold: &FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let elements = sequence_input(fold, node, 0)?;
    let at = position_input(fold, node, 1, (elements.len(), 0))?
        .ok_or_else(|| reject(node, "the position input is omitted".to_string()))?;
    let output = node
        .output
        .first()
        .ok_or_else(|| reject(node, "the node names no output".to_string()))?;
    values.insert((*output).to_string(), elements[at].clone());
    Ok(())
}

/// `element` with a unit axis inserted at `axis`, read into its own node: the
/// `Unsqueeze` view that `new_axis` stacks along.
fn with_unit_axis(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    element: &Value,
    axis: usize,
) -> Result<Value, LowerError> {
    let base = materialize_view(program, node, element)?;
    let mut shape = base.shape.clone();
    shape.insert(axis, 1);
    let view = (0..shape.len())
        .map(|position| match position.cmp(&axis) {
            core::cmp::Ordering::Less => Some(position as u16),
            core::cmp::Ordering::Equal => None,
            core::cmp::Ordering::Greater => Some(position as u16 - 1),
        })
        .collect();
    let stacked = Value {
        node: base.node,
        shape,
        view: Some(view),
        flatten_source: None,
    };
    materialize_view(program, node, &stacked)
}

/// `ConcatFromSequence(input_sequence; axis, new_axis = 0)`: the elements
/// joined pairwise by [`concat_pair`], the core `Concat` uses. `new_axis`
/// first gives every element a unit axis at `axis` (a stack).
pub(super) fn lower_concat_from(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let elements = sequence_input(fold, node, 0)?;
    let first = elements
        .first()
        .ok_or_else(|| reject(node, "cannot concatenate an empty sequence".to_string()))?;
    let stack = attr_int(node, "new_axis").unwrap_or(0) != 0;
    let axis_attr = attr_int(node, "axis")
        .ok_or_else(|| reject(node, "ConcatFromSequence requires an axis".to_string()))?;
    let rank = first.shape.len() + usize::from(stack);
    let axis = normalized_axis(node, axis_attr, rank)?;
    let mut parts = Vec::with_capacity(elements.len());
    for element in &elements {
        parts.push(if stack {
            with_unit_axis(program, node, element, axis)?
        } else {
            materialize_view(program, node, element)?
        });
    }
    let mut joined = parts.remove(0);
    for part in &parts {
        joined = concat_pair(program, node, &joined, part, axis)?;
    }
    let output = node
        .output
        .first()
        .ok_or_else(|| reject(node, "the node names no output".to_string()))?;
    values.insert((*output).to_string(), joined);
    Ok(())
}

/// One `SequenceMap` input: a sequence supplies its element `k` to iteration
/// `k`, a tensor is passed unchanged to every iteration.
enum MapInput {
    Each(Vec<Value>),
    Whole(Value),
}

fn map_inputs(
    values: &BTreeMap<String, Value>,
    fold: &FoldState,
    node: &NodeProto<'_>,
) -> Result<(Vec<MapInput>, usize), LowerError> {
    let mut inputs = Vec::with_capacity(node.input.len());
    let mut length: Option<usize> = None;
    for (index, name) in node.input.iter().enumerate() {
        if let Some(elements) = fold.sequences.get(*name) {
            if length.is_some_and(|known| known != elements.len()) {
                return Err(reject(
                    node,
                    format!(
                        "input sequences differ in length: {} then {}",
                        length.unwrap_or_default(),
                        elements.len()
                    ),
                ));
            }
            length = Some(elements.len());
            inputs.push(MapInput::Each(elements.clone()));
        } else {
            inputs.push(MapInput::Whole(lookup(values, node, index)?.clone()));
        }
    }
    let count =
        length.ok_or_else(|| reject(node, "needs at least one sequence input".to_string()))?;
    Ok((inputs, count))
}

/// `SequenceMap`: the body subgraph lowered once per element through
/// [`lower_subgraph_nodes`], the way `lower_scan` re-binds its body inputs
/// each iteration; body output `j` of iteration `k` is element `k` of output
/// sequence `j`.
pub(super) fn lower_map(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let body = required_graph_attr(node, "body")?;
    let (inputs, count) = map_inputs(values, fold, node)?;
    if body.input.len() != inputs.len() || body.output.len() != node.output.len() {
        return Err(reject(
            node,
            format!(
                "body has {} inputs and {} outputs but the node has {} and {}",
                body.input.len(),
                body.output.len(),
                inputs.len(),
                node.output.len()
            ),
        ));
    }
    let mut results: Vec<Vec<Value>> = alloc::vec![Vec::with_capacity(count); body.output.len()];
    for step in 0..count {
        begin_body_iteration(values, fold, body);
        for (declared, input) in body.input.iter().zip(&inputs) {
            let bound = match input {
                MapInput::Each(elements) => elements[step].clone(),
                MapInput::Whole(value) => value.clone(),
            };
            values.insert(declared.name.to_string(), bound);
        }
        lower_subgraph_nodes(program, values, fold, body)?;
        for (declared, pieces) in body.output.iter().zip(results.iter_mut()) {
            pieces.push(branch_value(program, values, fold, node, declared.name)?);
        }
    }
    for (name, pieces) in node.output.iter().zip(results) {
        fold.sequences.insert((*name).to_string(), pieces);
    }
    Ok(())
}

/// `SequenceErase`: drops the element at `position` (default the last;
/// negative counts from the end).
pub(super) fn lower_erase(fold: &mut FoldState, node: &NodeProto<'_>) -> Result<(), LowerError> {
    let mut elements = sequence_input(fold, node, 0)?;
    if elements.is_empty() {
        return Err(reject(
            node,
            "cannot erase from an empty sequence".to_string(),
        ));
    }
    let at = position_input(fold, node, 1, (elements.len(), 0))?.unwrap_or(elements.len() - 1);
    elements.remove(at);
    bind_sequence(fold, node, elements)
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

/// The lengths of the pieces along an axis of `extent`: one per slice when
/// `split` is omitted, equal chunks (the last one smaller) for a scalar
/// `split`, the listed lengths for a 1-D `split`.
fn piece_lengths(
    fold: &FoldState,
    node: &NodeProto<'_>,
    extent: u64,
) -> Result<Option<Vec<u64>>, LowerError> {
    let Some(name) = optional_input(node, 1) else {
        return Ok(None);
    };
    let literals = folded_array(fold, name).ok_or_else(|| {
        reject(
            node,
            format!("split {name:?} is a runtime value; piece lengths must be known at lower time"),
        )
    })?;
    let given = literals
        .iter()
        .map(|&literal| u64::try_from(literal as i64).ok())
        .collect::<Option<Vec<u64>>>()
        .ok_or_else(|| reject(node, format!("split {name:?} has a negative length")))?;
    let scalar = fold
        .constant_tensor_shapes
        .get(name)
        .is_some_and(Vec::is_empty);
    if !scalar {
        return exact_partition(node, given, extent).map(Some);
    }
    let chunk = given.first().copied().filter(|&chunk| chunk > 0);
    let chunk = chunk.ok_or_else(|| reject(node, "scalar split must be positive".to_string()))?;
    let count = extent.div_ceil(chunk);
    Ok(Some(
        (0..count)
            .map(|piece| chunk.min(extent - piece * chunk))
            .collect(),
    ))
}

fn exact_partition(
    node: &NodeProto<'_>,
    lengths: Vec<u64>,
    extent: u64,
) -> Result<Vec<u64>, LowerError> {
    let total: u64 = lengths.iter().sum();
    if total == extent {
        return Ok(lengths);
    }
    Err(reject(
        node,
        format!("split lengths sum to {total} but the axis has {extent} elements"),
    ))
}

/// `SplitToSequence(input, split?; axis = 0, keepdims = 1)`: each piece is one
/// [`slice_axis_range`] window along `axis`, the same window `Split` cuts. With
/// no `split` every slice is its own element and `keepdims = 0` drops the
/// axis; a given `split` ignores `keepdims`.
pub(super) fn lower_split_to_sequence(
    program: &mut Vec<Op>,
    values: &BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let input = lookup(values, node, 0)?.clone();
    let rank = input.shape.len();
    let axis = normalized_axis(node, attr_int(node, "axis").unwrap_or(0), rank)?;
    let extent = input.shape[axis];
    let given = piece_lengths(fold, node, extent)?;
    let drop_axis = given.is_none() && attr_int(node, "keepdims").unwrap_or(1) == 0;
    let lengths = given.unwrap_or_else(|| alloc::vec![1; extent as usize]);
    let kept: Vec<usize> = (0..rank).filter(|&other| other != axis).collect();
    let mut start = 0;
    let mut elements = Vec::with_capacity(lengths.len());
    for length in lengths {
        let piece = slice_axis_range(program, &input, axis, start, length);
        start += length;
        elements.push(if drop_axis {
            let shape = kept.iter().map(|&other| piece.shape[other]).collect();
            materialize_squeeze(program, node, &piece, &kept, shape)?
        } else {
            piece
        });
    }
    bind_sequence(fold, node, elements)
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
