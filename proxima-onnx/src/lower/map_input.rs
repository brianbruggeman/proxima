//! Map graph inputs as lower-time keys beside live values.
//!
//! A map never enters the IR. Its keys are lower-time facts, pinned per data set as
//! [`super::InputStructure::Map`] and held in [`FoldState::maps`]; its values are an ordinary
//! live leaf named `<input>.values`, aligned to the keys (or a lower-time string tensor under that
//! name when the values are strings, which cannot be live). The same pinning contract as sequence
//! lengths: a different key set is a new lowering.
//!
//! Composes [`FoldState`], [`super::bind_input_leaf`] and [`string_tensor::bind_string_input`].

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::string::{String, ToString};

use alloc::vec::Vec;

use proxima_tensor::Op;

use super::string_tensor::{self, StringTensor};
use super::{
    FoldState, GraphProto, InputStructure, LowerError, NamedStructures, Value, bind_input_leaf,
    live_leaf_dtype, onnx_dtype_to_op_dtype, pinned_structure,
};
use crate::messages::{TypeValue, ValueInfoProto};
use crate::types::DataType;

/// The lower-time keys of a map input: int64 words or a string tensor.
#[derive(Debug, Clone, PartialEq)]
pub enum MapKeys {
    Int64(Vec<i64>),
    Strings(StringTensor),
}

/// The values of a map input: the shape of the live `<input>.values` leaf, or lower-time strings.
#[derive(Debug, Clone, PartialEq)]
pub enum MapValues {
    Live(Vec<u64>),
    Strings(StringTensor),
}

/// Whether `input` is declared as a map.
pub(super) fn is_map_type(input: &ValueInfoProto<'_>) -> bool {
    let value = input
        .r#type
        .as_ref()
        .and_then(|declared| declared.value.as_ref());
    matches!(value, Some(TypeValue::Map(_)))
}

fn refuse_input(input: &ValueInfoProto<'_>, reason: &str) -> LowerError {
    LowerError::UnsupportedShape {
        name: input.name.to_string(),
        op_type: "graph_input".to_string(),
        reason: reason.to_string(),
    }
}

// the declared key type and, when the values are tensors, their element type
fn declared_types(input: &ValueInfoProto<'_>) -> Option<(i32, Option<i32>)> {
    let value = input
        .r#type
        .as_ref()
        .and_then(|declared| declared.value.as_ref());
    let Some(TypeValue::Map(map)) = value else {
        return None;
    };
    let value_type = map
        .value_type
        .as_ref()
        .and_then(|declared| declared.value.as_ref());
    let element = match value_type {
        Some(TypeValue::Tensor(tensor)) => Some(tensor.elem_type),
        _ => None,
    };
    Some((map.key_type, element))
}

fn distinct<Key: Ord>(
    input: &ValueInfoProto<'_>,
    mut keys: impl Iterator<Item = Key>,
) -> Result<(), LowerError> {
    let mut seen = BTreeSet::new();
    let unique = keys.all(|key| seen.insert(key));
    unique
        .then_some(())
        .ok_or_else(|| refuse_input(input, "map input repeats a key"))
}

fn flat_len(input: &ValueInfoProto<'_>, dims: &[u64], count: usize) -> Result<(), LowerError> {
    if dims == [count as u64] {
        return Ok(());
    }
    Err(refuse_input(
        input,
        "map keys and values must be one-dimensional and of equal length",
    ))
}

fn key_count(
    input: &ValueInfoProto<'_>,
    key_type: i32,
    keys: &MapKeys,
) -> Result<usize, LowerError> {
    let count = match (keys, key_type == DataType::String as i32) {
        (MapKeys::Int64(words), false) => {
            distinct(input, words.iter())?;
            words.len()
        }
        (MapKeys::Strings((dims, items)), true) => {
            flat_len(input, dims, items.len())?;
            distinct(input, items.iter())?;
            items.len()
        }
        _ => {
            return Err(refuse_input(
                input,
                "map keys are pinned in a form the declared key type does not take",
            ));
        }
    };
    if count == 0 {
        return Err(refuse_input(input, "map input has no entries"));
    }
    Ok(count)
}

fn refuse_mismatched_values(graph: &GraphProto<'_>, input: &ValueInfoProto<'_>) -> LowerError {
    let consumers: Vec<&str> = graph
        .node
        .iter()
        .filter(|node| node.input.contains(&input.name))
        .map(|node| node.op_type)
        .collect();
    let reason = format!(
        "string map values cannot be live and other values cannot be lower-time strings; \
         consumed by {}",
        consumers.join(", ")
    );
    refuse_input(input, &reason)
}

fn live_values(
    graph: &GraphProto<'_>,
    input: &ValueInfoProto<'_>,
    (element, count): (i32, usize),
    shape: &[u64],
    (program, values): (&mut Vec<Op>, &mut BTreeMap<String, Value>),
) -> Result<Vec<String>, LowerError> {
    flat_len(input, shape, count)?;
    let dtype = live_leaf_dtype(graph, input, onnx_dtype_to_op_dtype(element))?;
    let name = format!("{}.values", input.name);
    bind_input_leaf(program, values, &name, dtype, shape.to_vec());
    Ok(alloc::vec![name])
}

fn string_values(
    input: &ValueInfoProto<'_>,
    count: usize,
    tensor: &StringTensor,
    fold: &mut FoldState,
) -> Result<Vec<String>, LowerError> {
    flat_len(input, &tensor.0, count)?;
    if tensor.1.len() != count {
        return Err(refuse_input(
            input,
            "map keys and values must be one-dimensional and of equal length",
        ));
    }
    string_tensor::bind_string_input(fold, &format!("{}.values", input.name), tensor);
    Ok(Vec::new())
}

/// Binds a map input: its keys into [`FoldState::maps`] and its values as a live leaf or fold
/// strings. Returns the live leaf names in feed order.
pub(super) fn bind_map_input(
    graph: &GraphProto<'_>,
    input: &ValueInfoProto<'_>,
    structures: &NamedStructures,
    (program, values): (&mut Vec<Op>, &mut BTreeMap<String, Value>),
    fold: &mut FoldState,
) -> Result<Vec<String>, LowerError> {
    let (key_type, element) = declared_types(input)
        .ok_or_else(|| refuse_input(input, "map input has no declared map type"))?;
    let element = element.ok_or_else(|| refuse_input(input, "map values must be tensors"))?;
    let InputStructure::Map {
        keys,
        values: pinned,
    } = pinned_structure(input, structures)?
    else {
        return Err(refuse_input(input, "map input is not pinned as a map"));
    };
    let count = key_count(input, key_type, keys)?;
    let strings = element == DataType::String as i32;
    let leaves = match (pinned, strings) {
        (MapValues::Live(shape), false) => {
            live_values(graph, input, (element, count), shape, (program, values))?
        }
        (MapValues::Strings(tensor), true) => string_values(input, count, tensor, fold)?,
        _ => return Err(refuse_mismatched_values(graph, input)),
    };
    fold.element_types
        .insert(format!("{}.values", input.name), element);
    fold.maps.insert(input.name.to_string(), keys.clone());
    Ok(leaves)
}
