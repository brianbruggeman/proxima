//! `ZipMap`: a `[N, C]` tensor and `C` attribute keys become a sequence of `N` maps. Row `i` is
//! the map `{key_j: X[i, j]}`, columns pairing one-by-one with the keys in attribute order
//! (`Operators-ml.md:1176-1178`, `:1210`).
//!
//! A map never enters the IR (see [`super::map_input`]). Each element of the sequence is the row's
//! values as a `[C]` value, sliced the way `SplitToSequence` slices ([`super::sequence`]); the
//! keys are lower-time, recorded in [`FoldState::maps`] under `<output>[i]` and returned out of
//! band by [`super::lower_graph_with_maps`], as [`super::NamedStrings`] returns string tensors.
//!
//! Refused by name: neither or both label attributes, a column count that differs from the key
//! count, an input that is not a matrix, an empty batch, and repeated labels (a map holds one
//! value per key).

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use proxima_tensor::Op;

use super::extra::materialize_squeeze;
use super::map_input::MapKeys;
use super::string_tensor::refuse;
use super::{FoldState, LowerError, Value, find_attr, lookup, slice_axis_range};
use crate::messages::NodeProto;

fn text_labels(node: &NodeProto<'_>, entries: &[&[u8]]) -> Result<MapKeys, LowerError> {
    let items: Result<Vec<String>, _> = entries
        .iter()
        .map(|bytes| core::str::from_utf8(bytes).map(String::from))
        .collect();
    let items = items.map_err(|_| refuse(node, "a string label is not valid text".to_string()))?;
    Ok(MapKeys::Strings((alloc::vec![items.len() as u64], items)))
}

fn labels(node: &NodeProto<'_>) -> Result<MapKeys, LowerError> {
    let ints = find_attr(node, "classlabels_int64s").filter(|found| !found.ints.is_empty());
    let texts = find_attr(node, "classlabels_strings").filter(|found| !found.strings.is_empty());
    match (ints, texts) {
        (Some(found), None) => Ok(MapKeys::Int64(found.ints.clone())),
        (None, Some(found)) => text_labels(node, &found.strings),
        (Some(_), Some(_)) => Err(refuse(
            node,
            "zipmap takes classlabels_int64s or classlabels_strings, not both".to_string(),
        )),
        (None, None) => Err(refuse(
            node,
            "zipmap needs one of classlabels_int64s or classlabels_strings".to_string(),
        )),
    }
}

fn label_count(node: &NodeProto<'_>, keys: &MapKeys) -> Result<usize, LowerError> {
    let unique = match keys {
        MapKeys::Int64(words) => words.iter().collect::<BTreeSet<_>>().len() == words.len(),
        MapKeys::Strings((_, items)) => items.iter().collect::<BTreeSet<_>>().len() == items.len(),
    };
    let count = match keys {
        MapKeys::Int64(words) => words.len(),
        MapKeys::Strings((_, items)) => items.len(),
    };
    unique
        .then_some(count)
        .ok_or_else(|| refuse(node, "zipmap labels repeat a key".to_string()))
}

fn matrix_extents(node: &NodeProto<'_>, input: &Value) -> Result<(u64, u64), LowerError> {
    match input.shape.as_slice() {
        &[rows, columns] if rows > 0 => Ok((rows, columns)),
        other => {
            let reason = format!("zipmap needs a non-empty [N, C] matrix, the input is {other:?}");
            Err(refuse(node, reason))
        }
    }
}

fn row_values(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    input: &Value,
    row: u64,
) -> Result<Value, LowerError> {
    let piece = slice_axis_range(program, input, 0, row, 1);
    materialize_squeeze(program, node, &piece, &[1], alloc::vec![input.shape[1]])
}

pub(super) fn lower_zip_map(
    program: &mut Vec<Op>,
    values: &BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let keys = labels(node)?;
    let count = label_count(node, &keys)?;
    let input = lookup(values, node, 0)?.clone();
    let (rows, columns) = matrix_extents(node, &input)?;
    if columns != count as u64 {
        let reason = format!("zipmap has {columns} columns but {count} keys");
        return Err(refuse(node, reason));
    }
    let output = node.output.first().copied().unwrap_or("");
    let elements: Result<Vec<Value>, _> = (0..rows)
        .map(|row| row_values(program, node, &input, row))
        .collect();
    (0..rows).for_each(|row| {
        fold.maps.insert(format!("{output}[{row}]"), keys.clone());
    });
    fold.sequences.insert(output.to_string(), elements?);
    Ok(())
}
