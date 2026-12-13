//! `DictVectorizer` over a map graph input ([`super::map_input`]). The reference
//! (`op_dict_vectorizer.py:41-45`, the single-dict path; the list-of-dicts path `:13-39` is
//! unreachable because the spec's `T1` is one map) answers `[x.get(k, 0) for k in vocabulary]`: one
//! slot per vocabulary entry in vocabulary order, the map's value or zero, a 1-D `[C]` output, and
//! keys the vocabulary does not name ignored.
//!
//! The key positions are lower-time facts, so the lowering is `Concat(values, zero)` then a `Gather`
//! of constant indices (an absent key points at the zero slot). Values are copied, never multiplied
//! by a 0/1 mask, so a non-finite value in an ignored key cannot reach the output. String values
//! are lower-time: the picked strings become a lower-time string tensor, and an absent key has no
//! defined string default, so it is refused. Values of the wide element type are refused because the
//! live leaf is narrower.
//!
//! Composes [`super::function::lower_body`] over `Concat` and `Gather`, as `ArrayFeatureExtractor`
//! does in [`super::ml`].

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use proxima_tensor::Op;

use super::function::{BodyStep, lower_body};
use super::map_input::MapKeys;
use super::ml::scope_name;
use super::string_tensor::refuse;
use super::{FoldState, LowerError, Value, find_attr};
use crate::messages::NodeProto;
use crate::types::DataType;

fn position_of<Key: PartialEq>(keys: &[Key], wanted: impl Fn(&Key) -> bool) -> usize {
    keys.iter().position(wanted).unwrap_or(keys.len())
}

// an absent key maps to the key count, the index of the appended zero slot
fn vocabulary_positions(node: &NodeProto<'_>, keys: &MapKeys) -> Result<Vec<usize>, LowerError> {
    let ints = find_attr(node, "int64_vocabulary");
    let texts = find_attr(node, "string_vocabulary");
    match (ints, texts, keys) {
        (Some(attribute), None, MapKeys::Int64(words)) => Ok(attribute
            .ints
            .iter()
            .map(|entry| position_of(words, |word| word == entry))
            .collect()),
        (None, Some(attribute), MapKeys::Strings((_, items))) => Ok(attribute
            .strings
            .iter()
            .map(|entry| position_of(items, |item| item.as_bytes() == *entry))
            .collect()),
        (Some(_), None, _) | (None, Some(_), _) => Err(refuse(
            node,
            "the vocabulary kind differs from the map key kind".to_string(),
        )),
        _ => Err(refuse(
            node,
            "exactly one non-empty vocabulary must be defined".to_string(),
        )),
    }
}

fn fold_string_values(
    fold: &mut FoldState,
    node: &NodeProto<'_>,
    (leaf, positions): (&str, &[usize]),
) -> Result<(), LowerError> {
    let items = fold.strings.get(leaf).map(|(_, items)| items.as_slice());
    let picked: Option<Vec<String>> = positions
        .iter()
        .map(|&position| items.and_then(|all| all.get(position).cloned()))
        .collect();
    let reason = "string values have no default for a vocabulary key absent from the map";
    let picked = picked.ok_or_else(|| refuse(node, reason.to_string()))?;
    let output = node.output.first().copied().unwrap_or("");
    let dims = alloc::vec![picked.len() as u64];
    fold.strings.insert(output.to_string(), (dims, picked));
    Ok(())
}

fn refuse_wide_values(
    fold: &FoldState,
    node: &NodeProto<'_>,
    leaf: &str,
) -> Result<(), LowerError> {
    if fold.element_types.get(leaf) != Some(&(DataType::Double as i32)) {
        return Ok(());
    }
    let reason = "map values need a wider live leaf than the lowering binds";
    Err(refuse(node, reason.to_string()))
}

// shared with CastMap's sparse form: an index equal to the leaf length picks the appended zero slot
pub(super) fn padded_gather_steps(
    node: &NodeProto<'_>,
    (family, output): (&str, &str),
    (leaf, positions): (&str, &[usize]),
) -> Vec<BodyStep> {
    let name = |local: &str| scope_name(node, family, local);
    let indices: Vec<i64> = positions.iter().map(|&position| position as i64).collect();
    alloc::vec![
        BodyStep::floats_constant(&name("Zero"), &[0.0]),
        BodyStep::new("CastLike", &[&name("Zero"), leaf], &[&name("ZeroLike")]),
        BodyStep::new("Concat", &[leaf, &name("ZeroLike")], &[&name("Padded")]).int("axis", 0),
        BodyStep::ints_constant(&name("Positions"), &indices),
        BodyStep::new("Gather", &[&name("Padded"), &name("Positions")], &[output]).int("axis", 0),
    ]
}

pub(super) fn lower_dict_vectorizer(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let input = node.input.first().copied().unwrap_or("");
    let keys = fold.maps.get(input).cloned();
    let keys = keys.ok_or_else(|| refuse(node, format!("input {input:?} is not a map input")))?;
    let positions = vocabulary_positions(node, &keys)?;
    let leaf = format!("{input}.values");
    if fold.strings.contains_key(&leaf) {
        return fold_string_values(fold, node, (&leaf, &positions));
    }
    refuse_wide_values(fold, node, &leaf)?;
    let output = node.output.first().copied().unwrap_or("");
    let steps = padded_gather_steps(node, ("dict_vectorizer", output), (&leaf, &positions));
    lower_body(program, values, fold, &steps)
}
