//! `CastMap` over a map graph input ([`super::map_input`]): the values in ascending key order.
//!
//! DENSE is `Gather(values, argsort(keys))`, one output slot per entry. SPARSE is `out[key] =
//! value` with zero elsewhere over `max_map` slots, lowered as the same padded gather
//! [`super::ml_dict_vectorizer`] uses (an unfilled slot points at the appended zero), and a key
//! outside `0..max_map` is a lower-time error. The positions are lower-time facts, so values are
//! copied and never multiplied by a mask.
//!
//! Refused by name: `TO_STRING` (a live value cannot become a string), string values (the spec
//! defines no parse), and non-int64 keys.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use proxima_tensor::Op;

use super::function::{BodyStep, lower_body};
use super::map_input::MapKeys;
use super::ml::scope_name;
use super::ml_dict_vectorizer::padded_gather_steps;
use super::string_tensor::refuse;
use super::{FoldState, LowerError, Value, attr_int, attr_str};
use crate::messages::NodeProto;
use crate::types::DataType;

#[derive(Clone, Copy, PartialEq)]
enum Target {
    Floats,
    Integers,
}

fn text_attribute(node: &NodeProto<'_>, name: &str, default: &str) -> String {
    attr_str(node, name).map_or_else(
        || default.to_string(),
        |text| String::from_utf8_lossy(text).into_owned(),
    )
}

fn cast_target(node: &NodeProto<'_>) -> Result<Target, LowerError> {
    let name = text_attribute(node, "cast_to", "TO_FLOAT");
    match name.as_str() {
        "TO_FLOAT" => Ok(Target::Floats),
        "TO_INT64" => Ok(Target::Integers),
        "TO_STRING" => Err(refuse(
            node,
            "cast_to TO_STRING over live values needs a lower-time string result".to_string(),
        )),
        other => Err(refuse(node, format!("cast_to {other:?} is not lowered"))),
    }
}

fn is_sparse(node: &NodeProto<'_>) -> Result<bool, LowerError> {
    let form = text_attribute(node, "map_form", "DENSE");
    match form.as_str() {
        "DENSE" => Ok(false),
        "SPARSE" => Ok(true),
        other => Err(refuse(node, format!("map_form {other:?} is not lowered"))),
    }
}

fn dense_positions(keys: &[i64]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..keys.len()).collect();
    order.sort_by_key(|&index| keys.get(index).copied());
    order
}

// a slot no key names keeps the key count, the index of the appended zero
fn sparse_positions(node: &NodeProto<'_>, keys: &[i64]) -> Result<Vec<usize>, LowerError> {
    let max_map = attr_int(node, "max_map").unwrap_or(1);
    let length = usize::try_from(max_map)
        .ok()
        .filter(|&length| length > 0)
        .ok_or_else(|| refuse(node, format!("max_map {max_map} must be positive")))?;
    let mut table = alloc::vec![keys.len(); length];
    for (position, &key) in keys.iter().enumerate() {
        let message = || format!("key {key} is outside the output length max_map {max_map}");
        let slot = usize::try_from(key)
            .ok()
            .and_then(|index| table.get_mut(index))
            .ok_or_else(|| refuse(node, message()))?;
        *slot = position;
    }
    Ok(table)
}

fn lowered_steps(
    node: &NodeProto<'_>,
    (leaf, positions): (&str, &[usize]),
    (sparse, target): (bool, Target),
) -> Vec<BodyStep> {
    let output = node.output.first().copied().unwrap_or("");
    let gathered = scope_name(node, "cast_map", "Gathered");
    let into = if target == Target::Integers {
        gathered.as_str()
    } else {
        output
    };
    let mut steps = if sparse {
        padded_gather_steps(node, ("cast_map", into), (leaf, positions))
    } else {
        let indices: Vec<i64> = positions.iter().map(|&index| index as i64).collect();
        let table = scope_name(node, "cast_map", "Positions");
        alloc::vec![
            BodyStep::ints_constant(&table, &indices),
            BodyStep::new("Gather", &[leaf, &table], &[into]).int("axis", 0),
        ]
    };
    if target == Target::Integers {
        let target_type = DataType::Int64 as i64;
        steps.push(BodyStep::new("Cast", &[into], &[output]).int("to", target_type));
    }
    steps
}

fn refuse_unlowered_values(
    fold: &FoldState,
    node: &NodeProto<'_>,
    leaf: &str,
) -> Result<(), LowerError> {
    if fold.strings.contains_key(leaf) {
        let reason = "string map values have no defined parse, so they are not cast";
        return Err(refuse(node, reason.to_string()));
    }
    if fold.element_types.get(leaf) == Some(&(DataType::Float as i32)) {
        return Ok(());
    }
    Err(refuse(
        node,
        "map values are not a kind the op defines".to_string(),
    ))
}

pub(super) fn lower_cast_map(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let input = node.input.first().copied().unwrap_or("");
    let keys = fold.maps.get(input).cloned();
    let keys = keys.ok_or_else(|| refuse(node, format!("input {input:?} is not a map input")))?;
    let MapKeys::Int64(words) = keys else {
        let reason = "map key must be an int64 and the keys are not";
        return Err(refuse(node, reason.to_string()));
    };
    let leaf = format!("{input}.values");
    refuse_unlowered_values(fold, node, &leaf)?;
    let target = cast_target(node)?;
    let sparse = is_sparse(node)?;
    let positions = if sparse {
        sparse_positions(node, &words)?
    } else {
        dense_positions(&words)
    };
    let steps = lowered_steps(node, (&leaf, &positions), (sparse, target));
    lower_body(program, values, fold, &steps)
}
