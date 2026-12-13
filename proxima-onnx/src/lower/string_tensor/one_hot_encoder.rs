//! `OneHotEncoder` (`ai.onnx.ml`) from `op_one_hot_encoder.py`: the output is `x.shape + [len(classes)]`
//! and element `[.., j]` is one where `x` equals the `j`th category, taken from `cats_int64s` when
//! non-empty (`:12-17`). A numeric `x` lowers as one `Equal(Unsqueeze(x, -1), cats)` and a `CastLike`
//! to the category constant's float type, never one `Equal` per category. A string `x` with string
//! categories is lower-time and folds like [`super::fold_string_equal`].
//!
//! The reference looks values up in a dict (`classes.get(v)`, `:29`, `:34`), so 1.5 matches no integer
//! category although the spec text says float input is cast to integer; the reference wins, so the
//! compare is a plain `Equal` with no `Trunc`. The reference builds `classes = {v: i}`, so a
//! duplicate category shrinks the last dimension and is refused. A category beyond 2^24 and a wide
//! float `x` are refused because a live leaf holds integers exactly only up to there. `zeros=0`
//! raises on a row with no category (`:37-51`): checked at lower time for a lower-time `x`, refused
//! for a live one.

use alloc::collections::BTreeMap;
use alloc::collections::BTreeSet;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Display;

use proxima_tensor::Op;
use proxima_tensor::op::ConstantLiteral;

use super::super::function::{BodyStep, lower_body};
use super::super::ml::scope_name;
use super::super::{FoldState, LowerError, Value, attr_int, find_attr, folded_array};
use super::{bind_numeric_output, operand, refuse, refuse_unknown_attributes};
use crate::messages::NodeProto;
use crate::types::DataType;

const EXACT_INTEGER_LIMIT: u64 = 16_777_216;
const ATTRIBUTES: [&str; 3] = ["cats_int64s", "cats_strings", "zeros"];

fn cat_ints<'node>(node: &'node NodeProto<'_>) -> &'node [i64] {
    find_attr(node, "cats_int64s").map_or(&[], |attribute| attribute.ints.as_slice())
}

fn cat_strings(node: &NodeProto<'_>) -> Result<Vec<String>, LowerError> {
    let items = find_attr(node, "cats_strings").map_or(&[][..], |attribute| &attribute.strings[..]);
    items
        .iter()
        .map(|bytes| {
            let text = core::str::from_utf8(bytes);
            let reason = || String::from("OneHotEncoder cats_strings is not utf-8");
            text.map(String::from).map_err(|_| refuse(node, reason()))
        })
        .collect()
}

fn zeros_allowed(node: &NodeProto<'_>) -> bool {
    attr_int(node, "zeros").unwrap_or(1) != 0
}

fn literals(ints: &[i64]) -> Vec<ConstantLiteral> {
    ints.iter().map(|&cat| cat as ConstantLiteral).collect()
}

fn refuse_duplicate<Item: Ord + Display>(
    node: &NodeProto<'_>,
    attribute: &str,
    items: &[Item],
) -> Result<(), LowerError> {
    let mut seen = BTreeSet::new();
    match items.iter().find(|item| !seen.insert(*item)) {
        Some(item) => {
            let reason = format!("OneHotEncoder {attribute} holds the duplicate category {item}");
            Err(refuse(node, reason))
        }
        None => Ok(()),
    }
}

fn refuse_inexact(node: &NodeProto<'_>, ints: &[i64]) -> Result<(), LowerError> {
    match ints
        .iter()
        .find(|value| value.unsigned_abs() > EXACT_INTEGER_LIMIT)
    {
        Some(value) => {
            let reason = format!(
                "OneHotEncoder cats_int64s value {value} is beyond 2^24, a constant literal's exact integer range"
            );
            Err(refuse(node, reason))
        }
        None => Ok(()),
    }
}

fn string_categories(node: &NodeProto<'_>) -> Result<Vec<String>, LowerError> {
    let cats = cat_strings(node)?;
    if !cat_ints(node).is_empty() || cats.is_empty() {
        let reason = String::from(
            "OneHotEncoder over a lower-time string input needs cats_strings and no cats_int64s",
        );
        return Err(refuse(node, reason));
    }
    refuse_duplicate(node, "cats_strings", &cats)?;
    Ok(cats)
}

fn refuse_unmatched(
    node: &NodeProto<'_>,
    elements: &[String],
    cats: &[String],
) -> Result<(), LowerError> {
    match elements.iter().find(|element| !cats.contains(element)) {
        Some(element) => {
            let reason = format!(
                "OneHotEncoder zeros=0: one observation did not have any defined category, no defined category for {element:?}"
            );
            Err(refuse(node, reason))
        }
        None => Ok(()),
    }
}

/// String `x` with string categories, folded to a float leaf of shape `x.shape + [len(cats)]`.
pub(super) fn fold_one_hot_encoder(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    refuse_unknown_attributes(node, &ATTRIBUTES)?;
    let (dims, elements) = operand(fold, node, 0)?.clone();
    let cats = string_categories(node)?;
    if !zeros_allowed(node) {
        refuse_unmatched(node, &elements, &cats)?;
    }
    let hits = elements
        .iter()
        .flat_map(|element| {
            cats.iter()
                .map(move |cat| ConstantLiteral::from(cat == element))
        })
        .collect();
    let shape = dims.into_iter().chain([cats.len() as u64]).collect();
    let element_id = DataType::Float as i32;
    bind_numeric_output(program, values, fold, node, shape, hits, element_id);
    Ok(())
}

fn refuse_wide(fold: &FoldState, node: &NodeProto<'_>, name: &str) -> Result<(), LowerError> {
    let declared = fold.element_types.get(name).copied();
    match declared.and_then(DataType::from_wire) {
        Some(element @ DataType::Double) => {
            let reason = format!(
                "OneHotEncoder input {name:?} is declared {element:?}: its live leaf is narrowed, so a category could not be compared exactly"
            );
            Err(refuse(node, reason))
        }
        _ => Ok(()),
    }
}

fn check_zeros(
    values: &BTreeMap<String, Value>,
    fold: &FoldState,
    node: &NodeProto<'_>,
    ints: &[i64],
) -> Result<(), LowerError> {
    let name = node.input.first().copied().unwrap_or_default();
    if zeros_allowed(node) {
        return Ok(());
    }
    let Some(data) = folded_array(fold, name) else {
        let shape = values.get(name).map(|value| value.shape.clone());
        let reason = format!(
            "OneHotEncoder zeros=0 over live input {name:?} of shape {shape:?}: a row with no category cannot be checked before the run"
        );
        return Err(refuse(node, reason));
    };
    let cats = literals(ints);
    match data.iter().find(|datum| !cats.contains(datum)) {
        Some(datum) => {
            let reason = format!(
                "OneHotEncoder zeros=0: one observation did not have any defined category, no defined category for {datum}"
            );
            Err(refuse(node, reason))
        }
        None => Ok(()),
    }
}

fn steps(node: &NodeProto<'_>, ints: &[i64]) -> Vec<BodyStep> {
    let name = |local: &str| scope_name(node, "one_hot_encoder", local);
    let input = node.input.first().copied().unwrap_or_default();
    let output = node.output.first().copied().unwrap_or_default();
    alloc::vec![
        BodyStep::ints_constant(&name("Axis"), &[-1]),
        BodyStep::new("Unsqueeze", &[input, &name("Axis")], &[&name("Column")]),
        BodyStep::floats_constant(&name("Cats"), &literals(ints)),
        BodyStep::new("CastLike", &[&name("Cats"), input], &[&name("CatsLike")]),
        BodyStep::new(
            "Equal",
            &[&name("Column"), &name("CatsLike")],
            &[&name("Hit")]
        ),
        BodyStep::new("CastLike", &[&name("Hit"), &name("Cats")], &[output]),
    ]
}

/// Numeric `x`: one `Equal` against the categories on a new last axis.
pub(in crate::lower) fn lower_one_hot_encoder_numeric(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    refuse_unknown_attributes(node, &ATTRIBUTES)?;
    let name = node.input.first().copied().unwrap_or_default();
    let ints = cat_ints(node);
    if ints.is_empty() {
        let reason = format!(
            "OneHotEncoder over the numeric input {name:?} needs cats_int64s: string categories never match a number"
        );
        return Err(refuse(node, reason));
    }
    refuse_duplicate(node, "cats_int64s", ints)?;
    refuse_inexact(node, ints)?;
    refuse_wide(fold, node, name)?;
    check_zeros(values, fold, node, ints)?;
    lower_body(program, values, fold, &steps(node, ints))
}
