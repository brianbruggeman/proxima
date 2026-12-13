//! `CategoryMapper` (`ai.onnx.ml`) as a [`super::label_encoder`] mapping: `cats_strings` are the
//! keys and `cats_int64s` the values, or the reverse. The schema (`Operators-ml.md`, CategoryMapper)
//! has no reference op, so the spec is the oracle and the direction follows the input type, a
//! string tensor maps to int64 and an int64 tensor to string, because both defaults carry schema
//! values (`default_int64` -1, `default_string` `_Unused`).
//!
//! A duplicate key is refused, since the spec does not say which entry wins. int64 to string folds
//! only over a lower-time int64 input: its output is a string and a string never enters the IR.

use alloc::collections::BTreeMap;
use alloc::collections::BTreeSet;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt::Display;

use proxima_tensor::Op;
use proxima_tensor::op::ConstantLiteral;

use super::super::{FoldState, LowerError, Value, find_attr, folded_array, folded_shape};
use super::label_encoder::{apply_mapping, integer_mapping, string_mapping};
use super::{operand, refuse};
use crate::messages::NodeProto;

const EXACT_INTEGER_LIMIT: u64 = 16_777_216;

fn cat_ints<'node>(node: &'node NodeProto<'_>) -> &'node [i64] {
    find_attr(node, "cats_int64s").map_or(&[], |attribute| attribute.ints.as_slice())
}

fn cat_strings(node: &NodeProto<'_>) -> Result<Vec<String>, LowerError> {
    let items = find_attr(node, "cats_strings").map_or(&[][..], |attribute| &attribute.strings[..]);
    items
        .iter()
        .map(|bytes| {
            core::str::from_utf8(bytes).map(String::from).map_err(|_| {
                refuse(
                    node,
                    String::from("CategoryMapper cats_strings is not utf-8"),
                )
            })
        })
        .collect()
}

fn refuse_misaligned(node: &NodeProto<'_>, strings: usize, ints: usize) -> Result<(), LowerError> {
    if strings == ints {
        return Ok(());
    }
    let reason =
        format!("CategoryMapper cats_strings has {strings} entries but cats_int64s has {ints}");
    Err(refuse(node, reason))
}

fn refuse_duplicate<Item: Ord + Display>(
    node: &NodeProto<'_>,
    attribute: &str,
    items: &[Item],
) -> Result<(), LowerError> {
    let mut seen = BTreeSet::new();
    match items.iter().find(|item| !seen.insert(*item)) {
        Some(item) => {
            let reason = format!("CategoryMapper {attribute} holds the duplicate key {item}");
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
                "CategoryMapper cats_int64s value {value} is beyond 2^24, a constant literal's exact integer range"
            );
            Err(refuse(node, reason))
        }
        None => Ok(()),
    }
}

/// string to int64 over a lower-time string tensor.
pub(super) fn fold_category_mapper(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let input = operand(fold, node, 0)?.clone();
    let (strings, ints) = (cat_strings(node)?, cat_ints(node));
    refuse_misaligned(node, strings.len(), ints.len())?;
    refuse_duplicate(node, "cats_strings", &strings)?;
    refuse_inexact(node, ints)?;
    let mapping = integer_mapping(node, strings, ints)?;
    apply_mapping(program, values, fold, node, (input, mapping));
    Ok(())
}

fn refuse_live(values: &BTreeMap<String, Value>, node: &NodeProto<'_>, name: &str) -> LowerError {
    let shape = values.get(name).map(|value| value.shape.clone());
    let reason = format!(
        "CategoryMapper input {name:?} of shape {shape:?} is live: int64 to string needs a lower-time int64 input because a string output never enters the IR, and a string input must be a lower-time string tensor"
    );
    refuse(node, reason)
}

fn integral_elements(
    node: &NodeProto<'_>,
    data: &[ConstantLiteral],
) -> Result<Vec<String>, LowerError> {
    data.iter()
        .map(|value| match value.fract() == 0.0 {
            true => Ok((*value as i64).to_string()),
            false => Err(refuse(
                node,
                format!("CategoryMapper input holds the non-integer value {value}"),
            )),
        })
        .collect()
}

/// int64 to string over a lower-time int64 input; a live input is refused.
pub(in crate::lower) fn lower_category_mapper_numeric(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let name = node.input.first().copied().unwrap_or_default();
    let data = folded_array(fold, name).ok_or_else(|| refuse_live(values, node, name))?;
    let dims = folded_shape(fold, node, name, data.len())?;
    let (strings, ints) = (cat_strings(node)?, cat_ints(node));
    refuse_misaligned(node, strings.len(), ints.len())?;
    refuse_duplicate(node, "cats_int64s", ints)?;
    refuse_inexact(node, ints)?;
    let keys = ints.iter().map(ToString::to_string).collect();
    let mapping = string_mapping(node, keys, strings)?;
    let elements = integral_elements(node, &data)?;
    apply_mapping(program, values, fold, node, ((dims, elements), mapping));
    Ok(())
}
