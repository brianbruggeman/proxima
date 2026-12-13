//! `LabelEncoder` (`ai.onnx.ml`) over a lower-time string tensor, from `op_label_encoder.py`.
//!
//! The reference takes keys from the first non-empty of `keys_floats`, `keys_int64s`,
//! `keys_strings`, `keys_tensor` (Python's `or` skips an empty list) and values from the first
//! non-empty of `values_floats`, `values_int64s`, `values_strings`, `values_tensor`, builds
//! `dict(zip(keys, values))` (a later duplicate key wins) and looks every element up with the
//! default the values attribute selects: `default_float`, `default_int64`, `default_string`, or
//! `default_tensor.item()`. An absent default is the schema's (`onnx/defs/traditionalml/defs.cc`:
//! `default_string` `_Unused`, `default_int64` -1, `default_float` -0.0); the reference applies
//! schema defaults in `op_run.py`, so an absent `default_string` is `_Unused`, not empty.
//!
//! The node's domain is never read: `lower_node` matches the op name. A numeric output is a folded
//! leaf; a string output stays in `fold.strings`. Keys that are not strings are refused over a
//! string input, and an integer beyond 2^24 is refused because a constant literal holds integers
//! exactly only up to there.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use proxima_tensor::Op;
use proxima_tensor::op::ConstantLiteral;

use super::super::{
    FoldState, LowerError, Value, attr_float, attr_int, attr_str, decode_numeric_tensor, find_attr,
};
use super::{StringTensor, bind_numeric_output, decode_string_tensor, operand, refuse};
use crate::messages::{AttributeProto, NodeProto, TensorProto};
use crate::types::DataType;

const EXACT_INTEGER_LIMIT: u64 = 16_777_216;
const EXACT_LITERAL_LIMIT: ConstantLiteral = 16_777_216.0;
const SCHEMA_DEFAULT_STRING: &str = "_Unused";
const SCHEMA_DEFAULT_INTEGER: i64 = -1;
const KEY_ATTRIBUTES: [&str; 4] = ["keys_floats", "keys_int64s", "keys_strings", "keys_tensor"];

pub(super) enum Mapping {
    Numbers {
        element_id: i32,
        hits: BTreeMap<String, ConstantLiteral>,
        default: ConstantLiteral,
    },
    Strings {
        hits: BTreeMap<String, String>,
        default: String,
    },
}

fn list<'node, Item>(
    node: &'node NodeProto<'_>,
    name: &str,
    pick: impl Fn(&'node AttributeProto<'node>) -> &'node [Item],
) -> Option<&'node [Item]> {
    find_attr(node, name)
        .map(pick)
        .filter(|items| !items.is_empty())
}

fn tensor_of<'node>(node: &'node NodeProto<'_>, name: &str) -> Option<&'node TensorProto<'node>> {
    find_attr(node, name).and_then(|attribute| attribute.t.as_ref())
}

pub(super) fn utf8(node: &NodeProto<'_>, bytes: &[u8]) -> Result<String, LowerError> {
    core::str::from_utf8(bytes)
        .map(String::from)
        .map_err(|_| refuse(node, String::from("LabelEncoder string is not utf-8")))
}

fn refuse_keys(node: &NodeProto<'_>, attribute: &str) -> LowerError {
    refuse(
        node,
        format!("LabelEncoder {attribute} are refused over a string input: only string keys fold"),
    )
}

fn keys_of(node: &NodeProto<'_>) -> Result<Vec<String>, LowerError> {
    if list(node, "keys_floats", |attribute| attribute.floats.as_slice()).is_some() {
        return Err(refuse_keys(node, "keys_floats"));
    }
    if list(node, "keys_int64s", |attribute| attribute.ints.as_slice()).is_some() {
        return Err(refuse_keys(node, "keys_int64s"));
    }
    if let Some(strings) = list(node, "keys_strings", |attribute| {
        attribute.strings.as_slice()
    }) {
        return strings.iter().map(|bytes| utf8(node, bytes)).collect();
    }
    let tensor = tensor_of(node, "keys_tensor")
        .ok_or_else(|| refuse(node, String::from("LabelEncoder has no keys attribute")))?;
    if tensor.data_type != DataType::String as i32 {
        return Err(refuse_keys(
            node,
            "keys_tensor of a non-string element type",
        ));
    }
    decode_string_tensor(tensor).map(|(_, keys)| keys)
}

fn exact_integer(node: &NodeProto<'_>, value: i64) -> Result<ConstantLiteral, LowerError> {
    if value.unsigned_abs() > EXACT_INTEGER_LIMIT {
        let reason = format!(
            "LabelEncoder integer value {value} is beyond 2^24, a constant literal's exact integer range"
        );
        return Err(refuse(node, reason));
    }
    Ok(value as ConstantLiteral)
}

fn numbers(
    keys: Vec<String>,
    element_id: i32,
    items: Vec<ConstantLiteral>,
    default: ConstantLiteral,
) -> Mapping {
    let hits = keys.into_iter().zip(items).collect();
    Mapping::Numbers {
        element_id,
        hits,
        default,
    }
}

pub(super) fn integer_mapping(
    node: &NodeProto<'_>,
    keys: Vec<String>,
    ints: &[i64],
) -> Result<Mapping, LowerError> {
    let default = attr_int(node, "default_int64").unwrap_or(SCHEMA_DEFAULT_INTEGER);
    let items = ints
        .iter()
        .map(|&value| exact_integer(node, value))
        .collect::<Result<Vec<_>, _>>()?;
    let element_id = DataType::Int64 as i32;
    Ok(numbers(
        keys,
        element_id,
        items,
        exact_integer(node, default)?,
    ))
}

pub(super) fn string_mapping(
    node: &NodeProto<'_>,
    keys: Vec<String>,
    items: Vec<String>,
) -> Result<Mapping, LowerError> {
    let default = attr_str(node, "default_string").map_or_else(
        || Ok(String::from(SCHEMA_DEFAULT_STRING)),
        |bytes| utf8(node, bytes),
    )?;
    let hits = keys.into_iter().zip(items).collect();
    Ok(Mapping::Strings { hits, default })
}

fn is_integral(data_type: i32) -> bool {
    [
        DataType::Int32,
        DataType::Int64,
        DataType::Uint32,
        DataType::Uint64,
    ]
    .iter()
    .any(|integral| *integral as i32 == data_type)
}

fn empty_default(node: &NodeProto<'_>) -> LowerError {
    refuse(node, String::from("LabelEncoder default_tensor is empty"))
}

fn tensor_mapping(node: &NodeProto<'_>, keys: Vec<String>) -> Result<Mapping, LowerError> {
    let values = tensor_of(node, "values_tensor")
        .ok_or_else(|| refuse(node, String::from("LabelEncoder has no values attribute")))?;
    let default = tensor_of(node, "default_tensor").ok_or_else(|| {
        let reason = "LabelEncoder values_tensor needs default_tensor; the reference reads default_tensor.item()";
        refuse(node, String::from(reason))
    })?;
    if default.data_type != values.data_type {
        let reason = format!(
            "LabelEncoder default_tensor element type {} differs from values_tensor {}",
            default.data_type, values.data_type
        );
        return Err(refuse(node, reason));
    }
    if values.data_type != DataType::String as i32 {
        return numeric_tensor_mapping(node, keys, values, default);
    }
    let items = decode_string_tensor(values)?.1;
    let first = decode_string_tensor(default)?.1.into_iter().next();
    let hits = keys.into_iter().zip(items).collect();
    let default = first.ok_or_else(|| empty_default(node))?;
    Ok(Mapping::Strings { hits, default })
}

fn numeric_tensor_mapping(
    node: &NodeProto<'_>,
    keys: Vec<String>,
    values: &TensorProto<'_>,
    default: &TensorProto<'_>,
) -> Result<Mapping, LowerError> {
    let items = decode_numeric_tensor(values)?;
    let first = decode_numeric_tensor(default)?.first().copied();
    let default = first.ok_or_else(|| empty_default(node))?;
    let reaches = |value: &ConstantLiteral| value.abs() >= EXACT_LITERAL_LIMIT;
    if is_integral(values.data_type) && (reaches(&default) || items.iter().any(reaches)) {
        let reason = "LabelEncoder integer tensor value reaches 2^24, a constant literal's exact integer range";
        return Err(refuse(node, String::from(reason)));
    }
    Ok(numbers(keys, values.data_type, items, default))
}

fn mapping_of(node: &NodeProto<'_>, keys: Vec<String>) -> Result<Mapping, LowerError> {
    if let Some(items) = list(node, "values_floats", |attribute| {
        attribute.floats.as_slice()
    }) {
        let default = attr_float(node, "default_float").unwrap_or(-0.0);
        let element_id = DataType::Float as i32;
        return Ok(numbers(keys, element_id, items.to_vec(), default));
    }
    if let Some(ints) = list(node, "values_int64s", |attribute| attribute.ints.as_slice()) {
        return integer_mapping(node, keys, ints);
    }
    if let Some(strings) = list(node, "values_strings", |attribute| {
        attribute.strings.as_slice()
    }) {
        let items = strings
            .iter()
            .map(|bytes| utf8(node, bytes))
            .collect::<Result<_, _>>()?;
        return string_mapping(node, keys, items);
    }
    tensor_mapping(node, keys)
}

pub(super) fn fold_label_encoder(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let input = operand(fold, node, 0)?.clone();
    let mapping = mapping_of(node, keys_of(node)?)?;
    apply_mapping(program, values, fold, node, (input, mapping));
    Ok(())
}

pub(super) fn apply_mapping(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
    ((dims, elements), mapping): (StringTensor, Mapping),
) {
    match mapping {
        Mapping::Numbers {
            element_id,
            hits,
            default,
        } => {
            let data = elements
                .iter()
                .map(|element| hits.get(element).copied().unwrap_or(default))
                .collect();
            bind_numeric_output(program, values, fold, node, dims, data, element_id);
        }
        Mapping::Strings { hits, default } => {
            let mapped = elements
                .iter()
                .map(|element| hits.get(element).unwrap_or(&default).clone())
                .collect();
            if let Some(name) = node.output.first() {
                fold.strings.insert(String::from(*name), (dims, mapped));
            }
        }
    }
}

/// The refusal for a `LabelEncoder` whose input is not a lower-time string tensor, naming the keys
/// attribute it carries.
pub(in crate::lower) fn refuse_over_numeric(node: &NodeProto<'_>) -> Result<(), LowerError> {
    let keys = KEY_ATTRIBUTES
        .iter()
        .find(|name| find_attr(node, name).is_some())
        .copied()
        .unwrap_or("no keys attribute");
    let reason = format!(
        "LabelEncoder with {keys} over an input that is not a lower-time string tensor is not lowered"
    );
    Err(refuse(node, reason))
}
