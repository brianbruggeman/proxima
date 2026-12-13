//! A map-typed node-test input as the lower-time structure and the live feed the lowering takes.
//!
//! The `MapProto` is decoded by [`proxima_onnx::decode_map`]; its keys become
//! [`InputStructure::Map`] keys, and its values (one scalar tensor per key) pack into one live
//! `<input>.values` feed of shape `[N]`, or into lower-time strings when the values are strings.
//! The key count and the value count must agree and must not be zero.

#![allow(dead_code)]

use proxima_numeric::DType;
use proxima_onnx::lower::{
    InputStructure, MapKeys, MapValues, StringTensor, decode_element_payload, decode_string_tensor,
};
use proxima_onnx::messages::TypeProtoMap;
use proxima_onnx::{DataType, MapProto, TensorProto, TypeValue, decode_map, decode_numeric_tensor};
use proxima_tensor::op::ConstantLiteral;

/// The pinned structure of one map input and its live feed, one word per key.
pub struct MapFeed {
    pub structure: InputStructure,
    pub words: Vec<ConstantLiteral>,
    pub payload: Option<(DType, Vec<u8>)>,
}

fn string_data_type() -> i32 {
    DataType::String as i32
}

fn string_tensor_of(items: Vec<String>) -> StringTensor {
    (vec![items.len() as u64], items)
}

fn map_keys(map: &MapProto<'_>, key_type: i32) -> Result<MapKeys, String> {
    if key_type != string_data_type() {
        return Ok(MapKeys::Int64(map.keys.clone()));
    }
    let items = map
        .string_keys
        .iter()
        .map(|bytes| core::str::from_utf8(bytes).map(String::from))
        .collect::<Result<Vec<String>, _>>()
        .map_err(|source| format!("input: map key is not text: {source}"))?;
    Ok(MapKeys::Strings(string_tensor_of(items)))
}

fn key_count(keys: &MapKeys) -> usize {
    match keys {
        MapKeys::Int64(words) => words.len(),
        MapKeys::Strings((_, items)) => items.len(),
    }
}

type ValuesFeed = (MapValues, Vec<ConstantLiteral>, Option<(DType, Vec<u8>)>);

fn string_values(tensors: &[TensorProto<'_>]) -> Result<ValuesFeed, String> {
    let mut items = Vec::new();
    for tensor in tensors {
        let (_, elements) = decode_string_tensor(tensor).map_err(|source| source.to_string())?;
        items.extend(elements);
    }
    Ok((
        MapValues::Strings(string_tensor_of(items)),
        Vec::new(),
        None,
    ))
}

fn packed_payload(tensors: &[TensorProto<'_>]) -> Option<(DType, Vec<u8>)> {
    let mut packed: Option<(DType, Vec<u8>)> = None;
    for tensor in tensors {
        let (dtype, bytes) = decode_element_payload(tensor).ok()?;
        let (kept, joined) = packed.get_or_insert((dtype, Vec::new()));
        if *kept != dtype {
            return None;
        }
        joined.extend(bytes);
    }
    packed
}

fn live_values(tensors: &[TensorProto<'_>]) -> Result<ValuesFeed, String> {
    let mut words = Vec::new();
    for tensor in tensors {
        let decoded = decode_numeric_tensor(tensor).map_err(|source| format!("input: {source}"))?;
        if decoded.len() != 1 {
            return Err(format!(
                "input: map value has {} elements, not 1",
                decoded.len()
            ));
        }
        words.extend(decoded);
    }
    let values = MapValues::Live(vec![words.len() as u64]);
    Ok((values, words, packed_payload(tensors)))
}

fn value_is_string(declared: &TypeProtoMap<'_>) -> bool {
    let value = declared
        .value_type
        .as_ref()
        .and_then(|inner| inner.value.as_ref());
    matches!(value, Some(TypeValue::Tensor(tensor)) if tensor.elem_type == string_data_type())
}

/// Decodes `bytes` as the `MapProto` of an input declared `declared`.
///
/// # Errors
///
/// A message when the declaration is not a map, the wire is malformed, a value is not a scalar, or
/// the key count is zero or differs from the value count.
pub fn map_feed(declared: Option<&TypeValue<'_>>, bytes: &[u8]) -> Result<MapFeed, String> {
    let Some(TypeValue::Map(declared_map)) = declared else {
        return Err("input: a map feed needs a map declaration".to_string());
    };
    let map = decode_map(bytes).map_err(|source| format!("input: {source}"))?;
    let keys = map_keys(&map, declared_map.key_type)?;
    let (count, tensors) = (key_count(&keys), &map.values.tensor_values);
    if count == 0 || tensors.len() != count {
        return Err(format!(
            "input: map has {count} keys and {} values",
            tensors.len()
        ));
    }
    let (values, words, payload) = if value_is_string(declared_map) {
        string_values(tensors)?
    } else {
        live_values(tensors)?
    };
    let structure = InputStructure::Map { keys, values };
    Ok(MapFeed {
        structure,
        words,
        payload,
    })
}
