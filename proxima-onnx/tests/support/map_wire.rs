//! Wire bytes of `MapProto` values, map-typed graph inputs and the lowering call the map tests
//! share. The vectors are D1 and D2 of the worked file: a map(int64, float) {20: 1.5, 40: 2.5,
//! 99: 7.0} and a map(string, float) {"a": 4.0, "c": 8.0, "q": 0.5}, the values as IEEE words
//! (1.5 = 0x3FC00000, 2.5 = 0x40200000, 7.0 = 0x40E00000, 4.0 = 0x40800000, 8.0 = 0x41000000,
//! 0.5 = 0x3F000000).

#![allow(dead_code)]

use std::collections::BTreeMap;

use proxima_onnx::DataType;
use proxima_onnx::lower::{
    InputStructure, LowerError, Lowered, MapKeys, MapValues, NamedStructures, NamedTensors,
    decode_initializers, lower_graph_pinned_structured,
};
use proxima_onnx::messages::{
    GraphProto, TypeProto, TypeProtoMap, TypeProtoTensor, TypeValue, ValueInfoProto,
};
use proxima_tensor::{Extent, Op};

pub const INT_KEYS: [i64; 3] = [20, 40, 99];
pub const INT_VALUES: [u32; 3] = [0x3FC0_0000, 0x4020_0000, 0x40E0_0000];
pub const TEXT_KEYS: [&str; 3] = ["a", "c", "q"];
pub const TEXT_VALUES: [u32; 3] = [0x4080_0000, 0x4100_0000, 0x3F00_0000];

fn varint(out: &mut Vec<u8>, mut value: u64) {
    while value >= 0x80 {
        out.push((value & 0x7F) as u8 | 0x80);
        value >>= 7;
    }
    out.push(value as u8);
}

pub fn varint_field(number: u64, value: u64) -> Vec<u8> {
    let mut out = Vec::new();
    varint(&mut out, number << 3);
    varint(&mut out, value);
    out
}

pub fn len_field(number: u64, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    varint(&mut out, (number << 3) | 2);
    varint(&mut out, payload.len() as u64);
    out.extend_from_slice(payload);
    out
}

pub fn scalar_tensor(word: u32) -> Vec<u8> {
    let element = varint_field(2, DataType::Float as u64);
    [element, len_field(9, &word.to_le_bytes())].concat()
}

pub fn text_tensor(text: &str) -> Vec<u8> {
    let element = varint_field(2, DataType::String as u64);
    [element, len_field(6, text.as_bytes())].concat()
}

pub fn int_keys_field(keys: &[i64]) -> Vec<u8> {
    let mut packed = Vec::new();
    keys.iter().for_each(|&key| varint(&mut packed, key as u64));
    len_field(3, &packed)
}

fn text_keys_field(keys: &[&str]) -> Vec<u8> {
    keys.iter()
        .flat_map(|key| len_field(4, key.as_bytes()))
        .collect()
}

pub fn map_bytes(key_type: DataType, keys: Vec<u8>, tensors: &[Vec<u8>]) -> Vec<u8> {
    let values = tensors
        .iter()
        .flat_map(|tensor| len_field(3, tensor))
        .collect::<Vec<u8>>();
    [
        varint_field(2, key_type as u64),
        keys,
        len_field(5, &values),
    ]
    .concat()
}

pub fn int_map(keys: &[i64], words: &[u32]) -> Vec<u8> {
    let tensors = words
        .iter()
        .map(|&word| scalar_tensor(word))
        .collect::<Vec<_>>();
    map_bytes(DataType::Int64, int_keys_field(keys), &tensors)
}

pub fn text_map(keys: &[&str], words: &[u32]) -> Vec<u8> {
    let tensors = words
        .iter()
        .map(|&word| scalar_tensor(word))
        .collect::<Vec<_>>();
    map_bytes(DataType::String, text_keys_field(keys), &tensors)
}

fn tensor_type(element: DataType) -> TypeProto<'static> {
    let tensor = TypeProtoTensor {
        elem_type: element as i32,
        shape: None,
    };
    TypeProto {
        value: Some(TypeValue::Tensor(tensor)),
        denotation: "",
    }
}

pub fn map_info(
    name: &'static str,
    key: DataType,
    value: Option<TypeProto<'static>>,
) -> ValueInfoProto<'static> {
    let declared = TypeProtoMap {
        key_type: key as i32,
        value_type: value.map(Box::new),
    };
    let map_type = TypeProto {
        value: Some(TypeValue::Map(declared)),
        denotation: "",
    };
    ValueInfoProto {
        name,
        r#type: Some(map_type),
        ..ValueInfoProto::default()
    }
}

pub fn number_map_info(key: DataType, value: DataType) -> ValueInfoProto<'static> {
    map_info("X", key, Some(tensor_type(value)))
}

pub fn declared_of<'a>(info: &'a ValueInfoProto<'_>) -> Option<&'a TypeValue<'a>> {
    info.r#type
        .as_ref()
        .and_then(|declared| declared.value.as_ref())
}

pub fn lower(
    info: &ValueInfoProto<'static>,
    structures: &NamedStructures,
) -> Result<Lowered, LowerError> {
    let graph = GraphProto {
        input: vec![info.clone()],
        ..GraphProto::default()
    };
    let decoded = decode_initializers(&graph)?;
    let pinned = NamedTensors::new();
    lower_graph_pinned_structured(&graph, &BTreeMap::new(), &decoded, (&pinned, structures))
}

pub fn pinned(structure: InputStructure) -> NamedStructures {
    let mut structures = NamedStructures::new();
    structures.insert("X".to_string(), structure);
    structures
}

pub fn int_structure(keys: Vec<i64>, count: u64) -> InputStructure {
    InputStructure::Map {
        keys: MapKeys::Int64(keys),
        values: MapValues::Live(vec![count]),
    }
}

pub fn leaf_shape(lowered: &Lowered, wanted: &str) -> Option<Vec<Extent>> {
    lowered.program.iter().find_map(|node| match node {
        Op::Input {
            shape,
            name: Some(name),
            ..
        } if name == wanted => Some(shape.clone()),
        _ => None,
    })
}
