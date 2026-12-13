//! Recursive decoders over an already-complete message slice.
//!
//! Every function here assumes its whole `buf` argument is present in
//! memory -- no `NeedMore` concept exists at this layer, unlike
//! [`crate::parser::OnnxParser`], which buffers a top-level
//! [`ModelProto`] field until it is fully
//! present *before* handing its bytes to [`decode_model_field`]. Any
//! [`proxima_protocols::protobuf_wire::ParseError`] raised here (a length
//! prefix claiming more bytes than the slice actually has, an overflowed
//! varint, a deprecated wire type) is therefore a genuine malformed-input
//! error, never a chunking artifact.
//!
//! [`decode_model_field`] is the seam the incremental FSM and the
//! whole-slice [`decode_model_proto`] both drive -- one switch statement,
//! not two copies of it.
//!
//! The wire readers live in `decode/wire.rs`, the type and shape decoders in
//! `decode/types.rs`, and the sequence, map and optional value decoders in
//! `decode/values.rs`; this file keeps the tensor, attribute, node, graph and
//! model decoders.

mod types;
mod values;
mod wire;

use alloc::vec::Vec;

use proxima_protocols::protobuf_wire::Field;

use crate::error::OnnxError;
use crate::messages::{
    AttributeProto, GraphProto, ModelProto, NodeProto, OperatorSetIdProto, SparseTensorProto,
    TensorProto,
};

pub use values::{decode_map, decode_optional, decode_sequence};

use types::{decode_operator_set_id, decode_type_proto, decode_value_info};
use wire::{
    each_field, expect_bytes, expect_i32, expect_i64, expect_str, push_i32_packed, push_i64_packed,
    push_u64_packed, wire_name,
};

/// One decoded top-level [`ModelProto`] field. This is also the FSM's event
/// type, carried as `Some(ModelField)` from [`crate::parser::OnnxParser::poll`]
/// -- see this module's doc.
#[derive(Debug, Clone, PartialEq)]
pub enum ModelField<'a> {
    IrVersion(i64),
    OpsetImport(OperatorSetIdProto<'a>),
    ProducerName(&'a str),
    ProducerVersion(&'a str),
    Domain(&'a str),
    ModelVersion(i64),
    DocString(&'a str),
    Graph(GraphProto<'a>),
    /// A field number this crate does not decode (out of scope, or a future
    /// opset ONNX adds after this parser was written). Never an error --
    /// protobuf forward-compatibility requires unrecognized fields to be
    /// skipped, not rejected.
    Unknown,
}

fn expect_f32(field: Field<'_>) -> Result<f32, OnnxError> {
    let field_number = field.field_number();
    match field {
        Field::I32 { value, .. } => Ok(f32::from_bits(u32::from_le_bytes(value))),
        other => Err(OnnxError::WireTypeMismatch {
            field: field_number,
            expected: "i32",
            found: wire_name(&other),
        }),
    }
}

fn push_f32_packed(field: Field<'_>, out: &mut Vec<f32>) -> Result<(), OnnxError> {
    let field_number = field.field_number();
    match field {
        Field::I32 { value, .. } => {
            out.push(f32::from_bits(u32::from_le_bytes(value)));
            Ok(())
        }
        Field::Len { payload, .. } => {
            if payload.len() % 4 != 0 {
                return Err(OnnxError::WireTypeMismatch {
                    field: field_number,
                    expected: "packed f32 (multiple of 4 bytes)",
                    found: "len (unaligned)",
                });
            }
            for chunk in payload.as_chunks::<4>().0 {
                out.push(f32::from_bits(u32::from_le_bytes(*chunk)));
            }
            Ok(())
        }
        other => Err(OnnxError::WireTypeMismatch {
            field: field_number,
            expected: "i32 or len (packed)",
            found: wire_name(&other),
        }),
    }
}

fn push_f64_packed(field: Field<'_>, out: &mut Vec<f64>) -> Result<(), OnnxError> {
    let field_number = field.field_number();
    match field {
        Field::I64 { value, .. } => {
            out.push(f64::from_bits(u64::from_le_bytes(value)));
            Ok(())
        }
        Field::Len { payload, .. } => {
            if payload.len() % 8 != 0 {
                return Err(OnnxError::WireTypeMismatch {
                    field: field_number,
                    expected: "packed f64 (multiple of 8 bytes)",
                    found: "len (unaligned)",
                });
            }
            for chunk in payload.as_chunks::<8>().0 {
                out.push(f64::from_bits(u64::from_le_bytes(*chunk)));
            }
            Ok(())
        }
        other => Err(OnnxError::WireTypeMismatch {
            field: field_number,
            expected: "i64 or len (packed)",
            found: wire_name(&other),
        }),
    }
}

fn decode_sparse_tensor(buf: &[u8]) -> Result<SparseTensorProto<'_>, OnnxError> {
    let mut out = SparseTensorProto::default();
    each_field(buf, |field| {
        match field.field_number() {
            1 => out.values = Some(decode_tensor(expect_bytes(field)?)?),
            2 => out.indices = Some(decode_tensor(expect_bytes(field)?)?),
            3 => push_i64_packed(field, &mut out.dims)?,
            _ => {}
        }
        Ok(())
    })?;
    Ok(out)
}

fn decode_attribute(buf: &[u8]) -> Result<AttributeProto<'_>, OnnxError> {
    let mut out = AttributeProto::default();
    each_field(buf, |field| {
        match field.field_number() {
            1 => out.name = expect_str(field)?,
            21 => out.ref_attr_name = expect_str(field)?,
            13 => out.doc_string = expect_str(field)?,
            20 => out.type_raw = expect_i32(field)?,
            2 => out.f = expect_f32(field)?,
            3 => out.i = expect_i64(field)?,
            4 => out.s = expect_bytes(field)?,
            5 => out.t = Some(decode_tensor(expect_bytes(field)?)?),
            6 => out.g = Some(decode_graph_proto(expect_bytes(field)?)?),
            14 => out.tp = Some(decode_type_proto(expect_bytes(field)?)?),
            22 => out.sparse_tensor = Some(decode_sparse_tensor(expect_bytes(field)?)?),
            7 => push_f32_packed(field, &mut out.floats)?,
            8 => push_i64_packed(field, &mut out.ints)?,
            9 => out.strings.push(expect_bytes(field)?),
            10 => out.tensors.push(decode_tensor(expect_bytes(field)?)?),
            11 => out.graphs.push(decode_graph_proto(expect_bytes(field)?)?),
            15 => out
                .type_protos
                .push(decode_type_proto(expect_bytes(field)?)?),
            _ => {}
        }
        Ok(())
    })?;
    Ok(out)
}

fn decode_node(buf: &[u8]) -> Result<NodeProto<'_>, OnnxError> {
    let mut out = NodeProto::default();
    each_field(buf, |field| {
        match field.field_number() {
            1 => out.input.push(expect_str(field)?),
            2 => out.output.push(expect_str(field)?),
            3 => out.name = expect_str(field)?,
            4 => out.op_type = expect_str(field)?,
            7 => out.domain = expect_str(field)?,
            8 => out.overload = expect_str(field)?,
            5 => out.attribute.push(decode_attribute(expect_bytes(field)?)?),
            6 => out.doc_string = expect_str(field)?,
            _ => {}
        }
        Ok(())
    })?;
    Ok(out)
}

/// Decodes one bare `TensorProto` message, the framing of an ONNX backend
/// test `input_<i>.pb` / `output_<i>.pb` file: the same decoder
/// [`decode_model_proto`] drives for every nested tensor, exposed so a caller
/// never writes a second one.
///
/// # Errors
///
/// Any [`OnnxError`] the field decoders surface for malformed wire content.
pub fn decode_tensor(buf: &[u8]) -> Result<TensorProto<'_>, OnnxError> {
    let mut out = TensorProto::default();
    each_field(buf, |field| {
        match field.field_number() {
            1 => push_i64_packed(field, &mut out.dims)?,
            2 => out.data_type = expect_i32(field)?,
            4 => push_f32_packed(field, &mut out.float_data)?,
            5 => push_i32_packed(field, &mut out.int32_data)?,
            6 => out.string_data.push(expect_bytes(field)?),
            7 => push_i64_packed(field, &mut out.int64_data)?,
            8 => out.name = expect_str(field)?,
            12 => out.doc_string = expect_str(field)?,
            9 => out.raw_data = Some(expect_bytes(field)?),
            10 => push_f64_packed(field, &mut out.double_data)?,
            11 => push_u64_packed(field, &mut out.uint64_data)?,
            _ => {}
        }
        Ok(())
    })?;
    Ok(out)
}

fn decode_graph_proto(buf: &[u8]) -> Result<GraphProto<'_>, OnnxError> {
    let mut out = GraphProto::default();
    each_field(buf, |field| {
        match field.field_number() {
            1 => out.node.push(decode_node(expect_bytes(field)?)?),
            2 => out.name = expect_str(field)?,
            5 => out.initializer.push(decode_tensor(expect_bytes(field)?)?),
            10 => out.doc_string = expect_str(field)?,
            11 => out.input.push(decode_value_info(expect_bytes(field)?)?),
            12 => out.output.push(decode_value_info(expect_bytes(field)?)?),
            13 => out
                .value_info
                .push(decode_value_info(expect_bytes(field)?)?),
            _ => {}
        }
        Ok(())
    })?;
    Ok(out)
}

/// Decode one top-level `ModelProto` field. Shared by [`decode_model_proto`]
/// (the whole-slice path) and [`crate::parser::OnnxParser::poll`] (the
/// chunked FSM path) -- one decode table, driven two ways.
pub fn decode_model_field(field: Field<'_>) -> Result<ModelField<'_>, OnnxError> {
    Ok(match field.field_number() {
        1 => ModelField::IrVersion(expect_i64(field)?),
        8 => ModelField::OpsetImport(decode_operator_set_id(expect_bytes(field)?)?),
        2 => ModelField::ProducerName(expect_str(field)?),
        3 => ModelField::ProducerVersion(expect_str(field)?),
        4 => ModelField::Domain(expect_str(field)?),
        5 => ModelField::ModelVersion(expect_i64(field)?),
        6 => ModelField::DocString(expect_str(field)?),
        7 => ModelField::Graph(decode_graph_proto(expect_bytes(field)?)?),
        _ => ModelField::Unknown,
    })
}

/// Decode a complete, already-assembled `ModelProto` byte slice in one
/// pass. Every string/bytes field in the result borrows from `buf`.
///
/// # Errors
///
/// Any [`OnnxError`] the field decoders above surface for malformed wire
/// content.
pub fn decode_model_proto(buf: &[u8]) -> Result<ModelProto<'_>, OnnxError> {
    let mut model = ModelProto::default();
    each_field(buf, |field| {
        match decode_model_field(field)? {
            ModelField::IrVersion(value) => model.ir_version = value,
            ModelField::OpsetImport(value) => model.opset_import.push(value),
            ModelField::ProducerName(value) => model.producer_name = value,
            ModelField::ProducerVersion(value) => model.producer_version = value,
            ModelField::Domain(value) => model.domain = value,
            ModelField::ModelVersion(value) => model.model_version = value,
            ModelField::DocString(value) => model.doc_string = value,
            ModelField::Graph(value) => model.graph = Some(value),
            ModelField::Unknown => {}
        }
        Ok(())
    })?;
    Ok(model)
}
