//! A sans-IO reader for the ONNX model file format: the protobuf-encoded
//! `ModelProto` message, parsed into faithful Rust structs.
//!
//! # Scope: parsing, plus lowering to `proxima_tensor::Op`
//!
//! This crate reads the graph -- ops, in order, with their attributes,
//! which initializers they read, what outputs they produce -- and, in
//! [`lower`], composes each supported `NodeProto` into the closed
//! [`proxima_tensor::Op`] algebra (three op forms, 17 `ScalarOp` bodies,
//! `IndexMap` addressing -- see [`lower`]'s module doc). No new `Op` form
//! or `ScalarOp` is ever added to serve an ONNX operator: an operator this
//! module cannot compose is a recorded gap, not a reason to widen the ISA.
//!
//! # Tier split
//!
//! The parser core ([`parser`], [`decode`], [`messages`], [`types`],
//! [`error`], [`pipe`], [`sized`]) is `no_std + alloc`: it operates on
//! `&[u8]` and never performs IO. It compiles under
//! `--no-default-features` (`alloc` is the floor; `std` only adds
//! `thiserror`'s `std::error::Error` impl, forwards
//! `proxima-protocols/std`, and adds `config`, std-only). [`sized`] holds
//! the build-time floor constant ([`sized::MAX_LEN_DELIMITED_FIELD`]) that
//! [`parser::OnnxParser::new`] always uses; `config`'s
//! `OnnxParserConfig` (std-only, conflaguration-backed) seeds its runtime
//! default from that same constant and can override it per-process via
//! `OnnxParser::with_config` (std-only).
//!
//! # Layout source
//!
//! Field numbers and enum discriminants for the nine messages this crate
//! covers (`ModelProto`, `GraphProto`, `NodeProto`, `TensorProto`,
//! `ValueInfoProto`, `TypeProto`, `TensorShapeProto`, `AttributeProto`,
//! `OperatorSetIdProto`) are sourced from
//! `https://raw.githubusercontent.com/onnx/onnx/main/onnx/onnx.proto3`,
//! fetched 2026-08-18 from the `main` branch. See [`messages`]'s module
//! doc for the exact scope boundary (which fields on those nine messages
//! are decoded vs. gracefully skipped as unknown) and [`types`] for the
//! enum source citations.
//!
//! # Protobuf primitive
//!
//! Wire-level varint/tag/wire-type decoding is
//! `proxima_protocols::protobuf_wire` (schema-agnostic, sans-IO, already
//! in this workspace) -- this crate is the schema-aware layer on top of
//! it, per that module's own doc ("schema-aware decode is the caller's
//! job"). No `prost`: it is workspace-optional-only for OTLP and framed as
//! a benchmark reference in this repo's own manifest comments, not the
//! shipped decode path for a hand-rollable dozen message types.
//!
//! # Zero-copy
//!
//! Every string/bytes field borrows from the input buffer --
//! [`messages::TensorProto::raw_data`] in particular is a borrowed byte
//! range with its declared dtype and dims, never copied into an owned
//! `Vec<u8>` and never reinterpreted based on that dtype. Weights stay
//! bytes.
#![cfg_attr(not(feature = "std"), no_std)]

extern crate alloc;

pub mod census;
#[cfg(feature = "std")]
pub mod config;
pub mod decode;
pub mod error;
pub mod image;
pub mod lift;
pub mod lower;
pub mod messages;
pub mod op_coverage;
pub mod parser;
pub mod pipe;
pub mod sized;
pub mod types;
pub mod validate;
pub mod writer;

pub use decode::{
    ModelField, decode_map, decode_model_field, decode_model_proto, decode_optional,
    decode_sequence, decode_tensor,
};
pub use error::OnnxError;
pub use lift::{LiftError, LiftInput, lift_graph, lift_model};
pub use lower::{LowerError, Lowered, decode_numeric_tensor, lower_graph};
pub use messages::{
    AttributeProto, Dimension, DimensionValue, GraphProto, MapProto, ModelProto, NodeProto,
    OperatorSetIdProto, OptionalProto, SequenceProto, TensorProto, TensorShapeProto, TypeProto,
    TypeProtoMap, TypeProtoTensor, TypeValue, ValueInfoProto,
};
pub use parser::OnnxParser;
pub use pipe::parse_complete;
pub use types::{AttributeType, DataType};
pub use writer::write_model_proto;

#[cfg(test)]
mod tests;
