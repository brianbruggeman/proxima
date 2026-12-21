//! Crate-level integration tests: a hand-built synthetic `ModelProto`
//! (two nodes, attributes of several types including a repeated field, an
//! initializer with `raw_data`, graph inputs/outputs), driven through both
//! the single-shot [`crate::parse_complete`] path and the raw
//! [`crate::parser::OnnxParser`] FSM split at arbitrary chunk boundaries.
//! Every byte is hand-encoded protobuf wire format, not `AAAA`-style stub
//! bytes.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use alloc::vec::Vec;

use proxima_primitives::pipe::sans_io::drive_to_completion;
use proxima_protocols::protobuf_wire::encode_varint;

use crate::decode::{ModelField, decode_model_field};
use crate::error::OnnxError;
use crate::lower::Lowered;
use crate::messages::{
    AttributeProto, DimensionValue, GraphProto, ModelProto, NodeProto, TypeValue,
};
use crate::parser::OnnxParser;
use crate::pipe::parse_complete;

const WIRE_VARINT: u8 = 0;
const WIRE_LEN: u8 = 2;
const WIRE_FIXED32: u8 = 5;

// -- wire-format byte builders (hand-rolled, mirrors what a real ONNX
// writer emits: tag = (field << 3) | wire_type, LEB128 varints throughout).

fn push_tag(field: u32, wire: u8, buf: &mut Vec<u8>) {
    debug_assert!(field > 0, "protobuf field numbers start at 1");
    debug_assert!(wire <= WIRE_FIXED32, "wire types above 5 are not defined");
    encode_varint((u64::from(field) << 3) | u64::from(wire), buf);
}

fn push_len(field: u32, payload: &[u8], buf: &mut Vec<u8>) {
    push_tag(field, WIRE_LEN, buf);
    encode_varint(payload.len() as u64, buf);
    buf.extend_from_slice(payload);
}

fn push_str(field: u32, value: &str, buf: &mut Vec<u8>) {
    push_tag(field, WIRE_LEN, buf);
    encode_varint(value.len() as u64, buf);
    buf.extend_from_slice(value.as_bytes());
}

fn push_varint(field: u32, value: u64, buf: &mut Vec<u8>) {
    push_tag(field, WIRE_VARINT, buf);
    let before = buf.len();
    encode_varint(value, buf);
    debug_assert!(buf.len() > before, "a varint is at least one byte");
}

fn push_f32(field: u32, value: f32, buf: &mut Vec<u8>) {
    push_tag(field, WIRE_FIXED32, buf);
    let bits = value.to_bits();
    buf.extend_from_slice(&bits.to_le_bytes());
}

fn push_each(field: u32, payloads: &[Vec<u8>], buf: &mut Vec<u8>) {
    for payload in payloads {
        push_len(field, payload, buf);
    }
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn push_packed_i64(field: u32, values: &[i64], buf: &mut Vec<u8>) {
    let mut payload = Vec::new();
    for value in values {
        encode_varint(*value as u64, &mut payload);
    }
    push_len(field, &payload, buf);
}

// -- message builders, one per onnx.proto message this crate decodes.

fn build_operator_set_id(domain: &str, version: i64) -> Vec<u8> {
    let mut buf = Vec::new();
    push_str(1, domain, &mut buf);
    push_varint(2, version as u64, &mut buf);
    buf
}

fn build_dimension_value(value: i64) -> Vec<u8> {
    let mut buf = Vec::new();
    push_varint(1, value as u64, &mut buf);
    buf
}

fn build_dimension_param(param: &str) -> Vec<u8> {
    let mut buf = Vec::new();
    push_str(2, param, &mut buf);
    buf
}

fn build_tensor_shape(dims: &[Vec<u8>]) -> Vec<u8> {
    let mut buf = Vec::new();
    for dim in dims {
        push_len(1, dim, &mut buf);
    }
    buf
}

fn build_type_proto_tensor(elem_type: i32, shape: &[u8]) -> Vec<u8> {
    let mut buf = Vec::new();
    push_varint(1, elem_type as u64, &mut buf);
    push_len(2, shape, &mut buf);
    buf
}

fn build_type_proto(tensor_type: &[u8]) -> Vec<u8> {
    let mut buf = Vec::new();
    push_len(1, tensor_type, &mut buf);
    buf
}

fn build_value_info(name: &str, type_proto: &[u8], doc_string: &str) -> Vec<u8> {
    let mut buf = Vec::new();
    push_str(1, name, &mut buf);
    push_len(2, type_proto, &mut buf);
    push_str(3, doc_string, &mut buf);
    buf
}

struct TensorFixture<'a> {
    dims: &'a [i64],
    data_type: i32,
    name: &'a str,
    doc_string: &'a str,
    raw_data: &'a [u8],
}

fn build_tensor(fixture: &TensorFixture<'_>) -> Vec<u8> {
    let mut buf = Vec::new();
    push_packed_i64(1, fixture.dims, &mut buf);
    push_varint(2, fixture.data_type as u64, &mut buf);
    push_str(8, fixture.name, &mut buf);
    push_str(12, fixture.doc_string, &mut buf);
    push_len(9, fixture.raw_data, &mut buf);
    buf
}

fn build_attribute_float(name: &str, value: f32) -> Vec<u8> {
    let mut buf = Vec::new();
    push_str(1, name, &mut buf);
    push_varint(20, 1, &mut buf); // AttributeType::FLOAT
    push_f32(2, value, &mut buf);
    buf
}

fn build_attribute_int(name: &str, value: i64) -> Vec<u8> {
    let mut buf = Vec::new();
    push_str(1, name, &mut buf);
    push_varint(20, 2, &mut buf); // AttributeType::INT
    push_varint(3, value as u64, &mut buf);
    buf
}

fn build_attribute_string(name: &str, value: &[u8]) -> Vec<u8> {
    let mut buf = Vec::new();
    push_str(1, name, &mut buf);
    push_varint(20, 3, &mut buf); // AttributeType::STRING
    push_len(4, value, &mut buf);
    buf
}

fn build_attribute_tensor(name: &str, tensor: &[u8]) -> Vec<u8> {
    let mut buf = Vec::new();
    push_str(1, name, &mut buf);
    push_varint(20, 4, &mut buf); // AttributeType::TENSOR
    push_len(5, tensor, &mut buf);
    buf
}

fn build_attribute_ints(name: &str, values: &[i64]) -> Vec<u8> {
    let mut buf = Vec::new();
    push_str(1, name, &mut buf);
    push_varint(20, 7, &mut buf); // AttributeType::INTS
    push_packed_i64(8, values, &mut buf);
    buf
}

struct NodeFixture<'a> {
    input: &'a [&'a str],
    output: &'a [&'a str],
    name: &'a str,
    op_type: &'a str,
    doc_string: &'a str,
    attributes: &'a [Vec<u8>],
}

fn build_node(fixture: &NodeFixture<'_>) -> Vec<u8> {
    let mut buf = Vec::new();
    for value in fixture.input {
        push_str(1, value, &mut buf);
    }
    for value in fixture.output {
        push_str(2, value, &mut buf);
    }
    push_str(3, fixture.name, &mut buf);
    push_str(4, fixture.op_type, &mut buf);
    for attribute in fixture.attributes {
        push_len(5, attribute, &mut buf);
    }
    push_str(6, fixture.doc_string, &mut buf);
    buf
}

fn build_graph(
    nodes: &[Vec<u8>],
    name: &str,
    initializers: &[Vec<u8>],
    doc_string: &str,
    inputs: &[Vec<u8>],
    outputs: &[Vec<u8>],
) -> Vec<u8> {
    let mut buf = Vec::new();
    push_each(1, nodes, &mut buf);
    push_str(2, name, &mut buf);
    push_each(5, initializers, &mut buf);
    push_str(10, doc_string, &mut buf);
    push_each(11, inputs, &mut buf);
    push_each(12, outputs, &mut buf);
    buf
}

/// Everything the synthetic model asserts about itself after parsing, kept
/// alongside the bytes so the round-trip test and the chunk-boundary test
/// can both check against one source of truth.
struct Fixture {
    bytes: Vec<u8>,
    weight_raw_data: [u8; 16],
    initializer_tensor_raw_data: [u8; 4],
}

const WEIGHT_VALUES: [f32; 4] = [1.0, 2.0, 3.0, 4.0];
const SCALE_VALUE: f32 = 0.5;

fn weight_raw_data() -> [u8; 16] {
    let mut bytes = [0u8; 16];
    for (index, value) in WEIGHT_VALUES.iter().enumerate() {
        bytes[index * 4..index * 4 + 4].copy_from_slice(&value.to_le_bytes());
    }
    bytes
}

fn fixture_x_input() -> Vec<u8> {
    let shape = build_tensor_shape(&[build_dimension_value(1), build_dimension_param("batch")]);
    let type_proto = build_type_proto(&build_type_proto_tensor(1, &shape));
    build_value_info("x", &type_proto, "input x")
}

fn fixture_y_output() -> Vec<u8> {
    let shape = build_tensor_shape(&[build_dimension_value(1)]);
    let type_proto = build_type_proto(&build_type_proto_tensor(1, &shape));
    build_value_info("y", &type_proto, "output y")
}

fn fixture_weight_tensor(raw_data: &[u8]) -> Vec<u8> {
    build_tensor(&TensorFixture {
        dims: &[2, 2],
        data_type: 1,
        name: "W",
        doc_string: "weight",
        raw_data,
    })
}

fn fixture_scale_tensor(raw_data: &[u8]) -> Vec<u8> {
    build_tensor(&TensorFixture {
        dims: &[1],
        data_type: 1,
        name: "scale",
        doc_string: "",
        raw_data,
    })
}

fn fixture_node0() -> Vec<u8> {
    build_node(&NodeFixture {
        input: &["x", "W"],
        output: &["z"],
        name: "node0",
        op_type: "MatMul",
        doc_string: "matmul node",
        attributes: &[build_attribute_float("alpha", 1.5)],
    })
}

fn fixture_node1(const_tensor: &[u8]) -> Vec<u8> {
    build_node(&NodeFixture {
        input: &["z"],
        output: &["y"],
        name: "node1",
        op_type: "Relu",
        doc_string: "",
        attributes: &[
            build_attribute_int("axis", -1),
            build_attribute_string("mode", b"clip"),
            build_attribute_tensor("const_tensor", const_tensor),
            build_attribute_ints("perm", &[0, 2, 1, 3]),
        ],
    })
}

fn fixture_graph(weight_raw_data: &[u8], scale_raw_data: &[u8]) -> Vec<u8> {
    build_graph(
        &[
            fixture_node0(),
            fixture_node1(&fixture_scale_tensor(scale_raw_data)),
        ],
        "main_graph",
        &[fixture_weight_tensor(weight_raw_data)],
        "graph doc",
        &[fixture_x_input()],
        &[fixture_y_output()],
    )
}

fn fixture_model_bytes(graph: &[u8]) -> Vec<u8> {
    let mut bytes = Vec::new();
    push_varint(1, 8, &mut bytes); // ir_version
    push_len(8, &build_operator_set_id("", 17), &mut bytes); // opset_import
    push_str(2, "proxima-test", &mut bytes); // producer_name
    push_str(3, "0.1.0", &mut bytes); // producer_version
    push_str(4, "ai.proxima.test", &mut bytes); // domain
    push_varint(5, 1, &mut bytes); // model_version
    push_str(6, "synthetic test model", &mut bytes); // doc_string
    // an unrecognized field (100) folded in right before `graph` -- proves
    // unknown field numbers are skipped, not rejected (protobuf
    // forward-compatibility).
    push_varint(100, 424_242, &mut bytes);
    push_len(7, graph, &mut bytes); // graph
    bytes
}

fn build_fixture() -> Fixture {
    let weight_raw_data = weight_raw_data();
    let initializer_tensor_raw_data: [u8; 4] = SCALE_VALUE.to_le_bytes();
    let graph = fixture_graph(&weight_raw_data, &initializer_tensor_raw_data);
    Fixture {
        bytes: fixture_model_bytes(&graph),
        weight_raw_data,
        initializer_tensor_raw_data,
    }
}

fn assert_fixture_parsed(model: &ModelProto<'_>, fixture: &Fixture) {
    assert_model_header(model);
    let graph = model.graph.as_ref().expect("graph field present");
    assert_eq!(graph.name, "main_graph");
    assert_eq!(graph.doc_string, "graph doc");
    assert_graph_input(graph);
    assert_graph_output(graph);
    assert_weight_initializer(graph, fixture);
    assert_eq!(graph.node.len(), 2);
    assert_node0(&graph.node[0]);
    assert_node1(&graph.node[1], fixture);
}

fn assert_model_header(model: &ModelProto<'_>) {
    assert_eq!(model.ir_version, 8);
    assert_eq!(model.opset_import.len(), 1);
    assert_eq!(model.opset_import[0].domain, "");
    assert_eq!(model.opset_import[0].version, 17);
    assert_eq!(model.producer_name, "proxima-test");
    assert_eq!(model.producer_version, "0.1.0");
    assert_eq!(model.domain, "ai.proxima.test");
    assert_eq!(model.model_version, 1);
    assert_eq!(model.doc_string, "synthetic test model");
}

fn assert_graph_input(graph: &GraphProto<'_>) {
    assert_eq!(graph.input.len(), 1);
    assert_eq!(graph.input[0].name, "x");
    assert_eq!(graph.input[0].doc_string, "input x");
    let x_tensor_type = match &graph.input[0].r#type.as_ref().unwrap().value {
        Some(TypeValue::Tensor(tensor)) => tensor,
        other => panic!("expected tensor_type, got {other:?}"),
    };
    assert_eq!(x_tensor_type.elem_type, 1);
    let x_dims = &x_tensor_type.shape.as_ref().unwrap().dim;
    assert_eq!(x_dims.len(), 2);
    assert_eq!(x_dims[0].value, Some(DimensionValue::Value(1)));
    assert_eq!(x_dims[1].value, Some(DimensionValue::Param("batch")));
}

fn assert_graph_output(graph: &GraphProto<'_>) {
    assert_eq!(graph.output.len(), 1);
    assert_eq!(graph.output[0].name, "y");
    assert_eq!(graph.output[0].doc_string, "output y");
}

fn assert_weight_initializer(graph: &GraphProto<'_>, fixture: &Fixture) {
    assert_eq!(graph.initializer.len(), 1);
    let weight = &graph.initializer[0];
    assert_eq!(weight.name, "W");
    assert_eq!(weight.doc_string, "weight");
    assert_eq!(weight.data_type, 1);
    assert_eq!(weight.dims, alloc::vec![2, 2]);
    let raw_data = weight.raw_data.expect("raw_data present");
    assert_eq!(raw_data, fixture.weight_raw_data.as_slice());
    // zero-copy: the returned slice must be a sub-range of the caller's own
    // input buffer, never a fresh allocation.
    let buffer_range = fixture.bytes.as_ptr_range();
    let raw_data_range = raw_data.as_ptr_range();
    assert!(buffer_range.start <= raw_data_range.start && raw_data_range.end <= buffer_range.end);
}

fn assert_node0(node0: &NodeProto<'_>) {
    assert_eq!(node0.name, "node0");
    assert_eq!(node0.op_type, "MatMul");
    assert_eq!(node0.input, alloc::vec!["x", "W"]);
    assert_eq!(node0.output, alloc::vec!["z"]);
    assert_eq!(node0.doc_string, "matmul node");
    assert_eq!(node0.attribute.len(), 1);
    assert_eq!(node0.attribute[0].name, "alpha");
    assert_eq!(node0.attribute[0].type_raw, 1);
    assert!((node0.attribute[0].f - 1.5).abs() < f32::EPSILON);
}

fn assert_node1(node1: &NodeProto<'_>, fixture: &Fixture) {
    assert_eq!(node1.name, "node1");
    assert_eq!(node1.op_type, "Relu");
    assert_eq!(node1.attribute.len(), 4);
    assert_axis_and_mode_attributes(&node1.attribute[0], &node1.attribute[1]);
    assert_const_tensor_attribute(&node1.attribute[2], fixture);
    assert_perm_attribute(&node1.attribute[3]);
}

fn assert_axis_and_mode_attributes(axis: &AttributeProto<'_>, mode: &AttributeProto<'_>) {
    assert_eq!(axis.name, "axis");
    assert_eq!(axis.type_raw, 2);
    assert_eq!(axis.i, -1);
    assert_eq!(mode.name, "mode");
    assert_eq!(mode.type_raw, 3);
    assert_eq!(mode.s, b"clip");
}

fn assert_const_tensor_attribute(const_tensor_attr: &AttributeProto<'_>, fixture: &Fixture) {
    assert_eq!(const_tensor_attr.name, "const_tensor");
    assert_eq!(const_tensor_attr.type_raw, 4);
    let inner_tensor = const_tensor_attr.t.as_ref().expect("nested tensor present");
    assert_eq!(inner_tensor.name, "scale");
    assert_eq!(inner_tensor.dims, alloc::vec![1]);
    assert_eq!(
        inner_tensor.raw_data.expect("nested raw_data present"),
        fixture.initializer_tensor_raw_data.as_slice()
    );
}

fn assert_perm_attribute(perm: &AttributeProto<'_>) {
    assert_eq!(perm.name, "perm");
    assert_eq!(perm.type_raw, 7);
    assert_eq!(perm.ints, alloc::vec![0, 2, 1, 3]);
}

#[test]
fn synthetic_model_round_trips_every_field() {
    let fixture = build_fixture();
    let model = parse_complete(&fixture.bytes).expect("parse synthetic model");
    assert_fixture_parsed(&model, &fixture);
}

// -- chunk-boundary property test: the same bytes, fed to `OnnxParser` in
// many differently-sized pieces (including splits that land mid-varint and
// mid-length-header), must produce the identical event sequence as the
// same bytes decoded whole. Each event is compared and dropped immediately
// -- `OnnxParser::poll`'s borrow of `&mut self` means a caller cannot hold
// one event while requesting the next, which the test structure below
// respects rather than fighting.

fn expected_events(bytes: &[u8]) -> Vec<ModelField<'_>> {
    let mut events = Vec::new();
    for field in proxima_protocols::protobuf_wire::Fields::new(bytes) {
        let field = field.expect("well-formed synthetic bytes");
        events.push(decode_model_field(field).expect("decode top-level field"));
    }
    events
}

fn with_end(chunk_bounds: &[usize], len: usize) -> Vec<usize> {
    let mut bounds = chunk_bounds.to_vec();
    bounds.push(len);
    bounds
}

fn drain_and_compare(
    parser: &mut OnnxParser,
    expected: &[ModelField<'_>],
    expected_index: &mut usize,
    end: usize,
) {
    while let Some(event) = parser.poll().expect("poll well-formed synthetic bytes") {
        assert_eq!(
            event, expected[*expected_index],
            "event {expected_index} mismatched at chunk boundary {end}"
        );
        *expected_index += 1;
    }
}

fn run_parser_and_compare(bytes: &[u8], chunk_bounds: &[usize]) {
    let expected = expected_events(bytes);
    let mut parser = OnnxParser::new();
    let mut start = 0usize;
    let mut expected_index = 0usize;

    for end in with_end(chunk_bounds, bytes.len()) {
        parser.feed(&bytes[start..end]);
        start = end;
        drain_and_compare(&mut parser, &expected, &mut expected_index, end);
    }
    parser
        .finish()
        .expect("parser reached a clean field boundary");
    assert_eq!(
        expected_index,
        expected.len(),
        "not every top-level field was observed"
    );
}

#[test]
fn chunk_boundary_matches_whole_buffer_fed_in_one_piece() {
    let fixture = build_fixture();
    let no_interior_boundaries: [usize; 0] = [];
    run_parser_and_compare(&fixture.bytes, &no_interior_boundaries);
}

// 1/3/7/13-byte feeds and splits landing mid-varint (the
// ir_version/model_version tag+value are single bytes each, so a
// 1-byte-at-a-time feed schedule already forces many mid-varint and
// mid-length-header splits across the rest of the message); the last
// schedule is one byte at a time, the maximally awkward one.
fn awkward_schedules(len: usize) -> Vec<Vec<usize>> {
    alloc::vec![
        alloc::vec![1, 3, 7, 13],
        alloc::vec![2, 5, 11, 17, 23],
        (1..=10).collect(),
        alloc::vec![len / 2],
        alloc::vec![len - 1],
        (1..len).collect(),
    ]
}

#[test]
fn chunk_boundary_matches_whole_buffer_at_awkward_splits() {
    let fixture = build_fixture();
    for schedule in awkward_schedules(fixture.bytes.len()) {
        run_parser_and_compare(&fixture.bytes, &schedule);
    }
}

/// Same fixture, same chunk schedules as
/// [`chunk_boundary_matches_whole_buffer_at_awkward_splits`], but driven
/// through `proxima_primitives::pipe::sans_io::drive_to_completion` instead
/// of the hand-rolled `feed`/`poll` loop `run_parser_and_compare` writes
/// out. Proves `ByteStreamParser` is load-bearing for `OnnxParser` too, not
/// just `GgufParser`: the same generic function drives both.
fn split_chunks<'bytes>(bytes: &'bytes [u8], chunk_bounds: &[usize]) -> Vec<&'bytes [u8]> {
    let mut start = 0usize;
    let mut chunks = Vec::new();
    for end in with_end(chunk_bounds, bytes.len()) {
        chunks.push(&bytes[start..end]);
        start = end;
    }
    chunks
}

fn run_generic_driver_and_compare(bytes: &[u8], chunk_bounds: &[usize]) {
    let expected = expected_events(bytes);
    let chunks = split_chunks(bytes, chunk_bounds);
    let mut parser = OnnxParser::new();
    let mut expected_index = 0usize;
    drive_to_completion(&mut parser, chunks, |event| {
        assert_eq!(
            event, expected[expected_index],
            "event {expected_index} mismatched via generic driver"
        );
        expected_index += 1;
    })
    .expect("generic driver on well-formed synthetic bytes");
    assert_eq!(
        expected_index,
        expected.len(),
        "not every top-level field was observed via generic driver"
    );
}

#[test]
fn sans_io_generic_driver_matches_hand_rolled_loop() {
    let fixture = build_fixture();
    for schedule in awkward_schedules(fixture.bytes.len()) {
        run_generic_driver_and_compare(&fixture.bytes, &schedule);
    }
}

// -- sad paths: never a panic, never an out-of-bounds read, always a typed
// error (or `NeedMore`, never a false positive).

// A top-level protobuf message carries no outer length prefix, so a
// truncation that happens to land exactly on a field boundary is
// syntactically indistinguishable from "that's the whole message" --
// `finish()` can only detect a cut that lands *inside* a field, never
// a stream that stops early but on a clean boundary (the same
// limitation any top-level protobuf reader has). What every prefix
// length must guarantee, and what this sweeps for, is that driving the
// parser to `None`-or-error and then calling `finish()` never panics
// and never reads out of bounds.
fn drive_prefix_to_quiescence(prefix: &[u8]) {
    let mut parser = OnnxParser::new();
    parser.feed(prefix);
    while matches!(parser.poll(), Ok(Some(_))) {}
    let _ = parser.finish();
}

fn assert_full_buffer_finishes_cleanly(bytes: &[u8]) {
    let mut parser = OnnxParser::new();
    parser.feed(bytes);
    while parser.poll().expect("full buffer parses").is_some() {}
    parser
        .finish()
        .expect("full buffer reaches a clean field boundary");
}

#[test]
fn truncation_at_every_prefix_length_never_panics() {
    let fixture = build_fixture();
    for offset in 0..fixture.bytes.len() {
        drive_prefix_to_quiescence(&fixture.bytes[..offset]);
    }
    assert_full_buffer_finishes_cleanly(&fixture.bytes);
}

#[test]
fn fsm_rejects_a_declared_length_past_the_sanity_cap() {
    // field 7 (graph), len-delimited, declares 2^41 bytes -- comfortably
    // past the FSM's sanity cap, so this must fail fast as a typed error
    // rather than waiting forever for bytes that will never arrive.
    let mut bytes = Vec::new();
    push_tag(7, 2, &mut bytes);
    encode_varint(1u64 << 41, &mut bytes);
    let mut parser = OnnxParser::new();
    parser.feed(&bytes);
    let outcome = parser.poll();
    assert!(matches!(
        outcome,
        Err(OnnxError::DeclaredLengthTooLarge { .. })
    ));
}

#[test]
fn bad_wire_type_is_a_typed_error_not_a_panic() {
    // field 1, deprecated wire type 3 (group start): `Fields` rejects this
    // before a `Field` value can even be constructed, both through the raw
    // wire walker and through this crate's own whole-slice decode path.
    let bytes = [(1u8 << 3) | 3];
    let mut iter = proxima_protocols::protobuf_wire::Fields::new(&bytes);
    match iter.next() {
        Some(Err(_)) => {}
        other => panic!("expected a wire-format error for a deprecated wire type, got {other:?}"),
    }
    let outcome = parse_complete(&bytes);
    assert!(matches!(outcome, Err(OnnxError::Wire { .. })));
}

#[test]
fn declared_length_exceeding_buffer_is_a_typed_error() {
    // field 7 (graph), len-delimited, declares 1000 bytes but supplies none.
    let mut bytes = Vec::new();
    push_tag(7, 2, &mut bytes);
    encode_varint(1000, &mut bytes);
    let outcome = parse_complete(&bytes);
    assert!(matches!(outcome, Err(OnnxError::Wire { .. })));
}

#[test]
fn unknown_field_numbers_are_skipped_gracefully() {
    let fixture = build_fixture();
    // field 100 was folded into the synthetic model's top-level bytes
    // (see `build_fixture`); a successful, fully-correct parse is itself
    // the proof it was skipped rather than rejected or mis-consumed.
    let model = parse_complete(&fixture.bytes).expect("unknown field must not fail the parse");
    assert_fixture_parsed(&model, &fixture);
}

// -- real-world file: PROXIMA_MNIST_ONNX must point at mnist.onnx; missing fails the suite.

#[cfg(feature = "host-checkpoints")]
fn real_onnx_bytes() -> Vec<u8> {
    let Some(candidate) = std::env::var_os("PROXIMA_MNIST_ONNX") else {
        panic!("PROXIMA_MNIST_ONNX is not set: export it as the path to mnist.onnx");
    };
    let candidate = std::path::Path::new(&candidate);
    if !candidate.exists() {
        panic!("no real .onnx found at {candidate:?}; set PROXIMA_MNIST_ONNX");
    }
    std::fs::read(candidate).expect("read real onnx file")
}

#[cfg(feature = "host-checkpoints")]
fn print_producer_and_opset(model: &ModelProto<'_>) {
    println!(
        "producer: {} {}",
        model.producer_name, model.producer_version
    );
    let opset = model.opset_import.first();
    println!(
        "opset: {}",
        opset.map(|opset| opset.version).unwrap_or_default()
    );
}

#[cfg(feature = "host-checkpoints")]
fn print_node_census(graph: &GraphProto<'_>) {
    println!("node_count: {}", graph.node.len());
    for node in graph.node.iter().take(5) {
        println!("op: {}", node.op_type);
    }
}

#[cfg(feature = "host-checkpoints")]
#[test]
fn parses_a_real_onnx_file_if_one_is_present() {
    let bytes = real_onnx_bytes();
    let model = parse_complete(&bytes).expect("parse real onnx file");
    let graph = model.graph.as_ref().expect("real model has a graph");
    print_producer_and_opset(&model);
    print_node_census(graph);
}

// -- ONNX bytes -> Op lowering -> evaluation, end to end.

/// `x -> Gemm(W1, b1) -> Relu -> Gemm(W2, b2) -> Softmax -> y`, a real
/// 2-layer MLP: encoded as genuine wire-format ONNX bytes (the same
/// builders [`build_fixture`] uses), parsed, lowered via
/// [`crate::lower::lower_graph`], and evaluated via
/// [`proxima_tensor::evaluate_named`]. Expected softmax outputs are a hand
/// computation (`bc -l`, independent of this crate's own math) of
/// `softmax(relu(x @ W1 + b1) @ W2 + b2)` -- see the row-by-row arithmetic
/// in this test's own comments, not a re-derivation through the code under
/// test.
// x: [2, 3] row-major -- [[1.0, 0.5, -1.0], [0.0, 2.0, 1.0]].
const X_DATA: [f32; 6] = [1.0, 0.5, -1.0, 0.0, 2.0, 1.0];
// W1: [3, 4].
const W1_DATA: [f32; 12] = [
    0.1, 0.2, -0.1, 0.05, 0.3, -0.2, 0.4, 0.1, -0.5, 0.1, 0.2, -0.3,
];
const B1_DATA: [f32; 4] = [0.1, -0.1, 0.05, 0.0];
// W2: [4, 2].
const W2_DATA: [f32; 8] = [0.2, -0.3, 0.1, 0.4, -0.2, 0.05, 0.3, 0.1];
const B2_DATA: [f32; 2] = [0.0, 0.1];
// hand-computed via `bc -l`: softmax(relu(x @ W1 + b1) @ W2 + b2).
const MLP_REFERENCE: [f32; 4] = [0.599_888_4, 0.400_111_6, 0.434_749_25, 0.565_250_74];

fn mlp_nodes() -> Vec<Vec<u8>> {
    let softmax = build_node(&NodeFixture {
        input: &["logits"],
        output: &["y"],
        name: "softmax",
        op_type: "Softmax",
        doc_string: "",
        attributes: &[build_attribute_int("axis", 1)],
    });
    alloc::vec![
        plain_node("gemm1", "Gemm", &["x", "W1", "b1"], &["h"]),
        plain_node("relu", "Relu", &["h"], &["hr"]),
        plain_node("gemm2", "Gemm", &["hr", "W2", "b2"], &["logits"]),
        softmax,
    ]
}

fn mlp_initializers() -> Vec<Vec<u8>> {
    alloc::vec![
        float_tensor("W1", &[3, 4], &W1_DATA),
        float_tensor("b1", &[4], &B1_DATA),
        float_tensor("W2", &[4, 2], &W2_DATA),
        float_tensor("b2", &[2], &B2_DATA),
    ]
}

fn mlp_model_bytes() -> Vec<u8> {
    let graph = build_graph(
        &mlp_nodes(),
        "mlp",
        &mlp_initializers(),
        "",
        &[float_input("x", &[2, 3])],
        &[build_value_info("y", &[], "")],
    );
    model_bytes_around(&graph)
}

#[test]
fn onnx_bytes_lower_to_op_and_evaluate_a_two_layer_mlp() {
    let lowered = lower_model_bytes(&mlp_model_bytes());
    assert_eq!(lowered.graph_inputs, alloc::vec!["x".to_string()]);
    let (data, shape) = evaluate_y(&lowered, "x", &X_DATA);
    assert_eq!(shape, [2, 2]);
    assert_matches_hand_computed_reference(&data);
    assert_softmax_rows_sum_to_one(&data);
}

// -- the writable round trip: Op program -> ONNX wire bytes -> Op program.

/// The full write-side loop this crate's ONNX support now closes:
/// `onnx bytes -> lower -> Op` (the read half, already proven above by
/// [`onnx_bytes_lower_to_op_and_evaluate_a_two_layer_mlp`]) followed by
/// `Op -> lift -> onnx bytes -> lower -> Op` (the write half). Both `Op`
/// programs are evaluated via [`proxima_tensor::cpu::evaluate_named`] and
/// must agree to `1e-4`, proving [`crate::lift::lift_model`] plus
/// [`crate::lower::lower_graph`] round-trip the same 2-layer MLP
/// (`Gemm -> Relu -> Gemm -> Softmax`, already decomposed by the first
/// lowering into the primitive `Op` vocabulary [`crate::lift`]'s own doc
/// says it lifts faithfully -- `Mul`/`Add`/`Max`/`Sub`/`Exp`/`Div`
/// elementwise nodes and `ReduceSum`/`ReduceMax` reduce nodes, never
/// `Gemm`/`Softmax` themselves) without drifting numerically.
fn float_tensor(name: &str, dims: &[i64], data: &[f32]) -> Vec<u8> {
    build_tensor(&TensorFixture {
        dims,
        data_type: 1,
        name,
        doc_string: "",
        raw_data: &f32_bytes(data),
    })
}

fn float_input(name: &str, dims: &[i64]) -> Vec<u8> {
    let dim_messages: Vec<Vec<u8>> = dims.iter().map(|dim| build_dimension_value(*dim)).collect();
    let shape = build_tensor_shape(&dim_messages);
    let type_proto = build_type_proto(&build_type_proto_tensor(1, &shape));
    build_value_info(name, &type_proto, "")
}

fn plain_node(name: &str, op_type: &str, input: &[&str], output: &[&str]) -> Vec<u8> {
    build_node(&NodeFixture {
        input,
        output,
        name,
        op_type,
        doc_string: "",
        attributes: &[],
    })
}

fn model_bytes_around(graph: &[u8]) -> Vec<u8> {
    let mut bytes = Vec::new();
    push_varint(1, 8, &mut bytes); // ir_version
    push_len(7, graph, &mut bytes); // graph
    bytes
}

fn lower_model_bytes(bytes: &[u8]) -> Lowered {
    let model = parse_complete(bytes).expect("parse the model bytes");
    let graph = model.graph.as_ref().expect("model graph present");
    crate::lower::lower_graph(graph).expect("lower the model graph to Op")
}

fn evaluate_y(lowered: &Lowered, input_name: &str, input_data: &[f32]) -> (Vec<f32>, Vec<u64>) {
    let mut named = lowered
        .initializers
        .iter()
        .map(|(name, data)| (name.as_str(), data.as_slice()))
        .collect::<Vec<_>>();
    named.push((input_name, input_data));
    let output_node = lowered
        .graph_outputs
        .iter()
        .find(|(name, _)| name.as_str() == "y")
        .expect("y is a declared graph output")
        .1;
    let evaluated =
        proxima_tensor::cpu::evaluate_named(&lowered.program, &[], &named, &[output_node])
            .expect("evaluate the lowered program");
    let (data, shape) = evaluated.get(output_node).expect("y result present");
    (data.to_vec(), shape.to_vec())
}

fn lift_to_bytes(original: &Lowered, graph_name: &str) -> Vec<u8> {
    let lift_input = crate::lift::LiftInput {
        program: &original.program,
        initializers: &original.initializers,
        graph_inputs: &original.graph_inputs,
        graph_outputs: &original.graph_outputs,
        graph_name,
    };
    crate::lift::lift_model(lift_input).expect("lift the lowered program to onnx bytes")
}

fn assert_round_trip_matches(original: &Lowered, reloaded: &Lowered, name: &str, input: &[f32]) {
    let (baseline_data, baseline_shape) = evaluate_y(original, name, input);
    let (data, shape) = evaluate_y(reloaded, name, input);
    assert_eq!(shape, baseline_shape, "round trip preserves y's shape");
    for (actual, expected) in data.iter().zip(baseline_data.iter()) {
        assert!(
            (actual - expected).abs() < 1e-4,
            "round-tripped output {actual} does not match original-program baseline {expected}"
        );
    }
}

fn assert_matches_hand_computed_reference(data: &[f32]) {
    for (actual, expected) in data.iter().zip(MLP_REFERENCE.iter()) {
        assert!(
            (actual - expected).abs() < 1e-4,
            "softmax output {actual} does not match hand-computed reference {expected}"
        );
    }
}

fn assert_softmax_rows_sum_to_one(data: &[f32]) {
    for (row, pair) in data.chunks(2).enumerate() {
        let row_sum = pair[0] + pair[1];
        assert!(
            (row_sum - 1.0).abs() < 1e-5,
            "softmax row {row} sums to {row_sum}, not 1.0"
        );
    }
}

#[test]
fn op_program_lifts_to_onnx_bytes_and_lowers_back_to_an_equivalent_program() {
    let original = lower_model_bytes(&mlp_model_bytes());
    let lifted_bytes = lift_to_bytes(&original, "mlp_lifted");
    let reparsed_model =
        parse_complete(&lifted_bytes).expect("lifted bytes parse back to a ModelProto");
    let reparsed_graph = reparsed_model.graph.as_ref().expect("lifted graph present");
    assert!(
        !reparsed_graph.node.is_empty(),
        "lifted graph carries its primitive-op nodes"
    );
    let reloaded = crate::lower::lower_graph(reparsed_graph).expect("lower the lifted graph");
    assert_round_trip_matches(&original, &reloaded, "x", &X_DATA);
}

/// `Gemm(transA=1)`: `lower_gemm` reads `A`'s real `[K, M]` shape through a
/// *permuted* pattern (`lift::try_matmul_shape`'s own doc: `lhs_axis0 == k`
/// names `trans_a`). Round-trips through [`crate::lift::lift_model`] as a
/// NAMED `Gemm` node carrying `transA=1` -- never `MatMul` (which has no
/// transpose attribute in ONNX) and never a primitive `Mul`/`ReduceSum`
/// spray -- then lowers back and evaluates identically to the original.
const TRANSPOSED_A_DATA: [f32; 6] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
const TRANSPOSED_B_DATA: [f32; 12] = [
    0.1, 0.2, -0.1, 0.05, 0.3, -0.2, 0.4, 0.1, -0.5, 0.1, 0.2, -0.3,
];

fn transposed_a_model_bytes() -> Vec<u8> {
    let node = build_node(&NodeFixture {
        input: &["a", "b"],
        output: &["y"],
        name: "gemm",
        op_type: "Gemm",
        doc_string: "",
        attributes: &[build_attribute_int("transA", 1)],
    });
    let graph = build_graph(
        &[node],
        "transposed_gemm",
        &[float_tensor("b", &[3, 4], &TRANSPOSED_B_DATA)],
        "",
        &[float_input("a", &[3, 2])],
        &[build_value_info("y", &[], "")],
    );
    model_bytes_around(&graph)
}

// `Gemm` always applies its `alpha` scale (even at the 1.0 default,
// this crate's own `lower_gemm` doc), so the contraction itself is an
// intermediate node -- the graph's declared output `"y"` names that
// scale's `Mul`, not the `Gemm` node underneath it.
fn find_node_attribute<'g, 'a>(
    graph: &'g GraphProto<'a>,
    op_type: &str,
    attribute_name: &str,
) -> &'g AttributeProto<'a> {
    let node = graph
        .node
        .iter()
        .find(|node| node.op_type == op_type)
        .unwrap_or_else(|| {
            panic!("the lifted graph carries a NAMED {op_type} node, not a primitive Mul/ReduceSum spray")
        });
    node.attribute
        .iter()
        .find(|attribute| attribute.name == attribute_name)
        .unwrap_or_else(|| panic!("the lifted {op_type} node carries {attribute_name}"))
}

fn assert_lifted_graph_keeps_transposed_a(graph: &GraphProto<'_>) {
    let trans_a_attribute = find_node_attribute(graph, "Gemm", "transA");
    assert_eq!(
        trans_a_attribute.i, 1,
        "the lifted Gemm node's transA matches the original graph's"
    );
    assert_graph_lacks_op(
        graph,
        "ReduceSum",
        "a raised Gemm never leaves behind a primitive ReduceSum",
    );
}

fn assert_graph_lacks_op(graph: &GraphProto<'_>, op_type: &str, message: &str) {
    assert!(
        !graph.node.iter().any(|node| node.op_type == op_type),
        "{message}"
    );
}

#[test]
fn gemm_transposed_a_round_trips_through_lift_as_a_named_gemm() {
    let original = lower_model_bytes(&transposed_a_model_bytes());
    let lifted_bytes = lift_to_bytes(&original, "transposed_gemm_lifted");
    let reparsed_model = parse_complete(&lifted_bytes)
        .expect("lifted transposed-Gemm bytes parse back to a ModelProto");
    let reparsed_graph = reparsed_model
        .graph
        .as_ref()
        .expect("lifted transposed-Gemm graph present");
    assert_lifted_graph_keeps_transposed_a(reparsed_graph);
    let reloaded = crate::lower::lower_graph(reparsed_graph).expect("lower the lifted graph");
    assert_round_trip_matches(&original, &reloaded, "a", &TRANSPOSED_A_DATA);
}

/// `Conv` (unpadded, stride 1, single channel/group): `lower::conv2d_core`'s
/// two-level materialized-window shape round-trips through
/// [`crate::lift::lift_model`] as a NAMED `Conv` node -- never a primitive
/// `Mul`/`ReduceSum` spray, and never the intermediate `Elementwise` levels
/// [`crate::lift::try_conv_shape`]'s own doc says it folds -- then lowers
/// back and evaluates identically to the original.
const CONV_INPUT_DATA: [f32; 9] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
const CONV_KERNEL_DATA: [f32; 4] = [1.0, 0.0, 0.0, -1.0];

fn conv_model_bytes() -> Vec<u8> {
    let node = build_node(&NodeFixture {
        input: &["x", "w"],
        output: &["y"],
        name: "conv",
        op_type: "Conv",
        doc_string: "",
        attributes: &[build_attribute_ints("kernel_shape", &[2, 2])],
    });
    let graph = build_graph(
        &[node],
        "conv_graph",
        &[float_tensor("w", &[1, 1, 2, 2], &CONV_KERNEL_DATA)],
        "",
        &[float_input("x", &[1, 1, 3, 3])],
        &[build_value_info("y", &[], "")],
    );
    model_bytes_around(&graph)
}

fn assert_lifted_graph_keeps_named_conv(graph: &GraphProto<'_>) {
    let kernel_shape = find_node_attribute(graph, "Conv", "kernel_shape");
    assert_eq!(
        kernel_shape.ints,
        alloc::vec![2, 2],
        "recovered kernel_shape matches the original 2x2 kernel"
    );
    assert_graph_lacks_op(
        graph,
        "ReduceSum",
        "a raised Conv never leaves behind a primitive ReduceSum",
    );
    assert_graph_lacks_op(
        graph,
        "Gather",
        "a raised Conv never leaves behind the primitive window-axis Gather",
    );
}

#[test]
fn conv_round_trips_through_lift_as_a_named_conv() {
    let original = lower_model_bytes(&conv_model_bytes());
    let lifted_bytes = lift_to_bytes(&original, "conv_lifted");
    let reparsed_model =
        parse_complete(&lifted_bytes).expect("lifted Conv bytes parse back to a ModelProto");
    let reparsed_graph = reparsed_model
        .graph
        .as_ref()
        .expect("lifted Conv graph present");
    assert_lifted_graph_keeps_named_conv(reparsed_graph);
    let reloaded = crate::lower::lower_graph(reparsed_graph).expect("lower the lifted graph");
    assert_round_trip_matches(&original, &reloaded, "x", &CONV_INPUT_DATA);
}
