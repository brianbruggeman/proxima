//! `Lowered::initializer_bytes` holds each initializer's little-endian bytes and
//! the dtype of its own element type, beside an unchanged `initializers`. One
//! real node-test tensor per `TensorProto.DataType` the fixtures carry (see
//! `fixtures/node_tensors/README.md`), each lowered as a one-initializer graph.
//!
//! Teaching pointer: lowering is `proxima_onnx::lower_graph`; the dtype is
//! `element_format(id).to_dtype()`, the call `onnx_dtype_to_op_dtype` makes.

use std::collections::BTreeSet;
use std::path::Path;

use proxima_onnx::lower::element_format;
use proxima_onnx::messages::{GraphProto, TensorProto};
use proxima_onnx::{decode_numeric_tensor, decode_tensor, lower_graph};

macro_rules! fixture {
    ($name:literal) => {
        include_bytes!(concat!("fixtures/node_tensors/", $name, ".pb"))
    };
}

/// `(data_type id, fixture bytes)`: one entry per element type the fixtures carry.
const FIXTURE_TYPES: [(i32, &[u8]); 20] = [
    (1, fixture!("test_bitcast_float32_to_int32.input_0")),
    (2, fixture!("test_bitcast_int8_to_uint8.output_0")),
    (3, fixture!("test_bitcast_int8_to_uint8.input_0")),
    (4, fixture!("test_bitcast_uint16_to_int16.input_0")),
    (5, fixture!("test_bitcast_uint16_to_int16.output_0")),
    (6, fixture!("test_bitcast_float32_to_int32.output_0")),
    (7, fixture!("test_bitcast_float64_to_int64.output_0")),
    (9, fixture!("test_and2d.input_0")),
    (10, fixture!("test_cast_FLOAT16_to_FLOAT.input_0")),
    (11, fixture!("test_bitcast_float64_to_int64.input_0")),
    (12, fixture!("test_bitcast_uint32_to_int32.input_0")),
    (13, fixture!("test_bitwise_and_ui64_bcast_3v1d.input_0")),
    (16, fixture!("test_cast_BFLOAT16_to_FLOAT.input_0")),
    (17, fixture!("test_cast_FLOAT8E4M3FN_to_FLOAT.input_0")),
    (18, fixture!("test_cast_FLOAT8E4M3FNUZ_to_FLOAT.input_0")),
    (19, fixture!("test_cast_FLOAT8E5M2_to_FLOAT.input_0")),
    (20, fixture!("test_cast_FLOAT8E5M2FNUZ_to_FLOAT.input_0")),
    (21, fixture!("test_cast_UINT4_to_FLOAT.input_0")),
    (22, fixture!("test_cast_INT4_to_FLOAT.input_0")),
    (23, fixture!("test_cast_FLOAT4E2M1_to_FLOAT.input_0")),
];

/// Lowers a one-initializer graph over fixture `index` and asserts the bytes
/// are the payload's, the dtype is the payload's own, and `initializers` is
/// what the old decode produces.
macro_rules! check {
    ($index:expr) => {{
        let (data_type, bytes) = FIXTURE_TYPES[$index];
        let tensor = decode_tensor(bytes).expect("fixture is a TensorProto");
        assert_eq!(tensor.data_type, data_type, "fixture id");
        let payload = tensor.raw_data.expect("fixtures carry raw_data").to_vec();
        let want_dtype = element_format(data_type)
            .expect("the fixture id names a format")
            .to_dtype()
            .expect("the format has a dtype");
        let want_words: Vec<u32> = decode_numeric_tensor(&tensor)
            .expect("fixture decodes")
            .iter()
            .map(|value| value.to_bits())
            .collect();
        let graph = GraphProto {
            name: "one_initializer",
            initializer: vec![TensorProto {
                name: "w",
                ..tensor
            }],
            ..GraphProto::default()
        };

        let lowered = lower_graph(&graph).expect("one-initializer graph lowers");

        assert_eq!(
            lowered.initializer_bytes,
            vec![("w".to_owned(), want_dtype, payload)],
            "id {data_type} bytes and dtype"
        );
        let words: Vec<u32> = lowered.initializers[0]
            .1
            .iter()
            .map(|value| value.to_bits())
            .collect();
        assert_eq!(
            lowered.initializers.len(),
            1,
            "id {data_type} initializer count"
        );
        assert_eq!(words, want_words, "id {data_type} initializers unchanged");
        let index_tagged = data_type == 7;
        assert_eq!(
            lowered.program[0].dtype() != want_dtype,
            index_tagged,
            "id {data_type}: only int64's Input differs from its payload dtype"
        );
    }};
}

macro_rules! element_type_tests {
    ($($name:ident => $index:expr),* $(,)?) => {
        $(#[test] fn $name() { check!($index); })*
    };
}

element_type_tests! {
    id_1_bytes_and_word_slot => 0,
    id_2_bytes_and_word_slot => 1,
    id_3_bytes_and_word_slot => 2,
    id_4_bytes_and_word_slot => 3,
    id_5_bytes_and_word_slot => 4,
    id_6_bytes_and_word_slot => 5,
    id_7_bytes_and_word_slot => 6,
    id_9_bytes_and_word_slot => 7,
    id_10_bytes_and_word_slot => 8,
    id_11_bytes_and_word_slot => 9,
    id_12_bytes_and_word_slot => 10,
    id_13_bytes_and_word_slot => 11,
    id_16_bytes_and_word_slot => 12,
    id_17_bytes_and_word_slot => 13,
    id_18_bytes_and_word_slot => 14,
    id_19_bytes_and_word_slot => 15,
    id_20_bytes_and_word_slot => 16,
    id_21_bytes_and_word_slot => 17,
    id_22_bytes_and_word_slot => 18,
    id_23_bytes_and_word_slot => 19,
}

#[test]
fn the_table_covers_every_element_type_the_fixtures_carry() {
    let directory = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/node_tensors");
    let carried: BTreeSet<i32> = std::fs::read_dir(directory)
        .expect("fixture directory reads")
        .filter_map(Result::ok)
        .filter(|entry| {
            entry
                .path()
                .extension()
                .is_some_and(|extension| extension == "pb")
        })
        .map(|entry| std::fs::read(entry.path()).expect("fixture reads"))
        .map(|bytes| {
            decode_tensor(&bytes)
                .expect("fixture is a TensorProto")
                .data_type
        })
        .collect();
    let covered: BTreeSet<i32> = FIXTURE_TYPES
        .iter()
        .map(|(data_type, _)| *data_type)
        .collect();

    assert_eq!(covered.len(), FIXTURE_TYPES.len(), "no id listed twice");
    assert_eq!(covered, carried, "N == the fixture type count");
}
