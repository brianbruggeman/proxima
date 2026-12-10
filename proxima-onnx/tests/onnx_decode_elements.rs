//! `decode_numeric_tensor` decodes every ONNX element type through its own
//! format: one real node-test tensor per `data_type` id (copied from onnx
//! v1.22.0 `onnx/backend/test/data/node`, Apache-2.0, see
//! `fixtures/node_tensors/README.md`) decoded to hand-checked values, then the
//! typed-field forms and the refusals.
//!
//! Teaching pointer: the decode is `proxima_onnx::decode_numeric_tensor`, which
//! resolves the id through `element_format` and reads the bytes with
//! `proxima_numeric::decode_blocks`.

use proxima_onnx::{LowerError, TensorProto, decode_numeric_tensor, decode_tensor};

macro_rules! fixture {
    ($name:literal) => {
        include_bytes!(concat!("fixtures/node_tensors/", $name, ".pb"))
    };
}

/// Decodes a fixture, asserts its `data_type` and that it carries elements
/// (N > 0, one per dim product), and returns the decoded values.
macro_rules! decoded {
    ($name:literal, $data_type:expr) => {{
        let tensor = decode_tensor(fixture!($name)).expect("fixture is a TensorProto");
        assert_eq!(tensor.data_type, $data_type, "{}", $name);
        let values = decode_numeric_tensor(&tensor).expect("fixture decodes");
        assert!(!values.is_empty(), "{} decoded no elements", $name);
        let count: i64 = tensor.dims.iter().product();
        assert_eq!(values.len() as i64, count, "{} element count", $name);
        values
    }};
}

/// The leading elements of `got` equal the hand-checked `want`.
macro_rules! assert_prefix {
    ($got:expr, $want:expr) => {{
        let got = &$got;
        let want = $want;
        assert!(
            got.len() >= want.len(),
            "decoded fewer than {} elements",
            want.len()
        );
        for (index, (seen, expected)) in got.iter().zip(want).enumerate() {
            assert_eq!(*seen, expected, "element {index}");
        }
    }};
}

/// `got` and `want` agree element for element, NaN matching NaN.
macro_rules! assert_same {
    ($got:expr, $want:expr) => {{
        let got = &$got;
        let want = &$want;
        assert_eq!(got.len(), want.len());
        for (index, (seen, expected)) in got.iter().zip(want).enumerate() {
            assert!(
                seen == expected || (seen.is_nan() && expected.is_nan()),
                "element {index}: {seen} vs {expected}"
            );
        }
    }};
}

#[test]
fn id_1_raw_data_decodes_to_its_values() {
    let values = decoded!("test_bitcast_float32_to_int32.input_0", 1);
    assert_prefix!(values, [1.0, -2.5, 3.75]);
}

#[test]
fn id_2_raw_data_decodes_unsigned() {
    let values = decoded!("test_bitcast_int8_to_uint8.output_0", 2);
    assert_prefix!(values, [255.0, 128.0, 127.0, 0.0]);
}

#[test]
fn id_3_raw_data_decodes_signed() {
    let values = decoded!("test_bitcast_int8_to_uint8.input_0", 3);
    assert_prefix!(values, [-1.0, -128.0, 127.0, 0.0]);
}

#[test]
fn id_4_raw_data_decodes_unsigned() {
    let values = decoded!("test_bitcast_uint16_to_int16.input_0", 4);
    assert_prefix!(values, [1.0, 32768.0, 65535.0]);
}

#[test]
fn id_5_raw_data_decodes_signed() {
    let values = decoded!("test_bitcast_uint16_to_int16.output_0", 5);
    assert_prefix!(values, [1.0, -32768.0, -1.0]);
}

#[test]
fn id_6_raw_data_decodes_to_values_not_bit_patterns() {
    let values = decoded!("test_bitcast_float32_to_int32.output_0", 6);
    assert_prefix!(values, [1065353216.0, -1071644672.0, 1081081856.0]);
}

#[test]
fn id_7_raw_data_decodes_to_values() {
    let values = decoded!("test_bitcast_float64_to_int64.output_0", 7);
    assert_prefix!(
        values,
        [
            4607182418800017408.0,
            -4610560118520545280.0,
            4615626668101337088.0
        ]
    );
}

#[test]
fn id_9_raw_data_decodes_to_zero_and_one() {
    let values = decoded!("test_and2d.input_0", 9);
    assert_prefix!(
        values,
        [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0]
    );
}

#[test]
fn id_10_raw_data_decodes_exactly_and_matches_the_wide_output() {
    let values = decoded!("test_cast_FLOAT16_to_FLOAT.input_0", 10);
    assert_prefix!(
        values,
        [
            (1.0 + 938.0 / 1024.0) / 4.0,
            (1.0 + 943.0 / 1024.0) / 4.0,
            (1.0 + 1023.0 / 1024.0) / 4.0
        ]
    );
    let want = decoded!("test_cast_FLOAT16_to_FLOAT.output_0", 1);
    assert_same!(values, want);
}

#[test]
fn id_11_raw_data_decodes_to_values() {
    let values = decoded!("test_bitcast_float64_to_int64.input_0", 11);
    assert_prefix!(values, [1.0, -2.5, 3.75]);
}

#[test]
fn id_12_raw_data_decodes_unsigned_not_negative() {
    let values = decoded!("test_bitcast_uint32_to_int32.input_0", 12);
    assert_prefix!(values, [4294967296.0, 2147483648.0, 2147483648.0]);
}

#[test]
fn id_13_raw_data_decodes_unsigned() {
    let values = decoded!("test_bitwise_and_ui64_bcast_3v1d.input_0", 13);
    assert_prefix!(values, [1791095808.0, 2135392512.0]);
}

#[test]
fn id_16_raw_data_decodes_exactly_and_matches_the_wide_output() {
    let values = decoded!("test_cast_BFLOAT16_to_FLOAT.input_0", 16);
    assert_prefix!(
        values,
        [
            (1.0 + 117.0 / 128.0) / 4.0,
            (1.0 + 118.0 / 128.0) / 4.0,
            0.5
        ]
    );
    let want = decoded!("test_cast_BFLOAT16_to_FLOAT.output_0", 1);
    assert_same!(values, want);
}

#[test]
fn id_17_raw_data_decodes_and_matches_the_wide_output() {
    let values = decoded!("test_cast_FLOAT8E4M3FN_to_FLOAT.input_0", 17);
    assert_prefix!(values, [0.46875, 0.46875, 0.5, 0.8125, 0.46875, 0.75]);
    let want = decoded!("test_cast_FLOAT8E4M3FN_to_FLOAT.output_0", 1);
    assert_same!(values, want);
}

#[test]
fn id_18_raw_data_decodes_and_matches_the_wide_output() {
    let values = decoded!("test_cast_FLOAT8E4M3FNUZ_to_FLOAT.input_0", 18);
    assert_prefix!(values, [0.46875, 0.46875, 0.5, 0.8125, 0.46875, 0.75]);
    let want = decoded!("test_cast_FLOAT8E4M3FNUZ_to_FLOAT.output_0", 1);
    assert_same!(values, want);
}

#[test]
fn id_19_raw_data_decodes_and_matches_the_wide_output() {
    let values = decoded!("test_cast_FLOAT8E5M2_to_FLOAT.input_0", 19);
    assert_prefix!(values, [0.5, 0.5, 0.5, 0.875, 0.5, 0.75]);
    let want = decoded!("test_cast_FLOAT8E5M2_to_FLOAT.output_0", 1);
    assert_same!(values, want);
}

#[test]
fn id_20_raw_data_decodes_and_matches_the_wide_output() {
    let values = decoded!("test_cast_FLOAT8E5M2FNUZ_to_FLOAT.input_0", 20);
    assert_prefix!(values, [0.5, 0.5, 0.5, 0.875, 0.5, 0.75]);
    let want = decoded!("test_cast_FLOAT8E5M2FNUZ_to_FLOAT.output_0", 1);
    assert_same!(values, want);
}

#[test]
fn id_21_raw_data_unpacks_low_nibble_first_and_drops_the_pad() {
    let values = decoded!("test_cast_UINT4_to_FLOAT.input_0", 21);
    assert_prefix!(
        values,
        [
            7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 0.0, 1.0, 2.0
        ]
    );
    let want = decoded!("test_cast_UINT4_to_FLOAT.output_0", 1);
    assert_same!(values, want);
}

#[test]
fn id_22_raw_data_unpacks_signed_nibbles() {
    let values = decoded!("test_cast_INT4_to_FLOAT.input_0", 22);
    assert_prefix!(
        values,
        [
            7.0, -8.0, -7.0, -6.0, -5.0, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0
        ]
    );
    let want = decoded!("test_cast_INT4_to_FLOAT.output_0", 1);
    assert_same!(values, want);
}

#[test]
fn id_23_raw_data_unpacks_nibbles() {
    let values = decoded!("test_cast_FLOAT4E2M1_to_FLOAT.input_0", 23);
    assert_prefix!(values, [0.5, 0.0, 1.0, -4.0, -6.0, 6.0, 6.0, 0.0]);
    let want = decoded!("test_cast_FLOAT4E2M1_to_FLOAT.output_0", 1);
    assert_same!(values, want);
}

fn typed(data_type: i32, dims: &[i64]) -> TensorProto<'static> {
    TensorProto {
        dims: dims.to_vec(),
        data_type,
        name: "typed",
        ..TensorProto::default()
    }
}

#[test]
fn int32_data_carries_half_width_bit_patterns() {
    let tensor = TensorProto {
        int32_data: vec![0x37aa, 0x37af],
        ..typed(10, &[2])
    };
    let values = decode_numeric_tensor(&tensor).expect("id 10 int32_data decodes");
    assert_prefix!(
        values,
        [(1.0 + 938.0 / 1024.0) / 4.0, (1.0 + 943.0 / 1024.0) / 4.0]
    );
}

#[test]
fn int32_data_carries_one_packed_byte_per_entry_for_four_bit_ids() {
    let tensor = TensorProto {
        int32_data: vec![0x87, 0xa9, 0x0b],
        ..typed(22, &[5])
    };
    let values = decode_numeric_tensor(&tensor).expect("id 22 int32_data decodes");
    assert_eq!(values.len(), 5);
    assert_prefix!(values, [7.0, -8.0, -7.0, -6.0, -5.0]);
}

#[test]
fn int32_data_carries_negative_narrow_values_and_flags() {
    let narrow = TensorProto {
        int32_data: vec![-1, -128, 127],
        ..typed(3, &[3])
    };
    assert_prefix!(
        decode_numeric_tensor(&narrow).expect("id 3 int32_data decodes"),
        [-1.0, -128.0, 127.0]
    );
    let flags = TensorProto {
        int32_data: vec![1, 0, 1],
        ..typed(9, &[3])
    };
    assert_prefix!(
        decode_numeric_tensor(&flags).expect("id 9 int32_data decodes"),
        [1.0, 0.0, 1.0]
    );
}

#[test]
fn wide_typed_fields_decode_by_data_type() {
    let wide_int = TensorProto {
        int64_data: vec![-3, 4],
        ..typed(7, &[2])
    };
    assert_prefix!(
        decode_numeric_tensor(&wide_int).expect("int64_data decodes"),
        [-3.0, 4.0]
    );
    let wide_float = TensorProto {
        double_data: vec![0.5, -1.25],
        ..typed(11, &[2])
    };
    assert_prefix!(
        decode_numeric_tensor(&wide_float).expect("double_data decodes"),
        [0.5, -1.25]
    );
    let wide_unsigned = TensorProto {
        uint64_data: vec![7, 9],
        ..typed(13, &[2])
    };
    assert_prefix!(
        decode_numeric_tensor(&wide_unsigned).expect("uint64_data decodes"),
        [7.0, 9.0]
    );
    let narrow_unsigned = TensorProto {
        uint64_data: vec![4294967295, 1],
        ..typed(12, &[2])
    };
    assert_prefix!(
        decode_numeric_tensor(&narrow_unsigned).expect("id 12 uint64_data decodes"),
        [4294967296.0, 1.0]
    );
}

#[test]
fn float_data_decodes_for_id_1() {
    let tensor = TensorProto {
        float_data: vec![1.5, -2.0],
        ..typed(1, &[2])
    };
    assert_prefix!(
        decode_numeric_tensor(&tensor).expect("float_data decodes"),
        [1.5, -2.0]
    );
}

#[test]
fn an_element_type_with_no_format_is_an_error_naming_the_id() {
    for data_type in [0, 8, 14, 15, 24] {
        let tensor = TensorProto {
            float_data: vec![1.0],
            ..typed(data_type, &[1])
        };
        match decode_numeric_tensor(&tensor) {
            Err(LowerError::UnknownElementType { data_type: named }) => {
                assert_eq!(named, data_type);
            }
            other => panic!("data_type {data_type}: expected UnknownElementType, got {other:?}"),
        }
    }
}

#[test]
fn raw_data_that_is_not_whole_elements_is_undecodable_not_guessed() {
    let ragged = TensorProto {
        raw_data: Some(&[1, 2, 3]),
        ..typed(11, &[1])
    };
    assert!(matches!(
        decode_numeric_tensor(&ragged),
        Err(LowerError::UndecodableInitializer { data_type: 11, .. })
    ));
    let short = TensorProto {
        raw_data: Some(&[0, 0, 0x80, 0x3f]),
        ..typed(1, &[2])
    };
    assert!(matches!(
        decode_numeric_tensor(&short),
        Err(LowerError::UndecodableInitializer { data_type: 1, .. })
    ));
}
