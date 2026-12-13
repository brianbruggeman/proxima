//! Sequence, map and optional value decoders (`onnx-data.proto`).

use alloc::boxed::Box;

use crate::error::OnnxError;
use crate::messages::{MapProto, OptionalProto, SequenceProto};

use super::decode_tensor;
use super::wire::{each_field, expect_bytes, expect_i32, expect_str, push_i64_packed};

/// Decodes a bare `SequenceProto` (`onnx-data.proto`), the form of a
/// sequence-typed node-test `.pb`.
///
/// # Errors
///
/// Any [`OnnxError`] for malformed wire content.
pub fn decode_sequence(buf: &[u8]) -> Result<SequenceProto<'_>, OnnxError> {
    let mut out = SequenceProto::default();
    each_field(buf, |field| {
        match field.field_number() {
            1 => out.name = expect_str(field)?,
            2 => out.elem_type = expect_i32(field)?,
            3 => out.tensor_values.push(decode_tensor(expect_bytes(field)?)?),
            5 => out
                .sequence_values
                .push(decode_sequence(expect_bytes(field)?)?),
            6 => out.map_values.push(decode_map(expect_bytes(field)?)?),
            7 => out
                .optional_values
                .push(decode_optional(expect_bytes(field)?)?),
            _ => {}
        }
        Ok(())
    })?;
    Ok(out)
}

/// Decodes a bare `MapProto` (`onnx-data.proto3:83`), the form of a map-typed
/// node-test `.pb` and the element of `SequenceProto.map_values`.
///
/// # Errors
///
/// Any [`OnnxError`] for malformed wire content.
pub fn decode_map(buf: &[u8]) -> Result<MapProto<'_>, OnnxError> {
    let mut out = MapProto::default();
    each_field(buf, |field| {
        match field.field_number() {
            1 => out.name = expect_str(field)?,
            2 => out.key_type = expect_i32(field)?,
            3 => push_i64_packed(field, &mut out.keys)?,
            4 => out.string_keys.push(expect_bytes(field)?),
            5 => out.values = decode_sequence(expect_bytes(field)?)?,
            _ => {}
        }
        Ok(())
    })?;
    Ok(out)
}

/// Decodes a bare `OptionalProto` (`onnx-data.proto`), the form of an
/// optional-typed node-test `.pb`.
///
/// # Errors
///
/// Any [`OnnxError`] for malformed wire content.
pub fn decode_optional(buf: &[u8]) -> Result<OptionalProto<'_>, OnnxError> {
    let mut out = OptionalProto::default();
    each_field(buf, |field| {
        match field.field_number() {
            1 => out.name = expect_str(field)?,
            2 => out.elem_type = expect_i32(field)?,
            3 => out.tensor_value = Some(decode_tensor(expect_bytes(field)?)?),
            5 => {
                out.sequence_value = Some(Box::new(decode_sequence(expect_bytes(field)?)?));
            }
            7 => {
                out.optional_value = Some(Box::new(decode_optional(expect_bytes(field)?)?));
            }
            _ => {}
        }
        Ok(())
    })?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;

    const TENSOR_X: [u8; 7] = [0x08, 0x01, 0x10, 0x07, 0x42, 0x01, b'x'];
    const SEQUENCE_OF_TWO: [u8; 23] = [
        0x0a, 0x01, b's', 0x10, 0x01, 0x1a, 0x07, 0x08, 0x01, 0x10, 0x07, 0x42, 0x01, b'x', 0x1a,
        0x07, 0x08, 0x01, 0x10, 0x07, 0x42, 0x01, b'x',
    ];
    const OPTIONAL_ABSENT: [u8; 3] = [0x0a, 0x01, b'o'];
    const OPTIONAL_TENSOR: [u8; 14] = [
        0x0a, 0x01, b'o', 0x10, 0x01, 0x1a, 0x07, 0x08, 0x01, 0x10, 0x07, 0x42, 0x01, b'x',
    ];

    #[test]
    fn sequence_proto_reads_each_tensor_value() {
        let decoded = decode_sequence(&SEQUENCE_OF_TWO).expect("sequence decodes");
        let tensor = decode_tensor(&TENSOR_X).expect("tensor decodes");
        assert_eq!(decoded.name, "s");
        assert_eq!(decoded.elem_type, 1);
        assert_eq!(decoded.tensor_values, vec![tensor.clone(), tensor]);
        assert_ne!(decoded.tensor_values.len(), 3);
    }

    #[test]
    fn optional_proto_distinguishes_absent_from_present() {
        let absent = decode_optional(&OPTIONAL_ABSENT).expect("absent optional decodes");
        let present = decode_optional(&OPTIONAL_TENSOR).expect("present optional decodes");
        assert_eq!(absent.tensor_value, None);
        assert_eq!(absent.elem_type, 0);
        assert_eq!(present.elem_type, 1);
        assert_ne!(absent, present);
        assert_eq!(present.tensor_value.map(|tensor| tensor.name), Some("x"));
    }
}
