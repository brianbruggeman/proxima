//! `TypeProto`, shape and `ValueInfoProto` decoders.

use alloc::boxed::Box;

use crate::error::OnnxError;
use crate::messages::{
    Dimension, DimensionValue, OperatorSetIdProto, TensorShapeProto, TypeProto, TypeProtoMap,
    TypeProtoTensor, TypeValue, ValueInfoProto,
};

use super::wire::{each_field, expect_bytes, expect_i32, expect_i64, expect_str};

pub(super) fn decode_operator_set_id(buf: &[u8]) -> Result<OperatorSetIdProto<'_>, OnnxError> {
    let mut out = OperatorSetIdProto {
        domain: "",
        version: 0,
    };
    each_field(buf, |field| {
        match field.field_number() {
            1 => out.domain = expect_str(field)?,
            2 => out.version = expect_i64(field)?,
            _ => {}
        }
        Ok(())
    })?;
    Ok(out)
}

fn decode_dimension(buf: &[u8]) -> Result<Dimension<'_>, OnnxError> {
    let mut out = Dimension::default();
    each_field(buf, |field| {
        match field.field_number() {
            1 => out.value = Some(DimensionValue::Value(expect_i64(field)?)),
            2 => out.value = Some(DimensionValue::Param(expect_str(field)?)),
            3 => out.denotation = expect_str(field)?,
            _ => {}
        }
        Ok(())
    })?;
    Ok(out)
}

fn decode_tensor_shape(buf: &[u8]) -> Result<TensorShapeProto<'_>, OnnxError> {
    let mut out = TensorShapeProto::default();
    each_field(buf, |field| {
        if field.field_number() == 1 {
            out.dim.push(decode_dimension(expect_bytes(field)?)?);
        }
        Ok(())
    })?;
    Ok(out)
}

fn decode_type_proto_tensor(buf: &[u8]) -> Result<TypeProtoTensor<'_>, OnnxError> {
    let mut out = TypeProtoTensor::default();
    each_field(buf, |field| {
        match field.field_number() {
            1 => out.elem_type = expect_i32(field)?,
            2 => out.shape = Some(decode_tensor_shape(expect_bytes(field)?)?),
            _ => {}
        }
        Ok(())
    })?;
    Ok(out)
}

fn decode_type_proto_map(buf: &[u8]) -> Result<TypeProtoMap<'_>, OnnxError> {
    let mut out = TypeProtoMap::default();
    each_field(buf, |field| {
        match field.field_number() {
            1 => out.key_type = expect_i32(field)?,
            2 => out.value_type = Some(Box::new(decode_type_proto(expect_bytes(field)?)?)),
            _ => {}
        }
        Ok(())
    })?;
    Ok(out)
}

/// `TypeProto.Sequence` and `TypeProto.Optional` (`onnx.proto3:865-868`,
/// `882-886`): a wrapper whose field 1 is the element `TypeProto`.
fn decode_type_wrapper(buf: &[u8]) -> Result<TypeProto<'_>, OnnxError> {
    let mut element = TypeProto::default();
    each_field(buf, |field| {
        if field.field_number() == 1 {
            element = decode_type_proto(expect_bytes(field)?)?;
        }
        Ok(())
    })?;
    Ok(element)
}

pub(super) fn decode_type_proto(buf: &[u8]) -> Result<TypeProto<'_>, OnnxError> {
    let mut out = TypeProto::default();
    each_field(buf, |field| {
        match field.field_number() {
            1 => {
                out.value = Some(TypeValue::Tensor(decode_type_proto_tensor(expect_bytes(
                    field,
                )?)?))
            }
            4 => {
                out.value = Some(TypeValue::Sequence(Box::new(decode_type_wrapper(
                    expect_bytes(field)?,
                )?)))
            }
            5 => out.value = Some(TypeValue::Map(decode_type_proto_map(expect_bytes(field)?)?)),
            9 => {
                out.value = Some(TypeValue::Optional(Box::new(decode_type_wrapper(
                    expect_bytes(field)?,
                )?)))
            }
            8 => {
                out.value = Some(TypeValue::SparseTensor(decode_type_proto_tensor(
                    expect_bytes(field)?,
                )?))
            }
            6 => out.denotation = expect_str(field)?,
            _ => {}
        }
        Ok(())
    })?;
    Ok(out)
}

pub(super) fn decode_value_info(buf: &[u8]) -> Result<ValueInfoProto<'_>, OnnxError> {
    let mut out = ValueInfoProto::default();
    each_field(buf, |field| {
        match field.field_number() {
            1 => out.name = expect_str(field)?,
            2 => out.r#type = Some(decode_type_proto(expect_bytes(field)?)?),
            3 => out.doc_string = expect_str(field)?,
            _ => {}
        }
        Ok(())
    })?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const ELEMENT_TENSOR: [u8; 4] = [0x0a, 0x02, 0x08, 0x01];
    const SEQUENCE_OF_TENSOR: [u8; 8] = [0x22, 0x06, 0x0a, 0x04, 0x0a, 0x02, 0x08, 0x01];
    const OPTIONAL_OF_SEQUENCE: [u8; 12] = [
        0x4a, 0x0a, 0x0a, 0x08, 0x22, 0x06, 0x0a, 0x04, 0x0a, 0x02, 0x08, 0x01,
    ];
    const NESTED_SEQUENCE: [u8; 12] = [
        0x22, 0x0a, 0x0a, 0x08, 0x22, 0x06, 0x0a, 0x04, 0x0a, 0x02, 0x08, 0x01,
    ];

    fn tensor_type() -> TypeProto<'static> {
        decode_type_proto(&ELEMENT_TENSOR).expect("tensor type decodes")
    }

    fn sequence_of(element: TypeProto<'static>) -> TypeProto<'static> {
        TypeProto {
            value: Some(TypeValue::Sequence(Box::new(element))),
            denotation: "",
        }
    }

    #[test]
    fn sequence_of_tensor_decodes_to_its_element() {
        let decoded = decode_type_proto(&SEQUENCE_OF_TENSOR).expect("sequence type decodes");
        assert_eq!(decoded, sequence_of(tensor_type()));
    }

    #[test]
    fn sequence_of_tensor_control_with_wrong_element_differs() {
        let decoded = decode_type_proto(&SEQUENCE_OF_TENSOR).expect("sequence type decodes");
        assert_ne!(decoded, sequence_of(TypeProto::default()));
    }

    #[test]
    fn optional_of_sequence_decodes_to_nested_wrappers() {
        let decoded = decode_type_proto(&OPTIONAL_OF_SEQUENCE).expect("optional type decodes");
        let expected = TypeProto {
            value: Some(TypeValue::Optional(Box::new(sequence_of(tensor_type())))),
            denotation: "",
        };
        assert_eq!(decoded, expected);
        assert_ne!(decoded, sequence_of(tensor_type()));
    }

    #[test]
    fn nested_sequence_keeps_the_inner_sequence() {
        let decoded = decode_type_proto(&NESTED_SEQUENCE).expect("nested sequence decodes");
        let expected = sequence_of(sequence_of(tensor_type()));
        assert_eq!(decoded, expected);
        assert_ne!(decoded, sequence_of(tensor_type()));
    }
}
