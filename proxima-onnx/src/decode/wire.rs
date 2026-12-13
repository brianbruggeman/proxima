//! Wire-level field readers shared by every message decoder in [`super`].

use alloc::vec::Vec;

use proxima_protocols::protobuf_wire::{Field, Fields, ParseError as WireError, decode_varint};

use crate::error::OnnxError;

pub(super) fn wire_name(field: &Field<'_>) -> &'static str {
    match field {
        Field::Varint { .. } => "varint",
        Field::I64 { .. } => "i64",
        Field::Len { .. } => "len",
        Field::I32 { .. } => "i32",
    }
}

pub(super) fn expect_str<'a>(field: Field<'a>) -> Result<&'a str, OnnxError> {
    let field_number = field.field_number();
    match field {
        Field::Len { payload, .. } => {
            core::str::from_utf8(payload).map_err(|_| OnnxError::InvalidUtf8 {
                field: field_number,
            })
        }
        other => Err(OnnxError::WireTypeMismatch {
            field: field_number,
            expected: "len",
            found: wire_name(&other),
        }),
    }
}

pub(super) fn expect_bytes<'a>(field: Field<'a>) -> Result<&'a [u8], OnnxError> {
    let field_number = field.field_number();
    match field {
        Field::Len { payload, .. } => Ok(payload),
        other => Err(OnnxError::WireTypeMismatch {
            field: field_number,
            expected: "len",
            found: wire_name(&other),
        }),
    }
}

pub(super) fn expect_i64(field: Field<'_>) -> Result<i64, OnnxError> {
    let field_number = field.field_number();
    match field {
        Field::Varint { value, .. } => Ok(value as i64),
        other => Err(OnnxError::WireTypeMismatch {
            field: field_number,
            expected: "varint",
            found: wire_name(&other),
        }),
    }
}

pub(super) fn expect_i32(field: Field<'_>) -> Result<i32, OnnxError> {
    let field_number = field.field_number();
    match field {
        Field::Varint { value, .. } => Ok(value as i32),
        other => Err(OnnxError::WireTypeMismatch {
            field: field_number,
            expected: "varint",
            found: wire_name(&other),
        }),
    }
}

macro_rules! packed_varint_pusher {
    ($name:ident, $ty:ty) => {
        pub(super) fn $name(field: Field<'_>, out: &mut Vec<$ty>) -> Result<(), OnnxError> {
            let field_number = field.field_number();
            match field {
                Field::Varint { value, .. } => {
                    out.push(value as $ty);
                    Ok(())
                }
                Field::Len { payload, .. } => {
                    let mut cursor = payload;
                    while !cursor.is_empty() {
                        let (value, used) =
                            decode_varint(cursor).map_err(|source| OnnxError::Wire {
                                field: field_number,
                                source,
                            })?;
                        out.push(value as $ty);
                        cursor = &cursor[used..];
                    }
                    Ok(())
                }
                other => Err(OnnxError::WireTypeMismatch {
                    field: field_number,
                    expected: "varint or len (packed varint)",
                    found: wire_name(&other),
                }),
            }
        }
    };
}

packed_varint_pusher!(push_i64_packed, i64);
packed_varint_pusher!(push_i32_packed, i32);
packed_varint_pusher!(push_u64_packed, u64);

pub(super) fn each_field<'a>(
    buf: &'a [u8],
    mut visit: impl FnMut(Field<'a>) -> Result<(), OnnxError>,
) -> Result<(), OnnxError> {
    for field in Fields::new(buf) {
        let field: Field<'a> =
            field.map_err(|source: WireError| OnnxError::Wire { field: 0, source })?;
        visit(field)?;
    }
    Ok(())
}
