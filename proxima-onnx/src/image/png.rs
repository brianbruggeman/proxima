//! PNG: 8-bit greyscale (colour type 0) or truecolour (colour type 2), not interlaced.
//!
//! The chunk stream is walked with each CRC-32 checked, the `IDAT` payloads are joined and
//! inflated with `miniz_oxide`'s zlib reader, and the five scanline filters are undone. A bit depth,
//! colour type, interlace method or filter method outside that is refused by name.

use alloc::vec::Vec;

use miniz_oxide::inflate::decompress_to_vec_zlib;

use super::{ImageError, Raster};

const CONTAINER: &str = "png";
const SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];

struct Header {
    width: usize,
    height: usize,
    channels: usize,
}

struct Chunk<'bytes> {
    kind: [u8; 4],
    data: &'bytes [u8],
}

fn malformed(what: &'static str) -> ImageError {
    ImageError::Malformed {
        container: CONTAINER,
        what,
    }
}

fn truncated(what: &'static str) -> ImageError {
    ImageError::Truncated {
        container: CONTAINER,
        what,
    }
}

fn be_u32(bytes: &[u8]) -> Option<u32> {
    <[u8; 4]>::try_from(bytes.get(..4)?)
        .ok()
        .map(u32::from_be_bytes)
}

fn crc32(parts: [&[u8]; 2]) -> u32 {
    let crc = parts
        .iter()
        .flat_map(|part| part.iter())
        .fold(!0u32, |crc, &byte| {
            (0..8).fold(crc ^ u32::from(byte), |bits, _| {
                (bits >> 1) ^ (0xedb8_8320 & 0u32.wrapping_sub(bits & 1))
            })
        });
    !crc
}

fn chunks(encoded: &[u8]) -> Result<Vec<Chunk<'_>>, ImageError> {
    let mut rest = encoded
        .get(SIGNATURE.len()..)
        .ok_or(truncated("the signature"))?;
    let mut found = Vec::new();
    while found
        .last()
        .is_none_or(|chunk: &Chunk<'_>| &chunk.kind != b"IEND")
    {
        let length = be_u32(rest).ok_or(truncated("a chunk header"))? as usize;
        let kind = <[u8; 4]>::try_from(rest.get(4..8).ok_or(truncated("a chunk header"))?)
            .map_err(|_| malformed("chunk type"))?;
        let data = rest.get(8..8 + length).ok_or(truncated("a chunk"))?;
        let stored = rest.get(8 + length..).and_then(be_u32);
        if stored != Some(crc32([&kind, data])) {
            return Err(malformed("chunk checksum"));
        }
        found.push(Chunk { kind, data });
        rest = &rest[12 + length..];
    }
    Ok(found)
}

fn require(field: &'static str, value: u8, accepted: &[u8]) -> Result<(), ImageError> {
    accepted
        .contains(&value)
        .then_some(())
        .ok_or(ImageError::Unsupported {
            container: CONTAINER,
            field,
            value: u64::from(value),
        })
}

fn header(chunk: &Chunk<'_>) -> Result<Header, ImageError> {
    let data = chunk.data;
    let [
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        depth,
        colour,
        compression,
        filter,
        interlace,
    ] = data
    else {
        return Err(truncated("IHDR"));
    };
    require("bit depth", *depth, &[8])?;
    require("colour type", *colour, &[0, 2])?;
    require("compression method", *compression, &[0])?;
    require("filter method", *filter, &[0])?;
    require("interlace method", *interlace, &[0])?;
    Ok(Header {
        width: be_u32(data).ok_or(truncated("IHDR"))? as usize,
        height: data.get(4..).and_then(be_u32).ok_or(truncated("IHDR"))? as usize,
        channels: if *colour == 2 { 3 } else { 1 },
    })
}

fn paeth(left: u8, above: u8, corner: u8) -> u8 {
    let estimate = i16::from(left) + i16::from(above) - i16::from(corner);
    let distance = |value: u8| (estimate - i16::from(value)).abs();
    let (near_left, near_above, near_corner) = (distance(left), distance(above), distance(corner));
    if near_left <= near_above && near_left <= near_corner {
        left
    } else if near_above <= near_corner {
        above
    } else {
        corner
    }
}

fn unfilter_row(kind: u8, row: &mut [u8], above: &[u8], bpp: usize) -> Result<(), ImageError> {
    for position in 0..row.len() {
        let left = if position >= bpp {
            row[position - bpp]
        } else {
            0
        };
        let corner = if position >= bpp {
            above[position - bpp]
        } else {
            0
        };
        let predictor = match kind {
            0 => 0,
            1 => left,
            2 => above[position],
            3 => (left & above[position]) + ((left ^ above[position]) >> 1),
            4 => paeth(left, above[position], corner),
            other => {
                return Err(ImageError::Unsupported {
                    container: CONTAINER,
                    field: "scanline filter",
                    value: u64::from(other),
                });
            }
        };
        row[position] = row[position].wrapping_add(predictor);
    }
    Ok(())
}

fn unfilter(raw: &[u8], layout: &Header) -> Result<Vec<u8>, ImageError> {
    let row_bytes = layout.width * layout.channels;
    let mut previous = alloc::vec![0u8; row_bytes];
    let mut samples = Vec::with_capacity(row_bytes * layout.height);
    for line in raw.chunks_exact(row_bytes + 1) {
        let mut row = line[1..].to_vec();
        unfilter_row(line[0], &mut row, &previous, layout.channels)?;
        samples.extend_from_slice(&row);
        previous = row;
    }
    Ok(samples)
}

/// Decodes an 8-bit greyscale or truecolour PNG to one or three channels, top row first.
pub fn decode(encoded: &[u8]) -> Result<Raster, ImageError> {
    if !encoded.starts_with(&SIGNATURE) {
        return Err(ImageError::UnknownContainer);
    }
    let parts = chunks(encoded)?;
    let first = parts.first().filter(|chunk| &chunk.kind == b"IHDR");
    let layout = header(first.ok_or(malformed("first chunk"))?)?;
    let compressed: Vec<u8> = parts
        .iter()
        .filter(|chunk| &chunk.kind == b"IDAT")
        .flat_map(|chunk| chunk.data.iter().copied())
        .collect();
    let raw = decompress_to_vec_zlib(&compressed).map_err(|_| malformed("zlib stream"))?;
    let expected = layout
        .width
        .checked_mul(layout.channels)
        .and_then(|bytes| bytes.checked_add(1)?.checked_mul(layout.height));
    if expected != Some(raw.len()) {
        return Err(malformed("scanline data length"));
    }
    Ok(Raster {
        height: layout.height,
        width: layout.width,
        channels: layout.channels,
        samples: unfilter(&raw, &layout)?,
    })
}
