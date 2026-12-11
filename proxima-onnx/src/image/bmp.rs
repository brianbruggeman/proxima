//! Windows BMP: a `BITMAPINFOHEADER` (40 bytes), 24 bits per pixel, uncompressed.
//!
//! Pixels are stored blue, green, red, each row padded to four bytes, rows bottom to top unless
//! the header height is negative. Any other header size, bit count or compression is refused by
//! name.

use alloc::vec::Vec;

use super::{ImageError, Raster};

const CONTAINER: &str = "bmp";
const FILE_HEADER: usize = 14;
const INFO_HEADER: u32 = 40;
const CHANNELS: usize = 3;

struct Header {
    data_offset: usize,
    width: usize,
    height: usize,
    top_down: bool,
}

fn le_u32(bytes: &[u8], offset: usize) -> Result<u32, ImageError> {
    bytes
        .get(offset..offset + 4)
        .and_then(|field| <[u8; 4]>::try_from(field).ok())
        .map(u32::from_le_bytes)
        .ok_or(ImageError::Truncated {
            container: CONTAINER,
            what: "the header",
        })
}

fn le_u16(bytes: &[u8], offset: usize) -> Result<u16, ImageError> {
    bytes
        .get(offset..offset + 2)
        .and_then(|field| <[u8; 2]>::try_from(field).ok())
        .map(u16::from_le_bytes)
        .ok_or(ImageError::Truncated {
            container: CONTAINER,
            what: "the header",
        })
}

fn require(field: &'static str, value: u64, accepted: u64) -> Result<(), ImageError> {
    (value == accepted)
        .then_some(())
        .ok_or(ImageError::Unsupported {
            container: CONTAINER,
            field,
            value,
        })
}

fn header(encoded: &[u8]) -> Result<Header, ImageError> {
    require(
        "info header size",
        le_u32(encoded, 14)?.into(),
        INFO_HEADER.into(),
    )?;
    require("bit count", le_u16(encoded, 28)?.into(), 24)?;
    require("compression", le_u32(encoded, 30)?.into(), 0)?;
    let signed_height = le_u32(encoded, 22)? as i32;
    Ok(Header {
        data_offset: le_u32(encoded, 10)? as usize,
        width: le_u32(encoded, 18)? as usize,
        height: signed_height.unsigned_abs() as usize,
        top_down: signed_height < 0,
    })
}

fn row_stride(width: usize) -> Result<usize, ImageError> {
    width
        .checked_mul(CHANNELS)
        .and_then(|bytes| bytes.checked_add(3))
        .map(|bytes| bytes & !3)
        .ok_or(ImageError::Malformed {
            container: CONTAINER,
            what: "width",
        })
}

/// Decodes a 24-bit uncompressed BMP to three RGB channels, top row first.
pub fn decode(encoded: &[u8]) -> Result<Raster, ImageError> {
    if encoded.len() < FILE_HEADER + INFO_HEADER as usize {
        return Err(ImageError::Truncated {
            container: CONTAINER,
            what: "the header",
        });
    }
    let layout = header(encoded)?;
    let stride = row_stride(layout.width)?;
    let truncated = ImageError::Truncated {
        container: CONTAINER,
        what: "the pixels",
    };
    let pixels = layout
        .height
        .checked_mul(stride)
        .and_then(|size| encoded.get(layout.data_offset..layout.data_offset.checked_add(size)?))
        .ok_or(truncated)?;
    let rows = pixels.chunks_exact(stride.max(1));
    let ordered: Vec<&[u8]> = if layout.top_down {
        rows.collect()
    } else {
        rows.rev().collect()
    };
    let samples = ordered
        .into_iter()
        .flat_map(|row| row[..layout.width * CHANNELS].as_chunks::<3>().0.iter())
        .flat_map(|pixel| [pixel[2], pixel[1], pixel[0]])
        .collect();
    Ok(Raster {
        height: layout.height,
        width: layout.width,
        channels: CHANNELS,
        samples,
    })
}
