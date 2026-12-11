//! TIFF: 8-bit RGB, chunky, uncompressed, read from the first image file directory.
//!
//! Each 12-byte directory entry is `tag, type, count, value-or-offset` in the file's byte order. The
//! strips named by `StripOffsets` and `StripByteCounts` are joined top to bottom. A compression,
//! photometric interpretation, bit depth, sample count, planar configuration or predictor outside
//! that is refused by tag and value.

use alloc::vec::Vec;

use super::{ImageError, Raster};

const CONTAINER: &str = "tiff";
const CHANNELS: usize = 3;
const SHORT: u16 = 3;
const LONG: u16 = 4;

const WIDTH: u16 = 0x100;
const LENGTH: u16 = 0x101;
const BITS_PER_SAMPLE: u16 = 0x102;
const COMPRESSION: u16 = 0x103;
const PHOTOMETRIC: u16 = 0x106;
const STRIP_OFFSETS: u16 = 0x111;
const SAMPLES_PER_PIXEL: u16 = 0x115;
const STRIP_BYTE_COUNTS: u16 = 0x117;
const PLANAR_CONFIGURATION: u16 = 0x11c;
const PREDICTOR: u16 = 0x13d;

#[derive(Clone, Copy)]
struct Order {
    little: bool,
}

struct Entry {
    tag: u16,
    kind: u16,
    count: usize,
    field: usize,
}

struct Directory<'bytes> {
    encoded: &'bytes [u8],
    order: Order,
    entries: Vec<Entry>,
}

fn truncated(what: &'static str) -> ImageError {
    ImageError::Truncated {
        container: CONTAINER,
        what,
    }
}

fn malformed(what: &'static str) -> ImageError {
    ImageError::Malformed {
        container: CONTAINER,
        what,
    }
}

impl Order {
    fn u16_at(self, encoded: &[u8], offset: usize) -> Result<u16, ImageError> {
        let field = encoded
            .get(offset..offset + 2)
            .ok_or(truncated("a directory"))?;
        let bytes = <[u8; 2]>::try_from(field).map_err(|_| truncated("a directory"))?;
        Ok(if self.little {
            u16::from_le_bytes(bytes)
        } else {
            u16::from_be_bytes(bytes)
        })
    }

    fn u32_at(self, encoded: &[u8], offset: usize) -> Result<u32, ImageError> {
        let field = encoded
            .get(offset..offset + 4)
            .ok_or(truncated("a directory"))?;
        let bytes = <[u8; 4]>::try_from(field).map_err(|_| truncated("a directory"))?;
        Ok(if self.little {
            u32::from_le_bytes(bytes)
        } else {
            u32::from_be_bytes(bytes)
        })
    }
}

impl<'bytes> Directory<'bytes> {
    fn read(encoded: &'bytes [u8]) -> Result<Self, ImageError> {
        let order = Order {
            little: encoded.starts_with(b"II"),
        };
        let first = order.u32_at(encoded, 4)? as usize;
        let count = usize::from(order.u16_at(encoded, first)?);
        let entries = (0..count)
            .map(|index| {
                let entry_start = first + 2 + index * 12;
                Ok(Entry {
                    tag: order.u16_at(encoded, entry_start)?,
                    kind: order.u16_at(encoded, entry_start + 2)?,
                    count: order.u32_at(encoded, entry_start + 4)? as usize,
                    field: entry_start + 8,
                })
            })
            .collect::<Result<_, ImageError>>()?;
        Ok(Self {
            encoded,
            order,
            entries,
        })
    }

    fn values(&self, tag: u16) -> Result<Option<Vec<u32>>, ImageError> {
        let Some(entry) = self.entries.iter().find(|entry| entry.tag == tag) else {
            return Ok(None);
        };
        let width = match entry.kind {
            SHORT => 2,
            LONG => 4,
            _ => return Err(malformed("entry type")),
        };
        let total = entry
            .count
            .checked_mul(width)
            .ok_or(malformed("entry count"))?;
        let start = if total <= 4 {
            entry.field
        } else {
            self.order.u32_at(self.encoded, entry.field)? as usize
        };
        (0..entry.count)
            .map(|index| match width {
                2 => self
                    .order
                    .u16_at(self.encoded, start + index * 2)
                    .map(u32::from),
                _ => self.order.u32_at(self.encoded, start + index * 4),
            })
            .collect::<Result<Vec<_>, _>>()
            .map(Some)
    }

    fn scalar(&self, tag: u16, name: &'static str) -> Result<Option<u32>, ImageError> {
        match self.values(tag)?.as_deref() {
            None => Ok(None),
            Some([value]) => Ok(Some(*value)),
            Some(_) => Err(malformed(name)),
        }
    }

    fn required(&self, tag: u16, name: &'static str) -> Result<u32, ImageError> {
        self.scalar(tag, name)?.ok_or(malformed(name))
    }
}

fn require(field: &'static str, value: u32, accepted: u32) -> Result<(), ImageError> {
    (value == accepted)
        .then_some(())
        .ok_or(ImageError::Unsupported {
            container: CONTAINER,
            field,
            value: u64::from(value),
        })
}

fn check_layout(directory: &Directory<'_>) -> Result<(), ImageError> {
    require(
        "compression",
        directory.scalar(COMPRESSION, "compression")?.unwrap_or(1),
        1,
    )?;
    require(
        "photometric interpretation",
        directory.required(PHOTOMETRIC, "photometric")?,
        2,
    )?;
    require(
        "samples per pixel",
        directory.required(SAMPLES_PER_PIXEL, "samples per pixel")?,
        CHANNELS as u32,
    )?;
    let planar = directory.scalar(PLANAR_CONFIGURATION, "planar")?;
    require("planar configuration", planar.unwrap_or(1), 1)?;
    require(
        "predictor",
        directory.scalar(PREDICTOR, "predictor")?.unwrap_or(1),
        1,
    )?;
    let depths = directory
        .values(BITS_PER_SAMPLE)?
        .ok_or(malformed("bits per sample"))?;
    depths
        .iter()
        .try_for_each(|depth| require("bits per sample", *depth, 8))
}

fn strips(directory: &Directory<'_>) -> Result<Vec<u8>, ImageError> {
    let offsets = directory
        .values(STRIP_OFFSETS)?
        .ok_or(malformed("strip offsets"))?;
    let counts = directory
        .values(STRIP_BYTE_COUNTS)?
        .ok_or(malformed("strip byte counts"))?;
    if offsets.len() != counts.len() {
        return Err(malformed("strip count"));
    }
    let mut samples = Vec::new();
    for (offset, count) in offsets.iter().zip(&counts) {
        let start = *offset as usize;
        let end = start + *count as usize;
        samples.extend_from_slice(
            directory
                .encoded
                .get(start..end)
                .ok_or(truncated("a strip"))?,
        );
    }
    Ok(samples)
}

/// Decodes an 8-bit RGB uncompressed chunky TIFF to three channels, top row first.
pub fn decode(encoded: &[u8]) -> Result<Raster, ImageError> {
    let directory = Directory::read(encoded)?;
    check_layout(&directory)?;
    let width = directory.required(WIDTH, "width")? as usize;
    let height = directory.required(LENGTH, "length")? as usize;
    let samples = strips(&directory)?;
    if width
        .checked_mul(height)
        .and_then(|pixels| pixels.checked_mul(CHANNELS))
        != Some(samples.len())
    {
        return Err(malformed("strip data length"));
    }
    Ok(Raster {
        height,
        width,
        channels: CHANNELS,
        samples,
    })
}
