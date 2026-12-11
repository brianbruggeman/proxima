//! Pure byte decoders for `ImageDecoder`, one module per container.
//!
//! Each container decoder takes the encoded bytes and returns a [`Raster`] of 8-bit samples in
//! row-major `[height, width, channels]` order, the layout `np.array(PIL.Image.open(..))` has in
//! `op_image_decoder.py`. A container, colour type, bit depth or compression a decoder does not
//! implement is refused by name through [`ImageError::Unsupported`], never decoded approximately.
//! [`Raster::into_format`] then applies the node's `pixel_format`.

use alloc::string::String;
use alloc::vec::Vec;

pub mod bmp;
pub mod jpeg;
pub mod jpeg2000;
pub mod png;
pub mod pnm;
pub mod tiff;
pub mod webp;

/// The node's `pixel_format` attribute: `RGB` (the default), `BGR` or `Grayscale`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PixelFormat {
    Rgb,
    Bgr,
    Grayscale,
}

/// Why encoded bytes did not become a raster.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ImageError {
    #[error(
        "the encoded bytes start with no container this decoder implements (BMP, PNG, TIFF, JPEG, JPEG 2000, PNM, WebP)"
    )]
    UnknownContainer,
    #[error("{container} {field} {value} is not implemented")]
    Unsupported {
        container: &'static str,
        field: &'static str,
        value: u64,
    },
    #[error("{container} data ends before {what}")]
    Truncated {
        container: &'static str,
        what: &'static str,
    },
    #[error("{container} {what} is malformed")]
    Malformed {
        container: &'static str,
        what: &'static str,
    },
    #[error("pixel_format {0:?} is not one of RGB, BGR, Grayscale")]
    PixelFormat(String),
    #[error("pixel_format {format:?} needs 3 channels and the decoded image has {channels}")]
    ChannelCount {
        format: PixelFormat,
        channels: usize,
    },
}

/// Decoded 8-bit samples, `height * width * channels` of them, rows top to bottom.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Raster {
    pub height: usize,
    pub width: usize,
    pub channels: usize,
    pub samples: Vec<u8>,
}

impl PixelFormat {
    /// Reads the attribute's bytes; an absent attribute is `RGB`, as in the reference.
    pub fn parse(attribute: Option<&[u8]>) -> Result<Self, ImageError> {
        match attribute {
            None | Some(b"RGB") => Ok(Self::Rgb),
            Some(b"BGR") => Ok(Self::Bgr),
            Some(b"Grayscale") => Ok(Self::Grayscale),
            Some(other) => Err(ImageError::PixelFormat(
                String::from_utf8_lossy(other).into_owned(),
            )),
        }
    }
}

impl Raster {
    /// The raster as `format` lays it out: RGB unchanged, BGR with the channel axis reversed,
    /// Grayscale as Pillow's `convert("L")` (ITU-R 601-2 luma in 16-bit fixed point) with a
    /// trailing axis of 1.
    pub fn into_format(self, format: PixelFormat) -> Result<Self, ImageError> {
        match (format, self.channels) {
            (PixelFormat::Grayscale, 1) | (PixelFormat::Rgb, 3) => Ok(self),
            (PixelFormat::Bgr, 3) => Ok(self.map_pixels(3, |pixel| [pixel[2], pixel[1], pixel[0]])),
            (PixelFormat::Grayscale, 3) => Ok(self.map_pixels(1, |pixel| [luma(pixel)])),
            (format, channels) => Err(ImageError::ChannelCount { format, channels }),
        }
    }

    fn map_pixels<const OUT: usize>(
        self,
        channels: usize,
        convert: impl Fn(&[u8]) -> [u8; OUT],
    ) -> Self {
        let samples = self
            .samples
            .chunks_exact(self.channels)
            .flat_map(convert)
            .collect();
        Self {
            channels,
            samples,
            ..self
        }
    }
}

fn luma(pixel: &[u8]) -> u8 {
    let weighted =
        u32::from(pixel[0]) * 19595 + u32::from(pixel[1]) * 38470 + u32::from(pixel[2]) * 7471;
    ((weighted + 0x8000) >> 16) as u8
}

/// Decodes `encoded` by its magic bytes into a raster with the container's own channel count.
pub fn decode(encoded: &[u8]) -> Result<Raster, ImageError> {
    match encoded {
        [b'B', b'M', ..] => bmp::decode(encoded),
        [0x89, b'P', b'N', b'G', ..] => png::decode(encoded),
        [b'I', b'I', 42, 0, ..] | [b'M', b'M', 0, 42, ..] => tiff::decode(encoded),
        [0xff, 0xd8, 0xff, ..] => jpeg::decode(encoded),
        [0x00, 0x00, 0x00, 0x0c, b'j', b'P', b' ', b' ', ..] => jpeg2000::decode(encoded),
        [
            b'R',
            b'I',
            b'F',
            b'F',
            _,
            _,
            _,
            _,
            b'W',
            b'E',
            b'B',
            b'P',
            ..,
        ] => webp::decode(encoded),
        [b'P', ..] => pnm::decode(encoded),
        _ => Err(ImageError::UnknownContainer),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grayscale_of_pure_white_is_white() {
        let raster = Raster {
            height: 1,
            width: 1,
            channels: 3,
            samples: alloc::vec![255, 255, 255],
        };
        let gray = raster
            .into_format(PixelFormat::Grayscale)
            .expect("rgb to l");
        assert_eq!(gray.samples, [255]);
    }

    #[test]
    fn bgr_reverses_the_channel_axis() {
        let raster = Raster {
            height: 1,
            width: 1,
            channels: 3,
            samples: alloc::vec![1, 2, 3],
        };
        let bgr = raster.into_format(PixelFormat::Bgr).expect("rgb to bgr");
        assert_eq!(bgr.samples, [3, 2, 1]);
    }

    #[test]
    fn unknown_pixel_format_is_refused_by_name() {
        let error = PixelFormat::parse(Some(b"YUV")).expect_err("YUV is not a pixel format");
        assert_eq!(error, ImageError::PixelFormat("YUV".into()));
    }

    #[test]
    fn unknown_magic_is_refused() {
        assert_eq!(decode(b"GIF89a"), Err(ImageError::UnknownContainer));
        assert_eq!(decode(b""), Err(ImageError::UnknownContainer));
    }
}
