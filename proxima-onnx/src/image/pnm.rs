//! Binary PNM (`P5` greyscale, `P6` RGB) with a maxval of 255.
//!
//! The header is the magic, then width, height and maxval as ASCII decimals separated by
//! whitespace (a `#` starts a comment to the end of the line), then exactly one whitespace byte and
//! the raw samples. The ASCII variants and a maxval above 255 are refused by name.

use alloc::vec::Vec;

use super::{ImageError, Raster};

const CONTAINER: &str = "pnm";

struct Cursor<'bytes> {
    bytes: &'bytes [u8],
    position: usize,
}

impl Cursor<'_> {
    fn skip_blanks(&mut self) {
        while let Some(&byte) = self.bytes.get(self.position) {
            match byte {
                b'#' => self.skip_comment(),
                byte if byte.is_ascii_whitespace() => self.position += 1,
                _ => return,
            }
        }
    }

    fn skip_comment(&mut self) {
        while self
            .bytes
            .get(self.position)
            .is_some_and(|&byte| byte != b'\n')
        {
            self.position += 1;
        }
    }

    fn number(&mut self) -> Result<usize, ImageError> {
        self.skip_blanks();
        let start = self.position;
        while self
            .bytes
            .get(self.position)
            .is_some_and(u8::is_ascii_digit)
        {
            self.position += 1;
        }
        let digits = &self.bytes[start..self.position];
        digits
            .iter()
            .try_fold(0usize, |value, &digit| {
                value
                    .checked_mul(10)?
                    .checked_add(usize::from(digit - b'0'))
            })
            .filter(|_| !digits.is_empty())
            .ok_or(ImageError::Malformed {
                container: CONTAINER,
                what: "header number",
            })
    }
}

fn channels_of(magic: &[u8]) -> Result<usize, ImageError> {
    match magic {
        b"P5" => Ok(1),
        b"P6" => Ok(3),
        [b'P', digit, ..] => Err(ImageError::Unsupported {
            container: CONTAINER,
            field: "magic P",
            value: u64::from(digit.wrapping_sub(b'0')),
        }),
        _ => Err(ImageError::UnknownContainer),
    }
}

/// Decodes a binary PNM; `P5` gives one channel and `P6` three.
pub fn decode(encoded: &[u8]) -> Result<Raster, ImageError> {
    let magic = encoded.get(..2).ok_or(ImageError::Truncated {
        container: CONTAINER,
        what: "the magic",
    })?;
    let channels = channels_of(magic)?;
    let mut cursor = Cursor {
        bytes: encoded,
        position: 2,
    };
    let width = cursor.number()?;
    let height = cursor.number()?;
    let maxval = cursor.number()?;
    if maxval != 255 {
        return Err(ImageError::Unsupported {
            container: CONTAINER,
            field: "maxval",
            value: maxval as u64,
        });
    }
    let start = cursor.position + 1;
    let count = width
        .checked_mul(height)
        .and_then(|pixels| pixels.checked_mul(channels))
        .ok_or(ImageError::Malformed {
            container: CONTAINER,
            what: "dimensions",
        })?;
    let samples: Vec<u8> = encoded
        .get(start..start.saturating_add(count))
        .ok_or(ImageError::Truncated {
            container: CONTAINER,
            what: "the samples",
        })?
        .to_vec();
    Ok(Raster {
        height,
        width,
        channels,
        samples,
    })
}
