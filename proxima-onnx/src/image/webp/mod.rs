//! Lossy WebP (a `VP8 ` key frame in a simple RIFF container), decoded the way Pillow drives
//! libwebp: `WebPAnimDecoderNew` with `MODE_RGBA`, no threads, fancy upsampling, no dithering and
//! the in-loop filter the header selects.
//!
//! Pillow opens every WebP through the animation decoder (`pillow_WebPImagePlugin.py:76-89`,
//! `pillow__webp.c:436`). `demux_anim_decode.c:450` blends only when `iter.frame_num > 1`, so the
//! first frame of a file with no alpha is the decoded canvas and its alpha bytes are all 255; the
//! raster keeps the three colour channels (Pillow reports `RGBX` for that case).
//!
//! Each stage is a port of the C its module names:
//!
//! - `header`: `VP8GetHeaders` (`dec_vp8_dec.c:290`), `quant`: `VP8ParseQuant`
//!   (`dec_quant_dec.c:50`), `bool_decoder`: the boolean decoder (`utils_bit_reader_utils.c`,
//!   `utils_bit_reader_inl_utils.h`), `coeff_default`, `coeff_update` and `bmode_proba`: the
//!   probability tables of `dec_tree_dec.c`.
//! - `modes`: `ParseIntraMode` (`dec_tree_dec.c:333`). libwebp's `is_i4x4` is the field
//!   `predicts_luma_per_subblock` (owner ruling 2026-12-11): the macroblock carries one luma mode
//!   per 4x4 subblock instead of one for the whole 16x16.
//! - `residual`: `ParseResiduals` and `GetCoeffs` (`dec_vp8_dec.c:540`).
//! - `transform`: `TransformOne`, `TransformDC`, `TransformAC3`, `TransformWHT` (`dsp_dec.c:47-175`).
//! - `predict`: the intra predictors (`dsp_dec.c:182-488`).
//! - `reconstruct`: `ReconstructRow` (`dec_frame_dec.c:85`).
//! - `loop_filter`: `PrecomputeFilterStrengths`, `DoFilter` and the simple and normal filters
//!   (`dec_frame_dec.c:220-300`, `dsp_dec.c:495-703`).
//! - `upsample`: `UPSAMPLE_FUNC` (`dsp_upsampling.c:41`) and `VP8YuvToRgb` (`dsp_yuv.h:72-95`).
//!
//! libwebp reconstructs and filters a macroblock row at a time and delays output; the filter reads
//! only reconstructed-but-unfiltered neighbours through the top-sample cache, so reconstructing the
//! whole frame first and then filtering macroblocks in raster order yields the same bytes.
//!
//! A chunk other than `VP8 ` (`VP8X`, `VP8L`, `ALPH`, animation), a non-key frame, a nonzero
//! version and a hidden frame are refused by field and value.

mod bmode_proba;
mod bool_decoder;
mod coeff_default;
mod coeff_update;
mod edge_filter;
mod header;
mod loop_filter;
mod modes;
mod predict;
mod quant;
mod reconstruct;
mod residual;
mod transform;
mod upsample;

use self::header::parse_headers;
use self::loop_filter::filter_frame;
use self::reconstruct::decode_frame;
use self::upsample::planes_to_raster;
use super::{ImageError, Raster};

const CONTAINER: &str = "webp";
const RIFF_HEADER_LEN: usize = 20;
const VP8_CHUNK: [u8; 4] = *b"VP8 ";

fn refuse(field: &'static str, value: u64, expected: u64) -> Result<(), ImageError> {
    if value == expected {
        return Ok(());
    }
    Err(ImageError::Unsupported {
        container: CONTAINER,
        field,
        value,
    })
}

fn little_endian(bytes: &[u8]) -> u32 {
    bytes
        .iter()
        .rev()
        .fold(0, |value, &byte| (value << 8) | u32::from(byte))
}

fn vp8_payload(encoded: &[u8]) -> Result<&[u8], ImageError> {
    let head = encoded
        .get(..RIFF_HEADER_LEN)
        .ok_or(ImageError::Truncated {
            container: CONTAINER,
            what: "the RIFF header",
        })?;
    if head[..4] != *b"RIFF" || head[8..12] != *b"WEBP" {
        return Err(ImageError::Malformed {
            container: CONTAINER,
            what: "RIFF signature",
        });
    }
    refuse(
        "chunk type",
        u64::from(little_endian(&head[12..16])),
        u64::from(little_endian(&VP8_CHUNK)),
    )?;
    let size = little_endian(&head[16..20]) as usize;
    encoded
        .get(RIFF_HEADER_LEN..RIFF_HEADER_LEN + size)
        .ok_or(ImageError::Truncated {
            container: CONTAINER,
            what: "the VP8 chunk",
        })
}

/// Decodes a lossy WebP key frame to three 8-bit channels, top row first.
pub fn decode(encoded: &[u8]) -> Result<Raster, ImageError> {
    let payload = vp8_payload(encoded)?;
    let parsed = parse_headers(payload)?;
    let filter = parsed.header.filter.kind();
    let mut frame = decode_frame(parsed)?;
    filter_frame(&mut frame, filter);
    Ok(planes_to_raster(&frame.planes, frame.width, frame.height))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_chunk_other_than_the_lossy_frame_is_refused_by_its_four_character_code() {
        let mut bytes = b"RIFF\x1c\x00\x00\x00WEBPVP8L\x10\x00\x00\x00".to_vec();
        bytes.extend_from_slice(&[0; 16]);
        let error = decode(&bytes).expect_err("a lossless chunk is not decoded");
        assert_eq!(
            error,
            ImageError::Unsupported {
                container: CONTAINER,
                field: "chunk type",
                value: u64::from(little_endian(b"VP8L")),
            }
        );
    }

    #[test]
    fn a_missing_riff_signature_is_malformed() {
        let mut bytes = b"RIFX\x1c\x00\x00\x00WEBPVP8 \x10\x00\x00\x00".to_vec();
        bytes.extend_from_slice(&[0; 16]);
        assert_eq!(
            decode(&bytes),
            Err(ImageError::Malformed {
                container: CONTAINER,
                what: "RIFF signature",
            })
        );
    }

    #[test]
    fn a_chunk_longer_than_the_file_is_truncated() {
        let bytes = b"RIFF\x1c\x00\x00\x00WEBPVP8 \x10\x00\x00\x00".to_vec();
        assert_eq!(
            decode(&bytes),
            Err(ImageError::Truncated {
                container: CONTAINER,
                what: "the VP8 chunk",
            })
        );
    }

    #[test]
    fn little_endian_reads_the_chunk_size_byte_order() {
        assert_eq!(little_endian(&[0x14, 0x02, 0x00, 0x00]), 0x214);
        assert_ne!(little_endian(&[0x14, 0x02, 0x00, 0x00]), 0x1402);
    }
}
