//! The fancy chroma upsampler and the YUV to RGB conversion libwebp uses for `MODE_RGBA`:
//! `UPSAMPLE_FUNC` (`dsp_upsampling.c:41`, the `UpsampleRgbaLinePair_C` instance at :105) driven
//! the way `EmitFancyRGB` (`dec_io_dec.c:66`) drives it, and `VP8YUVToR`, `VP8YUVToG` and
//! `VP8YUVToB` (`dsp_yuv.h:72-95`) with the 14-bit constants 19077, 26149, 6419, 13320 and 33050.
//!
//! Names map to libwebp as: `top_left` is `tl_uv`, `left` is `l_uv`, `above` is `t_uv`, `current`
//! is `uv`, `ChromaRows` is the `top_u`, `top_v`, `cur_u`, `cur_v` arguments. U and V travel packed
//! in one 32-bit word, 16 bits each, as `LOAD_UV` does. The first row is upsampled alone with its
//! chroma row mirrored, rows then in pairs (1, 2), (3, 4), and an even-height frame's last row alone.
//! The alpha byte of `VP8YuvToRgba` is dropped: it is 255 for a frame without alpha.

use super::reconstruct::Planes;
use crate::image::Raster;

const CHANNELS: usize = 3;
const FRACTION_BITS: u32 = 6;
const CLIP_MASK: i32 = (256 << FRACTION_BITS) - 1;
const EDGE_ROUNDER: u32 = 0x0002_0002;
const DIAGONAL_ROUNDER: u32 = 0x0008_0008;

struct ChromaRows<'plane> {
    top_u: &'plane [u8],
    top_v: &'plane [u8],
    current_u: &'plane [u8],
    current_v: &'plane [u8],
}

type Lumas<'plane> = (&'plane [u8], Option<&'plane [u8]>);

fn multiply_high(value: i32, coefficient: i32) -> i32 {
    (value * coefficient) >> 8
}

fn clip_channel(value: i32) -> u8 {
    if value & !CLIP_MASK == 0 {
        (value >> FRACTION_BITS) as u8
    } else if value < 0 {
        0
    } else {
        255
    }
}

/// `VP8YuvToRgb` of `dsp_yuv.h:72-95`.
pub fn yuv_to_rgb(luma: u8, chroma_u: u8, chroma_v: u8) -> [u8; CHANNELS] {
    let luma = i32::from(luma);
    let (blue_chroma, red_chroma) = (i32::from(chroma_u), i32::from(chroma_v));
    let scaled = multiply_high(luma, 19077);
    [
        clip_channel(scaled + multiply_high(red_chroma, 26149) - 14234),
        clip_channel(
            scaled - multiply_high(blue_chroma, 6419) - multiply_high(red_chroma, 13320) + 8708,
        ),
        clip_channel(scaled + multiply_high(blue_chroma, 33050) - 17685),
    ]
}

fn pack(chroma_u: u8, chroma_v: u8) -> u32 {
    u32::from(chroma_u) | (u32::from(chroma_v) << 16)
}

fn emit(window: &mut [u8], offset: usize, luma: u8, packed: u32) {
    let rgb = yuv_to_rgb(luma, (packed & 0xff) as u8, (packed >> 16) as u8);
    window[offset..offset + CHANNELS].copy_from_slice(&rgb);
}

/// The pixel in column `pixel` of the top row with chroma `packed.0` and, when the pair has a
/// bottom row, of the bottom row with chroma `packed.1`.
fn emit_column(window: &mut [u8], lumas: Lumas<'_>, pixel: usize, packed: (u32, u32)) {
    let length = lumas.0.len();
    emit(window, pixel * CHANNELS, lumas.0[pixel], packed.0);
    if let Some(bottom) = lumas.1 {
        emit(window, (length + pixel) * CHANNELS, bottom[pixel], packed.1);
    }
}

fn edge_chroma(top_left: u32, left: u32) -> (u32, u32) {
    (
        (3 * top_left + left + EDGE_ROUNDER) >> 2,
        (3 * left + top_left + EDGE_ROUNDER) >> 2,
    )
}

/// One `UpsampleRgbaLinePair_C` call: the luma rows of `lumas` become RGB rows written back to
/// back into `window`.
fn upsample_line_pair(lumas: Lumas<'_>, chroma: &ChromaRows<'_>, window: &mut [u8]) {
    let length = lumas.0.len();
    let mut top_left = pack(chroma.top_u[0], chroma.top_v[0]);
    let mut left = pack(chroma.current_u[0], chroma.current_v[0]);
    emit_column(window, lumas, 0, edge_chroma(top_left, left));
    for pixel in 1..=(length - 1) >> 1 {
        let above = pack(chroma.top_u[pixel], chroma.top_v[pixel]);
        let current = pack(chroma.current_u[pixel], chroma.current_v[pixel]);
        let average = top_left + above + left + current + DIAGONAL_ROUNDER;
        let diagonal_12 = (average + 2 * (above + left)) >> 3;
        let diagonal_03 = (average + 2 * (top_left + current)) >> 3;
        let first = ((diagonal_12 + top_left) >> 1, (diagonal_03 + left) >> 1);
        let second = ((diagonal_03 + above) >> 1, (diagonal_12 + current) >> 1);
        emit_column(window, lumas, 2 * pixel - 1, first);
        emit_column(window, lumas, 2 * pixel, second);
        top_left = above;
        left = current;
    }
    if length.is_multiple_of(2) {
        emit_column(window, lumas, length - 1, edge_chroma(top_left, left));
    }
}

/// Converts the macroblock-aligned planes to an RGB raster of `width` by `height`.
pub fn planes_to_raster(planes: &Planes, width: usize, height: usize) -> Raster {
    let row_bytes = width * CHANNELS;
    let chroma_width = width.div_ceil(2);
    let mut samples = alloc::vec![0u8; row_bytes * height];
    let luma_row = |row: usize| &planes.luma[row * planes.luma_stride..][..width];
    let chroma_u_row = |row: usize| &planes.chroma_u[row * planes.chroma_stride..][..chroma_width];
    let chroma_v_row = |row: usize| &planes.chroma_v[row * planes.chroma_stride..][..chroma_width];
    let mirrored = |row: usize| ChromaRows {
        top_u: chroma_u_row(row),
        top_v: chroma_v_row(row),
        current_u: chroma_u_row(row),
        current_v: chroma_v_row(row),
    };
    upsample_line_pair((luma_row(0), None), &mirrored(0), &mut samples[..row_bytes]);
    let mut row = 1;
    while row + 1 < height {
        let pair = row.div_ceil(2);
        let chroma = ChromaRows {
            top_u: chroma_u_row(pair - 1),
            top_v: chroma_v_row(pair - 1),
            current_u: chroma_u_row(pair),
            current_v: chroma_v_row(pair),
        };
        let lumas = (luma_row(row), Some(luma_row(row + 1)));
        upsample_line_pair(
            lumas,
            &chroma,
            &mut samples[row * row_bytes..(row + 2) * row_bytes],
        );
        row += 2;
    }
    if row < height {
        let window = &mut samples[row * row_bytes..];
        upsample_line_pair((luma_row(row), None), &mirrored(row / 2), window);
    }
    Raster {
        height,
        width,
        channels: CHANNELS,
        samples,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn video_range_white_and_black_convert_to_the_full_range_extremes() {
        assert_eq!(yuv_to_rgb(235, 128, 128), [255, 255, 255]);
        assert_eq!(yuv_to_rgb(16, 128, 128), [0, 0, 0]);
    }

    #[test]
    fn altered_expectation_on_white_is_wrong() {
        assert_ne!(yuv_to_rgb(235, 128, 128), [254, 255, 255]);
    }

    #[test]
    fn a_luma_of_126_with_neutral_chroma_is_the_grey_128() {
        assert_eq!(yuv_to_rgb(126, 128, 128), [128, 128, 128]);
    }

    #[test]
    fn flat_chroma_upsamples_to_one_colour_in_every_pixel() {
        let planes = Planes {
            luma: alloc::vec![235; 16 * 16],
            chroma_u: alloc::vec![128; 8 * 8],
            chroma_v: alloc::vec![128; 8 * 8],
            luma_stride: 16,
            chroma_stride: 8,
        };
        let raster = planes_to_raster(&planes, 5, 4);
        assert_eq!(raster.samples.len(), 5 * 4 * 3);
        assert!(raster.samples.iter().all(|&sample| sample == 255));
    }
}
