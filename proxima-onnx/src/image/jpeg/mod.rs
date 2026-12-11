//! Baseline JPEG (SOF0, Huffman, 8-bit, three components, 4:2:0), decoded the way Pillow drives
//! libjpeg-turbo: `JDCT_ISLOW`, fancy upsampling, fixed-point YCbCr to RGB.
//!
//! Pillow (`JpegDecode.c:192-222`) sets only `out_color_space`, and touches `do_fancy_upsampling` and
//! `dct_method` in draft mode alone, so a plain open keeps libjpeg's defaults. `use_merged_upsample`
//! (`jdmaster.c:38-45`) returns false when `do_fancy_upsampling` is set, so the merged upsampler is
//! not used. Each stage is a port of the C its module names:
//!
//! - `marker`: the segments before the scan, and every refusal.
//! - `entropy`: Huffman tables, the bit reader, DC prediction, AC run/size, restarts.
//! - `idct`: `_jpeg_idct_islow`.
//! - `upsample`: `h2v2_fancy_upsample` with the edge rows of `jdmainct.c`.
//! - `color`: `ycc_rgb_convert`.
//!
//! Progressive, arithmetic-coded, extended-sequential and lossless frames, 12-bit samples, an Adobe
//! marker, component counts other than three and any sampling other than 4:2:0 are refused by marker
//! or field and value; only the 4:2:0 layout has a Pillow fixture to prove it exact against.

mod color;
mod entropy;
mod idct;
mod marker;
mod upsample;

use alloc::vec::Vec;

use self::color::ycc_to_rgb;
use self::entropy::{Bits, decode_block};
use self::idct::idct_islow;
use self::marker::{Frame, Headers, Tables, read_headers};
use self::upsample::upsample_plane;
use super::{ImageError, Raster};

const CONTAINER: &str = "jpeg";
const BLOCK: usize = 8;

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

fn refuse(field: &'static str, value: u64) -> ImageError {
    ImageError::Unsupported {
        container: CONTAINER,
        field,
        value,
    }
}

struct Plane {
    stride: usize,
    samples: Vec<u8>,
}

fn place_block(plane: &mut Plane, column: usize, row: usize, samples: &[u8; 64]) {
    for line in 0..BLOCK {
        let start = (row * BLOCK + line) * plane.stride + column * BLOCK;
        plane.samples[start..start + BLOCK].copy_from_slice(&samples[line * BLOCK..][..BLOCK]);
    }
}

fn blank_planes(frame: &Frame, mcus: (usize, usize)) -> Vec<Plane> {
    frame
        .components
        .iter()
        .map(|component| {
            let stride = mcus.0 * component.horizontal * BLOCK;
            Plane {
                stride,
                samples: alloc::vec![0; stride * mcus.1 * component.vertical * BLOCK],
            }
        })
        .collect()
}

fn decode_mcu(
    frame: &Frame,
    tables: &Tables,
    bits: &mut Bits<'_>,
    previous: &mut [i32; 3],
    target: (&mut [Plane], usize, usize),
) -> Result<(), ImageError> {
    let (planes, mcu_column, mcu_row) = target;
    for (index, component) in frame.components.iter().enumerate() {
        let huffman = (
            tables.dc_tables[component.dc_selector]
                .as_ref()
                .ok_or(malformed("missing DC table"))?,
            tables.ac_tables[component.ac_selector]
                .as_ref()
                .ok_or(malformed("missing AC table"))?,
        );
        let quant = tables
            .quant
            .get(component.quant)
            .and_then(Option::as_ref)
            .ok_or(malformed("missing quantization table"))?;
        for block in 0..component.horizontal * component.vertical {
            let column = mcu_column * component.horizontal + block % component.horizontal;
            let row = mcu_row * component.vertical + block / component.horizontal;
            let coefs = decode_block(bits, huffman, &mut previous[index])?;
            place_block(&mut planes[index], column, row, &idct_islow(&coefs, quant));
        }
    }
    Ok(())
}

fn decode_scan(frame: &Frame, tables: &Tables, data: &[u8]) -> Result<Vec<Plane>, ImageError> {
    let (max_horizontal, max_vertical) =
        (frame.components[0].horizontal, frame.components[0].vertical);
    let mcus_x = frame.width.div_ceil(BLOCK * max_horizontal);
    let mcus_y = frame.height.div_ceil(BLOCK * max_vertical);
    let mut planes = blank_planes(frame, (mcus_x, mcus_y));
    let mut bits = Bits::new(data);
    let mut previous = [0i32; 3];
    for mcu in 0..mcus_x * mcus_y {
        if tables.restart_interval > 0 && mcu > 0 && mcu % tables.restart_interval == 0 {
            bits.restart()?;
            previous = [0; 3];
        }
        let target = (planes.as_mut_slice(), mcu % mcus_x, mcu / mcus_x);
        decode_mcu(frame, tables, &mut bits, &mut previous, target)?;
    }
    Ok(planes)
}

fn crop(plane: &Plane, width: usize, height: usize) -> Vec<Vec<u8>> {
    (0..height)
        .map(|row| plane.samples[row * plane.stride..][..width].to_vec())
        .collect()
}

fn assemble(frame: &Frame, planes: &[Plane]) -> Result<Raster, ImageError> {
    let (width, height) = (frame.width, frame.height);
    let (chroma_width, chroma_height) = (width.div_ceil(2), height.div_ceil(2));
    if chroma_width <= 2 {
        return Err(refuse("downsampled width", chroma_width as u64));
    }
    let luma = crop(&planes[0], width, height);
    let [blue, red] = [1, 2]
        .map(|index| upsample_plane(&crop(&planes[index], chroma_width, chroma_height), height));
    let samples = (0..height)
        .flat_map(|row| (0..width).map(move |column| (row, column)))
        .flat_map(|(row, column)| {
            ycc_to_rgb(luma[row][column], blue[row][column], red[row][column])
        })
        .collect();
    Ok(Raster {
        height,
        width,
        channels: 3,
        samples,
    })
}

/// Decodes a baseline 8-bit three-component 4:2:0 JPEG to RGB, top row first.
pub fn decode(encoded: &[u8]) -> Result<Raster, ImageError> {
    let Headers {
        frame,
        tables,
        scan_start,
    } = read_headers(encoded)?;
    let planes = decode_scan(&frame, &tables, &encoded[scan_start..])?;
    assemble(&frame, &planes)
}
