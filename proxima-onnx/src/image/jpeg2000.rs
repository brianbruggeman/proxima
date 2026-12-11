//! JPEG 2000: a JP2 file whose codestream is one tile, one layer, LRCP, reversible 5/3, no
//! quantization, 8-bit unsigned components and code-block style 0.
//!
//! This is a hand port of the OpenJPEG decode path that stream uses, in the oracle files under
//! `ref-jpeg2k`. Reversible 5/3 with no quantization is lossless, so an exact integer decode
//! reproduces the source image, which is the node test's expected output. Pillow's save defaults
//! produce this stream: `Jpeg2KImagePlugin.py:449-455` (`num_resolutions` 0, `irreversible` False,
//! `progression` "LRCP", `mct` 0). Anything else is refused by marker or field and value.
//!
//! One submodule per stage, each function's doc line names the OpenJPEG function it ports:
//! - `markers`, `jp2.c` and `j2k.c`: the box walk (LBox 0 runs to the end, LBox 1 reads the
//!   8-byte `XLBox`), `ihdr`, `colr` (enumerated colourspace 16 or 17 only), `jp2c`, and SOC, SIZ,
//!   COD, QCD, COM (skipped), TLM and PLT (skipped by length), SOT, SOD, EOC. `pclr`, `cdef`, COC,
//!   QCC, RGN, POC, PPM and PPT are refused.
//! - `packet`, `t2.c`, `tgt.c` and `bio.c`: the packet header in LRCP order, with bit-stuffing
//!   `bio->ct = bio->buf == 0xff00 ? 7 : 8;`, `getnumpasses` at `t2.c:199-215`, and
//!   `while (low < threshold && low < node->value)` of `opj_tgt_decode` at `tgt.c:329`.
//! - `mq`, `mqc.c` and `mqc_inl.h:138-157`: `a -= (*curctx)->qeval; if ((c >> 16) < (*curctx)->qeval)`
//!   and the 47-state table of `mqc.c:61`.
//! - `tier1`, `t1.c` and `t1_luts.h`: the three coding passes and their context tables.
//! - `dwt`, `dwt.c`: `opj_dwt_decode_tile`, a horizontal pass and then a vertical pass per
//!   resolution.
//! - this file, `tcd.c`: the DC level shift of 128 for an unsigned 8-bit component, and the clamp.

use alloc::vec::Vec;

use super::{ImageError, Raster};

mod dwt;
mod markers;
mod mq;
mod packet;
mod tier1;

use markers::{Frame, boxes, codestream, header_boxes};
use packet::{Band, read_packet, resolution_bands};

const CONTAINER: &str = "jpeg2000";

fn unsupported(field: &'static str, value: u64) -> ImageError {
    ImageError::Unsupported {
        container: CONTAINER,
        field,
        value,
    }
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

/// The bytes every JP2 file starts with: the `jP  ` signature box.
pub(super) const SIGNATURE_BOX: [u8; 12] = [
    0x00, 0x00, 0x00, 0x0c, b'j', b'P', b' ', b' ', 0x0d, 0x0a, 0x87, 0x0a,
];

/// `opj_dwt_decode_tile` over one component: LL of resolution 0, then each resolution's three
/// high-pass subbands folded in.
fn component_samples(frame: &Frame, bands: &[Vec<Band>]) -> Vec<i32> {
    let mut image = bands[0][0].decode_coefficients();
    for (resolution, resolution_bands) in bands.iter().enumerate().skip(1) {
        let shift = frame.levels - resolution;
        let width = frame.width.div_ceil(1 << shift);
        let height = frame.height.div_ceil(1 << shift);
        let high: Vec<Vec<i32>> = resolution_bands
            .iter()
            .map(Band::decode_coefficients)
            .collect();
        image = dwt::synthesize(&image, [&high[0], &high[1], &high[2]], width, height);
    }
    image
}

/// Reads every packet in LRCP order (resolution, then component, precinct 0) into the subbands.
fn read_packets(frame: &Frame, data: &[u8]) -> Result<Vec<Vec<Vec<Band>>>, ImageError> {
    let mut components: Vec<Vec<Vec<Band>>> = Vec::new();
    for _ in 0..frame.components {
        let resolutions = (0..=frame.levels).map(|resolution| resolution_bands(frame, resolution));
        components.push(resolutions.collect::<Result<_, _>>()?);
    }
    let mut consumed = 0;
    for resolution in 0..=frame.levels {
        for component in &mut components {
            let rest = data.get(consumed..).ok_or(truncated("a packet"))?;
            consumed += read_packet(rest, &mut component[resolution])?;
        }
    }
    Ok(components)
}

/// `opj_tcd_dc_level_shift_decode`: add 128, clamp to 0..=255, interleave the components.
fn decode_tile(frame: &Frame, data: &[u8]) -> Result<Raster, ImageError> {
    let components = read_packets(frame, data)?;
    let planes: Vec<Vec<i32>> = components
        .iter()
        .map(|bands| component_samples(frame, bands))
        .collect();
    let samples = (0..frame.width * frame.height)
        .flat_map(|pixel| {
            planes
                .iter()
                .map(move |plane| (plane[pixel] + 128).clamp(0, 255) as u8)
        })
        .collect();
    Ok(Raster {
        height: frame.height,
        width: frame.width,
        channels: frame.components,
        samples,
    })
}

/// Decodes a JP2 file holding one reversible 5/3 tile to one or three 8-bit channels.
pub fn decode(encoded: &[u8]) -> Result<Raster, ImageError> {
    if !encoded.starts_with(&SIGNATURE_BOX) {
        return Err(ImageError::UnknownContainer);
    }
    let mut header = None;
    let mut stream = None;
    for (kind, body) in boxes(encoded)? {
        match &kind {
            b"jp2h" => header = Some(header_boxes(body)?),
            b"jp2c" => stream = Some(body),
            _ => {}
        }
    }
    let header = header.ok_or(malformed("missing jp2h box"))?;
    let (frame, data) = codestream(stream.ok_or(malformed("missing jp2c box"))?, &header)?;
    decode_tile(&frame, data)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_raw_codestream_without_the_jp2_signature_box_is_not_this_container() {
        assert_eq!(
            decode(&[0xff, 0x4f, 0xff, 0x51]),
            Err(ImageError::UnknownContainer)
        );
    }
}
