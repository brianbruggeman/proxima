//! `VP8GetHeaders` of libwebp `dec_vp8_dec.c:290`: the frame tag, the key-frame picture header,
//! the segment header (`ParseSegmentHeader`, :178), the filter header (`ParseFilterHeader`,
//! :263), the token partitions (`ParsePartitions`, :218) and the probability updates
//! (`VP8ParseProba`, `dec_tree_dec.c:450`).
//!
//! Names map to libwebp as: `skip_probability` is `skip_p`, `use_skip` is `use_skip_proba`,
//! `delta_for_reference` is `ref_lf_delta`, `delta_for_mode` is `mode_lf_delta`.
//! A frame that is not a key frame, has a nonzero version, is hidden, or has a bad partition
//! layout is refused by field and value.

use alloc::vec::Vec;

use super::bool_decoder::BoolDecoder;
use super::coeff_default::COEFF_PROBA_DEFAULT;
use super::coeff_update::COEFF_UPDATE_PROBA;
use super::quant::{QuantMatrix, parse_quant};
use super::{CONTAINER, refuse};
use crate::image::ImageError;

const START_CODE: [u8; 3] = [0x9d, 0x01, 0x2a];
const FRAME_TAG_LEN: usize = 3;
const PICTURE_HEADER_LEN: usize = 7;
const SEGMENTS: usize = 4;

#[derive(Debug, Default)]
pub struct SegmentHeader {
    pub use_segment: bool,
    pub update_map: bool,
    pub absolute_delta: bool,
    pub quantizer: [i32; SEGMENTS],
    pub filter_strength: [i32; SEGMENTS],
}

#[derive(Debug, Default)]
pub struct FilterHeader {
    pub simple: bool,
    pub level: i32,
    pub sharpness: i32,
    pub use_lf_delta: bool,
    pub delta_for_reference: [i32; 4],
    pub delta_for_mode: [i32; 4],
}

/// libwebp's `filter_type`: 0 when `level` is zero, 1 for the simple filter, 2 for the normal one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilterKind {
    Off,
    Simple,
    Normal,
}

impl FilterHeader {
    pub fn kind(&self) -> FilterKind {
        match (self.level, self.simple) {
            (0, _) => FilterKind::Off,
            (_, true) => FilterKind::Simple,
            (_, false) => FilterKind::Normal,
        }
    }
}

/// Token probabilities `[type][band][context][node]` plus the segment-map and skip probabilities.
pub struct Proba {
    pub segments: [u8; 3],
    pub bands: [[[[u8; 11]; 3]; 8]; 4],
    pub use_skip: bool,
    pub skip_probability: u8,
}

pub struct Header {
    pub width: usize,
    pub height: usize,
    pub segment: SegmentHeader,
    pub filter: FilterHeader,
    pub quant: [QuantMatrix; SEGMENTS],
    pub proba: Proba,
}

pub struct Parsed<'bytes> {
    pub header: Header,
    pub modes: BoolDecoder<'bytes>,
    pub tokens: Vec<BoolDecoder<'bytes>>,
}

fn truncated(what: &'static str) -> ImageError {
    ImageError::Truncated {
        container: CONTAINER,
        what,
    }
}

fn parse_segment_header(decoder: &mut BoolDecoder<'_>, proba: &mut Proba) -> SegmentHeader {
    let mut header = SegmentHeader {
        absolute_delta: true,
        ..SegmentHeader::default()
    };
    header.use_segment = decoder.get_flag();
    if !header.use_segment {
        return header;
    }
    header.update_map = decoder.get_flag();
    if decoder.get_flag() {
        header.absolute_delta = decoder.get_flag();
        header.quantizer = [(); SEGMENTS].map(|()| optional_signed(decoder, 7));
        header.filter_strength = [(); SEGMENTS].map(|()| optional_signed(decoder, 6));
    }
    if header.update_map {
        proba.segments = [(); 3].map(|()| {
            if decoder.get_flag() {
                decoder.get_value(8) as u8
            } else {
                255
            }
        });
    }
    header
}

fn optional_signed(decoder: &mut BoolDecoder<'_>, bits: u32) -> i32 {
    if decoder.get_flag() {
        decoder.get_signed_value(bits)
    } else {
        0
    }
}

fn parse_deltas(decoder: &mut BoolDecoder<'_>, deltas: &mut [i32; 4]) {
    for delta in deltas {
        if decoder.get_flag() {
            *delta = decoder.get_signed_value(6);
        }
    }
}

fn parse_filter_header(decoder: &mut BoolDecoder<'_>) -> FilterHeader {
    let mut header = FilterHeader {
        simple: decoder.get_flag(),
        level: decoder.get_value(6) as i32,
        sharpness: decoder.get_value(3) as i32,
        ..FilterHeader::default()
    };
    header.use_lf_delta = decoder.get_flag();
    if header.use_lf_delta && decoder.get_flag() {
        parse_deltas(decoder, &mut header.delta_for_reference);
        parse_deltas(decoder, &mut header.delta_for_mode);
    }
    header
}

fn parse_partitions<'bytes>(
    decoder: &mut BoolDecoder<'_>,
    buffer: &'bytes [u8],
) -> Result<Vec<BoolDecoder<'bytes>>, ImageError> {
    let last = (1usize << decoder.get_value(2)) - 1;
    let sizes = buffer
        .get(..3 * last)
        .ok_or(truncated("the partition sizes"))?;
    let mut rest = &buffer[3 * last..];
    let mut partitions = Vec::with_capacity(last + 1);
    for size in sizes.as_chunks::<3>().0 {
        let wanted = usize::from(size[0]) | usize::from(size[1]) << 8 | usize::from(size[2]) << 16;
        let (part, tail) = rest.split_at(wanted.min(rest.len()));
        partitions.push(BoolDecoder::new(part).ok_or(malformed("partition"))?);
        rest = tail;
    }
    partitions.push(BoolDecoder::new(rest).ok_or(malformed("partition"))?);
    if rest.is_empty() {
        return Err(truncated("the last partition"));
    }
    Ok(partitions)
}

fn malformed(what: &'static str) -> ImageError {
    ImageError::Malformed {
        container: CONTAINER,
        what,
    }
}

fn parse_proba(decoder: &mut BoolDecoder<'_>, proba: &mut Proba) {
    for (kind, bands) in COEFF_UPDATE_PROBA.iter().enumerate() {
        for (band, contexts) in bands.iter().enumerate() {
            for (context, nodes) in contexts.iter().enumerate() {
                for (node, &update) in nodes.iter().enumerate() {
                    proba.bands[kind][band][context][node] = if decoder.get_bit(update) {
                        decoder.get_value(8) as u8
                    } else {
                        COEFF_PROBA_DEFAULT[kind][band][context][node]
                    };
                }
            }
        }
    }
    proba.use_skip = decoder.get_flag();
    if proba.use_skip {
        proba.skip_probability = decoder.get_value(8) as u8;
    }
}

fn check_frame_tag(vp8: &[u8]) -> Result<usize, ImageError> {
    let tag = vp8.get(..FRAME_TAG_LEN).ok_or(truncated("the frame tag"))?;
    let bits = u32::from(tag[0]) | u32::from(tag[1]) << 8 | u32::from(tag[2]) << 16;
    refuse("key frame", u64::from(bits & 1), 0)?;
    refuse("version", u64::from((bits >> 1) & 7), 0)?;
    refuse("show frame", u64::from((bits >> 4) & 1), 1)?;
    Ok((bits >> 5) as usize)
}

fn picture_size(vp8: &[u8]) -> Result<(usize, usize), ImageError> {
    let picture = vp8
        .get(FRAME_TAG_LEN..FRAME_TAG_LEN + PICTURE_HEADER_LEN)
        .ok_or(truncated("the picture header"))?;
    if picture[..3] != START_CODE {
        return Err(malformed("start code"));
    }
    let width = (usize::from(picture[4]) << 8 | usize::from(picture[3])) & 0x3fff;
    let height = (usize::from(picture[6]) << 8 | usize::from(picture[5])) & 0x3fff;
    Ok((width, height))
}

/// Parses every header of a key frame's `VP8 ` payload and positions the partition readers.
pub fn parse_headers(vp8: &[u8]) -> Result<Parsed<'_>, ImageError> {
    let first_length = check_frame_tag(vp8)?;
    let (width, height) = picture_size(vp8)?;
    if width == 0 || height == 0 {
        return Err(malformed("picture size"));
    }
    let body = &vp8[FRAME_TAG_LEN + PICTURE_HEADER_LEN..];
    let first = body
        .get(..first_length)
        .ok_or(truncated("the first partition"))?;
    let mut modes = BoolDecoder::new(first).ok_or(malformed("first partition"))?;
    modes.get_flag();
    modes.get_flag();
    let mut proba = Proba {
        segments: [255; 3],
        bands: COEFF_PROBA_DEFAULT,
        use_skip: false,
        skip_probability: 0,
    };
    let segment = parse_segment_header(&mut modes, &mut proba);
    let filter = parse_filter_header(&mut modes);
    if modes.end_reached() {
        return Err(truncated("the frame header"));
    }
    let tokens = parse_partitions(&mut modes, &body[first_length..])?;
    let quant = parse_quant(&mut modes, &segment);
    modes.get_flag();
    parse_proba(&mut modes, &mut proba);
    let header = Header {
        width,
        height,
        segment,
        filter,
        quant,
        proba,
    };
    Ok(Parsed {
        header,
        modes,
        tokens,
    })
}
