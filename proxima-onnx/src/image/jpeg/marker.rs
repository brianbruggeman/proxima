//! The marker segments before the scan (`jdmarker.c`): DQT, DHT, DRI, SOF0 and SOS, and the
//! refusals for every frame type, precision, component count and sampling this decoder does not
//! implement.

use alloc::vec::Vec;

use super::entropy::{Huffman, NATURAL_ORDER};
use super::{malformed, refuse, truncated};
use crate::image::ImageError;

const SOF0: u8 = 0xc0;
const DHT: u8 = 0xc4;
const SOS: u8 = 0xda;
const DQT: u8 = 0xdb;
const DRI: u8 = 0xdd;
const ADOBE: u8 = 0xee;
const SUPPORTED_SAMPLING: [(usize, usize); 3] = [(2, 2), (1, 1), (1, 1)];

#[derive(Clone, Copy)]
pub struct Component {
    component_id: u8,
    pub horizontal: usize,
    pub vertical: usize,
    pub quant: usize,
    pub dc_selector: usize,
    pub ac_selector: usize,
}

pub struct Frame {
    pub width: usize,
    pub height: usize,
    pub components: Vec<Component>,
}

#[derive(Default)]
pub struct Tables {
    pub quant: [Option<[i32; 64]>; 4],
    pub dc_tables: [Option<Huffman>; 4],
    pub ac_tables: [Option<Huffman>; 4],
    pub restart_interval: usize,
}

pub struct Headers {
    pub frame: Frame,
    pub tables: Tables,
    pub scan_start: usize,
}

fn be_u16(bytes: &[u8], start: usize) -> Result<usize, ImageError> {
    bytes
        .get(start..start + 2)
        .map(|field| (usize::from(field[0]) << 8) | usize::from(field[1]))
        .ok_or(truncated("a marker segment"))
}

fn read_quant(tables: &mut Tables, segment: &[u8]) -> Result<(), ImageError> {
    let mut rest = segment;
    while let Some((&head, tail)) = rest.split_first() {
        if head >> 4 != 0 {
            return Err(refuse("quantization precision", u64::from(head >> 4)));
        }
        let (values, next) = tail
            .split_at_checked(64)
            .ok_or(truncated("a DQT segment"))?;
        let mut natural = [0i32; 64];
        values
            .iter()
            .zip(NATURAL_ORDER)
            .for_each(|(value, slot)| natural[slot] = i32::from(*value));
        *tables
            .quant
            .get_mut(usize::from(head & 15))
            .ok_or(malformed("quantization table id"))? = Some(natural);
        rest = next;
    }
    Ok(())
}

fn read_huffman(tables: &mut Tables, segment: &[u8]) -> Result<(), ImageError> {
    let mut rest = segment;
    while let Some((&head, tail)) = rest.split_first() {
        let (counts, tail) = tail
            .split_at_checked(16)
            .ok_or(truncated("a DHT segment"))?;
        let total: usize = counts.iter().map(|count| usize::from(*count)).sum();
        let (values, next) = tail
            .split_at_checked(total)
            .ok_or(truncated("a DHT segment"))?;
        let slot = if head >> 4 == 0 {
            &mut tables.dc_tables
        } else {
            &mut tables.ac_tables
        };
        *slot
            .get_mut(usize::from(head & 15))
            .ok_or(malformed("huffman table id"))? = Some(Huffman::new(counts, values));
        rest = next;
    }
    Ok(())
}

fn read_frame(segment: &[u8]) -> Result<Frame, ImageError> {
    let [
        precision,
        height_high,
        height_low,
        width_high,
        width_low,
        count,
        rest @ ..,
    ] = segment
    else {
        return Err(truncated("the SOF0 segment"));
    };
    if *precision != 8 {
        return Err(refuse("sample precision", u64::from(*precision)));
    }
    if *count != 3 {
        return Err(refuse("component count", u64::from(*count)));
    }
    let components = rest
        .as_chunks::<3>()
        .0
        .iter()
        .map(|spec| Component {
            component_id: spec[0],
            horizontal: usize::from(spec[1] >> 4),
            vertical: usize::from(spec[1] & 15),
            quant: usize::from(spec[2]),
            dc_selector: 0,
            ac_selector: 0,
        })
        .collect();
    Ok(Frame {
        width: (usize::from(*width_high) << 8) | usize::from(*width_low),
        height: (usize::from(*height_high) << 8) | usize::from(*height_low),
        components,
    })
}

/// Only the 4:2:0 layout the node test exercises is implemented; the refusal value packs every
/// component's `horizontal << 4 | vertical` into one number, so 4:2:0 would read `0x221111`.
fn require_supported_sampling(frame: &Frame) -> Result<(), ImageError> {
    let factors: Vec<(usize, usize)> = frame
        .components
        .iter()
        .map(|component| (component.horizontal, component.vertical))
        .collect();
    if factors == SUPPORTED_SAMPLING {
        return Ok(());
    }
    let packed = factors.iter().fold(0u64, |packed, (horizontal, vertical)| {
        (packed << 8) | (*horizontal as u64 * 16 + *vertical as u64)
    });
    Err(refuse("sampling factors", packed))
}

fn assign_tables(frame: &mut Frame, segment: &[u8]) -> Result<(), ImageError> {
    let count = usize::from(*segment.first().ok_or(truncated("the SOS segment"))?);
    if count != frame.components.len() {
        return Err(refuse("scan component count", count as u64));
    }
    for (index, component) in frame.components.iter_mut().enumerate() {
        let entry = segment
            .get(1 + index * 2..3 + index * 2)
            .ok_or(truncated("the SOS segment"))?;
        if entry[0] != component.component_id {
            return Err(refuse("scan component order", u64::from(entry[0])));
        }
        component.dc_selector = usize::from(entry[1] >> 4).min(3);
        component.ac_selector = usize::from(entry[1] & 15).min(3);
    }
    Ok(())
}

fn next_segment(encoded: &[u8], cursor: usize) -> Result<(u8, &[u8], usize), ImageError> {
    let header = encoded
        .get(cursor..cursor + 2)
        .ok_or(truncated("a marker"))?;
    if header[0] != 0xff {
        return Err(malformed("marker prefix"));
    }
    let length = be_u16(encoded, cursor + 2)?;
    let segment = encoded
        .get(cursor + 4..cursor + 2 + length)
        .ok_or(truncated("a marker segment"))?;
    Ok((header[1], segment, cursor + 2 + length))
}

fn apply_marker(
    marker: u8,
    segment: &[u8],
    tables: &mut Tables,
    frame: &mut Option<Frame>,
) -> Result<(), ImageError> {
    match marker {
        DQT => read_quant(tables, segment),
        DHT => read_huffman(tables, segment),
        DRI => be_u16(segment, 0).map(|interval| tables.restart_interval = interval),
        SOF0 => read_frame(segment).map(|layout| *frame = Some(layout)),
        ADOBE => Err(refuse("marker", u64::from(marker))),
        0xc1..=0xcf if marker != 0xc8 && marker != 0xcc => {
            Err(refuse("frame marker", u64::from(marker)))
        }
        _ => Ok(()),
    }
}

/// Walks the segments after SOI up to and including SOS and returns the frame with its component
/// table selectors, the tables, and the offset where the entropy-coded scan starts.
pub fn read_headers(encoded: &[u8]) -> Result<Headers, ImageError> {
    let mut tables = Tables::default();
    let mut frame: Option<Frame> = None;
    let mut cursor = 2;
    loop {
        let (marker, segment, next) = next_segment(encoded, cursor)?;
        cursor = next;
        if marker != SOS {
            apply_marker(marker, segment, &mut tables, &mut frame)?;
            continue;
        }
        let mut layout = frame.ok_or(malformed("scan before frame"))?;
        assign_tables(&mut layout, segment)?;
        require_supported_sampling(&layout)?;
        return Ok(Headers {
            frame: layout,
            tables,
            scan_start: cursor,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame_with(factors: [u8; 3]) -> Frame {
        Frame {
            width: 32,
            height: 32,
            components: factors
                .iter()
                .map(|packed| Component {
                    component_id: 1,
                    horizontal: usize::from(packed >> 4),
                    vertical: usize::from(packed & 15),
                    quant: 0,
                    dc_selector: 0,
                    ac_selector: 0,
                })
                .collect(),
        }
    }

    #[test]
    fn four_two_zero_sampling_is_accepted() {
        assert_eq!(
            require_supported_sampling(&frame_with([0x22, 0x11, 0x11])),
            Ok(())
        );
    }

    #[test]
    fn four_four_four_sampling_is_refused_with_every_factor_packed() {
        assert_eq!(
            require_supported_sampling(&frame_with([0x11, 0x11, 0x11])),
            Err(refuse("sampling factors", 0x11_1111))
        );
    }

    #[test]
    fn a_restart_interval_is_read_big_endian() {
        let mut tables = Tables::default();
        let mut frame = None;
        apply_marker(DRI, &[0x01, 0x02], &mut tables, &mut frame).expect("DRI parses");
        assert_eq!(tables.restart_interval, 258);
    }
}
