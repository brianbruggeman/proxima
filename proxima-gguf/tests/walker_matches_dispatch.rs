//! The one block walker (`proxima_numeric::decode_blocks`) against the per-format Rust decoders
//! `proxima_gguf::quant::dispatch::dequantize` runs, bit for bit.
//!
//! The formats compared are not listed here: every format in `NumericFormat::ALL` whose wire type
//! the dispatch decodes is a case, and whatever the dispatch refuses is skipped, so a decoder the
//! dispatch gains is compared the day it lands.

use proxima_gguf::GgmlType;
use proxima_gguf::quant::dispatch;
use proxima_numeric::{NumericFormat, decode_blocks};

const BLOCKS: usize = 4;
const SEEDS: u64 = 256;

fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut mixed = *state;
    mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    mixed ^ (mixed >> 31)
}

fn payload(format: &NumericFormat, seed: u64) -> Vec<u8> {
    let mut state = seed;
    let bytes = usize::from(format.bytes_per_block()) * BLOCKS;
    (0..bytes).map(|_| splitmix(&mut state) as u8).collect()
}

/// A payload the dispatch decodes to finite values, with those values' bits; `None` when the
/// dispatch does not decode the format.
fn dispatch_decode(kind: GgmlType, format: &NumericFormat) -> Option<(Vec<u8>, Vec<u32>)> {
    let elements = usize::from(format.elements_per_block()) * BLOCKS;
    for seed in 0..SEEDS {
        let data = payload(format, seed);
        let mut out = vec![0.0; elements];
        dispatch::dequantize(kind, &data, &mut out).ok()?;
        if out.iter().all(|value| value.is_finite()) {
            return Some((data, out.iter().map(|value| value.to_bits()).collect()));
        }
    }
    None
}

#[test]
fn the_walker_reproduces_every_dispatch_decoder_bit_for_bit() {
    let mut compared = 0;
    let mut differing = 0;
    for format in NumericFormat::ALL {
        let Some(kind) = GgmlType::from_numeric_format(&format) else {
            continue;
        };
        let Some((data, expected)) = dispatch_decode(kind, &format) else {
            continue;
        };
        let mut walked = vec![0.0; expected.len()];
        decode_blocks(&format, &data, &mut walked)
            .unwrap_or_else(|error| panic!("{format:?}: the walker refused: {error:?}"));
        let mismatches: Vec<usize> = walked
            .iter()
            .zip(&expected)
            .enumerate()
            .filter(|(_, (ours, theirs))| ours.to_bits() != **theirs)
            .map(|(index, _)| index)
            .collect();
        assert_eq!(
            mismatches.first(),
            None,
            "{format:?}: first differing element"
        );
        differing += mismatches.len();
        compared += 1;
    }
    eprintln!("walker vs dispatch: {compared} formats compared, {differing} elements differ");
    assert_eq!(differing, 0);
    assert!(compared > 0, "no format was compared");
}
