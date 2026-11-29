#![allow(clippy::expect_used)]
//! `FormatCodec` is the oracle the one block walker is checked against: for every format the
//! codec table resolves, its decode equals `decode_blocks` bit for bit on whole deterministic
//! blocks. Reading a decoded `MaybeUninit` slot needs `assume_init`, which the crate's own
//! `#![forbid(unsafe_code)]` unit tests cannot do, so the comparison lives here.

use core::mem::MaybeUninit;

use proxima_numeric::{FormatCodec, NumericFormat, decode_blocks};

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

/// The walker's values on the first seed whose payload decodes finite, with that payload.
fn walked(format: &NumericFormat) -> (Vec<u8>, Vec<u32>) {
    let elements = usize::from(format.elements_per_block()) * BLOCKS;
    for seed in 0..SEEDS {
        let data = payload(format, seed);
        let mut out = vec![0.0; elements];
        decode_blocks(format, &data, &mut out).expect("the walker decodes whole blocks");
        if out.iter().all(|value| value.is_finite()) {
            return (data, out.iter().map(|value| value.to_bits()).collect());
        }
    }
    panic!("{format:?}: no seed decodes to finite values");
}

fn codec_bits(codec: &FormatCodec, data: &[u8], elements: usize) -> Vec<u32> {
    let mut slots = vec![MaybeUninit::uninit(); elements];
    codec
        .decode(data, &mut slots)
        .expect("the codec decodes whole blocks");
    // SAFETY: decode initialises every slot when it returns Ok.
    slots
        .iter()
        .map(|slot| unsafe { slot.assume_init_ref() }.to_bits())
        .collect()
}

#[test]
fn the_codec_and_the_walker_agree_bit_for_bit_on_every_format_the_codec_resolves() {
    let mut compared = 0;
    let mut differing = 0;
    for format in NumericFormat::every() {
        let Some(codec) = FormatCodec::for_format(&format) else {
            continue;
        };
        let (data, expected) = walked(&format);
        let found = codec_bits(&codec, &data, expected.len());
        let mismatches: Vec<usize> = found
            .iter()
            .zip(&expected)
            .enumerate()
            .filter(|(_, (ours, theirs))| ours != theirs)
            .map(|(index, _)| index)
            .collect();
        assert_eq!(
            mismatches.first(),
            None,
            "{format:?}: first element where codec and walker differ"
        );
        differing += mismatches.len();
        compared += 1;
    }
    eprintln!("codec vs walker: {compared} formats compared, {differing} elements differ");
    assert_eq!(differing, 0);
    assert!(compared > 0, "no format has a codec");
}
