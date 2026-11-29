//! Times `encode_blocks` on a 4096 x 4096 weight of one block format, to measure what the encoder's
//! correctly rounded multiply-add (`fused::fma`) costs on a host.
//!
//! The format is the one argument, the name of a fixture under `tests/fixtures/llama_dequant/`. The
//! weight is that format's llama.cpp fixture blocks, decoded with `decode_blocks` and tiled to
//! 16,777,216 values, so every run quantizes real block statistics. Prints the min and the median of
//! five runs plus the packed byte count and a checksum, so two builds can be compared for identical
//! bytes as well as time.
//!
//! Run: `cargo run --release -p proxima-numeric --example encode_q4k_timing -- q4_K`

use std::env;
use std::fs;
use std::time::Instant;

use proxima_numeric::{NumericFormat, decode_blocks, encode_blocks};

const SIDE: usize = 4096;
const RUNS: usize = 5;

fn main() -> Result<(), String> {
    let name = env::args().nth(1).ok_or("usage: encode_q4k_timing <fixture format name>")?;
    let format = NumericFormat::from_name(&name.to_lowercase()).ok_or_else(|| format!("{name} is not a format this crate knows"))?;
    let path = format!("{}/tests/fixtures/llama_dequant/{name}.bin", env!("CARGO_MANIFEST_DIR"));
    let fixture = fs::read(&path).map_err(|fault| format!("{path}: {fault}"))?;
    let block_bytes = usize::from(format.packed_bytes());
    let block_elements = usize::from(format.packed_elements());

    let mut decoded = vec![Default::default(); fixture.len() / block_bytes * block_elements];
    decode_blocks(&format, &fixture, &mut decoded).map_err(|fault| format!("decode: {fault}"))?;
    let total = SIDE * SIDE;
    let weight: Vec<_> = decoded.iter().copied().cycle().take(total).collect();
    let packed_len = total / block_elements * block_bytes;
    let mut packed = vec![0u8; packed_len];

    let mut elapsed = Vec::with_capacity(RUNS);
    for _ in 0..RUNS {
        let started = Instant::now();
        let blocks = encode_blocks(&format, &weight, &mut packed).map_err(|fault| format!("encode: {fault}"))?;
        elapsed.push(started.elapsed());
        if blocks != total / block_elements {
            return Err(format!("encode wrote {blocks} blocks, expected {}", total / block_elements));
        }
    }
    elapsed.sort();
    let checksum = packed.iter().fold(0u64, |sum, &byte| sum.wrapping_mul(1_099_511_628_211).wrapping_add(u64::from(byte)));
    println!(
        "encode_blocks {name} {SIDE}x{SIDE}: runs={RUNS} min={:?} median={:?} bytes={packed_len} checksum={checksum:016x} arch={} fma_feature={}",
        elapsed[0],
        elapsed[RUNS / 2],
        env::consts::ARCH,
        cfg!(target_feature = "fma"),
    );
    Ok(())
}
