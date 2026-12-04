//! Device parity for `Q8_0`, on the REAL bytes `blk.0.attn_k.weight` carries
//! in `Nous-Hermes-2-Mixtral-8x7B-DPO.Q4_K_S.gguf` -- not synthetic, per
//! guiding-principles §9. `openchat-3.5-1210.Q4_K_S.gguf` and
//! `deepseek-coder-33b-instruct.Q4_K_S.gguf` (this crate's other two
//! host-local real checkpoints) carry no `Q8_0` tensor at all; the Mixtral
//! (MoE) checkpoint is the only one of the three where llama.cpp's own
//! `Q4_K_S` quantizer bumped `attn_k`/`attn_v` to `Q8_0`
//! (`proxima_gguf::quant::policy`'s own doc on
//! `PrecisionPolicy::llama_cpp_q4_k_s_moe_8_expert`) -- 64 tensors total,
//! `blk.{0..31}.attn_k.weight`/`blk.{0..31}.attn_v.weight`.
//!
//! `Q8_0` is a flat 32-element block with no super-block structure at all --
//! genuinely different in KIND from `Q4_K`/`Q5_K`/`Q6_K`'s shared 256-element
//! super-block, not a widening or narrowing of one (see
//! `omega::msl::Q8_0_UNPACK_MSL`'s own doc). `blk.0.attn_k.weight`'s `k=4096`
//! is a whole multiple of 256, so this op now takes the row-blocked fast
//! path (`classify_packed_row_block` whitelists `Q8_0` alongside the
//! K-quants; eight contiguous `Q8_0` blocks span exactly one K-quant
//! super-block's 256 elements -- see `codec_row_block_step_bytes`'s own
//! doc) rather than the fully generic per-element path this test exercised
//! before that landing -- this test proves the fast path is bit-correct
//! against real checkpoint bytes, the same contract
//! `q4k`/`q5k`/`q6k_real_checkpoint_parity.rs` prove for their own codec.
//!
//! Fails, naming the env var, when the var is unset or the file or tensor is absent --
//! matching `q6k_real_checkpoint_parity.rs`'s own posture, which this file's
//! fixture-reading code restates rather than shares across the
//! integration-test-binary boundary.

#![cfg(all(feature = "metal", target_os = "macos"))]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::io::{Read, Seek, SeekFrom};

use proxima_gguf::checkpoint_resolver::{MOE_BYTES, MOE_ENV, MOE_FILE};
use proxima_gguf::parser::{GgufEvent, GgufParser};
use proxima_gguf::pipe::ParsedGguf;
use proxima_gguf::quant::q8_0;
use proxima_gguf::types::GgmlType;
use proxima_numeric::codec::Codec;
use proxima_numeric::{DType, NumericPolicy};
use proxima_tensor::test_support::Lcg;
use proxima_tensor::{
    Extent, IndexMap, Keep, NodeId, Op, QuantizedBlock, Reduce, ReduceInit, ScalarOp, append,
    evaluate, map,
};

fn moe_checkpoint_path() -> String {
    proxima_gguf::checkpoint_resolver::require_checkpoint(MOE_ENV, MOE_FILE, MOE_BYTES)
        .display()
        .to_string()
}

fn real_gguf_header(path: &std::path::Path) -> Option<(ParsedGguf, u64, std::fs::File)> {
    let mut file = std::fs::File::open(path).ok()?;
    let file_len = file.metadata().ok()?.len();

    let mut prefix_len = 1usize << 20;
    loop {
        let mut buf = vec![0u8; prefix_len];
        file.seek(SeekFrom::Start(0)).expect("seek to start");
        let read = file.read(&mut buf).expect("read gguf prefix");
        buf.truncate(read);

        if let Ok((parser, events)) = GgufParser::new().push(&buf) {
            let mut version = None;
            let mut metadata = Vec::new();
            let mut tensors = Vec::new();
            let mut completion = None;
            for event in events {
                match event {
                    GgufEvent::Header {
                        version: version_value,
                        ..
                    } => version = Some(version_value),
                    GgufEvent::Metadata { key, value } => metadata.push((key, value)),
                    GgufEvent::Tensor(tensor) => tensors.push(tensor),
                    GgufEvent::Complete {
                        data_offset,
                        alignment,
                    } => {
                        completion = Some((data_offset, alignment));
                    }
                }
            }
            if let (Some(version), Some((data_offset, alignment))) = (version, completion) {
                parser.finish().expect("parser reports complete and clean");
                let parsed = ParsedGguf {
                    version,
                    tensor_count: tensors.len() as u64,
                    kv_count: metadata.len() as u64,
                    metadata,
                    tensors,
                    data_offset,
                    alignment,
                };
                return Some((parsed, file_len, file));
            }
        }
        if prefix_len as u64 >= file_len {
            return None;
        }
        prefix_len *= 2;
    }
}

fn real_tensor_bytes(
    file: &mut std::fs::File,
    parsed: &ParsedGguf,
    file_len: u64,
    name: &str,
    expect_type: GgmlType,
) -> (Vec<u8>, usize, usize) {
    let tensor = parsed
        .tensors
        .iter()
        .find(|candidate| candidate.name == name)
        .unwrap_or_else(|| {
            panic!("tensor {name} is absent from the checkpoint named by PROXIMA_MIXTRAL_GGUF")
        });
    if tensor.ggml_type != expect_type {
        panic!(
            "tensor {name} is {:?} in the checkpoint named by PROXIMA_MIXTRAL_GGUF, not {expect_type:?}",
            tensor.ggml_type
        );
    }
    let in_dim = tensor.dims[0] as usize;
    let out_dim = tensor.dims[1] as usize;
    let range = parsed
        .tensor_data_range(tensor, file_len)
        .expect("tensor byte range within file bounds");
    let mut buf = vec![0u8; (range.end - range.start) as usize];
    file.seek(SeekFrom::Start(range.start))
        .expect("seek to tensor data");
    file.read_exact(&mut buf)
        .expect("read exact tensor byte range");
    (buf, in_dim, out_dim)
}

/// `[rows, k] x [k, 1] -> [rows, 1]`, `weight_dtype` distinguishing "packed
/// bytes" (`UInt8`) from the dequantized `f32` oracle -- same shape
/// `q6k_real_checkpoint_parity.rs`'s own `matmul_program` builds, restated
/// here since this is a standalone integration test binary.
fn matmul_program(rows: u32, k: u32, weight_dtype: DType) -> (Vec<Op>, NodeId) {
    let mut program = Vec::new();
    let weight = append(
        &mut program,
        Op::Input {
            dtype: weight_dtype,
            shape: vec![Extent::Static(rows), Extent::Static(k)],
            name: None,
        },
    );
    let activation = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![Extent::Static(k), Extent::Static(1)],
            name: None,
        },
    );
    let product = append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Multiply,
            operands: vec![
                (weight, IndexMap::Affine(map::projection(3, &[0, 2]))),
                (activation, IndexMap::Affine(map::projection(3, &[2, 1]))),
            ],
            name: None,
        },
    );
    let sum = append(
        &mut program,
        Op::Reduce(Reduce {
            dtype: DType::FLOAT32,
            body: ScalarOp::Add,
            init: ReduceInit::Zero,
            operand: product,
            in_map: IndexMap::Affine(map::projection(3, &[0, 1, 2])),
            out_map: IndexMap::Affine(map::projection(3, &[0, 1])),
            keep: Keep::Reduce,
            name: Some("q8_0_real_matmul".into()),
        }),
    );
    (program, sum)
}

/// `blk.0.attn_k.weight` is 4096 x 1024 (`embedding x kv_dim`) in this
/// checkpoint; running the full 1024 rows on a device parity test is
/// unnecessary to prove the unpack is bit-correct, so this takes a prefix of
/// rows (each row's packed bytes are contiguous, so a byte-level prefix
/// slice is exactly a row-count prefix).
const ROWS_TO_CHECK: usize = 64;

#[test]
fn metal_matmul_on_real_attn_k_q8_0_bytes_matches_the_dequantized_f32_cpu_path() {
    let path_buf = moe_checkpoint_path();
    let path = std::path::Path::new(&path_buf);
    let (parsed, file_len, mut file) = real_gguf_header(path).unwrap_or_else(|| {
        panic!("PROXIMA_MIXTRAL_GGUF names a gguf the parser rejects: re-stage the checkpoint")
    });
    let (weight_bytes, in_dim, out_dim) = real_tensor_bytes(
        &mut file,
        &parsed,
        file_len,
        "blk.0.attn_k.weight",
        GgmlType::Q8_0,
    );

    let blocks_per_row = in_dim / q8_0::QK8_0;
    assert_eq!(
        blocks_per_row * q8_0::QK8_0,
        in_dim,
        "blk.0.attn_k.weight's in_dim is a whole number of Q8_0 blocks"
    );
    let row_bytes = blocks_per_row * q8_0::BLOCK_BYTES;
    assert_eq!(
        weight_bytes.len(),
        row_bytes * out_dim,
        "blk.0.attn_k.weight byte length matches its declared shape"
    );

    let rows = ROWS_TO_CHECK.min(out_dim);
    let sliced_weight = &weight_bytes[..rows * row_bytes];

    let mut lcg = Lcg(2026);
    let activation: Vec<f32> = (0..in_dim).map(|_| lcg.next_unit() * 4.0 - 2.0).collect();

    let mut dequantized = vec![0.0f32; rows * in_dim];
    for (row_blocks, row_f32) in sliced_weight
        .chunks_exact(row_bytes)
        .zip(dequantized.chunks_exact_mut(in_dim))
    {
        q8_0::dequantize(row_blocks, row_f32).expect("a whole number of q8_0 blocks per row");
    }

    let (packed_program, packed_sum) = matmul_program(rows as u32, in_dim as u32, DType::UINT8);
    let metal = omega::execute(
        &packed_program,
        &[],
        &[
            QuantizedBlock::Packed {
                codec: Codec::Q8_0,
                bytes: sliced_weight,
            },
            QuantizedBlock::Float32(&activation),
        ],
        &[packed_sum],
        NumericPolicy::default(),
    )
    .expect("metal executes a packed q8_0 matmul on real blk.0.attn_k.weight bytes");

    let (f32_program, f32_sum) = matmul_program(rows as u32, in_dim as u32, DType::FLOAT32);
    let cpu = evaluate(&f32_program, &[], &[&dequantized, &activation], &[f32_sum])
        .expect("dequantized f32 cpu matmul evaluates");

    let actual = metal.root();
    let expected = cpu.root();
    assert_eq!(actual.len(), rows, "degenerate gate: no outputs compared");
    assert_eq!(actual.len(), expected.len());

    let mut max_diff = 0.0f32;
    for (&got, &want) in actual.iter().zip(expected.iter()) {
        assert!(got.is_finite(), "metal produced a non-finite value: {got}");
        max_diff = max_diff.max((got - want).abs());
    }
    let max_magnitude = expected
        .iter()
        .map(|value| value.abs())
        .fold(0.0f32, f32::max);
    let relative = max_diff / max_magnitude;
    eprintln!(
        "real blk.0.attn_k.weight (Q8_0, {rows} of {out_dim} rows, k={in_dim}) metal vs dequantized-f32 cpu: \
         max_diff={max_diff} max_magnitude={max_magnitude} relative={relative}"
    );
    assert!(
        relative < 1e-5,
        "packed unpack disagrees with the dequantized reference on REAL checkpoint bytes: \
         relative={relative} max_diff={max_diff}"
    );
}
