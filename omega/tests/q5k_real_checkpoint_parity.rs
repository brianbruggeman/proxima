//! Device parity for `Q5_K`, on the REAL bytes `blk.0.ffn_down.weight`
//! carries in `openchat-3.5-1210.Q4_K_S.gguf` -- not synthetic, per
//! guiding-principles §9. `blk.{n}.attn_v.weight`/`blk.{n}.ffn_down.weight`
//! (4 layers each) are this checkpoint's only `Q5_K` tensors
//! (`proxima-tensor/docs/discipline.md`'s own inventory: `Q4_K x217, F32
//! x65, Q5_K x8, Q6_K x1`), and ROW 92's isolated per-op profiling measured
//! those 8 ops at ~56.86ms of a decode step's GPU time -- over half of it --
//! because the loader dequantized them to f32 before Metal ever saw them.
//! This is the shape this landing exists for.
//!
//! Fails, naming the env var, when the var is unset or the file or tensor is absent --
//! matching `q6k_real_checkpoint_parity.rs`'s own posture, which this
//! file's fixture-reading code restates rather than shares across the
//! integration-test-binary boundary.

#![cfg(all(feature = "metal", target_os = "macos"))]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::io::{Read, Seek, SeekFrom};

use proxima_gguf::parser::{GgufEvent, GgufParser};
use proxima_gguf::pipe::ParsedGguf;
use proxima_gguf::quant::q5_k;
use proxima_gguf::types::GgmlType;
use proxima_numeric::codec::Codec;
use proxima_tensor::test_support::Lcg;
use proxima_tensor::{Extent, IndexMap, Keep, NodeId, Op, QuantizedBlock, Reduce, ReduceInit, ScalarOp, append, evaluate, map};
use proxima_numeric::{DType, NumericPolicy};

fn real_openchat_gguf_path() -> String {
    std::env::var("PROXIMA_OPENCHAT_GGUF").unwrap_or_default()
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
        .unwrap_or_else(|| panic!("tensor {name} is absent from the checkpoint named by PROXIMA_OPENCHAT_GGUF"));
    if tensor.ggml_type != expect_type {
        panic!(
            "tensor {name} is {:?} in the checkpoint named by PROXIMA_OPENCHAT_GGUF, not {expect_type:?}",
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
            name: Some("q5k_real_matmul".into()),
        }),
    );
    (program, sum)
}

/// `blk.0.ffn_down.weight` is 14336 x 4096 (`feed_forward x embedding`) in
/// this checkpoint (`proxima-tensor/docs/discipline.md` ROW 63); running
/// the full 14336 rows on a device parity test is unnecessary to prove the
/// unpack is bit-correct, so this takes a prefix of rows (each row's packed
/// bytes are contiguous, so a byte-level prefix slice is exactly a
/// row-count prefix).
const ROWS_TO_CHECK: usize = 64;

/// Shared body for both tests below -- both exercise the same
/// paired-nibble `q5k_pair_dot` body `push_packed_row_blocked_body` selects
/// by structure (`Codec::supports_pair_dot`) whenever the reduce is a
/// plain `Float32` product, at two tolerances: the looser 1e-4 bound names
/// the tolerance the paired body's four-interleaved-sub-block-partial
/// accumulation order actually needs against the scalar-oracle CPU path,
/// while the tighter 1e-5 bound is the regression floor this real
/// checkpoint has measured under since before the paired body existed.
fn run_real_ffn_down_parity(relative_tolerance: f32) {
    let path_buf = real_openchat_gguf_path();
    let path = std::path::Path::new(&path_buf);
    let (parsed, file_len, mut file) = real_gguf_header(path).unwrap_or_else(|| {
        panic!("PROXIMA_OPENCHAT_GGUF is not set or names a missing or unparseable gguf: export it as the checkpoint path")
    });
    let (weight_bytes, in_dim, out_dim) = real_tensor_bytes(
        &mut file,
        &parsed,
        file_len,
        "blk.0.ffn_down.weight",
        GgmlType::Q5_K,
    );

    let blocks_per_row = in_dim / q5_k::QK_K;
    assert_eq!(
        blocks_per_row * q5_k::QK_K,
        in_dim,
        "blk.0.ffn_down.weight's in_dim is a whole number of Q5_K super-blocks"
    );
    let row_bytes = blocks_per_row * q5_k::BLOCK_BYTES;
    assert_eq!(
        weight_bytes.len(),
        row_bytes * out_dim,
        "blk.0.ffn_down.weight byte length matches its declared shape"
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
        q5_k::dequantize(row_blocks, row_f32).expect("a whole number of q5_k super-blocks per row");
    }

    let (packed_program, packed_sum) = matmul_program(rows as u32, in_dim as u32, DType::UINT8);
    let metal = omega::execute(
        &packed_program,
        &[],
        &[
            QuantizedBlock::Packed {
                codec: Codec::Q5K,
                bytes: sliced_weight,
            },
            QuantizedBlock::Float32(&activation),
        ],
        &[packed_sum],
        NumericPolicy::default(),
    )
    .expect("metal executes a packed q5_k matmul on real blk.0.ffn_down.weight bytes");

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
        "real blk.0.ffn_down.weight (Q5_K, {rows} of {out_dim} rows, k={in_dim}) metal vs dequantized-f32 cpu: \
         max_diff={max_diff} max_magnitude={max_magnitude} relative={relative}"
    );
    assert!(
        relative < relative_tolerance,
        "packed unpack disagrees with the dequantized reference on REAL checkpoint bytes: \
         relative={relative} max_diff={max_diff} tolerance={relative_tolerance}"
    );
}

#[test]
#[ignore = "needs PROXIMA_OPENCHAT_GGUF: a host checkpoint file; run with --run-ignored only"]
fn metal_matmul_on_real_ffn_down_q5k_bytes_matches_the_dequantized_f32_cpu_path() {
    run_real_ffn_down_parity(1e-5);
}

/// The `plain_product` paired-nibble body's own tolerance
/// (`msl.rs`'s `Q5K_PAIR_DOT_MSL`/`q5k_pair_dot`), checked against
/// `proxima_gguf::quant::q5_k::dequantize` + `evaluate` at the tolerance the
/// task's own gate names (1e-4), one order of magnitude looser than the
/// 1e-5 test above because the paired body accumulates across four
/// interleaved sub-block partials rather than one running sum -- a
/// different but equally valid floating-point summation order, not a
/// correctness regression.
#[test]
#[ignore = "needs PROXIMA_OPENCHAT_GGUF: a host checkpoint file; run with --run-ignored only"]
fn q5k_pair_dot_matmul_on_real_ffn_down_q5k_bytes_matches_the_dequantized_f32_cpu_path() {
    run_real_ffn_down_parity(1e-4);
}
