//! Intervention 5 (`RUN.md`, section "Intervention 5"): the packed-row-
//! blocked reduce renderer's rows-per-simdgroup count is now a runtime
//! parameter (`PROXIMA_PACKED_ROWS=8`, default 4 = today's emit --
//! `omega/src/msl/executes.rs`'s `Executes::packed_rows`, which `lower` writes onto the op).
//! This gate proves widening the row group changes no arithmetic: for every
//! shape below, `rows=8` must produce BIT-EXACT (`to_bits()`) output
//! against `rows=4` on the same real-data-shaped Q4_0 weights/activations --
//! not merely close, since widening only adds independent per-lane row
//! chains, it must never reorder an existing row's accumulation
//! (`push_packed_row_blocked_body`'s own doc on the change).

#![cfg(all(feature = "metal", target_os = "macos"))]
#![allow(clippy::unwrap_used, clippy::expect_used)]

mod fixture_format;
#[path = "fixture_format/scale.rs"]
mod scale;
use proxima_numeric::decode::HostElement;

use proxima_numeric::{DType, NumericPolicy};
use proxima_tensor::test_support::Lcg;
use proxima_tensor::{
    Extent, IndexMap, Keep, NodeId, Op, QuantizedBlock, Reduce, ReduceInit, ScalarOp, append,
    projection,
};

#[test]
fn affine_runs_match_integer_products_on_device() {
    let fold = omega::sized::PACKED_ROW_ACTIVATION_GROUP as usize;
    for tokens in [1, 2, 3, 4, fold + 1, fold * 2, fold * 2 + 1] {
        affine_product::<1536, 256>(tokens);
        temp_env::with_var("PROXIMA_PACKED_K_SPLIT", Some("8"), || {
            affine_product::<4096, 128>(tokens);
        });
    }
}

#[cfg(feature = "metal-tiled-gemm")]
#[test]
fn staged_affine_runs_match_integer_products_on_device() {
    temp_env::with_var("PROXIMA_TILED_GEMM_AFFINE", Some("1"), || {
        affine_product::<512, 256>(64);
        let wide = proxima_numeric::float_layout::HARDWARE.into_iter()
            .find(|layout| usize::from(layout.width()) == size_of::<HostElement>() * u8::BITS as usize)
            .unwrap();
        temp_env::with_var("PROXIMA_GROUPED_GEMM_DEQUANT_OUT", Some(wide.name().unwrap()), || {
            affine_product::<512, 256>(64);
        });
    });
}

fn affine_product<const K: usize, const ROWS: usize>(tokens: usize) {
    use proxima_numeric::block_layout::BlockLayout;
    const GROUP: usize = 128;
    let (program, sum) = projection_program(K as u32, ROWS as u32, tokens as u32);
    let activation: Vec<_> = (0..K * tokens).map(|i| (i % 7) as HostElement - 3.).collect();
    for bits in [4u8, 6, 8] {
        let layout = BlockLayout::group_affine(bits, GROUP as u16, scale::prefix(size_of::<u16>())).unwrap();
        let codec = omega::Codec::Block(layout);
        let shapes = proxima_tensor::infer(&program, &[]).unwrap();
        let mut bound: Vec<_> = proxima_tensor::bind(&program, &shapes, &[sum], NumericPolicy::llama_relaxed())
            .unwrap()
            .into_iter()
            .map(|op| fixture_format::reading_packed(op, NodeId(0), codec))
            .collect();
        proxima_tensor::correct_packed_matmul_layouts(&mut bound).unwrap();
        let reduce = bound.iter().find(|op| op.node == sum).unwrap();
        let kernel = omega::emit(reduce, NumericPolicy::llama_relaxed()).unwrap();
        if K == 512 {
            assert!(kernel.source.contains("omega_affine_decode"), "{bits}-bit tile missing");
            let byte_codes = u32::from(bits) == u8::BITS;
            assert_eq!(kernel.source.contains("packed_uchar4 *)tile_bytes)[i]"), byte_codes);
            assert_eq!(kernel.source.contains("tile_codes["), !byte_codes);
        } else {
            let run = match bits {
                4 => "uint bits = uint(*(device const ushort *)codes)",
                6 => "packed_ushort2 *)(codes - odd)",
                8 => "uint bits = *(device const uint *)codes",
                _ => unreachable!(),
            };
            let paired = bits == 6 && matches!(tokens, 2 | 3) && K == 1536;
            let wide = match bits {
                6 if paired => "packed_ushort3 *)codes",
                6 => "packed_uint3 *)codes",
                8 if tokens > 1 => "packed_uchar4 *)codes",
                8 => "packed_uint4 *)codes",
                _ => run,
            };
            assert!(kernel.source.contains(run) || kernel.source.contains(wide), "{bits}-bit run missing");
            if !kernel.source.contains("packed_uchar4 *)codes") {
                assert_eq!(kernel.source.contains("as_type<uchar4>(bits)"), bits == u8::BITS as u8);
                assert_eq!(kernel.source.contains("uint4(bits) >>"), bits != u8::BITS as u8);
            }
            assert_eq!(
                kernel.source.contains("dot(hi[s], high)"),
                paired || (tokens > 1 && bits == 8),
                "paired byte sweep for {bits}-bit K={K}, tokens={tokens}",
            );
            assert_eq!(
                kernel.source.contains("dot(activation[s], values)"),
                tokens > 1 && bits != 8 && !paired,
                "single-run activation reuse for {bits}-bit K={K}, tokens={tokens}",
            );
            if K == 4096 {
                assert!(kernel.source.contains("long(sgitg)") || kernel.source.contains("wave = sgitg +"),
                    "unsplit {bits}-bit, {tokens} rows");
            }
            assert_eq!(kernel.source.contains("sumf[s][q] += dot"), tokens > 1);
            let strict = omega::emit(reduce, NumericPolicy::bit_exact()).unwrap();
            assert!(!strict.source.contains(run) && !strict.source.contains(wide), "strict fold reordered");
        }
        let mut packed = Vec::new();
        let mut expected = vec![HostElement::default(); ROWS * tokens];
        for row in 0..ROWS {
            for index in 0..K {
                if index % GROUP == 0 {
                    packed.extend(0x3f80u16.to_le_bytes());
                    packed.extend(0xbf80u16.to_le_bytes());
                }
                let code = (index * 11 + row) % (1 << bits);
                for token in 0..tokens {
                    expected[token * ROWS + row] += activation[token * K + index] * (code as HostElement - 1.);
                }
                for bit in 0..usize::from(bits) {
                    let shift = (index * usize::from(bits) + bit) % 8;
                    if shift == 0 {
                        packed.push(0u8);
                    }
                    *packed.last_mut().unwrap() |= (((code >> bit) & 1) << shift) as u8;
                }
            }
        }
        let blocks = [
            QuantizedBlock::Packed { codec, bytes: &packed },
            QuantizedBlock::from(activation.as_slice()),
        ];
        let plan = omega::plan(&program, &[], &blocks, &[sum], NumericPolicy::llama_relaxed()).unwrap();
        let output = omega::execute_plan(&plan, &blocks).unwrap();
        assert_eq!(output.root(), expected.as_slice(), "{bits}-bit");
    }
}

#[test]
fn dense_cooperative_folds_match_integer_products_on_device() {
    let policy = NumericPolicy::llama_relaxed();
    const M: usize = 3;
    for (k, n, marker) in [
        (16, 257, "out[dest] = sum;"),
        (128, 132, "part = simd_sum(sum)"),
        (2048, 256, "uint stripe = lane %"),
    ] {
        let (mut program, sum) = projection_program(k as u32, n as u32, M as u32);
        let [Op::Input { shape, dtype, .. }, _, Op::Elementwise { operands, .. }, Op::Reduce(reduce)] =
            program.as_mut_slice() else { unreachable!() };
        *dtype = proxima_numeric::NumericFormat::host_element().to_dtype().unwrap();
        shape.swap(0, 1);
        operands[1].1 = IndexMap::Affine(projection(3, &[0, 1]));
        reduce.out_map = IndexMap::Affine(projection(3, &[0, 2]));
        let shapes = proxima_tensor::infer(&program, &[]).unwrap();
        let bound = proxima_tensor::bind(&program, &shapes, &[sum], policy).unwrap();
        let op = bound.iter().find(|op| op.node == sum).unwrap();
        let kernel = omega::emit(op, policy).unwrap();
        assert!(kernel.source.contains(marker), "missing {marker} for {k}x{n}");
        assert!(!omega::emit(op, NumericPolicy::bit_exact()).unwrap().source.contains(marker));
        let w: Vec<_> = (0..k * n).map(|i| (i % 11) as HostElement - 5.).collect();
        let x: Vec<_> = (0..M * k).map(|i| (i % 7) as HostElement - 3.).collect();
        let inputs = [QuantizedBlock::from(w.as_slice()), QuantizedBlock::from(x.as_slice())];
        let plan = omega::plan(&program, &[], &inputs, &[sum], policy).unwrap();
        let output = omega::execute_plan(&plan, &inputs).unwrap();
        assert_eq!(output.root().len(), M * n);
        for (i, &actual) in output.root().iter().enumerate() {
            let expected: HostElement = (0..k).map(|j| x[i / n * k + j] * w[j * n + i % n]).sum();
            assert_eq!(actual, expected, "output {i} for {k}x{n}");
        }
    }
}

fn random_vec(seed: u64, count: usize) -> Vec<f32> {
    let mut lcg = Lcg(seed);
    (0..count).map(|_| lcg.next_unit()).collect()
}

/// `[out_dim, in_dim] x [tokens=1, in_dim] -> [1, out_dim]` -- a plain
/// matvec, the same shape family `packed_row_multi_activation_parity.rs`
/// builds, single activation row so the plain row-blocked arm (not the
/// multi-activation fold) is what dispatches.
fn matvec_program(in_dim: u32, out_dim: u32) -> (Vec<Op>, NodeId) {
    projection_program(in_dim, out_dim, 1)
}

fn projection_program(in_dim: u32, out_dim: u32, tokens: u32) -> (Vec<Op>, NodeId) {
    let mut program = Vec::new();
    let weight = append(
        &mut program,
        Op::Input {
            dtype: DType::UINT8,
            shape: vec![Extent::Static(out_dim), Extent::Static(in_dim)],
            name: None,
        },
    );
    let activation = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![Extent::Static(tokens), Extent::Static(in_dim)],
            name: None,
        },
    );
    let product = append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Multiply,
            operands: vec![
                (weight, IndexMap::Affine(projection(3, &[1, 2]))),
                (activation, IndexMap::Affine(projection(3, &[0, 2]))),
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
            in_map: IndexMap::Affine(projection(3, &[0, 1, 2])),
            out_map: IndexMap::Affine(projection(3, &[0, 1])),
            keep: Keep::Reduce,
            name: None,
        }),
    );
    (program, sum)
}

fn pack_rows(rows: &[Vec<f32>], in_dim: usize) -> Vec<u8> {
    let blocks_per_row = in_dim / proxima_gguf::quant::q4_0::QK4_0;
    let mut packed =
        vec![0u8; rows.len() * blocks_per_row * proxima_gguf::quant::q4_0::BLOCK_BYTES];
    for (row, row_packed) in rows
        .iter()
        .zip(packed.chunks_exact_mut(blocks_per_row * proxima_gguf::quant::q4_0::BLOCK_BYTES))
    {
        proxima_gguf::quant::q4_0::quantize(row, row_packed).unwrap();
    }
    packed
}

/// Runs the matvec once under the given `PROXIMA_PACKED_ROWS` env value
/// (`None` = unset, today's default) and returns the raw output bit
/// patterns -- `to_bits()`, not the floats, so a caller compares for exact
/// equality rather than a tolerance band.
fn run_bits(in_dim: usize, out_dim: usize, seed: u64, packed_rows_env: Option<&str>) -> Vec<u32> {
    let rows: Vec<Vec<f32>> = (0..out_dim)
        .map(|row| random_vec(seed + row as u64, in_dim))
        .collect();
    let packed = pack_rows(&rows, in_dim);
    let activation = random_vec(seed + 9973, in_dim);
    let (program, sum) = matvec_program(in_dim as u32, out_dim as u32);
    let blocks = [
        QuantizedBlock::Packed {
            codec: omega::Codec::Q4_0,
            bytes: &packed,
        },
        QuantizedBlock::Float32(&activation),
    ];

    let output = temp_env::with_var("PROXIMA_PACKED_ROWS", packed_rows_env, || {
        let plan = omega::plan(&program, &[], &blocks, &[sum], NumericPolicy::default())
            .expect("metal plans the matvec");
        omega::execute_plan(&plan, &blocks).expect("metal runs the matvec on a real device")
    });
    output.root().iter().map(|value| value.to_bits()).collect()
}

/// One `(K, rows)` case: `rows=8` must reproduce `rows=4`'s output
/// bit-for-bit. `rows` here is the OUTPUT row count (`out_dim`), matching
/// the brief's naming; each lane's per-row accumulation order is unchanged
/// by widening (same `q4_0_pair_dot` sequence, same `simd_sum`), so any
/// bit divergence means the widening reordered arithmetic, not merely lost
/// precision.
fn assert_rows4_and_rows8_bit_exact(k: usize, rows: usize, seed: u64) {
    let baseline = run_bits(k, rows, seed, None);
    let widened = run_bits(k, rows, seed, Some("8"));
    assert_eq!(
        baseline.len(),
        rows,
        "degenerate gate: K={k} rows={rows} baseline produced the wrong element count"
    );
    assert_same_accumulation(k, rows, &baseline, &widened);
}

fn assert_same_accumulation(k: usize, rows: usize, baseline: &[u32], widened: &[u32]) {
    assert_eq!(
        baseline, widened,
        "K={k} rows={rows}: PROXIMA_PACKED_ROWS=8 produced different bits than the rows=4 \
         default -- widening rows-per-simdgroup must not reorder any row's accumulation"
    );
}

#[test]
fn k1536_rows2048_bit_exact_across_row_group_widths() {
    assert_rows4_and_rows8_bit_exact(1536, 2048, 11);
}

#[test]
fn k2048_rows1536_bit_exact_across_row_group_widths() {
    assert_rows4_and_rows8_bit_exact(2048, 1536, 23);
}

#[test]
fn k1536_rows6144_bit_exact_across_row_group_widths() {
    assert_rows4_and_rows8_bit_exact(1536, 6144, 37);
}

#[test]
fn k1536_rows256_bit_exact_across_row_group_widths() {
    assert_rows4_and_rows8_bit_exact(1536, 256, 53);
}

#[test]
fn k6144_rows1536_bit_exact_across_row_group_widths() {
    assert_rows4_and_rows8_bit_exact(6144, 1536, 71);
}

/// Zero-diff proof: with `PROXIMA_PACKED_ROWS` unset, the default emit for
/// node 94's own shape (`K=1536`, `Q4_0`, plain-product reduce) renders to
/// `<rep>/intervention5/emitted_node94_shape.metal` -- diffed by the run
/// record against the real captured production kernel
/// (`<rep>/capture/pipeline_9e2c4d844cac82c2.metal`), not asserted by a
/// hand-copied string literal, so the proof is an actual `diff`, not a
/// second transcription that could itself drift from either source.
#[test]
fn default_env_emits_node_94_shape_for_diffing_against_the_capture() {
    const IN_DIM: usize = 1536;
    const OUT_ROWS: usize = 2048;
    let rows: Vec<Vec<f32>> = (0..OUT_ROWS)
        .map(|row| random_vec(61 + row as u64, IN_DIM))
        .collect();
    let packed = pack_rows(&rows, IN_DIM);
    let (program, sum) = matvec_program(IN_DIM as u32, OUT_ROWS as u32);
    let shapes = proxima_tensor::infer(&program, &[]).expect("the synthetic program infers");
    let bound = proxima_tensor::bind(&program, &shapes, &[sum], NumericPolicy::default())
        .expect("the synthetic program binds");
    let mut bound: Vec<_> = bound
        .into_iter()
        .map(|op| fixture_format::reading_packed(op, NodeId(0), omega::Codec::Q4_0))
        .collect();
    proxima_tensor::correct_packed_matmul_layouts(&mut bound)
        .expect("packed operands address at their native layout");
    let resolved = bound
        .iter()
        .find(|op| op.node == sum)
        .expect("the reduce node is bound");

    let source = temp_env::with_var("PROXIMA_PACKED_ROWS", None::<&str>, || {
        omega::emit(resolved, NumericPolicy::default())
            .expect("the synthetic program emits")
            .source
    });
    let _ = &packed;

    let native_body_selected = cfg!(feature = "metal-q4_0-native");
    if native_body_selected {
        assert!(
            source.contains("sumy * -8.0f") && !source.contains("q4_0_pair_dot(blk"),
            "node 94's shape must take ggml's inline Q4_0 dot under metal-q4_0-native:\n{source}"
        );
    } else {
        assert!(
            source.contains("q4_0_pair_dot(blk") && !source.contains("sumy * -8.0f"),
            "node 94's shape must take the batched Q4_0 pair-dot arm:\n{source}"
        );
    }
    assert!(
        !source.contains("sgitg") && !source.contains("partial_sums["),
        "node 94's shape is one simdgroup per row group:\n{source}"
    );
    let scratch = tempfile::tempdir().expect("scratch dir creates");
    let out_dir = std::env::var_os("PROXIMA_EMITTED_MSL_OUT")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| scratch.path().to_path_buf());
    std::fs::create_dir_all(&out_dir).expect("output dir creates");
    let out_path = out_dir.join("emitted_node94_shape.metal");
    std::fs::write(&out_path, &source).expect("emitted source writes to the output dir");
}

/// Tail case: `rows=1540` is not a multiple of 8 (or of 4) -- proves the
/// `ceil(rows/8)` grid still covers every row and the tail threadgroups'
/// extra idle lanes (rows 1537..1540 alone in their group of 8) do not
/// corrupt output for the rows that DO share a group.
#[test]
fn k1536_rows1540_tail_not_divisible_by_eight_bit_exact() {
    assert_rows4_and_rows8_bit_exact(1536, 1540, 89);
}
