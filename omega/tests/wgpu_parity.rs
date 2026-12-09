//! GPU-vs-CPU parity gate for the portable `wgpu`/WGSL backend
//! (`omega::wgpu_driver`, reached through `omega::backend` exactly the way
//! `backend_parity.rs` reaches Metal), run through the SAME
//! `plan_named`/`execute_plan_named` wrapper.
//!
//! # `two_layer_mlp_fixture` vs `support::real_forward_fixture`
//!
//! The standalone two-layer MLP below (`matmul -> erf -> matmul -> tanh ->
//! cumsum`) predates gather landing in `crate::wgsl` — it was written to
//! stay entirely inside the op set v1 covered at the time (elementwise +
//! `Keep::Reduce` + `Keep::Scan`, no gather), while still exercising every
//! kernel shape that set covers. It stays as a smaller, focused fixture for
//! exactly those shapes. `the_full_mistral_cached_forward_runs_on_wgpu_at_cpu_parity`
//! below now also runs `support::real_forward_fixture` — the same full
//! cached-attention transformer forward `backend_parity.rs` runs against
//! Metal — since `crate::wgsl` gained the gather bindings
//! (`embedding_lookup_runs_on_wgpu_at_cpu_parity_for_integer_valued_inputs`
//! below proves that landed).

#![cfg(all(feature = "cpu", feature = "wgpu-backend"))]
// every expect below runs against data this test just built or a real
// device call; a failure there IS the test failing, not a case to recover.
#![allow(clippy::unwrap_used, clippy::expect_used)]

mod support;
use support::{as_named_blocks, real_forward_fixture};

use omega::Codec;
use omega::backend::{BackendError, Engine, GpuDriver, execute_plan_named, plan_named};
use proxima_numeric::NumericPolicy;

/// `reduce-epilogue-fusion`'s bind-time pass fuses ANY sole elementwise
/// consumer of a reduce, program-wide. `render_reduce`/
/// `render_reduce_cooperative` (this crate's `Keep::Reduce` renderers) fold
/// the resulting `BoundOpKind::Reduce::epilogue_body` into their output write
/// now (`crate::wgsl::push_reduce_epilogue_write`, ROW 294) -- see
/// `wgsl_reduce_epilogue_fusion_parity.rs` for the dedicated parity gate.
/// `render_scan` has no such write hook yet (`crate::wgsl::validate`'s own
/// gate, the same "no renderer, reject" contract Metal's own tiled-GEMM gap
/// takes), so this helper still exists for the one shape a fusion candidate
/// could theoretically land on a scan. Not a wgpu regression: a caller
/// treats this as a named decline, same shape this file's own adapter-limit
/// skips already take.
fn is_epilogue_rejection(error: &BackendError) -> bool {
    error.to_string().contains("fused epilogue")
}
use proxima_tensor::test_support::Lcg;
use proxima_tensor::{AxisIndex, AxisTerm, Extent, IndexMap, IndexPattern, Keep, NodeId, Op, QuantizedBlock, Reduce, ReduceInit, ScalarOp, TensorError, append, map, projection};
use proxima_numeric::{DType};

const BATCH: u32 = 4;
const IN_FEATURES: u32 = 8;
const HIDDEN: u32 = 16;
const OUT_FEATURES: u32 = 8;

/// `m`/`k`/`n` name the matmul shape for callers' readability; the
/// projections below encode it structurally, so the function itself never
/// reads them.
fn append_matmul(
    program: &mut Vec<Op>,
    lhs: NodeId,
    rhs: NodeId,
    _m: u32,
    _k: u32,
    _n: u32,
) -> NodeId {
    let product = append(
        program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Multiply,
            operands: vec![
                (lhs, IndexMap::Affine(map::projection(3, &[0, 2]))),
                (rhs, IndexMap::Affine(map::projection(3, &[2, 1]))),
            ],
            name: None,
        },
    );
    append(
        program,
        Op::Reduce(Reduce {
            dtype: DType::FLOAT32,
            body: ScalarOp::Add,
            init: ReduceInit::Zero,
            operand: product,
            in_map: IndexMap::Affine(map::projection(3, &[0, 1, 2])),
            out_map: IndexMap::Affine(map::projection(3, &[0, 1])),
            keep: Keep::Reduce,
            name: Some("matmul".into()),
        }),
    )
}

/// `matmul(x, w1) -> erf -> matmul(_, w2) -> tanh -> cumsum(last axis)`,
/// entirely within `omega::wgsl`'s v1 op set — see the module doc.
fn two_layer_mlp_fixture() -> (Vec<Op>, NodeId) {
    let mut program = Vec::new();
    let x = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![Extent::Static(BATCH), Extent::Static(IN_FEATURES)],
            name: Some("x".into()),
        },
    );
    let w1 = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![Extent::Static(IN_FEATURES), Extent::Static(HIDDEN)],
            name: Some("w1".into()),
        },
    );
    let hidden = append_matmul(&mut program, x, w1, BATCH, IN_FEATURES, HIDDEN);
    let hidden_act = append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Erf,
            operands: vec![(hidden, IndexMap::Affine(map::projection(2, &[0, 1])))],
            name: None,
        },
    );
    let w2 = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![Extent::Static(HIDDEN), Extent::Static(OUT_FEATURES)],
            name: Some("w2".into()),
        },
    );
    let output = append_matmul(&mut program, hidden_act, w2, BATCH, HIDDEN, OUT_FEATURES);
    let output_act = append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Tanh,
            operands: vec![(output, IndexMap::Affine(map::projection(2, &[0, 1])))],
            name: None,
        },
    );
    let cumsum = append(
        &mut program,
        Op::Reduce(Reduce {
            dtype: DType::FLOAT32,
            body: ScalarOp::Add,
            init: ReduceInit::Zero,
            operand: output_act,
            in_map: IndexMap::Affine(map::projection(2, &[0, 1])),
            out_map: IndexMap::Affine(map::projection(2, &[0, 1])),
            keep: Keep::Scan,
            name: None,
        }),
    );
    (program, cumsum)
}

fn random_vec(seed: u64, count: usize) -> Vec<f32> {
    let mut lcg = Lcg(seed);
    (0..count).map(|_| lcg.next_unit()).collect()
}

#[test]
fn the_two_layer_mlp_runs_on_wgpu_at_cpu_parity() {
    let (program, _root) = two_layer_mlp_fixture();

    let x = random_vec(1, (BATCH * IN_FEATURES) as usize);
    let w1 = random_vec(2, (IN_FEATURES * HIDDEN) as usize);
    let w2 = random_vec(3, (HIDDEN * OUT_FEATURES) as usize);
    let named: Vec<(&str, QuantizedBlock<'_>)> = vec![
        ("x", QuantizedBlock::Float32(&x)),
        ("w1", QuantizedBlock::Float32(&w1)),
        ("w2", QuantizedBlock::Float32(&w2)),
    ];

    let mut cpu_plan = plan_named(
        Engine::Cpu,
        None,
        &program,
        &[],
        &named,
        &[],
        NumericPolicy::default(),
    )
    .expect("omega::backend plans the mlp on cpu");
    let cpu =
        execute_plan_named(&mut cpu_plan, &named).expect("omega::backend runs the mlp on cpu");

    let mut wgpu_plan = plan_named(
        Engine::Gpu,
        Some(GpuDriver::Wgpu),
        &program,
        &[],
        &named,
        &[],
        NumericPolicy::default(),
    )
    .expect("omega::backend plans the mlp on wgpu");
    let wgpu = match execute_plan_named(&mut wgpu_plan, &named) {
        Ok(wgpu) => wgpu,
        Err(error) if is_epilogue_rejection(&error) => {
            eprintln!("wgpu mlp parity: named decline -- {error}");
            return;
        }
        Err(error) => panic!("omega::backend runs the mlp on a real device: {error}"),
    };

    let expected = cpu.root();
    let actual = wgpu.root();
    assert_eq!(
        actual.len(),
        (BATCH * OUT_FEATURES) as usize,
        "degenerate gate: the cumsum output must be one row per batch element"
    );
    assert_eq!(actual.len(), expected.len());

    let mut max_diff = 0.0f32;
    for (&got, &want) in actual.iter().zip(expected.iter()) {
        assert!(
            got.is_finite(),
            "wgpu, via the wrapper, produced a non-finite value: {got}"
        );
        max_diff = max_diff.max((got - want).abs());
    }
    let max_magnitude = expected
        .iter()
        .map(|value| value.abs())
        .fold(0.0f32, f32::max);
    let relative = max_diff / max_magnitude.max(f32::MIN_POSITIVE);
    eprintln!(
        "wgpu mlp parity: max_diff={max_diff} max_magnitude={max_magnitude} relative={relative}"
    );
    assert!(
        relative < 1e-4,
        "omega::backend's cpu and wgpu arms disagree on the mlp: relative={relative} max_diff={max_diff}"
    );
}

/// `table[ids[s], d]` over iteration space `(s, d)` — the same program shape
/// `omega/tests/metal_parity.rs::embedding_lookup_program` runs against
/// Metal, now exercising [`crate::wgsl`]'s gather bindings (`Indices`/
/// `Fault`) through the portable wgpu driver.
fn embedding_lookup_program(vocab: u32, dim: u32, seq: u32, table_dtype: DType) -> Vec<Op> {
    let mut program = Vec::new();
    let table = append(
        &mut program,
        Op::Input {
            dtype: table_dtype,
            shape: vec![Extent::Static(vocab), Extent::Static(dim)],
            name: Some("table".into()),
        },
    );
    let ids = append(
        &mut program,
        Op::Input {
            dtype: DType::INT32,
            shape: vec![Extent::Static(seq)],
            name: Some("ids".into()),
        },
    );
    let gathered_map = IndexMap::Computed {
        indices: ids,
        index_map: projection(2, &[0]),
        base: IndexPattern {
            iter_rank: 2,
            axes: vec![
                AxisIndex::default(),
                AxisIndex {
                    terms: vec![AxisTerm::projection(1)].into(),
                    offset: 0,
                    len: None,
                },
            ],
        },
        gathered_dim: 0,
    };
    append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Identity,
            operands: vec![(table, gathered_map)],
            name: None,
        },
    );
    program
}

#[test]
fn embedding_lookup_runs_on_wgpu_at_cpu_parity_for_integer_valued_inputs() {
    let (vocab, dim, seq) = (256usize, 8usize, 4usize);
    let program = embedding_lookup_program(vocab as u32, dim as u32, seq as u32, DType::FLOAT32);
    let table_data: Vec<f32> = (0..vocab * dim).map(|value| (value % 97) as f32).collect();
    let ids_data = [3.0f32, 255.0, 12.0, 0.0];
    let named: Vec<(&str, QuantizedBlock<'_>)> = vec![
        ("table", QuantizedBlock::Float32(&table_data)),
        ("ids", QuantizedBlock::Float32(&ids_data)),
    ];

    let mut cpu_plan = plan_named(
        Engine::Cpu,
        None,
        &program,
        &[],
        &named,
        &[],
        NumericPolicy::default(),
    )
    .expect("omega::backend plans the gather on cpu");
    let cpu =
        execute_plan_named(&mut cpu_plan, &named).expect("omega::backend runs the gather on cpu");

    let mut wgpu_plan = plan_named(
        Engine::Gpu,
        Some(GpuDriver::Wgpu),
        &program,
        &[],
        &named,
        &[],
        NumericPolicy::default(),
    )
    .expect("omega::backend plans the gather on wgpu");
    let wgpu = execute_plan_named(&mut wgpu_plan, &named)
        .expect("omega::backend runs the gather on a real device");

    let expected = cpu.root();
    let actual = wgpu.root();
    assert_eq!(actual.len(), expected.len());
    let max_diff = actual
        .iter()
        .zip(expected.iter())
        .map(|(&got, &want)| (got - want).abs())
        .fold(0.0f32, f32::max);
    eprintln!("wgpu gather parity: max_diff={max_diff}");
    assert_eq!(
        max_diff, 0.0,
        "gathering integer-valued table rows must round-trip exactly (max abs diff was {max_diff})"
    );
}

#[test]
fn packed_q4k_embedding_lookup_runs_on_wgpu_at_cpu_parity() {
    use proxima_gguf::quant::q4_k::{BLOCK_BYTES, QK_K, quantize};

    let (vocab, dim, seq) = (256usize, QK_K, 4usize);
    let program = embedding_lookup_program(vocab as u32, dim as u32, seq as u32, DType::UINT8);
    let mut packed = vec![0u8; vocab * BLOCK_BYTES];
    for (row, bytes) in (0..vocab).zip(packed.as_chunks_mut::<BLOCK_BYTES>().0) {
        let values: Vec<f32> = (0..dim)
            .map(|index| ((row * 17 + index * 3) % 101) as f32 - 50.0)
            .collect();
        quantize(&values, bytes).expect("one Q4_K block per embedding row");
    }
    let ids_data = [3.0f32, 255.0, 12.0, 0.0];
    let named = vec![
        (
            "table",
            QuantizedBlock::Packed {
                codec: Codec::Q4K,
                bytes: packed.as_slice(),
            },
        ),
        ("ids", QuantizedBlock::Float32(&ids_data)),
    ];

    let mut cpu_plan = plan_named(
        Engine::Cpu,
        None,
        &program,
        &[],
        &named,
        &[],
        NumericPolicy::default(),
    )
    .expect("cpu plans packed gather");
    let cpu = execute_plan_named(&mut cpu_plan, &named).expect("cpu executes packed gather");
    let mut wgpu_plan = plan_named(
        Engine::Gpu,
        Some(GpuDriver::Wgpu),
        &program,
        &[],
        &named,
        &[],
        NumericPolicy::default(),
    )
    .expect("wgpu plans packed gather");
    let wgpu = execute_plan_named(&mut wgpu_plan, &named).expect("wgpu executes packed gather");

    let max_diff = cpu
        .root()
        .iter()
        .zip(wgpu.root())
        .map(|(cpu_value, wgpu_value)| (cpu_value - wgpu_value).abs())
        .fold(0.0f32, f32::max);
    eprintln!("wgpu packed gather parity: max_diff={max_diff}");
    assert!(max_diff < 1.0e-5, "packed gather mismatch: {max_diff}");
}

#[test]
fn an_out_of_range_gather_index_faults_on_wgpu_the_same_way_it_faults_on_cpu() {
    let (vocab, dim, seq) = (16usize, 4usize, 2usize);
    let program = embedding_lookup_program(vocab as u32, dim as u32, seq as u32, DType::FLOAT32);
    let table_data: Vec<f32> = (0..vocab * dim).map(|value| value as f32).collect();
    let ids_data = [0.0f32, 999.0];
    let named: Vec<(&str, QuantizedBlock<'_>)> = vec![
        ("table", QuantizedBlock::Float32(&table_data)),
        ("ids", QuantizedBlock::Float32(&ids_data)),
    ];

    let mut wgpu_plan = plan_named(
        Engine::Gpu,
        Some(GpuDriver::Wgpu),
        &program,
        &[],
        &named,
        &[],
        NumericPolicy::default(),
    )
    .expect("omega::backend plans the gather on wgpu");
    let error = execute_plan_named(&mut wgpu_plan, &named)
        .expect_err("an out-of-range gather index must fault, not clamp silently");
    assert!(
        matches!(error, omega::backend::BackendError::Wgpu(omega::WgpuError::Tensor(
            TensorError::GatherIndexOutOfRange { extent, .. }
        )) if extent == vocab as u64),
        "expected a GatherIndexOutOfRange fault against extent {vocab}, got {error:?}"
    );
}

/// `matmul(lhs, rhs)` at `DType::FLOAT16` — mirrors
/// `omega/tests/metal_parity.rs::matmul_parity_is_within_f16_epsilon_of_the_f32_cpu_oracle`'s
/// program shape, now exercising [`crate::wgsl`]'s `enable f16;` compute
/// path (or its named rejection) through the portable wgpu driver.
fn f16_matmul_program(m: u32, k: u32, n: u32) -> Vec<Op> {
    let mut program = Vec::new();
    let lhs = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![Extent::Static(m), Extent::Static(k)],
            name: Some("lhs".into()),
        },
    );
    let rhs = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![Extent::Static(k), Extent::Static(n)],
            name: Some("rhs".into()),
        },
    );
    let product = append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT16,
            body: ScalarOp::Multiply,
            operands: vec![
                (lhs, IndexMap::Affine(map::projection(3, &[0, 2]))),
                (rhs, IndexMap::Affine(map::projection(3, &[2, 1]))),
            ],
            name: None,
        },
    );
    append(
        &mut program,
        Op::Reduce(Reduce {
            dtype: DType::FLOAT16,
            body: ScalarOp::Add,
            init: ReduceInit::Zero,
            operand: product,
            in_map: IndexMap::Affine(map::projection(3, &[0, 1, 2])),
            out_map: IndexMap::Affine(map::projection(3, &[0, 1])),
            keep: Keep::Reduce,
            name: Some("f16_matmul".into()),
        }),
    );
    program
}

/// `EPSILON` mirrors `metal_parity.rs`'s own 5e-3 f16-rounding convention
/// (see that test's doc for the measured-error derivation) — the same
/// order of relative error a 10-bit-mantissa half accumulates over a
/// handful of terms, independent of which backend computes it. The bound
/// applied below is `ABSOLUTE_EPSILON + EPSILON * |reference|`, the same
/// combined atol+rtol shape `metal_parity.rs` uses for exactly the same
/// reason: `lhs`/`rhs` share seeds 11/12 with that test's fixture, so some
/// of these 221 dot products land near a zero crossing under
/// `test_support::Lcg::next_unit`'s corrected [-1,1) range, and a
/// pure-relative bound is unsound there (tiny denominator, ordinary
/// rounding-sized numerator). `ABSOLUTE_EPSILON` is set from this test's
/// own measured run against the real wgpu f16 path, `3.9744377e-3` worst
/// absolute diff across all 221 elements, with ~20% headroom.
#[test]
fn f16_matmul_runs_on_wgpu_within_the_metal_parity_f16_epsilon_or_names_its_rejection() {
    const EPSILON: f32 = 5e-3;
    const ABSOLUTE_EPSILON: f32 = 4.8e-3;
    let (m, k, n) = (17usize, 23usize, 13usize);
    let f32_program = {
        let mut program = Vec::new();
        let lhs = append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: vec![Extent::Static(m as u32), Extent::Static(k as u32)],
                name: Some("lhs".into()),
            },
        );
        let rhs = append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: vec![Extent::Static(k as u32), Extent::Static(n as u32)],
                name: Some("rhs".into()),
            },
        );
        append_matmul(&mut program, lhs, rhs, m as u32, k as u32, n as u32);
        program
    };
    let f16_program = f16_matmul_program(m as u32, k as u32, n as u32);

    let lhs = random_vec(11, m * k);
    let rhs = random_vec(12, k * n);
    let named: Vec<(&str, QuantizedBlock<'_>)> = vec![
        ("lhs", QuantizedBlock::Float32(&lhs)),
        ("rhs", QuantizedBlock::Float32(&rhs)),
    ];

    let mut cpu_plan = plan_named(
        Engine::Cpu,
        None,
        &f32_program,
        &[],
        &named,
        &[],
        NumericPolicy::default(),
    )
    .expect("omega::backend plans the f32 oracle on cpu");
    let cpu = execute_plan_named(&mut cpu_plan, &named)
        .expect("omega::backend runs the f32 oracle on cpu");

    let mut wgpu_plan = plan_named(
        Engine::Gpu,
        Some(GpuDriver::Wgpu),
        &f16_program,
        &[],
        &named,
        &[],
        NumericPolicy::default(),
    )
    .expect("omega::backend plans the f16 matmul on wgpu");
    match execute_plan_named(&mut wgpu_plan, &named) {
        Ok(wgpu) => {
            eprintln!("wgpu f16 parity: adapter offers SHADER_F16, computed in half precision");
            let expected = cpu.root();
            let actual = wgpu.root();
            assert_eq!(actual.len(), expected.len());
            assert_eq!(actual.len(), m * n);
            let mut max_diff = 0.0f32;
            let mut max_absolute = 0.0f32;
            for (&got, &want) in actual.iter().zip(expected.iter()) {
                assert!(
                    got.is_finite(),
                    "wgpu f16 matmul produced a non-finite value: {got}"
                );
                let absolute = (got - want).abs();
                max_diff = max_diff.max(absolute / want.abs().max(f32::MIN_POSITIVE));
                max_absolute = max_absolute.max(absolute);
            }
            eprintln!(
                "wgpu f16 parity: max_relative_diff={max_diff} max_absolute_diff={max_absolute}"
            );
            for (&got, &want) in actual.iter().zip(expected.iter()) {
                let absolute = (got - want).abs();
                let bound = ABSOLUTE_EPSILON + EPSILON * want.abs();
                assert!(
                    absolute <= bound,
                    "omega::backend's cpu f32 oracle and wgpu f16 compute disagree beyond the \
                     combined tolerance: reference={want} observed={got} abs_diff={absolute} \
                     bound={bound} (atol={ABSOLUTE_EPSILON}, rtol={EPSILON})"
                );
            }
        }
        Err(error) => {
            eprintln!(
                "wgpu f16 parity: adapter has no SHADER_F16, named rejection instead of a silent f32 fallback: {error}"
            );
            assert!(
                matches!(
                    error,
                    omega::backend::BackendError::Wgpu(omega::WgpuError::Emit(
                        omega::EmitError::UnsupportedDType { .. }
                    ))
                ),
                "an unsupported adapter must reject with UnsupportedDType, not some other failure: {error:?}"
            );
        }
    }
}

/// `weight[rows, k] * activation[k, 1]` summed over `k` — the same program
/// shape `omega/tests/metal_parity.rs::q4k_matmul_program` runs against a
/// packed Metal weight, now exercising [`crate::wgsl`]'s packed-operand
/// codec table through the portable wgpu driver. `weight_dtype` is
/// `DType::UINT8` for the packed arm (an opaque byte stream `crate::wgsl`
/// never itself interprets as a float) and `DType::FLOAT32` for the
/// dequantized CPU oracle.
fn packed_matmul_program(rows: u32, k: u32, weight_dtype: DType) -> (Vec<Op>, NodeId) {
    let mut program = Vec::new();
    let weight = append(
        &mut program,
        Op::Input {
            dtype: weight_dtype,
            shape: vec![Extent::Static(rows), Extent::Static(k)],
            name: Some("weight".into()),
        },
    );
    let activation = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![Extent::Static(k), Extent::Static(1)],
            name: Some("activation".into()),
        },
    );
    let product = append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Multiply,
            operands: vec![
                (weight, IndexMap::Affine(projection(3, &[0, 2]))),
                (activation, IndexMap::Affine(projection(3, &[2, 1]))),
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
            name: Some("packed_matmul".into()),
        }),
    );
    (program, sum)
}

/// Runs `weight (packed as `block_of`) x activation` on wgpu and against a
/// dequantized-`f32` CPU oracle, asserting relative parity within
/// `tolerance` — one gate shape shared by every `#[test]` below so the five
/// codecs cannot drift on how the claim is checked. `quantize`/`dequantize`
/// are `proxima_gguf::quant::<codec>::{quantize, dequantize}`, the same real
/// codec `crate::wgpu_driver`'s upload path and `crate::wgsl`'s unpack
/// functions are checked against.
#[allow(clippy::too_many_arguments)]
fn assert_packed_codec_parity(
    codec_name: &str,
    block_bytes: usize,
    block_elements: usize,
    quantize: fn(&[f32], &mut [u8]) -> Result<(), proxima_gguf::quant::QuantError>,
    dequantize: fn(&[u8], &mut [f32]) -> Result<(), proxima_gguf::quant::QuantError>,
    to_block: fn(&[u8]) -> QuantizedBlock<'_>,
    tolerance: f32,
) {
    let rows: u32 = 3;
    let blocks_per_row = 2usize;
    let k = (block_elements * blocks_per_row) as u32;

    let activation: Vec<f32> = random_vec(31, k as usize)
        .into_iter()
        .map(|value| value * 4.0 - 2.0)
        .collect();
    let weight_f32: Vec<f32> = random_vec(37, rows as usize * k as usize)
        .into_iter()
        .map(|value| value * 4.0 - 2.0)
        .collect();

    let mut weight_blocks = vec![0u8; rows as usize * blocks_per_row * block_bytes];
    for (row_f32, row_blocks) in weight_f32
        .chunks_exact(k as usize)
        .zip(weight_blocks.chunks_exact_mut(blocks_per_row * block_bytes))
    {
        quantize(row_f32, row_blocks)
            .expect("row length is a whole multiple of the codec's block width");
    }
    let mut dequantized: Vec<f32> = vec![0.0; rows as usize * k as usize];
    for (row_blocks, row_f32) in weight_blocks
        .chunks_exact(blocks_per_row * block_bytes)
        .zip(dequantized.chunks_exact_mut(k as usize))
    {
        dequantize(row_blocks, row_f32).expect("a whole number of packed blocks");
    }

    let (packed_program, packed_sum) = packed_matmul_program(rows, k, DType::UINT8);
    let named: Vec<(&str, QuantizedBlock<'_>)> = vec![
        ("weight", to_block(&weight_blocks)),
        ("activation", QuantizedBlock::Float32(&activation)),
    ];
    let mut wgpu_plan = plan_named(
        Engine::Gpu,
        Some(GpuDriver::Wgpu),
        &packed_program,
        &[],
        &named,
        &[packed_sum],
        NumericPolicy::default(),
    )
    .expect("omega::backend plans the packed matmul on wgpu");
    let wgpu = execute_plan_named(&mut wgpu_plan, &named)
        .expect("omega::backend runs the packed matmul on a real device");

    let (f32_program, f32_sum) = packed_matmul_program(rows, k, DType::FLOAT32);
    let f32_named: Vec<(&str, QuantizedBlock<'_>)> = vec![
        ("weight", QuantizedBlock::Float32(&dequantized)),
        ("activation", QuantizedBlock::Float32(&activation)),
    ];
    let mut cpu_plan = plan_named(
        Engine::Cpu,
        None,
        &f32_program,
        &[],
        &f32_named,
        &[f32_sum],
        NumericPolicy::default(),
    )
    .expect("omega::backend plans the dequantized oracle on cpu");
    let cpu = execute_plan_named(&mut cpu_plan, &f32_named)
        .expect("omega::backend runs the dequantized oracle on cpu");

    let actual = wgpu.root();
    let expected = cpu.root();
    assert_eq!(
        actual.len(),
        rows as usize,
        "degenerate gate: no outputs compared"
    );
    assert_eq!(actual.len(), expected.len());

    let mut max_diff = 0.0f32;
    for (&got, &want) in actual.iter().zip(expected.iter()) {
        assert!(
            got.is_finite(),
            "wgpu {codec_name} matmul produced a non-finite value: {got}"
        );
        max_diff = max_diff.max((got - want).abs());
    }
    let max_magnitude = expected
        .iter()
        .map(|value| value.abs())
        .fold(0.0f32, f32::max);
    let relative = max_diff / max_magnitude.max(f32::MIN_POSITIVE);
    eprintln!(
        "wgpu packed-{codec_name} parity: rows={rows} k={k} max_diff={max_diff} relative={relative}"
    );
    assert!(
        relative < tolerance,
        "wgpu packed-{codec_name} unpack disagrees with the dequantized reference: relative={relative} max_diff={max_diff}"
    );
}

#[test]
fn packed_q4k_matmul_matches_the_dequantized_f32_cpu_path_on_wgpu() {
    use proxima_gguf::quant::q4_k::{BLOCK_BYTES, QK_K, dequantize, quantize};
    assert_packed_codec_parity(
        "q4_k",
        BLOCK_BYTES,
        QK_K,
        quantize,
        dequantize,
        |bytes| QuantizedBlock::Packed {
            codec: Codec::Q4K,
            bytes,
        },
        1e-5,
    );
}

#[test]
fn packed_q5k_matmul_matches_the_dequantized_f32_cpu_path_on_wgpu() {
    use proxima_gguf::quant::q5_k::{BLOCK_BYTES, QK_K, dequantize, quantize};
    assert_packed_codec_parity(
        "q5_k",
        BLOCK_BYTES,
        QK_K,
        quantize,
        dequantize,
        |bytes| QuantizedBlock::Packed {
            codec: Codec::Q5K,
            bytes,
        },
        1e-5,
    );
}

#[test]
fn packed_q6k_matmul_matches_the_dequantized_f32_cpu_path_on_wgpu() {
    use proxima_gguf::quant::q6_k::{BLOCK_BYTES, QK_K, dequantize, quantize};
    assert_packed_codec_parity(
        "q6_k",
        BLOCK_BYTES,
        QK_K,
        quantize,
        dequantize,
        |bytes| QuantizedBlock::Packed {
            codec: Codec::Q6K,
            bytes,
        },
        1e-5,
    );
}

#[test]
fn packed_q8_0_matmul_matches_the_dequantized_f32_cpu_path_on_wgpu() {
    use proxima_gguf::quant::q8_0::{BLOCK_BYTES, QK8_0, dequantize, quantize};
    assert_packed_codec_parity(
        "q8_0",
        BLOCK_BYTES,
        QK8_0,
        quantize,
        dequantize,
        |bytes| QuantizedBlock::Packed {
            codec: Codec::Q8_0,
            bytes,
        },
        1e-5,
    );
}

#[test]
fn packed_q4_0_matmul_matches_the_dequantized_f32_cpu_path_on_wgpu() {
    use proxima_gguf::quant::q4_0::{BLOCK_BYTES, QK4_0, dequantize, quantize};
    assert_packed_codec_parity(
        "q4_0",
        BLOCK_BYTES,
        QK4_0,
        quantize,
        dequantize,
        |bytes| QuantizedBlock::Packed {
            codec: Codec::Q4_0,
            bytes,
        },
        1e-5,
    );
}

/// `weight[m, k] * activation[k, n]` summed over `k`, `Add`-reduce over a
/// `Multiply` body — the exact shape [`crate::wgsl::reduce_is_cooperative`]
/// selects for whichever path the local adapter supports (subgroup or
/// serial), run directly through [`omega::wgpu_driver::plan_named`] (not
/// [`omega::backend`]'s wrapper) so this test can read
/// [`omega::wgpu_driver::WgpuPlan::caps`] and report which path actually
/// ran — a silent divergence between the two paths must show up as a
/// numeric disagreement here, not just as an unread code path.
#[test]
fn matmul_runs_on_wgpu_at_cpu_parity_whichever_reduce_path_the_adapter_takes() {
    let (m, k, n) = (11usize, 37usize, 5usize);
    let (program, _root) = {
        let mut program = Vec::new();
        let lhs = append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: vec![Extent::Static(m as u32), Extent::Static(k as u32)],
                name: Some("lhs".into()),
            },
        );
        let rhs = append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: vec![Extent::Static(k as u32), Extent::Static(n as u32)],
                name: Some("rhs".into()),
            },
        );
        let root = append_matmul(&mut program, lhs, rhs, m as u32, k as u32, n as u32);
        (program, root)
    };

    let lhs = random_vec(41, m * k);
    let rhs = random_vec(43, k * n);
    let named: Vec<(&str, QuantizedBlock<'_>)> = vec![
        ("lhs", QuantizedBlock::Float32(&lhs)),
        ("rhs", QuantizedBlock::Float32(&rhs)),
    ];

    let mut cpu_plan = plan_named(
        Engine::Cpu,
        None,
        &program,
        &[],
        &named,
        &[],
        NumericPolicy::default(),
    )
    .expect("cpu plans the matmul");
    let cpu = execute_plan_named(&mut cpu_plan, &named).expect("cpu runs the matmul");

    let mut wgpu_plan = omega::wgpu_driver::plan_named(&program, &[], &named, &[])
        .expect("omega::wgpu_driver plans the matmul directly");
    let path = match wgpu_plan.caps().subgroup_size {
        Some(width) => format!("cooperative (subgroup width {width})"),
        None => "serial (no fixed-width subgroup reported)".to_string(),
    };
    eprintln!("wgpu reduce path taken: {path}");
    let wgpu = omega::wgpu_driver::execute_plan_named(&mut wgpu_plan, &named)
        .expect("omega::wgpu_driver runs the matmul on a real device");

    let expected = cpu.root();
    let actual = wgpu.root();
    assert_eq!(actual.len(), m * n);
    assert_eq!(actual.len(), expected.len());

    let mut max_diff = 0.0f32;
    for (&got, &want) in actual.iter().zip(expected.iter()) {
        assert!(
            got.is_finite(),
            "wgpu matmul ({path}) produced a non-finite value: {got}"
        );
        max_diff = max_diff.max((got - want).abs());
    }
    let max_magnitude = expected
        .iter()
        .map(|value| value.abs())
        .fold(0.0f32, f32::max);
    let relative = max_diff / max_magnitude.max(f32::MIN_POSITIVE);
    eprintln!("wgpu matmul parity ({path}): max_diff={max_diff} relative={relative}");
    assert!(
        relative < 1e-4,
        "wgpu matmul ({path}) disagrees with the cpu oracle: relative={relative} max_diff={max_diff}"
    );
}

/// ROW (this session): a real Qwen3-0.6B lm_head/logits reduce
/// (`output_axes` product == 151936, the checkpoint's own vocab size) hit
/// `wgpu error: ... dispatch group size dimension ([151936, 1, 1]) must be
/// less or equal to 65535` -- `crate::wgpu_driver::execute_plan`'s dispatch
/// was a flat `dispatch_workgroups(workgroups, 1, 1)` with no split, and
/// every `Keep::Reduce` cooperative kernel dispatches exactly one workgroup
/// per output element (`crate::wgsl::emit_wgsl`'s cooperative-width thread
/// count is `grid_threads(resolved)` multiplied by the subgroup width, so
/// dividing back out always yields one workgroup per output element), so
/// ANY matmul/reduce with more than `max_compute_workgroups_per_dimension`
/// output elements hit this, not only a real vocab projection. `m=70_000`
/// here reproduces the SAME output-count-driven overflow at a fraction of
/// the memory (`k=4`, so `lhs`/`rhs` together are under 1.2 MB) -- the
/// point is the OUTPUT count crossing the device limit, not the reduction
/// width.
///
/// This is the regression gate for the fix, not just the symptom: it
/// exercises `crate::wgpu_driver::dispatch_grid`'s `(x, y)` split AND
/// `crate::wgsl::kernel_signature`/`cooperative_kernel_signature`'s
/// `workgroup_id`/`num_workgroups`-based index reconstruction TOGETHER,
/// through the real device, against the CPU oracle -- a caller who fixes
/// the dispatch split alone (or the shader alone) leaves the two sides
/// disagreeing about which flat index a given `(workgroup_id.x,
/// workgroup_id.y)` pair means, which surfaces here as a wrong VALUE per
/// output row, not a crash, exactly the silent-corruption risk that made a
/// live one-sided patch the wrong call in the first place.
#[test]
fn matmul_output_above_the_workgroup_dimension_limit_still_matches_cpu() {
    let (m, k, n) = (70_000usize, 4usize, 1usize);
    let (program, _root) = {
        let mut program = Vec::new();
        let lhs = append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: vec![Extent::Static(m as u32), Extent::Static(k as u32)],
                name: Some("lhs".into()),
            },
        );
        let rhs = append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: vec![Extent::Static(k as u32), Extent::Static(n as u32)],
                name: Some("rhs".into()),
            },
        );
        let root = append_matmul(&mut program, lhs, rhs, m as u32, k as u32, n as u32);
        (program, root)
    };

    let lhs = random_vec(59, m * k);
    let rhs = random_vec(61, k * n);
    let named: Vec<(&str, QuantizedBlock<'_>)> = vec![
        ("lhs", QuantizedBlock::Float32(&lhs)),
        ("rhs", QuantizedBlock::Float32(&rhs)),
    ];

    let mut cpu_plan = plan_named(
        Engine::Cpu,
        None,
        &program,
        &[],
        &named,
        &[],
        NumericPolicy::default(),
    )
    .expect("cpu plans the oversized-output matmul");
    let cpu =
        execute_plan_named(&mut cpu_plan, &named).expect("cpu runs the oversized-output matmul");

    let mut wgpu_plan = omega::wgpu_driver::plan_named(&program, &[], &named, &[])
        .expect("omega::wgpu_driver plans the oversized-output matmul directly");
    let limit = wgpu_plan.limits().max_compute_workgroups_per_dimension;
    assert!(
        (m * n) as u32 > limit,
        "test fixture must exceed the device's own dispatch limit to be a real regression \
         gate: m*n={} limit={limit}",
        m * n
    );
    let path = match wgpu_plan.caps().subgroup_size {
        Some(width) => format!("cooperative (subgroup width {width})"),
        None => "serial (no fixed-width subgroup reported)".to_string(),
    };
    eprintln!(
        "wgpu reduce path taken: {path}, output_elements={} limit={limit}",
        m * n
    );
    let wgpu = omega::wgpu_driver::execute_plan_named(&mut wgpu_plan, &named)
        .expect("omega::wgpu_driver runs the oversized-output matmul on a real device");

    let expected = cpu.root();
    let actual = wgpu.root();
    assert_eq!(actual.len(), m * n);
    assert_eq!(actual.len(), expected.len());

    let mut max_diff = 0.0f32;
    let mut first_mismatch: Option<(usize, f32, f32)> = None;
    for (index, (&got, &want)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(
            got.is_finite(),
            "wgpu oversized-output matmul ({path}) produced a non-finite value at row {index}: {got}"
        );
        let diff = (got - want).abs();
        if diff > max_diff {
            max_diff = diff;
        }
        if first_mismatch.is_none() && diff > 1e-3 {
            first_mismatch = Some((index, got, want));
        }
    }
    let max_magnitude = expected
        .iter()
        .map(|value| value.abs())
        .fold(0.0f32, f32::max);
    let relative = max_diff / max_magnitude.max(f32::MIN_POSITIVE);
    eprintln!(
        "wgpu oversized-output matmul parity ({path}): max_diff={max_diff} relative={relative} \
         first_mismatch={first_mismatch:?}"
    );
    assert!(
        relative < 1e-4,
        "wgpu oversized-output matmul ({path}) disagrees with the cpu oracle: relative={relative} \
         max_diff={max_diff} first_mismatch={first_mismatch:?} -- a dispatch/shader index \
         mismatch reads exactly like this: right shape, wrong per-row values"
    );
}

/// `support::real_forward_fixture` — the same full cached-attention
/// transformer forward `backend_parity.rs::the_wrapper_agrees_with_itself_across_cpu_and_metal`
/// runs against Metal — now run against the portable wgpu backend through
/// the same `omega::backend` wrapper. Previously failed with every logit
/// NaN: `Op::Constant`/`Op::Iota` uploaded an empty uniform buffer
/// (`crate::wgpu_driver::pack_uniforms` returned `Vec::new()` for both,
/// while their kernels read `u.total_elements`), so every leaf thread saw
/// `total_elements == 0` and returned before writing; and separately, two
/// `Keep::Reduce` folds sharing every field `crate::wgsl::entry_name` fed
/// into its cache key EXCEPT which axis positions they kept
/// (`[0, 1, 2]` folding the last axis vs `[0, 2, 3]` folding axis 1) still
/// produced the same cache key, so `crate::wgpu_driver::pipeline_for`
/// reused the first reduce's compiled pipeline — with the WRONG axis
/// mapping baked into its source — against the second reduce's uniforms.
/// The byte size of the single largest named block this fixture uploads —
/// a lower bound on the largest buffer [`omega::wgpu_driver::execute_plan`]
/// will need to allocate for this program (its intermediate/output buffers
/// never exceed the largest operand by more than a small constant factor at
/// this fixture's shape). Compared against the acquired adapter's own
/// [`omega::WgpuPlan::limits`] below so a genuinely undersized adapter (a
/// paravirtualized CI runner reporting a low `max_storage_buffer_binding_size`)
/// is named-skipped instead of failing mid-dispatch as a device-lost error.
fn largest_named_block_bytes(owned: &[(String, Vec<f32>)]) -> u64 {
    owned
        .iter()
        .map(|(_, data)| (data.len() * core::mem::size_of::<f32>()) as u64)
        .max()
        .unwrap_or(0)
}

#[test]
fn the_full_mistral_cached_forward_runs_on_wgpu_at_cpu_parity() {
    const VOCAB: usize = 64;

    let (program, symbols, roots, owned) = real_forward_fixture();
    let named = as_named_blocks(&owned);

    let mut cpu_plan = plan_named(
        Engine::Cpu,
        None,
        &program,
        &symbols,
        &named,
        &roots,
        NumericPolicy::default(),
    )
    .expect("omega::backend plans the real forward on cpu");
    let cpu = execute_plan_named(&mut cpu_plan, &named)
        .expect("omega::backend runs the real forward on cpu");

    let mut wgpu_plan = plan_named(
        Engine::Gpu,
        Some(GpuDriver::Wgpu),
        &program,
        &symbols,
        &named,
        &roots,
        NumericPolicy::default(),
    )
    .expect("omega::backend plans the real forward on wgpu");
    let omega::backend::Plan::Wgpu(inner) = &wgpu_plan else {
        unreachable!(
            "plan_named(Engine::Gpu, Some(GpuDriver::Wgpu), ..) always returns Plan::Wgpu"
        );
    };
    let limits = inner.limits();
    let needed = largest_named_block_bytes(&owned);
    if needed > limits.max_storage_buffer_binding_size || needed > limits.max_buffer_size {
        eprintln!(
            "wgpu real forward parity: adapter's buffer limits (storage={} buffer={}) are under this fixture's \
             largest block ({needed} bytes); test skipped",
            limits.max_storage_buffer_binding_size, limits.max_buffer_size
        );
        return;
    }
    let wgpu = match execute_plan_named(&mut wgpu_plan, &named) {
        Ok(wgpu) => wgpu,
        Err(error) if is_epilogue_rejection(&error) => {
            eprintln!("wgpu real forward parity: named decline -- {error}");
            return;
        }
        Err(error) => panic!("omega::backend runs the real forward on a real device: {error}"),
    };

    let expected = cpu.root();
    let actual = wgpu.root();
    assert_eq!(
        actual.len(),
        VOCAB,
        "degenerate gate: logits must be one row of the vocabulary"
    );
    assert_eq!(actual.len(), expected.len());

    let mut max_diff = 0.0f32;
    for (&got, &want) in actual.iter().zip(expected.iter()) {
        assert!(
            got.is_finite(),
            "wgpu, via the wrapper, produced a non-finite logit: {got}"
        );
        max_diff = max_diff.max((got - want).abs());
    }
    let max_magnitude = expected
        .iter()
        .map(|value| value.abs())
        .fold(0.0f32, f32::max);
    let relative = max_diff / max_magnitude.max(f32::MIN_POSITIVE);
    eprintln!(
        "wgpu real forward parity: max_diff={max_diff} max_magnitude={max_magnitude} relative={relative}"
    );
    assert!(
        relative < 1e-4,
        "omega::backend's cpu and wgpu arms disagree on the real forward: relative={relative} max_diff={max_diff}"
    );
}

const SEED_NEGATIVE_INFINITY_BITS: u32 = 0xff80_0000;
const ONE_BITS: u32 = 0x3f80_0000;
const THREE_BITS: u32 = 0x4040_0000;

fn accumulator_dtype(numerics: &proxima_numeric::Numerics) -> DType {
    let layout = numerics
        .accumulator
        .element_layout()
        .expect("the accumulator is a scalar layout");
    DType::Layout(layout)
}

fn named_input(dtype: DType, shape: Vec<Extent>) -> Op {
    Op::Input {
        dtype,
        shape,
        name: Some("x".into()),
    }
}

fn empty_rows_elementwise_program(dtype: DType) -> Vec<Op> {
    let mut program = Vec::new();
    let shape = vec![Extent::Static(0), Extent::Static(3)];
    let source = append(&mut program, named_input(dtype, shape));
    let operands = vec![(source, IndexMap::Affine(projection(2, &[0, 1])))];
    let node = Op::Elementwise {
        dtype,
        body: ScalarOp::Tanh,
        operands,
        name: None,
    };
    append(&mut program, node);
    program
}

fn middle_axis_reduce_program(dtype: DType, middle: u32, fold: (ScalarOp, ReduceInit)) -> Vec<Op> {
    let (body, init) = fold;
    let mut program = Vec::new();
    let shape = vec![Extent::Static(2), Extent::Static(middle), Extent::Static(4)];
    let source = append(&mut program, named_input(dtype, shape));
    let reduce = Reduce {
        dtype,
        body,
        init,
        operand: source,
        in_map: IndexMap::Affine(projection(3, &[0, 1, 2])),
        out_map: IndexMap::Affine(projection(3, &[0, 2])),
        keep: Keep::Reduce,
        name: None,
    };
    append(&mut program, Op::Reduce(reduce));
    program
}

fn root_bits_on(
    engine: Engine,
    driver: Option<GpuDriver>,
    program: &[Op],
    named: &[(&str, QuantizedBlock<'_>)],
) -> Vec<u32> {
    let policy = NumericPolicy::default();
    let mut plan = plan_named(engine, driver, program, &[], named, &[], policy)
        .expect("omega::backend plans the zero-extent program");
    let evaluated =
        execute_plan_named(&mut plan, named).expect("omega::backend runs the zero-extent program");
    evaluated
        .root()
        .iter()
        .map(|value| value.to_bits())
        .collect()
}

fn root_bits_on_cpu_and_wgpu(program: &[Op], ones: usize) -> (Vec<u32>, Vec<u32>) {
    let data = vec![1.0; ones];
    let named = vec![("x", QuantizedBlock::from(data.as_slice()))];
    let cpu = root_bits_on(Engine::Cpu, None, program, &named);
    let gpu = root_bits_on(Engine::Gpu, Some(GpuDriver::Wgpu), program, &named);
    (cpu, gpu)
}

fn assert_seed_and_fold_on_wgpu(body: ScalarOp, init: ReduceInit, seed: u32, fold: u32) {
    let dtype = accumulator_dtype(&proxima_numeric::Numerics::default());
    let empty = middle_axis_reduce_program(dtype, 0, (body, init));
    let populated = middle_axis_reduce_program(dtype, 3, (body, init));

    let (cpu_seed, gpu_seed) = root_bits_on_cpu_and_wgpu(&empty, 0);
    let (cpu_fold, gpu_fold) = root_bits_on_cpu_and_wgpu(&populated, 24);

    assert_eq!(cpu_seed, vec![seed; 8], "{body:?} cpu seed");
    assert_eq!(gpu_seed, cpu_seed, "{body:?} over a 0 axis on wgpu");
    assert_eq!(cpu_fold, vec![fold; 8], "{body:?} cpu control");
    assert_eq!(gpu_fold, cpu_fold, "{body:?} control on wgpu");
}

#[test]
fn elementwise_over_a_zero_row_axis_dispatches_nothing_on_wgpu() {
    let dtype = accumulator_dtype(&proxima_numeric::Numerics::default());
    let program = empty_rows_elementwise_program(dtype);

    let (cpu, gpu) = root_bits_on_cpu_and_wgpu(&program, 0);

    assert!(cpu.is_empty());
    assert!(gpu.is_empty());
}

#[test]
fn reduce_over_a_zero_axis_writes_its_seed_on_wgpu_and_a_populated_axis_does_not() {
    let negative_infinity = SEED_NEGATIVE_INFINITY_BITS;
    assert_seed_and_fold_on_wgpu(ScalarOp::Add, ReduceInit::Zero, 0, THREE_BITS);
    assert_seed_and_fold_on_wgpu(
        ScalarOp::Maximum,
        ReduceInit::NegativeInfinity,
        negative_infinity,
        ONE_BITS,
    );
}
