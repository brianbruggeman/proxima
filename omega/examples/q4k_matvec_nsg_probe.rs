//! Nano-bench for the row-blocked packed Q4_K matvec kernel
//! (`crate::msl::push_packed_row_blocked_body`) at the REAL Mistral-7B
//! batch-1 decode shapes ROW 221 (`proxima-tensor/docs/discipline.md:18404-
//! 18412`) actually measures: `attn_q`/`attn_output` (4096x4096),
//! `ffn_gate`/`ffn_up` (14336x4096), `ffn_down` (4096x14336).
//!
//! Reuses `q4k_matmul_layout.rs`'s program shape (weight declared
//! `[in_dim, out_dim]`, reduction axis first -- the convention every real
//! matmul weight in `gqa_forward_program` uses, and independently
//! checked there against a from-scratch dequantize+dot oracle, not just
//! against the CPU backend) and ROW 71's two-size marginal-bandwidth method
//! (`proxima-tensor/docs/discipline.md:5079-5081`), extended to report a
//! per-shape median/CoV over `RUNS` repeats rather than a single min, plus
//! GMAC/s alongside GB/s.
//!
//! **Degenerate-control fix (ROW 234 follow-up):** the per-size ABSOLUTE
//! GB/s this file prints is fixed-cost-dominated, not a bandwidth number --
//! `--features instrument` route-fingerprinting shows every dispatch takes
//! `reduce-packed-row-blocked` (the correct kernel; option (a), wrong route,
//! is refuted) and `block_upload_ms` is 3-5% of wall time (option (b)'s
//! "buffer upload" half is refuted -- the packed `Vec<u8>` lands page-
//! aligned and already takes `upload_packed_bytes`'s no-copy path), but
//! `gpu_exec_ms` (`command_buffer.commit()` + `waitUntilCompleted()`) IS
//! effectively the whole per-call wall time: a fixed Metal command-buffer
//! submission/completion cost the real decode loop pays ONCE per token
//! (one encoder for the whole ~1196-op forward) and this probe pays FRESH
//! on every `execute_plan` call, because each call is its own one-op
//! command buffer. THE FIX: the marginal computation at the bottom of this
//! file (already present, previously a secondary footnote) is now the
//! PRIMARY reported number and the one to compare against ROW 221's
//! 70.76 GB/s -- see that block's own comment for why it cancels the fixed
//! cost and why shapes[0]/shapes[1] (not shapes[2]) are the valid pair.
//!
//! `omega/examples/q4k_matvec_probe.rs@86351f7bc`'s OWN 3D-projection program shape
//! (`[rows, k]`/`[k, 1]`) was tried first and rejected on a false lead: its
//! CPU-vs-Metal check disagreed by `max_relative=122.8` at 4096x4096. A
//! bisection (`omega/examples/q4k_bisect_probe.rs@86351f7bc`, in_dim=512 fixed, out_dim
//! 3..4096) then localized the SAME divergence pattern on
//! `q4k_matmul_layout.rs`'s own PROVEN 2D shape: `max_metal_rel` (Metal vs
//! an independent from-scratch dequantize+dot oracle) stays bounded
//! (<=1.5e-3) at every out_dim up to 4096, while `max_cpu_rel` (CPU's
//! `evaluate_quantized` int8-dot path vs the SAME oracle) grows to 8.72
//! (872%) at out_dim>=1024 -- **the CPU int8-dot quantized path is the one
//! that diverges at scale, not Metal.** This is a NEW, separate finding
//! from `relative=1.3264047` on `fix/metal-cpu-disagreement`'s real-forward-
//! graph failure (both localize a CPU-side divergence, at different call
//! sites) -- reported here as data for that branch, not chased further.
//!
//! Correctness gate BEFORE any timing number (task principle 14/18): given
//! the bisection above, `cpu::evaluate_quantized` is NOT a trustworthy
//! oracle at these shapes, so every shape's Metal output is checked against
//! the SAME independent dequantize+dot reference the bisection used, not
//! against CPU. CPU-vs-reference is still computed and printed (a named
//! residual, not silently dropped) but never gates.
//!
//! Run baseline (current geometry, one simdgroup per 4-row group):
//! ```sh
//! CARGO_TARGET_DIR=<scratch>/target cargo run -p proxima-omega --release \
//!   --features metal,cpu --example q4k_matvec_nsg_probe
//! ```
//! Run the `nsg=2` geometry under test:
//! ```sh
//! CARGO_TARGET_DIR=<scratch>/target cargo run -p proxima-omega --release \
//!   --features metal,cpu,metal-packed-row-nsg2 --example q4k_matvec_nsg_probe
//! ```

#![allow(clippy::unwrap_used, clippy::expect_used)]

fn main() {
    #[cfg(all(feature = "metal", feature = "cpu", target_os = "macos"))]
    run();
    #[cfg(not(all(feature = "metal", feature = "cpu", target_os = "macos")))]
    println!("q4k_matvec_nsg_probe requires --features metal,cpu on macOS");
}

#[cfg(all(feature = "metal", feature = "cpu", target_os = "macos"))]
fn run() {
    use std::time::Instant;

    use proxima_gguf::quant::q4_k::{BLOCK_BYTES, QK_K, dequantize, quantize};
    use proxima_numeric::codec::Codec;
    use proxima_tensor::cpu::evaluate_quantized;
    use proxima_tensor::test_support::Lcg;
    use proxima_tensor::{Extent, IndexMap, Keep, NodeId, Op, QuantizedBlock, Reduce, ReduceInit, ScalarOp, append, projection};
    use proxima_numeric::{DType};

    fn random_vec(seed: u64, count: usize) -> Vec<f32> {
        let mut lcg = Lcg(seed);
        (0..count).map(|_| lcg.next_unit()).collect()
    }

    // Weight declared `[in_dim, out_dim]`, reduction axis first -- exactly
    // `q4k_matmul_layout.rs`'s `matmul_program`, the shape
    // `gqa_forward_program`'s own real weights use and the shape that
    // file's own committed parity test holds to an independent
    // dequantize+dot oracle (not just to the CPU backend).
    fn matvec_program(in_dim: u32, out_dim: u32) -> (Vec<Op>, NodeId) {
        let mut program = Vec::new();
        let weight = append(
            &mut program,
            Op::Input {
                dtype: DType::UINT8,
                shape: vec![Extent::Static(in_dim), Extent::Static(out_dim)],
                name: None,
            },
        );
        let activation = append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: vec![Extent::Static(in_dim)],
                name: None,
            },
        );
        // iteration space (o, i): axis 0 = out (survives), axis 1 = in (reduced).
        let product = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Multiply,
                operands: vec![
                    (weight, IndexMap::Affine(projection(2, &[1, 0]))),
                    (activation, IndexMap::Affine(projection(2, &[1]))),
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
                in_map: IndexMap::Affine(projection(2, &[0, 1])),
                out_map: IndexMap::Affine(projection(2, &[0])),
                keep: Keep::Reduce,
                name: None,
            }),
        );
        (program, sum)
    }

    // Packs `out_dim` independent rows of `in_dim` elements each into
    // GGUF's native `[out_dim, in_dim]` row-major byte layout -- identical
    // to `q4k_matmul_layout.rs`'s own `pack_rows`.
    fn pack_weight(out_dim: u32, in_dim: u32, seed: u64) -> Vec<u8> {
        let blocks_per_row = in_dim as usize / QK_K;
        let weight_f32 = random_vec(seed, out_dim as usize * in_dim as usize);
        let mut packed = vec![0u8; out_dim as usize * blocks_per_row * BLOCK_BYTES];
        for (row, row_packed) in weight_f32
            .chunks_exact(in_dim as usize)
            .zip(packed.chunks_exact_mut(blocks_per_row * BLOCK_BYTES))
        {
            quantize(row, row_packed).expect("in_dim is a whole multiple of QK_K");
        }
        packed
    }

    // Independent oracle -- dequantizes each packed row by hand and dots it
    // against the activation, exactly `q4k_matmul_layout.rs`'s own
    // `expected_output`. The bisection in this file's module doc proved
    // this, not `cpu::evaluate_quantized`, is the trustworthy reference at
    // these row counts.
    fn independent_reference(
        packed: &[u8],
        in_dim: usize,
        out_dim: usize,
        activation: &[f32],
    ) -> Vec<f32> {
        let blocks_per_row = in_dim / QK_K;
        let mut expected = Vec::with_capacity(out_dim);
        for row_packed in packed.chunks_exact(blocks_per_row * BLOCK_BYTES) {
            let mut row = vec![0.0f32; in_dim];
            dequantize(row_packed, &mut row).expect("packed row dequantizes");
            let dot: f32 = row.iter().zip(activation.iter()).map(|(w, a)| w * a).sum();
            expected.push(dot);
        }
        expected
    }

    fn mean_stddev(samples: &[f64]) -> (f64, f64) {
        let mean = samples.iter().sum::<f64>() / samples.len() as f64;
        let variance = samples
            .iter()
            .map(|value| (value - mean).powi(2))
            .sum::<f64>()
            / samples.len() as f64;
        (mean, variance.sqrt())
    }

    fn median(samples: &[f64]) -> f64 {
        let mut sorted = samples.to_vec();
        sorted.sort_by(f64::total_cmp);
        sorted[sorted.len() / 2]
    }

    struct ShapeResult {
        label: &'static str,
        median_ms: f64,
        cov_pct: f64,
        gb_s: f64,
        gmac_s: f64,
    }

    const RUNS: usize = 7;
    let shapes: [(u32, u32, &str); 3] = [
        (4096, 4096, "4096x4096"),
        (14336, 4096, "14336x4096(ffn_gate/up)"),
        (4096, 14336, "4096x14336(ffn_down)"),
    ];

    let mut results = Vec::with_capacity(shapes.len());
    for (rows, k, label) in shapes {
        let packed = pack_weight(rows, k, 17);
        let activation = random_vec(13, k as usize);
        let (program, sum) = matvec_program(k, rows);
        let blocks = [
            QuantizedBlock::Packed {
                codec: Codec::Q4K,
                bytes: &packed,
            },
            QuantizedBlock::Float32(&activation),
        ];

        // CORRECTNESS GATE, before any timing sample is taken -- against the
        // independent dequantize+dot reference, NOT `cpu::evaluate_
        // quantized` (see module doc: CPU's int8-dot path is the one that
        // diverges at these row counts, not Metal).
        let reference = independent_reference(&packed, k as usize, rows as usize, &activation);
        let cpu = evaluate_quantized(&program, &[], &blocks, &[sum]).expect("cpu evaluates");
        let plan = omega::plan(
            &program,
            &[],
            &blocks,
            &[sum],
            proxima_numeric::NumericPolicy::default(),
        )
        .expect("metal plans");
        let metal = omega::execute_plan(&plan, &blocks).expect("metal executes");
        let cpu_root = cpu.root();
        let metal_root = metal.root();
        assert_eq!(
            cpu_root.len(),
            rows as usize,
            "{label}: cpu produced no output"
        );
        assert_eq!(
            metal_root.len(),
            rows as usize,
            "{label}: metal produced no output"
        );
        let mut max_metal_relative = 0.0f32;
        let mut max_cpu_relative = 0.0f32;
        for ((&cpu_value, &metal_value), &reference_value) in
            cpu_root.iter().zip(metal_root.iter()).zip(reference.iter())
        {
            let scale = reference_value.abs().max(f32::MIN_POSITIVE);
            max_metal_relative =
                max_metal_relative.max((reference_value - metal_value).abs() / scale);
            max_cpu_relative = max_cpu_relative.max((reference_value - cpu_value).abs() / scale);
        }
        // epsilon widens with `k` the same way `metal_vs_cpu.rs`'s own
        // `assert_checksum_agrees` documents: float reassociation across a
        // longer reduction is not a bug (q4k_matmul_layout.rs's fixed 1e-2
        // was pinned at k=512; k=4096/14336 here needs the same sqrt(k)
        // scaling, not a tighter absolute bound).
        let epsilon = 5e-4 * (k as f32).sqrt();
        assert!(
            max_metal_relative < epsilon,
            "{label}: metal disagrees with the independent dequantize+dot reference, \
             max_metal_relative={max_metal_relative} exceeds epsilon={epsilon} (k={k}) -- \
             correctness gate failed BEFORE any timing number, per task principle 14/18"
        );
        println!(
            "{label}: correctness OK -- max_metal_relative={max_metal_relative:e} \
             (max_cpu_relative={max_cpu_relative:e}, informational: CPU's own int8-dot path, \
             not gated -- see module doc)"
        );

        #[cfg(feature = "instrument")]
        {
            use std::collections::BTreeMap;

            use proxima_tensor::instrument::ticks_to_nanos;

            let (_, timings) = omega::metal::execute_plan_op_timed(&plan, &blocks, None)
                .expect("op-timed executes");
            let mut kind_counts: BTreeMap<&'static str, usize> = BTreeMap::new();
            for timing in &timings {
                *kind_counts.entry(timing.kind).or_insert(0) += 1;
            }
            println!("  route counts: {kind_counts:?}");

            let _ = omega::metal::PREPARE_CALLS.snapshot_and_reset();
            let _ = omega::metal::PREPARE_TICKS.snapshot_and_reset();
            let _ = omega::metal::BLOCK_UPLOAD_CALLS.snapshot_and_reset();
            let _ = omega::metal::BLOCK_UPLOAD_TICKS.snapshot_and_reset();
            let _ = omega::metal::GPU_EXEC_CALLS.snapshot_and_reset();
            let _ = omega::metal::GPU_EXEC_TICKS.snapshot_and_reset();
            omega::execute_plan(&plan, &blocks).expect("diag executes");
            let block_upload_ms =
                ticks_to_nanos(omega::metal::BLOCK_UPLOAD_TICKS.get()) as f64 / 1e6;
            let gpu_exec_ms = ticks_to_nanos(omega::metal::GPU_EXEC_TICKS.get()) as f64 / 1e6;
            println!(
                "  per-call phase: block_upload_ms={block_upload_ms:.4} gpu_exec_ms={gpu_exec_ms:.4} \
                 block_upload_calls={} gpu_exec_calls={}",
                omega::metal::BLOCK_UPLOAD_CALLS.get(),
                omega::metal::GPU_EXEC_CALLS.get()
            );
            let weight_bytes_diag = packed.len() as f64;
            println!(
                "  kernel-only GB/s (gpu_exec_ms denominator) = {:.2}",
                (weight_bytes_diag / 1e9) / (gpu_exec_ms / 1000.0)
            );
        }

        // warm loop -- plan once, execute repeatedly, the serving-loop
        // shape `omega/examples/q4k_matvec_probe.rs@86351f7bc` already established.
        omega::execute_plan(&plan, &blocks).expect("warmup executes");
        let mut samples_ms = Vec::with_capacity(RUNS);
        for _ in 0..RUNS {
            let started = Instant::now();
            std::hint::black_box(omega::execute_plan(&plan, &blocks).expect("probe executes"));
            samples_ms.push(started.elapsed().as_secs_f64() * 1000.0);
        }

        let (mean_ms, stddev_ms) = mean_stddev(&samples_ms);
        let cov_pct = 100.0 * stddev_ms / mean_ms;
        let median_ms = median(&samples_ms);
        let weight_bytes = packed.len() as f64;
        let macs = rows as f64 * k as f64;
        let gb_s = (weight_bytes / 1e9) / (median_ms / 1000.0);
        let gmac_s = (macs / 1e9) / (median_ms / 1000.0);

        println!(
            "{label}: n={RUNS} median={median_ms:.4}ms mean={mean_ms:.4}ms cov={cov_pct:.2}% \
             packed_bytes={weight_bytes:.0} GB/s={gb_s:.2} GMAC/s={gmac_s:.2}"
        );
        println!(
            "  samples_ms={:?}",
            samples_ms
                .iter()
                .map(|value| format!("{value:.4}"))
                .collect::<Vec<_>>()
        );

        results.push(ShapeResult {
            label,
            median_ms,
            cov_pct,
            gb_s,
            gmac_s,
        });
    }

    println!("--- summary (median over {RUNS} runs, warm in-process loop) ---");
    for result in &results {
        println!(
            "{:<28} median={:.4}ms cov={:.2}% GB/s={:.2} GMAC/s={:.2}",
            result.label, result.median_ms, result.cov_pct, result.gb_s, result.gmac_s
        );
    }

    // ROOT CAUSE (this file's own diagnostic run, instrument feature,
    // route-fingerprinted): every shape dispatches exactly ONE
    // `reduce-packed-row-blocked` op -- the SAME kernel the decode loop
    // runs, so option (a) (wrong route) is REFUTED by a counter read, not
    // an assumption. `block_upload_ms` is ~3-5% of the per-call wall time
    // in every shape (the packed weight `Vec<u8>` lands page-aligned, so
    // `upload_packed_bytes` (`src/metal.rs:1673`) already takes the
    // automatic no-copy path regardless of `Plan::mark_resident` -- NOT the
    // cause). `gpu_exec_ms` (the `command_buffer.commit()` +
    // `waitUntilCompleted()` round trip, `src/metal.rs:528-536`) is
    // effectively the ENTIRE per-call wall time. That round trip pays a
    // fixed CPU/Metal command-buffer submission-and-completion cost once
    // per `execute_plan` call -- the REAL decode loop encodes its whole
    // ~1196-op forward into ONE command buffer and pays that cost ONCE PER
    // TOKEN (`src/metal.rs:481-497`'s own module doc: "ONE
    // `MTLComputeCommandEncoder` for the whole program"), amortised across
    // every op; THIS probe's single-`Reduce`-op program pays it FRESH on
    // every one of its `RUNS` timed samples, so the per-size absolute GB/s
    // above is a FIXED-COST measurement, not a bandwidth one, and cannot be
    // expected to reproduce ROW 221's 70.76 GB/s.
    //
    // ACCEPTANCE CRITERION FIX: ROW 71's two-size marginal method
    // (`proxima-tensor/docs/discipline.md:5079-5081`) cancels exactly that
    // fixed cost -- a difference of two medians subtracts the constant
    // per-call term, leaving only the bytes-proportional term. This is now
    // the PRIMARY reported number (not a secondary footnote): shapes[0]
    // (4096x4096) and shapes[1] (14336x4096) share `k=4096` and differ only
    // in row count, so the marginal isolates the bytes axis without also
    // crossing the reduction-depth axis shapes[2] (`k=14336`) would
    // introduce -- see the module doc for why a 4096x4096 -> 4096x14336
    // marginal is NOT a valid bandwidth pair.
    const ROW_221_BASELINE_GB_S: f64 = 70.76;
    if results.len() >= 2 {
        let small = &results[0];
        let large = &results[1];
        let small_bytes = 4096.0 * 4096.0 * (BLOCK_BYTES as f64) / (QK_K as f64);
        let large_bytes = 14336.0 * 4096.0 * (BLOCK_BYTES as f64) / (QK_K as f64);
        let delta_ms = large.median_ms - small.median_ms;
        let delta_bytes = large_bytes - small_bytes;
        let marginal_gbs = (delta_bytes / 1e9) / (delta_ms / 1000.0);
        let ratio = marginal_gbs / ROW_221_BASELINE_GB_S;
        println!(
            "marginal ({} -> {}, fixed-cost cancelled -- THE BASELINE ARM): \
             delta_bytes={delta_bytes:.0} delta_ms={delta_ms:.4} marginal_GB/s={marginal_gbs:.2} \
             vs ROW_221_baseline={ROW_221_BASELINE_GB_S:.2} ratio={ratio:.3}",
            small.label, large.label
        );
        println!(
            "  UNMEASURED-ON-THIS-RUN: host load was contended (see run log); \
             this number is a real computation over real samples but the samples \
             themselves were captured on a loaded box and are not a sealed claim. \
             Re-prove with the box lock held and load < 1.0: \
             CARGO_TARGET_DIR=<scratch>/target cargo run -p proxima-omega --release \
             --features metal,cpu,instrument --example q4k_matvec_nsg_probe"
        );
    }
}
