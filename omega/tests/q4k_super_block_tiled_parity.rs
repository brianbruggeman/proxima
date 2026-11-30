//! The cooperative super-block tiled read on Metal (`q4k_super_block_tiled`'s arm of
//! `push_cooperative_reduce_body`) against the CPU evaluator over the host-dequantized weights.
//! The row-blocked body is switched off by `PROXIMA_PACKED_ROW_DISABLE` so the cooperative arm
//! renders; the env is mutated here, so this stays its own binary.
#![cfg(all(feature = "metal", target_os = "macos"))]
// workspace lints deny unwrap/expect and an integration test binary is not cfg(test), so a failed fixture read must be an allowed panic.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use proxima_gguf::quant::q4_k::{BLOCK_BYTES, QK_K, dequantize, quantize};
use proxima_numeric::codec::Codec;
use proxima_numeric::{DType, NumericPolicy};
use proxima_tensor::test_support::Lcg;
use proxima_tensor::{
    Extent, IndexMap, Keep, NodeId, Op, QuantizedBlock, Reduce, ReduceInit, ScalarOp, append,
    evaluate, projection,
};

const ROW_DISABLE_ENV: &str = "PROXIMA_PACKED_ROW_DISABLE";
const ROW_DISABLE_SPELLING: &str = "q4k";
const RELATIVE_TOLERANCE: f32 = 1.0e-5;

fn random_vec(seed: u64, count: usize) -> Vec<f32> {
    let mut lcg = Lcg(seed);
    (0..count).map(|_| lcg.next_unit() * 4.0 - 2.0).collect()
}

fn matvec_program(rows: u32, k: u32, weight_dtype: DType) -> (Vec<Op>, NodeId) {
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
            name: Some("q4k_super_block_tiled".into()),
        }),
    );
    (program, sum)
}

struct Fixture {
    rows: u32,
    k: u32,
    packed: Vec<u8>,
    dequantized: Vec<f32>,
    activation: Vec<f32>,
}

fn fixture(rows: u32, blocks_per_row: usize) -> Fixture {
    let k = (QK_K * blocks_per_row) as u32;
    let weights = random_vec(17, rows as usize * k as usize);
    let activation = random_vec(13, k as usize);
    let mut packed = vec![0u8; rows as usize * blocks_per_row * BLOCK_BYTES];
    for (row, bytes) in weights
        .chunks_exact(k as usize)
        .zip(packed.chunks_exact_mut(blocks_per_row * BLOCK_BYTES))
    {
        quantize(row, bytes).expect("row length is a whole multiple of QK_K");
    }
    let mut dequantized = vec![0.0f32; rows as usize * k as usize];
    for (bytes, row) in packed
        .chunks_exact(blocks_per_row * BLOCK_BYTES)
        .zip(dequantized.chunks_exact_mut(k as usize))
    {
        dequantize(bytes, row).expect("a whole number of q4_k super-blocks");
    }
    Fixture {
        rows,
        k,
        packed,
        dequantized,
        activation,
    }
}

fn metal_run(fixture: &Fixture, row_disable: Option<&str>) -> (Vec<String>, Vec<f32>) {
    temp_env::with_var(ROW_DISABLE_ENV, row_disable, || {
        let (program, sum) = matvec_program(fixture.rows, fixture.k, DType::UINT8);
        let blocks = [
            QuantizedBlock::Packed {
                codec: Codec::Q4K,
                bytes: &fixture.packed,
            },
            QuantizedBlock::Float32(&fixture.activation),
        ];
        let plan = omega::plan(
            &program,
            &[],
            &blocks,
            &[sum],
            NumericPolicy::llama_relaxed(),
        )
        .expect("metal plans the packed matvec");
        let keys = plan
            .kernel_keys()
            .expect("the plan exposes its kernel keys");
        let run = omega::execute_plan(&plan, &blocks).expect("metal runs the packed matvec");
        (keys, run.root().to_vec())
    })
}

fn assert_cooperative_arm_matches_cpu(rows: u32, blocks_per_row: usize) {
    let fixture = fixture(rows, blocks_per_row);
    let (program, sum) = matvec_program(fixture.rows, fixture.k, DType::FLOAT32);
    let cpu = evaluate(
        &program,
        &[],
        &[&fixture.dequantized, &fixture.activation],
        &[sum],
    )
    .expect("the dequantized f32 matvec evaluates on the cpu");
    let (arm_keys, arm) = metal_run(&fixture, Some(ROW_DISABLE_SPELLING));
    let (row_keys, _) = metal_run(&fixture, None);

    assert_ne!(
        arm_keys, row_keys,
        "switching the row-blocked body off must select a different kernel"
    );
    let expected = cpu.root();
    assert_eq!(arm.len(), rows as usize, "one output per row");
    assert_eq!(arm.len(), expected.len());
    let peak = expected
        .iter()
        .map(|value| value.abs())
        .fold(0.0f32, f32::max);
    assert!(peak > 0.0, "degenerate fixture: every expected row is zero");
    let worst = arm.iter().zip(expected).fold(0.0f32, |worst, (got, want)| {
        assert!(got.is_finite(), "metal produced a non-finite value: {got}");
        worst.max((got - want).abs())
    });
    eprintln!(
        "q4k super-block tiled keys={arm_keys:?} rows={rows} k={} worst={worst} peak={peak}",
        fixture.k
    );
    assert!(
        worst / peak < RELATIVE_TOLERANCE,
        "cooperative arm disagrees with the cpu: worst={worst} peak={peak}"
    );
}

#[test]
fn cooperative_super_block_arm_matches_the_cpu_over_one_super_block() {
    assert_cooperative_arm_matches_cpu(6, 1);
}

#[test]
fn cooperative_super_block_arm_matches_the_cpu_over_four_super_blocks() {
    assert_cooperative_arm_matches_cpu(7, 4);
}
