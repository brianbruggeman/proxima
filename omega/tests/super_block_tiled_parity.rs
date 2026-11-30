//! The cooperative super-block tiled read on Metal (the lane-run arm of `push_cooperative_reduce_body`,
//! taken where `lower` wrote `reduce_lane_run`) against the CPU evaluator over the host-decoded weights,
//! for every 256-element block format `run_admits` accepts at a run of 8. The row-blocked body is
//! switched off for the format by `PROXIMA_PACKED_ROW_DISABLE` so the cooperative arm renders; the env
//! is mutated here, so this stays its own binary.
#![cfg(all(feature = "metal", target_os = "macos"))]
// workspace lints deny unwrap/expect and an integration test binary is not cfg(test), so a failed fixture read must be an allowed panic.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use omega::msl::codec_cache_key;
use omega::operand_format_token;
use proxima_numeric::codec::Codec;
use proxima_numeric::run_plan::run_admits;
use proxima_numeric::{DType, NumericFormat, NumericPolicy, decode_blocks, encode_blocks};
use proxima_tensor::test_support::Lcg;
use proxima_tensor::{
    Extent, IndexMap, Keep, NodeId, Op, QuantizedBlock, Reduce, ReduceInit, ScalarOp, append,
    evaluate, projection,
};

const ROW_DISABLE_ENV: &str = "PROXIMA_PACKED_ROW_DISABLE";
const SUPER_BLOCK_ELEMENTS: u16 = 256;
const LANE_RUN: u16 = 8;

fn weight_row_program(
    rows: u32,
    k: u32,
    weight_dtype: DType,
    element_dtype: DType,
) -> (Vec<Op>, NodeId) {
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
            dtype: element_dtype,
            shape: vec![Extent::Static(k), Extent::Static(1)],
            name: None,
        },
    );
    let product = append(
        &mut program,
        Op::Elementwise {
            dtype: element_dtype,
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
            dtype: element_dtype,
            body: ScalarOp::Add,
            init: ReduceInit::Zero,
            operand: product,
            in_map: IndexMap::Affine(projection(3, &[0, 1, 2])),
            out_map: IndexMap::Affine(projection(3, &[0, 1])),
            keep: Keep::Reduce,
            name: Some("super_block_tiled".into()),
        }),
    );
    (program, sum)
}

fn assert_every_super_block_format_matches_cpu(rows: u32, blocks_per_row: usize) {
    let element_dtype = NumericFormat::default()
        .to_dtype()
        .expect("the default format is a dense scalar");
    let random_vec = |seed: u64, count: usize| {
        let mut lcg = Lcg(seed);
        (0..count)
            .map(|_| lcg.next_unit() * 4.0 - 2.0)
            .collect::<Vec<_>>()
    };
    let quantized_row = |format: &Codec, weights: &[_]| {
        let block_bytes = usize::from(format.bytes_per_block());
        let blocks = weights.len() / usize::from(format.packed_elements());
        let mut packed = vec![0u8; blocks * block_bytes];
        encode_blocks(format, weights, &mut packed).ok()?;
        Some(packed)
    };
    let probe = random_vec(3, usize::from(SUPER_BLOCK_ELEMENTS));
    let formats: Vec<Codec> = Codec::ALL
        .into_iter()
        .filter(|format| !format.is_quantized_activation())
        .filter(|format| {
            format
                .block_layout()
                .is_some_and(|layout| layout.elements == SUPER_BLOCK_ELEMENTS)
        })
        .filter(|format| run_admits(format, LANE_RUN))
        .filter(|format| quantized_row(format, &probe).is_some())
        .collect();
    assert!(formats.len() >= 3, "{} super-block formats", formats.len());
    for format in formats {
        let k = usize::from(format.packed_elements()) * blocks_per_row;
        let weights = random_vec(17, rows as usize * k);
        let activation = random_vec(13, k);
        let packed = quantized_row(&format, &weights).expect("the format passed the encode probe");
        let mut decoded = vec![0.0; rows as usize * k];
        decode_blocks(&format, &packed, &mut decoded).expect("a whole number of blocks decodes");
        let (program, sum) = weight_row_program(rows, k as u32, element_dtype, element_dtype);
        let cpu = evaluate(&program, &[], &[&decoded, &activation], &[sum])
            .expect("the decoded weight row evaluates on the cpu");

        let (arm_keys, arm) =
            temp_env::with_var(ROW_DISABLE_ENV, Some(codec_cache_key(format)), || {
                let (program, sum) =
                    weight_row_program(rows, k as u32, element_dtype, element_dtype);
                let blocks = [
                    QuantizedBlock::Packed {
                        codec: format,
                        bytes: &packed,
                    },
                    QuantizedBlock::from(&activation[..]),
                ];
                let plan = omega::plan(
                    &program,
                    &[],
                    &blocks,
                    &[sum],
                    NumericPolicy::llama_relaxed(),
                )
                .expect("metal plans the packed weight row");
                let keys = plan
                    .kernel_keys()
                    .expect("the plan exposes its kernel keys");
                let run =
                    omega::execute_plan(&plan, &blocks).expect("metal runs the packed weight row");
                (keys, run.root().to_vec())
            });

        let row_blocked = format!(
            "_c{}{}B",
            operand_format_token(Some(format)),
            operand_format_token(None)
        );
        assert!(
            !arm_keys.iter().any(|key| key.contains(&row_blocked)),
            "switching the row-blocked body off must keep it out of the plan: {arm_keys:?}"
        );
        let expected = cpu.root();
        assert_eq!(arm.len(), rows as usize, "one output per row");
        assert_eq!(arm.len(), expected.len());
        let peak = expected
            .iter()
            .map(|value| value.abs())
            .reduce(|peak, value| peak.max(value))
            .expect("rows is nonzero");
        assert!(peak > 0.0, "degenerate fixture: every expected row is zero");
        let worst = arm
            .iter()
            .zip(expected)
            .map(|(got, want)| {
                assert!(got.is_finite(), "metal produced a non-finite value: {got}");
                (got - want).abs()
            })
            .reduce(|worst, value| worst.max(value))
            .expect("rows is nonzero");
        eprintln!(
            "super-block tiled {format:?} keys={arm_keys:?} rows={rows} k={k} worst={worst} peak={peak}"
        );
        assert!(
            worst / peak < 1.0e-5,
            "{format:?}: cooperative arm disagrees with the cpu: worst={worst} peak={peak}"
        );
    }
}

#[test]
fn cooperative_super_block_arm_matches_the_cpu_over_one_super_block() {
    assert_every_super_block_format_matches_cpu(6, 1);
}

#[test]
fn cooperative_super_block_arm_matches_the_cpu_over_four_super_blocks() {
    assert_every_super_block_format_matches_cpu(7, 4);
}
