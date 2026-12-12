use super::run_reduce_scan::{ACTIVATION_DOT_ROWS, ActivationDotKernels, SuperBlockDot};
use super::fused_schedule_tests::{ELEMENTS, FEATURES, REDUCTION, TOKENS, weight_bytes};
use super::tests::matmul_program_rhs_transposed;
use super::*;

use proxima_numeric::block_layout::BlockLayout;
use proxima_numeric::{NumericFormat, NumericPolicy, decode_blocks};

#[test]
fn the_wide_fold_output_equals_the_registered_kernel_called_directly_for_every_row() {
    let (program, output) =
        matmul_program_rhs_transposed(TOKENS as u32, REDUCTION as u32, FEATURES as u32);
    let policy = NumericPolicy::bit_exact().with_activation_quantization(true);
    let mut compared = 0usize;
    for row in ACTIVATION_DOT_ROWS {
        let format = NumericFormat::Block(row.weight);
        let weights = weight_bytes(format);
        let mut decoded = vec![0.0; ELEMENTS];
        decode_blocks(&format, &weights, &mut decoded).expect("fixture weights decode");
        let activation: Vec<_> = decoded
            .iter()
            .rev()
            .cycle()
            .take(TOKENS * REDUCTION)
            .copied()
            .collect();
        let mut direct = vec![0.0; TOKENS * FEATURES];
        run_wide_fold!(
            row,
            (&weights, FEATURES),
            (&activation, TOKENS),
            None,
            direct.as_mut_slice()
        )
        .expect("the registered kernel runs");
        let blocks = [
            QuantizedBlock::from(activation.as_slice()),
            QuantizedBlock::Packed {
                codec: format,
                bytes: &weights,
            },
        ];
        let evaluated = evaluate_quantized_with_policy(
            (&program, &[], &blocks, &[output]),
            (&mut BufferPools::default(), &mut None),
            None,
            (true, true, policy, None, None),
            bind_step_ops,
        )
        .unwrap_or_else(|error| panic!("{format:?} evaluates: {error:?}"));
        let produced = evaluated.get(output).expect("the output is evaluated").0;
        let produced_bits: Vec<u32> = produced.iter().map(|value| value.to_bits()).collect();
        let direct_bits: Vec<u32> = direct.iter().map(|value| value.to_bits()).collect();
        assert_eq!(produced_bits, direct_bits, "{format:?}");
        compared += 1;
    }
    assert_eq!(compared, ACTIVATION_DOT_ROWS.len());
    assert!(compared >= 2, "the staged family rows always register");
}

#[cfg(all(
    feature = "cohort-staged-graph",
    any(
        feature = "q4k-int8-dot",
        feature = "q5k-int8-dot",
        feature = "q6k-int8-dot"
    )
))]
#[test]
fn the_staged_batch_equals_the_registered_wide_fold_kernel_for_every_super_block_row() {
    use super::tests::two_dim_contraction_reduce;

    const ROWS: usize = 256;
    const UNITS: usize = 2;
    const JOINTS: usize = REDUCTION;
    const WIDTH: usize = UNITS * JOINTS;

    let cohort = nest_cohort().expect("the process cohort builds on a test host");
    let session = cohort.enter().expect("no other forward holds the cohort");
    let mut compared = 0usize;
    for row in ACTIVATION_DOT_ROWS {
        if !matches!(row.kernels, ActivationDotKernels::SuperBlock(_)) {
            continue;
        }
        let format = NumericFormat::Block(row.weight);
        let one_row = weight_bytes(format);
        let weights: Vec<u8> = one_row.repeat(ROWS * WIDTH / ELEMENTS);
        let mut decoded = vec![0.0; ELEMENTS];
        decode_blocks(&format, &one_row, &mut decoded).expect("fixture weights decode");
        let activation: Vec<_> = decoded.iter().rev().cycle().take(WIDTH).copied().collect();
        let mut direct = vec![0.0; ROWS];
        run_wide_fold!(
            row,
            (&weights, ROWS),
            (&activation, 1),
            None,
            direct.as_mut_slice()
        )
        .expect("the registered kernel runs");

        let mut resolved = two_dim_contraction_reduce(ROWS, UNITS, JOINTS, false);
        resolved.cpu_packed_dot = Some(crate::PackedDotSchedule {
            activation: Some(NumericFormat::Block(row.activation)),
            fused_decode: false,
            positions: crate::PositionFold { tiled: false, wide: false },
        });
        let buffers: Vec<Option<Cow<'_, [_]>>> =
            vec![None, Some(Cow::Borrowed(activation.as_slice()))];
        let mut quantize_cache: Vec<Option<Arc<[u8]>>> = vec![None; 3];
        let plan = build_matmul_stage_plan(
            &resolved,
            &buffers,
            QuantizedBlock::Packed {
                codec: format,
                bytes: &weights,
            },
            NodeId(0),
            &session,
            &mut quantize_cache,
        )
        .expect("a lowerable matmul shape")
        .expect("the staged batch plans a registered super-block row");
        let staged: Vec<u32> = plan
            .weights
            .chunks(plan.row_bytes)
            .map(|weight_row| {
                (plan.dot_fn)(weight_row, &plan.activation_q8k[..plan.q8k_row_bytes])
                    .expect("the staged dot runs")
                    .to_bits()
            })
            .collect();
        let direct_bits: Vec<u32> = direct.iter().map(|value| value.to_bits()).collect();
        assert_eq!(staged, direct_bits, "{format:?}");
        compared += 1;
    }
    assert!(compared > 0, "a super-block row is registered");
}

#[cfg(feature = "cohort-staged-graph")]
#[test]
fn a_lowered_activation_with_no_registered_row_is_refused_by_the_staged_batch() {
    use super::tests::two_dim_contraction_reduce;

    let mut resolved = two_dim_contraction_reduce(4, 1, 256, false);
    resolved.cpu_packed_dot = Some(crate::PackedDotSchedule {
        activation: Some(NumericFormat::Block(BlockLayout::Q8_0)),
        fused_decode: false,
        positions: crate::PositionFold { tiled: false, wide: false },
    });
    let weights = [0u8; 4];
    let refused = staged_dot_fn(
        &resolved,
        QuantizedBlock::Packed {
            codec: NumericFormat::Block(BlockLayout::Q4_K),
            bytes: &weights,
        },
    );
    assert!(matches!(
        refused,
        Err(TensorError::ActivationDotUnregistered { .. })
    ));
}

#[test]
fn the_quantized_reduce_body_reads_no_codec_name_and_no_device_grant() {
    let source = include_str!("run_reduce_scan.rs");
    let start = source
        .find("fn run_reduce_quantized<")
        .expect("the quantized reduce is in its module");
    let rest = &source[start..];
    let end = rest.find("\n}\n").expect("the function body closes");
    let code: Vec<&str> = rest[..end]
        .lines()
        .filter(|line| !line.trim_start().starts_with("//"))
        .collect();
    assert!(code.len() > 100, "the scan reads the whole body, not {} lines", code.len());
    let by_name = code.iter().filter(|line| line.contains("Codec::")).count();
    let by_grant = code.iter().filter(|line| line.contains("executes.forms")).count();
    assert_eq!((by_name, by_grant), (0, 0));
}
