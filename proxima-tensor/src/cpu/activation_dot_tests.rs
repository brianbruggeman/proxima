use super::run_reduce_scan::{ACTIVATION_DOT_ROWS, ActivationDotKernels, SuperBlockDot};
use super::fused_schedule_tests::{ELEMENTS, FEATURES, REDUCTION, TOKENS, weight_bytes};
use super::tests::matmul_program_rhs_transposed;
use super::*;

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
            (Executes::CPU, true, true, policy, None, None),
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
