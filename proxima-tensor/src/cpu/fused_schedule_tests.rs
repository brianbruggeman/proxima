use super::tests::matmul_program_rhs_transposed;
use super::*;
use std::fs;
use std::path::PathBuf;

use crate::{Executes, Form};
use proxima_numeric::{NumericFormat, NumericPolicy, decode_blocks, encode_blocks};

pub(super) const TOKENS: usize = 3;
pub(super) const FEATURES: usize = 4;
pub(super) const REDUCTION: usize = 256;
pub(super) const ELEMENTS: usize = FEATURES * REDUCTION;

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../proxima-numeric/tests/fixtures/llama_dequant")
}

fn fixture_bytes(name: &str) -> Option<Vec<u8>> {
    fs::read(fixture_dir().join(format!("{name}.bin"))).ok()
}

fn fixture_named(format: NumericFormat) -> Option<Vec<u8>> {
    let manifest = fs::read_to_string(fixture_dir().join("manifest.tsv")).ok()?;
    manifest
        .lines()
        .skip(1)
        .filter_map(|line| line.split('\t').next())
        .find(|name| NumericFormat::from_name(&name.to_ascii_lowercase()) == Some(format))
        .and_then(fixture_bytes)
}

/// Real llama.cpp block bytes when a fixture exists for the format, else the values of the
/// first scalar-layout fixture that decodes to a whole `ELEMENTS` run, encoded by the format's
/// own encoder.
pub(super) fn weight_bytes(format: NumericFormat) -> Vec<u8> {
    if let Some(bytes) = fixture_named(format) {
        return bytes;
    }
    let values = NumericFormat::ALL
        .into_iter()
        .filter(|source| source.block_layout().is_none())
        .find_map(|source| {
            let packed = fixture_named(source)?;
            let mut decoded = vec![0.0; ELEMENTS];
            decode_blocks(&source, &packed, &mut decoded).ok()?;
            Some(decoded)
        })
        .expect("a scalar-layout fixture ships with proxima-numeric");
    let length = format
        .packed_len(ELEMENTS)
        .expect("1024 elements are whole blocks");
    let mut bytes = vec![0_u8; length];
    encode_blocks(&format, &values, &mut bytes)
        .unwrap_or_else(|error| panic!("{format:?} encode: {error:?}"));
    bytes
}

/// The step bind with `executes`' fused-decode and position folds written into each op's
/// lowered schedule, the way `lower` writes them for a device with those grants.
fn bind_under(
    executes: &Executes,
    program: &[Op],
    symbols: &[u64],
    outputs: &[NodeId],
    options: StepOptions,
    formats: &bind::LeafFormats,
) -> Result<(Vec<BoundOp>, shape::Shapes), TensorError> {
    let (mut bound, shapes) = bind_step_ops(program, symbols, outputs, options, formats, None)?;
    for op in &mut bound {
        op.cpu_packed_dot = bind::packed_dot_schedule(op, options.numeric_policy, executes);
    }
    Ok((bound, shapes))
}

#[test]
fn every_format_fuses_decode_then_fold_bit_equal_to_the_reference() {
    let fused = Executes::CPU
        .without(Form::ActivationQuantizedDot)
        .without(Form::PositionTiledPacked);
    let declined = fused.without(Form::FusedDecodeDot);
    let (program, output) =
        matmul_program_rhs_transposed(TOKENS as u32, REDUCTION as u32, FEATURES as u32);
    let mut compared = 0usize;
    for format in NumericFormat::ALL {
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

        let row_bytes = weights.len() / FEATURES;
        let block_elements = usize::from(format.packed_elements());
        let step = fused_decode_step_blocks(block_elements) * block_elements;
        let mut row_values = vec![0.0; REDUCTION];
        let rows: Vec<Vec<_>> = weights
            .chunks_exact(row_bytes)
            .map(|row| {
                decode_blocks(&format, row, &mut row_values).expect("fixture row decodes");
                row_values.clone()
            })
            .collect();
        let reference: Vec<_> = activation
            .as_chunks::<REDUCTION>()
            .0
            .iter()
            .flat_map(|token| {
                rows.iter().map(|row| {
                    row.chunks(step)
                        .zip(token.chunks(step))
                        .fold(0.0, |acc, (weight, input)| {
                            dot_fold_fused_multiply_add(
                                weight,
                                input,
                                DotFold {
                                    len: weight.len(),
                                    init: acc,
                                    seeded: true,
                                },
                            )
                        })
                })
            })
            .collect();

        let blocks = [
            QuantizedBlock::from(activation.as_slice()),
            QuantizedBlock::Packed {
                codec: format,
                bytes: &weights,
            },
        ];
        for (executes, path) in [(fused, "fused"), (declined, "declined")] {
            let evaluated = evaluate_quantized_with_policy(
                (&program, &[], &blocks, &[output]),
                (&mut BufferPools::default(), &mut None),
                None,
                (true, true, NumericPolicy::bit_exact(), None, None),
                |program, symbols, outputs, options, formats, _template| {
                    bind_under(&executes, program, symbols, outputs, options, formats)
                },
            )
            .unwrap_or_else(|error| panic!("{format:?} {path} path failed: {error:?}"));
            let produced = evaluated
                .get(output)
                .expect("the output node is evaluated")
                .0;
            assert_eq!(
                produced.len(),
                reference.len(),
                "{format:?} {path} output length"
            );
            let mismatch = produced
                .iter()
                .zip(&reference)
                .position(|(got, want)| got.to_bits() != want.to_bits());
            assert_eq!(
                mismatch, None,
                "{format:?} {path} result differs from decode_blocks then the fold at the first mismatching element"
            );
        }
        compared += 1;
    }
    assert_eq!(
        compared,
        NumericFormat::ALL.len(),
        "every format is compared"
    );
}

#[test]
fn a_packed_reduce_bound_without_lowering_refuses_with_the_not_lowered_reason() {
    let format = NumericFormat::ALL[0];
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
    let (program, output) =
        matmul_program_rhs_transposed(TOKENS as u32, REDUCTION as u32, FEATURES as u32);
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
        (true, true, NumericPolicy::bit_exact(), None, None),
        |program, symbols, outputs, options, formats, template| {
            let (mut bound, shapes) =
                bind_step_ops(program, symbols, outputs, options, formats, template)?;
            for op in bound
                .iter_mut()
                .filter(|op| matches!(op.kind, BoundOpKind::Reduce { .. }))
            {
                op.cpu_packed_dot = None;
            }
            Ok((bound, shapes))
        },
    );
    match evaluated {
        Err(TensorError::NotLowerable { node, reason }) => {
            assert_eq!(node, output, "the refused op is the packed reduce");
            assert_eq!(
                reason,
                "cpu packed dot not lowered: bind through omega cpu_step_binder"
            );
        }
        Ok(_) => panic!("an unlowered packed reduce must refuse, not evaluate"),
        Err(error) => panic!("expected the not-lowered refusal, got {error:?}"),
    }
}

#[test]
fn the_lowered_fused_decode_equals_the_grant_read_for_every_format() {
    let fused = Executes::CPU
        .without(Form::ActivationQuantizedDot)
        .without(Form::PositionTiledPacked);
    let declined = fused.without(Form::FusedDecodeDot);
    let (program, output) =
        matmul_program_rhs_transposed(TOKENS as u32, REDUCTION as u32, FEATURES as u32);
    let shapes = crate::shape::infer(&program, &[]).expect("the matmul program infers");
    let activation = vec![0.0; TOKENS * REDUCTION];
    let options = StepOptions {
        fuse_cached_attention: true,
        allow_fusion: true,
        numeric_policy: NumericPolicy::bit_exact(),
    };
    let mut compared = 0usize;
    let mut admitted = 0usize;
    let mut declined_count = 0usize;
    for format in NumericFormat::ALL {
        let weights = weight_bytes(format);
        let blocks = [
            QuantizedBlock::from(activation.as_slice()),
            QuantizedBlock::Packed {
                codec: format,
                bytes: &weights,
            },
        ];
        let (_, planning, formats) = step_bind_request(&program, &shapes, &blocks, &[output])
            .expect("the step request derives for the format");
        let (bound, _) = bind_step_ops(&program, &[], &planning, options, &formats, None)
            .expect("the matmul program binds for the format");
        let packed_reduce = bound
            .iter()
            .find(|op| matches!(op.kind, BoundOpKind::Reduce { .. }))
            .expect("the matmul program binds one packed reduce");
        for executes in [fused, declined] {
            let policy = NumericPolicy::bit_exact();
            let schedule = crate::bind::packed_dot_schedule(packed_reduce, policy, &executes)
                .unwrap_or_else(|| panic!("{format:?} under {executes:?} earns a schedule"));
            assert_eq!(
                schedule.fused_decode,
                executes.forms.contains(Form::FusedDecodeDot),
                "{format:?} lowered fused_decode equals the old grant read"
            );
            assert_eq!(schedule.activation, None, "{format:?} activation stays open");
            if schedule.fused_decode {
                admitted += 1;
            } else {
                declined_count += 1;
            }
        }
        compared += 1;
    }
    assert_eq!(
        (compared, admitted, declined_count),
        (36, 36, 36),
        "compared/admitted/declined pin"
    );
}
