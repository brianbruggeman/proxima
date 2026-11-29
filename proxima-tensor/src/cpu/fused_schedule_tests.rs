use super::*;
use crate::op::{Extent, ReduceInit};
use crate::spec::{elementwise as append_elementwise, input_leaf, reduce};
use std::fs;
use std::path::PathBuf;

use proxima_numeric::{NumericFormat, NumericPolicy, decode_blocks, encode_blocks};

const TOKENS: usize = 3;
const FEATURES: usize = 4;
const REDUCTION: usize = 256;
const ELEMENTS: usize = FEATURES * REDUCTION;
const SOURCE_FIXTURE: &str = "bf16";

fn weight_activation_matmul(reduction: usize) -> (Vec<Op>, NodeId) {
    let mut program = Vec::new();
    let weight = input_leaf(
        &mut program,
        DType::FLOAT32,
        vec![Extent::Static(FEATURES as u32), Extent::Static(reduction as u32)],
        "weight",
    );
    let activation = input_leaf(
        &mut program,
        DType::FLOAT32,
        vec![Extent::Static(TOKENS as u32), Extent::Static(reduction as u32)],
        "activation",
    );
    let product = append_elementwise(
        &mut program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[(weight, "fi->tfi"), (activation, "ti->tfi")],
    )
    .expect("product axes");
    let output = reduce(
        &mut program,
        DType::FLOAT32,
        ScalarOp::Add,
        ReduceInit::Zero,
        product,
        "tfi->tfi",
        "tf->tfi",
    )
    .expect("reduction axes");
    (program, output)
}

fn run(
    executes: Executes,
    format: NumericFormat,
    weight_bytes: &[u8],
    activation: &[f32],
    reduction: usize,
) -> Result<Vec<f32>, TensorError> {
    let (program, output) = weight_activation_matmul(reduction);
    let named = [
        ("weight", QuantizedBlock::Packed { codec: format, bytes: weight_bytes }),
        ("activation", QuantizedBlock::Float32(activation)),
    ];
    let blocks = resolve_named_blocks_with_experts(&program, &named, None)?;
    let evaluated = evaluate_quantized_with_policy(
        (&program, &[], &blocks, &[output]),
        (&mut BufferPools::default(), &mut None),
        None,
        (executes, true, true, NumericPolicy::bit_exact(), None, None),
    )?;
    Ok(evaluated.get(output).ok_or(TensorError::Empty)?.0.to_vec())
}

fn ordered_bits(value: f32) -> i64 {
    let bits = i64::from(value.to_bits() as i32);
    if bits < 0 { i64::from(i32::MIN) - bits } else { bits }
}

fn max_ulp(left: &[f32], right: &[f32]) -> i64 {
    left.iter()
        .zip(right)
        .map(|(a, b)| (ordered_bits(*a) - ordered_bits(*b)).abs())
        .max()
        .unwrap_or(0)
}

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../proxima-numeric/tests/fixtures/llama_dequant")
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

/// Real llama.cpp block bytes when a fixture exists for the format, else the bf16 fixture's
/// values encoded by the format's own encoder.
fn weight_bytes(format: NumericFormat) -> Vec<u8> {
    if let Some(bytes) = fixture_named(format) {
        return bytes;
    }
    let source = fixture_bytes(SOURCE_FIXTURE).expect("bf16 fixture ships with proxima-numeric");
    let mut values = vec![0.0_f32; ELEMENTS];
    decode_blocks(&NumericFormat::BFloat16, &source, &mut values).expect("bf16 fixture decodes");
    let length = format.packed_len(ELEMENTS).expect("1024 elements are whole blocks");
    let mut bytes = vec![0_u8; length];
    encode_blocks(&format, &values, &mut bytes).unwrap_or_else(|error| panic!("{format:?} encode: {error:?}"));
    bytes
}

/// `decode_blocks` of each weight row, then the fused kernel's own fold over the same step width:
/// the reference `FusedDecodeDot` must reproduce bit for bit. Rows come out `[token][feature]`.
fn decoded_fold_reference(format: NumericFormat, weights: &[u8], activation: &[f32]) -> Vec<f32> {
    let row_bytes = weights.len() / FEATURES;
    let block_elements = usize::from(format.packed_elements());
    let step = fused_decode_step_blocks(block_elements) * block_elements;
    let mut decoded = vec![0.0; REDUCTION];
    let rows: Vec<Vec<_>> = weights
        .chunks_exact(row_bytes)
        .map(|row| {
            decode_blocks(&format, row, &mut decoded).expect("fixture row decodes");
            decoded.clone()
        })
        .collect();
    activation
        .as_chunks::<REDUCTION>()
        .0
        .iter()
        .flat_map(|token| {
            rows.iter().map(|row| {
                row.chunks(step).zip(token.chunks(step)).fold(0.0, |acc, (weight, input)| {
                    dot_fold_fused_multiply_add(
                        weight,
                        input,
                        DotFold { len: weight.len(), init: acc, seeded: true },
                    )
                })
            })
        })
        .collect()
}

#[test]
fn every_format_fuses_decode_then_fold_bit_equal_to_the_reference() {
    let fused = Executes::CPU
        .without(Form::ActivationQuantizedDot)
        .without(Form::PositionTiledPacked);
    let declined = Executes::BASE;
    let mut compared = 0usize;
    for format in NumericFormat::ALL {
        let weights = weight_bytes(format);
        let mut decoded = vec![0.0; ELEMENTS];
        decode_blocks(&format, &weights, &mut decoded).expect("fixture weights decode");
        let activation: Vec<_> = decoded.iter().rev().cycle().take(TOKENS * REDUCTION).copied().collect();
        let reference = decoded_fold_reference(format, &weights, &activation);
        let fused_out = run(fused, format, &weights, &activation, REDUCTION)
            .unwrap_or_else(|error| panic!("{format:?} fused path failed: {error:?}"));
        assert_eq!(fused_out.len(), reference.len(), "{format:?} fused output length");
        assert!(
            fused_out.iter().zip(&reference).all(|(got, want)| got.to_bits() == want.to_bits()),
            "{format:?} fused result differs from decode_blocks then the fold, max_ulp={}",
            max_ulp(&fused_out, &reference)
        );
        let declined_out = run(declined, format, &weights, &activation, REDUCTION)
            .unwrap_or_else(|error| panic!("{format:?} declined path failed: {error:?}"));
        assert_eq!(declined_out.len(), reference.len(), "{format:?} declined output length");
        assert!(
            declined_out.iter().zip(&reference).all(|(got, want)| got.to_bits() == want.to_bits()),
            "{format:?} declined result differs from decode_blocks then the fold, max_ulp={}",
            max_ulp(&declined_out, &reference)
        );
        compared += 1;
    }
    assert_eq!(compared, NumericFormat::ALL.len(), "every format is compared");
}
