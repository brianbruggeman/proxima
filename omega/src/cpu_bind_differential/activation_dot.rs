//! Pins the activation dot format `lower` writes under [`Executes::CPU`] against what the CPU
//! evaluator's own codec arms do: a weight format is admitted exactly when the evaluator's
//! activation-quantizing run and its exact run produce different bits, and the lowered
//! activation block covers the same elements as the weight block.

use std::collections::BTreeMap;
use std::ops::{Mul, Sub};

use proxima_numeric::{NumericFormat, NumericPolicy, encode_blocks};
use proxima_tensor::cpu::{evaluate_quantized, evaluate_quantized_exact};
use proxima_tensor::{BoundOpKind, Executes, QuantizedBlock, block_node_ids, infer};

use super::{BindConfig, Fixture, all_fixtures, bind_and_lower, leaf_formats};

const ROWS: usize = 2;

fn sample<T>(count: usize, bias: T, step: T) -> Vec<T>
where
    T: From<u16> + Copy + Sub<Output = T> + Mul<Output = T>,
{
    (0..count)
        .map(|index| (T::from(u16::try_from(index % 97).unwrap_or(0)) - bias) * step)
        .collect()
}

/// Whether the evaluator's inexact run takes an activation-quantizing arm for the fixture's
/// packed weight: its output bits differ from the exact run's.
fn evaluator_quantizes_activation(fixture: &Fixture) -> bool {
    let Some(&(leaf, format)) = fixture.packed.first() else {
        return false;
    };
    let Some(layout) = format.block_layout() else {
        return false;
    };
    let weights = sample(ROWS * usize::from(layout.elements), 41.0, 0.037);
    let mut bytes = vec![0u8; ROWS * usize::from(layout.block_bytes)];
    if encode_blocks(&format, &weights, &mut bytes).is_err() {
        return false;
    }
    let activation = sample(ROWS * usize::from(layout.elements), 29.0, 0.051);
    let blocks: Vec<QuantizedBlock<'_>> = block_node_ids(&fixture.program)
        .into_iter()
        .map(|node| {
            if node == leaf {
                QuantizedBlock::Packed {
                    codec: format,
                    bytes: &bytes,
                }
            } else {
                QuantizedBlock::from(activation.as_slice())
            }
        })
        .collect();
    let run = |exact: bool| {
        let args = (&fixture.program, &fixture.symbols, &blocks, &fixture.outputs);
        let evaluated = if exact {
            evaluate_quantized_exact(args.0, args.1, args.2, args.3)
        } else {
            evaluate_quantized(args.0, args.1, args.2, args.3)
        };
        evaluated.map(|done| done.root().iter().map(|value| value.to_bits()).collect::<Vec<_>>())
    };
    matches!((run(false), run(true)), (Ok(inexact), Ok(exact)) if inexact != exact)
}

#[derive(Debug, Default, PartialEq)]
struct Tally {
    compared: usize,
    admitted: usize,
    declined: usize,
}

fn tally_policy(numeric: NumericPolicy, tally: &mut Tally) {
    let mut observed: BTreeMap<String, bool> = BTreeMap::new();
    for fixture in all_fixtures() {
        let Some(&(_, weight)) = fixture.packed.first() else {
            continue;
        };
        let key = weight.name().unwrap_or("unnamed").to_string();
        let expected = *observed
            .entry(key)
            .or_insert_with(|| evaluator_quantizes_activation(&fixture));
        let shapes = infer(&fixture.program, &fixture.symbols).expect("fixture infers");
        let formats = leaf_formats(&fixture);
        let config = BindConfig::new(numeric, true, &formats).with_fused_cached_attention(true);
        let bound = bind_and_lower(
            &fixture.program,
            &shapes,
            &fixture.outputs,
            &config,
            &Executes::CPU,
        )
        .expect("the shared stage binds under the cpu grant");
        for op in bound.resolved.iter().filter(|op| {
            matches!(&op.kind, BoundOpKind::Reduce { .. }) && op.cpu_packed_dot.is_some()
        }) {
            let lowered = op.cpu_packed_dot.and_then(|schedule| schedule.activation);
            assert_eq!(
                lowered.is_some(),
                expected && numeric.activation_quantization,
                "{}: {weight:?}",
                fixture.name
            );
            if let Some(NumericFormat::Block(activation)) = lowered {
                let layout = weight.block_layout().expect("a packed weight has a layout");
                assert_eq!(activation.elements, layout.elements, "{}", fixture.name);
            }
            tally.compared += 1;
            if lowered.is_some() {
                tally.admitted += 1;
            } else {
                tally.declined += 1;
            }
        }
    }
}

#[test]
fn lower_writes_the_activation_dot_format_the_old_codec_arms_chose_and_none_under_exact_policy() {
    let mut relaxed = Tally::default();
    tally_policy(
        NumericPolicy::bit_exact().with_activation_quantization(true),
        &mut relaxed,
    );
    let mut exact = Tally::default();
    tally_policy(NumericPolicy::bit_exact(), &mut exact);
    assert_eq!(
        (relaxed.compared, relaxed.admitted, relaxed.declined),
        (110, 25, 85),
        "relaxed"
    );
    assert_eq!(
        (exact.compared, exact.admitted, exact.declined),
        (110, 0, 110),
        "exact"
    );
}
