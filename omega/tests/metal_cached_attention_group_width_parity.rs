//! Metal-vs-CPU parity for the cached attention past the per-query-head grid's
//! split threshold at a wide query group. The attention schedule's threadgroup
//! width grows with `query_groups`; a width past what the pipeline can run was
//! clamped silently at dispatch while the kernel's thread split assumed the
//! emitted width, so attended contexts from the second 32-key bucket past the
//! split threshold produced garbage. Group 4 is the control that always fit.

#![cfg(all(feature = "metal", target_os = "macos"))]

use proxima_numeric::{NumericFormat, PackedRows};
use proxima_tensor::cpu::QuantizedBlock;
use proxima_tensor::spec::{
    DuplicateHeadPosition, gqa_single_range_cached_forward_program, qk_norm_cached_forward_program,
};
use proxima_tensor::test_support::Lcg;
use proxima_tensor::{BoundOpKind, NodeId, Op, bind, infer};

mod support;
use support::{
    as_named_blocks, evaluate_gpu_oracle, packed_named_block, production_numeric_policy,
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

const VOCAB: u32 = 64;
const EMBEDDING: u32 = 512;
const FEED_FORWARD: u32 = 128;
const HEAD_DIM: u32 = 128;
const LAYERS: u32 = 1;
/// The runtime binds the KV extent in buckets of this many rows; rows past the true cached
/// length are zero and `cached_len` carries the true bound.
const KV_BUCKET: u64 = 32;
/// Bit width the cache is stored at, the way a served model holds it.
const KV_CACHE_BITS: u8 = 16;

/// Runs a one-row decode over `context` attended keys on the CPU oracle and on
/// Metal and requires the logits to agree within the attention parity tolerance. A `None`
/// `standing` builds a fresh plan at `context` and leaves it there; a `Some` plan is the one
/// generation reuses, moved to the new KV extent by `refit_symbols` before it runs.
fn assert_parity_at(
    single_range: bool,
    query_heads: u32,
    kv_heads: u32,
    context: u64,
    standing: &mut Option<omega::Plan>,
) -> TestResult {
    let policy = production_numeric_policy();
    let cached_len = context - 1;
    let (program, logits_root, symbols) = if single_range {
        let (program, logits_root, _cache_roots, _scratch) =
            gqa_single_range_cached_forward_program(
                VOCAB,
                EMBEDDING,
                FEED_FORWARD,
                query_heads,
                kv_heads,
                HEAD_DIM,
                LAYERS,
                true,
                DuplicateHeadPosition::None,
                true,
            )?;
        let sequence = context.div_ceil(KV_BUCKET) * KV_BUCKET;
        (program, logits_root, vec![1, sequence])
    } else {
        let (program, logits_root, _cache_roots) = qk_norm_cached_forward_program(
            VOCAB,
            EMBEDDING,
            FEED_FORWARD,
            query_heads,
            kv_heads,
            HEAD_DIM,
            LAYERS,
        )?;
        let capacity = cached_len.div_ceil(KV_BUCKET) * KV_BUCKET;
        (program, logits_root, vec![1, capacity])
    };
    let capacity = symbols[1];
    let shapes = infer(&program, &symbols)?;
    let mut owned = Vec::new();
    for (position, op) in program.iter().enumerate() {
        let Op::Input { name, .. } = op else { continue };
        let count: usize = shapes
            .of(NodeId(position as u32))
            .iter()
            .map(|extent| *extent as usize)
            .product();
        let name = name.clone().ok_or("every block input is named")?;
        let data = match name.as_str() {
            "ids" => vec![3.0; count],
            "eps" => vec![1e-5; count],
            "cached_len" => vec![cached_len as _],
            "lm_head_row" => vec![0.0; count],
            cache if cache.starts_with("kv_cache.") => {
                let per_row = count / capacity as usize;
                let mut lcg = Lcg(position as u64 + 1);
                let live_rows = if single_range { context } else { cached_len };
                let mut rows: Vec<_> = (0..live_rows as usize * per_row)
                    .map(|_| lcg.next_unit())
                    .collect();
                rows.resize(count, Default::default());
                rows
            }
            _ => {
                let mut lcg = Lcg(position as u64 + 1);
                (0..count).map(|_| lcg.next_unit()).collect()
            }
        };
        owned.push((name, data));
    }
    let format = NumericFormat::ALL
        .iter()
        .find(|format| matches!(format, NumericFormat::Scalar(layout) if layout.is_float() && layout.width() == KV_CACHE_BITS))
        .ok_or("the format table holds a cache-width scalar")?;
    let mut packed = Vec::new();
    // the single-range form binds one merged cache node as both the cached and the new operands,
    // so a packed cache there is refused by the emitter; that form is held as f32
    for (name, data) in owned
        .iter_mut()
        .filter(|(name, _)| !single_range && name.starts_with("kv_cache."))
    {
        let rows = PackedRows::from_values(format, data)?;
        rows.decode_all(data)?;
        packed.push((name.clone(), rows));
    }
    assert!(
        single_range || !packed.is_empty(),
        "no packed cache leaf would run the unpacked kernel"
    );
    let named = as_named_blocks(&owned);
    let metal_named: Vec<(&str, QuantizedBlock<'_>)> = named
        .iter()
        .map(
            |(name, block)| match packed.iter().find(|(packed_name, _)| packed_name == name) {
                Some((_, rows)) => (*name, packed_named_block(name, rows)),
                None => (*name, *block),
            },
        )
        .collect();
    let roots = [logits_root];
    let bound = bind(&program, &shapes, &roots, policy)?;
    let attention_forms: Vec<_> = bound
        .iter()
        .filter_map(|op| match op.kind {
            BoundOpKind::CachedAttention {
                query_rows,
                cached_key_rows,
                new_key_rows,
                query_groups,
                ..
            } => Some((query_rows, cached_key_rows, new_key_rows, query_groups)),
            _ => None,
        })
        .collect();
    eprintln!(
        "group_width bound: single_range={single_range} context={context} attention (query_rows, cached_key_rows, new_key_rows, query_groups)={attention_forms:?}"
    );
    assert!(
        !attention_forms.is_empty(),
        "zero cached attention ops would compare nothing"
    );
    let cpu = evaluate_gpu_oracle(&program, &symbols, &named, &roots);
    let metal = match standing.as_mut() {
        Some(plan) => {
            assert!(
                plan.refit_symbols(&symbols)?,
                "context {context}: the standing plan declined the refit to symbols {symbols:?}"
            );
            omega::execute_plan_named_with_placements(plan, &metal_named, &[], &[])?
        }
        None => {
            let plan = omega::plan_named(&program, &symbols, &metal_named, &roots, policy)?;
            let evaluated =
                omega::execute_plan_named_with_placements(&plan, &metal_named, &[], &[])?;
            *standing = Some(plan);
            evaluated
        }
    };
    let (expected, actual) = (cpu.root(), metal.root());
    assert_eq!(expected.len(), actual.len(), "context {context}");
    assert!(!expected.is_empty(), "an empty root compares nothing");
    let magnitude = expected
        .iter()
        .map(|value| value.abs())
        .fold(1e-30, |best, value| if value > best { value } else { best });
    let mut worst = 0.0;
    for (index, (want, got)) in expected.iter().zip(actual).enumerate() {
        assert!(
            got.is_finite(),
            "heads {query_heads}/{kv_heads} context {context}: metal logit {index} is {got}"
        );
        let diff = (want - got).abs();
        if diff > worst {
            worst = diff;
        }
    }
    let relative = worst / magnitude;
    eprintln!(
        "group_width parity: heads={query_heads}/{kv_heads} context={context} relative={relative}"
    );
    assert!(
        relative < 1e-4,
        "heads {query_heads}/{kv_heads} context {context}: metal disagrees with cpu: first mismatch relative={relative}"
    );
    Ok(())
}

fn assert_parity_across(single_range: bool, query_heads: u32, kv_heads: u32) -> TestResult {
    [96, 97, 112, 128, 129].into_iter().try_for_each(|context| {
        assert_parity_at(single_range, query_heads, kv_heads, context, &mut None)
    })
}

fn assert_parity_stepping(
    single_range: bool,
    query_heads: u32,
    kv_heads: u32,
    contexts: &[u64],
) -> TestResult {
    let mut standing = None;
    contexts.iter().try_for_each(|context| {
        assert_parity_at(single_range, query_heads, kv_heads, *context, &mut standing)
    })
}

#[test]
fn metal_cached_attention_matches_the_cpu_past_the_split_threshold_at_eight_query_groups()
-> TestResult {
    assert_parity_across(false, 16, 2)
}

#[test]
fn metal_cached_attention_matches_the_cpu_past_the_split_threshold_at_four_query_groups()
-> TestResult {
    assert_parity_across(false, 8, 2)
}

#[test]
fn metal_refit_plan_matches_the_cpu_stepping_up_across_the_split_threshold_at_eight_query_groups()
-> TestResult {
    assert_parity_stepping(false, 16, 2, &[96, 97, 112, 128, 129])
}

#[test]
fn metal_refit_plan_matches_the_cpu_stepping_down_across_the_split_threshold_at_eight_query_groups()
-> TestResult {
    assert_parity_stepping(false, 16, 2, &[129, 128, 112, 97, 96])
}

#[test]
fn metal_refit_plan_matches_the_cpu_stepping_across_the_split_threshold_at_four_query_groups()
-> TestResult {
    assert_parity_stepping(false, 8, 2, &[96, 97, 112, 128, 129, 97])
}

#[test]
fn metal_single_range_attention_matches_the_cpu_past_the_split_threshold_at_eight_query_groups()
-> TestResult {
    assert_parity_across(true, 16, 2)
}

#[test]
fn metal_single_range_attention_matches_the_cpu_past_the_split_threshold_at_four_query_groups()
-> TestResult {
    assert_parity_across(true, 8, 2)
}

#[test]
fn metal_single_range_refit_plan_matches_the_cpu_stepping_up_at_eight_query_groups() -> TestResult {
    assert_parity_stepping(true, 16, 2, &[96, 97, 112, 128, 129])
}

#[test]
fn metal_single_range_refit_plan_matches_the_cpu_stepping_down_at_eight_query_groups() -> TestResult
{
    assert_parity_stepping(true, 16, 2, &[129, 128, 112, 97, 96])
}

#[test]
fn metal_single_range_refit_plan_matches_the_cpu_stepping_at_four_query_groups() -> TestResult {
    assert_parity_stepping(true, 8, 2, &[96, 97, 112, 128, 129, 97])
}
