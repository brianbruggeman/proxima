//! Metal-vs-CPU parity for the row-tiled cached attention form
//! (`CachedAttentionForm::TwoRangeRowTiled`: `omega/src/msl/
//! cached_attention_row_tiled.rs` plus the interleaved merge in
//! `cached_attention_render.rs`). Internal consistency only: the CPU reference
//! is this repo's own unfused chain run on the CPU interpreter, never
//! llama.cpp's; the llama.cpp greedy-id gate is
//! `proxima-model-interop/tests/gemma4_attn_split_decode_oracle.rs`.
//!
//! The program is the sliding-and-global two-layer two-range cached forward
//! (`sliding_global_rows_support`): a sliding layer (head_dim 256, window 512) and a
//! global layer (head_dim 512), eight query heads on one kv head. It is swept
//! over `K in {4, 5, 17, 49}` new rows and the cached lengths
//! `{31, 33, 199, 511, 1099, 2047}` (capacity buckets of 32 to 2048, so every
//! split regime from one direct-output split to the capped 32). 48 cells.
//!
//! Every cell first asserts both attention ops of the bound program take the
//! row-tiled form (entry name `_rt`), so a pass cannot be two copies of the
//! one-dispatch kernel agreeing with each other.
//!
//! Degenerate control: the same bound program with `new_upper_inclusive = 1`
//! forced into every attention op, evaluated on the CPU, must DISAGREE with the
//! Metal result in every cell. Letting each row see one future key moves its
//! output for any `K >= 2`, so a comparison that cannot tell the two masks
//! apart is not measuring the mask at all.
//!
//! Needs a Metal device. The data is generated from the program's own shapes
//! with real rotary angles; checkpoint activations are covered by the
//! model-loading census and oracle gates in `proxima-model-interop`.

#![cfg(all(
    feature = "metal",
    feature = "metal-attn-split-rows",
    feature = "metal-attn-variants",
    target_os = "macos"
))]
#![allow(clippy::unwrap_used, clippy::expect_used)]

mod fixture_format;

use core::pin::pin;
use core::task::{Context, Poll, Waker};

use half::bf16;
use proxima_primitives::pipe::Pipe;
use proxima_tensor::bind::{READY_BATCH_CAPACITY, ReadyBatch};
use proxima_tensor::cpu::QuantizedBlock;
use proxima_tensor::{BFloat8, BoundOp, BoundOpKind, Interpreter, NodeId, Op, bind_with_fusion, block_node_ids, infer};
use proxima_numeric::{NumericPolicy, PackedRows};

mod sliding_global_rows_support;
mod support;
use sliding_global_rows_support::{Fixture, Geometry, bucket_for, fixture_with};
use support::{
    as_packed_named_blocks, attention_probe_roots, packed_named_block, production_numeric_policy,
    sampled_attention_against_device,
};

/// A refused storage selection names both formats through `NumericFormat::name`: the selector spelling `selected` and plain dense buffers.
fn assert_storage_mismatch(error: omega::EmitError, selected: &str) {
    let expected_selected = omega::Codec::from_name(selected).and_then(|format| format.name());
    let expected_bound = omega::Codec::default().name();
    match error {
        omega::EmitError::CachedAttentionVariantStorageMismatch { selected: got_selected, bound } => {
            assert_eq!(Some(got_selected), expected_selected);
            assert_eq!(Some(bound), expected_bound);
        }
        other => panic!("expected a storage mismatch, got {other:?}"),
    }
}

fn plan_under(
    fixture: &Fixture,
    named: &[(&str, QuantizedBlock<'_>)],
    roots: &[NodeId],
    policy: NumericPolicy,
    variant: omega::AttentionVariant,
) -> Result<omega::Plan, omega::MetalError> {
    support::plan_under_variant(
        (&fixture.program, &fixture.symbols),
        named,
        roots,
        policy,
        variant,
    )
}

const VERIFY_ROWS: [usize; 4] = [4, 5, 17, 49];
const CACHED_LENGTHS: [usize; 6] = [31, 33, 199, 511, 1099, 2047];
const TOLERANCE: f32 = 1e-4;

fn relative_difference(expected: &[f32], actual: &[f32]) -> f32 {
    assert_eq!(expected.len(), actual.len());
    assert!(!expected.is_empty(), "an empty root compares nothing");
    let magnitude = expected
        .iter()
        .map(|value| value.abs())
        .fold(0.0f32, f32::max);
    let difference = expected
        .iter()
        .zip(actual)
        .map(|(want, got)| (want - got).abs())
        .fold(0.0f32, f32::max);
    difference / magnitude.max(f32::MIN_POSITIVE)
}

fn bound_attention(fixture: &Fixture, policy: NumericPolicy) -> Vec<BoundOp> {
    let shapes = infer(&fixture.program, &fixture.symbols).expect("the program infers");
    bind_with_fusion(&fixture.program, &shapes, &[fixture.logits], true, policy)
        .expect("the program binds")
}

/// The f32 CPU oracle for a GPU parity gate: the unfused bind, so attention runs as
/// f32 softmax ops rather than the fused `LlamaFlash` f16 path the GPU kernels do not run.
fn f32_oracle(fixture: &Fixture, policy: NumericPolicy) -> Vec<f32> {
    let shapes = infer(&fixture.program, &fixture.symbols).expect("the program infers");
    let unfused = bind_with_fusion(&fixture.program, &shapes, &[fixture.logits], false, policy)
        .expect("the unfused program binds");
    run_resolved_on_cpu(fixture, &unfused)
}

/// `resolved` run on the CPU interpreter over the fixture's named inputs.
fn run_resolved_on_cpu(fixture: &Fixture, resolved: &[BoundOp]) -> Vec<f32> {
    run_resolved_root_on_cpu(fixture, resolved, fixture.logits)
}

fn run_resolved_root_on_cpu(fixture: &Fixture, resolved: &[BoundOp], root: NodeId) -> Vec<f32> {
    let mut buffers: Vec<Option<Vec<f32>>> = vec![None; fixture.program.len()];
    for node in block_node_ids(&fixture.program) {
        let Op::Input {
            name: Some(name), ..
        } = &fixture.program[node.0 as usize]
        else {
            unreachable!("block_node_ids only returns named inputs");
        };
        let mut data = Vec::new();
        fixture
            .named
            .iter()
            .find(|(candidate, _)| candidate == name)
            .unwrap_or_else(|| panic!("missing named input {name}"))
            .1
            .decode_all(&mut data)
            .expect("the named input decodes");
        buffers[node.0 as usize] = Some(data);
    }
    let interpreter = Interpreter::new(&mut buffers);
    for chunk in resolved.chunks(READY_BATCH_CAPACITY) {
        let batch: ReadyBatch = chunk.to_vec();
        let waker = Waker::noop();
        let mut context = Context::from_waker(waker);
        let mut future = pin!(interpreter.call(batch));
        match future.as_mut().poll(&mut context) {
            Poll::Ready(result) => result.expect("resolved batch computes"),
            Poll::Pending => unreachable!("cpu pipes never yield: no internal .await"),
        }
    }
    buffers[root.0 as usize]
        .clone()
        .expect("the selected cpu root was computed")
}

fn one_cell(
    label: &str,
    geometry: Geometry,
    rows: usize,
    cached_len: usize,
    entry_suffix: &str,
) -> (f32, f32) {
    let policy = production_numeric_policy();
    let fixture = fixture_with(rows, cached_len, geometry);
    let named = as_packed_named_blocks(&fixture.named);
    let roots = [fixture.logits];
    let cell = format!(
        "{label}: rows {rows} cached_len {cached_len} bucket {}",
        bucket_for(cached_len)
    );

    let resolved = bound_attention(&fixture, policy);
    let attention: Vec<&BoundOp> = resolved
        .iter()
        .filter(|bound| matches!(bound.kind, BoundOpKind::CachedAttention { .. }))
        .collect();
    assert_eq!(
        attention.len(),
        2,
        "{cell}: the sliding and the global layer must both fuse"
    );
    for bound in &attention {
        let kernel = omega::emit(bound, policy)
            .expect("the bound attention op emits");
        assert!(
            kernel.entry.ends_with(entry_suffix),
            "{cell}: the op must take the {entry_suffix} form, got {}",
            kernel.entry
        );
    }

    let probes = attention_probe_roots(&resolved, roots[0]);
    let plan = omega::plan_named(&fixture.program, &fixture.symbols, &named, &probes, policy)
        .expect("metal plans the program");
    let metal = omega::execute_plan_named(&plan, &named).expect("metal runs the program");
    let program_len = fixture.program.len();
    let mut rows_checked = 0_usize;
    let mut relative = 0.0f32;
    for bound in &attention {
        let sampled = sampled_attention_against_device(program_len, bound, &metal, &[]);
        rows_checked += sampled.rows_checked;
        relative = relative.max(sampled.relative);
    }

    let mut wrong_mask = resolved.clone();
    let mut forced = 0_usize;
    for bound in &mut wrong_mask {
        if let BoundOpKind::CachedAttention {
            new_upper_inclusive,
            ..
        } = &mut bound.kind
        {
            *new_upper_inclusive = 1;
            forced += 1;
        }
    }
    assert_eq!(
        forced, 2,
        "{cell}: the control must reach both attention ops"
    );
    let control_relative = wrong_mask
        .iter()
        .filter(|bound| matches!(bound.kind, BoundOpKind::CachedAttention { .. }))
        .map(|bound| sampled_attention_against_device(program_len, bound, &metal, &[]).relative)
        .fold(0.0f32, f32::max);

    eprintln!(
        "row_tiled parity: {cell} rows_checked={rows_checked} relative={relative} \
         wrong_mask_relative={control_relative}"
    );
    (relative, control_relative)
}

#[test]
fn short_speculative_batches_keep_the_decode_schedule_at_cache_boundaries() {
    for rows in [2, 3] {
        for cached in [31, 33, 199, 255, 256, 257, 511, 1099, 2047] {
            let (relative, wrong_mask) = one_cell(
                "short verify", Geometry::ONE_KV_HEAD, rows, cached, "_ds",
            );
            assert!(relative < TOLERANCE, "{rows} rows at {cached}: {relative}");
            assert!(wrong_mask > 10.0 * TOLERANCE, "{rows} rows at {cached}: {wrong_mask}");
        }
    }
}

#[test]
fn the_row_tiled_kernels_hold_parity_with_the_cpu_evaluator_across_rows_and_cached_lengths() {
    let mut cells = 0_usize;
    for rows in VERIFY_ROWS {
        for cached_len in CACHED_LENGTHS {
            let (relative, control_relative) = one_cell(
                "one kv head verify",
                Geometry::ONE_KV_HEAD,
                rows,
                cached_len,
                "_rt",
            );
            assert!(
                relative < TOLERANCE,
                "rows {rows} cached_len {cached_len}: metal disagrees with cpu: relative={relative}"
            );
            assert!(
                control_relative > 10.0 * TOLERANCE,
                "rows {rows} cached_len {cached_len}: the forced wrong mask must disagree with metal \
                 (relative={control_relative}), or this comparison cannot see the mask"
            );
            cells += 1;
        }
    }
    assert_eq!(
        cells, 24,
        "4 row counts x 6 cached lengths, each program carrying both layers: 48 layer cells"
    );
}

/// Prefill-width cells: rows past the old 64-row limit, a window the new range
/// itself crosses, a ragged tail of new keys past the last whole fragment, and
/// a query-group size of two, whose fragments are eight rows of one head.
#[test]
fn the_row_tiled_kernels_hold_parity_with_the_cpu_evaluator_at_prefill_widths() {
    let one_kv_head = Geometry::ONE_KV_HEAD;
    let two_groups = Geometry::TWO_QUERY_GROUPS;
    let cells = [
        ("one kv head past the old row limit", one_kv_head, 70, 33),
        (
            "one kv head window crosses the new range",
            one_kv_head.with_window(40),
            130,
            199,
        ),
        (
            "one kv head window crosses, ragged tail",
            one_kv_head.with_window(48),
            101,
            1,
        ),
        ("one kv head whole prompt", one_kv_head, 600, 33),
        ("two groups eight rows", two_groups, 8, 33),
        ("two groups ragged rows", two_groups, 37, 100),
        (
            "two groups window crosses the new range",
            two_groups.with_window(24),
            50,
            40,
        ),
        ("two groups whole prompt", two_groups, 600, 33),
    ];
    for (label, geometry, rows, cached_len) in cells {
        let (relative, control_relative) = one_cell(label, geometry, rows, cached_len, "_rt");
        assert!(
            relative < TOLERANCE,
            "{label} rows {rows} cached_len {cached_len}: metal disagrees with cpu: relative={relative}"
        );
        assert!(
            control_relative > 10.0 * TOLERANCE,
            "{label} rows {rows} cached_len {cached_len}: the forced wrong mask must disagree with \
             metal (relative={control_relative}), or this comparison cannot see the mask"
        );
    }
}

/// Four query groups of head dim 128 (a 536-row prompt over 608 cached keys): two simdgroups hold
/// 32 fragments over the 16 budget, so `lower` takes four simdgroups and a 128-key block, and
/// `one_cell` asserts the row-tiled entry (`_rt`) instead of the one-dispatch fallback.
#[test]
fn four_query_groups_at_head_dim_128_take_four_simdgroups_and_hold_cpu_parity() {
    let four_groups = Geometry {
        query_heads: 32,
        kv_heads: 8,
        sliding_head_dim: 128,
        global_head_dim: 128,
        ..Geometry::ONE_KV_HEAD
    };
    let (relative, control_relative) =
        one_cell("four groups head dim 128", four_groups, 536, 608, "_rt");
    assert!(
        relative < TOLERANCE,
        "four groups d128 rows 536 cached_len 608: metal disagrees with cpu: relative={relative}"
    );
    assert!(
        control_relative > 10.0 * TOLERANCE,
        "four groups d128: the forced wrong mask must disagree with metal \
         (relative={control_relative}), or this comparison cannot see the mask"
    );
}

/// A full eight-row unit of a twelve-group head (g12 d256, 8 kv heads) is over the threadgroup
/// budget, and the decode split serves only rows below the unit, so the op is refused with its
/// shape named and the plan refuses rather than running a scalar kernel.
#[test]
fn a_full_unit_of_a_twelve_group_head_over_the_budget_is_refused_with_the_shape_named() {
    let policy = production_numeric_policy();
    let rows = 8;
    let mut cells = 0_usize;
    for cached_len in [33_usize, 511] {
        let geometry = Geometry {
            query_heads: 96,
            kv_heads: 8,
            sliding_head_dim: 256,
            global_head_dim: 256,
            ..Geometry::ONE_KV_HEAD
        };
        let fixture = fixture_with(rows, cached_len, geometry);
        let named = as_packed_named_blocks(&fixture.named);
        let roots = [fixture.logits];
        let cell = format!("rows {rows} cached_len {cached_len}");

        for bound in bound_attention(&fixture, policy)
            .iter()
            .filter(|bound| matches!(bound.kind, BoundOpKind::CachedAttention { .. }))
        {
            let refusal = omega::emit(bound, policy).expect_err("no MMA form admits the op");
            let omega::EmitError::AttentionFormNotLowered {
                query_rows,
                new_key_rows,
                kv_heads,
                query_groups,
                head_dim,
                ninth_operand,
                ..
            } = refusal
            else {
                panic!("{cell}: expected the form refusal, got {refusal:?}");
            };
            assert_eq!(
                (query_rows, new_key_rows, kv_heads, query_groups, head_dim, ninth_operand),
                (8, 8, 8, 12, 256, true),
                "{cell}"
            );
        }

        let plan = omega::plan_named(&fixture.program, &fixture.symbols, &named, &roots, policy);
        let refusal = match plan {
            Err(error) => format!("{error:?}"),
            Ok(plan) => match omega::execute_plan_named(&plan, &named) {
                Err(error) => format!("{error:?}"),
                Ok(_) => panic!("{cell}: metal ran a multi-row op no MMA form admits"),
            },
        };
        assert!(refusal.contains("AttentionFormNotLowered"), "{cell}: {refusal}");
        cells += 1;
    }
    assert_eq!(cells, 2);
}

/// A speculative verify below the row-tiled tile unit (three rows at one query group, whose unit is
/// eight rows) is the per-row decode split, not a refusal and not a scalar kernel; each cell
/// also takes the wrong-mask control so the comparison can see the row mask.
#[test]
fn a_verify_below_the_tile_unit_takes_the_decode_split_and_holds_cpu_parity() {
    let mut cells = 0_usize;
    for (label, head_dim, rows, cached_len) in [
        ("g1 d16 verify", 16_u32, 3_usize, 31_usize),
        ("g1 d256 verify", 256, 3, 7),
        ("g2 d64 verify", 64, 5, 33),
    ] {
        let groups = if head_dim == 64 { 2 } else { 1 };
        let geometry = Geometry {
            query_heads: 8 * groups,
            kv_heads: 8,
            sliding_head_dim: head_dim,
            global_head_dim: head_dim,
            ..Geometry::ONE_KV_HEAD
        };
        let (relative, control_relative) = one_cell(label, geometry, rows, cached_len, "_ds");
        assert!(
            relative < TOLERANCE,
            "{label} rows {rows} cached_len {cached_len}: metal disagrees with cpu: relative={relative}"
        );
        assert!(
            control_relative > 10.0 * TOLERANCE,
            "{label}: the forced wrong mask must disagree with metal (relative={control_relative})"
        );
        cells += 1;
    }
    assert_eq!(cells, 3);
}

fn bf16_cache_payload(fixture: &mut Fixture) -> Vec<(String, Vec<u8>)> {
    let shapes = infer(&fixture.program, &fixture.symbols).expect("the fixture shapes infer");
    for (name, rows) in &mut fixture.named {
        if name.contains(".attn_k.weight") || name.contains(".attn_v.weight") {
            let mut values = Vec::new();
            rows.decode_all(&mut values)
                .expect("the weight block decodes");
            values.fill(0.0);
            *rows = PackedRows::from_values(rows.format(), &values)
                .expect("the weight block re-encodes");
        }
    }
    fixture
        .named
        .iter_mut()
        .filter(|(name, _)| name.starts_with("kv_cache."))
        .map(|(name, rows)| {
            let mut values = Vec::new();
            rows.decode_all(&mut values)
                .expect("the cache block decodes");
            let input_index = fixture
                .program
                .iter()
                .enumerate()
                .find_map(|(index, op)| match op {
                    Op::Input {
                        name: Some(input_name),
                        ..
                    } if input_name == name => Some(index),
                    _ => None,
                })
                .expect("each cache block maps to a named input");
            let cache_row_width: usize = shapes
                .of(NodeId(input_index as u32))
                .iter()
                .skip(1)
                .map(|extent| *extent as usize)
                .product();
            for (index, value) in values.iter_mut().enumerate() {
                let row = index / cache_row_width;
                let dimension = index % cache_row_width;
                *value = if name.ends_with(".v") {
                    [0.0, 1.0, -1.0, 0.5][(row + dimension) % 4]
                } else {
                    [0.25, -0.5, 0.75, -1.0][(row + dimension) % 4]
                };
            }
            assert!(
                values
                    .iter()
                    .all(|value| bf16::from_f32(*value).to_f32() == *value)
            );
            *rows = PackedRows::from_values(rows.format(), &values)
                .expect("the cache block re-encodes");
            let bytes = values
                .iter()
                .flat_map(|value| bf16::from_f32(*value).to_bits().to_le_bytes())
                .collect();
            (name.clone(), bytes)
        })
        .collect()
}

#[test]
fn card_10_bf16_row_matches_f32_cache_output_bits_with_f32_mma() {
    let policy = production_numeric_policy();
    let mut fixture = fixture_with(8, 31, Geometry::ONE_KV_HEAD);
    let packed_cache = bf16_cache_payload(&mut fixture);
    assert_eq!(
        packed_cache.len(),
        3 * 2,
        "two layers each carry K even, K odd and V"
    );
    let attention = bound_attention(&fixture, policy)
        .into_iter()
        .filter(|bound| matches!(bound.kind, BoundOpKind::CachedAttention { .. }))
        .collect::<Vec<_>>();
    let root = attention
        .last()
        .expect("the fixture includes a global attention operation")
        .node;
    let roots = [root];
    let f32_named = as_packed_named_blocks(&fixture.named);
    let bf16_named: Vec<(&str, QuantizedBlock<'_>)> = fixture
        .named
        .iter()
        .map(|(name, rows)| {
            match packed_cache
                .iter()
                .find(|(packed_name, _)| packed_name == name)
            {
                Some((_, bytes)) => (
                    name.as_str(),
                    QuantizedBlock::Packed {
                        codec: omega::Codec::BFloat16,
                        bytes,
                    },
                ),
                None => (name.as_str(), packed_named_block(name, rows)),
            }
        })
        .collect();
    let f32_plan = omega::plan_named(
        &fixture.program,
        &fixture.symbols,
        &f32_named,
        &roots,
        policy,
    )
    .expect("the f32 row-tiled cache plans");
    let bf16_plan = omega::plan_named(
        &fixture.program,
        &fixture.symbols,
        &bf16_named,
        &roots,
        policy,
    )
    .expect("the BF16 row-tiled cache plans");
    assert_ne!(
        f32_plan
            .kernel_keys()
            .expect("the F32 plan keys are collected"),
        bf16_plan
            .kernel_keys()
            .expect("the BF16 plan keys are collected"),
        "the BF16 plan must execute its codec-specific row shader"
    );
    let f32_output =
        omega::execute_plan_named(&f32_plan, &f32_named).expect("the f32 row-tiled cache executes");
    let bf16_output = omega::execute_plan_named(&bf16_plan, &bf16_named)
        .expect("the BF16 row-tiled cache executes");
    let f32_bits: Vec<u32> = f32_output
        .root()
        .iter()
        .map(|value| value.to_bits())
        .collect();
    let bf16_bits: Vec<u32> = bf16_output
        .root()
        .iter()
        .map(|value| value.to_bits())
        .collect();
    assert_eq!(
        bf16_bits, f32_bits,
        "BF16-exact K/V values preserve output bits"
    );
}

#[test]
fn card_10_bf16_row_selects_the_bf16_source_and_reads_independent_cache_codecs() {
    let policy = production_numeric_policy();
    let fixture = fixture_with(8, 31, Geometry::ONE_KV_HEAD);
    let resolved = bound_attention(&fixture, policy);
    let attention: Vec<&BoundOp> = resolved
        .iter()
        .filter(|bound| matches!(bound.kind, BoundOpKind::CachedAttention { .. }))
        .collect();
    assert_eq!(
        attention.len(),
        2,
        "the fixture has sliding and global attention"
    );
    for bound in attention {
        let packed = [2, 3, 6]
            .into_iter()
            .fold((*bound).clone(), |described, index| {
                fixture_format::reading_packed(described, bound.operands()[index].0, omega::Codec::BFloat16)
            });
        let emitted = omega::emit(&packed, policy).expect("BF16 row source emits");
        assert!(
            emitted.entry.ends_with("_rt"),
            "row-tiled entry: {}",
            emitted.entry
        );
        assert!(emitted.source.contains("device const ushort* in2"));
        assert!(emitted.source.contains("omega_cache_load_matrix(even_float"));
        assert!(
            emitted
                .source
                .contains("key_even_tile[group][step_index] = even_float;")
        );
        assert!(emitted.source.contains("simdgroup_float8x8"));
        assert!(emitted.source.contains("else if (true && true)"));
        assert!(emitted.source.contains("else if (true && false)"));
        assert!(emitted.source.contains("else if (false && true)"));
        assert!(emitted.source.contains("else if (false && false)"));
        assert!(!emitted.source.contains("mode == 0L"));
        assert!(!emitted.source.contains("simdgroup_half8x8 weights["));

        let mixed = [
            (2, omega::Codec::BFloat16),
            (3, omega::Codec::BFloat16),
            (6, omega::Codec::Float16),
        ]
        .into_iter()
        .fold((*bound).clone(), |described, (index, format)| {
            fixture_format::reading_packed(described, bound.operands()[index].0, format)
        });
        let separate = omega::emit(&mixed, policy).expect("independent K and V layouts");
        assert_ne!(separate.source, emitted.source);
        let wrong_plane = fixture_format::reading_packed(mixed.clone(), mixed.operands()[3].0, mixed.operands()[6].3.expect("value codec"));
        assert!(matches!(omega::emit(&wrong_plane, policy), Err(omega::EmitError::CachedAttentionKvCodecNotSupported { .. })));
    }
}

fn bf8_cache_payload(fixture: &mut Fixture) -> Vec<(String, Vec<u8>)> {
    let shapes = infer(&fixture.program, &fixture.symbols).expect("the fixture shapes infer");
    for (name, rows) in &mut fixture.named {
        if name.contains(".attn_k.weight") || name.contains(".attn_v.weight") {
            let mut values = Vec::new();
            rows.decode_all(&mut values)
                .expect("the weight block decodes");
            values.fill(0.0);
            *rows = PackedRows::from_values(rows.format(), &values)
                .expect("the weight block re-encodes");
        }
    }
    fixture
        .named
        .iter_mut()
        .filter(|(name, _)| name.starts_with("kv_cache."))
        .map(|(name, rows)| {
            let mut values = Vec::new();
            rows.decode_all(&mut values)
                .expect("the cache block decodes");
            let input_index = fixture
                .program
                .iter()
                .enumerate()
                .find_map(|(index, op)| match op {
                    Op::Input {
                        name: Some(input_name),
                        ..
                    } if input_name == name => Some(index),
                    _ => None,
                })
                .expect("each cache block maps to a named input");
            let cache_row_width: usize = shapes
                .of(NodeId(input_index as u32))
                .iter()
                .skip(1)
                .map(|extent| *extent as usize)
                .product();
            for (index, value) in values.iter_mut().enumerate() {
                let row = index / cache_row_width;
                let dimension = index % cache_row_width;
                *value = if row == 31 {
                    57_344.0
                } else if name.ends_with(".v") {
                    [0.0, 1.0, -1.0, 0.5][(row + dimension) % 4]
                } else {
                    [0.25, -0.5, 0.75, -1.0][(row + dimension) % 4]
                };
                assert_eq!(
                    BFloat8::from_f32(*value).to_f32(),
                    *value,
                    "row {row} dimension {dimension} is exactly BF8"
                );
            }
            *rows = PackedRows::from_values(rows.format(), &values)
                .expect("the cache block re-encodes");
            let bytes = values
                .iter()
                .map(|value| BFloat8::from_f32(*value).to_bits())
                .collect();
            (name.clone(), bytes)
        })
        .collect()
}

#[test]
fn card_11_bf8_row_matches_f32_cache_output_bits_and_masks_the_padded_row() {
    let policy = production_numeric_policy();
    let mut fixture = fixture_with(8, 31, Geometry::ONE_KV_HEAD);
    let packed_cache = bf8_cache_payload(&mut fixture);
    assert_eq!(
        packed_cache.len(),
        3 * 2,
        "two layers each carry K even, K odd and V"
    );
    let attention = bound_attention(&fixture, policy)
        .into_iter()
        .filter(|bound| matches!(bound.kind, BoundOpKind::CachedAttention { .. }))
        .collect::<Vec<_>>();
    let root = attention
        .last()
        .expect("the fixture includes a global attention operation")
        .node;
    let roots = [root];
    let f32_named = as_packed_named_blocks(&fixture.named);
    let bf8_named: Vec<(&str, QuantizedBlock<'_>)> = fixture
        .named
        .iter()
        .map(|(name, rows)| {
            match packed_cache
                .iter()
                .find(|(packed_name, _)| packed_name == name)
            {
                Some((_, bytes)) => (
                    name.as_str(),
                    QuantizedBlock::Packed {
                        codec: omega::Codec::BFloat8,
                        bytes,
                    },
                ),
                None => (name.as_str(), packed_named_block(name, rows)),
            }
        })
        .collect();
    let f32_plan = omega::plan_named(
        &fixture.program,
        &fixture.symbols,
        &f32_named,
        &roots,
        policy,
    )
    .expect("the F32 row-tiled cache plans");
    let bf8_plan = omega::plan_named(
        &fixture.program,
        &fixture.symbols,
        &bf8_named,
        &roots,
        policy,
    )
    .expect("the BF8 row-tiled cache plans");
    assert_ne!(
        f32_plan
            .kernel_keys()
            .expect("the F32 plan keys are collected"),
        bf8_plan
            .kernel_keys()
            .expect("the BF8 plan keys are collected"),
        "the BF8 plan must execute its codec-specific row shader"
    );
    let f32_output =
        omega::execute_plan_named(&f32_plan, &f32_named).expect("the F32 row-tiled cache executes");
    let bf8_output =
        omega::execute_plan_named(&bf8_plan, &bf8_named).expect("the BF8 row-tiled cache executes");
    let f32_bits: Vec<u32> = f32_output
        .root()
        .iter()
        .map(|value| value.to_bits())
        .collect();
    let bf8_bits: Vec<u32> = bf8_output
        .root()
        .iter()
        .map(|value| value.to_bits())
        .collect();
    assert_eq!(
        bf8_bits, f32_bits,
        "exact BF8 cache values preserve output bits"
    );

    let cache_bucket = 32_usize;
    let mut invalid_row_infinity = packed_cache.clone();
    for (name, bytes) in &mut invalid_row_infinity {
        if name.ends_with(".v") {
            let row_width = bytes.len() / cache_bucket;
            bytes[31 * row_width..32 * row_width].fill(0x7c);
        }
    }
    let infinity_named: Vec<(&str, QuantizedBlock<'_>)> = fixture
        .named
        .iter()
        .map(|(name, rows)| {
            match invalid_row_infinity
                .iter()
                .find(|(packed_name, _)| packed_name == name)
            {
                Some((_, bytes)) => (
                    name.as_str(),
                    QuantizedBlock::Packed {
                        codec: omega::Codec::BFloat8,
                        bytes,
                    },
                ),
                None => (name.as_str(), packed_named_block(name, rows)),
            }
        })
        .collect();
    let infinity_output = omega::execute_plan_named(&bf8_plan, &infinity_named)
        .expect("the BF8 plan executes with infinity in the padded V row");
    let infinity_bits: Vec<u32> = infinity_output
        .root()
        .iter()
        .map(|value| value.to_bits())
        .collect();
    assert_eq!(
        infinity_bits, bf8_bits,
        "padded V row values do not enter the attention output"
    );
}

#[test]
fn card_11_bf8_row_selects_the_bf8_source_and_reads_independent_cache_codecs() {
    let policy = production_numeric_policy();
    let fixture = fixture_with(8, 31, Geometry::ONE_KV_HEAD);
    let resolved = bound_attention(&fixture, policy);
    let attention: Vec<&BoundOp> = resolved
        .iter()
        .filter(|bound| matches!(bound.kind, BoundOpKind::CachedAttention { .. }))
        .collect();
    assert_eq!(
        attention.len(),
        2,
        "the fixture has sliding and global attention"
    );
    for bound in attention {
        let packed = [2, 3, 6]
            .into_iter()
            .fold((*bound).clone(), |described, index| {
                fixture_format::reading_packed(described, bound.operands()[index].0, omega::Codec::BFloat8)
            });
        let emitted = omega::emit(&packed, policy).expect("BF8 row source emits");
        assert!(
            emitted.entry.ends_with("_rt"),
            "row-tiled entry: {}",
            emitted.entry
        );
        assert!(emitted.source.contains("device const uchar* in2"));
        assert!(emitted.source.contains("omega_cache_load_matrix(even_float"));
        assert!(
            emitted
                .source
                .contains("omega_cache_code((uint)((device const uchar*)base)[element])")
        );
        assert!(
            emitted
                .source
                .contains("omega_zero_padded_value_rows(value_float")
        );
        assert!(emitted.source.contains("simdgroup_float8x8"));
        assert!(emitted.source.contains("else if (true && true)"));
        assert!(emitted.source.contains("else if (true && false)"));
        assert!(emitted.source.contains("else if (false && true)"));
        assert!(emitted.source.contains("else if (false && false)"));
        assert!(!emitted.source.contains("mode == 0L"));
        assert!(!emitted.source.contains("simdgroup_half8x8 weights["));

        let mixed = [
            (2, omega::Codec::BFloat8),
            (3, omega::Codec::BFloat8),
            (6, omega::Codec::BFloat16),
        ]
        .into_iter()
        .fold((*bound).clone(), |described, (index, format)| {
            fixture_format::reading_packed(described, bound.operands()[index].0, format)
        });
        let separate = omega::emit(&mixed, policy).expect("independent K and V layouts");
        assert_ne!(separate.source, emitted.source);
        let wrong_plane = fixture_format::reading_packed(mixed.clone(), mixed.operands()[3].0, mixed.operands()[6].3.expect("value codec"));
        assert!(matches!(omega::emit(&wrong_plane, policy), Err(omega::EmitError::CachedAttentionKvCodecNotSupported { .. })));
    }
}

#[test]
fn card_13_mma_precision_selects_f32_and_f16_for_each_cache_storage() {
    let policy = production_numeric_policy();
    let fixture = fixture_with(8, 31, Geometry::ONE_KV_HEAD);
    let attention = bound_attention(&fixture, policy)
        .into_iter()
        .filter(|bound| matches!(bound.kind, BoundOpKind::CachedAttention { .. }))
        .collect::<Vec<_>>();
    let row_op = attention
        .last()
        .expect("the fixture includes a global row-tiled attention operation");

    for (codec, type_token, loader_token) in [
        (None, "float* in2", None),
        (
            Some(omega::Codec::BFloat16),
            "ushort* in2",
            Some("omega_cache_load_matrix"),
        ),
        (
            Some(omega::Codec::BFloat8),
            "uchar* in2",
            Some("omega_cache_load_matrix"),
        ),
    ] {
        let storage = Some(codec.unwrap_or_default());
        let packed = codec.map_or_else(
            || row_op.clone(),
            |codec| {
                [2, 3, 6].into_iter().fold(row_op.clone(), |described, index| {
                    fixture_format::reading_packed(described, row_op.operands()[index].0, codec)
                })
            },
        );
        for (precision, fragment, conversion) in [
            (
                omega::AttentionMmaPrecision::F32,
                "simdgroup_float8x8 weights[tile_blocks];",
                "= value_float;",
            ),
            (
                omega::AttentionMmaPrecision::F16,
                "simdgroup_half8x8 weights[tile_blocks];",
                "= narrow_fragment(value_float);",
            ),
        ] {
            let variant = omega::AttentionVariant {
                kv_storage: storage,
                mma_precision: precision,
                ..omega::AttentionVariant::default()
            };
            let emitted = omega::emit_with_attention_variant(&packed, policy, variant)
                .expect("the selected row-tiled MMA variant emits");
            assert!(emitted.source.contains(type_token));
            if let Some(loader_token) = loader_token {
                assert!(emitted.source.contains(loader_token));
            }
            assert!(emitted.source.contains(fragment));
            assert!(emitted.source.contains(conversion));
            assert!(emitted.source.contains(
                "simdgroup_float8x8 accumulated[accumulator_dimensions][accumulator_vectors];"
            ));
            assert!(emitted.source.contains("threadgroup float score_tile"));
            assert!(emitted.source.contains("float local_scores"));
            assert!(emitted.entry.ends_with(match precision {
                omega::AttentionMmaPrecision::F32 => "_mma_f32",
                omega::AttentionMmaPrecision::F16 => "_mma_f16",
                omega::AttentionMmaPrecision::Legacy => unreachable!(),
            }));
        }
    }

    let decode_fixture = fixture_with(1, 31, Geometry::ONE_KV_HEAD);
    let decode_op = bound_attention(&decode_fixture, policy)
        .into_iter()
        .find(|bound| matches!(bound.kind, BoundOpKind::CachedAttention { .. }))
        .expect("the fixture includes decode attention");
    let error = omega::emit_with_attention_variant(
        &decode_op,        policy,
        omega::AttentionVariant {
            mma_precision: omega::AttentionMmaPrecision::F16,
            ..omega::AttentionVariant::default()
        },
    )
    .expect_err("F16 MMA declines outside the row-tiled form");
    assert!(matches!(
        error,
        omega::EmitError::CachedAttentionMmaPrecisionNotSupported { .. }
    ));
    let unsupported_storage = omega::emit_with_attention_variant(
        row_op,        policy,
        omega::AttentionVariant {
            kv_storage: omega::Codec::from_name("bf8"),
            ..omega::AttentionVariant::default()
        },
    )
    .expect_err("unimplemented storage selection declines instead of being ignored");
    assert_storage_mismatch(unsupported_storage, "bf8");
}

#[test]
fn card_13_mma_precision_f16_exact_fixture_preserves_attention_output_bits() {
    let policy = production_numeric_policy();
    let mut fixture = fixture_with(8, 31, Geometry::ONE_KV_HEAD);
    for (name, rows) in &mut fixture.named {
        if name == "ids" {
            continue;
        }
        let mut values = Vec::new();
        rows.decode_all(&mut values)
            .expect("the named input decodes");
        if name == "eps" {
            values.fill(0.0);
        } else if name == "token_embd.weight" {
            values.fill(1.0);
        } else if name.ends_with("attn_q.weight") {
            values.fill(1.0 / 256.0);
        } else if name.ends_with("norm.weight")
            || name.ends_with("layer_output_scale.weight")
            || name.starts_with("rope_cos")
        {
            values.fill(1.0);
        } else if name.starts_with("rope_sin") {
            values.fill(0.0);
        } else if name.starts_with("kv_cache.") {
            let row_width = values.len() / bucket_for(31);
            values.fill(0.0);
            let row_start = 30 * row_width;
            let row_end = row_start + row_width;
            if name.ends_with(".v") {
                values[row_start..row_end].fill(0.5);
            } else {
                values[row_start..row_end].fill(2.0);
            }
        } else {
            values.fill(0.0);
        }
        *rows = PackedRows::from_values(rows.format(), &values).expect("the named input re-encodes");
    }
    let attention = bound_attention(&fixture, policy)
        .into_iter()
        .filter(|bound| matches!(bound.kind, BoundOpKind::CachedAttention { .. }))
        .collect::<Vec<_>>();
    let root = attention
        .last()
        .expect("the fixture includes a global attention operation")
        .node;
    let roots = [root];
    let named = as_packed_named_blocks(&fixture.named);
    let plan_storage_mismatch = plan_under(
        &fixture,
        &named,
        &roots,
        policy,
        omega::AttentionVariant {
            kv_storage: omega::Codec::from_name("bf8"),
            ..omega::AttentionVariant::default()
        },
    );
    match plan_storage_mismatch {
        Err(omega::MetalError::Emit(error)) => assert_storage_mismatch(error, "bf8"),
        Err(other) => panic!("expected an emit error from creation, got {other:?}"),
        Ok(_) => panic!("a bf8 selection against dense buffers is refused at creation"),
    }
    let f32_plan = plan_under(
        &fixture,
        &named,
        &roots,
        policy,
        omega::AttentionVariant {
            mma_precision: omega::AttentionMmaPrecision::F32,
            ..omega::AttentionVariant::default()
        },
    )
    .expect("F32 MMA is an admitted variant");
    let f16_plan = plan_under(
        &fixture,
        &named,
        &roots,
        policy,
        omega::AttentionVariant {
            mma_precision: omega::AttentionMmaPrecision::F16,
            ..omega::AttentionVariant::default()
        },
    )
    .expect("F16 MMA is an admitted variant");
    let f32_keys = f32_plan
        .kernel_keys()
        .expect("F32 plan exposes its pipeline identities");
    let f16_keys = f16_plan
        .kernel_keys()
        .expect("F16 plan exposes its pipeline identities");
    assert_ne!(
        f16_keys, f32_keys,
        "MMA precision participates in kernel identity"
    );
    let f32_output =
        omega::execute_plan_named(&f32_plan, &named).expect("the explicit F32 MMA plan executes");
    let f16_output =
        omega::execute_plan_named(&f16_plan, &named).expect("the explicit F16 MMA plan executes");
    let f32_bits: Vec<u32> = f32_output
        .root()
        .iter()
        .map(|value| value.to_bits())
        .collect();
    let f16_bits: Vec<u32> = f16_output
        .root()
        .iter()
        .map(|value| value.to_bits())
        .collect();
    assert!(f32_output.root().iter().all(|value| *value == 0.5));
    assert_eq!(
        f16_bits, f32_bits,
        "F16-exact operands preserve output bits"
    );
}

#[test]
fn card_15_v_reuse_device_keeps_query_rows_independent() {
    let policy = production_numeric_policy();
    let mut fixture = fixture_with(8, 31, Geometry::TWO_QUERY_GROUPS);
    let cache_bucket = bucket_for(31);
    for (name, rows) in &mut fixture.named {
        if name.starts_with("kv_cache.") && name.ends_with(".v") {
            let mut values = Vec::new();
            rows.decode_all(&mut values)
                .expect("the cache block decodes");
            let row_width = values.len() / cache_bucket;
            for key_row in 0..cache_bucket {
                let row_value = (key_row as f32 + 1.0) / 64.0;
                values[key_row * row_width..(key_row + 1) * row_width].fill(row_value);
            }
            *rows = PackedRows::from_values(rows.format(), &values)
                .expect("the cache block re-encodes");
        }
    }

    let attention = bound_attention(&fixture, policy)
        .into_iter()
        .filter(|bound| matches!(bound.kind, BoundOpKind::CachedAttention { .. }))
        .collect::<Vec<_>>();
    let root = attention
        .last()
        .expect("the fixture includes a global attention operation")
        .node;
    let roots = [root];
    let named = as_packed_named_blocks(&fixture.named);
    let variant_plan = |mma_precision, kv_reuse| {
        plan_under(
            &fixture,
            &named,
            &roots,
            policy,
            omega::AttentionVariant {
                mma_precision,
                kv_reuse,
                ..omega::AttentionVariant::default()
            },
        )
    };
    let legacy_plan = variant_plan(
        omega::AttentionMmaPrecision::F32,
        omega::AttentionKvReuse::Legacy,
    )
    .expect("the explicit F32 legacy plan is admitted");
    let shared_k_plan = variant_plan(
        omega::AttentionMmaPrecision::F32,
        omega::AttentionKvReuse::SharedK,
    )
    .expect("the shared K control is admitted");
    let shared_kv_plan = variant_plan(
        omega::AttentionMmaPrecision::F32,
        omega::AttentionKvReuse::SharedKv,
    )
    .expect("the shared K/V plan is admitted");
    let shared_k_f16_plan = variant_plan(
        omega::AttentionMmaPrecision::F16,
        omega::AttentionKvReuse::SharedK,
    )
    .expect("the F16 shared K control is admitted");
    let shared_kv_f16_plan = variant_plan(
        omega::AttentionMmaPrecision::F16,
        omega::AttentionKvReuse::SharedKv,
    )
    .expect("the F16 shared K/V plan is admitted");

    let legacy_keys = legacy_plan
        .kernel_keys()
        .expect("legacy pipeline identities are collected");
    let shared_k_keys = shared_k_plan
        .kernel_keys()
        .expect("shared K pipeline identities are collected");
    let shared_kv_keys = shared_kv_plan
        .kernel_keys()
        .expect("shared K/V pipeline identities are collected");
    assert_ne!(legacy_keys, shared_k_keys);
    assert_ne!(shared_k_keys, shared_kv_keys);

    let legacy =
        omega::execute_plan_named(&legacy_plan, &named).expect("the legacy control executes");
    let shared_k =
        omega::execute_plan_named(&shared_k_plan, &named).expect("the shared K control executes");
    let shared_kv =
        omega::execute_plan_named(&shared_kv_plan, &named).expect("the shared K/V plan executes");
    let shared_k_f16 = omega::execute_plan_named(&shared_k_f16_plan, &named)
        .expect("the F16 shared K plan executes");
    let shared_kv_f16 = omega::execute_plan_named(&shared_kv_f16_plan, &named)
        .expect("the F16 shared K/V plan executes");
    let expected = run_resolved_root_on_cpu(
        &fixture,
        &bind_with_fusion(
            &fixture.program,
            &infer(&fixture.program, &fixture.symbols).expect("the fixture infers"),
            &roots,
            false,
            policy,
        )
        .expect("the unfused CPU reference binds"),
        root,
    );
    let legacy_output = legacy
        .get(root)
        .expect("the legacy attention output is retained")
        .0;
    let shared_k_output = shared_k
        .get(root)
        .expect("the shared K attention output is retained")
        .0;
    let shared_kv_output = shared_kv
        .get(root)
        .expect("the shared K/V attention output is retained")
        .0;
    let shared_k_f16_output = shared_k_f16
        .get(root)
        .expect("the F16 shared K output is retained")
        .0;
    let shared_kv_f16_output = shared_kv_f16
        .get(root)
        .expect("the F16 shared K/V output is retained")
        .0;
    for (label, output) in [
        ("legacy", legacy_output),
        ("shared K", shared_k_output),
        ("shared K/V", shared_kv_output),
    ] {
        let relative = relative_difference(&expected, output);
        assert!(relative < TOLERANCE, "{label} differs from CPU: {relative}");
    }
    let row_width = shared_kv_output.len() / 8;
    assert_ne!(
        &shared_kv_output[..row_width],
        &shared_kv_output[row_width..2 * row_width],
        "the two query rows retain distinct weighted outputs"
    );
    let shared_k_f16_bits: Vec<u32> = shared_k_f16_output
        .iter()
        .map(|value| value.to_bits())
        .collect();
    let shared_kv_f16_bits: Vec<u32> = shared_kv_f16_output
        .iter()
        .map(|value| value.to_bits())
        .collect();
    assert_eq!(
        shared_kv_f16_bits, shared_k_f16_bits,
        "V sharing preserves outputs at the selected F16 MMA precision"
    );

    let mut infinity_fixture_values = fixture.named.clone();
    for (name, rows) in &mut infinity_fixture_values {
        if name.starts_with("kv_cache.") && name.ends_with(".v") {
            let mut values = Vec::new();
            rows.decode_all(&mut values)
                .expect("the cache block decodes");
            let row_width = values.len() / cache_bucket;
            values[(cache_bucket - 1) * row_width..].fill(f32::INFINITY);
            *rows = PackedRows::from_values(rows.format(), &values)
                .expect("the cache block re-encodes");
        }
    }
    let infinity_named = as_packed_named_blocks(&infinity_fixture_values);
    let infinity_output = omega::execute_plan_named(&shared_kv_plan, &infinity_named)
        .expect("the shared K/V plan executes with infinity in a padded V row");
    let infinity_values = infinity_output
        .get(root)
        .expect("the infinity attention output is retained")
        .0;
    let output_bits: Vec<u32> = shared_kv_output
        .iter()
        .map(|value| value.to_bits())
        .collect();
    let infinity_bits: Vec<u32> = infinity_values
        .iter()
        .map(|value| value.to_bits())
        .collect();
    assert_eq!(infinity_bits, output_bits, "the padded V row stays masked");
}

#[test]
fn card_16_tile_height_plan_dispatches_rows16_and_matches_cpu_payload() {
    let policy = production_numeric_policy();
    let fixture = fixture_with(16, 31, Geometry::TWO_QUERY_GROUPS);
    let expected = f32_oracle(&fixture, policy);
    let named = as_packed_named_blocks(&fixture.named);
    let roots = [fixture.logits];
    let legacy_plan = omega::plan_named(&fixture.program, &fixture.symbols, &named, &roots, policy)
        .expect("the legacy plan resolves");
    let rows16_plan = plan_under(
        &fixture,
        &named,
        &roots,
        policy,
        omega::AttentionVariant {
            tile_height: omega::AttentionTileHeight::Rows16,
            ..omega::AttentionVariant::default()
        },
    )
    .expect("the rows16 candidate plan resolves: the 16-row tile fits the selected shape");
    let legacy_keys = legacy_plan
        .kernel_keys()
        .expect("legacy keys are collected");
    let rows16_keys = rows16_plan
        .kernel_keys()
        .expect("rows16 keys are collected");
    assert_ne!(legacy_keys, rows16_keys);
    assert!(rows16_keys.iter().any(|key| key.contains("_tile_rows16")));

    let output =
        omega::execute_plan_named(&rows16_plan, &named).expect("the selected rows16 plan executes");
    let relative = relative_difference(&expected, output.root());
    eprintln!("card_16 rows16 relative={relative}");
    assert!(
        relative <= TOLERANCE,
        "rows16 plan output matches the f32 CPU payload: relative={relative} tolerance={TOLERANCE}"
    );
}

#[test]
fn card_17_query_parallelism_plan_preserves_shared_kv_and_matches_cpu_payload() {
    let policy = production_numeric_policy();
    let fixture = fixture_with(8, 31, Geometry::TWO_QUERY_GROUPS);
    let expected = f32_oracle(&fixture, policy);
    let named = as_packed_named_blocks(&fixture.named);
    let roots = [fixture.logits];
    let query_parallel_plan = plan_under(
        &fixture,
        &named,
        &roots,
        policy,
        omega::AttentionVariant {
            kv_reuse: omega::AttentionKvReuse::SharedKv,
            tile_height: omega::AttentionTileHeight::Rows8,
            query_parallelism: omega::AttentionQueryParallelism::SimdgroupRows,
            ..omega::AttentionVariant::default()
        },
    )
    .expect("the query-parallel plan resolves: query parallelism composes with shared K/V staging");
    let keys = query_parallel_plan
        .kernel_keys()
        .expect("query-parallel pipeline identities are collected");
    assert!(keys.iter().any(|key| key.contains("_query_simdgroup_rows")));
    assert!(keys.iter().any(|key| key.contains("_kv_shared_kv")));
    assert!(keys.iter().any(|key| key.contains("_tile_rows8")));

    let output = omega::execute_plan_named(&query_parallel_plan, &named)
        .expect("the selected query-parallel plan executes");
    let relative = relative_difference(&expected, output.root());
    eprintln!("card_17 query-parallel relative={relative}");
    assert!(
        relative <= TOLERANCE,
        "query-parallel SharedKv output matches the f32 CPU payload: relative={relative} tolerance={TOLERANCE}"
    );
}

#[test]
fn card_18_prefetch_plan_executes_with_a_partial_live_cache_block() {
    let policy = production_numeric_policy();
    let fixture = fixture_with(8, 31, Geometry::TWO_QUERY_GROUPS);
    let named = as_packed_named_blocks(&fixture.named);
    let roots = [fixture.logits];
    let baseline_plan = plan_under(
        &fixture,
        &named,
        &roots,
        policy,
        omega::AttentionVariant {
            mma_precision: omega::AttentionMmaPrecision::F16,
            kv_reuse: omega::AttentionKvReuse::SharedKv,
            tile_height: omega::AttentionTileHeight::Rows8,
            query_parallelism: omega::AttentionQueryParallelism::SimdgroupRows,
            ..omega::AttentionVariant::default()
        },
    )
    .expect("the F16 SharedKv baseline is admitted");
    let baseline = omega::execute_plan_named(&baseline_plan, &named)
        .expect("the F16 SharedKv baseline executes");
    let prefetch_plan = plan_under(
        &fixture,
        &named,
        &roots,
        policy,
        omega::AttentionVariant {
            mma_precision: omega::AttentionMmaPrecision::F16,
            kv_reuse: omega::AttentionKvReuse::SharedKv,
            tile_height: omega::AttentionTileHeight::Rows8,
            query_parallelism: omega::AttentionQueryParallelism::SimdgroupRows,
            prefetch: omega::AttentionPrefetch::NextBlock,
            ..omega::AttentionVariant::default()
        },
    )
    .expect("the F16 prefetch variant fits the partial-cache fixture");
    let keys = prefetch_plan
        .kernel_keys()
        .expect("prefetch pipeline identities are collected");
    assert!(keys.iter().any(|key| key.contains("_prefetch_next_block")));

    let output = omega::execute_plan_named(&prefetch_plan, &named)
        .expect("the partial-cache prefetch plan executes");
    let baseline_bits: Vec<u32> = baseline
        .root()
        .iter()
        .map(|value| value.to_bits())
        .collect();
    let prefetch_bits: Vec<u32> = output.root().iter().map(|value| value.to_bits()).collect();
    assert_eq!(
        prefetch_bits, baseline_bits,
        "prefetch preserves the F16 output payload"
    );
}

#[test]
fn card_19_simd_topology_plans_match_cpu_and_keep_axes_fixed() {
    let policy = production_numeric_policy();
    let fixture = fixture_with(16, 31, Geometry::TWO_QUERY_GROUPS);
    let expected = f32_oracle(&fixture, policy);
    let named = as_packed_named_blocks(&fixture.named);
    let roots = [fixture.logits];
    let topology_plan = |simd_topology| {
        plan_under(
            &fixture,
            &named,
            &roots,
            policy,
            omega::AttentionVariant {
                mma_precision: omega::AttentionMmaPrecision::F32,
                kv_reuse: omega::AttentionKvReuse::SharedKv,
                tile_height: omega::AttentionTileHeight::Rows16,
                simd_topology,
                simdgroup_count: omega::AttentionSimdgroupCount::Legacy,
                ..omega::AttentionVariant::default()
            },
        )
    };
    let per_head_plan = topology_plan(omega::AttentionSimdTopology::PerHead)
        .expect("the per-head topology is admitted");
    let grouped_plan = topology_plan(omega::AttentionSimdTopology::GroupedQueries)
        .expect("the grouped-query topology is admitted");
    let per_head_keys = per_head_plan
        .kernel_keys()
        .expect("per-head pipeline identities are collected");
    let grouped_keys = grouped_plan
        .kernel_keys()
        .expect("grouped-query pipeline identities are collected");
    assert_ne!(per_head_keys, grouped_keys);
    assert!(
        per_head_keys
            .iter()
            .any(|key| key.contains("_simd_per_head"))
    );
    assert!(
        grouped_keys
            .iter()
            .any(|key| key.contains("_simd_grouped_queries"))
    );

    let per_head_output = omega::execute_plan_named(&per_head_plan, &named)
        .expect("the per-head topology plan executes");
    let grouped_output = omega::execute_plan_named(&grouped_plan, &named)
        .expect("the grouped-query topology plan executes");
    let per_head_relative = relative_difference(&expected, per_head_output.root());
    let grouped_relative = relative_difference(&expected, grouped_output.root());
    eprintln!("card_19 per_head relative={per_head_relative} grouped relative={grouped_relative}");
    assert!(
        per_head_relative <= TOLERANCE,
        "per-head topology output matches the f32 CPU payload: relative={per_head_relative} tolerance={TOLERANCE}"
    );
    assert!(
        grouped_relative <= TOLERANCE,
        "grouped-query topology output matches the f32 CPU payload: relative={grouped_relative} tolerance={TOLERANCE}"
    );
}

#[test]
fn mixed_block_verification_reads_packed_keys_and_values_like_numeric() {
    use proxima_numeric::{LevelFormat, NumericFormat, block_layout::BlockLayout};
    let policy = production_numeric_policy();
    for (rows, key, value, geometry) in [3, 8].into_iter().flat_map(|rows| {
        let wide = Geometry { kv_heads: 2, query_heads: 4, ..Geometry::TWO_QUERY_GROUPS };
        let narrow = Geometry { sliding_head_dim: 64, global_head_dim: 64, ..wide };
        [
            (rows, BlockLayout::Q2_0, BlockLayout::Q4_0, wide),
            (rows, BlockLayout::SHORT_TWO_BIT, BlockLayout::FP6_E3M2, narrow),
        ].into_iter().map(|(rows, key, value, geometry)| {
            (rows, NumericFormat::Levels(LevelFormat::ladder_of(&key)), NumericFormat::Block(value), geometry)
        }).chain(fixture_format::scalar_caches().flat_map(move |key| {
            fixture_format::scalar_caches().map(move |value| (rows, key, value, narrow))
        }))
    }) {
        let mut fixture = fixture_with(rows, 31, geometry);
        let root = bound_attention(&fixture, policy)
            .iter()
            .rev()
            .find(|op| matches!(op.kind, BoundOpKind::CachedAttention { .. }))
            .expect("global attention")
            .node;
        let mut packed = Vec::new();
        for (index, (name, input)) in fixture.named.iter_mut().enumerate() {
            if !name.starts_with("kv_cache.") {
                continue;
            }
            let format = if name.ends_with(".v") { value } else { key };
            let mut values = Vec::new();
            input.decode_all(&mut values).unwrap();
            let encoded = PackedRows::from_values(&format, &values).unwrap();
            values.clear();
            encoded.decode_all(&mut values).unwrap();
            *input = PackedRows::from_values(&NumericFormat::host_element(), &values).unwrap();
            packed.push((index, encoded));
        }
        assert_eq!(packed.len(), 6);
        let run = |named: &[(&str, QuantizedBlock<'_>)]| {
            let plan = omega::plan_named(&fixture.program, &fixture.symbols, named, &[root], policy)
                .expect("plan verification");
            let output = omega::execute_plan_named(&plan, named).expect("execute verification");
            output.get(root).expect("attention result").0.to_vec()
        };
        let reference = as_packed_named_blocks(&fixture.named);
        let run_packed = |cache: &[(usize, PackedRows)]| {
            let mut mixed = as_packed_named_blocks(&fixture.named);
            for (index, bytes) in cache {
                let (name, block) = &mut mixed[*index];
                *block = packed_named_block(name, bytes);
            }
            run(&mixed)
        };
        let expected = run(&reference);
        let actual = run_packed(&packed);
        assert!(expected.iter().any(|x| *x != 0.0));
        assert_eq!(expected.len(), actual.len());
        for (a, b) in actual.iter().zip(&expected) {
            assert!(a.is_finite() && (a - b).abs() < TOLERANCE, "{rows} rows {a} vs {b}");
        }
        // Keep values intact so an implementation ignoring K cannot pass.
        for (index, bytes) in &mut packed {
            if !fixture.named[*index].0.ends_with(".v") {
                let len = bytes.elements();
                bytes.clear();
                bytes.grow_zeroed(len).unwrap();
            }
        }
        let control = run_packed(&packed);
        assert!(control.iter().zip(&actual).any(|(a, b)| (a - b).abs() > TOLERANCE));
    }
}
