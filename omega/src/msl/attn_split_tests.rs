use super::attn_golden_tests::attention_op;
use super::*;

/// Byte identity: each kernel text, merge included, equals its recorded golden.
/// With every attention feature off the five base cases are what `main` emitted
/// before `metal-attn-split-rows` existed. With `metal-attn-split-decode` on,
/// the six K=1 decode-split cases (global and sliding at capacities 33/513/2049)
/// and the two relaxed two-range cases it serves are recorded from the
/// lane-span partial kernel (`[attention_decode]`), the one place those goldens
/// differ from `main`; the merge text and the preamble are still `main`'s. They
/// come from the `record_attn_goldens` example.
#[cfg(feature = "metal")]
mod golden_identity {
    use super::super::attn_golden_tests::{
        GOLDEN_PREFIX, golden_cases, golden_dir, preamble_of, rendered,
    };

    #[test]
    fn attention_sources_match_the_recorded_main_goldens() {
        let cases = golden_cases();
        let expected_cases = if cfg!(feature = "metal-attn-split-decode") {
            11
        } else {
            5
        };
        assert_eq!(
            cases.len(),
            expected_cases,
            "the golden set must have run over every case"
        );
        let preamble_path = golden_dir().join(format!("{GOLDEN_PREFIX}preamble.msl"));
        let preamble_golden = std::fs::read_to_string(&preamble_path).unwrap_or_else(|error| {
            panic!(
                "no recorded preamble golden at {}: {error}",
                preamble_path.display()
            )
        });
        for (name, op, policy) in &cases {
            assert_eq!(
                preamble_of(op, *policy),
                preamble_golden,
                "{name}: the kernel preamble must be byte-identical to main's"
            );
            let path = golden_dir().join(format!("{GOLDEN_PREFIX}{name}.msl"));
            let golden = std::fs::read_to_string(&path).unwrap_or_else(|error| {
                panic!(
                    "no recorded main golden at {}: {error}; record it with `cargo test -p proxima-omega \
                     --lib record_main_goldens -- --ignored` on an unpatched export of main that \
                     carries attn_golden_tests.rs (RUSTFLAGS=\"--cap-lints warn\")",
                    path.display()
                )
            });
            assert_eq!(
                rendered(op, *policy),
                golden,
                "{name}: the kernel text must be byte-identical to main's"
            );
        }
    }
}

#[test]
fn split_limit_accepts_the_simd_width_and_rejects_more_with_a_typed_error() {
    let node = NodeId(7);

    validate_attention_split_limit(node, 1).expect("one split always fits one lane");
    validate_attention_split_limit(node, SIMD_WIDTH).expect("a full simdgroup of splits fits");

    for excess in [SIMD_WIDTH + 1, 2 * SIMD_WIDTH, 64] {
        let error = validate_attention_split_limit(node, excess)
            .expect_err("a split ceiling past the simdgroup width must be rejected");
        assert_eq!(
            error,
            EmitError::AttentionSplitsExceedSimdWidth {
                node,
                max: excess,
                limit: SIMD_WIDTH,
            }
        );
        assert!(
            error.to_string().contains(&excess.to_string()),
            "the message must name the offending ceiling: {error}"
        );
    }
}

#[test]
fn the_form_classifier_reads_the_operand_count_and_the_row_discriminator() {
    let relaxed = NumericPolicy::llama_relaxed();
    let static_op = attention_op(8, 4, 64, 32, 1, i64::MIN);
    let single_range = attention_op(9, 1, 8, 0, 256, i64::MIN);
    let two_range = attention_op(9, 8, 8, 512, 1, -511);

    let knobs = EmitKnobs::default();

    assert_eq!(
        cached_attention_form(&lowered(&static_op, relaxed, &knobs), relaxed),
        Some(CachedAttentionForm::Static)
    );
    assert_eq!(
        cached_attention_form(&lowered(&single_range, relaxed, &knobs), relaxed),
        Some(CachedAttentionForm::SingleRangeDynamic { merge: true }),
        "256 keys past the at-scale knee slice across threadgroups under relaxed"
    );
    assert_eq!(
        cached_attention_form(
            &lowered(&single_range, NumericPolicy::bit_exact(), &knobs),
            NumericPolicy::bit_exact()
        ),
        Some(CachedAttentionForm::SingleRangeDynamic { merge: false })
    );
    assert_eq!(
        cached_attention_form(&lowered(&two_range, relaxed, &knobs), relaxed),
        Some(CachedAttentionForm::TwoRangeCachedBound),
        "head_dim 8 is not a whole float4 V lane set, so even with the feature on it stays one dispatch"
    );
}

/// The partial-rotary single-range op carries 12 operands (8 base + 3 pass
/// planes + the ninth `cached_len`). Every renderer site already read that as
/// the dynamic form; `entry_name` and the kernel identity read `== 9` only,
/// so the 12-operand op was named as a static op with its bucket extent.
#[test]
fn a_twelve_operand_single_range_op_is_named_as_the_dynamic_form() {
    let mut partial_rotary = attention_op(12, 1, 8, 0, 256, i64::MIN);
    let BoundOpKind::CachedAttention { rotary_dim, .. } = &mut partial_rotary.kind else {
        unreachable!("attention_op always builds a CachedAttention kind");
    };
    *rotary_dim = 4;

    assert_eq!(
        cached_attention_form(
            &lowered(
                &partial_rotary,
                NumericPolicy::bit_exact(),
                &EmitKnobs::default()
            ),
            NumericPolicy::bit_exact()
        ),
        Some(CachedAttentionForm::SingleRangeDynamic { merge: false })
    );
    let name = entry_name(
        &lowered(
            &partial_rotary,
            NumericPolicy::bit_exact(),
            &EmitKnobs::default(),
        ),
        NumericPolicy::bit_exact(),
    );
    assert!(
        name.contains("_udyn_"),
        "the dynamic form's name carries the `dyn` upper token, not a bucket extent: {name}"
    );
}

#[cfg(feature = "metal-attn-split-decode")]
mod decode_split {
    use super::super::attn_golden_tests::attention_op;
    use super::super::*;

    const SLIDING_LOWER: i64 = -511;

    type Misfit = (&'static str, fn(&mut BoundOp));

    fn relaxed_form(cached_key_rows: u64, head_dim: u64) -> Option<CachedAttentionForm> {
        let op = attention_op(9, 8, head_dim, cached_key_rows, 1, SLIDING_LOWER);
        let policy = NumericPolicy::llama_relaxed();
        cached_attention_form(&lowered(&op, policy, &EmitKnobs::default()), policy)
    }

    fn assert_default_sizing() {
        assert_eq!(
            crate::sized::ATTENTION_SPLIT_KEYS_PER_SPLIT_DECODE,
            32,
            "the expectations below assume the default [attention_splits] sizing"
        );
        assert_eq!(crate::sized::ATTENTION_SPLIT_MAX, 32);
        assert_eq!(crate::sized::ATTENTION_BLOCK_WIDTH, 32);
        assert_eq!(crate::sized::ATTENTION_CONTEXT_CHUNK_CAP, 4);
        assert_eq!(crate::sized::ATTENTION_DECODE_KEYS_IN_FLIGHT, 1);
        assert_eq!(crate::sized::ATTENTION_DECODE_KEYS_PER_BATCH, 1);
        assert_eq!(crate::sized::ATTENTION_DECODE_KEYS_PER_SIMDGROUP, 8);
        assert_eq!(crate::sized::ATTENTION_DECODE_SIMDGROUPS_MAX, 4);
    }

    #[test]
    fn the_split_and_chunk_counts_follow_the_bucket_capacity() {
        assert_default_sizing();
        let expected = [(32_u64, 2_u64, 3_u64), (512, 17, 4), (2048, 32, 4)];

        for head_dim in [256_u64, 512] {
            for (cached_key_rows, splits, chunks) in expected {
                assert_eq!(
                    relaxed_form(cached_key_rows, head_dim),
                    Some(CachedAttentionForm::TwoRangeDecodeSplit { splits, chunks }),
                    "head_dim {head_dim}, capacity {}",
                    cached_key_rows + 1
                );
            }
        }
        assert_eq!(
            decode_splits_for(32),
            1,
            "a 32-key capacity is one direct-output split"
        );
        assert_eq!(
            decode_splits_for(1_000_000),
            crate::sized::ATTENTION_SPLIT_MAX
        );
        assert_eq!(
            decode_chunks_for(8, 256),
            1,
            "a bucket of one simdgroup's keys keeps one simdgroup"
        );
        assert_eq!(
            decode_chunks_for(1_000_000, 256),
            decode_simdgroup_cap(256),
            "a long split is capped by the simdgroup ceiling"
        );
        assert_eq!(
            decode_simdgroup_cap(512),
            crate::sized::ATTENTION_DECODE_SIMDGROUPS_MAX,
            "the head_dim 512 merge arrays fit the threadgroup budget at the ceiling"
        );
        assert_eq!(
            decode_simdgroup_cap(4096),
            1,
            "a head too wide for two simdgroups of merge arrays keeps one"
        );
    }

    #[test]
    fn shapes_and_policies_the_split_cannot_serve_stay_one_dispatch() {
        let knobs = EmitKnobs::default();
        let bit_exact = NumericPolicy::bit_exact();
        let relaxed = NumericPolicy::llama_relaxed();
        let two_range = attention_op(9, 8, 256, 512, 1, SLIDING_LOWER);
        assert_eq!(
            cached_attention_form(&lowered(&two_range, bit_exact, &knobs), bit_exact),
            Some(CachedAttentionForm::TwoRangeCachedBound),
            "bit_exact withholds both reassociations the split needs"
        );
        let tree_only = bit_exact.with_contraction(true);
        assert_eq!(
            cached_attention_form(&lowered(&two_range, tree_only, &knobs), tree_only),
            Some(CachedAttentionForm::TwoRangeCachedBound)
        );

        let mut partial_rotary = attention_op(12, 8, 256, 512, 1, SLIDING_LOWER);
        set_field(&mut partial_rotary, |fields| *fields.rotary_dim = 128);
        assert!(
            matches!(
                cached_attention_form(&lowered(&partial_rotary, relaxed, &knobs), relaxed),
                Some(CachedAttentionForm::TwoRangeDecodeSplit { .. })
            ),
            "a partial-rotary head reads its pass plane in the decode split like the rotary planes"
        );

        let mut prefill = attention_op(9, 8, 256, 512, 1, SLIDING_LOWER);
        set_field(&mut prefill, |fields| *fields.query_rows = 4);
        assert_eq!(
            cached_attention_form(&lowered(&prefill, relaxed, &knobs), relaxed),
            None,
            "multi-row prefill must not take the decode split, and no MMA form admits four rows at g8 d256, so it is refused"
        );

        let misfits: [Misfit; 2] = [
            ("two new keys", |op| {
                set_field(op, |fields| *fields.new_key_rows = 2)
            }),
            ("head_dim not a float4 lane set", |op| {
                set_field(op, |fields| {
                    *fields.head_dim = 24;
                    *fields.rotary_dim = 24;
                });
            }),
        ];
        for (label, mutate) in misfits {
            let mut op = attention_op(9, 8, 256, 512, 1, SLIDING_LOWER);
            mutate(&mut op);
            assert_eq!(
                cached_attention_form(
                    &lowered(&op, NumericPolicy::llama_relaxed(), &EmitKnobs::default()),
                    NumericPolicy::llama_relaxed()
                ),
                Some(CachedAttentionForm::TwoRangeCachedBound),
                "{label} must not take the decode split"
            );
        }
    }

    struct Fields<'a> {
        query_rows: &'a mut u64,
        new_key_rows: &'a mut u64,
        head_dim: &'a mut u64,
        rotary_dim: &'a mut u64,
    }

    fn set_field(op: &mut BoundOp, mutate: impl FnOnce(Fields<'_>)) {
        let BoundOpKind::CachedAttention {
            query_rows,
            new_key_rows,
            head_dim,
            rotary_dim,
            ..
        } = &mut op.kind
        else {
            unreachable!("attention_op always builds a CachedAttention kind");
        };
        mutate(Fields {
            query_rows,
            new_key_rows,
            head_dim,
            rotary_dim,
        });
    }

    fn threadgroup_layout(op: &BoundOp) -> (u64, u64) {
        let policy = NumericPolicy::llama_relaxed();
        let no_codecs: Vec<Option<Codec>> = Vec::new();
        let op = &lowered(op, policy, &EmitKnobs::default());
        let threads = grid_threads(op, &no_codecs, policy, false, &EmitKnobs::default())
            .expect("a CachedAttention op always has a thread count");
        let width = tiled_gemm_threadgroup_width(op, &no_codecs, policy, &EmitKnobs::default())
            .expect("threadgroup width resolves for a lowered op")
            .expect("a CachedAttention op always has a threadgroup width");
        (threads / width, width)
    }

    /// Design point 7: one threadgroup per (query head, split), 8 heads.
    #[test]
    fn the_partial_dispatches_one_threadgroup_per_head_and_split() {
        assert_default_sizing();
        let expected = [(32_u64, 16_u64, 96_u64), (512, 136, 128), (2048, 256, 128)];

        for head_dim in [256_u64, 512] {
            for (cached_key_rows, threadgroups, width) in expected {
                let op = attention_op(9, 8, head_dim, cached_key_rows, 1, SLIDING_LOWER);
                assert_eq!(
                    threadgroup_layout(&op),
                    (threadgroups, width),
                    "head_dim {head_dim}, capacity {}",
                    cached_key_rows + 1
                );
            }
        }
    }

    fn kernel_bodies(op: &BoundOp) -> [(&'static str, String); 2] {
        let partial = emit(op, NumericPolicy::llama_relaxed())
            .expect("the decode split kernel emits")
            .source;
        let merge = render_cached_attention_merge(op, "entry").expect("the merge kernel renders");
        [("partial", partial), ("merge", merge)].map(|(label, source)| {
            let entry = source.find("kernel void ").expect("a kernel entry");
            (label, source[entry..].to_string())
        })
    }

    #[test]
    fn the_partial_and_merge_index_in_32_bits_while_every_offset_fits() {
        assert_default_sizing();
        assert_eq!(crate::sized::ATTENTION_DECODE_INDEX_BITS, 32);
        for cached_key_rows in [32_u64, 2048] {
            let op = attention_op(9, 8, 256, cached_key_rows, 1, i64::MIN);
            for (label, body) in kernel_bodies(&op) {
                assert!(
                    !body.contains("long "),
                    "{label} at {cached_key_rows}: a 64-bit declaration"
                );
                assert!(
                    !body.contains("(long)"),
                    "{label} at {cached_key_rows}: a 64-bit cast"
                );
                assert!(
                    !body.contains("1L"),
                    "{label} at {cached_key_rows}: a 64-bit literal"
                );
            }
        }
        let op = attention_op(9, 8, 256, 2048, 1, i64::MIN);
        let [(_, partial), (_, merge)] = kernel_bodies(&op);
        assert!(partial.contains("constexpr int cached_lower = -2147483647;"));
        assert!(partial.contains("int splits = (int)u.splits;"));
        assert!(merge.contains("int splits = (int)u.splits;"));
        assert!(merge.contains("stats = in0 + (int)u.total_elements * head_dim * splits;"));
    }

    #[test]
    fn a_cache_whose_offsets_overflow_31_bits_keeps_the_64_bit_form() {
        assert_default_sizing();
        let op = attention_op(9, 8, 256, 1 << 24, 1, i64::MIN);
        for (label, body) in kernel_bodies(&op) {
            assert!(
                body.contains("long splits = (long)u.splits;"),
                "{label}: 64-bit splits"
            );
            assert!(!body.contains("int splits"), "{label}: no 32-bit splits");
        }
        let [(_, partial), _] = kernel_bodies(&op);
        assert!(partial.contains("constexpr long cached_lower = -9223372036854775807L;"));
    }

    #[test]
    fn the_index_literal_clamps_to_the_kernel_index_type() {
        assert_eq!(index_literal(i64::MIN, "int", ""), "-2147483647");
        assert_eq!(index_literal(i64::MAX, "int", ""), "2147483647");
        assert_eq!(index_literal(-511, "int", ""), "-511");
        assert_eq!(
            index_literal(i64::MIN, "long", "L"),
            "-9223372036854775807L"
        );
        assert_eq!(index_literal(0, "long", "L"), "0L");
    }

    #[test]
    fn the_partial_kernel_source_carries_the_split_grid_and_the_interleaved_store() {
        assert_default_sizing();
        for head_dim in [256_u64, 512] {
            for cached_key_rows in [32_u64, 512, 2048] {
                for lower in [SLIDING_LOWER, i64::MIN] {
                    let op = attention_op(9, 8, head_dim, cached_key_rows, 1, lower);
                    let kernel = emit(&op, NumericPolicy::llama_relaxed())
                        .expect("the decode split kernel emits");
                    let label =
                        format!("head_dim {head_dim} cached {cached_key_rows} lower {lower}");

                    assert!(kernel.entry.ends_with("_ds"), "{label}: {}", kernel.entry);
                    for required in [
                        "uint tgid [[threadgroup_position_in_grid]]",
                        "ushort simdgroup_slot [[simdgroup_index_in_threadgroup]]",
                        "int split = (int)tgid % splits;",
                        "int query_head = ((int)tgid / splits) % (kv_heads * query_groups);",
                        "int first_key = max(0, cached_key_rows + cached_lower + query_row);",
                        "int slice_len = (band + splits - 1) / splits;",
                        "int hi = min(lo + slice_len, last_key + 1);",
                        "if (splits == 1) {",
                        "int stats_index = (int)u.total_elements * head_dim * splits + (query_index * splits + split) * 2;",
                        "((device float4*)attn_scratch)[(value_base + index) * splits + split] = merged;",
                        "constexpr short lanes_per_key = 32;",
                        "constexpr short batch = 1;",
                        "int cached_key_rows = (int)in8[0];",
                    ] {
                        assert!(
                            kernel.source.contains(required),
                            "{label}: missing `{required}`"
                        );
                    }
                    assert!(
                        !kernel
                            .source
                            .contains("long cached_key_rows = u.cached_key_rows"),
                        "{label}: the bucket extent must not be a compiled or uniform constant"
                    );

                    let cap = decode_simdgroup_cap(head_dim);
                    let threadgroup_bytes = 4 * (cap * head_dim + 2 * cap);
                    assert!(
                        threadgroup_bytes
                            <= crate::sized::CACHED_ATTENTION_THREADGROUP_MEMORY_BYTES,
                        "{label}: {threadgroup_bytes} bytes of threadgroup memory"
                    );
                }
            }
        }
    }

    #[test]
    fn the_split_binds_scratch_and_a_merge_follows_above_one_split() {
        let policy = NumericPolicy::llama_relaxed();
        let split = attention_op(9, 8, 256, 512, 1, SLIDING_LOWER);
        let direct = attention_op(9, 8, 256, 31, 1, SLIDING_LOWER);

        let split_kernel = emit(&split, policy).expect("emits");
        assert!(split_kernel.bindings.contains(&Binding::Scratch));
        assert!(
            !split_kernel
                .bindings
                .iter()
                .any(|binding| matches!(binding, Binding::Output(_)))
        );
        assert_eq!(
            split_kernel.bindings.len(),
            9 + 2,
            "nine operands, scratch, uniforms"
        );
        let knobs = EmitKnobs::default();
        assert!(cached_attention_merge_needed(
            &lowered(&split, policy, &knobs),
            policy
        ));
        assert!(
            emit_cached_attention_merge(&split, policy)
                .expect("emits")
                .is_some()
        );

        let direct_kernel = emit(&direct, policy).expect("emits");
        assert!(
            direct_kernel
                .bindings
                .contains(&Binding::Output(direct.node))
        );
        assert!(!direct_kernel.bindings.contains(&Binding::Scratch));
        assert!(!cached_attention_merge_needed(
            &lowered(&direct, policy, &knobs),
            policy
        ));
        assert!(
            emit_cached_attention_merge(&direct, policy)
                .expect("emits")
                .is_none(),
            "a single split is written straight to the output; no merge dispatch"
        );
    }

    /// llama.cpp's reduce shape (`ggml-metal-ops.cpp:3712`): one threadgroup
    /// per output row, `32 * nwg` threads.
    #[test]
    fn the_merge_is_llamas_reduce_eight_groups_of_a_full_simdgroup_per_split() {
        let policy = NumericPolicy::llama_relaxed();
        let op = attention_op(9, 8, 512, 2048, 1, i64::MIN);
        let merge = emit_cached_attention_merge(&op, policy)
            .expect("emits")
            .expect("capacity 2049 needs a merge");

        let width = SIMD_WIDTH * crate::sized::ATTENTION_SPLIT_MAX;
        assert_eq!(merge.grid.threadgroup_width, Some(width));
        assert_eq!(
            merge.grid.threads / width,
            8,
            "one threadgroup per (row, head)"
        );
        assert_eq!(width, 1024, "default sizing is llama's 8 x 1024");
        for required in [
            "uint tg [[threadgroup_position_in_grid]]",
            "ushort simdgroup_count [[simdgroups_per_threadgroup]]",
            "float global_max = simd_max(own_max);",
            "float total = simd_sum(own_sum * weight);",
            "float4 summed = simd_sum(live ? partial4[dim4 * splits + (int)lane] * weight : float4(0.0f));",
            "device const float* stats = in0 + (int)u.total_elements * head_dim * splits;",
        ] {
            assert!(
                merge.source.contains(required),
                "merge source missing `{required}`"
            );
        }
        assert!(
            !merge
                .source
                .contains("for (int split = 0; split < splits; split++)"),
            "the per-dimension serial walk over splits is what this kernel replaces"
        );
    }

    #[test]
    fn the_merge_rejects_a_head_dim_that_is_not_a_whole_float4_lane_set() {
        let mut op = attention_op(9, 8, 256, 512, 1, SLIDING_LOWER);
        let BoundOpKind::CachedAttention { head_dim, .. } = &mut op.kind else {
            unreachable!("attention_op always builds a CachedAttention kind");
        };
        *head_dim = 12;

        let error = render_cached_attention_merge(&op, "entry")
            .expect_err("a head_dim that float4 partial reads cannot tile is rejected");
        assert_eq!(
            error,
            EmitError::AttentionBlockMisaligned {
                node: op.node,
                head_dim: 12
            }
        );
    }

    /// Past `u32::MAX` threads the partial and the interleaved merge must
    /// each launch the flat 2D form and render the matching widened source:
    /// the two come from one `grid2d_for` / `merge_grid` decision.
    #[test]
    fn the_split_partial_and_the_interleaved_merge_past_u32_threads_launch_flat_with_a_widened_source()
     {
        const WIDE_HEADS: u64 = 8_388_608;
        let limit = u64::from(u32::MAX);
        let policy = NumericPolicy::llama_relaxed();
        let wide = attention_op(9, WIDE_HEADS, 256, 512, 1, SLIDING_LOWER);
        let narrow = attention_op(9, 8, 256, 512, 1, SLIDING_LOWER);

        let partial = emit(&wide, policy).expect("the wide partial emits");
        let (_, shape) = kernel_dispatch_shape(
            &lowered(&wide, policy, &EmitKnobs::default()),
            policy,
            &EmitKnobs::default(),
        )
        .expect("the wide partial has a dispatch shape");
        assert!(partial.grid.threads > limit, "{}", partial.grid.threads);
        assert_eq!(partial.grid, shape, "emit and the cache-hit shape disagree");
        let partial_spec = partial.grid.grid2d.expect("a wide partial dispatches flat");
        assert_eq!(partial_spec.form, Grid2DForm::FlatThreadgroupIndex);
        assert_eq!(
            partial_spec.threadgroups_x * partial_spec.threadgroups_y,
            partial
                .grid
                .threads
                .div_ceil(partial_spec.threads_per_threadgroup_x)
        );
        assert!(partial.source.contains("ulong wide_group_index"));
        assert!(partial.source.contains("ulong tgid = wide_group_index;"));
        assert!(!partial.source.contains("uint tgid [["));

        let merge = emit_cached_attention_merge(&wide, policy)
            .expect("the wide merge emits")
            .expect("capacity 513 needs a merge");
        let width = SIMD_WIDTH * crate::sized::ATTENTION_SPLIT_MAX;
        assert_eq!(merge.grid.threads, WIDE_HEADS * width);
        assert!(merge.grid.threads > limit);
        let merge_spec = merge.grid.grid2d.expect("a wide merge dispatches flat");
        assert_eq!(merge_spec.form, Grid2DForm::FlatThreadgroupIndex);
        assert_eq!(merge_spec.threads_per_threadgroup_x, width);
        assert_eq!(
            merge_spec.threadgroups_x * merge_spec.threadgroups_y,
            WIDE_HEADS
        );
        assert!(merge.source.contains("ulong wide_group_index"));
        assert!(merge.source.contains("ulong tg = wide_group_index;"));
        assert!(!merge.source.contains("uint tg [["));

        let narrow_partial = emit(&narrow, policy).expect("emits");
        let narrow_merge = emit_cached_attention_merge(&narrow, policy)
            .expect("emits")
            .expect("capacity 513 needs a merge");
        for (label, kernel_grid, source) in [
            ("partial", narrow_partial.grid, &narrow_partial.source),
            ("merge", narrow_merge.grid, &narrow_merge.source),
        ] {
            assert_eq!(kernel_grid.grid2d, None, "the narrow {label} stays 1D");
            assert!(!source.contains("ulong wide_group_index"), "{label}");
        }
    }

    /// The single-range split writer and the shared merge agree on the
    /// interleaved layout, so the qwen path and the decode form use one merge.
    #[test]
    fn the_single_range_writer_stores_the_same_interleaved_layout() {
        let policy = NumericPolicy::llama_relaxed();
        let op = lowered(
            &attention_op(9, 1, 8, 0, 256, i64::MIN),
            policy,
            &EmitKnobs::default(),
        );
        let source = render_cached_attention(&op, "entry", policy, None).expect("renders");

        assert!(source.contains("constexpr long total_rows = 1 * kv_heads * query_groups;"));
        assert!(source.contains("long stats_index = total_rows * head_dim * splits + (query_index * splits + split) * 2L;"));
        assert!(
            !source
                .contains("long scratch_index = (query_index * splits + split) * (2L + head_dim);")
        );
    }

    fn reference_slice(first_key: i64, last_key: i64, splits: i64, split: i64) -> (i64, i64) {
        let band = last_key + 1 - first_key;
        let slice_len = (band + splits - 1) / splits;
        let lo = first_key + split * slice_len;
        (lo, (lo + slice_len).min(last_key + 1))
    }

    /// Property, stated over the whole domain the sized config admits: the
    /// per-split slices tile `[first_key, last_key]` with no overlap and no
    /// gap, so every live key is scored by exactly one threadgroup.
    #[test]
    fn the_split_slices_partition_the_live_band_exactly_once() {
        let mut checked = 0_u64;
        for splits in 1..=32_i64 {
            for band in 1..=4096_i64 {
                for first_key in [0_i64, 1, 7] {
                    let last_key = first_key + band - 1;
                    let mut covered = 0_i64;
                    let mut next_expected = first_key;
                    for split in 0..splits {
                        let (lo, hi) = reference_slice(first_key, last_key, splits, split);
                        if hi > lo {
                            assert_eq!(
                                lo, next_expected,
                                "splits {splits} band {band}: gap or overlap at split {split}"
                            );
                            next_expected = hi;
                            covered += hi - lo;
                        }
                    }
                    assert_eq!(
                        covered, band,
                        "splits {splits} band {band} first_key {first_key}"
                    );
                    assert_eq!(next_expected, last_key + 1);
                    checked += 1;
                }
            }
        }
        assert_eq!(
            checked,
            32 * 4096 * 3,
            "the property must have run over the whole domain"
        );
    }

    /// The kernel's own key indexing, mirrored: simdgroup `chunk` strides the
    /// split's `[lo, hi)` by `chunks`, `keys_in_flight` lane groups (`ty`) take
    /// adjacent local keys, and each pass of the batch loop issues `batch`
    /// such steps. Over every layout the sized config admits, each key of the
    /// split is walked by exactly one `(chunk, ty, step)` of exactly one pass.
    #[test]
    fn the_simdgroup_walk_visits_every_key_of_a_split_exactly_once() {
        let mut checked = 0_u64;
        for chunks in 1..=8_i64 {
            for keys_in_flight in [1_i64, 2, 4] {
                for batch in [1_i64, 2, 4, 8] {
                    for slice_len in 0..=130_i64 {
                        let (lo, hi) = (7_i64, 7 + slice_len);
                        let mut visits = vec![0_u32; slice_len as usize];
                        for chunk in 0..chunks {
                            let slice_start = lo + chunk;
                            let num_local_keys = if slice_start < hi {
                                (hi - 1 - slice_start) / chunks + 1
                            } else {
                                0
                            };
                            let mut batch_start = 0;
                            while batch_start < num_local_keys {
                                for step in 0..batch {
                                    for ty in 0..keys_in_flight {
                                        let local_index = batch_start + step * keys_in_flight + ty;
                                        if local_index < num_local_keys {
                                            let key = slice_start + local_index * chunks;
                                            assert!(
                                                (lo..hi).contains(&key),
                                                "chunks {chunks} in_flight {keys_in_flight} batch {batch} slice {slice_len}: key {key} outside [{lo}, {hi})"
                                            );
                                            visits[(key - lo) as usize] += 1;
                                        }
                                    }
                                }
                                batch_start += batch * keys_in_flight;
                            }
                        }
                        assert!(
                            visits.iter().all(|count| *count == 1),
                            "chunks {chunks} in_flight {keys_in_flight} batch {batch} slice {slice_len}: {visits:?}"
                        );
                        checked += 1;
                    }
                }
            }
        }
        assert_eq!(
            checked,
            8 * 3 * 4 * 131,
            "the property must have run over the whole domain"
        );
    }

    /// The design's 4-key worked example, in f32 arithmetic: two splits
    /// `{0,1}` and `{2,3}` merged with the reduce's rescale equal the
    /// single-pass softmax. Internal consistency of the algebra, not an oracle.
    #[test]
    fn the_split_merge_algebra_matches_single_pass_on_the_four_key_fixture() {
        let scores = [1.0_f32, 2.0, 3.0, 0.0];
        let values = [[1.0_f32, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 0.0]];

        let partials = [
            partial(&scores[..2], &values[..2]),
            partial(&scores[2..], &values[2..]),
        ];
        let global_max = partials
            .iter()
            .map(|(max, _, _)| *max)
            .fold(f32::NEG_INFINITY, f32::max);
        let weights: Vec<f32> = partials
            .iter()
            .map(|(max, _, _)| (max - global_max).exp())
            .collect();
        let total: f32 = partials
            .iter()
            .zip(&weights)
            .map(|((_, sum, _), weight)| sum * weight)
            .sum();
        let merged: Vec<f32> = (0..2)
            .map(|dim| {
                let weighted: f32 = partials
                    .iter()
                    .zip(&weights)
                    .map(|((_, _, acc), weight)| acc[dim] * weight)
                    .sum();
                weighted / total
            })
            .collect();

        let (single_max, single_sum, single_acc) = partial(&scores, &values);
        let single: Vec<f32> = single_acc.iter().map(|value| value / single_sum).collect();
        assert_eq!(single_max, 3.0);

        let expected = [0.795_175_8_f32, 0.880_797_1];
        for (dim, ((merged_value, single_value), expected_value)) in
            merged.iter().zip(&single).zip(&expected).enumerate()
        {
            let tolerance = 4.0 * ulp(*single_value);
            assert!(
                (merged_value - single_value).abs() <= tolerance,
                "dim {dim}: merged {merged_value} single {single_value}"
            );
            assert!(
                (merged_value - expected_value).abs() <= tolerance,
                "dim {dim}: merged {merged_value} expected {expected_value}"
            );
        }
        assert!((partials[0].1 - 1.367_879_4).abs() < 1e-6);
        assert!((partials[1].1 - 1.049_787).abs() < 1e-6);
        assert!((partials[1].2[0] - 1.099_574_1).abs() < 1e-6);

        let row = 0_usize;
        let (head_dim, splits, split, dim) = (32_usize, 2_usize, 1_usize, 0_usize);
        let scalar_index = ((row * (head_dim / 4) + (dim >> 2)) * splits + split) * 4 + (dim & 3);
        assert_eq!(
            scalar_index, 4,
            "split 1's dim-0 value sits at float index 4"
        );
    }

    fn partial(scores: &[f32], values: &[[f32; 2]]) -> (f32, f32, [f32; 2]) {
        let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0_f32;
        let mut acc = [0.0_f32; 2];
        for (score, value) in scores.iter().zip(values) {
            let weight = (score - max).exp();
            sum += weight;
            acc[0] += weight * value[0];
            acc[1] += weight * value[1];
        }
        (max, sum, acc)
    }

    fn ulp(value: f32) -> f32 {
        f32::from_bits(value.to_bits() + 1) - value
    }
}

#[test]
fn the_scalar_kernel_bounds_the_new_range_by_the_window_only_when_the_window_cuts_it() {
    let policy = NumericPolicy::bit_exact();
    let cached_only = "if (cached && relative < cached_lower) { continue; }";
    let both_ranges = "if (relative < cached_lower) { continue; }";
    let mut cells = 0_u32;
    for (new_rows, windowed) in [(5_u64, false), (512, false), (513, true), (600, true)] {
        let op = attention_op(9, 8, 256, 512, new_rows, -511);
        assert_eq!(
            cached_attention_form(&lowered(&op, policy, &EmitKnobs::default()), policy),
            Some(CachedAttentionForm::TwoRangeCachedBound),
            "new rows {new_rows}: bit_exact keeps the scalar form"
        );
        let kernel = emit(&op, policy).expect("the scalar kernel emits");
        assert_eq!(
            kernel.source.contains(both_ranges),
            windowed,
            "new rows {new_rows}: the new range is bounded by the window exactly when the window cuts it"
        );
        assert_eq!(
            kernel.source.contains(cached_only),
            !windowed,
            "new rows {new_rows}"
        );
        cells += 1;
    }
    assert_eq!(cells, 4);
}
