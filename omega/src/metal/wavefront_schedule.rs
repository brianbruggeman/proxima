//! Metal's wavefront inputs: the chain bits that pin ops sharing Metal state to program order,
//! and the arena-cap predicate over the shared bind pass's reorder
//! (`proxima_tensor::bind::wavefront_schedule`).

use super::*;

/// Chain bit: ops sharing the plan-level attention scratch buffer keep program order.
pub(super) const CHAIN_ATTENTION_SCRATCH: u32 = 1 << 0;
/// Chain bit: ops touching a caller-placed (KV cache) buffer keep program order.
pub(super) const CHAIN_PLACED_BUFFER: u32 = 1 << 1;

/// Per-op chain bitmask. An op with a scratch length shares (conservatively, whatever the plan's
/// later row schedule says) the attention scratch; when any input is caller-placed, every op that
/// reads a placed input or writes a requested output may alias the placed buffer.
pub(super) fn chain_keys(
    resolved: &[BoundOp],
    numeric_policy: NumericPolicy,
    placed_input_nodes: &[NodeId],
    effective_outputs: &[NodeId],
) -> Vec<u32> {
    resolved
        .iter()
        .map(|bound| {
            let mut mask = 0;
            let schedule = crate::msl::AttentionRowSchedule::legacy();
            if cached_attention_scratch_len_with_schedule(bound, numeric_policy, schedule).is_some()
            {
                mask |= CHAIN_ATTENTION_SCRATCH;
            }
            if !placed_input_nodes.is_empty() {
                let mut touches_placed = effective_outputs.contains(&bound.node);
                op_read_nodes(bound, |read| {
                    touches_placed |= placed_input_nodes.contains(&read);
                });
                if touches_placed {
                    mask |= CHAIN_PLACED_BUFFER;
                }
            }
            mask
        })
        .collect()
}

/// True when the arena peak of the reordered plan does not exceed `cap_bytes`.
#[must_use]
pub(super) fn arena_admits_reorder(
    reordered: &[BoundOp],
    level_starts: &[u32],
    effective_outputs: &[NodeId],
    cap_bytes: usize,
) -> bool {
    let peak_bytes = reordered_peak_bytes(reordered, effective_outputs, level_starts);
    if let Some(peak_bytes) = peak_bytes.filter(|peak| *peak > cap_bytes) {
        debug!(
            peak_bytes = peak_bytes as u64,
            cap_bytes = cap_bytes as u64,
            levels = level_starts.len() as u64,
            "wavefront reorder declined, program order stands: arena peak over transient cap"
        );
        return false;
    }
    true
}

#[cfg(feature = "metal-plan-stable-buffers")]
fn reordered_peak_bytes(
    reordered: &[BoundOp],
    effective_outputs: &[NodeId],
    level_starts: &[u32],
) -> Option<usize> {
    let outputs: BTreeSet<NodeId> = effective_outputs.iter().copied().collect();
    let retires =
        defer_retires_to_level_end(node_retirement(reordered, effective_outputs), level_starts);
    let found = arena_allocations(
        reordered,
        &retires,
        &outputs,
        &BTreeSet::new(),
        |_| false,
        |_| None,
    );
    Some(peak_live_bytes(&found.allocations, &found.releases))
}

#[cfg(not(feature = "metal-plan-stable-buffers"))]
fn reordered_peak_bytes(_: &[BoundOp], _: &[NodeId], _: &[u32]) -> Option<usize> {
    None
}

#[cfg(test)]
mod tests {
    use proxima_tensor::bind::{wavefront_levels, wavefront_order};

    use super::*;

    /// Producer positions (window positions 56..75 as 0..19) from the design's section 4 edge list.
    const WINDOW_PREDS: [&[u32]; 20] = [
        &[],
        &[0],
        &[0],
        &[0],
        &[3],
        &[4],
        &[2],
        &[6],
        &[7, 5, 1],
        &[8],
        &[9],
        &[10],
        &[11],
        &[10, 12],
        &[13],
        &[14],
        &[10],
        &[16],
        &[17],
        &[15, 18],
    ];

    fn csr(preds: &[&[u32]]) -> (Vec<u32>, Vec<u32>) {
        let mut offsets = vec![0];
        let mut targets = Vec::new();
        for each in preds {
            targets.extend_from_slice(each);
            offsets.push(targets.len() as u32);
        }
        (offsets, targets)
    }

    fn barriers(order: &[u32], preds: &[&[u32]]) -> usize {
        use super::super::execute_and_hazards::{HazardTracker, hazard_step};
        const INCOMING: usize = 1000;
        let mut tracker = HazardTracker::<usize>::new();
        tracker.record(&[], [INCOMING]);
        let mut fired = 0;
        for index in order {
            let mut inputs: Vec<usize> = preds[*index as usize]
                .iter()
                .map(|pred| *pred as usize)
                .collect();
            if *index == 0 {
                inputs.push(INCOMING);
            }
            fired += usize::from(hazard_step(&mut tracker, &inputs, &[*index as usize]));
        }
        fired
    }

    #[test]
    fn wavefront_levels_match_step31_attention_moe_window() {
        let (offsets, targets) = csr(&WINDOW_PREDS);

        let levels = wavefront_levels(&offsets, &targets);
        let (order, level_starts) = wavefront_order(&levels);

        assert_eq!(
            levels,
            [
                0, 1, 1, 1, 2, 3, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 7, 8, 9, 12
            ]
        );
        assert_eq!(level_starts.len(), 13);
        let identity: Vec<u32> = (0..20).collect();
        assert_eq!(barriers(&identity, &WINDOW_PREDS), 16);
        assert_eq!(barriers(&order, &WINDOW_PREDS), 13);
    }
}

#[cfg(test)]
mod real_fixture_tests {
    use proxima_tensor::bind::{dependency_csr, wavefront_levels};

    use super::*;
    use proxima_tensor::{
        CachedAttentionArithmetic, Extent, IndexMap, Keep, Layout, Reduce, ReduceInit, ScalarOp,
        append, projection,
    };

    /// flint-shaped cached attention reading nodes 0..9 and writing `node`.
    fn attention(node: u32) -> BoundOp {
        let operands = (0..9)
            .map(|index| {
                (
                    NodeId(index),
                    Layout {
                        base: 0,
                        strides: vec![1].into(),
                    },
                    None,
                    None,
                )
            })
            .collect();
        let unlowered = BoundOp::new(
            NodeId(node),
            DType::FLOAT32,
            vec![49, 1, 8, 256],
            BoundOpKind::CachedAttention {
                operands,
                query_rows: 49,
                cached_key_rows: 512,
                new_key_rows: 49,
                kv_heads: 1,
                query_groups: 8,
                head_dim: 256,
                rotary_dim: 256,
                scale: 1.0,
                cached_lower_inclusive: -511,
                new_upper_inclusive: 0,
                arithmetic: CachedAttentionArithmetic::OnlineF32,
                attention_sink: false,
                planes: proxima_tensor::bind::ScorePlanes::Paired,
            },
        );
        crate::msl::lowered(
            &unlowered,
            NumericPolicy::default(),
            &crate::EmitKnobs::default(),
        )
    }

    /// The program the hazard tests use: `y`, a second reader of `y`, and a reduce with `y` in its
    /// epilogue; returns the program and its two requested outputs plus the placed leaf.
    fn program() -> (Vec<Op>, Vec<NodeId>, NodeId) {
        let mut program = Vec::new();
        let identity = || IndexMap::Affine(projection(1, &[0]));
        let raw = append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: vec![Extent::Static(4)],
                name: None,
            },
        );
        let y = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Identity,
                operands: vec![(raw, identity())],
                name: None,
            },
        );
        let weights = append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: vec![Extent::Static(8), Extent::Static(4)],
                name: None,
            },
        );
        let reduced = append(
            &mut program,
            Op::Reduce(Reduce {
                dtype: DType::FLOAT32,
                body: ScalarOp::Add,
                init: ReduceInit::Zero,
                operand: weights,
                in_map: IndexMap::Affine(projection(2, &[0, 1])),
                out_map: IndexMap::Affine(projection(2, &[1])),
                keep: Keep::Reduce,
                name: None,
            }),
        );
        let consumer = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Add,
                operands: vec![(reduced, identity()), (y, identity())],
                name: None,
            },
        );
        let extra = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Negate,
                operands: vec![(y, identity())],
                name: None,
            },
        );
        (program, vec![consumer, extra], raw)
    }

    fn planned(
        block_count: usize,
        requested: Option<&[NodeId]>,
        wavefront: bool,
        placed: &[NodeId],
    ) -> Result<Plan, MetalError> {
        let (program, outputs, _) = program();
        let raw = [0.5f32; 4];
        let weights = [0.25f32; 32];
        let blocks = [
            QuantizedBlock::Float32(&raw),
            QuantizedBlock::Float32(&weights),
        ];
        plan_with_placed_inputs(
            &program,
            &[],
            &blocks[..block_count],
            requested.unwrap_or(&outputs),
            (NumericPolicy::default(), None),
            (placed, (true, wavefront)),
            crate::backend::Submission::default(),
        )
    }

    fn prepared(wavefront: bool, placed: &[NodeId]) -> Prepared {
        planned(2, None, wavefront, placed)
            .expect("the real fixture program prepares")
            .prepared
    }

    #[test]
    fn the_entry_sequence_plans_the_ops_the_old_driver_first_sequence_ran() {
        let (program, outputs, _) = program();
        let facts = executes();
        let policy = crate::bind_plan::binding_policy(NumericPolicy::default(), &facts);
        let shapes = infer(&program, &[]).expect("the real fixture infers");
        let formats = LeafFormats::none();
        let config = crate::bind_plan::BindConfig::new(policy, true, &formats);
        let bound = crate::bind_plan::bind_plan(&program, &shapes, &outputs, &config, &facts)
            .expect("the incumbent bind succeeds");
        let mut old = prune_dead(bound.resolved, &outputs);
        promote_output_placed_nodes(&mut old, &outputs);
        #[cfg(feature = "twin-elementwise-fusion")]
        let mut old = fuse_twin_elementwise(old, &program);
        coalesce_reduce_dims(&mut old);
        crate::lowering::lower(&mut old, policy, &facts);

        let planned = prepared(false, &[]);

        assert!(!old.is_empty());
        assert_eq!(planned.resolved, old);
    }

    #[test]
    fn a_missing_block_still_plans_as_input_count_mismatch() {
        let refusal = planned(1, None, false, &[])
            .err()
            .expect("one block against two inputs must not plan");

        assert!(matches!(
            refusal,
            MetalError::Tensor(TensorError::InputCountMismatch {
                expected: 2,
                found: 1
            })
        ));
    }

    #[test]
    fn an_output_past_the_program_still_plans_as_unknown_output() {
        let past_the_end = NodeId(u32::MAX);

        let refusal = planned(2, Some(&[past_the_end]), false, &[])
            .err()
            .expect("an output the program does not have must not plan");

        assert!(matches!(
            refusal,
            MetalError::Tensor(TensorError::UnknownOutput(node)) if node == past_the_end
        ));
    }

    #[test]
    fn flag_off_plan_equals_the_default_prepare_path_in_program_order() {
        let (program, outputs, _) = program();
        let raw = [0.5f32; 4];
        let weights = [0.25f32; 32];
        let blocks = [
            QuantizedBlock::Float32(&raw),
            QuantizedBlock::Float32(&weights),
        ];
        let pre_wavefront = plan(&program, &[], &blocks, &outputs, NumericPolicy::default())
            .expect("the default path prepares")
            .prepared;

        let off = prepared(false, &[]);

        assert!(!off.resolved.is_empty());
        assert_eq!(off.resolved, pre_wavefront.resolved);
        assert_eq!(off.retires, pre_wavefront.retires);
        assert!(off.level_starts.is_empty());
    }

    #[test]
    fn the_scheduled_plan_option_reaches_prepare_and_off_leaves_no_levels() {
        let (program, outputs, _) = program();
        let raw = [0.5f32; 4];
        let weights = [0.25f32; 32];
        let blocks = [
            QuantizedBlock::Float32(&raw),
            QuantizedBlock::Float32(&weights),
        ];
        let plan = |wavefront: bool| {
            plan_with_placed_inputs(
                &program,
                &[],
                &blocks,
                &outputs,
                (NumericPolicy::default(), None),
                (&[], (true, wavefront)),
                crate::backend::Submission::default(),
            )
            .expect("the real fixture plans")
        };

        let on = plan(true);
        let off = plan(false);

        assert!(!on.prepared.level_starts.is_empty());
        assert!(off.prepared.level_starts.is_empty());
    }

    #[test]
    fn flag_on_is_a_permutation_of_the_flag_off_plan_with_level_starts() {
        let off = prepared(false, &[]);

        let on = prepared(true, &[]);

        assert!(!on.level_starts.is_empty());
        assert_eq!(on.resolved.len(), off.resolved.len());
        assert!(off.resolved.iter().all(|bound| on.resolved.contains(bound)));
        assert_eq!(on.level_starts[0], 0);
    }

    #[test]
    fn placed_input_chain_keeps_program_order_of_every_op_touching_it() {
        let (_, _, raw) = program();
        let off = prepared(false, &[raw]);

        let on = prepared(true, &[raw]);

        let off_nodes: Vec<NodeId> = off.resolved.iter().map(|bound| bound.node).collect();
        let on_nodes: Vec<NodeId> = on.resolved.iter().map(|bound| bound.node).collect();
        let chained = |nodes: &[NodeId]| -> Vec<NodeId> {
            nodes
                .iter()
                .copied()
                .filter(|node| {
                    let bound = off.resolved.iter().find(|each| each.node == *node);
                    bound.is_some_and(|bound| {
                        off.effective_outputs.contains(node) || {
                            let mut reads_placed = false;
                            op_read_nodes(bound, |read| reads_placed |= read == raw);
                            reads_placed
                        }
                    })
                })
                .collect()
        };
        assert!(chained(&off_nodes).len() >= 2);
        assert_eq!(chained(&on_nodes), chained(&off_nodes));
    }

    #[test]
    fn attention_ops_sharing_a_scratch_never_share_a_level() {
        let resolved = vec![attention(20), attention(21)];
        let policy = NumericPolicy::default();

        let chains = chain_keys(&resolved, policy, &[], &[]);
        let chained = wavefront_levels_for(&resolved, &chains);
        let unchained = wavefront_levels_for(&resolved, &[0, 0]);

        assert_eq!(chains, [CHAIN_ATTENTION_SCRATCH, CHAIN_ATTENTION_SCRATCH]);
        assert_eq!(chained, [0, 1]);
        assert_eq!(unchained, [0, 0]);
    }

    fn wavefront_levels_for(resolved: &[BoundOp], chains: &[u32]) -> Vec<u32> {
        let (offsets, targets) = dependency_csr(resolved, 32, chains);
        wavefront_levels(&offsets, &targets)
    }

    #[test]
    fn in_place_wavefront_restores_declined_cycles_and_matches_the_borrowed_plan() {
        let original = vec![attention(20), attention(21), attention(22), attention(23)];
        let chains = [u32::MAX, 1 << 31, 0, 0];
        let mut plan = original.clone();
        let base = plan.as_ptr();
        let expected = proxima_tensor::bind::wavefront_schedule(&original, &chains, 32, |_, _| true)
            .expect("unbounded schedule");
        assert_eq!(expected.1, [0, 3]);
        assert_eq!(expected.0[3].node, NodeId(21));
        for admit in [false, true] {
            let starts = BoundOp::schedule_wavefront_in_place(&mut plan, &chains, 32, |ops, levels| {
                assert_eq!(ops, expected.0);
                assert_eq!(levels, expected.1);
                admit
            });
            assert_eq!(starts.as_ref(), admit.then_some(&expected.1));
            assert_eq!(plan.as_ptr(), base);
            assert_eq!(&plan, if admit { &expected.0 } else { &original });
        }
    }

    #[test]
    fn arena_gate_declines_over_cap_and_accepts_under_it() {
        let resolved = vec![attention(20), attention(21)];
        let chains = [0, 0];

        let declined = arena_admits_reorder(&resolved, &[0], &[], 0);
        let accepted = proxima_tensor::bind::wavefront_schedule(&resolved, &chains, 32, |reordered, starts| {
            arena_admits_reorder(reordered, starts, &[], usize::MAX)
        });

        assert!(
            !declined,
            "a zero cap is below any peak, so program order stands"
        );
        let (reordered, level_starts) = accepted.expect("an unbounded cap admits the reorder");
        assert_eq!(reordered, resolved);
        assert_eq!(level_starts, [0]);
    }
}
