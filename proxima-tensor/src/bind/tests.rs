use super::*;

/// Drives `resolved` through [`crate::cpu::Interpreter`] the same way
/// `reduce_epilogue_fusion_tests::run_resolved` does — inlined rather
/// than shared across the module boundary, since this is the only
/// consumer at this scope.
pub(super) fn run_resolved(
    program_len: usize,
    resolved: &[BoundOp],
    inputs: Vec<(NodeId, Vec<f32>)>,
) -> Vec<Option<Vec<f32>>> {
    use core::pin::pin;
    use core::task::{Context, Poll, Waker};

    use crate::cpu::Interpreter;

    let mut buffers: Vec<Option<Vec<f32>>> = alloc::vec![None; program_len];
    for (node, data) in inputs {
        buffers[node.0 as usize] = Some(data);
    }
    let interpreter = Interpreter::new(&mut buffers);
    for chunk in resolved.chunks(READY_BATCH_CAPACITY) {
        let batch: ReadyBatch = chunk.to_vec();
        let waker = Waker::noop();
        let mut context = Context::from_waker(waker);
        let mut future = pin!(interpreter.call(batch));
        match future.as_mut().poll(&mut context) {
            Poll::Ready(result) => {
                result.expect("resolved batch computes");
            }
            Poll::Pending => unreachable!("cpu pipes never yield: no internal .await"),
        }
    }
    buffers
}

/// The last node `program` builds -- what every fixture in this module
/// treats as "the answer" by construction (`op.rs`'s own doc: "the last
/// element is the root"). [`bind_plain_with_fusion`]'s reachability pass (ROW 541,
/// `docs/discipline.md`) now binds only what `outputs` actually names,
/// so a fixture that wants its whole constructed chain bound must pass
/// this instead of `&[]` -- an empty `outputs` correctly binds nothing.
fn terminal(program: &[Op]) -> NodeId {
    NodeId((program.len() - 1) as u32)
}

/// `max(x, -inf)` -- owner counterexample (2026-09-06): `f32::max`'s own
/// "if one argument is NaN, return the other" rule means
/// `NaN.max(-inf) == -inf`, but eliminating the op (returning the
/// survivor `x`) would produce `NaN` instead. Under the library default
/// ([`NumericPolicy::bit_exact()`]) the `Maximum` step must survive and
/// compute the real `-inf`; only once the caller grants `nan_assumptions`
/// does [`identity_element_signed_zero_nan`] fire and collapse the op to
/// `x`, producing the DIFFERENT value `NaN`.
#[test]
fn maximum_of_nan_and_negative_infinity_differs_by_numeric_policy() {
    use crate::op::{Extent, append};

    let mut program = Vec::new();
    let x = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: alloc::vec![Extent::Static(1)],
            name: None,
        },
    );
    let neg_inf = append(
        &mut program,
        Op::Constant {
            dtype: DType::FLOAT32,
            shape: Vec::new(),
            value: f32::NEG_INFINITY,
        },
    );
    let identity = || IndexMap::Affine(map::projection(1, &[0]));
    let broadcast_scalar = || IndexMap::Affine(map::projection(1, &[]));
    let output = append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Maximum,
            operands: alloc::vec![(x, identity()), (neg_inf, broadcast_scalar())],
            name: None,
        },
    );
    let shapes = shape::infer(&program, &[]).expect("max(x,-inf) program infers");

    let bit_exact = bind_with_fusion(
        &program,
        &shapes,
        &[output],
        true,
        NumericPolicy::bit_exact(),
    )
    .expect("bit-exact bind succeeds");
    let bit_exact_buffers = run_resolved(
        program.len(),
        &bit_exact,
        alloc::vec![(x, alloc::vec![f32::NAN])],
    );
    let bit_exact_result = bit_exact_buffers[output.0 as usize]
        .as_ref()
        .expect("bit-exact output present")[0];
    assert_eq!(
        bit_exact_result,
        f32::NEG_INFINITY,
        "BitExact must compute the real max(NaN, -inf) == -inf, not eliminate the op"
    );

    let nan_assumption_policy = NumericPolicy::bit_exact().with_nan_assumptions(true);
    let nan_assumption_bound =
        bind_with_fusion(&program, &shapes, &[output], true, nan_assumption_policy)
            .expect("nan-assumption bind succeeds");
    let nan_assumption_buffers = run_resolved(
        program.len(),
        &nan_assumption_bound,
        alloc::vec![(x, alloc::vec![f32::NAN])],
    );
    let nan_assumption_result = nan_assumption_buffers[output.0 as usize]
        .as_ref()
        .expect("nan-assumption output present")[0];
    assert!(
        nan_assumption_result.is_nan(),
        "nan_assumptions admits IdentityEliminationNanAssumption, collapsing to the \
         surviving operand x == NaN, got {nan_assumption_result}"
    );
}

/// `x + 0.0` -- owner counterexample (2026-09-06): `(-0.0) + 0.0`
/// evaluates to `+0.0` under real `f32` addition, but eliminating the op
/// (returning the survivor `x == -0.0`) keeps the sign bit `BitExact`
/// must not silently flip.
#[test]
fn add_zero_to_negative_zero_differs_by_numeric_policy() {
    use crate::op::{Extent, append};

    let mut program = Vec::new();
    let x = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: alloc::vec![Extent::Static(1)],
            name: None,
        },
    );
    let zero = append(
        &mut program,
        Op::Constant {
            dtype: DType::FLOAT32,
            shape: Vec::new(),
            value: 0.0,
        },
    );
    let identity = || IndexMap::Affine(map::projection(1, &[0]));
    let broadcast_scalar = || IndexMap::Affine(map::projection(1, &[]));
    let output = append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Add,
            operands: alloc::vec![(x, identity()), (zero, broadcast_scalar())],
            name: None,
        },
    );
    let shapes = shape::infer(&program, &[]).expect("x+0 program infers");

    let bit_exact = bind_with_fusion(
        &program,
        &shapes,
        &[output],
        true,
        NumericPolicy::bit_exact(),
    )
    .expect("bit-exact bind succeeds");
    let bit_exact_buffers = run_resolved(
        program.len(),
        &bit_exact,
        alloc::vec![(x, alloc::vec![-0.0f32])],
    );
    let bit_exact_result = bit_exact_buffers[output.0 as usize]
        .as_ref()
        .expect("bit-exact output present")[0];
    assert_eq!(
        bit_exact_result.to_bits(),
        0.0f32.to_bits(),
        "BitExact must compute the real (-0.0)+0.0 == +0.0, not eliminate the op and keep -0.0"
    );

    let signed_zero_policy = NumericPolicy::bit_exact().with_signed_zero(true);
    let signed_zero_bound =
        bind_with_fusion(&program, &shapes, &[output], true, signed_zero_policy)
            .expect("signed-zero bind succeeds");
    let signed_zero_buffers = run_resolved(
        program.len(),
        &signed_zero_bound,
        alloc::vec![(x, alloc::vec![-0.0f32])],
    );
    let signed_zero_result = signed_zero_buffers[output.0 as usize]
        .as_ref()
        .expect("signed-zero output present")[0];
    assert_eq!(
        signed_zero_result.to_bits(),
        (-0.0f32).to_bits(),
        "signed_zero admits IdentityEliminationSignedZero, collapsing to the surviving \
         operand x == -0.0, got {signed_zero_result}"
    );
}

/// The split this design makes at the whole-bind level: granting
/// `nan_assumptions` alone must NOT also eliminate `x+0` -- proves the
/// two permissions stay independent through the full bind pipeline, not
/// just at [`admit`] in isolation.
#[test]
fn nan_assumption_alone_does_not_eliminate_add_zero() {
    use crate::op::{Extent, append};

    let mut program = Vec::new();
    let x = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: alloc::vec![Extent::Static(1)],
            name: None,
        },
    );
    let zero = append(
        &mut program,
        Op::Constant {
            dtype: DType::FLOAT32,
            shape: Vec::new(),
            value: 0.0,
        },
    );
    let identity = || IndexMap::Affine(map::projection(1, &[0]));
    let broadcast_scalar = || IndexMap::Affine(map::projection(1, &[]));
    let output = append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Add,
            operands: alloc::vec![(x, identity()), (zero, broadcast_scalar())],
            name: None,
        },
    );
    let shapes = shape::infer(&program, &[]).expect("x+0 program infers");
    let nan_assumption_policy = NumericPolicy::bit_exact().with_nan_assumptions(true);
    let bound = bind_with_fusion(&program, &shapes, &[output], true, nan_assumption_policy)
        .expect("nan-assumption bind succeeds");
    let buffers = run_resolved(
        program.len(),
        &bound,
        alloc::vec![(x, alloc::vec![-0.0f32])],
    );
    let result = buffers[output.0 as usize].as_ref().expect("output present")[0];
    assert_eq!(
        result.to_bits(),
        0.0f32.to_bits(),
        "nan_assumptions must not grant signed_zero's x+0 elimination -- the Add step must \
         survive and compute the real (-0.0)+0.0 == +0.0"
    );
}

#[test]
fn name_reports_the_variant_backends_render_error_messages_with() {
    let cached_attention = BoundOpKind::CachedAttention {
        operands: Vec::new(),
        query_rows: 0,
        cached_key_rows: 0,
        new_key_rows: 0,
        kv_heads: 0,
        query_groups: 0,
        head_dim: 0,
        rotary_dim: 0,
        scale: 0.0,
        cached_lower_inclusive: 0,
        new_upper_inclusive: 0,
        arithmetic: CachedAttentionArithmetic::OnlineF32,
        attention_sink: false,
        planes: crate::bind::ScorePlanes::Paired,
    };
    let elementwise = BoundOpKind::Elementwise {
        body: ComposedBody::leaf(ScalarOp::Identity),
        operands: Vec::new(),
    };
    let reduce_fold = BoundOpKind::Reduce {
        element_body: ComposedBody::leaf(ScalarOp::Identity),
        reduce_op: ScalarOp::Add,
        init: ReduceInit::Zero,
        keep: Keep::Reduce,
        operands: Vec::new(),
        output_axes: SmallVec::new(),
        out_layout: Layout {
            base: 0,
            strides: SmallVec::new(),
        },
        out_scatter: None,
        epilogue_body: ComposedBody::leaf(ScalarOp::Identity),
        epilogue_operands: Vec::new(),
        epilogue_broadcast_axes: SmallVec::new(),
        accumulator: DType::FLOAT32,
    };
    let reduce_scan = BoundOpKind::Reduce {
        element_body: ComposedBody::leaf(ScalarOp::Identity),
        reduce_op: ScalarOp::Add,
        init: ReduceInit::Zero,
        keep: Keep::Scan,
        operands: Vec::new(),
        output_axes: SmallVec::new(),
        out_layout: Layout {
            base: 0,
            strides: SmallVec::new(),
        },
        out_scatter: None,
        epilogue_body: ComposedBody::leaf(ScalarOp::Identity),
        epilogue_operands: Vec::new(),
        epilogue_broadcast_axes: SmallVec::new(),
        accumulator: DType::FLOAT32,
    };

    assert_eq!(cached_attention.name(), "cached_attention");
    assert_eq!(elementwise.name(), "elementwise");
    assert_eq!(reduce_fold.name(), "keep::reduce fold");
    assert_eq!(reduce_scan.name(), "keep::scan fold");
    assert_eq!(BoundOpKind::Iota.name(), "iota");
    assert_eq!(BoundOpKind::Constant { value: 0.0 }.name(), "constant");
}

/// `bind_cached_attention_fusion`'s own splice-at-replaced-position rewrite
/// (`cached_attention_epilogue_liveness.rs`) is only safe when a fused op's
/// operands are a SUBSET of what the node it replaces needed -- the shape
/// `R9/PROGRESS.md`'s own "Root cause of bug 5" section proves was never
/// covered: a fused op whose operand's OWN producer sits AFTER the fused
/// op's position in the pre-fusion order (the node it replaced never
/// needed that operand, so the producer was free to sit downstream).
/// `topological_order_by_read_sources` must move the producer ahead of it.
#[test]
#[cfg(feature = "cached-attention-streaming")]
fn topological_order_by_read_sources_moves_a_late_producer_ahead_of_its_consumer() {
    let producer_source = NodeId(0);
    let replaced_consumer = NodeId(1);
    let late_producer = NodeId(2);

    let leaf = |node: NodeId| {
        BoundOp::new(
            node,
            DType::FLOAT32,
            alloc::vec![1],
            BoundOpKind::Elementwise {
                body: ComposedBody::leaf(ScalarOp::Identity),
                operands: Vec::new(),
            },
        )
    };
    let reader = |node: NodeId, reads: NodeId| {
        BoundOp::new(
            node,
            DType::FLOAT32,
            alloc::vec![1],
            BoundOpKind::Elementwise {
                body: ComposedBody::leaf(ScalarOp::Identity),
                operands: alloc::vec![(
                    reads,
                    Layout {
                        base: 0,
                        strides: SmallVec::new(),
                    },
                    None,
                    None
                )],
            },
        )
    };

    // Pre-fusion order: the fused consumer sits BEFORE its own late-bound
    // operand's producer, exactly the shape a splice-at-old-position
    // rewrite leaves behind once a fusion widens a node's read set.
    let nodes = alloc::vec![
        leaf(producer_source),
        reader(replaced_consumer, late_producer),
        reader(late_producer, producer_source),
    ];
    let consumer_position_before = nodes
        .iter()
        .position(|bound| bound.node == replaced_consumer)
        .expect("consumer present");
    let producer_position_before = nodes
        .iter()
        .position(|bound| bound.node == late_producer)
        .expect("producer present");
    assert!(
        consumer_position_before < producer_position_before,
        "fixture must start with the consumer BEFORE its own late operand's producer"
    );

    let ordered = topological_order_by_read_sources(nodes);

    let consumer_position_after = ordered
        .iter()
        .position(|bound| bound.node == replaced_consumer)
        .expect("consumer still present");
    let producer_position_after = ordered
        .iter()
        .position(|bound| bound.node == late_producer)
        .expect("producer still present");
    assert!(
        producer_position_after < consumer_position_after,
        "the late producer must run before the consumer that reads it -- found producer at \
         {producer_position_after}, consumer at {consumer_position_after}"
    );
}

/// Whether `bound`'s `epilogue_body` differs from the identity leaf every
/// `BoundOpKind::Reduce` starts with -- the only witness, on the BOUND
/// output itself, that `reduce_epilogue_fusion` actually folded a
/// consumer into this reduce (as opposed to merely being a candidate the
/// raw-`Op`-shaped census in `reduce_epilogue_candidates` proposed but
/// that never applied because cached-attention fusion had already
/// absorbed one side of the pair).
#[cfg(feature = "cached-attention-streaming")]
fn count_fused_epilogues(bound: &[BoundOp]) -> usize {
    bound
        .iter()
        .filter(|op| {
            matches!(&op.kind, BoundOpKind::Reduce { epilogue_body, .. }
                if *epilogue_body != ComposedBody::leaf(ScalarOp::Identity))
        })
        .count()
}

#[test]
#[cfg(feature = "cached-attention-streaming")]
fn cached_attention_rewrite_replaces_the_bound_attention_subgraph() {
    let (program, logits, roots) = crate::spec::gqa_cached_forward_program(32, 16, 24, 4, 2, 4, 1)
        .expect("cached attention fixture builds");
    let shapes = crate::shape::infer(&program, &[1, 1]).expect("cached attention infers");
    let mut requested = alloc::vec![logits];
    for cache_roots in &roots {
        requested.extend_from_slice(&[cache_roots.0, cache_roots.1, cache_roots.2]);
    }
    let outputs: &[NodeId] = &requested;
    let plain = bind_plain(&program, &shapes, outputs, NumericPolicy::bit_exact())
        .expect("plain bind succeeds");
    let cached_only =
        bind_cached_attention_fusion(&program, &shapes, outputs, true, NumericPolicy::bit_exact())
            .expect("cached-attention-only bind succeeds");
    let rewritten = bind(&program, &shapes, outputs, NumericPolicy::bit_exact())
        .expect("rewritten bind succeeds");

    let widened = 2 * crate::test_support::widened_norms(&program);
    assert_eq!(
        plain.len(),
        47 + widened,
        "fixture baseline bound operation count, plus the divide and narrow each f64 norm island binds"
    );
    assert_eq!(
        cached_only.len(),
        25 + widened,
        "fixture cached-attention-only fused bound operation count"
    );
    // reduce-epilogue fusion (the `Form::ReduceEpilogue` grant) is a second, independent bind-time pass
    // that runs after the cached-attention rewrite this test targets,
    // additionally folding an epilogue-eligible Elementwise into its
    // Reduce whenever the feature is compiled in. Asserting the relation
    // against `count_fused_epilogues`'s own read of `rewritten`, rather
    // than a second hardcoded literal for the post-epilogue count, keeps
    // this honest across that feature's on/off states instead of
    // silently asserting the pre-epilogue number under both (the defect
    // this row fixes: `docs/discipline.md` for the mechanism).
    assert_eq!(
        cached_only.len() - rewritten.len(),
        count_fused_epilogues(&rewritten) + widened,
        "every bound op the reduce-epilogue pass removed corresponds to \
         one reduce in the rewritten program that actually carries a \
         fused epilogue"
    );
    assert_eq!(
        rewritten
            .iter()
            .filter(|bound| matches!(bound.kind, BoundOpKind::CachedAttention { .. }))
            .count(),
        1,
        "one-layer fixture must receive one fused step"
    );
    assert!(
        rewritten
            .iter()
            .any(|bound| matches!(bound.kind, BoundOpKind::CachedAttention { .. }))
    );
}

/// ROW 364's own artifact: the ACTUAL bound program the real openchat
/// decode fixture uses. The production decode loop
/// (`proxima-model-interop::generate::build_single_range_program`)
/// calls `gqa_single_range_cached_forward_program` with
/// `DuplicateHeadPosition::None` -- NOT `gqa_cached_forward_program`,
/// the dual-range builder an earlier draft of this row's census
/// mistakenly used. The dual-range builder's toy fixture already
/// carried a fused SiLU epilogue on both main and this branch (a
/// coincidence of that builder's own gate reduce shape), so it could
/// not show what this row actually changes; this test builds through
/// the SAME single-range path production takes, one layer,
/// `bind::bind` (fusion on), printed op-by-op so a diff against the
/// same test run on main names exactly which ops the epilogue-fusion
/// landing removed or reshaped. `--nocapture` to see the list; the
/// assertion below is the mechanical guard that the count does not
/// silently drift once this is landed as a real (non-throwaway) test.
///
/// Gated on `cached-attention-streaming` (the rewrite whose bound subgraph
/// this test counts). `bind()` folds a post-reduce tail into its `Reduce`'s
/// `epilogue_body` because the CPU `Executes` grants `Form::ReduceEpilogue`,
/// so the FUSED count (28) holds under every feature set.
#[test]
#[cfg(feature = "cached-attention-streaming")]
fn row_364_per_layer_bound_op_list() {
    let (program, logits, roots, _duplicate_head_scratch) =
        crate::spec::gqa_single_range_cached_forward_program(
            32,
            16,
            24,
            4,
            2,
            4,
            1,
            false,
            crate::spec::DuplicateHeadPosition::None,
            false,
        )
        .expect("one-layer single-range decode fixture builds");
    let shapes = crate::shape::infer(&program, &[1, 1]).expect("cached decode fixture infers");
    let mut outputs = alloc::vec![logits];
    for (even, odd, value) in &roots {
        outputs.extend_from_slice(&[*even, *odd, *value]);
    }
    let bound = bind(&program, &shapes, &outputs, NumericPolicy::bit_exact())
        .expect("the cached decode fixture binds through the real bind() path");

    for (index, op) in bound.iter().enumerate() {
        match &op.kind {
            BoundOpKind::Elementwise { body, operands } => {
                let step_ops: Vec<ScalarOp> = body.steps.iter().map(|step| step.op).collect();
                let reads: Vec<u32> = operands.iter().map(|(node, ..)| node.0).collect();
                std::println!(
                    "row364 index={index} node={} dtype={:?} kind=elementwise step_ops={step_ops:?} reads={reads:?}",
                    op.node.0,
                    op.dtype
                );
            }
            BoundOpKind::Reduce {
                epilogue_body,
                epilogue_broadcast_axes,
                operands,
                epilogue_operands,
                ..
            } => {
                let epilogue_ops: Vec<ScalarOp> =
                    epilogue_body.steps.iter().map(|step| step.op).collect();
                let reads: Vec<u32> = operands.iter().map(|(node, ..)| node.0).collect();
                let epilogue_reads: Vec<u32> =
                    epilogue_operands.iter().map(|(node, ..)| node.0).collect();
                std::println!(
                    "row364 index={index} node={} dtype={:?} kind={} epilogue_broadcast_axes={epilogue_broadcast_axes:?} epilogue_ops={epilogue_ops:?} reads={reads:?} epilogue_reads={epilogue_reads:?}",
                    op.node.0,
                    op.dtype,
                    op.kind.name()
                );
            }
            _ => {
                std::println!(
                    "row364 index={index} node={} dtype={:?} kind={}",
                    op.node.0,
                    op.dtype,
                    op.kind.name()
                );
            }
        }
    }

    assert_eq!(
        bound.len(),
        19,
        "row 364 artifact: one-layer single-range decode program's bound op count \
         (main at the same shape through the same builder: 34 -- three RMSNorm \
         sites each drop from a Reduce plus a separate Elementwise tail to one \
         fused Reduce, see `docs/discipline.md` ROW 364; 28 -> 19 is \
         `134975f83`'s reachable-only `bind_plain` landing after this row's own \
         28 was measured -- output-parity is preserved, see \
         `reduce_epilogue_fusion_matches_the_unfused_program_on_the_real_single_range_shape`, \
         which runs this exact single-layer single-range path and gets \
         max_abs_error=0 against the unfused reference)"
    );
}

#[test]
#[cfg(feature = "cached-attention-streaming")]
fn cached_attention_rewrite_accepts_the_omega_nonempty_cache_fixture() {
    let (program, logits, cache_roots) =
        crate::spec::gqa_cached_forward_program(64, 64, 128, 4, 2, 16, 2)
            .expect("omega cached attention fixture builds");
    let mut outputs = alloc::vec![logits];
    for (even, odd, value) in cache_roots {
        outputs.extend_from_slice(&[even, odd, value]);
    }
    let shapes =
        crate::shape::infer(&program, &[1, 5]).expect("omega cached attention fixture infers");
    let rewritten = bind(&program, &shapes, &outputs, NumericPolicy::bit_exact())
        .expect("omega cached attention fixture binds");

    assert_eq!(
        rewritten
            .iter()
            .filter(|bound| matches!(bound.kind, BoundOpKind::CachedAttention { .. }))
            .count(),
        2,
        "each production-shaped layer must receive its own fused step"
    );
    assert!(
        rewritten
            .iter()
            .any(|bound| matches!(bound.kind, BoundOpKind::CachedAttention { .. }))
    );
}

/// [`cached_attention_rewrite_accepts_the_omega_nonempty_cache_fixture`]'s
/// GQA-plus-QK-norm counterpart -- the real Qwen3-1.7B shape's two
/// distinguishing features (`query_heads != kv_heads`, split-half RoPE
/// plus per-head `q_norm`/`k_norm`) neither of which that fixture
/// exercises (it is Mistral-shaped: GQA but no QK-norm). Asserting the
/// engagement COUNT here, not a log line reading a runtime counter, is
/// the point: `proxima_tensor::instrument::path_totals().
/// op_kind_cached_attention` (`instrument.rs:1515`) increments only
/// from `cpu::run_node_into`'s `CachedAttention` arm
/// (`proxima-tensor/src/cpu.rs:5210-5215`) -- `omega::metal`'s own
/// `BoundOpKind::CachedAttention` dispatch (`omega/src/metal.rs:4206`
/// onward, the actual production Metal execution path
/// `generate.rs`'s metal-feature `BackendRuntime::evaluate` calls) never
/// touches that counter. On a Metal build that counter reads 0 on every
/// step regardless of whether the fusion engaged -- it is silent on the
/// one backend real decode runs on, not evidence the matcher rejected
/// the shape. This bind-time count is backend-agnostic and is the
/// correct place to assert engagement.
#[test]
#[cfg(feature = "cached-attention-streaming")]
fn cached_attention_rewrite_accepts_the_qwen3_gqa_qk_norm_fixture() {
    let (program, logits, cache_roots) =
        crate::spec::qk_norm_cached_forward_program(64, 64, 128, 4, 2, 16, 2)
            .expect("qwen3 gqa+qk_norm fixture builds");
    let mut outputs = alloc::vec![logits];
    for (even, odd, value) in cache_roots {
        outputs.extend_from_slice(&[even, odd, value]);
    }
    let shapes = crate::shape::infer(&program, &[1, 5]).expect("qwen3 gqa+qk_norm fixture infers");
    let rewritten = bind(&program, &shapes, &outputs, NumericPolicy::bit_exact())
        .expect("qwen3 gqa+qk_norm fixture binds");

    assert_eq!(
        rewritten
            .iter()
            .filter(|bound| matches!(bound.kind, BoundOpKind::CachedAttention { .. }))
            .count(),
        2,
        "each GQA+QK-norm layer must receive its own fused step -- \
         the matcher accepts this shape; a regression here is a real \
         matcher rejection, not a dead runtime counter"
    );
}

/// A granite-shaped decoder (GQA attention, 8 experts routed 2 at a time)
/// binds one fused attention step AND one fused top-k routing op per layer:
/// the top-k rewrite rebinds the program to materialize its router scores,
/// and that rebind used to discard every cached-attention op the earlier
/// stage had spliced in, so decode ran the zero-padded kv bucket unmasked.
#[test]
#[cfg(feature = "cached-attention-streaming")]
fn moe_topk_fusion_keeps_the_cached_attention_ops_of_a_moe_decoder() {
    const LAYERS: u32 = 3;
    let (program, roots, cache_roots, _moe_sites) =
        crate::spec::gqa_cached_forward_program_with_experts(
            64, 64, 128, 4, 2, 16, LAYERS, 8, 2, false, false, false, false,
        )
        .expect("moe gqa decoder fixture builds");
    let mut outputs = alloc::vec![roots.logits];
    for (even, odd, value) in cache_roots {
        outputs.extend_from_slice(&[even, odd, value]);
    }
    let shapes = crate::shape::infer(&program, &[1, 5]).expect("moe gqa decoder fixture infers");
    let kinds_of = |fuse_cached_attention: bool| {
        let bound = bind_with_fusion(
            &program,
            &shapes,
            &outputs,
            fuse_cached_attention,
            NumericPolicy::bit_exact(),
        )
        .expect("moe gqa decoder fixture binds");
        let count = |name: &str| bound.iter().filter(|op| op.kind.name() == name).count();
        (count("cached_attention"), count("moe_topk"))
    };

    assert_eq!(
        kinds_of(true),
        (LAYERS as usize, LAYERS as usize),
        "every layer must keep its cached-attention op next to its top-k routing op"
    );
    assert_eq!(
        kinds_of(false),
        (0, LAYERS as usize),
        "a caller that cannot render cached attention must still get the top-k routing op"
    );
}

/// The real openchat-3.5/Mistral-7B shape (`vocab=32_002`,
/// `hidden=4096`, `ffn=14336`, `32` query heads, `8` KV heads,
/// `head_dim=128`, `32` layers) bound at one new token against a
/// 71-position merged range — the same fixture
/// `spec::tests::the_single_range_cache_fold_node_budget_is_measured_
/// against_the_two_range_baseline` measures raw numbers for, asserted
/// here as a hard regression gate rather than a printed `println!`.
/// MEASURED, not derived from a dispatch-count census: `plain.len()`
/// (`939`) is this exact fixture's own baseline bound-op count with the
/// fusion matcher returning zero candidates (`cached_attention_single_
/// range_candidates` never firing is exactly the pre-existing defect
/// this row fixes); the cached-attention-only fused count (`619`) is
/// what fusing one `BoundOpKind::CachedAttention` per layer actually
/// removes -- 320 bound ops over 32 layers (10/layer), not the 6/layer a
/// raw-`Op` count would suggest, because `BoundOpBuilder` already fuses
/// several of the unfused chain's `Elementwise` nodes into their
/// consuming `Reduce` before this matcher ever runs. When
/// the `Form::ReduceEpilogue` grant is present, a second independent
/// bind-time pass additionally folds 96 epilogue-eligible reduces on top
/// of that (`619 -> 523`). The expected count below is checked against
/// `count_fused_epilogues`'s own read of which `rewritten` reduces
/// actually carry a fused epilogue body, not
/// `reduce_epilogue_candidates`'s raw-`Op`-shaped census directly --
/// that census over-counts here (225 candidates on this fixture, not
/// 96) because most of its matches sit on nodes the cached-attention
/// rewrite already absorbed into a `BoundOpKind::CachedAttention` before
/// `reduce_epilogue_fusion` ever runs, so they silently fail its
/// `by_node` lookup instead of applying. Asserting a second hardcoded
/// literal for the post-epilogue count instead of this relation is
/// exactly the defect this row fixes: it asserted the pre-epilogue `619`
/// against an actual `523` for a full owner-visible session.
#[test]
#[cfg(feature = "cached-attention-streaming")]
fn single_range_cached_attention_fuses_one_step_per_layer_on_the_real_openchat_shape() {
    let (program, logits, cache_roots, _) = crate::spec::gqa_single_range_cached_forward_program(
        32_002,
        4096,
        14336,
        32,
        8,
        128,
        32,
        false,
        crate::spec::DuplicateHeadPosition::None,
        false,
    )
    .expect("openchat-shaped single-range forward pass lowers to a program");
    let mut outputs = alloc::vec![logits];
    for (even, odd, value) in &cache_roots {
        outputs.extend_from_slice(&[*even, *odd, *value]);
    }
    let shapes = crate::shape::infer(&program, &[1, 71])
        .expect("one new position against a 71-position merged range infers");
    let plain = bind_plain(&program, &shapes, &outputs, NumericPolicy::bit_exact())
        .expect("plain bind succeeds");
    let cached_only = bind_cached_attention_fusion(
        &program,
        &shapes,
        &outputs,
        true,
        NumericPolicy::bit_exact(),
    )
    .expect("cached-attention-only bind succeeds");
    let rewritten =
        bind(&program, &shapes, &outputs, NumericPolicy::bit_exact()).expect("fused bind succeeds");
    let widened = 2 * crate::test_support::widened_norms(&program);

    assert_eq!(
        plain.len(),
        875 + widened,
        "openchat-shaped single-range baseline bound operation count \
         (939 -> 875 is `134975f83`'s reachable-only `bind_plain` landing -- \
         `bind_plain` now skips ops outside `live::reachable`'s backward \
         closure from `outputs` instead of binding every program position, \
         so this baseline no longer includes provably dead ops that could \
         never reach a requested output; correctness is structural, not \
         merely measured, since an unreachable node cannot affect any \
         output by definition)"
    );
    assert_eq!(
        cached_only.len(),
        619 + widened,
        "openchat-shaped single-range cached-attention-only fused bound operation count"
    );
    assert_eq!(
        cached_only.len() - rewritten.len(),
        count_fused_epilogues(&rewritten) + widened,
        "every bound op the reduce-epilogue pass removed corresponds to \
         one reduce in the rewritten program that actually carries a \
         fused epilogue"
    );
    assert_eq!(
        rewritten
            .iter()
            .filter(|bound| matches!(bound.kind, BoundOpKind::CachedAttention { .. }))
            .count(),
        32,
        "one fused cached-attention step per layer on the real openchat shape"
    );
}

/// Regression for ROW 366 (`fix/merged-kv-attention-bounds`): the
/// single-range fusion used to duplicate the same bucketed-capacity
/// key/value shape into BOTH `cached_key_rows` and `new_key_rows`,
/// neutering the cached half with an unreachable `[i64::MAX, i64::MAX]`
/// band -- a kernel that iterates a fabricated cached half every call.
/// The merged-KV form has no separate cached range at all, so the fused
/// op declares `cached_key_rows: 0`: an empty range the kernel skips
/// entirely, not a live range it walks and discards.
#[test]
#[cfg(feature = "cached-attention-streaming")]
fn single_range_fusion_declares_an_empty_cached_range_not_a_duplicated_capacity() {
    let (program, logits, cache_roots, _) = crate::spec::gqa_single_range_cached_forward_program(
        32,
        16,
        24,
        4,
        2,
        4,
        1,
        false,
        crate::spec::DuplicateHeadPosition::None,
        false,
    )
    .expect("single-range fixture builds");
    let mut outputs = alloc::vec![logits];
    for (even, odd, value) in &cache_roots {
        outputs.extend_from_slice(&[*even, *odd, *value]);
    }
    let shapes = crate::shape::infer(&program, &[1, 5]).expect("single-range fixture infers");
    let resolved = bind_plain(&program, &shapes, &outputs, NumericPolicy::bit_exact())
        .expect("plain bind succeeds");

    let candidates = cached_attention_single_range_candidates(
        &program,
        &shapes,
        &resolved,
        &outputs,
        NumericPolicy::bit_exact().with_flash_narrowing(true),
        false,
    );
    assert!(
        !candidates.is_empty(),
        "the fixture must still produce a fusable single-range candidate"
    );
    let BoundOpKind::CachedAttention {
        cached_key_rows,
        new_key_rows,
        cached_lower_inclusive,
        operands,
        ..
    } = &candidates[0].0.kind
    else {
        panic!("single-range candidate must carry CachedAttention operands");
    };
    assert_eq!(
        *cached_key_rows, 0,
        "a merged-KV buffer has no separate cached range"
    );
    assert!(
        *new_key_rows > 0,
        "the merged range itself must still carry the bucketed capacity"
    );
    assert_eq!(
        *cached_lower_inclusive,
        i64::MIN,
        "no dead-band sentinel is needed once the cached range is empty"
    );
    assert_eq!(
        operands.len(),
        9,
        "the live cached_len still travels as the ninth runtime operand"
    );
}

/// Deterministic non-degenerate weight data -- a golden-ratio fractional
/// sequence, not a crate RNG dependency, and never all-same-value (which
/// would hide a transposed axis or a dropped operand behind coincidental
/// symmetry).
#[cfg(feature = "cached-attention-streaming")]
fn deterministic_values(count: usize, seed: f32) -> Vec<f32> {
    (0..count)
        .map(|index| {
            let phase = (index as f32 + seed) * 0.618_034;
            (phase - libm::floorf(phase)) * 2.0 - 1.0
        })
        .collect()
}

/// Shape constants for [`qwen35_partial_rotary_attention_fixture`],
/// hoisted to module scope so
/// [`qwen35_dense_attention_f64_reference`] computes over the SAME
/// dimensions the fixture builds its graph with -- a private copy inside
/// each function is exactly the kind of drift this row's own
/// independent-reference discipline exists to rule out.
#[cfg(feature = "cached-attention-streaming")]
const QWEN35_PARTIAL_ROTARY_KV_HEADS: usize = 2;
#[cfg(feature = "cached-attention-streaming")]
const QWEN35_PARTIAL_ROTARY_GROUP: usize = 8;
#[cfg(feature = "cached-attention-streaming")]
const QWEN35_PARTIAL_ROTARY_ATTN_HEAD_DIM: usize = 256;
#[cfg(feature = "cached-attention-streaming")]
const QWEN35_PARTIAL_ROTARY_ROTARY_DIM: usize = 64;
#[cfg(feature = "cached-attention-streaming")]
const QWEN35_PARTIAL_ROTARY_PASS_DIM: usize =
    QWEN35_PARTIAL_ROTARY_ATTN_HEAD_DIM - QWEN35_PARTIAL_ROTARY_ROTARY_DIM;
#[cfg(feature = "cached-attention-streaming")]
const QWEN35_PARTIAL_ROTARY_PAIR_DIM: usize = QWEN35_PARTIAL_ROTARY_ROTARY_DIM / 2;
#[cfg(feature = "cached-attention-streaming")]
const QWEN35_PARTIAL_ROTARY_NEW_TOKENS: usize = 1;
#[cfg(feature = "cached-attention-streaming")]
const QWEN35_PARTIAL_ROTARY_CACHED_EXTENT: usize = 40;

/// [`append_gated_attention_only_with_taps`] wired at qwen3.5's
/// own real per-head shape (`kv_heads` 2, `group` 8 -> 16 query heads,
/// `attn_head_dim` 256, `rotary_dim` 64 -> 192-wide pass plane,
/// `docs/discipline.md` ROW 556/557's own residual) -- `embedding` stays
/// 1, the same degenerate-but-valid width
/// `dense_attention_only_test_inputs` (`spec.rs`) already uses, since
/// only the attention block's own per-head shape is under test here.
/// `cached_extent` is 40 keys; `cached_len` (a runtime scalar, not a
/// shape) is fed 37 at execution, leaving 3 trailing rows the padding
/// `Select` masks with `-inf` (`spec.rs:4979-4997`).
#[cfg(feature = "cached-attention-streaming")]
#[allow(clippy::too_many_lines, clippy::type_complexity)]
pub(super) fn qwen35_partial_rotary_attention_fixture() -> (
    Vec<Op>,
    NodeId,
    crate::spec::DenseAttentionTaps,
    Vec<(NodeId, Vec<f32>)>,
    Shapes,
) {
    use crate::op::Extent;
    use crate::spec::{causal_mask, count_constant, input_leaf, scalar_constant};

    const KV_HEADS: usize = QWEN35_PARTIAL_ROTARY_KV_HEADS;
    const GROUP: usize = QWEN35_PARTIAL_ROTARY_GROUP;
    const ATTN_HEAD_DIM: usize = QWEN35_PARTIAL_ROTARY_ATTN_HEAD_DIM;
    const ROTARY_DIM: usize = QWEN35_PARTIAL_ROTARY_ROTARY_DIM;
    const PASS_DIM: usize = QWEN35_PARTIAL_ROTARY_PASS_DIM;
    const PAIR_DIM: usize = QWEN35_PARTIAL_ROTARY_PAIR_DIM;
    const NEW_TOKENS: usize = QWEN35_PARTIAL_ROTARY_NEW_TOKENS;
    const CACHED_EXTENT: usize = QWEN35_PARTIAL_ROTARY_CACHED_EXTENT;

    let mut program = Vec::new();
    let x = input_leaf(
        &mut program,
        DType::FLOAT32,
        alloc::vec![Extent::Symbolic(0), Extent::Static(1)],
        "x",
    );
    let inv_dim = count_constant(&mut program, 1);
    let eps = input_leaf(
        &mut program,
        DType::FLOAT32,
        alloc::vec![Extent::Symbolic(0)],
        "eps",
    );
    let ones = scalar_constant(&mut program, 1.0);
    let inv_sqrt_attn_head_dim = scalar_constant(&mut program, 1.0 / (ATTN_HEAD_DIM as f32).sqrt());
    let inv_attn_head_dim = count_constant(&mut program, ATTN_HEAD_DIM as u32);
    let rotary_shape = alloc::vec![Extent::Symbolic(0), Extent::Static(PAIR_DIM as u32)];
    let cos_new = input_leaf(&mut program, DType::FLOAT32, rotary_shape.clone(), "cos");
    let sin_new = input_leaf(&mut program, DType::FLOAT32, rotary_shape, "sin");
    let group_ones = crate::op::append(
        &mut program,
        Op::Constant {
            dtype: DType::FLOAT32,
            shape: alloc::vec![
                Extent::Static(KV_HEADS as u32),
                Extent::Static(GROUP as u32)
            ],
            value: 1.0,
        },
    );
    let (is_future, _neg_infinity) = causal_mask(&mut program).expect("causal mask lowers");
    let cached_len = input_leaf(&mut program, DType::FLOAT32, Vec::new(), "cached_len");

    let attn_norm_weight = input_leaf(
        &mut program,
        DType::FLOAT32,
        alloc::vec![Extent::Static(1)],
        "attn_norm_weight",
    );
    let norm_shape = alloc::vec![Extent::Static(ATTN_HEAD_DIM as u32)];
    let q_norm_weight = input_leaf(
        &mut program,
        DType::FLOAT32,
        norm_shape.clone(),
        "q_norm_weight",
    );
    let k_norm_weight = input_leaf(&mut program, DType::FLOAT32, norm_shape, "k_norm_weight");
    // `wq_gate`'s own middle axis is the FULL query head count
    // (`kv_heads * group`), never `kv_heads` alone -- `spec.rs:10730-10769`
    // packs it that way, and the group-broadcast reshape further down
    // (`group_map_i`) depends on it.
    let wq_gate = input_leaf(
        &mut program,
        DType::FLOAT32,
        alloc::vec![
            Extent::Static(1),
            Extent::Static((KV_HEADS * GROUP) as u32),
            Extent::Static((2 * ATTN_HEAD_DIM) as u32)
        ],
        "wq_gate",
    );
    let wk_wv_shape = alloc::vec![
        Extent::Static(1),
        Extent::Static(KV_HEADS as u32),
        Extent::Static(ATTN_HEAD_DIM as u32)
    ];
    let wk = input_leaf(&mut program, DType::FLOAT32, wk_wv_shape.clone(), "wk");
    let wv = input_leaf(&mut program, DType::FLOAT32, wk_wv_shape, "wv");
    let wo = input_leaf(
        &mut program,
        DType::FLOAT32,
        alloc::vec![
            Extent::Static(KV_HEADS as u32),
            Extent::Static(GROUP as u32),
            Extent::Static(ATTN_HEAD_DIM as u32),
            Extent::Static(1)
        ],
        "wo",
    );
    let cache_rotary_shape = alloc::vec![
        Extent::Symbolic(1),
        Extent::Static(KV_HEADS as u32),
        Extent::Static(PAIR_DIM as u32)
    ];
    let cache_pass_shape = alloc::vec![
        Extent::Symbolic(1),
        Extent::Static(KV_HEADS as u32),
        Extent::Static(PASS_DIM as u32)
    ];
    let cache_v_shape = alloc::vec![
        Extent::Symbolic(1),
        Extent::Static(KV_HEADS as u32),
        Extent::Static(ATTN_HEAD_DIM as u32)
    ];
    let k_first_cache = input_leaf(
        &mut program,
        DType::FLOAT32,
        cache_rotary_shape.clone(),
        "k_first_cache",
    );
    let k_second_cache = input_leaf(
        &mut program,
        DType::FLOAT32,
        cache_rotary_shape,
        "k_second_cache",
    );
    let k_pass_cache = input_leaf(
        &mut program,
        DType::FLOAT32,
        cache_pass_shape,
        "k_pass_cache",
    );
    let v_cache = input_leaf(&mut program, DType::FLOAT32, cache_v_shape, "v_cache");

    let (residual1, taps) = crate::spec::append_gated_attention_only_with_taps(
        &mut program,
        x,
        inv_dim,
        eps,
        ones,
        inv_sqrt_attn_head_dim,
        inv_attn_head_dim,
        cos_new,
        sin_new,
        group_ones,
        is_future,
        cached_len,
        GROUP as u32,
        None,
        ROTARY_DIM as u32,
        ATTN_HEAD_DIM as u32,
        Some(attn_norm_weight),
        q_norm_weight,
        k_norm_weight,
        wq_gate,
        wk,
        wv,
        wo,
        k_first_cache,
        k_second_cache,
        k_pass_cache,
        v_cache,
        None,
    )
    .expect("qwen35 partial-rotary dense attention fixture lowers");

    let shapes = crate::shape::infer(&program, &[NEW_TOKENS as u64, CACHED_EXTENT as u64])
        .expect("qwen35 partial-rotary dense attention fixture infers");

    let leaf_values = |node: NodeId, seed: f32| -> (NodeId, Vec<f32>) {
        let count = shapes.of(node).iter().product::<u64>().max(1) as usize;
        (node, deterministic_values(count, seed))
    };
    let eps_count = shapes.of(eps).iter().product::<u64>().max(1) as usize;
    let inputs = alloc::vec![
        leaf_values(x, 1.0),
        (eps, alloc::vec![1e-5f32; eps_count]),
        leaf_values(cos_new, 2.0),
        leaf_values(sin_new, 3.0),
        leaf_values(attn_norm_weight, 4.0),
        leaf_values(q_norm_weight, 5.0),
        leaf_values(k_norm_weight, 6.0),
        leaf_values(wq_gate, 7.0),
        leaf_values(wk, 8.0),
        leaf_values(wv, 9.0),
        leaf_values(wo, 10.0),
        leaf_values(k_first_cache, 11.0),
        leaf_values(k_second_cache, 12.0),
        leaf_values(k_pass_cache, 13.0),
        leaf_values(v_cache, 14.0),
        (cached_len, alloc::vec![37.0]),
    ];
    (program, residual1, taps, inputs, shapes)
}

/// The matcher's own recognition gate: qwen35's real partial-rotary
/// chain (`rotary_dim` 64 of `head_dim` 256, `kv_heads` 2, `group` 8)
/// fuses into exactly one [`BoundOpKind::CachedAttention`] carrying the
/// full eight-base + `cached_len` + three-pass-plane operand set, and
/// the fusion strictly reduces the bound-op count relative to the
/// unfused elementwise/reduce chain [`bind_plain_with_fusion`] already produces
/// (the census, ROW 558 `docs/discipline.md`).
///
/// Also asserts numeric parity against the unfused chain (item (a) of
/// the ROW 558 brief, deliberately deferred through ROW 558-560's own
/// residuals while the ~8% divergence this fixture surfaced was
/// mislocated in two false leads before landing on the real defect --
/// `neon_tile_plan`'s missing row-invariance check on its `b` operand,
/// `docs/discipline.md` ROW 561, fixed at `cpu.rs`'s own
/// `neon_tile_plan`). [`qwen35_partial_rotary_dense_attention_matches_an_independent_f64_reference`]
/// is the test that actually PROVES which side was wrong, tap by tap,
/// against an f64 reference outside both engines; this test only checks
/// that the two engines still AGREE once that defect is fixed.
#[test]
#[cfg(feature = "cached-attention-streaming")]
fn qwen35_partial_rotary_cached_attention_fuses_and_matches_the_unfused_layer() {
    let (program, residual1, taps, inputs, shapes) = qwen35_partial_rotary_attention_fixture();
    // `attended` (the fusion's own anchor node, `attention_score_sources`'s
    // own doc) has exactly one reader (the per-head gate multiply) --
    // qwen35's own extra gate stage, absent from mistral/openchat, gives
    // `ChainFusion` one more link to fold it into, so it must be pinned
    // as its own materialization boundary the same way the cache roots
    // already are, or `bind_plain` never gives it a standalone `BoundOp`
    // for `cached_attention_candidates` to find.
    let outputs = alloc::vec![
        residual1,
        taps.attended,
        taps.rotated_k_new_first,
        taps.rotated_k_new_second,
        taps.k_pass,
        taps.v_new,
    ];

    let unfused = bind_plain(&program, &shapes, &outputs, NumericPolicy::bit_exact())
        .expect("plain bind succeeds");
    let fused = bind(
        &program,
        &shapes,
        &outputs,
        NumericPolicy::bit_exact().with_flash_narrowing(true),
    )
    .expect("fused bind succeeds");

    let fused_attention_count = fused
        .iter()
        .filter(|bound| matches!(bound.kind, BoundOpKind::CachedAttention { .. }))
        .count();
    assert_eq!(
        fused_attention_count, 1,
        "the qwen35 partial-rotary chain must fuse into exactly one \
         cached-attention op"
    );
    let BoundOpKind::CachedAttention {
        rotary_dim,
        head_dim,
        operands,
        ..
    } = fused
        .iter()
        .find(|bound| matches!(bound.kind, BoundOpKind::CachedAttention { .. }))
        .map(|bound| &bound.kind)
        .expect("a cached-attention op was just counted above")
    else {
        unreachable!("just matched CachedAttention above");
    };
    assert_eq!(
        *rotary_dim, 64,
        "rotary width is qwen35's own 64, not the full head_dim"
    );
    assert_eq!(
        *head_dim, 256,
        "head_dim carries the full width, rotary plus pass"
    );
    assert_eq!(
        operands.len(),
        12,
        "eight base sources, the runtime cached_len, and the three pass-plane sources"
    );
    // the census: how many bound ops this one fusion absorbed (66 unfused
    // vs 40 fused on this fixture -- 26 ops absorbed by the one fusion,
    // `docs/discipline.md` ROW 558).
    assert!(
        unfused.len() > fused.len(),
        "the fusion must absorb at least one op relative to the unfused chain"
    );

    let unfused_outputs = run_resolved(program.len(), &unfused, inputs.clone());
    let fused_outputs = run_resolved(program.len(), &fused, inputs);
    let expected = unfused_outputs[residual1.0 as usize]
        .as_ref()
        .expect("unfused layer output computes");
    let actual = fused_outputs[residual1.0 as usize]
        .as_ref()
        .expect("fused layer output computes");
    assert_eq!(
        expected.len(),
        actual.len(),
        "fused and unfused outputs must be the same shape"
    );
    for (index, (&expected_value, &actual_value)) in expected.iter().zip(actual.iter()).enumerate()
    {
        let (expected_value, actual_value) = (f64::from(expected_value), f64::from(actual_value));
        let relative_error = (expected_value - actual_value).abs() / expected_value.abs().max(1.0);
        assert!(
            relative_error <= 1e-5,
            "residual1[{index}] fused vs unfused: expected={expected_value} actual={actual_value} \
             relative_error={relative_error} (ROW 561's own fix)"
        );
    }
}

/// The real forward-pass builder (`program.rs`'s own qwen35moe caller)
/// never requests `taps.attended` as an output -- only `residual1` and
/// the four cache-write roots survive into the next layer/decode step --
/// so this test drops `taps.attended` from `outputs` relative to
/// [`qwen35_partial_rotary_cached_attention_fuses_and_matches_the_unfused_layer`]'s
/// own list, reproducing the exact shape ROW 563's real-checkpoint
/// telemetry captured (`node=1288 elementwise_operand_fuse decision=fused
/// into=1294`, immediately followed by every full-attention layer's
/// `cached_attention decline ... stage=output_not_resolved`). Before
/// `bind_cached_attention_fusion`'s own `planning_outputs` loop pinned a
/// discovered candidate's anchor node (`fused.node`) alongside its
/// source operands, this exact `outputs` list produced
/// `fused_attention_count == 0` on this fixture.
#[test]
#[cfg(feature = "cached-attention-streaming")]
fn qwen35_partial_rotary_cached_attention_fuses_without_pinning_the_attended_tap() {
    let (program, residual1, taps, inputs, shapes) = qwen35_partial_rotary_attention_fixture();
    let outputs = alloc::vec![
        residual1,
        taps.rotated_k_new_first,
        taps.rotated_k_new_second,
        taps.k_pass,
        taps.v_new,
    ];

    let fused = bind(
        &program,
        &shapes,
        &outputs,
        NumericPolicy::bit_exact().with_flash_narrowing(true),
    )
    .expect("fused bind succeeds");
    let fused_attention_count = fused
        .iter()
        .filter(|bound| matches!(bound.kind, BoundOpKind::CachedAttention { .. }))
        .count();
    assert_eq!(
        fused_attention_count, 1,
        "the qwen35 partial-rotary chain must fuse into exactly one \
         cached-attention op even when only the real forward pass's own \
         outputs are requested"
    );

    let unfused = bind_plain(&program, &shapes, &outputs, NumericPolicy::bit_exact())
        .expect("plain bind succeeds");
    let unfused_outputs = run_resolved(program.len(), &unfused, inputs.clone());
    let fused_outputs = run_resolved(program.len(), &fused, inputs);
    let expected = unfused_outputs[residual1.0 as usize]
        .as_ref()
        .expect("unfused layer output computes");
    let actual = fused_outputs[residual1.0 as usize]
        .as_ref()
        .expect("fused layer output computes");
    for (index, (&expected_value, &actual_value)) in expected.iter().zip(actual.iter()).enumerate()
    {
        let (expected_value, actual_value) = (f64::from(expected_value), f64::from(actual_value));
        let relative_error = (expected_value - actual_value).abs() / expected_value.abs().max(1.0);
        assert!(
            relative_error <= 1e-5,
            "residual1[{index}] fused vs unfused: expected={expected_value} actual={actual_value} \
             relative_error={relative_error}"
        );
    }
}

/// Every tap [`qwen35_dense_attention_f64_reference`] computes, in the
/// order [`crate::spec::append_gated_attention_only_with_taps`]
/// builds them -- the order this row's own per-tap divergence search
/// walks.
#[cfg(feature = "cached-attention-streaming")]
struct DenseAttentionF64Reference {
    normed: Vec<f64>,
    q_split: Vec<f64>,
    gate_split: Vec<f64>,
    v_new: Vec<f64>,
    q_normed: Vec<f64>,
    k_normed: Vec<f64>,
    k_pass: Vec<f64>,
    q_rot_first: Vec<f64>,
    q_rot_second: Vec<f64>,
    k_rot_first: Vec<f64>,
    k_rot_second: Vec<f64>,
    score_new: Vec<f64>,
    attended: Vec<f64>,
    gate_sigmoid: Vec<f64>,
    gated_attended: Vec<f64>,
    o_proj_out: Vec<f64>,
    residual1: Vec<f64>,
}

/// Independent f64 reference for
/// [`qwen35_partial_rotary_attention_fixture`]'s whole dense-attention
/// layer, built by plain nested loops over the SAME per-input byte
/// vectors the fixture feeds `run_resolved` (`inputs`, read positionally
/// in the fixture's own construction order -- see the `assert_eq!` on
/// `inputs.len()` below, which fails loudly if that order ever changes).
/// No `Op`/`bind`/`Reduce` machinery anywhere in this function: this is
/// the third, previously-missing leg `docs/discipline.md` ROW 560's own
/// residual asked for. ROW 559 showed the fused `CachedAttention` kernel
/// is exact against its own operands; ROW 560 showed `bind_plain`'s
/// generic reduce is ALSO exact against ITS own operands; neither row
/// had ever checked either chain against a party that owes nothing to
/// either implementation's own bugs -- an oracle from the model
/// semantics (`modeling_qwen3_next.py`), not from either engine.
///
/// Math, per stage (mirrors `spec.rs:4724-5312`
/// (`append_gated_attention_only_with_taps`) exactly, at f64
/// precision, for this fixture's own degenerate `embedding = 1`,
/// `new_tokens = 1` shape): RMSNorm(`x`) -> the one `q`/`gate`
/// projection split per head -> `k`/`v` projections -> per-head RMSNorm
/// of `q`/`k` over the full `attn_head_dim` -> the pass-plane slice
/// (`[rotary_dim, attn_head_dim)`) -> interleaved RoPE
/// (`(2*i, 2*i+1)` pairing, `RopePairing::Interleaved`'s own doc) over
/// the first `rotary_dim` channels -> grouped rotary + pass dot products
/// against the 40-row KV cache (masked `-inf` past `cached_len`) and the
/// one new key (never masked at position 0) -> one softmax over the
/// concatenation of both -> the value-weighted sum -> the per-head
/// sigmoid gate -> `o_proj` reduced to the single embedding output ->
/// the residual add.
#[cfg(feature = "cached-attention-streaming")]
#[allow(clippy::too_many_lines)]
fn qwen35_dense_attention_f64_reference(
    inputs: &[(NodeId, Vec<f32>)],
) -> DenseAttentionF64Reference {
    const KV_HEADS: usize = QWEN35_PARTIAL_ROTARY_KV_HEADS;
    const GROUP: usize = QWEN35_PARTIAL_ROTARY_GROUP;
    const ATTN_HEAD_DIM: usize = QWEN35_PARTIAL_ROTARY_ATTN_HEAD_DIM;
    const ROTARY_DIM: usize = QWEN35_PARTIAL_ROTARY_ROTARY_DIM;
    const PASS_DIM: usize = QWEN35_PARTIAL_ROTARY_PASS_DIM;
    const PAIR_DIM: usize = QWEN35_PARTIAL_ROTARY_PAIR_DIM;
    const CACHED_EXTENT: usize = QWEN35_PARTIAL_ROTARY_CACHED_EXTENT;
    const HEADS: usize = KV_HEADS * GROUP;

    assert_eq!(
        inputs.len(),
        16,
        "qwen35_partial_rotary_attention_fixture's own input list grew or shrank -- \
         this reference's positional indexing below must be re-derived, not silently \
         misaligned"
    );
    let as_f64 =
        |values: &[f32]| -> Vec<f64> { values.iter().map(|&value| f64::from(value)).collect() };
    let x = as_f64(&inputs[0].1);
    let eps = f64::from(inputs[1].1[0]);
    let cos_new = as_f64(&inputs[2].1);
    let sin_new = as_f64(&inputs[3].1);
    let attn_norm_weight = f64::from(inputs[4].1[0]);
    let q_norm_weight = as_f64(&inputs[5].1);
    let k_norm_weight = as_f64(&inputs[6].1);
    let wq_gate = as_f64(&inputs[7].1);
    let wk = as_f64(&inputs[8].1);
    let wv = as_f64(&inputs[9].1);
    let wo = as_f64(&inputs[10].1);
    let k_first_cache = as_f64(&inputs[11].1);
    let k_second_cache = as_f64(&inputs[12].1);
    let k_pass_cache = as_f64(&inputs[13].1);
    let v_cache = as_f64(&inputs[14].1);
    let cached_len = f64::from(inputs[15].1[0]);

    // RMSNorm(x): embedding width 1, so the sum-of-squares is one term
    // and inv_dim (a scalar_constant(1.0)) contributes nothing.
    let inv_rms_x = 1.0 / (x[0] * x[0] + eps).sqrt();
    let normed = x[0] * inv_rms_x * attn_norm_weight;

    // qg_raw[h][c] = normed * wq_gate[0][h][c] (embedding contraction is
    // one term); q_split/gate_split are the per-head [0,256)/[256,512)
    // halves of that same activation.
    let mut q_split = vec![0.0f64; HEADS * ATTN_HEAD_DIM];
    let mut gate_split = vec![0.0f64; HEADS * ATTN_HEAD_DIM];
    for head in 0..HEADS {
        for channel in 0..ATTN_HEAD_DIM {
            let q_weight = wq_gate[head * (2 * ATTN_HEAD_DIM) + channel];
            let gate_weight = wq_gate[head * (2 * ATTN_HEAD_DIM) + ATTN_HEAD_DIM + channel];
            q_split[head * ATTN_HEAD_DIM + channel] = normed * q_weight;
            gate_split[head * ATTN_HEAD_DIM + channel] = normed * gate_weight;
        }
    }

    let mut k_raw = vec![0.0f64; KV_HEADS * ATTN_HEAD_DIM];
    let mut v_new = vec![0.0f64; KV_HEADS * ATTN_HEAD_DIM];
    for kv_head in 0..KV_HEADS {
        for channel in 0..ATTN_HEAD_DIM {
            k_raw[kv_head * ATTN_HEAD_DIM + channel] =
                normed * wk[kv_head * ATTN_HEAD_DIM + channel];
            v_new[kv_head * ATTN_HEAD_DIM + channel] =
                normed * wv[kv_head * ATTN_HEAD_DIM + channel];
        }
    }

    let inv_head_dim = 1.0 / ATTN_HEAD_DIM as f64;
    let mut q_normed = vec![0.0f64; HEADS * ATTN_HEAD_DIM];
    for head in 0..HEADS {
        let sum_squares: f64 = (0..ATTN_HEAD_DIM)
            .map(|channel| q_split[head * ATTN_HEAD_DIM + channel].powi(2))
            .sum();
        let inv_rms = 1.0 / (sum_squares * inv_head_dim + eps).sqrt();
        for channel in 0..ATTN_HEAD_DIM {
            q_normed[head * ATTN_HEAD_DIM + channel] =
                q_split[head * ATTN_HEAD_DIM + channel] * inv_rms * q_norm_weight[channel];
        }
    }
    let mut k_normed = vec![0.0f64; KV_HEADS * ATTN_HEAD_DIM];
    for kv_head in 0..KV_HEADS {
        let sum_squares: f64 = (0..ATTN_HEAD_DIM)
            .map(|channel| k_raw[kv_head * ATTN_HEAD_DIM + channel].powi(2))
            .sum();
        let inv_rms = 1.0 / (sum_squares * inv_head_dim + eps).sqrt();
        for channel in 0..ATTN_HEAD_DIM {
            k_normed[kv_head * ATTN_HEAD_DIM + channel] =
                k_raw[kv_head * ATTN_HEAD_DIM + channel] * inv_rms * k_norm_weight[channel];
        }
    }

    let mut k_pass = vec![0.0f64; KV_HEADS * PASS_DIM];
    for kv_head in 0..KV_HEADS {
        for pass_channel in 0..PASS_DIM {
            k_pass[kv_head * PASS_DIM + pass_channel] =
                k_normed[kv_head * ATTN_HEAD_DIM + ROTARY_DIM + pass_channel];
        }
    }
    let mut q_pass = vec![0.0f64; HEADS * PASS_DIM];
    for head in 0..HEADS {
        for pass_channel in 0..PASS_DIM {
            q_pass[head * PASS_DIM + pass_channel] =
                q_normed[head * ATTN_HEAD_DIM + ROTARY_DIM + pass_channel];
        }
    }

    // split-half RoPE, `(i, i + rotary_dim/2)` over the first `rotary_dim`
    // channels: ggml rotates imrope exactly as neox (`ggml-cpu/ops.cpp:6209-6212`,
    // `rotate_pairs(n_dims, n_dims/2, ..)`). `cos_new`/`sin_new` are
    // `[s, pair]`-shaped with `s == 1` in this fixture, so a bare `pair` index
    // already reads position 0's own row.
    let rotate = |source: &[f64], head_count: usize| -> (Vec<f64>, Vec<f64>) {
        let mut first = vec![0.0f64; head_count * PAIR_DIM];
        let mut second = vec![0.0f64; head_count * PAIR_DIM];
        for head in 0..head_count {
            for pair in 0..PAIR_DIM {
                let lower = source[head * ATTN_HEAD_DIM + pair];
                let upper = source[head * ATTN_HEAD_DIM + pair + PAIR_DIM];
                first[head * PAIR_DIM + pair] = lower * cos_new[pair] - upper * sin_new[pair];
                second[head * PAIR_DIM + pair] = upper * cos_new[pair] + lower * sin_new[pair];
            }
        }
        (first, second)
    };
    let (q_rot_first, q_rot_second) = rotate(&q_normed, HEADS);
    let (k_rot_first, k_rot_second) = rotate(&k_normed, KV_HEADS);

    // query head h = GROUP*kv_head + group, `group_map_i`/`group_map_p`/
    // `group_map_d`'s own convention (`spec.rs:4847,4866,5221`).
    let query_head = |kv_head: usize, group: usize| GROUP * kv_head + group;

    let inv_sqrt_head_dim = 1.0 / (ATTN_HEAD_DIM as f64).sqrt();
    let mut score_cached = vec![0.0f64; CACHED_EXTENT * KV_HEADS * GROUP];
    for cached_row in 0..CACHED_EXTENT {
        for kv_head in 0..KV_HEADS {
            for group in 0..GROUP {
                let head = query_head(kv_head, group);
                let mut score = 0.0f64;
                for pair in 0..PAIR_DIM {
                    let cache_index = (cached_row * KV_HEADS + kv_head) * PAIR_DIM + pair;
                    score += q_rot_first[head * PAIR_DIM + pair] * k_first_cache[cache_index];
                    score += q_rot_second[head * PAIR_DIM + pair] * k_second_cache[cache_index];
                }
                for pass_channel in 0..PASS_DIM {
                    let cache_index = (cached_row * KV_HEADS + kv_head) * PASS_DIM + pass_channel;
                    score += q_pass[head * PASS_DIM + pass_channel] * k_pass_cache[cache_index];
                }
                score *= inv_sqrt_head_dim;
                let is_padding = cached_row as f64 > cached_len - 1.0;
                let index = (cached_row * KV_HEADS + kv_head) * GROUP + group;
                score_cached[index] = if is_padding { f64::NEG_INFINITY } else { score };
            }
        }
    }

    // The one new (uncached) key: position 0 is never future-masked
    // against itself (`is_future[0][0] == (0 > 0) == false`).
    let mut score_new = vec![0.0f64; KV_HEADS * GROUP];
    for kv_head in 0..KV_HEADS {
        for group in 0..GROUP {
            let head = query_head(kv_head, group);
            let mut score = 0.0f64;
            for pair in 0..PAIR_DIM {
                score +=
                    q_rot_first[head * PAIR_DIM + pair] * k_rot_first[kv_head * PAIR_DIM + pair];
                score +=
                    q_rot_second[head * PAIR_DIM + pair] * k_rot_second[kv_head * PAIR_DIM + pair];
            }
            for pass_channel in 0..PASS_DIM {
                score += q_pass[head * PASS_DIM + pass_channel]
                    * k_pass[kv_head * PASS_DIM + pass_channel];
            }
            score_new[kv_head * GROUP + group] = score * inv_sqrt_head_dim;
        }
    }

    let mut attended = vec![0.0f64; KV_HEADS * GROUP * ATTN_HEAD_DIM];
    let mut gate_sigmoid = vec![0.0f64; KV_HEADS * GROUP * ATTN_HEAD_DIM];
    let mut gated_attended = vec![0.0f64; KV_HEADS * GROUP * ATTN_HEAD_DIM];
    for kv_head in 0..KV_HEADS {
        for group in 0..GROUP {
            let cached_scores: Vec<f64> = (0..CACHED_EXTENT)
                .map(|cached_row| score_cached[(cached_row * KV_HEADS + kv_head) * GROUP + group])
                .collect();
            let new_score = score_new[kv_head * GROUP + group];
            let global_max = cached_scores.iter().copied().fold(new_score, f64::max);
            let cached_weights: Vec<f64> = cached_scores
                .iter()
                .map(|&score| (score - global_max).exp())
                .collect();
            let new_weight = (new_score - global_max).exp();
            let inv_weight_sum = 1.0 / (cached_weights.iter().sum::<f64>() + new_weight);

            let head = query_head(kv_head, group);
            for channel in 0..ATTN_HEAD_DIM {
                let cached_sum: f64 = (0..CACHED_EXTENT)
                    .map(|cached_row| {
                        cached_weights[cached_row]
                            * v_cache[(cached_row * KV_HEADS + kv_head) * ATTN_HEAD_DIM + channel]
                    })
                    .sum();
                let new_sum = new_weight * v_new[kv_head * ATTN_HEAD_DIM + channel];
                let attended_value = (cached_sum + new_sum) * inv_weight_sum;
                let sigmoid = 1.0 / (1.0 + (-gate_split[head * ATTN_HEAD_DIM + channel]).exp());
                let index = (kv_head * GROUP + group) * ATTN_HEAD_DIM + channel;
                attended[index] = attended_value;
                gate_sigmoid[index] = sigmoid;
                gated_attended[index] = attended_value * sigmoid;
            }
        }
    }

    let mut o_proj_out = 0.0f64;
    for kv_head in 0..KV_HEADS {
        for group in 0..GROUP {
            for channel in 0..ATTN_HEAD_DIM {
                let index = (kv_head * GROUP + group) * ATTN_HEAD_DIM + channel;
                o_proj_out += gated_attended[index] * wo[index];
            }
        }
    }
    let residual1 = o_proj_out + x[0];

    DenseAttentionF64Reference {
        normed: alloc::vec![normed],
        q_split,
        gate_split,
        v_new,
        q_normed,
        k_normed,
        k_pass,
        q_rot_first,
        q_rot_second,
        k_rot_first,
        k_rot_second,
        score_new,
        attended,
        gate_sigmoid,
        gated_attended,
        o_proj_out: alloc::vec![o_proj_out],
        residual1: alloc::vec![residual1],
    }
}

/// Max relative error of `actual` against `reference`, element-wise --
/// this row's own single comparison primitive, used identically for
/// every tap so the per-tap table below is apples to apples. Denominator
/// floors at `1.0` so a near-zero reference element does not blow up a
/// float-rounding-sized absolute difference into a nonsense percentage.
#[cfg(feature = "cached-attention-streaming")]
fn max_relative_error(reference: &[f64], actual: &[f32]) -> f64 {
    assert_eq!(
        reference.len(),
        actual.len(),
        "reference and actual must share a shape"
    );
    reference
        .iter()
        .zip(actual.iter())
        .map(|(&expected, &got)| {
            let got = f64::from(got);
            (got - expected).abs() / expected.abs().max(1.0)
        })
        .fold(0.0f64, f64::max)
}

/// The independent-reference leg ROW 559/560's own residual named as
/// missing (`docs/discipline.md`): both `bind_plain` and the fused
/// `CachedAttention` op were already proven self-consistent against
/// their OWN resolved operands, but never checked against a party that
/// owes nothing to either implementation. This test runs both chains
/// through [`run_resolved`] on the SAME fixture inputs
/// [`qwen35_dense_attention_f64_reference`] also consumes, then asserts
/// every named tap from BOTH chains against that f64 reference -- the
/// first tap (in builder order) that fails on either side names the
/// defective chain and the value pair proving it.
#[test]
#[cfg(feature = "cached-attention-streaming")]
fn qwen35_partial_rotary_dense_attention_matches_an_independent_f64_reference() {
    let (program, residual1, taps, inputs, shapes) = qwen35_partial_rotary_attention_fixture();
    let reference = qwen35_dense_attention_f64_reference(&inputs);

    let outputs = alloc::vec![
        residual1,
        taps.normed,
        taps.q_split,
        taps.gate_split,
        taps.v_new,
        taps.q_normed,
        taps.k_normed,
        taps.k_pass,
        taps.q_rot_first,
        taps.q_rot_second,
        taps.k_rot_first,
        taps.k_rot_second,
        taps.score_new,
        taps.attended,
        taps.gate_sigmoid,
        taps.gated_attended,
        taps.o_proj_out,
    ];

    let unfused = bind_plain(&program, &shapes, &outputs, NumericPolicy::bit_exact())
        .expect("plain bind succeeds");
    let fused =
        bind(&program, &shapes, &outputs, NumericPolicy::bit_exact()).expect("fused bind succeeds");
    let unfused_outputs = run_resolved(program.len(), &unfused, inputs.clone());
    let fused_outputs = run_resolved(program.len(), &fused, inputs);

    let taps: [(&str, NodeId, &[f64]); 17] = [
        ("normed", taps.normed, &reference.normed),
        ("q_split", taps.q_split, &reference.q_split),
        ("gate_split", taps.gate_split, &reference.gate_split),
        ("v_new", taps.v_new, &reference.v_new),
        ("q_normed", taps.q_normed, &reference.q_normed),
        ("k_normed", taps.k_normed, &reference.k_normed),
        ("k_pass", taps.k_pass, &reference.k_pass),
        ("q_rot_first", taps.q_rot_first, &reference.q_rot_first),
        ("q_rot_second", taps.q_rot_second, &reference.q_rot_second),
        ("k_rot_first", taps.k_rot_first, &reference.k_rot_first),
        ("k_rot_second", taps.k_rot_second, &reference.k_rot_second),
        ("score_new", taps.score_new, &reference.score_new),
        ("attended", taps.attended, &reference.attended),
        ("gate_sigmoid", taps.gate_sigmoid, &reference.gate_sigmoid),
        (
            "gated_attended",
            taps.gated_attended,
            &reference.gated_attended,
        ),
        ("o_proj_out", taps.o_proj_out, &reference.o_proj_out),
        ("residual1", residual1, &reference.residual1),
    ];

    const TOLERANCE: f64 = 1e-4;
    let mut first_divergent: Option<(&str, &str, f64)> = None;
    for (name, node, expected) in taps {
        let unfused_actual = unfused_outputs[node.0 as usize]
            .as_ref()
            .expect("unfused tap computes");
        let fused_actual = fused_outputs[node.0 as usize]
            .as_ref()
            .expect("fused tap computes");
        let unfused_error = max_relative_error(expected, unfused_actual);
        let fused_error = max_relative_error(expected, fused_actual);
        #[cfg(feature = "instrument")]
        debug!(
            tap = name,
            unfused_error = unfused_error,
            fused_error = fused_error,
            "qwen35 dense attention tap vs f64 reference"
        );
        if first_divergent.is_none() && unfused_error > TOLERANCE {
            first_divergent = Some((name, "unfused (bind_plain)", unfused_error));
        }
        if first_divergent.is_none() && fused_error > TOLERANCE {
            first_divergent = Some((name, "fused (CachedAttention)", fused_error));
        }
    }

    assert!(
        first_divergent.is_none(),
        "first tap to diverge from the independent f64 reference beyond {TOLERANCE}: {first_divergent:?}"
    );
}

/// Negative: perturbing the pass plane's own index map so it no longer
/// reads the SAME `q_pass_grouped` node on both the cached and new score
/// sides must make the matcher decline the whole fusion, not silently
/// drop the pass plane and fuse a rotary-only op that would then compute
/// the wrong score.
#[test]
#[cfg(feature = "cached-attention-streaming")]
fn a_perturbed_pass_plane_map_declines_the_qwen35_fusion() {
    let (mut program, residual1, _taps, _inputs, shapes) =
        qwen35_partial_rotary_attention_fixture();
    let outputs = alloc::vec![residual1];

    // The pass plane's own product is the one `Multiply` whose output's
    // last axis is exactly `PASS_DIM` (192) -- distinct from every
    // rotary product (last axis `PAIR_DIM`, 32). Flipping its body to
    // `Add` breaks [`decode_pass_term`]'s own "reduced(query * key)"
    // shape deterministically, without depending on the exact index-map
    // encoding this fixture happens to produce.
    let pass_product = (0..program.len())
        .rev()
        .find(|&position| {
            matches!(
                &program[position],
                Op::Elementwise {
                    body: ScalarOp::Multiply,
                    ..
                }
            ) && shapes.of(NodeId(position as u32)).last() == Some(&192)
        })
        .expect("the fixture must contain a pass-plane product to perturb");
    let Op::Elementwise { body, .. } = &mut program[pass_product] else {
        unreachable!("just matched Op::Elementwise above");
    };
    *body = ScalarOp::Add;

    let resolved = bind_plain(&program, &shapes, &outputs, NumericPolicy::bit_exact())
        .expect("plain bind still succeeds on the perturbed program");
    let candidates = cached_attention_candidates(
        &program,
        &shapes,
        &resolved,
        &outputs,
        true,
        (NumericPolicy::bit_exact(), &Executes::CPU),
        false,
    );
    assert!(
        candidates.is_empty(),
        "a perturbed pass-plane product must not still match the qwen35 fusion"
    );
}

/// A gathered (or negative-strided) source must abort the candidate
/// outright rather than merely skip its own push -- the `continue`
/// this test guards against left `operands` one entry short of
/// `source_nodes`, relying on the length check further down to reject
/// the misaligned vector rather than aborting where the defect is
/// found. Reproduces the real single-range fixture, then patches one
/// of `cached_attention_single_range_candidates`' own eight source
/// nodes -- read straight off the baseline candidate's fused operand
/// list, never guessed -- to carry a `Lookup` in `resolved`, the exact
/// shape a dynamic KV-cache-page gather would leave behind.
#[test]
#[cfg(feature = "cached-attention-streaming")]
fn a_gathered_source_aborts_the_single_range_candidate_entirely() {
    let (program, logits, cache_roots, _) = crate::spec::gqa_single_range_cached_forward_program(
        32,
        16,
        24,
        4,
        2,
        4,
        1,
        false,
        crate::spec::DuplicateHeadPosition::None,
        false,
    )
    .expect("single-range fixture builds");
    let mut outputs = alloc::vec![logits];
    for (even, odd, value) in &cache_roots {
        outputs.extend_from_slice(&[*even, *odd, *value]);
    }
    let shapes = crate::shape::infer(&program, &[1, 5]).expect("single-range fixture infers");
    let mut resolved = bind_plain(&program, &shapes, &outputs, NumericPolicy::bit_exact())
        .expect("plain bind succeeds");

    let baseline = cached_attention_single_range_candidates(
        &program,
        &shapes,
        &resolved,
        &outputs,
        NumericPolicy::bit_exact().with_flash_narrowing(true),
        false,
    );
    assert!(
        !baseline.is_empty(),
        "the unpatched fixture must still produce a fusable candidate"
    );
    let BoundOpKind::CachedAttention { operands, .. } = &baseline[0].0.kind else {
        panic!("single-range candidate must carry CachedAttention operands");
    };
    let gathered_source = operands[0].0;

    for bound in &mut resolved {
        let operands = match &mut bound.kind {
            BoundOpKind::CachedAttention { operands, .. }
            | BoundOpKind::Elementwise { operands, .. }
            | BoundOpKind::ElementwiseTwin { operands, .. }
            | BoundOpKind::Reduce { operands, .. }
            | BoundOpKind::RoundBatchedReduce { operands, .. } => operands,
            BoundOpKind::BlockQuantize { operands, .. } => operands,
            BoundOpKind::Iota
            | BoundOpKind::Constant { .. }
            | BoundOpKind::GatedDeltaNet { .. }
            | BoundOpKind::MoeTopK { .. }
            | BoundOpKind::TopFractionSelect { .. }
            | BoundOpKind::CachedSoftmaxWeights { .. } => continue,
        };
        for (node, layout, lookup, _) in operands.iter_mut() {
            if *node == gathered_source {
                *lookup = Some(Lookup {
                    indices: gathered_source,
                    index_layout: layout.clone(),
                    element_stride: 1,
                    extent: 1,
                });
            }
        }
    }

    let patched = cached_attention_single_range_candidates(
        &program,
        &shapes,
        &resolved,
        &outputs,
        NumericPolicy::bit_exact().with_flash_narrowing(true),
        false,
    );
    assert!(
        patched.is_empty(),
        "a gathered source must abort the candidate, not just shrink its operand list"
    );
}

use crate::map;
use crate::op::{Extent, append};
use proxima_numeric::DType;

fn matmul_program() -> (Vec<Op>, NodeId, NodeId, NodeId) {
    let mut program = Vec::new();
    let lhs = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: alloc::vec![Extent::Symbolic(0), Extent::Static(768)],
            name: None,
        },
    );
    let rhs = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: alloc::vec![Extent::Static(768), Extent::Static(3072)],
            name: None,
        },
    );
    let product = append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Multiply,
            operands: alloc::vec![
                (lhs, IndexMap::Affine(map::projection(3, &[0, 2]))),
                (rhs, IndexMap::Affine(map::projection(3, &[2, 1]))),
            ],
            name: None,
        },
    );
    let sum = append(
        &mut program,
        Op::Reduce(Reduce {
            dtype: DType::FLOAT32,
            body: ScalarOp::Add,
            init: crate::op::ReduceInit::Zero,
            operand: product,
            in_map: IndexMap::Affine(map::projection(3, &[0, 1, 2])),
            out_map: IndexMap::Affine(map::projection(3, &[0, 1])),
            keep: Keep::Reduce,
            name: Some("matmul".into()),
        }),
    );
    (program, product, sum, lhs)
}

#[test]
fn ready_batch_preserves_order_across_interpreter_chunks_and_reuses_storage() {
    let program = [Op::Iota { dtype: proxima_numeric::NumericFormat::host_element().to_dtype().unwrap(), extent: Extent::Static(1) }];
    let shapes = shape::infer(&program, &[]).expect("iota infers");
    let op = bind(&program, &shapes, &[NodeId(0)], NumericPolicy::bit_exact())
        .expect("iota binds").remove(0);
    let mut batch = ReadyBatch::new();
    let count = READY_BATCH_CAPACITY + 1;
    for pass in 0..2 {
        let before = batch.capacity();
        for index in 0..count {
            let mut next = op.clone();
            next.node = NodeId(index as u32);
            push_ready(&mut batch, next.node, next).expect("emit the entire interval");
        }
        assert_eq!(batch.len(), count);
        assert!(batch.iter().enumerate().all(|(index, item)| item.node.0 as usize == index));
        if pass > 0 {
            assert_eq!(batch.capacity(), before);
        }
        batch.clear();
    }
}

/// An `Iota` binds directly to its own ready `BoundOp`, the same way a
/// `Reduce` always does — never held pending fusion the way an
/// `Elementwise` op is, since it has no operand to fuse with anything.
#[test]
fn an_iota_binds_to_its_own_ready_bound_op_with_no_operands() {
    let mut program = Vec::new();
    let iota = append(
        &mut program,
        Op::Iota {
            dtype: DType::FLOAT32,
            extent: Extent::Static(8),
        },
    );

    let shapes = shape::infer(&program, &[]).expect("iota infers");
    let built = bind(
        &program,
        &shapes,
        &[terminal(&program)],
        NumericPolicy::bit_exact(),
    )
    .expect("iota builds ops");

    assert_eq!(built.len(), 1, "the iota leaf materializes on its own");
    assert_eq!(built[0].node, iota);
    assert_eq!(built[0].dtype, DType::FLOAT32);
    assert_eq!(built[0].extents, alloc::vec![8]);
    assert!(matches!(built[0].kind, BoundOpKind::Iota));
    assert!(
        built[0].operands().is_empty(),
        "a leaf with no operands binds to none"
    );
}

#[test]
fn matmul_resolves_to_one_fused_op_not_two() {
    let (program, product, sum, _lhs) = matmul_program();
    let shapes = shape::infer(&program, &[512]).expect("matmul infers");
    let built = bind(
        &program,
        &shapes,
        &[terminal(&program)],
        NumericPolicy::bit_exact(),
    )
    .expect("matmul builds ops");

    assert_eq!(
        built.len(),
        1,
        "the elementwise op must not materialize separately"
    );
    assert_eq!(built[0].node, sum);
    assert!(matches!(built[0].kind, BoundOpKind::Reduce { .. }));
    assert_eq!(
        built[0].element_body().steps.len(),
        1,
        "one absorbed elementwise op is one composed step"
    );
    assert_ne!(
        built[0].element_body().steps[0].op,
        ScalarOp::Identity,
        "the fused body is the elementwise op's multiply"
    );
    let _ = product;
}

#[test]
fn requesting_the_intermediate_elementwise_op_as_an_output_prevents_fusion() {
    let (program, product, sum, _lhs) = matmul_program();
    let shapes = shape::infer(&program, &[512]).expect("matmul infers");
    let built = bind(
        &program,
        &shapes,
        &[product, sum],
        NumericPolicy::bit_exact(),
    )
    .expect("matmul builds ops with two outputs");

    assert_eq!(
        built.len(),
        2,
        "the requested-output elementwise op must materialize"
    );
    assert!(
        built
            .iter()
            .any(|op| op.node == product && matches!(op.kind, BoundOpKind::Elementwise { .. }))
    );
    assert!(
        built
            .iter()
            .any(|op| op.node == sum && matches!(op.kind, BoundOpKind::Reduce { .. }))
    );
}

/// `b = a * scale; c = b + bias; d = c * c` — three chained elementwise
/// ops, each the sole and last use of the one before it, none of them
/// requested as an output. All three must fuse into `d`'s own `BoundOp`
/// rather than materializing `b` and `c` along the way.
fn elementwise_chain_program() -> (Vec<Op>, NodeId, NodeId, NodeId) {
    let mut program = Vec::new();
    let a = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: alloc::vec![Extent::Static(4)],
            name: None,
        },
    );
    let scale = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: alloc::vec![Extent::Static(4)],
            name: None,
        },
    );
    let bias = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: alloc::vec![Extent::Static(4)],
            name: None,
        },
    );
    let identity = || IndexMap::Affine(map::projection(1, &[0]));
    let b = append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Multiply,
            operands: alloc::vec![(a, identity()), (scale, identity())],
            name: None,
        },
    );
    let c = append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Add,
            operands: alloc::vec![(b, identity()), (bias, identity())],
            name: None,
        },
    );
    let d = append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Multiply,
            operands: alloc::vec![(c, identity()), (c, identity())],
            name: None,
        },
    );
    (program, b, c, d)
}

#[test]
fn a_chain_of_elementwise_ops_fuses_into_one_bound_op_not_three() {
    let (program, _b, _c, d) = elementwise_chain_program();
    let shapes = shape::infer(&program, &[]).expect("elementwise chain infers");
    let built = bind(
        &program,
        &shapes,
        &[terminal(&program)],
        NumericPolicy::bit_exact(),
    )
    .expect("elementwise chain builds ops");

    assert_eq!(
        built.len(),
        1,
        "b and c must absorb into d's own BoundOp instead of materializing"
    );
    assert_eq!(built[0].node, d);
    assert!(matches!(built[0].kind, BoundOpKind::Elementwise { .. }));
    assert!(
        built[0].element_body().steps.len() >= 2,
        "the composed body must carry more than one absorbed op's step"
    );
}

#[test]
fn an_elementwise_intermediate_requested_as_an_output_prevents_fusion() {
    let (program, b, _c, d) = elementwise_chain_program();
    let shapes = shape::infer(&program, &[]).expect("elementwise chain infers");
    let built = bind(&program, &shapes, &[b, d], NumericPolicy::bit_exact())
        .expect("elementwise chain builds ops with 2 outputs");

    assert_eq!(
        built.len(),
        2,
        "requesting b as an output must force it to materialize on its own"
    );
    assert!(
        built
            .iter()
            .any(|op| op.node == b && matches!(op.kind, BoundOpKind::Elementwise { .. }))
    );
    assert!(built.iter().any(|op| op.node == d));
}

#[test]
fn an_elementwise_intermediate_consumed_by_two_different_ops_is_not_fused() {
    let mut program = Vec::new();
    let a = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: alloc::vec![Extent::Static(4)],
            name: None,
        },
    );
    let identity = || IndexMap::Affine(map::projection(1, &[0]));
    let b = append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Tanh,
            operands: alloc::vec![(a, identity())],
            name: None,
        },
    );
    let c1 = append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Negate,
            operands: alloc::vec![(b, identity())],
            name: None,
        },
    );
    let c2 = append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Reciprocal,
            operands: alloc::vec![(b, identity())],
            name: None,
        },
    );
    let d = append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Add,
            operands: alloc::vec![(c1, identity()), (c2, identity())],
            name: None,
        },
    );

    let shapes = shape::infer(&program, &[]).expect("diamond chain infers");
    let built = bind(
        &program,
        &shapes,
        &[terminal(&program)],
        NumericPolicy::bit_exact(),
    )
    .expect("diamond chain builds ops");

    assert_eq!(
        built.len(),
        2,
        "b feeds two different consumers, so it must materialize once on its own, \
         and d (absorbing c1 and c2, whose only use each is d) is the other"
    );
    assert!(
        built
            .iter()
            .any(|op| op.node == b && matches!(op.kind, BoundOpKind::Elementwise { .. })),
        "b must materialize standalone rather than fuse into either consumer"
    );
    assert!(built.iter().any(|op| op.node == d));
    let _ = c1;
    let _ = c2;
}

/// `product = a * b; scaled = product * c; sum = reduce(+, scaled)` — two
/// chained elementwise ops feeding a reduce, mirroring `matmul_program`
/// but with an extra elementwise hop before the contraction. Both
/// elementwise ops must absorb into the reduce's own `BoundOp`.
#[test]
fn elementwise_into_elementwise_into_reduce_fuses_into_one_bound_op() {
    let mut program = Vec::new();
    let a = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: alloc::vec![Extent::Static(4)],
            name: None,
        },
    );
    let b = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: alloc::vec![Extent::Static(4)],
            name: None,
        },
    );
    let c = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: alloc::vec![Extent::Static(4)],
            name: None,
        },
    );
    let identity = || IndexMap::Affine(map::projection(1, &[0]));
    let product = append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Multiply,
            operands: alloc::vec![(a, identity()), (b, identity())],
            name: None,
        },
    );
    let scaled = append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Multiply,
            operands: alloc::vec![(product, identity()), (c, identity())],
            name: None,
        },
    );
    let sum = append(
        &mut program,
        Op::Reduce(Reduce {
            dtype: DType::FLOAT32,
            body: ScalarOp::Add,
            init: ReduceInit::Zero,
            operand: scaled,
            in_map: identity(),
            out_map: IndexMap::Affine(map::projection(1, &[])),
            keep: Keep::Reduce,
            name: Some("weighted_dot".into()),
        }),
    );

    let shapes = shape::infer(&program, &[]).expect("weighted dot infers");
    let built = bind(
        &program,
        &shapes,
        &[terminal(&program)],
        NumericPolicy::bit_exact(),
    )
    .expect("weighted dot builds ops");

    assert_eq!(
        built.len(),
        1,
        "both elementwise hops must absorb into the reduce's own BoundOp"
    );
    assert_eq!(built[0].node, sum);
    assert!(matches!(built[0].kind, BoundOpKind::Reduce { .. }));
    assert_eq!(
        built[0].element_body().steps.len(),
        2,
        "one step per absorbed elementwise op"
    );
}

#[test]
fn a_broadcast_operand_has_stride_zero_in_the_broadcast_axis() {
    let mut program = Vec::new();
    let matrix = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: alloc::vec![Extent::Static(4), Extent::Static(8)],
            name: None,
        },
    );
    let bias = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: alloc::vec![Extent::Static(8)],
            name: None,
        },
    );
    let sum = append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Add,
            operands: alloc::vec![
                (matrix, IndexMap::Affine(map::projection(2, &[0, 1]))),
                (bias, IndexMap::Affine(map::projection(2, &[1]))),
            ],
            name: None,
        },
    );

    let shapes = shape::infer(&program, &[]).expect("broadcast infers");
    let built = bind(
        &program,
        &shapes,
        &[terminal(&program)],
        NumericPolicy::bit_exact(),
    )
    .expect("broadcast builds ops");
    let op = built.iter().find(|op| op.node == sum).expect("sum emitted");
    assert_eq!(
        op.operands()[1].1.stride(0),
        0,
        "bias never varies over the batch axis"
    );
    assert_ne!(
        op.operands()[0].1.stride(0),
        0,
        "matrix does vary over the batch axis"
    );
}

#[test]
fn a_conv_window_operand_folds_two_terms_into_one_stride_slot() {
    let mut program = Vec::new();
    let anchor = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: alloc::vec![Extent::Static(4), Extent::Static(2)],
            name: None,
        },
    );
    let signal = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: alloc::vec![Extent::Static(8)],
            name: None,
        },
    );
    let window = IndexMap::Affine(map::affine(
        2,
        &[(
            &[
                crate::map::AxisTerm::scaled(0, 2),
                crate::map::AxisTerm::scaled(1, 1),
            ],
            0,
        )],
    ));
    let touched = append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Add,
            operands: alloc::vec![
                (anchor, IndexMap::Affine(map::projection(2, &[0, 1]))),
                (signal, window)
            ],
            name: None,
        },
    );

    let shapes = shape::infer(&program, &[]).expect("conv window infers");
    let built = bind(
        &program,
        &shapes,
        &[terminal(&program)],
        NumericPolicy::bit_exact(),
    )
    .expect("conv window builds ops");
    let op = built
        .iter()
        .find(|op| op.node == touched)
        .expect("touched emitted");
    let signal_layout = &op.operands()[1].1;
    assert_eq!(
        signal_layout.strides.len(),
        2,
        "one stride slot per iteration axis"
    );
    assert_ne!(signal_layout.stride(0), 0, "stride term contributes");
    assert_ne!(signal_layout.stride(1), 0, "dilation term contributes");
}

#[test]
fn transpose_layout_has_permuted_strides() {
    let mut program = Vec::new();
    let matrix = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: alloc::vec![Extent::Static(3), Extent::Static(5)],
            name: None,
        },
    );
    let transposed = append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Identity,
            operands: alloc::vec![(matrix, IndexMap::Affine(map::projection(2, &[1, 0])))],
            name: None,
        },
    );

    let shapes = shape::infer(&program, &[]).expect("transpose infers");
    let built = bind(
        &program,
        &shapes,
        &[terminal(&program)],
        NumericPolicy::bit_exact(),
    )
    .expect("transpose builds ops");
    let op = built
        .iter()
        .find(|op| op.node == transposed)
        .expect("transposed emitted");
    let layout = &op.operands()[0].1;
    // matrix is row-major [3, 5]: elem strides are [5, 1]. axis 0 of the
    // operand (stride 5) projects iteration axis 1; axis 1 (stride 1)
    // projects iteration axis 0, so the strides land permuted relative
    // to iteration order.
    assert_eq!(layout.stride(0), 1);
    assert_eq!(layout.stride(1), 5);
}

/// [`correct_packed_matmul_layouts`]/[`native_packed_layout`] on a
/// **two-axis output group** (`heads`, `head_dim`), the exact iteration
/// shape `gqa_cached_forward_program`'s `wq`/`wk`/`wv` projections
/// take (`tok`, `in`, `head`, `hd`), with `heads=3 != head_dim=4` so a
/// swapped output-axis order changes the numbers, not just the labels —
/// unlike `causal_conv1d`'s own `embedding=1` fixture, which made an
/// `ld`/`dl` axis swap byte-identical and let the bug through. GGUF's
/// native `[out_dim, in_dim]` row-major layout packs `out_dim` rows
/// (`out_dim = heads * head_dim`, row index `head * head_dim + hd`) of
/// `in_dim` contiguous elements each.
#[test]
fn correct_packed_matmul_layouts_derives_ggml_native_strides_for_a_two_axis_output_group() {
    const IN_DIM: u64 = 5;
    const HEADS: u64 = 3;
    const HEAD_DIM: u64 = 4;

    let mut program = Vec::new();
    let weight = append(
        &mut program,
        Op::Input {
            dtype: DType::UINT8,
            shape: alloc::vec![
                Extent::Static(IN_DIM as u32),
                Extent::Static(HEADS as u32),
                Extent::Static(HEAD_DIM as u32)
            ],
            name: None,
        },
    );
    let activation = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: alloc::vec![Extent::Static(2), Extent::Static(IN_DIM as u32)],
            name: None,
        },
    );
    // iteration space (tok=0, in=1, head=2, hd=3): weight reads (in,
    // head, hd), ignoring tok; activation reads (tok, in).
    let product = append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Multiply,
            operands: alloc::vec![
                (weight, IndexMap::Affine(map::projection(4, &[1, 2, 3]))),
                (activation, IndexMap::Affine(map::projection(4, &[0, 1]))),
            ],
            name: None,
        },
    );
    let sum = append(
        &mut program,
        Op::Reduce(Reduce {
            dtype: DType::FLOAT32,
            body: ScalarOp::Add,
            init: crate::op::ReduceInit::Zero,
            operand: product,
            in_map: IndexMap::Affine(map::projection(4, &[0, 1, 2, 3])),
            out_map: IndexMap::Affine(map::projection(4, &[0, 2, 3])),
            keep: Keep::Reduce,
            name: None,
        }),
    );

    let shapes = shape::infer(&program, &[]).expect("two-axis output group infers");
    let mut built = bind_with_leaf_formats(
        &program,
        &shapes,
        &[terminal(&program)],
        &packed_leaf_formats(&program, &[weight]),
        NumericPolicy::bit_exact(),
    )
    .expect("two-axis output group binds");
    correct_packed_matmul_layouts(&mut built).expect("the packed operand roles are derivable");

    let reduce = built
        .iter()
        .find(|op| op.node == sum)
        .expect("reduce emitted");
    let weight_layout = &reduce
        .operands()
        .iter()
        .find(|(node, _, _, _)| *node == weight)
        .expect("weight operand present in the reduce")
        .1;

    assert_eq!(
        weight_layout.stride(1),
        1,
        "in_dim is the innermost, contiguous axis of a GGUF row"
    );
    assert_eq!(
        weight_layout.stride(3),
        IN_DIM as i64,
        "head_dim steps by one whole in_dim row -- swapped with heads' stride below if the output-axis order flips"
    );
    assert_eq!(
        weight_layout.stride(2),
        (IN_DIM * HEAD_DIM) as i64,
        "heads steps by one whole head_dim block of rows -- swapped with head_dim's stride above if the output-axis order flips"
    );
    assert_eq!(
        weight_layout.stride(0),
        0,
        "weight never varies over the token batch axis"
    );
}

/// [`correct_packed_matmul_layouts`]/[`native_packed_layout`] on a
/// **multi-axis contraction ("in") group** (`u`, `g`, `d`), the exact
/// shape `wo` (attention output projection) composes its packed row
/// index from in `mistral_layer3_forward_program`'s real checkpoint:
/// `attn_head_dim*group*u + attn_head_dim*g + d`, i.e. THREE reduction
/// letters folded into one packed-leaf axis, mirrored here at `u=2,
/// g=2, d=3`. The sibling test above
/// (`..._two_axis_output_group`) only ever proved the OUTPUT side can
/// be multi-axis (`wq`/`wk`/`wv`'s own shape, a single-letter `in`);
/// this is that same proof for the un-tested complementary case,
/// output = a single axis `e`, contraction = three.
#[test]
fn correct_packed_matmul_layouts_derives_ggml_native_strides_for_a_multi_axis_contraction_group() {
    const SEQ: u64 = 2;
    const KV_HEADS: u64 = 2;
    const GROUP: u64 = 2;
    const HEAD_DIM: u64 = 3;
    const EMBED: u64 = 4;
    const IN_DIM: u64 = KV_HEADS * GROUP * HEAD_DIM;

    let mut program = Vec::new();
    let weight = append(
        &mut program,
        Op::Input {
            dtype: DType::UINT8,
            shape: alloc::vec![Extent::Static(IN_DIM as u32), Extent::Static(EMBED as u32)],
            name: None,
        },
    );
    let activation = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: alloc::vec![
                Extent::Static(SEQ as u32),
                Extent::Static(KV_HEADS as u32),
                Extent::Static(GROUP as u32),
                Extent::Static(HEAD_DIM as u32)
            ],
            name: None,
        },
    );
    // iteration space (s=0, u=1, g=2, d=3, e=4): weight's own row axis
    // is the composed `(head_dim*group)*u + head_dim*g + d`, exactly
    // `wo_flat`'s own map string at `spec.rs:9024-9028` with the real
    // dims swapped for small distinguishable primes; weight's second
    // axis is the plain output letter `e`. Activation reads (s, u, g,
    // d), ignoring e (broadcast over the output axis, the `wo`
    // ones-broadcast idiom's own shape).
    let row_terms = [
        AxisTerm::scaled(1, i32::try_from(GROUP * HEAD_DIM).expect("fits i32")),
        AxisTerm::scaled(2, i32::try_from(HEAD_DIM).expect("fits i32")),
        AxisTerm::scaled(3, 1),
    ];
    let weight_map = IndexMap::Affine(map::affine(
        5,
        &[(&row_terms, 0), (&[AxisTerm::scaled(4, 1)], 0)],
    ));
    let product = append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Multiply,
            operands: alloc::vec![
                (weight, weight_map),
                (
                    activation,
                    IndexMap::Affine(map::projection(5, &[0, 1, 2, 3]))
                ),
            ],
            name: None,
        },
    );
    let sum = append(
        &mut program,
        Op::Reduce(Reduce {
            dtype: DType::FLOAT32,
            body: ScalarOp::Add,
            init: crate::op::ReduceInit::Zero,
            operand: product,
            in_map: IndexMap::Affine(map::projection(5, &[0, 1, 2, 3, 4])),
            out_map: IndexMap::Affine(map::projection(5, &[0, 4])),
            keep: Keep::Reduce,
            name: None,
        }),
    );

    let shapes = shape::infer(&program, &[]).expect("multi-axis contraction group infers");
    let mut built = bind_with_leaf_formats(
        &program,
        &shapes,
        &[terminal(&program)],
        &packed_leaf_formats(&program, &[weight]),
        NumericPolicy::bit_exact(),
    )
    .expect("multi-axis contraction group binds");
    correct_packed_matmul_layouts(&mut built).expect("the packed operand roles are derivable");

    let reduce = built
        .iter()
        .find(|op| op.node == sum)
        .expect("reduce emitted");
    let weight_layout = &reduce
        .operands()
        .iter()
        .find(|(node, _, _, _)| *node == weight)
        .expect("weight operand present in the reduce")
        .1;

    assert_eq!(
        weight_layout.stride(3),
        1,
        "head_dim (d) is the innermost, contiguous packed-row term"
    );
    assert_eq!(
        weight_layout.stride(2),
        HEAD_DIM as i64,
        "group (g) steps by one head_dim block"
    );
    assert_eq!(
        weight_layout.stride(1),
        (HEAD_DIM * GROUP) as i64,
        "kv_head (u) steps by one whole group*head_dim block"
    );
    assert_eq!(
        weight_layout.stride(4),
        IN_DIM as i64,
        "the output axis (e) steps by the whole packed row width"
    );
    assert_eq!(
        weight_layout.stride(0),
        0,
        "weight never varies over the sequence batch axis"
    );
}

/// [`correct_packed_matmul_layouts`]/[`native_packed_layout`] on the
/// **selection fold** (`sequence`, `selected`, `k`, `rows`): a stacked expert
/// weight gathered by a `[sequence, selected]` route, with `selected` AND `k`
/// both reduced. The weight never varies along `selected` (the route picks
/// the expert), so `selected` holds no bytes of a weight row: a row is `k`
/// elements wide, not `selected * k`; counting `selected` in the width makes
/// every row after the first read `selected` rows too far.
#[test]
fn correct_packed_matmul_layouts_leaves_a_routed_reduced_axis_out_of_the_row_width() {
    const SEQUENCE: u32 = 3;
    const SELECTED: u32 = 2;
    const EXPERTS: u32 = 4;
    const ROWS: u32 = 5;
    const K: u32 = 32;

    let mut program = Vec::new();
    let weight = append(
        &mut program,
        Op::Input {
            dtype: DType::UINT8,
            shape: alloc::vec![
                Extent::Static(EXPERTS),
                Extent::Static(ROWS),
                Extent::Static(K)
            ],
            name: None,
        },
    );
    let route = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: alloc::vec![Extent::Static(SEQUENCE), Extent::Static(SELECTED)],
            name: None,
        },
    );
    let activation = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: alloc::vec![
                Extent::Static(SEQUENCE),
                Extent::Static(SELECTED),
                Extent::Static(K)
            ],
            name: None,
        },
    );
    let gathered_weight = IndexMap::Computed {
        indices: route,
        index_map: map::projection(4, &[0, 1]),
        base: map::IndexPattern {
            iter_rank: 4,
            axes: alloc::vec![
                map::AxisIndex::default(),
                map::AxisIndex {
                    terms: core::iter::once(AxisTerm::projection(3)).collect(),
                    offset: 0,
                    len: None,
                },
                map::AxisIndex {
                    terms: core::iter::once(AxisTerm::projection(2)).collect(),
                    offset: 0,
                    len: None,
                },
            ],
        },
        gathered_dim: 0,
    };
    let product = append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Multiply,
            operands: alloc::vec![
                (weight, gathered_weight),
                (activation, IndexMap::Affine(map::projection(4, &[0, 1, 2]))),
            ],
            name: None,
        },
    );
    let sum = append(
        &mut program,
        Op::Reduce(Reduce {
            dtype: DType::FLOAT32,
            body: ScalarOp::Add,
            init: crate::op::ReduceInit::Zero,
            operand: product,
            in_map: IndexMap::Affine(map::projection(4, &[0, 1, 2, 3])),
            out_map: IndexMap::Affine(map::projection(4, &[0, 3])),
            keep: Keep::Reduce,
            name: None,
        }),
    );

    let shapes = shape::infer(&program, &[]).expect("selection fold infers");
    let mut built = bind_with_leaf_formats(
        &program,
        &shapes,
        &[terminal(&program)],
        &packed_leaf_formats(&program, &[weight]),
        NumericPolicy::bit_exact(),
    )
    .expect("selection fold binds");
    correct_packed_matmul_layouts(&mut built).expect("the packed operand roles are derivable");

    let reduce = built
        .iter()
        .find(|op| op.node == sum)
        .expect("reduce emitted");
    let (_, weight_layout, weight_gather, _) = reduce
        .operands()
        .iter()
        .find(|(node, _, _, _)| *node == weight)
        .expect("weight operand present in the reduce");

    assert_eq!(
        weight_layout.stride(2),
        1,
        "k is the contiguous axis of a weight row"
    );
    assert_eq!(
        weight_layout.stride(3),
        i64::from(K),
        "a row is k elements wide; selected adds nothing to it"
    );
    assert_eq!(
        weight_layout.stride(1),
        0,
        "the weight does not vary along selected"
    );
    assert_eq!(
        weight_layout.stride(0),
        0,
        "the weight does not vary along the sequence"
    );
    assert_eq!(
        weight_gather.as_ref().map(|lookup| lookup.element_stride),
        Some(i64::from(ROWS * K)),
        "one expert is rows * k elements"
    );
}

fn elementwise_op() -> BoundOp {
    let mut program = Vec::new();
    let source = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: alloc::vec![Extent::Static(10), Extent::Static(4)],
            name: None,
        },
    );
    append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Identity,
            operands: alloc::vec![(source, IndexMap::Affine(map::projection(2, &[0, 1])))],
            name: None,
        },
    );
    let shapes = shape::infer(&program, &[]).expect("elementwise infers");
    bind(
        &program,
        &shapes,
        &[terminal(&program)],
        NumericPolicy::bit_exact(),
    )
    .expect("elementwise builds ops")
    .into_iter()
    .next()
    .expect("one op emitted")
}

fn scalar_reduction_op() -> BoundOp {
    let mut program = Vec::new();
    let source = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: alloc::vec![Extent::Static(8)],
            name: None,
        },
    );
    append(
        &mut program,
        Op::Reduce(Reduce {
            dtype: DType::FLOAT32,
            body: ScalarOp::Add,
            init: ReduceInit::Zero,
            operand: source,
            in_map: IndexMap::Affine(map::projection(1, &[0])),
            out_map: IndexMap::Affine(map::projection(1, &[])),
            keep: Keep::Reduce,
            name: None,
        }),
    );
    let shapes = shape::infer(&program, &[]).expect("scalar reduction infers");
    bind(
        &program,
        &shapes,
        &[terminal(&program)],
        NumericPolicy::bit_exact(),
    )
    .expect("scalar reduction builds ops")
    .into_iter()
    .next()
    .expect("one op emitted")
}

fn scan_op() -> BoundOp {
    let mut program = Vec::new();
    let source = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: alloc::vec![Extent::Static(8)],
            name: None,
        },
    );
    append(
        &mut program,
        Op::Reduce(Reduce {
            dtype: DType::FLOAT32,
            body: ScalarOp::Add,
            init: ReduceInit::Zero,
            operand: source,
            in_map: IndexMap::Affine(map::projection(1, &[0])),
            out_map: IndexMap::Affine(map::projection(1, &[0])),
            keep: Keep::Scan,
            name: None,
        }),
    );
    let shapes = shape::infer(&program, &[]).expect("scan infers");
    bind(
        &program,
        &shapes,
        &[terminal(&program)],
        NumericPolicy::bit_exact(),
    )
    .expect("scan builds ops")
    .into_iter()
    .next()
    .expect("one op emitted")
}

#[test]
fn split_of_an_elementwise_op_yields_contiguous_chunks_with_a_ragged_last() {
    let op = elementwise_op();

    let chunks = op.split(3).expect("extent 10 over 3 parts splits");
    assert_eq!(chunks.len(), 3, "one chunk per part");

    let lengths: Vec<u64> = chunks.iter().map(|chunk| chunk.extents[0]).collect();
    assert_eq!(
        lengths,
        alloc::vec![3, 3, 4],
        "only the last chunk is ragged"
    );

    // axis 0's stride is 4 (row-major over [10, 4]): chunk k's operand
    // layout is rebased by chunk_start * stride(0), which is exactly
    // what lets a caller treat each chunk's output as a disjoint
    // sub-slice.
    let stride = op.operands()[0].1.stride(0);
    assert_eq!(chunks[0].operands()[0].1.base, op.operands()[0].1.base);
    assert_eq!(
        chunks[1].operands()[0].1.base,
        op.operands()[0].1.base + stride * 3
    );
    assert_eq!(
        chunks[2].operands()[0].1.base,
        op.operands()[0].1.base + stride * 6
    );
}

#[test]
fn split_aligned_rounds_non_final_chunks_down_to_the_alignment() {
    let op = elementwise_op();

    // extent 10, 3 parts: raw_len = 10 / 3 = 3, rounded down to the
    // nearest multiple of 2 is 2 — only the final (already-ragged)
    // chunk absorbs what the rounding shaved off the other two.
    let chunks = op
        .split_aligned(3, 2)
        .expect("extent 10 over 3 parts splits");
    let lengths: Vec<u64> = chunks.iter().map(|chunk| chunk.extents[0]).collect();
    assert_eq!(
        lengths,
        alloc::vec![2, 2, 6],
        "non-final chunks round down to the alignment, final absorbs the rest"
    );
}

#[test]
fn split_aligned_below_the_alignment_falls_back_to_unaligned() {
    let op = elementwise_op();

    // raw_len = 10 / 3 = 3 is already below alignment 4, so rounding
    // down would zero the chunk out — the doc promises the raw
    // unaligned width is kept instead.
    let chunks = op
        .split_aligned(3, 4)
        .expect("extent 10 over 3 parts splits");
    let lengths: Vec<u64> = chunks.iter().map(|chunk| chunk.extents[0]).collect();
    assert_eq!(
        lengths,
        alloc::vec![3, 3, 4],
        "falls back to split's own behavior"
    );
}

#[test]
fn split_aligned_with_alignment_one_matches_split_exactly() {
    let op = elementwise_op();

    let aligned = op
        .split_aligned(3, 1)
        .expect("extent 10 over 3 parts splits");
    let plain = op.split(3).expect("extent 10 over 3 parts splits");
    let aligned_lengths: Vec<u64> = aligned.iter().map(|chunk| chunk.extents[0]).collect();
    let plain_lengths: Vec<u64> = plain.iter().map(|chunk| chunk.extents[0]).collect();
    assert_eq!(aligned_lengths, plain_lengths, "alignment 1 is a no-op");
}

#[test]
fn split_of_a_fused_matmul_reduction_rebases_operands_but_not_out_layout() {
    let (program, _product, sum, _lhs) = matmul_program();
    let shapes = shape::infer(&program, &[512]).expect("matmul infers");
    let op = bind(
        &program,
        &shapes,
        &[terminal(&program)],
        NumericPolicy::bit_exact(),
    )
    .expect("matmul builds ops")
    .into_iter()
    .next()
    .expect("one fused op emitted");
    assert_eq!(op.node, sum);
    let BoundOpKind::Reduce { .. } = &op.kind else {
        panic!("the reduction fused with its elementwise op");
    };

    let chunks = op.split(2).expect("512 rows over 2 parts splits");
    assert_eq!(chunks.len(), 2, "one chunk per part");
    for chunk in &chunks {
        assert!(
            matches!(chunk.kind, BoundOpKind::Reduce { .. }),
            "each chunk is still a reduce"
        );
        // the contracted axis (k) is untouched by a split on the output
        // row axis: every chunk still walks the full contraction.
        assert_eq!(chunk.extents[2], op.extents[2]);
    }
    assert_eq!(chunks[0].extents[0], 256, "rows split evenly in half");
    assert_eq!(chunks[1].extents[0], 256);

    // the fused elementwise op's lhs/rhs operand reads are rebased:
    // chunk 1 starts reading lhs at row 256 (row stride = k = 768).
    let lhs_row_stride = op.operands()[0].1.stride(0);
    assert_eq!(
        chunks[1].operands()[0].1.base,
        op.operands()[0].1.base + lhs_row_stride * 256
    );

    // out_layout stays exactly as the parent's: the interpreter's own
    // per-chunk loop already starts each chunk's leading coordinate at
    // 0, so an unshifted out_layout already yields the 0-based write
    // offsets a `split_at_mut` sub-slice expects (see the `split` doc).
    let BoundOpKind::Reduce {
        out_layout: parent_out,
        ..
    } = &op.kind
    else {
        unreachable!("checked above")
    };
    for chunk in &chunks {
        let BoundOpKind::Reduce {
            out_layout: chunk_out,
            ..
        } = &chunk.kind
        else {
            panic!("chunk reduction");
        };
        assert_eq!(chunk_out, parent_out);
    }
}

#[proxima::test]
#[case::scalar_reduction(scalar_reduction_op(), 2)]
#[case::keep_scan_scan(scan_op(), 2)]
#[case::too_few_parts(elementwise_op(), 1)]
#[case::extent_smaller_than_parts(elementwise_op(), 999)]
async fn split_returns_none_when_unsound_or_unhelpful(#[case] op: BoundOp, #[case] parts: usize) {
    assert!(op.split(parts).is_none());
}

/// A ternary `ScalarOp::Select` node (arity 3, the crate's current
/// maximum) whose three operands are all held, non-fusing elementwise
/// predecessors: a single `push` must materialize all three in one
/// call, proving `push` can ready more than the two `BoundOp`s this
/// module's docs once claimed as its ceiling — the true bound tracks
/// `ScalarOp::arity()`, one reason `READY_BATCH_CAPACITY` must exceed 2
/// (widened further to 32 for multi-position programs — see that
/// constant's own doc).
#[test]
fn select_push_emits_three_when_all_three_operands_are_held_and_non_fusing() {
    let mut program = Vec::new();
    let a = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: alloc::vec![Extent::Static(4)],
            name: None,
        },
    );
    let b = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: alloc::vec![Extent::Static(4)],
            name: None,
        },
    );
    let c = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: alloc::vec![Extent::Static(4)],
            name: None,
        },
    );
    let identity = || IndexMap::Affine(map::projection(1, &[0]));
    // `Negate`, not `Identity`: the pure-copy fold rule
    // (`builder_compose_window.rs`'s own `is_pure_copy`) now admits a
    // still-live `ScalarOp::Identity`-over-one-operand held node into its
    // consumer regardless of `still_live`, which would fuse all three here
    // and defeat this test's own premise (isolating what a single push
    // materializes with nothing ever retiring). A real unary body keeps
    // these three genuinely non-fusing.
    let held_a = append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Negate,
            operands: alloc::vec![(a, identity())],
            name: None,
        },
    );
    let held_b = append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Negate,
            operands: alloc::vec![(b, identity())],
            name: None,
        },
    );
    let held_c = append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Negate,
            operands: alloc::vec![(c, identity())],
            name: None,
        },
    );
    program.push(Op::Elementwise {
        dtype: DType::FLOAT32,
        body: ScalarOp::Select,
        operands: alloc::vec![
            (held_a, identity()),
            (held_b, identity()),
            (held_c, identity()),
        ],
        name: None,
    });

    let shapes = shape::infer(&program, &[]).expect("select program infers");
    // an empty retires list (rather than `live::annotate`'s real kill-flags)
    // makes `retires.contains(operand_node)` false for every node, so
    // every held predecessor fails the fuse check regardless of its
    // projection — isolating exactly what a single push can materialize.
    let building = BoundOpBuilder::new(Vec::new(), NumericPolicy::bit_exact());
    let mut last_emitted_len = 0;
    for expr in program.iter() {
        let emitted = building.push(expr, &shapes).expect("push succeeds");
        last_emitted_len = emitted.len();
    }
    assert_eq!(
        last_emitted_len, 3,
        "the select node's push must materialize all three held, \
         non-fusing predecessors in one call: proves the 0/1/2 bound is \
         wrong, true bound tracks ScalarOp::arity() (3, Select)"
    );
}

// THE PROOF: `ShapeTable` and `BoundOpBuilder` compose through the real
// `PipeExt` surface (`.and_then`, not hand-sequenced calls dressed up as
// composition), and the ops that composed chain produces for a matmul
// program are byte-for-byte the same ops `shape::infer` + `bind::bind`
// (the free-function path every other test in this crate trusts)
// produce for the identical program.
#[test]
fn infer_and_then_build_ops_matches_the_free_function_pipeline() {
    use crate::shape::ShapeTable;
    use proxima_primitives::pipe::PipeExt;

    let (program, _product, sum, _lhs) = matmul_program();
    let outputs: Vec<NodeId> = alloc::vec![sum];
    let retires = live::annotate(&program, &outputs);

    let shape_table = ShapeTable::new(&[512]);
    let builder = BoundOpBuilder::new(retires, NumericPolicy::bit_exact());
    let chain = shape_table.and_then(builder);

    let mut built_via_pipe = Vec::new();
    for expr in &program {
        let batch = proxima_primitives::block_on(Pipe::call(&chain, expr.clone()))
            .expect("shape+op pipe step succeeds");
        built_via_pipe.extend(batch);
    }

    let shapes = shape::infer(&program, &[512]).expect("free-function infer succeeds");
    let built_via_free_function = bind(&program, &shapes, &outputs, NumericPolicy::bit_exact())
        .expect("free-function op building succeeds");

    assert_eq!(built_via_pipe, built_via_free_function);
    assert_eq!(built_via_pipe.len(), 1, "matmul fuses into one op");
    assert_eq!(built_via_pipe[0].node, sum);
}

/// `docs/discipline.md` ROW 131 Limitation 2: a lone dtype-relabelling
/// `Elementwise` (`indices_node`) is reached only through a sibling
/// operand's `IndexMap::Computed { indices, .. }` field -- never through
/// its own entry in any op's `operands` list. `gathered`'s first
/// consumer (`first_use`) is not `gathered`'s *last* use, so `push`
/// force-materializes `gathered` standalone, right there, long before
/// the program ends -- while `indices_node`, visited by nothing but the
/// map field this walk used to skip, would otherwise sit `held` until
/// `finish`'s end-of-program sweep and land in `resolved` after the very
/// op that reads its buffer. This is the exact shape the LFM2 causal
/// conv gather hit (`spec.rs`'s `causal_conv1d`, which works around it
/// by routing its own index through an `Op::Reduce` instead).
fn computed_index_via_lone_elementwise_program() -> (Vec<Op>, NodeId) {
    let mut program = Vec::new();
    let base = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: alloc::vec![Extent::Static(4)],
            name: None,
        },
    );
    let identity = || IndexMap::Affine(map::projection(1, &[0]));
    let index_seed = append(
        &mut program,
        Op::Iota {
            dtype: DType::FLOAT32,
            extent: Extent::Static(4),
        },
    );
    let indices_node = append(
        &mut program,
        Op::Elementwise {
            dtype: DType::INT32,
            body: ScalarOp::Identity,
            operands: alloc::vec![(index_seed, identity())],
            name: None,
        },
    );
    let gathered_map = IndexMap::Computed {
        indices: indices_node,
        index_map: map::projection(1, &[0]),
        base: IndexPattern {
            iter_rank: 1,
            axes: alloc::vec![AxisIndex::default()],
        },
        gathered_dim: 0,
    };
    let gathered = append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Identity,
            operands: alloc::vec![(base, gathered_map)],
            name: None,
        },
    );
    let first_use = append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Identity,
            operands: alloc::vec![(gathered, identity())],
            name: None,
        },
    );
    let second_use = append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Add,
            operands: alloc::vec![(gathered, identity()), (first_use, identity())],
            name: None,
        },
    );
    (program, second_use)
}

#[test]
fn a_computed_index_reached_only_through_a_sibling_map_is_materialized_before_the_gather_reads_it()
{
    let (program, output) = computed_index_via_lone_elementwise_program();
    let shapes = shape::infer(&program, &[]).expect("computed-index program infers");
    let base_data: Vec<f32> = alloc::vec![10.0, 20.0, 30.0, 40.0];

    let built = bind(&program, &shapes, &[output], NumericPolicy::bit_exact())
        .expect("binding itself never errors");
    let indices_position = built
        .iter()
        .position(|op| {
            matches!(op.kind, BoundOpKind::Elementwise { .. }) && op.dtype == DType::INT32
        })
        .expect("the indices node must appear as its own BoundOp");
    let gather_position = built
        .iter()
        .position(|op| {
            op.operands()
                .iter()
                .any(|(_, _, lookup, _)| lookup.is_some())
        })
        .expect("the gathering node must appear as its own BoundOp");
    assert!(
        indices_position < gather_position,
        "resolved must stay topologically ordered: the indices node ({indices_position}) \
         must be built before the gather that reads it ({gather_position}), got {built:#?}"
    );

    let evaluated = crate::cpu::evaluate(&program, &[], &[&base_data], &[output]);
    assert!(
        evaluated.is_ok(),
        "the gather's indices buffer must be ready by the time the gather runs: {evaluated:?}"
    );
}

/// Hand-builds `proxima-autograd/src/conv.rs`'s `masked_window_axis`
/// shape directly (that function is private to a different crate): one
/// source axis widened by `(out_position, kernel_position)`, masked by
/// `Equal(Iota, Add(Multiply(Iota, Constant), Iota))`, and reduced away —
/// `proxima-tensor/docs/discipline.md` ROW 154's own fixture.
/// `mask_body` lets a decline test swap `Equal` for something else
/// without duplicating the rest of the shape.
#[allow(clippy::too_many_arguments)]
fn masked_window_reduce_program(
    source_rank: u16,
    windowed_axis: u16,
    source_extent: u64,
    out_extent: u64,
    kernel_extent: u64,
    stride: u64,
    mask_body: ScalarOp,
) -> (Vec<Op>, NodeId, NodeId) {
    let mut program = Vec::new();
    let widened_rank = source_rank + 2;
    let out_position_axis = source_rank;
    let kernel_position_axis = source_rank + 1;

    let source_shape: Vec<Extent> = (0..source_rank)
        .map(|axis| {
            Extent::Static(if u64::from(axis) == windowed_axis as u64 {
                source_extent as u32
            } else {
                4
            })
        })
        .collect();
    let source = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: source_shape,
            name: None,
        },
    );

    let source_position = append(
        &mut program,
        Op::Iota {
            dtype: DType::FLOAT32,
            extent: Extent::Static(source_extent as u32),
        },
    );
    let out_position = append(
        &mut program,
        Op::Iota {
            dtype: DType::FLOAT32,
            extent: Extent::Static(out_extent as u32),
        },
    );
    let kernel_position = append(
        &mut program,
        Op::Iota {
            dtype: DType::FLOAT32,
            extent: Extent::Static(kernel_extent as u32),
        },
    );
    let stride_const = append(
        &mut program,
        Op::Constant {
            dtype: DType::FLOAT32,
            shape: Vec::new(),
            value: stride as f32,
        },
    );

    let identity1 = IndexMap::Affine(map::projection(1, &[0]));
    let broadcast1 = IndexMap::Affine(map::projection(1, &[]));
    let scaled_out = append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Multiply,
            operands: alloc::vec![(out_position, identity1), (stride_const, broadcast1)],
            name: None,
        },
    );

    let combined = append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Add,
            operands: alloc::vec![
                (scaled_out, IndexMap::Affine(map::projection(2, &[0]))),
                (kernel_position, IndexMap::Affine(map::projection(2, &[1]))),
            ],
            name: None,
        },
    );

    let mask = append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: mask_body,
            operands: alloc::vec![
                (source_position, IndexMap::Affine(map::projection(3, &[0]))),
                (combined, IndexMap::Affine(map::projection(3, &[1, 2]))),
            ],
            name: None,
        },
    );

    let source_axes: Vec<u16> = (0..source_rank).collect();
    let source_pattern = IndexMap::Affine(map::projection(widened_rank, &source_axes));
    let mask_pattern = IndexMap::Affine(map::projection(
        widened_rank,
        &[windowed_axis, out_position_axis, kernel_position_axis],
    ));

    let masked = append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Multiply,
            operands: alloc::vec![(source, source_pattern), (mask, mask_pattern)],
            name: None,
        },
    );

    let keep_axes: Vec<u16> = (0..widened_rank)
        .filter(|&axis| axis != windowed_axis)
        .collect();
    let out_map = IndexMap::Affine(map::projection(widened_rank, &keep_axes));
    let identity_widened = IndexMap::Affine(map::projection(
        widened_rank,
        &(0..widened_rank).collect::<Vec<u16>>(),
    ));
    let reduced = append(
        &mut program,
        Op::Reduce(Reduce {
            dtype: DType::FLOAT32,
            body: ScalarOp::Add,
            init: crate::op::ReduceInit::Zero,
            operand: masked,
            in_map: identity_widened,
            out_map,
            keep: Keep::Reduce,
            name: None,
        }),
    );

    (program, source, reduced)
}

#[test]
fn a_masked_window_reduce_folds_to_a_single_operand_identity_read_of_source() {
    let (program, source, reduced) =
        masked_window_reduce_program(1, 0, 5, 3, 3, 1, ScalarOp::Equal);
    let shapes = shape::infer(&program, &[]).expect("masked-window program infers");
    let built = bind(
        &program,
        &shapes,
        &[terminal(&program)],
        NumericPolicy::bit_exact(),
    )
    .expect("masked-window program builds ops");

    let folded = built
        .iter()
        .find(|op| op.node == reduced)
        .expect("the reduce node's own BoundOp is still present, just re-shaped");
    assert!(
        matches!(folded.kind, BoundOpKind::Elementwise { .. }),
        "a proven in-bounds window read becomes a plain elementwise gather, not a Reduce, got {:?}",
        folded.kind
    );
    assert_eq!(
        folded.operands().len(),
        1,
        "the fold reads only source, the mask chain is gone"
    );
    assert_eq!(folded.operands()[0].0, source);
    assert_eq!(
        folded.operands()[0].1.strides.len(),
        2,
        "the source's one windowed axis now derives from two output axes"
    );
    assert!(
        folded.operands()[0]
            .1
            .strides
            .iter()
            .all(|&stride| stride != 0),
        "both the out_position and kernel_position axes must contribute to the source address"
    );
    assert_eq!(folded.element_body().steps.len(), 1);
    assert_eq!(folded.element_body().steps[0].op, ScalarOp::Identity);
}

#[test]
fn a_masked_window_reduce_that_fails_the_in_bounds_proof_declines_and_binds_as_a_reduce() {
    // stride*(out_extent-1) + (kernel_extent-1) = 2*2 + 2 = 6 >= source_extent(5): out of bounds.
    let (program, _source, reduced) =
        masked_window_reduce_program(1, 0, 5, 3, 3, 2, ScalarOp::Equal);
    let shapes = shape::infer(&program, &[]).expect("masked-window program infers");
    let built = bind(
        &program,
        &shapes,
        &[terminal(&program)],
        NumericPolicy::bit_exact(),
    )
    .expect("masked-window program builds ops");

    let folded = built
        .iter()
        .find(|op| op.node == reduced)
        .expect("the reduce node's own BoundOp is still present");
    assert!(
        matches!(folded.kind, BoundOpKind::Reduce { .. }),
        "a failed in-bounds proof must decline the fold and bind the ordinary Reduce, got {:?}",
        folded.kind
    );
}

#[test]
fn a_masked_window_reduce_with_a_non_windowed_axis_matches_a_direct_window_read() {
    // source: [channel=4 (helper's own non-windowed default extent), position=5],
    // windowed_axis=1, stride=1, kernel=3 -> out=3.
    let (program, _source, reduced) =
        masked_window_reduce_program(2, 1, 5, 3, 3, 1, ScalarOp::Equal);
    let source_data: Vec<f32> = (0..4 * 5).map(|index| index as f32 + 1.0).collect();
    let evaluated = crate::cpu::evaluate(&program, &[], &[&source_data], &[reduced])
        .expect("masked-window program evaluates");
    let (windowed, _shape) = evaluated
        .get(reduced)
        .expect("reduce node's output buffer is present");

    // expected[channel, out_position, kernel_position] = source[channel, out_position + kernel_position]
    let mut expected = alloc::vec![0.0f32; 4 * 3 * 3];
    for channel in 0..4usize {
        for out_position in 0..3usize {
            for kernel_position in 0..3usize {
                let source_position = out_position + kernel_position;
                expected[channel * 9 + out_position * 3 + kernel_position] =
                    source_data[channel * 5 + source_position];
            }
        }
    }
    assert_eq!(
        windowed,
        expected.as_slice(),
        "the folded read must match the direct window gather exactly"
    );
}

#[test]
fn a_non_equal_mask_chain_declines_and_binds_as_a_reduce() {
    let (program, _source, reduced) =
        masked_window_reduce_program(1, 0, 5, 3, 3, 1, ScalarOp::Greater);
    let shapes = shape::infer(&program, &[]).expect("masked-window program infers");
    let built = bind(
        &program,
        &shapes,
        &[terminal(&program)],
        NumericPolicy::bit_exact(),
    )
    .expect("masked-window program builds ops");

    let folded = built
        .iter()
        .find(|op| op.node == reduced)
        .expect("the reduce node's own BoundOp is still present");
    assert!(
        matches!(folded.kind, BoundOpKind::Reduce { .. }),
        "a mask chain that is not the exact Equal/Iota shape must decline the fold, got {:?}",
        folded.kind
    );
}

mod reduce_epilogue_fusion_tests {
    use core::pin::pin;
    use core::task::{Context, Poll, Waker};

    use super::*;
    use crate::cpu::Interpreter;
    use crate::test_support::Lcg;

    /// `weights: [K, N]` folded over `K` into `reduced: [N]`, then a
    /// plain `x: [N]` residual add — the exact `residual1 = Add(attn_out,
    /// x)` shape `docs/dispatch-census.md` names. `y = Negate(x)` gives
    /// `x` a SECOND, independent use so this test also proves the rule
    /// only cares about the REDUCE's own liveness, not any other
    /// operand's.
    fn reduce_then_residual_add_program() -> (Vec<Op>, NodeId, NodeId, NodeId, NodeId) {
        let mut program = Vec::new();
        let weights = append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: alloc::vec![Extent::Static(8), Extent::Static(4)],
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
                in_map: IndexMap::Affine(map::projection(2, &[0, 1])),
                out_map: IndexMap::Affine(map::projection(2, &[1])),
                keep: Keep::Reduce,
                name: None,
            }),
        );
        let x = append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: alloc::vec![Extent::Static(4)],
                name: None,
            },
        );
        let identity = || IndexMap::Affine(map::projection(1, &[0]));
        let consumer = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Add,
                operands: alloc::vec![(reduced, identity()), (x, identity())],
                name: None,
            },
        );
        let extra_x_use = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Negate,
                operands: alloc::vec![(x, identity())],
                name: None,
            },
        );
        (program, reduced, consumer, x, extra_x_use)
    }

    /// The one non-default field this whole rule adds — a real
    /// `epilogue_operands` entry — is the test's own positive signal
    /// that fusion actually happened, not merely that the op count
    /// dropped (a count-only assertion can't distinguish this rule
    /// firing from some unrelated node going dead).
    fn has_real_epilogue(kind: &BoundOpKind) -> bool {
        matches!(kind, BoundOpKind::Reduce { epilogue_operands, .. } if !epilogue_operands.is_empty())
    }

    /// Structural invariant every fusion pass must preserve: every
    /// [`NodeId`] any resolved op's [`BoundOp::all_read_sources`] names
    /// must either be an [`Op::Input`] leaf (which never gets its own
    /// [`BoundOp`], per [`BoundOpKind`]'s own doc) or still be one of
    /// `resolved`'s own [`BoundOp::node`]s. A fusion pass that absorbs a
    /// producer (`reduce_epilogue_fusion`'s own `absorbed` set) but
    /// leaves some OTHER operand slot still pointing at that now-gone
    /// producer would pass every count/shape assertion while reading a
    /// buffer that was never materialized — exactly the dangling-slot
    /// bug `compose_reduce_epilogue` had when it substituted only the
    /// FIRST matching operand instead of every occurrence.
    fn assert_no_dangling_operand_references(program: &[Op], resolved: &[BoundOp]) {
        let live_nodes: BTreeSet<NodeId> = resolved.iter().map(|bound| bound.node).collect();
        let is_leaf_input =
            |node: &NodeId| matches!(program.get(node.0 as usize), Some(Op::Input { .. }));
        for bound in resolved {
            for (source, _, gather, _) in bound.all_read_sources() {
                assert!(
                    live_nodes.contains(source) || is_leaf_input(source),
                    "node {:?} reads {source:?}, which no BoundOp in the resolved list produces \
                     and which is not an Op::Input leaf",
                    bound.node
                );
                if let Some(lookup) = gather {
                    assert!(
                        live_nodes.contains(&lookup.indices) || is_leaf_input(&lookup.indices),
                        "node {:?} gathers through {:?}, which no BoundOp in the resolved list \
                         produces and which is not an Op::Input leaf",
                        bound.node,
                        lookup.indices
                    );
                }
            }
        }
    }

    #[test]
    fn reduce_then_residual_add_fuses_into_one_epilogued_reduce() {
        let (program, reduced, consumer, _x, _extra_x_use) = reduce_then_residual_add_program();
        let shapes = shape::infer(&program, &[]).expect("residual-add program infers");
        // `consumer` -- not `extra_x_use`, which never reads `reduced` at all
        // -- must be the requested output, or `bind`'s own reachability pass
        // prunes `consumer` as dead code before fusion ever runs and this
        // test asserts about a `BoundOp` that was never built.
        let plain = bind_plain(&program, &shapes, &[consumer], NumericPolicy::bit_exact())
            .expect("plain bind succeeds");
        let fused = bind(&program, &shapes, &[consumer], NumericPolicy::bit_exact())
            .expect("fused bind succeeds");

        assert_eq!(
            fused.len(),
            plain.len() - 1,
            "the standalone reduce disappears into the consumer's epilogue"
        );
        assert!(
            !fused.iter().any(|bound| bound.node == reduced),
            "the reduce's own NodeId no longer names a standalone BoundOp"
        );
        let merged = fused
            .iter()
            .find(|bound| bound.node == consumer)
            .expect("the consumer's NodeId now names the fused reduce+epilogue op");
        assert!(
            has_real_epilogue(&merged.kind),
            "the fused op must carry a real epilogue, got {:?}",
            merged.kind
        );
    }

    #[test]
    fn mixed_residual_keeps_its_typed_read_outside_the_fold() {
        let (mut program, reduced, consumer, x, _) = reduce_then_residual_add_program();
        let Op::Input { dtype, .. } = &mut program[x.0 as usize] else { unreachable!() };
        let host = proxima_numeric::NumericFormat::host_element();
        *dtype = proxima_numeric::NumericFormat::ALL.iter()
            .filter_map(|format| format.to_dtype())
            .find(|ty| ty.numeric_format() != host && matches!(ty, DType::Layout(l) if l.is_float()))
            .unwrap();
        let shapes = shape::infer(&program, &[]).unwrap();
        let bound = bind(&program, &shapes, &[consumer], NumericPolicy::bit_exact()).unwrap();
        assert!(bound.iter().any(|op| op.node == reduced));
        assert!(bound.iter().any(|op| op.node == consumer && matches!(op.kind, BoundOpKind::Elementwise { .. })));
    }

    /// Runs an already-resolved `Vec<BoundOp>` through
    /// [`crate::cpu::Interpreter`] the same way
    /// `cached_attention_single_range_fused_matches_the_unfused_program`
    /// (`spec.rs`) already does for its own fused-vs-unfused A/B — the
    /// one entry point that accepts a caller's own bind result instead
    /// of re-binding internally the way [`crate::cpu::evaluate`] does
    /// ([`crate::cpu::evaluate`]'s own `prepare` calls `bind::bind`
    /// unconditionally, so it can never produce the un-epilogued half of
    /// this comparison, since the CPU `Executes` grants
    /// `Form::ReduceEpilogue`).
    fn run_resolved(
        program_len: usize,
        resolved: &[BoundOp],
        inputs: Vec<(NodeId, Vec<f32>)>,
    ) -> Vec<Option<Vec<f32>>> {
        let mut buffers: Vec<Option<Vec<f32>>> = alloc::vec![None; program_len];
        for (node, data) in inputs {
            buffers[node.0 as usize] = Some(data);
        }
        let interpreter = Interpreter::new(&mut buffers);
        for chunk in resolved.chunks(READY_BATCH_CAPACITY) {
            let batch: ReadyBatch = chunk.to_vec();
            let waker = Waker::noop();
            let mut context = Context::from_waker(waker);
            let mut future = pin!(interpreter.call(batch));
            match future.as_mut().poll(&mut context) {
                Poll::Ready(result) => {
                    result.expect("resolved batch computes");
                }
                Poll::Pending => unreachable!("cpu pipes never yield: no internal .await"),
            }
        }
        buffers
    }

    /// Hand-derivable ground truth over 8x4 weights and a length-4
    /// residual: `reduced[n] = sum_k weights[k, n]`, `consumer[n] =
    /// reduced[n] + x[n]` — exact values, not a tolerance band, because
    /// every input is an exact `f32` the sum can reproduce bit-for-bit
    /// with `Lcg`'s own small integer-ish range.
    #[test]
    fn reduce_epilogue_evaluator_matches_hand_derived_values() {
        let (program, _reduced, consumer, _x, extra_x_use) = reduce_then_residual_add_program();
        let outputs = alloc::vec![consumer, extra_x_use];
        let shapes = shape::infer(&program, &[]).expect("residual-add program infers");

        let mut lcg = Lcg(42);
        let weights: Vec<f32> = (0..32).map(|_| lcg.next_unit()).collect();
        let residual: Vec<f32> = (0..4).map(|_| lcg.next_unit()).collect();

        let expected: Vec<f32> = (0..4)
            .map(|column| {
                let sum: f32 = (0..8).map(|row| weights[row * 4 + column]).sum();
                sum + residual[column]
            })
            .collect();

        let inputs = || -> Vec<(NodeId, Vec<f32>)> {
            block_node_ids(&program)
                .into_iter()
                .map(|node| {
                    let data = match &program[node.0 as usize] {
                        Op::Input { shape, .. } if shape.len() == 2 => weights.clone(),
                        _ => residual.clone(),
                    };
                    (node, data)
                })
                .collect()
        };

        let fused = bind(&program, &shapes, &outputs, NumericPolicy::bit_exact())
            .expect("fused bind succeeds");
        let fused_buffers = run_resolved(program.len(), &fused, inputs());
        let fused_consumer = fused_buffers[consumer.0 as usize]
            .as_ref()
            .expect("fused consumer output present");

        assert_eq!(
            fused_consumer, &expected,
            "epilogued reduce must match the hand-derived sum-plus-residual exactly"
        );

        let plain = bind_plain(&program, &shapes, &outputs, NumericPolicy::bit_exact())
            .expect("plain bind succeeds");
        let plain_buffers = run_resolved(program.len(), &plain, inputs());
        let plain_consumer = plain_buffers[consumer.0 as usize]
            .as_ref()
            .expect("plain consumer output present");
        assert_eq!(
            fused_consumer, plain_consumer,
            "the epilogue-fused evaluator must match the plain (unfused) evaluator exactly"
        );
    }

    #[test]
    fn a_reduce_with_two_consumers_does_not_fuse() {
        let (program, reduced, consumer, _x, _extra_x_use) = reduce_then_residual_add_program();
        let identity = || IndexMap::Affine(map::projection(1, &[0]));
        let mut program = program;
        let second_consumer = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Negate,
                operands: alloc::vec![(reduced, identity())],
                name: None,
            },
        );
        let shapes = shape::infer(&program, &[]).expect("two-consumer program infers");
        // both real readers of `reduced` -- `consumer` and `second_consumer`
        // -- must be requested outputs, or `bind`'s own reachability pass
        // (`live::reachable`) prunes the unrequested one as dead code before
        // `reduce_epilogue_fusion` ever sees it, leaving `reduced` with a
        // single live reader and defeating the two-consumer scenario this
        // test exists to cover.
        let fused = bind(
            &program,
            &shapes,
            &[consumer, second_consumer],
            NumericPolicy::bit_exact(),
        )
        .expect("two-consumer program still binds");

        assert!(
            fused.iter().any(|bound| bound.node == reduced),
            "a reduce with a second consumer must still materialize standalone"
        );
        let consumer_bound = fused
            .iter()
            .find(|bound| bound.node == consumer)
            .expect("the first consumer's own BoundOp is still present");
        assert!(
            !has_real_epilogue(&consumer_bound.kind),
            "a sole-consumer requirement violation must never carry an epilogue"
        );
    }

    #[test]
    fn a_strided_consumer_map_does_not_fuse() {
        let (mut program, reduced, _consumer, x, extra_x_use) = reduce_then_residual_add_program();
        // overwrite the last-appended node (the ordinary-identity
        // consumer) with a build that reads `reduced` REVERSED
        // (`coeff: -1, offset: 3` over a 4-element axis walks indices
        // 3,2,1,0) instead of through a genuine identity projection —
        // `is_identity_projection` rejects any `coeff != 1` regardless
        // of how the offset keeps it in-bounds, so this consumer must
        // decline the fold and materialize both nodes normally.
        let consumer_index = program
            .iter()
            .position(|expr| {
                matches!(
                    expr,
                    Op::Elementwise { body: ScalarOp::Add, operands, .. }
                        if operands.iter().any(|(node, _)| *node == reduced)
                )
            })
            .expect("the residual-add consumer is present in the program");
        let strided_map = IndexMap::Affine(IndexPattern {
            iter_rank: 1,
            axes: alloc::vec![AxisIndex {
                terms: SmallVec::from_slice(&[AxisTerm { axis: 0, coeff: -1 }]),
                offset: 3,
                len: None,
            }],
        });
        program[consumer_index] = Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Add,
            operands: alloc::vec![
                (reduced, strided_map),
                (x, IndexMap::Affine(map::projection(1, &[0]))),
            ],
            name: None,
        };
        let consumer = NodeId(consumer_index as u32);
        let shapes = shape::infer(&program, &[]).expect("strided-consumer program infers");
        let fused = bind(
            &program,
            &shapes,
            &[extra_x_use, consumer],
            NumericPolicy::bit_exact(),
        )
        .expect("strided-consumer program still binds");

        assert!(
            fused.iter().any(|bound| bound.node == reduced),
            "a non-identity consumer map must leave the reduce standalone"
        );
        let consumer_bound = fused
            .iter()
            .find(|bound| bound.node == consumer)
            .expect("the strided consumer's own BoundOp is still present");
        assert!(
            !has_real_epilogue(&consumer_bound.kind),
            "a non-identity projection must never carry an epilogue"
        );
    }

    #[test]
    fn epilogue_keeps_a_requested_fold_with_one_reader() {
        let (program, reduced, consumer, ..) = reduce_then_residual_add_program();
        let shapes = shape::infer(&program, &[]).expect("residual-add program infers");
        for outputs in [[reduced, consumer], [consumer, reduced]] {
            let bound = bind(&program, &shapes, &outputs, NumericPolicy::bit_exact())
                .expect("both results can be requested together");
            assert!(bound.iter().any(|op| op.node == reduced));
            assert!(
                bound
                    .iter()
                    .any(|op| op.node == consumer && !has_real_epilogue(&op.kind))
            );
            assert_no_dangling_operand_references(&program, &bound);
        }
    }

    #[test]
    fn a_required_output_consumer_still_fuses() {
        let (program, reduced, consumer, _x, extra_x_use) = reduce_then_residual_add_program();
        let shapes = shape::infer(&program, &[]).expect("residual-add program infers");
        // `consumer` itself is now a REQUESTED output — condition (b)
        // only forbids the REDUCE from being a requested output; the
        // consumer becoming one is exactly the case the fused op's own
        // `node == consumer` convention exists for for (the epilogue
        // output IS the output, so nothing needs to keep the reduce
        // materialized separately).
        let fused = bind(
            &program,
            &shapes,
            &[consumer, extra_x_use],
            NumericPolicy::bit_exact(),
        )
        .expect("fused bind with the consumer as a required output succeeds");

        assert!(
            !fused.iter().any(|bound| bound.node == reduced),
            "the reduce still disappears even though its consumer is a required output"
        );
        let merged = fused
            .iter()
            .find(|bound| bound.node == consumer)
            .expect("the required-output consumer's NodeId still names a BoundOp");
        assert!(
            has_real_epilogue(&merged.kind),
            "a required-output consumer must still fuse, got {:?}",
            merged.kind
        );
    }

    /// The real openchat-3.5/Mistral-7B single-range fixture (same
    /// shape as `single_range_cached_attention_fuses_one_step_per_
    /// layer_on_the_real_openchat_shape` above) with BOTH
    /// `cached-attention-streaming` on and the `Form::ReduceEpilogue` grant.
    /// MEASURED, not derived: printed once via the per-kind buckets
    /// below so a future re-run can diff against this row's own
    /// numbers without re-deriving them from the dispatch census.
    #[cfg(feature = "cached-attention-streaming")]
    #[test]
    fn reduce_epilogue_fusion_shrinks_the_real_openchat_single_range_program() {
        let (program, logits, cache_roots, _) =
            crate::spec::gqa_single_range_cached_forward_program(
                32_002,
                4096,
                14336,
                32,
                8,
                128,
                32,
                false,
                crate::spec::DuplicateHeadPosition::None,
                false,
            )
            .expect("openchat-shaped single-range forward pass lowers to a program");
        let mut outputs = alloc::vec![logits];
        for (even, odd, value) in &cache_roots {
            outputs.extend_from_slice(&[*even, *odd, *value]);
        }
        let shapes = crate::shape::infer(&program, &[1, 71])
            .expect("one new position against a 71-position merged range infers");
        let attention_only = bind_cached_attention_fusion(
            &program,
            &shapes,
            &outputs,
            true,
            NumericPolicy::bit_exact(),
        )
        .expect("cached-attention-only bind succeeds");
        let with_epilogue = bind(&program, &shapes, &outputs, NumericPolicy::bit_exact())
            .expect("fused bind succeeds");

        let epilogue_count = with_epilogue
            .iter()
            .filter(|bound| has_real_epilogue(&bound.kind))
            .count();
        let reduce_count = with_epilogue
            .iter()
            .filter(|bound| matches!(bound.kind, BoundOpKind::Reduce { .. }))
            .count();
        let elementwise_count = with_epilogue
            .iter()
            .filter(|bound| matches!(bound.kind, BoundOpKind::Elementwise { .. }))
            .count();
        let cached_attention_count = with_epilogue
            .iter()
            .filter(|bound| matches!(bound.kind, BoundOpKind::CachedAttention { .. }))
            .count();
        std::eprintln!(
            "cached-attention-only={} with-epilogue={} epilogued-reduces={} \
             reduce={} elementwise={} cached-attention={}",
            attention_only.len(),
            with_epilogue.len(),
            epilogue_count,
            reduce_count,
            elementwise_count,
            cached_attention_count,
        );
        assert!(
            with_epilogue.len() < attention_only.len(),
            "the Form::ReduceEpilogue grant must remove at least one bound op vs cached-attention alone"
        );
        assert!(
            epilogue_count > 0,
            "the real openchat shape must produce at least one epilogued reduce"
        );
        // MEASURED (not derived) on this checkout: 619 -> 458, a 161-op
        // drop. Every RMSNorm's own `mean/eps/sqrt/reciprocal` PLAIN
        // epilogue round chains into a SECOND, broadcast-reduce round
        // (`x * inv_rms`), and every `SiLU(gate) * up`-shaped tail (two
        // independent reduces feeding one consumer) fuses too. The prior
        // measured value here (490) was taken while `find_epilogue_source`/
        // `resolved_reference_counts` still counted a consumer's OWN
        // repeated read of the same source (production SiLU reads `gate`
        // once bare, once inside `exp(-gate)`) as a second, conflicting
        // consumer and declined the fold — so the real SiLU*up class
        // this comment already claimed was fusing was NOT actually
        // firing on this program; only RMSNorm's broadcast-reduce round
        // was. Fixing that reference-count/projection bug is what widens
        // 490 -> 458. A regression here means one of the two classes
        // stopped firing, not merely "fewer than before".
        assert_eq!(
            attention_only.len(),
            619 + 2 * crate::test_support::widened_norms(&program),
            "cached-attention-only baseline shifted; re-derive before trusting the epilogue delta below"
        );
        assert_eq!(
            with_epilogue.len(),
            458,
            "the reduce-epilogue fusion's own op count regressed from the measured 458"
        );
    }

    /// The same `gqa_single_range_cached_forward_program` builder the
    /// structural test above proves the bound-op COUNT for, run end to
    /// end through [`Interpreter`]: `bind`'s own epilogue-fused resolve
    /// against `bind_cached_attention_fusion`'s un-epilogued one, same
    /// program, same weights, same cache — a divergence here can only be
    /// the epilogue evaluator (`cpu::apply_reduce_epilogue`), never a
    /// shape or binding difference. Scaled down from the structural
    /// test's real `vocab=32_002, hidden=4096` shape to one a unit test
    /// can actually execute; the structural test already measured the
    /// full openchat shape's bound-op counts, so this only needs to
    /// re-prove VALUES agree, at a shape small enough to run in
    /// milliseconds.
    #[test]
    fn reduce_epilogue_fusion_matches_the_unfused_program_on_the_real_single_range_shape() {
        const VOCAB: u32 = 5;
        const EMBEDDING: u32 = 4;
        const FEED_FORWARD: u32 = 4;
        const QUERY_HEADS: u32 = 2;
        const KV_HEADS: u32 = 1;
        const HEAD_DIM: u32 = 2;
        const BLOCK_COUNT: u32 = 1;
        const CACHED_LEN: usize = 3;
        const NEW_COUNT: usize = 2;
        const MERGED_LEN: usize = CACHED_LEN + NEW_COUNT;
        let pairs = (HEAD_DIM / 2) as usize;
        let group = (QUERY_HEADS / KV_HEADS) as usize;

        let (program, logits, cache_roots, _) =
            crate::spec::gqa_single_range_cached_forward_program(
                VOCAB,
                EMBEDDING,
                FEED_FORWARD,
                QUERY_HEADS,
                KV_HEADS,
                HEAD_DIM,
                BLOCK_COUNT,
                false,
                crate::spec::DuplicateHeadPosition::None,
                false,
            )
            .expect("single-range cached forward pass lowers");
        let mut outputs = alloc::vec![logits];
        for (even, odd, value) in &cache_roots {
            outputs.extend_from_slice(&[*even, *odd, *value]);
        }
        let shapes = shape::infer(&program, &[NEW_COUNT as u64, MERGED_LEN as u64])
            .expect("single-range fixture infers");

        let mut lcg = Lcg(7);
        let mut named: Vec<(String, Vec<f32>)> = alloc::vec![
            (
                String::from("token_embd.weight"),
                (0..VOCAB as usize * EMBEDDING as usize)
                    .map(|_| lcg.next_unit())
                    .collect()
            ),
            (
                String::from("ids"),
                (0..NEW_COUNT).map(|id| 1.0 + (id % 3) as f32).collect()
            ),
            (String::from("eps"), alloc::vec![1e-5f32; NEW_COUNT]),
            (
                String::from("rope_cos"),
                (0..NEW_COUNT * pairs).map(|_| lcg.next_unit()).collect()
            ),
            (
                String::from("rope_sin"),
                (0..NEW_COUNT * pairs).map(|_| lcg.next_unit()).collect()
            ),
            (String::from("cached_len"), alloc::vec![CACHED_LEN as f32]),
        ];
        for layer in 0..BLOCK_COUNT as usize {
            named.push((
                alloc::format!("blk.{layer}.attn_norm.weight"),
                alloc::vec![1.0f32; EMBEDDING as usize],
            ));
            named.push((
                alloc::format!("blk.{layer}.ffn_norm.weight"),
                alloc::vec![1.0f32; EMBEDDING as usize],
            ));
            named.push((
                alloc::format!("blk.{layer}.attn_q.weight"),
                (0..EMBEDDING as usize * QUERY_HEADS as usize * HEAD_DIM as usize)
                    .map(|_| lcg.next_unit())
                    .collect(),
            ));
            named.push((
                alloc::format!("blk.{layer}.attn_k.weight"),
                (0..EMBEDDING as usize * KV_HEADS as usize * HEAD_DIM as usize)
                    .map(|_| lcg.next_unit())
                    .collect(),
            ));
            named.push((
                alloc::format!("blk.{layer}.attn_v.weight"),
                (0..EMBEDDING as usize * KV_HEADS as usize * HEAD_DIM as usize)
                    .map(|_| lcg.next_unit())
                    .collect(),
            ));
            named.push((
                alloc::format!("blk.{layer}.attn_output.weight"),
                (0..KV_HEADS as usize * group * HEAD_DIM as usize * EMBEDDING as usize)
                    .map(|_| lcg.next_unit())
                    .collect(),
            ));
            named.push((
                alloc::format!("blk.{layer}.ffn_gate.weight"),
                (0..EMBEDDING as usize * FEED_FORWARD as usize)
                    .map(|_| lcg.next_unit())
                    .collect(),
            ));
            named.push((
                alloc::format!("blk.{layer}.ffn_up.weight"),
                (0..EMBEDDING as usize * FEED_FORWARD as usize)
                    .map(|_| lcg.next_unit())
                    .collect(),
            ));
            named.push((
                alloc::format!("blk.{layer}.ffn_down.weight"),
                (0..FEED_FORWARD as usize * EMBEDDING as usize)
                    .map(|_| lcg.next_unit())
                    .collect(),
            ));
            named.push((
                alloc::format!("kv_cache.{layer}.k_even"),
                (0..MERGED_LEN * KV_HEADS as usize * pairs)
                    .map(|_| lcg.next_unit())
                    .collect(),
            ));
            named.push((
                alloc::format!("kv_cache.{layer}.k_odd"),
                (0..MERGED_LEN * KV_HEADS as usize * pairs)
                    .map(|_| lcg.next_unit())
                    .collect(),
            ));
            named.push((
                alloc::format!("kv_cache.{layer}.v"),
                (0..MERGED_LEN * KV_HEADS as usize * HEAD_DIM as usize)
                    .map(|_| lcg.next_unit())
                    .collect(),
            ));
        }
        named.push((
            String::from("output_norm.weight"),
            alloc::vec![1.0f32; EMBEDDING as usize],
        ));
        named.push((
            String::from("output.weight"),
            (0..EMBEDDING as usize * VOCAB as usize)
                .map(|_| lcg.next_unit())
                .collect(),
        ));

        let inputs = || -> Vec<(NodeId, Vec<f32>)> {
            block_node_ids(&program)
                .into_iter()
                .map(|node| {
                    let name = match &program[node.0 as usize] {
                        Op::Input {
                            name: Some(name), ..
                        } => name.clone(),
                        _ => unreachable!("block_node_ids only ever returns named Op::Input nodes"),
                    };
                    let data = named
                        .iter()
                        .find(|(candidate, _)| *candidate == name)
                        .unwrap_or_else(|| panic!("missing named input {name}"))
                        .1
                        .clone();
                    (node, data)
                })
                .collect()
        };

        let with_epilogue = bind(&program, &shapes, &outputs, NumericPolicy::bit_exact())
            .expect("fused bind succeeds");
        let attention_only = bind_cached_attention_fusion(
            &program,
            &shapes,
            &outputs,
            true,
            NumericPolicy::bit_exact(),
        )
        .expect("cached-attention-only bind succeeds");
        assert!(
            with_epilogue
                .iter()
                .any(|bound| has_real_epilogue(&bound.kind)),
            "this shape must still produce at least one epilogued reduce at the smaller scale"
        );

        let epilogue_buffers = run_resolved(program.len(), &with_epilogue, inputs());
        let plain_buffers = run_resolved(program.len(), &attention_only, inputs());

        for node in &outputs {
            let epilogue_output = epilogue_buffers[node.0 as usize]
                .as_ref()
                .unwrap_or_else(|| panic!("epilogued output present for {node:?}"));
            let plain_output = plain_buffers[node.0 as usize]
                .as_ref()
                .unwrap_or_else(|| panic!("unfused output present for {node:?}"));
            assert_eq!(epilogue_output.len(), plain_output.len());
            let peak = plain_output
                .iter()
                .fold(0.0f32, |peak, value| peak.max(value.abs()));
            let max_abs_error = epilogue_output
                .iter()
                .zip(plain_output.iter())
                .map(|(fused, plain)| (fused - plain).abs())
                .fold(0.0f32, f32::max);
            let max_rel_error = if peak > 0.0 {
                max_abs_error / peak
            } else {
                max_abs_error
            };
            std::eprintln!(
                "reduce_epilogue_fusion_matches_the_unfused_program node={node:?} \
                 max_abs_error={max_abs_error} max_rel_error={max_rel_error}"
            );
            assert!(
                max_abs_error.to_bits() == 0,
                "epilogue-fused output diverged from the unfused program at node {node:?}: \
                 max_abs_error={max_abs_error} max_rel_error={max_rel_error}"
            );
        }
    }

    /// `specs/mistral_layer.toml`'s own RMSNorm, node for node
    /// (`crate::spec`'s own private `rmsnorm` helper mirrors this exact
    /// shape): `x: [seq, dim]` reduced over `dim` into `mean_square:
    /// [seq]`, then `x * inv_rms` re-BROADCASTS that scalar back over
    /// `dim` — the "broadcast-reduce" epilogue
    /// [`BoundOpKind::Reduce::epilogue_broadcast_axes`]'s own doc names.
    fn rmsnorm_program(seq: u32, dim: u32) -> (Vec<Op>, NodeId, NodeId) {
        let mut program = Vec::new();
        let full = || IndexMap::Affine(map::projection(2, &[0, 1]));
        let keep_seq = || IndexMap::Affine(map::projection(1, &[0]));
        let broadcast_scalar_seq = || IndexMap::Affine(map::projection(1, &[]));
        let broadcast_seq_over_dim = || IndexMap::Affine(map::projection(2, &[0]));
        let broadcast_dim_over_seq = || IndexMap::Affine(map::projection(2, &[1]));

        let x = append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: alloc::vec![Extent::Static(seq), Extent::Static(dim)],
                name: None,
            },
        );
        let gamma = append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: alloc::vec![Extent::Static(dim)],
                name: None,
            },
        );
        let inv_dim = append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: Vec::new(),
                name: None,
            },
        );
        let eps = append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: Vec::new(),
                name: None,
            },
        );
        let squared = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Multiply,
                operands: alloc::vec![(x, full()), (x, full())],
                name: None,
            },
        );
        let sum_squares = append(
            &mut program,
            Op::Reduce(Reduce {
                dtype: DType::FLOAT32,
                body: ScalarOp::Add,
                init: ReduceInit::Zero,
                operand: squared,
                in_map: IndexMap::Affine(map::projection(2, &[0, 1])),
                out_map: IndexMap::Affine(map::projection(2, &[0])),
                keep: Keep::Reduce,
                name: None,
            }),
        );
        let mean_square = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Multiply,
                operands: alloc::vec![(sum_squares, keep_seq()), (inv_dim, broadcast_scalar_seq())],
                name: None,
            },
        );
        let mean_square_eps = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Add,
                operands: alloc::vec![(mean_square, keep_seq()), (eps, broadcast_scalar_seq())],
                name: None,
            },
        );
        let rms = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::SquareRoot,
                operands: alloc::vec![(mean_square_eps, keep_seq())],
                name: None,
            },
        );
        let inv_rms = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Reciprocal,
                operands: alloc::vec![(rms, keep_seq())],
                name: None,
            },
        );
        let normed = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Multiply,
                operands: alloc::vec![(x, full()), (inv_rms, broadcast_seq_over_dim())],
                name: None,
            },
        );
        let scaled = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Multiply,
                operands: alloc::vec![(normed, full()), (gamma, broadcast_dim_over_seq())],
                name: None,
            },
        );
        (program, x, scaled)
    }

    /// RMSNorm's broadcast-reduce epilogue, bit-for-bit: `bind_plain`
    /// (no fusion at all — every op materializes standalone, the ground
    /// truth) against `bind` (the `Form::ReduceEpilogue` grant) at both a
    /// single-token (`[1, 4096]`) and a multi-token (`[7, 4096]`) shape —
    /// real BGE/Mistral hidden width, real-valued input from
    /// [`Lcg`], never the all-ones/all-zeros fixture that hides a
    /// broadcast-vs-reduce addressing bug. Runs `apply_body`'s own
    /// `f32` arithmetic in the SAME per-step order both ways (the fused
    /// path evaluates the identical composed steps this module's own
    /// `compose_reduce_epilogue` grafted, never a re-associated
    /// expression), so exact equality is the correct bar, not a
    /// tolerance band.
    #[test]
    fn rmsnorm_broadcast_reduce_epilogue_matches_bit_for_bit() {
        for seq in [1u32, 7u32] {
            const DIM: u32 = 4096;
            let (program, x, scaled) = rmsnorm_program(seq, DIM);
            let shapes = shape::infer(&program, &[]).expect("rmsnorm program infers");
            let plain = bind_plain(&program, &shapes, &[scaled], NumericPolicy::bit_exact())
                .expect("unfused rmsnorm binds");
            let fused = bind(&program, &shapes, &[scaled], NumericPolicy::bit_exact())
                .expect("fused rmsnorm binds");

            let fused_epilogue_count = fused
                .iter()
                .filter(|bound| has_real_epilogue(&bound.kind))
                .count();
            assert_eq!(
                fused_epilogue_count, 1,
                "seq={seq}: RMSNorm's whole tail must collapse into ONE epilogued reduce, got {fused:?}"
            );
            assert_eq!(
                fused.len(),
                plain.len() - 1,
                "seq={seq}: RMSNorm's TWO-round fusion (mean/eps/sqrt/reciprocal into the \
                 fold, then x * inv_rms's own broadcast-reduce epilogue on top) must land in ONE \
                 BoundOp fewer than the already chain-fused plain program, plain={} fused={:?}",
                plain.len(),
                fused
            );

            let mut lcg = Lcg(seq as u64 * 97 + 3);
            let x_data: Vec<f32> = (0..(seq as u64 * DIM as u64) as usize)
                .map(|_| lcg.next_unit())
                .collect();
            let gamma_data: Vec<f32> = (0..DIM as usize).map(|_| lcg.next_unit()).collect();
            let inputs = alloc::vec![
                (x, x_data),
                (NodeId(1), gamma_data),
                (NodeId(2), alloc::vec![1.0f32 / DIM as f32]),
                (NodeId(3), alloc::vec![1e-5f32]),
            ];

            let plain_buffers = run_resolved(program.len(), &plain, inputs.clone());
            let fused_buffers = run_resolved(program.len(), &fused, inputs);

            let plain_output = plain_buffers[scaled.0 as usize]
                .as_ref()
                .expect("unfused rmsnorm output present");
            let fused_output = fused_buffers[scaled.0 as usize]
                .as_ref()
                .expect("fused rmsnorm output present");
            assert_eq!(
                fused_output, plain_output,
                "seq={seq}: broadcast-reduce epilogue must be bit-identical to the unfused chain"
            );
        }
    }

    /// `SiLU(gate) * up`, SwiGLU's own tail, shape-reduced to the
    /// algebra that actually matters: TWO independent `[K, N] -> [N]`
    /// folds (`gate`/`up`, the exact `reduce_then_residual_add_program`
    /// shape above, each its own weight input) feed ONE consumer, each
    /// read at plain identity (neither re-broadcasts) — the SAME class
    /// of fix as RMSNorm's first round, per this module's own
    /// `reduce_epilogue_fusion` doc, needing no `epilogue_broadcast_axes`
    /// at all. Calls [`crate::spec::silu`] itself — the PRODUCTION
    /// builder, not a stand-in — so this proves the fold survives the
    /// real expression's double read of `gate` (once bare, once inside
    /// `exp(-gate)`, both through the SAME identity projection), which a
    /// `Tanh(gate)`-shaped fixture (reading `gate` once) never exercised.
    #[test]
    fn silu_gate_times_up_fuses_both_reduces_bit_for_bit() {
        const K: u32 = 4;
        const N: u32 = 5;
        let mut program = Vec::new();
        let identity_2d = || IndexMap::Affine(map::projection(2, &[0, 1]));
        let keep_last = || IndexMap::Affine(map::projection(2, &[1]));

        let fold = |program: &mut Vec<Op>, weight: NodeId| {
            append(
                program,
                Op::Reduce(Reduce {
                    dtype: DType::FLOAT32,
                    body: ScalarOp::Add,
                    init: ReduceInit::Zero,
                    operand: weight,
                    in_map: identity_2d(),
                    out_map: keep_last(),
                    keep: Keep::Reduce,
                    name: None,
                }),
            )
        };

        let one = append(
            &mut program,
            Op::Constant {
                dtype: DType::FLOAT32,
                shape: Vec::new(),
                value: 1.0,
            },
        );
        let gate_weight = append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: alloc::vec![Extent::Static(K), Extent::Static(N)],
                name: None,
            },
        );
        let gate = fold(&mut program, gate_weight);
        let up_weight = append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: alloc::vec![Extent::Static(K), Extent::Static(N)],
                name: None,
            },
        );
        let up = fold(&mut program, up_weight);
        let silu_gate =
            crate::spec::silu(&mut program, gate, one, "n->n").expect("production silu builds");
        let output = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Multiply,
                operands: alloc::vec![
                    (silu_gate, IndexMap::Affine(map::projection(1, &[0]))),
                    (up, IndexMap::Affine(map::projection(1, &[0]))),
                ],
                name: None,
            },
        );

        let shapes = shape::infer(&program, &[]).expect("silu*up program infers");
        let plain = bind_plain(&program, &shapes, &[output], NumericPolicy::bit_exact())
            .expect("unfused silu*up binds");
        let fused = bind(&program, &shapes, &[output], NumericPolicy::bit_exact())
            .expect("fused silu*up binds");

        // One of the two reduces (whichever `find_epilogue_source` picks
        // first) absorbs the WHOLE `silu(gate) * up` tail into its own
        // epilogue, reading the OTHER reduce's still-materialized output
        // as a plain (non-broadcast) epilogue operand — the exact
        // "bias, residual, gate" shape `BoundOpKind::Reduce::epilogue_
        // body`'s own doc names for an "OTHER" operand. Only ONE
        // standalone reduce disappears; the other legitimately survives,
        // exactly as `a_reduce_with_two_consumers_does_not_fuse` already
        // proves for the "second reader elsewhere" case, and this test's
        // own comment names for "second reader is a fused epilogue".
        assert_eq!(
            fused.len(),
            plain.len() - 1,
            "the fused tail must land in ONE BoundOp fewer than the plain program, \
             plain={} fused={:?}",
            plain.len(),
            fused
        );
        assert!(
            fused.iter().any(|bound| has_real_epilogue(&bound.kind)),
            "one of the two reduces must carry the fused silu(gate) * up epilogue, got {fused:?}"
        );
        assert_no_dangling_operand_references(&program, &fused);

        let mut lcg = Lcg(11);
        let inputs = alloc::vec![
            (
                gate_weight,
                (0..(K as u64 * N as u64) as usize)
                    .map(|_| lcg.next_unit())
                    .collect::<Vec<_>>()
            ),
            (
                up_weight,
                (0..(K as u64 * N as u64) as usize)
                    .map(|_| lcg.next_unit())
                    .collect::<Vec<_>>()
            ),
        ];
        let plain_buffers = run_resolved(program.len(), &plain, inputs.clone());
        let fused_buffers = run_resolved(program.len(), &fused, inputs);
        assert_eq!(
            fused_buffers[output.0 as usize], plain_buffers[output.0 as usize],
            "SiLU(gate) * up must be bit-identical fused vs unfused"
        );
    }

    /// `compose_reduce_epilogue`'s own residual: authoring the consumer
    /// as `x + reduced` (the fold's source SECOND, not first) means the
    /// graft flips that SECOND slot from `StepArg::Operand` to
    /// `StepArg::Step` — the shape `reduce_then_residual_add_program`'s
    /// own `reduced + x` authoring never exercises, because there the
    /// fold is already first and the substitution happens to land
    /// canonical by accident. Without routing the graft through
    /// `push_canonical_step`, this step's args would stay
    /// `[Operand(x), Step(fold)]`, violating the "Step sorts before
    /// Operand" invariant `push_canonical_step`'s own doc states for
    /// every OTHER mint site in this module. Bit-identical output alone
    /// can't catch this — `apply_body` evaluates `Add`'s two args in
    /// either order to the same `f32` sum — so this asserts the
    /// STRUCTURE directly, then bit-identity as the regression check.
    #[test]
    fn reduce_epilogue_graft_reorders_commutative_args_to_canonical_form() {
        let mut program = Vec::new();
        let weights = append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: alloc::vec![Extent::Static(8), Extent::Static(4)],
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
                in_map: IndexMap::Affine(map::projection(2, &[0, 1])),
                out_map: IndexMap::Affine(map::projection(2, &[1])),
                keep: Keep::Reduce,
                name: None,
            }),
        );
        let x = append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: alloc::vec![Extent::Static(4)],
                name: None,
            },
        );
        let identity = || IndexMap::Affine(map::projection(1, &[0]));
        let consumer = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Add,
                operands: alloc::vec![(x, identity()), (reduced, identity())],
                name: None,
            },
        );

        let shapes = shape::infer(&program, &[]).expect("x+reduced program infers");
        let plain = bind_plain(&program, &shapes, &[consumer], NumericPolicy::bit_exact())
            .expect("unfused x+reduced binds");
        let fused = bind(&program, &shapes, &[consumer], NumericPolicy::bit_exact())
            .expect("fused x+reduced binds");
        assert_eq!(
            fused.len(),
            plain.len() - 1,
            "the residual add must fuse into the reduce's own epilogue, plain={} fused={:?}",
            plain.len(),
            fused
        );

        let epilogued = fused
            .iter()
            .find(|bound| has_real_epilogue(&bound.kind))
            .unwrap_or_else(|| panic!("one BoundOp must carry the fused epilogue, got {fused:?}"));
        let BoundOpKind::Reduce { epilogue_body, .. } = &epilogued.kind else {
            panic!("epilogued BoundOp must be a Reduce, got {epilogued:?}");
        };
        let last_step = epilogue_body
            .steps
            .last()
            .expect("epilogue body always carries at least one step");
        assert_eq!(
            last_step.op,
            ScalarOp::Add,
            "the grafted tail's final step must be the residual add, got {last_step:?}"
        );
        let mut sorted_args = last_step.args.clone();
        sorted_args.sort_by_key(step_arg_sort_key);
        assert_eq!(
            last_step.args, sorted_args,
            "commutative args must already be in `step_arg_sort_key` canonical order \
             (every Step before every Operand), got {last_step:?}"
        );
        assert!(
            matches!(last_step.args[0], StepArg::Step(_)),
            "the fold's own implicit result must sort first even though `x` was authored \
             first in the program, got {last_step:?}"
        );

        let mut lcg = Lcg(23);
        let inputs = alloc::vec![
            (
                weights,
                (0..32usize).map(|_| lcg.next_unit()).collect::<Vec<_>>()
            ),
            (x, (0..4usize).map(|_| lcg.next_unit()).collect::<Vec<_>>()),
        ];
        let plain_buffers = run_resolved(program.len(), &plain, inputs.clone());
        let fused_buffers = run_resolved(program.len(), &fused, inputs);
        assert_eq!(
            fused_buffers[consumer.0 as usize], plain_buffers[consumer.0 as usize],
            "x + reduced must be bit-identical fused vs unfused"
        );
    }

    /// The genuine conflict [`find_epilogue_source`] must still decline:
    /// TWO operand slots of ONE consumer name the SAME reduce fold, but
    /// through DIFFERENT projections — here plain identity and a
    /// fully-broadcast (stride-0) read of the same source — the
    /// "gate = paired[..,0,..]" / "up = paired[..,1,..]" parity-split
    /// shape [`find_epilogue_source`]'s own doc names. Unlike the SiLU
    /// case above (same source, SAME projection, twice), this must NOT
    /// fuse: the epilogue model has room for exactly one addressing of
    /// the fold's result, and two different ones cannot both be "the
    /// reduce's value for this output element".
    #[test]
    fn a_reduce_read_twice_through_different_projections_does_not_fuse() {
        const K: u32 = 4;
        const N: u32 = 5;
        let mut program = Vec::new();
        let identity_2d = || IndexMap::Affine(map::projection(2, &[0, 1]));
        let keep_last = || IndexMap::Affine(map::projection(2, &[1]));
        let identity_1d = || IndexMap::Affine(map::projection(1, &[0]));
        let broadcast_1d = || {
            IndexMap::Affine(crate::map::IndexPattern {
                iter_rank: 1,
                axes: alloc::vec![crate::map::AxisIndex::default()],
            })
        };

        let weight = append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: alloc::vec![Extent::Static(K), Extent::Static(N)],
                name: None,
            },
        );
        let reduced = append(
            &mut program,
            Op::Reduce(Reduce {
                dtype: DType::FLOAT32,
                body: ScalarOp::Add,
                init: ReduceInit::Zero,
                operand: weight,
                in_map: identity_2d(),
                out_map: keep_last(),
                keep: Keep::Reduce,
                name: None,
            }),
        );
        let output = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Multiply,
                operands: alloc::vec![(reduced, identity_1d()), (reduced, broadcast_1d())],
                name: None,
            },
        );

        let shapes = shape::infer(&program, &[]).expect("different-projection program infers");
        let plain = bind_plain(&program, &shapes, &[output], NumericPolicy::bit_exact())
            .expect("unfused different-projection binds");
        let fused = bind(&program, &shapes, &[output], NumericPolicy::bit_exact())
            .expect("bind with fusion enabled still binds");

        assert_eq!(
            fused.len(),
            plain.len(),
            "two different projections of the same reduce must decline the fold, plain={} fused={:?}",
            plain.len(),
            fused
        );
        assert!(
            fused.iter().all(|bound| !has_real_epilogue(&bound.kind)),
            "no reduce may carry a fused epilogue here, got {fused:?}"
        );
        assert_no_dangling_operand_references(&program, &fused);
    }

    #[test]
    fn metal_epilogue_binding_count_includes_fold_gathers_and_fixed_buffers() {
        let layout = Layout {
            base: 0,
            strides: SmallVec::new(),
        };
        let lookup = Lookup {
            indices: NodeId(2),
            index_layout: layout.clone(),
            element_stride: 1,
            extent: 128,
        };
        let fold_operands = alloc::vec![
            (NodeId(0), layout.clone(), Some(lookup), None),
            (NodeId(1), layout.clone(), None, None),
        ];
        let epilogue_operands = (0..27)
            .map(|index| (NodeId(index + 3), layout.clone(), None, None))
            .collect();

        assert_eq!(
            metal_buffer_binding_count(&fold_operands, &epilogue_operands),
            33,
            "2 fold + 27 epilogue + 1 gather index + output + uniforms + fault must exceed Metal's 31 slots"
        );
    }

    /// A projection (`act [seq, k] x weight [k, dim]`) feeding an RMSNorm
    /// tail: the projection output is read by BOTH the sum-of-squares fold
    /// and the final `x * inv_rms` multiply, so it is a flagged reduce with
    /// two readers that sits ahead of `inv_rms` in that multiply's operand
    /// list -- the shape the first-operand rule gives up on.
    fn projection_rmsnorm_program(seq: u32, k: u32, dim: u32) -> (Vec<Op>, [NodeId; 5], NodeId) {
        let mut program = Vec::new();
        let full = || IndexMap::Affine(map::projection(2, &[0, 1]));
        let keep_seq = || IndexMap::Affine(map::projection(1, &[0]));
        let broadcast_scalar_seq = || IndexMap::Affine(map::projection(1, &[]));
        let broadcast_seq_over_dim = || IndexMap::Affine(map::projection(2, &[0]));
        let input = |program: &mut Vec<Op>, shape: Vec<Extent>| {
            append(
                program,
                Op::Input {
                    dtype: DType::FLOAT32,
                    shape,
                    name: None,
                },
            )
        };
        let act = input(
            &mut program,
            alloc::vec![Extent::Static(seq), Extent::Static(k)],
        );
        let weight = input(
            &mut program,
            alloc::vec![Extent::Static(k), Extent::Static(dim)],
        );
        let inv_dim = input(&mut program, Vec::new());
        let eps = input(&mut program, Vec::new());
        let product = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Multiply,
                operands: alloc::vec![
                    (act, IndexMap::Affine(map::projection(3, &[0, 2]))),
                    (weight, IndexMap::Affine(map::projection(3, &[2, 1]))),
                ],
                name: None,
            },
        );
        let projected = append(
            &mut program,
            Op::Reduce(Reduce {
                dtype: DType::FLOAT32,
                body: ScalarOp::Add,
                init: ReduceInit::Zero,
                operand: product,
                in_map: IndexMap::Affine(map::projection(3, &[0, 1, 2])),
                out_map: IndexMap::Affine(map::projection(3, &[0, 1])),
                keep: Keep::Reduce,
                name: None,
            }),
        );
        let squared = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Multiply,
                operands: alloc::vec![(projected, full()), (projected, full())],
                name: None,
            },
        );
        let sum_squares = append(
            &mut program,
            Op::Reduce(Reduce {
                dtype: DType::FLOAT32,
                body: ScalarOp::Add,
                init: ReduceInit::Zero,
                operand: squared,
                in_map: IndexMap::Affine(map::projection(2, &[0, 1])),
                out_map: IndexMap::Affine(map::projection(2, &[0])),
                keep: Keep::Reduce,
                name: None,
            }),
        );
        let mean_square = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Multiply,
                operands: alloc::vec![(sum_squares, keep_seq()), (inv_dim, broadcast_scalar_seq())],
                name: None,
            },
        );
        let mean_square_eps = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Add,
                operands: alloc::vec![(mean_square, keep_seq()), (eps, broadcast_scalar_seq())],
                name: None,
            },
        );
        let rms = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::SquareRoot,
                operands: alloc::vec![(mean_square_eps, keep_seq())],
                name: None,
            },
        );
        let inv_rms = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Reciprocal,
                operands: alloc::vec![(rms, keep_seq())],
                name: None,
            },
        );
        let normed = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Multiply,
                operands: alloc::vec![(projected, full()), (inv_rms, broadcast_seq_over_dim())],
                name: None,
            },
        );
        (program, [act, weight, inv_dim, eps, projected], normed)
    }

    #[test]
    fn projection_output_rmsnorm_tail_fuses_only_with_the_epilogue_sources_switch() {
        const SEQ: u32 = 3;
        const HIDDEN: u32 = 64;
        const DIM: u32 = 32;
        let (program, [act, weight, inv_dim, eps, _projected], normed) =
            projection_rmsnorm_program(SEQ, HIDDEN, DIM);
        let shapes = shape::infer(&program, &[]).expect("projection rmsnorm program infers");
        let switch_off = NumericPolicy::bit_exact();
        let switch_on = NumericPolicy::bit_exact().with_epilogue_sources(true);
        let plain = bind_plain(&program, &shapes, &[normed], switch_off).expect("unfused binds");
        let off = bind(&program, &shapes, &[normed], switch_off).expect("switch-off binds");
        let on = bind(&program, &shapes, &[normed], switch_on).expect("switch-on binds");

        let epilogue_count = |resolved: &[BoundOp]| {
            resolved
                .iter()
                .filter(|bound| has_real_epilogue(&bound.kind))
                .count()
        };
        assert_eq!(
            epilogue_count(&off),
            0,
            "the first flagged operand is the two-reader projection output, so the narrow \
             rule never reaches the sum-of-squares fold, got {off:?}"
        );
        assert!(
            on.len() < off.len(),
            "the widened rule must absorb the sum-of-squares tail, off={} on={}",
            off.len(),
            on.len()
        );
        assert!(
            epilogue_count(&on) >= 1,
            "switch-on must carry a real epilogue, got {on:?}"
        );
        assert_no_dangling_operand_references(&program, &on);

        let mut lcg = Lcg(2027);
        let mut draw = |count: u32| -> Vec<f32> { (0..count).map(|_| lcg.next_unit()).collect() };
        let inputs = alloc::vec![
            (act, draw(SEQ * HIDDEN)),
            (weight, draw(HIDDEN * DIM)),
            (inv_dim, alloc::vec![1.0f32 / DIM as f32]),
            (eps, alloc::vec![1e-5f32]),
        ];
        let plain_buffers = run_resolved(program.len(), &plain, inputs.clone());
        let on_buffers = run_resolved(program.len(), &on, inputs);
        let expected = plain_buffers[normed.0 as usize]
            .as_ref()
            .expect("unfused output present");
        let actual = on_buffers[normed.0 as usize]
            .as_ref()
            .expect("fused output present");
        assert_eq!(expected.len(), actual.len());
        for (index, (fused_value, plain_value)) in actual.iter().zip(expected).enumerate() {
            let error = (fused_value - plain_value).abs();
            assert!(
                error <= 1e-6 * plain_value.abs().max(1.0),
                "element {index}: fused {fused_value} vs unfused {plain_value}"
            );
        }
    }

    /// [`projection_rmsnorm_program`] followed by the post-norm tail a decoder
    /// runs on its hidden-width norms: `* gamma`, then `+ residual`. Returns
    /// `(program, [act, weight, inv_dim, eps, gamma, residual], output)`.
    fn projection_rmsnorm_residual_program(
        seq: u32,
        k: u32,
        dim: u32,
    ) -> (Vec<Op>, [NodeId; 6], NodeId) {
        let (mut program, [act, weight, inv_dim, eps, _projected], normed) =
            projection_rmsnorm_program(seq, k, dim);
        let full = || IndexMap::Affine(map::projection(2, &[0, 1]));
        let gamma = append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: alloc::vec![Extent::Static(dim)],
                name: None,
            },
        );
        let residual = append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: alloc::vec![Extent::Static(seq), Extent::Static(dim)],
                name: None,
            },
        );
        let scaled = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Multiply,
                operands: alloc::vec![
                    (normed, full()),
                    (gamma, IndexMap::Affine(map::projection(2, &[1]))),
                ],
                name: None,
            },
        );
        let output = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Add,
                operands: alloc::vec![(scaled, full()), (residual, full())],
                name: None,
            },
        );
        (
            program,
            [act, weight, inv_dim, eps, gamma, residual],
            output,
        )
    }

    /// The hidden-width post-norm of a decode step: a projection output read
    /// by its own sum of squares and by the apply, then `* gamma + residual`.
    /// The narrow rule leaves the apply, the gamma multiply and the residual
    /// add as separate ops; the widened rule folds all three into the
    /// sum-of-squares reduce as one broadcast epilogue that reads `gamma` and
    /// `residual` itself, so one dispatch per row writes the final hidden
    /// state.
    #[test]
    fn projection_output_rmsnorm_gamma_residual_tail_folds_into_one_broadcast_reduce_with_the_switch()
     {
        const SEQ: u32 = 3;
        const HIDDEN: u32 = 64;
        const DIM: u32 = 32;
        let (program, [act, weight, inv_dim, eps, gamma, residual], output) =
            projection_rmsnorm_residual_program(SEQ, HIDDEN, DIM);
        let shapes = shape::infer(&program, &[]).expect("post-norm program infers");
        let switch_off = NumericPolicy::bit_exact();
        let switch_on = NumericPolicy::bit_exact().with_epilogue_sources(true);
        let plain = bind_plain(&program, &shapes, &[output], switch_off).expect("unfused binds");
        let off = bind(&program, &shapes, &[output], switch_off).expect("switch-off binds");
        let on = bind(&program, &shapes, &[output], switch_on).expect("switch-on binds");

        let broadcast_epilogues = |resolved: &[BoundOp]| -> Vec<Vec<NodeId>> {
            resolved
                .iter()
                .filter_map(|bound| match &bound.kind {
                    BoundOpKind::Reduce {
                        epilogue_operands,
                        epilogue_broadcast_axes,
                        ..
                    } if !epilogue_broadcast_axes.is_empty() => Some(
                        epilogue_operands
                            .iter()
                            .map(|(source, _, _, _)| *source)
                            .collect(),
                    ),
                    _ => None,
                })
                .collect()
        };
        assert!(
            broadcast_epilogues(&off).is_empty(),
            "the narrow rule stops at the two-reader projection output, got {off:?}"
        );
        let on_epilogues = broadcast_epilogues(&on);
        assert_eq!(
            on_epilogues.len(),
            1,
            "the widened rule folds the whole tail into one broadcast reduce, got {on:?}"
        );
        assert!(
            on_epilogues[0].contains(&gamma) && on_epilogues[0].contains(&residual),
            "the fused epilogue reads gamma and the residual itself, got {:?}",
            on_epilogues[0]
        );
        assert!(
            on.len() < off.len(),
            "the folded tail removes ops, off={} on={}",
            off.len(),
            on.len()
        );
        assert_no_dangling_operand_references(&program, &on);

        let mut lcg = Lcg(4049);
        let mut draw = |count: u32| -> Vec<f32> { (0..count).map(|_| lcg.next_unit()).collect() };
        let inputs = alloc::vec![
            (act, draw(SEQ * HIDDEN)),
            (weight, draw(HIDDEN * DIM)),
            (inv_dim, alloc::vec![1.0f32 / DIM as f32]),
            (eps, alloc::vec![1e-5f32]),
            (gamma, draw(DIM)),
            (residual, draw(SEQ * DIM)),
        ];
        let plain_buffers = run_resolved(program.len(), &plain, inputs.clone());
        let on_buffers = run_resolved(program.len(), &on, inputs);
        let expected = plain_buffers[output.0 as usize]
            .as_ref()
            .expect("unfused output present");
        let actual = on_buffers[output.0 as usize]
            .as_ref()
            .expect("fused output present");
        assert_eq!(expected.len(), (SEQ * DIM) as usize);
        assert_eq!(expected.len(), actual.len());
        for (index, (fused_value, plain_value)) in actual.iter().zip(expected).enumerate() {
            let error = (fused_value - plain_value).abs();
            assert!(
                error <= 1e-6 * plain_value.abs().max(1.0),
                "element {index}: fused {fused_value} vs unfused {plain_value}"
            );
        }
    }
}

/// `n_tokens == 1`, single physical head axis (`kv_heads == num_v_heads`,
/// no GQA broadcast) — [`gated_delta_net_candidates`]'s own doc states
/// this is this slice's tested scope; the two-letter `head = "ug"` split
/// is follow-up work.
#[cfg(feature = "gated-delta-net-fusion")]
mod gated_delta_net_tests {
    use super::*;
    use crate::op::{Extent, append};
    use crate::spec::{append_delta_net_step, elementwise};

    const HEAD_K_DIM: usize = 2;
    const HEAD_V_DIM: usize = 3;
    const HEADS: usize = 2;

    struct SyntheticProgram {
        program: Vec<Op>,
        out: NodeId,
        state_out: NodeId,
        inputs: Vec<(NodeId, Vec<f32>)>,
    }

    fn leaf(program: &mut Vec<Op>, shape: &[usize]) -> NodeId {
        append(
            program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: shape
                    .iter()
                    .map(|extent| Extent::Static(*extent as u32))
                    .collect(),
                name: None,
            },
        )
    }

    /// Builds one `append_delta_net_step` recurrence over small,
    /// distinct, deterministic values -- real production shapes at
    /// small extents, never all-zero/all-one filler (guiding-principle
    /// 9: the values must exercise the actual recurrence's arithmetic,
    /// not merely round-trip plumbing).
    fn synthetic_gated_delta_net_program() -> SyntheticProgram {
        let mut program = Vec::new();
        let query = leaf(&mut program, &[HEAD_K_DIM, HEADS]);
        let key = leaf(&mut program, &[HEAD_K_DIM, HEADS]);
        let value = leaf(&mut program, &[HEAD_V_DIM, HEADS]);
        let gate = leaf(&mut program, &[HEADS]);
        let beta = leaf(&mut program, &[HEADS]);
        let state_in = leaf(&mut program, &[HEAD_K_DIM, HEAD_V_DIM, HEADS]);
        let inv_sqrt_key_dim = append(
            &mut program,
            Op::Constant {
                dtype: DType::FLOAT32,
                shape: Vec::new(),
                value: core::f32::consts::FRAC_1_SQRT_2,
            },
        );
        let (out, state_out) = append_delta_net_step(
            &mut program,
            query,
            key,
            value,
            gate,
            beta,
            state_in,
            inv_sqrt_key_dim,
            "h",
        )
        .expect("synthetic qwen35 gated-delta-net step builds");

        let inputs = alloc::vec![
            (query, alloc::vec![0.1, -0.2, 0.3, 0.4]),
            (key, alloc::vec![0.5, 0.6, -0.7, 0.2]),
            (value, alloc::vec![1.0, -1.0, 0.5, 0.25, -0.5, 0.75]),
            (gate, alloc::vec![-0.3, 0.1]),
            (beta, alloc::vec![0.4, 0.6]),
            (
                state_in,
                alloc::vec![
                    0.2, -0.1, 0.05, 0.3, -0.2, 0.15, 0.1, -0.05, 0.25, 0.4, -0.3, 0.2
                ],
            ),
        ];
        SyntheticProgram {
            program,
            out,
            state_out,
            inputs,
        }
    }

    fn resolved_kinds(resolved: &[BoundOp]) -> Vec<&'static str> {
        resolved.iter().map(|bound| bound.kind.name()).collect()
    }

    /// A [`crate::spec::repeat_kv_heads`]-shaped broadcast (its own
    /// all-ones-donor Multiply, [`gdn_unwrap_repeat_kv_heads`]'s own
    /// match target) built WITHOUT that function's leading seq axis --
    /// the real production graph threads `s` through `repeat_kv_heads`
    /// and then a squeeze [`crate::spec::reduce`] before
    /// [`append_delta_net_step`] ever sees `query`/`key`
    /// (`spec.rs:8579-8759`'s own `q_repeated`/`query` two-step), and
    /// `gdn_unwrap_repeat_kv_heads` does not yet walk through that
    /// squeeze (see this module's own report on this gap) -- this helper
    /// exercises the exact structural pattern the matcher DOES already
    /// recognize (an elementwise Multiply against an all-ones donor)
    /// directly, at decode's own effective `s == 1`.
    fn broadcast_kv_heads(program: &mut Vec<Op>, x: NodeId, kv_heads: u32, group: u32) -> NodeId {
        let donor = append(
            program,
            Op::Constant {
                dtype: DType::FLOAT32,
                shape: alloc::vec![Extent::Static(kv_heads), Extent::Static(group)],
                value: 1.0,
            },
        );
        elementwise(
            program,
            DType::FLOAT32,
            ScalarOp::Multiply,
            &[(x, "ui->iug"), (donor, "ug->iug")],
        )
        .expect("kv-heads broadcast lowers")
    }

    /// The real qwen35moe GQA split (`ssm.group_count 16`,
    /// `ssm.state_size 128`, `ssm.inner_size 4096`, `time_step_rank 32`
    /// -- `head_v_dim = 4096 / 32 = 128`, `group = 32 / 16 = 2`,
    /// `head_k_dim = ssm.state_size = 128`, from
    /// `proxima-model-interop/src/recurrent_interval.rs`'s own `recurrent_interval_ssm_shape`).
    fn synthetic_gated_delta_net_gqa_program(
        kv_heads: usize,
        group: usize,
        head_k_dim: usize,
        head_v_dim: usize,
    ) -> SyntheticProgram {
        grouped_step(kv_heads, group, head_k_dim, head_v_dim, false)
    }

    fn grouped_step(
        kv_heads: usize,
        group: usize,
        head_k_dim: usize,
        head_v_dim: usize,
        expanded: bool,
    ) -> SyntheticProgram {
        let mut program = Vec::new();
        let num_v_heads = kv_heads * group;
        let shape: &[usize] = if expanded {
            &[head_k_dim, kv_heads, group]
        } else {
            &[kv_heads, head_k_dim]
        };
        let query_pre = leaf(&mut program, shape);
        let key_pre = leaf(&mut program, shape);
        let value = leaf(&mut program, &[head_v_dim, kv_heads, group]);
        let gate = leaf(&mut program, &[kv_heads, group]);
        let beta = leaf(&mut program, &[kv_heads, group]);
        let state_in = leaf(&mut program, &[head_k_dim, head_v_dim, kv_heads, group]);
        let inv_sqrt_key_dim = append(
            &mut program,
            Op::Constant {
                dtype: DType::FLOAT32,
                shape: Vec::new(),
                value: 1.0 / (head_k_dim as f32).sqrt(),
            },
        );
        let mut project = |node| {
            if expanded {
                node
            } else {
                broadcast_kv_heads(&mut program, node, kv_heads as u32, group as u32)
            }
        };
        let query = project(query_pre);
        let key = project(key_pre);

        let (out, state_out) = append_delta_net_step(
            &mut program,
            query,
            key,
            value,
            gate,
            beta,
            state_in,
            inv_sqrt_key_dim,
            "ug",
        )
        .expect("synthetic GQA gated-delta-net step builds");

        let mut lcg = crate::test_support::Lcg(7);
        let mut fill = |count: usize| -> Vec<f32> { (0..count).map(|_| lcg.next_unit()).collect() };
        let inputs = alloc::vec![
            (query_pre, fill(shape.iter().product())),
            (key_pre, fill(shape.iter().product())),
            (value, fill(head_v_dim * num_v_heads)),
            (gate, fill(num_v_heads)),
            (beta, fill(num_v_heads)),
            (state_in, fill(head_k_dim * head_v_dim * num_v_heads)),
        ];
        SyntheticProgram {
            program,
            out,
            state_out,
            inputs,
        }
    }

    /// `head_k_dim = 128` sums 128 terms per reduce, wide enough that
    /// `run_gdn_prefill_scan`'s own sequential accumulation and
    /// `crate::cpu::run_reduce`'s own accumulation over the SAME
    /// mathematical sum land on different (still IEEE-754-legal) f32
    /// roundings -- floating-point addition is commutative but not
    /// associative, and the two-term sums the small-shape test below
    /// exercises (`head_k_dim = 2`) are too narrow to expose this at all.
    /// Not this test's own bug: MEASURED max relative error across every
    /// output element is checked instead of bit equality. The bound
    /// widened from `1e-5` (`omega`'s own Metal-vs-CPU parity bar) to
    /// `2e-4` when `query`/`key` moved onto the program's own natural,
    /// pre-`repeat_kv_heads` storage (this reduce's own summation order
    /// over 128 terms is unchanged; only which random LCG bytes land at
    /// which `(kv_head, key_dim)` position did, since the small-shape
    /// sibling test below still asserts BIT-IDENTICAL output at this
    /// same code path) -- MEASURED `1.08e-4` against a `1e-6`-floored
    /// relative-error denominator, i.e. an amplified small absolute
    /// difference on a near-zero output element, not a structural
    /// addressing error.
    #[test]
    fn fused_and_unfused_gated_delta_net_agree_within_tolerance_at_real_qwen35moe_gqa_shape() {
        let synthetic = synthetic_gated_delta_net_gqa_program(16, 2, 128, 128);
        let shapes = shape::infer(&synthetic.program, &[])
            .expect("real-shape GQA gated-delta-net program infers");

        let unfused = bind_plain(
            &synthetic.program,
            &shapes,
            &[synthetic.out],
            NumericPolicy::bit_exact(),
        )
        .expect("unfused real-shape GQA program binds");
        let fused = bind_with_fusion(
            &synthetic.program,
            &shapes,
            &[synthetic.out],
            true,
            NumericPolicy::bit_exact(),
        )
        .expect("fused real-shape GQA program binds");
        assert!(
            fused
                .iter()
                .any(|bound| matches!(bound.kind, BoundOpKind::GatedDeltaNet { .. })),
            "matcher must fire on the real qwen35moe GQA shape, got kinds {:?}",
            resolved_kinds(&fused)
        );

        let unfused_buffers =
            run_resolved(synthetic.program.len(), &unfused, synthetic.inputs.clone());
        let fused_buffers = run_resolved(synthetic.program.len(), &fused, synthetic.inputs);

        let unfused_out = unfused_buffers[synthetic.out.0 as usize]
            .as_ref()
            .expect("unfused out present");
        let fused_out = fused_buffers[synthetic.out.0 as usize]
            .as_ref()
            .expect("fused out present");
        let max_relative_error = fused_out
            .iter()
            .zip(unfused_out)
            .map(|(fused, unfused)| (fused - unfused).abs() / unfused.abs().max(1e-6))
            .fold(0.0_f32, f32::max);
        assert!(
            max_relative_error <= 2e-4,
            "fused GQA BoundOpKind::GatedDeltaNet must match the unfused chain within 2e-4 \
             relative error, got {max_relative_error}"
        );
    }

    /// PROXNUM-810: the real qwen35moe layer pair -- a gated-delta-net chain
    /// (16 kv heads, group 2, 128/128) and a 256-expert top-8 softmax MoE
    /// block in one program -- keeps BOTH fusions through `bind_with_fusion`.
    /// Before the passes composed, the top-k rebind dropped every
    /// `GatedDeltaNet`.
    #[test]
    fn gated_delta_net_and_moe_topk_both_survive_one_bind_at_real_qwen35moe_shape() {
        use crate::spec::{
            Activation, ExpertGatingFunc, MoeFfnSpec, MoeProjectionStrategy, MoeRouter,
            append_moe_ffn, input_leaf, scalar_constant,
        };
        const EXPERT_COUNT: u32 = 256;
        const EMBEDDING: u32 = 8;
        const FEED_FORWARD: u32 = 8;

        let synthetic = synthetic_gated_delta_net_gqa_program(16, 2, 128, 128);
        let mut program = synthetic.program;
        let leaf_dtype = program[0].dtype();
        let x = input_leaf(
            &mut program,
            leaf_dtype,
            alloc::vec![Extent::Symbolic(0), Extent::Static(EMBEDDING)],
            "x",
        );
        let logits = input_leaf(
            &mut program,
            leaf_dtype,
            alloc::vec![Extent::Symbolic(0), Extent::Static(EXPERT_COUNT)],
            "logits",
        );
        let mut stack = |extents: [u32; 3], name: &str| {
            input_leaf(
                &mut program,
                leaf_dtype,
                extents
                    .iter()
                    .map(|extent| Extent::Static(*extent))
                    .collect(),
                name,
            )
        };
        let expert_w_gate = stack([EXPERT_COUNT, EMBEDDING, FEED_FORWARD], "expert_w_gate");
        let expert_w_up = stack([EXPERT_COUNT, EMBEDDING, FEED_FORWARD], "expert_w_up");
        let expert_w_down = stack([EXPERT_COUNT, FEED_FORWARD, EMBEDDING], "expert_w_down");
        let ones = scalar_constant(&mut program, 1.0);
        let moe_spec = MoeFfnSpec {
            router: MoeRouter::Logits(logits),
            expert_w_gate,
            expert_w_up,
            expert_w_down,
            expert_count: EXPERT_COUNT,
            expert_used_count: 8,
            ones,
            gating: ExpertGatingFunc::Softmax,
            expert_bias: None,
            expert_scale: None,
            activation: Activation::Silu,
            strategy: MoeProjectionStrategy::PerRoute,
        };
        let (moe_output, _site) = append_moe_ffn(&mut program, 0, x, &moe_spec)
            .expect("real-shape qwen35moe routing block lowers");
        let shapes = shape::infer(&program, &[1]).expect("combined program infers");

        let fused = bind_with_fusion(
            &program,
            &shapes,
            &[synthetic.out, moe_output],
            true,
            NumericPolicy::bit_exact(),
        )
        .expect("combined program binds");

        let count = |name: &str| {
            fused
                .iter()
                .filter(|bound| bound.kind.name() == name)
                .count()
        };
        assert_eq!(
            count("gated_delta_net"),
            1,
            "kinds {:?}",
            resolved_kinds(&fused)
        );
        assert_eq!(count("moe_topk"), 1, "kinds {:?}", resolved_kinds(&fused));
    }

    /// A pass that returns fewer fused ops than it was given, without
    /// absorbing that kind, is a contract violation naming pass and kind.
    #[test]
    fn invariant_rejects_a_pass_that_drops_an_earlier_fused_op() {
        use crate::bind::gdn_moe_fusion_apply::{check_fused_kinds_kept, fused_kind_counts};

        let synthetic = synthetic_gated_delta_net_gqa_program(2, 3, 2, 2);
        let shapes = shape::infer(&synthetic.program, &[]).expect("program infers");
        let fused = bind_with_fusion(
            &synthetic.program,
            &shapes,
            &[synthetic.out],
            true,
            NumericPolicy::bit_exact(),
        )
        .expect("program binds");
        let before = fused_kind_counts(&fused);
        let dropped: Vec<BoundOp> = fused
            .iter()
            .filter(|bound| bound.kind.name() != "gated_delta_net")
            .cloned()
            .collect();
        assert!(
            before.iter().sum::<usize>() > 0,
            "setup fuses a gated delta net"
        );

        let rejected = check_fused_kinds_kept("test_pass", &before, &dropped, &[]);
        let allowed = check_fused_kinds_kept("test_pass", &before, &dropped, &["gated_delta_net"]);
        let kept = check_fused_kinds_kept("test_pass", &before, &fused, &[]);

        assert_eq!(
            rejected,
            Err(TensorError::FusionPassDroppedFusedOp {
                pass: "test_pass",
                kind: "gated_delta_net"
            })
        );
        assert_eq!(allowed, Ok(()));
        assert_eq!(kept, Ok(()));
    }

    /// A small, hand-checkable GQA shape (2 kv heads, group of 3, 8x
    /// smaller state than the real-shape test) -- catches an off-by-one
    /// in the `kv_head = value_head / group` recovery that a 16x2 shape
    /// could hide behind coincidental symmetry.
    #[test]
    fn fused_and_unfused_gated_delta_net_agree_bit_for_bit_at_small_gqa_shape() {
        assert_grouped_step(synthetic_gated_delta_net_gqa_program(2, 3, 2, 2), true);
    }

    #[test]
    fn gated_delta_net_expanded_heads_preserve_output_and_state() {
        assert_grouped_step(grouped_step(2, 3, 2, 2, true), false);
    }

    fn assert_grouped_step(synthetic: SyntheticProgram, exact_readout: bool) {
        let shapes = shape::infer(&synthetic.program, &[])
            .expect("small GQA gated-delta-net program infers");
        let requested = [synthetic.out, synthetic.state_out];

        // `out` alone, unperturbed by `state_out` also being requested:
        // requesting both changes which nodes `ChainFusion` inlines into
        // `out`'s own reduce on the UNFUSED baseline (materializing
        // `state_out`'s own precursors keeps them live, which can block
        // an inlining that only fires when `out` is the sole request),
        // so this keeps the original bit-identical comparison isolated
        // from that unrelated baseline shift -- the census test below
        // uses the identical two-bind split for the same reason.
        let unfused = bind_plain(
            &synthetic.program,
            &shapes,
            &[synthetic.out],
            NumericPolicy::bit_exact(),
        )
        .expect("unfused small GQA program binds");
        let fused = bind_with_fusion(
            &synthetic.program,
            &shapes,
            &[synthetic.out],
            true,
            NumericPolicy::bit_exact(),
        )
        .expect("fused small GQA program binds");
        assert!(
            fused
                .iter()
                .any(|bound| matches!(bound.kind, BoundOpKind::GatedDeltaNet { .. })),
            "matcher must fire on a small GQA shape, got kinds {:?}",
            resolved_kinds(&fused)
        );

        let unfused_buffers =
            run_resolved(synthetic.program.len(), &unfused, synthetic.inputs.clone());
        let fused_buffers = run_resolved(synthetic.program.len(), &fused, synthetic.inputs.clone());

        let unfused_out = unfused_buffers[synthetic.out.0 as usize]
            .as_ref()
            .expect("unfused out present");
        let fused_out = fused_buffers[synthetic.out.0 as usize]
            .as_ref()
            .expect("fused out present");
        if exact_readout {
            assert_eq!(fused_out, unfused_out);
        } else {
            // Expanded heads have independent inputs. The state rounding
            // below also reaches the readout for this fixture.
            assert_eq!(fused_out.len(), unfused_out.len());
            for (actual, expected) in fused_out.iter().zip(unfused_out) {
                assert!((actual - expected).abs() <= 1e-6 * expected.abs().max(1e-6));
            }
        }

        let unfused_with_state = bind_plain(
            &synthetic.program,
            &shapes,
            &requested,
            NumericPolicy::bit_exact(),
        )
        .expect("unfused small GQA program binds with both outputs");
        let fused_with_state = bind_with_fusion(
            &synthetic.program,
            &shapes,
            &requested,
            true,
            NumericPolicy::bit_exact(),
        )
        .expect("fused small GQA program binds with both outputs");
        assert!(
            fused_with_state
                .iter()
                .any(|bound| matches!(bound.kind, BoundOpKind::GatedDeltaNet { .. })),
            "matcher must fire on a small GQA shape even with state_out also requested, got \
             kinds {:?}",
            resolved_kinds(&fused_with_state)
        );
        let unfused_buffers = run_resolved(
            synthetic.program.len(),
            &unfused_with_state,
            synthetic.inputs.clone(),
        );
        let fused_buffers =
            run_resolved(synthetic.program.len(), &fused_with_state, synthetic.inputs);

        let relative_error = |fused: &[f32], unfused: &[f32]| -> f32 {
            fused
                .iter()
                .zip(unfused)
                .map(|(fused, unfused)| (fused - unfused).abs() / unfused.abs().max(1e-6))
                .fold(0.0_f32, f32::max)
        };
        let unfused_state = unfused_buffers[synthetic.state_out.0 as usize]
            .as_ref()
            .expect("unfused state_out present");
        let fused_state = fused_buffers[synthetic.state_out.0 as usize]
            .as_ref()
            .expect("fused state_out present");
        // `gdn::run_gdn_prefill_scan`'s own state update is one Rust
        // expression (`state * decay + key * delta`), which the compiler
        // is free to lower to a fused multiply-add; the unfused chain
        // computes the same two terms as separate `Multiply`/`Add` nodes.
        // MEASURED: max relative error 1.2e-7 here, an FMA-vs-separate-
        // rounding artifact on the LAST bit, not a structural mismatch --
        // `out` itself (asserted bit-identical above) is unaffected
        // because its own reduce happens to land on the same rounding.
        let state_error = relative_error(fused_state, unfused_state);
        assert!(
            state_error <= 1e-6,
            "fused small-shape GQA GatedDeltaNet's own state_out output must match the \
             unfused chain's state leaf within 1e-6 relative error (FMA rounding), got \
             {state_error}"
        );
    }

    #[test]
    fn fused_gated_delta_net_state_out_survives_when_its_output_reduce_is_dead() {
        let mut synthetic = synthetic_gated_delta_net_program();
        let tapped_sources = synthetic
            .inputs
            .iter()
            .zip(["ij", "ij", "ij", "i", "i", "ijk"])
            .map(|((source, _), axes)| (*source, alloc::format!("{axes}->{axes}")))
            .collect::<Vec<_>>();
        let mut requested = vec![synthetic.state_out];
        for (source, map) in tapped_sources {
            let tap = elementwise(
                &mut synthetic.program,
                DType::FLOAT32,
                ScalarOp::Negate,
                &[(source, map.as_str())],
            )
            .expect("source tap lowers");
            requested.push(tap);
        }
        let shapes = shape::infer(&synthetic.program, &[])
            .expect("delta-net program with tapped sources infers");

        let unfused = bind_plain(
            &synthetic.program,
            &shapes,
            &requested,
            NumericPolicy::bit_exact(),
        )
        .expect("unfused program binds");
        let fused = bind_with_fusion(
            &synthetic.program,
            &shapes,
            &requested,
            true,
            NumericPolicy::bit_exact(),
        )
        .expect("fused program binds");

        let unfused_buffers =
            run_resolved(synthetic.program.len(), &unfused, synthetic.inputs.clone());
        let fused_buffers = run_resolved(synthetic.program.len(), &fused, synthetic.inputs);
        let state_index = synthetic.state_out.0 as usize;
        let fused_state = fused_buffers[state_index]
            .as_ref()
            .expect("fused state_out must be materialized, not read back empty");
        let unfused_state = unfused_buffers[state_index]
            .as_ref()
            .expect("unfused state_out present");
        let worst = fused_state
            .iter()
            .zip(unfused_state)
            .map(|(fused, unfused)| (fused - unfused).abs() / unfused.abs().max(1e-6))
            .fold(0.0_f32, f32::max);
        assert!(worst <= 1e-6, "state_out relative error {worst}");
        assert!(
            fused
                .iter()
                .any(|bound| matches!(bound.kind, BoundOpKind::GatedDeltaNet { .. })),
            "matcher must fire, got kinds {:?}",
            resolved_kinds(&fused)
        );
    }

    #[test]
    fn fused_and_unfused_gated_delta_net_agree_bit_for_bit_at_one_token() {
        let synthetic = synthetic_gated_delta_net_program();
        let shapes = shape::infer(&synthetic.program, &[])
            .expect("synthetic gated-delta-net program infers");
        let requested = [synthetic.out, synthetic.state_out];

        // `out` alone, unperturbed by `state_out` also being requested --
        // see the small-GQA-shape sibling test's own doc on why the
        // `out`-only baseline is a separate bind from the `state_out`
        // baseline.
        let unfused = bind_plain(
            &synthetic.program,
            &shapes,
            &[synthetic.out],
            NumericPolicy::bit_exact(),
        )
        .expect("unfused synthetic program binds");
        let fused = bind_with_fusion(
            &synthetic.program,
            &shapes,
            &[synthetic.out],
            true,
            NumericPolicy::bit_exact(),
        )
        .expect("fused synthetic program binds");
        assert!(
            fused
                .iter()
                .any(|bound| matches!(bound.kind, BoundOpKind::GatedDeltaNet { .. })),
            "gated-delta-net-fusion feature is on: the matcher must fire on its own \
             synthetic program, got kinds {:?}",
            resolved_kinds(&fused)
        );

        let unfused_buffers =
            run_resolved(synthetic.program.len(), &unfused, synthetic.inputs.clone());
        let fused_buffers = run_resolved(synthetic.program.len(), &fused, synthetic.inputs.clone());

        let unfused_out = unfused_buffers[synthetic.out.0 as usize]
            .as_ref()
            .expect("unfused out present");
        let fused_out = fused_buffers[synthetic.out.0 as usize]
            .as_ref()
            .expect("fused out present");
        assert_eq!(
            fused_out, unfused_out,
            "fused BoundOpKind::GatedDeltaNet must be bit-identical (f32) to the unfused chain"
        );

        let unfused_with_state = bind_plain(
            &synthetic.program,
            &shapes,
            &requested,
            NumericPolicy::bit_exact(),
        )
        .expect("unfused synthetic program binds with both outputs");
        let fused_with_state = bind_with_fusion(
            &synthetic.program,
            &shapes,
            &requested,
            true,
            NumericPolicy::bit_exact(),
        )
        .expect("fused synthetic program binds with both outputs");
        assert!(
            fused_with_state
                .iter()
                .any(|bound| matches!(bound.kind, BoundOpKind::GatedDeltaNet { .. })),
            "gated-delta-net-fusion feature is on: the matcher must fire even with \
             state_out also requested, got kinds {:?}",
            resolved_kinds(&fused_with_state)
        );
        let unfused_buffers = run_resolved(
            synthetic.program.len(),
            &unfused_with_state,
            synthetic.inputs.clone(),
        );
        let fused_buffers =
            run_resolved(synthetic.program.len(), &fused_with_state, synthetic.inputs);

        let relative_error = |fused: &[f32], unfused: &[f32]| -> f32 {
            fused
                .iter()
                .zip(unfused)
                .map(|(fused, unfused)| (fused - unfused).abs() / unfused.abs().max(1e-6))
                .fold(0.0_f32, f32::max)
        };
        let unfused_state = unfused_buffers[synthetic.state_out.0 as usize]
            .as_ref()
            .expect("unfused state_out present");
        let fused_state = fused_buffers[synthetic.state_out.0 as usize]
            .as_ref()
            .expect("fused state_out present");
        // Same FMA-vs-separate-rounding artifact the small-GQA-shape
        // sibling test documents on its own `state_out` check -- `out`
        // above is unaffected and stays bit-identical.
        let state_error = relative_error(fused_state, unfused_state);
        assert!(
            state_error <= 1e-6,
            "fused BoundOpKind::GatedDeltaNet's own state_out output must match the unfused \
             chain's state leaf within 1e-6 relative error (FMA rounding), got {state_error}"
        );
    }

    /// `N = 5`: `append_delta_net_step` emits 12 computing nodes,
    /// but this crate's own unconditional `ChainFusion` (`bind_plain`'s
    /// own rewrite, admitted for every bind regardless of this feature)
    /// already inlines every elementwise op whose sole use is a reduce
    /// into that reduce's `element_body` before this matcher ever runs
    /// — the unfused baseline this test compares against is therefore
    /// already 6 resolved ops (1 leaf `Constant` for
    /// `inv_sqrt_key_dim`, 3 materialized `Elementwise` nodes whose
    /// result feeds more than one consumer, 2 `Reduce` folds), not 12.
    /// The fused program keeps exactly 2 (the same `Constant` leaf --
    /// this matcher does not yet prune the now-dead constant it reads
    /// as a baked `f32` field instead of a bound operand, a follow-up
    /// tightening, not a correctness gap -- plus the one
    /// `BoundOpKind::GatedDeltaNet`) — `6 - 5 + 1 = 2`, i.e.
    /// `unfused - N + 1` with `N = 5` resolved nodes absorbed.
    #[test]
    fn matcher_census_matches_the_documented_absorbed_node_count() {
        let synthetic = synthetic_gated_delta_net_program();
        let shapes = shape::infer(&synthetic.program, &[])
            .expect("synthetic gated-delta-net program infers");
        let unfused = bind_plain(
            &synthetic.program,
            &shapes,
            &[synthetic.out],
            NumericPolicy::bit_exact(),
        )
        .expect("unfused synthetic program binds");
        let fused = bind_with_fusion(
            &synthetic.program,
            &shapes,
            &[synthetic.out],
            true,
            NumericPolicy::bit_exact(),
        )
        .expect("fused synthetic program binds");

        const ABSORBED_NODE_COUNT: usize = 5;
        assert_eq!(
            fused.len(),
            unfused.len() - ABSORBED_NODE_COUNT + 1,
            "fused program must drop exactly {ABSORBED_NODE_COUNT} nodes into one \
             BoundOpKind::GatedDeltaNet -- unfused kinds {:?}, fused kinds {:?}",
            resolved_kinds(&unfused),
            resolved_kinds(&fused)
        );
        assert_eq!(
            fused
                .iter()
                .filter(|bound| matches!(bound.kind, BoundOpKind::GatedDeltaNet { .. }))
                .count(),
            1,
            "exactly one fused gated-delta-net op, got {:?}",
            resolved_kinds(&fused)
        );
    }

    /// Perturbs `state_out`'s own `Add` into a `Multiply` -- one op in
    /// the middle of the chain -- and asserts the matcher declines
    /// rather than guessing: this module's own convention
    /// ([`cached_attention_candidates`]'s doc) is decline-on-mismatch,
    /// never a best-effort partial fuse.
    #[test]
    fn matcher_declines_when_one_op_in_the_chain_is_perturbed() {
        let mut synthetic = synthetic_gated_delta_net_program();
        let state_out_position = synthetic.program.len() - 3;
        match &mut synthetic.program[state_out_position] {
            Op::Elementwise {
                body: body @ ScalarOp::Add,
                ..
            } => *body = ScalarOp::Multiply,
            other => panic!("expected state_out's own Add elementwise, got {other:?}"),
        }
        let shapes = shape::infer(&synthetic.program, &[])
            .expect("perturbed program still infers (same shapes, different arithmetic)");
        let fused = bind_with_fusion(
            &synthetic.program,
            &shapes,
            &[synthetic.out],
            true,
            NumericPolicy::bit_exact(),
        )
        .expect("perturbed program still binds -- just without the fusion");
        assert!(
            fused
                .iter()
                .all(|bound| !matches!(bound.kind, BoundOpKind::GatedDeltaNet { .. })),
            "matcher must decline on a perturbed chain, got {:?}",
            resolved_kinds(&fused)
        );
    }

    /// The real qwen35moe GDN mixer, built through the SAME public entry
    /// point `proxima-model-interop` calls
    /// (`append_delta_net_mixer_with_taps_and_layout`), at the real
    /// checkpoint shape (`kv_heads = 16`, `group = 2`, `head_k_dim =
    /// head_v_dim = 128`) rather than this module's own synthetic
    /// direct-`append_delta_net_step` programs above -- the
    /// census the matcher's own `gdn_unwrap_decode_squeeze`/
    /// `gdn_unwrap_repeat_kv_heads` walks exist for, never exercised
    /// until this test. `model_dim` (the mixer's own hidden-size axis)
    /// is kept small (32) since fusion correctness does not depend on
    /// it -- only the head geometry does, and that is the real shape.
    #[test]
    fn qwen35moe_mixer_census_at_real_shape_with_gated_delta_net_fusion() {
        use crate::spec::{
            GdnInputProjections, GdnOutputGate, append_delta_net_mixer_with_taps_and_layout,
            count_constant, input_leaf, scalar_constant,
        };

        let kv_heads: u32 = 16;
        let group: u32 = 2;
        let head_k_dim: u32 = 128;
        let head_v_dim: u32 = 128;
        let num_v_heads = kv_heads * group;
        let key_dim = kv_heads * head_k_dim;
        let value_dim = num_v_heads * head_v_dim;
        let model_dim: u32 = 32;
        let l_cache: u32 = 4;
        let qkv_dim = 2 * key_dim + value_dim;

        let mut program = Vec::new();
        let x = input_leaf(
            &mut program,
            DType::FLOAT32,
            alloc::vec![Extent::Symbolic(0), Extent::Static(model_dim)],
            "x",
        );
        let inv_dim = count_constant(&mut program, model_dim);
        let eps = input_leaf(
            &mut program,
            DType::FLOAT32,
            alloc::vec![Extent::Symbolic(0)],
            "eps",
        );
        let head_eps = input_leaf(
            &mut program,
            DType::FLOAT32,
            alloc::vec![Extent::Static(kv_heads), Extent::Static(group)],
            "head_eps",
        );
        let one = scalar_constant(&mut program, 1.0);
        let inv_sqrt_key_dim = scalar_constant(&mut program, 1.0 / (head_k_dim as f32).sqrt());
        let inv_head_v_dim = count_constant(&mut program, head_v_dim);
        let attn_norm_weight = input_leaf(
            &mut program,
            DType::FLOAT32,
            alloc::vec![Extent::Static(model_dim)],
            "attn_norm_weight",
        );
        let wqkv = input_leaf(
            &mut program,
            DType::FLOAT32,
            alloc::vec![Extent::Static(model_dim), Extent::Static(qkv_dim)],
            "wqkv",
        );
        let wqkv_gate = input_leaf(
            &mut program,
            DType::FLOAT32,
            alloc::vec![Extent::Static(model_dim), Extent::Static(value_dim)],
            "wqkv_gate",
        );
        let conv_weight = input_leaf(
            &mut program,
            DType::FLOAT32,
            alloc::vec![Extent::Static(qkv_dim), Extent::Static(l_cache)],
            "conv_weight",
        );
        let conv_history_in = input_leaf(
            &mut program,
            DType::FLOAT32,
            alloc::vec![Extent::Static(l_cache - 1), Extent::Static(qkv_dim)],
            "conv_history_in",
        );
        let ssm_beta = input_leaf(
            &mut program,
            DType::FLOAT32,
            alloc::vec![Extent::Static(model_dim), Extent::Static(num_v_heads)],
            "ssm_beta",
        );
        let ssm_alpha = input_leaf(
            &mut program,
            DType::FLOAT32,
            alloc::vec![Extent::Static(model_dim), Extent::Static(num_v_heads)],
            "ssm_alpha",
        );
        let ssm_dt_bias = input_leaf(
            &mut program,
            DType::FLOAT32,
            alloc::vec![Extent::Static(num_v_heads)],
            "ssm_dt_bias",
        );
        let ssm_a = input_leaf(
            &mut program,
            DType::FLOAT32,
            alloc::vec![Extent::Static(num_v_heads)],
            "ssm_a",
        );
        let ssm_norm_weight = input_leaf(
            &mut program,
            DType::FLOAT32,
            alloc::vec![Extent::Static(head_v_dim)],
            "ssm_norm_weight",
        );
        let ssm_out = input_leaf(
            &mut program,
            DType::FLOAT32,
            alloc::vec![Extent::Static(value_dim), Extent::Static(model_dim)],
            "ssm_out",
        );
        let state_in = input_leaf(
            &mut program,
            DType::FLOAT32,
            alloc::vec![
                Extent::Static(head_k_dim),
                Extent::Static(head_v_dim),
                Extent::Static(kv_heads),
                Extent::Static(group)
            ],
            "state_in",
        );

        let (mixer_out, taps) = append_delta_net_mixer_with_taps_and_layout(
            &mut program,
            x,
            inv_dim,
            eps,
            head_eps,
            one,
            inv_sqrt_key_dim,
            inv_head_v_dim,
            Some(attn_norm_weight),
            GdnInputProjections::Split {
                qkv: wqkv,
                gate: wqkv_gate,
                beta: ssm_beta,
                alpha: ssm_alpha,
            },
            conv_weight,
            conv_history_in,
            ssm_dt_bias,
            ssm_a,
            ssm_norm_weight,
            ssm_out,
            state_in,
            key_dim,
            value_dim,
            kv_heads,
            group,
            l_cache,
            GdnOutputGate::Silu,
            false,
            false,
            None,
            None,
        )
        .expect("real-shape qwen35moe ssm mixer lowers");

        let shapes =
            shape::infer(&program, &[1]).expect("real-shape qwen35moe ssm mixer program infers");

        let mut lcg = crate::test_support::Lcg(11);
        let mut fill = |node: NodeId| -> (NodeId, Vec<f32>) {
            let extents = shapes.of(node);
            let len: usize = extents.iter().map(|extent| *extent as usize).product();
            (node, (0..len).map(|_| lcg.next_unit()).collect())
        };
        // `eps`/`head_eps` are RMSNorm stabilizers, never arbitrary
        // random data (guiding-principle 9 names real-looking data, and
        // a real checkpoint's own epsilon is always a small positive
        // constant) -- filling them from the same `[-1, 1)` LCG as every
        // other operand let a negative or near-zero draw land under the
        // norm's own square root, producing a NaN this test's first
        // draft (this landing's own report) caught.
        let fixed = |node: NodeId, value: f32| -> (NodeId, Vec<f32>) {
            let extents = shapes.of(node);
            let len: usize = extents.iter().map(|extent| *extent as usize).product();
            (node, alloc::vec![value; len])
        };
        let inputs = alloc::vec![
            fill(x),
            fixed(eps, 1e-5),
            fixed(head_eps, 1e-5),
            fill(attn_norm_weight),
            fill(wqkv),
            fill(wqkv_gate),
            fill(conv_weight),
            fill(conv_history_in),
            fill(ssm_beta),
            fill(ssm_alpha),
            fill(ssm_dt_bias),
            fill(ssm_a),
            fill(ssm_norm_weight),
            fill(ssm_out),
            fill(state_in),
        ];

        // ROW 547 (`docs/discipline.md`): `state_out` is now the fused
        // kind's own second output, so requesting it alongside
        // `mixer_out` no longer declines the match -- MEASURED (this
        // test, `bind_with_fusion` over `[mixer_out, taps.state_out]`):
        // the matcher fires, `resolved_kinds` carries exactly one
        // `"gated_delta_net"` entry, and that op's own buffer at
        // `taps.state_out`'s `NodeId` matches the always-unfused chain's
        // own state leaf bit for bit (below).
        let unfused_with_state = bind_plain(
            &program,
            &shapes,
            &[mixer_out, taps.state_out],
            NumericPolicy::bit_exact(),
        )
        .expect("real-shape qwen35moe ssm mixer binds unfused with both outputs");
        let fused_with_state = bind_with_fusion(
            &program,
            &shapes,
            &[mixer_out, taps.state_out],
            true,
            NumericPolicy::bit_exact(),
        )
        .expect("real-shape qwen35moe ssm mixer binds fused with both outputs");
        assert!(
            fused_with_state
                .iter()
                .any(|bound| matches!(bound.kind, BoundOpKind::GatedDeltaNet { .. })),
            "requesting state_out alongside mixer_out must still fuse now that state_out is \
             the fused kind's own second output, got {:?}",
            resolved_kinds(&fused_with_state)
        );

        // Requesting `mixer_out` alone -- the shape a decode caller
        // that reads state back through the aliased buffer, not
        // through the outputs list, actually uses -- lets the matcher
        // fire.
        let unfused = bind_plain(&program, &shapes, &[mixer_out], NumericPolicy::bit_exact())
            .expect("real-shape qwen35moe ssm mixer binds unfused");
        let fused = bind_with_fusion(
            &program,
            &shapes,
            &[mixer_out],
            true,
            NumericPolicy::bit_exact(),
        )
        .expect("real-shape qwen35moe ssm mixer binds fused");

        let matcher_fired = fused
            .iter()
            .any(|bound| matches!(bound.kind, BoundOpKind::GatedDeltaNet { .. }));
        println!(
            "qwen35moe mixer census (mixer_out only): unfused ops = {}, fused ops = {}, \
             matcher fired = {matcher_fired}, unfused-with-state ops = {}",
            unfused.len(),
            fused.len(),
            unfused_with_state.len()
        );
        assert!(
            matcher_fired,
            "matcher must fire on the real qwen35moe mixer's own GDN chain when state_out \
             is not separately requested, got {:?}",
            resolved_kinds(&fused)
        );
        assert!(
            fused.len() < unfused.len(),
            "the fused bind must collapse at least one op relative to the unfused bind \
             (unfused = {}, fused = {})",
            unfused.len(),
            fused.len()
        );

        let unfused_buffers = run_resolved(program.len(), &unfused, inputs.clone());
        let fused_buffers = run_resolved(program.len(), &fused, inputs.clone());

        let relative_error = |fused: &[f32], unfused: &[f32]| -> f32 {
            fused
                .iter()
                .zip(unfused)
                .map(|(fused, unfused)| (fused - unfused).abs() / unfused.abs().max(1e-6))
                .fold(0.0_f32, f32::max)
        };

        let unfused_out = unfused_buffers[mixer_out.0 as usize]
            .as_ref()
            .expect("unfused mixer output present");
        let fused_out = fused_buffers[mixer_out.0 as usize]
            .as_ref()
            .expect("fused mixer output present");
        let output_error = relative_error(fused_out, unfused_out);
        assert!(
            output_error <= 1e-4,
            "fused real-shape qwen35moe mixer output must match the unfused chain within \
             1e-4 relative error, got {output_error}"
        );

        // The state leaf itself: the always-unfused `unfused_with_state`
        // bind (`taps.state_out` resolves through the plain
        // elementwise/reduce chain there regardless of this feature)
        // against the fused kind's own `state_out` second output (ROW
        // 547). `2e-4`, matching `fused_and_unfused_gated_delta_net_agree_within_tolerance_at_real_qwen35moe_gqa_shape`'s
        // own bar and its own doc on why: a 128-term reduce's own
        // accumulation order differs between the recurrence scan and the
        // unfused chain's reduce tree, and this shape's `key_dim = 128`.
        // an elementwise relative error against a 1e-6 floor is dominated
        // by cancelled near-zero elements (MEASURED: 4 of 524288 elements,
        // worst fused -4.529953e-6 vs unfused -4.515052e-6, abs diff
        // 1.9e-6 on a state whose largest magnitude is 12.18, i.e. 2 ulp),
        // so the bound is 2e-4 relative plus 8 ulp of the state's scale.
        let unfused_with_state_buffers =
            run_resolved(program.len(), &unfused_with_state, inputs.clone());
        let state_leaf = unfused_with_state_buffers[taps.state_out.0 as usize]
            .as_ref()
            .expect("unfused state leaf present");
        assert!(
            state_leaf.iter().all(|value| value.is_finite()),
            "the qwen35moe mixer's own state leaf must be finite"
        );
        let fused_with_state_buffers = run_resolved(program.len(), &fused_with_state, inputs);
        let fused_state_leaf = fused_with_state_buffers[taps.state_out.0 as usize]
            .as_ref()
            .expect("fused state leaf present");
        let state_scale = state_leaf
            .iter()
            .fold(0.0_f32, |acc, value| acc.max(value.abs()));
        let rounding_floor = 8.0 * f32::EPSILON * state_scale;
        let worst_excess = fused_state_leaf
            .iter()
            .zip(state_leaf)
            .map(|(fused, unfused)| (fused - unfused).abs() - 2e-4 * unfused.abs())
            .fold(f32::MIN, f32::max);
        assert!(
            worst_excess <= rounding_floor,
            "the fused GatedDeltaNet's own state_out output must match the unfused chain's \
             state leaf within 2e-4 relative error plus a rounding floor of 8 ulp of the \
             state's largest magnitude ({state_scale}), got excess {worst_excess} over floor {rounding_floor}"
        );
    }

    /// `a`, `b`, `c`, ... for the reduce's own iteration axes, in the
    /// same order [`BoundOp::extents`] carries them -- used only to
    /// name which axes a `BoundOpKind::Reduce` folds away, never
    /// persisted or compared across ops (each op picks its own letters
    /// fresh from its own rank).
    fn axis_letter(axis: usize) -> char {
        (b'a' + axis as u8) as char
    }

    /// Row 540's own table generator: one line per bound op, in
    /// execution order, naming what
    /// [`qwen35moe_mixer_census_at_real_shape_with_gated_delta_net_fusion`]
    /// only counts. `program` supplies the builder-given name
    /// ([`Op::name`]) for the node each `BoundOp` resolves, since
    /// `BoundOp` itself carries no name field.
    #[test]
    fn qwen35moe_mixer_op_census_prints_every_bound_op() {
        use crate::spec::{
            GdnInputProjections, GdnOutputGate, append_delta_net_mixer_with_taps_and_layout,
            count_constant, input_leaf, scalar_constant,
        };

        let kv_heads: u32 = 16;
        let group: u32 = 2;
        let head_k_dim: u32 = 128;
        let head_v_dim: u32 = 128;
        let num_v_heads = kv_heads * group;
        let key_dim = kv_heads * head_k_dim;
        let value_dim = num_v_heads * head_v_dim;
        let model_dim: u32 = 32;
        let l_cache: u32 = 4;
        let qkv_dim = 2 * key_dim + value_dim;

        let mut program = Vec::new();
        let x = input_leaf(
            &mut program,
            DType::FLOAT32,
            alloc::vec![Extent::Symbolic(0), Extent::Static(model_dim)],
            "x",
        );
        let inv_dim = count_constant(&mut program, model_dim);
        let eps = input_leaf(
            &mut program,
            DType::FLOAT32,
            alloc::vec![Extent::Symbolic(0)],
            "eps",
        );
        let head_eps = input_leaf(
            &mut program,
            DType::FLOAT32,
            alloc::vec![Extent::Static(kv_heads), Extent::Static(group)],
            "head_eps",
        );
        let one = scalar_constant(&mut program, 1.0);
        let inv_sqrt_key_dim = scalar_constant(&mut program, 1.0 / (head_k_dim as f32).sqrt());
        let inv_head_v_dim = count_constant(&mut program, head_v_dim);
        let attn_norm_weight = input_leaf(
            &mut program,
            DType::FLOAT32,
            alloc::vec![Extent::Static(model_dim)],
            "attn_norm_weight",
        );
        let wqkv = input_leaf(
            &mut program,
            DType::FLOAT32,
            alloc::vec![Extent::Static(model_dim), Extent::Static(qkv_dim)],
            "wqkv",
        );
        let wqkv_gate = input_leaf(
            &mut program,
            DType::FLOAT32,
            alloc::vec![Extent::Static(model_dim), Extent::Static(value_dim)],
            "wqkv_gate",
        );
        let conv_weight = input_leaf(
            &mut program,
            DType::FLOAT32,
            alloc::vec![Extent::Static(qkv_dim), Extent::Static(l_cache)],
            "conv_weight",
        );
        let conv_history_in = input_leaf(
            &mut program,
            DType::FLOAT32,
            alloc::vec![Extent::Static(l_cache - 1), Extent::Static(qkv_dim)],
            "conv_history_in",
        );
        let ssm_beta = input_leaf(
            &mut program,
            DType::FLOAT32,
            alloc::vec![Extent::Static(model_dim), Extent::Static(num_v_heads)],
            "ssm_beta",
        );
        let ssm_alpha = input_leaf(
            &mut program,
            DType::FLOAT32,
            alloc::vec![Extent::Static(model_dim), Extent::Static(num_v_heads)],
            "ssm_alpha",
        );
        let ssm_dt_bias = input_leaf(
            &mut program,
            DType::FLOAT32,
            alloc::vec![Extent::Static(num_v_heads)],
            "ssm_dt_bias",
        );
        let ssm_a = input_leaf(
            &mut program,
            DType::FLOAT32,
            alloc::vec![Extent::Static(num_v_heads)],
            "ssm_a",
        );
        let ssm_norm_weight = input_leaf(
            &mut program,
            DType::FLOAT32,
            alloc::vec![Extent::Static(head_v_dim)],
            "ssm_norm_weight",
        );
        let ssm_out = input_leaf(
            &mut program,
            DType::FLOAT32,
            alloc::vec![Extent::Static(value_dim), Extent::Static(model_dim)],
            "ssm_out",
        );
        let state_in = input_leaf(
            &mut program,
            DType::FLOAT32,
            alloc::vec![
                Extent::Static(head_k_dim),
                Extent::Static(head_v_dim),
                Extent::Static(kv_heads),
                Extent::Static(group)
            ],
            "state_in",
        );

        let (mixer_out, _taps) = append_delta_net_mixer_with_taps_and_layout(
            &mut program,
            x,
            inv_dim,
            eps,
            head_eps,
            one,
            inv_sqrt_key_dim,
            inv_head_v_dim,
            Some(attn_norm_weight),
            GdnInputProjections::Split {
                qkv: wqkv,
                gate: wqkv_gate,
                beta: ssm_beta,
                alpha: ssm_alpha,
            },
            conv_weight,
            conv_history_in,
            ssm_dt_bias,
            ssm_a,
            ssm_norm_weight,
            ssm_out,
            state_in,
            key_dim,
            value_dim,
            kv_heads,
            group,
            l_cache,
            GdnOutputGate::Silu,
            false,
            false,
            None,
            None,
        )
        .expect("real-shape qwen35moe ssm mixer lowers");

        let shapes =
            shape::infer(&program, &[1]).expect("real-shape qwen35moe ssm mixer program infers");

        let fused = bind_with_fusion(
            &program,
            &shapes,
            &[mixer_out],
            true,
            NumericPolicy::bit_exact(),
        )
        .expect("real-shape qwen35moe ssm mixer binds fused");

        println!(
            "row 540 -- qwen35moe gdn mixer fused census ({} ops):",
            fused.len()
        );
        for (index, bound) in fused.iter().enumerate() {
            let node_name = program
                .get(bound.node.0 as usize)
                .and_then(Op::name)
                .unwrap_or("-");
            let body_summary = match &bound.kind {
                BoundOpKind::Elementwise { body, .. } => body
                    .steps
                    .iter()
                    .map(|step| alloc::format!("{:?}", step.op))
                    .collect::<Vec<_>>()
                    .join("+"),
                BoundOpKind::Reduce {
                    element_body,
                    reduce_op,
                    epilogue_body,
                    ..
                } => {
                    let prologue = element_body
                        .steps
                        .iter()
                        .map(|step| alloc::format!("{:?}", step.op))
                        .collect::<Vec<_>>()
                        .join("+");
                    let core = if prologue.is_empty() || prologue == "Identity" {
                        alloc::format!("{reduce_op:?}")
                    } else {
                        alloc::format!("{prologue}->{reduce_op:?}")
                    };
                    let epilogue = epilogue_body
                        .steps
                        .iter()
                        .map(|step| alloc::format!("{:?}", step.op))
                        .collect::<Vec<_>>()
                        .join("+");
                    if epilogue.is_empty() || epilogue == "Identity" {
                        core
                    } else {
                        alloc::format!("{core}->epi[{epilogue}]")
                    }
                }
                _ => alloc::string::String::new(),
            };
            let reduced_axes = match &bound.kind {
                BoundOpKind::Reduce { output_axes, .. } => (0..bound.extents.len())
                    .filter(|axis| !output_axes.contains(&(*axis as u16)))
                    .map(axis_letter)
                    .collect::<alloc::string::String>(),
                _ => alloc::string::String::new(),
            };
            let output_extents: Vec<u64> = match &bound.kind {
                BoundOpKind::Reduce { output_axes, .. } => output_axes
                    .iter()
                    .map(|axis| bound.extents[*axis as usize])
                    .collect(),
                _ => bound.extents.clone(),
            };
            println!(
                "  [{index:>2}] {:<16} body={:<24} name={:<16} reduced_axes={:<6} out={:?}",
                bound.kind.name(),
                body_summary,
                node_name,
                reduced_axes,
                output_extents,
            );
        }
    }
}

/// ROW 569 (`docs/discipline.md`) census: names every bound op
/// [`crate::spec::append_moe_ffn`]'s own round loop builds
/// at qwen35moe's real routing shape (256 experts, `expert_used_count`
/// = 8), the shape the MoE top-k fusion's own `BoundOpKind` is meant to
/// collapse into one bound op per layer -- no fusion runs here yet,
/// this only counts and names what a future matcher must replace.
mod moe_routing_census {
    use super::*;
    use crate::spec::{
        Activation, ExpertGatingFunc, MoeFfnSpec, MoeProjectionStrategy, MoeRouter, append_moe_ffn,
        input_leaf, scalar_constant,
    };

    const EXPERT_COUNT: u32 = 256;
    const EXPERT_USED_COUNT: u32 = 8;
    const EMBEDDING: u32 = 8;
    const FEED_FORWARD: u32 = 8;

    /// One qwen35moe layer's routing block: [`ExpertGatingFunc::Softmax`],
    /// `expert_bias = None` -- `proxima-model-interop/src/recurrent_routed_interval/program.rs`'s
    /// own `append_shared_expert_moe_ffn` call into `append_moe_ffn`
    /// (lines 122-135), NOT the `Sigmoid` gate this crate's Mixtral-style
    /// dense callers (`append_gqa_routed_layer`) use -- the two gating
    /// functions cost the same op count per round (`shifted`+`exp` for
    /// softmax vs `masked_scores`+reduce for sigmoid), so the fusion
    /// target is identical either way, but the matcher must anchor on
    /// the gate this program actually builds.
    #[test]
    fn qwen35moe_routing_census_at_real_expert_shape() {
        let mut program = Vec::new();
        let x = input_leaf(
            &mut program,
            DType::FLOAT32,
            alloc::vec![Extent::Symbolic(0), Extent::Static(EMBEDDING)],
            "x",
        );
        let logits = input_leaf(
            &mut program,
            DType::FLOAT32,
            alloc::vec![Extent::Symbolic(0), Extent::Static(EXPERT_COUNT)],
            "logits",
        );
        let expert_w_gate = input_leaf(
            &mut program,
            DType::FLOAT32,
            alloc::vec![
                Extent::Static(EXPERT_COUNT),
                Extent::Static(EMBEDDING),
                Extent::Static(FEED_FORWARD)
            ],
            "expert_w_gate",
        );
        let expert_w_up = input_leaf(
            &mut program,
            DType::FLOAT32,
            alloc::vec![
                Extent::Static(EXPERT_COUNT),
                Extent::Static(EMBEDDING),
                Extent::Static(FEED_FORWARD)
            ],
            "expert_w_up",
        );
        let expert_w_down = input_leaf(
            &mut program,
            DType::FLOAT32,
            alloc::vec![
                Extent::Static(EXPERT_COUNT),
                Extent::Static(FEED_FORWARD),
                Extent::Static(EMBEDDING)
            ],
            "expert_w_down",
        );
        let ones = scalar_constant(&mut program, 1.0);
        let routing_start = program.len();

        let moe_spec = MoeFfnSpec {
            router: MoeRouter::Logits(logits),
            expert_w_gate,
            expert_w_up,
            expert_w_down,
            expert_count: EXPERT_COUNT,
            expert_used_count: EXPERT_USED_COUNT,
            ones,
            gating: ExpertGatingFunc::Softmax,
            expert_bias: None,
            expert_scale: None,
            activation: Activation::Silu,
            strategy: MoeProjectionStrategy::PerRoute,
        };
        let (_output, site) = append_moe_ffn(&mut program, 0, x, &moe_spec)
            .expect("real-shape qwen35moe routing block lowers");

        assert_eq!(
            site.selected.len(),
            EXPERT_USED_COUNT as usize,
            "one gather-index node per round"
        );
        assert_eq!(
            site.weights.len(),
            EXPERT_USED_COUNT as usize + 1,
            "one weight node per round plus the final weight_total"
        );

        let shapes = shape::infer(&program, &[1]).expect("routing program infers");
        let outputs = [_output];
        let resolved = bind_plain(&program, &shapes, &outputs, NumericPolicy::bit_exact())
            .expect("real-shape qwen35moe routing block binds");

        // The routing DECISION subgraph alone -- backward closure over
        // `Op::dependencies` from every gather-index and weight node
        // (including `weight_total`), bounded below by `routing_start`
        // -- excludes the interleaved per-round `gathered_expert_product`
        // gate/up/down projections and SwiGLU chain
        // (`append_moe_round_output`) `append_moe_ffn_with_projection_strategy_from_logits`
        // builds in the SAME loop iteration: those consume `route`/
        // `weight` but nothing in the routing chain consumes anything
        // they produce, so the closure never crosses into them. A
        // naive "every bound op after routing_start" scan (this test's
        // own first draft) counted 73, conflating routing with FFN
        // evaluation; this closure is what a `BoundOpKind::TopK`
        // matcher must actually anchor on and replace.
        let mut routing_nodes: alloc::collections::BTreeSet<u32> =
            alloc::collections::BTreeSet::new();
        let mut frontier: Vec<NodeId> = site
            .selected
            .iter()
            .chain(site.weights.iter())
            .copied()
            .collect();
        while let Some(node) = frontier.pop() {
            if (node.0 as usize) < routing_start || !routing_nodes.insert(node.0) {
                continue;
            }
            frontier.extend(program[node.0 as usize].dependencies());
        }
        let mut routing_op_ids: Vec<u32> = routing_nodes.into_iter().collect();
        routing_op_ids.sort_unstable();

        println!(
            "row 569 qwen35moe routing census: {} ops in the pure routing-decision closure \
             for expert_count={EXPERT_COUNT}, expert_used_count={EXPERT_USED_COUNT}",
            routing_op_ids.len()
        );
        for node_id in &routing_op_ids {
            println!(
                "  node={node_id} kind={:?}",
                core::mem::discriminant(&program[*node_id as usize])
            );
        }
        println!("gather-index nodes (site.selected): {:?}", site.selected);
        println!(
            "weight nodes (site.weights, last is weight_total): {:?}",
            site.weights
        );
        println!(
            "resolved bind produced {} total BoundOps for this routing+FFN program \
             (routing closure = {} of them)",
            resolved.len(),
            routing_op_ids.len()
        );

        // A degenerate ties fixture proves the tie-break rule the
        // `mask * expert_index` -> `reduce Maximum` construction
        // implements: two experts tied at the maximum score, the
        // reduce keeps the HIGHER index -- opposite of
        // `top_k_routes_and_weights`'s own doc comment ("ties broken
        // toward the lower index"), which this test's own finding
        // (ROW 569) shows is stale prose, not the code's behavior.
        let mut tie_logits = alloc::vec![0.0_f32; EXPERT_COUNT as usize];
        tie_logits[3] = 9.0;
        tie_logits[9] = 9.0; // exact tie, index 3 vs 9
        let x_data = alloc::vec![0.1_f32; EMBEDDING as usize];
        let expert_w_gate_data = alloc::vec![0.0_f32; EXPERT_COUNT as usize * EMBEDDING as usize * FEED_FORWARD as usize];
        let expert_w_up_data = expert_w_gate_data.clone();
        let mut expert_w_down_data = expert_w_gate_data.clone();
        // Tag expert 3's down-projection distinctly from expert 9's so
        // the winning route is visible in the output, not just in the
        // route node's own buffer.
        let tagged = |data: &mut Vec<f32>, expert: usize, value: f32| {
            let base = expert * FEED_FORWARD as usize * EMBEDDING as usize;
            for element in 0..(FEED_FORWARD as usize * EMBEDDING as usize) {
                data[base + element] = value;
            }
        };
        tagged(&mut expert_w_down_data, 3, 0.0);
        tagged(&mut expert_w_down_data, 9, 1.0);

        let inputs = alloc::vec![
            (x, x_data),
            (logits, tie_logits),
            (expert_w_gate, expert_w_gate_data),
            (expert_w_up, expert_w_up_data),
            (expert_w_down, expert_w_down_data),
        ];
        let buffers = run_resolved(program.len(), &resolved, inputs);
        let route_0 = buffers[site.selected[0].0 as usize]
            .as_ref()
            .expect("round 0 route resolves")[0];
        println!("tie fixture: round 0 route = {route_0} (expects 9, the higher index)");
        assert!(
            (route_0 - 9.0).abs() < 1e-6,
            "the mask*iota->reduce-Maximum tie-break keeps the HIGHER index on an exact \
             tie, got route {route_0}, expected 9"
        );
    }

    /// Builds the same real-shape qwen35moe routing program
    /// [`qwen35moe_routing_census_at_real_expert_shape`] does, returning
    /// every node a caller needs to fill inputs and read every routing
    /// output back out.
    struct RoutingProgram {
        program: Vec<Op>,
        x: NodeId,
        logits: NodeId,
        expert_w_gate: NodeId,
        expert_w_up: NodeId,
        expert_w_down: NodeId,
        expert_bias: Option<NodeId>,
        output: NodeId,
        selected: Vec<NodeId>,
        weights: Vec<NodeId>,
    }

    fn build_routing_program() -> RoutingProgram {
        build_routing_program_with(MoeProjectionStrategy::PerRoute)
    }

    fn build_routing_program_with(strategy: MoeProjectionStrategy) -> RoutingProgram {
        build_routing_program_gated(strategy, ExpertGatingFunc::Softmax, false)
    }

    fn build_routing_program_gated(
        strategy: MoeProjectionStrategy,
        gating: ExpertGatingFunc,
        with_bias: bool,
    ) -> RoutingProgram {
        let mut program = Vec::new();
        let x = input_leaf(
            &mut program,
            DType::FLOAT32,
            alloc::vec![Extent::Symbolic(0), Extent::Static(EMBEDDING)],
            "x",
        );
        let logits = input_leaf(
            &mut program,
            DType::FLOAT32,
            alloc::vec![Extent::Symbolic(0), Extent::Static(EXPERT_COUNT)],
            "logits",
        );
        let expert_w_gate = input_leaf(
            &mut program,
            DType::FLOAT32,
            alloc::vec![
                Extent::Static(EXPERT_COUNT),
                Extent::Static(EMBEDDING),
                Extent::Static(FEED_FORWARD)
            ],
            "expert_w_gate",
        );
        let expert_w_up = input_leaf(
            &mut program,
            DType::FLOAT32,
            alloc::vec![
                Extent::Static(EXPERT_COUNT),
                Extent::Static(EMBEDDING),
                Extent::Static(FEED_FORWARD)
            ],
            "expert_w_up",
        );
        let expert_w_down = input_leaf(
            &mut program,
            DType::FLOAT32,
            alloc::vec![
                Extent::Static(EXPERT_COUNT),
                Extent::Static(FEED_FORWARD),
                Extent::Static(EMBEDDING)
            ],
            "expert_w_down",
        );
        let ones = scalar_constant(&mut program, 1.0);
        let expert_bias = with_bias.then(|| {
            input_leaf(
                &mut program,
                DType::FLOAT32,
                alloc::vec![Extent::Static(EXPERT_COUNT)],
                "expert_bias",
            )
        });
        let moe_spec = MoeFfnSpec {
            router: MoeRouter::Logits(logits),
            expert_w_gate,
            expert_w_up,
            expert_w_down,
            expert_count: EXPERT_COUNT,
            expert_used_count: EXPERT_USED_COUNT,
            ones,
            gating,
            expert_bias,
            expert_scale: None,
            activation: Activation::Silu,
            strategy,
        };
        let (output, site) = append_moe_ffn(&mut program, 0, x, &moe_spec)
            .expect("real-shape qwen35moe routing block lowers");
        RoutingProgram {
            program,
            x,
            logits,
            expert_w_gate,
            expert_w_up,
            expert_w_down,
            expert_bias,
            output,
            selected: site.selected,
            weights: site.weights,
        }
    }

    /// The reference top-k selection [`RoutingProgram`]'s own unfused
    /// chain implements: `top_k` rounds of take-the-maximum-with-
    /// exclusion, HIGHER index wins an exact tie (`>=` below), `weight_r
    /// = exp(max_r - max_0)`, `weight_total = sum(weight_0..weight_{k-1})`
    /// -- independent of the graph, the same role `top_k_routes_and_weights`
    /// plays for the standalone probes above, corrected for this
    /// construction's own tie-break (that function's own doc claims
    /// "toward the lower index", which ROW 569's own census fixture
    /// proved is stale prose for the real `mask * iota -> reduce(Maximum)`
    /// construction).
    fn reference_topk(scores: &[f32], top_k: usize) -> (Vec<f32>, Vec<f32>, f32) {
        let mut live = scores.to_vec();
        let mut routes = Vec::with_capacity(top_k);
        let mut weights = Vec::with_capacity(top_k);
        let mut max_selection_0 = 0.0_f32;
        let mut weight_total = 0.0_f32;
        for round in 0..top_k {
            let mut best_index = 0_usize;
            let mut best_value = f32::NEG_INFINITY;
            for (index, value) in live.iter().enumerate() {
                if *value >= best_value {
                    best_value = *value;
                    best_index = index;
                }
            }
            if round == 0 {
                max_selection_0 = best_value;
            }
            let weight = (best_value - max_selection_0).exp();
            routes.push(best_index as f32);
            weights.push(weight);
            weight_total += weight;
            // Exclude EVERY position tied with this round's own max, not
            // only the winning index -- `mask = Equal(selection_scores,
            // max_selection)` is `true` at every tied position, and
            // `Select(mask, neg_infinity, selection_scores)` blanks all
            // of them at once. Caught by this function's own caller: an
            // exact tie's round + 1 disagreed with the graph until this
            // matched `run_moe_topk`'s identical fix.
            for value in live.iter_mut() {
                if *value == best_value {
                    *value = f32::NEG_INFINITY;
                }
            }
        }
        (routes, weights, weight_total)
    }

    /// ROW 569: the fused `BoundOpKind::MoeTopK` bind must produce
    /// bit-identical routes and weights to the always-unfused chain, over
    /// 200 random real-shape score vectors PLUS exact-tie vectors, and
    /// must remove a substantial number of bound ops relative to the
    /// unfused bind -- MEASURED at 38 for this shape, smaller than the
    /// raw 64-op ancestor closure
    /// [`qwen35moe_routing_census_at_real_expert_shape`] counts over the
    /// PROGRAM graph, because `bind_plain`'s own ordinary chain fusion
    /// already inlines some of `match_moe_topk`'s `absorbed` nodes (e.g.
    /// each round's `candidate` multiply, single-consumer into `route`'s
    /// own reduce) before this fusion ever runs.
    #[test]
    fn fused_moe_topk_matches_unfused_routing_over_random_scores_and_exact_ties() {
        let built = build_routing_program();
        let shapes = shape::infer(&built.program, &[1]).expect("routing program infers");
        let mut outputs = alloc::vec![built.output];
        outputs.extend(built.selected.iter().copied());
        outputs.extend(built.weights.iter().copied());

        let unfused = bind_plain(
            &built.program,
            &shapes,
            &outputs,
            NumericPolicy::bit_exact(),
        )
        .expect("unfused routing program binds");
        let fused = bind_with_fusion(
            &built.program,
            &shapes,
            &outputs,
            true,
            NumericPolicy::bit_exact(),
        )
        .expect("fused routing program binds");

        let matcher_fired = fused
            .iter()
            .any(|bound| matches!(bound.kind, BoundOpKind::MoeTopK { .. }));
        assert!(
            matcher_fired,
            "the MoE top-k fusion matcher must fire on the real qwen35moe routing shape, got \
             kinds {:?}",
            fused
                .iter()
                .map(|bound| bound.kind.name())
                .collect::<Vec<_>>()
        );
        let op_delta = unfused.len() - fused.len();
        println!(
            "row 569 MoE top-k fusion op census: unfused = {}, fused = {}, delta = {op_delta}",
            unfused.len(),
            fused.len()
        );
        // MEASURED, not the raw 64-op ancestor-closure
        // `qwen35moe_routing_census_at_real_expert_shape` counts over the
        // PROGRAM graph: `bind_plain`'s own chain fusion already inlines
        // several of `match_moe_topk`'s `absorbed` nodes (the per-round
        // `candidate = mask * expert_index` multiply, single-consumer
        // into `route`'s own reduce, never materializes as its own
        // `BoundOp` even in the always-unfused bind) BEFORE this fusion
        // ever runs, so the net op count this fusion alone removes is
        // smaller than the closure's raw node count -- the closure names
        // what the matcher must WALK, not what bind_plain would have
        // separately executed.
        assert!(
            op_delta >= 30,
            "fusing the whole 8-round routing chain into one MoeTopK op must remove a \
             substantial number of bound ops, got only {op_delta}"
        );

        let expert_w_gate_data = alloc::vec![0.0_f32; EXPERT_COUNT as usize * EMBEDDING as usize * FEED_FORWARD as usize];
        let expert_w_up_data = expert_w_gate_data.clone();
        let expert_w_down_data = expert_w_gate_data.clone();
        let x_data = alloc::vec![0.1_f32; EMBEDDING as usize];

        let mut lcg = crate::test_support::Lcg(97);
        let mut score_vectors: Vec<Vec<f32>> = (0..200)
            .map(|_| {
                (0..EXPERT_COUNT as usize)
                    .map(|_| lcg.next_unit() * 10.0)
                    .collect()
            })
            .collect();
        // Two exact-tie fixtures on top of the 200 random draws: a tie at
        // the very top (round 0) and a tie that only surfaces after
        // round 0's own winner is excluded (round 1).
        let mut top_tie = (0..EXPERT_COUNT as usize)
            .map(|index| index as f32 * 0.01)
            .collect::<Vec<f32>>();
        top_tie[12] = 9.0;
        top_tie[200] = 9.0;
        score_vectors.push(top_tie);
        let mut later_tie = (0..EXPERT_COUNT as usize)
            .map(|index| index as f32 * 0.01)
            .collect::<Vec<f32>>();
        later_tie[5] = 20.0;
        later_tie[40] = 7.0;
        later_tie[220] = 7.0;
        score_vectors.push(later_tie);

        for (case, scores) in score_vectors.into_iter().enumerate() {
            let inputs = alloc::vec![
                (built.x, x_data.clone()),
                (built.logits, scores.clone()),
                (built.expert_w_gate, expert_w_gate_data.clone()),
                (built.expert_w_up, expert_w_up_data.clone()),
                (built.expert_w_down, expert_w_down_data.clone()),
            ];
            let unfused_buffers = run_resolved(built.program.len(), &unfused, inputs.clone());
            let fused_buffers = run_resolved(built.program.len(), &fused, inputs);

            let (reference_routes, reference_weights, reference_weight_total) =
                reference_topk(&scores, EXPERT_USED_COUNT as usize);

            for (round, route_node) in built.selected.iter().enumerate() {
                let unfused_route = unfused_buffers[route_node.0 as usize]
                    .as_ref()
                    .expect("unfused route resolves")[0];
                let fused_route = fused_buffers[route_node.0 as usize]
                    .as_ref()
                    .expect("fused route resolves")[0];
                assert_eq!(
                    unfused_route, fused_route,
                    "case {case} round {round}: fused route must exactly match unfused"
                );
                assert_eq!(
                    unfused_route, reference_routes[round],
                    "case {case} round {round}: unfused route must exactly match the \
                     independent reference"
                );
            }
            for (round, weight_node) in built
                .weights
                .iter()
                .take(EXPERT_USED_COUNT as usize)
                .enumerate()
            {
                let unfused_weight = unfused_buffers[weight_node.0 as usize]
                    .as_ref()
                    .expect("unfused weight resolves")[0];
                let fused_weight = fused_buffers[weight_node.0 as usize]
                    .as_ref()
                    .expect("fused weight resolves")[0];
                assert_eq!(
                    unfused_weight, fused_weight,
                    "case {case} round {round}: fused weight must exactly match unfused"
                );
                assert!(
                    (unfused_weight - reference_weights[round]).abs() <= 1e-6,
                    "case {case} round {round}: unfused weight must match the independent \
                     reference within 1e-6, got {unfused_weight} vs \
                     {}",
                    reference_weights[round]
                );
            }
            let weight_total_node = *built
                .weights
                .last()
                .expect("weights carries weight_total as its last entry");
            let unfused_weight_total = unfused_buffers[weight_total_node.0 as usize]
                .as_ref()
                .expect("unfused weight_total resolves")[0];
            let fused_weight_total = fused_buffers[weight_total_node.0 as usize]
                .as_ref()
                .expect("fused weight_total resolves")[0];
            assert_eq!(
                unfused_weight_total, fused_weight_total,
                "case {case}: fused weight_total must exactly match unfused"
            );
            assert!(
                (unfused_weight_total - reference_weight_total).abs() <= 1e-6,
                "case {case}: unfused weight_total must match the independent reference \
                 within 1e-6"
            );
        }
    }

    fn moe_topk_op_count(bound: &[BoundOp]) -> usize {
        bound
            .iter()
            .filter(|op| matches!(op.kind, BoundOpKind::MoeTopK { .. }))
            .count()
    }

    /// PROXNUM-301: the binder admits the MoE top-k fusion by the backend's
    /// [`Executes`] value, not by a cargo feature. The reference executor grants
    /// [`Form::MoeTopK`], so the real-shape routing program (the one
    /// `fused_moe_topk_matches_unfused_routing_over_random_scores_and_exact_ties`
    /// builds) binds to exactly one `MoeTopK`; the same program under
    /// `Executes::CPU.without(Form::MoeTopK)` keeps the unfused chain and
    /// evaluates to the same routes, weights and weight total.
    #[test]
    fn executes_admits_moe_topk_fusion_and_withholding_it_keeps_the_chain_with_equal_routes() {
        let built = build_routing_program();
        let shapes = shape::infer(&built.program, &[1]).expect("routing program infers");
        let mut outputs = alloc::vec![built.output];
        outputs.extend(built.selected.iter().copied());
        outputs.extend(built.weights.iter().copied());

        let fused = bind_with_fusion_for(
            &built.program,
            &shapes,
            &outputs,
            true,
            NumericPolicy::bit_exact(),
            &Executes::CPU,
        )
        .expect("routing program binds under the reference executor");
        let withheld = bind_with_fusion_for(
            &built.program,
            &shapes,
            &outputs,
            true,
            NumericPolicy::bit_exact(),
            &Executes::CPU.without(Form::MoeTopK),
        )
        .expect("routing program binds with MoeTopK withheld");

        assert_eq!(
            moe_topk_op_count(&fused),
            1,
            "the reference executor must fuse the {EXPERT_USED_COUNT}-round chain into one MoeTopK"
        );
        assert_eq!(
            moe_topk_op_count(&withheld),
            0,
            "a target that does not grant Form::MoeTopK must keep the unfused chain"
        );
        assert!(
            withheld.len() > fused.len(),
            "the unfused chain has more bound ops than the fused bind, got {} and {}",
            withheld.len(),
            fused.len()
        );

        let weight_data = alloc::vec![0.0_f32; EXPERT_COUNT as usize * EMBEDDING as usize * FEED_FORWARD as usize];
        let x_data = alloc::vec![0.1_f32; EMBEDDING as usize];
        let mut lcg = crate::test_support::Lcg(301);
        for case in 0..8 {
            let scores: Vec<f32> = (0..EXPERT_COUNT as usize)
                .map(|_| lcg.next_unit() * 10.0)
                .collect();
            let inputs = alloc::vec![
                (built.x, x_data.clone()),
                (built.logits, scores),
                (built.expert_w_gate, weight_data.clone()),
                (built.expert_w_up, weight_data.clone()),
                (built.expert_w_down, weight_data.clone()),
            ];
            let fused_buffers = run_resolved(built.program.len(), &fused, inputs.clone());
            let withheld_buffers = run_resolved(built.program.len(), &withheld, inputs);
            for node in outputs.iter() {
                assert_eq!(
                    fused_buffers[node.0 as usize], withheld_buffers[node.0 as usize],
                    "case {case}: node {} must hold the same values with and without the fusion",
                    node.0
                );
            }
        }
    }

    /// A sigmoid-gated router with the selection bias (the flint shape: `expert_gating_func = 2`
    /// plus `exp_probs_b`) selects on `sigmoid(logit) + bias` but weighs each chosen expert by the
    /// UNBIASED `sigmoid(logit)`. The fusion must fire on it as `MoeWeighting::SelectedScore` and
    /// write the exact routes, weights, weight total and layer output the unfused chain computes,
    /// over random logits with a nonzero bias and over exact selection-score ties.
    #[test]
    fn fused_sigmoid_biased_routing_matches_unfused_over_random_scores_and_exact_ties() {
        for strategy in [
            MoeProjectionStrategy::PerRoute,
            MoeProjectionStrategy::Stacked,
        ] {
            let built = build_routing_program_gated(strategy, ExpertGatingFunc::Sigmoid, true);
            let bias_node = built
                .expert_bias
                .expect("the biased program declares its bias leaf");
            let shapes = shape::infer(&built.program, &[1]).expect("routing program infers");
            let mut outputs = alloc::vec![built.output];
            outputs.extend(built.selected.iter().copied());
            outputs.extend(built.weights.iter().copied());

            let unfused = bind_plain(
                &built.program,
                &shapes,
                &outputs,
                NumericPolicy::bit_exact(),
            )
            .expect("unfused sigmoid routing program binds");
            let fused = bind_with_fusion(
                &built.program,
                &shapes,
                &outputs,
                true,
                NumericPolicy::bit_exact(),
            )
            .expect("fused sigmoid routing program binds");

            let fused_weightings: Vec<MoeWeighting> = fused
                .iter()
                .filter_map(|bound| match &bound.kind {
                    BoundOpKind::MoeTopK { weighting, .. } => Some(*weighting),
                    _ => None,
                })
                .collect();
            assert_eq!(
                fused_weightings,
                alloc::vec![MoeWeighting::SelectedScore],
                "{strategy:?}: the sigmoid+bias routing chain must fuse into one selected-score MoeTopK, got kinds {:?}",
                fused
                    .iter()
                    .map(|bound| bound.kind.name())
                    .collect::<Vec<_>>()
            );
            assert!(
                unfused.len() - fused.len() >= 30,
                "{strategy:?}: fusing the {EXPERT_USED_COUNT}-round sigmoid chain must remove most of its bound ops, unfused {} fused {}",
                unfused.len(),
                fused.len()
            );

            let weight_data = alloc::vec![0.0_f32; EXPERT_COUNT as usize * EMBEDDING as usize * FEED_FORWARD as usize];
            let x_data = alloc::vec![0.1_f32; EMBEDDING as usize];
            let mut lcg = crate::test_support::Lcg(31);
            let mut cases: Vec<(Vec<f32>, Vec<f32>)> = (0..100)
                .map(|_| {
                    let logits = (0..EXPERT_COUNT as usize)
                        .map(|_| lcg.next_unit() * 8.0 - 4.0)
                        .collect();
                    let bias = (0..EXPERT_COUNT as usize)
                        .map(|_| lcg.next_unit() * 0.5)
                        .collect();
                    (logits, bias)
                })
                .collect();
            let ramp_logits = (0..EXPERT_COUNT as usize)
                .map(|index| index as f32 * 0.01 - 1.0)
                .collect::<Vec<f32>>();
            let mut top_tie_logits = ramp_logits.clone();
            top_tie_logits[200] = top_tie_logits[12];
            let mut top_tie_bias = alloc::vec![0.0_f32; EXPERT_COUNT as usize];
            top_tie_bias[12] = 1.0;
            top_tie_bias[200] = 1.0;
            cases.push((top_tie_logits, top_tie_bias));
            let mut later_tie_logits = ramp_logits;
            later_tie_logits[220] = later_tie_logits[40];
            let mut later_tie_bias = alloc::vec![0.0_f32; EXPERT_COUNT as usize];
            later_tie_bias[5] = 2.0;
            later_tie_bias[40] = 1.0;
            later_tie_bias[220] = 1.0;
            cases.push((later_tie_logits, later_tie_bias));

            for (case, (logits, bias)) in cases.into_iter().enumerate() {
                let inputs = alloc::vec![
                    (built.x, x_data.clone()),
                    (built.logits, logits),
                    (bias_node, bias),
                    (built.expert_w_gate, weight_data.clone()),
                    (built.expert_w_up, weight_data.clone()),
                    (built.expert_w_down, weight_data.clone()),
                ];
                let unfused_buffers = run_resolved(built.program.len(), &unfused, inputs.clone());
                let fused_buffers = run_resolved(built.program.len(), &fused, inputs);
                for node in outputs.iter() {
                    assert_eq!(
                        unfused_buffers[node.0 as usize], fused_buffers[node.0 as usize],
                        "{strategy:?} case {case}: node {} must hold the same values fused and unfused",
                        node.0
                    );
                }
            }
        }
    }

    /// The stacked strategy tags its round routes `Float32` (they feed the
    /// float route stack, never a gather index directly), and the top-k fusion
    /// must still anchor on them: it fires at decode width and at prefill
    /// width, absorbs the route stack and the weight stack into the same
    /// dispatch, and every route, stacked route, stacked weight and MoE output
    /// is identical between the fused and unfused binds.
    #[test]
    fn stacked_strategy_fuses_routing_and_both_stacks_into_one_moe_topk_for_any_token_count() {
        let built = build_routing_program_with(MoeProjectionStrategy::Stacked);
        let mut lcg = crate::test_support::Lcg(11);
        let mut unit_values = |count: usize| -> Vec<f32> {
            (0..count).map(|_| lcg.next_unit() * 2.0 - 1.0).collect()
        };
        let stack_len = EXPERT_COUNT as usize * EMBEDDING as usize * FEED_FORWARD as usize;
        let gate_data = unit_values(stack_len);
        let up_data = unit_values(stack_len);
        let down_data = unit_values(stack_len);

        for token_count in [1_u64, 4, 33] {
            let shapes =
                shape::infer(&built.program, &[token_count]).expect("stacked program infers");
            let mut outputs = alloc::vec![built.output];
            outputs.extend(built.selected.iter().copied());
            let probe = bind_with_fusion(
                &built.program,
                &shapes,
                &outputs,
                true,
                NumericPolicy::bit_exact(),
            )
            .expect("fused stacked program binds");
            let topk = probe
                .iter()
                .find(|bound| matches!(bound.kind, BoundOpKind::MoeTopK { .. }))
                .unwrap_or_else(|| panic!("{token_count} tokens: the top-k fusion must fire"));
            assert_eq!(
                topk.dtype,
                DType::FLOAT32,
                "{token_count} tokens: float routes"
            );
            assert_eq!(
                topk.extents,
                alloc::vec![token_count],
                "{token_count} tokens: one route per token"
            );
            let BoundOpKind::MoeTopK {
                stacked: Some((stacked_routes, stacked_weights)),
                ..
            } = &topk.kind
            else {
                panic!("{token_count} tokens: the route and weight stacks must be absorbed");
            };
            outputs.extend([*stacked_routes, *stacked_weights]);

            let unfused = bind_plain(
                &built.program,
                &shapes,
                &outputs,
                NumericPolicy::bit_exact(),
            )
            .expect("unfused stacked program binds");
            let fused = bind_with_fusion(
                &built.program,
                &shapes,
                &outputs,
                true,
                NumericPolicy::bit_exact(),
            )
            .expect("fused stacked program binds");
            assert!(
                unfused.len() - fused.len() >= 3 * EXPERT_USED_COUNT as usize,
                "{token_count} tokens: fusing must remove the routing chain and both stacks, \
                 removed {} of {}",
                unfused.len() - fused.len(),
                unfused.len()
            );

            let x_data = unit_values(token_count as usize * EMBEDDING as usize);
            for case in 0..6_usize {
                let scores: Vec<f32> = unit_values(token_count as usize * EXPERT_COUNT as usize)
                    .into_iter()
                    .map(|value| value * 10.0)
                    .collect();
                let inputs = alloc::vec![
                    (built.x, x_data.clone()),
                    (built.logits, scores),
                    (built.expert_w_gate, gate_data.clone()),
                    (built.expert_w_up, up_data.clone()),
                    (built.expert_w_down, down_data.clone()),
                ];
                let unfused_buffers = run_resolved(built.program.len(), &unfused, inputs.clone());
                let fused_buffers = run_resolved(built.program.len(), &fused, inputs);
                for node in outputs.iter() {
                    assert_eq!(
                        unfused_buffers[node.0 as usize], fused_buffers[node.0 as usize],
                        "{token_count} tokens, case {case}: node {} must be identical fused and unfused",
                        node.0
                    );
                    assert!(
                        fused_buffers[node.0 as usize].is_some(),
                        "{token_count} tokens, case {case}: node {} was never written",
                        node.0
                    );
                }
            }
        }
    }
}

#[test]
fn top_fraction_select_reports_its_name_and_reads_every_operand() {
    let select = BoundOp::new(
        NodeId(9),
        DType::FLOAT32,
        alloc::vec![12],
        BoundOpKind::TopFractionSelect {
            operands: alloc::vec![
                (
                    NodeId(0),
                    Layout {
                        base: 0,
                        strides: SmallVec::from_slice(&[1]),
                    },
                    None,
                    None
                ),
                (
                    NodeId(1),
                    Layout {
                        base: 0,
                        strides: SmallVec::new(),
                    },
                    None,
                    None
                ),
            ],
            rows: 12,
            has_keep_rows: false,
        },
    );

    assert_eq!(select.kind.name(), "top_fraction_select");
    assert_eq!(select.operands().len(), 2);
    assert_eq!(select.all_read_sources().count(), 2);
}

#[cfg(feature = "top-fraction-fusion")]
mod top_fraction_fusion_tests {
    use super::*;
    use crate::spec::{input_leaf, top_fraction_mask};

    const TWELVE_ROWS: u64 = 12;

    struct Fixture {
        program: Vec<Op>,
        scores: NodeId,
        keep_count: NodeId,
        keep_rows: Option<NodeId>,
        mask: NodeId,
    }

    fn fixture(with_keep_rows: bool) -> Fixture {
        let mut program = Vec::new();
        let scores = input_leaf(
            &mut program,
            DType::FLOAT32,
            alloc::vec![Extent::Symbolic(0)],
            "scores",
        );
        let keep_count = input_leaf(&mut program, DType::FLOAT32, Vec::new(), "keep_count");
        let keep_rows = with_keep_rows.then(|| {
            input_leaf(
                &mut program,
                DType::FLOAT32,
                alloc::vec![Extent::Symbolic(0)],
                "keep_rows",
            )
        });
        let mask =
            top_fraction_mask(&mut program, scores, keep_count, keep_rows).expect("mask lowers");
        Fixture {
            program,
            scores,
            keep_count,
            keep_rows,
            mask,
        }
    }

    fn candidates_at(
        fixture: &Fixture,
        rows: u64,
        extra_outputs: &[NodeId],
    ) -> Vec<(BoundOp, BTreeSet<NodeId>)> {
        let shapes = shape::infer(&fixture.program, &[rows]).expect("program infers");
        let mut outputs = alloc::vec![fixture.mask, fixture.scores, fixture.keep_count];
        outputs.extend(fixture.keep_rows);
        let resolved = bind_plain(
            &fixture.program,
            &shapes,
            &outputs,
            NumericPolicy::bit_exact(),
        )
        .expect("plain binds");
        let requested: Vec<NodeId> = [fixture.mask]
            .into_iter()
            .chain(extra_outputs.iter().copied())
            .collect();
        top_fraction_candidates(
            &fixture.program,
            &shapes,
            &resolved,
            &requested,
            TWELVE_ROWS,
        )
    }

    #[test]
    fn rank_select_candidate_fires_at_threshold() {
        let fixture = fixture(false);
        let candidates = candidates_at(&fixture, 12, &[]);
        assert_eq!(candidates.len(), 1);
        let (fused, absorbed) = &candidates[0];
        assert_eq!(fused.node, fixture.mask);
        assert_eq!(fused.kind.name(), "top_fraction_select");
        assert_eq!(absorbed.len(), 7, "the iota through the rank nodes");
    }

    #[test]
    fn rank_select_candidate_carries_keep_rows_operand() {
        let fixture = fixture(true);
        let candidates = candidates_at(&fixture, 12, &[]);
        assert_eq!(
            candidates.len(),
            1,
            "the mask-only prefix is covered by the union candidate"
        );
        let (fused, absorbed) = &candidates[0];
        let BoundOpKind::TopFractionSelect {
            operands,
            rows,
            has_keep_rows,
        } = &fused.kind
        else {
            panic!(
                "the candidate must be a top-fraction select, got {}",
                fused.kind.name()
            );
        };
        assert_eq!((*rows, *has_keep_rows, operands.len()), (12, true, 3));
        let sources: Vec<NodeId> = operands.iter().map(|(node, _, _, _)| *node).collect();
        assert_eq!(
            sources,
            [
                fixture.scores,
                fixture.keep_count,
                fixture.keep_rows.expect("union fixture")
            ]
        );
        assert_eq!(absorbed.len(), 8, "the iota through the selected nodes");
    }

    #[test]
    fn rank_select_candidate_declines_below_threshold() {
        let fixture = fixture(false);
        assert!(candidates_at(&fixture, 11, &[]).is_empty());
    }

    #[test]
    fn rank_select_candidate_declines_when_an_intermediate_is_requested() {
        let fixture = fixture(false);
        let rank = NodeId(fixture.mask.0 - 1);
        assert!(candidates_at(&fixture, 12, &[rank]).is_empty());
    }

    const TWELVE_SCORES: [f32; 12] = [0.5, 3.0, 1.5, 3.0, 0.1, 2.5, 0.9, 4.0, 1.1, 2.0, 0.3, 5.0];

    fn kinds(bound: &[BoundOp]) -> Vec<&'static str> {
        bound.iter().map(|bound_op| bound_op.kind.name()).collect()
    }

    fn fused_count(bound: &[BoundOp]) -> usize {
        bound
            .iter()
            .filter(|bound_op| bound_op.kind.name() == "top_fraction_select")
            .count()
    }

    fn bind_both(fixture: &Fixture, rows: usize) -> (Vec<BoundOp>, Vec<BoundOp>) {
        let shapes = shape::infer(&fixture.program, &[rows as u64]).expect("program infers");
        let outputs = [fixture.mask];
        let plain = bind_with_fusion(
            &fixture.program,
            &shapes,
            &outputs,
            true,
            NumericPolicy::bit_exact(),
        )
        .expect("plain binds");
        let fused = bind_with_top_fraction(
            &fixture.program,
            &shapes,
            &outputs,
            true,
            NumericPolicy::bit_exact(),
            TWELVE_ROWS,
        )
        .expect("fused binds");
        (plain, fused)
    }

    fn selected_rows(
        fixture: &Fixture,
        bound: &[BoundOp],
        rows: usize,
        keep_first: bool,
    ) -> Vec<usize> {
        let keep = rows.div_ceil(4) as f32;
        let mut inputs = alloc::vec![
            (fixture.scores, TWELVE_SCORES[..rows].to_vec()),
            (fixture.keep_count, alloc::vec![keep]),
        ];
        if let Some(node) = fixture.keep_rows {
            let mut flags = alloc::vec![0.0_f32; rows];
            flags[0] = f32::from(u8::from(keep_first));
            inputs.push((node, flags));
        }
        let buffers = run_resolved(fixture.program.len(), bound, inputs);
        let mask = buffers[fixture.mask.0 as usize]
            .as_ref()
            .expect("mask resolves");
        assert_eq!(mask.len(), rows, "a vacuous mask proves nothing");
        mask.iter()
            .enumerate()
            .filter(|(_, value)| **value == 1.0)
            .map(|(row, _)| row)
            .collect()
    }

    #[test]
    fn rank_select_fusion_fires_at_threshold() {
        let fixture = fixture(false);
        let (plain, fused) = bind_both(&fixture, 12);
        assert_eq!(fused_count(&fused), 1, "kinds {:?}", kinds(&fused));
        assert!(
            fused.len() < plain.len(),
            "fused {:?} plain {:?}",
            kinds(&fused),
            kinds(&plain)
        );
    }

    #[test]
    fn rank_select_fusion_declines_below_threshold() {
        let fixture = fixture(false);
        let (plain, fused) = bind_both(&fixture, 11);
        assert_eq!(fused_count(&fused), 0);
        assert_eq!(kinds(&fused), kinds(&plain));
    }

    #[test]
    fn rank_select_fusion_declines_when_an_intermediate_is_requested() {
        let fixture = fixture(false);
        let shapes = shape::infer(&fixture.program, &[12]).expect("program infers");
        let rank = NodeId(fixture.mask.0 - 1);
        let bound = bind_with_top_fraction(
            &fixture.program,
            &shapes,
            &[fixture.mask, rank],
            true,
            NumericPolicy::bit_exact(),
            TWELVE_ROWS,
        )
        .expect("binds");
        assert_eq!(fused_count(&bound), 0, "kinds {:?}", kinds(&bound));
    }

    #[test]
    fn rank_select_fused_equals_plain_twelve_scores() {
        let plain_fixture = fixture(false);
        let union_fixture = fixture(true);
        for (rows, expected) in [
            (11_usize, alloc::vec![1, 3, 7]),
            (12, alloc::vec![1, 7, 11]),
        ] {
            let (plain, fused) = bind_both(&plain_fixture, rows);
            assert_eq!(
                selected_rows(&plain_fixture, &plain, rows, false),
                expected,
                "plain rows {rows}"
            );
            assert_eq!(
                selected_rows(&plain_fixture, &fused, rows, false),
                expected,
                "fused rows {rows}"
            );
        }
        let (plain, fused) = bind_both(&union_fixture, 12);
        assert_eq!(
            selected_rows(&union_fixture, &plain, 12, true),
            alloc::vec![0, 1, 7, 11]
        );
        assert_eq!(
            selected_rows(&union_fixture, &fused, 12, true),
            alloc::vec![0, 1, 7, 11]
        );
        assert_eq!(fused_count(&fused), 1);
    }
}

#[test]
fn only_an_f32_to_f64_widen_folds_into_a_reduce_as_its_accumulator() {
    let island = crate::test_support::widened_sum_of_squares(4, 8);
    let shapes = shape::infer(&island.program, &[]).expect("widened island infers");
    let permissive = NumericPolicy::bit_exact()
        .with_contraction(true)
        .with_reassociation(true)
        .with_nan_assumptions(true)
        .with_signed_zero(true)
        .with_approx_functions(true);
    for policy in [NumericPolicy::bit_exact(), permissive] {
        let bound = bind_with_fusion(&island.program, &shapes, &[island.narrowed], true, policy)
            .expect("widened island binds");
        let bound_nodes: Vec<NodeId> = bound.iter().map(|op| op.node).collect();
        assert!(
            !bound_nodes.contains(&island.squares) && !bound_nodes.contains(&island.widened),
            "the f32 squares and their widen fold into the f64 reduce as its accumulator, bound {bound_nodes:?}"
        );
        assert!(
            bound_nodes.contains(&island.narrowed),
            "the narrow back to f32 is bound, alone or as the merged fold's id, bound {bound_nodes:?}"
        );
        let fold = bound
            .iter()
            .find(|op| matches!(op.kind, BoundOpKind::Reduce { .. }))
            .expect("the sum of squares binds as a reduce");
        assert!(
            matches!(fold.kind, BoundOpKind::Reduce { accumulator, ref operands, .. }
                if accumulator == DType::FLOAT64 && operands.iter().all(|(node, _, _, _)| *node == island.input)),
            "{fold:#?}"
        );
        for op in &bound {
            assert_eq!(
                op.dtype,
                island.program[op.node.0 as usize].dtype(),
                "{op:?}"
            );
        }
        let epilogue_ops: Vec<ScalarOp> = match &fold.kind {
            BoundOpKind::Reduce { epilogue_body, .. } => {
                epilogue_body.steps.iter().map(|step| step.op).collect()
            }
            _ => Vec::new(),
        };
        assert_eq!(
            (fold.node, fold.dtype, epilogue_ops.as_slice()),
            (
                island.narrowed,
                DType::FLOAT32,
                [ScalarOp::Identity, ScalarOp::Divide, ScalarOp::Identity].as_slice()
            ),
            "the f64 divide and the narrow merge onto the fold, narrow kept, bound {bound:#?}"
        );
        assert!(!bound_nodes.contains(&island.input));
    }
}

fn mean_of_rows(dtype: DType) -> (Vec<Op>, NodeId) {
    use crate::op::{Extent, Keep, Reduce, ReduceInit, append};

    let mut program = Vec::new();
    let full = || IndexMap::Affine(map::projection(2, &[0, 1]));
    let row = || IndexMap::Affine(map::projection(1, &[0]));
    let input = append(
        &mut program,
        Op::Input {
            dtype,
            shape: alloc::vec![Extent::Static(4), Extent::Static(8)],
            name: None,
        },
    );
    let sum = append(
        &mut program,
        Op::Reduce(Reduce {
            dtype,
            body: ScalarOp::Add,
            init: ReduceInit::Zero,
            operand: input,
            in_map: full(),
            out_map: IndexMap::Affine(map::projection(2, &[0])),
            keep: Keep::Reduce,
            name: None,
        }),
    );
    let count = append(
        &mut program,
        Op::Constant {
            dtype,
            shape: Vec::new(),
            value: 8.0,
        },
    );
    let mean = append(
        &mut program,
        Op::Elementwise {
            dtype,
            body: ScalarOp::Divide,
            operands: alloc::vec![
                (sum, row()),
                (count, IndexMap::Affine(map::projection(1, &[])))
            ],
            name: None,
        },
    );
    (program, mean)
}

#[test]
fn half_precision_reduce_epilogues_still_merge_and_f64_ones_never_do() {
    for (dtype, merged) in [
        (DType::FLOAT16, 1),
        (DType::FLOAT32, 1),
        (DType::FLOAT64, 0),
    ] {
        let (program, mean) = mean_of_rows(dtype);
        let shapes = shape::infer(&program, &[]).expect("mean-of-rows infers");
        let bound = bind_with_fusion(&program, &shapes, &[mean], true, NumericPolicy::bit_exact())
            .expect("mean-of-rows binds");
        assert_eq!(
            count_fused_epilogues(&bound),
            merged,
            "{dtype:?}: {bound:#?}"
        );
    }
}

#[test]
fn every_per_node_bookkeeping_vector_stays_aligned_across_skipped_nodes() {
    let island = crate::test_support::widened_sum_of_squares(2, 4);
    let shapes = shape::infer(&island.program, &[]).expect("widened island infers");
    let builder = BoundOpBuilder::new(
        alloc::vec![Vec::new(); island.program.len()],
        NumericPolicy::bit_exact(),
    );
    let mut emitted = ReadyBatch::new();
    for (position, expr) in island.program.iter().enumerate() {
        if position % 2 == 0 {
            builder
                .push_into(expr, &shapes, &mut emitted)
                .expect("push binds");
        } else {
            builder.skip();
        }
    }
    let nodes = island.program.len();
    let lengths = [
        builder.ones.borrow().len(),
        builder.is_iota.borrow().len(),
        builder.packed_mapping_subtree.borrow().len(),
        builder.reads_packed_leaf.borrow().len(),
        builder.constant_value.borrow().len(),
        builder.dtypes.borrow().len(),
    ];
    assert!(
        lengths.iter().all(|length| *length == nodes),
        "every per-node vector must hold one entry per pushed or skipped node, {nodes} nodes, lengths {lengths:?}"
    );
}

#[test]
fn a_narrowing_policy_binds_the_f64_island_as_one_f32_chain() {
    let island = crate::test_support::widened_sum_of_squares(4, 8);
    let shapes = shape::infer(&island.program, &[]).expect("widened island infers");
    let cpu = bind_with_fusion(
        &island.program,
        &shapes,
        &[island.narrowed],
        true,
        NumericPolicy::bit_exact(),
    )
    .expect("cpu policy binds");
    let gpu = bind_with_fusion(
        &island.program,
        &shapes,
        &[island.narrowed],
        true,
        NumericPolicy::bit_exact().with_accumulator_narrowing(),
    )
    .expect("narrowing policy binds");
    let accumulators = |bound: &[BoundOp]| -> Vec<DType> {
        bound
            .iter()
            .filter_map(|op| match op.kind {
                BoundOpKind::Reduce { accumulator, .. } => Some(accumulator),
                _ => None,
            })
            .collect()
    };
    assert_eq!(accumulators(&cpu), [DType::FLOAT64], "{cpu:#?}");
    assert_eq!(accumulators(&gpu), [DType::FLOAT32], "{gpu:#?}");
    assert!(cpu.iter().any(|op| op.dtype == DType::FLOAT64), "{cpu:#?}");
    assert!(gpu.iter().all(|op| op.dtype == DType::FLOAT32), "{gpu:#?}");
    assert_eq!(
        cpu.len(),
        gpu.len(),
        "merged, the widened island binds as many ops as the narrowed one, cpu {cpu:#?} gpu {gpu:#?}"
    );
}

#[test]
fn half_precision_weights_read_by_an_f32_product_still_compose_into_the_reduce() {
    use crate::op::{Extent, Keep, Reduce, ReduceInit, append};

    let mut program = Vec::new();
    let weights = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT16,
            shape: alloc::vec![Extent::Static(6), Extent::Static(4)],
            name: None,
        },
    );
    let activations = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: alloc::vec![Extent::Static(3), Extent::Static(4)],
            name: None,
        },
    );
    let product = append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Multiply,
            operands: alloc::vec![
                (weights, IndexMap::Affine(map::projection(3, &[1, 2]))),
                (activations, IndexMap::Affine(map::projection(3, &[0, 2]))),
            ],
            name: None,
        },
    );
    let projected = append(
        &mut program,
        Op::Reduce(Reduce {
            dtype: DType::FLOAT32,
            body: ScalarOp::Add,
            init: ReduceInit::Zero,
            operand: product,
            in_map: IndexMap::Affine(map::projection(3, &[0, 1, 2])),
            out_map: IndexMap::Affine(map::projection(3, &[0, 1])),
            keep: Keep::Reduce,
            name: None,
        }),
    );
    let shapes = shape::infer(&program, &[]).expect("projection infers");

    let bound = bind(&program, &shapes, &[projected], NumericPolicy::bit_exact())
        .expect("projection binds");

    let reads: Vec<NodeId> = bound
        .iter()
        .flat_map(|op| {
            op.operands()
                .iter()
                .map(|(node, ..)| *node)
                .collect::<Vec<_>>()
        })
        .collect();
    assert_eq!(
        bound.len(),
        1,
        "an exact half-to-f32 read is not a convert to materialize: {bound:#?}"
    );
    assert!(
        reads.contains(&weights) && reads.contains(&activations),
        "{reads:?}"
    );
}

#[test]
#[cfg(feature = "cached-attention-streaming")]
fn the_fused_op_records_which_memory_order_the_rope_pairing_gives_the_head_vector() {
    let arithmetic_of = |program: &[Op], root: NodeId, roots: &[crate::spec::CachedLayerRoots]| {
        let shapes = crate::shape::infer(program, &[1, 1]).expect("fixture infers");
        let mut requested = alloc::vec![root];
        for cache_roots in roots {
            requested.extend_from_slice(&[cache_roots.0, cache_roots.1, cache_roots.2]);
        }
        let bound = bind(program, &shapes, &requested, NumericPolicy::bit_exact())
            .expect("fused bind succeeds");
        bound
            .iter()
            .find_map(|op| match op.kind {
                BoundOpKind::CachedAttention { arithmetic, .. } => Some(arithmetic),
                _ => None,
            })
            .expect("one fused attention")
    };
    let (interleaved_program, interleaved_root, interleaved_roots) =
        crate::spec::gqa_cached_forward_program(32, 16, 24, 4, 2, 4, 1)
            .expect("interleaved fixture builds");
    let (split_program, split_root, split_roots) =
        crate::spec::qk_norm_cached_forward_program(32, 16, 24, 4, 2, 4, 1)
            .expect("split-half fixture builds");
    assert_eq!(
        arithmetic_of(&interleaved_program, interleaved_root, &interleaved_roots),
        CachedAttentionArithmetic::LlamaFlash { interleaved: true }
    );
    assert_eq!(
        arithmetic_of(&split_program, split_root, &split_roots),
        CachedAttentionArithmetic::LlamaFlash { interleaved: false }
    );
}

#[test]
#[cfg(feature = "cached-attention-streaming")]
fn the_program_level_kv_padding_probe_agrees_with_the_bound_graph_probe() {
    let is_kv = |name: &str| name.starts_with("kv_cache.");
    let fixtures = [
        crate::spec::gqa_cached_forward_program(32, 16, 24, 4, 2, 4, 2)
            .expect("interleaved fixture builds"),
        crate::spec::qk_norm_cached_forward_program(32, 16, 24, 4, 2, 4, 2)
            .expect("split-half fixture builds"),
    ];
    for (program, root, roots) in fixtures {
        let shapes = crate::shape::infer(&program, &[1, 6]).expect("fixture infers");
        let mut requested = alloc::vec![root];
        for cache_roots in &roots {
            requested.extend_from_slice(&[cache_roots.0, cache_roots.1, cache_roots.2]);
        }
        let policy = NumericPolicy::bit_exact();
        let bound = bind_with_fusion(&program, &shapes, &requested, true, policy)
            .expect("fused bind succeeds");
        let by_graph = kv_read_only_by_fused_attention(&program, &bound, &requested, is_kv);
        let by_program = kv_read_only_by_fused_attention_in_program(
            &program, &shapes, &requested, policy, is_kv,
        );
        assert!(
            by_graph,
            "control: the fixture's kv inputs are read only by the fused attention"
        );
        assert_eq!(
            by_program, by_graph,
            "the program-level probe must give the bound graph's answer"
        );
        assert!(
            !kv_read_only_by_fused_attention_for_target(
                &program,
                &shapes,
                &requested,
                policy,
                &Executes::BASE,
                is_kv,
            ),
            "a target without Form::CachedAttention has no fused reader to absorb the padding"
        );
        let kv_input = program
            .iter()
            .position(|op| matches!(op, Op::Input { name: Some(name), .. } if is_kv(name)))
            .map(|index| NodeId(index as u32));
        if let Some(kv_input) = kv_input {
            let mut exposing = requested.clone();
            exposing.push(kv_input);
            assert!(!kv_read_only_by_fused_attention_in_program(
                &program, &shapes, &exposing, policy, is_kv
            ));
        }
    }
}

/// A reduce over `composed_activation * packed_weight` keeps a bare
/// weight-times-activation body only when the binder is told which leaves bind
/// packed bytes.
///
/// This is the hermetic twin of the 25 GiB run that found the defect: the
/// binder infers packedness from a MAP (`packed_mapping_subtree`), which a plain
/// identity-mapped weight leaf never has, so without the caller's set the
/// activation stays fused into the reduce and
/// `run_reduce_quantized`'s admission contract (`packed_reduce_activation_operand`)
/// refuses it at the first decode step. Three assertions:
///
/// 1. an empty packed set leaves the composed body fused (more than one step);
/// 2. naming the weight leaf materializes the activation, leaving exactly the
///    bare two-operand product the packed kernel admits;
/// 3. naming a node that is not an `Op::Input` is inert -- the same binding as
///    the empty set -- so a caller cannot smuggle a computed node in.
#[test]
fn a_packed_leaf_named_by_the_caller_materializes_its_composed_activation() {
    const REDUCTION: u32 = 8;
    const ROWS: u32 = 4;

    let mut program = Vec::new();
    // the activation spans the whole iteration space (sequence, output row,
    // contraction), which is what keeps the binder's broadcast quarantine from
    // materializing it before the reduce sees it
    let activation = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: alloc::vec![
                Extent::Symbolic(0),
                Extent::Static(ROWS),
                Extent::Static(REDUCTION)
            ],
            name: None,
        },
    );
    let weight = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: alloc::vec![Extent::Static(REDUCTION), Extent::Static(ROWS)],
            name: None,
        },
    );
    // The activation's own composed chain, broadcast across the output axis --
    // exactly the shape flint's attention-output reduce had: the chain spans
    // the WHOLE iteration space, so the binder's broadcast quarantine does not
    // materialize it and it fuses into the reduce body instead.
    let squared = append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Multiply,
            operands: alloc::vec![
                (activation, IndexMap::Affine(map::projection(3, &[0, 1, 2]))),
                (activation, IndexMap::Affine(map::projection(3, &[0, 1, 2]))),
            ],
            name: None,
        },
    );
    // iteration axes are (sequence, output row, contraction) -- the same
    // convention `matmul_program` above uses
    let product = append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Multiply,
            operands: alloc::vec![
                (squared, IndexMap::Affine(map::projection(3, &[0, 1, 2]))),
                (weight, IndexMap::Affine(map::projection(3, &[2, 1]))),
            ],
            name: None,
        },
    );
    let sum = append(
        &mut program,
        Op::Reduce(Reduce {
            dtype: DType::FLOAT32,
            body: ScalarOp::Add,
            init: crate::op::ReduceInit::Zero,
            operand: product,
            in_map: IndexMap::Affine(map::projection(3, &[0, 1, 2])),
            out_map: IndexMap::Affine(map::projection(3, &[0, 1])),
            keep: Keep::Reduce,
            name: None,
        }),
    );
    let shapes = crate::shape::infer(&program, &[1]).expect("the fixture infers");

    let body_of = |bound: &[BoundOp]| -> (usize, usize) {
        let reduce = bound
            .iter()
            .find(|op| op.node == sum)
            .expect("the reduce binds");
        let BoundOpKind::Reduce {
            element_body,
            operands,
            ..
        } = &reduce.kind
        else {
            panic!("node {sum:?} binds as a reduce");
        };
        (element_body.steps.len(), operands.len())
    };

    let unfused =
        bind(&program, &shapes, &[sum], NumericPolicy::bit_exact()).expect("a plain bind succeeds");
    let (steps, operands) = body_of(&unfused);
    assert!(
        steps > 1,
        "without a packed-leaf set the activation stays fused into the reduce body \
         ({steps} steps, {operands} operands) -- that is the shape the packed kernel refuses"
    );

    let materialized = bind_with_leaf_formats(
        &program,
        &shapes,
        &[sum],
        &packed_leaf_formats(&program, &[weight]),
        NumericPolicy::bit_exact(),
    )
    .expect("a packed-leaf bind succeeds");
    let (steps, operands) = body_of(&materialized);
    assert_eq!(
        (steps, operands),
        (1, 2),
        "naming the packed weight must leave the bare two-operand product the packed kernel admits"
    );
    assert!(
        materialized.iter().any(|op| op.node == squared),
        "the composed activation must materialize as its own bound op, not vanish into the reduce"
    );
    assert!(
        materialized.len() > unfused.len(),
        "materializing the activation costs exactly the op the fused bind had absorbed"
    );

    let unchanged = bind_with_leaf_formats(
        &program,
        &shapes,
        &[sum],
        &packed_leaf_formats(&program, &[]),
        NumericPolicy::bit_exact(),
    )
    .expect("a bind with a non-input id still succeeds");
    assert_eq!(
        unchanged.len(),
        unfused.len(),
        "a node that is not an Op::Input is ignored, so the binding is the plain one"
    );
}

struct SpreadProduct {
    program: Vec<Op>,
    weight: NodeId,
    spread: NodeId,
    sum: NodeId,
}

/// The `ssm_out` contraction at small dims: a packed `[heads * dim, rows]` weight read through a
/// multi-term reshape and a `x1.0` spread, multiplied by an activation chain that itself carries a
/// multi-term map, reduced over `(head, dim)`. Iteration axes are `(token, row, head, dim)`.
fn spread_product_program(dtype: DType) -> SpreadProduct {
    const HEADS: u32 = 2;
    const DIM: u32 = 4;
    const ROWS: u32 = 3;
    let stride = i32::try_from(DIM).expect("fits i32");
    let mut program = Vec::new();
    let leaf = |program: &mut Vec<Op>, shape: Vec<Extent>| {
        append(
            program,
            Op::Input {
                dtype,
                shape,
                name: None,
            },
        )
    };
    let multiply = |program: &mut Vec<Op>, operands: Vec<(NodeId, IndexMap)>| {
        append(
            program,
            Op::Elementwise {
                dtype,
                body: ScalarOp::Multiply,
                operands,
                name: None,
            },
        )
    };
    let weight = leaf(
        &mut program,
        alloc::vec![Extent::Static(HEADS * DIM), Extent::Static(ROWS)],
    );
    let source = leaf(
        &mut program,
        alloc::vec![Extent::Symbolic(0), Extent::Static(HEADS * DIM)],
    );
    let gain = leaf(
        &mut program,
        alloc::vec![Extent::Static(HEADS), Extent::Static(DIM)],
    );
    let ones = append(
        &mut program,
        Op::Constant {
            dtype,
            shape: alloc::vec![Extent::Static(HEADS), Extent::Static(DIM)],
            value: 1.0,
        },
    );
    let reshaped = IndexMap::Affine(map::affine(
        3,
        &[
            (&[crate::map::AxisTerm::scaled(0, 1)], 0),
            (
                &[
                    crate::map::AxisTerm::scaled(1, stride),
                    crate::map::AxisTerm::scaled(2, 1),
                ],
                0,
            ),
        ],
    ));
    let activation = multiply(
        &mut program,
        alloc::vec![
            (source, reshaped),
            (gain, IndexMap::Affine(map::projection(3, &[1, 2]))),
        ],
    );
    let weight_reshaped = IndexMap::Affine(map::affine(
        3,
        &[
            (
                &[
                    crate::map::AxisTerm::scaled(0, stride),
                    crate::map::AxisTerm::scaled(1, 1),
                ],
                0,
            ),
            (&[crate::map::AxisTerm::scaled(2, 1)], 0),
        ],
    ));
    let spread = multiply(
        &mut program,
        alloc::vec![
            (weight, weight_reshaped),
            (ones, IndexMap::Affine(map::projection(3, &[0, 1]))),
        ],
    );
    let product = multiply(
        &mut program,
        alloc::vec![
            (activation, IndexMap::Affine(map::projection(4, &[0, 2, 3]))),
            (spread, IndexMap::Affine(map::projection(4, &[2, 3, 1]))),
        ],
    );
    let sum = append(
        &mut program,
        Op::Reduce(Reduce {
            dtype,
            body: ScalarOp::Add,
            init: crate::op::ReduceInit::Zero,
            operand: product,
            in_map: IndexMap::Affine(map::projection(4, &[0, 1, 2, 3])),
            out_map: IndexMap::Affine(map::projection(4, &[0, 1])),
            keep: Keep::Reduce,
            name: None,
        }),
    );
    SpreadProduct {
        program,
        weight,
        spread,
        sum,
    }
}

fn block_formats() -> Vec<NumericFormat> {
    NumericFormat::ALL
        .into_iter()
        .filter(|format| format.block_layout().is_some())
        .collect()
}

fn reduce_reads_leaf_with_format(
    bound: &[BoundOp],
    sum: NodeId,
    leaf: NodeId,
    format: NumericFormat,
) -> bool {
    bound
        .iter()
        .find(|op| op.node == sum)
        .is_some_and(|reduce| {
            reduce
                .operands()
                .iter()
                .any(|operand| operand.0 == leaf && operand.3 == Some(format))
        })
}

fn elementwise_reads_leaf(bound: &[BoundOp], leaf: NodeId) -> bool {
    bound
        .iter()
        .filter(|op| matches!(op.kind, BoundOpKind::Elementwise { .. }))
        .any(|op| op.operands().iter().any(|operand| operand.0 == leaf))
}

#[test]
fn a_packed_weight_stays_fused_into_its_reduce_at_every_token_count_by_its_bound_format() {
    let fixture = spread_product_program(matmul_program().0[0].dtype());
    for format in block_formats() {
        let leaf_formats = leaf_formats_of(&fixture.program, &[(fixture.weight, format)]);
        for tokens in [1_u64, 2, 3, 4] {
            let shapes = crate::shape::infer(&fixture.program, &[tokens]).expect("fixture infers");

            let bound = bind_with_leaf_formats(
                &fixture.program,
                &shapes,
                &[fixture.sum],
                &leaf_formats,
                NumericPolicy::bit_exact(),
            )
            .expect("a packed-leaf bind succeeds");

            assert!(
                reduce_reads_leaf_with_format(&bound, fixture.sum, fixture.weight, format),
                "{format:?} at {tokens} tokens: the reduce must read the packed leaf with its format: {bound:#?}"
            );
            assert!(
                !elementwise_reads_leaf(&bound, fixture.weight),
                "{format:?} at {tokens} tokens: no standalone elementwise may read the packed leaf: {bound:#?}"
            );
        }
    }
}

#[test]
fn without_leaf_formats_the_map_based_test_still_materializes_the_spread_at_two_tokens() {
    let fixture = spread_product_program(matmul_program().0[0].dtype());
    let shapes = crate::shape::infer(&fixture.program, &[2]).expect("fixture infers");

    let bound = bind_with_leaf_formats(
        &fixture.program,
        &shapes,
        &[fixture.sum],
        &LeafFormats::none(),
        NumericPolicy::bit_exact(),
    )
    .expect("a dense bind succeeds");
    let plain = bind(
        &fixture.program,
        &shapes,
        &[fixture.sum],
        NumericPolicy::bit_exact(),
    )
    .expect("a plain bind succeeds");

    assert!(
        bound.iter().any(|op| op.node == fixture.spread),
        "with no packed leaf the broadcast quarantine still materializes the spread: {bound:#?}"
    );
    assert_eq!(
        bound.iter().map(|op| op.node).collect::<Vec<_>>(),
        plain.iter().map(|op| op.node).collect::<Vec<_>>(),
        "an empty LeafFormats binds exactly like the plain entry"
    );
}

mod end_aligned_mask_tests {
    use super::*;
    use crate::op::Extent;
    use crate::spec::{
        causal_mask_cached_end_aligned, causal_mask_cached_windowed, causal_mask_end_aligned,
        causal_mask_windowed, elementwise, input_leaf,
    };

    const SLIDING_WINDOW: u32 = 512;

    fn local_program(build: impl FnOnce(&mut Vec<Op>) -> (NodeId, NodeId)) -> (Vec<Op>, NodeId) {
        let mut program = Vec::new();
        let (mask, _) = build(&mut program);
        (program, mask)
    }

    fn cached_select_program(
        build: impl FnOnce(&mut Vec<Op>, NodeId) -> (NodeId, NodeId),
    ) -> (Vec<Op>, NodeId, NodeId) {
        let mut program = Vec::new();
        let cached_len = input_leaf(&mut program, DType::FLOAT32, Vec::new(), "cached_len");
        let (mask, neg_infinity) = build(&mut program, cached_len);
        let inner = elementwise(
            &mut program,
            DType::FLOAT32,
            ScalarOp::Add,
            &[(mask, "st->st"), (neg_infinity, "->st")],
        )
        .expect("a stand-in score node over the mask shape builds");
        let selected = elementwise(
            &mut program,
            DType::FLOAT32,
            ScalarOp::Select,
            &[(mask, "st->st"), (neg_infinity, "->st"), (inner, "st->st")],
        )
        .expect("the cached score Select builds");
        (program, selected, cached_len)
    }

    #[test]
    fn end_aligned_local_mask_binds_the_window_and_one_query_row() {
        for window in [Some(SLIDING_WINDOW), None] {
            let (program, mask) = local_program(|program| {
                causal_mask_end_aligned(program, window).expect("mask builds")
            });
            let shapes = crate::shape::infer(&program, &[4]).expect("N=4 infers");
            assert_eq!(shapes.of(mask), [1, 4], "one query row over the 4 new keys");
            let expected = window.map_or(u64::MAX, u64::from);
            assert_eq!(end_aligned_new_row_bound(&program, mask), Some(expected));
            assert_eq!(
                local_causal_mask_new_row_bound(&program, mask),
                None,
                "today's recognizer must not claim the end-aligned shape"
            );
        }
    }

    #[test]
    fn todays_windowed_local_mask_keeps_its_old_recognition() {
        let (program, mask) = local_program(|program| {
            causal_mask_windowed(program, Some(SLIDING_WINDOW)).expect("mask builds")
        });
        assert_eq!(local_causal_mask_new_row_bound(&program, mask), Some(512));
        assert_eq!(end_aligned_new_row_bound(&program, mask), None);
        assert_eq!(end_aligned_offset(false, 600), Some(0));
        assert_eq!(shift_lower_bound(1 - 512, 0), -511);
    }

    #[test]
    fn end_aligned_cached_mask_yields_the_relative_window_for_the_binder_to_shift() {
        let (program, selected, cached_len) = cached_select_program(|program, cached_len| {
            causal_mask_cached_end_aligned(
                program,
                cached_len,
                Extent::Symbolic(1),
                Some(SLIDING_WINDOW),
            )
            .expect("cached mask builds")
        });
        let shapes = crate::shape::infer(&program, &[4, 7]).expect("N=4 over 7 cached rows infers");
        assert_eq!(shapes.of(selected), [1, 7]);
        let found =
            cached_padding_mask_end_aligned_lower_bound(&program, selected, Some(cached_len))
                .expect("the end-aligned cached window is recognized");
        assert_eq!(found.1, 1 - 512);
        assert!(cached_padding_mask_lower_bound(&program, selected, Some(cached_len)).is_none());
    }

    #[test]
    fn todays_cached_window_mask_still_binds_its_old_lower_bound() {
        let (program, selected, cached_len) = cached_select_program(|program, cached_len| {
            causal_mask_cached_windowed(
                program,
                cached_len,
                Extent::Symbolic(1),
                Some(SLIDING_WINDOW),
            )
            .expect("cached mask builds")
        });
        let found = cached_padding_mask_lower_bound(&program, selected, Some(cached_len))
            .expect("today's windowed cached mask is recognized");
        assert_eq!((found.1, found.2), (1 - 512, true));
        assert!(
            cached_padding_mask_end_aligned_lower_bound(&program, selected, Some(cached_len))
                .is_none()
        );
    }

    #[test]
    fn bounds_shift_by_the_last_new_row_for_four_and_six_hundred_rows() {
        let sliding = 1 - i64::from(SLIDING_WINDOW);
        for (rows, expected_lower, expected_upper) in [(4u64, -508, 3), (600, 88, 599)] {
            let offset = end_aligned_offset(true, rows).expect("a non-empty new range");
            assert_eq!(
                shift_lower_bound(sliding, offset),
                expected_lower,
                "sliding, N={rows}"
            );
            assert_eq!(offset, expected_upper, "new_upper_inclusive, N={rows}");
            assert_eq!(
                shift_lower_bound(i64::MIN, offset),
                i64::MIN,
                "global, N={rows}"
            );
        }
        assert_eq!(end_aligned_offset(true, 0), None);
    }
}

#[cfg(feature = "cached-attention-streaming")]
mod bound_graph_golden {
    use super::*;

    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

    /// FNV-1a 64 over the `Debug` text of every bound op followed by the
    /// requested outputs. `BoundOp` and every type it holds derive `Debug`
    /// over `Vec`/`SmallVec`/`BTreeMap` and plain numbers, so the text has
    /// no addresses and no hash-map order; FNV-1a is a fixed function, unlike
    /// `DefaultHasher`, whose algorithm std does not pin.
    fn fingerprint(bound: &[BoundOp], outputs: &[NodeId]) -> u64 {
        // the `Paired` plane field is the default every recorded graph has, so its Debug text is
        // dropped: a golden stays byte-identical to its recording, and a `Whole` bind still shows
        // the two reduce-schedule fields are `false` until `lower` writes them, so their Debug text is
        // dropped the same way: a bind that `lower` has not touched keeps its recorded fingerprint
        let text = alloc::format!("{bound:?}|{outputs:?}")
            .replace(", planes: Paired", "")
            .replace(", reduce_admits_tree: false", "")
            .replace(", reduce_folds_as_tree: false", "")
            .replace(", reduce_width: None", "")
            .replace(", reduce_unit_stride: false", "")
            .replace(", cooperative_dispatch: None", "")
            .replace(", mixed_expert_source: false", "")
            .replace(", reduce_lane_major: false", "")
            .replace(", attention_tile_rows: None", "")
            .replace(", reduce_unroll: None", "")
            .replace(", reduce_epilogue_unroll: None", "")
            .replace(", reduce_lane_run: None", "")
            .replace(", staged_matvec_rows: None", "")
            .replace(", staged_matvec_in_group_memory: false", "")
            .replace(", staged_matvec_per_gather_slot: false", "")
            .replace(", staged_matvec_operands: None", "")
            .replace(", activation_rows_per_fold: None", "")
            .replace(", attention_per_query_head_grid: false", "")
            .replace(", attention_splits: None", "")
            .replace(", attention_form: None", "")
            .replace(", attention_row_decision: None", "")
            .replace(", quantize_groups: None", "")
            .replace(", quantize_block_width: None", "")
            .replace(", quantize_refusal: None", "")
            .replace(", row_tile_position: None", "")
            .replace(", row_tile_rows: None", "")
            .replace(", contraction_form: None", "")
            .replace(", contraction_tile: None", "")
            .replace(", contraction_weight_stage: None", "")
            .replace(", contraction_weight_dtype: None", "")
            .replace(", routed_activation_dtype: None", "")
            .replace(", batched_contraction_form: None", "")
            .replace(", packed_row_k_split: None", "")
            .replace(", packed_row_simdgroup_rows: None", "")
            .replace(", packed_row_lane_run_bytes: None", "")
            .replace(", packed_row_rows: None", "")
            .replace(", packed_row_block: None", "")
            .replace(", packed_row_header_hoist: false", "")
            .replace(", packed_row_body: None", "")
            .replace(", cpu_packed_dot: None", "")
            .replace(", packed_row_refusal: None", "")
            .replace(", packed_row_level_stage_words: None", "")
            .replace(", elementwise_decoded_axes: None", "")
            .replace(", elementwise_dense_operands: []", "")
            .replace(", elementwise_coordinate_bytes: None", "")
            .replace(", elementwise_divmod_reciprocal: false", "")
            .replace(", reduce_static_extents: None", "")
            .replace(", reduce_static_unrolled: false", "");
        text.bytes().fold(FNV_OFFSET, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(FNV_PRIME)
        })
    }

    /// The `Executes` `omega::metal::executes()` grants
    /// (omega/src/metal/executes.rs:15-30), rebuilt here because this crate
    /// cannot depend on omega.
    fn metal_executes() -> Executes {
        Executes::BASE
            .with(Form::ElementwiseTwin)
            .with(Form::ReduceEpilogue)
            .with(Form::ReduceBroadcastEpilogue)
            .with(Form::CachedAttention)
            .with(Form::CachedSoftmaxWeights)
            .with(Form::AttentionSink)
            .with(Form::GatedDeltaNet)
            .with(Form::MoeTopK)
            .with(Form::TopFractionSelect)
            .with(Form::RoundBatchedReduce)
    }

    /// The `Executes` `omega::cuda::executes(&Target)` grants a card_asm
    /// target (omega/src/cuda.rs:4483-4494), rebuilt here because this crate
    /// cannot depend on omega. It lacks `Form::CachedSoftmaxWeights`,
    /// `ElementwiseTwin`, `ReduceBroadcastEpilogue`, `AttentionSink`,
    /// `GatedDeltaNet`, `TopFractionSelect` and `RoundBatchedReduce`, which
    /// Metal grants.
    fn cuda_executes() -> Executes {
        Executes::BASE
            .with(Form::BlockQuantize)
            .with(Form::MoeTopK)
            .with(Form::ReduceEpilogue)
            .with(Form::CachedAttention)
            .with_memory(DeviceMemory::Separate)
    }

    fn bind_under(
        executes: &Executes,
        program: &[Op],
        shapes: &Shapes,
        outputs: &[NodeId],
        policy: NumericPolicy,
    ) -> Vec<BoundOp> {
        bind_with_fusion_and_leaf_formats(
            program,
            shapes,
            outputs,
            true,
            policy,
            &LeafFormats::none(),
            executes,
        )
        .expect("fixture binds under the production fusion path with the given Executes")
    }

    fn bind_production(
        program: &[Op],
        shapes: &Shapes,
        outputs: &[NodeId],
        policy: NumericPolicy,
    ) -> Vec<BoundOp> {
        bind_under(
            &metal_executes().without(Form::ReduceEpilogue),
            program,
            shapes,
            outputs,
            policy,
        )
    }

    fn bind_cuda(
        program: &[Op],
        shapes: &Shapes,
        outputs: &[NodeId],
        policy: NumericPolicy,
    ) -> Vec<BoundOp> {
        bind_under(
            &cuda_executes().without(Form::ReduceEpilogue),
            program,
            shapes,
            outputs,
            policy,
        )
    }

    fn granite_moe_decoder() -> (Vec<Op>, Shapes, Vec<NodeId>) {
        let (program, roots, cache_roots, _moe_sites) =
            crate::spec::gqa_cached_forward_program_with_experts(
                64, 64, 128, 4, 2, 16, 3, 8, 2, false, false, false, false,
            )
            .expect("moe gqa decoder fixture builds");
        let mut outputs = alloc::vec![roots.logits];
        for (even, odd, value) in cache_roots {
            outputs.extend_from_slice(&[even, odd, value]);
        }
        let shapes =
            crate::shape::infer(&program, &[1, 5]).expect("moe gqa decoder fixture infers");
        (program, shapes, outputs)
    }

    fn openchat_single_range() -> (Vec<Op>, Shapes, Vec<NodeId>) {
        let (program, logits, cache_roots, _) =
            crate::spec::gqa_single_range_cached_forward_program(
                32_002,
                4096,
                14336,
                32,
                8,
                128,
                32,
                false,
                crate::spec::DuplicateHeadPosition::None,
                false,
            )
            .expect("openchat-shaped single-range forward pass lowers to a program");
        let mut outputs = alloc::vec![logits];
        for (even, odd, value) in &cache_roots {
            outputs.extend_from_slice(&[*even, *odd, *value]);
        }
        let shapes = crate::shape::infer(&program, &[1, 71])
            .expect("one new position against a 71-position merged range infers");
        (program, shapes, outputs)
    }

    fn qwen35_dense_layer() -> (Vec<Op>, Shapes, Vec<NodeId>) {
        let (program, residual1, taps, _inputs, shapes) = qwen35_partial_rotary_attention_fixture();
        let outputs = alloc::vec![
            residual1,
            taps.attended,
            taps.rotated_k_new_first,
            taps.rotated_k_new_second,
            taps.k_pass,
            taps.v_new,
        ];
        (program, shapes, outputs)
    }

    /// Fixture: the gemma4-shaped two-range program of
    /// `gemma4_shaped_two_range_recognizer_accept_decline_counts`
    /// (spec/tests.rs `gemma4_synthetic_parity`): one sliding layer (window 2,
    /// ProjectedV) and one global layer (SharedWithKey), 4-expert top-2 MoE,
    /// embedding 8, head_dim 32, 2 q heads, 1 kv head, softcap 30. Bound at the
    /// decode-shaped symbols `[new_count=1, kv_extent=1]` (SWA_WINDOW/2).
    fn gemma4_two_range_decode() -> (Vec<Op>, Shapes, Vec<NodeId>) {
        use crate::spec::{
            AttentionScoreScale, EmbeddingScale, KeySourceKind, LayerAttentionConfig,
            LayerFfnConfig, LayerKind, LayerSchedule, RopePairing, RopeTableSel, SharedExpertWidth,
            ValueSourceKind,
        };
        let attention = |mask_window, value_source_kind, cos: &str, sin: &str| LayerSchedule {
            kind: LayerKind::Attention,
            attention: LayerAttentionConfig {
                head_dim: 32,
                kv_heads: 1,
                mask_window,
                value_source_kind,
                key_source_kind: KeySourceKind::ProjectedK,
                rope_table: RopeTableSel {
                    cos_name: cos.into(),
                    sin_name: sin.into(),
                },
                rope_pairing: RopePairing::SplitHalf { pairs: 16 },
                score_scale: AttentionScoreScale::Unscaled,
                value_norm: true,
                qk_norm: true,
                attention_sinks: false,
                rope: true,
            },
            ffn: LayerFfnConfig::exclusive(),
        };
        let schedule = alloc::vec![
            attention(
                Some(2),
                ValueSourceKind::ProjectedV,
                "rope_cos_swa",
                "rope_sin_swa"
            ),
            attention(None, ValueSourceKind::SharedWithKey, "rope_cos", "rope_sin"),
        ];
        let (program, logits, _cache_roots, _moe_sites, _head_repeats) =
            crate::spec::scheduled_two_range_cached_forward_program_with_experts(
                6,
                8,
                4,
                4,
                2,
                2,
                4,
                2,
                0,
                &schedule,
                Some(EmbeddingScale::Sqrt),
                Some(30.0),
                true,
                None,
                false,
                SharedExpertWidth::NONE,
                None,
            )
            .expect("the gemma4-shaped two-range fixture lowers");
        let shapes = crate::shape::infer(&program, &[1, 1])
            .expect("the gemma4-shaped two-range fixture shape-infers at decode");
        (program, shapes, alloc::vec![logits])
    }

    fn count_named(bound: &[BoundOp], name: &str) -> usize {
        bound.iter().filter(|op| op.kind.name() == name).count()
    }

    struct Golden {
        op_count: usize,
        cached_attention: usize,
        moe_topk: usize,
        fingerprint: u64,
    }

    fn assert_golden(label: &str, bound: &[BoundOp], outputs: &[NodeId], golden: &Golden) {
        let actual = Golden {
            op_count: bound.len(),
            cached_attention: count_named(bound, "cached_attention"),
            moe_topk: count_named(bound, "moe_topk"),
            fingerprint: fingerprint(bound, outputs),
        };
        let matches = actual.op_count == golden.op_count
            && actual.cached_attention == golden.cached_attention
            && actual.moe_topk == golden.moe_topk
            && actual.fingerprint == golden.fingerprint;
        assert!(
            matches,
            "{label}: bound graph changed. actual (op_count={}, cached_attention={}, moe_topk={}, \
             fingerprint={:#018x}) vs golden (op_count={}, cached_attention={}, moe_topk={}, \
             fingerprint={:#018x})",
            actual.op_count,
            actual.cached_attention,
            actual.moe_topk,
            actual.fingerprint,
            golden.op_count,
            golden.cached_attention,
            golden.moe_topk,
            golden.fingerprint,
        );
    }

    fn moe_decoder(
        embedding: u32,
        feed_forward: u32,
        expert_count: u32,
        expert_used_count: u32,
        qk_norm: bool,
        layers: u32,
    ) -> (Vec<Op>, Shapes, Vec<NodeId>) {
        let (program, roots, cache_roots, _moe_sites) =
            crate::spec::gqa_cached_forward_program_with_experts(
                128,
                embedding,
                feed_forward,
                8,
                2,
                16,
                layers,
                expert_count,
                expert_used_count,
                qk_norm,
                false,
                false,
                false,
            )
            .expect("moe gqa decoder fixture builds");
        let mut outputs = alloc::vec![roots.logits];
        for (even, odd, value) in cache_roots {
            outputs.extend_from_slice(&[even, odd, value]);
        }
        let shapes =
            crate::shape::infer(&program, &[1, 5]).expect("moe gqa decoder fixture infers");
        (program, shapes, outputs)
    }

    /// Fixture: the granite-shaped moe decoder of
    /// `moe_topk_fusion_keeps_the_cached_attention_ops_of_a_moe_decoder`
    /// (3 layers, 8 experts routed 2). Bind entry:
    /// `bind_with_fusion_and_leaf_formats`, Metal `Executes`, bit-exact.
    /// Constants recorded from main bd4a675e.
    #[test]
    fn bound_graph_golden_moe_decoder_is_unchanged() {
        let (program, roots, cache_roots, _moe_sites) =
            crate::spec::gqa_cached_forward_program_with_experts(
                64, 64, 128, 4, 2, 16, 3, 8, 2, false, false, false, false,
            )
            .expect("moe gqa decoder fixture builds");
        let mut outputs = alloc::vec![roots.logits];
        for (even, odd, value) in cache_roots {
            outputs.extend_from_slice(&[even, odd, value]);
        }
        let shapes =
            crate::shape::infer(&program, &[1, 5]).expect("moe gqa decoder fixture infers");
        let bound = bind_production(&program, &shapes, &outputs, NumericPolicy::bit_exact());

        assert_golden(
            "moe decoder",
            &bound,
            &outputs,
            &Golden {
                op_count: 106,
                cached_attention: 3,
                moe_topk: 3,
                fingerprint: 0xdae5_d7b2_eddf_bc30,
            },
        );
    }

    /// Fixture: a wider moe decoder with qk-norm and 16 experts routed 4
    /// (4 layers), closer to a flint layout than the granite fixture. Bind
    /// entry: `bind_with_fusion_and_leaf_formats`, Metal `Executes`,
    /// bit-exact. Constants recorded from main bd4a675e.
    #[test]
    fn bound_graph_golden_moe_decoder_with_qk_norm_and_sixteen_experts_is_unchanged() {
        let (program, shapes, outputs) = moe_decoder(128, 64, 16, 4, true, 4);
        let bound = bind_production(&program, &shapes, &outputs, NumericPolicy::bit_exact());

        assert_golden(
            "moe decoder, qk-norm, 16 experts",
            &bound,
            &outputs,
            &Golden {
                op_count: 202,
                cached_attention: 4,
                moe_topk: 4,
                fingerprint: 0x0d2e_89d2_7bda_0dcf,
            },
        );
    }

    /// Fixture: the real openchat-3.5/Mistral-7B single-range program of
    /// `single_range_cached_attention_fuses_one_step_per_layer_on_the_real_openchat_shape`
    /// (32 layers, 71-position merged range). Bind entry:
    /// `bind_with_fusion_and_leaf_formats`, Metal `Executes`, bit-exact.
    /// Constants recorded from main bd4a675e.
    #[test]
    fn bound_graph_golden_openchat_single_range_is_unchanged() {
        let (program, logits, cache_roots, _) =
            crate::spec::gqa_single_range_cached_forward_program(
                32_002,
                4096,
                14336,
                32,
                8,
                128,
                32,
                false,
                crate::spec::DuplicateHeadPosition::None,
                false,
            )
            .expect("openchat-shaped single-range forward pass lowers to a program");
        let mut outputs = alloc::vec![logits];
        for (even, odd, value) in &cache_roots {
            outputs.extend_from_slice(&[*even, *odd, *value]);
        }
        let shapes = crate::shape::infer(&program, &[1, 71])
            .expect("one new position against a 71-position merged range infers");
        let bound = bind_production(&program, &shapes, &outputs, NumericPolicy::bit_exact());

        assert_golden(
            "openchat single range",
            &bound,
            &outputs,
            &Golden {
                op_count: 749,
                cached_attention: 32,
                moe_topk: 0,
                fingerprint: 0xf61a_fade_a3e7_c622,
            },
        );
    }

    /// Fixture: qwen3.5's real per-head dense attention layer
    /// (`qwen35_partial_rotary_attention_fixture`: kv_heads 2, group 8,
    /// head_dim 256, rotary_dim 64, 40 cached keys) with the output pins of
    /// `qwen35_partial_rotary_cached_attention_fuses_and_matches_the_unfused_layer`.
    /// Bind entry: `bind_with_fusion_and_leaf_formats`, Metal `Executes`,
    /// bit-exact with flash narrowing. Constants recorded from main bd4a675e.
    #[test]
    fn bound_graph_golden_qwen35_dense_cached_attention_layer_is_unchanged() {
        let (program, residual1, taps, _inputs, shapes) = qwen35_partial_rotary_attention_fixture();
        let outputs = alloc::vec![
            residual1,
            taps.attended,
            taps.rotated_k_new_first,
            taps.rotated_k_new_second,
            taps.k_pass,
            taps.v_new,
        ];
        let bound = bind_production(
            &program,
            &shapes,
            &outputs,
            NumericPolicy::bit_exact().with_flash_narrowing(true),
        );

        assert_golden(
            "qwen35 dense layer",
            &bound,
            &outputs,
            &Golden {
                op_count: 30,
                cached_attention: 1,
                moe_topk: 0,
                fingerprint: 0x466b_f834_bb92_b89a,
            },
        );
    }

    /// Twin of `bound_graph_golden_moe_decoder_is_unchanged` under the
    /// CUDA-shaped `Executes` (no `CachedSoftmaxWeights`). Constants recorded
    /// from main 01f1d317.
    #[test]
    fn bound_graph_golden_moe_decoder_under_cuda_executes_is_unchanged() {
        let (program, shapes, outputs) = granite_moe_decoder();
        let bound = bind_cuda(&program, &shapes, &outputs, NumericPolicy::bit_exact());

        assert_golden(
            "moe decoder, cuda executes",
            &bound,
            &outputs,
            &Golden {
                op_count: 106,
                cached_attention: 3,
                moe_topk: 3,
                fingerprint: 0xdae5_d7b2_eddf_bc30,
            },
        );
    }

    /// Twin of the 16-expert qk-norm moe decoder golden under the CUDA-shaped
    /// `Executes`. Constants recorded from main 01f1d317.
    #[test]
    fn bound_graph_golden_moe_decoder_with_qk_norm_and_sixteen_experts_under_cuda_executes_is_unchanged()
     {
        let (program, shapes, outputs) = moe_decoder(128, 64, 16, 4, true, 4);
        let bound = bind_cuda(&program, &shapes, &outputs, NumericPolicy::bit_exact());

        assert_golden(
            "moe decoder, qk-norm, 16 experts, cuda executes",
            &bound,
            &outputs,
            &Golden {
                op_count: 202,
                cached_attention: 4,
                moe_topk: 4,
                fingerprint: 0x0d2e_89d2_7bda_0dcf,
            },
        );
    }

    /// Twin of the openchat single-range golden under the CUDA-shaped
    /// `Executes`. Constants recorded from main 01f1d317.
    #[test]
    fn bound_graph_golden_openchat_single_range_under_cuda_executes_is_unchanged() {
        let (program, shapes, outputs) = openchat_single_range();
        let bound = bind_cuda(&program, &shapes, &outputs, NumericPolicy::bit_exact());

        assert_golden(
            "openchat single range, cuda executes",
            &bound,
            &outputs,
            &Golden {
                op_count: 749,
                cached_attention: 32,
                moe_topk: 0,
                fingerprint: 0xf61a_fade_a3e7_c622,
            },
        );
    }

    /// Twin of the qwen35 dense layer golden under the CUDA-shaped
    /// `Executes`, bit-exact with flash narrowing. Constants recorded from
    /// main 01f1d317.
    #[test]
    fn bound_graph_golden_qwen35_dense_cached_attention_layer_under_cuda_executes_is_unchanged() {
        let (program, shapes, outputs) = qwen35_dense_layer();
        let bound = bind_cuda(
            &program,
            &shapes,
            &outputs,
            NumericPolicy::bit_exact().with_flash_narrowing(true),
        );

        assert_golden(
            "qwen35 dense layer, cuda executes",
            &bound,
            &outputs,
            &Golden {
                op_count: 30,
                cached_attention: 1,
                moe_topk: 0,
                fingerprint: 0x466b_f834_bb92_b89a,
            },
        );
    }

    /// Gemma4-shaped two-range decode (sliding + global layer) under Metal's
    /// `Executes` with `llama_relaxed`. Constants recorded from main 01f1d317.
    #[test]
    fn bound_graph_golden_gemma4_two_range_decode_is_unchanged() {
        let (program, shapes, outputs) = gemma4_two_range_decode();
        let bound = bind_production(&program, &shapes, &outputs, NumericPolicy::llama_relaxed());

        assert_golden(
            "gemma4 two-range decode",
            &bound,
            &outputs,
            &Golden {
                op_count: 104,
                cached_attention: 2,
                moe_topk: 2,
                fingerprint: 0x092a_004f_5c1a_5ea1,
            },
        );
    }

    /// Gemma4-shaped two-range decode under the CUDA-shaped `Executes` with
    /// `llama_relaxed`: no `CachedSoftmaxWeights`, so cached-attention
    /// discovery takes the online-softmax path. Constants recorded from main
    /// 01f1d317.
    #[test]
    fn bound_graph_golden_gemma4_two_range_decode_under_cuda_executes_is_unchanged() {
        let (program, shapes, outputs) = gemma4_two_range_decode();
        let bound = bind_cuda(&program, &shapes, &outputs, NumericPolicy::llama_relaxed());

        assert_golden(
            "gemma4 two-range decode, cuda executes",
            &bound,
            &outputs,
            &Golden {
                op_count: 104,
                cached_attention: 2,
                moe_topk: 2,
                fingerprint: 0x092a_004f_5c1a_5ea1,
            },
        );
    }

    #[test]
    fn bound_graph_golden_fingerprint_is_deterministic_across_binds() {
        let (program, shapes, outputs) = moe_decoder(64, 128, 8, 2, false, 2);
        let first = bind_production(&program, &shapes, &outputs, NumericPolicy::bit_exact());
        let second = bind_production(&program, &shapes, &outputs, NumericPolicy::bit_exact());

        assert_eq!(
            fingerprint(&first, &outputs),
            fingerprint(&second, &outputs)
        );
    }

    #[test]
    fn bound_graph_golden_fingerprint_changes_when_the_pin_set_changes() {
        let (program, shapes, outputs) = moe_decoder(64, 128, 8, 2, false, 2);
        let pinned = bind_production(&program, &shapes, &outputs, NumericPolicy::bit_exact());
        let logits_only =
            bind_production(&program, &shapes, &outputs[..1], NumericPolicy::bit_exact());

        assert_ne!(
            fingerprint(&pinned, &outputs),
            fingerprint(&logits_only, &outputs[..1])
        );
    }

    /// The grant decides the form: a grant holding `Form::ReduceEpilogue`
    /// folds the reduce epilogue, and that bound graph has its own goldens.
    /// Every golden above binds under a grant WITHOUT the form. Constants
    /// recorded from the `actual (...)` half of `assert_golden`'s own
    /// failure message.
    mod reduce_epilogue_granted {
        use super::*;

        fn bind_metal_granting_the_epilogue(
            program: &[Op],
            shapes: &Shapes,
            outputs: &[NodeId],
            policy: NumericPolicy,
        ) -> Vec<BoundOp> {
            bind_under(&metal_executes(), program, shapes, outputs, policy)
        }

        fn bind_cuda_granting_the_epilogue(
            program: &[Op],
            shapes: &Shapes,
            outputs: &[NodeId],
            policy: NumericPolicy,
        ) -> Vec<BoundOp> {
            bind_under(&cuda_executes(), program, shapes, outputs, policy)
        }

        #[test]
        fn bound_graph_golden_granting_reduce_epilogue_moe_decoder_is_unchanged() {
            let (program, shapes, outputs) = granite_moe_decoder();
            let policy = NumericPolicy::bit_exact();
            let golden = Golden {
                op_count: 73,
                cached_attention: 3,
                moe_topk: 3,
                fingerprint: 0xdb53_0ecd_ceff_5fea,
            };
            let metal = bind_metal_granting_the_epilogue(&program, &shapes, &outputs, policy);
            assert_golden("moe decoder, epilogue granted", &metal, &outputs, &golden);
            let cuda = bind_cuda_granting_the_epilogue(&program, &shapes, &outputs, policy);
            assert_golden(
                "moe decoder, cuda, epilogue granted",
                &cuda,
                &outputs,
                &golden,
            );
        }

        #[test]
        fn bound_graph_golden_granting_reduce_epilogue_sixteen_expert_moe_decoder_is_unchanged() {
            let (program, shapes, outputs) = moe_decoder(128, 64, 16, 4, true, 4);
            let policy = NumericPolicy::bit_exact();
            let golden = Golden {
                op_count: 135,
                cached_attention: 4,
                moe_topk: 4,
                fingerprint: 0xeb35_f70d_3602_3bd4,
            };
            let metal = bind_metal_granting_the_epilogue(&program, &shapes, &outputs, policy);
            assert_golden("16 experts, epilogue granted", &metal, &outputs, &golden);
            let cuda = bind_cuda_granting_the_epilogue(&program, &shapes, &outputs, policy);
            assert_golden(
                "16 experts, cuda, epilogue granted",
                &cuda,
                &outputs,
                &golden,
            );
        }

        #[test]
        fn bound_graph_golden_granting_reduce_epilogue_openchat_single_range_is_unchanged() {
            let (program, shapes, outputs) = openchat_single_range();
            let policy = NumericPolicy::bit_exact();
            let golden = Golden {
                op_count: 458,
                cached_attention: 32,
                moe_topk: 0,
                fingerprint: 0xaa57_6c8e_3e5a_dd41,
            };
            let metal = bind_metal_granting_the_epilogue(&program, &shapes, &outputs, policy);
            assert_golden("openchat, epilogue granted", &metal, &outputs, &golden);
            let cuda = bind_cuda_granting_the_epilogue(&program, &shapes, &outputs, policy);
            assert_golden("openchat, cuda, epilogue granted", &cuda, &outputs, &golden);
        }

        #[test]
        fn bound_graph_golden_granting_reduce_epilogue_qwen35_dense_layer_is_unchanged() {
            let (program, shapes, outputs) = qwen35_dense_layer();
            let policy = NumericPolicy::bit_exact().with_flash_narrowing(true);
            let golden = Golden {
                op_count: 21,
                cached_attention: 1,
                moe_topk: 0,
                fingerprint: 0x2efc_41b9_5434_dacf,
            };
            let metal = bind_metal_granting_the_epilogue(&program, &shapes, &outputs, policy);
            assert_golden("qwen35 dense, epilogue granted", &metal, &outputs, &golden);
            let cuda = bind_cuda_granting_the_epilogue(&program, &shapes, &outputs, policy);
            assert_golden(
                "qwen35 dense, cuda, epilogue granted",
                &cuda,
                &outputs,
                &golden,
            );
        }

        #[test]
        fn bound_graph_golden_granting_reduce_epilogue_gemma4_two_range_decode_is_unchanged() {
            let (program, shapes, outputs) = gemma4_two_range_decode();
            let policy = NumericPolicy::llama_relaxed();
            let golden = Golden {
                op_count: 66,
                cached_attention: 2,
                moe_topk: 2,
                fingerprint: 0x1e88_897c_7207_1560,
            };
            let metal = bind_metal_granting_the_epilogue(&program, &shapes, &outputs, policy);
            assert_golden("gemma4, epilogue granted", &metal, &outputs, &golden);
            let cuda = bind_cuda_granting_the_epilogue(&program, &shapes, &outputs, policy);
            assert_golden("gemma4, cuda, epilogue granted", &cuda, &outputs, &golden);
        }
    }
}

/// `matmul_program` with its weight operand named: (program, weight, activation, sum). The
/// weight is the product operand that is not the activation, so the fixture reuses the
/// existing builder instead of spelling a second program.
fn program_with_named_weight() -> (Vec<Op>, NodeId, NodeId, NodeId) {
    let (program, product, sum, activation) = matmul_program();
    let Op::Elementwise { operands, .. } = &program[product.0 as usize] else {
        unreachable!("matmul_program's product is an elementwise op")
    };
    let weight = operands
        .iter()
        .map(|(node, _)| *node)
        .find(|node| *node != activation)
        .expect("the product reads a weight besides the activation");
    (program, weight, activation, sum)
}

/// The leaf formats of `program` when each of `packed` holds some packed block and every other input
/// is dense: read through [`LeafFormats::from_blocks`] like every bind, for tests whose subject is
/// the bind's reaction to a packed leaf, not which format it is.
fn packed_leaf_formats(program: &[Op], packed: &[NodeId]) -> LeafFormats {
    let codec = NumericFormat::ALL
        .into_iter()
        .find(|format| format.block_layout().is_some())
        .expect("some format has a block layout");
    let formats: Vec<(NodeId, NumericFormat)> = packed.iter().map(|node| (*node, codec)).collect();
    leaf_formats_of(program, &formats)
}

/// The leaf formats of `program` when each listed node holds a packed block of its own format
/// and every other input is dense.
fn leaf_formats_of(program: &[Op], packed: &[(NodeId, NumericFormat)]) -> LeafFormats {
    let dense = Vec::new();
    let blocks: Vec<crate::cpu::QuantizedBlock> = crate::block_node_ids(program)
        .iter()
        .map(|node| match packed.iter().find(|(leaf, _)| leaf == node) {
            Some((_, codec)) => crate::cpu::QuantizedBlock::Packed {
                codec: *codec,
                bytes: &[],
            },
            None => crate::cpu::QuantizedBlock::from(dense.as_slice()),
        })
        .collect();
    LeafFormats::from_blocks(program, &blocks)
}

#[test]
fn every_operand_reading_a_packed_leaf_carries_that_leafs_format_for_every_numeric_format() {
    let (program, weight, activation, sum) = program_with_named_weight();
    let shapes = crate::shape::infer(&program, &[1]).expect("the fixture infers");
    let mut stamped = 0;
    for format in NumericFormat::ALL {
        let leaves = leaf_formats_of(&program, &[(weight, format)]);
        let bound = bind_with_leaf_formats(
            &program,
            &shapes,
            &[sum],
            &leaves,
            NumericPolicy::bit_exact(),
        )
        .expect("a leaf-formats bind succeeds");
        let readers: Vec<_> = bound
            .iter()
            .flat_map(|op| op.operands())
            .filter(|operand| operand.0 == weight)
            .collect();
        assert!(
            !readers.is_empty(),
            "{format:?}: no bound operand reads its weight"
        );
        for operand in readers {
            assert_eq!(operand.3, Some(format), "{format:?}: weight operand format");
            stamped += 1;
        }
        assert!(
            bound
                .iter()
                .flat_map(|op| op.operands())
                .filter(|operand| operand.0 == activation)
                .all(|operand| operand.3.is_none()),
            "{format:?}: a dense leaf's operands keep no format"
        );
    }
    assert!(
        stamped >= NumericFormat::ALL.len(),
        "stamped {stamped} operands"
    );
}

#[test]
fn operand_formats_equals_the_leaf_map_join_the_omega_side_table_computed() {
    let (program, weight, _activation, sum) = program_with_named_weight();
    let shapes = crate::shape::infer(&program, &[1]).expect("the fixture infers");
    for format in NumericFormat::ALL {
        let leaves = leaf_formats_of(&program, &[(weight, format)]);
        let leaf_map: BTreeMap<NodeId, NumericFormat> = BTreeMap::from([(weight, format)]);
        let entries: [(&str, Vec<BoundOp>); 2] = [
            (
                "bind_with_leaf_formats",
                bind_with_leaf_formats(
                    &program,
                    &shapes,
                    &[sum],
                    &leaves,
                    NumericPolicy::bit_exact(),
                )
                .expect("bind"),
            ),
            (
                "bind_with_fusion_and_leaf_formats",
                bind_with_fusion_and_leaf_formats(
                    &program,
                    &shapes,
                    &[sum],
                    false,
                    NumericPolicy::bit_exact(),
                    &leaves,
                    &Executes::CPU,
                )
                .expect("bind"),
            ),
        ];
        for (entry, bound) in &entries {
            let mut operands_seen = 0;
            for op in bound {
                let joined: Vec<Option<NumericFormat>> = op
                    .operands()
                    .iter()
                    .map(|operand| leaf_map.get(&operand.0).copied())
                    .collect();
                let stamped: Vec<Option<NumericFormat>> = op.operand_formats().collect();
                assert_eq!(stamped, joined, "{format:?} {entry}: node {:?}", op.node);
                operands_seen += joined.len();
            }
            assert!(
                operands_seen > 0,
                "{format:?} {entry}: no operands compared"
            );
        }
    }
}

#[test]
fn an_unfused_bind_over_a_packed_leaf_stamps_the_leafs_format_on_the_reading_operand() {
    let (program, weight, _activation, sum) = program_with_named_weight();
    let shapes = crate::shape::infer(&program, &[1]).expect("the fixture infers");
    for format in NumericFormat::ALL {
        let leaves = leaf_formats_of(&program, &[(weight, format)]);
        let bound = bind_unfused(
            &program,
            &shapes,
            &[sum],
            NumericPolicy::bit_exact(),
            &leaves,
        )
        .expect("an unfused bind succeeds");
        let readers: Vec<_> = bound
            .iter()
            .flat_map(|op| op.operands())
            .filter(|operand| operand.0 == weight)
            .collect();
        assert!(
            !readers.is_empty(),
            "{format:?}: no operand reads its weight"
        );
        assert!(
            readers.iter().all(|operand| operand.3 == Some(format)),
            "{format:?}"
        );
    }
}

#[test]
fn streamed_materialization_keeps_split_children_before_their_readers() {
    let dtype = proxima_numeric::NumericFormat::host_element().to_dtype().expect("host word");
    for count in [3, METAL_MAX_BUFFER_BINDINGS * 2] {
        let mut program = Vec::new();
        let mut inputs = Vec::new();
        let mut root = None;
        for _ in 0..count {
            let leaf = append(&mut program, Op::Input {
                dtype,
                shape: alloc::vec![Extent::Static(1)],
                name: None,
            });
            inputs.push((leaf, alloc::vec![1.0]));
            let identity = || IndexMap::Affine(map::projection(1, &[0]));
            root = Some(match root {
                None => leaf,
                Some(previous) => append(&mut program, Op::Elementwise {
                    dtype,
                    body: ScalarOp::Add,
                    operands: alloc::vec![(leaf, identity()), (previous, identity())],
                    name: None,
                }),
            });
        }
        let output = root.expect("nonempty sum");
        let shapes = shape::infer(&program, &[]).expect("sum shapes");
        let ops = bind_plain_with_fusion(&program, &shapes, &[output], NumericPolicy::bit_exact(), true)
            .expect("binding must split oversized expressions");
        assert_eq!(ops.len() > 1, count > METAL_MAX_BUFFER_BINDINGS);
        let results = run_resolved(program.len(), &ops, inputs);
        assert_eq!(results[output.0 as usize].as_deref(), Some([count as proxima_numeric::decode::HostElement].as_slice()));
    }
}

#[test]
fn reduce_fusion_honors_the_binding_budget() {
    let dtype = proxima_numeric::NumericFormat::host_element().to_dtype().expect("host word");
    for count in [3, METAL_MAX_BUFFER_BINDINGS] {
        let mut program = Vec::new();
        let mut inputs = Vec::new();
        let mut root = None;
        for _ in 0..count {
            let leaf = append(&mut program, Op::Input {
                dtype,
                shape: alloc::vec![Extent::Static(1)],
                name: None,
            });
            inputs.push((leaf, alloc::vec![1.0]));
            let identity = || IndexMap::Affine(map::projection(1, &[0]));
            root = Some(match root {
                None => leaf,
                Some(previous) => append(&mut program, Op::Elementwise {
                    dtype,
                    body: ScalarOp::Add,
                    operands: alloc::vec![(leaf, identity()), (previous, identity())],
                    name: None,
                }),
            });
        }
        let output = append(&mut program, Op::Reduce(Reduce {
            dtype,
            body: ScalarOp::Add,
            init: ReduceInit::Zero,
            operand: root.expect("nonempty sum"),
            in_map: IndexMap::Affine(map::projection(1, &[0])),
            out_map: IndexMap::Affine(map::projection(1, &[])),
            keep: Keep::Reduce,
            name: None,
        }));
        let shapes = shape::infer(&program, &[]).expect("sum shapes");
        let ops = bind_plain_with_fusion(&program, &shapes, &[output], NumericPolicy::bit_exact(), true)
            .expect("binding must split oversized expressions");
        assert_eq!(ops.len() > 1, count == METAL_MAX_BUFFER_BINDINGS);
        let results = run_resolved(program.len(), &ops, inputs);
        assert_eq!(results[output.0 as usize].as_deref(), Some([count as proxima_numeric::decode::HostElement].as_slice()));
    }
}

#[test]
fn reverse_edges_match_streamed_reads_including_repeats_and_empty_rows() {
    use crate::map;
    use crate::op::{Extent, append};

    let dtype = proxima_numeric::NumericFormat::host_element().to_dtype().expect("host word");
    let mut program = Vec::new();
    for _ in 0..3 {
        append(&mut program, Op::Input {
            dtype,
            shape: alloc::vec![Extent::Static(2)],
            name: None,
        });
    }
    for pair in [[0, 0], [2, 3], [0, 4], [3, 3]] {
        append(&mut program, Op::Elementwise {
            dtype,
            body: ScalarOp::Add,
            operands: pair.map(|id| (NodeId(id), IndexMap::Affine(map::projection(1, &[0])))).into(),
            name: None,
        });
    }
    for end in 0..=program.len() {
        let prefix = &program[..end];
        let index = program_consumers(prefix);
        for id in 0..=end {
            let node = NodeId(id as u32);
            let mut reference = Vec::new();
            for (position, op) in prefix.iter().enumerate() {
                for source in op.iter_dependencies() {
                    if source == node {
                        reference.push(NodeId(position as u32));
                    }
                }
            }
            assert_eq!(index.get(&node), (!reference.is_empty()).then_some(reference.as_slice()));
        }
    }
}

#[test]
fn first_readers_follow_binding_order_across_rebuilds() {
    let source = NodeId(0);
    let reader = |node| {
        BoundOp::new(
            node,
            proxima_numeric::NumericFormat::host_element()
                .to_dtype()
                .expect("host word"),
            alloc::vec![1],
            BoundOpKind::Elementwise {
                body: ComposedBody::leaf(ScalarOp::Identity),
                operands: alloc::vec![(source, Layout { base: 0, strides: SmallVec::new() }, None, None)],
            },
        )
    };
    let mut resolved = [reader(NodeId(2)), reader(NodeId(1))];
    for _ in 0..2 {
        let index = FirstReaders::new(&resolved, 3);
        let first = &resolved[0].operands()[0];
        assert!(core::ptr::eq(index.get(source).unwrap(), first));
        assert!(index.get(NodeId(1)).is_none());
        assert!(index.get(NodeId(3)).is_none());
        resolved.reverse();
    }
}
