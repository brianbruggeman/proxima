use super::*;
#[cfg(feature = "std")]
use std::env;

/// Bind reachable operations through [`BoundOpBuilder`] without graph fusion.
/// Requested output IDs and numeric identity permission checks remain intact.
pub fn bind_unfused(
    program: &[Op],
    shapes: &Shapes,
    outputs: &[NodeId],
    numeric_policy: NumericPolicy,
    leaf_formats: &LeafFormats,
) -> Result<Vec<BoundOp>, TensorError> {
    let narrowed = narrow_accumulations(program, numeric_policy);
    let built = bind_plain_with_fusion(&narrowed, shapes, outputs, numeric_policy, false)?;
    Ok(stamp_formats(built, leaf_formats))
}

/// Binds for the CPU reference executor: [`bind_with_fusion`] with cached-attention fusion on, which
/// admits every fusion by [`Executes::CPU`]. A GPU backend must not call this; it calls
/// [`bind_with_fusion_for`] with its own [`Executes`].
pub fn bind(
    program: &[Op],
    shapes: &Shapes,
    outputs: &[NodeId],
    numeric_policy: NumericPolicy,
) -> Result<Vec<BoundOp>, TensorError> {
    bind_with_fusion(program, shapes, outputs, true, numeric_policy)
}

/// [`bind`] with each packed leaf's format stamped on every operand that reads it:
/// see [`LeafFormats`], which only [`LeafFormats::from_blocks`] fills.
pub fn bind_with_leaf_formats(
    program: &[Op],
    shapes: &Shapes,
    outputs: &[NodeId],
    leaf_formats: &LeafFormats,
    numeric_policy: NumericPolicy,
) -> Result<Vec<BoundOp>, TensorError> {
    bind_with_fusion_and_leaf_formats(
        program,
        shapes,
        outputs,
        true,
        numeric_policy,
        leaf_formats,
        &Executes::CPU,
    )
}

/// Binds the graph with cached-attention/chain fusion but leaves reduction
/// epilogues as separate operations for backends whose lowering does not yet
/// support broadcast epilogue operands. This is a capability boundary, not a
/// numerical relaxation: the returned graph is the unfused correct form.
pub fn bind_without_reduce_epilogue_fusion(
    program: &[Op],
    shapes: &Shapes,
    outputs: &[NodeId],
    fuse_cached_attention: bool,
    numeric_policy: NumericPolicy,
) -> Result<Vec<BoundOp>, TensorError> {
    let narrowed = narrow_accumulations(program, numeric_policy);
    let program: &[Op] = &narrowed;
    admit(numeric_policy, NumericRewrite::IdentityElimination)?;
    admit(numeric_policy, NumericRewrite::ChainFusion)?;
    let built = bind_cached_attention_fusion(
        program,
        shapes,
        outputs,
        fuse_cached_attention,
        numeric_policy,
    )?;
    Ok(built)
}

/// Binds for the CPU reference executor ([`Executes::CPU`]): every form-gated
/// fusion, MoeTopK included, is admitted. Production code for a GPU backend
/// calls [`bind_with_fusion_for`] with that backend's [`Executes`] instead.
///
/// `fuse_cached_attention` states whether the caller's backend can render
/// [`BoundOpKind::CachedAttention`] at all; passing `false` leaves the plain
/// elementwise/reduce chain `bind_plain` already produces.
///
/// Reduce-epilogue fusion (the `BoundOpKind::Reduce::epilogue_body`/
/// `epilogue_operands` rewrite) runs after this, gated only by the
/// backend's [`Form::ReduceEpilogue`] grant in `executes` (CPU grants it);
/// a backend that must not fuse epilogues withholds the form.
///
/// `numeric_policy` is the [`NumericPolicy`] every bit-changing rewrite this
/// function fires must clear via [`admit`] before it runs. The three
/// rewrites shipped today (identity elimination, chain fusion,
/// reduce-epilogue fusion) are classified [`NumericRewrite`]s whose
/// [`NumericRewrite::required_permissions`] is [`NumericPolicy::bit_exact()`],
/// so a call under the default policy always clears — nothing regresses. A
/// future reassociating rewrite in this crate declares its own
/// [`NumericRewrite`] variant and is admitted the same way.
pub fn bind_with_fusion(
    program: &[Op],
    shapes: &Shapes,
    outputs: &[NodeId],
    fuse_cached_attention: bool,
    numeric_policy: NumericPolicy,
) -> Result<Vec<BoundOp>, TensorError> {
    bind_with_fusion_for(
        program,
        shapes,
        outputs,
        fuse_cached_attention,
        numeric_policy,
        &Executes::CPU,
    )
}

/// [`bind_with_fusion`] for a backend that states what it renders: `executes`
/// is the target's [`Executes`] (`Executes::CPU` for the reference executor,
/// `omega::metal::executes()`, `omega::cuda::executes(&target)`), and each
/// form-gated fusion runs only when the backend grants its [`Form`]. Reach for
/// [`bind_with_fusion`] only when the caller is the CPU reference executor.
pub fn bind_with_fusion_for(
    program: &[Op],
    shapes: &Shapes,
    outputs: &[NodeId],
    fuse_cached_attention: bool,
    numeric_policy: NumericPolicy,
    executes: &Executes,
) -> Result<Vec<BoundOp>, TensorError> {
    bind_with_fusion_and_leaf_formats(
        program,
        shapes,
        outputs,
        fuse_cached_attention,
        numeric_policy,
        &LeafFormats::none(),
        executes,
    )
}

/// [`bind_with_fusion_for`] carrying the leaf formats; its last step is `stamp_formats`.
pub fn bind_with_fusion_and_leaf_formats(
    program: &[Op],
    shapes: &Shapes,
    outputs: &[NodeId],
    fuse_cached_attention: bool,
    numeric_policy: NumericPolicy,
    leaf_formats: &LeafFormats,
    executes: &Executes,
) -> Result<Vec<BoundOp>, TensorError> {
    let narrowed = narrow_accumulations(program, numeric_policy);
    let program: &[Op] = &narrowed;
    // The three rewrites this crate ships unconditionally today are
    // bit-exact by construction (identity elimination, chain fusion --
    // both inside `bind_cached_attention_fusion`'s own `bind_plain` --
    // and reduce-epilogue fusion below), so `admit` always clears at
    // `NumericPolicy::default()`; the call is the explicit, testable
    // declaration of that fact, not a behavior change (`op.rs:107`'s
    // `is_associative` has no such caller today).
    admit(numeric_policy, NumericRewrite::IdentityElimination)?;
    admit(numeric_policy, NumericRewrite::ChainFusion)?;
    #[cfg(feature = "std")]
    let fuse_cached_attention =
        fuse_cached_attention && env::var_os("PROXIMA_DISABLE_CACHED_ATTENTION_FUSION").is_none();
    #[cfg(feature = "gated-delta-net-fusion")]
    #[cfg(feature = "std")]
    let gated_delta_net_fusion_disabled =
        env::var_os("PROXIMA_DISABLE_GATED_DELTA_NET_FUSION").is_some();
    #[cfg(feature = "gated-delta-net-fusion")]
    #[cfg(not(feature = "std"))]
    let gated_delta_net_fusion_disabled = false;
    // Feature unification can enable a rewrite for a different target.
    // Keep the primitive recurrence when this target lacks the fused form.
    #[cfg(feature = "gated-delta-net-fusion")]
    let gated_delta_net_fusion_disabled =
        gated_delta_net_fusion_disabled || !executes.forms.contains(Form::GatedDeltaNet);
    #[cfg(feature = "std")]
    let env_disabled = env::var_os("PROXIMA_DISABLE_MOE_TOPK_FUSION").is_some();
    #[cfg(not(feature = "std"))]
    let env_disabled = false;
    let moe_topk_fusion_disabled = env_disabled || !executes.forms.contains(Form::MoeTopK);
    // Pin graph-visible sources before binding the attention graph. Expanded
    // scans supply natural layouts even without readers. Other recurrences
    // still discover their sources from the actual bound operands below.
    let mut early = Vec::new();
    #[cfg(feature = "gated-delta-net-fusion")]
    if !gated_delta_net_fusion_disabled {
        early = gated_delta_net_planning_outputs(program, shapes, &[], outputs, numeric_policy);
    }
    if !moe_topk_fusion_disabled {
        visit_router_patterns(program, shapes, outputs, |_, found| {
            early.push(found.scores);
            early.extend(found.weight_scores);
            if let Some((routes, weights)) = found.stacked {
                early.extend([routes, weights]);
            }
        });
    }
    let initial = planning_roots(program, outputs, &mut early);
    let built = bind_cached_attention_fusion_with_leaf_formats(
        program,
        shapes,
        initial,
        fuse_cached_attention,
        numeric_policy,
        leaf_formats,
        executes,
    )?;
    #[cfg(feature = "instrument")]
    debug!(
        stage = "after_cached_attention_fusion",
        cached_attention_count = built
            .iter()
            .filter(|bound| matches!(bound.kind, BoundOpKind::CachedAttention { .. }))
            .count() as u64,
        "bind_with_fusion: fused-op-kind count per stage, catches a later stage silently discarding an earlier fusion"
    );
    // every pass states the nodes its candidates need materialized, read from
    // the initial bind; one planning bind over the union serves them all
    let mut extra_outputs: Vec<NodeId> = Vec::new();
    #[cfg(feature = "gated-delta-net-fusion")]
    if !gated_delta_net_fusion_disabled {
        extra_outputs.extend(gated_delta_net_planning_outputs(
            program,
            shapes,
            &built,
            outputs,
            numeric_policy,
        ));
    }
    if !moe_topk_fusion_disabled {
        extra_outputs.extend(moe_topk_planning_outputs(program, shapes, &built, outputs));
    }
    let built = if extra_outputs.iter().all(|node| initial.contains(node)) {
        built
    } else {
        let mut planning_outputs = outputs.to_vec();
        if planning_outputs.is_empty() {
            let root = program
                .len()
                .checked_sub(1)
                .map(|position| NodeId(position as u32))
                .ok_or(TensorError::Empty)?;
            planning_outputs.push(root);
        }
        for node in extra_outputs {
            if !planning_outputs.contains(&node) {
                planning_outputs.push(node);
            }
        }
        bind_cached_attention_fusion_with_leaf_formats(
            program,
            shapes,
            &planning_outputs,
            fuse_cached_attention,
            numeric_policy,
            leaf_formats,
            executes,
        )?
    };
    // from here every pass is a pure rewrite of the previous pass's ops: no bind
    // call, so an earlier fusion cannot be rebuilt away
    #[cfg(feature = "gated-delta-net-fusion")]
    let built = if gated_delta_net_fusion_disabled {
        built
    } else {
        let before = fused_kind_counts(&built);
        let rewritten =
            apply_gated_delta_net_fusion(built, program, shapes, outputs, numeric_policy);
        check_fused_kinds_kept("gated_delta_net_fusion", &before, &rewritten, &[])?;
        rewritten
    };
    let built = if moe_topk_fusion_disabled {
        built
    } else {
        let before = fused_kind_counts(&built);
        let rewritten = apply_moe_topk_fusion(built, program, shapes, outputs);
        check_fused_kinds_kept("moe_topk_fusion", &before, &rewritten, &[])?;
        rewritten
    };
    #[cfg(feature = "std")]
    let round_group_env_disabled = env::var_os("PROXIMA_DISABLE_MOE_ROUND_GROUP_FUSION").is_some();
    #[cfg(not(feature = "std"))]
    let round_group_env_disabled = false;
    let moe_round_group_fusion_disabled =
        round_group_env_disabled || !executes.forms.contains(Form::RoundBatchedReduce);
    let built = if moe_round_group_fusion_disabled {
        built
    } else {
        let before = fused_kind_counts(&built);
        let rewritten = apply_moe_round_group_fusion(built, program, shapes)?;
        check_fused_kinds_kept("moe_round_group_fusion", &before, &rewritten, &[])?;
        rewritten
    };
    let built = {
        admit(numeric_policy, NumericRewrite::ReduceEpilogueFusion)?;
        #[cfg(feature = "std")]
        let skip = env::var_os("PROXIMA_DISABLE_REDUCE_EPILOGUE_FUSION").is_some();
        #[cfg(not(feature = "std"))]
        let skip = false;
        let skip = skip || !executes.forms.contains(Form::ReduceEpilogue);
        if skip {
            built
        } else {
            let widened = numeric_policy
                .grants(NumericRewrite::WidenedReduceEpilogueFusion.required_permissions());
            let before = fused_kind_counts(&built);
            let epilogued =
                reduce_epilogue_fusion(built, outputs, program, numeric_policy, widened)?;
            check_fused_kinds_kept("reduce_epilogue_fusion", &before, &epilogued, &[])?;
            #[cfg(feature = "instrument")]
            debug!(
                stage = "after_reduce_epilogue_fusion",
                cached_attention_count = epilogued
                    .iter()
                    .filter(|bound| matches!(bound.kind, BoundOpKind::CachedAttention { .. }))
                    .count() as u64,
                "bind_with_fusion: fused-op-kind count per stage, catches a later stage silently discarding an earlier fusion"
            );
            epilogued
        }
    };
    #[cfg(feature = "identity-copy-alias")]
    #[cfg(feature = "std")]
    let identity_copy_alias_disabled = env::var_os("PROXIMA_DISABLE_IDENTITY_COPY_ALIAS").is_some();
    #[cfg(feature = "identity-copy-alias")]
    #[cfg(not(feature = "std"))]
    let identity_copy_alias_disabled = false;
    #[cfg(feature = "identity-copy-alias")]
    let built = if identity_copy_alias_disabled {
        built
    } else {
        apply_identity_copy_alias(built, outputs, program)
    };
    Ok(stamp_formats(built, leaf_formats))
}

/// Binary [`Op::Elementwise`] lookup, gated on this crate's own
/// `gated-delta-net-fusion` feature — a small duplicate of
/// [`binary_elementwise`] (that helper lives behind
/// `cached-attention-streaming` instead) rather than a shared function two
/// independent feature gates would both have to enable to compile.
/// A zero-based, row-major (last axis fastest) [`Layout`] over `extents` --
/// what [`Op::Input`]'s own storage always is, and what
/// [`gated_delta_net_candidates`] binds `query`/`key` to directly instead of
/// borrowing a `repeat_kv_heads` broadcast consumer's own stride-0 read (this
/// module's own doc on [`GatedDeltaNetMatch::query_was_repeated`]).
#[cfg(feature = "gated-delta-net-fusion")]
pub(super) fn natural_layout(extents: &[u64]) -> Layout {
    let mut strides = SmallVec::<[i64; MAX_INLINE_RANK]>::new();
    strides.resize(extents.len(), 0);
    let mut running = 1_i64;
    for (axis, extent) in extents.iter().enumerate().rev() {
        strides[axis] = running;
        running *= *extent as i64;
    }
    Layout { base: 0, strides }
}

/// Drops a genuine leading extent-1 axis, if `shape` has one and still has a
/// non-empty tail -- [`gated_delta_net_candidates`]'s own doc on why
/// `query`/`key` still carry the decode step's own size-1 token axis after
/// `gdn_unwrap_decode_squeeze` walks past the `repeat_kv_heads` squeeze.
#[cfg(feature = "gated-delta-net-fusion")]
pub(super) fn strip_leading_unit_axis(shape: &[u64]) -> &[u64] {
    match shape {
        [1, rest @ ..] if !rest.is_empty() => rest,
        _ => shape,
    }
}

#[cfg(feature = "gated-delta-net-fusion")]
pub(super) fn gdn_binary_elementwise(
    program: &[Op],
    node: NodeId,
    body: ScalarOp,
) -> Option<[NodeId; 2]> {
    match program.get(node.0 as usize)? {
        Op::Elementwise {
            body: actual_body,
            operands,
            ..
        } if *actual_body == body => match operands.as_slice() {
            [(left, _), (right, _)] => Some([*left, *right]),
            _ => None,
        },
        _ => None,
    }
}

#[cfg(feature = "gated-delta-net-fusion")]
pub(super) fn gdn_unary_elementwise(
    program: &[Op],
    node: NodeId,
    body: ScalarOp,
) -> Option<NodeId> {
    match program.get(node.0 as usize)? {
        Op::Elementwise {
            body: actual_body,
            operands,
            ..
        } if *actual_body == body => match operands.as_slice() {
            [(source, _)] => Some(*source),
            _ => None,
        },
        _ => None,
    }
}

/// The same [`Op::Constant`] read [`cached_attention_candidates`]'s own
/// `scale: f32` field relies on -- `inv_sqrt_key_dim` is baked at graph-build
/// time (`1/sqrt(head_k_dim)`, a compile-time constant of the model's own
/// architecture), so [`BoundOpKind::GatedDeltaNet::inv_sqrt_key_dim`] is a
/// plain `f32`, not a bound operand.
#[cfg(feature = "gated-delta-net-fusion")]
pub(super) fn gdn_constant_value(program: &[Op], node: NodeId) -> Option<f32> {
    match program.get(node.0 as usize)? {
        Op::Constant { value, .. } => Some(*value),
        _ => None,
    }
}

#[cfg(feature = "gated-delta-net-fusion")]
pub(super) fn gdn_reduced_source(program: &[Op], node: NodeId, body: ScalarOp) -> Option<NodeId> {
    match program.get(node.0 as usize)? {
        Op::Reduce(reduce)
            if reduce.body == body
                && reduce.init == ReduceInit::Zero
                && reduce.keep == Keep::Reduce =>
        {
            Some(reduce.operand)
        }
        _ => None,
    }
}

/// `true` when `node` is [`crate::spec::repeat_kv_heads`]'s own output shape:
/// an elementwise `Multiply` against a rank-`>=1` all-ones [`Op::Constant`].
/// Reused, not restated, from that function's own doc: the donor is what
/// makes `shape::unify_iteration_space` resolve the broadcast group axis at
/// all, so its value is always exactly `1.0`.
#[cfg(feature = "gated-delta-net-fusion")]
pub(super) fn gdn_is_repeat_kv_heads_donor(program: &[Op], node: NodeId) -> bool {
    matches!(
        program.get(node.0 as usize),
        Some(Op::Constant { value, .. }) if *value == 1.0
    )
}

/// Walks past a [`crate::spec::repeat_kv_heads`] broadcast if `node` is one,
/// returning the pre-repeat source otherwise unchanged — the one place this
/// matcher intentionally disagrees with [`crate::spec::append_delta_net_step`]'s
/// own physical operand and instead binds what llama.cpp's fused Metal kernel
/// reads directly (`gated_delta_net.metal:33-34`'s `i01 = i21 % ne01`
/// mod-broadcast), dropping the eager repeat from the hot path entirely (this
/// module's own doc on [`BoundOpKind::GatedDeltaNet`]).
#[cfg(feature = "gated-delta-net-fusion")]
pub(super) fn gdn_unwrap_repeat_kv_heads(program: &[Op], node: NodeId) -> NodeId {
    match gdn_binary_elementwise(program, node, ScalarOp::Multiply) {
        Some([left, right]) if gdn_is_repeat_kv_heads_donor(program, right) => left,
        Some([left, right]) if gdn_is_repeat_kv_heads_donor(program, left) => right,
        _ => node,
    }
}

/// The all-ones donor [`gdn_unwrap_repeat_kv_heads`] walked past, if `node`
/// was a repeat -- `repeat_kv_heads` mints a fresh `Op::Constant` per call
/// (never shared across the query/key repeat sites), so once the multiply
/// that reads it is absorbed this donor has no other consumer and would
/// otherwise linger as a dead leaf in the rewritten program.
#[cfg(feature = "gated-delta-net-fusion")]
pub(super) fn gdn_repeat_kv_heads_donor(program: &[Op], node: NodeId) -> Option<NodeId> {
    match gdn_binary_elementwise(program, node, ScalarOp::Multiply) {
        Some([_, right]) if gdn_is_repeat_kv_heads_donor(program, right) => Some(right),
        Some([left, _]) if gdn_is_repeat_kv_heads_donor(program, left) => Some(left),
        _ => None,
    }
}

/// Walks past `append_delta_net_mixer_with_taps_and_layout`'s own
/// "squeeze the size-1 decode-step `s` axis away" reduce
/// (`spec.rs:8737-8786`) if `node` is one, returning `node`'s own pre-squeeze
/// operand instead -- a plain [`ScalarOp::Add`]/[`ReduceInit::Zero`]/
/// [`Keep::Reduce`] fold whose `in_map` reads its operand through a genuine
/// identity (no permutation, no broadcast: operand axis `p` addresses
/// iteration axis `p`) and whose `out_map` is a pure projection (every axis a
/// single coeff-1 term, no offset) that keeps every iteration axis except
/// exactly one, and that one axis's own extent (read off `shapes`) is `1`.
/// Every other shape returns `node` unchanged rather than guess. This is the
/// gap [`gated_delta_net_candidates`]'s own doc names: the real program
/// threads `query`/`key`/`value`/`gate`/`beta` through this exact squeeze
/// between the algebra's own `u,g`-split construction and
/// [`append_delta_net_step`], and unwrapping it is what lets this
/// matcher bind the program's own natural, pre-squeeze storage order instead
/// of the squeeze's own re-lettered output.
#[cfg(feature = "gated-delta-net-fusion")]
pub(super) fn gdn_unwrap_decode_squeeze(program: &[Op], shapes: &Shapes, node: NodeId) -> NodeId {
    let Some(Op::Reduce(reduce)) = program.get(node.0 as usize) else {
        return node;
    };
    if reduce.body != ScalarOp::Add
        || reduce.init != ReduceInit::Zero
        || reduce.keep != Keep::Reduce
        || reduce.in_map.is_data_dependent()
        || reduce.out_map.is_data_dependent()
    {
        return node;
    }
    let operand_extents = shapes.of(reduce.operand);
    let in_pattern = reduce.in_map.affine();
    let is_identity = in_pattern.axes.len() == operand_extents.len()
        && in_pattern.axes.iter().enumerate().all(|(axis, index)| {
            index.offset == 0
                && matches!(index.terms.as_slice(), [term] if term.coeff == 1 && term.axis as usize == axis)
        });
    if !is_identity {
        return node;
    }
    let out_pattern = reduce.out_map.affine();
    let mut kept_axes = SmallVec::<[u16; MAX_INLINE_RANK]>::new();
    for index in &out_pattern.axes {
        match index.terms.as_slice() {
            [term] if term.coeff == 1 && index.offset == 0 => kept_axes.push(term.axis),
            _ => return node,
        }
    }
    let dropped: SmallVec<[u16; MAX_INLINE_RANK]> = (0..operand_extents.len() as u16)
        .filter(|axis| !kept_axes.contains(axis))
        .collect();
    match dropped.as_slice() {
        [only] if operand_extents.get(*only as usize) == Some(&1) => reduce.operand,
        _ => node,
    }
}

/// One matched [`append_delta_net_step`](crate::spec::append_delta_net_step)
/// recurrence, structurally recognized by walking backward from its `out`
/// node through the exact `ScalarOp` sequence that function emits — anchored
/// on op shape, never on node names (this module's own convention;
/// [`cached_attention_candidates`] is the standing precedent). Declines
/// (returns nothing for this `output`) rather than guesses on any mismatch,
/// including a perturbed single op in the chain.
#[cfg(feature = "gated-delta-net-fusion")]
pub(super) struct GatedDeltaNetMatch {
    pub(super) query: NodeId,
    pub(super) key: NodeId,
    pub(super) value: NodeId,
    pub(super) gate: NodeId,
    pub(super) beta: NodeId,
    pub(super) state_in: NodeId,
    pub(super) inv_sqrt_key_dim: f32,
    pub(super) state_out: NodeId,
    /// `true` when [`gdn_unwrap_repeat_kv_heads`] actually walked past a
    /// broadcast for `query`/`key` (whether or not a decode-squeeze sat
    /// above it) — every REMAINING consumer of that pre-repeat source reads
    /// it through the broadcast's own stride-0 trailing axis, so
    /// [`gated_delta_net_candidates`] must derive a NATURAL layout from
    /// `query`/`key`'s own extents (dim fastest, this slice's pre-repeat
    /// storage order) instead of borrowing a consumer's `i{head}`-convention
    /// read (dim slowest) the way the other four operands safely do, and the
    /// executor must be told which convention it got
    /// ([`BoundOpKind::GatedDeltaNet`]'s own `query_key_head_stride`/
    /// `query_key_dim_stride` fields).
    pub(super) query_was_repeated: bool,
    pub(super) key_was_repeated: bool,
    /// Every node absorbed into the fused op, `out` and the six leaf sources
    /// excluded — the set [`apply_gated_delta_net_fusion`] drops from the
    /// rewritten program once the fusion actually fires.
    pub(super) absorbed: BTreeSet<NodeId>,
}

#[cfg(feature = "gated-delta-net-fusion")]
pub(super) fn match_gated_delta_net_step(
    program: &[Op],
    shapes: &Shapes,
    out: NodeId,
) -> Option<GatedDeltaNetMatch> {
    let mut absorbed = BTreeSet::new();
    let absorb = |node: NodeId, set: &mut BTreeSet<NodeId>| {
        set.insert(node);
    };

    let out_product = gdn_reduced_source(program, out, ScalarOp::Add)?;
    absorb(out_product, &mut absorbed);
    let [state_out, query_scaled] =
        gdn_binary_elementwise(program, out_product, ScalarOp::Multiply)?;
    absorb(query_scaled, &mut absorbed);

    let [state_decayed_for_update, update] =
        gdn_binary_elementwise(program, state_out, ScalarOp::Add)?;
    absorb(state_out, &mut absorbed);
    absorb(update, &mut absorbed);
    absorb(state_decayed_for_update, &mut absorbed);

    let [key_a, delta] = gdn_binary_elementwise(program, update, ScalarOp::Multiply)?;
    absorb(delta, &mut absorbed);
    let [state_in_a, decay_a] =
        gdn_binary_elementwise(program, state_decayed_for_update, ScalarOp::Multiply)?;

    let [residual, beta_bcast] = gdn_binary_elementwise(program, delta, ScalarOp::Multiply)?;
    absorb(residual, &mut absorbed);
    let [value, value_pred] = gdn_binary_elementwise(program, residual, ScalarOp::Subtract)?;
    absorb(value_pred, &mut absorbed);

    let value_pred_product = gdn_reduced_source(program, value_pred, ScalarOp::Add)?;
    absorb(value_pred_product, &mut absorbed);
    let [state_decayed, key_b] =
        gdn_binary_elementwise(program, value_pred_product, ScalarOp::Multiply)?;
    absorb(state_decayed, &mut absorbed);
    let [state_in_b, decay_b] = gdn_binary_elementwise(program, state_decayed, ScalarOp::Multiply)?;

    if state_in_a != state_in_b || decay_a != decay_b || key_a != key_b {
        return None;
    }
    let gate = gdn_unary_elementwise(program, decay_a, ScalarOp::Exponential)?;
    absorb(decay_a, &mut absorbed);

    let [query, inv_sqrt_key_dim_node] =
        gdn_binary_elementwise(program, query_scaled, ScalarOp::Multiply)?;
    let inv_sqrt_key_dim = gdn_constant_value(program, inv_sqrt_key_dim_node)?;

    // The real program threads every one of these five through its own
    // decode-squeeze reduce before `append_delta_net_step` ever sees
    // them (`gdn_unwrap_decode_squeeze`'s own doc); query/key additionally
    // sit behind a `repeat_kv_heads` broadcast UNDER that squeeze, so the
    // squeeze must unwrap first or `gdn_unwrap_repeat_kv_heads` never finds
    // the donor multiply it looks for.
    let key_squeezed = gdn_unwrap_decode_squeeze(program, shapes, key_a);
    if key_squeezed != key_a {
        absorbed.insert(key_a);
    }
    let key = gdn_unwrap_repeat_kv_heads(program, key_squeezed);
    let key_was_repeated = key != key_squeezed;
    if key_was_repeated {
        absorbed.insert(key_squeezed);
        if let Some(donor) = gdn_repeat_kv_heads_donor(program, key_squeezed) {
            absorbed.insert(donor);
        }
    }

    let query_squeezed = gdn_unwrap_decode_squeeze(program, shapes, query);
    if query_squeezed != query {
        absorbed.insert(query);
    }
    let query = gdn_unwrap_repeat_kv_heads(program, query_squeezed);
    let query_was_repeated = query != query_squeezed;
    if query_was_repeated {
        absorbed.insert(query_squeezed);
        if let Some(donor) = gdn_repeat_kv_heads_donor(program, query_squeezed) {
            absorbed.insert(donor);
        }
    }

    Some(GatedDeltaNetMatch {
        query,
        key,
        value,
        gate,
        beta: beta_bcast,
        state_in: state_in_a,
        inv_sqrt_key_dim,
        query_was_repeated,
        key_was_repeated,
        state_out,
        absorbed,
    })
}

/// Scans `program` for [`append_delta_net_step`](crate::spec::append_delta_net_step)
/// candidates and, for each, resolves its six operand sources' [`Layout`]s
/// against `resolved` — the same technique [`cached_attention_candidates`]
/// uses, and for the same reason: chain fusion may already have inlined an
/// intermediate elementwise op into a reduce's own `element_body`, so the
/// true physical read is whatever `resolved`'s own `operands()` names, not
/// necessarily a node this function's own backward walk stopped at.
///
/// `state_out` is this op's own second output (ROW 547,
/// `docs/discipline.md`) -- requesting it alongside `out` no longer declines
/// the match; the fused kind supplies it directly. Still declines when any
/// OTHER absorbed node (a decode-squeeze reduce, a `repeat_kv_heads` donor,
/// ...) is itself a requested/effective output, since those genuinely
/// disappear from `resolved` once fusion fires.
#[cfg(feature = "gated-delta-net-fusion")]
pub(super) fn gated_delta_net_candidates(
    program: &[Op],
    shapes: &Shapes,
    resolved: &[BoundOp],
    effective_outputs: &[NodeId],
    policy: NumericPolicy,
) -> Vec<(BoundOp, BTreeSet<NodeId>)> {
    let first_readers = FirstReaders::new(resolved, program.len());
    let mut candidates = Vec::new();
    for output_position in (0..program.len()).rev() {
        let output = NodeId(output_position as u32);
        let Some(found) = match_gated_delta_net_step(program, shapes, output) else {
            continue;
        };
        if found
            .absorbed
            .iter()
            .any(|node| *node != found.state_out && effective_outputs.contains(node))
        {
            // `found.absorbed` now includes the decode-squeeze reduces
            // themselves (`gdn_unwrap_decode_squeeze`'s own doc), which a
            // caller may legitimately request as a standalone diagnostic tap
            // (`SsmMixerTaps::query`/`key`/`value`/`gate`/`beta`) independent
            // of this fusion -- absorbing one out from under such a request
            // would silently delete a node the caller is about to read, the
            // same requested-output guard [`cached_attention_candidates`]'s
            // own `dependencies` check already makes. `state_out` itself is
            // exempt (this function's own doc) -- it is now a genuine second
            // output of the fused op, never dropped.
            #[cfg(feature = "instrument")]
            debug!(
                out = output.0,
                state_out = found.state_out.0,
                "gdn candidate declined: an absorbed node other than state_out is a requested \
                 output"
            );
            continue;
        }
        // A position sliced out of a sequence already contains every
        // repeated head. Materialize these operands in logical order, as
        // a consumer may see a broadcast or a window into another row.
        let expanded = !found.key_was_repeated
            && !found.query_was_repeated
            && matches!(strip_leading_unit_axis(shapes.of(found.key)), [_, _, _]);
        let source_nodes = [
            (found.query, found.query_was_repeated),
            (found.key, found.key_was_repeated),
            (found.value, false),
            (found.gate, false),
            (found.beta, false),
            (found.state_in, false),
        ];
        let mut operands = Vec::with_capacity(source_nodes.len());
        for (source, bind_natural) in source_nodes {
            // `query`/`key` may sit behind an unwrapped `repeat_kv_heads`
            // broadcast: every remaining consumer of `source` would then read
            // it through that broadcast's own stride-0 trailing axis, not
            // `source`'s own storage -- borrowing a consumer's read here
            // would silently bind a layout the executor's own contiguity
            // check (`cpu.rs`'s `run_gated_delta_net`) then rejects at run
            // time. `source` itself is always a plain natural-order node
            // ([`Op::Input`] or an equally natural `bind_plain` output, and
            // [`apply_gated_delta_net_fusion`] forces it into the planning
            // outputs so it is actually materialized that way), so its own
            // extents fully determine a natural layout whether or not a
            // repeat was actually present.
            if bind_natural || expanded {
                operands.push((source, natural_layout(shapes.of(source)), None, None));
                continue;
            }
            let Some((_, layout, lookup, _)) = first_readers.get(source) else {
                operands.clear();
                break;
            };
            if lookup.is_some() || layout.strides.iter().any(|stride| *stride < 0) {
                operands.clear();
                break;
            }
            operands.push((source, layout.clone(), None, None));
        }
        if operands.len() != source_nodes.len() {
            continue;
        }
        // `query`/`key` bind at two DIFFERENT physical conventions depending
        // on whether a `repeat_kv_heads` broadcast was actually unwrapped
        // (`found.query_was_repeated`/`key_was_repeated`, this match's own
        // doc): the program's own pre-repeat storage, `[kv_heads, key_dim]`
        // dim FASTEST, when it was; the `i{head}` consumer convention's own
        // read, `[key_dim, heads]` dim SLOWEST, when it was not (this
        // slice's non-GQA, non-repeated shape only). Both decline this
        // candidate rather than guess if they disagree, and both normalize
        // to `[heads_axis, key_dim]` below so every match arm reads one
        // consistent order regardless of which convention actually bound.
        if found.query_was_repeated != found.key_was_repeated {
            continue;
        }
        let normalize_query_or_key = |shape: &[u64], was_repeated: bool| -> Option<[u64; 2]> {
            match (shape, was_repeated) {
                (&[heads, key_dim], true) => Some([heads, key_dim]),
                (&[key_dim, heads, _], false) if expanded => Some([heads, key_dim]),
                (&[key_dim, heads], false) => Some([heads, key_dim]),
                _ => None,
            }
        };
        let Some(key_shape) = normalize_query_or_key(
            strip_leading_unit_axis(shapes.of(found.key)),
            found.key_was_repeated,
        ) else {
            continue;
        };
        let Some(query_shape) = normalize_query_or_key(
            strip_leading_unit_axis(shapes.of(found.query)),
            found.query_was_repeated,
        ) else {
            continue;
        };
        let key_shape = key_shape.as_slice();
        let query_shape = query_shape.as_slice();
        let value_shape = shapes.of(found.value);
        let gate_shape = shapes.of(found.gate);
        let state_shape = shapes.of(found.state_in);
        if expanded
            && (strip_leading_unit_axis(shapes.of(found.key))
                != strip_leading_unit_axis(shapes.of(found.query))
                || &strip_leading_unit_axis(shapes.of(found.key))[1..] != gate_shape
                || shapes.of(found.beta) != gate_shape)
        {
            continue;
        }
        // This slice's supported shapes: `append_delta_net_step`'s own
        // `head` split, either the single-letter axis (`[heads, dim]`, no GQA
        // broadcast) or the real recurrent-routed two-letter `head = "ug"` split --
        // `u` = kv group (query/key's own trailing axis, PRE-`repeat_kv_heads`,
        // `gdn_unwrap_repeat_kv_heads`'s own doc), `g` = query heads per group
        // (value/gate/beta/state's own extra trailing axis, since
        // `repeat_kv_heads`'s own doc proves `u`/`g` never collapse into one
        // physical axis). `query`/`key`'s own natural storage (`gdn.rs`'s own
        // struct doc) is `[kv_heads, key_dim]`, dim FASTEST -- the program's
        // own pre-repeat operand order, distinct from `value`/`gate`/`beta`/
        // `state`, whose consumer reads them un-permuted off
        // `append_delta_net_step`'s own `j{head}`/`{head}` maps, dim
        // (where present) SLOWEST: value is `[dim, kv_heads, group]`,
        // gate/beta `[kv_heads, group]`, state `[key_dim, value_dim,
        // kv_heads, group]` -- `num_v_heads = kv_heads * group` is exactly
        // the executor's own flat value-head extent
        // (`gdn::GdnPrefillShape::heads`), so this binds the SAME struct the
        // single-axis case already does, group folded in rather than a new
        // field.
        let (kv_heads, group) = match (key_shape, value_shape, gate_shape, state_shape) {
            (
                [kv_heads, key_dim],
                [value_dim, value_kv_heads, group],
                [gate_kv_heads, gate_group],
                [state_key_dim, state_value_dim, state_kv_heads, state_group],
            ) if query_shape == key_shape
                && *kv_heads == *value_kv_heads
                && *kv_heads == *gate_kv_heads
                && *kv_heads == *state_kv_heads
                && *group == *gate_group
                && *group == *state_group
                && *state_key_dim == *key_dim
                && *state_value_dim == *value_dim
                && shapes.of(output) == value_shape =>
            {
                (*kv_heads, *group)
            }
            (
                [heads, key_dim],
                [value_dim, value_heads],
                [gate_heads],
                [state_key_dim, state_value_dim, state_heads],
            ) if query_shape == key_shape
                && *heads == *value_heads
                && *heads == *gate_heads
                && *heads == *state_heads
                && *state_key_dim == *key_dim
                && *state_value_dim == *value_dim
                && shapes.of(output) == value_shape =>
            {
                (*heads, 1)
            }
            _ => continue,
        };
        let head_k_dim = key_shape[1];
        let head_v_dim = value_shape[0];
        let num_v_heads = kv_heads * group;
        let kv_heads = if expanded { num_v_heads } else { kv_heads };
        // The executor reads `query`/`key` by explicit stride rather than by
        // assuming one fixed axis order (`gdn::GdnPrefillScan`'s own doc) --
        // `key_was_repeated` and `query_was_repeated` agree by construction
        // (declined above otherwise), so one pair of strides serves both.
        let (query_key_head_stride, query_key_dim_stride) = if found.key_was_repeated {
            (head_k_dim, 1)
        } else {
            (1, kv_heads)
        };
        let fused = BoundOp::new(
            output,
            DType::FLOAT32,
            shapes.of(output).to_vec(),
            BoundOpKind::GatedDeltaNet {
                operands,
                n_tokens: 1,
                kv_heads,
                num_v_heads,
                head_k_dim,
                head_v_dim,
                query_key_head_stride,
                query_key_dim_stride,
                fold_query_key: false,
                inv_sqrt_key_dim: found.inv_sqrt_key_dim,
                state_out: found.state_out,
            },
        );
        candidates.push((fused, found.absorbed));
    }
    super::sequence_scan::combine(program, shapes, effective_outputs, candidates, policy)
}

pub(super) fn moe_binary_elementwise(
    program: &[Op],
    node: NodeId,
    body: ScalarOp,
) -> Option<[NodeId; 2]> {
    match program.get(node.0 as usize)? {
        Op::Elementwise {
            body: actual_body,
            operands,
            ..
        } if *actual_body == body => match operands.as_slice() {
            [(left, _), (right, _)] => Some([*left, *right]),
            _ => None,
        },
        _ => None,
    }
}

pub(super) fn moe_reduce_operand(
    program: &[Op],
    node: NodeId,
    dtype: DType,
    body: ScalarOp,
    init: ReduceInit,
) -> Option<NodeId> {
    match program.get(node.0 as usize)? {
        Op::Reduce(reduce)
            if reduce.dtype == dtype
                && reduce.body == body
                && reduce.init == init
                && reduce.keep == Keep::Reduce =>
        {
            Some(reduce.operand)
        }
        _ => None,
    }
}

/// One round's own three consumer-side facts: [`crate::spec::append_moe_ffn`]'s
/// own `mask`/`max_selection`/`route`/`weight` for whichever round produced
/// `selection_scores`'s own `mask`/`max_selection` pair — see
/// [`match_moe_topk`] for how successive rounds chain together.
pub(super) struct MoeRound {
    pub(super) mask: NodeId,
    pub(super) candidate: NodeId,
    pub(super) max_selection: NodeId,
    /// The weight chain's inner node: the `max_r - max_0` shift for
    /// [`MoeWeighting::ShiftedExponential`], the `mask * scores` product for
    /// [`MoeWeighting::SelectedScore`].
    pub(super) shifted: NodeId,
    pub(super) route: NodeId,
    pub(super) weight: NodeId,
    pub(super) weighting: MoeWeighting,
    /// The unbiased gating scores [`MoeWeighting::SelectedScore`] sums at the selected positions.
    pub(super) weight_scores: Option<NodeId>,
}

fn moe_match_shifted_weight(
    program: &[Op],
    consumers: &ProgramConsumers,
    max_selection: NodeId,
    anchor: NodeId,
) -> Option<(NodeId, NodeId)> {
    let shifted = consumers
        .get(&max_selection)?
        .iter()
        .copied()
        .find(|candidate| {
            moe_binary_elementwise(program, *candidate, ScalarOp::Subtract)
                == Some([max_selection, anchor])
        })?;
    let weight = consumers.get(&shifted)?.iter().copied().find(|candidate| {
        matches!(
            program.get(candidate.0 as usize),
            Some(Op::Elementwise { body: ScalarOp::Exponential, operands, .. })
                if operands.len() == 1 && operands[0].0 == shifted
        )
    })?;
    Some((shifted, weight))
}

/// `append_moe_ffn`'s sigmoid weight: `reduce(Add, mask * scores)`, returning the product, the reduce
/// and the `scores` node (the mask's other multiplicand, never the expert index).
fn moe_match_selected_weight(
    program: &[Op],
    consumers: &ProgramConsumers,
    mask: NodeId,
    expert_index: NodeId,
) -> Option<(NodeId, NodeId, NodeId)> {
    consumers.get(&mask)?.iter().copied().find_map(|product| {
        let [first, scores] = moe_binary_elementwise(program, product, ScalarOp::Multiply)?;
        if first != mask || scores == expert_index {
            return None;
        }
        let weight = consumers.get(&product)?.iter().copied().find(|candidate| {
            moe_reduce_operand(
                program,
                *candidate,
                DType::FLOAT32,
                ScalarOp::Add,
                ReduceInit::Zero,
            ) == Some(product)
        })?;
        Some((product, weight, scores))
    })
}

/// Matches one round of [`crate::spec::append_moe_ffn`]'s own
/// argmax-with-exclusion loop, forward from `selection_scores` (this round's
/// own live-score tensor, `scores` itself for round 0, the previous round's
/// exclusion `Select` output otherwise) using `consumers` rather than walking
/// backward from a guessed `route` node -- `selection_scores` has exactly two
/// live-score consumers in the real program (`max_selection`'s own reduce,
/// found here, and nothing else at this stage; `mask`'s own `Equal` is found
/// from `max_selection` next), so the forward search is a small, bounded scan
/// no matter how many total ops the program carries.
///
/// `max_selection_0` is `None` only for round 0's own call (this round's
/// `max_selection` becomes the caller's own anchor for every later round's
/// `weight = exp(max_selection_r - max_selection_0)` shift); every later
/// round passes `Some` of round 0's already-matched `max_selection`.
pub(super) fn moe_match_round(
    program: &[Op],
    selection_scores: NodeId,
    max_selection_0: Option<NodeId>,
    expert_index: NodeId,
    route_dtype: DType,
    weighting: Option<MoeWeighting>,
    consumers: &ProgramConsumers,
) -> Option<MoeRound> {
    let max_selection = consumers
        .get(&selection_scores)?
        .iter()
        .copied()
        .find(|candidate| {
            moe_reduce_operand(
                program,
                *candidate,
                DType::FLOAT32,
                ScalarOp::Maximum,
                ReduceInit::NegativeInfinity,
            ) == Some(selection_scores)
        })?;
    let mask = consumers
        .get(&selection_scores)?
        .iter()
        .copied()
        .find(|candidate| {
            moe_binary_elementwise(program, *candidate, ScalarOp::Equal)
                == Some([selection_scores, max_selection])
        })?;
    let candidate = consumers.get(&mask)?.iter().copied().find(|candidate| {
        moe_binary_elementwise(program, *candidate, ScalarOp::Multiply)
            == Some([mask, expert_index])
    })?;
    let route = consumers.get(&candidate)?.iter().copied().find(|route| {
        moe_reduce_operand(
            program,
            *route,
            route_dtype,
            ScalarOp::Maximum,
            ReduceInit::Zero,
        ) == Some(candidate)
    })?;
    let anchor = max_selection_0.unwrap_or(max_selection);
    let shifted_weight = || {
        moe_match_shifted_weight(program, consumers, max_selection, anchor)
            .map(|(shifted, weight)| (shifted, weight, MoeWeighting::ShiftedExponential, None))
    };
    let selected_weight = || {
        moe_match_selected_weight(program, consumers, mask, expert_index).map(
            |(product, weight, scores)| {
                (product, weight, MoeWeighting::SelectedScore, Some(scores))
            },
        )
    };
    let (shifted, weight, weighting, weight_scores) = match weighting {
        Some(MoeWeighting::ShiftedExponential) => shifted_weight()?,
        Some(MoeWeighting::SelectedScore) => selected_weight()?,
        None => shifted_weight().or_else(selected_weight)?,
    };
    Some(MoeRound {
        mask,
        candidate,
        max_selection,
        shifted,
        route,
        weight,
        weighting,
        weight_scores,
    })
}

/// The whole fused kind's own shape: `scores`/`expert_count`/`top_k` plus
/// every round's own `route`/`weight` (in round order, [`crate::spec::MoeSite`]'s
/// own ordering) and the final `weight_total`, plus every internal node the
/// fusion consumes and must therefore drop from `resolved` once it fires.
pub(super) struct MoeTopKMatch {
    pub(super) route_dtype: DType,
    pub(super) scores: NodeId,
    pub(super) expert_count: u64,
    pub(super) routes: Vec<NodeId>,
    pub(super) weights: Vec<NodeId>,
    pub(super) weight_total: NodeId,
    pub(super) stacked: Option<(NodeId, NodeId)>,
    pub(super) weighting: MoeWeighting,
    pub(super) weight_scores: Option<NodeId>,
    pub(super) absorbed: BTreeSet<NodeId>,
}

/// Matches [`crate::spec::stack_selected_routes`]'s construction over
/// `columns` (one `[sequence]` node per round): per round a `Constant(round)`,
/// an `Equal(iota, constant)` one-hot mask over the selected axis and a
/// `Multiply(column, mask)`, then an `Add` chain folding the masked columns
/// into the `[sequence, selected]` stack. Returns the stack node and every node
/// the chain consists of, the stack node included, or `None` when the chain is
/// not exactly that or something outside it reads one of its inner nodes.
pub(super) fn match_moe_stack(
    program: &[Op],
    consumers: &ProgramConsumers,
    columns: &[NodeId],
) -> Option<(NodeId, BTreeSet<NodeId>)> {
    let mut chain: BTreeSet<NodeId> = BTreeSet::new();
    let mut selected_axis: Option<NodeId> = None;
    let mut masked_columns: Vec<NodeId> = Vec::with_capacity(columns.len());
    for (round, column) in columns.iter().enumerate() {
        let masked = consumers.get(column)?.iter().copied().find(|candidate| {
            matches!(
                program.get(candidate.0 as usize),
                Some(Op::Elementwise { body: ScalarOp::Multiply, operands, .. })
                    if operands.len() == 2 && operands[0].0 == *column
            )
        })?;
        let Some(Op::Elementwise { operands, .. }) = program.get(masked.0 as usize) else {
            return None;
        };
        let round_mask = operands[1].0;
        let [axis, round_value] = moe_binary_elementwise(program, round_mask, ScalarOp::Equal)?;
        let value_matches = matches!(
            program.get(round_value.0 as usize),
            Some(Op::Constant { value, .. }) if *value == round as f32
        );
        let axis_matches = matches!(program.get(axis.0 as usize), Some(Op::Iota { .. }))
            && *selected_axis.get_or_insert(axis) == axis;
        if !value_matches || !axis_matches {
            return None;
        }
        chain.extend([masked, round_mask, round_value]);
        masked_columns.push(masked);
    }
    let mut stacked = *masked_columns.first()?;
    for masked in masked_columns.iter().skip(1) {
        let next = consumers.get(masked)?.iter().copied().find(|candidate| {
            moe_binary_elementwise(program, *candidate, ScalarOp::Add) == Some([stacked, *masked])
        })?;
        chain.insert(next);
        stacked = next;
    }
    let axis = selected_axis?;
    let axis_is_private = consumers
        .get(&axis)
        .is_some_and(|readers| readers.iter().all(|reader| chain.contains(reader)));
    if axis_is_private {
        chain.insert(axis);
    }
    let sealed = chain.iter().filter(|node| **node != stacked).all(|node| {
        consumers
            .get(node)
            .is_none_or(|readers| readers.iter().all(|reader| chain.contains(reader)))
    });
    (sealed && chain.contains(&stacked)).then_some((stacked, chain))
}

/// Matches `append_moe_ffn`'s own whole routing chain, anchored
/// at `route0` (round 0's own `route` node -- this op's own eventual primary
/// `node`, mirroring [`BoundOpKind::GatedDeltaNet`]'s "first output is the
/// bound op's own node" shape). Declines (returns `None`) on ANY structural
/// deviation -- a different gating function, an `expert_bias`, a rank/shape
/// this slice does not support, `n_tokens != 1` -- rather than guess: ROW
/// 569's own design note names this as the one safe default for a
/// correctness-critical routing decision.
pub(super) fn match_moe_topk(
    program: &[Op],
    shapes: &Shapes,
    route0: NodeId,
    readers: &core::cell::OnceCell<ProgramConsumers>,
) -> Option<MoeTopKMatch> {
    let route_dtype = program.get(route0.0 as usize)?.dtype();
    if route_dtype != DType::INT32 && route_dtype != DType::FLOAT32 {
        return None;
    }
    let candidate0 = moe_reduce_operand(
        program,
        route0,
        route_dtype,
        ScalarOp::Maximum,
        ReduceInit::Zero,
    )?;
    let [mask0, expert_index] = moe_binary_elementwise(program, candidate0, ScalarOp::Multiply)?;
    if !matches!(program.get(expert_index.0 as usize), Some(Op::Iota { .. })) {
        return None;
    }
    let [scores, max_selection0] = moe_binary_elementwise(program, mask0, ScalarOp::Equal)?;
    if moe_reduce_operand(
        program,
        max_selection0,
        DType::FLOAT32,
        ScalarOp::Maximum,
        ReduceInit::NegativeInfinity,
    ) != Some(scores)
    {
        return None;
    }
    // Round 0's own live-score tensor is never itself the exclusion
    // `Select`'s output -- [`crate::spec::ExpertGatingFunc::Softmax`] with no
    // `expert_bias`, the ONLY shape `proxima-model-interop`'s own recurrent-routed
    // builder produces (`recurrent_routed_interval/program.rs:122-135`). Any bias/Sigmoid
    // program builds a DIFFERENT node here (an `Add`/`Reciprocal` chain, not
    // this reduce's own direct source), so this also implicitly declines
    // both of those, exactly as designed.
    if matches!(
        program.get(scores.0 as usize),
        Some(Op::Elementwise {
            body: ScalarOp::Select,
            ..
        })
    ) {
        return None;
    }
    let expert_count = *shapes.of(expert_index).first()?;
    if shapes.of(expert_index) != [expert_count] {
        return None;
    }
    let [token_count] = shapes.of(route0) else {
        return None;
    };
    if shapes.of(scores) != [*token_count, expert_count] {
        return None;
    }

    // Build reverse edges only after a route anchor and its shape match.
    let consumers = readers.get_or_init(|| program_consumers(program));
    let mut routes = Vec::new();
    let mut weights = Vec::new();
    let mut absorbed: BTreeSet<NodeId> = BTreeSet::new();
    let mut selection_scores = scores;
    let mut max_selection_0_node: Option<NodeId> = None;
    let mut weight_total_running: Option<NodeId> = None;
    let mut weighting: Option<MoeWeighting> = None;
    let mut weight_scores: Option<NodeId> = None;
    let mut round: usize = 0;
    const ROUND_SANITY_CAP: usize = 64;
    loop {
        let matched = moe_match_round(
            program,
            selection_scores,
            max_selection_0_node,
            expert_index,
            route_dtype,
            weighting,
            consumers,
        )?;
        if round == 0 {
            if matched.route != route0 || matched.mask != mask0 {
                return None;
            }
            max_selection_0_node = Some(matched.max_selection);
            weighting = Some(matched.weighting);
            weight_scores = matched.weight_scores;
        } else if matched.weight_scores != weight_scores {
            return None;
        }
        absorbed.insert(matched.mask);
        absorbed.insert(matched.candidate);
        absorbed.insert(matched.max_selection);
        absorbed.insert(matched.shifted);
        absorbed.insert(matched.weight);
        // `route0` (round 0) becomes this op's own primary `node`, never an
        // absorbed one -- every LATER round's `route` is multi-consumer
        // (three `gathered_expert_product` gathers in
        // `append_moe_ffn`'s own
        // per-round FFN evaluation), so it materializes as its own `BoundOp`
        // in `rebuilt` regardless of this fusion; it must be dropped here so
        // the fused kind's own extra-output write supplies it instead.
        if round != 0 {
            absorbed.insert(matched.route);
        }
        routes.push(matched.route);
        weights.push(matched.weight);
        weight_total_running = Some(match weight_total_running {
            None => matched.weight,
            Some(running) => {
                let add_node =
                    consumers
                        .get(&matched.weight)?
                        .iter()
                        .copied()
                        .find(|candidate| {
                            moe_binary_elementwise(program, *candidate, ScalarOp::Add)
                                == Some([running, matched.weight])
                        })?;
                absorbed.insert(add_node);
                add_node
            }
        });
        let next_selection_scores = consumers.get(&matched.mask).and_then(|list| {
            list.iter().copied().find(|candidate| {
                matches!(
                    program.get(candidate.0 as usize),
                    Some(Op::Elementwise { body: ScalarOp::Select, operands, .. })
                        if operands.len() == 3
                            && operands[0].0 == matched.mask
                            && operands[2].0 == selection_scores
                )
            })
        });
        round += 1;
        match next_selection_scores {
            Some(next) if round < ROUND_SANITY_CAP => {
                absorbed.insert(next);
                selection_scores = next;
            }
            Some(_) => return None,
            None => break,
        }
    }
    if routes.len() < 2 {
        // A genuine single-expert "top-1" program never builds the exclusion
        // `Select` this matcher's forward walk relies on to terminate the
        // loop the same way it started -- declining rather than fusing a
        // shape this matcher cannot have actually exercised.
        return None;
    }
    let weight_total = weight_total_running?;
    let stacked = match (
        match_moe_stack(program, consumers, &routes),
        match_moe_stack(program, consumers, &weights),
    ) {
        (Some((stacked_routes, route_chain)), Some((stacked_weights, weight_chain))) => {
            absorbed.extend(route_chain);
            absorbed.extend(weight_chain);
            Some((stacked_routes, stacked_weights))
        }
        _ => None,
    };
    Some(MoeTopKMatch {
        route_dtype,
        scores,
        expert_count,
        routes,
        weights,
        weight_total,
        stacked,
        weighting: weighting?,
        weight_scores,
        absorbed,
    })
}

#[cfg(test)]
mod fusion_root_tests {
    use super::*;

    #[test]
    fn planning_roots_preserve_requested_liveness() {
        let leaf = || Op::Input {
            dtype: proxima_numeric::Numerics::default()
                .activation
                .to_dtype()
                .expect("the reference activation is a scalar format"),
            shape: Vec::new(),
            name: None,
        };
        let graph = [leaf(), leaf(), leaf()];
        let mut hints = Vec::from([NodeId(0), NodeId(2), NodeId(2)]);
        assert_eq!(planning_roots(&graph, &[], &mut hints), &[NodeId(2)]);
        let requested = [NodeId(0), NodeId(1)];
        hints.extend([NodeId(1), NodeId(1)]);
        assert_eq!(planning_roots(&graph, &requested, &mut hints), &requested);
    }
}

// Keep unreachable expressions dead and preserve the implicit final output.
// A planning root is a materialization hint, never a requested diagnostic.
fn planning_roots<'a>(
    program: &[Op],
    outputs: &'a [NodeId],
    early: &'a mut Vec<NodeId>,
) -> &'a [NodeId] {
    if early.is_empty() || program.is_empty() {
        return outputs;
    }
    let implicit = [NodeId((program.len() - 1) as u32)];
    let roots = if outputs.is_empty() {
        &implicit[..]
    } else {
        outputs
    };
    let live = crate::live::reachable_mask(program, roots);
    early.retain(|node| live.get(node.0 as usize).copied().unwrap_or(false));
    if early.is_empty() {
        return outputs;
    }
    early.extend_from_slice(roots);
    early.sort_unstable();
    early.dedup();
    early
}

fn visit_router_patterns(
    program: &[Op],
    shapes: &Shapes,
    effective_outputs: &[NodeId],
    mut visit: impl FnMut(NodeId, MoeTopKMatch),
) {
    let consumers = core::cell::OnceCell::new();
    for output_position in (0..program.len()).rev() {
        let route0 = NodeId(output_position as u32);
        let Some(found) = match_moe_topk(program, shapes, route0, &consumers) else {
            continue;
        };
        // Every extra output this kind will supply directly (`routes[1..]`,
        // every `weights` entry, `weight_total`) is fine to be a requested
        // output; any OTHER absorbed node (a mask, a max-selection reduce, an
        // exclusion `Select`, ...) genuinely disappears once fusion fires, the
        // same guard [`gated_delta_net_candidates`] makes for `state_out`.
        let legitimate_outputs: BTreeSet<NodeId> = found
            .routes
            .iter()
            .skip(1)
            .chain(found.weights.iter())
            .chain(core::iter::once(&found.weight_total))
            .copied()
            .chain(
                found
                    .stacked
                    .into_iter()
                    .flat_map(|(routes, weights)| [routes, weights]),
            )
            .collect();
        if found
            .absorbed
            .iter()
            .any(|node| !legitimate_outputs.contains(node) && effective_outputs.contains(node))
        {
            continue;
        }
        if shapes.of(found.scores) != shapes.of(found.weight_scores.unwrap_or(found.scores)) {
            continue;
        }
        visit(route0, found);
    }
}

/// Scans `program` for [`append_moe_ffn`] round-0 candidates and,
/// for each, resolves `scores`'s own [`Layout`] against `resolved` -- the
/// same technique [`gated_delta_net_candidates`] uses for its own six
/// operand sources, scaled down to the one true operand this kind reads
/// (`routes`/`weights`/`weight_total` are outputs, not operands).
pub(super) fn moe_topk_candidates(
    program: &[Op],
    shapes: &Shapes,
    resolved: &[BoundOp],
    effective_outputs: &[NodeId],
) -> Vec<(BoundOp, BTreeSet<NodeId>)> {
    let first_readers = FirstReaders::new(resolved, program.len());
    let mut candidates = Vec::new();
    visit_router_patterns(program, shapes, effective_outputs, |route0, found| {
        let sources = core::iter::once(found.scores).chain(found.weight_scores);
        let mut operands = Vec::with_capacity(2);
        for source in sources {
            let Some((_, layout, lookup, _)) = first_readers.get(source) else {
                break;
            };
            if lookup.is_some() || layout.strides.iter().any(|stride| *stride < 0) {
                break;
            }
            operands.push((source, layout.clone(), None, None));
        }
        if operands.len() != 1 + usize::from(found.weight_scores.is_some()) {
            return;
        }
        let top_k = found.routes.len() as u64;
        let fused = BoundOp::new(
            route0,
            found.route_dtype,
            shapes.of(route0).to_vec(),
            BoundOpKind::MoeTopK {
                operands,
                weighting: found.weighting,
                expert_count: found.expert_count,
                top_k,
                routes: found.routes.clone(),
                weights: found.weights.clone(),
                weight_total: found.weight_total,
                stacked: found.stacked,
            },
        );
        candidates.push((fused, found.absorbed));
    });
    candidates
}

/// The nodes [`apply_moe_topk_fusion`]'s candidates need materialized: every
/// candidate's score operand and stacked routes/weights, so the bind's chain
/// fusion stops at them instead of folding a stack into whatever elementwise
/// op reads it (and that op then reading the stack's inner nodes after they are
/// absorbed). Read from the initial bind; [`bind_with_fusion_and_leaf_formats`]
/// unions this with every other pass's planning outputs and binds once.
pub(super) fn moe_topk_planning_outputs(
    program: &[Op],
    shapes: &Shapes,
    built: &[BoundOp],
    outputs: &[NodeId],
) -> Vec<NodeId> {
    let mut planned = Vec::new();
    for (fused, _) in moe_topk_candidates(program, shapes, built, outputs) {
        let BoundOpKind::MoeTopK {
            operands, stacked, ..
        } = &fused.kind
        else {
            continue;
        };
        let sources = operands.iter().map(|(source, _, _, _)| *source).chain(
            stacked
                .iter()
                .flat_map(|(routes, weights)| [*routes, *weights]),
        );
        planned.extend(sources);
    }
    planned
}

/// Rewrites `built` with every non-conflicting [`BoundOpKind::MoeTopK`] match
/// [`moe_topk_candidates`] finds in it. A pure rewrite of the previous pass's
/// `Vec<BoundOp>`: it never binds, so every fused op an earlier pass spliced in
/// survives. `built` must already materialize [`moe_topk_planning_outputs`].
/// Runs inside [`bind_with_fusion_and_leaf_formats`] only.
pub(super) fn apply_moe_topk_fusion(
    built: Vec<BoundOp>,
    program: &[Op],
    shapes: &Shapes,
    outputs: &[NodeId],
) -> Vec<BoundOp> {
    let candidates = moe_topk_candidates(program, shapes, &built, outputs);
    splice_candidates(built, candidates)
}

/// Replaces each candidate's node with its fused op and drops the nodes it
/// absorbed -- the splice every candidate-driven pass shares.
fn splice_candidates(
    built: Vec<BoundOp>,
    candidates: Vec<(BoundOp, BTreeSet<NodeId>)>,
) -> Vec<BoundOp> {
    if candidates.is_empty() {
        return built;
    }
    let fused_by_node = candidates
        .iter()
        .map(|(fused, _)| (fused.node, fused))
        .collect::<BTreeMap<_, _>>();
    let absorbed = candidates
        .iter()
        .flat_map(|(_, absorbed)| absorbed.iter().copied())
        .collect::<BTreeSet<_>>();
    let mut rewritten = Vec::with_capacity(built.len());
    for bound in built {
        if let Some(fused) = fused_by_node.get(&bound.node) {
            rewritten.push((*fused).clone());
        } else if !absorbed.contains(&bound.node) {
            rewritten.push(bound);
        }
    }
    rewritten
}

/// The nodes [`apply_gated_delta_net_fusion`]'s candidates need materialized:
/// each fused node itself and every source [`match_gated_delta_net_step`]
/// reads. Read from the initial bind and unioned with every other pass's
/// planning outputs before the one planning bind.
#[cfg(feature = "gated-delta-net-fusion")]
pub(super) fn gated_delta_net_planning_outputs(
    program: &[Op],
    shapes: &Shapes,
    built: &[BoundOp],
    outputs: &[NodeId],
    policy: NumericPolicy,
) -> Vec<NodeId> {
    let mut planned = Vec::new();
    for (fused, _) in gated_delta_net_candidates(program, shapes, built, outputs, policy) {
        let BoundOpKind::GatedDeltaNet { operands, .. } = &fused.kind else {
            continue;
        };
        planned.push(fused.node);
        planned.extend(operands.iter().map(|(source, _, _, _)| *source));
    }
    planned
}

/// Rewrites `built` with every non-conflicting [`BoundOpKind::GatedDeltaNet`]
/// match [`gated_delta_net_candidates`] finds in it -- the sibling of
/// [`apply_moe_topk_fusion`], and like it a pure rewrite that never binds.
/// `built` must already materialize [`gated_delta_net_planning_outputs`].
#[cfg(feature = "gated-delta-net-fusion")]
pub(super) fn apply_gated_delta_net_fusion(
    built: Vec<BoundOp>,
    program: &[Op],
    shapes: &Shapes,
    outputs: &[NodeId],
    policy: NumericPolicy,
) -> Vec<BoundOp> {
    let candidates = gated_delta_net_candidates(program, shapes, &built, outputs, policy);
    splice_candidates(built, candidates)
}

/// Fused-op kinds a pass must not lose: the ones a fusion pass produces.
const FUSED_KIND_NAMES: [&str; 6] = [
    "cached_attention",
    "cached_softmax_weights",
    "gated_delta_net",
    "moe_topk",
    "top_fraction_select",
    "round_batched_reduce fold",
];

/// Count of each [`FUSED_KIND_NAMES`] kind in `ops`, in that order.
pub(super) fn fused_kind_counts(ops: &[BoundOp]) -> [usize; FUSED_KIND_NAMES.len()] {
    let mut counts = [0; FUSED_KIND_NAMES.len()];
    for bound in ops {
        if let Some(slot) = FUSED_KIND_NAMES
            .iter()
            .position(|name| *name == bound.kind.name())
        {
            counts[slot] += 1;
        }
    }
    counts
}

/// The pipeline's invariant after each pass: every fused kind `before` held
/// keeps its count in `after`, except kinds in `absorbs` (what `pass` is
/// allowed to consume). A drop is a [`TensorError::FusionPassDroppedFusedOp`]
/// naming the pass and the kind, never a silent loss.
pub(super) fn check_fused_kinds_kept(
    pass: &'static str,
    before: &[usize; FUSED_KIND_NAMES.len()],
    after: &[BoundOp],
    absorbs: &[&str],
) -> Result<(), TensorError> {
    let kept = fused_kind_counts(after);
    for (slot, name) in FUSED_KIND_NAMES.iter().enumerate() {
        if kept[slot] < before[slot] && !absorbs.contains(name) {
            return Err(TensorError::FusionPassDroppedFusedOp { pass, kind: name });
        }
    }
    Ok(())
}

/// `true` when `node` is one round's own [`crate::spec::gathered_expert_product`]
/// output reduced over the contraction axis -- [`crate::spec::append_moe_ffn`]'s
/// own `PerRoute` gate/up projection shape (`reduce(.., ScalarOp::Add,
/// ReduceInit::Zero, gathered_expert_product(stack, route, x), ..)`,
/// `spec/gqa_layer_routed.rs`'s own `append_moe_ffn` body) -- returning the
/// `(stack, route, x)` triple every round shares everything but `route`. The
/// down projection (`append_moe_round_output`'s own weighted-sum reduce)
/// shares this exact shape too, so this matcher serves all three
/// projections a `MoeSite` builds, keyed apart from each other by their own
/// distinct `stack` node.
pub(super) fn moe_round_reduce_operand(
    program: &[Op],
    node: NodeId,
) -> Option<(NodeId, NodeId, NodeId)> {
    let Some(Op::Reduce(reduce)) = program.get(node.0 as usize) else {
        return None;
    };
    if reduce.body != ScalarOp::Add
        || reduce.init != ReduceInit::Zero
        || reduce.keep != Keep::Reduce
    {
        return None;
    }
    let Some(Op::Elementwise {
        body: ScalarOp::Multiply,
        operands,
        ..
    }) = program.get(reduce.operand.0 as usize)
    else {
        return None;
    };
    let [(stack, stack_map), (x, x_map)] = operands.as_slice() else {
        return None;
    };
    let IndexMap::Computed {
        indices: route,
        gathered_dim: 0,
        ..
    } = stack_map
    else {
        return None;
    };
    if !matches!(x_map, IndexMap::Affine(_)) {
        return None;
    }
    Some((*stack, *route, *x))
}

/// One (site, projection)'s own round-sibling group: every round-`r`
/// `Reduce` [`moe_round_reduce_operand`] matched against the SAME `stack`
/// (and therefore the same `x`), in program order -- `PerRoute`'s own round
/// order, matching [`crate::spec::MoeSite::selected`]'s own convention.
pub(super) struct MoeRoundGroup {
    pub(super) x: NodeId,
    pub(super) routes: Vec<NodeId>,
    pub(super) reduces: Vec<NodeId>,
}

/// Scans `program` for every `MoeRoundGroup` of two or more round-sibling
/// `Reduce`s sharing one `stack` -- the manifest-driven candidate set this
/// crate's own design note (`docs/discipline.md`'s MoE round-group entry)
/// scopes admission to, in place of the unbounded structural search
/// `metal-horizontal-merge`'s own `group_mergeable_positions` runs
/// (ROW 571's own 0%-admission finding). Order within a group follows
/// `program` position, which is `PerRoute`'s own emission order (round 0
/// first) by construction -- `append_moe_ffn` never reorders a round's own
/// three reduces relative to an earlier round's.
pub(super) fn moe_round_groups(program: &[Op]) -> Vec<MoeRoundGroup> {
    let mut by_stack: BTreeMap<NodeId, MoeRoundGroup> = BTreeMap::new();
    let mut order: Vec<NodeId> = Vec::new();
    for position in 0..program.len() {
        let node = NodeId(position as u32);
        let Some((stack, route, x)) = moe_round_reduce_operand(program, node) else {
            continue;
        };
        let group = by_stack.entry(stack).or_insert_with(|| {
            order.push(stack);
            MoeRoundGroup {
                x,
                routes: Vec::new(),
                reduces: Vec::new(),
            }
        });
        if group.x != x {
            // A different activation feeding the same weight stack is not a
            // shape this matcher recognizes -- decline the WHOLE group
            // rather than guess which round is wrong, by leaving it with
            // fewer than two rounds (filtered out below).
            continue;
        }
        group.routes.push(route);
        group.reduces.push(node);
    }
    order
        .into_iter()
        .filter_map(|stack| by_stack.remove(&stack))
        .filter(|group| group.routes.len() >= 2)
        .collect()
}

/// `true` only when `group`'s own k round-sibling `route`/output positions
/// are STRUCTURALLY uniform -- same element type, same element count, and
/// (for the output side) the same [`Layout`] strides -- across every round.
/// That uniformity is the precondition a single z-addressed base-table read
/// (`omega`'s own `metal-horizontal-merge` splice shape,
/// `docs/discipline.md`'s MoE round-group entry) needs to reach every round
/// through one more stride layered on top of round 0's own addressing; it is
/// NOT a decision about where any buffer lives. Bind time runs before either
/// backend's buffer table exists (the CPU arena's `Vec<Option<Vec<f32>>>`
/// and Metal's `device_buffers: BTreeMap<NodeId, DeviceBuffer>` are both
/// built later), so this checks only what `built` -- the [`BoundOp`]s
/// already resolved earlier in this same bind pass -- can prove: dtype,
/// extents, and output layout match round 0's on every sibling. Mirrors
/// `omega::metal::device_buffers_arena_plan::group_mergeable_positions`'s
/// own split -- admit structurally here, defer the buffer-table placement
/// decision to encode time ([`ensure_round_group_resolved`], the arena-side
/// half this landing wires next).
fn moe_round_group_is_contiguous(
    group: &MoeRoundGroup,
    program: &[Op],
    shapes: &Shapes,
    resolved: &BTreeMap<NodeId, &BoundOp>,
) -> bool {
    let Some((&leader_route, rest_routes)) = group.routes.split_first() else {
        return false;
    };
    let Some((&leader_reduce, rest_reduces)) = group.reduces.split_first() else {
        return false;
    };
    let Some(leader_reduce_bound) = resolved.get(&leader_reduce) else {
        return false;
    };
    let Some(leader_layout) = round_batched_output_layout(leader_reduce_bound) else {
        return false;
    };
    let Some(leader_route_signature) = route_signature(program, shapes, leader_route) else {
        return false;
    };
    // The collapsed op keeps running at the LEADER's (round 0's) own
    // position (`apply_moe_round_group_fusion`'s own rewrite never moves a
    // node), so a later round's own route is only actually available there
    // if its NodeId already precedes `leader_reduce`'s -- `NodeId`s are
    // assigned in strict append order (`crate::op::append`'s own doc), so
    // this is the SAME backward-reference invariant every other operand
    // reference in this crate already depends on, just checked explicitly
    // here because a round-sibling route is normally read from ITS OWN
    // round's position, not round 0's. A per-route-unrolled program (no
    // upstream batch-topk step) computes round `r`'s own route strictly
    // AFTER round `r`'s own reduce in program order, which is always AFTER
    // round 0's reduce for `r >= 1` -- declining that shape here is what
    // stops the collapsed dispatch from reading a route buffer that has not
    // been written yet (`TensorError::NotLowerable`, "operand buffer
    // missing at evaluation time"). A batch router (the MoE top-k fusion's own
    // `MoeTopK`) that resolves every round's route BEFORE any round's own
    // reduce satisfies this trivially.
    let routes_uniform = rest_routes.iter().all(|&node| {
        node.0 <= leader_reduce.0
            && route_signature(program, shapes, node)
                .is_some_and(|signature| signature == leader_route_signature)
    });
    let reduces_uniform = rest_reduces.iter().all(|node| {
        resolved.get(node).is_some_and(|member| {
            round_member_signature_matches(member, leader_reduce_bound)
                && round_batched_output_layout(member) == Some(leader_layout)
        })
    });
    routes_uniform && reduces_uniform
}

/// `true` only when the collapsed dispatch fits Metal's buffer argument
/// table: the round-0 fold's own [`metal_buffer_binding_count`] plus the
/// round table plus one route buffer for each of rounds `1..k` (round 0's
/// route is already its gathered operand's index buffer), which is
/// `count + k`. A group over the limit keeps its k plain `Reduce`s, the same
/// two-legal-kernels fallback the epilogue fusion takes, so an oversized
/// plan never reaches a Metal pipeline error.
fn round_batched_fits_metal_argument_table(
    group: &MoeRoundGroup,
    resolved: &BTreeMap<NodeId, &BoundOp>,
) -> bool {
    let Some(leader_reduce) = group.reduces.first().and_then(|node| resolved.get(node)) else {
        return false;
    };
    let BoundOpKind::Reduce {
        operands,
        epilogue_operands,
        ..
    } = &leader_reduce.kind
    else {
        return false;
    };
    metal_buffer_binding_count(operands, epilogue_operands) + group.routes.len()
        <= METAL_MAX_BUFFER_BINDINGS
}

/// `node`'s own element type and iteration shape, read straight from
/// `program`/`shapes` rather than the bind pass's own `built` list -- a
/// gather-index `route` is typically an [`Op::Input`] leaf
/// (`crate::bind::moe_round_reduce_operand`'s own doc), which never has a
/// [`BoundOp`] counterpart (`BoundOpKind`'s own module doc: "`Input` has no
/// counterpart because a leaf never computes anything to resolve"), so
/// `built` alone cannot answer this for the route side of a group the way
/// [`round_batched_output_layout`] answers it for the reduce (output) side.
fn route_signature<'shapes>(
    program: &[Op],
    shapes: &'shapes Shapes,
    node: NodeId,
) -> Option<(DType, &'shapes [u64])> {
    let op = program.get(node.0 as usize)?;
    Some((op.dtype(), shapes.of(node)))
}

/// `true` when `member` and `leader` carry the same element type and the
/// same iteration extents -- the element-count/dtype half of
/// [`moe_round_group_is_contiguous`]'s own structural check for a group's
/// reduce (output) siblings, which -- unlike a `route` -- always has a
/// [`BoundOp`] to read this from.
fn round_member_signature_matches(member: &BoundOp, leader: &BoundOp) -> bool {
    member.dtype == leader.dtype && member.extents == leader.extents
}

/// `bound`'s own `out_layout` when `bound` is still an unfused
/// [`BoundOpKind::Reduce`] (every group member's own shape at this point in
/// the bind pass, BEFORE [`apply_moe_round_group_fusion`] re-kinds the
/// leader into [`BoundOpKind::RoundBatchedReduce`]); `None` for any other
/// kind, which this predicate treats as a structural mismatch rather than a
/// panic.
fn round_batched_output_layout(bound: &BoundOp) -> Option<&Layout> {
    match &bound.kind {
        BoundOpKind::Reduce { out_layout, .. } => Some(out_layout),
        _ => None,
    }
}

/// Runs [`moe_round_groups`] and rewrites `built` so each group's own k
/// round-sibling `BoundOp`s collapse into ONE, round 0's own `BoundOp`
/// re-kinded from [`BoundOpKind::Reduce`] to
/// [`BoundOpKind::RoundBatchedReduce`] with `round_count: k` -- `omega`'s own
/// `GridSpec::depth` reads that field already (this landing's other half);
/// rounds `1..k` are dropped from the rewritten program's own `BoundOp` LIST
/// the same way [`apply_moe_topk_fusion`] drops its own absorbed nodes -- but
/// ONLY for a group [`moe_round_group_is_contiguous`] admits. A group it
/// declines is left with its k plain `Reduce`s untouched, so this rewrite is
/// a no-op for every group until that predicate can say yes.
///
/// Unlike the prior shape of this rewrite, dropping rounds `1..k`'s own
/// `BoundOp`s no longer drops their INFORMATION: `group.routes` (every
/// round's own gather-index `NodeId`, not just round 0's) and `group.reduces`
/// (every round's own output `NodeId`) both carry forward whole into
/// [`BoundOpKind::RoundBatchedReduce::round_routes`]/`round_outputs` below --
/// a renderer walking `round_count` now has the SAME per-round addressing a
/// renderer of the k separate `Reduce`s always had, just re-homed onto one
/// `BoundOp`. `moe_round_group_is_contiguous`'s own doc explains what it
/// checks: dtype/extents/layout uniformity across a group's k rounds, proven
/// from `built` alone -- it is silent on whether any backend's buffer table
/// can actually WRITE `round_outputs[1..]` through a shared strided
/// allocation, which is the arena-side placement work
/// `omega::metal::device_buffers_arena_plan::ensure_round_group_resolved`
/// (this landing's other half) is responsible for instead.
pub(super) fn apply_moe_round_group_fusion(
    built: Vec<BoundOp>,
    program: &[Op],
    shapes: &Shapes,
) -> Result<Vec<BoundOp>, TensorError> {
    let groups = moe_round_groups(program);
    if groups.is_empty() {
        return Ok(built);
    }
    let resolved: BTreeMap<NodeId, &BoundOp> =
        built.iter().map(|bound| (bound.node, bound)).collect();
    let mut round_siblings_by_node: BTreeMap<NodeId, (Vec<NodeId>, Vec<NodeId>)> = BTreeMap::new();
    let mut drop: BTreeSet<NodeId> = BTreeSet::new();
    for group in &groups {
        if !moe_round_group_is_contiguous(group, program, shapes, &resolved)
            || !round_batched_fits_metal_argument_table(group, &resolved)
        {
            continue;
        }
        let Some((&first, rest)) = group.reduces.split_first() else {
            continue;
        };
        round_siblings_by_node.insert(first, (group.routes.clone(), group.reduces.clone()));
        drop.extend(rest.iter().copied());
    }
    let mut rewritten = Vec::with_capacity(built.len());
    for mut bound in built {
        if drop.contains(&bound.node) {
            continue;
        }
        if let Some((round_routes, round_outputs)) = round_siblings_by_node.get(&bound.node) {
            let round_count = round_outputs.len() as u32;
            if let BoundOpKind::Reduce {
                element_body,
                reduce_op,
                init,
                keep,
                operands,
                output_axes,
                out_layout,
                out_scatter,
                epilogue_body,
                epilogue_operands,
                epilogue_broadcast_axes,
                accumulator: _,
            } = bound.kind
            {
                bound.kind = BoundOpKind::RoundBatchedReduce {
                    element_body,
                    reduce_op,
                    init,
                    keep,
                    operands,
                    output_axes,
                    out_layout,
                    out_scatter,
                    epilogue_body,
                    epilogue_operands,
                    epilogue_broadcast_axes,
                    round_count,
                    round_routes: round_routes.clone(),
                    round_outputs: round_outputs.clone(),
                };
            }
        }
        rewritten.push(bound);
    }
    Ok(rewritten)
}

/// `program` with every FLOAT64 elementwise, reduce and constant narrowed to
/// FLOAT32 when `numeric_policy` grants
/// [`NumericPolicy::accumulator_narrowing`], so a backend whose incumbent sums
/// its norms in `float` binds the f64 accumulation islands as the f32 chain it
/// renders; borrowed unchanged otherwise.
///
/// Public because a GPU driver applies it once, before its own dtype gate and
/// its bind: [`bind_unfused`]/[`bind_with_fusion`] narrow internally, so a
/// gate reading the raw program would reject an island the bind then narrows.
pub fn narrow_accumulations(
    program: &[Op],
    numeric_policy: NumericPolicy,
) -> alloc::borrow::Cow<'_, [Op]> {
    let widened = |expr: &Op| expr.dtype() == DType::FLOAT64;
    if !numeric_policy.accumulator_narrowing || !program.iter().any(widened) {
        return alloc::borrow::Cow::Borrowed(program);
    }
    alloc::borrow::Cow::Owned(program.iter().map(narrow_op).collect())
}

fn narrow_op(expr: &Op) -> Op {
    let mut narrowed = expr.clone();
    match &mut narrowed {
        Op::Elementwise { dtype, .. } | Op::Constant { dtype, .. } if *dtype == DType::FLOAT64 => {
            *dtype = DType::FLOAT32;
        }
        Op::Reduce(fold) if fold.dtype == DType::FLOAT64 => fold.dtype = DType::FLOAT32,
        _ => {}
    }
    narrowed
}
