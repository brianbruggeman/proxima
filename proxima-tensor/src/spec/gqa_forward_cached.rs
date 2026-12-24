use super::*;

/// The one dtype a program's token-id input takes.
pub(crate) const TOKEN_IDS: DType = DType::INT32;

/// The whole model as one program: token embedding lookup, `block_count`
/// copies of `specs/mistral_layer.toml`'s layer (each with its own weights,
/// same node shape, generated rather than hand-authored — this is the whole
/// reason this function exists, since a 32-layer TOML would repeat one graph
/// 32 times with nothing but the weight names differing), a final RMSNorm,
/// and the LM head projection down to `[seq, vocab]` logits.
///
/// Config is plain `u32` parameters, not a struct — nothing here needs a
/// caller to hold them together as one type, and this crate deleted
/// `TensorExecutionConfig` for being unread rather than reintroduce that
/// shape. Composes this module's own `elementwise`/`reduce` (the exact
/// notation grammar `Vec<Op>::try_from(&ProgramSpec)` above already parses),
/// `embedding_lookup` (`shape.rs`'s `embedding_lookup_program` unit test is
/// the addressing reference), and `append_gqa_layer` (mirrors
/// `specs/mistral_layer.toml` node for node).
///
/// `expert_count == 0` means dense: every layer binds
/// `append_gqa_layer`'s plain `ffn_{gate,up,down}.weight` triple,
/// node-for-node the same program this function has always built, so a
/// dense checkpoint's generated program (and therefore its output) is
/// unaffected by this parameter's existence. `expert_count > 0` routes each
/// layer through `append_gqa_routed_layer` instead, gathering one of
/// `expert_count` experts' weight slabs per token per
/// `append_moe_ffn`'s doc.
#[allow(clippy::too_many_arguments)]
pub fn gqa_forward_program(
    vocab: u32,
    embedding: u32,
    feed_forward: u32,
    query_heads: u32,
    kv_heads: u32,
    head_dim: u32,
    block_count: u32,
    expert_count: u32,
    expert_used_count: u32,
) -> Result<Vec<Op>, TensorError> {
    let group = query_heads / kv_heads;
    let pairs = head_dim / 2;

    let mut program = Vec::new();

    let ids = input_leaf(
        &mut program,
        TOKEN_IDS,
        alloc::vec![Extent::Symbolic(0)],
        "ids",
    );
    let table = input_leaf(
        &mut program,
        DType::FLOAT32,
        alloc::vec![Extent::Static(vocab), Extent::Static(embedding)],
        "token_embd.weight",
    );
    let mut x = embedding_lookup(&mut program, table, ids);

    let inv_dim = count_constant(&mut program, embedding);
    let eps = symbolic_leaf(&mut program, DType::FLOAT32, "eps");
    let ones = scalar_constant(&mut program, 1.0);
    // attention's usual `1/sqrt(d_k)`, the same two IEEE ops the deleted
    // five-node `Iota` derivation performed, at build time instead of once
    // per forward pass.
    let inv_sqrt_head_dim = scalar_constant(&mut program, 1.0 / libm::sqrtf(head_dim as f32));
    let cos = input_leaf(
        &mut program,
        DType::FLOAT32,
        alloc::vec![Extent::Symbolic(0), Extent::Static(pairs)],
        "rope_cos",
    );
    let sin = input_leaf(
        &mut program,
        DType::FLOAT32,
        alloc::vec![Extent::Symbolic(0), Extent::Static(pairs)],
        "rope_sin",
    );
    // the one constant here that is not rank-0: `q_*_grouped`'s `u` and `g`
    // iteration extents have no other operand to come from, so this leaf
    // carries them. Its values are all `1.0` either way.
    let group_ones = op::append(
        &mut program,
        Op::Constant {
            dtype: DType::FLOAT32,
            shape: alloc::vec![Extent::Static(kv_heads), Extent::Static(group)],
            value: 1.0,
        },
    );
    let (is_future, neg_infinity) = causal_mask(&mut program)?;
    let mut moe_sites: Vec<MoeSite> = Vec::new();

    for layer in 0..block_count {
        let attn_norm_weight = input_leaf(
            &mut program,
            DType::FLOAT32,
            alloc::vec![Extent::Static(embedding)],
            &alloc::format!("blk.{layer}.attn_norm.weight"),
        );
        let ffn_norm_weight = input_leaf(
            &mut program,
            DType::FLOAT32,
            alloc::vec![Extent::Static(embedding)],
            &alloc::format!("blk.{layer}.ffn_norm.weight"),
        );
        let wq = input_leaf(
            &mut program,
            DType::FLOAT32,
            alloc::vec![
                Extent::Static(embedding),
                Extent::Static(query_heads),
                Extent::Static(head_dim)
            ],
            &alloc::format!("blk.{layer}.attn_q.weight"),
        );
        let wk = input_leaf(
            &mut program,
            DType::FLOAT32,
            alloc::vec![
                Extent::Static(embedding),
                Extent::Static(kv_heads),
                Extent::Static(head_dim)
            ],
            &alloc::format!("blk.{layer}.attn_k.weight"),
        );
        let wv = input_leaf(
            &mut program,
            DType::FLOAT32,
            alloc::vec![
                Extent::Static(embedding),
                Extent::Static(kv_heads),
                Extent::Static(head_dim)
            ],
            &alloc::format!("blk.{layer}.attn_v.weight"),
        );
        let wo = input_leaf(
            &mut program,
            DType::FLOAT32,
            alloc::vec![
                Extent::Static(kv_heads),
                Extent::Static(group),
                Extent::Static(head_dim),
                Extent::Static(embedding),
            ],
            &alloc::format!("blk.{layer}.attn_output.weight"),
        );
        x = if expert_count == 0 {
            let w_gate = input_leaf(
                &mut program,
                DType::FLOAT32,
                alloc::vec![Extent::Static(embedding), Extent::Static(feed_forward)],
                &alloc::format!("blk.{layer}.ffn_gate.weight"),
            );
            let w_up = input_leaf(
                &mut program,
                DType::FLOAT32,
                alloc::vec![Extent::Static(embedding), Extent::Static(feed_forward)],
                &alloc::format!("blk.{layer}.ffn_up.weight"),
            );
            let w_down = input_leaf(
                &mut program,
                DType::FLOAT32,
                alloc::vec![Extent::Static(feed_forward), Extent::Static(embedding)],
                &alloc::format!("blk.{layer}.ffn_down.weight"),
            );

            append_gqa_layer(
                &mut program,
                x,
                inv_dim,
                eps,
                ones,
                inv_sqrt_head_dim,
                cos,
                sin,
                group_ones,
                is_future,
                neg_infinity,
                group,
                attn_norm_weight,
                ffn_norm_weight,
                wq,
                wk,
                wv,
                wo,
                w_gate,
                w_up,
                w_down,
            )?
        } else {
            let gate_inp = input_leaf(
                &mut program,
                DType::FLOAT32,
                alloc::vec![Extent::Static(embedding), Extent::Static(expert_count)],
                &alloc::format!("blk.{layer}.ffn_gate_inp.weight"),
            );
            let expert_w_gate = input_leaf(
                &mut program,
                DType::FLOAT32,
                alloc::vec![
                    Extent::Static(expert_count),
                    Extent::Static(embedding),
                    Extent::Static(feed_forward),
                ],
                &alloc::format!("blk.{layer}.ffn_gate_exps.weight"),
            );
            let expert_w_up = input_leaf(
                &mut program,
                DType::FLOAT32,
                alloc::vec![
                    Extent::Static(expert_count),
                    Extent::Static(embedding),
                    Extent::Static(feed_forward),
                ],
                &alloc::format!("blk.{layer}.ffn_up_exps.weight"),
            );
            let expert_w_down = input_leaf(
                &mut program,
                DType::FLOAT32,
                alloc::vec![
                    Extent::Static(expert_count),
                    Extent::Static(feed_forward),
                    Extent::Static(embedding),
                ],
                &alloc::format!("blk.{layer}.ffn_down_exps.weight"),
            );

            let (next_x, site) = append_gqa_routed_layer(
                &mut program,
                layer,
                x,
                inv_dim,
                eps,
                ones,
                inv_sqrt_head_dim,
                cos,
                sin,
                group_ones,
                is_future,
                neg_infinity,
                group,
                attn_norm_weight,
                ffn_norm_weight,
                wq,
                wk,
                wv,
                wo,
                gate_inp,
                expert_w_gate,
                expert_w_up,
                expert_w_down,
                expert_count,
                expert_used_count,
            )?;
            moe_sites.push(site);
            next_x
        };
    }

    let output_norm_weight = input_leaf(
        &mut program,
        DType::FLOAT32,
        alloc::vec![Extent::Static(embedding)],
        "output_norm.weight",
    );
    let normed_final = rmsnorm(&mut program, x, output_norm_weight, inv_dim, eps)?;

    let lm_head = input_leaf(
        &mut program,
        DType::FLOAT32,
        alloc::vec![Extent::Static(embedding), Extent::Static(vocab)],
        "output.weight",
    );
    let logits_product = elementwise(
        &mut program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[(normed_final, "sd->sdv"), (lm_head, "dv->sdv")],
    )?;
    reduce(
        &mut program,
        DType::FLOAT32,
        ScalarOp::Add,
        ReduceInit::Zero,
        logits_product,
        "sdv->sdv",
        "sv->sdv",
    )?;

    Ok(program)
}

/// One transformer layer's per-position outputs the caller appends into its
/// own key/value cache for the next call: `k_even`/`k_odd` are RoPE-rotated
/// already (the same halves this module's per-layer attention consumes
/// directly, so a later call never re-derives RoPE for a position it has
/// already seen), `v` is the un-rotated projected value. Not a library type
/// outside this module — three [`NodeId`]s a caller collects once per layer,
/// nothing more.
pub type CachedLayerRoots = (NodeId, NodeId, NodeId);

/// [`gqa_cached_forward_program_with_experts`]'s two named roots:
/// `logits` (the vocab-projection reduce, this program's terminal node) and
/// `hidden` (`normed_final` -- the LAST-norm activation `logits` is
/// projected FROM, one layer earlier in the graph). Before this type
/// existed, a caller that needed `hidden` (an embedding pooling the final
/// hidden state rather than decoding a token) had no way to reach it except
/// `NodeId(logits.0 - 3)` -- arithmetic over [`op::append`]'s id-is-index
/// invariant that silently breaks the moment a refactor inserts or removes
/// one node between `hidden` and `logits`. A plain two-field struct instead
/// of widening this builder's return arity again: every existing caller
/// that only wants `logits` destructures `ForwardRoots { logits, .. }` (one
/// pattern, no behavior change); `proxima-model-interop`'s
/// `LoadedModel::embed` is the one caller that reads `hidden` too.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ForwardRoots {
    pub logits: NodeId,
    pub hidden: NodeId,
}

/// [`gqa_single_range_cached_forward_program`]'s own return shape:
/// the lowered program, its `logits` root, one [`CachedLayerRoots`] per
/// layer, and ROW 326/328's [`DuplicateHeadPosition`] scratch output
/// (`Some` only when that position is not [`DuplicateHeadPosition::None`]
/// -- see the function's own doc).
pub(super) type SingleRangeForwardProgram =
    (Vec<Op>, NodeId, Vec<CachedLayerRoots>, Option<NodeId>);

/// [`gqa_cached_forward_program_with_experts_and_layer_taps`]'s own
/// return shape: the lowered program, its [`ForwardRoots`], one
/// [`CachedLayerRoots`] per layer, one residual [`NodeId`] per layer
/// (that function's own doc on what the fourth element is for), and one
/// [`MoeSite`] per MoE layer (empty on a dense checkpoint).
pub(super) type GqaRoutedForwardProgramWithLayerTaps = (
    Vec<Op>,
    ForwardRoots,
    Vec<CachedLayerRoots>,
    Vec<NodeId>,
    MoeSites,
);

/// Where, if anywhere, the ROW 326/328 diagnostic duplicate `output.weight`
/// reduce is emitted relative to the real head -- ROW 328 turns ROW 326's
/// original bool into this 3-way position to test whether the ~1.8ms head
/// cost follows a fixed slot in program order or the first GPU touch of the
/// `output.weight` range after 4 GB of other layer traffic has streamed
/// through the same no-copy mapping.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DuplicateHeadPosition {
    /// no scratch reduce -- every production checkpoint.
    #[default]
    None,
    /// scratch reduce reads `x`, the raw embedding lookup output, before
    /// layer 0 runs -- first dispatch of the token, `output.weight` is
    /// touched before any other per-layer weight this token.
    Before,
    /// scratch reduce reads `normed_final` immediately after the real
    /// head -- last dispatch of the token, ROW 326's original behavior.
    After,
}

/// `append_gated_attention_layer`'s own per-position cache roots --
/// [`CachedLayerRoots`]'s 4-wide counterpart, one extra [`NodeId`] for the
/// partial-rotary remainder [`CachedLayerRoots`] has no room for: `k_first`/
/// `k_second` are this checkpoint's split-half (NEOX/IMROPE-style) RoPE
/// halves of the rotated prefix (`k[..., :rotary_dim]`,
/// `modeling_qwen3_next.py:205-210`), `k_pass` is the untouched remainder
/// (`k[..., rotary_dim:]`, `modeling_qwen3_next.py:206`, concatenated back
/// in the oracle, never dropped), `v` the un-rotated projected value.
pub type DenseAttentionRoots = (NodeId, NodeId, NodeId, NodeId);

/// [`append_gqa_layer`]'s key/value-cached counterpart: `x` carries only
/// the `new` positions this call introduces (`s`, sized by symbol 0), and
/// attention blends two disjoint key/value sources instead of one —
/// `k_even_cache`/`k_odd_cache`/`v_cache` (already-rotated positions from
/// every earlier call, bound [`Op::Input`] sized by symbol 1) and this
/// call's own freshly projected/rotated `k_new`/`v_new` (`w`, same size as
/// `s`, computed in-graph). Two [`Op::Reduce`] blocks — one per source —
/// combine through online-softmax arithmetic (`Maximum` for the shared max,
/// `Add` for the shared normalizer) rather than a literal concatenation:
/// [`Reduce::out_map`] must stay a pure projection
/// (`shape::project_output_shape`'s own doc), so nothing upstream of a
/// reduce can splice two tensors into one axis. The masking-only-within-`s,w`
/// asymmetry is what makes this correct without a `cached_len` scalar: a
/// cached key is definitionally in the past of every new query, and
/// `is_future` (built once by [`causal_mask`], sized `[s,w]` since `w` and
/// `s` share symbol 0's extent) already forbids a new query attending a
/// later new key, so the cached block never needs masking at all.
///
/// Returns `(x_next, k_new_even, k_new_odd, v_new)` — `x_next` feeds the next
/// layer (or the final RMSNorm/LM head after the last one), and the other
/// three are this layer's [`CachedLayerRoots`] for the caller to append.
///
/// `qk_norm`, when `Some((q_norm_weight, k_norm_weight, inv_head_dim))`, runs
/// [`rmsnorm_per_head`] on `q`/`k_new` right after their projection and
/// strictly BEFORE RoPE -- Qwen3's own per-head QK-norm
/// (`Qwen3Attention.q_norm`/`.k_norm`, `modeling_qwen3.py`, applied to
/// `query_states`/`key_states` before `apply_rotary_pos_emb`). `None` skips
/// both calls entirely, leaving `q`/`k_new` exactly as
/// [`gqa_cached_forward_program`]'s own dense checkpoints have always
/// computed them -- this one flag is what lets a single layer builder serve
/// both architectures rather than forking a parallel copy for the two extra
/// ops Qwen3 needs.
///
/// `paired_gate_up_reduce`, when `true`, requires the caller to have passed
/// the SAME `NodeId` for both `w_gate` and `w_up` -- a single `[2,
/// feed_forward, embedding]` leaf (gate rows then up rows, one dispatch
/// binds it) rather than two separate `[embedding, feed_forward]` leaves.
/// `gate`/`up` are then read back out of ONE `Op::Reduce`'s `[s, feed_forward]`
/// output via the parity axis fixed at `0`/`1` (the constant-offset
/// axis-expression grammar `spec.rs`'s own module doc already carries,
/// `"s,0*s+K,g->sg"` -- a zero-coefficient term on an unrelated iteration
/// letter selects a compile-time-fixed operand axis without adding an
/// `IndexMap` variant). `false` reproduces today's two independent matvecs
/// byte-for-byte -- every op below this branch is unaffected by which side
/// ran. Default `false` at every production call site; flipping it removes
/// one `Op::Reduce` (and its own kernel dispatch) per layer at load-time
/// cost only when the checkpoint's `ffn_gate`/`ffn_up` tensors are not
/// byte-adjacent (`proxima-model-interop::bind::bind_matmul_weight_paired`).
///
/// `fused_qkv_reduce`, when `true`, requires `query_heads` (this is the ONE
/// extra scalar this branch needs that `paired_gate_up_reduce` did not: q's
/// row count differs from k's/v's under GQA, so the flat row axis cannot
/// be recovered from `group`/`head_dim` alone), `head_shape_ones`/
/// `kv_head_shape_ones` (`[query_heads, head_dim]`/`[kv_heads, head_dim]`
/// constants of `1.0`, this function's own doc on those two parameters
/// below), and the SAME `NodeId` passed for `wq`, `wk`, `wv` -- a single
/// `[query_heads + 2 * kv_heads, head_dim, embedding]`-flattened-to-`[rows,
/// embedding]` leaf (q rows, then k rows, then v rows) rather than three
/// separate `[embedding, heads, head_dim]` leaves.
///
/// The IR CANNOT split the fused reduce's one real `[s, rows]` axis back
/// into two independent virtual sub-axes (`h`/`d` for q, `u`/`d` for k/v)
/// from a single operand alone -- confirmed empirically
/// (`shape::infer`'s own `UnconstrainedDim`, not inferred): a compound
/// axis term like `"{head_dim}*h+d"` needs BOTH `h`'s and `d`'s extents
/// pinned by SOME operand's own real, uncompounded axis, and an
/// `Op::Elementwise`'s operand count is fixed to its `ScalarOp`'s arity
/// (`op::ScalarOp::arity`), so there is no room to add a pure
/// shape-providing operand to an already-binary op (`Multiply(gate,
/// weight)`) the way `paired_gate_up_reduce`'s zero-coefficient parity
/// trick could ride a term that was already a bare constant. This is why
/// `paired_gate_up_reduce` (identical row counts either side of its split)
/// could read `gate`/`up` back with ZERO extra dispatch, and this flag
/// (three DIFFERENT row counts under GQA, so no single shared axis exists
/// to split on) cannot: `q_raw`/`k_new_raw`/`v_new` each need their own
/// `ScalarOp::Multiply`-against-a-ones-shaped-constant extract (arity 2,
/// satisfying shape inference; the ones constant contributes only shape,
/// value `1.0`, so the extracted values are bit-identical to a direct
/// read) -- three small dispatches, not one, added back. Net per layer: 3
/// reduces removed, 1 fused reduce added, 3 small extracts added -- ONE
/// MORE dispatch, not fewer. This corrects this feature's own premise (a
/// bandwidth-only reading of ROW 336 predicted `-2`/layer); the measured
/// win, if any, is per-dispatch bandwidth on the one big reduce, not
/// dispatch count. Requires `qk_norm` be `None` -- QK-norm's
/// `rmsnorm_per_head` call needs `q_raw`/`k_new_raw` as their own
/// full-shape node regardless, which this branch already provides via the
/// same extract, but no call site in this crate combines the two flags
/// today and the combination is untested.
/// Where `append_gqa_cached_layer` reads `q`/`k_new`/`v_new` from --
/// [`Self::Split`] is today's three independent reduces; [`Self::Fused`]
/// carries the one shared flat-row reduce plus the byte offset `v_new`'s
/// rows start at within it (`fused_qkv_reduce`'s own doc on that function).
pub(super) enum QkvSource {
    Split,
    Fused {
        node: NodeId,
        v_offset: u32,
        head_dim: u32,
        kv_head_shape_ones: NodeId,
    },
}

/// The per-program nodes both cached attention bodies and the FFN read: the
/// norm constants, rope tables, masks and residual scale one program declares
/// once. `fused_qkv_shape` is `(head_shape_ones, kv_head_shape_ones,
/// query_heads)` when the fused q/k/v reduce is on. It lets the attention and
/// FFN bodies be called as separate steps.
#[derive(Debug, Clone, Copy)]
pub(super) struct CachedEmitContext {
    pub(super) inv_dim: NodeId,
    pub(super) eps: NodeId,
    pub(super) ones: NodeId,
    pub(super) inv_sqrt_head_dim: NodeId,
    pub(super) cos_new: NodeId,
    pub(super) sin_new: NodeId,
    pub(super) group_ones: NodeId,
    pub(super) is_future: NodeId,
    pub(super) cached_window_mask: Option<(NodeId, NodeId)>,
    pub(super) residual_scale: Option<NodeId>,
    pub(super) group: u32,
    pub(super) head_dim: u32,
    pub(super) fused_qkv_shape: Option<(NodeId, NodeId, u32)>,
}

#[allow(clippy::too_many_arguments)]
pub fn append_gqa_cached_layer(
    program: &mut Vec<Op>,
    x: NodeId,
    inv_dim: NodeId,
    eps: NodeId,
    ones: NodeId,
    inv_sqrt_head_dim: NodeId,
    cos_new: NodeId,
    sin_new: NodeId,
    group_ones: NodeId,
    head_shape_ones: NodeId,
    kv_head_shape_ones: NodeId,
    is_future: NodeId,
    group: u32,
    head_dim: u32,
    query_heads: u32,
    attn_norm_weight: NodeId,
    ffn_norm_weight: NodeId,
    wq: NodeId,
    wk: NodeId,
    wv: NodeId,
    wo: NodeId,
    w_gate: NodeId,
    w_up: NodeId,
    w_down: NodeId,
    k_even_cache: NodeId,
    k_odd_cache: NodeId,
    v_cache: NodeId,
    qk_norm: Option<(NodeId, NodeId, NodeId)>,
    q_bias: Option<NodeId>,
    k_bias: Option<NodeId>,
    v_bias: Option<NodeId>,
    paired_gate_up_reduce: bool,
    fused_qkv_reduce: bool,
    rope_pairing: RopePairing,
    cached_window_mask: Option<(NodeId, NodeId)>,
    residual_scale: Option<NodeId>,
) -> Result<(NodeId, CachedLayerRoots), TensorError> {
    let context = CachedEmitContext {
        inv_dim,
        eps,
        ones,
        inv_sqrt_head_dim,
        cos_new,
        sin_new,
        group_ones,
        is_future,
        cached_window_mask,
        residual_scale,
        group,
        head_dim,
        fused_qkv_shape: fused_qkv_reduce
            .then_some((head_shape_ones, kv_head_shape_ones, query_heads)),
    };
    let (residual1, roots) = append_gqa_cached_attention(
        program,
        &context,
        x,
        attn_norm_weight,
        (wq, wk, wv),
        wo,
        (k_even_cache, k_odd_cache, v_cache),
        qk_norm,
        (q_bias, k_bias, v_bias),
        rope_pairing,
    )?;
    let x_next = append_cached_dense_ffn(
        program,
        &context,
        residual1,
        ffn_norm_weight,
        w_gate,
        w_up,
        w_down,
        paired_gate_up_reduce,
    )?;

    Ok((x_next, roots))
}

/// The attention half of [`append_gqa_cached_layer`]: norm, q/k/v (split or
/// fused, with optional bias and QK-norm), RoPE, the two-range attention and
/// the output projection plus residual. Returns `(residual1, roots)`. Callable
/// apart from the FFN so a layer can pair this mixer with either FFN.
#[allow(clippy::too_many_arguments)]
pub(super) fn append_gqa_cached_attention(
    program: &mut Vec<Op>,
    context: &CachedEmitContext,
    x: NodeId,
    attn_norm_weight: NodeId,
    (wq, wk, wv): (NodeId, NodeId, NodeId),
    wo: NodeId,
    (k_even_cache, k_odd_cache, v_cache): (NodeId, NodeId, NodeId),
    qk_norm: Option<(NodeId, NodeId, NodeId)>,
    (q_bias, k_bias, v_bias): (Option<NodeId>, Option<NodeId>, Option<NodeId>),
    rope_pairing: RopePairing,
) -> Result<(NodeId, CachedLayerRoots), TensorError> {
    let CachedEmitContext {
        inv_dim,
        eps,
        inv_sqrt_head_dim,
        cos_new,
        sin_new,
        group_ones,
        is_future,
        cached_window_mask,
        residual_scale,
        group,
        head_dim,
        fused_qkv_shape,
        ..
    } = *context;
    let normed = rmsnorm(program, x, attn_norm_weight, inv_dim, eps)?;

    let (q_raw, k_new_raw, v_new_source): (NodeId, NodeId, QkvSource) = if let Some((
        head_shape_ones,
        kv_head_shape_ones,
        query_heads,
    )) = fused_qkv_shape
    {
        let kv_heads = query_heads / group;
        let qkv_product = elementwise(
            program,
            DType::FLOAT32,
            ScalarOp::Multiply,
            &[(normed, "si->spi"), (wq, "pi->spi")],
        )?;
        let qkv_reduced = reduce(
            program,
            DType::FLOAT32,
            ScalarOp::Add,
            ReduceInit::Zero,
            qkv_product,
            "spi->spi",
            "sp->spi",
        )?;
        let q_raw = elementwise(
            program,
            DType::FLOAT32,
            ScalarOp::Multiply,
            &[
                (
                    qkv_reduced,
                    alloc::format!("s,{head_dim}*h+d->shd").as_str(),
                ),
                (head_shape_ones, "hd->shd"),
            ],
        )?;
        let k_offset = query_heads * head_dim;
        let k_new_raw = elementwise(
            program,
            DType::FLOAT32,
            ScalarOp::Multiply,
            &[
                (
                    qkv_reduced,
                    alloc::format!("s,{head_dim}*u+d+{k_offset}->sud").as_str(),
                ),
                (kv_head_shape_ones, "ud->sud"),
            ],
        )?;
        (
            q_bias.map_or(Ok(q_raw), |bias| {
                elementwise(
                    program,
                    DType::FLOAT32,
                    ScalarOp::Add,
                    &[(q_raw, "shd->shd"), (bias, "hd->shd")],
                )
            })?,
            k_bias.map_or(Ok(k_new_raw), |bias| {
                elementwise(
                    program,
                    DType::FLOAT32,
                    ScalarOp::Add,
                    &[(k_new_raw, "sud->sud"), (bias, "ud->sud")],
                )
            })?,
            QkvSource::Fused {
                node: qkv_reduced,
                v_offset: (query_heads + kv_heads) * head_dim,
                head_dim,
                kv_head_shape_ones,
            },
        )
    } else {
        let q_product = elementwise(
            program,
            DType::FLOAT32,
            ScalarOp::Multiply,
            &[(normed, "si->shdi"), (wq, "ihd->shdi")],
        )?;
        let q_raw = reduce(
            program,
            DType::FLOAT32,
            ScalarOp::Add,
            ReduceInit::Zero,
            q_product,
            "shdi->shdi",
            "shd->shdi",
        )?;

        let k_new_product = elementwise(
            program,
            DType::FLOAT32,
            ScalarOp::Multiply,
            &[(normed, "si->sudi"), (wk, "iud->sudi")],
        )?;
        let k_new_raw = reduce(
            program,
            DType::FLOAT32,
            ScalarOp::Add,
            ReduceInit::Zero,
            k_new_product,
            "sudi->sudi",
            "sud->sudi",
        )?;
        (
            q_bias.map_or(Ok(q_raw), |bias| {
                elementwise(
                    program,
                    DType::FLOAT32,
                    ScalarOp::Add,
                    &[(q_raw, "shd->shd"), (bias, "hd->shd")],
                )
            })?,
            k_bias.map_or(Ok(k_new_raw), |bias| {
                elementwise(
                    program,
                    DType::FLOAT32,
                    ScalarOp::Add,
                    &[(k_new_raw, "sud->sud"), (bias, "ud->sud")],
                )
            })?,
            QkvSource::Split,
        )
    };

    let (q, k_new) = match qk_norm {
        Some((q_norm_weight, k_norm_weight, inv_head_dim)) => {
            let q = rmsnorm_per_head(program, q_raw, q_norm_weight, inv_head_dim, eps, "h")?;
            let k_new =
                rmsnorm_per_head(program, k_new_raw, k_norm_weight, inv_head_dim, eps, "u")?;
            (q, k_new)
        }
        None => (q_raw, k_new_raw),
    };

    let v_new = match v_new_source {
        QkvSource::Fused {
            node,
            v_offset,
            head_dim,
            kv_head_shape_ones,
        } => {
            let v_raw = elementwise(
                program,
                DType::FLOAT32,
                ScalarOp::Multiply,
                &[
                    (
                        node,
                        alloc::format!("s,{head_dim}*u+d+{v_offset}->sud").as_str(),
                    ),
                    (kv_head_shape_ones, "ud->sud"),
                ],
            )?;
            v_bias.map_or(Ok(v_raw), |bias| {
                elementwise(
                    program,
                    DType::FLOAT32,
                    ScalarOp::Add,
                    &[(v_raw, "sud->sud"), (bias, "ud->sud")],
                )
            })
        }
        QkvSource::Split => {
            let v_product = elementwise(
                program,
                DType::FLOAT32,
                ScalarOp::Multiply,
                &[(normed, "si->sudi"), (wv, "iud->sudi")],
            )?;
            let v_raw = reduce(
                program,
                DType::FLOAT32,
                ScalarOp::Add,
                ReduceInit::Zero,
                v_product,
                "sudi->sudi",
                "sud->sudi",
            )?;
            v_bias.map_or(Ok(v_raw), |bias| {
                elementwise(
                    program,
                    DType::FLOAT32,
                    ScalarOp::Add,
                    &[(v_raw, "sud->sud"), (bias, "ud->sud")],
                )
            })
        }
    };
    let v_new = v_new?;

    // The pairing is an architecture property, not a proxy for whether the
    // checkpoint carries QK-norm weights: a split-half checkpoint uses NEOX RoPE
    // without QK-norm, while interleaved-pairing checkpoints use the
    // converter's interleaved layout.
    // `q`/`k_new` are real, fully materialized `[s,h,d]`/`[s,u,d]` nodes
    // under BOTH `QkvSource` variants (the `Multiply`-by-shape-constant
    // extract above already re-materializes them under `Fused`), so every
    // op below reads them exactly as the split path always has -- zero
    // further changes needed downstream of this point.
    let (rotated_q_even, rotated_q_odd, rotated_k_new_even, rotated_k_new_odd) = match rope_pairing
    {
        RopePairing::SplitHalf { .. } => {
            let (rotated_q_first, rotated_q_second) =
                fused_rope_pair(program, q, 'h', cos_new, sin_new, rope_pairing)?;
            let (rotated_k_first, rotated_k_second) =
                fused_rope_pair(program, k_new, 'u', cos_new, sin_new, rope_pairing)?;

            (
                rotated_q_first,
                rotated_q_second,
                rotated_k_first,
                rotated_k_second,
            )
        }
        RopePairing::Interleaved => {
            let (rotated_q_even, rotated_q_odd) =
                fused_rope_pair(program, q, 'h', cos_new, sin_new, rope_pairing)?;
            let (rotated_k_new_even, rotated_k_new_odd) =
                fused_rope_pair(program, k_new, 'u', cos_new, sin_new, rope_pairing)?;

            (
                rotated_q_even,
                rotated_q_odd,
                rotated_k_new_even,
                rotated_k_new_odd,
            )
        }
    };

    let activation = program[rotated_q_even.0 as usize].dtype();
    let (attended, score_max_cached) = two_range_attention(
        program,
        activation,
        (rotated_q_even, rotated_q_odd),
        (rotated_k_new_even, rotated_k_new_odd),
        v_new,
        (k_even_cache, k_odd_cache),
        v_cache,
        inv_sqrt_head_dim,
        cached_window_mask,
        is_future,
        None,
        false,
        None,
        group,
        group_ones,
        PLANE_CACHE_READS,
        PLANE_NEW_READS,
    )?;

    #[cfg(feature = "instrument")]
    instrument::record_online_softmax_block_range(score_max_cached, attended);
    #[cfg(not(feature = "instrument"))]
    let _ = score_max_cached;

    let wo_product = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[(attended, "sugd->sugdo"), (wo, "ugdo->sugdo")],
    )?;
    let attn_out = reduce(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        ReduceInit::Zero,
        wo_product,
        "sugdo->sugdo",
        "so->sugdo",
    )?;

    let attn_out = scale_residual(program, attn_out, residual_scale)?;
    let residual1 = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        &[(attn_out, "sd->sd"), (x, "sd->sd")],
    )?;

    Ok((
        residual1,
        (rotated_k_new_even, rotated_k_new_odd, v_new),
    ))
}

/// The SwiGLU half of [`append_gqa_cached_layer`]: norm, gate/up (paired or
/// separate), silu, down, residual. Callable apart from the attention body
/// so a layer can pair either mixer with this FFN.
#[allow(clippy::too_many_arguments)]
pub(super) fn append_cached_dense_ffn(
    program: &mut Vec<Op>,
    context: &CachedEmitContext,
    residual1: NodeId,
    ffn_norm_weight: NodeId,
    w_gate: NodeId,
    w_up: NodeId,
    w_down: NodeId,
    paired_gate_up_reduce: bool,
) -> Result<NodeId, TensorError> {
    let CachedEmitContext {
        inv_dim,
        eps,
        ones,
        residual_scale,
        ..
    } = *context;
    let normed2 = rmsnorm(program, residual1, ffn_norm_weight, inv_dim, eps)?;

    // `paired_gate_up_reduce`: one `Op::Reduce` over `w_gate` (== `w_up`,
    // caller's contract, see this function's own doc) read as `[2,
    // feed_forward, embedding]` replaces the two independent matvecs below.
    // `out_map`'s letter order ("spg", not "sgp") is load-bearing, not
    // stylistic: `proxima_tensor::bind::correct_packed_matmul_layouts`
    // derives a packed weight's native stride per output axis from
    // `output_axes`' LISTED order (last-listed axis lands innermost, closest
    // to the reduced axis) -- "spg" places the broadcast `s` axis outermost
    // (its stride is discarded either way) and `g` innermost-of-features so
    // its native stride comes out `embedding` (one row), leaving `p`'s
    // native stride `feed_forward * embedding` (one whole gate/up half) --
    // exactly the real concatenated checkpoint's byte layout. `"sgp"` derives
    // the opposite (interleaved) stride pair and silently mis-reads the
    // buffer.
    let (gate, up, gate_map, up_map): (NodeId, NodeId, &str, &str) = if paired_gate_up_reduce {
        let paired_product = elementwise(
            program,
            DType::FLOAT32,
            ScalarOp::Multiply,
            &[(normed2, "sd->sdgp"), (w_gate, "pgd->sdgp")],
        )?;
        let paired_result = reduce(
            program,
            DType::FLOAT32,
            ScalarOp::Add,
            ReduceInit::Zero,
            paired_product,
            "sdgp->sdgp",
            "spg->sdgp",
        )?;
        (
            paired_result,
            paired_result,
            "s,0*s+0,g->sg",
            "s,0*s+1,g->sg",
        )
    } else {
        let gate_product = elementwise(
            program,
            DType::FLOAT32,
            ScalarOp::Multiply,
            &[(normed2, "sd->sdg"), (w_gate, "dg->sdg")],
        )?;
        let gate = reduce(
            program,
            DType::FLOAT32,
            ScalarOp::Add,
            ReduceInit::Zero,
            gate_product,
            "sdg->sdg",
            "sg->sdg",
        )?;
        let up_product = elementwise(
            program,
            DType::FLOAT32,
            ScalarOp::Multiply,
            &[(normed2, "sd->sdg"), (w_up, "dg->sdg")],
        )?;
        let up = reduce(
            program,
            DType::FLOAT32,
            ScalarOp::Add,
            ReduceInit::Zero,
            up_product,
            "sdg->sdg",
            "sg->sdg",
        )?;
        (gate, up, "sg->sg", "sg->sg")
    };

    let neg_gate = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Negate,
        &[(gate, gate_map)],
    )?;
    let exp_neg_gate = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Exponential,
        &[(neg_gate, "sg->sg")],
    )?;
    let one_plus_exp = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        &[(exp_neg_gate, "sg->sg"), (ones, "->sg")],
    )?;
    let sigmoid_gate = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Reciprocal,
        &[(one_plus_exp, "sg->sg")],
    )?;
    let silu_gate = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[(gate, gate_map), (sigmoid_gate, "sg->sg")],
    )?;
    let ffn_hidden = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[(silu_gate, "sg->sg"), (up, up_map)],
    )?;

    let down_product = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[(ffn_hidden, "sg->sgd"), (w_down, "gd->sgd")],
    )?;
    let ffn_out = reduce(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        ReduceInit::Zero,
        down_product,
        "sgd->sgd",
        "sd->sgd",
    )?;

    let ffn_out = scale_residual(program, ffn_out, residual_scale)?;
    let x_next = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        &[(ffn_out, "sd->sd"), (residual1, "sd->sd")],
    )?;

    Ok(x_next)
}

/// Hyper-connections replace a single residual stream with `hc` parallel
/// copies (`x`, shape `[tokens, hc, embedding]`, letters `s,h,i`) and mix
/// them down to one stream a token mixer or FFN can consume -- reference:
/// PR 27742 line 2705-2751, `build_hc_mix`. Built entirely from
/// [`elementwise`]/[`reduce`]/[`sigmoid`], the same primitives
/// every other builder in this module composes -- no new [`Op`] variant
/// (`flash-next-plan.md` §3's own "hyper-connections" row: "fully
/// expressible IN the existing `Op` vocabulary").
///
/// Steps, each named after its `build_hc_mix` counterpart:
/// 1. Grouped RMSNorm (reference line 2717-2722): `x` normalized over the
///    embedding axis `i` *per stream* `h`, then scaled by `w_norm`
///    (`[embedding, hc]` in the file's ggml order, one gamma per
///    `(stream, channel)` pair -- never a single shared-across-streams
///    gamma the way [`rmsnorm_per_head`]'s `gamma` is shared across heads).
/// 2. Fused low-rank gate and inject (reference line 2724-2748):
///    `xn` down-projected by `w_down_inject`
///    (`[hc*embedding, rank + inject_rows]`) to `[tokens, rank + inject_rows]`,
///    scaled by `1/hc` on the lo block, `silu`'d, up-projected (`w_up`,
///    `[rank, hc*embedding]`) back to `[tokens, hc, embedding]`, then
///    `sigmoid`'d into a gate multiplied against `xn`. The row block
///    `[rank, rank + inject_rows)` is the scatter weight
///    [`append_hyper_connection_combine`] consumes -- absent for the final
///    output mixer (`inject_rows == 0`, reference line 2860-2862: "there is
///    no output_norm: the final hyper-connection mixer carries it"), present
///    for every per-layer attn/ffn module (reference line 2816-2821,
///    2843-2848).
/// 3. Mean-collapse (reference line 2732-2743): the gated `[tokens, hc,
///    embedding]` stream summed over `h` and scaled by `1/hc`.
///
/// Every leaf is in the file's own layout, ggml order, ne0 first:
/// element `(k, n)` of a `[K, N]` tensor sits at `k + K*n`, the
/// convention the binder reads in `bind_direct`. A flat weight is
/// split into its logical axes by a ones donor before its contraction,
/// the routed engine's own reshape in
/// `hybrid_routed_forward`.
///
/// `inv_dim` is `1/embedding` (the RMSNorm mean, [`rmsnorm`]'s own
/// parameter); `inv_hc` is `1/hc`, reused for the low-rank gate's scale,
/// the mean-collapse scale, and the inject scale the caller's own
/// [`append_hyper_connection_combine`] finishes. `dtype` is the activation
/// format every op computes in.
///
/// Returns `(mixed, inject)`, `mixed` shaped `[tokens, embedding]`,
/// `inject` shaped `[tokens, inject_rows]` (`None` iff `inject_rows == 0`).
///
/// No `qwen4exp_forward_program` call site lands in this crate (that
/// assembly is model-specific and lives in its own consuming crate); this
/// builder is public so that crate can compose one. See
/// [`recurrent_interval_forward_program`] for this crate's own worked example of
/// wiring per-layer builders like this one into a full program.
#[allow(clippy::too_many_arguments)]
pub fn append_hyper_connection_mix(
    program: &mut Vec<Op>,
    x: NodeId,
    inv_dim: NodeId,
    eps: NodeId,
    inv_hc: NodeId,
    one: NodeId,
    w_norm: NodeId,
    w_down_inject: NodeId,
    w_up: NodeId,
    streams: u32,
    embedding: u32,
    rank: u32,
    inject_rows: u32,
    dtype: DType,
) -> Result<(NodeId, Option<NodeId>), TensorError> {
    // Keep the public builder's [embedding, streams] argument order.
    // Pointwise checkpoint leaves already have contiguous embedding lanes.
    let native = elementwise(program, dtype, ScalarOp::Identity, &[(w_norm, "ih->hi")])?;
    append_stream_major_mix(
        program,
        x,
        inv_dim,
        eps,
        inv_hc,
        one,
        native,
        w_down_inject,
        w_up,
        streams,
        embedding,
        rank,
        inject_rows,
        dtype,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn append_stream_major_mix(
    program: &mut Vec<Op>,
    x: NodeId,
    inv_dim: NodeId,
    eps: NodeId,
    inv_hc: NodeId,
    one: NodeId,
    w_norm: NodeId,
    w_down_inject: NodeId,
    w_up: NodeId,
    streams: u32,
    embedding: u32,
    rank: u32,
    inject_rows: u32,
    dtype: DType,
) -> Result<(NodeId, Option<NodeId>), TensorError> {
    let xn = hyper_connection_norm(program, x, inv_dim, eps, w_norm, dtype)?;
    let product = hyper_connection_down(program, xn, w_down_inject, streams, embedding, dtype)?;
    let fused = hyper_connection_stream_contract(program, product, dtype)?;
    let (lo, inject) = hyper_connection_split(program, fused, rank, inject_rows)?;
    let lo_silu = hyper_connection_scaled_silu(program, lo, inv_hc, one, dtype)?;
    let up = hyper_connection_up(program, lo_silu, w_up, streams, embedding, dtype)?;
    let gate = sigmoid(program, up, one, "shi->shi")?;
    let mixed = hyper_connection_mean(program, xn, gate, inv_hc, dtype)?;
    Ok((mixed, inject))
}

pub(super) fn hyper_connection_inverse_rms(
    program: &mut Vec<Op>,
    x: NodeId,
    inv_dim: NodeId,
    eps: NodeId,
    dtype: DType,
) -> Result<NodeId, TensorError> {
    let mean_square =
        mean_of_squares(program, x, inv_dim, "shi->shi", "sh->shi", "sh->sh", "->sh")?;
    let mean_square_eps = elementwise(
        program,
        dtype,
        ScalarOp::Add,
        &[(mean_square, "sh->sh"), (eps, "s->sh")],
    )?;
    let rms = elementwise(
        program,
        dtype,
        ScalarOp::SquareRoot,
        &[(mean_square_eps, "sh->sh")],
    )?;
    elementwise(program, dtype, ScalarOp::Reciprocal, &[(rms, "sh->sh")])
}

pub(super) fn hyper_connection_norm(
    program: &mut Vec<Op>,
    x: NodeId,
    inv_dim: NodeId,
    eps: NodeId,
    w_norm: NodeId,
    dtype: DType,
) -> Result<NodeId, TensorError> {
    let inv_rms = hyper_connection_inverse_rms(program, x, inv_dim, eps, dtype)?;
    let normed = elementwise(
        program,
        dtype,
        ScalarOp::Multiply,
        &[(x, "shi->shi"), (inv_rms, "sh->shi")],
    )?;
    elementwise(
        program,
        dtype,
        ScalarOp::Multiply,
        &[(normed, "shi->shi"), (w_norm, "hi->shi")],
    )
}

fn hyper_connection_stream_weight(
    program: &mut Vec<Op>,
    weight: NodeId,
    flat_map: &str,
    donor_map: &str,
    streams: u32,
    embedding: u32,
    dtype: DType,
) -> Result<NodeId, TensorError> {
    let ones = op::append(
        program,
        Op::Constant {
            dtype,
            shape: alloc::vec![Extent::Static(streams), Extent::Static(embedding)],
            value: 1.0,
        },
    );
    elementwise(
        program,
        dtype,
        ScalarOp::Multiply,
        &[(weight, flat_map), (ones, donor_map)],
    )
}

fn hyper_connection_down(
    program: &mut Vec<Op>,
    xn: NodeId,
    w_down_inject: NodeId,
    streams: u32,
    embedding: u32,
    dtype: DType,
) -> Result<NodeId, TensorError> {
    let down_map = alloc::format!("{embedding}*h+i,r->hir");
    let down = hyper_connection_stream_weight(
        program,
        w_down_inject,
        &down_map,
        "hi->hir",
        streams,
        embedding,
        dtype,
    )?;
    elementwise(
        program,
        dtype,
        ScalarOp::Multiply,
        &[(xn, "shi->shir"), (down, "hir->shir")],
    )
}

/// One flat contraction over the stream and embedding axes: the weight's row
/// index is `{embedding}*h+i`, so reducing `h` and `i` separately would leave
/// `h` an output axis the packed matmul cannot keep.
fn hyper_connection_stream_contract(
    program: &mut Vec<Op>,
    product: NodeId,
    dtype: DType,
) -> Result<NodeId, TensorError> {
    reduce(
        program,
        dtype,
        ScalarOp::Add,
        ReduceInit::Zero,
        product,
        "shir->shir",
        "sr->shir",
    )
}

fn hyper_connection_split(
    program: &mut Vec<Op>,
    fused: NodeId,
    rank: u32,
    inject_rows: u32,
) -> Result<(NodeId, Option<NodeId>), TensorError> {
    let columns = rank + inject_rows;
    let lo = channel_slice(program, fused, columns, 0, rank)?;
    let inject = if inject_rows == 0 {
        None
    } else {
        Some(channel_slice(program, fused, columns, rank, inject_rows)?)
    };
    Ok((lo, inject))
}

fn hyper_connection_scaled_silu(
    program: &mut Vec<Op>,
    lo: NodeId,
    inv_hc: NodeId,
    one: NodeId,
    dtype: DType,
) -> Result<NodeId, TensorError> {
    let scaled = elementwise(
        program,
        dtype,
        ScalarOp::Multiply,
        &[(lo, "sr->sr"), (inv_hc, "->sr")],
    )?;
    let gate = sigmoid(program, scaled, one, "sr->sr")?;
    elementwise(
        program,
        dtype,
        ScalarOp::Multiply,
        &[(scaled, "sr->sr"), (gate, "sr->sr")],
    )
}

fn hyper_connection_up(
    program: &mut Vec<Op>,
    lo_silu: NodeId,
    w_up: NodeId,
    streams: u32,
    embedding: u32,
    dtype: DType,
) -> Result<NodeId, TensorError> {
    let up_map = alloc::format!("r,{embedding}*h+i->rhi");
    let up = hyper_connection_stream_weight(
        program, w_up, &up_map, "hi->rhi", streams, embedding, dtype,
    )?;
    let product = elementwise(
        program,
        dtype,
        ScalarOp::Multiply,
        &[(lo_silu, "sr->srhi"), (up, "rhi->srhi")],
    )?;
    reduce(
        program,
        dtype,
        ScalarOp::Add,
        ReduceInit::Zero,
        product,
        "srhi->srhi",
        "shi->srhi",
    )
}

fn hyper_connection_mean(
    program: &mut Vec<Op>,
    xn: NodeId,
    gate: NodeId,
    inv_hc: NodeId,
    dtype: DType,
) -> Result<NodeId, TensorError> {
    let gated = elementwise(
        program,
        dtype,
        ScalarOp::Multiply,
        &[(xn, "shi->shi"), (gate, "shi->shi")],
    )?;
    let summed = reduce(
        program,
        dtype,
        ScalarOp::Add,
        ReduceInit::Zero,
        gated,
        "shi->shi",
        "si->shi",
    )?;
    elementwise(
        program,
        dtype,
        ScalarOp::Multiply,
        &[(summed, "si->si"), (inv_hc, "->si")],
    )
}

/// The residual side of a hyper-connection module -- reference: PR 27742
/// line 2753-2773, `build_hc_combine`: `2*sigmoid(inject/hc)` centres the
/// per-stream scatter weight on `1`, so a zero injection degenerates to a
/// plain residual add, then `block_out` (`[tokens, embedding]`) broadcasts
/// across every stream, scaled by that weight, and adds into `residual`
/// (`[tokens, hc, embedding]`). Pairs with
/// [`append_hyper_connection_mix`]'s inject return; the final output
/// mixer has no combine call (reference line 2860-2869: the mixed stream
/// feeds `output` directly).
///
/// Returns the updated `[tokens, hc, embedding]` residual.
///
/// Same rationale as [`append_hyper_connection_mix`]'s own doc: no
/// production call site in this crate, public so a foreign architecture
/// crate can compose one. See [`recurrent_interval_forward_program`] for this crate's
/// own worked example of a full per-layer builder chain.
#[allow(clippy::too_many_arguments)]
pub fn append_hyper_connection_combine(
    program: &mut Vec<Op>,
    residual: NodeId,
    block_out: NodeId,
    inject: NodeId,
    inv_hc: NodeId,
    one: NodeId,
    two: NodeId,
    dtype: DType,
) -> Result<NodeId, TensorError> {
    let weight = hyper_connection_combine_weight(program, inject, inv_hc, one, two, dtype)?;
    let broadcast_out = elementwise(
        program,
        dtype,
        ScalarOp::Multiply,
        &[(block_out, "si->shi"), (weight, "sh->shi")],
    )?;
    elementwise(
        program,
        dtype,
        ScalarOp::Add,
        &[(residual, "shi->shi"), (broadcast_out, "shi->shi")],
    )
}

fn hyper_connection_combine_weight(
    program: &mut Vec<Op>,
    inject: NodeId,
    inv_hc: NodeId,
    one: NodeId,
    two: NodeId,
    dtype: DType,
) -> Result<NodeId, TensorError> {
    let inject_scaled = elementwise(
        program,
        dtype,
        ScalarOp::Multiply,
        &[(inject, "sh->sh"), (inv_hc, "->sh")],
    )?;
    let inject_sigmoid = sigmoid(program, inject_scaled, one, "sh->sh")?;
    elementwise(
        program,
        dtype,
        ScalarOp::Multiply,
        &[(inject_sigmoid, "sh->sh"), (two, "->sh")],
    )
}

/// Lower a stream-major hyper-connection whose down and injection projections
/// are separate rank-three operands. Keep the two reduction axes explicit so
/// the result preserves the source program's summation order.
///
/// # Errors
/// Returns an error if the contraction maps cannot be represented.
#[allow(clippy::too_many_arguments)]
pub fn append_split_hyper_connection_mix(
    program: &mut Vec<Op>,
    x: NodeId,
    inv_dim: NodeId,
    eps: NodeId,
    inv_hc: NodeId,
    one: NodeId,
    w_norm: NodeId,
    w_down: NodeId,
    w_up: NodeId,
    w_inject: Option<NodeId>,
    dtype: DType,
) -> Result<(NodeId, Option<NodeId>), TensorError> {
    let inv = hyper_connection_inverse_rms(program, x, inv_dim, eps, dtype)?;
    let normalized = elementwise(
        program,
        dtype,
        ScalarOp::Multiply,
        &[(x, "shi->shi"), (inv, "sh->shi")],
    )?;
    let xn = elementwise(
        program,
        dtype,
        ScalarOp::Multiply,
        &[(normalized, "shi->shi"), (w_norm, "hi->shi")],
    )?;
    let project = |ops: &mut Vec<Op>, weight| {
        let product = elementwise(
            ops,
            dtype,
            ScalarOp::Multiply,
            &[(xn, "shi->shir"), (weight, "hir->shir")],
        )?;
        let per_stream = reduce(
            ops,
            dtype,
            ScalarOp::Add,
            ReduceInit::Zero,
            product,
            "shir->shir",
            "shr->shir",
        )?;
        reduce(
            ops,
            dtype,
            ScalarOp::Add,
            ReduceInit::Zero,
            per_stream,
            "shr->shr",
            "sr->shr",
        )
    };
    let down = project(program, w_down)?;
    let hidden = hyper_connection_scaled_silu(program, down, inv_hc, one, dtype)?;
    let product = elementwise(
        program,
        dtype,
        ScalarOp::Multiply,
        &[(hidden, "sr->srhi"), (w_up, "rhi->srhi")],
    )?;
    let up = reduce(
        program,
        dtype,
        ScalarOp::Add,
        ReduceInit::Zero,
        product,
        "srhi->srhi",
        "shi->srhi",
    )?;
    let gate = sigmoid(program, up, one, "shi->shi")?;
    let mixed = hyper_connection_mean(program, xn, gate, inv_hc, dtype)?;
    let inject = w_inject
        .map(|weight| project(program, weight))
        .transpose()?;
    Ok((mixed, inject))
}

#[test]
fn split_hyper_connection_preserves_stream_major_axes() {
    let mut ops = Vec::new();
    let dtype = proxima_numeric::NumericFormat::host_element().to_dtype().unwrap();
    let mut leaf = |name, shape: &[u32]| {
        input_leaf(
            &mut ops,
            dtype,
            shape.iter().copied().map(Extent::Static).collect(),
            name,
        )
    };
    let x = leaf("x", &[1, 2, 3]);
    let eps = leaf("eps", &[1]);
    let half = leaf("mix_scale", &[]);
    let one = leaf("one", &[]);
    let norm = leaf("norm", &[2, 3]);
    let down = leaf("down", &[2, 3, 1]);
    let up = leaf("up", &[1, 2, 3]);
    let inject = leaf("inject", &[2, 3, 2]);
    let dim = count_constant(&mut ops, 3);
    let (mixed, projection) = append_split_hyper_connection_mix(
        &mut ops,
        x,
        dim,
        eps,
        half,
        one,
        norm,
        down,
        up,
        Some(inject),
        dtype,
    )
    .unwrap();
    let projection = projection.unwrap();
    let values: &[(&str, &[proxima_numeric::decode::HostElement])] = &[
        ("x", &[1.; 6]),
        ("eps", &[0.]),
        ("mix_scale", &[0.5]),
        ("one", &[1.]),
        ("norm", &[1., 2., 3., 4., 5., 6.]),
        ("down", &[0.; 6]),
        ("up", &[0.; 6]),
        ("inject", &[1., 0., 1., 0., 1., 0., 0., 1., 0., 1., 0., 1.]),
    ];
    let result = crate::cpu::evaluate_named(&ops, &[], values, &[mixed, projection]).unwrap();
    assert_eq!(result.get(mixed).unwrap().0, &[1.25, 1.75, 2.25]);
    assert_eq!(result.get(projection).unwrap().0, &[6., 15.]);
}
