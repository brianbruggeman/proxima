use super::*;

/// The attention shape every layer of a hybrid schedule carries (a recurrent
/// layer holds one too, unread): the recurrent-hybrid engines lower one shape,
/// so every layer must agree with the first except for `kv_heads`, which the
/// routed engine reads per layer. The engines lower the gated attention variant
/// only, so a descriptor that does not set [`ModelDescriptor::gated_attention`]
/// is refused instead of lowered as something else.
fn hybrid_attention<'schedule>(
    descriptor: &'schedule ModelDescriptor,
    builder: &'static str,
) -> Result<&'schedule LayerAttentionConfig, TensorError> {
    let first = descriptor
        .layers
        .first()
        .ok_or(TensorError::UnsupportedInBuilder {
            builder,
            feature: "an empty schedule",
        })?;
    refuse_when(
        descriptor.layers.iter().any(|layer| {
            LayerAttentionConfig {
                kv_heads: first.attention.kv_heads,
                ..layer.attention.clone()
            } != first.attention
        }),
        builder,
        "layers that differ in anything but kv heads",
    )?;
    refuse_when(
        !descriptor.gated_attention,
        builder,
        "attention that is not gated",
    )?;
    refuse_when(
        !first.attention.qk_norm,
        builder,
        "attention without q/k norm",
    )?;
    Ok(&first.attention)
}

/// The rotating width of the attention shape: this engine rotates the
/// leading `2 * pairs` channels split-half and passes the rest through.
fn rotary_dim(attention: &LayerAttentionConfig, builder: &'static str) -> Result<u32, TensorError> {
    match attention.rope_pairing {
        RopePairing::SplitHalf { pairs } => Ok(pairs * 2),
        RopePairing::Interleaved => Err(TensorError::UnsupportedInBuilder {
            builder,
            feature: "interleaved rope over a partial rotary width",
        }),
    }
}

/// `layers[i].ffn` must be the plain SwiGLU the dense hybrid lowers: the
/// routed-gating fields a dense layer never reads are free, everything else
/// must be the [`LayerFfnConfig::exclusive`] default.
fn refuse_unless_plain_swiglu(
    layers: &[LayerSchedule],
    builder: &'static str,
) -> Result<(), TensorError> {
    let plain = LayerFfnConfig::exclusive();
    refuse_when(
        layers.iter().any(|layer| {
            LayerFfnConfig {
                routed_gating: plain.routed_gating,
                routed_expert_bias: plain.routed_expert_bias,
                ..layer.ffn
            } != plain
        }),
        builder,
        "an ffn other than plain silu swiglu",
    )
}

/// Gated-DeltaNet layers interleaved with gated dense attention over a dense
/// SwiGLU FFN, lowered from one [`ModelDescriptor`]: the layer kinds come from
/// `layers[i].kind`, the recurrence shape from the `ssm_*` fields, and the
/// attention shape from the first attention layer. This is the program
/// `recurrent_interval_forward_program_with_last_row` has always built, with the
/// `(layer + 1) % full_attention_interval` predicate replaced by the schedule.
pub(super) fn hybrid_dense_forward(
    descriptor: &ModelDescriptor,
) -> Result<ForwardProgram, TensorError> {
    const BUILDER: &str = "build_forward(hybrid dense)";
    refuse_when(
        descriptor.layers.len() != descriptor.block_count as usize,
        BUILDER,
        "a schedule whose length is not block_count",
    )?;
    refuse_when(
        descriptor
            .layers
            .iter()
            .any(|layer| layer.kind == LayerKind::ShortConv),
        BUILDER,
        "a short convolution layer",
    )?;
    refuse_when(descriptor.expert_count != 0, BUILDER, "routed experts")?;
    refuse_unless_plain_swiglu(&descriptor.layers, BUILDER)?;
    let attention = hybrid_attention(descriptor, BUILDER)?;
    refuse_when(
        descriptor
            .layers
            .iter()
            .any(|layer| layer.attention.kv_heads != attention.kv_heads),
        BUILDER,
        "layers that differ in kv heads",
    )?;
    refuse_when(
        descriptor.ssm_time_step_rank == 0
            || descriptor.ssm_group_count == 0
            || descriptor.ssm_conv_kernel == 0,
        BUILDER,
        "a recurrence shape with a zero extent",
    )?;

    let vocab = descriptor.vocab;
    let embedding = descriptor.embedding;
    let feed_forward = descriptor.feed_forward;
    let query_heads = descriptor.query_heads;
    let kv_heads = attention.kv_heads;
    let head_dim = rotary_dim(attention, BUILDER)?;
    let attn_head_dim = attention.head_dim;
    let score_multiplier = attention.score_scale.multiplier();
    let block_count = descriptor.block_count;
    let ssm_d_state = descriptor.ssm_state_size;
    let ssm_dt_rank = descriptor.ssm_time_step_rank;
    let ssm_n_group = descriptor.ssm_group_count;
    let ssm_d_inner = descriptor.ssm_inner_size;
    let ssm_d_conv = descriptor.ssm_conv_kernel;
    let rms_eps = descriptor.ssm_epsilon;
    let last_row_only = descriptor.last_row_only;

    let group = query_heads / kv_heads;
    let pairs = head_dim / 2;
    let ssm_group = ssm_dt_rank / ssm_n_group;
    let ssm_key_dim = ssm_d_state * ssm_n_group;

    let x_extent = match descriptor.prefill_width {
        Some(width) => Extent::Static(width),
        None => Extent::Symbolic(0),
    };

    let mut program = Vec::new();
    let fold = (descriptor.hadamard_block > 0).then(|| {
        HadamardFold::declare(
            &mut program,
            descriptor.hadamard_block,
            embedding,
            feed_forward,
            kv_heads,
            descriptor.hadamard_gdn_v_grouped,
            &[ssm_d_inner, query_heads * attn_head_dim],
        )
    });

    let ids = input_leaf(&mut program, TOKEN_IDS, alloc::vec![x_extent], "ids");
    let table = input_leaf(
        &mut program,
        DType::FLOAT32,
        alloc::vec![Extent::Static(vocab), Extent::Static(embedding)],
        "token_embd.weight",
    );
    let mut x = embedding_lookup(&mut program, table, ids);
    if let (Some(fold), true) = (fold.as_ref(), descriptor.hadamard_latent_embedding) {
        x = fold.restore_flat(&mut program, x, embedding)?;
    }

    let inv_dim = count_constant(&mut program, embedding);
    let eps = input_leaf(&mut program, DType::FLOAT32, alloc::vec![x_extent], "eps");
    let ones = scalar_constant(&mut program, 1.0);
    let one = ones;
    // `head_dim` here is `rope.dimension_count` -- this checkpoint's
    // PARTIAL-rotary width (`rotary_dim`), never the real per-head width.
    // Dense attention's own score scale is `attn_head_dim`-based
    // (`self.scaling = self.head_dim**-0.5` where `self.head_dim` is the
    // real width, `modeling_qwen3_next.py:262,264`), not
    // `rotary_dim`-based.
    let inv_sqrt_attn_head_dim = scalar_constant(&mut program, score_multiplier);
    let inv_attn_head_dim = count_constant(&mut program, attn_head_dim);
    let inv_sqrt_key_dim = scalar_constant(&mut program, 1.0 / libm::sqrtf(ssm_d_state as f32));
    let head_v_dim = ssm_d_inner / ssm_dt_rank;
    let inv_head_v_dim = count_constant(&mut program, head_v_dim);
    let cos_new = input_leaf(
        &mut program,
        DType::FLOAT32,
        alloc::vec![x_extent, Extent::Static(pairs)],
        "rope_cos",
    );
    let sin_new = input_leaf(
        &mut program,
        DType::FLOAT32,
        alloc::vec![x_extent, Extent::Static(pairs)],
        "rope_sin",
    );
    let group_ones = op::append(
        &mut program,
        Op::Constant {
            dtype: DType::FLOAT32,
            shape: alloc::vec![Extent::Static(kv_heads), Extent::Static(group)],
            value: 1.0,
        },
    );
    let head_eps = op::append(
        &mut program,
        Op::Constant {
            dtype: DType::FLOAT32,
            shape: alloc::vec![Extent::Static(ssm_n_group), Extent::Static(ssm_group)],
            value: rms_eps,
        },
    );
    let (is_future, _neg_infinity) = causal_mask(&mut program)?;
    // Same rank-0 leaf [`gqa_cached_forward_program_with_experts`] adds
    // right after its own `causal_mask` call, and for the same reason: named
    // "cached_len" so `bind::cached_attention_candidates`'s `find_named_input`
    // picks it up by NAME on the `Attention` arm's fused `CachedAttention`
    // op. The `DenseAttention` arm has no equivalent fusion, so this same
    // node is ALSO threaded directly into every
    // [`append_gated_attention_layer`] call below to mask its own
    // padded cached range (that function's own doc).
    let cached_len = input_leaf(&mut program, DType::FLOAT32, Vec::new(), "cached_len");

    let mut layer_roots: Vec<LayerCacheRoots> = Vec::with_capacity(block_count as usize);

    for layer in 0..block_count {
        let attn_norm_weight = input_leaf(
            &mut program,
            DType::FLOAT32,
            alloc::vec![Extent::Static(embedding)],
            &alloc::format!("blk.{layer}.attn_norm.weight"),
        );
        // Named `post_attention_norm.weight` on disk, not `ffn_norm.weight`
        // -- this checkpoint's own GGUF writer names this tensor
        // differently from every other architecture this crate binds
        // (`proxima_model_interop::recurrent_interval`'s own module doc, confirmed via
        // `strings` on the real file: no `blk.N.ffn_norm.weight` key
        // exists anywhere), on both layer kinds.
        let ffn_norm_weight = input_leaf(
            &mut program,
            DType::FLOAT32,
            alloc::vec![Extent::Static(embedding)],
            &alloc::format!("blk.{layer}.post_attention_norm.weight"),
        );

        let is_dense_attention = descriptor.layers[layer as usize].kind == LayerKind::Attention;

        let (x_next, roots) = if is_dense_attention {
            // real per-head width read off metadata (`attention.key_length`,
            // `attn_head_dim` param) rather than `embedding / query_heads`
            // -- the latter is not even an integer on the 27B checkpoint
            // (`5120 / 24 = 213.33`), confirmed wrong against the real file
            // by [`crate::recurrent_interval::recurrent_interval_architecture_from_metadata`]'s own
            // caller-side doc.
            let wq_flat = input_leaf(
                &mut program,
                DType::FLOAT32,
                alloc::vec![
                    Extent::Static(embedding),
                    Extent::Static(query_heads * attn_head_dim * 2)
                ],
                &alloc::format!("blk.{layer}.attn_q.weight"),
            );
            let attention_sink = descriptor.layers[layer as usize]
                .attention
                .attention_sinks
                .then(|| declare_attention_sink_leaf(&mut program, layer, query_heads));
            // A pure reshape (multiply by a broadcast-ones constant), the
            // same lossless-reshape donor trick `wk`/`wv` already use below
            // -- NEVER `per_head_channel_slice` on this packed leaf. That
            // per-head WEIGHT-level slice inserted a select-then-reduce
            // between `wq_flat` and the real contraction, which
            // `is_quantized_matmul_operand`/`run_reduce_quantized` (`cpu.rs`)
            // then misidentifies as the whole quantized matmul shape and
            // derives `rows`/`k` from the wrong axis pair -- `q`/`gate` now
            // split on the ACTIVATION side instead, inside
            // [`append_gated_attention_only_with_taps`], via
            // [`per_head_channel_range`].
            let qg_head_ones = op::append(
                &mut program,
                Op::Constant {
                    dtype: DType::FLOAT32,
                    shape: alloc::vec![
                        Extent::Static(query_heads),
                        Extent::Static(attn_head_dim * 2)
                    ],
                    value: 1.0,
                },
            );
            let wq_gate = elementwise(
                &mut program,
                DType::FLOAT32,
                ScalarOp::Multiply,
                &[
                    (
                        wq_flat,
                        alloc::format!("i,{}*h+c->ihc", attn_head_dim * 2).as_str(),
                    ),
                    (qg_head_ones, "hc->ihc"),
                ],
            )?;
            let wk_flat = input_leaf(
                &mut program,
                DType::FLOAT32,
                alloc::vec![
                    Extent::Static(embedding),
                    Extent::Static(kv_heads * attn_head_dim)
                ],
                &alloc::format!("blk.{layer}.attn_k.weight"),
            );
            // `k` carries no gate and no partial-rotary truncation at the
            // weight level (the split into rotated/pass halves happens on
            // the ACTIVATION inside [`append_gated_attention_layer`]
            // now that `q_norm`/`k_norm` need the full width first) -- the
            // same lossless-reshape donor trick `v`/`o` already use below.
            let k_head_ones = op::append(
                &mut program,
                Op::Constant {
                    dtype: DType::FLOAT32,
                    shape: alloc::vec![Extent::Static(kv_heads), Extent::Static(attn_head_dim)],
                    value: 1.0,
                },
            );
            let wk = elementwise(
                &mut program,
                DType::FLOAT32,
                ScalarOp::Multiply,
                &[
                    (
                        wk_flat,
                        alloc::format!("i,{attn_head_dim}*u+d->iud").as_str(),
                    ),
                    (k_head_ones, "ud->iud"),
                ],
            )?;
            let v_head_ones = op::append(
                &mut program,
                Op::Constant {
                    dtype: DType::FLOAT32,
                    shape: alloc::vec![Extent::Static(kv_heads), Extent::Static(attn_head_dim)],
                    value: 1.0,
                },
            );
            let o_head_ones = op::append(
                &mut program,
                Op::Constant {
                    dtype: DType::FLOAT32,
                    shape: alloc::vec![
                        Extent::Static(kv_heads),
                        Extent::Static(group),
                        Extent::Static(attn_head_dim)
                    ],
                    value: 1.0,
                },
            );
            let wv_flat = input_leaf(
                &mut program,
                DType::FLOAT32,
                alloc::vec![
                    Extent::Static(embedding),
                    Extent::Static(kv_heads * attn_head_dim)
                ],
                &alloc::format!("blk.{layer}.attn_v.weight"),
            );
            let wv = elementwise(
                &mut program,
                DType::FLOAT32,
                ScalarOp::Multiply,
                &[
                    (
                        wv_flat,
                        alloc::format!("i,{attn_head_dim}*u+d->iud").as_str(),
                    ),
                    (v_head_ones, "ud->iud"),
                ],
            )?;
            let wo_flat = input_leaf(
                &mut program,
                DType::FLOAT32,
                alloc::vec![
                    Extent::Static(query_heads * attn_head_dim),
                    Extent::Static(embedding)
                ],
                &alloc::format!("blk.{layer}.attn_output.weight"),
            );
            let wo = elementwise(
                &mut program,
                DType::FLOAT32,
                ScalarOp::Multiply,
                &[
                    (
                        wo_flat,
                        alloc::format!("{}*u+{attn_head_dim}*g+d,e->ugde", attn_head_dim * group)
                            .as_str(),
                    ),
                    (o_head_ones, "ugd->ugde"),
                ],
            )?;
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
            let q_norm_weight = input_leaf(
                &mut program,
                DType::FLOAT32,
                alloc::vec![Extent::Static(attn_head_dim)],
                &alloc::format!("blk.{layer}.attn_q_norm.weight"),
            );
            let k_norm_weight = input_leaf(
                &mut program,
                DType::FLOAT32,
                alloc::vec![Extent::Static(attn_head_dim)],
                &alloc::format!("blk.{layer}.attn_k_norm.weight"),
            );
            let pass_dim = attn_head_dim - head_dim;
            let k_first_cache = input_leaf(
                &mut program,
                DType::FLOAT32,
                alloc::vec![
                    Extent::Symbolic(1),
                    Extent::Static(kv_heads),
                    Extent::Static(pairs)
                ],
                &alloc::format!("kv_cache.{layer}.k_first"),
            );
            let k_second_cache = input_leaf(
                &mut program,
                DType::FLOAT32,
                alloc::vec![
                    Extent::Symbolic(1),
                    Extent::Static(kv_heads),
                    Extent::Static(pairs)
                ],
                &alloc::format!("kv_cache.{layer}.k_second"),
            );
            let k_pass_cache = input_leaf(
                &mut program,
                DType::FLOAT32,
                alloc::vec![
                    Extent::Symbolic(1),
                    Extent::Static(kv_heads),
                    Extent::Static(pass_dim)
                ],
                &alloc::format!("kv_cache.{layer}.k_pass"),
            );
            let v_cache = input_leaf(
                &mut program,
                DType::FLOAT32,
                alloc::vec![
                    Extent::Symbolic(1),
                    Extent::Static(kv_heads),
                    Extent::Static(attn_head_dim)
                ],
                &alloc::format!("kv_cache.{layer}.v"),
            );

            let (x_next, dense_attention_roots) = append_gated_attention_layer(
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
                group,
                attention_sink,
                head_dim,
                attn_head_dim,
                attn_norm_weight,
                ffn_norm_weight,
                q_norm_weight,
                k_norm_weight,
                if fold.is_some() { wq_flat } else { wq_gate },
                if fold.is_some() { wk_flat } else { wk },
                if fold.is_some() { wv_flat } else { wv },
                if fold.is_some() { wo_flat } else { wo },
                w_gate,
                w_up,
                w_down,
                k_first_cache,
                k_second_cache,
                k_pass_cache,
                v_cache,
                fold.as_ref(),
            )?;
            (
                x_next,
                LayerCacheRoots::DenseAttention(dense_attention_roots),
            )
        } else {
            let qkv_dim = 2 * ssm_key_dim + ssm_d_inner;
            let wqkv = input_leaf(
                &mut program,
                DType::FLOAT32,
                alloc::vec![Extent::Static(embedding), Extent::Static(qkv_dim)],
                &alloc::format!("blk.{layer}.ssm_in.weight"),
            );
            let wqkv_gate = input_leaf(
                &mut program,
                DType::FLOAT32,
                alloc::vec![Extent::Static(embedding), Extent::Static(ssm_d_inner)],
                &alloc::format!("blk.{layer}.ssm_gate.weight"),
            );
            let conv_weight = input_leaf(
                &mut program,
                DType::FLOAT32,
                alloc::vec![Extent::Static(qkv_dim), Extent::Static(ssm_d_conv)],
                &alloc::format!("blk.{layer}.ssm_conv1d.weight"),
            );
            let conv_history_in = input_leaf(
                &mut program,
                DType::FLOAT32,
                alloc::vec![Extent::Static(ssm_d_conv - 1), Extent::Static(qkv_dim)],
                &alloc::format!("ssm_cache.{layer}.conv_history"),
            );
            let ssm_beta = input_leaf(
                &mut program,
                DType::FLOAT32,
                alloc::vec![Extent::Static(embedding), Extent::Static(ssm_dt_rank)],
                &alloc::format!("blk.{layer}.ssm_beta.weight"),
            );
            let ssm_alpha = input_leaf(
                &mut program,
                DType::FLOAT32,
                alloc::vec![Extent::Static(embedding), Extent::Static(ssm_dt_rank)],
                &alloc::format!("blk.{layer}.ssm_alpha.weight"),
            );
            let ssm_dt_bias = input_leaf(
                &mut program,
                DType::FLOAT32,
                alloc::vec![Extent::Static(ssm_dt_rank)],
                &alloc::format!("blk.{layer}.ssm_dt.bias"),
            );
            let ssm_a = input_leaf(
                &mut program,
                DType::FLOAT32,
                alloc::vec![Extent::Static(ssm_dt_rank)],
                &alloc::format!("blk.{layer}.ssm_a"),
            );
            let ssm_norm_weight = input_leaf(
                &mut program,
                DType::FLOAT32,
                alloc::vec![Extent::Static(head_v_dim)],
                &alloc::format!("blk.{layer}.ssm_norm.weight"),
            );
            let ssm_out = input_leaf(
                &mut program,
                DType::FLOAT32,
                alloc::vec![Extent::Static(ssm_d_inner), Extent::Static(embedding)],
                &alloc::format!("blk.{layer}.ssm_out.weight"),
            );
            let state_in = input_leaf(
                &mut program,
                DType::FLOAT32,
                alloc::vec![
                    Extent::Static(ssm_d_state),
                    Extent::Static(head_v_dim),
                    Extent::Static(ssm_n_group),
                    Extent::Static(ssm_group)
                ],
                &alloc::format!("ssm_cache.{layer}.state"),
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
                ssm_key_dim,
                ssm_d_inner,
                ssm_n_group,
                ssm_group,
                ssm_d_conv,
                descriptor.recurrent_output_gate,
                descriptor.v_head_reordered,
                descriptor.ssm_out_head_major,
                fold.as_ref(),
                descriptor.prefill_width,
            )?;

            // Unlike `append_gqa_cached_layer` (bundles FFN internally),
            // `append_delta_net_mixer` is mixer-plus-residual only -- the
            // same scope `append_short_conv_mixer` has -- so the SSM branch
            // runs its own dense FFN pass here, matching
            // `gqa_cached_forward_program_with_experts`'s own
            // `expert_count == 0` FFN math exactly (Qwen3.5 never routes FFN
            // through experts, llama.cpp's hybrid-model source, line 471).
            let normed2 = rmsnorm(&mut program, mixer_out, ffn_norm_weight, inv_dim, eps)?;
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
            let (gate, up) = match fold.as_ref() {
                Some(fold) => {
                    let rotated = fold.rotate_flat(&mut program, normed2, fold.embedding(), "s")?;
                    (
                        fold.project_folded(&mut program, rotated, w_gate, "s", "g")?,
                        fold.project_folded(&mut program, rotated, w_up, "s", "g")?,
                    )
                }
                None => {
                    let gate_product = elementwise(
                        &mut program,
                        DType::FLOAT32,
                        ScalarOp::Multiply,
                        &[(normed2, "sd->sdg"), (w_gate, "dg->sdg")],
                    )?;
                    let gate = reduce(
                        &mut program,
                        DType::FLOAT32,
                        ScalarOp::Add,
                        ReduceInit::Zero,
                        gate_product,
                        "sdg->sdg",
                        "sg->sdg",
                    )?;
                    let up_product = elementwise(
                        &mut program,
                        DType::FLOAT32,
                        ScalarOp::Multiply,
                        &[(normed2, "sd->sdg"), (w_up, "dg->sdg")],
                    )?;
                    let up = reduce(
                        &mut program,
                        DType::FLOAT32,
                        ScalarOp::Add,
                        ReduceInit::Zero,
                        up_product,
                        "sdg->sdg",
                        "sg->sdg",
                    )?;
                    (gate, up)
                }
            };
            let silu_gate = silu(&mut program, gate, one, "sg->sg")?;
            let ffn_hidden = elementwise(
                &mut program,
                DType::FLOAT32,
                ScalarOp::Multiply,
                &[(silu_gate, "sg->sg"), (up, "sg->sg")],
            )?;
            let ffn_out = match fold.as_ref() {
                Some(fold) => {
                    let rotated =
                        fold.rotate_flat(&mut program, ffn_hidden, fold.feed_forward(), "s")?;
                    fold.project_folded(&mut program, rotated, w_down, "s", "d")?
                }
                None => {
                    let down_product = elementwise(
                        &mut program,
                        DType::FLOAT32,
                        ScalarOp::Multiply,
                        &[(ffn_hidden, "sg->sgd"), (w_down, "gd->sgd")],
                    )?;
                    reduce(
                        &mut program,
                        DType::FLOAT32,
                        ScalarOp::Add,
                        ReduceInit::Zero,
                        down_product,
                        "sgd->sgd",
                        "sd->sgd",
                    )?
                }
            };
            let x_after_ffn = elementwise(
                &mut program,
                DType::FLOAT32,
                ScalarOp::Add,
                &[(ffn_out, "sd->sd"), (mixer_out, "sd->sd")],
            )?;

            (
                x_after_ffn,
                LayerCacheRoots::Ssm {
                    qkv_mixed: taps.qkv_mixed,
                    state_out: taps.state_out,
                    per_position_state_out: taps.per_position_state_out,
                    stage_conv_input: None,
                },
            )
        };

        x = x_next;
        layer_roots.push(roots);
    }

    let output_norm_weight = input_leaf(
        &mut program,
        DType::FLOAT32,
        alloc::vec![Extent::Static(embedding)],
        "output_norm.weight",
    );
    let normed_final = rmsnorm(&mut program, x, output_norm_weight, inv_dim, eps)?;

    let normed_last = gather_last_row(&mut program, normed_final, last_row_only);
    let lm_head = input_leaf(
        &mut program,
        DType::FLOAT32,
        alloc::vec![Extent::Static(embedding), Extent::Static(vocab)],
        "output.weight",
    );
    let logits = match fold.as_ref() {
        Some(fold) => {
            let rotated = fold.rotate_flat(&mut program, normed_last, fold.embedding(), "s")?;
            fold.project_folded(&mut program, rotated, lm_head, "s", "v")?
        }
        None => {
            let logits_product = elementwise(
                &mut program,
                DType::FLOAT32,
                ScalarOp::Multiply,
                &[(normed_last, "sd->sdv"), (lm_head, "dv->sdv")],
            )?;
            reduce(
                &mut program,
                DType::FLOAT32,
                ScalarOp::Add,
                ReduceInit::Zero,
                logits_product,
                "sdv->sdv",
                "sv->sdv",
            )?
        }
    };

    Ok(ForwardProgram {
        program,
        logits,
        layer_roots,
        moe_sites: MoeSites::default(),
        layer_residuals: Vec::new(),
        hidden: None,
        duplicate_head_roots: Vec::new(),
        layer_diagnostics: Vec::new(),
        readouts: None,
    })
}

/// Composes [`elementwise`]/[`reduce`] for the two dense matvecs,
/// `append_activation`/`sigmoid` for the two activations -- every op here is
/// one of proxima's own public `spec` builders (this module's own doc names the
/// primitives), never a new one. `activation` is the layer's own, so a gated
/// checkpoint whose shared expert is not SiLU lowers the same shape as an
/// ungated one; every caller in tree is SiLU, which reproduces the previous
/// node-for-node output.
///
/// # Errors
///
/// [`TensorError`] if any composed op fails to lower (a shape mismatch
/// between `x` and the four weight tensors).
#[allow(clippy::too_many_arguments)]
pub fn append_sigmoid_gated_shared_expert(
    program: &mut Vec<Op>,
    x: NodeId,
    gate_inp_shexp: NodeId,
    gate_shexp: NodeId,
    up_shexp: NodeId,
    down_shexp: NodeId,
    one: NodeId,
    activation: Activation,
) -> Result<NodeId, TensorError> {
    let gate_product = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[(x, "sd->sdf"), (gate_shexp, "df->sdf")],
    )?;
    let gate_proj = reduce(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        ReduceInit::Zero,
        gate_product,
        "sdf->sdf",
        "sf->sdf",
    )?;
    let gate_activated = append_activation(program, gate_proj, one, activation, "sf")?;

    let up_product = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[(x, "sd->sdf"), (up_shexp, "df->sdf")],
    )?;
    let up_proj = reduce(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        ReduceInit::Zero,
        up_product,
        "sdf->sdf",
        "sf->sdf",
    )?;

    let hidden = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[(gate_activated, "sf->sf"), (up_proj, "sf->sf")],
    )?;

    let down_product = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[(hidden, "sf->sfd"), (down_shexp, "fd->sfd")],
    )?;
    let ffn_shexp = reduce(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        ReduceInit::Zero,
        down_product,
        "sfd->sfd",
        "sd->sfd",
    )?;

    let gate_logit_product = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[(x, "sd->sd"), (gate_inp_shexp, "d->sd")],
    )?;
    let gate_logit = reduce(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        ReduceInit::Zero,
        gate_logit_product,
        "sd->sd",
        "s->sd",
    )?;
    let shared_gate = sigmoid(program, gate_logit, one, "s->s")?;

    elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[(ffn_shexp, "sd->sd"), (shared_gate, "s->sd")],
    )
}

fn append_shared_expert_router(
    program: &mut Vec<Op>,
    mixer_out: NodeId,
    norm_weight: Option<NodeId>,
    inv_dim: NodeId,
    eps: NodeId,
    gate_inp: NodeId,
) -> Result<(NodeId, NodeId), TensorError> {
    let normed = match norm_weight {
        Some(weight) => rmsnorm(program, mixer_out, weight, inv_dim, eps)?,
        None => mixer_out,
    };
    let gate_product = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[(normed, "sd->sde"), (gate_inp, "de->sde")],
    )?;
    let router_logits = reduce(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        ReduceInit::Zero,
        gate_product,
        "sde->sde",
        "se->sde",
    )?;
    Ok((normed, router_logits))
}

/// Runs `mixer_out` through the optional post-attention norm, the routed
/// [`append_moe_ffn`] plus the shared expert, and returns that FFN output
/// before the residual add -- the caller adds it back onto `mixer_out` (the
/// pre-FFN residual stream) itself, so a hyper-connection layer can combine
/// the block output its own way. The one FFN sub-block shape every
/// `recurrent-routed` layer shares, dense-attention or GDN alike.
/// `gate_inp_shexp` is `Some` for a checkpoint whose directory carries
/// `blk.{layer}.ffn_gate_inp_shexp.weight` ([`append_sigmoid_gated_shared_expert`])
/// and `None` for one whose shared expert is added unscaled
/// ([`append_swiglu_ffn`], the captured sliding-pattern checkpoint's shape).
#[allow(clippy::too_many_arguments)]
pub(super) fn append_shared_expert_moe_ffn(
    program: &mut Vec<Op>,
    layer: u32,
    mixer_out: NodeId,
    norm_weight: Option<NodeId>,
    inv_dim: NodeId,
    eps: NodeId,
    one: NodeId,
    gate_inp: NodeId,
    expert_w_gate: NodeId,
    expert_w_up: NodeId,
    expert_w_down: NodeId,
    expert_count: u32,
    expert_used_count: u32,
    gate_inp_shexp: Option<NodeId>,
    gate_shexp: NodeId,
    up_shexp: NodeId,
    down_shexp: NodeId,
    shared_activation: Activation,
    rotation: u32,
    shared_basis: bool,
) -> Result<(NodeId, MoeSite, NodeId, NodeId, NodeId, NodeId), TensorError> {
    // `append_moe_ffn`'s own leading two ops, shared with the batched GDN
    // prefill route so both paths select experts from the same algebra.
    let (normed, router_logits) =
        append_shared_expert_router(program, mixer_out, norm_weight, inv_dim, eps, gate_inp)?;

    let moe_spec = MoeFfnSpec {
        router: MoeRouter::Logits(router_logits),
        expert_w_gate,
        expert_w_up,
        expert_w_down,
        expert_count,
        expert_used_count,
        ones: one,
        gating: ExpertGatingFunc::Softmax,
        expert_bias: None,
        expert_scale: None,
        activation: Activation::Silu,
        strategy: if rotation == 0 {
            MoeProjectionStrategy::production()
        } else {
            MoeProjectionStrategy::Folded { block: rotation, shared_basis }
        },
    };
    let (routed_out, moe_site) = append_moe_ffn(program, layer, normed, &moe_spec)?;
    let shared_out = match gate_inp_shexp {
        Some(gate_inp_shexp) => append_sigmoid_gated_shared_expert(
            program,
            normed,
            gate_inp_shexp,
            gate_shexp,
            up_shexp,
            down_shexp,
            one,
            shared_activation,
        )?,
        // no gate tensor in the checkpoint: the shared expert's output is added
        // unscaled, so the gate leaf must never be declared
        None => append_swiglu_ffn(
            program,
            normed,
            gate_shexp,
            up_shexp,
            down_shexp,
            one,
            shared_activation,
        )?,
    };

    let ffn_out = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        &[(routed_out, "sd->sd"), (shared_out, "sd->sd")],
    )?;
    Ok((
        ffn_out,
        moe_site,
        normed,
        router_logits,
        routed_out,
        shared_out,
    ))
}

/// One layer's own diagnostic [`NodeId`]s -- production-neutral: every field
/// is a root the forward program already computes for its normal decode
/// work, just named and returned so a test can request them from
/// `proxima_model_interop::LoadedModel::forward_node_values` without
/// hand-counting `Op::Input`s the way earlier bisection tests in this crate
/// did. `ssm_taps` is `Some` only for [`LayerKind::Gdn`] layers,
/// `dense_attention_taps` only for [`LayerKind::Attention`] layers
/// -- exactly one of the two is `Some` for any given layer.
///
/// `mixer_output` is the mixer's own PRE-residual result (`taps.ssm_out_result`
/// for a GDN layer, `taps.o_proj_out` for a dense-attention layer --
/// [`DenseAttentionTaps::o_proj_out`], the
/// `o_proj` reduce before its own residual add); `post_mixer_residual` is
/// that result added back onto this layer's `block_input` (what the mixer
/// builders themselves call `mixer_out`/`x_next`/`residual1`).
#[derive(Debug, Clone)]
#[cfg_attr(feature = "config", derive(serde::Serialize, serde::Deserialize))]
pub struct MoeLayerDiagnostics {
    pub block_input: NodeId,
    pub ssm_taps: Option<SsmMixerTaps>,
    pub dense_attention_taps: Option<DenseAttentionTaps>,
    pub mixer_output: NodeId,
    pub post_mixer_residual: NodeId,
    pub post_attention_norm_output: NodeId,
    pub router_logits: NodeId,
    pub routed_output: NodeId,
    pub shared_output: NodeId,
    /// Unmixed output, including every stream required by a prediction layer.
    pub stream_residual: NodeId,
    pub block_output: NodeId,
}

/// One recurrent projection leaf, `blk.{layer}.{name}.weight` of shape
/// `[embedding, width]`.
fn gdn_projection_leaf(
    program: &mut Vec<Op>,
    layer: u32,
    embedding: u32,
    name: &str,
    width: u32,
) -> NodeId {
    input_leaf(
        program,
        DType::FLOAT32,
        alloc::vec![Extent::Static(embedding), Extent::Static(width)],
        &alloc::format!("blk.{layer}.{name}.weight"),
    )
}

/// The causal-convolution leaves: the `[qkv, kernel]` weight and the
/// `[kernel - 1, qkv]` history the cache carries.
fn gdn_conv_leaves(
    program: &mut Vec<Op>,
    layer: u32,
    qkv_dim: u32,
    kernel: u32,
) -> (NodeId, NodeId) {
    let weight = input_leaf(
        program,
        DType::FLOAT32,
        alloc::vec![Extent::Static(qkv_dim), Extent::Static(kernel)],
        &alloc::format!("blk.{layer}.ssm_conv1d.weight"),
    );
    let history = input_leaf(
        program,
        DType::FLOAT32,
        alloc::vec![
            Extent::Static(kernel.saturating_sub(1)),
            Extent::Static(qkv_dim),
        ],
        &alloc::format!("ssm_cache.{layer}.conv_history"),
    );
    (weight, history)
}

/// The two fused leaves a checkpoint stores per recurrent layer: q/k/v then the
/// output gate, and beta then alpha.
fn gdn_fused_projection_leaves(
    program: &mut Vec<Op>,
    layer: u32,
    embedding: u32,
    qkv_dim: u32,
    ssm_inner_size: u32,
    ssm_time_step_rank: u32,
) -> GdnInputProjections {
    let leaf = |program: &mut Vec<Op>, name: &str, width: u32| {
        gdn_projection_leaf(program, layer, embedding, name, width)
    };
    GdnInputProjections::Fused {
        qkv_gate: leaf(program, "attn_qkv_gate", qkv_dim + ssm_inner_size),
        beta_alpha: leaf(program, "ssm_beta_alpha", 2 * ssm_time_step_rank),
    }
}

/// The stream geometry and scalar constants one hyper-connection schedule
/// threads through the routed engine.
struct HyperConnectionGeometry {
    streams: u32,
    rank: u32,
    embedding: u32,
    inv_dim: NodeId,
    eps: NodeId,
    inv_hc: NodeId,
    one: NodeId,
    two: NodeId,
    dtype: DType,
}

/// Broadcasts the embedding into `streams` identical residual copies: one
/// elementwise against a ones constant over the new stream axis.
fn hyper_connection_entry(
    program: &mut Vec<Op>,
    x: NodeId,
    streams: u32,
    dtype: DType,
) -> Result<NodeId, TensorError> {
    let ones = op::append(
        program,
        Op::Constant {
            dtype,
            shape: alloc::vec![Extent::Static(streams)],
            value: 1.0,
        },
    );
    elementwise(
        program,
        dtype,
        ScalarOp::Multiply,
        &[(x, "si->shi"), (ones, "h->shi")],
    )
}

/// The three hyper-connection weights of one module, at the checkpoint's
/// ggml extents: the grouped norm, the fused down/inject and the up.
fn hyper_connection_weight_leaves(
    program: &mut Vec<Op>,
    names: (&str, &str, &str),
    geometry: &HyperConnectionGeometry,
    inject_rows: u32,
) -> (NodeId, NodeId, NodeId) {
    let embedding = geometry.embedding;
    let streams = geometry.streams;
    let norm = input_leaf(
        program,
        geometry.dtype,
        alloc::vec![Extent::Static(streams), Extent::Static(embedding)],
        names.0,
    );
    let down = input_leaf(
        program,
        geometry.dtype,
        alloc::vec![
            Extent::Static(streams * embedding),
            Extent::Static(geometry.rank + inject_rows)
        ],
        names.1,
    );
    let up = input_leaf(
        program,
        geometry.dtype,
        alloc::vec![
            Extent::Static(geometry.rank),
            Extent::Static(streams * embedding)
        ],
        names.2,
    );
    (norm, down, up)
}

/// One layer module's mix: the three `blk.{layer}.hc_{prefix}_*` leaves, then
/// the shared builder. The inject block is always requested (one row per
/// stream), so its absence is a builder defect, not a supported shape.
fn hyper_connection_layer_mix(
    program: &mut Vec<Op>,
    residual: NodeId,
    layer: u32,
    prefix: &str,
    geometry: &HyperConnectionGeometry,
) -> Result<(NodeId, NodeId), TensorError> {
    let norm_name = alloc::format!("blk.{layer}.{prefix}_norm.weight");
    let down_name = alloc::format!("blk.{layer}.{prefix}_down_inject.weight");
    let up_name = alloc::format!("blk.{layer}.{prefix}_up.weight");
    let (norm, down, up) = hyper_connection_weight_leaves(
        program,
        (&norm_name, &down_name, &up_name),
        geometry,
        geometry.streams,
    );
    let (mixed, inject) = append_stream_major_mix(
        program,
        residual,
        geometry.inv_dim,
        geometry.eps,
        geometry.inv_hc,
        geometry.one,
        norm,
        down,
        up,
        geometry.streams,
        geometry.embedding,
        geometry.rank,
        geometry.streams,
        geometry.dtype,
    )?;
    match inject {
        Some(inject) => Ok((mixed, inject)),
        None => Err(TensorError::UnsupportedInBuilder {
            builder: "build_forward(hybrid routed)",
            feature: "a layer hyper-connection mix without an inject block",
        }),
    }
}

/// The oracle's `hc_stream_mean`: the residual's mean over streams, as one
/// `Reduce(Add)` times `1/streams`.
fn hyper_connection_stream_mean(
    program: &mut Vec<Op>,
    residual: NodeId,
    geometry: &HyperConnectionGeometry,
) -> Result<NodeId, TensorError> {
    let summed = reduce(
        program,
        geometry.dtype,
        ScalarOp::Add,
        ReduceInit::Zero,
        residual,
        "shi->shi",
        "si->shi",
    )?;
    elementwise(
        program,
        geometry.dtype,
        ScalarOp::Multiply,
        &[(summed, "si->si"), (geometry.inv_hc, "->si")],
    )
}

/// One hashed stage layer's checkpoint leaves, at the real header's ggml
/// extents: the two projections, the three grouped-norm weights and the
/// depthwise convolution's weight and carried history.
struct NgramStageLeaves {
    key: NodeId,
    value: NodeId,
    norm_key: NodeId,
    norm_query: NodeId,
    norm_conv: NodeId,
    conv_weight: NodeId,
    conv_history: NodeId,
}

/// The stage's scalar constants, built once: the oracle's `1/sqrt(n_embd)`
/// score scale and the `1` the sigmoid and silu add.
struct NgramStageConstants {
    inv_sqrt_embedding: NodeId,
    one: NodeId,
}

/// The stage's per-layer leaves; every one takes the file's format through
/// binding, so no line here names one.
fn ngram_stage_leaves(
    program: &mut Vec<Op>,
    layer: u32,
    stage: &NgramStage,
    geometry: &HyperConnectionGeometry,
) -> NgramStageLeaves {
    let embedding = geometry.embedding;
    let streams = geometry.streams;
    let channels = streams * embedding;
    let in_width = (stage.heads * stage.width) as u32;
    let weight = |program: &mut Vec<Op>, name: &str, shape: Vec<Extent>| {
        input_leaf(
            program,
            geometry.dtype,
            shape,
            &alloc::format!("blk.{layer}.ple_{name}.weight"),
        )
    };
    let norm = |program: &mut Vec<Op>, name: &str| {
        weight(
            program,
            name,
            alloc::vec![Extent::Static(streams), Extent::Static(embedding)],
        )
    };
    NgramStageLeaves {
        key: weight(
            program,
            "key",
            alloc::vec![Extent::Static(in_width), Extent::Static(channels)],
        ),
        value: weight(
            program,
            "value",
            alloc::vec![Extent::Static(in_width), Extent::Static(embedding)],
        ),
        norm_key: norm(program, "norm_key"),
        norm_query: norm(program, "norm_query"),
        norm_conv: norm(program, "norm_conv"),
        conv_weight: weight(
            program,
            "conv1d",
            alloc::vec![Extent::Static(channels), Extent::Static(stage.conv_kernel)],
        ),
        conv_history: input_leaf(
            program,
            geometry.dtype,
            alloc::vec![
                Extent::Static((stage.conv_kernel - 1) * stage.dilation),
                Extent::Static(channels)
            ],
            &alloc::format!("ple_cache.{layer}.conv_history"),
        ),
    }
}

/// The hashed rows gathered from the per-layer table: `[tokens, heads, width]`,
/// the head axis kept so the projections contract `heads * width` directly.
fn ngram_stage_gather(
    program: &mut Vec<Op>,
    rows: NodeId,
    table_rows: u32,
    width: u32,
    dtype: DType,
) -> NodeId {
    let table = input_leaf(
        program,
        dtype,
        alloc::vec![Extent::Static(table_rows), Extent::Static(width)],
        "per_layer_token_embd.weight",
    );
    gather_computed(
        program,
        table,
        rows,
        map::projection(3, &[0, 1]),
        IndexPattern {
            iter_rank: 3,
            axes: alloc::vec![
                AxisIndex::default(),
                AxisIndex {
                    terms: core::iter::once(AxisTerm::projection(2)).collect(),
                    offset: 0,
                    len: None,
                },
            ],
        },
        0,
        dtype,
    )
}

/// `emb @ ple_key`, `[tokens, streams * embedding]`, contracted over the
/// gathered `heads * width` axes.
fn ngram_stage_key(
    program: &mut Vec<Op>,
    emb: NodeId,
    weight: NodeId,
    width: u32,
    embedding: u32,
    dtype: DType,
) -> Result<NodeId, TensorError> {
    let product = elementwise(
        program,
        dtype,
        ScalarOp::Multiply,
        &[
            (emb, "thw->thwse"),
            (
                weight,
                alloc::format!("{width}*h+w,{embedding}*s+e@{embedding}->thwse").as_str(),
            ),
        ],
    )?;
    reduce(
        program,
        dtype,
        ScalarOp::Add,
        ReduceInit::Zero,
        product,
        "thwse->thwse",
        "tse->thwse",
    )
}

/// `emb @ ple_value`, `[tokens, embedding]`: the value is one row per token,
/// broadcast over the streams by the gate.
fn ngram_stage_value(
    program: &mut Vec<Op>,
    emb: NodeId,
    weight: NodeId,
    width: u32,
    dtype: DType,
) -> Result<NodeId, TensorError> {
    let product = elementwise(
        program,
        dtype,
        ScalarOp::Multiply,
        &[
            (emb, "thw->thwe"),
            (weight, alloc::format!("{width}*h+w,e->thwe").as_str()),
        ],
    )?;
    reduce(
        program,
        dtype,
        ScalarOp::Add,
        ReduceInit::Zero,
        product,
        "thwe->thwe",
        "te->thwe",
    )
}

/// `sgn(s)`, exact at zero: two selects on `Greater`.
fn ngram_stage_sign(program: &mut Vec<Op>, s: NodeId, dtype: DType) -> Result<NodeId, TensorError> {
    let zero = scalar_constant_as(program, 0.0, dtype);
    let one = scalar_constant_as(program, 1.0, dtype);
    let minus_one = scalar_constant_as(program, -1.0, dtype);
    let positive = elementwise(
        program,
        dtype,
        ScalarOp::Greater,
        &[(s, "ts->ts"), (zero, "->ts")],
    )?;
    let negative = elementwise(
        program,
        dtype,
        ScalarOp::Greater,
        &[(zero, "->ts"), (s, "ts->ts")],
    )?;
    let below = elementwise(
        program,
        dtype,
        ScalarOp::Select,
        &[(negative, "ts->ts"), (minus_one, "->ts"), (zero, "->ts")],
    )?;
    elementwise(
        program,
        dtype,
        ScalarOp::Select,
        &[(positive, "ts->ts"), (one, "->ts"), (below, "ts->ts")],
    )
}

/// `sigmoid(sgn(s) * sqrt(max(|s|, 1e-6)))` with
/// `s = key . query / sqrt(embedding)`: the per-stream gate, `sgn(0) = 0`.
fn ngram_stage_gate(
    program: &mut Vec<Op>,
    key: NodeId,
    query: NodeId,
    inv_sqrt_embedding: NodeId,
    one: NodeId,
    dtype: DType,
) -> Result<NodeId, TensorError> {
    let product = elementwise(
        program,
        dtype,
        ScalarOp::Multiply,
        &[(key, "tse->tse"), (query, "tse->tse")],
    )?;
    let summed = reduce(
        program,
        dtype,
        ScalarOp::Add,
        ReduceInit::Zero,
        product,
        "tse->tse",
        "ts->tse",
    )?;
    let s = elementwise(
        program,
        dtype,
        ScalarOp::Multiply,
        &[(summed, "ts->ts"), (inv_sqrt_embedding, "->ts")],
    )?;
    let negated = elementwise(program, dtype, ScalarOp::Negate, &[(s, "ts->ts")])?;
    let magnitude = elementwise(
        program,
        dtype,
        ScalarOp::Maximum,
        &[(s, "ts->ts"), (negated, "ts->ts")],
    )?;
    let floor = scalar_constant_as(program, 1e-6, dtype);
    let clamped = elementwise(
        program,
        dtype,
        ScalarOp::Maximum,
        &[(magnitude, "ts->ts"), (floor, "->ts")],
    )?;
    let root = elementwise(program, dtype, ScalarOp::SquareRoot, &[(clamped, "ts->ts")])?;
    let sign = ngram_stage_sign(program, s, dtype)?;
    let signed = elementwise(
        program,
        dtype,
        ScalarOp::Multiply,
        &[(sign, "ts->ts"), (root, "ts->ts")],
    )?;
    sigmoid(program, signed, one, "ts->ts")
}

/// The gated value, normalized over `embedding` per stream: the oracle's
/// `grouped_norm(value * gate, ple_norm_conv)`.
fn ngram_stage_gated(
    program: &mut Vec<Op>,
    value: NodeId,
    gate: NodeId,
    norm_conv: NodeId,
    geometry: &HyperConnectionGeometry,
) -> Result<NodeId, TensorError> {
    let gated = elementwise(
        program,
        geometry.dtype,
        ScalarOp::Multiply,
        &[(value, "te->tse"), (gate, "ts->tse")],
    )?;
    hyper_connection_norm(
        program,
        gated,
        geometry.inv_dim,
        geometry.eps,
        norm_conv,
        geometry.dtype,
    )
}

/// The dilated depthwise convolution over the normalized rows, its `silu`,
/// back on the stream residual's `[tokens, streams, embedding]`: the shared
/// causal conv reads the two trailing axes as the flat
/// `streams * embedding` channel, so no second conv is needed.
fn ngram_stage_conv(
    program: &mut Vec<Op>,
    normalized: NodeId,
    leaves: &NgramStageLeaves,
    stage: &NgramStage,
    geometry: &HyperConnectionGeometry,
    one: NodeId,
) -> Result<NodeId, TensorError> {
    let conv = causal_conv1d_with_history(
        program,
        normalized,
        leaves.conv_weight,
        stage.conv_kernel,
        stage.dilation,
        Some(leaves.conv_history),
        &[geometry.streams, geometry.embedding],
    )?;
    silu(program, conv, one, "tse->tse")
}

/// `hidden + gated + silu(conv)`.
fn ngram_stage_sum(
    program: &mut Vec<Op>,
    hidden: NodeId,
    gated: NodeId,
    conv: NodeId,
    dtype: DType,
) -> Result<NodeId, TensorError> {
    let with_gated = elementwise(
        program,
        dtype,
        ScalarOp::Add,
        &[(hidden, "tse->tse"), (gated, "tse->tse")],
    )?;
    elementwise(
        program,
        dtype,
        ScalarOp::Add,
        &[(with_gated, "tse->tse"), (conv, "tse->tse")],
    )
}

/// One stage layer on the stream residual, returning the new residual and the
/// normalized gated rows the decode loop appends to the conv history.
fn ngram_stage_layer(
    program: &mut Vec<Op>,
    hidden: NodeId,
    emb: NodeId,
    stage: &NgramStage,
    leaves: &NgramStageLeaves,
    geometry: &HyperConnectionGeometry,
    constants: &NgramStageConstants,
) -> Result<(NodeId, NodeId), TensorError> {
    let width = stage.width as u32;
    let dtype = geometry.dtype;
    let key = ngram_stage_key(program, emb, leaves.key, width, geometry.embedding, dtype)?;
    let key = hyper_connection_norm(
        program,
        key,
        geometry.inv_dim,
        geometry.eps,
        leaves.norm_key,
        dtype,
    )?;
    let query = hyper_connection_norm(
        program,
        hidden,
        geometry.inv_dim,
        geometry.eps,
        leaves.norm_query,
        dtype,
    )?;
    let gate = ngram_stage_gate(
        program,
        key,
        query,
        constants.inv_sqrt_embedding,
        constants.one,
        dtype,
    )?;
    let value = ngram_stage_value(program, emb, leaves.value, width, dtype)?;
    let normalized = ngram_stage_gated(program, value, gate, leaves.norm_conv, geometry)?;
    let conv = ngram_stage_conv(program, normalized, leaves, stage, geometry, constants.one)?;
    let gated = elementwise(
        program,
        dtype,
        ScalarOp::Multiply,
        &[(value, "te->tse"), (gate, "ts->tse")],
    )?;
    Ok((
        ngram_stage_sum(program, hidden, gated, conv, dtype)?,
        normalized,
    ))
}

/// The final mixer: it is the output norm, so it carries no inject rows and
/// follows no separate `output_norm`.
fn hyper_connection_head(
    program: &mut Vec<Op>,
    residual: NodeId,
    geometry: &HyperConnectionGeometry,
    names: (&str, &str, &str),
) -> Result<NodeId, TensorError> {
    let (norm, down, up) = hyper_connection_weight_leaves(program, names, geometry, 0);
    let (mixed, _) = append_stream_major_mix(
        program,
        residual,
        geometry.inv_dim,
        geometry.eps,
        geometry.inv_hc,
        geometry.one,
        norm,
        down,
        up,
        geometry.streams,
        geometry.embedding,
        geometry.rank,
        0,
        geometry.dtype,
    )?;
    Ok(mixed)
}

/// Gated-DeltaNet layers interleaved with gated dense attention over a routed
/// FFN plus a shared expert, lowered from one [`ModelDescriptor`]: layer kinds
/// from `layers[i].kind`, the recurrence shape from the `ssm_*` fields, the
/// routed experts from `expert_*`, and the shared expert from
/// `expert_shared_feed_forward`, gated per layer by
/// [`LayerFfnConfig::shared_expert_gate`] -- `sigmoid(x @ ffn_gate_inp_shexp)`
/// when the checkpoint carries that tensor, added unscaled when it does not. `prefill_width` pins the position axis to a
/// literal extent, which is the only way
/// [`append_delta_net_mixer_with_taps_and_layout`]'s M > 1 branch (its scan is
/// unrolled in Rust) is reached; the symbolic per-step program takes the
/// single-position path regardless of how many rows resolve at run time.
///
/// Teaching pointer: composes [`embedding_lookup`], [`causal_mask`],
/// [`append_gated_attention_only_with_taps`] and
/// [`append_delta_net_mixer_with_taps_and_layout`] per layer, [`rmsnorm`] for the
/// post-attention norm, [`append_moe_ffn`] for the routed FFN,
/// [`append_sigmoid_gated_shared_expert`] or [`append_swiglu_ffn`] for the
/// shared expert, and [`elementwise`]/[`reduce`] for the residual adds and
/// `lm_head`.
#[allow(clippy::too_many_lines)]
pub(super) fn hybrid_routed_forward(
    descriptor: &ModelDescriptor,
) -> Result<ForwardProgram, TensorError> {
    hybrid_with_history(descriptor, |_, _, _, length| Ok(length.into()))
}

/// Lower the routed trunk with a cache address policy per attention layer.
/// The policy receives the layer index, mixer input and live prefix length.
/// It may emit index projections into this same program before attention.
pub fn hybrid_with_history(
    descriptor: &ModelDescriptor,
    mut history: impl FnMut(&mut Vec<Op>, u32, NodeId, NodeId) -> Result<AttentionHistory, TensorError>,
) -> Result<ForwardProgram, TensorError> {
    routed_program(descriptor, None, descriptor.vocab, |p, layer, input, _, length| history(p, layer, input, length))
}

/// Lower the trunk with learned key selection in the same attention graph.
/// The index consumes the same normalized activations as the attention
/// projections. Return the staged roots to the caller as each layer lowers.
/// Discard all staged roots if building the enclosing program fails.
pub fn hybrid_with_pooled_history<const ROWS: usize>(
    descriptor: &ModelDescriptor,
    pool: KeyPool,
    past: usize,
    mut bind: impl FnMut(&mut Vec<Op>, u32) -> Result<PooledIndex<ROWS>, TensorError>,
    mut stage: impl FnMut(u32, IndexUpdates<ROWS>),
) -> Result<ForwardProgram, TensorError> {
    if ROWS == 0
        || descriptor.prefill_width.map_or(1, |n| n as usize) != ROWS
        || descriptor.selection_bound != Some(pool.dense_limit())
    {
        return Err(TensorError::UnsupportedInBuilder {
            builder: "hybrid_with_pooled_history",
            feature: "index and trunk must agree on segment width and selection limit",
        });
    }
    if past.checked_add(ROWS).is_some_and(|end| end <= pool.dense_limit()) {
        // Selection is the identity. Keep the ordinary trunk intact so its
        // attention patterns and output nodes survive unchanged. Only key
        // updates depend on the normalized mixer inputs in this region.
        let mut inputs = Vec::new();
        let mut forward = routed_program(descriptor, None, descriptor.vocab, |_, layer, _, normed, length| {
            inputs.push((layer, normed));
            Ok(length.into())
        })?;
        for (layer, normed) in inputs {
            let index = bind(&mut forward.program, layer)?;
            let updates = index.key.stage_span(
                &mut forward.program, pool, past, normed, index.partial, &index.queries,
            )?;
            stage(layer, updates);
        }
        return Ok(forward);
    }
    routed_program(descriptor, None, descriptor.vocab, |p, layer, _, normed, length| {
        let index = bind(p, layer)?;
        let (history, updates) = index.lower(p, pool, past, length, normed)?;
        stage(layer, updates);
        Ok(history)
    })
}

/// Lower one appended prediction block using the trunk's last attention
/// geometry. The caller supplies the unmixed residual in prediction_hidden.
/// The draft owns a separate, zero-based cache and shares the vocabulary.
///
/// # Errors
/// Refuses trunks without routed hyper-connections or an attention schedule.
pub fn prediction_forward(trunk: &ModelDescriptor) -> Result<ForwardProgram, TensorError> {
    prediction_prefix_forward(trunk, trunk.vocab)
}

/// Restrict draft logits while retaining full input and output weight bindings.
///
/// # Errors
/// Rejects empty or oversized prefixes and invalid prediction schedules.
pub fn prediction_prefix_forward(
    trunk: &ModelDescriptor,
    rows: u32,
) -> Result<ForwardProgram, TensorError> {
    if rows == 0 || rows > trunk.vocab {
        return Err(TensorError::UnsupportedInBuilder {
            builder: "prediction_forward",
            feature: "invalid draft vocabulary prefix",
        });
    }
    let schedule = trunk
        .layers
        .iter()
        .rev()
        .find(|layer| layer.kind == LayerKind::Attention)
        .ok_or(TensorError::UnsupportedInBuilder {
            builder: "prediction_forward",
            feature: "missing attention layer",
        })?;
    routed_program(trunk, Some(schedule), rows, |_, _, _, _, length| Ok(length.into()))
}

fn prediction_entry(
    program: &mut Vec<Op>,
    tokens: NodeId,
    descriptor: &ModelDescriptor,
    extent: Extent,
    eps: NodeId,
    block: u32,
) -> Result<NodeId, TensorError> {
    let hc = descriptor
        .hyper_connection
        .ok_or(TensorError::UnsupportedInBuilder {
            builder: "prediction_entry",
            feature: "missing stream geometry",
        })?;
    let h = hc.streams as u32;
    let d = descriptor.embedding;
    let invalid = || TensorError::UnsupportedInBuilder {
        builder: "prediction_entry",
        feature: "invalid prediction width",
    };
    let flat = h.checked_mul(d).filter(|n| *n > 0).ok_or_else(invalid)?;
    let joined_width = d.checked_mul(2).ok_or_else(invalid)?;
    let dtype = descriptor.activation_dtype();
    let hidden = input_leaf(
        program,
        dtype,
        alloc::vec![extent, Extent::Static(flat)],
        "prediction_hidden",
    );
    let norm = |program: &mut Vec<Op>, x, width, name: &str| {
        let gamma = input_leaf(
            program,
            dtype,
            alloc::vec![Extent::Static(width)],
            &alloc::format!("blk.{block}.nextn.{name}.weight"),
        );
        let count = count_constant(program, width);
        rmsnorm(program, x, gamma, count, eps)
    };
    let e = norm(program, tokens, d, "enorm")?;
    let x = norm(program, hidden, flat, "hnorm")?;
    let weight = input_leaf(
        program,
        dtype,
        alloc::vec![Extent::Static(joined_width), Extent::Static(d)],
        &alloc::format!("blk.{block}.nextn.eh_proj.weight"),
    );
    let ones = op::append(
        program,
        Op::Constant {
            dtype,
            shape: alloc::vec![Extent::Static(h), Extent::Static(d)],
            value: 1.0,
        },
    );
    let split = elementwise(
        program,
        dtype,
        ScalarOp::Multiply,
        &[(x, &alloc::format!("s,{d}*h+i->shi")), (ones, "hi->shi")],
    )?;
    // [embedding, hidden] per stream. Fold both adjacent axes as one
    // contraction so the packed operand is read at its full row stride.
    let half = op::append(
        program,
        Op::Iota {
            dtype,
            extent: Extent::Static(2),
        },
    );
    let joined = elementwise(
        program,
        dtype,
        ScalarOp::Select,
        &[(half, "k->shki"), (split, "shi->shki"), (e, "si->shki")],
    )?;
    let product = elementwise(
        program,
        dtype,
        ScalarOp::Multiply,
        &[
            (joined, "shki->shkij"),
            (weight, &alloc::format!("{d}*k+i,j->shkij")),
        ],
    )?;
    reduce(
        program,
        dtype,
        ScalarOp::Add,
        ReduceInit::Zero,
        product,
        "shkij->shkij",
        "shj->shkij",
    )
}

#[allow(clippy::too_many_lines)]
fn routed_program(
    descriptor: &ModelDescriptor,
    prediction: Option<&LayerSchedule>,
    output_rows: u32,
    mut history: impl FnMut(&mut Vec<Op>, u32, NodeId, NodeId, NodeId) -> Result<AttentionHistory, TensorError>,
) -> Result<ForwardProgram, TensorError> {
    let layers = prediction.map_or(descriptor.layers.as_slice(), core::slice::from_ref);
    let stage = descriptor
        .ngram_stage
        .as_ref()
        .filter(|_| prediction.is_none());
    const BUILDER: &str = "build_forward(hybrid routed)";
    refuse_when(
        descriptor.layers.len() != descriptor.block_count as usize,
        BUILDER,
        "a schedule whose length is not block_count",
    )?;
    // this engine builds `ffn_*_shexp.weight` at this extent directly, so a zero
    // width would lower a real program with zero-wide shared matrices; the
    // scheduled engine refuses the same case in `append_shared_expert_ffn`
    refuse_when(
        descriptor.expert_shared_feed_forward == 0,
        BUILDER,
        "a shared expert with no expert_shared_feed_forward width",
    )?;
    refuse_when(
        descriptor
            .layers
            .iter()
            .any(|layer| layer.kind == LayerKind::ShortConv),
        BUILDER,
        "a short convolution layer",
    )?;
    refuse_when(
        descriptor
            .layers
            .iter()
            .any(|layer| layer.ffn.combination != FfnCombination::RoutedWithSharedExpert),
        BUILDER,
        "a layer whose ffn is not routed with a shared expert",
    )?;
    refuse_when(
        descriptor.layers.iter().any(|layer| {
            layer.ffn.routed_expert_bias
                || layer.ffn.routed_gating != ExpertGatingFunc::Softmax
                || layer.ffn.activation != Activation::Silu
        }),
        BUILDER,
        "a routed ffn other than softmax gating over silu experts without a bias",
    )?;
    refuse_when(
        descriptor.ssm_time_step_rank == 0
            || descriptor.ssm_group_count == 0
            || descriptor.ssm_conv_kernel == 0,
        BUILDER,
        "a recurrence shape with a zero extent",
    )?;
    refuse_when(
        descriptor
            .hyper_connection
            .is_some_and(|connection| connection.streams == 0),
        BUILDER,
        "hyper-connection streams of zero (1/streams is the mix scale)",
    )?;
    refuse_when(
        descriptor.ngram_stage.is_some() && descriptor.hyper_connection.is_none(),
        BUILDER,
        "a hashed per-layer stage without the hyper-connection streams it mixes",
    )?;
    let attention = hybrid_attention(descriptor, BUILDER)?;
    let embedding = descriptor.embedding;
    let attn_head_dim = attention.head_dim;
    let rope_dims = rotary_dim(attention, BUILDER)?;
    let pairs = rope_dims / 2;
    let pass_dim = attn_head_dim - rope_dims;
    let x_extent = match descriptor.prefill_width {
        Some(width) => Extent::Static(width),
        None => Extent::Symbolic(0),
    };

    let mut program = Vec::new();

    let ids = input_leaf(&mut program, TOKEN_IDS, alloc::vec![x_extent], "ids");
    let table = input_leaf(
        &mut program,
        DType::FLOAT32,
        alloc::vec![Extent::Static(descriptor.vocab), Extent::Static(embedding),],
        "token_embd.weight",
    );
    let mut x = embedding_lookup(&mut program, table, ids);
    if prediction.is_none()
        && let Some(connection) = descriptor.hyper_connection
    {
        x = hyper_connection_entry(
            &mut program,
            x,
            connection.streams as u32,
            descriptor.activation_dtype(),
        )?;
    }

    let inv_dim = count_constant(&mut program, embedding);
    let eps = input_leaf(&mut program, DType::FLOAT32, alloc::vec![x_extent], "eps");
    let ones = scalar_constant(&mut program, 1.0);
    let one = ones;
    let hyper = descriptor
        .hyper_connection
        .map(|connection| HyperConnectionGeometry {
            streams: connection.streams as u32,
            rank: connection.rank as u32,
            embedding,
            inv_dim,
            eps,
            inv_hc: scalar_constant_as(
                &mut program,
                1.0 / connection.streams as op::ConstantLiteral,
                descriptor.activation_dtype(),
            ),
            one,
            two: scalar_constant_as(&mut program, 2.0, descriptor.activation_dtype()),
            dtype: descriptor.activation_dtype(),
        });

    if prediction.is_some() {
        x = prediction_entry(
            &mut program,
            x,
            descriptor,
            x_extent,
            eps,
            descriptor.block_count,
        )?;
    }
    let ngram_emb = stage.map(|stage| {
        let rows = input_leaf(
            &mut program,
            TOKEN_IDS,
            alloc::vec![x_extent, Extent::Static(stage.heads as u32)],
            "ple_rows",
        );
        ngram_stage_gather(
            &mut program,
            rows,
            stage.table_rows as u32,
            stage.width as u32,
            descriptor.activation_dtype(),
        )
    });
    let ngram_constants = match stage {
        Some(_) => {
            let embedding_scale = scalar_constant(&mut program, descriptor.embedding as _);
            let embedding_root = elementwise(
                &mut program,
                descriptor.activation_dtype(),
                ScalarOp::SquareRoot,
                &[(embedding_scale, "->")],
            )?;
            let inv_sqrt_embedding = elementwise(
                &mut program,
                descriptor.activation_dtype(),
                ScalarOp::Reciprocal,
                &[(embedding_root, "->")],
            )?;
            Some(NgramStageConstants {
                inv_sqrt_embedding,
                one,
            })
        }
        None => None,
    };

    let inv_sqrt_attn_head_dim = scalar_constant(&mut program, attention.score_scale.multiplier());
    let inv_attn_head_dim = count_constant(&mut program, attn_head_dim);
    let cos_new = input_leaf(
        &mut program,
        DType::FLOAT32,
        alloc::vec![x_extent, Extent::Static(pairs)],
        "rope_cos",
    );
    let sin_new = input_leaf(
        &mut program,
        DType::FLOAT32,
        alloc::vec![x_extent, Extent::Static(pairs)],
        "rope_sin",
    );

    let ssm_group = descriptor.ssm_time_step_rank / descriptor.ssm_group_count.max(1);
    let ssm_key_dim = descriptor.ssm_state_size * descriptor.ssm_group_count;
    let head_v_dim = descriptor.ssm_inner_size / descriptor.ssm_time_step_rank.max(1);
    let inv_sqrt_key_dim = scalar_constant(
        &mut program,
        1.0 / libm::sqrtf(descriptor.ssm_state_size as f32),
    );
    let inv_head_v_dim = count_constant(&mut program, head_v_dim.max(1));
    let head_eps = op::append(
        &mut program,
        Op::Constant {
            dtype: DType::FLOAT32,
            shape: alloc::vec![
                Extent::Static(descriptor.ssm_group_count),
                Extent::Static(ssm_group),
            ],
            value: descriptor.ssm_epsilon,
        },
    );

    let (is_future, _neg_infinity) = causal_mask(&mut program)?;
    let cached_len = input_leaf(&mut program, DType::FLOAT32, Vec::new(), "cached_len");

    let mut layer_roots: Vec<LayerCacheRoots> = Vec::with_capacity(layers.len());
    let mut moe_sites: Vec<MoeSite> = Vec::with_capacity(layers.len());
    let mut layer_diagnostics: Vec<MoeLayerDiagnostics> = Vec::with_capacity(layers.len());

    for (cache_layer, schedule) in layers.iter().enumerate() {
        let kind = schedule.kind;
        let layer = prediction.map_or(cache_layer as u32, |_| descriptor.block_count);

        let (attn_norm_weight, post_attention_norm_weight) = match &hyper {
            Some(_) => (None, None),
            None => (
                Some(input_leaf(
                    &mut program,
                    DType::FLOAT32,
                    alloc::vec![Extent::Static(embedding)],
                    &alloc::format!("blk.{layer}.attn_norm.weight"),
                )),
                Some(input_leaf(
                    &mut program,
                    DType::FLOAT32,
                    alloc::vec![Extent::Static(embedding)],
                    &alloc::format!("blk.{layer}.post_attention_norm.weight"),
                )),
            ),
        };
        let gate_inp = input_leaf(
            &mut program,
            DType::FLOAT32,
            alloc::vec![
                Extent::Static(embedding),
                Extent::Static(descriptor.expert_count),
            ],
            &alloc::format!("blk.{layer}.ffn_gate_inp.weight"),
        );

        let mut stage_conv_input = None;
        if let (Some(stage), Some(emb), Some(geometry), Some(constants)) =
            (stage, ngram_emb, hyper.as_ref(), ngram_constants.as_ref())
            && stage.layers.contains(&layer)
        {
            let leaves = ngram_stage_leaves(&mut program, layer, stage, geometry);
            let (staged, conv_input) =
                ngram_stage_layer(&mut program, x, emb, stage, &leaves, geometry, constants)?;
            x = staged;
            stage_conv_input = Some(conv_input);
        }
        let (mixer_input, attn_inject) = match &hyper {
            Some(geometry) => {
                let (mixed, inject) =
                    hyper_connection_layer_mix(&mut program, x, layer, "hc_attn", geometry)?;
                (mixed, Some(inject))
            }
            None => (x, None),
        };
        let block_input = mixer_input;

        let (mixer_out, ssm_taps, dense_attention_taps, mixer_output_pre_residual) = match kind {
            LayerKind::Attention => {
                let kv_heads = schedule.attention.kv_heads;
                let group = descriptor.query_heads / kv_heads.max(1);
                let group_ones = op::append(
                    &mut program,
                    Op::Constant {
                        dtype: DType::FLOAT32,
                        shape: alloc::vec![Extent::Static(kv_heads), Extent::Static(group)],
                        value: 1.0,
                    },
                );

                // `attn_q.weight` carries `[Q | gate]` per head, doubled
                // width -- the same fused Q-gate `proxima_tensor::spec`'s own
                // real `recurrent-interval` dense checkpoint reads off `attn_q.weight`
                // (`spec.rs:8908-8944`). Reshaped via the same lossless
                // broadcast-multiply-by-ones trick `wk`/`wv` use below, NEVER
                // a per-head WEIGHT-level slice -- splitting a packed
                // quantized weight per head before the real contraction runs
                // breaks `cpu::is_quantized_matmul_operand`'s recognizer,
                // which then derives the packed row length from the wrong
                // axis (`per_head_channel_slice`'s own former call site here).
                // `append_gated_attention_only_with_taps` does the
                // real `x_normed @ wq_gate` contraction and narrows to
                // `q`/`gate` per head on the ACTIVATION via
                // `per_head_channel_range`.
                let wq_flat = input_leaf(
                    &mut program,
                    DType::FLOAT32,
                    alloc::vec![
                        Extent::Static(embedding),
                        Extent::Static(descriptor.query_heads * attn_head_dim * 2),
                    ],
                    &alloc::format!("blk.{layer}.attn_q.weight"),
                );
                let attention_sink = schedule.attention.attention_sinks.then(|| {
                    declare_attention_sink_leaf(&mut program, layer, descriptor.query_heads)
                });
                let qg_head_ones = op::append(
                    &mut program,
                    Op::Constant {
                        dtype: DType::FLOAT32,
                        shape: alloc::vec![
                            Extent::Static(descriptor.query_heads),
                            Extent::Static(attn_head_dim * 2),
                        ],
                        value: 1.0,
                    },
                );
                let wq_gate = elementwise(
                    &mut program,
                    DType::FLOAT32,
                    ScalarOp::Multiply,
                    &[
                        (
                            wq_flat,
                            alloc::format!("i,{}*h+c->ihc", attn_head_dim * 2).as_str(),
                        ),
                        (qg_head_ones, "hc->ihc"),
                    ],
                )?;

                // `wk`/`wv`/`wo` reshape their own flat matmul-bound leaf via
                // the same lossless broadcast-multiply-by-ones trick
                // proxima's own dense `recurrent_interval_forward_program` uses
                // (`proxima-tensor/src/spec.rs:8777-8853`) rather than
                // declaring the multi-axis shape directly on the `Op::Input`
                // leaf: the leaf's on-disk bytes are `bind_matmul_weight`'s
                // dequantized-and-transposed `[in_dim, out_dim]` buffer
                // (`bind.rs`'s `dense_attention_out_in_dims`), and a flat 2-D
                // leaf declaration is what actually matches that buffer's
                // real byte order -- baking `kv_heads`/`attn_head_dim` into
                // the leaf's own axis list here left the interpreter reading
                // those bytes under the wrong axis order.
                let wk_flat = input_leaf(
                    &mut program,
                    DType::FLOAT32,
                    alloc::vec![
                        Extent::Static(embedding),
                        Extent::Static(kv_heads * attn_head_dim),
                    ],
                    &alloc::format!("blk.{layer}.attn_k.weight"),
                );
                let k_head_ones = op::append(
                    &mut program,
                    Op::Constant {
                        dtype: DType::FLOAT32,
                        shape: alloc::vec![Extent::Static(kv_heads), Extent::Static(attn_head_dim)],
                        value: 1.0,
                    },
                );
                let wk = elementwise(
                    &mut program,
                    DType::FLOAT32,
                    ScalarOp::Multiply,
                    &[
                        (
                            wk_flat,
                            alloc::format!("i,{attn_head_dim}*u+d->iud").as_str(),
                        ),
                        (k_head_ones, "ud->iud"),
                    ],
                )?;

                let wv_flat = input_leaf(
                    &mut program,
                    DType::FLOAT32,
                    alloc::vec![
                        Extent::Static(embedding),
                        Extent::Static(kv_heads * attn_head_dim),
                    ],
                    &alloc::format!("blk.{layer}.attn_v.weight"),
                );
                let v_head_ones = op::append(
                    &mut program,
                    Op::Constant {
                        dtype: DType::FLOAT32,
                        shape: alloc::vec![Extent::Static(kv_heads), Extent::Static(attn_head_dim)],
                        value: 1.0,
                    },
                );
                let wv = elementwise(
                    &mut program,
                    DType::FLOAT32,
                    ScalarOp::Multiply,
                    &[
                        (
                            wv_flat,
                            alloc::format!("i,{attn_head_dim}*u+d->iud").as_str(),
                        ),
                        (v_head_ones, "ud->iud"),
                    ],
                )?;

                let wo_flat = input_leaf(
                    &mut program,
                    DType::FLOAT32,
                    alloc::vec![
                        Extent::Static(descriptor.query_heads * attn_head_dim),
                        Extent::Static(embedding),
                    ],
                    &alloc::format!("blk.{layer}.attn_output.weight"),
                );
                let o_head_ones = op::append(
                    &mut program,
                    Op::Constant {
                        dtype: DType::FLOAT32,
                        shape: alloc::vec![
                            Extent::Static(kv_heads),
                            Extent::Static(group),
                            Extent::Static(attn_head_dim),
                        ],
                        value: 1.0,
                    },
                );
                let wo = elementwise(
                    &mut program,
                    DType::FLOAT32,
                    ScalarOp::Multiply,
                    &[
                        (
                            wo_flat,
                            alloc::format!(
                                "{}*u+{attn_head_dim}*g+d,e->ugde",
                                attn_head_dim * group
                            )
                            .as_str(),
                        ),
                        (o_head_ones, "ugd->ugde"),
                    ],
                )?;

                let q_norm_weight = input_leaf(
                    &mut program,
                    DType::FLOAT32,
                    alloc::vec![Extent::Static(attn_head_dim)],
                    &alloc::format!("blk.{layer}.attn_q_norm.weight"),
                );
                let k_norm_weight = input_leaf(
                    &mut program,
                    DType::FLOAT32,
                    alloc::vec![Extent::Static(attn_head_dim)],
                    &alloc::format!("blk.{layer}.attn_k_norm.weight"),
                );

                let k_first_cache = input_leaf(
                    &mut program,
                    DType::FLOAT32,
                    alloc::vec![
                        Extent::Symbolic(1),
                        Extent::Static(kv_heads),
                        Extent::Static(pairs),
                    ],
                    &alloc::format!("kv_cache.{cache_layer}.k_first"),
                );
                let k_second_cache = input_leaf(
                    &mut program,
                    DType::FLOAT32,
                    alloc::vec![
                        Extent::Symbolic(1),
                        Extent::Static(kv_heads),
                        Extent::Static(pairs),
                    ],
                    &alloc::format!("kv_cache.{cache_layer}.k_second"),
                );
                let k_pass_cache = input_leaf(
                    &mut program,
                    DType::FLOAT32,
                    alloc::vec![
                        Extent::Symbolic(1),
                        Extent::Static(kv_heads),
                        Extent::Static(pass_dim),
                    ],
                    &alloc::format!("kv_cache.{cache_layer}.k_pass"),
                );
                let v_cache = input_leaf(
                    &mut program,
                    DType::FLOAT32,
                    alloc::vec![
                        Extent::Symbolic(1),
                        Extent::Static(kv_heads),
                        Extent::Static(attn_head_dim),
                    ],
                    &alloc::format!("kv_cache.{cache_layer}.v"),
                );

                let (residual1, dense_taps) = gated_attention::append_with_history_policy(
                    &mut program,
                    mixer_input,
                    inv_dim,
                    eps,
                    ones,
                    inv_sqrt_attn_head_dim,
                    inv_attn_head_dim,
                    cos_new,
                    sin_new,
                    group_ones,
                    is_future,
                    |p, normed| history(p, layer, mixer_input, normed, cached_len),
                    group,
                    attention_sink,
                    rope_dims,
                    attn_head_dim,
                    attn_norm_weight,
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
                )?;
                layer_roots.push(LayerCacheRoots::DenseAttention((
                    dense_taps.rotated_k_new_first,
                    dense_taps.rotated_k_new_second,
                    dense_taps.k_pass,
                    dense_taps.v_new,
                )));
                let o_proj_out = dense_taps.o_proj_out;
                (residual1, None, Some(dense_taps), o_proj_out)
            }
            LayerKind::ShortConv => {
                return Err(TensorError::UnsupportedInBuilder {
                    builder: BUILDER,
                    feature: "a short convolution layer",
                });
            }
            LayerKind::Gdn => {
                let qkv_dim = 2 * ssm_key_dim + descriptor.ssm_inner_size;
                let fused = descriptor.fused_recurrent_projections;
                let (projections, conv_weight, conv_history_in) = if fused {
                    let projections = gdn_fused_projection_leaves(
                        &mut program,
                        layer,
                        embedding,
                        qkv_dim,
                        descriptor.ssm_inner_size,
                        descriptor.ssm_time_step_rank,
                    );
                    let (conv_weight, conv_history_in) =
                        gdn_conv_leaves(&mut program, layer, qkv_dim, descriptor.ssm_conv_kernel);
                    (projections, conv_weight, conv_history_in)
                } else {
                    let qkv =
                        gdn_projection_leaf(&mut program, layer, embedding, "attn_qkv", qkv_dim);
                    let gate = gdn_projection_leaf(
                        &mut program,
                        layer,
                        embedding,
                        "attn_gate",
                        descriptor.ssm_inner_size,
                    );
                    let (conv_weight, conv_history_in) =
                        gdn_conv_leaves(&mut program, layer, qkv_dim, descriptor.ssm_conv_kernel);
                    let beta = gdn_projection_leaf(
                        &mut program,
                        layer,
                        embedding,
                        "ssm_beta",
                        descriptor.ssm_time_step_rank,
                    );
                    let alpha = gdn_projection_leaf(
                        &mut program,
                        layer,
                        embedding,
                        "ssm_alpha",
                        descriptor.ssm_time_step_rank,
                    );
                    (
                        GdnInputProjections::Split {
                            qkv,
                            gate,
                            beta,
                            alpha,
                        },
                        conv_weight,
                        conv_history_in,
                    )
                };
                let ssm_dt_bias = input_leaf(
                    &mut program,
                    DType::FLOAT32,
                    alloc::vec![Extent::Static(descriptor.ssm_time_step_rank)],
                    &alloc::format!("blk.{layer}.ssm_dt.bias"),
                );
                let ssm_a = input_leaf(
                    &mut program,
                    DType::FLOAT32,
                    alloc::vec![Extent::Static(descriptor.ssm_time_step_rank)],
                    &alloc::format!("blk.{layer}.ssm_a"),
                );
                let ssm_norm_weight = input_leaf(
                    &mut program,
                    DType::FLOAT32,
                    alloc::vec![Extent::Static(head_v_dim)],
                    &alloc::format!("blk.{layer}.ssm_norm.weight"),
                );
                let ssm_out = input_leaf(
                    &mut program,
                    DType::FLOAT32,
                    alloc::vec![
                        Extent::Static(descriptor.ssm_inner_size),
                        Extent::Static(embedding),
                    ],
                    &alloc::format!("blk.{layer}.ssm_out.weight"),
                );
                let state_in = input_leaf(
                    &mut program,
                    DType::FLOAT32,
                    alloc::vec![
                        Extent::Static(descriptor.ssm_state_size),
                        Extent::Static(head_v_dim),
                        Extent::Static(descriptor.ssm_group_count),
                        Extent::Static(ssm_group),
                    ],
                    &alloc::format!("ssm_cache.{layer}.state"),
                );

                // `_with_taps` -- byte-identical program to
                // `append_delta_net_mixer` (that wrapper's own doc: "this
                // only reshapes the return value the shared builder already
                // computed"), so this is a diagnostic-only change, never a
                // production behaviour change.
                let (mixer_out, taps) = append_delta_net_mixer_with_taps_and_layout(
                    &mut program,
                    mixer_input,
                    inv_dim,
                    eps,
                    head_eps,
                    one,
                    inv_sqrt_key_dim,
                    inv_head_v_dim,
                    attn_norm_weight,
                    projections,
                    conv_weight,
                    conv_history_in,
                    ssm_dt_bias,
                    ssm_a,
                    ssm_norm_weight,
                    ssm_out,
                    state_in,
                    ssm_key_dim,
                    descriptor.ssm_inner_size,
                    descriptor.ssm_group_count,
                    ssm_group,
                    descriptor.ssm_conv_kernel,
                    descriptor.recurrent_output_gate,
                    descriptor.v_head_reordered,
                    descriptor.ssm_out_head_major,
                    None,
                    descriptor.prefill_width,
                )?;
                layer_roots.push(LayerCacheRoots::Ssm {
                    qkv_mixed: taps.qkv_mixed,
                    state_out: taps.state_out,
                    per_position_state_out: taps.per_position_state_out.clone(),
                    stage_conv_input,
                });
                let ssm_out_result = taps.ssm_out_result;
                (mixer_out, Some(taps), None, ssm_out_result)
            }
        };

        let residual_after_mixer = match (&hyper, attn_inject) {
            (Some(geometry), Some(inject)) => {
                // the mixer already adds its input back onto its output, and the
                // recurrent pre-residual tap is rank-one in the symbolic
                // single-step program ([embedding], not [tokens, embedding]):
                // subtract the input to get the per-token delta the combine takes.
                let mixer_delta = elementwise(
                    &mut program,
                    geometry.dtype,
                    ScalarOp::Subtract,
                    &[(mixer_out, "sd->sd"), (mixer_input, "sd->sd")],
                )?;
                append_hyper_connection_combine(
                    &mut program,
                    x,
                    mixer_delta,
                    inject,
                    geometry.inv_hc,
                    geometry.one,
                    geometry.two,
                    geometry.dtype,
                )?
            }
            (None, None) => mixer_out,
            _ => {
                return Err(TensorError::UnsupportedInBuilder {
                    builder: BUILDER,
                    feature: "a hyper-connection mix without an inject block",
                });
            }
        };
        let (ffn_input, ffn_norm_weight, ffn_inject) = match &hyper {
            Some(geometry) => {
                let (mixed, inject) = hyper_connection_layer_mix(
                    &mut program,
                    residual_after_mixer,
                    layer,
                    "hc_ffn",
                    geometry,
                )?;
                (mixed, None, Some(inject))
            }
            None => (residual_after_mixer, post_attention_norm_weight, None),
        };

        let expert_w_gate = input_leaf(
            &mut program,
            DType::FLOAT32,
            alloc::vec![
                Extent::Static(descriptor.expert_count),
                Extent::Static(embedding),
                Extent::Static(descriptor.expert_feed_forward),
            ],
            &alloc::format!("blk.{layer}.ffn_gate_exps.weight"),
        );
        let expert_w_up = input_leaf(
            &mut program,
            DType::FLOAT32,
            alloc::vec![
                Extent::Static(descriptor.expert_count),
                Extent::Static(embedding),
                Extent::Static(descriptor.expert_feed_forward),
            ],
            &alloc::format!("blk.{layer}.ffn_up_exps.weight"),
        );
        let expert_w_down = input_leaf(
            &mut program,
            DType::FLOAT32,
            alloc::vec![
                Extent::Static(descriptor.expert_count),
                Extent::Static(descriptor.expert_feed_forward),
                Extent::Static(embedding),
            ],
            &alloc::format!("blk.{layer}.ffn_down_exps.weight"),
        );
        let gate_inp_shexp = schedule.ffn.shared_expert_gate.then(|| {
            input_leaf(
                &mut program,
                DType::FLOAT32,
                alloc::vec![Extent::Static(embedding)],
                &alloc::format!("blk.{layer}.ffn_gate_inp_shexp.weight"),
            )
        });
        let gate_shexp = input_leaf(
            &mut program,
            DType::FLOAT32,
            alloc::vec![
                Extent::Static(embedding),
                Extent::Static(descriptor.expert_shared_feed_forward),
            ],
            &alloc::format!("blk.{layer}.ffn_gate_shexp.weight"),
        );
        let up_shexp = input_leaf(
            &mut program,
            DType::FLOAT32,
            alloc::vec![
                Extent::Static(embedding),
                Extent::Static(descriptor.expert_shared_feed_forward),
            ],
            &alloc::format!("blk.{layer}.ffn_up_shexp.weight"),
        );
        let down_shexp = input_leaf(
            &mut program,
            DType::FLOAT32,
            alloc::vec![
                Extent::Static(descriptor.expert_shared_feed_forward),
                Extent::Static(embedding),
            ],
            &alloc::format!("blk.{layer}.ffn_down_shexp.weight"),
        );

        let (
            ffn_out,
            moe_site,
            post_attention_norm_output,
            router_logits,
            routed_output,
            shared_output,
        ) = append_shared_expert_moe_ffn(
            &mut program,
            layer,
            ffn_input,
            ffn_norm_weight,
            inv_dim,
            eps,
            one,
            gate_inp,
            expert_w_gate,
            expert_w_up,
            expert_w_down,
            descriptor.expert_count,
            descriptor.expert_used_count,
            gate_inp_shexp,
            gate_shexp,
            up_shexp,
            down_shexp,
            schedule.ffn.activation,
            if prediction.is_none() { descriptor.routed_hadamard_block } else { 0 },
            descriptor.shared_gate_up_basis,
        )?;
        let residual = match (&hyper, ffn_inject) {
            (Some(geometry), Some(inject)) => append_hyper_connection_combine(
                &mut program,
                residual_after_mixer,
                ffn_out,
                inject,
                geometry.inv_hc,
                geometry.one,
                geometry.two,
                geometry.dtype,
            )?,
            (None, None) => elementwise(
                &mut program,
                DType::FLOAT32,
                ScalarOp::Add,
                &[(ffn_out, "sd->sd"), (residual_after_mixer, "sd->sd")],
            )?,
            _ => {
                return Err(TensorError::UnsupportedInBuilder {
                    builder: BUILDER,
                    feature: "a hyper-connection mix without an inject block",
                });
            }
        };
        let (block_input, post_mixer_residual, block_output) = match &hyper {
            Some(geometry) => (
                block_input,
                hyper_connection_stream_mean(&mut program, residual_after_mixer, geometry)?,
                hyper_connection_stream_mean(&mut program, residual, geometry)?,
            ),
            None => (block_input, mixer_out, residual),
        };
        layer_diagnostics.push(MoeLayerDiagnostics {
            block_input,
            ssm_taps,
            dense_attention_taps,
            mixer_output: mixer_output_pre_residual,
            post_mixer_residual,
            post_attention_norm_output,
            router_logits,
            routed_output,
            shared_output,
            stream_residual: residual,
            block_output,
        });
        x = residual;
        moe_sites.push(moe_site);
    }

    let normed_final = match &hyper {
        Some(geometry) if prediction.is_some() => {
            let block = descriptor.block_count;
            hyper_connection_head(
                &mut program,
                x,
                geometry,
                (
                    &alloc::format!("blk.{block}.nextn.hc_head_norm.weight"),
                    &alloc::format!("blk.{block}.nextn.hc_head_down.weight"),
                    &alloc::format!("blk.{block}.nextn.hc_head_up.weight"),
                ),
            )?
        }
        Some(geometry) => hyper_connection_head(
            &mut program,
            x,
            geometry,
            (
                "output_hc_norm.weight",
                "output_hc_down.weight",
                "output_hc_up.weight",
            ),
        )?,
        None => {
            let output_norm_weight = input_leaf(
                &mut program,
                DType::FLOAT32,
                alloc::vec![Extent::Static(embedding)],
                "output_norm.weight",
            );
            rmsnorm(&mut program, x, output_norm_weight, inv_dim, eps)?
        }
    };

    let normed_last = gather_last_row(
        &mut program,
        normed_final,
        prediction.is_some() || descriptor.last_row_only,
    );

    let lm_head = input_leaf(
        &mut program,
        DType::FLOAT32,
        alloc::vec![Extent::Static(embedding), Extent::Static(descriptor.vocab),],
        "output.weight",
    );
    let prefix;
    let projection = if output_rows == descriptor.vocab {
        "dv->sdv"
    } else {
        prefix = alloc::format!("d,v+0@{output_rows}->sdv");
        prefix.as_str()
    };
    let logits_product = elementwise(
        &mut program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[(normed_last, "sd->sdv"), (lm_head, projection)],
    )?;
    let logits = reduce(
        &mut program,
        DType::FLOAT32,
        ScalarOp::Add,
        ReduceInit::Zero,
        logits_product,
        "sdv->sdv",
        "sv->sdv",
    )?;

    Ok(ForwardProgram {
        program,
        logits,
        layer_roots,
        moe_sites: MoeSites(moe_sites),
        layer_residuals: Vec::new(),
        hidden: Some(normed_final),
        duplicate_head_roots: Vec::new(),
        layer_diagnostics,
        readouts: None,
    })
}
