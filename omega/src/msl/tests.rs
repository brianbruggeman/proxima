use alloc::vec;
use alloc::vec::Vec;

use proxima_numeric::DType;
#[cfg(any(feature = "metal-tiled-gemm", feature = "metal-grouped-gemm"))]
use proxima_numeric::float_layout::FloatLayout;
#[cfg(feature = "metal-grouped-gemm")]
use proxima_tensor::correct_packed_matmul_layouts;
#[cfg(feature = "metal-grouped-gemm")]
use proxima_tensor::spec::{
    Activation, ExpertGatingFunc, MoeFfnSpec, MoeProjectionStrategy, MoeRouter, append_moe_ffn,
    input_leaf, scalar_constant,
};
use proxima_tensor::{
    AxisTerm, Extent, IndexMap, Keep, Op, Reduce, ReduceInit, ScalarOp, TensorError, append, infer,
    map,
};

use super::*;

/// `proxima_tensor::bind` followed by [`lower`] under the same policy and Metal's [`executes`]:
/// the classifiers read the reduce schedule `lower` wrote, so every fixture op carries it.
pub(crate) fn bind(
    program: &[Op],
    shapes: &proxima_tensor::Shapes,
    outputs: &[NodeId],
    numeric_policy: NumericPolicy,
) -> Result<Vec<BoundOp>, TensorError> {
    let mut ops = proxima_tensor::bind(program, shapes, outputs, numeric_policy)?;
    lower(&mut ops, numeric_policy, &executes());
    Ok(ops)
}

#[cfg(feature = "metal-gathered-packed-row")]
#[test]
fn routed_projection_reads_activation_before_feature_loop() {
    let policy = NumericPolicy::llama_relaxed();
    let op = gathered_matmul_op(3, 8, 2048, 4096);
    let weight = op.operands()[0].0;
    let mut op = crate::fixture_format::reading_packed(op, weight, crate::lowering::Codec::Q4K);
    // One route broadcast across tokens keeps the token axis in the packed
    // fold. Independent short routes use the single-row schedule instead.
    let BoundOpKind::Reduce { operands, .. } = &mut op.kind else {
        panic!("gathered product must reduce");
    };
    operands[0].2.as_mut().expect("weight route").index_layout.strides[0] = 0;
    lower(core::slice::from_mut(&mut op), policy, &executes());
    let source = emit(&op, policy).expect("routed projection").source;
    let (_, after_read) = source
        .split_once("other_base[s] + k * other_stride")
        .expect("one activation per token and lane");
    let (before_weight, _) = after_read
        .split_once("weight_base[q] + weight_expert_base[s] + k")
        .expect("weight uses the current route");
    assert!(before_weight.contains("for (int q = 0;"));
    assert!(source.contains("constexpr long other_stride = 1L;"));
    let BoundOpKind::Reduce { operands, .. } = &mut op.kind else {
        panic!("gathered product must reduce");
    };
    operands[1].1.strides[2] = 2;
    let strided = emit(&op, policy).expect("strided activation").source;
    assert!(strided.contains("long other_stride = u.operand_strides[1][2];"));
    assert!(!strided.contains("constexpr long other_stride"));
}

#[test]
fn packed_store_folds_only_contiguous_output_axes() {
    use crate::fixture_format::reading_packed;
    let mut program = Vec::new();
    let mut input = |shape: &[u32]| {
        append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: shape.iter().copied().map(Extent::Static).collect(),
                name: None,
            },
        )
    };
    let weight = input(&[8, 64, 512]);
    let activation = input(&[512]);
    let bias = input(&[8, 64]);
    let product = append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Multiply,
            operands: vec![
                (weight, IndexMap::Affine(map::projection(3, &[0, 1, 2]))),
                (activation, IndexMap::Affine(map::projection(3, &[2]))),
            ],
            name: None,
        },
    );
    let result = append(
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
    let policy = NumericPolicy::llama_relaxed();
    let shapes = infer(&program, &[]).expect("shapes");
    let op = bind(&program, &shapes, &[result], policy)
        .expect("bind")
        .remove(0);
    let codec = crate::lowering::Codec::Q4K;
    let mut op = reading_packed(op, weight, codec);
    lower(core::slice::from_mut(&mut op), policy, &executes());
    assert_eq!(crate::lowering::flat_store_axis(&op), Some(1), "{op:?}");
    let direct = "long out_offset = u.out_base + flat * u.out_strides[1]";
    assert!(emit(&op, policy).expect("dense").source.contains(direct));
    let BoundOpKind::Reduce { out_layout, .. } = &mut op.kind else {
        unreachable!()
    };
    out_layout.strides[0] += 1;
    assert_eq!(crate::lowering::flat_store_axis(&op), None);
    assert!(!emit(&op, policy).expect("padded").source.contains(direct));

    let fused = append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Add,
            operands: vec![
                (result, IndexMap::Affine(map::projection(2, &[0, 1]))),
                (bias, IndexMap::Affine(map::projection(2, &[0, 1]))),
            ],
            name: None,
        },
    );
    let shapes = infer(&program, &[]).expect("fused shapes");
    let op = bind(&program, &shapes, &[fused], policy)
        .expect("fused bind")
        .remove(0);
    let mut op = reading_packed(op, weight, codec);
    lower(core::slice::from_mut(&mut op), policy, &executes());
    let source = emit(&op, policy).expect("dense bias").source;
    assert!(source.contains(direct));
    assert!(source.contains("flat * u.epilogue_operand_strides[0][1]"));
    assert!(!source.contains("long lane_coord["));
    let BoundOpKind::Reduce {
        epilogue_operands, ..
    } = &mut op.kind
    else {
        unreachable!()
    };
    epilogue_operands[0].1.strides[0] += 1;
    assert_eq!(crate::lowering::flat_store_axis(&op), None);
    let source = emit(&op, policy).expect("padded bias").source;
    assert!(source.contains("long lane_coord["));
    assert!(!source.contains(direct));
}

#[test]
fn packed_features_preserve_token_axes_and_padded_fallback() {
    use crate::fixture_format::reading_packed;
    let mut program = Vec::new();
    let mut input = |shape: &[u32]| {
        append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: shape.iter().copied().map(Extent::Static).collect(),
                name: None,
            },
        )
    };
    let weight = input(&[8, 64, 512]);
    let activation = input(&[3, 512]);
    let bias = input(&[3, 8, 64]);
    let product = append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Multiply,
            operands: vec![
                (weight, IndexMap::Affine(map::projection(4, &[1, 2, 3]))),
                (activation, IndexMap::Affine(map::projection(4, &[0, 3]))),
            ],
            name: None,
        },
    );
    let result = append(
        &mut program,
        Op::Reduce(Reduce {
            dtype: DType::FLOAT32,
            body: ScalarOp::Add,
            init: ReduceInit::Zero,
            operand: product,
            in_map: IndexMap::Affine(map::projection(4, &[0, 1, 2, 3])),
            out_map: IndexMap::Affine(map::projection(4, &[0, 1, 2])),
            keep: Keep::Reduce,
            name: None,
        }),
    );
    let policy = NumericPolicy::llama_relaxed();
    let shapes = infer(&program, &[]).expect("shapes");
    let op = bind(&program, &shapes, &[result], policy)
        .expect("bind")
        .remove(0);
    let codec = crate::lowering::Codec::Q4K;
    let mut op = reading_packed(op, weight, codec);
    lower(core::slice::from_mut(&mut op), policy, &executes());
    assert_eq!(crate::lowering::flat_feature_axis(&op), Some(2), "{op:?}");
    let direct = "feature_coord[q][2] = remaining;";
    let knobs = EmitKnobs::default().with_tiled_gemm_disable(vec![codec]);
    let kernel = emit_with_knobs(&op, policy, &knobs).expect("multi-row");
    assert!(kernel.source.contains(direct), "{}", kernel.source);
    let BoundOpKind::Reduce { out_layout, .. } = &mut op.kind else {
        unreachable!()
    };
    out_layout.strides[1] += 1;
    assert_eq!(crate::lowering::flat_feature_axis(&op), None);
    let padded = emit_with_knobs(&op, policy, &knobs).expect("padded multi-row");
    assert!(!padded.source.contains(direct));

    let fused = append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Add,
            operands: vec![
                (result, IndexMap::Affine(map::projection(3, &[0, 1, 2]))),
                (bias, IndexMap::Affine(map::projection(3, &[0, 1, 2]))),
            ],
            name: None,
        },
    );
    let shapes = infer(&program, &[]).expect("fused shapes");
    let op = bind(&program, &shapes, &[fused], policy)
        .expect("fused bind")
        .remove(0);
    let mut op = reading_packed(op, weight, codec);
    lower(core::slice::from_mut(&mut op), policy, &executes());
    assert_eq!(crate::lowering::flat_feature_axis(&op), Some(2));
    let kernel = emit_with_knobs(&op, policy, &knobs).expect("dense bias");
    assert!(kernel.source.contains(direct));
    let BoundOpKind::Reduce { epilogue_operands, .. } = &mut op.kind else {
        unreachable!()
    };
    epilogue_operands[0].1.strides[1] += 1;
    assert_eq!(crate::lowering::flat_feature_axis(&op), None);
    let fallback = emit_with_knobs(&op, policy, &knobs).expect("padded bias");
    assert!(!fallback.source.contains(direct));
}

fn terminal(program: &[Op]) -> NodeId {
    NodeId((program.len() - 1) as u32)
}

pub(crate) fn elementwise_tanh_op(extent: u32) -> BoundOp {
    let mut program = Vec::new();
    let source = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![Extent::Static(extent)],
            name: None,
        },
    );
    append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Tanh,
            operands: vec![(source, IndexMap::Affine(map::projection(1, &[0])))],
            name: None,
        },
    );
    let shapes = infer(&program, &[]).expect("elementwise infers");
    bind(
        &program,
        &shapes,
        &[terminal(&program)],
        NumericPolicy::default(),
    )
    .expect("elementwise lowers")
    .into_iter()
    .next()
    .expect("one bound emitted")
}

/// A stacked down projection folded over its selected axis in the same reduce:
/// iteration axes are `(sequence, selected, reduction, rows)`, the route moves
/// along `selected` (a reduced axis), the activation is one `[sequence,
/// selected, reduction]` row per selected expert, and the output is
/// `[sequence, rows]`.
pub(crate) fn selection_folded_matmul_op(
    sequence: u32,
    selected: u32,
    experts: u32,
    rows: u32,
    k: u32,
) -> BoundOp {
    let mut program = Vec::new();
    let weight = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![
                Extent::Static(experts),
                Extent::Static(rows),
                Extent::Static(k),
            ],
            name: None,
        },
    );
    let route = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![Extent::Static(sequence), Extent::Static(selected)],
            name: None,
        },
    );
    let activation = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![
                Extent::Static(sequence),
                Extent::Static(selected),
                Extent::Static(k),
            ],
            name: None,
        },
    );
    let product = append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Multiply,
            operands: vec![
                (
                    weight,
                    IndexMap::Computed {
                        indices: route,
                        index_map: map::projection(4, &[0, 1]),
                        base: map::IndexPattern {
                            iter_rank: 4,
                            axes: vec![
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
                    },
                ),
                (activation, IndexMap::Affine(map::projection(4, &[0, 1, 2]))),
            ],
            name: None,
        },
    );
    append(
        &mut program,
        Op::Reduce(Reduce {
            dtype: DType::FLOAT32,
            body: ScalarOp::Add,
            init: ReduceInit::Zero,
            operand: product,
            in_map: IndexMap::Affine(map::projection(4, &[0, 1, 2, 3])),
            out_map: IndexMap::Affine(map::projection(4, &[0, 3])),
            keep: Keep::Reduce,
            name: None,
        }),
    );
    let shapes = infer(&program, &[]).expect("selection folded matmul infers");
    bind(
        &program,
        &shapes,
        &[terminal(&program)],
        NumericPolicy::default(),
    )
    .expect("selection folded matmul lowers")
    .into_iter()
    .next()
    .expect("one fused bound emitted")
}

pub(crate) fn gathered_matmul_op(tokens: u32, experts: u32, rows: u32, k: u32) -> BoundOp {
    let mut program = Vec::new();
    let weight = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![
                Extent::Static(experts),
                Extent::Static(rows),
                Extent::Static(k),
            ],
            name: None,
        },
    );
    let route = append(
        &mut program,
        Op::Input {
            dtype: DType::INT32,
            shape: vec![Extent::Static(tokens)],
            name: None,
        },
    );
    let activation = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![Extent::Static(tokens), Extent::Static(k)],
            name: None,
        },
    );
    let product = append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Multiply,
            operands: vec![
                (
                    weight,
                    IndexMap::Computed {
                        indices: route,
                        index_map: map::projection(3, &[0]),
                        base: map::IndexPattern {
                            iter_rank: 3,
                            axes: vec![
                                map::AxisIndex::default(),
                                map::AxisIndex {
                                    terms: core::iter::once(AxisTerm::projection(1)).collect(),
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
                    },
                ),
                (activation, IndexMap::Affine(map::projection(3, &[0, 2]))),
            ],
            name: None,
        },
    );
    append(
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
    let shapes = infer(&program, &[]).expect("gathered matmul infers");
    bind(
        &program,
        &shapes,
        &[terminal(&program)],
        NumericPolicy::default(),
    )
    .expect("gathered matmul lowers")
    .into_iter()
    .next()
    .expect("one fused bound emitted")
}

#[cfg(feature = "metal-grouped-gemm")]
pub(crate) fn stacked_moe_layers(
    layers: u32,
    sequence: u32,
    experts: u32,
    selected: u32,
    embedding: u32,
    hidden: u32,
) -> Vec<BoundOp> {
    let mut program = Vec::new();
    let mut leaf = |shape: Vec<u32>, name: &str| {
        input_leaf(
            &mut program,
            DType::FLOAT32,
            shape.into_iter().map(Extent::Static).collect(),
            name,
        )
    };
    let mut hidden_states = leaf(vec![sequence, embedding], "x");
    let mut weights = Vec::new();
    let mut layer_inputs = Vec::new();
    for layer in 0..layers {
        let logits = leaf(vec![sequence, experts], &format!("logits_{layer}"));
        let expert_w_gate = leaf(
            vec![experts, embedding, hidden],
            &format!("expert_w_gate_{layer}"),
        );
        let expert_w_up = leaf(
            vec![experts, embedding, hidden],
            &format!("expert_w_up_{layer}"),
        );
        let expert_w_down = leaf(
            vec![experts, hidden, embedding],
            &format!("expert_w_down_{layer}"),
        );
        weights.extend([expert_w_gate, expert_w_up, expert_w_down]);
        layer_inputs.push((logits, expert_w_gate, expert_w_up, expert_w_down));
    }
    let ones = scalar_constant(&mut program, 1.0);
    for (layer, (logits, expert_w_gate, expert_w_up, expert_w_down)) in
        layer_inputs.into_iter().enumerate()
    {
        let moe_spec = MoeFfnSpec {
            router: MoeRouter::Logits(logits),
            expert_w_gate,
            expert_w_up,
            expert_w_down,
            expert_count: experts,
            expert_used_count: selected,
            ones,
            gating: ExpertGatingFunc::Softmax,
            expert_bias: None,
            expert_scale: None,
            activation: Activation::Silu,
            strategy: MoeProjectionStrategy::Stacked,
        };
        let (output, _site) = append_moe_ffn(&mut program, layer as u32, hidden_states, &moe_spec)
            .expect("stacked routed ffn lowers");
        hidden_states = output;
    }
    let shapes = infer(&program, &[]).expect("stacked routed ffn infers");
    let dense = Vec::new();
    let blocks: Vec<proxima_tensor::QuantizedBlock> = proxima_tensor::block_node_ids(&program)
        .iter()
        .map(|node| {
            if weights.contains(node) {
                proxima_tensor::QuantizedBlock::Packed {
                    codec: Codec::Q8_0,
                    bytes: &[],
                }
            } else {
                proxima_tensor::QuantizedBlock::from(dense.as_slice())
            }
        })
        .collect();
    let mut bound = proxima_tensor::bind::bind_with_leaf_formats(
        &program,
        &shapes,
        &[hidden_states],
        &proxima_tensor::bind::LeafFormats::from_blocks(&program, &blocks),
        NumericPolicy::default(),
    )
    .expect("stacked routed ffn binds");
    correct_packed_matmul_layouts(&mut bound)
        .expect("packed operands address at their native layout");
    lower(&mut bound, NumericPolicy::default(), &executes());
    bound
}

/// Same shape as `matmul_op` but with a caller-chosen reduce op, so a
/// test can hold the fused `weight * activation` body fixed and vary only
/// `reduce_op` — the one axis [`is_plain_product_reduce`] gates on beyond
/// the body shape itself.
pub(crate) fn matmul_op_with_reduce(m: u32, k: u32, n: u32, reduce_op: ScalarOp) -> BoundOp {
    let mut program = Vec::new();
    let lhs = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![Extent::Static(m), Extent::Static(k)],
            name: None,
        },
    );
    let rhs = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![Extent::Static(k), Extent::Static(n)],
            name: None,
        },
    );
    let product = append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Multiply,
            operands: vec![
                (lhs, IndexMap::Affine(map::projection(3, &[0, 2]))),
                (rhs, IndexMap::Affine(map::projection(3, &[2, 1]))),
            ],
            name: None,
        },
    );
    append(
        &mut program,
        Op::Reduce(Reduce {
            dtype: DType::FLOAT32,
            body: reduce_op,
            init: ReduceInit::Zero,
            operand: product,
            in_map: IndexMap::Affine(map::projection(3, &[0, 1, 2])),
            out_map: IndexMap::Affine(map::projection(3, &[0, 1])),
            keep: Keep::Reduce,
            name: Some("matmul_reduce".into()),
        }),
    );
    let shapes = infer(&program, &[]).expect("matmul infers");
    bind(
        &program,
        &shapes,
        &[terminal(&program)],
        NumericPolicy::default(),
    )
    .expect("matmul lowers")
    .into_iter()
    .next()
    .expect("one fused bound emitted")
}

#[cfg(any(feature = "metal-tiled-gemm", feature = "metal-grouped-gemm"))]
pub(super) fn default_dequant_target() -> FloatLayout {
    GroupedGemmFormats::granted_by(&crate::msl::with_contraction_grants_for(
        proxima_tensor::Executes::BASE,
        &crate::msl::EmitKnobs::default(),
    ))
    .expect("the metal grant names a scalar mma operand")
    .dequant_out
}

/// Same shape as `matmul_op` (`lhs=[features,k]` weight,
/// `rhs=[k,tokens]` activation), but with the out_map listing the TOKEN
/// axis before the feature axis -- `output_axes = [1, 0]` instead of
/// `matmul_op`'s `[0, 1]`. This is the convention every real matmul in
/// `proxima-tensor/src/spec.rs` follows (`"sg->sdg"`, `"so->sugdo"`,
/// ...: token/sequence letters listed first, the weight's own letters
/// last) and [`lowered_tiled_block`]'s own doc names as load-bearing for
/// `native_packed_layout`'s packed-stride reconstruction — `matmul_op`'s
/// own `[0, 1]` order fails that check by construction, so the tiled
/// path needs its own fixture rather than reusing `matmul_op` (which
/// several PRE-EXISTING structural tests already pin to its current
/// order).
pub(crate) fn tiled_gemm_op(tokens: u32, k: u32, features: u32) -> BoundOp {
    let mut program = Vec::new();
    let lhs = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![Extent::Static(features), Extent::Static(k)],
            name: None,
        },
    );
    let rhs = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![Extent::Static(k), Extent::Static(tokens)],
            name: None,
        },
    );
    let product = append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Multiply,
            operands: vec![
                (lhs, IndexMap::Affine(map::projection(3, &[0, 2]))),
                (rhs, IndexMap::Affine(map::projection(3, &[2, 1]))),
            ],
            name: None,
        },
    );
    append(
        &mut program,
        Op::Reduce(Reduce {
            dtype: DType::FLOAT32,
            body: ScalarOp::Add,
            init: ReduceInit::Zero,
            operand: product,
            in_map: IndexMap::Affine(map::projection(3, &[0, 1, 2])),
            out_map: IndexMap::Affine(map::projection(3, &[1, 0])),
            keep: Keep::Reduce,
            name: Some("tiled_gemm".into()),
        }),
    );
    let shapes = infer(&program, &[]).expect("tiled gemm op infers");
    bind(
        &program,
        &shapes,
        &[terminal(&program)],
        NumericPolicy::default(),
    )
    .expect("tiled gemm op lowers")
    .into_iter()
    .next()
    .expect("one fused bound emitted")
}

/// A single 1-D input folded fully to a scalar via `Add` — the plain
/// shape the reduce length gate in `lower` reasons about, without
/// `matmul_op`'s fused elementwise-multiply step muddying which reduce
/// length is under test.
pub(crate) fn single_axis_sum_op(reduce_len: u32) -> BoundOp {
    let mut program = Vec::new();
    let source = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![Extent::Static(reduce_len)],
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
    let shapes = infer(&program, &[]).expect("single-axis sum infers");
    bind(
        &program,
        &shapes,
        &[terminal(&program)],
        NumericPolicy::default(),
    )
    .expect("single-axis sum lowers")
    .into_iter()
    .next()
    .expect("one bound emitted")
}

pub(crate) fn rowwise_sum_op(outputs: u32, reduce_len: u32) -> BoundOp {
    sum_op_keeping(outputs, reduce_len, &[0])
}

/// A sum over both axes of an `[rows, cols]` input: one output, two reduced axes.
pub(crate) fn plane_sum_op(rows: u32, cols: u32) -> BoundOp {
    sum_op_keeping(rows, cols, &[])
}

fn sum_op_keeping(outputs: u32, reduce_len: u32, kept: &[u16]) -> BoundOp {
    let mut program = Vec::new();
    let source = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![Extent::Static(outputs), Extent::Static(reduce_len)],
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
            in_map: IndexMap::Affine(map::projection(2, &[0, 1])),
            out_map: IndexMap::Affine(map::projection(2, kept)),
            keep: Keep::Reduce,
            name: None,
        }),
    );
    let shapes = infer(&program, &[]).expect("row-wise sum infers");
    bind(
        &program,
        &shapes,
        &[terminal(&program)],
        NumericPolicy::default(),
    )
    .expect("row-wise sum lowers")
    .into_iter()
    .next()
    .expect("one bound emitted")
}

pub(super) fn stacked_gathered_matmul_op(
    sequence: u32,
    selected: u32,
    experts: u32,
    rows: u32,
    k: u32,
    activation_per_selected: bool,
) -> BoundOp {
    let mut program = Vec::new();
    let weight = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![
                Extent::Static(experts),
                Extent::Static(rows),
                Extent::Static(k),
            ],
            name: None,
        },
    );
    let route = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![Extent::Static(sequence), Extent::Static(selected)],
            name: None,
        },
    );
    let activation_shape = if activation_per_selected {
        vec![
            Extent::Static(sequence),
            Extent::Static(selected),
            Extent::Static(k),
        ]
    } else {
        vec![Extent::Static(sequence), Extent::Static(k)]
    };
    let activation = append(
        &mut program,
        Op::Input {
            dtype: DType::FLOAT32,
            shape: activation_shape,
            name: None,
        },
    );
    let activation_map = if activation_per_selected {
        map::projection(4, &[0, 1, 3])
    } else {
        map::projection(4, &[0, 3])
    };
    let product = append(
        &mut program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Multiply,
            operands: vec![
                (
                    weight,
                    IndexMap::Computed {
                        indices: route,
                        index_map: map::projection(4, &[0, 1]),
                        base: map::IndexPattern {
                            iter_rank: 4,
                            axes: vec![
                                map::AxisIndex::default(),
                                map::AxisIndex {
                                    terms: core::iter::once(AxisTerm::projection(2)).collect(),
                                    offset: 0,
                                    len: None,
                                },
                                map::AxisIndex {
                                    terms: core::iter::once(AxisTerm::projection(3)).collect(),
                                    offset: 0,
                                    len: None,
                                },
                            ],
                        },
                        gathered_dim: 0,
                    },
                ),
                (activation, IndexMap::Affine(activation_map)),
            ],
            name: None,
        },
    );
    append(
        &mut program,
        Op::Reduce(Reduce {
            dtype: DType::FLOAT32,
            body: ScalarOp::Add,
            init: ReduceInit::Zero,
            operand: product,
            in_map: IndexMap::Affine(map::projection(4, &[0, 1, 2, 3])),
            out_map: IndexMap::Affine(map::projection(4, &[0, 1, 2])),
            keep: Keep::Reduce,
            name: None,
        }),
    );
    let shapes = infer(&program, &[]).expect("stacked gathered matmul infers");
    bind(
        &program,
        &shapes,
        &[terminal(&program)],
        NumericPolicy::default(),
    )
    .expect("stacked gathered matmul lowers")
    .into_iter()
    .next()
    .expect("one fused bound emitted")
}

// These projections exercise the below-threshold routed matvec. A build
// without tiled kernels has no threshold of its own to classify them.
fn route_facts() -> proxima_tensor::Executes {
    let facts = executes();
    if facts.contraction.is_some() {
        facts
    } else {
        facts.with_packed_row_references(&[(
            proxima_numeric::block_layout::BlockLayout::Q4_K,
            proxima_tensor::PackedRowReference::SubBlock,
        )])
            .with_contraction(proxima_tensor::ContractionLimits::new(u64::MAX, u64::MAX))
    }
}

fn emit_route(op: &BoundOp, policy: NumericPolicy) -> Result<Kernel, EmitError> {
    if executes().contraction.is_some() {
        return emit(op, policy);
    }
    // Render the explicit fixture schedule without re-lowering against
    // the host build's absent contraction limits.
    emit_and_classify::emit_inner_with_mma_selection(
        op, policy, &emit_and_classify::ambient_knobs(), false,
        emit_and_classify::AttentionKernelChoice::legacy(),
    )
}

#[test]
fn affine_route_reuses_only_a_proven_shared_activation() {
    use proxima_numeric::{block_layout::BlockLayout, float_layout::FloatLayout};
    let policy = NumericPolicy::llama_relaxed();
    for bits in [6, 8] {
        let layout = BlockLayout::group_affine(bits, 64, FloatLayout::BF16).unwrap();
        for (routes, shared) in [(8, true), (3, false)] {
            let op = stacked_gathered_matmul_op(3, routes, 16, 2048, 512, true);
            let weight = op.operands()[0].0;
            let codec = crate::lowering::Codec::Block(layout);
            let mut packed = crate::fixture_format::reading_packed(op, weight, codec);
            lower(core::slice::from_mut(&mut packed), policy, &route_facts());
            let source = emit_route(&packed, policy).expect("affine projection").source;
            assert_eq!(crate::lowering::factor_routed_affine(&packed, policy), shared);
            assert!(!crate::lowering::factor_routed_affine(
                &packed, policy.with_reassociation(false)
            ));
            assert!(!crate::lowering::factor_routed_affine(&packed, NumericPolicy::bit_exact()));
            assert_eq!(source.contains("other_base[0] + r"), shared);
            assert_eq!(source.contains("xsum +="), shared);
            assert!(source.contains("uint wave ="));
            if !cfg!(feature = "metal-reduction-literal") {
                assert!(source.contains("passes = uint(u.reduction_total)"));
            }
            if shared {
                assert!(source.contains("origin_plane + q *"));
            }
        }
    }
}

#[test]
fn shared_route_only_for_complete_power_of_two_feature_groups() {
    let policy = NumericPolicy::llama_relaxed();
    for per_route in [false, true] {
        for (routes, rows, shared) in [(8, 512, true), (4, 512, true), (8, 510, false), (3, 512, false)] {
            let op = stacked_gathered_matmul_op(3, routes, 16, rows, 512, per_route);
            let weight = op.operands()[0].0;
            let mut packed = crate::fixture_format::reading_packed(op, weight, crate::lowering::Codec::Q5K);
            lower(core::slice::from_mut(&mut packed), policy, &route_facts());
            assert_eq!(crate::lowering::shared_route_axes(&packed).is_some(), shared, "{routes}x{rows}");
            let source = emit_route(&packed, policy).expect("routed projection").source;
            assert_eq!(source.contains("long origin["), shared);
            if shared {
                let (_, setup) = source.split_once("long origin[").expect("shared coordinates");
                let (before, after) = setup.split_once("for (int q = 0;").expect("row loop");
                assert!(before.contains("gather_idx0"));
                assert!(before.contains("u.gather_extent[0]"));
                assert!(!after.contains("gather_idx0"));
            }
        }
    }
}

#[test]
fn shared_route_sweeps_cover_the_rectangle_once() {
    let policy = NumericPolicy::llama_relaxed();
    for (positions, selected) in [(3, 8), (2, 4), (1, 8), (9, 8)] {
        let op = stacked_gathered_matmul_op(positions, selected, 16, 512, 2048, true);
        let weight = op.operands()[0].0;
        let mut packed = crate::fixture_format::reading_packed(op, weight, crate::lowering::Codec::Q4K);
        lower(core::slice::from_mut(&mut packed), policy, &route_facts());
        let plan = crate::lowering::routed_feature_tile(&packed);
        assert_eq!(plan.is_some(), matches!(positions, 2 | 3), "{positions}x{selected}");
        let source = emit_route(&packed, policy).expect("projection").source;
        assert_eq!(source.contains("uint route_tile ="), plan.is_some());
        if plan.is_some() {
            // Each 2048-element row holds eight 144-byte blocks.
            assert_eq!(crate::lowering::routed_row_bytes(&packed), Some(1152));
            assert!(source.contains("blk_ptr[1] = blk_ptr[0] + 1UL * 1152UL"));
            assert!(!source.contains("(int)weight_base"));
        }
        let Some((routes, features, tile)) = plan else { continue };
        let rows = packed.packed_row_simdgroup_rows.expect("rows");
        assert_eq!(routes, positions * selected);
        assert_eq!(features, 512);
        assert!(tile.is_multiple_of(rows));
        let mut seen = vec![false; (features * routes) as usize];
        for linear in (0..routes * features).step_by(rows as usize) {
            let group = linear / tile;
            let first = (group % routes) * features + (group / routes) * tile + linear % tile;
            for i in first..first + rows {
                assert!(!core::mem::replace(&mut seen[i as usize], true));
            }
        }
        assert!(seen.into_iter().all(core::convert::identity));
    }
}

#[test]
fn wide_routed_prefill_needs_independent_routes_and_complete_features() {
    use proxima_numeric::block_layout::BlockLayout;
    let facts = executes().with_contraction(proxima_tensor::ContractionLimits::new(u64::MAX, u64::MAX));
    let policy = NumericPolicy::llama_relaxed();
    let codec = crate::lowering::Codec::Block(BlockLayout::group_affine(6, 128, affine_scale::prefix(size_of::<u16>())).unwrap());
    for (positions, ranks, features, widened) in [
        (22, 8, 2048, true), (8, 8, 2048, false), (22, 3, 2048, false), (22, 8, 510, false),
    ] {
        let op = stacked_gathered_matmul_op(positions, ranks, 256, features, 512, true);
        let weight = op.operands()[0].0;
        let mut packed = crate::fixture_format::reading_packed(op, weight, codec);
        lower(core::slice::from_mut(&mut packed), policy, &facts);
        let expected = facts.packed_rows.map(|n| if widened { n * 2 } else { n });
        assert_eq!(packed.packed_row_simdgroup_rows, expected, "{positions}x{ranks}x{features}");
        assert_eq!(packed.packed_row_rows, expected);
        assert_eq!(crate::lowering::shared_route_axes(&packed).is_some(), ranks == 8 && features == 2048);
    }
}

#[path = "../../tests/fixture_format/scale.rs"]
mod affine_scale;

#[test]
fn reduction_reads_the_producer_width_and_separates_pipeline_keys() {
    let mut op = rowwise_sum_op(4, 2048);
    let policy = NumericPolicy::default();
    lower(core::slice::from_mut(&mut op), policy, &executes());
    let mut knobs = EmitKnobs::default();
    let plain = elementwise_addressing_cache_token(&op, &knobs);
    let output = type_token(op.node, op.dtype).unwrap();
    let mut checked = false;
    for format in proxima_numeric::NumericFormat::ALL {
        let Some(dtype) = format.to_dtype() else { continue };
        let Some(input) = device_scalar_token(dtype) else { continue };
        if input == output {
            continue;
        }
        knobs.operand_dtypes.insert(op.operands()[0].0, dtype);
        assert_ne!(plain, elementwise_addressing_cache_token(&op, &knobs));
        let source = emit_with_knobs(&op, policy, &knobs).unwrap().source;
        assert!(source.contains(&format!("device const {input}* in0")), "{source}");
        assert!(source.contains(&format!("device {output}* out")), "{source}");
        checked = true;
    }
    assert!(checked);
}

#[test]
fn elementwise_cache_separates_strided_views_at_the_offset_limit() {
    let mut view = elementwise_tanh_op(3);
    let knobs = EmitKnobs::default();
    let token = |op: &BoundOp| elementwise_addressing_cache_token(op, &knobs).unwrap();
    let mut at = |base| {
        let BoundOpKind::Elementwise { operands, .. } = &mut view.kind else {
            unreachable!()
        };
        operands[0].1.base = base;
        operands[0].1.strides[0] = 2;
        lower(core::slice::from_mut(&mut view), NumericPolicy::default(), &executes());
        token(&view)
    };
    let last = i64::from(u32::MAX) - 4;
    assert_eq!(at(0), at(last));
    assert_ne!(at(last), at(last + 1));
}

#[test]
fn serial_offsets_cover_gathered_rows_without_narrowing_fault_checks() {
    let mut op = gathered_matmul_op(3, 8, 4, 5);
    let source = |op: &BoundOp, enabled| {
        let knobs = EmitKnobs::default().with_coord_index32(enabled);
        emit_with_knobs(op, NumericPolicy::default(), &knobs).unwrap().source
    };
    let narrow = source(&op, true);
    assert!(narrow.contains("uint off0 ="), "{narrow}");
    assert!(narrow.contains("long fetched0 ="), "{narrow}");
    assert!(narrow.contains("atomic_fetch_max_explicit"), "{narrow}");
    assert!(source(&op, false).contains("long off0 ="));
    let BoundOpKind::Reduce { operands, .. } = &mut op.kind else {
        unreachable!()
    };
    let lookup = operands[0].2.as_mut().unwrap();
    lookup.element_stride = i64::from(u32::MAX);
    assert!(!crate::lowering::serial_offsets_fit(&op));
    assert!(source(&op, true).contains("long off0 ="));
}
