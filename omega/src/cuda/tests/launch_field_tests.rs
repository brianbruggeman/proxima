//! `lower` writes the launch fields CUDA's own helpers decide today: the lane-major layout and
//! block width, the MoE and attention block widths, the row-tile rows and the multiprocessor-fill
//! split. Each case is held against the helper it replaces, across both dialects, a device with
//! no probed multiprocessors and one with 36, and the default, relaxed and bit-exact policies; the
//! grid and extra outputs `extent_fields` returns for the same lowered op are pinned as literals,
//! so the table survives the helpers' deletion.

use proxima_tensor::Lookup;

use super::*;

const PROBED: EmitDevice = SPLIT_DEVICE;

struct Case {
    name: String,
    op: BoundOp,
}

struct AttentionShape {
    operands: u32,
    cached_key_rows: u64,
    head_dim: u64,
    rotary_dim: u64,
    query_rows: u64,
    query_groups: u64,
    kv_heads: u64,
    planes: ScorePlanes,
    sink: bool,
}

/// What the cases borrow from ops the helpers above bind, so no format is spelled here: the
/// element type of an elementwise op and the packed weight format of a matvec.
struct Borrowed {
    dtype: DType,
    packed: Codec,
}

impl Borrowed {
    fn from_ops(elementwise: &BoundOp, matvec: &BoundOp) -> Self {
        Self {
            dtype: elementwise.dtype,
            packed: matvec
                .operand_formats()
                .flatten()
                .next()
                .expect("the matvec binds one packed weight operand"),
        }
    }
}

fn attention_case(shape: &AttentionShape) -> BoundOp {
    let mut kind = attention_kind(
        shape.operands,
        shape.cached_key_rows,
        shape.head_dim,
        shape.rotary_dim,
    );
    let BoundOpKind::CachedAttention {
        query_rows,
        new_key_rows,
        kv_heads,
        query_groups,
        new_upper_inclusive,
        planes,
        attention_sink,
        ..
    } = &mut kind
    else {
        unreachable!("attention_kind always builds a CachedAttention kind");
    };
    *query_rows = shape.query_rows;
    *new_key_rows = shape.query_rows;
    *new_upper_inclusive = shape.query_rows as i64;
    *kv_heads = shape.kv_heads;
    *query_groups = shape.query_groups;
    *planes = shape.planes;
    *attention_sink = shape.sink;
    BoundOp {
        extents: vec![
            shape.query_rows,
            shape.kv_heads,
            shape.query_groups,
            shape.head_dim,
        ],
        ..attention_op_with(kind)
    }
}

fn decode_attention(head_dim: u64, groups: u64) -> BoundOp {
    attention_case(&AttentionShape {
        operands: 9,
        cached_key_rows: 500,
        head_dim,
        rotary_dim: head_dim,
        query_rows: 1,
        query_groups: groups,
        kv_heads: 8,
        planes: ScorePlanes::Paired,
        sink: false,
    })
}

fn tiled_attention(head_dim: u64, groups: u64) -> BoundOp {
    attention_case(&AttentionShape {
        operands: 9,
        cached_key_rows: 500,
        head_dim,
        rotary_dim: head_dim,
        query_rows: 64,
        query_groups: groups,
        kv_heads: 2,
        planes: ScorePlanes::Paired,
        sink: false,
    })
}

fn static_attention(head_dim: u64, groups: u64) -> BoundOp {
    attention_case(&AttentionShape {
        operands: 8,
        cached_key_rows: 0,
        head_dim,
        rotary_dim: head_dim,
        query_rows: 1,
        query_groups: groups,
        kv_heads: 8,
        planes: ScorePlanes::Paired,
        sink: false,
    })
}

fn append_input(program: &mut Vec<Op>, dtype: DType, shape: Vec<Extent>) -> NodeId {
    append(
        program,
        Op::Input {
            dtype,
            shape,
            name: None,
        },
    )
}

fn append_elementwise(
    program: &mut Vec<Op>,
    dtype: DType,
    body: ScalarOp,
    rank: u16,
    operands: Vec<(NodeId, &[u16])>,
) -> NodeId {
    append(
        program,
        Op::Elementwise {
            dtype,
            body,
            operands: operands
                .into_iter()
                .map(|(node, axes)| (node, IndexMap::Affine(map::projection(rank, axes))))
                .collect(),
            name: None,
        },
    )
}

/// The gated-delta-net state update: a reduce over the slow axis of a state whose epilogue
/// broadcasts the reduced vector back over the whole state. `reduce_last` swaps the state's axes
/// so the reduction runs along the contiguous one.
fn state_update_op(dtype: DType, rows: u32, columns: u32, heads: u32, reduce_last: bool) -> BoundOp {
    let mut program = Vec::new();
    let extents = |axes: [u32; 3]| axes.iter().map(|axis| Extent::Static(*axis)).collect();
    let state_shape = if reduce_last {
        extents([columns, heads, rows])
    } else {
        extents([rows, columns, heads])
    };
    let state = append_input(&mut program, dtype, state_shape);
    let key = append_input(
        &mut program,
        dtype,
        vec![Extent::Static(rows), Extent::Static(heads)],
    );
    let value = append_input(
        &mut program,
        dtype,
        vec![Extent::Static(columns), Extent::Static(heads)],
    );
    let decay = append_input(&mut program, dtype, vec![Extent::Static(heads)]);
    let state_axes: [u16; 3] = if reduce_last { [1, 2, 0] } else { [0, 1, 2] };
    let (key_axes, out_axes): ([u16; 2], [u16; 2]) = ([0, 2], [1, 2]);
    let product = append_elementwise(
        &mut program,
        dtype,
        ScalarOp::Multiply,
        3,
        vec![(state, &state_axes), (key, &key_axes)],
    );
    let projected = append(
        &mut program,
        Op::Reduce(Reduce {
            dtype,
            body: ScalarOp::Add,
            init: ReduceInit::Zero,
            operand: product,
            in_map: IndexMap::Affine(map::projection(3, &[0, 1, 2])),
            out_map: IndexMap::Affine(map::projection(3, &out_axes)),
            keep: Keep::Reduce,
            name: None,
        }),
    );
    let residual = append_elementwise(
        &mut program,
        dtype,
        ScalarOp::Subtract,
        2,
        vec![(value, &[0, 1]), (projected, &[0, 1])],
    );
    let decayed = append_elementwise(
        &mut program,
        dtype,
        ScalarOp::Multiply,
        3,
        vec![(state, &state_axes), (decay, &[2])],
    );
    let outer = append_elementwise(
        &mut program,
        dtype,
        ScalarOp::Multiply,
        3,
        vec![(key, &key_axes), (residual, &[1, 2])],
    );
    let next = append_elementwise(
        &mut program,
        dtype,
        ScalarOp::Add,
        3,
        vec![(decayed, &[0, 1, 2]), (outer, &[0, 1, 2])],
    );
    let shapes = infer(&program, &[]).expect("the state update infers");
    bind(&program, &shapes, &[next], NumericPolicy::llama_relaxed())
        .expect("the state update binds")
        .into_iter()
        .find(|bound| {
            matches!(&bound.kind, BoundOpKind::Reduce { epilogue_broadcast_axes, .. }
                if !epilogue_broadcast_axes.is_empty())
        })
        .expect("the broadcast epilogue fuses into the reduce")
}

fn with_identity_epilogue(mut op: BoundOp) -> BoundOp {
    let BoundOpKind::Reduce {
        epilogue_body,
        epilogue_operands,
        ..
    } = &mut op.kind
    else {
        unreachable!("only reduce cases edit an epilogue");
    };
    *epilogue_body = ComposedBody::leaf(ScalarOp::Identity);
    epilogue_operands.clear();
    op
}

fn with_first_operand(mut op: BoundOp, edit: impl FnOnce(&mut BoundOperand)) -> BoundOp {
    let BoundOpKind::Reduce { operands, .. } = &mut op.kind else {
        unreachable!("only reduce cases edit an operand");
    };
    edit(&mut operands[0]);
    op
}

fn lane_major_cases(borrowed: &Borrowed) -> Vec<Case> {
    let dtype = borrowed.dtype;
    let state = || state_update_op(dtype, 128, 33, 3, false);
    let gather = Lookup {
        indices: NodeId(900),
        index_layout: Layout {
            base: 0,
            strides: vec![1_i64].into(),
        },
        element_stride: 1,
        extent: 4,
    };
    let mut wide = state();
    wide.extents[0] = 1 << 33;
    vec![
        Case {
            name: "lane_major_state_update".into(),
            op: state(),
        },
        Case {
            name: "lane_major_tail_warp_rows_75".into(),
            op: state_update_op(dtype, 75, 16, 4, false),
        },
        Case {
            name: "lane_major_rows_fewer_than_warps".into(),
            op: state_update_op(dtype, 3, 40, 2, false),
        },
        Case {
            name: "lane_major_not_when_one_kept_row".into(),
            op: state_update_op(dtype, 16, 1, 1, false),
        },
        Case {
            name: "lane_major_not_when_reduction_is_contiguous".into(),
            op: state_update_op(dtype, 16, 8, 4, true),
        },
        Case {
            name: "lane_major_not_with_a_gathered_operand".into(),
            op: with_first_operand(state(), |operand| operand.2 = Some(gather)),
        },
        Case {
            name: "lane_major_not_with_a_packed_operand".into(),
            op: with_first_operand(state(), |operand| operand.3 = Some(borrowed.packed)),
        },
        Case {
            name: "lane_major_not_past_32_bit_reach".into(),
            op: wide,
        },
        Case {
            name: "lane_major_not_with_an_identity_epilogue".into(),
            op: with_identity_epilogue(state()),
        },
        Case {
            name: "reduce_without_broadcast_epilogue".into(),
            op: matmul_reduce_op(4, 8, ScalarOp::Add),
        },
        Case {
            name: "reduce_with_non_broadcast_epilogue".into(),
            op: row_sum_plus_bias_op(4, 8),
        },
        Case {
            name: "reduce_non_associative".into(),
            op: matmul_reduce_op(4, 8, ScalarOp::Subtract),
        },
    ]
}

fn attention_cases() -> Vec<Case> {
    let mut cases = Vec::new();
    for head_dim in [64, 128, 256] {
        for groups in [1, 32, 33] {
            cases.push(Case {
                name: format!("attention_decode_h{head_dim}_g{groups}"),
                op: decode_attention(head_dim, groups),
            });
            cases.push(Case {
                name: format!("attention_tiled_h{head_dim}_g{groups}"),
                op: tiled_attention(head_dim, groups),
            });
            cases.push(Case {
                name: format!("attention_static_h{head_dim}_g{groups}"),
                op: static_attention(head_dim, groups),
            });
        }
    }
    cases.push(Case {
        name: "attention_decode_sink".into(),
        op: attention_case(&AttentionShape {
            operands: 9,
            cached_key_rows: 500,
            head_dim: 128,
            rotary_dim: 128,
            query_rows: 1,
            query_groups: 4,
            kv_heads: 8,
            planes: ScorePlanes::Paired,
            sink: true,
        }),
    });
    cases.push(Case {
        name: "attention_decode_partial_rotary".into(),
        op: attention_case(&AttentionShape {
            operands: 12,
            cached_key_rows: 500,
            head_dim: 128,
            rotary_dim: 64,
            query_rows: 1,
            query_groups: 4,
            kv_heads: 8,
            planes: ScorePlanes::Paired,
            sink: false,
        }),
    });
    for (rows, keys, heads, head_dim) in [
        (1, 1500, 6, 64),
        (3, 211, 3, 40),
        (15, 900, 4, 128),
        (16, 900, 4, 128),
        (64, 64, 2, 64),
    ] {
        cases.push(Case {
            name: format!("attention_whole_r{rows}_k{keys}_h{heads}_d{head_dim}"),
            op: whole_attention_over_keys(rows, keys, heads, head_dim),
        });
    }
    cases
}

fn moe_cases() -> Vec<Case> {
    [(32, 4), (40, 4), (1, 1), (1100, 8)]
        .into_iter()
        .map(|(experts, top_k)| Case {
            name: format!("moe_experts_{experts}"),
            op: moe_top_k_op(experts, top_k, false),
        })
        .chain([Case {
            name: "moe_experts_64_stacked".into(),
            op: moe_top_k_op(64, 4, true),
        }])
        .collect()
}

fn leaf_cases(borrowed: &Borrowed) -> Vec<Case> {
    let mut non_int8 = q8_1_quantize_op();
    if let BoundOpKind::BlockQuantize { layout, .. } = &mut non_int8.kind {
        **layout = borrowed
            .packed
            .block_layout()
            .expect("the packed weight format has a block layout");
    }
    vec![
        Case {
            name: "scan".into(),
            op: scan_op(16),
        },
        Case {
            name: "quantize_int8_layout".into(),
            op: q8_1_quantize_op(),
        },
        Case {
            name: "quantize_non_int8_layout".into(),
            op: non_int8,
        },
        Case {
            name: "idle_grid".into(),
            op: elementwise_tanh_op(0),
        },
        Case {
            name: "elementwise_tanh".into(),
            op: elementwise_tanh_op(4096),
        },
        Case {
            name: "staged_scratch_matvec".into(),
            op: q4_0_matvec_op(8, 8192, true).0,
        },
        Case {
            name: "staged_group_matvec".into(),
            op: q4_0_matvec_op(8, 512, true).0,
        },
    ]
}

fn cases() -> Vec<Case> {
    let borrowed = Borrowed::from_ops(&elementwise_tanh_op(1), &q4_0_matvec_op(4, 64, true).0);
    let mut all = lane_major_cases(&borrowed);
    all.extend(attention_cases());
    all.extend(moe_cases());
    all.extend(leaf_cases(&borrowed));
    all
}

fn policies() -> [(&'static str, NumericPolicy); 4] {
    [
        ("default", NumericPolicy::default()),
        ("relaxed", NumericPolicy::llama_relaxed()),
        ("bit_exact", NumericPolicy::bit_exact()),
        (
            "activation_quantized",
            NumericPolicy::llama_relaxed().with_activation_quantization(true),
        ),
    ]
}

fn lowered_on(op: &BoundOp, policy: NumericPolicy, target: Target, device: EmitDevice) -> BoundOp {
    lowered(op, policy, &grant_on(&executes(&target), device))
}

fn expected_width(target: Target, op: &BoundOp, quantized: &[Option<Codec>]) -> Option<u32> {
    let width = match &op.kind {
        BoundOpKind::MoeTopK { expert_count, .. } => moe_block_width(target, *expert_count),
        BoundOpKind::CachedAttention { .. } if target.card_asm => attention_block_width(target),
        BoundOpKind::Reduce {
            keep: Keep::Reduce, ..
        } if op.reduce_folds_as_tree && lane_major_reduce(op, quantized) => {
            lane_major_block_width(target)
        }
        _ => return op.reduce_width,
    };
    u32::try_from(width).ok()
}

fn mismatches(
    case: &Case,
    policy_name: &str,
    policy: NumericPolicy,
    target: Target,
    device: EmitDevice,
) -> Vec<String> {
    let op = lowered_on(&case.op, policy, target, device);
    let quantized: Vec<Option<Codec>> = op.operand_formats().collect();
    let context = format!(
        "{} card_asm {} wave {} with {} mps under {policy_name}",
        case.name, target.card_asm, target.wave, device.multiprocessors
    );
    let mut found = Vec::new();
    let lane_major = op.reduce_folds_as_tree && lane_major_reduce(&op, &quantized);
    if op.reduce_lane_major != lane_major {
        found.push(format!(
            "{context}: lane major {} != {lane_major}",
            op.reduce_lane_major
        ));
    }
    let width = expected_width(target, &op, &quantized);
    if op.reduce_width != width {
        found.push(format!("{context}: width {:?} != {width:?}", op.reduce_width));
    }
    let tile = target
        .card_asm
        .then(|| cached_attention_tile_rows(&op.kind, policy))
        .flatten();
    if op.attention_tile_rows != tile {
        found.push(format!(
            "{context}: tile rows {:?} != {tile:?}",
            op.attention_tile_rows
        ));
    }
    let chunks = target
        .card_asm
        .then(|| split_chunks(&op.kind, device))
        .flatten();
    if op.attention_splits.map(u64::from) != chunks {
        found.push(format!(
            "{context}: splits {:?} != {chunks:?}",
            op.attention_splits
        ));
    }
    found
}

#[test]
fn lowered_launch_fields_equal_the_cuda_helpers_across_dialects_devices_and_policies() {
    let mut found = Vec::new();
    let mut lane_major_ops = 0_usize;
    let mut tiled_ops = 0_usize;
    let mut split_ops = 0_usize;
    let mut moe_ops = 0_usize;
    let mut compared = 0_usize;
    for case in cases() {
        for target in [Target::CUDA, Target::HIP] {
            for device in [EmitDevice::default(), PROBED] {
                for (policy_name, policy) in policies() {
                    found.extend(mismatches(&case, policy_name, policy, target, device));
                    let op = lowered_on(&case.op, policy, target, device);
                    compared += 1;
                    lane_major_ops += usize::from(op.reduce_lane_major);
                    tiled_ops += usize::from(op.attention_tile_rows.is_some());
                    split_ops += usize::from(op.attention_splits.is_some());
                    moe_ops += usize::from(
                        matches!(op.kind, BoundOpKind::MoeTopK { .. }) && op.reduce_width.is_some(),
                    );
                }
            }
        }
    }
    assert!(
        found.is_empty(),
        "{} mismatches:\n{}",
        found.len(),
        found.join("\n")
    );
    assert!(
        lane_major_ops > 0 && tiled_ops > 0 && split_ops > 0 && moe_ops > 0,
        "{compared} compared: lane major {lane_major_ops} tiled {tiled_ops} split {split_ops} moe {moe_ops}"
    );
}

#[test]
fn a_dialect_without_card_asm_states_no_attention_launch_field() {
    for case in attention_cases() {
        let op = lowered_on(&case.op, NumericPolicy::llama_relaxed(), Target::HIP, PROBED);
        assert_eq!(op.reduce_width, None, "{}", case.name);
        assert_eq!(op.attention_tile_rows, None, "{}", case.name);
        assert_eq!(op.attention_splits, None, "{}", case.name);
    }
}

#[test]
fn a_device_stating_no_launch_facts_gets_no_launch_field() {
    for case in cases() {
        let mut ops = [case.op.clone()];
        crate::lowering::lower(&mut ops, NumericPolicy::llama_relaxed(), &Executes::BASE);
        let [op] = ops;
        assert!(!op.reduce_lane_major, "{}", case.name);
        assert_eq!(op.attention_tile_rows, None, "{}", case.name);
        assert_eq!(op.attention_splits, None, "{}", case.name);
        assert_eq!(op.reduce_width, None, "{}", case.name);
    }
}

#[test]
fn lowering_twice_writes_the_same_launch_fields() {
    for case in cases() {
        let policy = NumericPolicy::llama_relaxed();
        let once = lowered_on(&case.op, policy, Target::CUDA, PROBED);
        let twice = lowered_on(&once, policy, Target::CUDA, PROBED);
        assert_eq!(once, twice, "{}", case.name);
    }
}

#[test]
fn a_broadcast_reduce_with_an_identity_epilogue_is_not_lane_major_where_its_sibling_is() {
    let borrowed = Borrowed::from_ops(&elementwise_tanh_op(1), &q4_0_matvec_op(4, 64, true).0);
    let policy = NumericPolicy::llama_relaxed();
    let sibling = state_update_op(borrowed.dtype, 128, 33, 3, false);
    let identity = with_identity_epilogue(sibling.clone());
    let broadcasts = |op: &BoundOp| {
        matches!(&op.kind, BoundOpKind::Reduce { epilogue_broadcast_axes, .. }
            if !epilogue_broadcast_axes.is_empty())
    };

    assert!(broadcasts(&identity), "only the epilogue body differs");
    assert!(lowered_on(&sibling, policy, Target::CUDA, PROBED).reduce_lane_major);
    assert!(!lowered_on(&identity, policy, Target::CUDA, PROBED).reduce_lane_major);
}

#[test]
fn a_rotary_wider_than_the_head_leaves_the_tile_rows_absent_instead_of_defaulting() {
    for rotary_dim in [72, 128] {
        let op = attention_case(&AttentionShape {
            operands: 9,
            cached_key_rows: 500,
            head_dim: 64,
            rotary_dim,
            query_rows: 64,
            query_groups: 1,
            kv_heads: 2,
            planes: ScorePlanes::Paired,
            sink: false,
        });
        let lowered = lowered_on(&op, NumericPolicy::llama_relaxed(), Target::CUDA, PROBED);
        assert_eq!(lowered.attention_tile_rows, None, "rotary {rotary_dim}");
    }
}

fn assert_no_launch_field_is_stated(name: &str, facts: &Executes) {
    assert!(!facts.moe_block_rounds_to_wave, "{name} runs MoeTopK by expert_count");
    assert_eq!(facts.attention_warps, None, "{name}");
    assert_eq!(facts.reduce_lane_major_warps, None, "{name}");
    assert_eq!(facts.attention_tile_items, None, "{name}");
    assert!(
        !crate::lowering::block_launch::states_split_fill(facts),
        "{name} keeps the keys-per-split rule"
    );
    let facts = facts.with_multiprocessors(Some(36));
    let mut cases = moe_cases();
    cases.extend(attention_cases());
    for case in cases {
        let mut ops = [case.op.clone()];
        crate::lowering::lower(&mut ops, NumericPolicy::llama_relaxed(), &facts);
        let [op] = ops;
        assert_eq!(op.reduce_width, None, "{name} {}", case.name);
        assert_eq!(op.attention_tile_rows, None, "{name} {}", case.name);
        assert!(!op.reduce_lane_major, "{name} {}", case.name);
    }
}

#[test]
fn metal_lowering_writes_no_moe_or_attention_launch_field_it_does_not_run() {
    assert_no_launch_field_is_stated("metal", &crate::msl::executes().with_wave_width(Some(32)));
}

#[cfg(feature = "wgpu-backend")]
#[test]
fn wgsl_lowering_writes_no_moe_or_attention_launch_field_it_does_not_run() {
    assert_no_launch_field_is_stated(
        "wgsl",
        &crate::wgpu_driver::executes().with_wave_width(Some(32)),
    );
}

fn render_launch(result: Result<(CudaGridSpec, Vec<(NodeId, usize)>), EmitError>) -> String {
    match result {
        Ok((grid, extra)) => format!(
            "{}x{:?} {:?}",
            grid.threads(),
            grid.block_width(),
            extra
                .iter()
                .map(|(node, length)| (node.0, *length))
                .collect::<Vec<_>>()
        ),
        Err(error) => format!("refused {error:?}"),
    }
}

fn recorded_table() -> String {
    let policy = NumericPolicy::llama_relaxed().with_activation_quantization(true);
    let mut table = String::new();
    for case in cases() {
        for device in [EmitDevice::default(), PROBED] {
            let op = lowered_on(&case.op, policy, Target::CUDA, device);
            let quantized: Vec<Option<Codec>> = op.operand_formats().collect();
            let rendered =
                render_launch(extent_fields(Target::CUDA, &op, &quantized, policy, device));
            table.push_str(&format!(
                "{} mps {} -> {rendered}\n",
                case.name, device.multiprocessors
            ));
        }
    }
    table
}

/// `case mps probed -> threads x block width, extra outputs (node, length)`, pinned from
/// `extent_fields` at base f9906ac0a for CUDA under the relaxed, activation-quantized policy.
const RECORDED_LAUNCHES: &str = r#"lane_major_state_update mps 0 -> 512xSome(128) []
lane_major_state_update mps 36 -> 512xSome(128) []
lane_major_tail_warp_rows_75 mps 0 -> 256xSome(128) []
lane_major_tail_warp_rows_75 mps 36 -> 256xSome(128) []
lane_major_rows_fewer_than_warps mps 0 -> 384xSome(128) []
lane_major_rows_fewer_than_warps mps 36 -> 384xSome(128) []
lane_major_not_when_one_kept_row mps 0 -> 32xSome(32) []
lane_major_not_when_one_kept_row mps 36 -> 32xSome(32) []
lane_major_not_when_reduction_is_contiguous mps 0 -> 1024xSome(32) []
lane_major_not_when_reduction_is_contiguous mps 36 -> 1024xSome(32) []
lane_major_not_with_a_gathered_operand mps 0 -> 12672xNone []
lane_major_not_with_a_gathered_operand mps 36 -> 12672xNone []
lane_major_not_with_a_packed_operand mps 0 -> 3168xSome(32) []
lane_major_not_with_a_packed_operand mps 36 -> 3168xSome(32) []
lane_major_not_past_32_bit_reach mps 0 -> 3168xSome(32) []
lane_major_not_past_32_bit_reach mps 36 -> 3168xSome(32) []
lane_major_not_with_an_identity_epilogue mps 0 -> 3168xSome(32) []
lane_major_not_with_an_identity_epilogue mps 36 -> 3168xSome(32) []
reduce_without_broadcast_epilogue mps 0 -> 128xSome(32) []
reduce_without_broadcast_epilogue mps 36 -> 128xSome(32) []
reduce_with_non_broadcast_epilogue mps 0 -> 128xSome(32) []
reduce_with_non_broadcast_epilogue mps 36 -> 128xSome(32) []
reduce_non_associative mps 0 -> 4xNone []
reduce_non_associative mps 36 -> 4xNone []
attention_decode_h64_g1 mps 0 -> 1024xSome(128) []
attention_decode_h64_g1 mps 36 -> 1024xSome(128) [(4294967286, 9504)]
attention_tiled_h64_g1 mps 0 -> 16384xSome(128) []
attention_tiled_h64_g1 mps 36 -> 16384xSome(128) []
attention_static_h64_g1 mps 0 -> 1024xSome(128) []
attention_static_h64_g1 mps 36 -> 1024xSome(128) []
attention_decode_h64_g32 mps 0 -> 32768xSome(128) []
attention_decode_h64_g32 mps 36 -> 32768xSome(128) []
attention_tiled_h64_g32 mps 0 -> 524288xSome(128) []
attention_tiled_h64_g32 mps 36 -> 524288xSome(128) []
attention_static_h64_g32 mps 0 -> 32768xSome(128) []
attention_static_h64_g32 mps 36 -> 32768xSome(128) []
attention_decode_h64_g33 mps 0 -> 33792xSome(128) []
attention_decode_h64_g33 mps 36 -> 33792xSome(128) []
attention_tiled_h64_g33 mps 0 -> 540672xSome(128) []
attention_tiled_h64_g33 mps 36 -> 540672xSome(128) []
attention_static_h64_g33 mps 0 -> 33792xSome(128) []
attention_static_h64_g33 mps 36 -> 33792xSome(128) []
attention_decode_h128_g1 mps 0 -> 1024xSome(128) []
attention_decode_h128_g1 mps 36 -> 1024xSome(128) [(4294967286, 18720)]
attention_tiled_h128_g1 mps 0 -> 512xSome(128) []
attention_tiled_h128_g1 mps 36 -> 512xSome(128) []
attention_static_h128_g1 mps 0 -> 1024xSome(128) []
attention_static_h128_g1 mps 36 -> 1024xSome(128) []
attention_decode_h128_g32 mps 0 -> 32768xSome(128) []
attention_decode_h128_g32 mps 36 -> 32768xSome(128) []
attention_tiled_h128_g32 mps 0 -> 16384xSome(128) []
attention_tiled_h128_g32 mps 36 -> 16384xSome(128) []
attention_static_h128_g32 mps 0 -> 32768xSome(128) []
attention_static_h128_g32 mps 36 -> 32768xSome(128) []
attention_decode_h128_g33 mps 0 -> 33792xSome(128) []
attention_decode_h128_g33 mps 36 -> 33792xSome(128) []
attention_tiled_h128_g33 mps 0 -> 540672xSome(128) []
attention_tiled_h128_g33 mps 36 -> 540672xSome(128) []
attention_static_h128_g33 mps 0 -> 33792xSome(128) []
attention_static_h128_g33 mps 36 -> 33792xSome(128) []
attention_decode_h256_g1 mps 0 -> 1024xSome(128) []
attention_decode_h256_g1 mps 36 -> 1024xSome(128) [(4294967286, 37152)]
attention_tiled_h256_g1 mps 0 -> 16384xSome(128) []
attention_tiled_h256_g1 mps 36 -> 16384xSome(128) []
attention_static_h256_g1 mps 0 -> 1024xSome(128) []
attention_static_h256_g1 mps 36 -> 1024xSome(128) []
attention_decode_h256_g32 mps 0 -> 32768xSome(128) []
attention_decode_h256_g32 mps 36 -> 32768xSome(128) []
attention_tiled_h256_g32 mps 0 -> 524288xSome(128) []
attention_tiled_h256_g32 mps 36 -> 524288xSome(128) []
attention_static_h256_g32 mps 0 -> 32768xSome(128) []
attention_static_h256_g32 mps 36 -> 32768xSome(128) []
attention_decode_h256_g33 mps 0 -> 33792xSome(128) []
attention_decode_h256_g33 mps 36 -> 33792xSome(128) []
attention_tiled_h256_g33 mps 0 -> 540672xSome(128) []
attention_tiled_h256_g33 mps 36 -> 540672xSome(128) []
attention_static_h256_g33 mps 0 -> 33792xSome(128) []
attention_static_h256_g33 mps 36 -> 33792xSome(128) []
attention_decode_sink mps 0 -> 4096xSome(128) []
attention_decode_sink mps 36 -> 4096xSome(128) []
attention_decode_partial_rotary mps 0 -> 4096xSome(128) []
attention_decode_partial_rotary mps 36 -> 4096xSome(128) [(4294967286, 20800)]
attention_whole_r1_k1500_h6_d64 mps 0 -> 768xSome(128) []
attention_whole_r1_k1500_h6_d64 mps 36 -> 768xSome(128) [(4294967286, 9504)]
attention_whole_r3_k211_h3_d40 mps 0 -> 1152xSome(128) []
attention_whole_r3_k211_h3_d40 mps 36 -> 1152xSome(128) [(4294967286, 5292)]
attention_whole_r15_k900_h4_d128 mps 0 -> 7680xSome(128) []
attention_whole_r15_k900_h4_d128 mps 36 -> 7680xSome(128) [(4294967286, 23400)]
attention_whole_r16_k900_h4_d128 mps 0 -> 512xSome(128) []
attention_whole_r16_k900_h4_d128 mps 36 -> 512xSome(128) []
attention_whole_r64_k64_h2_d64 mps 0 -> 512xSome(128) []
attention_whole_r64_k64_h2_d64 mps 36 -> 512xSome(128) []
moe_experts_32 mps 0 -> 160xSome(32) [(101, 5), (102, 5), (103, 5), (200, 5), (201, 5), (202, 5), (203, 5), (300, 5)]
moe_experts_32 mps 36 -> 160xSome(32) [(101, 5), (102, 5), (103, 5), (200, 5), (201, 5), (202, 5), (203, 5), (300, 5)]
moe_experts_40 mps 0 -> 320xSome(64) [(101, 5), (102, 5), (103, 5), (200, 5), (201, 5), (202, 5), (203, 5), (300, 5)]
moe_experts_40 mps 36 -> 320xSome(64) [(101, 5), (102, 5), (103, 5), (200, 5), (201, 5), (202, 5), (203, 5), (300, 5)]
moe_experts_1 mps 0 -> 160xSome(32) [(200, 5), (300, 5)]
moe_experts_1 mps 36 -> 160xSome(32) [(200, 5), (300, 5)]
moe_experts_1100 mps 0 -> 5600xSome(1120) [(101, 5), (102, 5), (103, 5), (104, 5), (105, 5), (106, 5), (107, 5), (200, 5), (201, 5), (202, 5), (203, 5), (204, 5), (205, 5), (206, 5), (207, 5), (300, 5)]
moe_experts_1100 mps 36 -> 5600xSome(1120) [(101, 5), (102, 5), (103, 5), (104, 5), (105, 5), (106, 5), (107, 5), (200, 5), (201, 5), (202, 5), (203, 5), (204, 5), (205, 5), (206, 5), (207, 5), (300, 5)]
moe_experts_64_stacked mps 0 -> 320xSome(64) [(101, 5), (102, 5), (103, 5), (200, 5), (201, 5), (202, 5), (203, 5), (300, 5), (400, 20), (401, 20)]
moe_experts_64_stacked mps 36 -> 320xSome(64) [(101, 5), (102, 5), (103, 5), (200, 5), (201, 5), (202, 5), (203, 5), (300, 5), (400, 20), (401, 20)]
scan mps 0 -> 1xNone []
scan mps 36 -> 1xNone []
quantize_int8_layout mps 0 -> 1536xSome(256) []
quantize_int8_layout mps 36 -> 1536xSome(256) []
quantize_non_int8_layout mps 0 -> refused CudaUnsupportedOpKind { node: NodeId(1), kind: "block_quantize_layout" }
quantize_non_int8_layout mps 36 -> refused CudaUnsupportedOpKind { node: NodeId(1), kind: "block_quantize_layout" }
idle_grid mps 0 -> 0xNone []
idle_grid mps 36 -> 0xNone []
elementwise_tanh mps 0 -> 4096xNone []
elementwise_tanh mps 36 -> 4096xNone []
staged_scratch_matvec mps 0 -> 256xSome(256) [(4294967292, 2304)]
staged_scratch_matvec mps 36 -> 256xSome(256) [(4294967292, 2304)]
staged_group_matvec mps 0 -> 256xSome(256) []
staged_group_matvec mps 36 -> 256xSome(256) []
"#;

#[test]
fn the_grid_and_extra_outputs_of_every_case_are_the_recorded_literals() {
    assert_eq!(recorded_table(), RECORDED_LAUNCHES);
}
