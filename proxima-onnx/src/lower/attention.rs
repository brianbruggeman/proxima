//! `Attention` (opset 23/24): the `Q K^T` and `probs V` contractions
//! `lower_matmul` builds, the shifted-max softmax `lower_softmax` builds,
//! `Select` over `Iota` compares for the causal mask, and `Tanh` for
//! softcap -- all composed from the same closed vocabulary the parent module
//! teaches. No new `Op` form or `ScalarOp` is introduced.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;

use proxima_numeric::DType;
use proxima_tensor::op::ConstantLiteral;
use proxima_tensor::{
    AxisIndex, AxisTerm, Extent, IndexMap, IndexPattern, NodeId, Op, ReduceInit, ScalarOp, append,
    projection,
};

use super::extra::{bind_value, reject};
use super::movement::reshape_axis_runs;
use super::{
    ContractGroups, FoldState, LowerError, Value, attr_float, attr_int, attribute_dtype,
    bind_output, broadcast_shapes, build_elementwise_dtype, build_reduce, concat_pair,
    contract_batches, contract_side, dtype_or_error, identity_pattern, lookup_materialized,
    multiply_patterns, ones_of_shape, operand_pattern, optional_input, plain_value,
    scalar_broadcast_pattern, single_term_axis, sum_product,
};
use crate::messages::NodeProto;

/// The resolved 4-D attention geometry: every field both score and value
/// contractions read, so neither recomputes a head split or a GQA group.
struct AttentionShape {
    batch: u64,
    q_heads: u64,
    kv_heads: u64,
    q_seq: u64,
    kv_seq: u64,
    past: u64,
    head_size: u64,
    v_head_size: u64,
    group: u64,
}

/// `Attention(Q, K, V, attn_mask?)` with a single `Y` output.
pub(super) fn lower_attention(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let qk_stage = qk_output_stage(node)?;
    let q = lookup_materialized(program, values, node, 0)?;
    let k = lookup_materialized(program, values, node, 1)?;
    let v = lookup_materialized(program, values, node, 2)?;
    let past = lookup_past(program, values, node)?;
    let heads = head_counts(node, [&q, &k, &v])?;
    let [q, k, v] = match heads {
        Some((q_heads, kv_heads)) => [
            split_heads(program, node, ("Q", &q), q_heads)?,
            split_heads(program, node, ("K", &k), kv_heads)?,
            split_heads(program, node, ("V", &v), kv_heads)?,
        ],
        None => [q, k, v],
    };
    let ([k, v], past_len) = join_past(program, node, past, k, v)?;
    bind_cache(values, node, [&k, &v]);
    let attended = attend(program, values, fold, node, [q, k, v], past_len)?;
    if let Some(stage) = qk_stage {
        bind_optional(values, node, 3, &attended.stages[stage]);
    }
    let output = match heads {
        Some(_) => merge_heads(program, node, &attended.output)?,
        None => attended.output,
    };
    bind_value(values, node, output);
    Ok(())
}

/// What [`attend`] produced: the mixed output and the four score stages
/// `qk_matmul_output_mode` 0..=3 names, in order: the raw scaled `Q K^T`,
/// after softcap, after causal mask and bias, after softmax.
struct Attended {
    output: Value,
    stages: [Value; 4],
}

/// The rank-4 attention math over `[batch, heads, seq, head_size]` operands;
/// `k` and `v` already carry `past_len` cached positions ahead of the
/// current ones.
fn attend(
    program: &mut Vec<Op>,
    values: &BTreeMap<String, Value>,
    fold: &FoldState,
    node: &NodeProto<'_>,
    [q, k, v]: [Value; 3],
    past_len: u64,
) -> Result<Attended, LowerError> {
    let shape = attention_shape(node, &q, &k, &v, past_len)?;
    let dtype = dtype_or_error(program, q.node, node)?;
    refuse_precision(node, dtype)?;
    let scores = score_contraction(program, node, dtype, &q, &k, &shape)?;
    let scale = score_scale(program, node, dtype, shape.head_size);
    let scaled = scale_scores(program, dtype, &scores, scale);
    let softcap = attr_float(node, "softcap").unwrap_or(0.0);
    let capped = apply_softcap(program, dtype, &scaled, softcap)?;
    let nonpad = lookup_nonpad(program, values, node, (dtype, &shape))?;
    let masked = apply_causal(program, node, dtype, &capped, (&shape, nonpad))?;
    let masked = apply_window(program, node, dtype, &masked, (&shape, nonpad))?;
    let masked = apply_padding(program, dtype, &masked, (&shape, nonpad));
    let masked = apply_mask(program, node, values, fold, dtype, masked, &shape)?;
    let probabilities = softmax_last(program, dtype, &masked)?;
    let output = value_mix(program, node, dtype, &probabilities, &v, &shape)?;
    let stages = [scaled, capped, masked, probabilities].map(|stage| score_output(&stage, &shape));
    Ok(Attended { output, stages })
}

/// A score stage as the 4-D `[batch, q_heads, q_seq, total_seq]` tensor the
/// operator names; a grouped stage is `[batch, kv_heads, group, ..]` in the
/// same row-major order, so only the label changes.
fn score_output(stage: &Value, shape: &AttentionShape) -> Value {
    let dims = vec![shape.batch, shape.q_heads, shape.q_seq, shape.kv_seq];
    plain_value(stage.node, dims)
}

/// `Some(stage index)` when the `qk_matmul_output` output is requested;
/// an unknown mode refuses rather than guessing a stage.
fn qk_output_stage(node: &NodeProto<'_>) -> Result<Option<usize>, LowerError> {
    if node.output.get(3).is_none_or(|name| name.is_empty()) {
        return Ok(None);
    }
    match attr_int(node, "qk_matmul_output_mode").unwrap_or(0) {
        mode @ 0..=3 => Ok(Some(mode as usize)),
        other => Err(reject(
            node,
            format!("Attention qk_matmul_output_mode {other} is not one of 0, 1, 2, 3"),
        )),
    }
}

/// `past_key` and `past_value` (inputs 4 and 5), which only make sense as a
/// pair.
fn lookup_past(
    program: &mut Vec<Op>,
    values: &BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<Option<[Value; 2]>, LowerError> {
    match (optional_input(node, 4), optional_input(node, 5)) {
        (None, None) => Ok(None),
        (Some(_), Some(_)) => Ok(Some([
            lookup_materialized(program, values, node, 4)?,
            lookup_materialized(program, values, node, 5)?,
        ])),
        (Some(_), None) => Err(reject(
            node,
            "Attention past_key requires past_value".to_string(),
        )),
        (None, Some(_)) => Err(reject(
            node,
            "Attention past_value requires past_key".to_string(),
        )),
    }
}

/// `Concat(past, current)` along the sequence axis for K and V, through
/// [`concat_pair`] (the `Concat` node's own join), with the past length.
fn join_past(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    past: Option<[Value; 2]>,
    k: Value,
    v: Value,
) -> Result<([Value; 2], u64), LowerError> {
    let Some([past_k, past_v]) = past else {
        return Ok(([k, v], 0));
    };
    check_past(node, "past_key", &past_k, &k)?;
    check_past(node, "past_value", &past_v, &v)?;
    if past_k.shape[2] != past_v.shape[2] {
        return Err(reject(
            node,
            "Attention past_key and past_value disagree on the past length".to_string(),
        ));
    }
    let joined_k = concat_pair(program, node, &past_k, &k, 2)?;
    let joined_v = concat_pair(program, node, &past_v, &v, 2)?;
    Ok(([joined_k, joined_v], past_k.shape[2]))
}

fn check_past(
    node: &NodeProto<'_>,
    name: &str,
    past: &Value,
    current: &Value,
) -> Result<(), LowerError> {
    let agrees = past.shape.len() == 4
        && past.shape[0] == current.shape[0]
        && past.shape[1] == current.shape[1]
        && past.shape[3] == current.shape[3];
    if agrees {
        return Ok(());
    }
    Err(reject(
        node,
        format!(
            "Attention {name} shape {:?} disagrees with the current {:?} in batch, heads or head size",
            past.shape, current.shape
        ),
    ))
}

/// `present_key` and `present_value` (outputs 1 and 2): the joined tensors.
fn bind_cache(values: &mut BTreeMap<String, Value>, node: &NodeProto<'_>, [k, v]: [&Value; 2]) {
    bind_optional(values, node, 1, k);
    bind_optional(values, node, 2, v);
}

/// Binds output `index` only when the node names it; an empty name binds
/// nothing.
fn bind_optional(
    values: &mut BTreeMap<String, Value>,
    node: &NodeProto<'_>,
    index: usize,
    value: &Value,
) {
    if node.output.get(index).is_some_and(|name| !name.is_empty()) {
        bind_output(values, node, index, value.node, value.shape.clone());
    }
}

/// `Some((q_num_heads, kv_num_heads))` when Q, K and V are all rank 3, `None`
/// when all are rank 4; a mixed rank refuses, because the operator defines
/// the 3-D form only for all three inputs.
fn head_counts(
    node: &NodeProto<'_>,
    [q, k, v]: [&Value; 3],
) -> Result<Option<(u64, u64)>, LowerError> {
    let ranks = [q.shape.len(), k.shape.len(), v.shape.len()];
    if ranks.iter().all(|&rank| rank != 3) {
        return Ok(None);
    }
    if ranks.iter().any(|&rank| rank != 3) {
        return Err(reject(
            node,
            format!(
                "Attention requires Q, K and V of one rank (all 3 or all 4), got {},{},{}",
                ranks[0], ranks[1], ranks[2]
            ),
        ));
    }
    Ok(Some((
        required_heads(node, "q_num_heads")?,
        required_heads(node, "kv_num_heads")?,
    )))
}

fn required_heads(node: &NodeProto<'_>, name: &str) -> Result<u64, LowerError> {
    match attr_int(node, name) {
        Some(count) if count > 0 => Ok(count as u64),
        _ => Err(reject(
            node,
            format!("Attention with rank-3 Q, K and V requires a positive {name} attribute"),
        )),
    }
}

/// `[batch, seq, heads * head_size]` to `[batch, heads, seq, head_size]`: the
/// Reshape run split ([`reshape_axis_runs`]) then [`transpose_value`].
fn split_heads(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    (operand, input): (&str, &Value),
    heads: u64,
) -> Result<Value, LowerError> {
    let hidden = input.shape[2];
    if !hidden.is_multiple_of(heads) {
        return Err(reject(
            node,
            format!(
                "Attention {operand} hidden size {hidden} is not divisible by its head count {heads}"
            ),
        ));
    }
    let split = [input.shape[0], input.shape[1], heads, hidden / heads];
    let reshaped = reshape_axis_runs(program, node, input, &split)?;
    transpose_value(program, node, &reshaped, &[0, 2, 1, 3])
}

/// The attention output back to `[batch, seq, heads * v_head_size]`: the
/// sequence axis moves ahead of the head axes, then every head axis merges.
/// A grouped output is read at its real `[batch, kv_heads, group, seq, size]`
/// shape, so the group and kv-head axes merge in the same run.
fn merge_heads(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    output: &Value,
) -> Result<Value, LowerError> {
    let real = output
        .flatten_source
        .as_ref()
        .map_or(&output.shape, |(shape, _)| shape);
    let rank = real.len() as u16;
    let perm: Vec<u16> = [0, rank - 2]
        .into_iter()
        .chain(1..rank - 2)
        .chain([rank - 1])
        .collect();
    let real_value = plain_value(output.node, real.clone());
    let moved = transpose_value(program, node, &real_value, &perm)?;
    let merged = [
        output.shape[0],
        output.shape[2],
        output.shape[1] * output.shape[3],
    ];
    reshape_axis_runs(program, node, &moved, &merged)
}

fn refuse_precision(node: &NodeProto<'_>, input_dtype: DType) -> Result<(), LowerError> {
    let Some(precision) = attr_int(node, "softmax_precision") else {
        return Ok(());
    };
    if precision == 0 {
        return Ok(());
    }
    if attribute_dtype(node, "softmax_precision", precision)? == input_dtype {
        return Ok(());
    }
    Err(reject(
        node,
        format!(
            "Attention softmax_precision {precision} differs from the input type: PROXIMAONNX-98"
        ),
    ))
}

fn attention_shape(
    node: &NodeProto<'_>,
    q: &Value,
    k: &Value,
    v: &Value,
    past: u64,
) -> Result<AttentionShape, LowerError> {
    if q.shape.len() != 4 || k.shape.len() != 4 || v.shape.len() != 4 {
        return Err(reject(
            node,
            format!(
                "Attention requires rank-4 Q, K and V, got {},{},{}",
                q.shape.len(),
                k.shape.len(),
                v.shape.len()
            ),
        ));
    }
    if q.shape[0] != k.shape[0] || q.shape[0] != v.shape[0] {
        return Err(reject(
            node,
            "Attention Q, K and V must share the batch dimension".to_string(),
        ));
    }
    if q.shape[3] != k.shape[3] {
        return Err(reject(
            node,
            "Attention Q and K head sizes must match".to_string(),
        ));
    }
    let q_heads = q.shape[1];
    let kv_heads = k.shape[1];
    if !q_heads.is_multiple_of(kv_heads) {
        return Err(reject(
            node,
            "Attention query heads must be a multiple of key heads".to_string(),
        ));
    }
    Ok(AttentionShape {
        batch: q.shape[0],
        q_heads,
        kv_heads,
        q_seq: q.shape[2],
        kv_seq: k.shape[2],
        past,
        head_size: q.shape[3],
        v_head_size: v.shape[3],
        group: q_heads / kv_heads,
    })
}

/// The raw score tensor. One query head reads one key head, so a plain
/// `Q @ K^T` when `q_heads == kv_heads`; otherwise the query heads split into
/// `(kv_heads, group)` and each group re-reads its key head.
fn score_contraction(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    dtype: DType,
    q: &Value,
    k: &Value,
    shape: &AttentionShape,
) -> Result<Value, LowerError> {
    if shape.group == 1 {
        let k_transposed = transpose_value(program, node, k, &[0, 1, 3, 2])?;
        return contract_operands(program, node, q, &k_transposed);
    }
    group_scores(program, dtype, q, k, shape)
}

fn group_scores(
    program: &mut Vec<Op>,
    dtype: DType,
    q: &Value,
    k: &Value,
    shape: &AttentionShape,
) -> Result<Value, LowerError> {
    let group_ones = ones_of_shape(program, dtype, &[shape.kv_heads, shape.group]);
    let q_read = IndexPattern {
        iter_rank: 5,
        axes: vec![
            single_term_axis(0),
            head_axis(1, 2, shape.group),
            single_term_axis(3),
            single_term_axis(4),
        ],
    };
    let ones_read = IndexPattern {
        iter_rank: 5,
        axes: vec![single_term_axis(1), single_term_axis(2)],
    };
    let q_grouped = build_elementwise_dtype(
        program,
        dtype,
        ScalarOp::Multiply,
        vec![
            (q.node, IndexMap::Affine(q_read)),
            (group_ones, IndexMap::Affine(ones_read)),
        ],
    );
    let q_grouped = plain_value(
        q_grouped,
        vec![
            shape.batch,
            shape.kv_heads,
            shape.group,
            shape.q_seq,
            shape.head_size,
        ],
    );

    let q_pattern = IndexPattern {
        iter_rank: 6,
        axes: vec![
            single_term_axis(0),
            single_term_axis(1),
            single_term_axis(2),
            single_term_axis(3),
            single_term_axis(5),
        ],
    };
    let k_pattern = IndexPattern {
        iter_rank: 6,
        axes: vec![
            single_term_axis(0),
            single_term_axis(1),
            single_term_axis(4),
            single_term_axis(5),
        ],
    };
    let product = build_elementwise_dtype(
        program,
        dtype,
        ScalarOp::Multiply,
        vec![
            (q_grouped.node, IndexMap::Affine(q_pattern)),
            (k.node, IndexMap::Affine(k_pattern)),
        ],
    );
    let reduced = build_reduce(
        program,
        ScalarOp::Add,
        ReduceInit::Zero,
        product,
        identity_pattern(6),
        projection(6, &[0, 1, 2, 3, 4]),
        Some("attention_scores".to_string()),
    );
    Ok(plain_value(
        reduced,
        vec![
            shape.batch,
            shape.kv_heads,
            shape.group,
            shape.q_seq,
            shape.kv_seq,
        ],
    ))
}

/// `query_head = kv_head * group + sub_head`, the affine read of one query
/// head through the `(u, g)` iteration axes.
fn head_axis(u_iter: u16, g_iter: u16, group: u64) -> AxisIndex {
    AxisIndex {
        terms: [
            AxisTerm::scaled(u_iter, group as i32),
            AxisTerm::projection(g_iter),
        ]
        .into_iter()
        .collect(),
        offset: 0,
        len: None,
    }
}

fn contract_operands(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    lhs: &Value,
    rhs: &Value,
) -> Result<Value, LowerError> {
    let lhs = contract_side(program, node, lhs, true)?;
    let rhs = contract_side(program, node, rhs, false)?;
    let (lhs_batch, rhs_batch) = contract_batches(node, &lhs, &rhs)?;
    let out_batch = broadcast_shapes(node, lhs_batch, rhs_batch)?;
    let groups = ContractGroups::of(node, &lhs, &rhs)?;
    let (lhs_pattern, rhs_pattern) = groups.patterns((lhs_batch, rhs_batch), &out_batch);
    let iter_rank = lhs_pattern.iter_rank;
    let product = multiply_patterns(program, (lhs.node, lhs_pattern), (rhs.node, rhs_pattern));
    let out_map = groups.output_map(iter_rank, out_batch.len());
    let reduced = sum_product(program, product, iter_rank, out_map);
    Ok(groups.output(reduced, &out_batch))
}

/// The scale applied to raw scores: the `scale` attribute, or
/// `1 / sqrt(head_size)` when it is absent or zero.
fn score_scale(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    dtype: DType,
    head_size: u64,
) -> NodeId {
    match attr_float(node, "scale") {
        Some(scale) if scale != 0.0 => scalar_constant(program, dtype, scale),
        _ => {
            let head_size = scalar_constant(program, dtype, head_size as ConstantLiteral);
            let root = build_elementwise_dtype(
                program,
                dtype,
                ScalarOp::SquareRoot,
                vec![(head_size, IndexMap::Affine(projection(0, &[])))],
            );
            build_elementwise_dtype(
                program,
                dtype,
                ScalarOp::Reciprocal,
                vec![(root, IndexMap::Affine(projection(0, &[])))],
            )
        }
    }
}

fn scale_scores(program: &mut Vec<Op>, dtype: DType, scores: &Value, scale: NodeId) -> Value {
    let rank = scores.shape.len();
    let id = build_elementwise_dtype(
        program,
        dtype,
        ScalarOp::Multiply,
        vec![
            (scores.node, IndexMap::Affine(identity_pattern(rank))),
            (scale, IndexMap::Affine(scalar_broadcast_pattern(rank))),
        ],
    );
    plain_value(id, scores.shape.clone())
}

/// `softcap * tanh(scores / softcap)`, applied before any mask so a masked
/// `-inf` stays `-inf` rather than leaking probability to it.
fn apply_softcap(
    program: &mut Vec<Op>,
    dtype: DType,
    scores: &Value,
    softcap: ConstantLiteral,
) -> Result<Value, LowerError> {
    if softcap <= 0.0 {
        return Ok(scores.clone());
    }
    let rank = scores.shape.len();
    let cap = scalar_constant(program, dtype, softcap);
    let divided = build_elementwise_dtype(
        program,
        dtype,
        ScalarOp::Divide,
        vec![
            (scores.node, IndexMap::Affine(identity_pattern(rank))),
            (cap, IndexMap::Affine(scalar_broadcast_pattern(rank))),
        ],
    );
    let bounded = build_elementwise_dtype(
        program,
        dtype,
        ScalarOp::Tanh,
        vec![(divided, IndexMap::Affine(identity_pattern(rank)))],
    );
    let id = build_elementwise_dtype(
        program,
        dtype,
        ScalarOp::Multiply,
        vec![
            (bounded, IndexMap::Affine(identity_pattern(rank))),
            (cap, IndexMap::Affine(scalar_broadcast_pattern(rank))),
        ],
    );
    Ok(plain_value(id, scores.shape.clone()))
}

/// The upper-triangle causal mask, as `Select(key > query, -inf, scores)`
/// over two broadcast `Iota`s, built at `[query, key]` rank and broadcast
/// into the scores' rank.
fn apply_causal(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    dtype: DType,
    scores: &Value,
    (shape, nonpad): (&AttentionShape, Option<NodeId>),
) -> Result<Value, LowerError> {
    if attr_int(node, "is_causal").unwrap_or(0) == 0 {
        return Ok(scores.clone());
    }
    let rank = scores.shape.len() as u16;
    let blocked = future_keys(program, dtype, rank, (shape, nonpad));
    Ok(block_keys(program, dtype, scores, blocked))
}

/// The keys no query may see: `key > query + offset`, where the offset is
/// the cached length, or `nonpad[b] - q_seq` per batch when `nonpad` is
/// given. The pair is the compare node and its read from the scores' rank.
fn future_keys(
    program: &mut Vec<Op>,
    dtype: DType,
    rank: u16,
    (shape, nonpad): (&AttentionShape, Option<NodeId>),
) -> (NodeId, IndexPattern) {
    let positions = query_positions(program, dtype, (shape, nonpad));
    let key_index = key_iota(program, dtype, shape.kv_seq);
    beyond_positions(program, (dtype, rank), positions, (key_index, 0.0, true))
}

/// Each query's absolute position, `i + offset`: the cached length, or
/// `nonpad[b] - q_seq` per batch (then `true`, with a `[batch, q_seq]` node).
fn query_positions(
    program: &mut Vec<Op>,
    dtype: DType,
    (shape, nonpad): (&AttentionShape, Option<NodeId>),
) -> (NodeId, bool) {
    let query_index = key_iota(program, dtype, shape.q_seq);
    let Some(lengths) = nonpad else {
        return (
            offset_positions(program, dtype, query_index, shape.past),
            false,
        );
    };
    let q_seq = scalar_constant(program, dtype, shape.q_seq as ConstantLiteral);
    let offsets = build_elementwise_dtype(
        program,
        dtype,
        ScalarOp::Subtract,
        vec![
            (lengths, IndexMap::Affine(identity_pattern(1))),
            (q_seq, IndexMap::Affine(scalar_broadcast_pattern(1))),
        ],
    );
    let positions = build_elementwise_dtype(
        program,
        dtype,
        ScalarOp::Add,
        vec![
            (query_index, IndexMap::Affine(projection(2, &[1]))),
            (offsets, IndexMap::Affine(projection(2, &[0]))),
        ],
    );
    (positions, true)
}

/// `key > position + shift` when `key_greater`, else `position + shift > key`,
/// with its read from the scores' rank: the one compare causal, padding and
/// both window sides share.
fn beyond_positions(
    program: &mut Vec<Op>,
    (dtype, rank): (DType, u16),
    (positions, per_batch): (NodeId, bool),
    (key_index, shift, key_greater): (NodeId, ConstantLiteral, bool),
) -> (NodeId, IndexPattern) {
    let pos_rank = if per_batch { 2 } else { 1 };
    let positions = if shift == 0.0 {
        positions
    } else {
        let amount = scalar_constant(program, dtype, shift);
        build_elementwise_dtype(
            program,
            dtype,
            ScalarOp::Add,
            vec![
                (positions, IndexMap::Affine(identity_pattern(pos_rank))),
                (amount, IndexMap::Affine(scalar_broadcast_pattern(pos_rank))),
            ],
        )
    };
    let (iter_rank, key_axes, pos_axes, read): (u16, &[u16], &[u16], _) = if per_batch {
        (3, &[2], &[0, 1], projection(rank, &[0, rank - 2, rank - 1]))
    } else {
        (2, &[1], &[0], projection(rank, &[rank - 2, rank - 1]))
    };
    let key = (key_index, IndexMap::Affine(projection(iter_rank, key_axes)));
    let pos = (positions, IndexMap::Affine(projection(iter_rank, pos_axes)));
    let operands = if key_greater {
        vec![key, pos]
    } else {
        vec![pos, key]
    };
    let node = build_elementwise_dtype(program, dtype, ScalarOp::Greater, operands);
    (node, read)
}

/// `left_window_size` and `right_window_size` bound each query to keys in
/// `[position - left, position + right]`; `-1` leaves a side unbounded, and
/// the positions offset by the cache exactly as the causal mask's do.
fn apply_window(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    dtype: DType,
    scores: &Value,
    (shape, nonpad): (&AttentionShape, Option<NodeId>),
) -> Result<Value, LowerError> {
    let left = window_bound(node, "left_window_size")?;
    let right = window_bound(node, "right_window_size")?;
    if left < 0 && right < 0 {
        return Ok(scores.clone());
    }
    let rank = scores.shape.len() as u16;
    let positions = query_positions(program, dtype, (shape, nonpad));
    let key_index = key_iota(program, dtype, shape.kv_seq);
    let mut windowed = scores.clone();
    if right >= 0 {
        let shift = right as ConstantLiteral;
        let blocked = beyond_positions(program, (dtype, rank), positions, (key_index, shift, true));
        windowed = block_keys(program, dtype, &windowed, blocked);
    }
    if left >= 0 {
        let shift = -(left as ConstantLiteral);
        let blocked =
            beyond_positions(program, (dtype, rank), positions, (key_index, shift, false));
        windowed = block_keys(program, dtype, &windowed, blocked);
    }
    Ok(windowed)
}

fn window_bound(node: &NodeProto<'_>, name: &str) -> Result<i64, LowerError> {
    match attr_int(node, name).unwrap_or(-1) {
        bound if bound >= -1 => Ok(bound),
        bound => Err(reject(
            node,
            format!("Attention {name} {bound} is not -1 or nonnegative"),
        )),
    }
}

fn key_iota(program: &mut Vec<Op>, dtype: DType, extent: u64) -> NodeId {
    append(
        program,
        Op::Iota {
            dtype,
            extent: Extent::Static(extent as u32),
        },
    )
}

fn compare_greater(
    program: &mut Vec<Op>,
    dtype: DType,
    (lhs, lhs_axes): (NodeId, &[u16]),
    (rhs, rhs_axes): (NodeId, &[u16]),
) -> NodeId {
    build_elementwise_dtype(
        program,
        dtype,
        ScalarOp::Greater,
        vec![
            (lhs, IndexMap::Affine(projection(2, lhs_axes))),
            (rhs, IndexMap::Affine(projection(2, rhs_axes))),
        ],
    )
}

/// `Select(blocked, -inf, scores)`: the one masking step causal and padding
/// share, with `blocked` read at the scores' rank through its pattern.
fn block_keys(
    program: &mut Vec<Op>,
    dtype: DType,
    scores: &Value,
    (blocked, read): (NodeId, IndexPattern),
) -> Value {
    let rank = scores.shape.len();
    let negative_infinity = scalar_constant(program, dtype, ConstantLiteral::NEG_INFINITY);
    let id = build_elementwise_dtype(
        program,
        dtype,
        ScalarOp::Select,
        vec![
            (blocked, IndexMap::Affine(read)),
            (
                negative_infinity,
                IndexMap::Affine(scalar_broadcast_pattern(rank)),
            ),
            (scores.node, IndexMap::Affine(identity_pattern(rank))),
        ],
    );
    plain_value(id, scores.shape.clone())
}

/// `nonpad_kv_seqlen` (input 6) read at the scores' dtype through an
/// `Identity` retag, as `Cast` reads an integer input; `None` when absent.
fn lookup_nonpad(
    program: &mut Vec<Op>,
    values: &BTreeMap<String, Value>,
    node: &NodeProto<'_>,
    (dtype, shape): (DType, &AttentionShape),
) -> Result<Option<NodeId>, LowerError> {
    if optional_input(node, 6).is_none() {
        return Ok(None);
    }
    if shape.past != 0 {
        return Err(reject(
            node,
            "Attention nonpad_kv_seqlen cannot combine with past_key".to_string(),
        ));
    }
    let lengths = lookup_materialized(program, values, node, 6)?;
    if lengths.shape != [shape.batch] {
        return Err(reject(
            node,
            format!(
                "Attention nonpad_kv_seqlen shape {:?} is not [batch] = [{}]",
                lengths.shape, shape.batch
            ),
        ));
    }
    let retagged = build_elementwise_dtype(
        program,
        dtype,
        ScalarOp::Identity,
        vec![(lengths.node, IndexMap::Affine(identity_pattern(1)))],
    );
    Ok(Some(retagged))
}

/// Keys at or past `nonpad[b]` are padding: `key > nonpad[b] - 1` blocks them.
fn apply_padding(
    program: &mut Vec<Op>,
    dtype: DType,
    scores: &Value,
    (shape, nonpad): (&AttentionShape, Option<NodeId>),
) -> Value {
    let Some(lengths) = nonpad else {
        return scores.clone();
    };
    let rank = scores.shape.len() as u16;
    let one = scalar_constant(program, dtype, 1.0);
    let last_valid = build_elementwise_dtype(
        program,
        dtype,
        ScalarOp::Subtract,
        vec![
            (lengths, IndexMap::Affine(identity_pattern(1))),
            (one, IndexMap::Affine(scalar_broadcast_pattern(1))),
        ],
    );
    let key_index = key_iota(program, dtype, shape.kv_seq);
    let blocked = compare_greater(program, dtype, (key_index, &[1]), (last_valid, &[0]));
    block_keys(
        program,
        dtype,
        scores,
        (blocked, projection(rank, &[0, rank - 1])),
    )
}

/// Query positions shifted by the cached length, so query `i` sees keys up
/// to `past + i`.
fn offset_positions(program: &mut Vec<Op>, dtype: DType, positions: NodeId, past: u64) -> NodeId {
    if past == 0 {
        return positions;
    }
    let offset = scalar_constant(program, dtype, past as ConstantLiteral);
    build_elementwise_dtype(
        program,
        dtype,
        ScalarOp::Add,
        vec![
            (positions, IndexMap::Affine(identity_pattern(1))),
            (offset, IndexMap::Affine(scalar_broadcast_pattern(1))),
        ],
    )
}

/// The mask at the full key length: a last axis shorter than past plus
/// current keys is padded with `-inf` (`false` for a bool mask) through
/// [`concat_pair`], as the reference pads it; any other misfit refuses
/// naming both shapes.
fn fit_mask(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    mask: Value,
    is_bool: bool,
    shape: &AttentionShape,
) -> Result<Value, LowerError> {
    let target = [shape.batch, shape.q_heads, shape.q_seq, shape.kv_seq];
    let last = mask.shape.last().copied().unwrap_or(0);
    let fits = mask.shape.len() <= target.len()
        && last >= 1
        && last <= shape.kv_seq
        && mask.shape[..mask.shape.len() - 1]
            .iter()
            .rev()
            .zip(target[..3].iter().rev())
            .all(|(&have, &want)| have == want || have == 1);
    if !fits {
        return Err(reject(
            node,
            format!(
                "Attention attn_mask shape {:?} does not broadcast to {target:?}",
                mask.shape
            ),
        ));
    }
    if last == shape.kv_seq {
        return Ok(mask);
    }
    pad_mask_keys(program, node, &mask, is_bool, shape.kv_seq - last)
}

fn pad_mask_keys(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    mask: &Value,
    is_bool: bool,
    width: u64,
) -> Result<Value, LowerError> {
    let dtype = dtype_or_error(program, mask.node, node)?;
    let mut pad_shape = mask.shape.clone();
    let axis = pad_shape.len() - 1;
    pad_shape[axis] = width;
    let value = if is_bool {
        0.0
    } else {
        ConstantLiteral::NEG_INFINITY
    };
    let padding = append(
        program,
        Op::Constant {
            dtype,
            shape: pad_shape
                .iter()
                .map(|&extent| Extent::Static(extent as u32))
                .collect(),
            value,
        },
    );
    concat_pair(program, node, mask, &plain_value(padding, pad_shape), axis)
}

/// The mask's read at the scores' rank. Grouped scores are
/// `[batch, kv_heads, group, q, key]`, so a mask head axis of `q_heads` is
/// read as `kv_head * group + sub_head` through [`head_axis`], the same
/// order `group_scores` reads Q with; a unit axis broadcasts.
fn mask_pattern(mask: &Value, scores_shape: &[u64], shape: &AttentionShape) -> IndexPattern {
    if shape.group == 1 {
        return operand_pattern(mask, scores_shape);
    }
    let leading = 4 - mask.shape.len();
    let axes = mask
        .shape
        .iter()
        .enumerate()
        .map(|(index, &extent)| match (extent, leading + index) {
            (1, _) => AxisIndex::default(),
            (_, 0) => single_term_axis(0),
            (_, 1) => head_axis(1, 2, shape.group),
            (_, 2) => single_term_axis(3),
            _ => single_term_axis(4),
        })
        .collect();
    IndexPattern { iter_rank: 5, axes }
}

/// The additive or boolean attention mask, broadcast to the scores. A float
/// mask adds; a bool mask selects `-inf` where false.
fn apply_mask(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    values: &BTreeMap<String, Value>,
    fold: &FoldState,
    dtype: DType,
    scores: Value,
    shape: &AttentionShape,
) -> Result<Value, LowerError> {
    let Some(mask_name) = optional_input(node, 3) else {
        return Ok(scores);
    };
    let is_bool = fold.element_types.get(mask_name).copied() == Some(9);
    let mask = lookup_materialized(program, values, node, 3)?;
    let mask = fit_mask(program, node, mask, is_bool, shape)?;
    let rank = scores.shape.len();
    let pattern = mask_pattern(&mask, &scores.shape, shape);
    let id = if is_bool {
        let negative_infinity = scalar_constant(program, dtype, ConstantLiteral::NEG_INFINITY);
        build_elementwise_dtype(
            program,
            dtype,
            ScalarOp::Select,
            vec![
                (mask.node, IndexMap::Affine(pattern)),
                (scores.node, IndexMap::Affine(identity_pattern(rank))),
                (
                    negative_infinity,
                    IndexMap::Affine(scalar_broadcast_pattern(rank)),
                ),
            ],
        )
    } else {
        build_elementwise_dtype(
            program,
            dtype,
            ScalarOp::Add,
            vec![
                (scores.node, IndexMap::Affine(identity_pattern(rank))),
                (mask.node, IndexMap::Affine(pattern)),
            ],
        )
    };
    Ok(plain_value(id, scores.shape.clone()))
}

/// The shifted-max softmax over the last (key) axis: [`lower_softmax`]'s
/// four-step composition, generalized to any rank.
fn softmax_last(program: &mut Vec<Op>, dtype: DType, scores: &Value) -> Result<Value, LowerError> {
    let rank = scores.shape.len();
    let kept: Vec<u16> = (0..(rank - 1) as u16).collect();
    let out_map = projection(rank as u16, &kept);
    let row_max = build_reduce(
        program,
        ScalarOp::Maximum,
        ReduceInit::NegativeInfinity,
        scores.node,
        identity_pattern(rank),
        out_map.clone(),
        None,
    );
    let row_max = guard_row(
        program,
        (dtype, rank - 1),
        row_max,
        ConstantLiteral::NEG_INFINITY,
        0.0,
    );
    let shifted = build_elementwise_dtype(
        program,
        dtype,
        ScalarOp::Subtract,
        vec![
            (scores.node, IndexMap::Affine(identity_pattern(rank))),
            (row_max, IndexMap::Affine(out_map.clone())),
        ],
    );
    let exponentiated = build_elementwise_dtype(
        program,
        dtype,
        ScalarOp::Exponential,
        vec![(shifted, IndexMap::Affine(identity_pattern(rank)))],
    );
    let row_sum = build_reduce(
        program,
        ScalarOp::Add,
        ReduceInit::Zero,
        exponentiated,
        identity_pattern(rank),
        out_map.clone(),
        None,
    );
    let row_sum = guard_row(program, (dtype, rank - 1), row_sum, 0.0, 1.0);
    let id = build_elementwise_dtype(
        program,
        dtype,
        ScalarOp::Divide,
        vec![
            (exponentiated, IndexMap::Affine(identity_pattern(rank))),
            (row_sum, IndexMap::Affine(out_map)),
        ],
    );
    Ok(plain_value(id, scores.shape.clone()))
}

/// `Select(row > floor, row, fallback)` over a per-row reduction, so a fully
/// masked row (max `-inf`, sum 0) keeps the reference's zero row instead of
/// `exp(-inf - -inf)`.
fn guard_row(
    program: &mut Vec<Op>,
    (dtype, rank): (DType, usize),
    row: NodeId,
    floor: ConstantLiteral,
    fallback: ConstantLiteral,
) -> NodeId {
    let floor = scalar_constant(program, dtype, floor);
    let fallback = scalar_constant(program, dtype, fallback);
    let attended = build_elementwise_dtype(
        program,
        dtype,
        ScalarOp::Greater,
        vec![
            (row, IndexMap::Affine(identity_pattern(rank))),
            (floor, IndexMap::Affine(scalar_broadcast_pattern(rank))),
        ],
    );
    build_elementwise_dtype(
        program,
        dtype,
        ScalarOp::Select,
        vec![
            (attended, IndexMap::Affine(identity_pattern(rank))),
            (row, IndexMap::Affine(identity_pattern(rank))),
            (fallback, IndexMap::Affine(scalar_broadcast_pattern(rank))),
        ],
    )
}

fn value_mix(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    dtype: DType,
    probabilities: &Value,
    v: &Value,
    shape: &AttentionShape,
) -> Result<Value, LowerError> {
    if shape.group == 1 {
        return contract_operands(program, node, probabilities, v);
    }
    group_value_mix(program, dtype, probabilities, v, shape)
}

fn group_value_mix(
    program: &mut Vec<Op>,
    dtype: DType,
    probabilities: &Value,
    v: &Value,
    shape: &AttentionShape,
) -> Result<Value, LowerError> {
    let prob_pattern = IndexPattern {
        iter_rank: 6,
        axes: (0..5).map(single_term_axis).collect(),
    };
    let v_pattern = IndexPattern {
        iter_rank: 6,
        axes: vec![
            single_term_axis(0),
            single_term_axis(1),
            single_term_axis(4),
            single_term_axis(5),
        ],
    };
    let product = build_elementwise_dtype(
        program,
        dtype,
        ScalarOp::Multiply,
        vec![
            (probabilities.node, IndexMap::Affine(prob_pattern)),
            (v.node, IndexMap::Affine(v_pattern)),
        ],
    );
    let reduced = build_reduce(
        program,
        ScalarOp::Add,
        ReduceInit::Zero,
        product,
        identity_pattern(6),
        projection(6, &[0, 1, 2, 3, 5]),
        Some("attention_mix".to_string()),
    );
    Ok(Value {
        node: reduced,
        shape: vec![shape.batch, shape.q_heads, shape.q_seq, shape.v_head_size],
        view: None,
        flatten_source: Some((
            vec![
                shape.batch,
                shape.kv_heads,
                shape.group,
                shape.q_seq,
                shape.v_head_size,
            ],
            vec![1, 2, 1, 1],
        )),
    })
}

/// A permuted [`IndexMap`] over [`ScalarOp::Identity`] -- [`lower_transpose`]'s
/// read for a plain value.
pub(super) fn transpose_value(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    input: &Value,
    perm: &[u16],
) -> Result<Value, LowerError> {
    let rank = input.shape.len();
    let mut inverse = vec![0u16; rank];
    for (destination, &source) in perm.iter().enumerate() {
        inverse[source as usize] = destination as u16;
    }
    let pattern = projection(rank as u16, &inverse);
    let dtype = dtype_or_error(program, input.node, node)?;
    let id = build_elementwise_dtype(
        program,
        dtype,
        ScalarOp::Identity,
        vec![(input.node, IndexMap::Affine(pattern))],
    );
    let out_shape: Vec<u64> = perm
        .iter()
        .map(|&axis| input.shape[axis as usize])
        .collect();
    Ok(plain_value(id, out_shape))
}

/// A rank-0 constant in the scores' own dtype, so no element type is ever
/// spelled at the call site.
fn scalar_constant(program: &mut Vec<Op>, dtype: DType, value: ConstantLiteral) -> NodeId {
    append(
        program,
        Op::Constant {
            dtype,
            shape: Vec::new(),
            value,
        },
    )
}
