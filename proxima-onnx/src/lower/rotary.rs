//! `RotaryEmbedding` (opset 23): the reference's own steps composed from the
//! lowering's movement and elementwise helpers -- head transposes
//! ([`transpose_value`]), a position gather ([`gather_op`]), lane windows
//! ([`slice_axis_range`], and [`slice_axis_strided`] for interleaved pairs),
//! `Multiply`/`Add`/`Subtract` through [`build_elementwise_dtype`], and joins
//! through [`concat_pair`]. No new `Op` form or `ScalarOp` is introduced.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use proxima_numeric::DType;
use proxima_tensor::{IndexMap, NodeId, Op, ScalarOp, projection};

use super::attention::transpose_value;
use super::extra::{bind_value, reject};
use super::movement::{gather_positions, reshape_axis_runs};
use super::{
    FoldState, LowerError, SliceWindow, Value, attr_int, build_elementwise_dtype, concat_pair,
    dtype_or_error, gather_covered, gather_op, gathered_value, identity_pattern, lookup,
    lookup_materialized, materialize_view, optional_input, plain_value, refuse_flattened,
    slice_axis_range, slice_axis_strided,
};
use crate::messages::NodeProto;

/// `RotaryEmbedding(input, cos_cache, sin_cache, position_ids?)` with a single
/// output of the input's own shape.
pub(super) fn lower_rotary_embedding(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let input = lookup_materialized(program, values, node, 0)?;
    let dtype = dtype_or_error(program, input.node, node)?;
    let heads = heads_last(program, node, &input)?;
    let head_size = heads.shape[3];
    let rotary = rotary_width(node, head_size)?;
    let caches = position_caches(program, values, node, rotary / 2)?;
    let rotating = slice_axis_range(program, &heads, 3, 0, rotary);
    let passing = slice_axis_range(program, &heads, 3, rotary, head_size - rotary);
    let interleaved = attr_int(node, "interleaved").unwrap_or(0) != 0;
    let pairs = rotate(program, dtype, &rotating, &caches, interleaved);
    let turned = join_pairs(program, fold, node, pairs, interleaved)?;
    let joined = concat_pair(program, node, &turned, &passing, 3)?;
    let output = restore_layout(program, node, &input, &joined)?;
    bind_value(values, node, output);
    Ok(())
}

// [batch, seq, heads, head_size]: a rank-4 input swaps its head and sequence axes, a rank-3 one splits its hidden axis
fn heads_last(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    input: &Value,
) -> Result<Value, LowerError> {
    match input.shape.len() {
        4 => transpose_value(program, node, input, &[0, 2, 1, 3]),
        3 => split_hidden(program, node, input),
        rank => Err(reject(
            node,
            format!("RotaryEmbedding input must be rank 3 or 4, got rank {rank}"),
        )),
    }
}

fn split_hidden(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    input: &Value,
) -> Result<Value, LowerError> {
    let hidden = input.shape[2];
    let count = match attr_int(node, "num_heads") {
        Some(count) if count > 0 && hidden.is_multiple_of(count as u64) => count as u64,
        declared => {
            let reason = format!(
                "RotaryEmbedding with rank-3 input needs a positive num_heads dividing hidden size {hidden}, got {declared:?}"
            );
            return Err(reject(node, reason));
        }
    };
    let split = [input.shape[0], input.shape[1], count, hidden / count];
    let reshaped = reshape_axis_runs(program, node, input, &split)?;
    materialize_view(program, node, &reshaped)
}

fn rotary_width(node: &NodeProto<'_>, head_size: u64) -> Result<u64, LowerError> {
    let declared = attr_int(node, "rotary_embedding_dim").unwrap_or(0);
    let width = if declared == 0 {
        head_size
    } else {
        declared as u64
    };
    if width % 2 == 1 || width > head_size {
        let reason = format!(
            "RotaryEmbedding rotary_embedding_dim {width} must be even and at most the head size {head_size}"
        );
        return Err(reject(node, reason));
    }
    Ok(width)
}

// cos and sin as [batch, seq, pairs]: gathered by position_ids when given, else already per position
fn position_caches(
    program: &mut Vec<Op>,
    values: &BTreeMap<String, Value>,
    node: &NodeProto<'_>,
    pairs: u64,
) -> Result<[Value; 2], LowerError> {
    let mut caches = Vec::new();
    for index in [1, 2] {
        let cache = lookup_materialized(program, values, node, index)?;
        check_cache(node, &cache, pairs)?;
        let positioned = match optional_input(node, 3) {
            Some(_) => by_position(program, values, node, &cache)?,
            None => cache,
        };
        caches.push(positioned);
    }
    let sin = caches.remove(1);
    Ok([caches.remove(0), sin])
}

fn check_cache(node: &NodeProto<'_>, cache: &Value, pairs: u64) -> Result<(), LowerError> {
    let wanted_rank = if optional_input(node, 3).is_some() {
        2
    } else {
        3
    };
    if cache.shape.len() != wanted_rank || cache.shape.last() != Some(&pairs) {
        let reason = format!(
            "RotaryEmbedding cache shape {:?} must be rank {wanted_rank} with last axis rotary_embedding_dim/2 = {pairs}",
            cache.shape
        );
        return Err(reject(node, reason));
    }
    Ok(())
}

fn by_position(
    program: &mut Vec<Op>,
    values: &BTreeMap<String, Value>,
    node: &NodeProto<'_>,
    cache: &Value,
) -> Result<Value, LowerError> {
    let indices = lookup(values, node, 3)?.clone();
    refuse_flattened(node, &indices)?;
    let covered = gather_covered(0, cache.shape.len(), &indices);
    let id = gather_op(program, node, cache, &indices, (0, &covered))?;
    let gathered = gathered_value(id, cache, &indices, (0, &covered));
    materialize_view(program, node, &gathered)
}

// real = cos*x1 - sin*x2 and imag = sin*x1 + cos*x2, the caches broadcast over the head axis
fn rotate(
    program: &mut Vec<Op>,
    dtype: DType,
    rotating: &Value,
    [cos, sin]: &[Value; 2],
    interleaved: bool,
) -> [Value; 2] {
    let [first, second] = pair_lanes(program, rotating, interleaved);
    let mut scaled = |cache: &Value, lane: &Value| {
        let cache_read = IndexMap::Affine(projection(4, &[0, 1, 3]));
        let lane_read = IndexMap::Affine(identity_pattern(4));
        let operands = alloc::vec![(cache.node, cache_read), (lane.node, lane_read)];
        build_elementwise_dtype(program, dtype, ScalarOp::Multiply, operands)
    };
    let terms = [
        scaled(cos, &first),
        scaled(sin, &second),
        scaled(sin, &first),
        scaled(cos, &second),
    ];
    let real = combine(program, dtype, ScalarOp::Subtract, [terms[0], terms[1]]);
    let imag = combine(program, dtype, ScalarOp::Add, [terms[2], terms[3]]);
    [
        plain_value(real, first.shape.clone()),
        plain_value(imag, first.shape),
    ]
}

fn combine(
    program: &mut Vec<Op>,
    dtype: DType,
    body: ScalarOp,
    [left, right]: [NodeId; 2],
) -> NodeId {
    let read = || IndexMap::Affine(identity_pattern(4));
    let operands = alloc::vec![(left, read()), (right, read())];
    build_elementwise_dtype(program, dtype, body, operands)
}

// the two halves of the lanes, or their even and odd lanes when interleaved
fn pair_lanes(program: &mut Vec<Op>, rotating: &Value, interleaved: bool) -> [Value; 2] {
    let pairs = rotating.shape[3] / 2;
    if interleaved {
        [0, 1].map(|start| {
            let window = SliceWindow {
                start,
                step: 2,
                length: pairs,
            };
            slice_axis_strided(program, rotating, 3, window)
        })
    } else {
        [0, pairs].map(|start| slice_axis_range(program, rotating, 3, start, pairs))
    }
}

// [real, imag] concatenated; interleaved puts real on the even lanes and imag on the odd ones
fn join_pairs(
    program: &mut Vec<Op>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
    [real, imag]: [Value; 2],
    interleaved: bool,
) -> Result<Value, LowerError> {
    let joined = concat_pair(program, node, &real, &imag, 3)?;
    if !interleaved {
        return Ok(joined);
    }
    let pairs = real.shape[3] as u32;
    let positions: Vec<u32> = (0..2 * pairs)
        .map(|lane| (lane % 2) * pairs + lane / 2)
        .collect();
    gather_positions(program, fold, node, (&joined, 3, "pairs"), &positions)
}

fn restore_layout(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    input: &Value,
    joined: &Value,
) -> Result<Value, LowerError> {
    if input.shape.len() == 4 {
        return transpose_value(program, node, joined, &[0, 2, 1, 3]);
    }
    reshape_axis_runs(program, node, joined, &input.shape)
}
