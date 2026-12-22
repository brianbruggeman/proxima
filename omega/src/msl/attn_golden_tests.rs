//! Cached-attention op builders that tests outside this file bind against.

use alloc::vec;

use proxima_tensor::Layout;

use super::*;

pub fn attention_op(
    operand_count: u32,
    groups: u64,
    head_dim: u64,
    cached_key_rows: u64,
    new_key_rows: u64,
    cached_lower_inclusive: i64,
) -> BoundOp {
    BoundOp::new(
        NodeId(operand_count),
        DType::FLOAT32,
        vec![1, 1, groups, head_dim],
        BoundOpKind::CachedAttention {
            operands: (0..operand_count)
                .map(|index| {
                    (
                        NodeId(index),
                        Layout {
                            base: 0,
                            strides: vec![1_i64].into(),
                        },
                        None,
                        None,
                    )
                })
                .collect(),
            query_rows: 1,
            cached_key_rows,
            new_key_rows,
            kv_heads: 1,
            query_groups: groups,
            head_dim,
            rotary_dim: head_dim,
            scale: 1.0,
            cached_lower_inclusive,
            new_upper_inclusive: 0,
            arithmetic: proxima_tensor::CachedAttentionArithmetic::OnlineF32,
            attention_sink: false,
            planes: proxima_tensor::bind::ScorePlanes::Paired,
        },
    )
}

/// [`attention_op`] at `rows` new query rows with one new key per row, the
/// shape speculative verify binds: eight query heads over one kv head.
#[cfg(feature = "metal-attn-split-rows")]
pub fn attention_rows_op(
    operand_count: u32,
    groups: u64,
    head_dim: u64,
    cached_key_rows: u64,
    rows: u64,
    cached_lower_inclusive: i64,
) -> BoundOp {
    let mut op = attention_op(
        operand_count,
        groups,
        head_dim,
        cached_key_rows,
        rows,
        cached_lower_inclusive,
    );
    op.extents = vec![rows, 1, groups, head_dim];
    let BoundOpKind::CachedAttention { query_rows, .. } = &mut op.kind else {
        unreachable!("attention_op always builds a CachedAttention kind");
    };
    *query_rows = rows;
    op
}
