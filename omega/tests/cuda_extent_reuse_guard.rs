//! Real-program guard for CUDA kernel reuse across a KV extent change: a
//! gqa decode program bound at two cached lengths must reuse kernels whose
//! source, entry, bindings, grid and extra outputs equal a fresh emit op for op.

#![cfg(feature = "cuda")]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use omega::cuda::executes;
use omega::cuda::target::Target;
use omega::{EmitDevice, emit_cuda_on_device, emit_cuda_reusing, emit_cuda_with_policy};
use proxima_tensor::spec::qk_norm_cached_forward_program;
use proxima_tensor::{BoundOp, BoundOpKind, NodeId, bind_with_fusion, infer, prune_dead};
use proxima_numeric::{NumericPolicy};

const VOCAB: u32 = 64;
const EMBEDDING: u32 = 512;
const FEED_FORWARD: u32 = 128;
const QUERY_HEADS: u32 = 8;
const KV_HEADS: u32 = 1;
const HEAD_DIM: u32 = 64;
const LAYERS: u32 = 2;

fn resolved_at(cached_len: u64, policy: NumericPolicy) -> Vec<BoundOp> {
    let (program, logits, _) = qk_norm_cached_forward_program(
        VOCAB,
        EMBEDDING,
        FEED_FORWARD,
        QUERY_HEADS,
        KV_HEADS,
        HEAD_DIM,
        LAYERS,
    )
    .expect("the gqa decode program builds");
    let shapes = infer(&program, &[1, cached_len]).expect("the decode program infers");
    let outputs: Vec<NodeId> = vec![logits];
    let bound = bind_with_fusion(&program, &shapes, &outputs, false, policy)
        .expect("the decode program binds with the CUDA lane's own narrowing policy");
    prune_dead(bound, &outputs)
}

#[test]
fn reused_kernels_equal_fresh_emit_for_every_op_of_a_real_decode_program() {
    let policy = NumericPolicy::default()
        .with_accumulator_narrowing()
        .with_flash_narrowing(true);
    let previous = resolved_at(31, policy);
    let resolved = resolved_at(33, policy);
    let previous_kernels = previous
        .iter()
        .map(|bound| emit_cuda_with_policy(bound, policy).expect("previous op emits"))
        .collect::<Vec<_>>();
    let (kernels, reused) = emit_cuda_reusing(
        &previous,
        previous_kernels,
        &resolved,
        policy,
        EmitDevice::default(),
        &executes(&Target::CUDA),
    )
    .expect("reuse succeeds");
    assert!(!resolved.is_empty(), "the decode program has ops");
    assert!(
        previous
            .iter()
            .zip(&resolved)
            .any(|(old, new)| old.extents != new.extents),
        "the cached length change must move at least one op extent"
    );
    assert_eq!(
        reused,
        resolved.len(),
        "every op of the decode program reuses its kernel across the extent change"
    );
    for (bound, kernel) in resolved.iter().zip(&kernels) {
        let fresh = emit_cuda_with_policy(bound, policy).expect("fresh op emits");
        assert_eq!(
            kernel.source, fresh.source,
            "source for node {:?}",
            bound.node
        );
        assert_eq!(kernel.entry, fresh.entry, "entry for node {:?}", bound.node);
        assert_eq!(
            kernel.bindings, fresh.bindings,
            "bindings for node {:?}",
            bound.node
        );
        assert_eq!(kernel.grid, fresh.grid, "grid for node {:?}", bound.node);
        assert_eq!(kernel, &fresh, "whole kernel for node {:?}", bound.node);
    }
}

#[test]
fn reused_cooperative_kernels_equal_fresh_emit_across_cached_length_jumps() {
    let policy = NumericPolicy::default()
        .with_reassociation(true)
        .with_accumulator_narrowing()
        .with_flash_narrowing(true);
    for (from, to) in [(8, 3), (3, 6), (0, 1), (1, 7), (31, 2), (2, 33)] {
        let previous = resolved_at(from, policy);
        let resolved = resolved_at(to, policy);
        let previous_kernels = previous
            .iter()
            .map(|bound| emit_cuda_with_policy(bound, policy).expect("previous op emits"))
            .collect::<Vec<_>>();
        let (kernels, _) = emit_cuda_reusing(
            &previous,
            previous_kernels,
            &resolved,
            policy,
            EmitDevice::default(),
            &executes(&Target::CUDA),
        )
        .expect("reuse succeeds");
        for (bound, kernel) in resolved.iter().zip(&kernels) {
            let fresh = emit_cuda_with_policy(bound, policy).expect("fresh op emits");
            assert!(
                kernel == &fresh,
                "reused kernel for node {:?} moving {from} -> {to} differs from a fresh emit",
                bound.node
            );
        }
    }
}

const PROBED: EmitDevice = EmitDevice {
    multiprocessors: 36,
};

fn fused_resolved_at(cached_len: u64, policy: NumericPolicy) -> Vec<BoundOp> {
    let (program, logits, _) = qk_norm_cached_forward_program(
        VOCAB,
        EMBEDDING,
        FEED_FORWARD,
        QUERY_HEADS,
        KV_HEADS,
        HEAD_DIM,
        LAYERS,
    )
    .expect("the gqa decode program builds");
    let shapes = infer(&program, &[1, cached_len]).expect("the decode program infers");
    let outputs: Vec<NodeId> = vec![logits];
    let bound = bind_with_fusion(&program, &shapes, &outputs, true, policy)
        .expect("the decode program binds with its attention fused");
    prune_dead(bound, &outputs)
}

#[test]
fn reused_kernels_equal_fresh_emit_on_a_36_multiprocessor_device_with_attention_split() {
    let policy = NumericPolicy::default()
        .with_reassociation(true)
        .with_accumulator_narrowing()
        .with_flash_narrowing(true);
    let mut split_attentions = 0_usize;
    for (from, to) in [(31, 33), (33, 2), (2, 40), (0, 1), (1, 7)] {
        let previous = fused_resolved_at(from, policy);
        let resolved = fused_resolved_at(to, policy);
        let previous_kernels = previous
            .iter()
            .map(|bound| {
                emit_cuda_on_device(bound, policy, PROBED).expect("previous op emits")
            })
            .collect::<Vec<_>>();
        let (kernels, _) = emit_cuda_reusing(
            &previous,
            previous_kernels,
            &resolved,
            policy,
            PROBED,
            &executes(&Target::CUDA),
        )
        .expect("reuse succeeds");
        for (bound, kernel) in resolved.iter().zip(&kernels) {
            let fresh = emit_cuda_on_device(bound, policy, PROBED).expect("fresh op emits");
            assert!(
                kernel == &fresh,
                "reused kernel for node {:?} moving {from} -> {to} on 36 multiprocessors differs from a fresh emit",
                bound.node
            );
            split_attentions += usize::from(
                matches!(bound.kind, BoundOpKind::CachedAttention { .. })
                    && !kernel.prologue.is_empty(),
            );
        }
    }
    assert!(
        split_attentions > 0,
        "no cached attention split on 36 multiprocessors, so the split fields went unexercised"
    );
}
