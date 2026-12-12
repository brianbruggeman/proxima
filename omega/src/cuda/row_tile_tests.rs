use alloc::vec::Vec;

use proxima_numeric::NumericPolicy;
use proxima_tensor::{BoundOp, BoundOpKind, ScalarOp};

use super::row_tile::{ROW_TILE, row_tile_axis};
use super::target::Target;
use super::tests::{matmul_reduce_op, q4_0_matvec_op, stacked_expert_op};
use super::executes;
use crate::fixture_format::reading_packed;
use crate::lowering::{Codec, lower};

fn batched_strides(mut bound: BoundOp) -> BoundOp {
    let BoundOpKind::Reduce { operands, .. } = &mut bound.kind else {
        panic!("the fixture always builds a Reduce fold");
    };
    for operand in operands.iter_mut() {
        operand.1.strides[0] = if operand.3.is_some() { 0 } else { 64 };
    }
    bound
}

fn batched_q4_0(rows: u32, weight_first: bool) -> BoundOp {
    batched_strides(q4_0_matvec_op(rows, 64, weight_first).0)
}

fn batched_packed(rows: u32, weight_first: bool, codec: Codec) -> BoundOp {
    let (bound, weight) = q4_0_matvec_op(rows, 64, weight_first);
    batched_strides(reading_packed(bound, weight, codec))
}

fn packed_reduce_case(bound: BoundOp, elements: usize) -> BoundOp {
    let Some(codec) = Codec::every()
        .find(|codec| codec.packed_len(elements).is_some() && codec.packed_elements() > 1)
    else {
        panic!("a packed codec fits the reduction");
    };
    reading_packed(bound.clone(), bound.operands()[0].0, codec)
}

fn broadcast_batched_q4_0(rows: u32) -> BoundOp {
    let mut bound = batched_q4_0(rows, true);
    let BoundOpKind::Reduce {
        epilogue_broadcast_axes,
        ..
    } = &mut bound.kind
    else {
        panic!("q4_0_matvec_op always builds a Reduce fold");
    };
    epilogue_broadcast_axes.push(1);
    bound
}

fn gathered_packed_expert() -> BoundOp {
    packed_reduce_case(stacked_expert_op(8, 128, 512, 8), 512)
}

#[test]
fn row_tile_lowering_matches_the_cuda_decision_over_the_packed_reduce_families() {
    let cuda_facts = executes(&Target::CUDA);
    let hip_facts = executes(&Target::HIP);
    let policy = NumericPolicy::llama_relaxed();
    let mut cases: Vec<BoundOp> = alloc::vec![
        matmul_reduce_op(4, 256, ScalarOp::Add),
        matmul_reduce_op(1, 256, ScalarOp::Add),
        packed_reduce_case(matmul_reduce_op(4, 256, ScalarOp::Add), 256),
        q4_0_matvec_op(8, 64, true).0,
        q4_0_matvec_op(8, 64, false).0,
        q4_0_matvec_op(1, 64, true).0,
        q4_0_matvec_op(1, 64, false).0,
        batched_q4_0(8, true),
        batched_q4_0(8, false),
        batched_q4_0(1, true),
        batched_q4_0(1, false),
        broadcast_batched_q4_0(8),
        broadcast_batched_q4_0(1),
        gathered_packed_expert(),
    ];
    for codec in Codec::every()
        .filter(|codec| codec.packed_len(64).is_some() && codec.packed_elements() > 1)
    {
        cases.push(batched_packed(8, true, codec));
    }
    let mut compared = 0_u32;
    let mut admitted = 0_u32;
    let mut declined = 0_u32;
    for case in &cases {
        let quantized: Vec<Option<Codec>> = case.operand_formats().collect();
        let mut lowered_cuda = case.clone();
        lower(
            core::slice::from_mut(&mut lowered_cuda),
            policy,
            &cuda_facts,
        );
        let oracle = row_tile_axis(&lowered_cuda, &quantized);
        let expected_position = oracle.and_then(|position| u16::try_from(position).ok());
        assert_eq!(
            lowered_cuda.row_tile_position, expected_position,
            "case {compared}"
        );
        if lowered_cuda.row_tile_position.is_some() {
            admitted += 1;
            assert_eq!(
                lowered_cuda.row_tile_rows,
                Some(u32::try_from(ROW_TILE).expect("the row tile fits a u32"))
            );
        } else {
            declined += 1;
            assert_eq!(lowered_cuda.row_tile_rows, None, "case {compared}");
        }
        compared += 1;
        let mut lowered_hip = case.clone();
        lower(core::slice::from_mut(&mut lowered_hip), policy, &hip_facts);
        assert_eq!(lowered_hip.row_tile_position, None, "case {compared}");
        assert_eq!(lowered_hip.row_tile_rows, None, "case {compared}");
    }
    eprintln!("row_tile compared={compared} admitted={admitted} declined={declined}");
    assert!(compared > 0, "compared={compared}");
    assert!(admitted > 0, "admitted={admitted}");
    assert!(declined > 0, "declined={declined}");
    assert_eq!(
        (compared, admitted, declined),
        (26, 14, 12),
        "compared={compared} admitted={admitted} declined={declined}"
    );
}
