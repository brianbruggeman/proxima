//! Metal binds and lowers once, inside `bind_and_lower`, then runs its own rewrites (dead-op
//! prune, placed-output promotion, twin fusion, reduce-dim coalescing, wavefront reorder). The
//! old shape bound, ran those rewrites, and lowered last. The reduce fields read nothing the
//! rewrites change, so both orders hand the arena the same ops; the packed-row block names axes
//! the coalesce renumbers, so `prepare_lowered` lowers again after the rewrites.

use proxima_numeric::codec::Codec;
use proxima_numeric::{DType, NumericPolicy};
use proxima_tensor::bind::{fuse_twin_elementwise, prune_dead};
use proxima_tensor::spec::{
    RopePairing, elementwise, fused_rope_pair, gqa_cached_forward_program, input_leaf,
    non_causal_attention_halves, reduce_like,
};
use proxima_tensor::{
    BoundOp, ContractionForm, Extent, NodeId, Op, ReduceInit, ScalarOp, append, infer,
};

use super::prepare_uniforms_pack::{coalesce_reduce_dims, promote_output_placed_nodes};
use super::wavefront_schedule::chain_keys;
use super::*;
use crate::bind_plan::{BindConfig, bind_and_lower, bind_plan, binding_policy};

struct Fixture {
    name: &'static str,
    program: Vec<Op>,
    symbols: Vec<u64>,
    root: NodeId,
}

fn leaf(program: &mut Vec<Op>, dtype: DType, name: &str, shape: &[u32]) -> NodeId {
    let extents = shape.iter().map(|&extent| Extent::Static(extent)).collect();
    input_leaf(program, dtype, extents, name)
}

fn fixture(name: &'static str, program: Vec<Op>) -> Fixture {
    let root = NodeId((program.len() - 1) as u32);
    Fixture {
        name,
        program,
        symbols: Vec::new(),
        root,
    }
}

fn projection_fixture(dtype: DType) -> Fixture {
    let mut program = Vec::new();
    let activation = leaf(&mut program, dtype, "x", &[16, 64]);
    let weight = leaf(&mut program, dtype, "w", &[32, 64]);
    let product = elementwise(
        &mut program,
        dtype,
        ScalarOp::Multiply,
        &[(weight, "ok->tok"), (activation, "tk->tok")],
    )
    .expect("product appends");
    reduce_like(
        &mut program,
        ScalarOp::Add,
        ReduceInit::Zero,
        product,
        "tok->tok",
        "to->tok",
    )
    .expect("reduce appends");
    fixture("projection", program)
}

fn multi_axis_fold_fixture(dtype: DType) -> Fixture {
    let mut program = Vec::new();
    let rows = leaf(&mut program, dtype, "x", &[4, 8, 512]);
    reduce_like(
        &mut program,
        ScalarOp::Add,
        ReduceInit::Zero,
        rows,
        "rab->rab",
        "r->rab",
    )
    .expect("reduce appends");
    fixture("coalescible multi-axis fold", program)
}

fn long_fold_fixture(dtype: DType) -> Fixture {
    let mut program = Vec::new();
    let rows = leaf(&mut program, dtype, "x", &[4, 4096]);
    reduce_like(
        &mut program,
        ScalarOp::Add,
        ReduceInit::Zero,
        rows,
        "rk->rk",
        "r->rk",
    )
    .expect("reduce appends");
    fixture("long fold", program)
}

fn rope_twin_fixture(dtype: DType) -> Fixture {
    let mut program = Vec::new();
    let source = leaf(&mut program, dtype, "x", &[3, 2, 8]);
    let cos = leaf(&mut program, dtype, "cos", &[3, 4]);
    let sin = leaf(&mut program, dtype, "sin", &[3, 4]);
    let (even, odd) = fused_rope_pair(
        &mut program,
        source,
        'h',
        cos,
        sin,
        RopePairing::Interleaved,
    )
    .expect("rope pair builds");
    elementwise(
        &mut program,
        dtype,
        ScalarOp::Add,
        &[(even, "shi->shi"), (odd, "shi->shi")],
    )
    .expect("sum appends");
    fixture("rope twin pair", program)
}

fn attention_fixture(dtype: DType) -> Fixture {
    let mut program = Vec::new();
    let q_even = leaf(&mut program, dtype, "qe", &[2, 1, 4]);
    let q_odd = leaf(&mut program, dtype, "qo", &[2, 1, 4]);
    let k_even = leaf(&mut program, dtype, "ke", &[8, 1, 4]);
    let k_odd = leaf(&mut program, dtype, "ko", &[8, 1, 4]);
    let v = leaf(&mut program, dtype, "v", &[8, 1, 4]);
    let scale = append(
        &mut program,
        Op::Constant {
            dtype,
            shape: Vec::new(),
            value: 0.5,
        },
    );
    non_causal_attention_halves(&mut program, q_even, q_odd, k_even, k_odd, v, scale)
        .expect("attention appends");
    fixture("attention", program)
}

fn gqa_fixture() -> Fixture {
    let (program, root, _) =
        gqa_cached_forward_program(32, 16, 24, 4, 2, 4, 2).expect("gqa fixture builds");
    Fixture {
        name: "gqa cached forward",
        program,
        symbols: alloc::vec![1, 6],
        root,
    }
}

fn input_dtype(program: &[Op]) -> DType {
    program
        .iter()
        .find_map(|op| match op {
            Op::Input { dtype, .. } => Some(*dtype),
            _ => None,
        })
        .expect("the gqa program declares an input")
}

fn rewrites(
    resolved: Vec<BoundOp>,
    program: &[Op],
    outputs: &[NodeId],
    policy: NumericPolicy,
) -> Vec<BoundOp> {
    let mut resolved = prune_dead(resolved, outputs);
    promote_output_placed_nodes(&mut resolved, outputs);
    resolved = fuse_twin_elementwise(resolved, program);
    coalesce_reduce_dims(&mut resolved);
    let chains = chain_keys(&resolved, policy, &[], outputs);
    match proxima_tensor::bind::wavefront_schedule(
        &resolved,
        &chains,
        program.len(),
        |_, _| true,
    ) {
        Some((reordered, _)) => reordered,
        None => resolved,
    }
}

/// An unpacked product picks its weight slot by the flatness of its strides, which a coalesce
/// rewrites: the shared bind says `Some(Rowwise)` where the coalesced ops say `None`. Metal reads
/// an absent form as `Rowwise` (`lowered_tiled_block`), so the comparison reads it the same way;
/// a packed weight's slot is its format and survives every rewrite, so those ops compare raw.
fn as_metal_reads_the_form(ops: &mut [BoundOp]) {
    ops.iter_mut()
        .filter(|op| op.operand_formats().all(|format| format.is_none()))
        .for_each(|op| {
            op.contraction_form = op.contraction_form.or(Some(ContractionForm::Rowwise));
            op.batched_contraction_form = op
                .batched_contraction_form
                .or(Some(ContractionForm::Rowwise));
        });
}

#[test]
fn lowering_inside_the_shared_bind_equals_lowering_after_metals_rewrites() {
    let facts = executes();
    let gqa = gqa_fixture();
    let dtype = input_dtype(&gqa.program);
    let fixtures = [
        projection_fixture(dtype),
        multi_axis_fold_fixture(dtype),
        long_fold_fixture(dtype),
        rope_twin_fixture(dtype),
        attention_fixture(dtype),
        gqa,
    ];
    let policies = [NumericPolicy::default(), NumericPolicy::llama_relaxed()];
    let (mut compared, mut tree_folds, mut coalesced, mut twins) = (0, 0, 0, 0);
    for case in &fixtures {
        let shapes = infer(&case.program, &case.symbols).expect("fixture infers");
        let outputs = [case.root];
        let formats = LeafFormats::none();
        for policy in policies {
            let policy = binding_policy(policy, &facts);
            let config = BindConfig::new(policy, true, &formats);
            let bound = bind_plan(&case.program, &shapes, &outputs, &config, &facts)
                .expect("bind succeeds");
            let mut old = rewrites(bound.resolved.clone(), &case.program, &outputs, policy);
            crate::lowering::lower(&mut old, policy, &facts);
            let lowered = bind_and_lower(&case.program, &shapes, &outputs, &config, &facts)
                .expect("shared stage succeeds");
            let mut new = rewrites(lowered.resolved, &case.program, &outputs, policy);
            as_metal_reads_the_form(&mut new);
            as_metal_reads_the_form(&mut old);
            assert_eq!(new, old, "{} under {policy:?}", case.name);
            coalesced += bound
                .resolved
                .iter()
                .filter(|op| coalesce_dims(op).is_some_and(|merged| merged.extents != op.extents))
                .count();
            tree_folds += new.iter().filter(|op| op.reduce_folds_as_tree).count();
            twins += new.iter().filter(|op| op.twin_node().is_some()).count();
            compared += 1;
        }
    }
    assert_eq!(compared, fixtures.len() * policies.len());
    assert!(
        tree_folds > 0,
        "no fixture folded as a tree, so the reduce fields were never compared"
    );
    assert!(
        twins > 0,
        "no fixture fused a twin, so twin fusion was never compared"
    );
    assert!(
        coalesced > 0,
        "no fixture coalesced a fold, so coalescing was never compared"
    );
}

const PROJECTION_ROWS: u32 = 8;
const PROJECTION_REDUCTION: u32 = 256;

/// A weight `[rows, reduction]` times an activation `[reduction, 1]`, summed over the reduction:
/// the unit token axis the coalesce removes.
fn packed_projection_program(weight_dtype: DType, activation_dtype: DType) -> (Vec<Op>, NodeId) {
    use proxima_tensor::{IndexMap, Keep, Reduce, map};
    let (rows, reduction) = (PROJECTION_ROWS, PROJECTION_REDUCTION);
    let mut program = Vec::new();
    let weight = append(
        &mut program,
        Op::Input {
            dtype: weight_dtype,
            shape: vec![Extent::Static(rows), Extent::Static(reduction)],
            name: None,
        },
    );
    let activation = append(
        &mut program,
        Op::Input {
            dtype: activation_dtype,
            shape: vec![Extent::Static(reduction), Extent::Static(1)],
            name: None,
        },
    );
    let product = append(
        &mut program,
        Op::Elementwise {
            dtype: activation_dtype,
            body: ScalarOp::Multiply,
            operands: vec![
                (weight, IndexMap::Affine(map::projection(3, &[0, 2]))),
                (activation, IndexMap::Affine(map::projection(3, &[2, 1]))),
            ],
            name: None,
        },
    );
    let sum = append(
        &mut program,
        Op::Reduce(Reduce {
            dtype: activation_dtype,
            body: ScalarOp::Add,
            init: ReduceInit::Zero,
            operand: product,
            in_map: IndexMap::Affine(map::projection(3, &[0, 1, 2])),
            out_map: IndexMap::Affine(map::projection(3, &[0, 1])),
            keep: Keep::Reduce,
            name: None,
        }),
    );
    (program, sum)
}

#[test]
fn a_packed_projection_reaches_emit_with_the_block_of_its_coalesced_axes() {
    let facts = executes();
    let word = DType::Layout(facts.word_layout.expect("metal states its word layout"));
    let (program, root) = packed_projection_program(word, word);
    let activation = vec![0.5; PROJECTION_REDUCTION as usize];
    let (mut admitted, mut planned, mut refusals) = (0, 0, Vec::new());
    for codec in Codec::ALL.iter().filter(|codec| codec.block_layout().is_some()) {
        let elements = (PROJECTION_ROWS * PROJECTION_REDUCTION) as usize;
        let Some(len) = codec.packed_len(elements) else {
            continue;
        };
        let weights = vec![0u8; len];
        let blocks = [
            QuantizedBlock::Packed {
                codec: *codec,
                bytes: &weights,
            },
            QuantizedBlock::from(activation.as_slice()),
        ];
        let plan = match super::execute_and_hazards::plan_with_placed_inputs(
            &program,
            &[],
            &blocks,
            &[root],
            (NumericPolicy::default(), None),
            &[],
            (true, false),
            crate::backend::Submission::default(),
        ) {
            Ok(plan) => plan,
            Err(error) => {
                refusals.push(format!("{codec:?}: {error:?}"));
                continue;
            }
        };
        planned += 1;
        for op in plan
            .prepared
            .resolved
            .iter()
            .filter(|op| op.operand_formats().any(|format| format.is_some()))
        {
            let formats: Vec<_> = op.operand_formats().collect();
            let expected =
                crate::lowering::packed_row::classify_packed_row_block_facts(op, &formats, &facts)
                    .ok();
            assert_eq!(
                op.packed_row_block, expected,
                "{codec:?}: the block names the axes of the op emit renders, not of the op `lower` first saw"
            );
            assert_eq!(
                op.packed_row_body.is_some(),
                expected.is_some(),
                "{codec:?}: the body is present exactly when the block of the coalesced axes is"
            );
            assert_eq!(op.extents.len(), 2, "{codec:?}: the unit token axis coalesces away");
            admitted += usize::from(expected.is_some());
        }
    }
    assert!(
        planned > 0,
        "no packed format planned, so nothing was compared: {refusals:?}"
    );
    assert!(admitted > 0, "no packed format was admitted to the row-blocked form");
}
