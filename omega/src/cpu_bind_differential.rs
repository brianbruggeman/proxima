//! Pins how the reference executor's own bind differs from the shared
//! [`bind_and_lower`] stage under [`Executes::CPU`], so a switch of the CPU onto the stage knows
//! what changes. The CPU's sequence is `bind_step_ops` then `assemble_step`'s
//! `correct_packed_matmul_layouts` (proxima-tensor/src/cpu/quantized_eval.rs).

use std::collections::BTreeMap;

use proxima_numeric::{DType, DecodePlan, NumericFormat, NumericPolicy};
use proxima_tensor::bind::{LeafFormats, bind_with_fusion_and_leaf_formats};
use proxima_tensor::spec::{
    elementwise, gathered_expert_product, gqa_cached_forward_program,
    gqa_cached_forward_program_with_experts, reduce_like,
};
use proxima_tensor::{
    BoundOp, BoundOpKind, Executes, Extent, Layout, NodeId, Op, QuantizedBlock, ReduceInit,
    ScalarOp, append, bind_unfused, infer, prune_dead,
};

use crate::bind_plan::{BindConfig, bind_and_lower, binding_policy};

mod activation_dot;
mod axis_classifier;

struct Fixture {
    name: String,
    program: Vec<Op>,
    symbols: Vec<u64>,
    outputs: Vec<NodeId>,
    packed: Vec<(NodeId, NumericFormat)>,
}

/// One packed operand layout the shared stage rewrites and the CPU bind leaves as declared.
#[derive(Debug)]
struct LayoutDifference {
    fixture: String,
    node: NodeId,
    operand: usize,
    cpu: Layout,
    shared: Layout,
    extents: Vec<u64>,
    output_axes: Vec<u16>,
}

fn input_dtype(program: &[Op], keep: impl Fn(DType) -> bool) -> DType {
    program
        .iter()
        .find_map(|op| match op {
            Op::Input { dtype, .. } if keep(*dtype) => Some(*dtype),
            _ => None,
        })
        .expect("the model program has an input of the wanted class")
}

fn input(program: &mut Vec<Op>, dtype: DType, extents: &[u32]) -> NodeId {
    append(
        program,
        Op::Input {
            dtype,
            shape: extents
                .iter()
                .map(|extent| Extent::Static(*extent))
                .collect(),
            name: None,
        },
    )
}

fn contraction(
    program: &mut Vec<Op>,
    dtype: DType,
    (weight, weight_map): (NodeId, &str),
    activation: NodeId,
    (full, kept): (&str, &str),
) -> NodeId {
    let product = elementwise(
        program,
        dtype,
        ScalarOp::Multiply,
        &[(weight, weight_map), (activation, "tk->tok")],
    )
    .expect("product appends");
    reduce_like(
        program,
        ScalarOp::Add,
        ReduceInit::Zero,
        product,
        full,
        kept,
    )
    .expect("reduce appends")
}

fn plain(name: &str, program: Vec<Op>, symbols: &[u64], outputs: Vec<NodeId>) -> Fixture {
    Fixture {
        name: name.to_owned(),
        program,
        symbols: symbols.to_vec(),
        outputs,
        packed: Vec::new(),
    }
}

fn root_of(program: &[Op]) -> NodeId {
    NodeId((program.len() - 1) as u32)
}

fn dense_fixtures(dtype: DType) -> Vec<Fixture> {
    let mut dense = Vec::new();
    let activation = input(&mut dense, dtype, &[4, 16]);
    let weight = input(&mut dense, dtype, &[8, 16]);
    contraction(
        &mut dense,
        dtype,
        (weight, "ok->tok"),
        activation,
        ("tok->tok", "to->tok"),
    );
    let mut dead = dense.clone();
    let live = root_of(&dead);
    elementwise(
        &mut dead,
        dtype,
        ScalarOp::Multiply,
        &[(activation, "tk->tk"), (activation, "tk->tk")],
    )
    .expect("dead op appends");
    let mut long = Vec::new();
    let rows = input(&mut long, dtype, &[4, 4096]);
    reduce_like(
        &mut long,
        ScalarOp::Add,
        ReduceInit::Zero,
        rows,
        "rk->rk",
        "r->rk",
    )
    .expect("long reduce appends");
    let (dense_root, long_root) = (root_of(&dense), root_of(&long));
    vec![
        plain("dense contraction", dense, &[], vec![dense_root]),
        plain("dense contraction with a dead op", dead, &[], vec![live]),
        plain("long reduce", long, &[], vec![long_root]),
    ]
}

fn model_fixtures() -> Vec<Fixture> {
    let (attention, attention_root, _) =
        gqa_cached_forward_program(32, 16, 24, 4, 2, 4, 2).expect("cached attention builds");
    let (experts, roots, ..) = gqa_cached_forward_program_with_experts(
        32, 16, 24, 4, 2, 4, 2, 4, 2, false, false, false, false,
    )
    .expect("expert model builds");
    vec![
        plain("cached attention", attention, &[1, 6], vec![attention_root]),
        plain("routed experts model", experts, &[1, 6], vec![roots.logits]),
    ]
}

fn packed_contraction_fixtures(dtype: DType, format: &NumericFormat, name: &str) -> Vec<Fixture> {
    let block = u32::from(format.elements_per_block());
    let (rows, tokens) = (2, 2);
    let mut native = Vec::new();
    let activation = input(&mut native, dtype, &[tokens, block]);
    let weight = input(&mut native, dtype, &[rows, block]);
    contraction(
        &mut native,
        dtype,
        (weight, "ok->tok"),
        activation,
        ("tok->tok", "to->tok"),
    );
    let mut transposed = Vec::new();
    let activation_t = input(&mut transposed, dtype, &[tokens, block]);
    let weight_t = input(&mut transposed, dtype, &[block, rows]);
    contraction(
        &mut transposed,
        dtype,
        (weight_t, "ko->tok"),
        activation_t,
        ("tok->tok", "to->tok"),
    );
    let mut fixtures = vec![
        (format!("{name} packed native"), native, weight, activation),
        (
            format!("{name} packed transposed"),
            transposed,
            weight_t,
            activation_t,
        ),
    ];
    fixtures.extend(two_axis_fixtures(dtype, block, name));
    fixtures
        .into_iter()
        .map(|(label, program, packed_leaf, _)| Fixture {
            outputs: vec![root_of(&program)],
            name: label,
            program,
            symbols: Vec::new(),
            packed: vec![(packed_leaf, *format)],
        })
        .collect()
}

fn two_axis_fixtures(
    dtype: DType,
    block: u32,
    name: &str,
) -> Vec<(String, Vec<Op>, NodeId, NodeId)> {
    if !block.is_multiple_of(2) || block < 4 {
        return Vec::new();
    }
    let (first, second) = (2, block / 2);
    ["okl->tokl", "olk->tokl"]
        .into_iter()
        .zip([[first, second], [second, first]])
        .map(|(map, inner)| {
            let mut program = Vec::new();
            let activation = input(&mut program, dtype, &[2, first, second]);
            let weight = input(&mut program, dtype, &[2, inner[0], inner[1]]);
            let product = elementwise(
                &mut program,
                dtype,
                ScalarOp::Multiply,
                &[(weight, map), (activation, "tkl->tokl")],
            )
            .expect("two-axis product appends");
            reduce_like(
                &mut program,
                ScalarOp::Add,
                ReduceInit::Zero,
                product,
                "tokl->tokl",
                "to->tokl",
            )
            .expect("two-axis reduce appends");
            (
                format!("{name} packed two-axis {map}"),
                program,
                weight,
                activation,
            )
        })
        .collect()
}

fn routed_fixture(dtype: DType, route_dtype: DType, format: &NumericFormat) -> Fixture {
    let block = u32::from(format.elements_per_block());
    let mut program = Vec::new();
    let stack = input(&mut program, dtype, &[2, block, 2]);
    let route = input(&mut program, route_dtype, &[2]);
    let activation = input(&mut program, dtype, &[2, block]);
    let product = gathered_expert_product(&mut program, stack, route, activation);
    reduce_like(
        &mut program,
        ScalarOp::Add,
        ReduceInit::Zero,
        product,
        "sko->sko",
        "so->sko",
    )
    .expect("routed reduce appends");
    Fixture {
        name: format!(
            "{} packed routed experts",
            format.name().unwrap_or("unnamed")
        ),
        outputs: vec![root_of(&program)],
        program,
        symbols: Vec::new(),
        packed: vec![(stack, *format)],
    }
}

fn block_formats() -> Vec<NumericFormat> {
    NumericFormat::every()
        .filter(|format| {
            format.block_layout().is_some()
                && format.elements_per_block() >= 4
                && DecodePlan::new(format, |_| true).is_ok()
        })
        .collect()
}

fn all_fixtures() -> Vec<Fixture> {
    let models = model_fixtures();
    let dtype = input_dtype(&models[0].program, DType::is_float);
    let route_dtype = input_dtype(&models[1].program, DType::is_integer);
    let mut fixtures = dense_fixtures(dtype);
    fixtures.extend(models);
    for format in block_formats() {
        let name = format.name().unwrap_or("unnamed");
        fixtures.extend(packed_contraction_fixtures(dtype, &format, name));
        fixtures.push(routed_fixture(dtype, route_dtype, &format));
    }
    fixtures
}

fn leaf_formats(fixture: &Fixture) -> LeafFormats {
    let by_leaf: BTreeMap<NodeId, NumericFormat> = fixture.packed.iter().copied().collect();
    let empty: [u8; 0] = [];
    let blocks: Vec<QuantizedBlock<'_>> = proxima_tensor::block_node_ids(&fixture.program)
        .into_iter()
        .map(|node| match by_leaf.get(&node) {
            Some(format) => QuantizedBlock::Packed {
                codec: *format,
                bytes: &empty,
            },
            None => QuantizedBlock::Int32(&[]),
        })
        .collect();
    LeafFormats::from_blocks(&fixture.program, &blocks)
}

/// `bind_step_ops` then `assemble_step`'s layout correction, as proxima-tensor/src/cpu runs them.
fn cpu_ops(
    fixture: &Fixture,
    shapes: &proxima_tensor::Shapes,
    formats: &LeafFormats,
    (allow_fusion, numeric): (bool, NumericPolicy),
) -> Vec<BoundOp> {
    let mut ops = if allow_fusion {
        bind_with_fusion_and_leaf_formats(
            &fixture.program,
            shapes,
            &fixture.outputs,
            true,
            numeric,
            formats,
            &Executes::CPU,
        )
    } else {
        bind_unfused(&fixture.program, shapes, &fixture.outputs, numeric, formats)
    }
    .expect("the cpu bind succeeds");
    proxima_tensor::bind::correct_packed_matmul_layouts(&mut ops)
        .expect("the cpu bind's packed operands have derivable axis roles");
    ops
}

fn without_lowered_reduce_fields(mut ops: Vec<BoundOp>) -> Vec<BoundOp> {
    for op in &mut ops {
        op.reduce_admits_tree = false;
        op.reduce_folds_as_tree = false;
        op.reduce_width = None;
        op.reduce_unit_stride = false;
        op.reduce_lane_run = None;
        op.cooperative_dispatch = None;
        op.attention_per_query_head_grid = false;
        op.attention_splits = None;
        op.attention_form = None;
        op.attention_row_decision = None;
        op.quantize_groups = None;
        op.quantize_block_width = None;
        op.quantize_refusal = None;
        op.row_tile_position = None;
        op.row_tile_rows = None;
        op.contraction_form = None;
        op.contraction_tile = None;
        op.contraction_weight_stage = None;
        op.contraction_weight_dtype = None;
        op.routed_activation_dtype = None;
        op.batched_contraction_form = None;
        op.packed_row_k_split = None;
        op.packed_row_simdgroup_rows = None;
        op.packed_row_lane_run_bytes = None;
        op.packed_row_refusal = None;
        op.packed_row_level_stage_words = None;
        op.packed_row_header_hoist = false;
        op.cpu_packed_dot = None;
        op.elementwise_decoded_axes = None;
        op.elementwise_dense_operands = Vec::new();
        op.elementwise_coordinate_bytes = None;
        op.elementwise_divmod_reciprocal = false;
        op.reduce_static_extents = None;
        op.reduce_static_unrolled = false;
    }
    ops
}

fn reduce_parts(op: &mut BoundOp) -> Option<(&mut Vec<proxima_tensor::BoundOperand>, &[u16])> {
    match &mut op.kind {
        BoundOpKind::Reduce {
            operands,
            output_axes,
            ..
        } => Some((operands, output_axes.as_slice())),
        _ => None,
    }
}

/// The packed `Reduce` operand layouts that differ, after asserting nothing else does.
fn layout_differences(
    fixture: &Fixture,
    cpu: &[BoundOp],
    shared: &[BoundOp],
) -> Vec<LayoutDifference> {
    assert_eq!(
        cpu.iter().map(|op| op.node).collect::<Vec<_>>(),
        shared.iter().map(|op| op.node).collect::<Vec<_>>(),
        "{}: the two binds keep different ops",
        fixture.name
    );
    let mut found = Vec::new();
    for (cpu_op, shared_op) in cpu.iter().zip(shared) {
        if cpu_op == shared_op {
            continue;
        }
        let mut aligned = cpu_op.clone();
        let mut shared_copy = shared_op.clone();
        let (Some((aligned_operands, output_axes)), Some((shared_operands, _))) =
            (reduce_parts(&mut aligned), reduce_parts(&mut shared_copy))
        else {
            panic!(
                "{}: node {:?} differs and is not a Reduce",
                fixture.name, cpu_op.node
            );
        };
        let output_axes = output_axes.to_vec();
        for (index, (mine, theirs)) in aligned_operands
            .iter_mut()
            .zip(shared_operands.iter())
            .enumerate()
        {
            if mine.1 != theirs.1 {
                assert!(
                    mine.3.is_some(),
                    "{}: a non-packed operand differs",
                    fixture.name
                );
                found.push(LayoutDifference {
                    fixture: fixture.name.clone(),
                    node: cpu_op.node,
                    operand: index,
                    cpu: mine.1.clone(),
                    shared: theirs.1.clone(),
                    extents: cpu_op.extents.clone(),
                    output_axes: output_axes.clone(),
                });
                mine.1 = theirs.1.clone();
            }
        }
        assert_eq!(
            aligned, shared_copy,
            "{}: node {:?} differs beyond packed operand layouts",
            fixture.name, cpu_op.node
        );
    }
    found
}

/// The slot each contraction position occupies, as proxima-tensor/src/cpu/run_reduce_scan.rs
/// `contraction_slots` computes it (that function is private to the evaluator); `Err` is a
/// refusal, `Ok(None)` is slot == position.
fn contraction_slots(
    extents: &[u64],
    layout: &Layout,
    dims: &[u16],
) -> Result<Option<Vec<usize>>, ()> {
    let spanning: Vec<u16> = dims
        .iter()
        .copied()
        .filter(|&dim| extents[dim as usize] != 1)
        .collect();
    let Some(&fastest) = spanning.last() else {
        return Ok(None);
    };
    let mut expected = layout.stride(fastest);
    let mut ordered = true;
    for &dim in spanning.iter().rev() {
        ordered &= layout.stride(dim) == expected;
        expected = expected.saturating_mul(extents[dim as usize] as i64);
    }
    if ordered {
        return Ok(None);
    }
    let unit = spanning
        .iter()
        .map(|&dim| layout.stride(dim))
        .min()
        .filter(|&stride| stride > 0)
        .ok_or(())?;
    let width: usize = spanning
        .iter()
        .map(|&dim| extents[dim as usize] as usize)
        .product();
    let mut seen = vec![false; width];
    let mut permutation = Vec::with_capacity(width);
    for position in 0..width {
        let mut remainder = position as u64;
        let mut offset = 0_i64;
        for &dim in spanning.iter().rev() {
            offset += layout.stride(dim) * (remainder % extents[dim as usize]) as i64;
            remainder /= extents[dim as usize];
        }
        if offset % unit != 0 {
            return Err(());
        }
        let slot = usize::try_from(offset / unit).map_err(|_| ())?;
        if slot >= width || std::mem::replace(&mut seen[slot], true) {
            return Err(());
        }
        permutation.push(slot);
    }
    Ok(Some(permutation))
}

#[derive(Default)]
struct Tally {
    compared: usize,
    dead_ops_pruned: usize,
    packed_reduces: usize,
    cached_attention_ops: usize,
    lowered_reduce_fields: usize,
    differences: Vec<LayoutDifference>,
}

fn compare_fixture(fixture: &Fixture, numeric: NumericPolicy, tally: &mut Tally) {
    let shapes = infer(&fixture.program, &fixture.symbols).expect("fixture infers");
    let formats = leaf_formats(fixture);
    for allow_fusion in [true, false] {
        let cpu = cpu_ops(fixture, &shapes, &formats, (allow_fusion, numeric));
        let kept = prune_dead(cpu.clone(), &fixture.outputs);
        tally.dead_ops_pruned += cpu.len() - kept.len();
        let config =
            BindConfig::new(numeric, allow_fusion, &formats).with_fused_cached_attention(true);
        let bound = bind_and_lower(
            &fixture.program,
            &shapes,
            &fixture.outputs,
            &config,
            &Executes::CPU,
        )
        .expect("the shared stage binds under the cpu grant");
        assert_eq!(
            bound.policy, numeric,
            "{}: the cpu grant keeps the policy",
            fixture.name
        );
        tally.lowered_reduce_fields += bound
            .resolved
            .iter()
            .filter(|op| op.reduce_admits_tree || op.reduce_folds_as_tree)
            .count();
        tally.packed_reduces += kept
            .iter()
            .filter(|op| matches!(&op.kind, BoundOpKind::Reduce { operands, .. } if operands.iter().any(|operand| operand.3.is_some())))
            .count();
        tally.cached_attention_ops += kept
            .iter()
            .filter(|op| matches!(op.kind, BoundOpKind::CachedAttention { .. }))
            .count();
        let shared = without_lowered_reduce_fields(bound.resolved);
        tally
            .differences
            .extend(layout_differences(fixture, &kept, &shared));
        tally.compared += 1;
    }
}

#[test]
fn the_cpu_bind_differs_from_the_shared_stage_only_where_the_report_names() {
    let fixtures = all_fixtures();
    let mut tally = Tally::default();
    for fixture in &fixtures {
        for numeric in [NumericPolicy::bit_exact(), NumericPolicy::llama_relaxed()] {
            assert_eq!(binding_policy(numeric, &Executes::CPU), numeric);
            compare_fixture(fixture, numeric, &mut tally);
        }
    }
    assert!(tally.compared > 0, "zero comparisons is red");
    assert!(tally.dead_ops_pruned > 0, "no fixture held a dead op");
    assert!(tally.packed_reduces > 0, "no fixture held a packed reduce");
    assert!(
        tally.cached_attention_ops > 0,
        "no fixture fused cached attention"
    );
    assert!(
        tally.lowered_reduce_fields > 0,
        "no fixture lowered a reduce field, so the mask hid nothing"
    );
    for difference in &tally.differences {
        let dims: Vec<u16> = (0..difference.extents.len() as u16)
            .filter(|axis| !difference.output_axes.contains(axis))
            .collect();
        assert_eq!(
            difference.cpu.base, difference.shared.base,
            "{difference:?}"
        );
        assert_eq!(
            contraction_slots(&difference.extents, &difference.cpu, &dims),
            contraction_slots(&difference.extents, &difference.shared, &dims),
            "{difference:?}"
        );
    }
    println!(
        "compared={} dead_ops_pruned={} packed_reduces={} lowered_reduce_fields={} layout_differences={}",
        tally.compared,
        tally.dead_ops_pruned,
        tally.packed_reduces,
        tally.lowered_reduce_fields,
        tally.differences.len()
    );
    for difference in &tally.differences {
        println!(
            "{} node={:?} operand={} cpu={:?} shared={:?}",
            difference.fixture,
            difference.node,
            difference.operand,
            difference.cpu,
            difference.shared
        );
    }
}

#[test]
fn lower_plans_every_fixture_elementwise_op_as_metal_decided_it() {
    let (mut compared, mut planned) = (0_usize, 0_usize);
    for fixture in &all_fixtures() {
        let shapes = infer(&fixture.program, &fixture.symbols).expect("fixture infers");
        let formats = leaf_formats(fixture);
        for allow_fusion in [true, false] {
            for op in cpu_ops(
                fixture,
                &shapes,
                &formats,
                (allow_fusion, NumericPolicy::bit_exact()),
            ) {
                planned +=
                    crate::lowering::tests::elementwise_plan::assert_plan_matches_the_metal_reference(
                        &op,
                    );
                compared += 1;
            }
        }
    }
    assert!(compared > 0, "zero ops compared is red");
    assert!(planned > 0, "no fixture held an elementwise op");
    println!("compared={compared} planned_elementwise={planned}");
}

#[test]
fn the_shared_config_defaults_cached_attention_fusion_to_reassociation_unlike_the_cpu_step() {
    let formats = LeafFormats::none();
    let default_fuses: Vec<bool> = [NumericPolicy::bit_exact(), NumericPolicy::llama_relaxed()]
        .into_iter()
        .map(|numeric| {
            let config = BindConfig::new(numeric, true, &formats);
            assert_eq!(config.fuse_cached_attention, numeric.reassociation);
            config.fuse_cached_attention
        })
        .collect();
    assert!(
        default_fuses.contains(&false),
        "the cpu step always fuses, so a policy that withholds reassociation must differ"
    );
}

#[cfg(feature = "cpu")]
mod step_plan {
    use std::collections::BTreeSet;

    use proxima_autograd::adjoint::differentiate;
    use proxima_autograd::optimizer::{SgdConfig, sgd_step};
    use proxima_autograd::train::fit;
    use proxima_numeric::DType;
    use proxima_numeric::NumericPolicy;
    use proxima_tensor::bind::{
        LeafFormats, correct_packed_matmul_layouts, narrow_accumulations, refresh_bound_ops,
        touches_changed,
    };
    use proxima_tensor::config::TensorExecutionConfig;
    use proxima_tensor::cpu::{
        BufferPools, CpuStepPlan, StepOptions, bind_step_ops, cpu_tensor_reserved_bytes,
        evaluate_named_with_binder, evaluate_quantized_named_with_config,
        plan_trace_named_with_binder,
    };
    use proxima_tensor::spec::{elementwise, reduce_like};
    use proxima_tensor::{
        Evaluated, Executes, Extent, NodeId, Op, QuantizedBlock, ReduceInit, ScalarOp, append,
        infer,
    };

    use super::{Fixture, all_fixtures, binding_policy, leaf_formats, model_fixtures};
    use crate::cpu_step::{cpu_step_binder, cpu_step_finish, cpu_step_plan};

    const INNER: u32 = 8;
    const COLUMNS: u32 = 4;

    fn matmul(dtype: DType) -> (Vec<Op>, NodeId) {
        let (mut program, product) = product(dtype);
        let sum = reduce_like(
            &mut program,
            ScalarOp::Add,
            ReduceInit::Zero,
            product,
            "tok->tok",
            "to->tok",
        )
        .expect("reduce appends");
        (program, sum)
    }

    fn product(dtype: DType) -> (Vec<Op>, NodeId) {
        let mut program = Vec::new();
        let named = |program: &mut Vec<Op>, name: &str, shape: Vec<Extent>| {
            append(
                program,
                Op::Input {
                    dtype,
                    shape,
                    name: Some(name.into()),
                },
            )
        };
        let lhs = named(
            &mut program,
            "lhs",
            vec![Extent::Symbolic(0), Extent::Static(INNER)],
        );
        let rhs = named(
            &mut program,
            "rhs",
            vec![Extent::Static(INNER), Extent::Static(COLUMNS)],
        );
        let product = elementwise(
            &mut program,
            dtype,
            ScalarOp::Multiply,
            &[(lhs, "tk->tok"), (rhs, "ko->tok")],
        )
        .expect("product appends");
        (program, product)
    }

    fn step_options(numeric_policy: NumericPolicy) -> StepOptions {
        StepOptions {
            fuse_cached_attention: true,
            allow_fusion: true,
            numeric_policy,
        }
    }

    fn run(plan: &mut CpuStepPlan, program: &[Op], rows: usize, sum: NodeId) -> Evaluated {
        let lhs: Vec<_> = (0..rows * INNER as usize)
            .map(|index| (index * 5 % 11) as _)
            .collect();
        let rhs: Vec<_> = (0..(INNER * COLUMNS) as usize)
            .map(|index| (index * 3 % 7) as _)
            .collect();
        let named = [
            ("lhs", QuantizedBlock::from(lhs.as_slice())),
            ("rhs", QuantizedBlock::from(rhs.as_slice())),
        ];
        plan.execute(
            (program, 7),
            (&[rows as u64], &[sum]),
            &named,
            &mut BufferPools::default(),
            None,
        )
        .expect("the plan runs")
    }

    fn bits(evaluated: &Evaluated, node: NodeId) -> Vec<u32> {
        let (values, _) = evaluated.get(node).expect("output present");
        values.iter().map(|value| value.to_bits()).collect()
    }

    fn model_dtype(models: &[Fixture]) -> DType {
        super::input_dtype(&models[0].program, DType::is_float)
    }

    #[test]
    fn an_omega_hooked_plan_matches_the_default_plan_in_outputs_and_counts_over_a_bind_and_refits()
    {
        let (program, sum) = matmul(model_dtype(&model_fixtures()));
        let mut default_plan = CpuStepPlan::new();
        let mut omega_plan = cpu_step_plan(NumericPolicy::bit_exact());

        for rows in [3, 5, 3, 5] {
            let expected = run(&mut default_plan, &program, rows, sum);
            let actual = run(&mut omega_plan, &program, rows, sum);
            assert_eq!(
                bits(&actual, sum),
                bits(&expected, sum),
                "output bits at {rows} rows"
            );
        }

        let counts = |plan: &CpuStepPlan| (plan.binds(), plan.refits(), plan.refusals());
        assert_eq!(counts(&omega_plan), counts(&default_plan));
        assert!(
            omega_plan.binds() > 0 && omega_plan.refits() > 0,
            "the trace bound and refit"
        );
    }

    #[test]
    fn a_refit_then_finish_leaves_the_ops_a_fresh_shared_bind_produces() {
        let dtype = model_dtype(&model_fixtures());
        let (program, sum) = matmul(dtype);
        let formats = LeafFormats::none();
        let numeric = NumericPolicy::bit_exact();
        let shapes = |rows: u64| infer(&program, &[rows]).expect("program infers");
        let (before, after) = (shapes(3), shapes(5));
        let bound = cpu_step_binder(&program, &before, &[sum], step_options(numeric), &formats)
            .expect("binds at three rows");
        let changed: BTreeSet<NodeId> = (0..program.len() as u32)
            .map(NodeId)
            .filter(|node| before.of(*node) != after.of(*node))
            .collect();
        let masks: Vec<u64> = bound
            .iter()
            .map(|op| u64::from(touches_changed(op, &program, &changed)))
            .collect();
        assert!(masks.contains(&1), "the row change touches an op");

        let mut patched = refresh_bound_ops(&bound, &program, &[sum], &after, &masks, 1, numeric)
            .expect("the patch is accepted");
        cpu_step_finish(&mut patched, numeric).expect("the patched ops finish");

        let fresh = cpu_step_binder(&program, &after, &[sum], step_options(numeric), &formats)
            .expect("binds at five rows");
        assert_eq!(patched, fresh);
    }

    #[test]
    fn the_finish_and_the_assemble_correction_leave_what_the_binder_produced() {
        let fixtures = all_fixtures();
        let mut checked = 0;
        for fixture in &fixtures {
            let shapes = infer(&fixture.program, &fixture.symbols).expect("fixture infers");
            let formats = leaf_formats(fixture);
            for numeric in [NumericPolicy::bit_exact(), NumericPolicy::llama_relaxed()] {
                let bound = cpu_step_binder(
                    &fixture.program,
                    &shapes,
                    &fixture.outputs,
                    step_options(numeric),
                    &formats,
                )
                .expect("the shared binder binds");
                let mut finished = bound.clone();
                cpu_step_finish(&mut finished, numeric).expect("the finish accepts bound ops");
                assert_eq!(
                    finished, bound,
                    "{}: the finish is idempotent",
                    fixture.name
                );
                let mut assembled = bound.clone();
                correct_packed_matmul_layouts(&mut assembled)
                    .expect("assemble's correction accepts bound ops");
                assert_eq!(
                    assembled, bound,
                    "{}: assemble's correction is idempotent",
                    fixture.name
                );
                checked += 1;
            }
        }
        assert!(checked > 0);
    }

    #[test]
    fn a_configured_evaluation_through_the_omega_binder_matches_the_default_binder() {
        let (program, sum) = matmul(model_dtype(&model_fixtures()));
        let lhs: Vec<_> = (0..3 * INNER as usize)
            .map(|index| (index * 5 % 11) as _)
            .collect();
        let rhs: Vec<_> = (0..(INNER * COLUMNS) as usize)
            .map(|index| (index * 3 % 7) as _)
            .collect();
        let named = [
            ("lhs", QuantizedBlock::from(lhs.as_slice())),
            ("rhs", QuantizedBlock::from(rhs.as_slice())),
        ];
        let mut checked = 0;
        for allow_fusion in [true, false] {
            let config = TensorExecutionConfig::builder()
                .allow_fusion(allow_fusion)
                .build();
            let [expected, actual] = [bind_step_ops, cpu_step_binder].map(|binder| {
                evaluate_quantized_named_with_config(
                    &program,
                    &[3],
                    &named,
                    &[sum],
                    (&mut BufferPools::default(), &mut None),
                    None,
                    &config,
                    binder,
                )
                .expect("the configured evaluation runs")
            });
            assert_eq!(
                bits(&actual, sum),
                bits(&expected, sum),
                "output bits, allow_fusion {allow_fusion}"
            );
            checked += 1;
        }
        assert_eq!(checked, 2);
    }

    fn with_dead_op(dtype: DType) -> (Vec<Op>, NodeId) {
        let (mut program, sum) = matmul(dtype);
        elementwise(
            &mut program,
            dtype,
            ScalarOp::Multiply,
            &[(NodeId(0), "tk->tk"), (NodeId(0), "tk->tk")],
        )
        .expect("dead op appends");
        (program, sum)
    }

    #[test]
    fn the_cpu_evaluator_family_through_the_omega_binder_matches_the_default_binder_in_bits_and_peak_buffers()
     {
        let dtype = model_dtype(&model_fixtures());
        let lhs: Vec<_> = (0..3 * INNER as usize)
            .map(|index| (index * 5 % 11) as _)
            .collect();
        let rhs: Vec<_> = (0..(INNER * COLUMNS) as usize)
            .map(|index| (index * 3 % 7) as _)
            .collect();
        let mut checked = 0;
        for (name, (program, sum)) in [
            ("live program", matmul(dtype)),
            ("program with a dead node", with_dead_op(dtype)),
        ] {
            let named = [("lhs", lhs.as_slice()), ("rhs", rhs.as_slice())];
            let [expected, actual] = [bind_step_ops, cpu_step_binder].map(|binder| {
                evaluate_named_with_binder(&program, &[3], &named, &[sum], binder)
                    .expect("the evaluator runs")
            });
            assert_eq!(bits(&actual, sum), bits(&expected, sum), "output bits, {name}");
            assert_eq!(
                actual.peak_live_buffers(),
                expected.peak_live_buffers(),
                "peak live buffers, {name}"
            );
            let [expected_trace, actual_trace] = [bind_step_ops, cpu_step_binder].map(|binder| {
                plan_trace_named_with_binder(&program, &[3], &[], &[sum], binder)
                    .expect("the plan traces")
            });
            assert_eq!(
                actual_trace, expected_trace,
                "plan decisions, {name}: the shared bind prunes dead ops where the default keeps them for the arena's own dead pass"
            );
            checked += 1;
        }
        assert_eq!(checked, 2);
    }

    #[test]
    fn fit_through_the_omega_binder_leaves_the_default_binders_loss_bits() {
        let dtype = model_dtype(&model_fixtures());
        let mut program = Vec::new();
        let [weight, target] = ["weight", "target"].map(|name| {
            append(
                &mut program,
                Op::Input {
                    dtype,
                    shape: vec![Extent::Static(1), Extent::Static(INNER)],
                    name: Some(name.into()),
                },
            )
        });
        let diff = elementwise(
            &mut program,
            dtype,
            ScalarOp::Subtract,
            &[(weight, "tk->tk"), (target, "tk->tk")],
        )
        .expect("difference appends");
        let squared = elementwise(
            &mut program,
            dtype,
            ScalarOp::Multiply,
            &[(diff, "tk->tk"), (diff, "tk->tk")],
        )
        .expect("square appends");
        let loss = reduce_like(
            &mut program,
            ScalarOp::Add,
            ReduceInit::Zero,
            squared,
            "tk->tk",
            "->tk",
        )
        .expect("loss appends");
        let loss_shapes = infer(&program, &[]).expect("the loss program infers");
        let differentiated =
            differentiate(&program, loss, &loss_shapes).expect("the loss differentiates");
        let grad = differentiated
            .gradient_of_named("weight")
            .expect("the weight feeds the loss");
        let mut trained = differentiated.program;
        let updated = sgd_step(
            &mut trained,
            &SgdConfig {
                learning_rate: 0.1,
                ..SgdConfig::default()
            },
            2,
            weight,
            grad,
        )
        .expect("the step appends");
        let goal = [0.5; INNER as usize];
        let batches = vec![vec![("target", goal.as_slice())]];
        let [expected, actual] = [bind_step_ops, cpu_step_binder].map(|binder| {
            fit(
                &trained,
                loss,
                &[(updated, "weight")],
                vec![(String::from("weight"), vec![2.0; INNER as usize])],
                12,
                &batches,
                binder,
            )
            .expect("fit runs")
        });
        let expected_bits: Vec<_> = expected.1.iter().map(|value| value.to_bits()).collect();
        let actual_bits: Vec<_> = actual.1.iter().map(|value| value.to_bits()).collect();
        assert_eq!(expected_bits.len(), 12);
        assert_eq!(actual_bits, expected_bits, "loss bits per step");
        assert_eq!(actual.0, expected.0, "final state");
    }

    #[test]
    fn the_reserved_bytes_envelope_through_the_omega_binder_matches_the_default_binder() {
        let (program, sum) = product(model_dtype(&model_fixtures()));
        let lhs: Vec<_> = (0..5 * INNER as usize)
            .map(|index| (index * 5 % 11) as _)
            .collect();
        let rhs: Vec<_> = (0..(INNER * COLUMNS) as usize)
            .map(|index| (index * 3 % 7) as _)
            .collect();
        let named = [
            ("lhs", QuantizedBlock::from(lhs.as_slice())),
            ("rhs", QuantizedBlock::from(rhs.as_slice())),
        ];
        let shapes = infer(&program, &[5]).expect("the program infers");
        let mut checked = 0;
        for allow_fusion in [true, false] {
            let config = TensorExecutionConfig::builder()
                .allow_fusion(allow_fusion)
                .build();
            let [expected, actual] = [bind_step_ops, cpu_step_binder].map(|binder| {
                cpu_tensor_reserved_bytes(&program, &shapes, &named, &[sum], &[], &config, binder)
                    .expect("the envelope binds")
            });
            assert!(expected > 0, "the envelope reserves the owned payload");
            assert_eq!(
                actual, expected,
                "reserved bytes, allow_fusion {allow_fusion}"
            );
            checked += 1;
        }
        assert_eq!(checked, 2);
    }

    #[test]
    fn the_reserved_bytes_from_the_entry_shapes_match_the_bytes_from_infer() {
        let policy = binding_policy(
            NumericPolicy::bit_exact().with_accumulator_narrowing(),
            &Executes::CPU,
        );
        let mut narrowed_checked = 0;
        for fixture in &all_fixtures() {
            let narrowed = narrow_accumulations(&fixture.program, policy);
            assert_eq!(
                infer(&narrowed, &fixture.symbols).expect("the narrowed fixture infers"),
                infer(&fixture.program, &fixture.symbols).expect("the fixture infers"),
                "{}: narrowing moves no extent",
                fixture.name
            );
            narrowed_checked += 1;
        }
        assert!(
            narrowed_checked > 0,
            "the fixtures were narrowed and compared"
        );

        let mut checked = 0;
        for allow_fusion in [true, false] {
            let (program, sum) = product(model_dtype(&model_fixtures()));
            let lhs: Vec<_> = (0..5 * INNER as usize)
                .map(|index| (index * 5 % 11) as _)
                .collect();
            let rhs: Vec<_> = (0..(INNER * COLUMNS) as usize)
                .map(|index| (index * 3 % 7) as _)
                .collect();
            let named = [
                ("lhs", QuantizedBlock::from(lhs.as_slice())),
                ("rhs", QuantizedBlock::from(rhs.as_slice())),
            ];
            let config = TensorExecutionConfig::builder()
                .allow_fusion(allow_fusion)
                .build();
            let narrowed = narrow_accumulations(&program, policy);
            let entry_shapes = infer(&narrowed, &[5]).expect("the narrowed program infers");
            let inferred_shapes = infer(&program, &[5]).expect("the program infers");
            assert_eq!(
                entry_shapes, inferred_shapes,
                "the entry shapes are infer's shapes, allow_fusion {allow_fusion}"
            );
            let from_entry = cpu_tensor_reserved_bytes(
                &program,
                &entry_shapes,
                &named,
                &[sum],
                &[],
                &config,
                cpu_step_binder,
            )
            .expect("the envelope binds from the entry shapes");
            let from_infer = cpu_tensor_reserved_bytes(
                &program,
                &inferred_shapes,
                &named,
                &[sum],
                &[],
                &config,
                cpu_step_binder,
            )
            .expect("the envelope binds from infer's shapes");
            assert!(
                from_entry > 0,
                "the envelope reserves the owned payload, allow_fusion {allow_fusion}"
            );
            assert_eq!(
                from_entry, from_infer,
                "reserved bytes from the entry shapes match infer's, allow_fusion {allow_fusion}"
            );
            assert_ne!(
                from_entry,
                from_infer + 1,
                "altered expected must differ, allow_fusion {allow_fusion}"
            );
            checked += 1;
        }
        assert_eq!(checked, 2);
    }
}

#[test]
fn the_cpu_stating_every_hardware_row_moves_none_of_the_five_row_predicates() {
    use crate::attention_geometry::flash_bytes;
    use crate::lowering::packed_row::{
        activation_buffer_is_word, scalar_run_read, typed_field_planned,
    };

    let before = Executes::CPU.with_hardware_rows(0).with_buffer_rows(0);
    let after = Executes::CPU;
    assert_ne!(before, after, "the cpu states rows the baseline does not");
    let (mut dtypes, mut formats, mut fields, mut attentions) =
        (0_usize, 0_usize, 0_usize, 0_usize);
    for fixture in &all_fixtures() {
        for op in &fixture.program {
            let Op::Input { dtype, .. } = op else {
                continue;
            };
            assert_eq!(
                crate::lowering::is_full_width_float(*dtype, &before),
                crate::lowering::is_full_width_float(*dtype, &after),
                "is_full_width_float {}",
                fixture.name
            );
            assert_eq!(
                activation_buffer_is_word(*dtype, &before),
                activation_buffer_is_word(*dtype, &after),
                "activation_buffer_is_word {}",
                fixture.name
            );
            dtypes += 1;
        }
        let shapes = infer(&fixture.program, &fixture.symbols).expect("fixture infers");
        let leaves = leaf_formats(fixture);
        for op in cpu_ops(
            fixture,
            &shapes,
            &leaves,
            (true, NumericPolicy::bit_exact()),
        ) {
            if matches!(op.kind, BoundOpKind::CachedAttention { .. }) {
                for staged in [false, true] {
                    assert_eq!(
                        flash_bytes(&before, &op.kind, 64, staged),
                        flash_bytes(&after, &op.kind, 64, staged),
                        "flash_bytes {}",
                        fixture.name
                    );
                }
                attentions += 1;
            }
        }
    }
    for format in NumericFormat::every() {
        assert_eq!(
            scalar_run_read(format, &before),
            scalar_run_read(format, &after),
            "scalar_run_read"
        );
        formats += 1;
        let Some(layout) = format.block_layout() else {
            continue;
        };
        for field in std::iter::once(&layout.scale).chain(layout.min.as_ref()) {
            assert_eq!(
                typed_field_planned(field, &before),
                typed_field_planned(field, &after),
                "typed_field_planned"
            );
            fields += 1;
        }
    }
    assert!(
        dtypes > 0 && formats > 0 && fields > 0 && attentions > 0,
        "zero is red"
    );
    println!("dtypes={dtypes} formats={formats} fields={fields} attentions={attentions}");
}
