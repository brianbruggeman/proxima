//! The tests' oracle: the f32 evaluator family with [`bind_step_ops`] baked in as its binder.
//!
//! Every library entry takes the stage binder as its trailing parameter (`*_with_binder`); a test
//! that wants the tensor crate's own default bind calls the same-name wrapper here. No library
//! build compiles this file: it exists under `cfg(any(test, feature = "test-support"))` only, and
//! the comparison against `omega`'s `cpu_step_binder` was `omega/src/cpu_bind_differential.rs@86351f7bc`.

use core::num::NonZeroUsize;

use super::*;
use crate::bind::Executes;
use crate::op::ConstantLiteral;
#[cfg(feature = "config")]
use crate::spec::{NamedTensor, ProgramSpec};

/// [`evaluate_with_binder`] under [`bind_step_ops`].
pub fn evaluate(
    program: &[Op],
    symbols: &[u64],
    blocks: &[&[ConstantLiteral]],
    outputs: &[NodeId],
) -> Result<Evaluated, TensorError> {
    evaluate_with_binder(program, symbols, blocks, outputs, bind_step_ops)
}

/// [`evaluate_with_scratch_with_binder`] under [`bind_step_ops`].
pub fn evaluate_with_scratch(
    program: &[Op],
    symbols: &[u64],
    blocks: &[&[ConstantLiteral]],
    outputs: &[NodeId],
    pools: &mut BufferPools,
) -> Result<Evaluated, TensorError> {
    evaluate_with_scratch_with_binder(program, symbols, blocks, outputs, pools, bind_step_ops)
}

/// [`evaluate_parallel_with_binder`] under [`bind_step_ops`].
pub fn evaluate_parallel(
    program: &[Op],
    symbols: &[u64],
    blocks: &[&[ConstantLiteral]],
    outputs: &[NodeId],
    workers: NonZeroUsize,
) -> Result<Evaluated, TensorError> {
    evaluate_parallel_with_binder(program, symbols, blocks, outputs, workers, bind_step_ops)
}

/// [`evaluate_typed_with_binder`] under [`bind_step_ops`].
pub fn evaluate_typed(
    program: &[Op],
    symbols: &[u64],
    blocks: &[TypedBuffer],
    outputs: &[NodeId],
) -> Result<Vec<TypedRow<TypedBuffer>>, TensorError> {
    evaluate_typed_with_binder(program, symbols, blocks, outputs, bind_step_ops)
}

/// [`evaluate_named_with_binder`] under [`bind_step_ops`].
pub fn evaluate_named(
    program: &[Op],
    symbols: &[u64],
    named: &[(&str, &[ConstantLiteral])],
    outputs: &[NodeId],
) -> Result<Evaluated, TensorError> {
    evaluate_named_with_binder(program, symbols, named, outputs, bind_step_ops)
}

/// [`evaluate_named_exact_with_binder`] under [`bind_step_ops`].
pub fn evaluate_named_exact(
    program: &[Op],
    symbols: &[u64],
    named: &[(&str, &[ConstantLiteral])],
    exact_and_outputs: (&[(&str, &TypedBuffer)], &[NodeId]),
) -> Result<Evaluated, TensorError> {
    evaluate_named_exact_with_binder(program, symbols, named, exact_and_outputs, bind_step_ops)
}

/// [`evaluate_named_operands_with_binder`] under [`bind_step_ops`].
pub fn evaluate_named_operands(
    program: &[Op],
    symbols: &[u64],
    named: &[(&str, QuantizedBlock<'_>)],
    outputs: &[NodeId],
) -> Result<Evaluated, TensorError> {
    evaluate_named_operands_with_binder(program, symbols, named, outputs, bind_step_ops)
}

/// [`build_static_arena_with_binder`] under [`bind_step_ops`].
pub fn build_static_arena(
    program: &[Op],
    symbols: &[u64],
    outputs: &[NodeId],
) -> Result<StaticArena, TensorError> {
    build_static_arena_with_binder(program, symbols, outputs, bind_step_ops)
}

/// [`build_static_arena_with_constants_and_binder`] under [`bind_step_ops`].
pub fn build_static_arena_with_constants(
    program: &[Op],
    symbols: &[u64],
    outputs: &[NodeId],
    constant_inputs: &[(&str, &[ConstantLiteral])],
) -> Result<StaticArena, TensorError> {
    build_static_arena_with_constants_and_binder(
        program,
        symbols,
        outputs,
        constant_inputs,
        bind_step_ops,
    )
}

/// Same admission pipeline [`evaluate_named_with_binder`] runs -- [`shape::infer`],
/// [`bind::bind`], [`dead_resolved_nodes`], [`node_retirement`], and the
/// epilogue/layer-norm rewrite worklist -- but returns every decision those
/// passes made instead of allocating buffers and interpreting `resolved`.
/// `named` is accepted only for signature parity with [`evaluate_named_with_binder`]:
/// every decision here depends on `program`/`symbols`/`outputs` alone, never
/// on tensor bytes, so a caller comparing two output sets on the identical
/// program can call this twice and diff the two `Vec<PlanDecision>` directly.
/// It is test support: it infers the shapes for its own admission check, which
/// no library evaluator does.
///
/// # Errors
/// The same errors [`evaluate_named_with_binder`] raises during planning: shape
/// inference failure, an unsupported node format, or an out-of-range output.
pub fn plan_trace_named_with_binder(
    program: &[Op],
    symbols: &[u64],
    named: &[(&str, &[ConstantLiteral])],
    outputs: &[NodeId],
    binder: StageBinder,
) -> Result<Vec<PlanDecision>, TensorError> {
    let _ = named;
    shape::infer(program, symbols)?;
    let (_, effective_outputs) = admit_outputs(program, &BTreeSet::new(), outputs)?;
    let (resolved, _) = bind_step(
        program,
        symbols,
        &effective_outputs,
        &bind::LeafFormats::none(),
        binder,
    )?;
    let mut decisions = Vec::new();

    let bound_nodes: BTreeSet<NodeId> = resolved.iter().map(|computed| computed.node).collect();
    for index in 0..program.len() {
        let node = NodeId(index as u32);
        if bound_nodes.contains(&node) {
            continue;
        }
        let into = resolved
            .iter()
            .find(|computed| {
                computed
                    .operands()
                    .iter()
                    .any(|(operand, ..)| *operand == node)
            })
            .map(|computed| computed.node);
        decisions.push(PlanDecision {
            node,
            kind: "raw_op",
            decision: "absorbed",
            into,
            consumers: 0,
        });
    }

    for node in dead_resolved_nodes(&resolved, &effective_outputs) {
        decisions.push(PlanDecision {
            node,
            kind: "resolved_node",
            decision: "dead",
            into: None,
            consumers: 0,
        });
    }

    for (position, retired_here) in node_retirement(&resolved, &effective_outputs)
        .iter()
        .enumerate()
    {
        for &node in retired_here {
            decisions.push(PlanDecision {
                node,
                kind: "resolved_node",
                decision: "retired",
                into: resolved.get(position).map(|computed| computed.node),
                consumers: 0,
            });
        }
    }

    let (epilogue_fuse, layer_norm_cluster, _fires) = run_rewrite_worklist(
        &resolved,
        program.len(),
        &effective_outputs,
        &BTreeMap::new(),
    );
    for (&reduce_node, &(index, ..)) in &epilogue_fuse {
        decisions.push(PlanDecision {
            node: reduce_node,
            kind: "epilogue_fuse",
            decision: "fused",
            into: resolved.get(index).map(|computed| computed.node),
            consumers: 1,
        });
    }
    for (&r2_node, cluster) in &layer_norm_cluster {
        decisions.push(PlanDecision {
            node: r2_node,
            kind: "layer_norm_cluster",
            decision: "fused",
            into: resolved
                .get(cluster.tail_index)
                .map(|computed| computed.node),
            consumers: 1,
        });
    }

    Ok(decisions)
}

/// [`plan_trace_named_with_binder`] under [`bind_step_ops`].
pub fn plan_trace_named(
    program: &[Op],
    symbols: &[u64],
    named: &[(&str, &[ConstantLiteral])],
    outputs: &[NodeId],
) -> Result<Vec<PlanDecision>, TensorError> {
    plan_trace_named_with_binder(program, symbols, named, outputs, bind_step_ops)
}

#[cfg(feature = "config")]
impl ProgramSpec {
    /// [`ProgramSpec::evaluate_cpu_with_binder`] under [`bind_step_ops`].
    pub fn evaluate_cpu(
        &self,
        inputs: &[(&str, &[ConstantLiteral])],
    ) -> Result<Vec<NamedTensor>, TensorError> {
        self.evaluate_cpu_with_binder(inputs, bind_step_ops)
    }
}

/// The finish a test plan runs: re-applies the layout correction [`bind_step_ops`] ran, to ops a refit patched.
///
/// # Errors
/// A packed operand whose axis roles the contraction does not determine.
pub fn finish_step_ops(
    ops: &mut [BoundOp],
    _numeric_policy: NumericPolicy,
) -> Result<(), TensorError> {
    bind::correct_packed_matmul_layouts(ops)
}

/// The CPU step's own bind, kept for tests as the comparison `omega`'s `cpu_step_binder` is held to
/// (`omega/src/cpu_bind_differential.rs@86351f7bc`): what a [`CpuStepPlan::new`] plan runs.
///
/// # Errors
/// Whatever the bind rejects at these shapes.
pub fn bind_step_ops(
    program: &[Op],
    symbols: &[u64],
    planning_outputs: &[NodeId],
    options: StepOptions,
    leaf_formats: &bind::LeafFormats,
    template: Option<&bind::SymbolsTemplate>,
) -> Result<(Vec<BoundOp>, shape::Shapes), TensorError> {
    let shapes = bind::shapes_at(program, symbols, template)?;
    let mut bound = if options.allow_fusion {
        bind::bind_with_fusion_and_leaf_formats(
            program,
            &shapes,
            planning_outputs,
            options.fuse_cached_attention,
            options.numeric_policy,
            leaf_formats,
            &Executes::CPU,
        )
    } else {
        bind::bind_unfused(
            program,
            &shapes,
            planning_outputs,
            options.numeric_policy,
            leaf_formats,
        )
    }?;
    bind::correct_packed_matmul_layouts(&mut bound)?;
    for op in &mut bound {
        op.cpu_packed_dot = bind::packed_dot_schedule(op, options.numeric_policy, &Executes::CPU);
    }
    Ok((bound, shapes))
}

impl Default for CpuStepPlan {
    fn default() -> Self {
        Self::new()
    }
}

impl CpuStepPlan {
    /// [`CpuStepPlan::new_bound`] under bit-exact kernels and [`bind_step_ops`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_numeric_policy(NumericPolicy::bit_exact())
    }

    /// [`CpuStepPlan::new_bound`] under `numeric_policy`, [`bind_step_ops`] and [`finish_step_ops`].
    #[must_use]
    pub fn with_numeric_policy(numeric_policy: NumericPolicy) -> Self {
        Self::new_bound(numeric_policy, bind_step_ops, finish_step_ops)
    }
}

// every positional entry below is the library's binder-taking impl with `bind_step_ops` and one
// switch pair: whether the dots run exact, and which expert table the step reads
#[allow(clippy::too_many_arguments)]
fn evaluate_quantized_baked(
    program: &[Op],
    symbols: &[u64],
    blocks: &[QuantizedBlock],
    outputs: &[NodeId],
    pools: &mut BufferPools,
    validated_weight_nodes: &mut Option<BTreeSet<NodeId>>,
    exact_activations: bool,
    expert_sources: Option<&BTreeMap<NodeId, ExpertSource<'_>>>,
) -> Result<Evaluated, TensorError> {
    evaluate_quantized_with_scratch_impl_with_fusion(
        program,
        symbols,
        blocks,
        outputs,
        pools,
        validated_weight_nodes,
        exact_activations,
        expert_sources,
        true,
        bind_step_ops,
    )
}

/// [`evaluate_quantized_with_scratch`] with fresh pools and an unvalidated structure cache.
pub fn evaluate_quantized(
    program: &[Op],
    symbols: &[u64],
    blocks: &[QuantizedBlock],
    outputs: &[NodeId],
) -> Result<Evaluated, TensorError> {
    evaluate_quantized_with_scratch(
        program,
        symbols,
        blocks,
        outputs,
        &mut BufferPools::default(),
        &mut None,
    )
}

/// [`evaluate_quantized`] with the exact dequantize-then-fold dots, so a parity harness compares
/// against a CPU reference that is also exact.
pub fn evaluate_quantized_exact(
    program: &[Op],
    symbols: &[u64],
    blocks: &[QuantizedBlock],
    outputs: &[NodeId],
) -> Result<Evaluated, TensorError> {
    evaluate_quantized_exact_with_scratch(
        program,
        symbols,
        blocks,
        outputs,
        &mut BufferPools::default(),
        &mut None,
    )
}

/// One evaluation under [`bind_step_ops`] with caller-carried pools and structure cache.
pub fn evaluate_quantized_with_scratch(
    program: &[Op],
    symbols: &[u64],
    blocks: &[QuantizedBlock],
    outputs: &[NodeId],
    pools: &mut BufferPools,
    validated_weight_nodes: &mut Option<BTreeSet<NodeId>>,
) -> Result<Evaluated, TensorError> {
    evaluate_quantized_baked(
        program,
        symbols,
        blocks,
        outputs,
        pools,
        validated_weight_nodes,
        false,
        None,
    )
}

/// [`evaluate_quantized_with_scratch`] with the exact dots.
pub fn evaluate_quantized_exact_with_scratch(
    program: &[Op],
    symbols: &[u64],
    blocks: &[QuantizedBlock],
    outputs: &[NodeId],
    pools: &mut BufferPools,
    validated_weight_nodes: &mut Option<BTreeSet<NodeId>>,
) -> Result<Evaluated, TensorError> {
    evaluate_quantized_baked(
        program,
        symbols,
        blocks,
        outputs,
        pools,
        validated_weight_nodes,
        true,
        None,
    )
}

/// [`evaluate_quantized_with_scratch`] reading gathered MoE reduces through `expert_sources`.
pub fn evaluate_quantized_with_scratch_and_experts(
    program: &[Op],
    symbols: &[u64],
    blocks: &[QuantizedBlock],
    outputs: &[NodeId],
    pools: &mut BufferPools,
    validated_weight_nodes: &mut Option<BTreeSet<NodeId>>,
    expert_sources: Option<&BTreeMap<NodeId, ExpertSource<'_>>>,
) -> Result<Evaluated, TensorError> {
    evaluate_quantized_baked(
        program,
        symbols,
        blocks,
        outputs,
        pools,
        validated_weight_nodes,
        false,
        expert_sources,
    )
}

/// [`evaluate_quantized_with_scratch_and_experts`] with the exact dots.
pub fn evaluate_quantized_exact_with_scratch_and_experts(
    program: &[Op],
    symbols: &[u64],
    blocks: &[QuantizedBlock],
    outputs: &[NodeId],
    pools: &mut BufferPools,
    validated_weight_nodes: &mut Option<BTreeSet<NodeId>>,
    expert_sources: Option<&BTreeMap<NodeId, ExpertSource<'_>>>,
) -> Result<Evaluated, TensorError> {
    evaluate_quantized_baked(
        program,
        symbols,
        blocks,
        outputs,
        pools,
        validated_weight_nodes,
        true,
        expert_sources,
    )
}

/// [`evaluate_quantized`] binding the weights by name.
pub fn evaluate_quantized_named<'block>(
    program: &[Op],
    symbols: &[u64],
    named: &[(&str, QuantizedBlock<'block>)],
    outputs: &[NodeId],
) -> Result<Evaluated, TensorError> {
    evaluate_quantized_named_with_scratch(
        program,
        symbols,
        named,
        outputs,
        &mut BufferPools::default(),
        &mut None,
    )
}

/// [`evaluate_quantized_named_with_scratch`] with the exact dots.
pub fn evaluate_quantized_named_exact_with_scratch<'block>(
    program: &[Op],
    symbols: &[u64],
    named: &[(&str, QuantizedBlock<'block>)],
    outputs: &[NodeId],
    pools: &mut BufferPools,
    validated_weight_nodes: &mut Option<BTreeSet<NodeId>>,
) -> Result<Evaluated, TensorError> {
    let blocks = resolve_named_blocks(program, named)?;
    evaluate_quantized_exact_with_scratch(
        program,
        symbols,
        &blocks,
        outputs,
        pools,
        validated_weight_nodes,
    )
}

/// [`evaluate_quantized_named_with_scratch_and_experts`] with an explicit
/// `fuse_cached_attention`, so a caller compares the fused and unfused CPU arm of the same
/// outputs.
// the bool mirrors bind_with_fusion's own positional flag; bundling it would mint a type
#[allow(clippy::too_many_arguments)]
pub fn evaluate_quantized_named_with_scratch_and_experts_with_fusion<'block>(
    program: &[Op],
    symbols: &[u64],
    named: &[(&str, QuantizedBlock<'block>)],
    outputs: &[NodeId],
    pools: &mut BufferPools,
    validated_weight_nodes: &mut Option<BTreeSet<NodeId>>,
    expert_sources: Option<&BTreeMap<NodeId, ExpertSource<'_>>>,
    fuse_cached_attention: bool,
) -> Result<Evaluated, TensorError> {
    let blocks = resolve_named_blocks_with_experts(program, named, expert_sources)?;
    evaluate_quantized_with_scratch_impl_with_fusion(
        program,
        symbols,
        &blocks,
        outputs,
        pools,
        validated_weight_nodes,
        false,
        expert_sources,
        fuse_cached_attention,
        bind_step_ops,
    )
}

/// [`evaluate_quantized_named_with_scratch_with_binder`] under [`bind_step_ops`].
pub fn evaluate_quantized_named_with_scratch<'block>(
    program: &[Op],
    symbols: &[u64],
    named: &[(&str, QuantizedBlock<'block>)],
    outputs: &[NodeId],
    pools: &mut BufferPools,
    validated_weight_nodes: &mut Option<BTreeSet<NodeId>>,
) -> Result<Evaluated, TensorError> {
    evaluate_quantized_named_with_scratch_with_binder(
        program,
        symbols,
        named,
        outputs,
        pools,
        validated_weight_nodes,
        bind_step_ops,
    )
}

/// [`evaluate_quantized_named_with_scratch_and_experts_with_binder`] under [`bind_step_ops`].
pub fn evaluate_quantized_named_with_scratch_and_experts<'block>(
    program: &[Op],
    symbols: &[u64],
    named: &[(&str, QuantizedBlock<'block>)],
    outputs: &[NodeId],
    pools: &mut BufferPools,
    validated_weight_nodes: &mut Option<BTreeSet<NodeId>>,
    expert_sources: Option<&BTreeMap<NodeId, ExpertSource<'_>>>,
) -> Result<Evaluated, TensorError> {
    evaluate_quantized_named_with_scratch_and_experts_with_binder(
        program,
        symbols,
        named,
        outputs,
        pools,
        validated_weight_nodes,
        expert_sources,
        bind_step_ops,
    )
}

/// [`evaluate_quantized_named_exact_with_scratch_and_experts_with_binder`] under [`bind_step_ops`].
pub fn evaluate_quantized_named_exact_with_scratch_and_experts<'block>(
    program: &[Op],
    symbols: &[u64],
    named: &[(&str, QuantizedBlock<'block>)],
    outputs: &[NodeId],
    pools: &mut BufferPools,
    validated_weight_nodes: &mut Option<BTreeSet<NodeId>>,
    expert_sources: Option<&BTreeMap<NodeId, ExpertSource<'_>>>,
) -> Result<Evaluated, TensorError> {
    evaluate_quantized_named_exact_with_scratch_and_experts_with_binder(
        program,
        symbols,
        named,
        outputs,
        pools,
        validated_weight_nodes,
        expert_sources,
        bind_step_ops,
    )
}
