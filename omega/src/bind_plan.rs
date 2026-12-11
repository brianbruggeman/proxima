//! The one bind entry every backend, the candidate-identity probe and the kv-padding probe
//! share: the binding policy comes from the config and the grant, fusion is decided once, and
//! the post-bind passes the grant calls for run here. A backend differs only where it drops to
//! kernel source and binary.

use alloc::vec::Vec;

#[cfg(feature = "std")]
use alloc::borrow::Cow;
use proxima_numeric::{
    DType, DecodePlan, FloatLayout, NumericFormat, NumericPolicy, NumericRewrite, admit,
};
use proxima_tensor::bind::{LeafFormats, bind_with_fusion_and_leaf_formats};
#[cfg(feature = "std")]
use proxima_tensor::bind::{
    SymbolsTemplate, apply_symbols_template, narrow_accumulations, symbols_shapes_template,
};
use proxima_tensor::{
    BoundOp, BoundOpKind, Executes, Form, Keep, NodeId, Op, ReduceInit, ScalarOp, Shapes,
    TensorError, bind_unfused, correct_packed_matmul_layouts, derive_activation_quantize,
    is_product_of, prune_dead,
};
#[cfg(feature = "std")]
use proxima_tensor::{QuantizedBlock, infer};

#[cfg(proxima_lower_front)]
use crate::block_contract::{BlockContractError, check_block_contract};
#[cfg(feature = "std")]
use crate::config::DenseMmaInputLayout;
use crate::lowering::{Codec, OperandDtypes, bound_operand_dtypes, contraction_slot};
#[cfg(feature = "std")]
use proxima_telemetry::counter;
#[cfg(feature = "std")]
use proxima_telemetry::metric::Counter;

/// [`bind_and_lower`] calls in this process, from every backend and the CPU binder: the
/// cache's acceptance instrument, so a second use of a cached plan must add 0.
#[cfg(feature = "std")]
pub static BIND_AND_LOWER_CALLS: Counter = Counter::new("omega.bind_plan.bind_and_lower_calls");

#[derive(Debug, Clone, Copy)]
pub struct BindConfig<'a> {
    pub numeric: NumericPolicy,
    pub allow_fusion: bool,
    pub fuse_cached_attention: bool,
    pub formats: &'a LeafFormats,
    pub activation_storage: Option<Codec>,
    pub top_fraction_min_rows: Option<u64>,
}

#[derive(Debug, Clone)]
pub struct Bound {
    pub resolved: Vec<BoundOp>,
    pub operand_dtypes: OperandDtypes,
    pub policy: NumericPolicy,
}

impl Bound {
    /// The input precision contract for a packed routed contraction in this plan.
    #[must_use]
    pub fn routed_input(&self, op: &BoundOp) -> Option<(usize, ContractionInput)> {
        routed_contraction_input(op, &self.operand_dtypes, self.policy)
    }
}

impl<'a> BindConfig<'a> {
    /// Fusion follows the reassociation permission unless the caller overrides it.
    #[must_use]
    pub fn new(numeric: NumericPolicy, allow_fusion: bool, formats: &'a LeafFormats) -> Self {
        Self {
            numeric,
            allow_fusion,
            fuse_cached_attention: numeric.reassociation,
            formats,
            activation_storage: None,
            top_fraction_min_rows: None,
        }
    }

    #[must_use]
    pub fn with_fused_cached_attention(mut self, fuse: bool) -> Self {
        self.fuse_cached_attention = fuse;
        self
    }

    /// Collapses top-fraction selections of at least `min_rows` score rows where the grant renders them.
    #[must_use]
    pub fn with_top_fraction(mut self, min_rows: u64) -> Self {
        self.top_fraction_min_rows = Some(min_rows);
        self
    }

    #[must_use]
    pub fn with_activation_storage(mut self, storage: Option<Codec>) -> Self {
        self.activation_storage = storage;
        self
    }
}

/// The policy a grant binds with: the reference executor keeps its accumulations, every device
/// renderer sums in float, and a grant of the integer dot reads flat activation blocks.
#[must_use]
pub fn binding_policy(numeric: NumericPolicy, executes: &Executes) -> NumericPolicy {
    if *executes == Executes::CPU {
        return numeric;
    }
    let narrowed = numeric
        .with_accumulator_narrowing()
        .with_flash_narrowing(true);
    narrowed.with_flat_activation_blocks(
        narrowed.flat_activation_blocks || executes.forms.contains(Form::Int8DotReduce),
    )
}

/// The numeric policy a configured plan runs under: the caller's `numeric` plus the configured
/// dense MMA input layout's grant ([`DenseMmaInputLayout::apply_to`]) for every device grant; the
/// reference executor (`Executes::CPU`) keeps `numeric`. This is the one place the layout rule is
/// applied, so Metal, CUDA/HIP and wgpu plans of one config round their inputs alike. Compose it
/// with [`binding_policy`], which adds the grant's narrowing at bind time.
#[cfg(feature = "std")]
#[must_use]
pub fn configured_policy(
    numeric: NumericPolicy,
    layout: DenseMmaInputLayout,
    executes: &Executes,
) -> NumericPolicy {
    if *executes == Executes::CPU {
        return numeric;
    }
    layout.apply_to(numeric)
}

/// The program to bind and the [`BindConfig`] to bind it with, from the policy source and the
/// `facts` alone, so every planner assembles them here instead of by its own rule.
///
/// `policy` is the named `numeric` policy with `None`, or the configured one with the dense MMA
/// input layout ([`configured_policy`]); either way it is bound under `facts`
/// ([`binding_policy`]), which also narrows an f64 accumulation island once so the dtype gate,
/// the inferred shapes and the bind read one program. `fusion` is `allow_fusion` and, when the
/// caller holds one, the cached-attention override. A top-fraction threshold the facts state
/// rides into the config. Feed the result to [`bind_lowered`].
#[cfg(feature = "std")]
#[must_use]
pub fn bind_inputs<'a, 'program>(
    program: &'program [Op],
    policy: (NumericPolicy, Option<DenseMmaInputLayout>),
    fusion: (bool, Option<bool>),
    activation_storage: Option<Codec>,
    formats: &'a LeafFormats,
    facts: &Executes,
) -> (Cow<'program, [Op]>, BindConfig<'a>) {
    let (numeric, layout) = policy;
    let (allow_fusion, fuse_cached_attention) = fusion;
    let configured = layout.map_or(numeric, |layout| configured_policy(numeric, layout, facts));
    let binding = binding_policy(configured, facts);
    let narrowed = narrow_accumulations(program, binding);
    let config = BindConfig::new(binding, allow_fusion, formats)
        .with_fused_cached_attention(fuse_cached_attention.unwrap_or(binding.reassociation))
        .with_activation_storage(activation_storage);
    let config = facts
        .top_fraction_min_rows
        .map_or(config, |min_rows| config.with_top_fraction(min_rows));
    (narrowed, config)
}

/// Binds `program` for `executes` and runs the passes that grant asks for.
///
/// The leaf formats stamp every operand that reads a packed leaf; admission is one check over the
/// bound operands' formats: a format no dialect spells and no cache layout reads is refused here,
/// not filtered by a driver.
///
/// # Errors
/// [`TensorError`] when the binder refuses the graph or an operand's format lowers nowhere.
pub fn bind_plan(
    program: &[Op],
    shapes: &Shapes,
    outputs: &[NodeId],
    config: &BindConfig<'_>,
    executes: &Executes,
) -> Result<Bound, TensorError> {
    let policy = binding_policy(config.numeric, executes);
    let bound = if config.allow_fusion {
        let fuse_attention =
            config.fuse_cached_attention && executes.forms.contains(Form::CachedAttention);
        bind_fused(
            program,
            shapes,
            outputs,
            (fuse_attention, policy),
            config,
            executes,
        )?
    } else {
        bind_unfused(program, shapes, outputs, policy, config.formats)?
    };
    admit_formats(&bound, executes)?;
    finish_bound(
        prune_dead(bound, outputs),
        program,
        shapes,
        config,
        executes,
    )
}

/// The [`TensorError::NotLowerable`] reason [`bind_plan`] gives an operand whose format lowers
/// nowhere, so a driver can name its own error for it without choosing a format.
pub const UNRENDERABLE_FORMAT: &str = "the operand's packed format has no renderer";

/// Whether `executes` reads an operand stamped `format`: a [`Form::DecodedOperands`] executor
/// reads whatever [`DecodePlan`] decodes; any other executor reads what a dialect renders
/// ([`crate::render::lowers`]) or a cache layout kernel reads
/// ([`crate::msl::layout_render::cache_read_renders`]).
fn reads_format(executes: &Executes, format: &NumericFormat) -> bool {
    if executes.forms.contains(Form::DecodedOperands) {
        return DecodePlan::new(format, |_| true).is_ok();
    }
    crate::render::lowers(format) || crate::msl::layout_render::cache_read_renders(format)
}

/// Refuses the first operand whose stamped format `executes` cannot read ([`reads_format`]).
fn admit_formats(resolved: &[BoundOp], executes: &Executes) -> Result<(), TensorError> {
    let unreadable = resolved
        .iter()
        .flat_map(BoundOp::all_read_sources)
        .find_map(|(node, _, _, format)| {
            format
                .filter(|format| !reads_format(executes, format))
                .map(|_| *node)
        });
    match unreadable {
        Some(node) => Err(TensorError::NotLowerable {
            node,
            reason: UNRENDERABLE_FORMAT,
        }),
        None => Ok(()),
    }
}

fn bind_fused(
    program: &[Op],
    shapes: &Shapes,
    outputs: &[NodeId],
    (fuse_attention, policy): (bool, NumericPolicy),
    config: &BindConfig<'_>,
    executes: &Executes,
) -> Result<Vec<BoundOp>, TensorError> {
    #[cfg(feature = "top-fraction-fusion")]
    if let Some(min_rows) = config
        .top_fraction_min_rows
        .filter(|_| executes.forms.contains(Form::TopFractionSelect))
    {
        return proxima_tensor::bind::bind_with_top_fraction_and_leaf_formats(
            program,
            shapes,
            outputs,
            (fuse_attention, policy),
            min_rows,
            config.formats,
            executes,
        );
    }
    bind_with_fusion_and_leaf_formats(
        program,
        shapes,
        outputs,
        fuse_attention,
        policy,
        config.formats,
        executes,
    )
}

/// The post-bind passes alone, for a refit that rebinds nothing.
///
/// # Errors
/// A packed operand whose axis roles its contraction does not determine.
#[must_use = "a refusal means a packed operand keeps its declared layout"]
pub fn finish_bound(
    mut resolved: Vec<BoundOp>,
    program: &[Op],
    shapes: &Shapes,
    config: &BindConfig<'_>,
    executes: &Executes,
) -> Result<Bound, TensorError> {
    let policy = binding_policy(config.numeric, executes);
    correct_packed_matmul_layouts(&mut resolved)?;
    if executes.forms.contains(Form::Int8DotReduce) {
        resolved = derive_activation_quantize(
            resolved,
            program,
            shapes,
            policy,
            executes,
            config.activation_storage,
        );
    }
    let operand_dtypes = bound_operand_dtypes(program, &resolved);
    record_weight_dtypes(&mut resolved, &operand_dtypes);
    Ok(Bound {
        resolved,
        operand_dtypes,
        policy,
    })
}

/// Writes [`BoundOp::contraction_weight_dtype`]: the producer dtype of each contraction's weight
/// operand when that operand carries no format slot.
fn record_weight_dtypes(resolved: &mut [BoundOp], dtypes: &OperandDtypes) {
    for op in resolved {
        let weight = contraction_slot(op)
            .and_then(|slot| op.operands().get(slot))
            .filter(|(_, _, _, format)| format.is_none())
            .and_then(|(node, _, _, _)| dtypes.get(node).copied());
        op.contraction_weight_dtype = weight;
    }
}

/// The plain activation in a packed routed weight-times-activation contraction.
pub fn routed_product_activation(bound: &BoundOp) -> Option<usize> {
    let (BoundOpKind::Reduce {
        keep: Keep::Reduce,
        reduce_op: ScalarOp::Add,
        init: ReduceInit::Zero,
        element_body,
        ..
    }
    | BoundOpKind::RoundBatchedReduce {
        keep: Keep::Reduce,
        reduce_op: ScalarOp::Add,
        init: ReduceInit::Zero,
        element_body,
        ..
    }) = &bound.kind
    else {
        return None;
    };
    if !is_product_of(element_body, 0, 1) {
        return None;
    }
    let [
        (_, _, first_route, first_format),
        (_, _, second_route, second_format),
    ] = bound.operands()
    else {
        return None;
    };
    match (
        first_route.is_some(),
        second_route.is_some(),
        first_format.is_some(),
        second_format.is_some(),
    ) {
        (true, false, true, false) => Some(1),
        (false, true, false, true) => Some(0),
        _ => None,
    }
}

/// The source layout and conversion permission of a bound contraction's activation.
#[derive(Debug, Clone, Copy)]
pub struct ContractionInput {
    source: FloatLayout,
    input_rounding: bool,
}

impl ContractionInput {
    /// The layout bound for this activation.
    #[must_use]
    pub fn source(self) -> FloatLayout {
        self.source
    }

    /// Whether a schedule's input format is admitted by the bound numeric policy.
    #[must_use]
    pub fn accepts(self, candidate: FloatLayout) -> bool {
        self.source.is_identity_of(&candidate) || self.input_rounding
    }

    /// Use an admitted explicit layout, otherwise preserve the activation.
    #[must_use]
    pub fn stage(self, requested: Option<FloatLayout>) -> FloatLayout {
        requested
            .filter(|layout| self.accepts(*layout))
            .unwrap_or(self.source)
    }

    /// Carry through the same contract when a device stores the logical source widened.
    #[must_use]
    pub(crate) fn with_storage_layout(self, source: FloatLayout) -> Self {
        Self { source, ..self }
    }
}

/// Read the same bound input contract from a planner's retained producer table and policy.
/// Direct emit callers without a program fall back to the output dtype for unspecified leaves.
#[must_use]
pub fn routed_contraction_input(
    op: &BoundOp,
    dtypes: &OperandDtypes,
    policy: NumericPolicy,
) -> Option<(usize, ContractionInput)> {
    let slot = routed_product_activation(op)?;
    let DType::Layout(source) =
        crate::lowering::operand_dtype(dtypes, op.operands()[slot].0, op.dtype)
    else {
        return None;
    };
    let input_rounding = admit(policy, NumericRewrite::InputRounding).is_ok();
    Some((
        slot,
        ContractionInput {
            source,
            input_rounding,
        },
    ))
}

/// The one bind-and-lower stage every backend plans through, returning the lowered [`Bound`],
/// the inferred shapes, the effective outputs and the leaf formats the bind stamped: [`infer`], run `check_shapes` on the
/// shapes (a backend's block checks, before any format is stamped), default `outputs` to the
/// root when empty, stamp [`LeafFormats::from_blocks`], [`bind_plan`] against `facts`, then
/// [`lower`](crate::lowering::lower) under the bound policy. `config.formats` is replaced by the
/// blocks' own formats.
///
/// # Errors
/// `check_shapes`' error, or [`TensorError`] from inference, an empty program or the bind.
#[cfg(feature = "std")]
pub fn bind_lowered<E: From<TensorError>>(
    program: &[Op],
    symbols: &[u64],
    blocks: &[QuantizedBlock<'_>],
    outputs: &[NodeId],
    config: &BindConfig<'_>,
    facts: &Executes,
    check_shapes: impl FnOnce(&Shapes) -> Result<(), E>,
) -> Result<(Bound, Shapes, Vec<NodeId>, LeafFormats), E> {
    let leaf_formats = LeafFormats::from_blocks(program, blocks);
    let formatted = BindConfig {
        formats: &leaf_formats,
        ..*config
    };
    let (bound, shapes, effective) = replan(
        program,
        symbols,
        outputs,
        &formatted,
        facts,
        None,
        check_shapes,
    )?;
    Ok((bound, shapes, effective, leaf_formats))
}

/// The fewest rows the prefill kernels share one form for: below it cached attention runs untiled.
#[cfg(feature = "std")]
pub const ROW_CLASS_MIN: u64 = 16;

/// Two row counts in the wide class other than `rows`, the points a shapes template is fitted at.
#[cfg(feature = "std")]
#[must_use]
pub fn learning_rows(rows: u64) -> Option<[u64; 2]> {
    let mut others = [rows / 2, rows / 4, rows * 2]
        .into_iter()
        .filter(|candidate| *candidate >= ROW_CLASS_MIN && *candidate != rows);
    Some([others.next()?, others.next()?])
}

/// The shapes of `program` at `symbols`: the learned `template` when it covers them (every symbol
/// it pinned holds, the row count is in the wide class or the build's own, and it yields one
/// extent row per node), else [`infer`]. The one place a refit's shapes come from.
///
/// # Errors
/// [`TensorError`] from inference when the template does not cover `symbols`.
#[cfg(feature = "std")]
pub fn shapes_at(
    program: &[Op],
    symbols: &[u64],
    template: Option<&SymbolsTemplate>,
) -> Result<Shapes, TensorError> {
    let rows = symbols.first().copied().unwrap_or(0);
    let moved = template
        .filter(|(base, varying, _)| {
            varying.first() != Some(&true) || rows >= ROW_CLASS_MIN || base.first() == Some(&rows)
        })
        .and_then(|template| apply_symbols_template(template, symbols))
        .filter(|shapes| shapes.extents().len() == program.len());
    match moved {
        Some(shapes) => Ok(shapes),
        None => infer(program, symbols),
    }
}

/// Fits every extent affine in all symbols from shape inference at the build `symbols`, at two
/// other row counts when the plan is wide, at each later symbol moved alone, and at every symbol
/// moved together, so a refit at a new row count and a new kv is [`shapes_at`] without inference.
/// `None` when inference fails at a point or the extents are not affine.
#[cfg(feature = "std")]
#[must_use]
pub fn learn_shapes_template(program: &[Op], symbols: &[u64]) -> Option<SymbolsTemplate> {
    let wide_rows = learning_rows(symbols.first().copied().unwrap_or(0));
    let moved_alone = |index: usize, value: u64| {
        let mut moved = symbols.to_vec();
        moved[index] = value;
        moved
    };
    let mut points = alloc::vec![symbols.to_vec()];
    points.extend(
        wide_rows
            .into_iter()
            .flatten()
            .map(|rows| moved_alone(0, rows)),
    );
    points.extend((1..symbols.len()).map(|index| moved_alone(index, symbols[index] + 1)));
    let joint: Vec<u64> = symbols
        .iter()
        .enumerate()
        .map(|(index, value)| match (index, wide_rows) {
            (0, Some([_, second])) => second,
            (0, None) => *value,
            _ => value + 3,
        })
        .collect();
    points.push(joint);
    let inferred: Option<Vec<Shapes>> = points
        .iter()
        .map(|point| shapes_at(program, point, None).ok())
        .collect();
    let binds: Option<Vec<(&[u64], &Shapes)>> = inferred
        .as_ref()
        .map(|all| points.iter().map(Vec::as_slice).zip(all).collect());
    binds.as_deref().and_then(symbols_shapes_template)
}

/// The one entry a plan binds through, first plan and refit alike: [`shapes_at`], run
/// `check_shapes` on the shapes, default `outputs` to the root when empty, then
/// [`bind_and_lower`] against `facts` under `config`, whose `formats` are a bound parameter the
/// caller keeps from the first plan and never chooses here. A refit passes the plan's learned
/// `template` and infers nothing it covers; a first plan passes `None`. A first plan reaches it
/// through [`bind_lowered`]; a refit at other symbols passes a config carrying the formats the
/// plan was built with and `|_| Ok(())`.
///
/// # Errors
/// `check_shapes`' error, or [`TensorError`] from inference, an empty program or the bind.
#[cfg(feature = "std")]
pub fn replan<E: From<TensorError>>(
    program: &[Op],
    symbols: &[u64],
    outputs: &[NodeId],
    config: &BindConfig<'_>,
    facts: &Executes,
    template: Option<&SymbolsTemplate>,
    check_shapes: impl FnOnce(&Shapes) -> Result<(), E>,
) -> Result<(Bound, Shapes, Vec<NodeId>), E> {
    let shapes = shapes_at(program, symbols, template)?;
    check_shapes(&shapes)?;
    let root = program
        .len()
        .checked_sub(1)
        .map(|last| NodeId(last as u32))
        .ok_or(TensorError::Empty)?;
    let effective = if outputs.is_empty() {
        alloc::vec![root]
    } else {
        outputs.to_vec()
    };
    let bound = bind_and_lower(program, &shapes, &effective, config, facts)?;
    Ok((bound, shapes, effective))
}

/// What [`bind_lowered`] returns: the lowered [`Bound`], the inferred shapes, the effective
/// outputs and the leaf formats the bind stamped.
#[cfg(proxima_lower_front)]
pub type Lowered = (Bound, Shapes, Vec<NodeId>, LeafFormats);

/// The one front every GPU planner lowers through, under the `facts` the planner read once from
/// [`device_facts`](crate::backend::device_facts) (or its probe): [`bind_inputs`] narrows the
/// program and states the bind config, then [`bind_lowered`] infers, runs the one
/// [`check_block_contract`](crate::block_contract::check_block_contract), binds and lowers.
/// `placed_inputs` is the set of nodes bound from placements, or `None` for a plan that does not
/// check its blocks against the shapes. What a backend accepts beyond the exact contract is
/// stated by `facts`. The planner then only renders and runs.
///
/// # Errors
/// [`BlockContractError`](crate::block_contract::BlockContractError): the block contract, or
/// [`TensorError`] from inference and the bind.
#[cfg(proxima_lower_front)]
#[allow(clippy::too_many_arguments)] // one context per argument; a bundle would be a type that only relocates them
pub(crate) fn lower_for<'program>(
    program: &'program [Op],
    symbols: &[u64],
    blocks: &[QuantizedBlock<'_>],
    outputs: &[NodeId],
    policy: (NumericPolicy, Option<DenseMmaInputLayout>),
    fusion: (bool, Option<bool>),
    activation_storage: Option<Codec>,
    placed_inputs: Option<&[NodeId]>,
    facts: &Executes,
) -> Result<(Cow<'program, [Op]>, Lowered), BlockContractError> {
    let no_formats = LeafFormats::none();
    let (narrowed, bind_config) = bind_inputs(
        program,
        policy,
        fusion,
        activation_storage,
        &no_formats,
        facts,
    );
    let lowered = bind_lowered(
        &narrowed,
        symbols,
        blocks,
        outputs,
        &bind_config,
        facts,
        |shapes| match placed_inputs {
            Some(placed) => check_block_contract(&narrowed, blocks, placed, outputs, shapes, facts),
            None => Ok(()),
        },
    )?;
    Ok((narrowed, lowered))
}

/// The back half of [`bind_lowered`]: [`bind_plan`] against `facts`, then
/// [`lower`](crate::lowering::lower) under the bound policy, on shapes and outputs the caller
/// already has. A first plan reaches it through [`bind_lowered`]; a refit or rebind calls it
/// directly with the facts and leaf formats the plan was built with.
///
/// # Errors
/// [`TensorError`] from the bind.
#[cfg(feature = "std")]
pub fn bind_and_lower(
    program: &[Op],
    shapes: &Shapes,
    outputs: &[NodeId],
    config: &BindConfig<'_>,
    facts: &Executes,
) -> Result<Bound, TensorError> {
    counter!(BIND_AND_LOWER_CALLS, 1);
    let mut bound = bind_plan(program, shapes, outputs, config, facts)?;
    crate::lowering::lower(&mut bound.resolved, bound.policy, facts);
    Ok(bound)
}

#[cfg(all(test, feature = "cuda-driver"))]
mod tests {
    use super::*;
    use crate::cuda::{executes, target::Target};
    #[cfg(feature = "cached-attention-streaming")]
    use proxima_tensor::BoundOpKind;

    #[test]
    fn the_grant_alone_decides_narrowing_and_flat_activation_blocks() {
        let numeric = NumericPolicy::bit_exact();
        assert_eq!(binding_policy(numeric, &Executes::CPU), numeric);
        let cuda = binding_policy(numeric, &executes(&Target::CUDA));
        assert!(cuda.flat_activation_blocks && cuda.accumulator_narrowing && cuda.flash_narrowing);
        let hip = binding_policy(numeric, &executes(&Target::HIP));
        assert!(!hip.flat_activation_blocks && hip.accumulator_narrowing && hip.flash_narrowing);
        assert_eq!(
            binding_policy(numeric, &executes(&Target::CUDA)),
            cuda,
            "binding twice changes nothing"
        );
    }

    #[test]
    fn the_default_layout_grants_input_rounding_to_a_cuda_grant_and_not_to_the_cpu_grant() {
        let numeric = NumericPolicy::llama_relaxed();
        let layout = DenseMmaInputLayout::default();
        assert!(!numeric.input_rounding);
        assert!(configured_policy(numeric, layout, &executes(&Target::CUDA)).input_rounding);
        assert!(configured_policy(numeric, layout, &executes(&Target::HIP)).input_rounding);
        assert_eq!(configured_policy(numeric, layout, &Executes::CPU), numeric);
    }

    #[test]
    fn an_explicit_unrounded_layout_leaves_input_rounding_ungranted_on_a_cuda_grant() {
        let numeric = NumericPolicy::llama_relaxed();
        let layout = DenseMmaInputLayout::explicit(DenseMmaInputLayout::derived().layout);
        assert_eq!(
            configured_policy(numeric, layout, &executes(&Target::CUDA)),
            numeric
        );
    }

    #[cfg(feature = "cached-attention-streaming")]
    #[test]
    fn the_kv_padding_probe_agrees_with_the_entry_on_whether_attention_fuses() {
        let (program, root, _) =
            proxima_tensor::spec::gqa_cached_forward_program(32, 16, 24, 4, 2, 4, 2)
                .expect("fixture builds");
        let shapes = proxima_tensor::infer(&program, &[1, 6]).expect("infers");
        let packed = LeafFormats::none();
        let numeric = NumericPolicy::llama_relaxed();
        for target in [Target::CUDA, Target::HIP] {
            let grant = executes(&target);
            let config = BindConfig::new(numeric, true, &packed);
            let bound = bind_plan(&program, &shapes, &[root], &config, &grant).expect("binds");
            assert_eq!(
                has_cached_attention(&bound),
                grant.forms.contains(Form::CachedAttention),
                "{target:?}"
            );
            assert_eq!(bound.policy, binding_policy(numeric, &grant));
            let unfused = BindConfig::new(numeric, false, &packed);
            let bound = bind_plan(&program, &shapes, &[root], &unfused, &grant).expect("binds");
            assert!(
                !has_cached_attention(&bound),
                "{target:?} fused with fusion disallowed"
            );
        }
    }

    #[cfg(feature = "cached-attention-streaming")]
    #[test]
    fn the_config_can_withhold_cached_attention_from_a_grant_that_renders_it() {
        let (program, root, _) =
            proxima_tensor::spec::gqa_cached_forward_program(32, 16, 24, 4, 2, 4, 2)
                .expect("fixture builds");
        let shapes = proxima_tensor::infer(&program, &[1, 6]).expect("infers");
        let packed = LeafFormats::none();
        let grant = executes(&Target::CUDA);
        let config = BindConfig::new(NumericPolicy::llama_relaxed(), true, &packed);
        assert!(has_cached_attention(
            &bind_plan(&program, &shapes, &[root], &config, &grant).expect("binds")
        ));
        let withheld = config.with_fused_cached_attention(false);
        assert!(!has_cached_attention(
            &bind_plan(&program, &shapes, &[root], &withheld, &grant).expect("binds")
        ));
        assert_eq!(withheld.with_top_fraction(8).top_fraction_min_rows, Some(8));
        assert_eq!(withheld.top_fraction_min_rows, None);
    }

    #[cfg(feature = "cached-attention-streaming")]
    fn has_cached_attention(bound: &Bound) -> bool {
        bound
            .resolved
            .iter()
            .any(|op| matches!(op.kind, BoundOpKind::CachedAttention { .. }))
    }
}

#[cfg(all(test, feature = "wgpu-backend", feature = "cached-attention-streaming"))]
mod wgpu_bind_tests {
    use super::*;
    use crate::wgpu_driver::executes;
    use proxima_tensor::{bind_without_reduce_epilogue_fusion, prune_dead};

    #[test]
    fn the_entry_binds_a_wgpu_grant_to_what_the_retired_binder_produced() {
        let (program, root, _) =
            proxima_tensor::spec::gqa_cached_forward_program(32, 16, 24, 4, 2, 4, 2)
                .expect("fixture builds");
        let shapes = proxima_tensor::infer(&program, &[1, 6]).expect("infers");
        let packed = LeafFormats::none();
        let numeric = NumericPolicy::llama_relaxed();
        let narrowed = numeric
            .with_accumulator_narrowing()
            .with_flash_narrowing(true);
        let retired = prune_dead(
            bind_without_reduce_epilogue_fusion(&program, &shapes, &[root], false, narrowed)
                .expect("binds"),
            &[root],
        );
        let config = BindConfig::new(numeric, true, &packed);
        let entry = bind_plan(&program, &shapes, &[root], &config, &executes()).expect("binds");
        assert!(!retired.is_empty());
        assert_eq!(entry.resolved, retired);
    }
}

#[cfg(test)]
mod admission_tests {
    use super::*;

    fn rendered(format: &NumericFormat) -> bool {
        crate::render::lowers(format) || crate::msl::layout_render::cache_read_renders(format)
    }

    #[test]
    fn a_rendered_executor_admits_what_the_dialect_check_admits() {
        let mut counted = 0_usize;
        for format in NumericFormat::every() {
            assert_eq!(
                reads_format(&Executes::BASE, &format),
                rendered(&format),
                "{:?}",
                format.name()
            );
            counted += 1;
        }
        assert!(counted > 0, "no format was enumerated");
    }

    #[test]
    fn the_host_executor_admits_every_format_the_decoder_reads() {
        let mut counted = 0_usize;
        for format in NumericFormat::every() {
            let decodes = DecodePlan::new(&format, |_| true).is_ok();
            assert_eq!(
                reads_format(&Executes::CPU, &format),
                decodes,
                "{:?}",
                format.name()
            );
            counted += 1;
        }
        assert!(counted > 0, "no format was enumerated");
    }

    #[test]
    fn an_intersection_with_a_rendered_executor_drops_decoded_operands() {
        let narrowed = Executes::CPU.intersect(Executes::BASE);
        assert!(!narrowed.forms.contains(Form::DecodedOperands));
        for format in NumericFormat::every() {
            assert_eq!(reads_format(&narrowed, &format), rendered(&format));
        }
    }

    #[test]
    fn today_every_named_format_the_host_decodes_the_dialect_also_renders() {
        let named = NumericFormat::every().count();
        let decoded = NumericFormat::every()
            .filter(|format| reads_format(&Executes::CPU, format))
            .count();
        let refused_by_dialect: Vec<&str> = NumericFormat::every()
            .filter(|format| reads_format(&Executes::CPU, format) && !rendered(format))
            .map(|format| format.name().unwrap_or("unnamed"))
            .collect();
        assert_eq!(decoded, named);
        assert!(refused_by_dialect.is_empty(), "{refused_by_dialect:?}");
    }
}

#[cfg(all(
    test,
    feature = "std",
    any(
        feature = "wgpu-backend",
        feature = "cuda-driver",
        all(feature = "metal", target_os = "macos")
    )
))]
#[path = "bind_inputs_tests.rs"]
mod bind_inputs_tests;
