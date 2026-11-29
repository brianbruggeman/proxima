//! The one bind entry every backend, the candidate-identity probe and the kv-padding probe
//! share: the binding policy comes from the config and the grant, fusion is decided once, and
//! the post-bind passes the grant calls for run here. A backend differs only where it drops to
//! kernel source and binary.

use alloc::collections::BTreeSet;
use alloc::vec::Vec;

use proxima_numeric::{DType, FloatLayout, NumericPolicy, NumericRewrite, admit};
use proxima_tensor::bind::bind_with_fusion_and_packed_leaves;
use proxima_tensor::{
    BoundOp, BoundOpKind, Executes, Form, Keep, NodeId, Op, ReduceInit, ScalarOp, Shapes, TensorError, bind_unfused, is_product_of,
    correct_packed_matmul_layouts, derive_activation_quantize, prune_dead,
};

#[cfg(feature = "std")]
use crate::config::DenseMmaInputLayout;
use crate::lowering::{Codec, OperandDtypes, PackedOperands, bound_operand_dtypes};

#[derive(Debug, Clone, Copy)]
pub struct BindConfig<'a> {
    pub leaves: Option<&'a BTreeSet<NodeId>>,
    pub numeric: NumericPolicy,
    pub allow_fusion: bool,
    pub fuse_cached_attention: bool,
    pub packed: &'a PackedOperands,
    pub activation_storage: Option<Codec>,
    pub top_fraction_min_rows: Option<u64>,
}

#[derive(Debug, Clone)]
pub struct Bound {
    pub resolved: Vec<BoundOp>,
    pub packed: PackedOperands,
    pub operand_dtypes: OperandDtypes,
    pub policy: NumericPolicy,
}

impl Bound {
    /// The input precision contract for a packed routed contraction in this plan.
    #[must_use]
    pub fn routed_input(&self, op: &BoundOp) -> Option<(usize, ContractionInput)> {
        routed_contraction_input(op, &self.packed, &self.operand_dtypes, self.policy)
    }
}

impl<'a> BindConfig<'a> {
    /// Fusion follows the reassociation permission unless the caller overrides it.
    #[must_use]
    pub fn new(numeric: NumericPolicy, allow_fusion: bool, packed: &'a PackedOperands) -> Self {
        Self {
            numeric,
            allow_fusion,
            fuse_cached_attention: numeric.reassociation,
            packed,
            leaves: None,
            activation_storage: None,
            top_fraction_min_rows: None,
        }
    }

    #[must_use]
    pub fn with_fused_cached_attention(mut self, fuse: bool) -> Self {
        self.fuse_cached_attention = fuse;
        self
    }

    #[must_use]
    pub fn with_packed_leaves(mut self, leaves: &'a BTreeSet<NodeId>) -> Self {
        self.leaves = Some(leaves);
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

/// Binds `program` for `executes` and runs the passes that grant asks for.
///
/// # Errors
/// [`TensorError`] when the binder refuses the graph.
pub fn bind_plan(
    program: &[Op],
    shapes: &Shapes,
    outputs: &[NodeId],
    config: &BindConfig<'_>,
    executes: &Executes,
) -> Result<Bound, TensorError> {
    let policy = binding_policy(config.numeric, executes);
    let mut leaves: BTreeSet<NodeId> = config.packed.keys().copied().collect();
    leaves.extend(config.leaves.into_iter().flatten().copied());
    let bound = if config.allow_fusion {
        let fuse_attention =
            config.fuse_cached_attention && executes.forms.contains(Form::CachedAttention);
        bind_fused(
            program,
            shapes,
            outputs,
            (fuse_attention, policy),
            &leaves,
            config,
            executes,
        )?
    } else {
        bind_unfused(program, shapes, outputs, policy)?
    };
    Ok(finish_bound(
        prune_dead(bound, outputs),
        program,
        shapes,
        config,
        executes,
    ))
}

fn bind_fused(
    program: &[Op],
    shapes: &Shapes,
    outputs: &[NodeId],
    (fuse_attention, policy): (bool, NumericPolicy),
    leaves: &BTreeSet<NodeId>,
    config: &BindConfig<'_>,
    executes: &Executes,
) -> Result<Vec<BoundOp>, TensorError> {
    #[cfg(feature = "top-fraction-fusion")]
    if let Some(min_rows) = config
        .top_fraction_min_rows
        .filter(|_| executes.forms.contains(Form::TopFractionSelect))
    {
        return proxima_tensor::bind::bind_with_top_fraction_and_packed_leaves(
            program,
            shapes,
            outputs,
            fuse_attention,
            policy,
            min_rows,
            leaves,
            executes,
        );
    }
    let _ = config;
    bind_with_fusion_and_packed_leaves(
        program,
        shapes,
        outputs,
        fuse_attention,
        policy,
        leaves,
        executes,
    )
}

/// The post-bind passes alone, for a refit that rebinds nothing.
#[must_use]
pub fn finish_bound(
    mut resolved: Vec<BoundOp>,
    program: &[Op],
    shapes: &Shapes,
    config: &BindConfig<'_>,
    executes: &Executes,
) -> Bound {
    let policy = binding_policy(config.numeric, executes);
    let mut packed = config.packed.clone();
    if !packed.is_empty() {
        correct_packed_matmul_layouts(&mut resolved, &packed.keys().copied().collect());
    }
    if executes.forms.contains(Form::Int8DotReduce) {
        resolved = derive_through_tensor_pass(
            resolved,
            program,
            shapes,
            &mut packed,
            policy,
            config.activation_storage,
            executes,
        );
    }
    let operand_dtypes = bound_operand_dtypes(program, &resolved, &packed);
    Bound {
        resolved,
        packed,
        operand_dtypes,
        policy,
    }
}

/// The plain activation in a packed routed weight-times-activation contraction.
pub fn routed_product_activation(bound: &BoundOp, packed: impl Fn(usize) -> bool) -> Option<usize> {
    let (BoundOpKind::Reduce {
        keep: Keep::Reduce,
        reduce_op: ScalarOp::Add,
        init: ReduceInit::Zero,
        element_body,
        ..
    } | BoundOpKind::RoundBatchedReduce {
        keep: Keep::Reduce,
        reduce_op: ScalarOp::Add,
        init: ReduceInit::Zero,
        element_body,
        ..
    }) = &bound.kind else {
        return None;
    };
    if !is_product_of(element_body, 0, 1) {
        return None;
    }
    let [(_, _, first_route), (_, _, second_route)] = bound.operands() else {
        return None;
    };
    match (first_route.is_some(), second_route.is_some(), packed(0), packed(1)) {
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
        requested.filter(|layout| self.accepts(*layout)).unwrap_or(self.source)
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
    packed: &PackedOperands,
    dtypes: &OperandDtypes,
    policy: NumericPolicy,
) -> Option<(usize, ContractionInput)> {
    let slot = routed_product_activation(op, |slot| packed.contains_key(&op.operands()[slot].0))?;
    let DType::Layout(source) = crate::lowering::operand_dtype(dtypes, op.operands()[slot].0, op.dtype) else {
        return None;
    };
    let input_rounding = admit(policy, NumericRewrite::InputRounding).is_ok();
    Some((slot, ContractionInput { source, input_rounding }))
}

/// Runs `derive_activation_quantize` against the grant and folds the held codecs into `packed`.
pub(crate) fn derive_through_tensor_pass(
    resolved: Vec<BoundOp>,
    program: &[Op],
    shapes: &Shapes,
    packed: &mut PackedOperands,
    policy: NumericPolicy,
    storage: Option<Codec>,
    executes: &Executes,
) -> Vec<BoundOp> {
    packed.retain(|node, _| (node.0 as usize) < program.len());
    let (bound, held) =
        derive_activation_quantize(resolved, program, shapes, packed, policy, executes, storage);
    packed.extend(held);
    bound
}

#[cfg(all(test, feature = "cuda-driver"))]
mod tests {
    use super::*;
    use crate::cuda::{executes, target::Target};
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
        let packed = PackedOperands::new();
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
        let packed = PackedOperands::new();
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
        let packed = PackedOperands::new();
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
