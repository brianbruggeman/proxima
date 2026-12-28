#[cfg(feature = "gpu")]
use conflaguration::Validate;
use core::future::Future;
use core::ops::ControlFlow;
#[cfg(feature = "gpu")]
use omega::config::{KvPaddingPolicy, RuntimeConfig, SelectionMode};

#[cfg(feature = "cuda")]
use super::plan_class::{CudaPlanKey, same_width_class};
#[cfg(all(feature = "cuda", not(all(feature = "metal-output-placement", target_os = "macos"))))]
use super::cuda_resident_plans::{CudaPlanIdentity, CudaResidentPlans};
#[cfg(feature = "gpu")]
use super::warm_up::WarmUp;
use super::*;
#[cfg(all(feature = "cuda", feature = "interop-bgpool"))]
use crate::cuda_async::{
    CudaGpuService, CudaPlanOptions, OwnedBlock, OwnedGpuInputs, validate_cuda_plan_options,
};
use crate::rope_scaling::rope_cos_sin;
#[cfg(all(feature = "cuda", feature = "interop-bgpool"))]
use omega::device_owner::{PlanLease, PlanRegistryError};
#[cfg(all(feature = "cuda", feature = "interop-bgpool"))]
use proxima_core::ProximaError;
use proxima_core::ServingState;
use proxima_numeric::{NumericFormat, PackedRows};
#[cfg(all(
    feature = "instrument",
    feature = "gpu",
    any(test, all(feature = "metal", target_os = "macos"))
))]
use proxima_telemetry::metric::Counter;
use proxima_tensor::bind::shapes_at;

const KV_CACHE_INPUT_PREFIX: &str = "kv_cache.";

/// A verifier consumes the current token and up to two proposals.
/// Neither verification width should displace the resident prompt plan.
/// Longer batches share one slot so varying prompt lengths stay bounded.
#[cfg(all(feature = "gpu", not(feature = "cuda")))]
fn plan_class(rows: usize) -> usize {
    const CURRENT: usize = 1;
    const PAIR: usize = 2;
    const WIDE: usize = CURRENT + PAIR + 1;
    rows.clamp(CURRENT, WIDE)
}

#[cfg(all(test, feature = "gpu", not(feature = "cuda")))]
#[test]
fn paired_verification_keeps_prefill_resident() {
    let classes = [1, 2, 3, 87].map(plan_class);
    assert!(classes.windows(2).all(|pair| pair[0] < pair[1]));
    assert_eq!(plan_class(87), plan_class(usize::MAX));
}

#[cfg(feature = "gpu")]
type PlanShape<Roots, Binding> = (usize, usize, Roots, bool, Binding);

/// Compare the ordered roots in place. A multi-plan cache must supply its
/// active key so a hit never bypasses a device state transition.
#[cfg(feature = "gpu")]
pub(super) fn active_plan<'a, Binding: Ord + Copy, Entry>(
    cache: &'a mut alloc::collections::BTreeMap<PlanShape<Vec<NodeId>, Binding>, Entry>,
    active: Option<&PlanShape<Vec<NodeId>, Binding>>,
    wanted: PlanShape<&[NodeId], Binding>,
) -> Option<&'a mut Entry> {
    let matches = |key: &PlanShape<Vec<NodeId>, Binding>| {
        (key.0, key.1, key.2.as_slice(), key.3, key.4) == wanted
    };
    if let Some(key) = active {
        return matches(key).then(|| cache.get_mut(key)).flatten();
    }
    if cache.len() != 1 {
        return None;
    }
    let entry = cache.first_entry()?;
    matches(entry.key()).then(|| entry.into_mut())
}

#[cfg(all(test, feature = "gpu"))]
#[test]
fn active_plan_requires_the_current_program_and_ordered_outputs() {
    let roots = [NodeId(1), NodeId(2)];
    let key = (3, 16, roots.to_vec(), false, 7_u64);
    let mut cache = alloc::collections::BTreeMap::from([(key.clone(), 42)]);
    let wanted = (3, 16, roots.as_slice(), false, 7_u64);
    assert_eq!(active_plan(&mut cache, None, wanted).copied(), Some(42));
    let mut other = key.clone();
    other.4 += 1;
    cache.insert(other.clone(), 43);
    assert!(active_plan(&mut cache, None, wanted).is_none());
    assert!(active_plan(&mut cache, Some(&other), wanted).is_none());
    assert_eq!(active_plan(&mut cache, Some(&key), wanted).copied(), Some(42));
    let reversed = [roots[1], roots[0]];
    let mut changed = wanted;
    changed.2 = &reversed;
    assert!(active_plan(&mut cache, Some(&key), changed).is_none());
}

/// Keep short, ordered output lists inside the plan key. Budget one word per
/// scalar key field. Larger programs retain every output in an owned slice.
#[cfg(feature = "gpu")]
const INLINE_ROOTS: usize =
    core::mem::size_of::<(usize, usize, usize, bool)>() / core::mem::size_of::<NodeId>();

#[cfg(feature = "gpu")]
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum SegmentRoots {
    Inline(arrayvec::ArrayVec<NodeId, INLINE_ROOTS>),
    Wide(alloc::boxed::Box<[NodeId]>),
}

#[cfg(feature = "gpu")]
impl From<&[NodeId]> for SegmentRoots {
    fn from(roots: &[NodeId]) -> Self {
        let mut inline = arrayvec::ArrayVec::new();
        if inline.try_extend_from_slice(roots).is_ok() {
            Self::Inline(inline)
        } else {
            Self::Wide(roots.into())
        }
    }
}

#[cfg(all(test, feature = "gpu"))]
#[test]
fn segment_plan_cache_preserves_root_order_and_overflow() {
    let mut roots = [NodeId(0); INLINE_ROOTS + 1];
    let full = SegmentRoots::from(&roots[..INLINE_ROOTS]);
    assert!(matches!(full, SegmentRoots::Inline(_)));
    assert_ne!(full, SegmentRoots::from(&roots[..0]));
    let wide = SegmentRoots::from(roots.as_slice());
    assert!(matches!(wide, SegmentRoots::Wide(_)));
    roots[INLINE_ROOTS] = NodeId(1);
    assert_ne!(wide, SegmentRoots::from(roots.as_slice()));
    roots.swap(0, INLINE_ROOTS);
    let first = SegmentRoots::from(&roots[..INLINE_ROOTS]);
    roots.swap(0, 1);
    assert_ne!(first, SegmentRoots::from(&roots[..INLINE_ROOTS]));
}

/// Whether two plan keys differ at most in the KV length: same new-token count,
/// outputs, epilogue sources and program.
#[cfg(feature = "gpu")]
fn same_program_width(
    left: &(usize, usize, Vec<NodeId>, bool, u64),
    right: &(usize, usize, Vec<NodeId>, bool, u64),
) -> bool {
    left.0 == right.0 && left.2 == right.2 && left.3 == right.3 && left.4 == right.4
}

/// Resolves the configured policy against the built plan's graph and any pre-plan probe.
/// A `probed` width was already used to bind this program, so it wins over a later policy
/// read; only a width bound padded that the plan reads unfused is refused, before a pad
/// scratch can be sized from a wider program and then compared to a narrower ring plane.
#[cfg(feature = "gpu")]
fn kv_padding_decision(
    policy: KvPaddingPolicy,
    probed: Option<bool>,
    graph_pads: bool,
) -> Result<bool, ()> {
    let decided = probed.unwrap_or_else(|| policy.resolves(graph_pads));
    if decided && !graph_pads {
        Err(())
    } else {
        Ok(decided)
    }
}

/// One CUDA graph to evaluate: the program, its shape symbols, its named
/// inputs, and its requested outputs. Grouped so `evaluate_async` stays within
/// the argument limit while every caller still names each piece.
#[cfg(all(feature = "cuda", feature = "interop-bgpool"))]
pub struct CudaGraphRequest<'request> {
    pub program: &'request [Op],
    pub symbols: &'request [u64],
    pub named: &'request [(&'request str, QuantizedBlock<'request>)],
    pub outputs: &'request [NodeId],
    pub program_hash: u64,
}

#[cfg(feature = "gpu")]
pub(crate) fn validate_omega_runtime_config(config: &ServingConfig) -> Result<(), InteropError> {
    let Some(runtime) = config.omega_runtime else {
        return Ok(());
    };
    runtime
        .validate()
        .map_err(|error| InteropError::UnsupportedServingConfig(error.to_string()))?;
    let expected_engine = if config.gpu_layers == GPU_LAYERS_ALL {
        Engine::Gpu
    } else {
        Engine::Cpu
    };
    if !matches!(runtime.engine.parse::<Engine>(), Ok(engine) if engine == expected_engine)
        || runtime.numeric != config.numeric_policy
        || runtime.exact_activations != config.exact_activations
    {
        return Err(InteropError::UnsupportedServingConfig(String::from(
            "omega runtime engine/numeric/activation policy conflicts with serving configuration",
        )));
    }
    if runtime.selection.mode != SelectionMode::Configured {
        return Err(InteropError::UnsupportedServingConfig(String::from(
            "serving requires configured selection until resolved candidate identity owns cache and placement admission",
        )));
    }
    Ok(())
}

// a test names its failure with expect, as the crate's other test modules do
#[cfg(all(test, feature = "gpu"))]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod configured_runtime_tests {
    use super::*;
    use crate::generate::prompt_cache_key::CacheKey;
    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
    use omega::config::DenseMmaInputLayout;
    use proxima_numeric::DType;
    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
    use proxima_numeric::float_layout::FloatLayout;
    use proxima_telemetry::metric::Counter;
    use proxima_tensor::ScalarOp;
    use proxima_tensor::map::{self, IndexMap};

    #[test]
    fn kv_padding_decision_refuses_a_padded_width_on_an_unfused_plan() {
        assert_eq!(
            kv_padding_decision(KvPaddingPolicy::Auto, None, true),
            Ok(true)
        );
        assert_eq!(
            kv_padding_decision(KvPaddingPolicy::Auto, Some(true), false),
            Err(())
        );
        assert_eq!(
            kv_padding_decision(KvPaddingPolicy::Padded, None, true),
            Ok(true)
        );
        assert_eq!(
            kv_padding_decision(KvPaddingPolicy::Padded, None, false),
            Err(())
        );
        assert_eq!(
            kv_padding_decision(KvPaddingPolicy::Exact, Some(true), true),
            Ok(true),
            "the width was already bound padded, so the decision must keep that width"
        );
        assert_eq!(
            kv_padding_decision(KvPaddingPolicy::Exact, Some(false), false),
            Ok(false)
        );
    }

    #[test]
    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
    fn the_serving_runtime_carries_a_dense_mma_layout_only_when_omega_is_configured() {
        let runtime_config = RuntimeConfig {
            dense_mma_input_layout: DenseMmaInputLayout::explicit(FloatLayout::BF16),
            ..RuntimeConfig::default()
        };
        let configured = ServingConfig::default().with_omega_runtime(&runtime_config);

        let from_config = BackendRuntime::new(&configured).dense_mma_input_layout;
        let from_default = BackendRuntime::new(&ServingConfig::default()).dense_mma_input_layout;

        assert_eq!(
            from_config,
            Some(DenseMmaInputLayout::explicit(FloatLayout::BF16))
        );
        assert_eq!(from_default, None);
        let oracle_policy =
            DenseMmaInputLayout::explicit(FloatLayout::BF16).apply_to(configured.numeric_policy);
        assert!(
            oracle_policy.input_rounding,
            "the cpu oracle gets the grant the plan gets"
        );
        assert!(!configured.numeric_policy.input_rounding);
    }

    fn negate_program() -> Vec<Op> {
        vec![
            Op::Input {
                dtype: DType::FLOAT32,
                shape: vec![Extent::Static(2)],
                name: Some(String::from("values")),
            },
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Negate,
                operands: vec![(NodeId(0), IndexMap::Affine(map::projection(1, &[0])))],
                name: Some(String::from("negated")),
            },
        ]
    }

    fn negate_input() -> [(&'static str, QuantizedBlock<'static>); 1] {
        [("values", QuantizedBlock::Float32(&[3.0, -4.0]))]
    }

    fn evaluated_bits(runtime: &mut BackendRuntime) -> Vec<u32> {
        let evaluated = runtime
            .evaluate(
                (&negate_program(), 0),
                &[1, 1],
                &negate_input(),
                &[NodeId(1)],
                &BTreeSet::new(),
                None,
            )
            .expect("a tiny negate program evaluates");
        evaluated
            .get(NodeId(1))
            .expect("the negated output")
            .0
            .iter()
            .map(|value| value.to_bits())
            .collect()
    }

    #[test]
    fn warm_is_idempotent_and_leaves_evaluation_results_unchanged() {
        let cold = ServingConfig {
            gpu_layers: 0,
            ..ServingConfig::default()
        };
        let warmed = ServingConfig {
            gpu_layers: crate::GPU_LAYERS_ALL,
            ..ServingConfig::default()
        };
        let unwarmed_bits = evaluated_bits(&mut BackendRuntime::new(&cold));

        let driver = omega::backend::GpuDriver::for_target();
        let first = driver.map(|driver| driver.warm().is_ok());
        let second = driver.map(|driver| driver.warm().is_ok());
        let mut runtime = BackendRuntime::new(&warmed);
        let warmed_bits = evaluated_bits(&mut runtime);

        assert_eq!(
            first, second,
            "a second warm must report what the first did"
        );
        assert_eq!(
            warmed_bits, unwarmed_bits,
            "warming must not change a single output bit"
        );
        assert!(runtime.warmed(), "the first evaluation settles the warm-up");
    }

    #[test]
    fn a_new_runtime_starts_warm_up_exactly_when_it_has_a_driver_to_warm() {
        let config = ServingConfig {
            gpu_layers: crate::GPU_LAYERS_ALL,
            ..ServingConfig::default()
        };
        let mut runtime = BackendRuntime::new(&config);

        assert_eq!(
            runtime.warm_launched(),
            runtime.uses_gpu() && omega::backend::GpuDriver::for_target().is_some(),
            "a worker starts for a runtime that selected a driver, and only then"
        );
        runtime.settle_warm();
        assert!(
            runtime.warmed(),
            "settling joins the worker and leaves the runtime warm"
        );
        runtime.settle_warm();
        assert!(runtime.warmed(), "a second settle is a no-op");
    }

    #[test]
    fn configured_runtime_plans_once_and_zero_budget_refuses() {
        let runtime_config = RuntimeConfig {
            engine: String::from("cpu"),
            ..RuntimeConfig::default()
        };
        let config = ServingConfig {
            gpu_layers: 0,
            numeric_policy: runtime_config.numeric,
            exact_activations: runtime_config.exact_activations,
            omega_runtime: Some(&runtime_config),
            ..ServingConfig::default()
        };
        validate_omega_runtime_config(&config).expect("coherent runtime configuration");
        let program = negate_program();
        let mut runtime = BackendRuntime::new(&config);
        let first = runtime
            .evaluate(
                (&program, 0),
                &[1, 1],
                &negate_input(),
                &[NodeId(1)],
                &BTreeSet::new(),
                None,
            )
            .expect("configured shared evaluate");
        assert_eq!(first.get(NodeId(1)).expect("output").0, &[-3.0, 4.0]);
        let second = runtime
            .evaluate(
                (&program, 0),
                &[1, 1],
                &[("values", QuantizedBlock::Float32(&[5.0, -6.0]))],
                &[NodeId(1)],
                &BTreeSet::new(),
                None,
            )
            .expect("same cached plan new payload");
        assert_eq!(second.get(NodeId(1)).expect("output").0, &[-5.0, 6.0]);
        assert_eq!(runtime.plan_misses, 1);
        assert_eq!(runtime.plan_hits, 1);
        let mut bounded = runtime_config.clone();
        bounded.constraints.max_host_tensor_bytes = Some(0);
        let mut refused = BackendRuntime::new(&ServingConfig {
            omega_runtime: Some(&bounded),
            ..config
        });
        let error = refused
            .evaluate(
                (&program, 0),
                &[1, 1],
                &negate_input(),
                &[NodeId(1)],
                &BTreeSet::new(),
                None,
            )
            .expect_err("zero budget must reach owner and refuse");
        assert!(
            matches!(error, InteropError::Backend(_)),
            "zero host tensor budget must surface the omega refusal, got {error}"
        );
    }

    #[cfg(any(
        all(feature = "cuda", not(target_os = "macos")),
        all(feature = "metal", target_os = "macos")
    ))]
    fn gpu_runtime() -> BackendRuntime {
        BackendRuntime::new(&ServingConfig {
            gpu_layers: crate::GPU_LAYERS_ALL,
            ..ServingConfig::default()
        })
    }

    fn negate_declared(
        runtime: &mut BackendRuntime,
        program: &[Op],
        values: QuantizedBlock<'_>,
    ) -> (Evaluated, u64) {
        let declared = BTreeSet::from(["values"]);
        Counter::isolated(|| {
            let _ = omega::backend::stage_totals();
            let evaluated = runtime
                .evaluate_segment(
                    program,
                    &[1, 1],
                    &[("values", values)],
                    &[NodeId(1)],
                    &declared,
                    None,
                )
                .expect("negate segment evaluates");
            (evaluated, omega::backend::stage_totals().block_copied_bytes)
        })
    }

    fn wide_negate_program() -> Vec<Op> {
        let mut program = negate_program();
        if let Some(Op::Input { shape, .. }) = program.first_mut() {
            *shape = vec![Extent::Static(1000)];
        }
        program
    }

    fn device_runtime() -> BackendRuntime {
        BackendRuntime::new(&ServingConfig {
            gpu_layers: crate::GPU_LAYERS_ALL,
            ..ServingConfig::default()
        })
    }

    #[test]
    fn declared_resident_input_uploads_once_across_calls() {
        let program = wide_negate_program();
        let mut runtime = device_runtime();
        let values: Vec<_> = (0..1000).map(|index| index as _).collect();
        let mut copied_per_call = Vec::new();

        for call in 0..8 {
            let block = QuantizedBlock::from(values.as_slice());
            let (evaluated, copied) = negate_declared(&mut runtime, &program, block);
            copied_per_call.push(copied);
            let output = evaluated.get(NodeId(1)).expect("negated output").0;
            let follows = output
                .iter()
                .zip(&values)
                .all(|(out, input)| *out == -*input);
            assert!(follows, "call {call}");
        }

        let first_call = u64::from(runtime.uses_gpu());
        let later: u64 = copied_per_call[1..].iter().sum();
        assert!(
            copied_per_call[0] >= first_call,
            "first call: {copied_per_call:?}"
        );
        assert_eq!(later, 0, "later calls rebind: {copied_per_call:?}");
        runtime.release_call_residents(&["values"]);
    }

    #[test]
    fn released_resident_name_accepts_a_new_buffer() {
        let program = wide_negate_program();
        let mut runtime = device_runtime();
        let first: Vec<_> = (0..1000).map(|index| index as _).collect();
        let mut settled = 0;
        for _ in 0..3 {
            let block = QuantizedBlock::from(first.as_slice());
            settled = negate_declared(&mut runtime, &program, block).1;
        }
        assert_eq!(settled, 0, "resident before the release");

        runtime.release_call_residents(&["values"]);
        let second: Vec<_> = first.iter().map(|value| *value + 0.5).collect();
        let mut copied_per_call = Vec::new();
        for _ in 0..2 {
            let block = QuantizedBlock::from(second.as_slice());
            let (evaluated, copied) = negate_declared(&mut runtime, &program, block);
            copied_per_call.push(copied);
            let output = evaluated.get(NodeId(1)).expect("negated output").0;
            let follows = output
                .iter()
                .zip(&second)
                .all(|(out, input)| *out == -*input);
            assert!(follows, "output follows the new data");
        }
        let uploads_again = u64::from(runtime.uses_gpu());
        let [uploaded, rebound] = copied_per_call[..] else {
            panic!("two calls recorded")
        };
        assert!(
            uploaded >= uploads_again,
            "a new buffer uploads: {uploaded}"
        );
        assert_eq!(rebound, 0, "the new buffer stays resident: {rebound}");
        runtime.release_call_residents(&["values"]);
    }

    #[cfg(all(feature = "cuda", not(target_os = "macos")))]
    #[test]
    fn a_cuda_prefill_binds_an_empty_cached_range_not_the_bucket() {
        let runtime = gpu_runtime();

        assert!(runtime.uses_gpu());
        assert_eq!(
            crate::generate::cached_kv_extent(runtime.pads_cached_kv(0, 5), 0, 5, 32, 256),
            0
        );
    }

    #[cfg(all(feature = "cuda", not(target_os = "macos")))]
    fn elementwise_program(body: ScalarOp) -> Vec<Op> {
        vec![
            Op::Input {
                dtype: DType::FLOAT32,
                shape: vec![Extent::Static(2)],
                name: Some(String::from("values")),
            },
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body,
                operands: vec![(NodeId(0), IndexMap::Affine(map::projection(1, &[0])))],
                name: Some(String::from("result")),
            },
        ]
    }

    #[cfg(all(feature = "cuda", not(target_os = "macos")))]
    #[test]
    fn two_programs_with_equal_symbols_and_outputs_never_share_a_plan() {
        let mut runtime = gpu_runtime();
        let values = [("values", QuantizedBlock::Float32(&[3.0, -4.0]))];
        let negate_program = elementwise_program(ScalarOp::Negate);
        let identity_program = elementwise_program(ScalarOp::Identity);
        let mut evaluate = |program: &[Op]| {
            let evaluated = runtime
                .evaluate(
                    (program, crate::generate::program_hash(program)),
                    &[1, 1],
                    &values,
                    &[NodeId(1)],
                    &BTreeSet::new(),
                    None,
                )
                .expect("a two-element elementwise program evaluates");
            evaluated
                .get(NodeId(1))
                .expect("the output node")
                .0
                .to_vec()
        };

        let negated = evaluate(&negate_program);
        let identity = evaluate(&identity_program);

        assert_eq!(negated, [-3.0, 4.0]);
        assert_eq!(
            identity,
            [3.0, -4.0],
            "the second program ran the first one's plan"
        );
    }

    #[cfg(all(feature = "cuda", not(target_os = "macos")))]
    #[test]
    fn a_program_rebuilt_where_another_was_freed_gets_its_own_plan() {
        let mut runtime = gpu_runtime();
        let values = [("values", QuantizedBlock::Float32(&[3.0, -4.0]))];
        let mut run = |body| {
            let program = elementwise_program(body);
            let evaluated = runtime
                .evaluate(
                    (&program, crate::generate::program_hash(&program)),
                    &[1, 1],
                    &values,
                    &[NodeId(1)],
                    &BTreeSet::new(),
                    None,
                )
                .expect("a two-element elementwise program evaluates");
            (
                program.as_ptr() as usize,
                evaluated
                    .get(NodeId(1))
                    .expect("the output node")
                    .0
                    .to_vec(),
            )
        };

        let (first_address, negated) = run(ScalarOp::Negate);
        let (second_address, identity) = run(ScalarOp::Identity);

        assert_eq!(negated, [-3.0, 4.0]);
        assert_eq!(
            identity,
            [3.0, -4.0],
            "program rebuilt at {second_address:#x} after {first_address:#x} was freed ran the freed one's plan"
        );
    }

    #[cfg(all(feature = "cuda", not(target_os = "macos")))]
    #[test]
    fn a_cuda_plan_whose_kv_has_a_non_fused_reader_keeps_the_exact_range() {
        let mut runtime = gpu_runtime();
        runtime.kv_pad.insert((0, 1), false);

        assert!(!runtime.pads_cached_kv(0, 1));
        assert_eq!(
            crate::generate::cached_kv_extent(runtime.pads_cached_kv(0, 1), 33, 1, 32, 0),
            33
        );
    }

    #[cfg(all(feature = "cuda", not(target_os = "macos")))]
    #[test]
    fn a_cuda_plan_whose_kv_is_read_only_by_fused_attention_binds_the_bucket() {
        let mut runtime = gpu_runtime();
        runtime.kv_pad.insert((0, 1), true);

        assert!(runtime.pads_cached_kv(0, 1));
        assert!(
            !runtime.pads_cached_kv(0, 5),
            "the decision is per plan width, a width with no built plan binds exact"
        );
        assert_eq!(
            crate::generate::cached_kv_extent(runtime.pads_cached_kv(0, 1), 33, 1, 32, 0),
            64
        );
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    fn a_metal_prefill_binds_the_bucketed_cached_range_its_fused_bound_masks() {
        let runtime = gpu_runtime();

        assert!(runtime.uses_gpu());
        assert_eq!(
            crate::generate::cached_kv_extent(runtime.pads_cached_kv(0, 5), 0, 5, 32, 0),
            32
        );
    }

    #[test]
    fn configured_runtime_identity_rejects_wrong_backend_or_numeric_policy() {
        let config = RuntimeConfig {
            engine: String::from("cpu"),
            ..RuntimeConfig::default()
        };
        let wrong = ServingConfig {
            gpu_layers: -1,
            omega_runtime: Some(&config),
            ..ServingConfig::default()
        };
        assert!(
            validate_omega_runtime_config(&wrong).is_err(),
            "wrong backend or numeric identity must fail"
        );
    }

    #[test]
    fn configured_runtime_changes_cache_identity() {
        let first = RuntimeConfig {
            engine: String::from("cpu"),
            ..RuntimeConfig::default()
        };
        let mut fused = first.clone();
        fused.allow_fusion = true;
        let mut driver = first.clone();
        driver.gpu_driver = String::from("metal");
        let base = ServingConfig {
            gpu_layers: 0,
            numeric_policy: first.numeric,
            omega_runtime: Some(&first),
            ..ServingConfig::default()
        };
        let original = CacheKey::of(&base, false, RopeScaling::None, 0, 0);
        let fused_key = CacheKey::of(
            &ServingConfig {
                omega_runtime: Some(&fused),
                ..base
            },
            false,
            RopeScaling::None,
            0,
            0,
        );
        let driver_key = CacheKey::of(
            &ServingConfig {
                omega_runtime: Some(&driver),
                ..base
            },
            false,
            RopeScaling::None,
            0,
            0,
        );
        assert_ne!(original, fused_key);
        assert_ne!(original, driver_key);
        assert_eq!(
            original,
            CacheKey::of(&base, false, RopeScaling::None, 0, 0)
        );
    }
}

/// A narrow KV cache is read only by the fused `CachedAttention` kernel, which decodes it through
/// the cache's format. A plan whose attention stayed unfused reads the cache leaves as binary32,
/// so a narrow cache there yields wrong ids (measured on the 26B MoE checkpoint, binary16: divergence at token 1). Teaching
/// pointer: the question is `omega::metal::Plan::pads_kv_safely`, the same predicate that decides
/// whether a bucketed cached range may be padded.
#[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
fn refuse_narrow_cache_without_fused_reader(
    plan: &omega::metal::Plan,
    (key_codec, value_codec): (Option<Codec>, Option<Codec>),
) -> Result<(), InteropError> {
    if key_codec.is_none() && value_codec.is_none() {
        return Ok(());
    }
    if plan.pads_kv_safely(|name| name.starts_with("kv_cache.")) {
        return Ok(());
    }
    Err(InteropError::UnsupportedServingConfig(alloc::format!(
        "kv cache key codec {key_codec:?} value codec {value_codec:?}: this plan has attention \
that did not fuse into cached attention, and only the fused kernel reads a narrow cache; \
use a binary32 cache for this model"
    )))
}

// a test names its failure with expect, as the crate's other test modules do
#[cfg(all(test, feature = "metal-output-placement", target_os = "macos"))]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod narrow_cache_refusal_tests {
    use super::*;
    use omega::plan_named_with_placed_inputs;
    use proxima_numeric::DType;
    use proxima_tensor::ScalarOp;
    use proxima_tensor::map::{self, IndexMap};

    fn unfused_reader_plan() -> omega::metal::Plan {
        let program = vec![
            Op::Input {
                dtype: DType::FLOAT32,
                shape: vec![Extent::Static(8)],
                name: Some(String::from("kv_cache.3.k_even")),
            },
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Negate,
                operands: vec![(NodeId(0), IndexMap::Affine(map::projection(1, &[0])))],
                name: Some(String::from("read_as_binary32")),
            },
        ];
        plan_named_with_placed_inputs(
            &program,
            &[],
            &[],
            &[NodeId(1)],
            proxima_numeric::NumericPolicy::bit_exact(),
            &[NodeId(0)],
            true,
        )
        .expect("a two-op program plans")
    }

    #[test]
    fn a_binary32_cache_needs_no_fused_reader() {
        let plan = unfused_reader_plan();

        refuse_narrow_cache_without_fused_reader(&plan, (None, None))
            .expect("binary32 reads anywhere");
    }

    #[test]
    fn a_narrow_cache_read_by_an_unfused_op_is_refused_naming_both_codecs() {
        let plan = unfused_reader_plan();
        let half = Some(NumericFormat::Float16);

        let refusal = refuse_narrow_cache_without_fused_reader(&plan, (half, half))
            .expect_err("an unfused reader would read the half bytes as binary32");

        let message = refusal.to_string();
        assert!(message.contains("did not fuse"), "{message}");
        assert!(message.contains("Float16"), "{message}");
    }
}

/// Bytes of `elements` rows in the element type an [`Evaluated`] hands back, taken from a witness
/// slice so a placed output is sized by the same type the host path would have read.
#[cfg(all(
    feature = "std",
    feature = "proxima-autograd",
    feature = "metal-output-placement",
    target_os = "macos"
))]
fn row_bytes<Element>(elements: usize, _witness: &[Element]) -> usize {
    elements * core::mem::size_of::<Element>()
}

/// Whether the configured omega runtime caps host or device buffers, which caller-owned
/// placement buffers escape; placement is refused under a ceiling.
#[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
fn has_resource_ceilings(config: Option<&RuntimeConfig>) -> bool {
    config.is_some_and(|config| {
        config.constraints.max_host_tensor_bytes.is_some()
            || config.constraints.max_device_buffer_bytes.is_some()
            || config.constraints.max_single_device_buffer_bytes.is_some()
    })
}

#[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
fn reject_bounded_placed_execution(
    config: Option<&RuntimeConfig>,
    input_placements: &[(NodeId, &PlacedBuffer, usize)],
    output_placements: &[(NodeId, &PlacedBuffer, usize)],
) -> Result<(), InteropError> {
    if has_resource_ceilings(config)
        && (!input_placements.is_empty() || !output_placements.is_empty())
    {
        return Err(InteropError::UnsupportedServingConfig(String::from(
            "configured omega resource ceilings cannot account for caller-owned placement buffers",
        )));
    }
    Ok(())
}

#[cfg(feature = "gpu")]
fn plan_with_omega_config(
    config: &RuntimeConfig,
    inputs: omega::backend::PlanInputs<'_>,
    submission: omega::backend::Submission,
) -> Result<omega::backend::Plan, InteropError> {
    let (plan, candidates) =
        omega::backend::plan_named_with_config_submitted(config, inputs, submission)?;
    debug!(candidates = ?candidates, "configured plan built through shared omega lowering");
    Ok(plan)
}
/// Keep the same lowering policy on whole programs, segments and placed plans.
#[cfg(feature = "gpu")]
fn submission_for(
    projection_tuning: omega::backend::ProjectionTuning,
    #[cfg(all(feature = "metal", target_os = "macos"))]
    dispatch_type: omega::metal::DispatchType,
    command_buffer_chunks: u32,
    symbols: &[u64],
) -> omega::backend::Submission {
    omega::backend::Submission {
        projection_tuning,
        #[cfg(all(feature = "metal", target_os = "macos"))]
        dispatch_type,
        command_buffer_chunks,
        decode_shaped: symbols.get(usize::from(crate::lowering::symbols::NEW_COUNT)) == Some(&1),
        #[cfg(all(feature = "metal", target_os = "macos", feature = "metal-attn-variants"))]
        attention_variant: None,
    }
}

#[cfg(all(test, feature = "gpu"))]
#[test]
fn projection_tuning_survives_each_submission_shape() {
    let tuning = omega::backend::ProjectionTuning {
        split: core::num::NonZeroU64::new(2),
        lane_bytes: core::num::NonZeroUsize::new(4),
        literal_decode: true,
    };
    for count in [0, 1, 2, 3, 4, 128] {
        let symbols = crate::lowering::symbols::reserved(count, 128);
        let submission = submission_for(
            tuning,
            #[cfg(all(feature = "metal", target_os = "macos"))]
            omega::metal::DispatchType::Concurrent,
            16,
            &symbols,
        );
        assert_eq!(submission.projection_tuning, tuning);
        assert_eq!(submission.command_buffer_chunks, 16);
        assert_eq!(submission.decode_shaped, count == 1);
    }
}

/// Names the attention variant a multi-row plan lowers under; a decode step keeps the default schedule.
#[cfg(all(
    feature = "metal",
    feature = "metal-attn-variants",
    target_os = "macos"
))]
fn with_attention_variant(
    submission: omega::backend::Submission,
    variant: Option<omega::AttentionVariant>,
    symbols: &[u64],
) -> omega::backend::Submission {
    let multi_row = symbols.first().is_some_and(|query_rows| *query_rows > 1);
    omega::backend::Submission {
        attention_variant: variant.filter(|_| multi_row),
        ..submission
    }
}

#[cfg(all(feature = "cuda", feature = "interop-bgpool"))]
fn resident_source_identity(block: QuantizedBlock<'_>) -> (usize, usize) {
    match block {
        QuantizedBlock::Float32(values) => {
            (values.as_ptr() as usize, core::mem::size_of_val(values))
        }
        QuantizedBlock::Int32(values) => (values.as_ptr() as usize, core::mem::size_of_val(values)),
        QuantizedBlock::Packed { bytes, .. } => (bytes.as_ptr() as usize, bytes.len()),
        // the owned copy of a strided block is its gathered runs, so the
        // identity carries that length, not the span over the mapping
        QuantizedBlock::PackedStrided { bytes, .. } => (
            bytes.as_ptr() as usize,
            block.packed_len().unwrap_or(bytes.len()),
        ),
    }
}

#[cfg(all(feature = "cuda", feature = "interop-bgpool"))]
fn gathered_runs_match<'run>(cached: &[u8], runs: impl Iterator<Item = &'run [u8]>) -> bool {
    let mut rest = cached;
    for run in runs {
        let Some((head, tail)) = rest.split_at_checked(run.len()) else {
            return false;
        };
        if head != run {
            return false;
        }
        rest = tail;
    }
    rest.is_empty()
}

#[cfg(all(feature = "cuda", feature = "interop-bgpool"))]
fn resident_payload_matches(owned: &OwnedBlock, source: QuantizedBlock<'_>) -> bool {
    match (owned, source) {
        (OwnedBlock::Float32(cached), QuantizedBlock::Float32(values)) => {
            cached.len() == values.len()
                && cached
                    .iter()
                    .zip(values)
                    .all(|(left, right)| left.to_bits() == right.to_bits())
        }
        (OwnedBlock::Int32(cached), QuantizedBlock::Int32(values)) => cached.as_ref() == values,
        (
            OwnedBlock::Packed {
                codec: cached_codec,
                bytes: cached,
            },
            QuantizedBlock::Packed { codec, bytes },
        ) => **cached_codec == codec && cached.as_ref() == bytes,
        (
            OwnedBlock::Packed {
                codec: cached_codec,
                bytes: cached,
            },
            QuantizedBlock::PackedStrided { codec, .. },
        ) => {
            **cached_codec == codec
                && source
                    .packed_runs()
                    .is_some_and(|runs| gathered_runs_match(cached, runs))
        }
        _ => false,
    }
}

/// GAP.md's own residual: the `resolve_cached_plan` `BTreeMap` lookup runs
/// between `evaluate_started` (`decode.rs:4878`) and `step_encode_start`
/// (`omega/src/metal/placements_execute_named.rs:762`), a span no printed
/// field covered. Owned here (the plan cache), not folded into
/// `omega::metal::MetalStageTotals` (Metal dispatch, a different crate's
/// concern) -- read by [`crate::generate::load_model::emit_token_breakdown_metal`]
/// as an explicit parameter instead.
///
/// Gated to exactly the union of its users: the writer is
/// `resolve_cached_plan` (`#[cfg(any(test, all(feature = "metal", target_os =
/// "macos")))]`, inside the `#[cfg(feature = "gpu")] impl BackendRuntime`,
/// with an `instrument` block), and the only readers are the
/// `emit_token_breakdown_metal` call sites in `decode.rs`
/// (`instrument` + `metal` + macos), a subset of the writer's cfg. A
/// non-macOS `metal` build compiles neither, so the statics must not exist
/// there or `-D dead-code` fires. `RESOLVE_PLAN_CALLS` has no reader at all
/// (it is only added to), so it is compiled when the writer is.
#[cfg(all(
    feature = "instrument",
    feature = "gpu",
    any(test, all(feature = "metal", target_os = "macos"))
))]
pub(super) static RESOLVE_PLAN_CALLS: Counter =
    Counter::new("proxima_model_interop.residency.resolve_plan_calls");
#[cfg(all(
    feature = "instrument",
    feature = "gpu",
    any(test, all(feature = "metal", target_os = "macos"))
))]
pub(super) static RESOLVE_PLAN_TICKS: Counter =
    Counter::new("proxima_model_interop.residency.resolve_plan_ticks");

type LayerVisitor<'a> = dyn FnMut(usize, &[HostElement]) -> Result<(), InteropError> + Send + 'a;

pub enum NodeValuesSink<'sink> {
    Layers {
        layers: &'sink [usize],
        select: fn(&proxima_tensor::spec::MoeLayerDiagnostics) -> NodeId,
        nodes: &'sink mut [NodeId],
        visit: &'sink mut LayerVisitor<'sink>,
    },
    Discard,
    Collect {
        nodes: &'sink [NodeId],
        steps: &'sink mut Vec<Vec<Vec<f32>>>,
    },
}

#[derive(Debug, PartialEq)]
pub(super) struct NonFiniteNodeValue {
    pub(super) node: NodeId,
    pub(super) index: usize,
    pub(super) value: f32,
    pub(super) shape: Vec<u64>,
}

pub(super) fn first_nonfinite_node_value(
    evaluated: &Evaluated,
    nodes: &[NodeId],
) -> Option<NonFiniteNodeValue> {
    nodes.iter().find_map(|node| {
        let (values, shape) = evaluated.get(*node)?;
        values
            .iter()
            .enumerate()
            .find(|(_, value)| !value.is_finite())
            .map(|(index, value)| NonFiniteNodeValue {
                node: *node,
                index,
                value: *value,
                shape: shape.to_vec(),
            })
    })
}

impl NodeValuesSink<'_> {
    pub fn nodes(&self) -> &[NodeId] {
        match self {
            Self::Discard => &[],
            Self::Layers { nodes, .. } => nodes,
            Self::Collect { nodes, .. } => nodes,
        }
    }

    pub fn observe(&mut self, evaluated: &Evaluated) -> Result<(), InteropError> {
        if let Self::Layers { layers, nodes, visit, .. } = self {
            for (&layer, &node) in layers.iter().zip(nodes.iter()) {
                let (data, _) = evaluated.get(node)
                    .ok_or(InteropError::MissingEvaluatedNode { node })?;
                visit(layer, data)?;
            }
            return Ok(());
        }
        let Self::Collect { nodes, steps } = self else {
            return Ok(());
        };
        let mut values = Vec::with_capacity(nodes.len());
        for &node in *nodes {
            let (data, _) = evaluated
                .get(node)
                .ok_or(InteropError::MissingEvaluatedNode { node })?;
            values.push(data.to_vec());
        }
        steps.push(values);
        Ok(())
    }
}

impl LogitsSink<'_> {
    /// `barriers_step` is this step's own `MetalStageTotals::barriers_emitted`
    /// (already read once, snapshot-and-reset, by the caller's `metal_stage`
    /// local) -- callers outside `feature = "instrument", feature = "gpu",
    /// target_os = "macos"` pass `0`, matching every run where the counter
    /// itself never exists.
    pub(super) fn observe(&mut self, logits: &[f32], _barriers_step: u64) {
        match self {
            Self::Discard => {}
            Self::Collect(buffer) => buffer.push(logits.to_vec()),
            Self::Last(buffer) => {
                buffer.clear();
                buffer.extend_from_slice(logits);
            }
            #[cfg(all(test, feature = "metal", feature = "std", unix))]
            Self::SumBarriers(total) => **total += _barriers_step,
        }
    }
}

/// Bytes a host slice occupies, read off the container itself.
#[cfg(feature = "instrument")]
pub(super) fn packed_rows_bytes(rows: &PackedRows) -> u64 {
    rows.as_bytes().len() as u64
}

#[cfg(feature = "instrument")]
pub(super) fn host_slice_bytes<T>(slice: &[T]) -> u64 {
    core::mem::size_of_val(slice) as u64
}

/// The formats the host KV rows are stored in: the serving config's `kv_cache_key_quant` for
/// every K plane and `kv_cache_value_quant` for V.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct KvFormats {
    pub(super) key: NumericFormat,
    pub(super) value: NumericFormat,
}

impl KvFormats {
    /// The pair the serving config's `-ctk`/`-ctv` name.
    pub(super) fn of(config: &ServingConfig) -> Self {
        Self {
            key: config.kv_cache_key_quant,
            value: config.kv_cache_value_quant,
        }
    }
}

/// A run decoded to binary32 for an assertion to read.
#[cfg(test)]
pub(super) fn wide(rows: &PackedRows) -> Vec<f32> {
    let mut values = Vec::new();
    rows.decode_all(&mut values).expect("a held run decodes");
    values
}

#[cfg(test)]
impl KvFormats {
    pub(super) fn binary32() -> Self {
        Self {
            key: NumericFormat::Float32,
            value: NumericFormat::Float32,
        }
    }
}

/// This call's growable per-layer key/value cache: each plane is the packed bytes of its
/// configured format ([`PackedRows`]), encoded at the write; a reader decodes the rows it needs
/// into scratch it owns.
#[derive(Clone)]
pub(super) struct LayerCache {
    pub(super) k_even: PackedRows,
    pub(super) k_odd: PackedRows,
    pub(super) v: PackedRows,
    /// `Some` for a sliding-window layer whose rows live in a ring
    /// ([`LayerCache::ring`]); `None` for a layer that stores every position.
    pub(super) ring: Option<KvRing>,
    /// Rows below this are sealed; a ring layer never seals, and it stays
    /// `0` until a seal call raises it.
    pub(super) sealed_end: usize,
    /// Rows per block the last seal call used; `0` before the first.
    pub(super) block_tokens: usize,
    /// One record per sealed block in block order, written by the caller's
    /// summarizer; empty when none ran.
    pub(super) block_summaries: Vec<Vec<f32>>,
}

#[cfg(test)]
impl LayerCache {
    pub(super) fn test_new() -> Self {
        Self::new(&KvFormats::binary32()).expect("binary32 has a codec")
    }

    pub(super) fn test_ring(ring: KvRing, positions_needed: usize) -> Self {
        Self::ring(&KvFormats::binary32(), ring, positions_needed).expect("binary32 has a codec")
    }
}

impl LayerCache {
    /// # Errors
    /// [`InteropError::Numeric`] when a format has no codec that encodes.
    pub(super) fn new(formats: &KvFormats) -> Result<Self, InteropError> {
        Ok(Self {
            k_even: PackedRows::new(&formats.key)?,
            k_odd: PackedRows::new(&formats.key)?,
            v: PackedRows::new(&formats.value)?,
            ring: None,
            sealed_end: 0,
            block_tokens: 0,
            block_summaries: Vec::new(),
        })
    }

    /// Raises the sealed end to what `kv_decision::sealed_blocks` allows and returns the newly sealed block range.
    pub(super) fn seal(
        &mut self,
        even_odd_row: usize,
        block_tokens: usize,
        horizon_rows: usize,
    ) -> core::ops::Range<usize> {
        // ring slots are overwritten in place, so a ring row is never immutable; rings restore through checkpoints
        if self.ring_geometry().is_some() || even_odd_row == 0 {
            return 0..0;
        }
        if self.block_tokens != block_tokens {
            self.sealed_end = 0;
            self.block_tokens = block_tokens;
            self.block_summaries.clear();
        }
        let rows = self.k_even.elements() / even_odd_row;
        let blocks = proxima_core::kv_decision::sealed_blocks(
            self.sealed_end,
            rows,
            block_tokens,
            horizon_rows,
        );
        self.sealed_end = self.sealed_end.max(blocks.end * block_tokens);
        blocks
    }

    /// # Errors
    /// [`InteropError::Numeric`] when a row is not whole blocks of its format.
    pub(super) fn append(
        &mut self,
        even: &[f32],
        odd: &[f32],
        value: &[f32],
    ) -> Result<(), InteropError> {
        self.k_even.extend(even)?;
        self.k_odd.extend(odd)?;
        self.v.extend(value)?;
        Ok(())
    }

    /// [`Self::append`]'s inverse for speculative decode's KV-rewind: a
    /// verify forward writes K/V for every drafted position, but
    /// [`proxima_tokenizer::draft::speculative_accept_greedy`] only commits
    /// a prefix of them. `keep_positions` is the committed length in
    /// POSITIONS (this layer's `cached_len` after the rewind, not before
    /// this step's append) -- `even_odd_row`/`v_row` are the same per-
    /// position row widths [`KvPadShape`] already carries, so this call
    /// mirrors `append`'s own row-based growth exactly, just shrinking
    /// instead of extending. A no-op when `keep_positions` is not shorter
    /// than what is already cached (nothing to rewind), and for a ring layer:
    /// its rows are addressed by absolute position, rewinding is `cached_len`
    /// going back, and the ring's slack keeps every row the window needs.
    ///
    /// Called from [`super::decode::LoadedModel::run_decode_loop_observed_seeded`]'s
    /// speculative-decode verify branch: a forward over
    /// `[current, draft...]` appends `new_count` positions' worth of K/V,
    /// and this rewinds every layer back to the `verified.accepted + 1`
    /// that survived.
    ///
    /// The whole-state rewinds (prompt cache lookup, ring checkpoint restore,
    /// chunk shift) discard rows they rebuild, so they lower the sealed end
    /// with the rows.
    pub(super) fn truncate(
        &mut self,
        keep_positions: usize,
        even_odd_row: usize,
        v_row: usize,
    ) -> Result<(), InteropError> {
        if self.ring.is_some() {
            return Ok(());
        }
        self.k_even.truncate(keep_positions * even_odd_row)?;
        self.k_odd.truncate(keep_positions * even_odd_row)?;
        self.v.truncate(keep_positions * v_row)?;
        self.sealed_end = self.sealed_end.min(keep_positions);
        if self.block_tokens > 0 {
            self.sealed_end -= self.sealed_end % self.block_tokens;
            self.block_summaries
                .truncate(self.sealed_end / self.block_tokens);
        }
        Ok(())
    }

    /// Brings the per-block records up to the sealed blocks, one `summarize` call per block that has none.
    pub(super) fn summarize_sealed(
        &mut self,
        even_odd_row: usize,
        v_row: usize,
        summarize: BlockSummarizer,
    ) -> Result<(), InteropError> {
        if self.ring_geometry().is_some() || self.block_tokens == 0 {
            return Ok(());
        }
        let (mut even, mut odd, mut value) = (Vec::new(), Vec::new(), Vec::new());
        let sealed_blocks = self.sealed_end / self.block_tokens;
        self.block_summaries.truncate(sealed_blocks);
        for block in self.block_summaries.len()..sealed_blocks {
            let k_rows = self.block_tokens * even_odd_row;
            let v_rows = self.block_tokens * v_row;
            even.resize(k_rows, 0.0);
            odd.resize(k_rows, 0.0);
            value.resize(v_rows, 0.0);
            self.k_even.decode_range(block * k_rows, &mut even)?;
            self.k_odd.decode_range(block * k_rows, &mut odd)?;
            self.v.decode_range(block * v_rows, &mut value)?;
            let record = summarize(&even, &odd, &value, even_odd_row);
            self.block_summaries.push(record);
        }
        Ok(())
    }

    /// The in-flight rewind: refuses to cut into sealed rows; the whole-state rewinds call `truncate` directly.
    pub(super) fn try_truncate(
        &mut self,
        keep_positions: usize,
        even_odd_row: usize,
        v_row: usize,
    ) -> Result<(), InteropError> {
        if keep_positions < self.sealed_end {
            return Err(InteropError::RewindIntoSealed {
                keep_positions,
                sealed_end: self.sealed_end,
            });
        }
        self.truncate(keep_positions, even_odd_row, v_row)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod layer_cache_truncate_tests {
    use super::LayerCache;

    /// The KV-rewind shape a speculative-decode verify step needs: a
    /// forward over `[current, draft_1, draft_2, draft_3]` (4 positions)
    /// appends 4 positions' worth of K/V, but only 2 drafts were accepted
    /// (plus the bonus token already sampled from position 2's own row,
    /// which needs no K/V of its own yet) -- rewinding to `keep_positions =
    /// 2` must land exactly where two real `append` calls would have.
    #[test]
    fn truncate_after_partial_accept_matches_incrementally_appended_prefix() {
        let even_odd_row = 3;
        let v_row = 2;
        let positions: [(Vec<f32>, Vec<f32>, Vec<f32>); 4] = [
            (vec![1.0, 1.1, 1.2], vec![1.3, 1.4, 1.5], vec![1.6, 1.7]),
            (vec![2.0, 2.1, 2.2], vec![2.3, 2.4, 2.5], vec![2.6, 2.7]),
            (vec![3.0, 3.1, 3.2], vec![3.3, 3.4, 3.5], vec![3.6, 3.7]),
            (vec![4.0, 4.1, 4.2], vec![4.3, 4.4, 4.5], vec![4.6, 4.7]),
        ];

        let mut incremental = LayerCache::test_new();
        for (even, odd, value) in positions.iter().take(2) {
            incremental.append(even, odd, value).expect("kv rows store");
        }

        let mut speculative = LayerCache::test_new();
        let even_batch: Vec<f32> = positions
            .iter()
            .flat_map(|(even, _, _)| even.clone())
            .collect();
        let odd_batch: Vec<f32> = positions
            .iter()
            .flat_map(|(_, odd, _)| odd.clone())
            .collect();
        let value_batch: Vec<f32> = positions
            .iter()
            .flat_map(|(_, _, value)| value.clone())
            .collect();
        speculative
            .append(&even_batch, &odd_batch, &value_batch)
            .expect("kv rows store");
        speculative
            .truncate(2, even_odd_row, v_row)
            .expect("kv rows store");

        assert_eq!(speculative.k_even, incremental.k_even);
        assert_eq!(speculative.k_odd, incremental.k_odd);
        assert_eq!(speculative.v, incremental.v);
    }

    /// Every draft accepted (`keep_positions == positions already written`):
    /// truncate is a no-op, the common case when the draft is fully right.
    #[test]
    fn truncate_at_full_length_is_a_no_op() {
        let mut cache = LayerCache::test_new();
        cache
            .append(&[1.0, 2.0], &[3.0, 4.0], &[5.0])
            .expect("kv rows store");
        let before = cache.clone();

        cache.truncate(1, 2, 1).expect("kv rows store");

        assert_eq!(cache.k_even, before.k_even);
        assert_eq!(cache.k_odd, before.k_odd);
        assert_eq!(cache.v, before.v);
    }

    /// Zero accepted (`keep_positions == 0`, the first draft token itself
    /// disagreed): rewinds all the way back to empty.
    #[test]
    fn truncate_to_zero_positions_empties_every_leaf() {
        let mut cache = LayerCache::test_new();
        cache
            .append(&[1.0, 2.0], &[3.0, 4.0], &[5.0, 6.0])
            .expect("kv rows store");

        cache.truncate(0, 2, 2).expect("kv rows store");

        assert!(cache.k_even.is_empty());
        assert!(cache.k_odd.is_empty());
        assert!(cache.v.is_empty());
    }
}

/// Folds one sealed block's rows into the record kept for that block: the K even plane rows, the K odd plane rows and
/// the V rows, each row-major. K rows are `even_odd_row` wide; V rows are `value.len() / (k_even.len() / even_odd_row)`
/// wide. [`LayerCache::summarize_sealed`] calls it once per newly sealed block of a full-attention layer.
pub type BlockSummarizer =
    fn(k_even: &[f32], k_odd: &[f32], value: &[f32], even_odd_row: usize) -> Vec<f32>;

/// Raises each attention layer's sealed end to what `kv_decision::sealed_blocks` allows for the rows it holds, then
/// brings its per-block records up to the sealed blocks when a summarizer is given.
pub(super) fn seal_attention_layers(
    layer_caches: &mut [LayerCacheState],
    widths: &[LayerPadRowWidths],
    block_tokens: usize,
    horizon_rows: usize,
    summarize: Option<BlockSummarizer>,
) -> Result<(), InteropError> {
    for (state, width) in layer_caches.iter_mut().zip(widths) {
        let (
            LayerCacheState::Attention(cache),
            LayerPadRowWidths::Attention {
                even_odd_row,
                v_row,
            },
        ) = (state, width)
        else {
            continue;
        };
        cache.seal(*even_odd_row, block_tokens, horizon_rows);
        if let Some(summarizer) = summarize {
            cache.summarize_sealed(*even_odd_row, *v_row, summarizer)?;
        }
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod layer_cache_sealing_tests {
    use super::wide;
    use super::{
        BlockSummarizer, LayerCache, LayerCacheState, LayerPadRowWidths, seal_attention_layers,
    };
    use crate::error::InteropError;
    use crate::generate::kv_ring::KvRing;
    use crate::generate::kv_seal_tests::key_minmax;
    use proptest::collection::vec;
    use proptest::prelude::*;
    use proptest::test_runner::{Config, TestRunner};

    fn widths_for(layers: &[LayerCacheState]) -> Vec<LayerPadRowWidths> {
        layers
            .iter()
            .map(|state| match state {
                LayerCacheState::Attention(_) => LayerPadRowWidths::Attention {
                    even_odd_row: 2,
                    v_row: 1,
                },
                _ => LayerPadRowWidths::SharedFromLayer,
            })
            .collect()
    }

    fn attention(layers: &mut [LayerCacheState], index: usize) -> &mut LayerCache {
        match &mut layers[index] {
            LayerCacheState::Attention(cache) => cache,
            _ => panic!("layer {index} is not an attention layer"),
        }
    }

    fn seal(
        layers: &mut [LayerCacheState],
        block_tokens: usize,
        horizon_rows: usize,
        summarize: Option<BlockSummarizer>,
    ) {
        let widths = widths_for(layers);
        seal_attention_layers(layers, &widths, block_tokens, horizon_rows, summarize)
            .expect("kv rows store");
    }

    fn value_sum(_k_even: &[f32], _k_odd: &[f32], value: &[f32], _even_odd_row: usize) -> Vec<f32> {
        vec![value.iter().sum()]
    }

    fn ring_of_eight_rows() -> LayerCache {
        let mut cache = LayerCache::test_ring(KvRing::new(4, 0, 2, 1, 0), 8);
        for position in 0..8 {
            let (even, odd, value) = row_at(position);
            cache
                .append_at(position, &even, &odd, &value)
                .expect("kv rows store");
        }
        cache
    }

    fn row_at(position: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let at = position as f32;
        (vec![at, at + 0.5], vec![-at, -at - 0.5], vec![10.0 * at])
    }

    fn cache_with_rows(rows: usize) -> LayerCache {
        let mut cache = LayerCache::test_new();
        for position in 0..rows {
            let (even, odd, value) = row_at(position);
            cache.append(&even, &odd, &value).expect("kv rows store");
        }
        cache
    }

    #[test]
    fn seal_returns_the_newly_sealed_block_range() {
        let mut cache = cache_with_rows(5);
        assert_eq!(cache.seal(2, 4, 1), 0..1);
        assert_eq!(cache.sealed_end, 4);
        for position in 5..10 {
            let (even, odd, value) = row_at(position);
            cache.append(&even, &odd, &value).expect("kv rows store");
        }
        assert_eq!(cache.seal(2, 4, 1), 1..2);
        assert_eq!(cache.sealed_end, 8);
        assert_eq!(cache.seal(2, 4, 1), 2..2);
    }

    #[test]
    fn a_new_block_size_re_seals_from_scratch() {
        let mut cache = cache_with_rows(9);
        assert_eq!(cache.seal(2, 4, 1), 0..2);
        assert_eq!(cache.sealed_end, 8);
        assert_eq!(cache.block_tokens, 4);
        assert_eq!(cache.seal(2, 2, 1), 0..4);
        assert_eq!(cache.sealed_end, 8);
        assert_eq!(cache.block_tokens, 2);
        assert_eq!(cache.seal(2, 2, 1), 4..4);
    }

    #[test]
    fn seal_returns_an_empty_range_for_a_ring_layer_and_a_partial_block() {
        assert_eq!(ring_of_eight_rows().seal(2, 4, 0), 0..0);
        assert_eq!(cache_with_rows(3).seal(2, 4, 0), 0..0);
        assert_eq!(cache_with_rows(8).seal(0, 4, 0), 0..0);
    }

    #[test]
    fn seal_full_block_inside_horizon_not_sealed() {
        let mut layers = vec![LayerCacheState::Attention(cache_with_rows(4))];

        seal(&mut layers, 4, 1, None);

        assert_eq!(attention(&mut layers, 0).sealed_end, 0);
    }

    #[test]
    fn seal_partial_block_never_sealed() {
        let mut layers = vec![LayerCacheState::Attention(cache_with_rows(3))];

        seal(&mut layers, 4, 0, None);

        assert_eq!(attention(&mut layers, 0).sealed_end, 0);
    }

    #[test]
    fn seal_bytes_unchanged_after_later_appends() {
        let mut layers = vec![LayerCacheState::Attention(cache_with_rows(5))];
        seal(&mut layers, 4, 1, None);
        let cache = attention(&mut layers, 0);
        assert_eq!(cache.sealed_end, 4);
        let (even, odd, value) = (
            wide(&cache.k_even)[..8].to_vec(),
            wide(&cache.k_odd)[..8].to_vec(),
            wide(&cache.v)[..4].to_vec(),
        );

        for position in 5..10 {
            let (row_even, row_odd, row_value) = row_at(position);
            attention(&mut layers, 0)
                .append(&row_even, &row_odd, &row_value)
                .expect("kv rows store");
        }
        seal(&mut layers, 4, 1, None);

        let cache = attention(&mut layers, 0);
        assert_eq!(cache.sealed_end, 8);
        let bits = |values: &[f32]| {
            values
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<u32>>()
        };
        assert_eq!(bits(&wide(&cache.k_even)[..8]), bits(&even));
        assert_eq!(bits(&wide(&cache.k_odd)[..8]), bits(&odd));
        assert_eq!(bits(&wide(&cache.v)[..4]), bits(&value));
    }

    #[test]
    fn ring_layer_never_reports_sealed_rows() {
        let mut layers = vec![LayerCacheState::Attention(ring_of_eight_rows())];

        seal(&mut layers, 4, 0, None);

        assert_eq!(attention(&mut layers, 0).sealed_end, 0);
    }

    #[test]
    fn decode_commit_seals_attention_layers_only() {
        let mut layers = vec![
            LayerCacheState::Attention(cache_with_rows(8)),
            LayerCacheState::Attention(ring_of_eight_rows()),
            LayerCacheState::SharedFromLayer,
        ];

        seal(&mut layers, 4, 0, None);

        assert_eq!(attention(&mut layers, 0).sealed_end, 8);
        assert_eq!(attention(&mut layers, 1).sealed_end, 0);
    }

    #[test]
    fn a_whole_state_rewind_lowers_the_sealed_end_with_the_rows() {
        let mut cache = cache_with_rows(6);
        cache.sealed_end = 4;

        cache.truncate(2, 2, 1).expect("kv rows store");

        assert_eq!(cache.k_even.elements(), 4);
        assert_eq!(cache.sealed_end, 2);

        cache.truncate(5, 2, 1).expect("kv rows store");

        assert_eq!(cache.k_even.elements(), 4);
        assert_eq!(cache.sealed_end, 2);
    }

    #[test]
    fn a_whole_state_rewind_keeps_only_whole_sealed_blocks_and_their_records() {
        let mut cache = cache_with_rows(9);
        cache.seal(2, 4, 1);
        assert_eq!(cache.sealed_end, 8);
        cache.block_summaries = vec![vec![60.0f32], vec![220.0f32]];

        cache.truncate(5, 2, 1).expect("kv rows store");

        assert_eq!(cache.sealed_end, 4);
        assert_eq!(cache.block_summaries, vec![vec![60.0f32]]);
    }

    #[test]
    fn commit_summarizes_sealed_blocks_only_when_a_summarizer_is_given() {
        let mut layers = vec![LayerCacheState::Attention(cache_with_rows(8))];
        let mut plain = layers.clone();

        seal(&mut layers, 4, 0, Some(value_sum));
        seal(&mut plain, 4, 0, None);

        assert_eq!(
            attention(&mut layers, 0).block_summaries,
            vec![vec![60.0f32], vec![220.0f32]]
        );
        assert!(attention(&mut plain, 0).block_summaries.is_empty());
        assert_eq!(attention(&mut plain, 0).sealed_end, 8);
    }

    #[test]
    fn a_summarizer_that_arrives_late_catches_up_and_is_idempotent() {
        let mut layers = vec![LayerCacheState::Attention(cache_with_rows(9))];

        seal(&mut layers, 4, 1, None);
        assert_eq!(attention(&mut layers, 0).sealed_end, 8);
        assert!(attention(&mut layers, 0).block_summaries.is_empty());
        seal(&mut layers, 4, 1, Some(value_sum));
        assert_eq!(
            attention(&mut layers, 0).block_summaries,
            vec![vec![60.0f32], vec![220.0f32]]
        );
        seal(&mut layers, 4, 1, Some(value_sum));

        assert_eq!(
            attention(&mut layers, 0).block_summaries,
            vec![vec![60.0f32], vec![220.0f32]]
        );
    }

    #[test]
    fn summarize_sealed_fills_missing_blocks_and_is_idempotent() {
        let mut cache = cache_with_rows(9);
        cache.seal(2, 4, 1);

        cache
            .summarize_sealed(2, 1, value_sum)
            .expect("kv rows store");
        assert_eq!(cache.block_summaries, vec![vec![60.0f32], vec![220.0f32]]);
        cache
            .summarize_sealed(2, 1, value_sum)
            .expect("kv rows store");
        assert_eq!(cache.block_summaries, vec![vec![60.0f32], vec![220.0f32]]);

        cache.truncate(5, 2, 1).expect("kv rows store");
        cache
            .summarize_sealed(2, 1, value_sum)
            .expect("kv rows store");
        assert_eq!(cache.block_summaries, vec![vec![60.0f32]]);
    }

    #[test]
    fn a_new_block_size_drops_the_records() {
        let mut cache = cache_with_rows(9);
        cache.seal(2, 4, 1);
        cache.block_summaries = vec![vec![60.0f32], vec![220.0f32]];

        cache.seal(2, 2, 1);

        assert!(cache.block_summaries.is_empty());
        assert_eq!(cache.sealed_end, 8);
    }

    #[test]
    fn rewind_into_sealed_rows_is_refused() {
        let mut cache = cache_with_rows(6);
        cache.sealed_end = 4;

        let refused = cache.try_truncate(3, 2, 1);

        assert!(matches!(
            refused,
            Err(InteropError::RewindIntoSealed {
                keep_positions: 3,
                sealed_end: 4
            })
        ));
        assert_eq!(cache.k_even.elements(), 12);

        assert!(cache.try_truncate(4, 2, 1).is_ok());
        assert_eq!(cache.k_even.elements(), 8);
        assert_eq!(cache.v.elements(), 4);

        assert!(cache.try_truncate(9, 2, 1).is_ok());
        assert_eq!(cache.k_even.elements(), 8);
    }

    #[test]
    fn rewind_error_names_both_lengths() {
        let error = InteropError::RewindIntoSealed {
            keep_positions: 7,
            sealed_end: 8,
        };

        assert_eq!(
            error.to_string(),
            "cannot rewind to 7 rows: rows below 8 are sealed"
        );
    }

    fn assert_record_bits(record: &[f32], expected: &[f32]) {
        let record_bits: Vec<u32> = record.iter().map(|value| value.to_bits()).collect();
        let expected_bits: Vec<u32> = expected.iter().map(|value| value.to_bits()).collect();
        assert_eq!(record_bits, expected_bits);
    }

    fn append_and_seal(cache: &mut LayerCache, position: usize) {
        let (even, odd, value) = row_at(position);
        cache.append(&even, &odd, &value).expect("kv rows store");
        cache.seal(2, 4, 1);
        cache
            .summarize_sealed(2, 1, key_minmax)
            .expect("kv rows store");
    }

    #[test]
    fn seal_worked_trace() {
        let mut cache = LayerCache::test_new();
        let mut appends = 0_usize;
        let mut rewinds = 0_usize;
        let appended: [(usize, usize); 5] = [(1, 0), (2, 0), (3, 0), (4, 0), (5, 4)];
        for (position, (rows, sealed_end)) in (0..).zip(appended) {
            append_and_seal(&mut cache, position);
            appends += 1;
            assert_eq!(
                (cache.k_even.elements() / 2, cache.sealed_end),
                (rows, sealed_end)
            );
        }

        rewinds += 1;
        cache
            .try_truncate(4, 2, 1)
            .expect("a rewind to the sealed end is allowed");
        assert_eq!((cache.k_even.elements() / 2, cache.sealed_end), (4, 4));
        let regrown: [(usize, usize); 5] = [(5, 4), (6, 4), (7, 4), (8, 4), (9, 8)];
        for (position, (rows, sealed_end)) in (4..).zip(regrown) {
            append_and_seal(&mut cache, position);
            appends += 1;
            assert_eq!(
                (cache.k_even.elements() / 2, cache.sealed_end),
                (rows, sealed_end)
            );
        }

        rewinds += 1;
        cache
            .try_truncate(8, 2, 1)
            .expect("a rewind to the sealed end is allowed");
        assert_eq!((cache.k_even.elements() / 2, cache.sealed_end), (8, 8));

        rewinds += 1;
        let refused = cache.try_truncate(7, 2, 1);
        assert!(matches!(
            refused,
            Err(InteropError::RewindIntoSealed {
                keep_positions: 7,
                sealed_end: 8
            })
        ));
        assert_eq!(cache.k_even.elements(), 16);
        assert_eq!(cache.sealed_end, 8);

        assert_eq!((appends, rewinds), (10, 3));
        assert_eq!(cache.block_summaries.len(), 2);
        assert_record_bits(
            &cache.block_summaries[0],
            &[0.0, 0.5, -3.0, -3.5, 3.0, 3.5, -0.0, -0.5],
        );
        assert_record_bits(
            &cache.block_summaries[1],
            &[4.0, 4.5, -7.0, -7.5, 7.0, 7.5, -4.0, -4.5],
        );
    }

    #[derive(Clone, Debug)]
    enum Op {
        Append(usize),
        Rewind(usize),
    }

    #[test]
    fn seal_proptest_never_seals_a_rewindable_row() {
        const CASES: usize = 256;
        let operation = prop_oneof![
            (1usize..=5).prop_map(Op::Append),
            (0usize..40).prop_map(Op::Rewind)
        ];
        let mut runner = TestRunner::new(Config {
            cases: CASES as u32,
            failure_persistence: None,
            ..Config::default()
        });
        let executed = std::cell::Cell::new(0_usize);

        runner
            .run(
                &(0usize..=3, vec(operation, 1..60)),
                |(horizon, operations)| {
                    let mut cache = LayerCache::test_new();
                    let mut rows = 0_usize;
                    for operation in operations {
                        let before = cache.sealed_end;
                        match operation {
                            Op::Append(count) => {
                                for position in rows..rows + count {
                                    let (even, odd, value) = row_at(position);
                                    cache.append(&even, &odd, &value).expect("kv rows store");
                                }
                                rows += count;
                                cache.seal(2, 4, horizon);
                                prop_assert_eq!(
                                    cache.sealed_end,
                                    before.max(rows.saturating_sub(horizon) / 4 * 4)
                                );
                            }
                            Op::Rewind(keep) => {
                                let outcome = cache.try_truncate(keep, 2, 1);
                                if keep < before {
                                    match outcome {
                                        Err(InteropError::RewindIntoSealed {
                                            keep_positions,
                                            sealed_end,
                                        }) => {
                                            prop_assert_eq!(keep_positions, keep);
                                            prop_assert_eq!(sealed_end, before);
                                        }
                                        other => prop_assert!(
                                            false,
                                            "expected a refusal, got {:?}",
                                            other
                                        ),
                                    }
                                } else {
                                    prop_assert!(outcome.is_ok());
                                    rows = rows.min(keep);
                                }
                            }
                        }
                        prop_assert_eq!(cache.k_even.elements(), rows * 2);
                        prop_assert_eq!(cache.sealed_end % 4, 0);
                        prop_assert!(cache.sealed_end >= before);
                        prop_assert!(cache.sealed_end <= rows);
                    }
                    executed.set(executed.get() + 1);
                    Ok(())
                },
            )
            .expect("no sequence of appends and rewinds may seal a row a rewind can still reach");

        assert_eq!(executed.get(), CASES);
    }
}

/// [`LayerCache`]'s bucket-padded mirror -- the two-range decode loop's own
/// fix for the plan-cache defect `Self::plans`' own doc on
/// [`BackendRuntime`] walks through: `LayerCache` grows by exactly
/// `cached_len` every step, so a plan keyed on it can never repeat, but the
/// fused `BoundOpKind::CachedAttention` op's own runtime bound
/// (`proxima_tensor::bind::cached_attention_candidates`'s own doc) makes any
/// reader that pads a copy of it out to a `kv_extent` bucket boundary
/// numerically identical to reading the exact, unpadded length. `fill`
/// copies `source`'s real content into a buffer at least `bound_extent` rows
/// long, zero-filling the remainder (never load-bearing -- the runtime bound
/// always excludes it before softmax, see that bound's own doc); `resize`
/// only grows when a step crosses into a new, larger bucket, the same
/// reuse-across-steps shape [`run_decode_loop_placed_kv`]'s own
/// single-range path's placeholder scratch.
pub(super) struct KvPadScratch {
    /// The padded rows in the stored format, held for a plane the kernel reads packed.
    packed: [PackedRows; 3],
    /// The padded rows decoded to binary32, held for a plane whose kernel reads wide values.
    wide: [Vec<f32>; 3],
    // Per request and layer. Only rows committed before a step can be
    // reused. Rejected draft rows never enter this prefix.
    decoded: [usize; 3],
    read_packed: [bool; 3],
}

#[test]
fn kv_pad_committed_prefix_survives_speculative_rollback() {
    let formats = KvFormats::binary32();
    let mut cache = LayerCache::new(&formats).unwrap();
    let mut scratch = KvPadScratch::new(&formats).unwrap();
    let shape = KvPadShape::for_cache(&cache, 4, 1, 2);
    cache.append(&[1.], &[2.], &[3., 4.]).unwrap();
    scratch.fill(&cache, &shape, 0, 1, (false, false)).unwrap();
    assert_eq!(scratch.decoded, [1, 1, 2]);
    cache.append(&[5., 9.], &[6., 9.], &[7., 8., 9., 9.]).unwrap();
    cache.try_truncate(2, 1, 2).unwrap();
    scratch.fill(&cache, &shape, 0, 2, (false, false)).unwrap();
    assert_eq!(scratch.decoded, [2, 2, 4]);
    assert_eq!(&scratch.wide[0][..2], &[1., 5.]);
    assert_eq!(&scratch.wide[1][..2], &[2., 6.]);
    assert_eq!(&scratch.wide[2][..4], &[3., 4., 7., 8.]);
    scratch.fill(&cache, &shape, 0, 2, (true, false)).unwrap();
    assert_eq!(scratch.decoded, [0, 0, 4]);
}

impl KvPadScratch {
    /// # Errors
    /// [`InteropError::Numeric`] when a format has no codec that encodes.
    pub(super) fn new(formats: &KvFormats) -> Result<Self, InteropError> {
        Ok(Self {
            packed: [
                PackedRows::new(&formats.key)?,
                PackedRows::new(&formats.key)?,
                PackedRows::new(&formats.value)?,
            ],
            wide: [Vec::new(), Vec::new(), Vec::new()],
            decoded: [0; 3],
            read_packed: [false; 3],
        })
    }

    /// Pads `source` to `shape`. A plane whose kernel reads the stored format
    /// (`read_packed`, the `(key, value)` answer of the cached-attention kernel's own capability
    /// query) is copied byte for byte and bound packed; any other plane is decoded through the
    /// format's codec into this scratch's binary32 buffer. A ring `source` ([`KvRing`]) is
    /// unrolled instead of copied whole: its most recent `min(cached_len, window)` rows land
    /// oldest-first at the front of the scratch, `cached_len` being the positions cached before
    /// this step.
    ///
    /// # Errors
    ///
    /// [`InteropError::CacheScratchShapeMismatch`] when `source` (this
    /// layer's real, unpadded cache) holds more elements in a leaf than
    /// `shape` sized that leaf's own scratch buffer to -- `shape`'s row
    /// widths come from the bound program's own declared cache-leaf
    /// extents ([`layer_pad_row_widths`]'s own doc), so this only fires
    /// when a bind's program under-declares a leaf its own
    /// [`LayerCache::append`] then over-fills, not on any checkpoint whose
    /// program and cache stay in agreement.
    pub(super) fn fill(
        &mut self,
        source: &LayerCache,
        shape: &KvPadShape,
        layer: usize,
        cached_len: usize,
        read_packed: (bool, bool),
    ) -> Result<(), InteropError> {
        #[cfg(feature = "instrument")]
        let fill_started = read_ticks();
        let unrolled = source.unroll_live_packed(cached_len)?;
        let planes = match &unrolled {
            Some([even, odd, value]) => [even, odd, value],
            None => [&source.k_even, &source.k_odd, &source.v],
        };
        let lens = [shape.even_odd_len(), shape.even_odd_len(), shape.v_len()];
        let leaves = ["k_even", "k_odd", "v"];
        let flags = [read_packed.0, read_packed.0, read_packed.1];
        for (index, plane) in planes.into_iter().enumerate() {
            let (len, found) = (lens[index], plane.elements());
            if found > len {
                return Err(InteropError::CacheScratchShapeMismatch {
                    layer,
                    leaf: leaves[index],
                    expected: len,
                    found,
                });
            }
            self.read_packed[index] = flags[index];
            if flags[index] {
                self.decoded[index] = 0;
                self.packed[index].grow_zeroed(len)?;
                self.packed[index].overwrite_from(0, plane, 0, found)?;
            } else {
                if self.wide[index].len() < len {
                    self.wide[index].resize(len, 0.0);
                }
                // A ring can rotate even at constant length.
                let decoded = &mut self.decoded[index];
                let prefix = source.ring.is_none().then_some(decoded);
                decode_appended(plane, &mut self.wide[index][..found], prefix)?;
            }
        }
        #[cfg(feature = "instrument")]
        debug!(
            layer = layer as u64,
            cached_len = cached_len as u64,
            ring = source.ring.is_some(),
            key_packed = read_packed.0,
            value_packed = read_packed.1,
            k_even_found = planes[0].elements() as u64,
            v_found = planes[2].elements() as u64,
            fill_ns = ticks_to_nanos(elapsed_ticks(fill_started)),
            "kv_pad_scratch_fill: planes the kernel reads packed bind as bytes, the rest are decoded wide"
        );
        Ok(())
    }

    pub(super) fn named_blocks<'cache>(
        &'cache self,
        k_even_name: &'cache str,
        k_odd_name: &'cache str,
        v_name: &'cache str,
        shape: &KvPadShape,
    ) -> Result<[(&'cache str, QuantizedBlock<'cache>); 3], InteropError> {
        let lens = [shape.even_odd_len(), shape.even_odd_len(), shape.v_len()];
        let names = [k_even_name, k_odd_name, v_name];
        let mut blocks = [(k_even_name, QuantizedBlock::Float32(&[])); 3];
        for index in 0..3 {
            blocks[index] = (names[index], self.block(index, lens[index])?);
        }
        Ok(blocks)
    }

    fn block(&self, index: usize, len: usize) -> Result<QuantizedBlock<'_>, InteropError> {
        if !self.read_packed[index] {
            return Ok(QuantizedBlock::Float32(&self.wide[index][..len]));
        }
        let rows = &self.packed[index];
        let bytes = rows.bytes_of(len)?;
        Ok(QuantizedBlock::Packed {
            codec: *rows.format(),
            bytes,
        })
    }
}

/// [`KvPadScratch`]'s own row-width parameters, grouped into one reference
/// rather than two positional `usize`s -- every [`KvPadScratch::fill`]/
/// [`KvPadScratch::named_blocks`] call site already computes both together
/// from `kv_bound_extent` and this layer's own [`LayerPadRowWidths`], so
/// one reference says what was already true by convention. `even_odd_row`/
/// `v_row` are each `kv_heads * width` for their own leaf, read back off
/// this layer's declared `Op::Input` shape by [`cache_leaf_row_elements`]
/// -- never derived from `ModelHparams` scalars a bind may
/// leave zero/unset (that doc's own paragraph on why).
pub(super) struct KvPadShape {
    pub(super) bound_extent: usize,
    pub(super) even_odd_row: usize,
    pub(super) v_row: usize,
}

impl KvPadShape {
    /// The scratch shape for `cache` at a step whose full-attention extent is
    /// `kv_bound_extent`: a ring layer's extent is the sliding slot's
    /// ([`KvRing::bound_extent`]), every other layer's is the full one.
    pub(super) fn for_cache(
        cache: &LayerCache,
        kv_bound_extent: usize,
        even_odd_row: usize,
        v_row: usize,
    ) -> Self {
        let bound_extent = cache
            .ring_geometry()
            .map_or(kv_bound_extent, |ring| ring.bound_extent(kv_bound_extent));
        Self {
            bound_extent,
            even_odd_row,
            v_row,
        }
    }

    pub(super) fn even_odd_len(&self) -> usize {
        self.bound_extent * self.even_odd_row
    }

    pub(super) fn v_len(&self) -> usize {
        self.bound_extent * self.v_row
    }
}

/// Only the prefix committed before the previous step is reusable.
/// A rotating cache supplies no cursor. A rewind invalidates the cursor.
fn decode_appended(
    source: &PackedRows,
    live: &mut [HostElement],
    cursor: Option<&mut usize>,
) -> Result<(), InteropError> {
    let start = cursor
        .as_deref()
        .copied()
        .filter(|&n| n <= live.len())
        .unwrap_or(0);
    if start < live.len() {
        source.decode_range(start, &mut live[start..])?;
    }
    if let Some(decoded) = cursor {
        *decoded = live.len();
    }
    Ok(())
}

/// Copies `source` into `dest`'s own leading rows -- the shared bounds
/// check every [`KvPadScratch::fill`]/[`DenseAttentionPadScratch::fill`]
/// leaf copy needs: `dest` was just resized to (at least) `shape`'s own
/// declared row width, so `source` (this layer's real, unpadded cache)
/// fitting inside it is the invariant the whole pad-scratch mechanism
/// depends on. Previously an unchecked `copy_from_slice`, panicking with
/// "range end index out of range" the moment a bind's declared
/// shape undercounted a leaf's true width; now a named, typed error.
///
/// # Errors
///
/// [`InteropError::CacheScratchShapeMismatch`] when `source.len() >
/// dest.len()`.
fn copy_into_padded(
    dest: &mut [f32],
    source: &PackedRows,
    decoded: &mut usize,
    layer: usize,
    leaf: &'static str,
) -> Result<(), InteropError> {
    let expected = dest.len();
    let found = source.elements();
    if found > expected {
        return Err(InteropError::CacheScratchShapeMismatch {
            layer,
            leaf,
            expected,
            found,
        });
    }
    decode_appended(source, &mut dest[..found], Some(decoded))
}

/// [`LayerCache`]'s 4-wide counterpart for a
/// [`LayerCacheRoots::DenseAttention`] layer -- this checkpoint's own
/// partial-rotary gap (`proxima_tensor::spec::append_gated_attention_layer`'s
/// own doc) needs a third K component (`k_pass`, the untouched
/// `rotary_dim..attn_head_dim` remainder) alongside the rotated
/// `k_first`/`k_second` halves [`LayerCache`]'s `k_even`/`k_odd` already
/// name for the plain single-section-RoPE checkpoints.
#[derive(Clone)]
pub(super) struct DenseAttentionCache {
    pub(super) index: Option<alloc::boxed::Box<super::pooled_cache::IndexCache>>,
    pub(super) k_first: PackedRows,
    pub(super) k_second: PackedRows,
    pub(super) k_pass: PackedRows,
    pub(super) v: PackedRows,
}

#[cfg(test)]
impl DenseAttentionCache {
    pub(super) fn test_new() -> Self {
        Self::new(&KvFormats::binary32()).expect("binary32 has a codec")
    }
}

impl DenseAttentionCache {
    /// # Errors
    /// [`InteropError::Numeric`] when a format has no codec that encodes.
    pub(super) fn new(formats: &KvFormats) -> Result<Self, InteropError> {
        Ok(Self {
            index: None,
            k_first: PackedRows::new(&formats.key)?,
            k_second: PackedRows::new(&formats.key)?,
            k_pass: PackedRows::new(&formats.key)?,
            v: PackedRows::new(&formats.value)?,
        })
    }

    /// # Errors
    /// [`InteropError::Numeric`] when a row is not whole blocks of its format.
    pub(super) fn append(
        &mut self,
        first: &[f32],
        second: &[f32],
        pass: &[f32],
        value: &[f32],
    ) -> Result<(), InteropError> {
        self.k_first.extend(first)?;
        self.k_second.extend(second)?;
        self.k_pass.extend(pass)?;
        self.v.extend(value)?;
        Ok(())
    }
}

/// [`KvPadShape`]'s counterpart for a [`DenseAttentionCache`] --
/// `k_first`/`k_second` share [`KvPadShape::even_odd_len`]'s row width
/// (both are `pairs`-wide, the same rotary half [`spec::append_gated_attention_layer`]'s
/// `k_first_cache`/`k_second_cache` leaves declare), but `k_pass`/`v` are
/// `attn_head_dim`-based, not `head_dim`-based, so they need their own
/// widths rather than reusing [`KvPadShape::v_len`].
pub(super) struct DenseAttentionPadShape {
    pub(super) bound_extent: usize,
    pub(super) even_odd_row: usize,
    pub(super) pass_row: usize,
    pub(super) v_row: usize,
}

impl DenseAttentionPadShape {
    pub(super) fn even_odd_len(&self) -> usize {
        self.bound_extent * self.even_odd_row
    }

    pub(super) fn pass_len(&self) -> usize {
        self.bound_extent * self.pass_row
    }

    pub(super) fn v_len(&self) -> usize {
        self.bound_extent * self.v_row
    }
}

/// [`KvPadScratch`]'s counterpart for a [`LayerCacheRoots::DenseAttention`]
/// layer -- the same defect [`KvPadScratch`]'s own doc names
/// (`cached_len` growing 1:1 with the step index defeats
/// `proxima_tensor::bind::cached_attention_candidates`'s plan-key
/// bucketing unless the bound buffer this layer feeds the backend is padded
/// out to the SAME `kv_extent` boundary the `Attention` arm already pads
/// to) applies here identically: `recurrent_interval_forward_program`'s dense-attention
/// layers declare `k_first_cache`/`k_second_cache`/`k_pass_cache`/`v_cache`
/// on the identical `Extent::Symbolic(1)` slot the `Attention` arm's
/// `kv_cache.{layer}.*` leaves use, so a bucketed `symbols[1]` value only
/// works when EVERY layer's bound buffer -- dense-attention included --
/// is actually that many rows long, zero-padded past the real
/// `cached_len`.
pub(super) struct DenseAttentionPadScratch {
    decoded: [usize; 4],
    pub(super) k_first: Vec<f32>,
    pub(super) k_second: Vec<f32>,
    pub(super) k_pass: Vec<f32>,
    pub(super) v: Vec<f32>,
}

#[cfg(target_endian = "little")]
#[test]
fn kv_pad_borrows_identity_planes_and_keeps_narrow_planes_encoded() {
    let mut cache = DenseAttentionCache::test_new();
    let shape = DenseAttentionPadShape {
        bound_extent: 4,
        even_odd_row: 1,
        pass_row: 0,
        v_row: 2,
    };
    cache.append(&[1.], &[2.], &[], &[3., 4.]).unwrap();
    assert!(cache.prepare_host_planes(&shape).unwrap());
    let [first, second, pass, value] = cache.host_planes(&shape).unwrap();
    assert_eq!(first.as_ptr().cast::<u8>(), cache.k_first.as_bytes().as_ptr());
    assert_eq!(value.as_ptr().cast::<u8>(), cache.v.as_bytes().as_ptr());
    assert_eq!(cache.v.elements(), 2);
    assert_eq!(first, &[1., 0., 0., 0.]);
    assert_eq!(second, &[2., 0., 0., 0.]);
    assert!(pass.is_empty());
    assert_eq!(value, &[3., 4., 0., 0., 0., 0., 0., 0.]);
    cache.append(&[5.], &[6.], &[], &[7., 8.]).unwrap();
    assert_eq!(cache.host_planes(&shape).unwrap()[3][2..4], [7., 8.]);
    cache.v.truncate(2).unwrap();
    assert!(cache.host_planes(&shape).is_none());
    assert!(cache.prepare_host_planes(&shape).unwrap());
    assert_eq!(cache.host_planes(&shape).unwrap()[3][2..4], [0., 0.]);
    cache.v = NumericFormat::ALL.iter()
        .filter(|format| !format.is_host_element())
        .find_map(|format| PackedRows::from_values(format, &[3., 4.]).ok())
        .expect("a non-native encoding for the value plane");
    assert!(!cache.prepare_host_planes(&shape).unwrap());
    assert!(cache.host_planes(&shape).is_none());
    assert_eq!(cache.v.initialized_bytes().len(), cache.v.as_bytes().len());
}

#[test]
fn kv_pad_dense_reuses_only_committed_rows_and_checks_current_bound() {
    let mut cache = DenseAttentionCache::test_new();
    let mut scratch = DenseAttentionPadScratch::new();
    let mut shape = DenseAttentionPadShape {
        bound_extent: 4,
        even_odd_row: 1,
        pass_row: 0,
        v_row: 2,
    };
    cache.append(&[1.], &[2.], &[], &[3., 4.]).unwrap();
    scratch.fill(&cache, &shape, 0).unwrap();
    assert_eq!(scratch.decoded, [1, 1, 0, 2]);
    cache.append(&[5., 9.], &[6., 9.], &[], &[7., 8., 9., 9.]).unwrap();
    cache.k_first.truncate(2).unwrap();
    cache.k_second.truncate(2).unwrap();
    cache.v.truncate(4).unwrap();
    scratch.fill(&cache, &shape, 0).unwrap();
    assert_eq!(scratch.decoded, [2, 2, 0, 4]);
    assert_eq!(&scratch.k_first[..2], &[1., 5.]);
    assert_eq!(&scratch.k_second[..2], &[2., 6.]);
    assert_eq!(&scratch.v[..4], &[3., 4., 7., 8.]);
    shape.bound_extent = 1;
    assert!(matches!(
        scratch.fill(&cache, &shape, 0),
        Err(InteropError::CacheScratchShapeMismatch { expected: 1, found: 2, .. })
    ));
}

impl DenseAttentionCache {
    /// Keep the initialized tail outside logical history. Only identity codecs
    /// may share storage with a host input. Other formats use the existing decoder.
    fn prepare_host_planes(&mut self, shape: &DenseAttentionPadShape) -> Result<bool, InteropError> {
        let half = shape.even_odd_len();
        let planes = [
            (&mut self.k_first, half),
            (&mut self.k_second, half),
            (&mut self.k_pass, shape.pass_len()),
            (&mut self.v, shape.v_len()),
        ];
        if !cfg!(target_endian = "little") || planes.iter().any(|(rows, len)| {
            rows.elements() > *len || !rows.format().is_host_element()
        }) {
            return Ok(false);
        }
        for (rows, len) in planes {
            rows.padded_bytes(len)?;
        }
        Ok(self.host_planes(shape).is_some())
    }

    fn host_planes(&self, shape: &DenseAttentionPadShape) -> Option<[&[HostElement]; 4]> {
        fn view(rows: &PackedRows, len: usize) -> Option<&[HostElement]> {
            if !cfg!(target_endian = "little") || !rows.format().is_host_element() || rows.elements() > len {
                return None;
            }
            if len == 0 {
                return Some(&[]);
            }
            crate::bind::aligned_host_view(rows.initialized_bytes())?.get(..len)
        }

        Some([
            view(&self.k_first, shape.even_odd_len())?,
            view(&self.k_second, shape.even_odd_len())?,
            view(&self.k_pass, shape.pass_len())?,
            view(&self.v, shape.v_len())?,
        ])
    }
}

impl DenseAttentionPadScratch {
    pub(super) fn new() -> Self {
        Self {
            decoded: [0; 4],
            k_first: Vec::new(),
            k_second: Vec::new(),
            k_pass: Vec::new(),
            v: Vec::new(),
        }
    }

    /// # Errors
    ///
    /// [`InteropError::CacheScratchShapeMismatch`] when `source` (this
    /// layer's real, unpadded cache) holds more elements in a leaf than
    /// `shape` sized that leaf's own scratch buffer to -- see
    /// [`KvPadScratch::fill`]'s own doc for why this can only fire on a
    /// bind whose program under-declares a leaf its own
    /// [`DenseAttentionCache::append`] then over-fills. This is the
    /// exact defect measured on the real `qwen3.6:35b-a3b` checkpoint: a
    /// bind's [`crate::lowering::step_state`]
    /// left `attn_head_dim` unset (`None`), which used
    /// to size `v`'s scratch to `0` while `source.v` held real data --
    /// this fill no longer reads `attn_head_dim` at all, so that failure
    /// mode is gone; the check stays as the general safety net.
    pub(super) fn fill(
        &mut self,
        source: &DenseAttentionCache,
        shape: &DenseAttentionPadShape,
        layer: usize,
    ) -> Result<(), InteropError> {
        let even_odd_len = shape.even_odd_len();
        let pass_len = shape.pass_len();
        let v_len = shape.v_len();
        if self.k_first.len() < even_odd_len {
            self.k_first.resize(even_odd_len, 0.0);
        }
        if self.k_second.len() < even_odd_len {
            self.k_second.resize(even_odd_len, 0.0);
        }
        if self.k_pass.len() < pass_len {
            self.k_pass.resize(pass_len, 0.0);
        }
        if self.v.len() < v_len {
            self.v.resize(v_len, 0.0);
        }
        let [first, second, pass, value] = &mut self.decoded;
        copy_into_padded(&mut self.k_first[..even_odd_len], &source.k_first, first, layer, "k_first")?;
        copy_into_padded(&mut self.k_second[..even_odd_len], &source.k_second, second, layer, "k_second")?;
        copy_into_padded(&mut self.k_pass[..pass_len], &source.k_pass, pass, layer, "k_pass")?;
        copy_into_padded(&mut self.v[..v_len], &source.v, value, layer, "v")?;
        Ok(())
    }

    pub(super) fn named_blocks<'cache>(
        &'cache self,
        k_first_name: &'cache str,
        k_second_name: &'cache str,
        k_pass_name: &'cache str,
        v_name: &'cache str,
        shape: &DenseAttentionPadShape,
    ) -> [(&'cache str, QuantizedBlock<'cache>); 4] {
        [
            (
                k_first_name,
                QuantizedBlock::Float32(&self.k_first[..shape.even_odd_len()]),
            ),
            (
                k_second_name,
                QuantizedBlock::Float32(&self.k_second[..shape.even_odd_len()]),
            ),
            (
                k_pass_name,
                QuantizedBlock::Float32(&self.k_pass[..shape.pass_len()]),
            ),
            (v_name, QuantizedBlock::Float32(&self.v[..shape.v_len()])),
        ]
    }
}

/// A fixed-size rolling window: `values` holds the most recent `keep`
/// elements, oldest first, and [`Self::advance`] drops the oldest as each new
/// row is appended.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct RollingHistory<Value> {
    values: Vec<Value>,
}

impl<Value: Copy + Default> RollingHistory<Value> {
    pub(super) fn zeroed(len: usize) -> Self {
        Self {
            values: alloc::vec![Value::default(); len],
        }
    }

    /// Appends `new_rows` and keeps only the most recent `keep` elements.
    pub(super) fn advance(&mut self, new_rows: &[Value], keep: usize) {
        self.values.extend_from_slice(new_rows);
        let drop = self.values.len().saturating_sub(keep);
        if drop != 0 {
            let retained = self.values.len() - drop;
            self.values.copy_within(drop.., 0);
            self.values.truncate(retained);
        }
    }

    pub(super) fn as_slice(&self) -> &[Value] {
        &self.values
    }

    #[cfg(feature = "instrument")]
    pub(super) fn len(&self) -> usize {
        self.values.len()
    }

    pub(super) fn capacity(&self) -> usize {
        self.values.capacity()
    }

    /// Overwrites the window in place, panicking on a length mismatch exactly
    /// as the `Vec::copy_from_slice` this replaces did at each restore site.
    #[cfg(test)]
    pub(super) fn replace_from(&mut self, values: &[Value]) {
        self.values.copy_from_slice(values);
    }
}

/// [`LayerCache`]'s counterpart for a [`LayerCacheRoots::Ssm`] layer --
/// `conv_history` is a fixed-size rolling window (the causal conv1d
/// kernel's own left context, `conv_history_len` elements total, oldest row
/// dropped as each new one is appended) rather than [`LayerCache`]'s
/// unbounded grow-forever history; `state` is the gated DeltaNet recurrent
/// state, fully replaced every step (never appended to) because the mixer
/// already folds every past position into it. Both lengths come from
/// [`LayerPadRowWidths::Ssm`] -- the program's own declared
/// `ssm_cache.{layer}.conv_history`/`.state` `Op::Input` shapes
/// ([`cache_leaf_total_elements`]'s own doc on why this, not
/// [`crate::lowering::step_state`], is authoritative).
#[derive(Clone)]
pub(super) struct SsmLayerCache<Value = f32> {
    pub(super) conv_history: RollingHistory<Value>,
    pub(super) state: Vec<Value>,
    pub(super) stage_history: RollingHistory<Value>,
}

impl<Value: Copy + Default> SsmLayerCache<Value> {
    pub(super) fn new(conv_history_len: usize, state_len: usize, stage_history_len: usize) -> Self {
        Self {
            conv_history: RollingHistory::zeroed(conv_history_len),
            state: alloc::vec![Value::default(); state_len],
            stage_history: RollingHistory::zeroed(stage_history_len),
        }
    }

    /// `qkv_mixed_new` is this step's own `new_count`-many freshly computed
    /// `qkv_mixed` rows; `state_new` is the mixer's full replacement state.
    /// Keeps only the most recent `conv_history_len` elements -- older rows
    /// fall out of the causal conv1d kernel's left context and are never
    /// read again.
    pub(super) fn advance(
        &mut self,
        qkv_mixed_new: &[Value],
        state_new: &[Value],
        conv_history_len: usize,
    ) {
        self.advance_conv_history(qkv_mixed_new, conv_history_len);
        if self.state.len() == state_new.len() {
            self.state.copy_from_slice(state_new);
        } else {
            self.state.clear();
            self.state.extend_from_slice(state_new);
        }
    }

    pub(super) fn advance_conv_history(
        &mut self,
        qkv_mixed_new: &[Value],
        conv_history_len: usize,
    ) {
        self.conv_history.advance(qkv_mixed_new, conv_history_len);
    }

    pub(super) fn advance_stage_history(
        &mut self,
        stage_conv_input_new: &[Value],
        stage_history_len: usize,
    ) {
        self.stage_history
            .advance(stage_conv_input_new, stage_history_len);
    }
}

impl SsmLayerCache {
    pub(super) fn named_blocks<'cache>(
        &'cache self,
        conv_history_name: &'cache str,
        state_name: &'cache str,
        stage_history_name: Option<&'cache str>,
    ) -> impl Iterator<Item = (&'cache str, QuantizedBlock<'cache>)> + 'cache {
        [
            (
                conv_history_name,
                QuantizedBlock::Float32(self.conv_history.as_slice()),
            ),
            (state_name, QuantizedBlock::Float32(self.state.as_slice())),
        ]
        .into_iter()
        .chain(
            stage_history_name
                .map(|name| (name, QuantizedBlock::from(self.stage_history.as_slice()))),
        )
    }
}

#[derive(Clone)]
pub(super) struct ShortConvLayerCache {
    pub(super) history: Vec<f32>,
    pub(super) roll_indices: Vec<i32>,
}

impl ShortConvLayerCache {
    pub(super) fn new(history_len: usize, cache_len: usize) -> Self {
        let mut roll_indices = Vec::with_capacity(cache_len);
        for index in 1..cache_len {
            roll_indices.push(index as i32);
        }
        if cache_len > 0 {
            roll_indices.push(0);
        }
        Self {
            history: vec![0.0; history_len],
            roll_indices,
        }
    }

    pub(super) fn named_blocks<'cache>(
        &'cache self,
        history_name: &'cache str,
        roll_indices_name: &'cache str,
    ) -> [(&'cache str, QuantizedBlock<'cache>); 2] {
        [
            (
                history_name,
                QuantizedBlock::Float32(self.history.as_slice()),
            ),
            (
                roll_indices_name,
                QuantizedBlock::Int32(self.roll_indices.as_slice()),
            ),
        ]
    }

    pub(super) fn replace_history(
        &mut self,
        history: &[f32],
        layer: usize,
    ) -> Result<(), InteropError> {
        if history.len() != self.history.len() {
            return Err(InteropError::CacheScratchShapeMismatch {
                layer,
                leaf: "shortconv state",
                expected: self.history.len(),
                found: history.len(),
            });
        }
        self.history.copy_from_slice(history);
        Ok(())
    }
}

/// Whether the caller of a decode loop reads the [`PrefixState`] the loop
/// returns. A loop whose caller discards it need not copy the device-resident
/// K/V rows back into host caches ([`DeviceKv::flush`]) -- on a 4069-token
/// prompt that read-back is a ~115 MiB host heap spike for a value dropped
/// the moment the loop returns. [`Self::Keep`] is the default: an entry point
/// that discards the state selects [`Self::Discard`] with the prompt cache off
/// and [`Self::Lease`] with it on (see [`Self::for_discarding_caller`]).
///
/// [`Self::Lease`] is the third answer: neither flush nor drop. The device rows stay
/// where they are and the loop hands its [`DeviceKv`] out whole as a `ResidentSlot`
/// in [`BackendRuntime::leased_slot`], for the caller to keep resident. The returned
/// [`PrefixState`] is as hollow as under `Discard`. A loop that never adopted a device
/// cache has nothing to lease and returns the host state as `Keep` does.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum PrefixRetention {
    #[default]
    Keep,
    Discard,
    Lease,
}

impl PrefixRetention {
    /// The retention for an entry point that drops the returned
    /// [`PrefixState`]. An enabled prompt cache keeps the conversation, and keeps it
    /// once: the device rows stay where they are as a resident slot ([`Self::Lease`])
    /// rather than being copied to the host as well.
    pub(super) fn for_discarding_caller(serving_config: &ServingConfig) -> Self {
        if serving_config.prompt_cache.is_enabled() {
            Self::Lease
        } else {
            Self::Discard
        }
    }
}

/// [`LayerCache::new`]/[`SsmLayerCache::new`] threaded per forward-program
/// layer, matching [`LoadedModel::layer_roots`]'s own per-layer discriminant
/// -- an attention layer's cache append/readback shape genuinely differs
/// from an ssm layer's, the same reason [`LayerCacheRoots`] itself is an
/// enum rather than a fixed-shape tuple.
#[derive(Clone)]
pub(super) enum LayerCacheState {
    Attention(LayerCache),
    DenseAttention(DenseAttentionCache),
    ShortConv(ShortConvLayerCache),
    Ssm(SsmLayerCache),
    /// the E2B checkpoint's cross-layer shared-KV layer
    /// ([`LayerCacheRoots::SharedFromLayer`]'s own doc): no state of its
    /// own to grow, fill, or read back -- its `K`/`V` live entirely in the
    /// donor layer's own [`LayerCacheState`] entry.
    SharedFromLayer,
}

/// Diagnostic-only (history-carry bisection step 3): `(element_count,
/// abs_sum)` over every `f32` this layer's cache currently holds -- a cheap
/// stand-in for a real hash that still catches the two failure shapes this
/// bisection is looking for: `element_count` frozen step-over-step means the
/// cache never grew (state leaves fed zeros or the wrong buffer);
/// `abs_sum` frozen while `element_count` grows means new rows are being
/// appended but they are all-zero.
#[cfg(feature = "instrument")]
pub(super) fn layer_cache_checksum(cache: &LayerCacheState) -> (usize, f64) {
    let sum_abs =
        |values: &[f32]| -> f64 { values.iter().map(|value| f64::from(value.abs())).sum() };
    let sum_abs_packed = |rows: &PackedRows| -> f64 {
        let mut values = Vec::new();
        rows.decode_all(&mut values)
            .map_or(0.0, |()| sum_abs(&values))
    };
    match cache {
        LayerCacheState::Attention(cache) => (
            cache.k_even.elements() + cache.k_odd.elements() + cache.v.elements(),
            sum_abs_packed(&cache.k_even) + sum_abs_packed(&cache.k_odd) + sum_abs_packed(&cache.v),
        ),
        LayerCacheState::DenseAttention(cache) => (
            cache.k_first.elements()
                + cache.k_second.elements()
                + cache.k_pass.elements()
                + cache.v.elements(),
            sum_abs_packed(&cache.k_first)
                + sum_abs_packed(&cache.k_second)
                + sum_abs_packed(&cache.k_pass)
                + sum_abs_packed(&cache.v),
        ),
        LayerCacheState::ShortConv(cache) => (cache.history.len(), sum_abs(&cache.history)),
        LayerCacheState::Ssm(cache) => (
            cache.conv_history.len() + cache.state.len() + cache.stage_history.len(),
            sum_abs(cache.conv_history.as_slice())
                + sum_abs(&cache.state)
                + sum_abs(cache.stage_history.as_slice()),
        ),
        LayerCacheState::SharedFromLayer => (0, 0.0),
    }
}

/// A cached prefix: the token ids [`LoadedModel::prefill_prefix`] ran one
/// forward pass over, and the per-layer `LayerCacheState` that pass left
/// behind -- the SAME `(ids, layer_caches, cached_len)` triple
/// `run_decode_loop_observed_seeded` already threads through
/// its own two-range decode loop as local bindings on every call, kept
/// alive across calls instead of dropped at function return. This is not a
/// new cache shape: composing it back in
/// ([`LoadedModel::generate_from_prefix`]) is exactly step 0 of
/// [`LoadedModel::generate_with_serving_config`]'s own loop, given a
/// nonzero `cached_len` and a suffix-only `next_ids` to start from rather
/// than the whole prompt at `cached_len == 0`.
///
/// Plain host buffers throughout (`LayerCache`'s own field
/// list) -- the two-range decode path never registers a named,
/// device-resident buffer for the KV cache the way
/// `LoadedModel::resident_names`'s STATIC weights do (only re-uploads it
/// as an ordinary named block every step, `run_decode_loop_observed_seeded`'s
/// own `named_blocks.extend(kv_pad_scratch...)` call). Releasing this state
/// is therefore exactly Rust's own default `Drop` for a `Vec` -- there is
/// no device identity to unregister the way [`LoadedModel`]'s own `Drop`
/// must, so this type carries none.
pub struct PrefixState {
    pub(super) ids: Vec<u32>,
    pub(super) layer_caches: Vec<LayerCacheState>,
    pub(super) cached_len: usize,
}

impl PrefixState {
    /// The number of prompt/generated tokens this state's own KV cache
    /// covers -- [`LoadedModel::generate_from_prefix`]'s own resume point.
    #[must_use]
    pub fn len(&self) -> usize {
        self.cached_len
    }

    /// `true` for a prefix that cached zero tokens -- never actually
    /// produced by [`LoadedModel::prefill_prefix`] against a non-empty
    /// prompt, but a real state a caller could still reach by prefilling
    /// an empty string.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.cached_len == 0
    }
}

/// This call's own [`Op::Input`] names for one layer's cache, matching
/// [`LayerCacheState`]'s discriminant one-to-one -- built once per
/// [`LoadedModel::run_decode_loop`] call (never per step) since layer kind
/// and layer index never change within a call.
pub(super) enum LayerCacheNames {
    Attention {
        k_even: String,
        k_odd: String,
        v: String,
    },
    DenseAttention {
        k_first: String,
        k_second: String,
        k_pass: String,
        v: String,
    },
    Ssm {
        conv_history: String,
        state: String,
        stage_history: Option<String>,
    },
    ShortConv {
        history: String,
        roll_indices: String,
    },
    /// the E2B checkpoint's cross-layer shared-KV layer -- declares no
    /// `Op::Input` leaf at all (`DeclaredCacheKind::SharedFromLayer`'s own
    /// doc), so this variant carries no names to feed at step time.
    SharedFromLayer,
}

/// Which of the three per-layer cache shapes a layer's `Op::Input` leaves
/// actually declare, at `layer` -- [`LayerCacheNames`]/[`LayerCacheState`]
/// are now built FROM this, not from [`LayerCacheRoots`]'s own
/// discriminant. A config-edited descriptor can
/// tag that enum inconsistently with the ops it actually emitted (copy a
/// [`DenseAttentionRoots`] tuple into the wrong variant, drop the
/// `k_pass` leaf); the program's own declared leaf names cannot lie about
/// what the decode loop must feed, so they are the single source of truth
/// this type is derived from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum DeclaredCacheKind {
    Attention,
    DenseAttention,
    ShortConv,
    Ssm,
    /// the E2B checkpoint's cross-layer shared-KV layer
    /// ([`LayerCacheRoots::SharedFromLayer`]'s own doc): this layer
    /// declares NO `kv_cache.{layer}.*`/`ssm_cache.{layer}.*` `Op::Input`
    /// leaves at all, by design -- its `K`/`V` are a donor layer's
    /// already-declared leaves, read a second time in-graph. The one
    /// `DeclaredCacheKind` a layer resolves to when
    /// [`declared_cache_kind`] finds none of the other three shapes AND
    /// `self.layer_roots` says this layer is bound `SharedFromLayer`.
    SharedFromLayer,
}

impl DeclaredCacheKind {
    pub(super) fn label(self) -> &'static str {
        match self {
            Self::Attention => "kv_cache.{layer}.{k_even,k_odd,v}",
            Self::DenseAttention => "kv_cache.{layer}.{k_first,k_second,k_pass,v}",
            Self::ShortConv => "shortconv_cache.{layer}.{history,roll_indices}",
            Self::Ssm => "ssm_cache.{layer}.{conv_history,state}",
            Self::SharedFromLayer => "(none -- reads a donor layer's own leaves)",
        }
    }

    /// The `Op::Input` leaf-name templates a program must declare for a
    /// layer bound to this kind -- the exact set
    /// [`declared_layer_cache_names_and_widths`] fills in `{layer}` from,
    /// surfaced verbatim in [`InteropError::LayerCacheLeavesMissing`] so
    /// the error names precisely what the architecture's `bind` failed to
    /// emit. Empty for [`Self::SharedFromLayer`] -- this layer must
    /// declare none, not "declares them differently".
    pub(super) fn expected_leaf_templates(self) -> &'static [&'static str] {
        match self {
            Self::Attention => &[
                "kv_cache.{layer}.k_even",
                "kv_cache.{layer}.k_odd",
                "kv_cache.{layer}.v",
            ],
            Self::DenseAttention => &[
                "kv_cache.{layer}.k_first",
                "kv_cache.{layer}.k_second",
                "kv_cache.{layer}.k_pass",
                "kv_cache.{layer}.v",
            ],
            Self::ShortConv => &[
                "shortconv_cache.{layer}.history",
                "shortconv_cache.{layer}.roll_indices",
            ],
            Self::Ssm => &["ssm_cache.{layer}.conv_history", "ssm_cache.{layer}.state"],
            Self::SharedFromLayer => &[],
        }
    }
}

/// Probes `program_input_names` (every `Op::Input` name this call's own
/// program declares, collected once) for `layer`'s cache leaves -- checks
/// the widest/most specific shape (`DenseAttention`'s 4-wide `k_first`)
/// before the narrower ones so a layer that happens to declare both would
/// still resolve unambiguously. `None` when `layer` declares no recognized
/// cache leaf at all (a non-cached layer, or a name this function's own
/// three prefixes do not cover).
pub(super) fn declared_cache_kind(
    program_input_names: &BTreeSet<&str>,
    layer: usize,
) -> Option<DeclaredCacheKind> {
    if program_input_names.contains(alloc::format!("kv_cache.{layer}.k_first").as_str()) {
        Some(DeclaredCacheKind::DenseAttention)
    } else if program_input_names.contains(alloc::format!("kv_cache.{layer}.k_even").as_str()) {
        Some(DeclaredCacheKind::Attention)
    } else if program_input_names
        .contains(alloc::format!("shortconv_cache.{layer}.history").as_str())
    {
        Some(DeclaredCacheKind::ShortConv)
    } else if program_input_names
        .contains(alloc::format!("ssm_cache.{layer}.conv_history").as_str())
    {
        Some(DeclaredCacheKind::Ssm)
    } else {
        None
    }
}

/// The stage's conv-history leaf name for `layer`: `Some` exactly when
/// `roots` carries the stage's conv input and the program declares the leaf.
/// Either alone is a bind defect -- the decode loop would never feed a
/// declared stage leaf, or feed one no op reads.
///
/// # Errors
///
/// [`InteropError::StageHistoryLeafMismatch`] naming the layer when the two
/// disagree.
pub(super) fn stage_history_leaf(
    program_input_names: &BTreeSet<&str>,
    roots: &LayerCacheRoots,
    layer: usize,
) -> Result<Option<String>, InteropError> {
    let leaf = alloc::format!("ple_cache.{layer}.conv_history");
    let declares = program_input_names.contains(leaf.as_str());
    let carries = matches!(
        roots,
        LayerCacheRoots::Ssm {
            stage_conv_input: Some(_),
            ..
        }
    );
    if declares != carries {
        return Err(InteropError::StageHistoryLeafMismatch {
            layer,
            carries,
            declares,
        });
    }
    Ok(declares.then_some(leaf))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod stage_history_tests {
    use super::*;

    fn stage_program(layer: usize) -> Vec<Op> {
        let dtype = crate::transform::DEFAULT_PLAIN_DTYPE;
        vec![Op::Input {
            dtype,
            shape: vec![Extent::Static(2), Extent::Static(3)],
            name: Some(alloc::format!("ple_cache.{layer}.conv_history")),
        }]
    }

    fn stage_roots(stage_conv_input: Option<NodeId>) -> LayerCacheRoots {
        LayerCacheRoots::Ssm {
            qkv_mixed: NodeId(0),
            state_out: NodeId(0),
            per_position_state_out: Vec::new(),
            stage_conv_input,
        }
    }

    #[test]
    fn a_stage_layer_feeds_a_zeroed_stage_history_by_name() {
        let layer = 3;
        let leaf = alloc::format!("ple_cache.{layer}.conv_history");
        let program = stage_program(layer);
        let names = LayerCacheNames::Ssm {
            conv_history: String::from("conv"),
            state: String::from("state"),
            stage_history: Some(leaf.clone()),
        };
        let LayerPadRowWidths::Ssm {
            stage_history_len, ..
        } = layer_pad_row_widths(&program, &names)
        else {
            panic!("an ssm name set sizes an ssm row");
        };
        assert_eq!(stage_history_len, 2 * 3, "the leaf's total elements");

        let cache = SsmLayerCache::new(0, 0, stage_history_len);
        assert_eq!(cache.stage_history.as_slice(), [0.0; 6]);
        let blocks: Vec<_> = cache.named_blocks("conv", "state", Some(&leaf)).collect();
        assert_eq!(blocks.len(), 3);
        assert_eq!(blocks[2].0, leaf.as_str());

        let absent = LayerCacheNames::Ssm {
            conv_history: String::from("conv"),
            state: String::from("state"),
            stage_history: None,
        };
        let LayerPadRowWidths::Ssm {
            stage_history_len, ..
        } = layer_pad_row_widths(&program, &absent)
        else {
            panic!("an ssm name set sizes an ssm row");
        };
        assert_eq!(stage_history_len, 0, "an absent leaf has no length");
        assert_eq!(cache.named_blocks("conv", "state", None).count(), 2);
    }

    #[test]
    fn chunked_and_one_shot_agree_through_the_stage_history() {
        let program = stage_program(1);
        let names = LayerCacheNames::Ssm {
            conv_history: String::from("conv"),
            state: String::from("state"),
            stage_history: Some(String::from("ple_cache.1.conv_history")),
        };
        let (stage_history_len, stage_history_row) =
            layer_pad_row_widths(&program, &names).stage_history_shape();
        assert_eq!(stage_history_row, 3, "the leaf's dim 1 is the row width");
        let positions: Vec<_> = core::iter::successors(Some(0.5), |value| Some(value + 0.5))
            .take(7 * stage_history_row)
            .collect();

        let mut one_shot: SsmLayerCache = SsmLayerCache::new(0, 0, stage_history_len);
        one_shot.advance_stage_history(&positions, stage_history_len);
        let mut chunked: SsmLayerCache = SsmLayerCache::new(0, 0, stage_history_len);
        chunked.advance_stage_history(&positions[..3 * stage_history_row], stage_history_len);
        chunked.advance_stage_history(&positions[3 * stage_history_row..], stage_history_len);

        assert_eq!(
            chunked.stage_history.as_slice(),
            one_shot.stage_history.as_slice()
        );
        assert_eq!(chunked.stage_history.as_slice().len(), stage_history_len);
    }

    #[test]
    fn a_stage_history_left_at_zero_differs() {
        let stage_history_len = 6;
        let mut advanced: SsmLayerCache = SsmLayerCache::new(0, 0, stage_history_len);
        advanced.advance_stage_history(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], stage_history_len);
        let zeroed: SsmLayerCache = SsmLayerCache::new(0, 0, stage_history_len);

        let beyond: Vec<_> = advanced
            .stage_history
            .as_slice()
            .iter()
            .zip(zeroed.stage_history.as_slice())
            .filter(|(advanced, zeroed)| (*advanced - *zeroed).abs() > 0.0)
            .collect();
        assert!(
            !beyond.is_empty(),
            "a history left at zero must differ from the advanced one"
        );
    }

    #[test]
    fn a_stage_root_without_its_history_leaf_is_refused() {
        let layer = 5;
        let leaf = alloc::format!("ple_cache.{layer}.conv_history");
        let declared: BTreeSet<&str> = core::iter::once(leaf.as_str()).collect();
        let undeclared = BTreeSet::new();

        let missing_leaf = stage_history_leaf(&undeclared, &stage_roots(Some(NodeId(0))), layer)
            .expect_err("a stage root needs its declared leaf");
        assert!(
            matches!(
                missing_leaf,
                InteropError::StageHistoryLeafMismatch {
                    layer: 5,
                    carries: true,
                    declares: false
                }
            ),
            "{missing_leaf:?}"
        );

        let missing_root = stage_history_leaf(&declared, &stage_roots(None), layer)
            .expect_err("a declared leaf needs its stage root");
        assert!(
            matches!(
                missing_root,
                InteropError::StageHistoryLeafMismatch {
                    layer: 5,
                    carries: false,
                    declares: true
                }
            ),
            "{missing_root:?}"
        );

        assert_eq!(
            stage_history_leaf(&declared, &stage_roots(Some(NodeId(0))), layer)
                .expect("both present"),
            Some(leaf)
        );
        assert_eq!(
            stage_history_leaf(&undeclared, &stage_roots(None), layer).expect("both absent"),
            None
        );
    }
}

/// [`LayerCacheRoots`]'s own discriminant, read back as a
/// [`DeclaredCacheKind`] so it can be compared against
/// [`declared_cache_kind`]'s program-derived answer for the same layer.
pub(super) fn bound_cache_kind(roots: &LayerCacheRoots) -> DeclaredCacheKind {
    match roots {
        LayerCacheRoots::Attention(_) => DeclaredCacheKind::Attention,
        LayerCacheRoots::DenseAttention(_) => DeclaredCacheKind::DenseAttention,
        LayerCacheRoots::ShortConv { .. } => DeclaredCacheKind::ShortConv,
        LayerCacheRoots::Ssm { .. } => DeclaredCacheKind::Ssm,
        LayerCacheRoots::SharedFromLayer(_) => DeclaredCacheKind::SharedFromLayer,
    }
}

/// `name`'s own declared [`Op::Input`] shape, read back out of the program
/// that emitted it, collapsed to the flat element count one cached
/// position occupies -- every `kv_cache.{layer}.*` leaf is
/// `[Extent::Symbolic(KV_BOUND), heads, width]`
/// (`proxima_tensor::spec`'s `append_gated_attention_layer`/
/// `append_gqa_cached_layer` own `input_leaf` calls for these exact
/// names), so the row width [`KvPadShape`]/[`DenseAttentionPadShape`]
/// need is the PRODUCT of every extent after the leading symbolic
/// bound-extent slot, not a single dimension. This is the single source of
/// truth those two shapes size their scratch buffers from -- never
/// `ModelHparams`/[`crate::lowering::step_state`]
/// scalars a bind may leave zero or unset -- the real defect this
/// function replaces: `LoadedModel` used to carry a single model-wide
/// `gated_attention_head_dim: Option<u32>`, read from a hook whose
/// default is `None`, silently sizing every `DenseAttention`
/// layer's `v`/`k_pass` scratch to zero for any family that left it unset.
///
/// `None` when `name` is not declared at all, or when the program declared
/// it with an unexpected shape (fewer than two dimensions, or a second
/// symbolic extent) -- [`layer_pad_row_widths`] reads either case as row
/// width `0`, which the `fill`-time [`crate::error::InteropError::CacheScratchShapeMismatch`]
/// check then catches as soon as a real, nonzero-length cache actually
/// needs to copy into it.
pub(super) fn cache_leaf_row_elements(program: &[Op], name: &str) -> Option<usize> {
    let shape = program.iter().find_map(|op| match op {
        Op::Input {
            name: Some(leaf_name),
            shape,
            ..
        } if leaf_name == name => Some(shape.as_slice()),
        _ => None,
    })?;
    let (_bound_extent, row_dims) = shape.split_first()?;
    row_dims
        .iter()
        .try_fold(1usize, |product, extent| match extent {
            Extent::Static(value) => Some(product * (*value as usize)),
            Extent::Symbolic(_) => None,
        })
}

/// The `Extent::Symbolic` slot `name`'s leading (cached-row) extent is
/// bounded by -- [`crate::symbols::KV_BOUND`] for a full layer's cache leaf,
/// [`crate::symbols::SLIDING_KV_BOUND`] for a ring layer's. The program is the one
/// source of which layers are rings, the way [`cache_leaf_row_elements`] is
/// the one source of row width. `None` when `name` is not declared or its
/// leading extent is static.
pub(super) fn cache_leaf_bound_slot(program: &[Op], name: &str) -> Option<u16> {
    program.iter().find_map(|op| match op {
        Op::Input {
            name: Some(leaf_name),
            shape,
            ..
        } if leaf_name == name => match shape.first() {
            Some(Extent::Symbolic(slot)) => Some(*slot),
            _ => None,
        },
        _ => None,
    })
}

/// `name`'s own declared [`Op::Input`] shape, collapsed to its flat total
/// element count -- unlike [`cache_leaf_row_elements`], every dimension
/// counts (an SSM cache leaf like `ssm_cache.{layer}.conv_history`,
/// `[Static(d_conv-1), Static(qkv_dim)]`, has no growing bound-extent slot
/// the way a KV cache leaf does: it is a fixed-size rolling window from the
/// first decode step onward, so the leading dim is real window depth, not
/// something to skip). This is the single source of truth
/// [`layer_pad_row_widths`]'s own `Ssm` arm sizes
/// [`SsmLayerCache::new`]/[`SsmLayerCache::advance`] from -- never
/// [`crate::lowering::step_state`]'s `ssm_shape`, which a family with no
/// recurrent layers leaves `None` (the real defect this
/// function replaces, the `Ssm` sibling of [`cache_leaf_row_elements`]'s own
/// doc on the `DenseAttention` case).
///
/// `None` when `name` is not declared at all, or when the program declared
/// it with any symbolic extent -- [`layer_pad_row_widths`] reads either case
/// as `0`, caught by the same `fill`-time bounds check every other leaf
/// shape mismatch is.
pub(super) fn cache_leaf_total_elements(program: &[Op], name: &str) -> Option<usize> {
    let shape = program.iter().find_map(|op| match op {
        Op::Input {
            name: Some(leaf_name),
            shape,
            ..
        } if leaf_name == name => Some(shape.as_slice()),
        _ => None,
    })?;
    shape
        .iter()
        .try_fold(1usize, |product, extent| match extent {
            Extent::Static(value) => Some(product * (*value as usize)),
            Extent::Symbolic(_) => None,
        })
}

/// [`KvPadShape`]/[`DenseAttentionPadShape`]'s own row widths for one
/// layer, read once (`self.program` never changes for the lifetime of a
/// decode call) rather than re-derived from architecture scalars every
/// step -- see [`cache_leaf_row_elements`]'s own doc for why this is the
/// authoritative source.
pub(super) enum LayerPadRowWidths {
    Attention {
        even_odd_row: usize,
        v_row: usize,
    },
    DenseAttention {
        even_odd_row: usize,
        pass_row: usize,
        v_row: usize,
    },
    ShortConv {
        history_len: usize,
        roll_indices_len: usize,
    },
    /// [`SsmLayerCache::new`]/[`SsmLayerCache::advance`]'s own initial and
    /// steady-state window sizes -- the flat element count of
    /// `ssm_cache.{layer}.conv_history`/`.state` as the program itself
    /// declared them ([`cache_leaf_total_elements`]), never
    /// [`crate::lowering::step_state`]'s `ssm_shape`.
    Ssm {
        conv_history_len: usize,
        state_len: usize,
        stage_history_len: usize,
        stage_history_row: usize,
    },
    /// the E2B checkpoint's cross-layer shared-KV layer -- no leaf, no row width.
    SharedFromLayer,
}

impl LayerPadRowWidths {
    /// the stage history's window length and one appended row's width, both
    /// zero for a layer with no stage leaf.
    pub(super) fn stage_history_shape(&self) -> (usize, usize) {
        match self {
            Self::Ssm {
                stage_history_len,
                stage_history_row,
                ..
            } => (*stage_history_len, *stage_history_row),
            _ => (0, 0),
        }
    }
}

/// Builds [`LayerPadRowWidths`] for one layer from its own
/// [`LayerCacheNames`] leaf names, looking each one's declared shape up in
/// `program`. A leaf [`cache_leaf_row_elements`] cannot resolve (not
/// declared, or an unexpected shape) reads as row width `0` here --
/// deliberately, not a setup-time error: `0` reproduces exactly the
/// starting state a genuinely absent leaf already left this scratch buffer
/// in before this function existed, so the SAME `fill`-time bounds check
/// ([`InteropError::CacheScratchShapeMismatch`]) catches it, at the point
/// the mismatch actually matters, instead of two divergent error paths for
/// what is the same defect.
pub(super) fn layer_pad_row_widths(program: &[Op], names: &LayerCacheNames) -> LayerPadRowWidths {
    match names {
        LayerCacheNames::Attention { k_even, v, .. } => LayerPadRowWidths::Attention {
            even_odd_row: cache_leaf_row_elements(program, k_even).unwrap_or(0),
            v_row: cache_leaf_row_elements(program, v).unwrap_or(0),
        },
        LayerCacheNames::DenseAttention {
            k_first, k_pass, v, ..
        } => LayerPadRowWidths::DenseAttention {
            even_odd_row: cache_leaf_row_elements(program, k_first).unwrap_or(0),
            pass_row: cache_leaf_row_elements(program, k_pass).unwrap_or(0),
            v_row: cache_leaf_row_elements(program, v).unwrap_or(0),
        },
        LayerCacheNames::ShortConv {
            history,
            roll_indices,
        } => LayerPadRowWidths::ShortConv {
            history_len: cache_leaf_total_elements(program, history).unwrap_or(0),
            roll_indices_len: cache_leaf_total_elements(program, roll_indices).unwrap_or(0),
        },
        LayerCacheNames::Ssm {
            conv_history,
            state,
            stage_history,
        } => LayerPadRowWidths::Ssm {
            conv_history_len: cache_leaf_total_elements(program, conv_history).unwrap_or(0),
            state_len: cache_leaf_total_elements(program, state).unwrap_or(0),
            stage_history_len: stage_history
                .as_deref()
                .and_then(|name| cache_leaf_total_elements(program, name))
                .unwrap_or(0),
            stage_history_row: stage_history
                .as_deref()
                .and_then(|name| cache_leaf_row_elements(program, name))
                .unwrap_or(0),
        },
        LayerCacheNames::SharedFromLayer => LayerPadRowWidths::SharedFromLayer,
    }
}

/// Where one step sits in the caches: the positions already cached, and the
/// bucketed extent the program's full-attention slot resolves to
/// ([`crate::symbols::KV_BOUND`]). Both are read together by every layer's
/// fill: a full layer pads to `bound_extent`, a ring layer unrolls its
/// `cached_len`-relative window. `device_resident` flags the layers whose rows
/// live on the device (`DeviceKv`), which fill nothing and name empty blocks;
/// `device_codec` is the packed codec those blocks carry when the device cache
/// is not f32 (`DeviceKv::cache_codec`), so the planner binds the placed leaf
/// with that element type. An empty block is enough: a placed input is never
/// shape-checked and its bytes live in the placed buffer.
#[derive(Debug, Clone, Copy)]
pub(super) struct KvStep<'resident> {
    pub(super) cached_len: usize,
    pub(super) bound_extent: usize,
    pub(super) device_resident: &'resident [bool],
    pub(super) device_codec: (Option<Codec>, Option<Codec>),
}

/// One step's KV-cache `Op::Input` leaves, named and padded off whatever
/// [`LayerCacheNames`]/[`LayerCacheState`]/[`LayerPadRowWidths`] this call's
/// own layers declared -- the ONE place either
/// [`LoadedModel::run_decode_loop_observed_seeded`] (a growing cache,
/// `kv_pad_scratch` reused across steps) or
/// [`LoadedModel::forward_node_values_on_backend`] (a fresh, empty cache,
/// one shot) turns cache state into named blocks, so a program's
/// own leaf names (`k_first`/`k_second`/`k_pass` in place of
/// `k_even`/`k_odd`) are fed identically by both callers. Two passes over
/// the same `layer`/`cache` pairing, not one interleaved pass: see this
/// function's own former call-site comment (now here) on why
/// `KvPadScratch::named_blocks`'s borrow of `kv_pad_scratch[layer]` forces
/// fill-then-emit rather than an interleaved loop.
///
/// # Errors
///
/// Whatever [`KvPadScratch::fill`]/[`DenseAttentionPadScratch::fill`]
/// can fail with.
pub(super) fn push_kv_named_blocks<'call>(
    cache_names: &'call [LayerCacheNames],
    layer_caches: &'call mut [LayerCacheState],
    layer_row_widths: &[LayerPadRowWidths],
    step: KvStep,
    kv_pad_scratch: &'call mut [KvPadScratch],
    dense_attention_pad_scratch: &'call mut [DenseAttentionPadScratch],
    index: Option<&'call super::pooled_cache::IndexBatch>,
    named_blocks: &mut Vec<(&'call str, QuantizedBlock<'call>)>,
) -> Result<(), InteropError> {
    let KvStep {
        cached_len,
        bound_extent: kv_bound_extent,
        device_resident,
        device_codec,
    } = step;
    for (layer, cache) in layer_caches.iter_mut().enumerate() {
        match (cache, &layer_row_widths[layer]) {
            (
                LayerCacheState::Attention(cache),
                LayerPadRowWidths::Attention {
                    even_odd_row,
                    v_row,
                },
            ) => {
                let shape = KvPadShape::for_cache(cache, kv_bound_extent, *even_odd_row, *v_row);
                if device_resident.get(layer).copied().unwrap_or(false) {
                    // A later host read can follow a full device writeback.
                    kv_pad_scratch[layer].decoded.fill(0);
                    continue;
                }
                kv_pad_scratch[layer].fill(
                    cache,
                    &shape,
                    layer,
                    cached_len,
                    (device_codec.0.is_some(), device_codec.1.is_some()),
                )?;
            }
            (
                LayerCacheState::DenseAttention(cache),
                LayerPadRowWidths::DenseAttention {
                    even_odd_row,
                    pass_row,
                    v_row,
                },
            ) => {
                let shape = DenseAttentionPadShape {
                    bound_extent: kv_bound_extent,
                    even_odd_row: *even_odd_row,
                    pass_row: *pass_row,
                    v_row: *v_row,
                };
                if device_resident.get(layer).copied().unwrap_or(false) {
                    dense_attention_pad_scratch[layer].decoded.fill(0);
                    continue;
                }
                let scratch = &mut dense_attention_pad_scratch[layer];
                if cache.prepare_host_planes(&shape)? {
                    scratch.decoded.fill(0);
                } else {
                    scratch.fill(cache, &shape, layer)?;
                }
            }
            (LayerCacheState::ShortConv(_), LayerPadRowWidths::ShortConv { .. }) => {}
            (LayerCacheState::Ssm(_), LayerPadRowWidths::Ssm { .. }) => {}
            (LayerCacheState::SharedFromLayer, LayerPadRowWidths::SharedFromLayer) => {}
            _ => unreachable!(
                "layer_row_widths built from the same cache_names as layer_caches, in lockstep"
            ),
        }
    }
    if let Some(batch) = index {
        batch.feed(layer_caches, cached_len, named_blocks)?;
    }
    for (layer, names) in cache_names.iter().enumerate() {
        match (names, &layer_caches[layer], &layer_row_widths[layer]) {
            (
                LayerCacheNames::Attention { k_even, k_odd, v },
                LayerCacheState::Attention(cache),
                LayerPadRowWidths::Attention {
                    even_odd_row,
                    v_row,
                },
            ) => {
                let shape = KvPadShape::for_cache(cache, kv_bound_extent, *even_odd_row, *v_row);
                if device_resident.get(layer).copied().unwrap_or(false) {
                    let resident_leaf = |codec: Option<Codec>| {
                        codec.map_or(QuantizedBlock::Float32(&[]), |codec| {
                            QuantizedBlock::Packed { codec, bytes: &[] }
                        })
                    };
                    let (key_codec, value_codec) = device_codec;
                    named_blocks.extend([
                        (k_even.as_str(), resident_leaf(key_codec)),
                        (k_odd.as_str(), resident_leaf(key_codec)),
                        (v.as_str(), resident_leaf(value_codec)),
                    ]);
                    continue;
                }
                named_blocks.extend(kv_pad_scratch[layer].named_blocks(k_even, k_odd, v, &shape)?);
            }
            (
                LayerCacheNames::DenseAttention {
                    k_first,
                    k_second,
                    k_pass,
                    v,
                },
                LayerCacheState::DenseAttention(cache),
                LayerPadRowWidths::DenseAttention {
                    even_odd_row,
                    pass_row,
                    v_row,
                },
            ) => {
                if device_resident.get(layer).copied().unwrap_or(false) {
                    let resident_leaf = QuantizedBlock::Float32(&[]);
                    named_blocks.extend([
                        (k_first.as_str(), resident_leaf),
                        (k_second.as_str(), resident_leaf),
                        (k_pass.as_str(), resident_leaf),
                        (v.as_str(), resident_leaf),
                    ]);
                    continue;
                }
                let shape = DenseAttentionPadShape {
                    bound_extent: kv_bound_extent,
                    even_odd_row: *even_odd_row,
                    pass_row: *pass_row,
                    v_row: *v_row,
                };
                let scratch = &dense_attention_pad_scratch[layer];
                if let Some(planes) = cache.host_planes(&shape) {
                    let names = [k_first, k_second, k_pass, v];
                    named_blocks.extend(names.into_iter().zip(planes).map(|(name, values)| {
                        (name.as_str(), QuantizedBlock::from(values))
                    }));
                } else {
                    named_blocks.extend(scratch.named_blocks(k_first, k_second, k_pass, v, &shape));
                }
            }
            (
                LayerCacheNames::Ssm {
                    conv_history,
                    state,
                    stage_history,
                },
                LayerCacheState::Ssm(cache),
                LayerPadRowWidths::Ssm { .. },
            ) => {
                named_blocks.extend(cache.named_blocks(
                    conv_history,
                    state,
                    stage_history.as_deref(),
                ));
            }
            (
                LayerCacheNames::ShortConv {
                    history,
                    roll_indices,
                },
                LayerCacheState::ShortConv(cache),
                LayerPadRowWidths::ShortConv { .. },
            ) => {
                named_blocks.extend(cache.named_blocks(history, roll_indices));
            }
            (
                LayerCacheNames::SharedFromLayer,
                LayerCacheState::SharedFromLayer,
                LayerPadRowWidths::SharedFromLayer,
            ) => {}
            _ => unreachable!(
                "cache_names/layer_caches/layer_row_widths built from the same layer_roots, in lockstep"
            ),
        }
    }
    Ok(())
}

/// Every per-call input the cached forward program needs beyond the model
/// weights and the growing key/value cache: `ids_i32`/RoPE `cos`/`sin` for
/// only the `new` positions this call introduces, at their true absolute
/// angle (`start_position`, not 0 -- a generated token's position is
/// `cached_len`, never the start of the sequence), plus the
/// reduce-broadcast `eps` vector sized to match.
#[derive(Default)]
pub(crate) struct PositionInputs {
    pub(super) ids_i32: Vec<i32>,
    pub(crate) epsilon: Vec<f32>,
    pub(crate) cos: Vec<f32>,
    pub(crate) sin: Vec<f32>,
}

/// Builds the `ids`/`eps`/`rope_cos`/`rope_sin` step inputs every
/// architecture's builtin decode-loop leaves share. `rope_freqs`, when
/// present, is the checkpoint's own per-pair frequency-scaling factor
/// (GGUF `ROPE_FREQS`, [`crate::lowering::rope_freq_factors`])
/// that ggml divides each pair's angle by before taking `cos`/`sin` --
/// the sliding-pattern family's full/global layers are the only architecture this crate binds
/// one for (`[1.0]*64 + [1e30]*192]` on the real checkpoint: dividing by
/// `1.0` is a no-op for the first 64 pairs, and dividing by `1e30` shrinks
/// `theta` for the remaining 192 pairs to a value so far below one radian
/// that `cos` rounds to exactly `1.0f32` and `sin` rounds to a value
/// indistinguishable from `0.0f32` at any downstream precision -- the same
/// observable effect this function used to get by skipping those pairs
/// outright (`rotary_pairs` truncation, since removed: this is the
/// data-driven replacement, not an additional code path). `None` (every
/// non-sliding-pattern architecture, and the sliding-pattern family's own SWA layers via
/// `sliding_rope_table`, which never calls this function) leaves
/// every pair's angle undivided -- full rotation, this function's only
/// behaviour before `rope_freqs` existed.
///
/// `scaling` is the call's [`RopeScaling`]
/// (`LoadedModel::effective_rope_scaling`): each pair's angle is
/// `position * inv_frequency` with the inverse frequency taken from
/// [`RopeScaling::inv_frequencies`], and both `cos` and `sin` are multiplied
/// by [`RopeScaling::attention_factor`], which scales attention logits by
/// its square with no kernel change. [`RopeScaling::None`] keeps the
/// unscaled expression, so its table is bit-identical to the one this
/// function produced before scaling existed. There is no scaling-free
/// overload: a caller that wants none says [`RopeScaling::None`].
pub(crate) fn build_position_inputs(
    new_ids: &[u32],
    start_position: usize,
    head_dim: u32,
    rope_freq_base: f32,
    rms_epsilon: f32,
    rope_freqs: Option<&[f32]>,
    scaling: RopeScaling,
) -> PositionInputs {
    let plan = PositionPlan::new(head_dim, rope_freq_base, rms_epsilon, scaling);
    let mut inputs = PositionInputs::default();
    plan.batch(new_ids, &[], start_position, rope_freqs)
        .fill(&mut inputs);
    inputs
}

/// Invariants shared across prefill, verification and single-row decode.
pub(super) struct PositionPlan {
    pairs: usize,
    theta_scale: HostElement,
    rms_epsilon: HostElement,
    inv_frequencies: Option<Vec<HostElement>>,
    attention_factor: HostElement,
}

impl PositionPlan {
    pub(super) fn new(head_dim: u32, base: HostElement, rms_epsilon: HostElement, scaling: RopeScaling) -> Self {
        Self {
            pairs: head_dim as usize / 2,
            theta_scale: base.powf(-2.0 / host_from_u32(head_dim)),
            rms_epsilon,
            inv_frequencies: scaling.inv_frequencies(head_dim, base),
            attention_factor: scaling.attention_factor(),
        }
    }

    pub(super) fn batch<'a>(
        &'a self,
        ids: &'a [u32],
        draft: &'a [u32],
        start: usize,
        factors: Option<&'a [HostElement]>,
    ) -> PositionBatch<'a> {
        PositionBatch {
            plan: self,
            ids,
            draft,
            start,
            factors,
        }
    }
}

pub(super) struct PositionBatch<'a> {
    plan: &'a PositionPlan,
    ids: &'a [u32],
    draft: &'a [u32],
    start: usize,
    factors: Option<&'a [HostElement]>,
}

impl<'a> Pipe for PositionBatch<'a> {
    type In = &'a mut PositionInputs;
    type Out = ();
    type Err = core::convert::Infallible;

    fn call(&self, inputs: Self::In) -> impl core::future::Future<Output = Result<(), Self::Err>> {
        self.fill(inputs);
        core::future::ready(Ok(()))
    }
}

#[test]
fn position_inputs_reuse_storage_across_split_and_shortened_batches() {
    let plan = PositionPlan::new(4, 100., 0.125, RopeScaling::Linear { factor: 2. });
    let mut inputs = PositionInputs::default();
    let storage = |v: &PositionInputs| {
        (
            v.ids_i32.as_ptr(),
            v.epsilon.as_ptr(),
            v.cos.as_ptr(),
            v.sin.as_ptr(),
        )
    };
    let Ok(()) =
        proxima_primitives::block_on(plan.batch(&[7], &[8, 9], 4, Some(&[2.])).call(&mut inputs));
    let original = storage(&inputs);
    assert_eq!(inputs.ids_i32, [7, 8, 9]);
    assert_eq!(inputs.epsilon, [0.125; 3]);
    assert_eq!(inputs.cos.len(), 6);
    assert_eq!((inputs.cos[0], inputs.sin[0]), rope_cos_sin(1., 1.));
    assert_eq!((inputs.cos[4], inputs.sin[4]), rope_cos_sin(1.5, 1.));
    let Ok(()) = proxima_primitives::block_on(plan.batch(&[42], &[], 0, None).call(&mut inputs));
    assert_eq!(storage(&inputs), original);
    assert_eq!(inputs.ids_i32, [42]);
    assert_eq!(inputs.epsilon, [0.125]);
    assert_eq!(inputs.cos, [1., 1.]);
    assert_eq!(inputs.sin, [0., 0.]);
}

impl PositionBatch<'_> {
    fn fill(&self, inputs: &mut PositionInputs) {
        let PositionInputs {
            ids_i32,
            epsilon,
            cos,
            sin,
        } = inputs;
        let rows = self.ids.len() + self.draft.len();
        ids_i32.clear();
        ids_i32.reserve(rows);
        ids_i32.extend(self.ids.iter().chain(self.draft).map(|&id| id as i32));
        epsilon.clear();
        epsilon.resize(rows, self.plan.rms_epsilon);
        cos.clear();
        sin.clear();
        cos.reserve(rows * self.plan.pairs);
        sin.reserve(rows * self.plan.pairs);
        for offset in 0..rows {
            self.plan.rotary_row(self.start + offset, self.factors, |_, c, s| {
                cos.push(c);
                sin.push(s);
            });
        }
    }
}

impl PositionPlan {
    pub(super) fn rotary_row(
        &self,
        position: usize,
        factors: Option<&[HostElement]>,
        mut write: impl FnMut(usize, HostElement, HostElement),
    ) {
        let position = position as HostElement;
        let mut iterated_theta = position;
        for pair in 0..self.pairs {
            let mut theta = match &self.inv_frequencies {
                Some(frequencies) => position * frequencies[pair],
                None => iterated_theta,
            };
            if let Some(factor) = factors.and_then(|freqs| freqs.get(pair)) {
                theta /= factor;
            }
            let (c, s) = rope_cos_sin(theta, self.attention_factor);
            write(pair, c, s);
            iterated_theta *= self.theta_scale;
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod rope_freqs_tests {
    use super::build_position_inputs;
    use crate::rope_scaling::RopeScaling;

    /// the sliding-pattern family's real checkpoint shape: `head_dim=512` (256 pairs),
    /// `rope_freq_base=1e6`, `rope_freqs.weight = [1.0]*64 + [1e30]*192`.
    /// Confirms the data-driven division path is numerically identical to
    /// the removed `rotary_pairs = 64` truncation this replaces: pairs
    /// `0..64` (factor `1.0`, a no-op divide) carry the same real angle as
    /// an undivided full rotation, and pairs `64..256` (factor `1e30`)
    /// collapse to the truncation's own exact `cos=1, sin=0` identity pass
    /// -- `cos` rounds bit-exact to `1.0f32`, `sin` lands at float noise
    /// (`< 1e-9`) far below any value that changes a downstream matmul.
    #[test]
    fn gemma4_full_layer_rope_freqs_matches_truncation_at_pair_boundary() {
        let head_dim = 512u32;
        let rope_freq_base = 1.0e6_f32;
        let mut rope_freqs = alloc::vec![1.0f32; 64];
        rope_freqs.extend(alloc::vec![1.0e30_f32; 192]);
        let positions = [1u32, 100, 4096];

        let full_rotation = build_position_inputs(
            &positions,
            0,
            head_dim,
            rope_freq_base,
            1e-5,
            None,
            RopeScaling::None,
        );
        let scaled = build_position_inputs(
            &positions,
            0,
            head_dim,
            rope_freq_base,
            1e-5,
            Some(&rope_freqs),
            RopeScaling::None,
        );

        let pairs = head_dim as usize / 2;
        for offset in 0..positions.len() {
            for pair in 0..64 {
                let index = offset * pairs + pair;
                assert_eq!(
                    scaled.cos[index], full_rotation.cos[index],
                    "factor 1.0 must be a no-op divide for pair {pair} at offset {offset}"
                );
                assert_eq!(
                    scaled.sin[index], full_rotation.sin[index],
                    "factor 1.0 must be a no-op divide for pair {pair} at offset {offset}"
                );
            }
            for pair in 64..pairs {
                let index = offset * pairs + pair;
                assert_eq!(
                    scaled.cos[index], 1.0f32,
                    "factor 1e30 must round cos to exactly 1.0 for pair {pair} at offset {offset}"
                );
                assert!(
                    scaled.sin[index].abs() < 1e-9,
                    "factor 1e30 must collapse sin to float noise for pair {pair} at offset \
                     {offset}, got {}",
                    scaled.sin[index]
                );
            }
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod yarn_rope_table_tests {
    use super::build_position_inputs;
    use crate::rope_scaling::RopeScaling;

    const HEAD_DIM: u32 = 128;
    const ROPE_BASE: f32 = 1_000_000.0;
    const ATTENTION_FACTOR: f64 = 1.138_629_436_111;
    const TWO_F32_ROUNDINGS_AT_UNIT: f64 = 1.0 / 4_194_304.0;

    /// `yarn-worked-example.md`'s scaled cos/sin table: (position, pair,
    /// theta, cos x af, sin x af) for Qwen3-8B's `YaRN` (base 1e6, dim 128,
    /// factor 4, original 32768), 5 pairs at each of the two long positions.
    const CELLS: [(usize, usize, f64, f64, f64); 10] = [
        (32_767, 0, 32_767.0, 1.118_433_966_337, 0.213_500_481_795),
        (
            32_767,
            20,
            436.954_967_656_207,
            -1.096_280_897_338,
            -0.307_644_578_868,
        ),
        (
            32_767,
            30,
            34.875_916_231_660,
            -1.081_400_139_014,
            -0.356_441_765_391,
        ),
        (
            32_767,
            40,
            1.456_722_027_495,
            0.129_606_833_300,
            1.131_229_004_905,
        ),
        (
            32_767,
            63,
            0.010_165_437_478,
            1.138_570_605_843,
            0.011_574_466_996,
        ),
        (
            131_071,
            0,
            131_071.0,
            -0.931_380_090_655,
            -0.654_987_114_049,
        ),
        (
            131_071,
            20,
            1_747.859_876_267_791,
            0.481_312_027_679,
            1.031_899_086_533,
        ),
        (
            131_071,
            30,
            139.506_858_009_580,
            0.329_971_771_655,
            1.089_768_609_699,
        ),
        (
            131_071,
            40,
            5.827_021_480_935,
            1.022_203_394_571,
            -0.501_574_733_118,
        ),
        (
            131_071,
            63,
            0.040_662_680_614,
            1.137_688_230_341,
            0.046_286_967_077,
        ),
    ];

    fn table_at(position: usize) -> (alloc::vec::Vec<f32>, alloc::vec::Vec<f32>) {
        let inputs = build_position_inputs(
            &[0u32],
            position,
            HEAD_DIM,
            ROPE_BASE,
            1e-6,
            None,
            RopeScaling::yarn(4.0, 32_768),
        );
        (inputs.cos, inputs.sin)
    }

    /// The tolerance the worked example derives: two f32 roundings of theta
    /// (`inv_freq` and the position product, `|theta| x 2^-22` together)
    /// carried through a unit-slope sin/cos and scaled by the attention
    /// factor, plus 1e-6 for the f32 cos/sin itself.
    fn tolerance(theta: f64) -> f64 {
        theta.abs() * TWO_F32_ROUNDINGS_AT_UNIT * ATTENTION_FACTOR + 1e-6
    }

    #[test]
    fn yarn_scaled_rope_table_matches_the_worked_example_cells() {
        let (position_zero_cos, position_zero_sin) = table_at(0);
        for pair in 0..64 {
            assert!(
                (f64::from(position_zero_cos[pair]) - 1.138_629_436_109).abs() <= 1e-6,
                "position 0 pair {pair}: cos must be the attention factor"
            );
            assert!(
                f64::from(position_zero_sin[pair]).abs() <= 1e-6,
                "position 0 pair {pair}: sin must be zero"
            );
        }

        for (position, pair, theta, expected_cos, expected_sin) in CELLS {
            let (cos, sin) = table_at(position);
            let bound = tolerance(theta);
            let cos_error = (f64::from(cos[pair]) - expected_cos).abs();
            let sin_error = (f64::from(sin[pair]) - expected_sin).abs();
            assert!(
                cos_error <= bound,
                "position {position} pair {pair}: cos error {cos_error} exceeds {bound}"
            );
            assert!(
                sin_error <= bound,
                "position {position} pair {pair}: sin error {sin_error} exceeds {bound}"
            );
        }
    }
}

/// The fully-supported [`ServingConfig`]: every knob [`apply_serving_config`]
/// accepts today, `F32` key/value cache storage (the only precision the
/// cached-attention reduce's shared `kv_heads` axis can cross -- see
/// `bind.rs`'s own `q8_0_quantized_key_value_cache_cannot_cross_the_weight_matmul_quantized_seam`
/// for the gap this sidesteps by construction rather than by luck).
///
/// `gpu_layers` is the caller's own backend pick threaded straight through
/// to [`ServingConfig::gpu_layers`]/[`select_backend`] -- `0` for CPU,
/// [`GPU_LAYERS_ALL`] for Metal (only valid on a `metal`-featured build,
/// `apply_serving_config`'s own gate). `math_mode` is the same kind of
/// pass-through for [`ServingConfig::math_mode`] -- present only on a
/// `metal`-featured macOS build, the same gate that field carries, since
/// [`omega::MathMode`] itself does not exist otherwise. `crate::quality`'s
/// harness is the reason this is a parameter rather than always
/// `ServingConfig::default`'s `Relaxed`: without it, `quality_report` could
/// never measure any math mode other than the compiled-in default (ROW 356).
/// Every other caller here passes [`omega::MathMode::default`] to keep its
/// own behavior exactly as it was before this parameter existed.
/// `pub(crate)` rather than private: `crate::quality`'s reference/variant
/// harness needs the identical fully-supported knob set [`Self::generate`]
/// runs, with only the backend choice left open, so it reuses this function
/// instead of hand-copying its field list.
pub(crate) fn supported_serving_config(
    gpu_layers: i32,
    #[cfg(all(feature = "metal", target_os = "macos"))] math_mode: omega::MathMode,
) -> ServingConfig<'static> {
    ServingConfig {
        kv_cache_key_quant: NumericFormat::Float32,
        kv_cache_value_quant: NumericFormat::Float32,
        flash_attention: false,
        batch_size: 0,
        ubatch_size: 0,
        gpu_layers,
        reasoning_budget: 0,
        #[cfg(all(feature = "metal", target_os = "macos"))]
        math_mode,
        ..ServingConfig::default()
    }
}

/// ROW 356's own regression: proves [`supported_serving_config`] actually
/// carries its `math_mode` argument into [`ServingConfig::math_mode`]
/// rather than the `..ServingConfig::default()` tail silently overwriting
/// it -- the exact defect the quality harness had (`generate.rs:1397` built
/// its config with `..ServingConfig::default()` and no `math_mode` field at
/// all, so every quality measurement ran `Relaxed` no matter what
/// `PROXIMA_MATH_MODE` said). Structural, no checkpoint needed: the real
/// end-to-end check is `quality::real_openchat_file::metal_vs_cpu_reports_real_drift`,
/// `#[ignore]`d because it needs a host-local model.
#[cfg(all(test, feature = "metal", target_os = "macos"))]
#[allow(clippy::unwrap_used, clippy::expect_used)]
pub(super) mod supported_serving_config_tests {
    use super::supported_serving_config;

    #[test]
    pub(super) fn threads_the_requested_math_mode_into_the_serving_config() {
        let safe_config = supported_serving_config(0, omega::MathMode::Safe);
        let fast_config = supported_serving_config(0, omega::MathMode::Fast);

        assert_eq!(safe_config.math_mode, omega::MathMode::Safe);
        assert_eq!(fast_config.math_mode, omega::MathMode::Fast);
    }
}

/// `ServingConfig::gpu_layers` (`-ngl`, `serving.rs`) is this crate's
/// existing GPU-offload knob, so backend selection reads it rather than a
/// second mechanism -- `0` (cpu-only, [`supported_serving_config`]'s own
/// default) selects [`Engine::Cpu`]; [`GPU_LAYERS_ALL`] (`-ngl all`)
/// selects [`Engine::Gpu`]. `apply_serving_config` rejects every other
/// value before a forward ever runs, so those are the only two this match
/// needs to distinguish.
#[cfg(feature = "gpu")]
pub(super) fn select_backend(config: &ServingConfig) -> Engine {
    if config.gpu_layers == GPU_LAYERS_ALL {
        Engine::Gpu
    } else {
        Engine::Cpu
    }
}

// `dequantize_unsupported_metal_weights`/`resolve_packed_block` (the
// per-call "convert this packed weight back to f32 because Metal has no
// unpack kernel for it yet" step) were deleted here: `Q4_K`/`Q5_K`/`Q6_K`
// -- every packed codec this checkpoint's weights actually carry -- now
// all stay packed straight to the GPU (`omega::msl::Q5K_UNPACK_MSL` is the
// row-blocked kernel `Q5_K` was still missing), so the conversion step had
// zero remaining callers. `named_blocks` below pushes `*block` directly,
// the same value this mechanism always resolved to once its lookup found
// nothing to convert.

/// Everything a decode step needs to actually run the program that is
/// backend-specific: which [`Engine`] to run it on, and the reusable state
/// each call to [`Self::evaluate`] persists across steps. Owns the plan
/// cache directly rather than through a trait object -- [`Engine`] is
/// already a closed, non-`dyn` enum (`omega::backend`'s own doc), and this
/// struct's whole job is picking one arm of it once per
/// [`LoadedModel::generate_with_serving_config`] call. This crate never links
/// `wgpu-backend`, so `Engine::Gpu` here always resolves to the Metal driver
/// through [`omega::backend::GpuDriver::for_target`].
/// [`BackendRuntime::math_mode`]/[`BackendRuntime::numeric_policy`]/
/// [`BackendRuntime::dispatch_type`] -- the three `ServingConfig` knobs
/// [`BackendRuntime::build_placed_plan`] applies together, in this order,
/// to every freshly built [`omega::metal::Plan`]. A parameter struct
/// rather than three positional arguments: every caller already copies
/// all three off `self` in one statement before the plan-cache build
/// closure, so one reference at the call site says what was already true
/// by convention, and keeps `build_placed_plan` under clippy's
/// `too_many_arguments` threshold without an `#[allow]`.
#[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct PlanNumerics<'config> {
    pub(super) math_mode: omega::metal::MathMode,
    pub(super) numeric_policy: proxima_numeric::NumericPolicy,
    pub(super) dense_mma_input_layout: Option<omega::config::DenseMmaInputLayout>,
    pub(super) dispatch_type: omega::metal::DispatchType,
    #[cfg(feature = "metal-attn-variants")]
    pub(super) attention_variant: Option<omega::AttentionVariant>,
    /// `ServingConfig::plan_time_constants` -- [`BackendRuntime::build_placed_plan`]'s
    /// own doc for how this reaches [`omega::metal::Plan::mark_plan_time_constants_resident`].
    pub(super) plan_time_constants: bool,
    /// `ServingConfig::command_buffer_chunks` -- reaches
    /// [`omega::metal::Plan::command_buffer_chunks`] through
    /// `omega::backend::Submission`, created with the plan like
    /// `dispatch_type` above.
    pub(super) command_buffer_chunks: u32,
    /// Forwarded to `proxima_tensor::bind::bind_with_fusion`'s
    /// `fuse_cached_attention` argument -- see that function's own doc for
    /// what the bool controls. `true` at every construction site below
    /// except the fused-vs-unfused parity probe, which builds one
    /// [`PlanNumerics`] with `false` to render the unfused chain for the
    /// same program/outputs.
    pub(super) fuse_cached_attention: bool,
    /// `ServingConfig::wavefront_schedule` -- the plan-time level schedule
    /// `omega::metal::plan_named_with_placed_inputs_scheduled` applies when no
    /// `omega_runtime` supplies its own.
    pub(super) wavefront_schedule: bool,
    pub(super) omega_runtime: Option<&'config RuntimeConfig>,
    pub(super) projection_tuning: omega::backend::ProjectionTuning,
}

/// The placed-input/placed-output slice pair `build_placed_plan` needs, grouped so the signature
/// stays one argument away from clippy's threshold and the two slices cannot be swapped.
#[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
#[derive(Clone, Copy)]
pub(super) struct PlacedIo<'buffers> {
    pub(super) input: &'buffers [(NodeId, &'buffers PlacedBuffer, usize)],
    pub(super) output: &'buffers [(NodeId, &'buffers PlacedBuffer, usize)],
    /// Output nodes (a subset of `output`'s) the plan stores in a numeric format of their own: the
    /// cache write of a narrow device kv, rendered by `omega::metal::Plan::set_encoded_outputs`.
    pub(super) encoded: &'buffers [(NodeId, NumericFormat)],
}

#[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
pub(super) struct SegmentMetalBindings<'buffers, 'source> {
    pub(super) input_placements: &'buffers [(NodeId, &'buffers PlacedBuffer, usize)],
    pub(super) output_placements: &'buffers [(NodeId, &'buffers PlacedBuffer, usize)],
    pub(super) expert_sources:
        &'buffers alloc::collections::BTreeMap<NodeId, proxima_tensor::cpu::ExpertSource<'source>>,
}

#[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
pub(super) struct SsmPlacement<'buffers> {
    pub(super) input_nodes: &'buffers [Option<NodeId>],
    pub(super) buffers: &'buffers [Option<(PlacedBuffer, PlacedBuffer)>],
    pub(super) maximum_layer: Option<usize>,
    pub(super) use_second_as_input: bool,
}

/// Nodes of one segment paired with the names a neighbouring segment binds them under.
#[cfg(all(feature = "gpu", feature = "std", feature = "proxima-autograd"))]
pub(crate) type HandoffNames<'names> = &'names [(NodeId, &'names str)];

#[cfg(feature = "gpu")]
pub struct BackendRuntime {
    pub(super) omega_runtime: Option<omega::config::RuntimeConfig>,
    #[cfg(feature = "gpu")]
    pub(super) projection_tuning: omega::backend::ProjectionTuning,
    #[cfg(all(feature = "cuda", feature = "interop-bgpool"))]
    cuda_plans: alloc::collections::BTreeMap<(usize, usize, Vec<NodeId>, bool, u64), PlanLease>,
    #[cfg(all(feature = "cuda", feature = "interop-bgpool"))]
    cuda_program: Vec<Op>,
    #[cfg(all(feature = "cuda", feature = "interop-bgpool"))]
    pending_cuda_retire: Vec<PlanLease>,
    #[cfg(all(feature = "cuda", feature = "interop-bgpool"))]
    cuda_resident_names: BTreeSet<String>,
    #[cfg(all(feature = "cuda", feature = "interop-bgpool"))]
    cuda_resident_source_identities: Vec<(usize, usize)>,
    #[cfg(all(feature = "cuda", feature = "interop-bgpool"))]
    cuda_resident_owner: Option<Arc<()>>,
    #[cfg(all(test, feature = "cuda", feature = "interop-bgpool"))]
    resident_source_identity_materializations: usize,
    #[cfg(all(test, feature = "cuda", feature = "interop-bgpool"))]
    resident_payload_comparison_passes: usize,
    #[cfg(all(feature = "cuda", feature = "interop-bgpool"))]
    cuda_resident_inputs: Option<OwnedGpuInputs>,
    #[cfg(all(feature = "cuda", not(all(feature = "metal-output-placement", target_os = "macos"))))]
    cuda_home: Option<(Arc<CudaResidentPlans>, CudaPlanIdentity)>,
    #[cfg(feature = "cuda")]
    active_cuda_shape: Option<CudaPlanKey>,
    pub(super) engine: Engine,
    /// Warmup deliberately retains the monolithic all-low source snapshot so
    /// the timed prefill can reuse its plans and Metal bindings. The real
    /// prefill flips this off before its first batch; the release boundary
    /// then hands ownership to the bounded DynaExq sources.
    pub(super) retain_monolithic_prefill_sources: bool,
    /// Set by an entry point around a loop whose returned [`PrefixState`] it
    /// drops; restored after, so a runtime reused across calls does not leak it.
    pub(super) prefix_retention: PrefixRetention,
    /// Keyed by `(new_count, kv_bound_extent)` -- the two symbols
    /// `gqa_cached_forward_program`'s cached-attention read extent
    /// resolves against (`Extent::Symbolic(1) == kv_bound_extent`). A
    /// [`Plan`] bakes concrete shapes from those symbols
    /// (`omega::backend::plan_named`'s own doc), and RAW `cached_len` grows
    /// by `new_count` every decode step, so a plan keyed on it directly was
    /// never valid for the next step -- the exact defect ROW 392 measured
    /// (one miss and one fresh `Plan`, with its own device output buffers,
    /// per token). `kv_bound_extent` is `cached_len` rounded up to
    /// `ServingConfig::kv_bucket_tokens` (`generate::kv_extent`'s own doc),
    /// which repeats for every step inside one bucket -- the fused
    /// `BoundOpKind::CachedAttention` op's own runtime bound
    /// (`proxima_tensor::bind::cached_attention_candidates`'s own doc) is
    /// what makes a `Plan` built for that rounded shape numerically correct
    /// for every real `cached_len` the bucket covers, so ordinary autoregressive
    /// decode now hits this cache `bucket_tokens - 1` times out of every
    /// `bucket_tokens` steps instead of never.
    ///
    /// Keep one KV bucket per execution class. Prefill must not evict
    /// a reusable verifier or single-token plan on every request.
    pub(super) plans: alloc::collections::BTreeMap<(usize, usize, Vec<NodeId>, bool, u64), Plan>,
    /// Plans for the stable pre-gather router/gather partitions. The segment
    /// programs reuse node IDs across layers, so this cache is keyed by the
    /// partition's address and shape rather than the ordinary decode key.
    pub(super) segment_plans:
        alloc::collections::BTreeMap<(usize, usize, usize, SegmentRoots, bool), Plan>,
    /// `ServingConfig::math_mode`, read once at construction and narrowed
    /// into every freshly-built [`Plan`] below (`set_math_mode`'s own call
    /// sites) -- a plan-cache hit reuses a `Plan` already carrying it, same
    /// as `resident_names`/`mark_resident` above.
    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(super) math_mode: omega::metal::MathMode,
    /// `ServingConfig::numeric_policy`, read once at construction and
    /// passed INTO `plan_named`/`plan_named_placed` at build time (never a
    /// post-hoc setter -- `omega::metal::Plan::numeric_policy`'s own doc:
    /// the policy is fixed for a plan's whole life). Ungated, unlike
    /// `math_mode`/`dispatch_type` above: `ServingConfig::numeric_policy`
    /// is present unconditionally (its own doc), and `omega::backend::
    /// plan_named`'s signature now takes it on every engine arm, not only
    /// the Metal one.
    pub(super) numeric_policy: proxima_numeric::NumericPolicy,
    /// The dense MMA layout from `omega_runtime` when configured; `None` keeps the
    /// policy's own tiles.
    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
    pub(super) dense_mma_input_layout: Option<omega::config::DenseMmaInputLayout>,
    #[cfg(all(
        feature = "metal",
        feature = "metal-attn-variants",
        target_os = "macos"
    ))]
    pub(super) attention_variant: Option<omega::AttentionVariant>,
    /// `ServingConfig::dispatch_type`, read once at construction and applied
    /// to every freshly-built [`Plan`] below (through its `Submission`) -- same pattern as `math_mode` immediately above.
    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(super) dispatch_type: omega::metal::DispatchType,
    /// `ServingConfig::wavefront_schedule`, read once at construction like
    /// `dispatch_type`; reaches `prepare` through [`PlanNumerics`].
    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(super) wavefront_schedule: bool,
    /// [`Self::evaluate_with_placements`]'s own plan cache -- same
    /// `(new_count, merged_len)` keying as `plans` above, but holding
    /// `omega::metal::Plan` directly rather than the backend-polymorphic
    /// `omega::backend::Plan` enum, since [`PlacedBuffer`] placement has no
    /// arm for CPU/wgpu and only ever runs against the Metal backend. A
    /// second map rather than a second variant on `plans`'s own `Plan`
    /// enum because the two plan types come from executing two entirely
    /// different programs (two-range vs. single-range) against the same
    /// `(new_count, merged_len)` shape space -- sharing one map would let a
    /// single-range plan satisfy a two-range lookup by coincidence of key.
    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
    pub(super) placed_plans: resident_plans::DecodePlans,
    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
    pub(super) placed_segment_plans: resident_plans::SegmentPlans,
    /// The keys of [`Self::placed_plans`] in the order they were last used,
    /// least recent first; [`resident_plans::evict_to`] reads it to decide
    /// which prompt-width plan leaves when the byte budget is passed. A key
    /// here with no plan, or a plan with no key here (the diagnostic paths
    /// insert without recording a use), is handled by `evict_to`.
    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
    pub(super) placed_order: Vec<resident_plans::DecodePlanKey>,
    /// Device buffers a segment's handed-off outputs live in, by the name the
    /// consuming segment binds them under ([`Self::evaluate_segment_handoff`]).
    /// Session-owned and rewritten in place by each producer run, so a consumer
    /// plan that holds one keeps a stable buffer across calls.
    #[cfg(all(
        feature = "std",
        feature = "proxima-autograd",
        feature = "metal-output-placement",
        target_os = "macos"
    ))]
    pub(super) handoffs: alloc::collections::BTreeMap<String, (usize, PlacedBuffer)>,
    /// `ServingConfig::resident_prefill_plan_bytes`, read once at
    /// construction: the output-slot bytes [`Self::placed_plans`] may keep
    /// resident, within a call and across calls through [`resident_plans`].
    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
    pub(super) resident_prefill_plan_bytes: usize,
    /// Plans for the decode shape (`new_count == 1`) that
    /// [`Self::evaluate_with_placements`] keeps apart from `placed_plans`, so
    /// a prompt-shaped prefill miss never evicts them. They come from
    /// [`resident_plans`] when the runtime was built by
    /// [`LoadedModel::backend_runtime`] and go back in [`Drop`], which is what
    /// lets a second generation skip plan build, arena build and plan-time
    /// constant dispatch.
    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
    pub(super) decode_plans: resident_plans::DecodePlans,
    /// Device KV buffers [`DeviceKv`] handed back when the last generation ended
    /// and the next [`DeviceKv::adopt`] binds before it asks the device for
    /// more; they come from and go back to [`resident_plans`] with the plans.
    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
    pub(super) kv_buffers: Vec<PlacedBuffer>,
    /// The greedy and direct kv rows programs the last generation kept, which the next one
    /// reuses instead of rebuilding; they come from and go back to [`resident_plans`] with the plans.
    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
    pub(super) programs: super::program_cache::ProgramCache,
    /// The device KV a loop run under [`PrefixRetention::Lease`] left in place, for its caller to take.
    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
    pub(super) leased_slot: Option<ResidentSlot>,
    /// The in-channel beside [`Self::leased_slot`]: the device KV a request starts from and the
    /// positions it keeps. The caller sets it (after [`DeviceKv::adopt_resident`] answered
    /// `InPlace`) together with a seed of that many positions whose host rows are hollow; the
    /// decode loop takes it where it would otherwise adopt host rows.
    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
    pub(super) resident_start: Option<(DeviceKv, usize)>,
    /// `ServingConfig::resident_kv_bytes`, read once at construction: the bytes
    /// of [`Self::kv_buffers`] that outlive a generation.
    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
    pub(super) resident_kv_bytes: usize,
    /// The model token and numeric identity [`Self::decode_plans`] return to
    /// on drop; `None` for a runtime built by [`Self::new`] directly.
    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
    resident_home: Option<resident_plans::PlanIdentity>,
    pub(crate) plan_hits: usize,
    pub(crate) plan_misses: usize,
    /// The output nodes a placed plan stores in a numeric format of their own (a narrow device kv's
    /// cache write), set by [`Self::set_encoded_outputs`] before the step's evaluation and applied to
    /// every placed plan built after.
    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
    pub(super) encoded_outputs: Vec<(NodeId, NumericFormat)>,
    /// `(state input, state output)` pairs the next CUDA evaluation keeps on the device; empty
    /// when no recurrent state is carried.
    carry_pairs: Vec<(NodeId, NodeId)>,
    /// `(cache input, new-rows output)` pairs whose attention KV the next CUDA evaluation keeps on
    /// the device; empty when no KV is carried.
    kv_carry_pairs: Vec<(NodeId, NodeId, NumericFormat)>,
    kv_carry_cached_rows: u64,
    kv_carry_accepted: bool,
    /// set by the CUDA `evaluate_segment_op_timed` for the one evaluation it wraps: the execute
    /// then brackets each launch with events and leaves the records in `op_timings_taken`
    #[cfg(all(feature = "instrument", feature = "cuda"))]
    op_timing_armed: bool,
    #[cfg(all(feature = "instrument", feature = "cuda"))]
    op_timings_taken: Vec<OpGpuTiming>,
    /// Per `new_count`, whether the first CUDA plan built for that width reads its
    /// `kv_cache.*` inputs only through fused `CachedAttention` ops, so the range may be
    /// bound padded to its bucket. Decided once per width, at that plan's first build.
    #[cfg(feature = "gpu")]
    kv_pad: alloc::collections::BTreeMap<(u64, usize), bool>,
    /// The driver `omega_runtime` named for this build, or the compiled target's default.
    #[cfg(feature = "gpu")]
    gpu_driver: Option<omega::backend::GpuDriver>,
    /// The driver's one-time setup, started in [`Self::new`] on a worker thread and
    /// joined by [`Self::settle_warm`] before the first evaluation.
    warm_up: WarmUp,
    /// `omega_runtime.kv_padding`, resolved from the build-time `[kv_padding]` default.
    #[cfg(feature = "gpu")]
    kv_padding: KvPaddingPolicy,
    /// Misses served by refitting the previous plan in place
    /// ([`Self::take_near_plan`]) instead of building one -- a subset of
    /// `plan_misses`, so `plan_misses - plan_refits` is the number of plans
    /// actually built.
    #[cfg(feature = "gpu")]
    pub(crate) plan_refits: usize,
    /// Resident weight blocks new plans resolved from the process-global
    /// caches instead of uploading, summed over this runtime's steps.
    /// `instrument` builds drain `omega::metal::PLAN_HANDOFF_REUSES` into each
    /// step's stage totals, so the drained deltas accumulate here for a caller
    /// that reads the count after the run.
    #[cfg(all(feature = "instrument", feature = "metal", target_os = "macos"))]
    pub(crate) plan_handoff_reuses: u64,
    /// `ServingConfig::plan_refit`, read once at construction.
    #[cfg(feature = "gpu")]
    pub(super) plan_refit: bool,
    /// `ServingConfig::exact_activations`, read once at construction --
    /// `Self::evaluate`'s `Engine::Cpu` arm plans through
    /// `omega::backend::plan_named_exact` instead of `plan_named` when
    /// this is `true`, so a cross-backend quality harness's CPU reference
    /// carries the same zero activation-quantization error Metal's own
    /// kernels do (see `ServingConfig::exact_activations`'s own doc). No
    /// effect on `Engine::Gpu`: `plan_named_exact` is a no-op identity on
    /// that arm.
    pub(super) exact_activations: bool,
    /// `ServingConfig::plan_time_constants`, read once at construction and
    /// threaded into every freshly-built placed [`omega::metal::Plan`]
    /// through [`PlanNumerics`] -- same pattern as `math_mode`/`dispatch_type`
    /// above, gated the same as `placed_plans` since only
    /// [`Self::build_placed_plan`] reads it.
    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
    pub(super) plan_time_constants: bool,
    /// Retain the serving split count for all GPU plan submissions.
    pub(super) command_buffer_chunks: u32,
}

#[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
impl Drop for BackendRuntime {
    fn drop(&mut self) {
        self.park_active();
    }
}

#[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
impl BackendRuntime {
    /// Takes the active context's plans when this runtime holds none, for a runtime
    /// built before the request activated its context.
    pub(super) fn resume_active(&mut self) {
        let Some(identity) = self.resident_home else {
            return;
        };
        if !self.plans.is_empty()
            || !self.decode_plans.is_empty()
            || !self.placed_segment_plans.is_empty()
            || !self.placed_plans.is_empty()
            || !self.kv_buffers.is_empty()
        {
            return;
        }
        let resident = resident_plans::take(&identity, self.omega_runtime.as_ref());
        self.plans = resident.host;
        self.decode_plans = resident.decode;
        self.placed_segment_plans = resident.segments;
        self.placed_plans = resident.wide;
        self.placed_order = resident.wide_order;
        self.kv_buffers = resident.kv_buffers;
        self.programs = resident.programs;
    }

    /// Returns the plans to the active context's slot; called before the request
    /// deactivates it, and again from `Drop`, where it finds nothing left to return.
    pub(super) fn park_active(&mut self) {
        if let Some(identity) = self.resident_home {
            let mut wide = core::mem::take(&mut self.placed_plans);
            wide.retain(|key, _| key.0 > 1);
            let mut wide_order = core::mem::take(&mut self.placed_order);
            drop(resident_plans::evict_to(
                &mut wide,
                &mut wide_order,
                self.resident_prefill_plan_bytes,
                None,
                resident_plans::plan_bytes,
            ));
            // Share the existing wide-plan budget. Ordered keys give shorter
            // verification batches priority over prompt-sized arenas.
            let mut remaining = wide
                .values()
                .fold(self.resident_prefill_plan_bytes, |left, plan| {
                    left.saturating_sub(resident_plans::plan_bytes(plan))
                });
            let mut host = core::mem::take(&mut self.plans);
            host.retain(|key, plan| {
                let omega::backend::Plan::Metal(metal) = plan else {
                    return false;
                };
                metal.release_caller_buffers();
                if key.0 == 1 {
                    return true;
                }
                let Some(left) = remaining.checked_sub(resident_plans::plan_bytes(metal)) else {
                    return false;
                };
                remaining = left;
                true
            });
            // Full graphs have first claim on the arena budget. Keep only
            // structurally identified segments and detach request-owned KV.
            let mut segments = core::mem::take(&mut self.placed_segment_plans);
            segments.retain(|(key, ..), plan| {
                if !matches!(key, resident_plans::SegmentKey::Graph(_)) {
                    return false;
                }
                plan.release_caller_buffers();
                let Some(bytes) = plan.arena_allocated_bytes() else {
                    return false;
                };
                let Some(left) = remaining.checked_sub(bytes) else {
                    return false;
                };
                remaining = left;
                true
            });
            let plans = resident_plans::ResidentPlans {
                segments,
                host,
                decode: core::mem::take(&mut self.decode_plans),
                wide,
                wide_order,
                kv_buffers: core::mem::take(&mut self.kv_buffers),
                programs: core::mem::take(&mut self.programs),
            };
            resident_plans::put(identity, self.omega_runtime.as_ref(), plans);
        }
    }
}

#[cfg(feature = "gpu")]
impl BackendRuntime {
    pub fn new(config: &ServingConfig) -> Self {
        let engine = select_backend(config);
        let gpu_driver = match config.omega_runtime {
            Some(runtime) => omega::backend::GpuDriver::from_config(runtime)
                .ok()
                .flatten(),
            None => omega::backend::GpuDriver::for_target(),
        };
        let warm_up = WarmUp::start(gpu_driver.filter(|_| matches!(engine, Engine::Gpu)));
        debug!(launched = warm_up.launched(), "backend runtime warm-up");
        Self {
            omega_runtime: config.omega_runtime.cloned(),
            #[cfg(feature = "gpu")]
            projection_tuning: config.projection_tuning,
            #[cfg(all(feature = "cuda", feature = "interop-bgpool"))]
            cuda_plans: alloc::collections::BTreeMap::new(),
            #[cfg(all(feature = "cuda", feature = "interop-bgpool"))]
            cuda_program: Vec::new(),
            #[cfg(all(feature = "cuda", feature = "interop-bgpool"))]
            pending_cuda_retire: Vec::new(),
            #[cfg(all(feature = "cuda", feature = "interop-bgpool"))]
            cuda_resident_names: BTreeSet::new(),
            #[cfg(all(feature = "cuda", feature = "interop-bgpool"))]
            cuda_resident_source_identities: Vec::new(),
            #[cfg(all(feature = "cuda", feature = "interop-bgpool"))]
            cuda_resident_owner: None,
            #[cfg(all(test, feature = "cuda", feature = "interop-bgpool"))]
            resident_source_identity_materializations: 0,
            #[cfg(all(test, feature = "cuda", feature = "interop-bgpool"))]
            resident_payload_comparison_passes: 0,
            #[cfg(all(feature = "cuda", feature = "interop-bgpool"))]
            cuda_resident_inputs: None,
            #[cfg(all(feature = "cuda", not(all(feature = "metal-output-placement", target_os = "macos"))))]
            cuda_home: None,
            #[cfg(feature = "cuda")]
            active_cuda_shape: None,
            engine,
            #[cfg(feature = "gpu")]
            gpu_driver,
            warm_up,
            #[cfg(feature = "gpu")]
            kv_padding: config
                .omega_runtime
                .map_or_else(KvPaddingPolicy::from_sized, |runtime| runtime.kv_padding),
            retain_monolithic_prefill_sources: false,
            prefix_retention: PrefixRetention::Keep,
            plans: alloc::collections::BTreeMap::new(),
            segment_plans: alloc::collections::BTreeMap::new(),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            math_mode: config.math_mode,
            numeric_policy: config.numeric_policy,
            #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
            dense_mma_input_layout: config
                .omega_runtime
                .map(|runtime| runtime.dense_mma_input_layout),
            #[cfg(all(
                feature = "metal",
                feature = "metal-attn-variants",
                target_os = "macos"
            ))]
            attention_variant: config.attention_variant,
            #[cfg(all(feature = "metal", target_os = "macos"))]
            dispatch_type: config.dispatch_type,
            #[cfg(all(feature = "metal", target_os = "macos"))]
            wavefront_schedule: config.wavefront_schedule,
            #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
            placed_plans: alloc::collections::BTreeMap::new(),
            #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
            placed_segment_plans: alloc::collections::BTreeMap::new(),
            #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
            placed_order: Vec::new(),
            #[cfg(all(
                feature = "std",
                feature = "proxima-autograd",
                feature = "metal-output-placement",
                target_os = "macos"
            ))]
            handoffs: alloc::collections::BTreeMap::new(),
            #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
            resident_prefill_plan_bytes: config.resident_prefill_plan_bytes,
            #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
            decode_plans: resident_plans::DecodePlans::new(),
            #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
            kv_buffers: Vec::new(),
            #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
            programs: super::program_cache::ProgramCache::default(),
            #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
            leased_slot: None,
            #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
            resident_start: None,
            #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
            resident_kv_bytes: config.resident_kv_bytes,
            #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
            resident_home: None,
            plan_hits: 0,
            plan_misses: 0,
            #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
            encoded_outputs: Vec::new(),
            carry_pairs: Vec::new(),
            kv_carry_pairs: Vec::new(),
            kv_carry_cached_rows: 0,
            kv_carry_accepted: false,
            #[cfg(all(feature = "instrument", feature = "cuda"))]
            op_timing_armed: false,
            #[cfg(all(feature = "instrument", feature = "cuda"))]
            op_timings_taken: Vec::new(),
            #[cfg(feature = "gpu")]
            kv_pad: alloc::collections::BTreeMap::new(),
            #[cfg(feature = "gpu")]
            plan_refits: 0,
            #[cfg(all(feature = "instrument", feature = "metal", target_os = "macos"))]
            plan_handoff_reuses: 0,
            #[cfg(feature = "gpu")]
            plan_refit: config.plan_refit && config.omega_runtime.is_none(),
            exact_activations: config.exact_activations,
            #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
            plan_time_constants: config.plan_time_constants,
            command_buffer_chunks: config.command_buffer_chunks,
        }
    }

    /// A runtime that resumes the active context's resident plans on this thread
    /// when they were built under the same [`resident_plans::PlanIdentity`]
    /// as `config`, and returns them on drop. The plain [`Self::new`] keeps
    /// every plan call-local. Only a Gpu runtime resumes anything: the
    /// plans are Metal plans.
    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
    pub(super) fn resuming(config: &ServingConfig) -> Self {
        let mut runtime = Self::new(config);
        if runtime.is_metal() {
            let identity = resident_plans::PlanIdentity::of(config);
            let resident = resident_plans::take(&identity, runtime.omega_runtime.as_ref());
            runtime.plans = resident.host;
            runtime.decode_plans = resident.decode;
            runtime.placed_segment_plans = resident.segments;
            runtime.placed_plans = resident.wide;
            runtime.placed_order = resident.wide_order;
            runtime.kv_buffers = resident.kv_buffers;
            runtime.programs = resident.programs;
            runtime.resident_home = Some(identity);
        }
        runtime
    }

    /// The smallest kept device KV buffer that holds `bytes`, or `None`.
    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
    pub(super) fn take_kv_buffer(&mut self, bytes: usize) -> Option<PlacedBuffer> {
        resident_plans::take_kv_buffer(&mut self.kv_buffers, bytes)
    }

    /// Keeps the buffers a finished generation's [`DeviceKv`] held, up to
    /// `ServingConfig::resident_kv_bytes`; the rest are freed here.
    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
    pub(super) fn keep_kv_buffers(&mut self, returned: Vec<PlacedBuffer>) {
        resident_plans::keep_kv_buffers(&mut self.kv_buffers, returned, self.resident_kv_bytes);
    }

    /// Lets go of the device buffers the kept plans still hold from their last
    /// call: a plan clones every caller-placed buffer it was given (the f32
    /// staging of a narrow KV cache, the KV buffers themselves), so without
    /// this a buffer the generation freed stays allocated until the plan's next
    /// call.
    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
    pub(super) fn release_placed_buffers(&self) {
        for plan in self
            .placed_plans
            .values()
            .chain(self.decode_plans.values())
            .chain(self.placed_segment_plans.values())
        {
            plan.release_caller_buffers();
        }
    }

    /// Whether this call's [`ServingConfig`] selected the Gpu engine --
    /// [`Self::engine`] is private (this struct's whole job is hiding which
    /// arm was picked), so [`Self::run_decode_loop`]'s own choice of the
    /// placed-KV decode path against [`LoadedModel::single_range`] needs
    /// this accessor rather than reading the field directly.
    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
    pub(crate) fn is_metal(&self) -> bool {
        matches!(self.engine, Engine::Gpu)
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn uses_gpu(&self) -> bool {
        matches!(self.engine, Engine::Gpu)
    }

    /// Waits for the driver warm-up [`Self::new`] started; the first evaluation calls it so
    /// its own device setup finds the work already paid. A no-op once settled.
    pub(crate) fn settle_warm(&mut self) {
        let started = std::time::Instant::now();
        let finished_early = self.warm_up.warmed();
        self.warm_up.settle();
        if !finished_early {
            debug!(
                wait_us = started.elapsed().as_micros() as u64,
                "evaluation waited for driver warm-up"
            );
        }
    }

    /// Whether the driver warm-up has finished; trivially true when no driver was warmed.
    #[cfg(test)]
    pub(crate) fn warmed(&self) -> bool {
        self.warm_up.warmed()
    }

    /// Whether [`Self::new`] started a warm-up worker.
    #[cfg(test)]
    pub(crate) fn warm_launched(&self) -> bool {
        self.warm_up.launched()
    }

    /// Ends the residency of names a caller declared in `resident_names` for
    /// the span of one call sequence (a decoder's cross-attention K/V, say) so
    /// a later sequence may bind new buffers under the same names.
    ///
    /// Composes `omega::backend::release_resident_names`, which evicts the
    /// backend's name-keyed device buffers (`NOCOPY_BUFFERS`/`RESIDENT_BUFFERS`
    /// on Metal, the resident store on CUDA) but does not touch a cached
    /// plan's own `device_buffers`/`block_identity`, which would rebind a new
    /// buffer at a recycled address to the old device copy. This method drops
    /// the partition plans too, so the next call rebuilds them. Declare with
    /// `evaluate_segment`'s `resident_names`; release when the sequence ends,
    /// on the error path as well.
    #[cfg(test)]
    pub(crate) fn release_call_residents(&mut self, names: &[&str]) {
        omega::backend::release_resident_names(names.iter().copied());
        self.drop_segment_plans();
    }

    /// [`Self::release_call_residents`] for a caller whose other programs' plans hold only weights: it
    /// drops just the plans of `program_key` (the program that read the released names), so the rest
    /// survive to the next call.
    #[cfg(all(feature = "std", feature = "proxima-autograd"))]
    pub(crate) fn release_call_residents_of(&mut self, names: &[&str], program_key: usize) {
        omega::backend::release_resident_names(names.iter().copied());
        self.segment_plans.retain(|key, _| key.0 != program_key);
        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
        self.placed_segment_plans
            .retain(|key, _| key.0 != resident_plans::SegmentKey::Local(program_key));
    }

    /// Retire plans holding references to evicted weight buffers. Preserve
    /// the graph, compiled programs, retained KV and device context.
    pub(super) fn drop_weight_plans(&mut self) {
        self.drop_segment_plans();
        self.plans.clear();
        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
        {
            self.placed_plans.clear();
            self.placed_order.clear();
            self.decode_plans.clear();
        }
    }

    /// Drops every cached segment plan.
    pub(crate) fn drop_segment_plans(&mut self) {
        self.segment_plans.clear();
        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
        self.placed_segment_plans.clear();
    }

    /// Plan-cache `(hits, misses)` since this runtime was built.
    #[cfg(all(feature = "std", feature = "proxima-autograd"))]
    pub(crate) fn plan_counts(&self) -> (usize, usize) {
        (self.plan_hits, self.plan_misses)
    }

    /// Bytes the selected device has allocated; `None` when this runtime runs on
    /// the host. The device query lives here so callers name no backend.
    #[cfg(feature = "proxima-autograd")]
    pub(crate) fn allocated_bytes(&self) -> Option<u64> {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if self.uses_gpu() {
            return omega::metal::current_allocated_size();
        }
        None
    }

    /// Whether the cached K/V range is bound padded to its bucket. Once a plan of this
    /// `new_count` width was built, `omega::backend::plan_pads_kv` decides from its graph
    /// (every reader of the `kv_cache.*` inputs a fused `CachedAttention`); before that,
    /// `KvPaddingPolicy::resolves` asks whether the selected driver can ever render
    /// the fused op. `exact` and `padded` are the configured overrides.
    #[cfg(feature = "gpu")]
    pub(crate) fn pads_cached_kv(&self, program_hash: u64, new_count: usize) -> bool {
        self.kv_pad
            .get(&(program_hash, new_count))
            .copied()
            .unwrap_or_else(|| {
                self.kv_padding
                    .resolves(self.driver_renders_fused_cached_attention())
            })
    }

    /// Decides the padding of `program` at `new_count` rows before any plan for it exists,
    /// from shapes and the selected driver's own `Executes`. No backend plan is built and
    /// no device is touched, so a HIP call never compiles a CUDA plan to answer this. A
    /// probe that cannot infer leaves the width to the configured pre-plan default.
    #[cfg(feature = "gpu")]
    pub(crate) fn settle_kv_padding<Roots: AsRef<[NodeId]>>(
        &mut self,
        program: &[Op],
        program_hash: u64,
        symbols: &[u64],
        outputs: impl FnOnce() -> Roots,
    ) {
        let key = (program_hash, symbols[0] as usize);
        if self.kv_pad.contains_key(&key) {
            return;
        }
        let is_kv_input = |name: &str| name.starts_with(KV_CACHE_INPUT_PREFIX);
        let probed = if self.uses_gpu() {
            match self.gpu_driver {
                Some(driver) => omega::backend::probe_pads_kv(
                    driver,
                    self.kv_padding,
                    program,
                    symbols,
                    outputs().as_ref(),
                    self.numeric_policy,
                    is_kv_input,
                ),
                None => Ok(self.kv_padding.resolves(false)),
            }
        } else {
            let grant = proxima_tensor::Executes::CPU;
            shapes_at(program, symbols, None)
                .and_then(|shapes| {
                    proxima_tensor::cpu::probe_kv_padding_for(
                        program,
                        &shapes,
                        outputs().as_ref(),
                        omega::bind_plan::binding_policy(self.numeric_policy, &grant),
                        &grant,
                        is_kv_input,
                    )
                })
                .map(|pads| self.kv_padding.resolves(pads))
                .map_err(Into::into)
        };
        match probed {
            Ok(pads) => {
                self.kv_pad.insert(key, pads);
            }
            Err(error) => debug!(
                error = %error,
                new_count = symbols[0],
                "kv padding probe could not infer, the width keeps its pre-plan default"
            ),
        }
    }

    #[cfg(feature = "gpu")]
    fn driver_renders_fused_cached_attention(&self) -> bool {
        self.uses_gpu()
            && self
                .gpu_driver
                .is_some_and(omega::backend::GpuDriver::renders_fused_cached_attention)
    }

    /// Whether recurrent state can stay on a CUDA device between evaluations.
    pub(super) fn carries_state_on_device(&self) -> bool {
        cfg!(feature = "cuda") && self.uses_gpu()
    }

    /// Selects the `(state input, state output)` pairs the following evaluations keep on the
    /// device; an empty set restores host round trips and requires a prior drain.
    pub(super) fn set_state_carry(&mut self, pairs: Vec<(NodeId, NodeId)>) {
        self.carry_pairs = pairs;
    }

    /// Reads the device-held recurrent state back to the host, keyed by output node.
    pub(super) fn drain_state_carry(&mut self) -> Result<Vec<(NodeId, Vec<f32>)>, InteropError> {
        #[cfg(feature = "cuda")]
        let drained = self
            .plans
            .values_mut()
            .map(omega::backend::drain_cuda_carried)
            .collect::<Result<Vec<_>, _>>()?
            .into_iter()
            .flatten()
            .collect();
        #[cfg(not(feature = "cuda"))]
        let drained = Vec::new();
        Ok(drained)
    }

    /// Selects the `(cache input, new-rows output)` pairs whose attention KV the following
    /// evaluations keep on the device, `cached_rows` being the valid host rows at the first
    /// upload; an empty set restores host round trips and requires a prior drain.
    pub(crate) fn set_kv_carry(
        &mut self,
        pairs: Vec<(NodeId, NodeId, NumericFormat)>,
        cached_rows: u64,
    ) {
        self.kv_carry_pairs = pairs;
        self.kv_carry_cached_rows = cached_rows;
        self.kv_carry_accepted = false;
    }

    pub(crate) fn set_kv_cached_rows(&mut self, cached_rows: u64) {
        self.kv_carry_cached_rows = cached_rows;
    }

    /// Whether the last evaluation left the carried KV pairs on the device.
    pub(crate) fn kv_carry_accepted(&self) -> bool {
        self.kv_carry_accepted
    }

    /// The last evaluation kept `kept` of the KV rows it appended on the device; the rest are dropped
    /// by moving the valid-row count back.
    pub(super) fn accept_kv_rows(&mut self, kept: u64) -> Result<(), InteropError> {
        #[cfg(feature = "cuda")]
        if let Some(plan) = self
            .active_cuda_shape
            .as_ref()
            .and_then(|shape| self.plans.get_mut(shape))
        {
            omega::backend::accept_cuda_rows(plan, kept)?;
        }
        #[cfg(not(feature = "cuda"))]
        let _ = kept;
        Ok(())
    }

    /// Reads the device-held attention KV back to the host, keyed by cache input node.
    pub(crate) fn drain_kv_carry(&mut self) -> Result<Vec<(NodeId, Vec<f32>)>, InteropError> {
        #[cfg(feature = "cuda")]
        {
            let mut drained = Vec::new();
            for plan in self
                .plans
                .values_mut()
                .chain(self.segment_plans.values_mut())
            {
                drained.extend(omega::backend::drain_cuda_appended_rows(plan)?);
            }
            Ok(drained)
        }
        #[cfg(not(feature = "cuda"))]
        Ok(Vec::new())
    }

    /// Carried state bytes that crossed PCIe in either direction, summed over cached plans.
    #[cfg(feature = "cuda")]
    pub(crate) fn state_carry_host_bytes(&self) -> u64 {
        self.plans
            .values()
            .filter_map(omega::backend::cuda_carried_host_bytes)
            .sum()
    }

    /// `resident_names` -- the caller's own model-weight names, fixed for
    /// the whole [`LoadedModel::generate_with_serving_config`] call -- is
    /// handed to [`mark_resident`] exactly once per distinct [`Plan`] (right
    /// after it is built, never on a cache hit, since a hit reuses the SAME
    /// `Plan` object that was already marked). See `omega::metal::Plan::mark_resident`'s
    /// own doc for why this needs a name set the tensor program itself
    /// cannot derive.
    // A modified expert table crosses the same backend boundary on every
    // engine. CPU consumes it; a GPU without expert-source bindings returns
    // a typed error instead of silently reading the original full stack.
    pub(super) fn evaluate(
        &mut self,
        (program, program_hash): (&[Op], u64),
        symbols: &[u64],
        named: &[(&str, QuantizedBlock<'_>)],
        outputs: &[NodeId],
        resident_names: &BTreeSet<&str>,
        expert_sources: Option<
            &alloc::collections::BTreeMap<NodeId, proxima_tensor::cpu::ExpertSource<'_>>,
        >,
    ) -> Result<Evaluated, InteropError> {
        self.settle_warm();
        trace!(rows = symbols[0], "backend evaluation");
        let probe = (
            symbols[0] as usize,
            symbols[1] as usize,
            outputs,
            self.numeric_policy.epilogue_sources,
            program_hash,
        );
        #[cfg(feature = "cuda")]
        let misses_before = self.plan_misses;
        #[cfg(feature = "cuda")]
        let resolve_started = std::time::Instant::now();
        #[cfg(feature = "cuda")]
        let recent = self.active_cuda_shape.as_ref().and_then(|active| {
            active_plan(&mut self.plans, Some(active), probe)
        });
        #[cfg(not(feature = "cuda"))]
        let recent = self.plans.iter_mut().find_map(|(key, plan)| {
            ((key.0, key.1, key.2.as_slice(), key.3, key.4) == probe).then_some(plan)
        });
        let plan = if let Some(plan) = recent {
            self.plan_hits += 1;
            plan
        } else {
            let shape = (probe.0, probe.1, outputs.to_vec(), probe.3, program_hash);
            let exact_activations = self.exact_activations;
            // Snapshot the plan being replaced before eviction.
            #[cfg(all(feature = "instrument", feature = "metal", target_os = "macos"))]
            let previous_plan_snapshot = if !self.plans.contains_key(&shape) {
                self.plans.values().next().and_then(|plan| {
                    let omega::backend::Plan::Metal(metal_plan) = plan else {
                        return None;
                    };
                    metal_plan
                        .kernel_keys()
                        .ok()
                        .map(|kernel_keys| (metal_plan.shape_footprint(), kernel_keys))
                })
            } else {
                None
            };
            #[cfg(feature = "gpu")]
            let near_plan = if self.plan_refit {
                Self::take_near_plan(&mut self.plans, &shape, |key, wanted, plan| {
                    same_program_width(key, wanted)
                        && (cfg!(all(feature = "metal", target_os = "macos"))
                            || omega::backend::is_cpu_plan(plan))
                })
            } else {
                None
            };
            #[cfg(feature = "cuda")]
            Self::refit_near_cuda_plan(&mut self.plans, &shape, symbols, self.numeric_policy)?;
            #[cfg(feature = "cuda")]
            self.settle_cuda_plans(&shape);
            #[cfg(not(feature = "cuda"))]
            self.plans
                .retain(|key, _| plan_class(key.0) != plan_class(shape.0));
            let plan = Self::resolve_kept_plan(
                &mut self.plans,
                &mut self.plan_hits,
                &mut self.plan_misses,
                shape,
                || {
                    #[cfg(feature = "gpu")]
                    if let Some(mut near) = near_plan {
                        if omega::backend::refit_cpu_symbols(&mut near, symbols) {
                            self.plan_refits += 1;
                            return Ok(near);
                        }
                        #[cfg(all(feature = "metal", target_os = "macos"))]
                        if refit_symbols(&mut near, symbols)? {
                            self.plan_refits += 1;
                            return Ok(near);
                        }
                    }
                    let submission = submission_for(
                        self.projection_tuning,
                        #[cfg(all(feature = "metal", target_os = "macos"))]
                        self.dispatch_type,
                        self.command_buffer_chunks,
                        symbols,
                    );
                    #[cfg(all(
                        feature = "metal",
                        feature = "metal-attn-variants",
                        target_os = "macos"
                    ))]
                    let submission =
                        with_attention_variant(submission, self.attention_variant, symbols);
                    let mut plan = if let Some(config) = &self.omega_runtime {
                        plan_with_omega_config(config, (program, symbols, named, outputs), submission)?
                    } else if exact_activations {
                        plan_named_exact_submitted(
                            self.engine,
                            None,
                            (program, symbols, named, outputs),
                            self.numeric_policy,
                            submission,
                        )?
                    } else {
                        plan_named_submitted(
                            self.engine,
                            None,
                            (program, symbols, named, outputs),
                            self.numeric_policy,
                            submission,
                        )?
                    };
                    mark_resident(&mut plan, resident_names);
                    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
                    if self.plan_time_constants {
                        mark_plan_time_constants_resident(&mut plan);
                    }
                    #[cfg(all(feature = "metal", target_os = "macos"))]
                    set_math_mode(&mut plan, self.math_mode)?;
                    Ok(plan)
                },
            )?;
            #[cfg(all(feature = "instrument", feature = "metal", target_os = "macos"))]
            if let (
                Some((previous_footprint, previous_kernel_keys)),
                omega::backend::Plan::Metal(metal_plan),
            ) = (previous_plan_snapshot, &*plan)
            {
                Self::emit_plan_footprint_diff(&previous_footprint, &previous_kernel_keys, metal_plan);
            }
            plan
        };
        #[cfg(feature = "gpu")]
        {
            let key = (program_hash, symbols[0] as usize);
            #[cfg(feature = "cuda")]
            let freshly_built = self.plan_misses != misses_before;
            #[cfg(not(feature = "cuda"))]
            let freshly_built = false;
            if matches!(self.engine, Engine::Gpu)
                && (freshly_built || !self.kv_pad.contains_key(&key))
            {
                let graph_pads = omega::backend::plan_pads_kv(plan, |name| {
                    name.starts_with(KV_CACHE_INPUT_PREFIX)
                });
                match kv_padding_decision(
                    self.kv_padding,
                    self.kv_pad.get(&key).copied(),
                    graph_pads,
                ) {
                    Ok(pads) => {
                        self.kv_pad.insert(key, pads);
                    }
                    Err(()) => {
                        return Err(InteropError::PaddedKvReadUnfused {
                            new_count: symbols[0] as usize,
                        });
                    }
                }
            }
        }
        #[cfg(feature = "cuda")]
        let plan_hit = self.plan_misses == misses_before;
        #[cfg(feature = "cuda")]
        let resolve_us = resolve_started.elapsed().as_micros() as u64;
        #[cfg(feature = "cuda")]
        omega::backend::carry_cuda_state(plan, &self.carry_pairs);
        #[cfg(feature = "cuda")]
        if !self.kv_carry_pairs.is_empty() {
            self.kv_carry_accepted = omega::backend::carry_cuda_rows(
                plan,
                &self.kv_carry_pairs,
                self.kv_carry_cached_rows,
            );
        }
        let evaluated = execute_plan_named_with_expert_sources(plan, named, expert_sources)?;
        #[cfg(feature = "cuda")]
        debug!(
            plan_hit = plan_hit,
            symbol_0 = symbols[0],
            symbol_1 = symbols[1],
            output_count = outputs.len(),
            resolve_us = resolve_us,
            plan_allocations = match &*plan {
                omega::backend::Plan::Cuda(cuda) => cuda.allocations(),
                _ => 0,
            },
            "cuda decode plan resolved against the one-entry plan cache"
        );
        Ok(evaluated)
    }

    /// Evaluates one CUDA graph through owned inputs and the dedicated service owner.
    #[cfg(all(feature = "cuda", feature = "interop-bgpool"))]
    pub async fn evaluate_async<Owner>(
        &mut self,
        service: &CudaGpuService<Owner>,
        request: CudaGraphRequest<'_>,
        resident_names: &BTreeSet<&str>,
        expert_sources: Option<
            &alloc::collections::BTreeMap<NodeId, proxima_tensor::cpu::ExpertSource<'_>>,
        >,
    ) -> Result<Evaluated, InteropError>
    where
        Owner: Future<Output = Result<(), ProximaError>> + Send,
    {
        self.evaluate_async_with_resident_owner(
            service,
            request,
            resident_names,
            expert_sources,
            None,
        )
        .await
    }

    #[cfg(all(feature = "cuda", feature = "interop-bgpool"))]
    pub(super) async fn evaluate_async_with_resident_owner<Owner>(
        &mut self,
        service: &CudaGpuService<Owner>,
        request: CudaGraphRequest<'_>,
        resident_names: &BTreeSet<&str>,
        expert_sources: Option<
            &alloc::collections::BTreeMap<NodeId, proxima_tensor::cpu::ExpertSource<'_>>,
        >,
        resident_owner: Option<&Arc<()>>,
    ) -> Result<Evaluated, InteropError>
    where
        Owner: Future<Output = Result<(), ProximaError>> + Send,
    {
        self.settle_warm();
        let CudaGraphRequest {
            program,
            symbols,
            named,
            outputs,
            program_hash,
        } = request;
        if self.engine != Engine::Gpu {
            return Err(InteropError::AsyncCudaRequiresGpu);
        }
        validate_cuda_plan_options(
            self.numeric_policy,
            self.exact_activations,
            self.omega_runtime.as_ref(),
        )?;
        if let Some(sources) = expert_sources.filter(|sources| !sources.is_empty()) {
            return Err(InteropError::AsyncCudaExpertSourcesUnsupported {
                source_count: sources.len(),
            });
        }
        if self.cuda_program != program {
            self.invalidate_async_program();
            self.cuda_program.clear();
            self.cuda_program.extend_from_slice(program);
        }
        let shape = (
            symbols.first().copied().unwrap_or_default() as usize,
            symbols.get(1).copied().unwrap_or_default() as usize,
            outputs.to_vec(),
            self.numeric_policy.epilogue_sources,
            program_hash,
        );
        if !self.cuda_plans.contains_key(&shape) {
            self.invalidate_async_program();
        }
        let resident_names_match = resident_names
            .iter()
            .copied()
            .eq(self.cuda_resident_names.iter().map(String::as_str));
        let same_resident_owner = resident_owner.is_some_and(|owner| {
            self.cuda_resident_owner
                .as_ref()
                .is_some_and(|cached| Arc::ptr_eq(owner, cached))
        });
        let resident = if same_resident_owner && resident_names_match {
            Vec::new()
        } else {
            named
                .iter()
                .copied()
                .filter(|(name, _)| resident_names.contains(name))
                .collect::<Vec<_>>()
        };
        let resident_owner_changed = match (resident_owner, self.cuda_resident_owner.as_ref()) {
            (Some(owner), Some(cached)) => !Arc::ptr_eq(owner, cached),
            (None, None) => false,
            _ => true,
        };
        let source_identities = if resident_owner.is_some() {
            Vec::new()
        } else {
            #[cfg(test)]
            {
                self.resident_source_identity_materializations += resident.len();
            }
            resident
                .iter()
                .map(|(_, block)| resident_source_identity(*block))
                .collect::<Vec<_>>()
        };
        let compare_payloads =
            resident_owner.is_none() && source_identities == self.cuda_resident_source_identities;
        #[cfg(test)]
        if compare_payloads {
            self.resident_payload_comparison_passes += 1;
        }
        let resident_changed = (!resident_names.is_empty() || !self.cuda_resident_names.is_empty())
            && (!resident_names
                .iter()
                .copied()
                .eq(self.cuda_resident_names.iter().map(String::as_str))
                || resident_owner_changed
                || if same_resident_owner {
                    false
                } else {
                    source_identities != self.cuda_resident_source_identities
                        || !compare_payloads
                        || !self.cuda_resident_inputs.as_ref().is_some_and(|owned| {
                            owned.blocks.len() == resident.len()
                                && owned.blocks.iter().zip(&resident).all(
                                    |(cached, (name, block))| {
                                        cached.name.as_ref() == *name
                                            && resident_payload_matches(&cached.block, *block)
                                    },
                                )
                        })
                });
        if resident_changed {
            self.invalidate_async_program();
            self.cuda_resident_inputs = None;
            self.cuda_resident_owner = None;
        }
        retire_pending_cuda_plans(service, &mut self.pending_cuda_retire).await?;

        if resident_changed {
            let invalidated_names = self
                .cuda_resident_names
                .iter()
                .map(String::as_str)
                .chain(resident_names.iter().copied())
                .collect::<BTreeSet<_>>();
            service.release_resident_names(&invalidated_names).await?;
            let owned = if resident.is_empty() {
                None
            } else {
                Some(service.copy_named_blocks(&resident).await?)
            };
            self.cuda_resident_names = resident_names
                .iter()
                .map(|name| String::from(*name))
                .collect();
            self.cuda_resident_source_identities = source_identities;
            self.cuda_resident_inputs = owned;
            self.cuda_resident_owner = resident_owner.cloned();
        }
        let dynamic = named
            .iter()
            .copied()
            .filter(|(name, _)| !resident_names.contains(name))
            .collect::<Vec<_>>();
        let dynamic_inputs = service.copy_named_blocks(&dynamic).await?;
        let inputs = match &self.cuda_resident_inputs {
            Some(resident) => OwnedGpuInputs::with_resident_blocks(
                named,
                resident_names,
                resident,
                dynamic_inputs,
            )?,
            None => dynamic_inputs,
        };
        let lease = match self.cuda_plans.get(&shape) {
            Some(lease) => {
                self.plan_hits += 1;
                lease.clone()
            }
            None => {
                let lease = service
                    .register_graph(
                        program,
                        symbols,
                        outputs,
                        CudaPlanOptions {
                            numeric_policy: self.numeric_policy,
                            exact_activations: self.exact_activations,
                            omega_runtime: self.omega_runtime.as_ref(),
                        },
                        &inputs,
                    )
                    .await?;
                self.plan_misses += 1;
                self.cuda_plans.insert(shape, lease.clone());
                lease
            }
        };
        service
            .execute_cuda(&lease, inputs)
            .await
            .map_err(InteropError::from)
    }

    /// Retires CUDA graph leases when the bound stream program changes.
    #[cfg(all(feature = "cuda", feature = "interop-bgpool"))]
    pub(crate) fn invalidate_async_program(&mut self) {
        self.pending_cuda_retire
            .extend(self.cuda_plans.values().cloned());
        self.cuda_plans.clear();
    }

    /// Evaluates one graph partition without allowing the ordinary
    /// shape-only decode-plan cache to alias a different partition having
    /// the same `(new_count, kv_bound_extent)` pair. Routed execution uses
    /// this for the router and gather programs surrounding one layer.
    pub(crate) fn evaluate_segment(
        &mut self,
        program: &[Op],
        symbols: &[u64],
        named: &[(&str, QuantizedBlock<'_>)],
        outputs: &[NodeId],
        resident_names: &BTreeSet<&str>,
        expert_sources: Option<
            &alloc::collections::BTreeMap<NodeId, proxima_tensor::cpu::ExpertSource<'_>>,
        >,
    ) -> Result<Evaluated, InteropError> {
        self.evaluate_segment_keyed(
            (program.as_ptr() as usize, program),
            symbols,
            named,
            outputs,
            resident_names,
            expert_sources,
        )
    }

    /// Evaluates one segment whose outputs `handoff.0` (node, name) a later segment consumes, and
    /// which itself consumes `handoff.1` (node, name) from an earlier one. `outputs` are the nodes
    /// the host reads. Where the backend can place outputs ([`Self::retains_handoffs`]) a handed-off
    /// output is written into a session-owned device buffer and a consumed one is read from it: no
    /// readback, no host copy, no upload. Elsewhere a handed-off output comes back in the
    /// [`Evaluated`] beside `outputs` and the caller binds it by name as a host block, exactly as
    /// before. The consumer's `named` must not carry a name the device holds.
    #[cfg(all(feature = "std", feature = "proxima-autograd"))]
    pub(crate) fn evaluate_segment_handoff(
        &mut self,
        (program_key, program): (usize, &[Op]),
        symbols: &[u64],
        named: &[(&str, QuantizedBlock<'_>)],
        outputs: &[NodeId],
        resident_names: &BTreeSet<&str>,
        handoff: (HandoffNames<'_>, HandoffNames<'_>),
    ) -> Result<Evaluated, InteropError> {
        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
        if self.retains_handoffs() {
            return self.evaluate_segment_placed_handoff(
                (program_key, program),
                symbols,
                named,
                outputs,
                resident_names,
                handoff,
            );
        }
        let mut host_outputs = outputs.to_vec();
        host_outputs.extend(handoff.0.iter().map(|(node, _)| *node));
        self.evaluate_segment_keyed(
            (program_key, program),
            symbols,
            named,
            &host_outputs,
            resident_names,
            None,
        )
    }

    /// Whether this runtime keeps a handed-off output on the device: the selected engine is the
    /// Metal driver and no omega resource ceiling forbids caller-owned placement buffers. CPU and
    /// CUDA answer false and take the host path until CUDA has a device-output primitive.
    #[cfg(all(
        feature = "std",
        feature = "metal-output-placement",
        target_os = "macos"
    ))]
    pub(crate) fn retains_handoffs(&self) -> bool {
        matches!(self.engine, Engine::Gpu)
            && matches!(self.gpu_driver, Some(omega::backend::GpuDriver::Metal))
            && !has_resource_ceilings(self.omega_runtime.as_ref())
    }

    /// See the placed form of this method: without output placement nothing is retained.
    #[cfg(all(
        feature = "std",
        feature = "proxima-autograd",
        not(all(feature = "metal-output-placement", target_os = "macos"))
    ))]
    #[allow(clippy::unused_self)] // same signature on every backend; cuda has no device-output primitive yet
    pub(crate) fn retains_handoffs(&self) -> bool {
        false
    }

    #[cfg(all(
        feature = "std",
        feature = "proxima-autograd",
        feature = "metal-output-placement",
        target_os = "macos"
    ))]
    fn evaluate_segment_placed_handoff(
        &mut self,
        (program_key, program): (usize, &[Op]),
        symbols: &[u64],
        named: &[(&str, QuantizedBlock<'_>)],
        outputs: &[NodeId],
        resident_names: &BTreeSet<&str>,
        (handoff_out, handoff_in): (HandoffNames<'_>, HandoffNames<'_>),
    ) -> Result<Evaluated, InteropError> {
        let mut inputs = Vec::new();
        for (node, name) in handoff_in {
            let Some((_, buffer)) = self.handoffs.get(*name) else {
                continue;
            };
            if named.iter().any(|(host_name, _)| host_name == name) {
                return Err(InteropError::HandoffNameIsHostSourced {
                    name: (*name).into(),
                });
            }
            inputs.push((*node, buffer.clone(), 0usize));
        }
        let mut written = Vec::new();
        let mut shapes: Option<proxima_tensor::shape::Shapes> = None;
        for (node, name) in handoff_out {
            if named.iter().any(|(host_name, _)| host_name == name) {
                return Err(InteropError::HandoffNameIsHostSourced {
                    name: (*name).into(),
                });
            }
            let buffer = match self.held_handoff(program_key, name) {
                Some(held) => held,
                None => {
                    let stage_shapes = match shapes.take() {
                        Some(known) => known,
                        None => shapes_at(program, symbols, None)?,
                    };
                    let buffer = self.handoff_buffer(program_key, &stage_shapes, *node, name)?;
                    shapes = Some(stage_shapes);
                    buffer
                }
            };
            written.push((*node, buffer, 0usize));
        }
        let input_refs: Vec<(NodeId, &PlacedBuffer, usize)> = inputs
            .iter()
            .map(|(node, buffer, offset)| (*node, buffer, *offset))
            .collect();
        let output_refs: Vec<(NodeId, &PlacedBuffer, usize)> = written
            .iter()
            .map(|(node, buffer, offset)| (*node, buffer, *offset))
            .collect();
        let mut planned = outputs.to_vec();
        planned.extend(written.iter().map(|(node, _, _)| *node));
        self.evaluate_segment_with_placements_keyed(
            (resident_plans::SegmentKey::Local(program_key), program),
            symbols,
            named,
            &planned,
            resident_names,
            &SegmentMetalBindings {
                input_placements: &input_refs,
                output_placements: &output_refs,
                expert_sources: &BTreeMap::new(),
            },
        )
    }

    /// The session-owned buffer `name`'s producer wrote `node` into, when it was already
    /// allocated for `program_key`. Allocated once per producing program (`program_key` is
    /// structural, so a rebuilt identical program finds it) and rewritten in place by every
    /// later run, so a consumer plan holding it sees one stable buffer.
    #[cfg(all(
        feature = "std",
        feature = "proxima-autograd",
        feature = "metal-output-placement",
        target_os = "macos"
    ))]
    fn held_handoff(&self, program_key: usize, name: &str) -> Option<PlacedBuffer> {
        self.handoffs
            .get(name)
            .filter(|(owner, _)| *owner == program_key)
            .map(|(_, buffer)| buffer.clone())
    }

    /// Allocates and keeps `name`'s buffer for `node`, sized from the caller's `shapes`.
    #[cfg(all(
        feature = "std",
        feature = "proxima-autograd",
        feature = "metal-output-placement",
        target_os = "macos"
    ))]
    fn handoff_buffer(
        &mut self,
        program_key: usize,
        shapes: &proxima_tensor::shape::Shapes,
        node: NodeId,
        name: &str,
    ) -> Result<PlacedBuffer, InteropError> {
        let elements: u64 = shapes.of(node).iter().product();
        let rows = Evaluated::from_parts(node, Vec::new(), None);
        let buffer = allocate_placed_buffer(row_bytes(elements as usize, rows.root()))?;
        self.handoffs
            .insert(name.into(), (program_key, buffer.clone()));
        Ok(buffer)
    }

    /// [`Self::evaluate_segment`] with the plan-cache program identity named by
    /// the caller. The address default suits a program that lives as long as the
    /// runtime (the llm's partitions); a caller that rebuilds an identical
    /// program per call passes a structural key (`program_hash`) so its plans
    /// survive the rebuild.
    #[cfg_attr(feature = "instrument", proxima_telemetry::instrument(level = "debug"))]
    pub(crate) fn evaluate_segment_keyed(
        &mut self,
        (program_key, program): (usize, &[Op]),
        symbols: &[u64],
        named: &[(&str, QuantizedBlock<'_>)],
        outputs: &[NodeId],
        resident_names: &BTreeSet<&str>,
        expert_sources: Option<
            &alloc::collections::BTreeMap<NodeId, proxima_tensor::cpu::ExpertSource<'_>>,
        >,
    ) -> Result<Evaluated, InteropError> {
        self.settle_warm();
        let host_timing = event_enabled(module_path!(), Level::DEBUG);
        let resolve_started = std::time::Instant::now();
        let new_count = symbols.first().copied().unwrap_or_default() as usize;
        let kv_bound_extent = symbols.get(1).copied().unwrap_or_default() as usize;
        let exact_activations = self.exact_activations;
        let shape = (
            program_key,
            new_count,
            kv_bound_extent,
            outputs.into(),
            self.numeric_policy.epilogue_sources,
        );
        #[cfg(feature = "cuda")]
        if !self.kv_carry_pairs.is_empty() {
            self.segment_plans
                .iter_mut()
                .filter(|(key, _)| **key != shape)
                .for_each(|(_, plan)| omega::backend::park_cuda_carried(plan));
        }
        let plan = Self::resolve_segment_plan(
            &mut self.segment_plans,
            &mut self.plan_hits,
            &mut self.plan_misses,
            shape,
            || {
                let submission = submission_for(
                    self.projection_tuning,
                    #[cfg(all(feature = "metal", target_os = "macos"))]
                    self.dispatch_type,
                    self.command_buffer_chunks,
                    symbols,
                );
                #[cfg(all(
                    feature = "metal",
                    feature = "metal-attn-variants",
                    target_os = "macos"
                ))]
                let submission =
                    with_attention_variant(submission, self.attention_variant, symbols);
                let mut plan = if let Some(config) = &self.omega_runtime {
                    plan_with_omega_config(config, (program, symbols, named, outputs), submission)?
                } else if exact_activations {
                    plan_named_exact_submitted(
                        self.engine,
                        None,
                        (program, symbols, named, outputs),
                        self.numeric_policy,
                        submission,
                    )?
                } else {
                    plan_named_submitted(
                        self.engine,
                        None,
                        (program, symbols, named, outputs),
                        self.numeric_policy,
                        submission,
                    )?
                };
                mark_resident(&mut plan, resident_names);
                #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
                if self.plan_time_constants {
                    mark_plan_time_constants_resident(&mut plan);
                }
                #[cfg(all(feature = "metal", target_os = "macos"))]
                set_math_mode(&mut plan, self.math_mode)?;
                Ok(plan)
            },
        )?;
        let resolve_elapsed_us = resolve_started.elapsed().as_micros();
        #[cfg(feature = "cuda")]
        if !self.kv_carry_pairs.is_empty() {
            self.kv_carry_accepted = omega::backend::carry_cuda_rows(
                plan,
                &self.kv_carry_pairs,
                self.kv_carry_cached_rows,
            );
        }
        #[cfg(all(feature = "instrument", feature = "metal", target_os = "macos"))]
        let device_before = if host_timing {
            omega::metal::current_allocated_size().unwrap_or_default()
        } else {
            0
        };
        let execute_started = std::time::Instant::now();
        #[cfg(all(feature = "instrument", feature = "cuda"))]
        let result = if self.op_timing_armed {
            omega::backend::execute_plan_named_cuda_op_timed(plan, named, None)
                .map(|(evaluated, timings)| {
                    self.op_timings_taken = timings;
                    evaluated
                })
                .map_err(InteropError::from)
        } else {
            execute_plan_named_with_expert_sources(plan, named, expert_sources)
                .map_err(InteropError::from)
        };
        #[cfg(not(all(feature = "instrument", feature = "cuda")))]
        let result = execute_plan_named_with_expert_sources(plan, named, expert_sources)
            .map_err(InteropError::from);
        if host_timing {
            proxima_telemetry::debug!(
                resolve_us = resolve_elapsed_us as u64,
                execute_us = execute_started.elapsed().as_micros() as u64,
                plan_hits = self.plan_hits as u64,
                plan_misses = self.plan_misses as u64,
                "recurrent segment host timing after plan execute"
            );
            #[cfg(feature = "instrument")]
            {
                let stage = omega::backend::stage_totals();
                proxima_telemetry::debug!(
                    prepare_ms = stage.prepare_nanos as f64 / 1_000_000.0,
                    emit_ms = stage.emit_nanos as f64 / 1_000_000.0,
                    pipeline_lookup_ms = stage.pipeline_lookup_nanos as f64 / 1_000_000.0,
                    op_setup_ms = stage.op_setup_nanos as f64 / 1_000_000.0,
                    gpu_exec_ms = stage.gpu_exec_nanos as f64 / 1_000_000.0,
                    encode_dispatch_ms = stage.encode_dispatch_nanos as f64 / 1_000_000.0,
                    readback_ms = stage.readback_nanos as f64 / 1_000_000.0,
                    block_upload_ms = stage.block_upload_nanos as f64 / 1_000_000.0,
                    pipeline_compile_us = stage.pipeline_compile_nanos / 1_000,
                    resolve_steps_us = stage.resolve_steps_nanos / 1_000,
                    pipeline_misses = stage.pipeline_misses,
                    block_copied_bytes = stage.block_copied_bytes,
                    "recurrent segment stage totals after plan execute"
                );
            }
            #[cfg(all(feature = "instrument", feature = "metal", target_os = "macos"))]
            {
                proxima_telemetry::debug!(
                    device_before,
                    device_after = omega::metal::current_allocated_size().unwrap_or_default(),
                    device_delta = omega::metal::current_allocated_size()
                        .unwrap_or_default()
                        .saturating_sub(device_before),
                    "recurrent segment metal stage totals after plan execute"
                );
            }
        }
        result
    }

    /// CUDA entry of the one per-op timing contract: [`Self::evaluate_segment`] through the same
    /// cached plan, with each launch bracketed by CUDA events so the records come back in the
    /// [`OpGpuTiming`] shape Metal's twin returns. `expert_sources` must be empty: CUDA rejects them.
    #[cfg(all(feature = "instrument", feature = "cuda", not(target_os = "macos")))]
    pub(crate) fn evaluate_segment_op_timed(
        &mut self,
        program: &[Op],
        symbols: &[u64],
        named: &[(&str, QuantizedBlock<'_>)],
        outputs: &[NodeId],
        resident_names: &BTreeSet<&str>,
        expert_sources: &alloc::collections::BTreeMap<
            NodeId,
            proxima_tensor::cpu::ExpertSource<'_>,
        >,
    ) -> Result<(Evaluated, Vec<OpGpuTiming>), InteropError> {
        self.op_timing_armed = true;
        self.op_timings_taken.clear();
        let evaluated = self.evaluate_segment(
            program,
            symbols,
            named,
            outputs,
            resident_names,
            Some(expert_sources),
        );
        self.op_timing_armed = false;
        Ok((evaluated?, core::mem::take(&mut self.op_timings_taken)))
    }

    /// Diagnostic twin of [`Self::evaluate_segment`] for a routed gather.
    /// It resolves the identical cached segment plan and preserves its
    /// per-expert source substitutions, changing only command-buffer
    /// granularity so the caller can attribute GPU time to bound ops.
    #[cfg(all(feature = "instrument", feature = "metal", target_os = "macos"))]
    pub(crate) fn evaluate_segment_op_timed(
        &mut self,
        program: &[Op],
        symbols: &[u64],
        named: &[(&str, QuantizedBlock<'_>)],
        outputs: &[NodeId],
        resident_names: &BTreeSet<&str>,
        expert_sources: &alloc::collections::BTreeMap<
            NodeId,
            proxima_tensor::cpu::ExpertSource<'_>,
        >,
    ) -> Result<(Evaluated, Vec<OpGpuTiming>), InteropError> {
        let program_key = program.as_ptr() as usize;
        let new_count = symbols.first().copied().unwrap_or_default() as usize;
        let kv_bound_extent = symbols.get(1).copied().unwrap_or_default() as usize;
        let exact_activations = self.exact_activations;
        let mut profile_outputs = outputs.to_vec();
        for selected in [
            "PROXIMA_METAL_COMPARE_BOUND_NODE",
            "PROXIMA_METAL_MATERIALIZE_BOUND_NODE",
        ]
        .into_iter()
        .filter_map(|name| {
            std::env::var(name)
                .ok()
                .and_then(|value| value.parse::<u32>().ok())
                .map(NodeId)
        }) {
            if program
                .get(selected.0 as usize)
                .is_some_and(|operation| !matches!(operation, Op::Input { .. }))
                && !profile_outputs.contains(&selected)
            {
                profile_outputs.push(selected);
            }
        }
        let plan = Self::resolve_segment_plan(
            &mut self.segment_plans,
            &mut self.plan_hits,
            &mut self.plan_misses,
            (
                program_key,
                new_count,
                kv_bound_extent,
                profile_outputs.as_slice().into(),
                self.numeric_policy.epilogue_sources,
            ),
            || {
                let submission = submission_for(
                    self.projection_tuning,
                    #[cfg(all(feature = "metal", target_os = "macos"))]
                    omega::metal::DispatchType::Serial,
                    self.command_buffer_chunks,
                    symbols,
                );
                #[cfg(all(
                    feature = "metal",
                    feature = "metal-attn-variants",
                    target_os = "macos"
                ))]
                let submission =
                    with_attention_variant(submission, self.attention_variant, symbols);
                let mut plan = if let Some(config) = &self.omega_runtime {
                    plan_with_omega_config(
                        config,
                        (program, symbols, named, &profile_outputs),
                        submission,
                    )?
                } else if exact_activations {
                    plan_named_exact_submitted(
                        self.engine,
                        None,
                        (program, symbols, named, &profile_outputs),
                        self.numeric_policy,
                        submission,
                    )?
                } else {
                    plan_named_submitted(
                        self.engine,
                        None,
                        (program, symbols, named, &profile_outputs),
                        self.numeric_policy,
                        submission,
                    )?
                };
                mark_resident(&mut plan, resident_names);
                #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
                if self.plan_time_constants {
                    mark_plan_time_constants_resident(&mut plan);
                }
                set_math_mode(&mut plan, self.math_mode)?;
                Ok(plan)
            },
        )?;
        let cpu_reference = std::env::var("PROXIMA_METAL_COMPARE_BOUND_NODE")
            .ok()
            .and_then(|value| value.parse::<u32>().ok())
            .map(NodeId)
            .and_then(|selected| {
                let mut scratch = proxima_tensor::cpu::BufferPools::default();
                let mut validated = None;
                let expected = evaluate_quantized_named_exact_with_scratch_and_experts_with_binder(
                    program,
                    symbols,
                    named,
                    &profile_outputs,
                    &mut scratch,
                    &mut validated,
                    Some(expert_sources),
                    omega::cpu_step::cpu_step_binder,
                )
                .ok()?;
                let (values, _) = expected.get(selected)?;
                let mut reference = BTreeMap::new();
                reference.insert(selected, values.to_vec());
                Some(reference)
            });
        Ok(execute_plan_named_metal_op_timed_with_expert_sources(
            plan,
            named,
            expert_sources,
            cpu_reference.as_ref(),
        )?)
    }

    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
    pub(super) fn evaluate_segment_with_placements_and_expert_sources(
        &mut self,
        program: &[Op],
        symbols: &[u64],
        named: &[(&str, QuantizedBlock<'_>)],
        outputs: &[NodeId],
        resident_names: &BTreeSet<&str>,
        bindings: &SegmentMetalBindings<'_, '_>,
    ) -> Result<Evaluated, InteropError> {
        self.evaluate_segment_with_placements_keyed(
            (resident_plans::SegmentKey::Local(program.as_ptr() as usize), program),
            symbols,
            named,
            outputs,
            resident_names,
            bindings,
        )
    }

    /// [`Self::evaluate_segment_with_placements_and_expert_sources`] with the plan-cache program
    /// identity named by the caller, as [`Self::evaluate_segment_keyed`] does for the unplaced path:
    /// a caller that rebuilds an identical program per call passes its structural key so the plans
    /// survive the rebuild.
    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
    pub(super) fn evaluate_segment_with_placements_keyed(
        &mut self,
        (program_key, program): (resident_plans::SegmentKey, &[Op]),
        symbols: &[u64],
        named: &[(&str, QuantizedBlock<'_>)],
        outputs: &[NodeId],
        resident_names: &BTreeSet<&str>,
        bindings: &SegmentMetalBindings<'_, '_>,
    ) -> Result<Evaluated, InteropError> {
        reject_bounded_placed_execution(
            self.omega_runtime.as_ref(),
            bindings.input_placements,
            bindings.output_placements,
        )?;
        let host_timing = event_enabled(module_path!(), Level::DEBUG);
        let resolve_started = std::time::Instant::now();
        let new_count = symbols.first().copied().unwrap_or_default() as usize;
        let kv_bound_extent = symbols.get(1).copied().unwrap_or_default() as usize;
        let numerics = PlanNumerics {
            math_mode: self.math_mode,
            numeric_policy: self.numeric_policy,
            dense_mma_input_layout: self.dense_mma_input_layout,
            dispatch_type: self.dispatch_type,
            #[cfg(feature = "metal-attn-variants")]
            attention_variant: self.attention_variant,
            plan_time_constants: self.plan_time_constants,
            command_buffer_chunks: self.command_buffer_chunks,
            fuse_cached_attention: true,
            wavefront_schedule: self.wavefront_schedule,
            projection_tuning: self.projection_tuning,
            omega_runtime: self.omega_runtime.as_ref(),
        };
        let plan = Self::resolve_segment_plan(
            &mut self.placed_segment_plans,
            &mut self.plan_hits,
            &mut self.plan_misses,
            (
                program_key,
                new_count,
                kv_bound_extent,
                outputs.into(),
                self.numeric_policy.epilogue_sources,
            ),
            || {
                Self::build_placed_plan(
                    program,
                    symbols,
                    named,
                    outputs,
                    resident_names,
                    PlacedIo {
                        input: bindings.input_placements,
                        output: bindings.output_placements,
                        encoded: &[],
                    },
                    &numerics,
                )
            },
        )?;
        let resolve_elapsed_us = resolve_started.elapsed().as_micros();
        let execute_started = std::time::Instant::now();
        let result = execute_plan_named_with_placements_and_expert_sources(
            plan,
            named,
            bindings.input_placements,
            bindings.output_placements,
            bindings.expert_sources,
        )
        .map_err(InteropError::from);
        if host_timing {
            proxima_telemetry::debug!(
                resolve_us = resolve_elapsed_us as u64,
                execute_us = execute_started.elapsed().as_micros() as u64,
                plan_hits = self.plan_hits as u64,
                plan_misses = self.plan_misses as u64,
                "recurrent segment host timing after placed plan execute"
            );
            #[cfg(feature = "instrument")]
            {
                let stage = omega::backend::stage_totals();
                proxima_telemetry::debug!(
                    gpu_exec_nanos = stage.gpu_exec_nanos,
                    readback_nanos = stage.readback_nanos,
                    block_upload_nanos = stage.block_upload_nanos,
                    block_copied_bytes = stage.block_copied_bytes,
                    "recurrent segment stage totals after placed plan execute"
                );
            }
        }
        result
    }

    #[cfg(all(
        feature = "metal-output-placement",
        feature = "instrument",
        target_os = "macos"
    ))]
    pub(super) fn evaluate_segment_op_timed_with_placements(
        &mut self,
        program: &[Op],
        symbols: &[u64],
        named: &[(&str, QuantizedBlock<'_>)],
        outputs: &[NodeId],
        resident_names: &BTreeSet<&str>,
        placements: SegmentPlacements<'_>,
    ) -> Result<(Evaluated, Vec<OpGpuTiming>), InteropError> {
        let SegmentPlacements {
            input_placements,
            output_placements,
        } = placements;
        reject_bounded_placed_execution(
            self.omega_runtime.as_ref(),
            input_placements,
            output_placements,
        )?;
        let shape = (
            resident_plans::SegmentKey::Local(program.as_ptr() as usize),
            symbols.first().copied().unwrap_or_default() as usize,
            symbols.get(1).copied().unwrap_or_default() as usize,
            outputs.into(),
            self.numeric_policy.epilogue_sources,
        );
        let numerics = PlanNumerics {
            math_mode: self.math_mode,
            numeric_policy: self.numeric_policy,
            dense_mma_input_layout: self.dense_mma_input_layout,
            dispatch_type: omega::metal::DispatchType::Serial,
            #[cfg(feature = "metal-attn-variants")]
            attention_variant: self.attention_variant,
            plan_time_constants: self.plan_time_constants,
            command_buffer_chunks: self.command_buffer_chunks,
            fuse_cached_attention: true,
            wavefront_schedule: self.wavefront_schedule,
            projection_tuning: self.projection_tuning,
            omega_runtime: self.omega_runtime.as_ref(),
        };
        let plan = Self::resolve_segment_plan(
            &mut self.placed_segment_plans,
            &mut self.plan_hits,
            &mut self.plan_misses,
            shape,
            || {
                Self::build_placed_plan(
                    program,
                    symbols,
                    named,
                    outputs,
                    resident_names,
                    PlacedIo {
                        input: input_placements,
                        output: output_placements,
                        encoded: &self.encoded_outputs,
                    },
                    &numerics,
                )
            },
        )?;
        Ok(execute_plan_named_with_placements_op_timed(
            plan,
            named,
            input_placements,
            output_placements,
        )?)
    }

    /// [`Self::evaluate`]'s placed-KV counterpart: same `(new_count,
    /// merged_len)` plan-cache bookkeeping (`plan_hits`/`plan_misses` stay
    /// meaningful across both paths -- a caller reading them after the loop
    /// cannot tell which one ran), but plans and executes directly against
    /// `omega::metal` (`plan_named_placed`/[`execute_plan_named_with_placements`])
    /// rather than through `omega::backend`'s polymorphic entry point, and
    /// routes `input_placements`/`output_placements` into the execute call
    /// -- the whole reason this method exists next to [`Self::evaluate`]
    /// rather than adding a placement parameter there, since every other
    /// backend arm has no such parameter to accept. Clears `placed_plans`
    /// on every miss, same as `plans`/[`Self::resolve_cached_plan`] -- the
    /// identical superseded-`Plan` leak that clearing fixed there applies
    /// here unchanged: ordinary decode's `merged_len` strictly increases,
    /// so a miss means the previous entry can never be looked up again.
    /// Names the output nodes the placed plans built from now on store in their own numeric format:
    /// the narrow cache writes of a device kv ([`super::device_kv::KvPlacements::encoded`]). A plan
    /// already cached keeps the set it was built with; the set is a function of the program and the
    /// cache formats, which a runtime holds fixed across a generation.
    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
    pub(super) fn set_encoded_outputs(&mut self, encoded: &[(NodeId, NumericFormat)]) {
        if self.encoded_outputs != encoded {
            self.encoded_outputs.clear();
            self.encoded_outputs.extend_from_slice(encoded);
        }
    }

    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn evaluate_with_placements(
        &mut self,
        graph: u64,
        program: &[Op],
        symbols: &[u64],
        named: &[(&str, QuantizedBlock<'_>)],
        outputs: &[NodeId],
        resident_names: &BTreeSet<&str>,
        input_placements: &[(NodeId, &PlacedBuffer, usize)],
        output_placements: &[(NodeId, &PlacedBuffer, usize)],
        expert_sources: Option<&BTreeMap<NodeId, proxima_tensor::cpu::ExpertSource<'_>>>,
        kv_codecs: (Option<Codec>, Option<Codec>),
        verifying: bool,
    ) -> Result<Evaluated, InteropError> {
        self.settle_warm();
        reject_bounded_placed_execution(
            self.omega_runtime.as_ref(),
            input_placements,
            output_placements,
        )?;
        let probe = resident_plans::probe(
            graph,
            symbols,
            outputs,
            self.numeric_policy.epilogue_sources,
            kv_codecs,
        )?;
        let numerics = PlanNumerics {
            math_mode: self.math_mode,
            numeric_policy: self.numeric_policy,
            dense_mma_input_layout: self.dense_mma_input_layout,
            dispatch_type: self.dispatch_type,
            #[cfg(feature = "metal-attn-variants")]
            attention_variant: self.attention_variant,
            plan_time_constants: self.plan_time_constants,
            command_buffer_chunks: self.command_buffer_chunks,
            fuse_cached_attention: true,
            wavefront_schedule: self.wavefront_schedule,
            projection_tuning: self.projection_tuning,
            omega_runtime: self.omega_runtime.as_ref(),
        };
        let decode_shaped = probe.0 == 1;
        let budget = self.resident_prefill_plan_bytes;
        // a decode lookup is the signal prefill is over: a prompt-width
        // plan's arena scales with the prompt (402 MB at 970 tokens), so only
        // what fits `resident_prefill_plan_bytes` outlives it. With a decode
        // plan already resident nothing is built here, so the release waits
        // for the GPU; otherwise it is dropped before a build allocates
        // beside it.
        let defer_release =
            decode_shaped && !self.decode_plans.is_empty() && expert_sources.is_none();
        let released = if decode_shaped {
            resident_plans::evict_to(
                &mut self.placed_plans,
                &mut self.placed_order,
                budget,
                None,
                resident_plans::plan_bytes,
            )
        } else {
            Vec::new()
        };
        let retired_plans = if defer_release {
            released
        } else {
            drop(released);
            Vec::new()
        };
        let cache = if decode_shaped {
            &mut self.decode_plans
        } else {
            &mut self.placed_plans
        };
        let mut declined = None;
        let recent = resident_plans::recent_plan(cache, &self.placed_order, probe);
        let plan = if let Some(plan) = recent {
            #[cfg(feature = "instrument")]
            debug!(
                new_count = probe.0 as u64,
                kv_bound_extent = probe.1 as u64,
                decode_shaped,
                resident = true,
                epilogue_sources = probe.3,
                kv_binding = ?probe.4,
                near_plan = false,
                "decode_plan_lookup: reused the last resident plan"
            );
            self.plan_hits += 1;
            plan
        } else {
            let shape = resident_plans::own_key(probe);
            let near_plan = if self.plan_refit {
                Self::take_widest_near_plan(cache, &shape, |key, wanted, _| {
                    resident_plans::admits_near_plan(key, wanted)
                })
            } else {
                None
            };
            #[cfg(feature = "instrument")]
            debug!(
                new_count = shape.0 as u64,
                kv_bound_extent = shape.1 as u64,
                decode_shaped,
                resident = cache.contains_key(&shape),
                epilogue_sources = shape.3,
                kv_binding = ?shape.4,
                near_plan = near_plan.is_some(),
                "decode_plan_lookup: a resident key hits, a near plan refits, anything else builds"
            );
            let build = || {
                if let Some((near_key, mut near)) = near_plan {
                    match resident_plans::refit_near_plan(&mut near, &near_key, symbols)? {
                        None => {
                            self.plan_refits += 1;
                            resident_plans::PLAN_REFITS.add(1, &[]);
                            return Ok(near);
                        }
                        Some(standing) => declined = Some((standing, near)),
                    }
                }
                resident_plans::PLAN_BUILDS.add(1, &[]);
                let plan = Self::build_placed_plan(
                    program,
                    symbols,
                    named,
                    outputs,
                    resident_names,
                    PlacedIo {
                        input: input_placements,
                        output: output_placements,
                        encoded: &self.encoded_outputs,
                    },
                    &numerics,
                )?;
                refuse_narrow_cache_without_fused_reader(&plan, kv_codecs)?;
                Ok(plan)
            };
            if decode_shaped {
                Self::resolve_cached_plan(
                    &mut self.decode_plans,
                    &mut self.plan_hits,
                    &mut self.plan_misses,
                    shape,
                    build,
                )?
            } else {
                Self::resolve_retained_plan(
                    &mut self.placed_plans,
                    &mut self.placed_order,
                    &mut self.plan_hits,
                    &mut self.plan_misses,
                    shape,
                    budget,
                    build,
                )?
            }
        };
        // Width determines retention. A multi-row verifier still submits decode work.
        plan.set_decode_submission(decode_shaped || verifying);
        let executed = if let Some(expert_sources) = expert_sources {
            execute_plan_named_with_placements_and_expert_sources(
                plan,
                named,
                input_placements,
                output_placements,
                expert_sources,
            )
        } else {
            execute_plan_named_with_placements_overlapping(
                plan,
                named,
                input_placements,
                output_placements,
                move || drop(retired_plans),
            )
        };
        if executed.is_err() {
            // a plan whose execute failed may have work in flight against its
            // arena; it must not be resumed by a later generation
            self.decode_plans.clear();
            self.placed_plans.clear();
            self.placed_order.clear();
        } else if !decode_shaped {
            if let Some((key, plan)) = declined {
                self.placed_plans.entry(key).or_insert(plan);
            }
            // the plan just run has built its arena, so its bytes are known
            // only now; it stays, whatever it costs, and older plans pay
            resident_plans::trim_after_use(
                &mut self.placed_plans,
                &mut self.placed_order,
                budget,
                resident_plans::plan_bytes,
            );
        }
        Ok(executed?)
    }

    /// [`Self::resolve_cached_plan`] for prompt-width shapes: a miss keeps the
    /// plans already cached instead of clearing them, so a request that
    /// repeats an earlier shape finds its plan. `budget` bounds the output-slot
    /// bytes kept (`ServingConfig::resident_prefill_plan_bytes`): before a
    /// build, [`resident_plans::make_room`] evicts least recently used plans
    /// until the plan about to be built is expected to fit beside what stays;
    /// the caller evicts to `budget` once the plan has executed and its arena
    /// size is known. `budget == 0` evicts everything on every miss, which is
    /// `resolve_cached_plan`'s clear-on-miss.
    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
    pub(super) fn resolve_retained_plan<'cache>(
        cache: &'cache mut alloc::collections::BTreeMap<
            resident_plans::DecodePlanKey,
            omega::metal::Plan,
        >,
        order: &mut Vec<resident_plans::DecodePlanKey>,
        plan_hits: &mut usize,
        plan_misses: &mut usize,
        shape: resident_plans::DecodePlanKey,
        budget: usize,
        build: impl FnOnce() -> Result<omega::metal::Plan, InteropError>,
    ) -> Result<&'cache mut omega::metal::Plan, InteropError> {
        use alloc::collections::btree_map::Entry;

        if !cache.contains_key(&shape) {
            drop(resident_plans::make_room(
                cache,
                order,
                budget,
                shape.0,
                resident_plans::plan_bytes,
            ));
        }
        resident_plans::touch(order, &shape);
        match cache.entry(shape) {
            Entry::Occupied(entry) => {
                *plan_hits += 1;
                Ok(entry.into_mut())
            }
            Entry::Vacant(entry) => {
                *plan_misses += 1;
                let plan = build()?;
                Ok(entry.insert(plan))
            }
        }
    }

    /// Every [`Self::placed_plans`] build closure's shared body -- the class
    /// fix for the defect ROW 329's slice found: `evaluate_op_timed_with_placements`
    /// and `evaluate_dispatch_timed_with_placements` used to build their own
    /// `plan_named_placed` + `mark_resident` inline, never calling
    /// `set_math_mode`/a dispatch type, so a shape first resolved through
    /// either diagnostic path entered the cache carrying the DEFAULT math
    /// mode / dispatch type, and a later hit from [`Self::evaluate_with_placements`]
    /// (the production path) silently served that wrong mode. Folding all
    /// three closures through this one function makes every placed-plan
    /// build path correct by construction -- there is no longer a second
    /// closure body that can forget the call.
    ///
    /// Takes `numerics` as one reference rather than `math_mode`/
    /// `numeric_policy`/`dispatch_type` as three positional copies --
    /// [`PlanNumerics`] groups exactly the three [`ServingConfig`] knobs
    /// every caller below already reads and threads together, so the
    /// signature says that instead of leaving it to be true by convention
    /// (and drops the argument count back under clippy's threshold without
    /// an `#[allow]`).
    ///
    /// `numeric_policy` is now passed INTO `plan_named_placed` at
    /// construction, never set afterward (`omega::metal::Plan::
    /// numeric_policy`'s own doc: the policy is fixed for a plan's whole
    /// life) -- `set_math_mode` runs after construction only to NARROW the
    /// compiled `MathMode` within that already-bound policy, and is now
    /// fallible for exactly that reason.
    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
    pub(super) fn build_placed_plan(
        program: &[Op],
        symbols: &[u64],
        named: &[(&str, QuantizedBlock<'_>)],
        outputs: &[NodeId],
        resident_names: &BTreeSet<&str>,
        placed: PlacedIo<'_>,
        numerics: &PlanNumerics<'_>,
    ) -> Result<omega::metal::Plan, InteropError> {
        let input_placements = placed.input;
        let output_placements = placed.output;
        let placed_input_nodes: Vec<NodeId> =
            input_placements.iter().map(|(node, _, _)| *node).collect();
        let submission = submission_for(
            numerics.projection_tuning,
            numerics.dispatch_type,
            numerics.command_buffer_chunks,
            symbols,
        );
        #[cfg(feature = "metal-attn-variants")]
        let submission = with_attention_variant(submission, numerics.attention_variant, symbols);
        let mut plan = if let Some(config) = numerics.omega_runtime {
            omega::metal::plan_named_with_config_and_placed_inputs(
                program,
                symbols,
                named,
                outputs,
                config,
                omega::metal::PlacedPlanOptions {
                    placed_input_nodes: &placed_input_nodes,
                    has_output_placements: !output_placements.is_empty(),
                    fuse_cached_attention: numerics.fuse_cached_attention,
                    submission,
                },
            )?
        } else {
            plan_named_with_placed_inputs_laid_out(
                program,
                symbols,
                named,
                outputs,
                (numerics.numeric_policy, numerics.dense_mma_input_layout),
                &placed_input_nodes,
                (numerics.fuse_cached_attention, numerics.wavefront_schedule),
                submission,
            )?
        };
        plan.mark_resident(resident_names);
        plan.set_encoded_outputs(placed.encoded.iter().copied())?;
        if numerics.plan_time_constants {
            plan.mark_plan_time_constants_resident();
        }
        plan.set_math_mode(numerics.math_mode)?;
        Ok(plan)
    }

    /// [`Self::evaluate_with_placements`]'s diagnostic counterpart, same
    /// relationship [`Self::evaluate_op_timed`] already has to
    /// [`Self::evaluate`]: identical plan-cache lookup against
    /// [`Self::placed_plans`], but
    /// [`omega::metal::execute_plan_named_with_placements_op_timed`] commits
    /// and waits on ITS OWN command buffer per op instead of the whole
    /// program's one, so [`OpGpuTiming`] comes back for the default decode
    /// path's placed-KV shape the same way [`Self::evaluate_op_timed`]
    /// already does for the two-range path. Reachable only behind the
    /// `instrument` feature when `PROXIMA_METAL_OP_PROFILE_STEP` selects
    /// the current step in either the placed-KV or the full-graph path.
    #[cfg(all(
        feature = "metal-output-placement",
        feature = "instrument",
        target_os = "macos"
    ))]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn evaluate_op_timed_with_placements(
        &mut self,
        program: &[Op],
        symbols: &[u64],
        named: &[(&str, QuantizedBlock<'_>)],
        outputs: &[NodeId],
        resident_names: &BTreeSet<&str>,
        input_placements: &[(NodeId, &PlacedBuffer, usize)],
        output_placements: &[(NodeId, &PlacedBuffer, usize)],
        kv_codecs: (Option<Codec>, Option<Codec>),
    ) -> Result<(Evaluated, Vec<OpGpuTiming>), InteropError> {
        reject_bounded_placed_execution(
            self.omega_runtime.as_ref(),
            input_placements,
            output_placements,
        )?;
        let shape = resident_plans::decode_plan_key(
            super::program_hash(program),
            symbols,
            outputs,
            self.numeric_policy.epilogue_sources,
            kv_codecs,
        )?;
        let numerics = PlanNumerics {
            math_mode: self.math_mode,
            numeric_policy: self.numeric_policy,
            dense_mma_input_layout: self.dense_mma_input_layout,
            dispatch_type: self.dispatch_type,
            #[cfg(feature = "metal-attn-variants")]
            attention_variant: self.attention_variant,
            plan_time_constants: self.plan_time_constants,
            command_buffer_chunks: self.command_buffer_chunks,
            fuse_cached_attention: true,
            wavefront_schedule: self.wavefront_schedule,
            projection_tuning: self.projection_tuning,
            omega_runtime: self.omega_runtime.as_ref(),
        };
        let plan = Self::resolve_cached_plan(
            &mut self.placed_plans,
            &mut self.plan_hits,
            &mut self.plan_misses,
            shape,
            || {
                Self::build_placed_plan(
                    program,
                    symbols,
                    named,
                    outputs,
                    resident_names,
                    PlacedIo {
                        input: input_placements,
                        output: output_placements,
                        encoded: &self.encoded_outputs,
                    },
                    &numerics,
                )
            },
        )?;
        Ok(execute_plan_named_with_placements_op_timed(
            plan,
            named,
            input_placements,
            output_placements,
        )?)
    }

    /// [`Self::evaluate_with_placements`]'s per-dispatch GPU-timestamp
    /// counterpart -- same plan-cache lookup, but
    /// [`omega::execute_plan_named_with_placements_dispatch_timed`] submits
    /// the SAME single command buffer the production path does and reads
    /// `MTLCounterSampleBuffer` timestamps bracketing every dispatch
    /// instead of one command buffer per op
    /// ([`Self::evaluate_op_timed_with_placements`]'s own shape, which ROW
    /// 298's own finding says does not reproduce the batched buffer's
    /// cost). Reachable only behind `instrument` and only from
    /// `run_decode_loop_placed_kv`'s own `PROXIMA_METAL_DISPATCH_PROFILE_STEP`
    /// branch. That same call site also reads `PROXIMA_METAL_ENCODER_SPLIT_AT`
    /// (ROW 329, same one-env-var-per-diagnostic convention as
    /// `PROXIMA_DUPLICATE_HEAD`/`PROXIMA_METAL_OP_PROFILE_STEP` above) and
    /// applies it to the resolved plan via
    /// [`omega::metal::Plan::set_encoder_split_at`] AFTER the cache lookup
    /// below, never inside the build closure: measured directly (a
    /// `debug!` trace that showed `plan_encoder_split_at=None` reaching
    /// [`omega::metal::execute_plan_with_placements_dispatch_timed`] despite
    /// this call setting it), `ServingConfig::kv_bucket_tokens` rounds
    /// several consecutive steps' KV extents onto the SAME cache key, so
    /// the plan this call's own step reuses is often one
    /// [`Self::evaluate_with_placements`]'s closure already inserted --
    /// build-time-only would silently no-op on that hit.
    #[cfg(all(
        feature = "metal-output-placement",
        feature = "instrument",
        target_os = "macos"
    ))]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn evaluate_dispatch_timed_with_placements(
        &mut self,
        program: &[Op],
        symbols: &[u64],
        named: &[(&str, QuantizedBlock<'_>)],
        outputs: &[NodeId],
        resident_names: &BTreeSet<&str>,
        input_placements: &[(NodeId, &PlacedBuffer, usize)],
        output_placements: &[(NodeId, &PlacedBuffer, usize)],
        kv_codecs: (Option<Codec>, Option<Codec>),
    ) -> Result<omega::metal::DispatchTimedOutcome, InteropError> {
        reject_bounded_placed_execution(
            self.omega_runtime.as_ref(),
            input_placements,
            output_placements,
        )?;
        let shape = resident_plans::decode_plan_key(
            super::program_hash(program),
            symbols,
            outputs,
            self.numeric_policy.epilogue_sources,
            kv_codecs,
        )?;
        let numerics = PlanNumerics {
            math_mode: self.math_mode,
            numeric_policy: self.numeric_policy,
            dense_mma_input_layout: self.dense_mma_input_layout,
            dispatch_type: self.dispatch_type,
            #[cfg(feature = "metal-attn-variants")]
            attention_variant: self.attention_variant,
            plan_time_constants: self.plan_time_constants,
            command_buffer_chunks: self.command_buffer_chunks,
            fuse_cached_attention: true,
            wavefront_schedule: self.wavefront_schedule,
            projection_tuning: self.projection_tuning,
            omega_runtime: self.omega_runtime.as_ref(),
        };
        let plan = Self::resolve_cached_plan(
            &mut self.placed_plans,
            &mut self.plan_hits,
            &mut self.plan_misses,
            shape,
            || {
                Self::build_placed_plan(
                    program,
                    symbols,
                    named,
                    outputs,
                    resident_names,
                    PlacedIo {
                        input: input_placements,
                        output: output_placements,
                        encoded: &self.encoded_outputs,
                    },
                    &numerics,
                )
            },
        )?;
        // Applied AFTER the cache lookup, not inside the build closure above:
        // this shape's `Plan` is just as likely to have been inserted by
        // `Self::evaluate_with_placements`'s own closure (a HIT here on a
        // step where `PROXIMA_METAL_DISPATCH_PROFILE_STEP` was unset, since
        // `ServingConfig::kv_bucket_tokens` rounds several consecutive
        // steps' KV extents to the SAME cache key) as by this function's
        // own closure -- a build-time-only `set_encoder_split_at` call
        // would silently no-op on that hit path. Cheap and always correct
        // to set unconditionally: unlike `set_math_mode`, this field never
        // invalidates `resolved_steps` (this same function's own doc).
        plan.set_encoder_split_at(encoder_split_at_from_env());
        #[cfg(all(feature = "instrument", feature = "metal", target_os = "macos"))]
        Self::emit_dispatch_profile_kernels(plan);
        Ok(execute_plan_named_with_placements_dispatch_timed(
            plan,
            named,
            input_placements,
            output_placements,
        )?)
    }

    /// [`Self::evaluate`]/[`Self::evaluate_op_timed`]/
    /// [`Self::evaluate_with_placements`]/
    /// [`Self::evaluate_op_timed_with_placements`]'s shared cache-lookup
    /// step, split out so the eviction policy lives in exactly one place and
    /// so every caller gets back the `Plan` it just resolved rather than a
    /// shape it must look up again -- the second lookup was the only reason
    /// `InteropError::PlanCacheEntryVanished` (now deleted) existed, for a
    /// state (a key missing immediately after this function inserted it)
    /// that cannot occur: [`alloc::collections::btree_map::Entry`] proves it
    /// at the type level instead.
    ///
    /// Generic over the cached `Plan` type because [`Self::plans`] and
    /// [`Self::placed_plans`] key different `Plan` types while sharing this
    /// exact hit/miss/evict policy. The output set is part of the key because
    /// decode can add the logits root only on the final batch.
    ///
    /// This struct's own [`Self::plans`] field comment already proved
    /// ordinary autoregressive decode's `cached_len` strictly increases, so
    /// a `Plan` keyed on it is NEVER looked up again once superseded --
    /// measured directly: `plan_cache_len`/`plan_misses` both grew 1:1 with
    /// the step index (`plan_hits` stayed 0) across a real decode, while
    /// `phys_footprint_bytes` climbed and `omega::metal::current_allocated_size()`
    /// stayed flat over the same steps -- the growth is a Rust-heap leak of
    /// superseded `Plan`s, not a Metal-driver allocation. Clearing the map on
    /// every miss keeps the one entry the doc's own rationale says is worth
    /// keeping (an immediate same-shape replay lands as a hit BEFORE the
    /// next miss would evict it) while making superseded entries collectible
    /// instead of retained for the rest of the call.
    /// One structured `debug!` event per genuine bucket-crossing miss: how
    /// much of the plan [`omega::metal::Plan::shape_footprint`] reports
    /// actually moved, against the immediately prior miss's own plan --
    /// answering "does a bucket crossing rebuild the whole plan, or move a
    /// handful of positions" rather than assuming either. `node_total` is
    /// `max(previous.len(), next.len())`: a position present in only one
    /// plan (an op the fresh bind added or dropped) counts as changed on
    /// both the shape and the op tallies, attributed to whichever side has
    /// it.
    #[cfg(all(feature = "instrument", feature = "metal", target_os = "macos"))]
    fn emit_plan_footprint_diff(
        previous_footprint: &[(
            u32,
            &'static str,
            alloc::vec::Vec<u64>,
            alloc::vec::Vec<i64>,
        )],
        previous_kernel_keys: &[alloc::string::String],
        plan: &omega::metal::Plan,
    ) {
        let next_footprint = plan.shape_footprint();
        let next_kernel_keys = plan.kernel_keys().unwrap_or_default();
        let node_total = previous_footprint.len().max(next_footprint.len());
        let mut shape_diff_nodes = 0u64;
        let mut op_diff_nodes = 0u64;
        let mut op_diff_kind_histogram: alloc::collections::BTreeMap<&'static str, u64> =
            alloc::collections::BTreeMap::new();
        for position in 0..node_total {
            let previous_entry = previous_footprint.get(position);
            let next_entry = next_footprint.get(position);
            let shapes_differ = previous_entry.map(|(_, _, extents, _)| extents)
                != next_entry.map(|(_, _, extents, _)| extents);
            let ops_differ = previous_entry != next_entry;
            if shapes_differ {
                shape_diff_nodes += 1;
            }
            if ops_differ {
                op_diff_nodes += 1;
                let kind = next_entry
                    .or(previous_entry)
                    .map_or("absent", |(_, kind, ..)| *kind);
                *op_diff_kind_histogram.entry(kind).or_insert(0) += 1;
                // prefill599 changed-ops row dump: one line per differing
                // position, the row-level payload the aggregate histogram
                // above cannot answer (which node, whose reduced axis
                // moved, whether the kernel identity itself moved).
                // instrument-gated, fires only on a genuine bucket-crossing
                // miss (rare), so this is never on the default decode path.
                let previous_key = previous_kernel_keys.get(position);
                let next_key = next_kernel_keys.get(position);
                debug!(
                    position = position as u64,
                    previous_node = ?previous_entry.map(|(node, ..)| *node),
                    next_node = ?next_entry.map(|(node, ..)| *node),
                    kind,
                    previous_extents = ?previous_entry.map(|(_, _, extents, _)| extents),
                    next_extents = ?next_entry.map(|(_, _, extents, _)| extents),
                    previous_strides = ?previous_entry.map(|(_, _, _, strides)| strides),
                    next_strides = ?next_entry.map(|(_, _, _, strides)| strides),
                    previous_kernel_cache_key = ?previous_key,
                    next_kernel_cache_key = ?next_key,
                    kernel_cache_key_identical = previous_key == next_key,
                    "plan_footprint_diff_row: one differing position in a bucket-crossing miss"
                );
            }
        }
        let op_count_identical = previous_footprint.len() == next_footprint.len();
        let kinds_sequence_identical = previous_footprint
            .iter()
            .map(|(_, kind, ..)| *kind)
            .eq(next_footprint.iter().map(|(_, kind, ..)| *kind));
        let kernel_cache_keys_identical = previous_kernel_keys == next_kernel_keys;
        debug!(
            node_total = node_total as u64,
            shape_diff_nodes,
            op_diff_nodes,
            op_diff_kind_histogram = ?op_diff_kind_histogram,
            op_count_identical,
            kinds_sequence_identical,
            kernel_cache_keys_identical,
            "plan_footprint_diff: bucket-crossing miss against the immediately prior plan"
        );
    }

    /// One `debug!` per resolved position of the plan a dispatch profile times:
    /// the kernel cache key and launch grid next to the extents, so a
    /// per-dispatch timing diff between two runs can name the kernel and the
    /// thread count whose time moved, not only its op kind.
    #[cfg(all(feature = "instrument", feature = "metal", target_os = "macos"))]
    fn emit_dispatch_profile_kernels(plan: &omega::metal::Plan) {
        let footprint = plan.shape_footprint();
        let kernel_keys = plan.kernel_keys().unwrap_or_default();
        let grids = plan.kernel_grids().unwrap_or_default();
        for (position, (node, kind, extents, _)) in footprint.iter().enumerate() {
            let grid = grids.get(position);
            debug!(
                position = position as u64,
                node = u64::from(*node),
                kind = *kind,
                extents = ?extents,
                kernel_cache_key = ?kernel_keys.get(position),
                grid_threads = grid.map_or(0, |spec| spec.threads),
                threadgroup_width = ?grid.and_then(|spec| spec.threadgroup_width),
                "dispatch_profile_kernel: the kernel key and launch grid this position runs"
            );
        }
    }

    /// [`Self::take_near_plan`] that takes the widest compatible plan: keys sort by
    /// `new_count` first, so the last match is the widest, the one that admits the
    /// most rows after a refit. Returns the key too, so a plan
    /// whose refit is declined goes back where it was.
    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
    pub(super) fn take_widest_near_plan<Key: Ord + Clone, PlanType>(
        cache: &mut alloc::collections::BTreeMap<Key, PlanType>,
        shape: &Key,
        compatible: impl Fn(&Key, &Key, &PlanType) -> bool,
    ) -> Option<(Key, PlanType)> {
        if cache.contains_key(shape) {
            return None;
        }
        let near = cache
            .iter()
            .rev()
            .find(|(key, plan)| compatible(key, shape, plan))
            .map(|(key, _)| key.clone())?;
        cache.remove(&near).map(|plan| (near, plan))
    }

    /// The cached plan a miss at `shape` can be refitted from: removed from
    /// `cache` when its key differs from `shape` only in `kv_bound_extent`
    /// (same new-token count, outputs and epilogue sources), `None` on a hit
    /// or when no such plan is cached. [`Self::resolve_cached_plan`]'s
    /// clear-on-miss policy would drop this plan on the very next line, so
    /// taking it costs nothing; the build closure then tries
    /// `refit_symbols` on it before building from scratch, which is what
    /// makes a bucket crossing cheaper than a plan build when only the
    /// attention key range moved.
    #[cfg(feature = "gpu")]
    pub(super) fn take_near_plan<Key: Ord + Clone, PlanType>(
        cache: &mut alloc::collections::BTreeMap<Key, PlanType>,
        shape: &Key,
        compatible: impl Fn(&Key, &Key, &PlanType) -> bool,
    ) -> Option<PlanType> {
        if cache.contains_key(shape) {
            return None;
        }
        let near = cache
            .iter()
            .find(|(key, plan)| compatible(key, shape, plan))
            .map(|(key, _)| key.clone())?;
        cache.remove(&near)
    }

    /// Moves the cached CUDA plan of `shape`'s width class to `shape`'s symbols and
    /// re-keys it, so the lookup that follows is a hit. A KV-length move patches the
    /// fused cached attention; a row move repacks a movable wide plan and otherwise
    /// re-binds, reusing every kernel whose bound op is unchanged.
    #[cfg(feature = "cuda")]
    pub(super) fn refit_near_cuda_plan(
        cache: &mut alloc::collections::BTreeMap<(usize, usize, Vec<NodeId>, bool, u64), Plan>,
        shape: &(usize, usize, Vec<NodeId>, bool, u64),
        symbols: &[u64],
        numeric_policy: proxima_numeric::NumericPolicy,
    ) -> Result<(), InteropError> {
        let Some(mut near) = Self::take_near_plan(cache, shape, |key, wanted, _| {
            key.3 == wanted.3 && key.4 == wanted.4 && same_width_class(key, wanted)
        }) else {
            debug!(
                new_count = shape.0 as u64,
                kv_bound_extent = shape.1 as u64,
                near_plan = false,
                "decode step: no near cuda plan to refit"
            );
            return Ok(());
        };
        debug!(
            new_count = shape.0 as u64,
            kv_bound_extent = shape.1 as u64,
            near_plan = true,
            "decode step: refitting near cuda plan"
        );
        if omega::backend::refit_cuda_symbols(&mut near, symbols, numeric_policy)? {
            cache.insert(shape.clone(), near);
        } else {
            omega::backend::park_cuda_carried(&mut near);
        }
        Ok(())
    }

    #[cfg(any(test, all(feature = "metal", target_os = "macos")))]
    #[cfg_attr(feature = "instrument", proxima_telemetry::instrument(level = "debug"))]
    pub(super) fn resolve_cached_plan<'cache, PlanKey, PlanType>(
        cache: &'cache mut alloc::collections::BTreeMap<PlanKey, PlanType>,
        plan_hits: &mut usize,
        plan_misses: &mut usize,
        shape: PlanKey,
        build: impl FnOnce() -> Result<PlanType, InteropError>,
    ) -> Result<&'cache mut PlanType, InteropError>
    where
        PlanKey: Ord,
    {
        use alloc::collections::btree_map::Entry;

        #[cfg(feature = "instrument")]
        let resolve_plan_started = proxima_tensor::instrument::read_ticks();

        if !cache.contains_key(&shape) {
            cache.clear();
        }
        let result = match cache.entry(shape) {
            Entry::Occupied(entry) => {
                *plan_hits += 1;
                Ok(entry.into_mut())
            }
            Entry::Vacant(entry) => {
                *plan_misses += 1;
                #[cfg(feature = "instrument")]
                let build_started = proxima_tensor::instrument::read_ticks();
                let plan = build()?;
                #[cfg(feature = "instrument")]
                debug!(
                    plan_misses = *plan_misses as u64,
                    plan_hits = *plan_hits as u64,
                    build_ns = proxima_tensor::instrument::ticks_to_nanos(
                        proxima_tensor::instrument::elapsed_ticks(build_started)
                    ),
                    "decode_plan_built: no resident plan matched this shape key, so one was lowered and bound"
                );
                Ok(entry.insert(plan))
            }
        };

        #[cfg(feature = "instrument")]
        {
            RESOLVE_PLAN_CALLS.add(1, &[]);
            RESOLVE_PLAN_TICKS.add(
                proxima_tensor::instrument::elapsed_ticks(resolve_plan_started),
                &[],
            );
        }

        result
    }

    pub(super) fn resolve_kept_plan<'cache, PlanType>(
        cache: &'cache mut alloc::collections::BTreeMap<
            (usize, usize, Vec<NodeId>, bool, u64),
            PlanType,
        >,
        plan_hits: &mut usize,
        plan_misses: &mut usize,
        shape: (usize, usize, Vec<NodeId>, bool, u64),
        build: impl FnOnce() -> Result<PlanType, InteropError>,
    ) -> Result<&'cache mut PlanType, InteropError> {
        use alloc::collections::btree_map::Entry;

        match cache.entry(shape) {
            Entry::Occupied(entry) => {
                *plan_hits += 1;
                Ok(entry.into_mut())
            }
            Entry::Vacant(entry) => {
                *plan_misses += 1;
                Ok(entry.insert(build()?))
            }
        }
    }

    /// Parks the carried device state of every plan but the one about to run
    /// when the running plan changes, then makes room for a miss by dropping
    /// only the plans of the same width class: the decode plan and the wide
    /// plan stay resident side by side.
    #[cfg(feature = "cuda")]
    fn settle_cuda_plans(&mut self, shape: &CudaPlanKey) {
        if self.active_cuda_shape.as_ref() != Some(shape) {
            self.plans
                .iter_mut()
                .filter(|(key, _)| *key != shape)
                .for_each(|(_, plan)| omega::backend::park_cuda_carried(plan));
            self.active_cuda_shape = Some(shape.clone());
        }
        if !self.plans.contains_key(shape) {
            self.plans.retain(|key, _| !same_width_class(key, shape));
        }
    }

    /// A runtime that resumes `home`'s resident plans when they were built
    /// under the same [`CudaPlanIdentity`] as `config`, and returns them on drop.
    #[cfg(all(feature = "cuda", not(all(feature = "metal-output-placement", target_os = "macos"))))]
    pub(super) fn resuming_cuda(home: &Arc<CudaResidentPlans>, config: &ServingConfig) -> Self {
        let mut runtime = Self::new(config);
        if let Some(identity) = CudaPlanIdentity::of(config).filter(|_| runtime.uses_gpu()) {
            runtime.plans = home.take(&identity);
            runtime.cuda_home = Some((Arc::clone(home), identity));
        }
        runtime
    }

    pub(super) fn resolve_segment_plan<'cache, PlanType, Key: Ord>(
        cache: &'cache mut alloc::collections::BTreeMap<
            (Key, usize, usize, SegmentRoots, bool),
            PlanType,
        >,
        plan_hits: &mut usize,
        plan_misses: &mut usize,
        shape: (Key, usize, usize, SegmentRoots, bool),
        build: impl FnOnce() -> Result<PlanType, InteropError>,
    ) -> Result<&'cache mut PlanType, InteropError> {
        use alloc::collections::btree_map::Entry;

        match cache.entry(shape) {
            Entry::Occupied(entry) => {
                *plan_hits += 1;
                Ok(entry.into_mut())
            }
            Entry::Vacant(entry) => {
                *plan_misses += 1;
                let plan = build()?;
                Ok(entry.insert(plan))
            }
        }
    }

    /// Number of retained shape classes for token_breakdown_metal.
    #[cfg(all(feature = "instrument", feature = "metal", target_os = "macos"))]
    pub(crate) fn plans_len(&self) -> usize {
        self.plans.len()
    }

    /// Retained output-slot bytes across the plan caches. Peak liveness is
    /// smaller than this when slots are reused within one plan; this census
    /// answers why a device allocation remains high after a step completes.
    #[cfg(all(feature = "instrument", feature = "metal", target_os = "macos"))]
    pub(crate) fn arena_allocated_bytes(&self) -> (usize, usize, usize) {
        let ordinary = self
            .plans
            .values()
            .map(omega::backend::plan_arena_allocated_bytes)
            .sum();
        let segments = self
            .segment_plans
            .values()
            .map(omega::backend::plan_arena_allocated_bytes)
            .sum();
        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
        let placed = self
            .placed_plans
            .values()
            .chain(self.decode_plans.values())
            .chain(self.placed_segment_plans.values())
            .map(|plan| plan.arena_allocated_bytes().unwrap_or_default())
            .sum();
        #[cfg(not(all(feature = "metal-output-placement", target_os = "macos")))]
        let placed = 0;
        (ordinary, segments, placed)
    }

    /// [`Self::plans_len`]'s placed-KV counterpart, counting
    /// [`Self::placed_plans`] and [`Self::decode_plans`] together --
    /// [`Self::plans`] and the placed maps are SEPARATE maps
    /// ([`Self::evaluate_with_placements`] never touches [`Self::plans`] at
    /// all), so a caller on [`LoadedModel::run_decode_loop_placed_kv`]'s
    /// own arm reading [`Self::plans_len`] was always reading a map that
    /// stayed empty for the whole call, regardless of how many placed
    /// plans were actually cached.
    #[cfg(all(
        feature = "instrument",
        feature = "metal-output-placement",
        target_os = "macos"
    ))]
    pub(crate) fn placed_plans_len(&self) -> usize {
        self.placed_plans.len() + self.decode_plans.len()
    }

    /// Diagnostic counterpart of [`Self::evaluate`]: same plan-cache lookup,
    /// but the Metal driver commits and waits on ONE command buffer PER
    /// `BoundOp` instead of once for the whole program, so each op's own
    /// GPU-only execution time comes back alongside the result -- see
    /// `omega::metal::execute_plan_op_timed`'s own doc for the cost this
    /// pays and why it must never replace [`Self::evaluate`] on the serving
    /// loop. Reachable only behind the `instrument` feature and only from
    /// this crate's own diagnostic call sites (`run_decode_loop`'s
    /// `PROXIMA_METAL_OP_PROFILE_STEP` branch).
    #[cfg(all(
        feature = "instrument",
        feature = "metal",
        target_os = "macos",
        not(feature = "metal-output-placement")
    ))]
    pub(super) fn evaluate_op_timed(
        &mut self,
        program: &[Op],
        symbols: &[u64],
        named: &[(&str, QuantizedBlock<'_>)],
        outputs: &[NodeId],
        resident_names: &BTreeSet<&str>,
    ) -> Result<(Evaluated, Vec<OpGpuTiming>), InteropError> {
        let shape = (
            symbols[0] as usize,
            symbols[1] as usize,
            outputs.to_vec(),
            self.numeric_policy.epilogue_sources,
            crate::generate::program_hash(program),
        );
        let plan = Self::resolve_cached_plan(
            &mut self.plans,
            &mut self.plan_hits,
            &mut self.plan_misses,
            shape,
            || {
                let submission = submission_for(
                    self.projection_tuning,
                    self.dispatch_type,
                    self.command_buffer_chunks,
                    symbols,
                );
                #[cfg(feature = "metal-attn-variants")]
                let submission =
                    with_attention_variant(submission, self.attention_variant, symbols);
                let mut plan = if let Some(config) = &self.omega_runtime {
                    plan_with_omega_config(config, (program, symbols, named, outputs), submission)?
                } else {
                    plan_named_submitted(
                        self.engine,
                        None,
                        (program, symbols, named, outputs),
                        self.numeric_policy,
                        submission,
                    )?
                };
                mark_resident(&mut plan, resident_names);
                #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
                if self.plan_time_constants {
                    mark_plan_time_constants_resident(&mut plan);
                }
                set_math_mode(&mut plan, self.math_mode)?;
                Ok(plan)
            },
        )?;
        Ok(execute_plan_named_metal_op_timed(plan, named, None)?)
    }

    #[cfg(all(feature = "instrument", feature = "metal", target_os = "macos"))]
    pub(super) fn evaluate_op_timed_with_expert_sources(
        &mut self,
        program: &[Op],
        symbols: &[u64],
        named: &[(&str, QuantizedBlock<'_>)],
        outputs: &[NodeId],
        resident_names: &BTreeSet<&str>,
        expert_sources: &BTreeMap<NodeId, proxima_tensor::cpu::ExpertSource<'_>>,
    ) -> Result<(Evaluated, Vec<OpGpuTiming>), InteropError> {
        let exact_activations = self.exact_activations;
        let mut profile_outputs = outputs.to_vec();
        for selected in [
            "PROXIMA_METAL_COMPARE_BOUND_NODE",
            "PROXIMA_METAL_MATERIALIZE_BOUND_NODE",
        ]
        .into_iter()
        .filter_map(|name| {
            std::env::var(name)
                .ok()
                .and_then(|value| value.parse::<u32>().ok())
                .map(NodeId)
        }) {
            if program
                .get(selected.0 as usize)
                .is_some_and(|operation| !matches!(operation, Op::Input { .. }))
                && !profile_outputs.contains(&selected)
            {
                profile_outputs.push(selected);
            }
        }
        let shape = (
            symbols[0] as usize,
            symbols[1] as usize,
            profile_outputs.clone(),
            self.numeric_policy.epilogue_sources,
            crate::generate::program_hash(program),
        );
        let plan = Self::resolve_cached_plan(
            &mut self.plans,
            &mut self.plan_hits,
            &mut self.plan_misses,
            shape,
            || {
                let submission = submission_for(
                    self.projection_tuning,
                    self.dispatch_type,
                    self.command_buffer_chunks,
                    symbols,
                );
                #[cfg(feature = "metal-attn-variants")]
                let submission =
                    with_attention_variant(submission, self.attention_variant, symbols);
                let mut plan = if let Some(config) = &self.omega_runtime {
                    plan_with_omega_config(
                        config,
                        (program, symbols, named, &profile_outputs),
                        submission,
                    )?
                } else {
                    plan_named_submitted(
                        self.engine,
                        None,
                        (program, symbols, named, &profile_outputs),
                        self.numeric_policy,
                        submission,
                    )?
                };
                mark_resident(&mut plan, resident_names);
                #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
                if self.plan_time_constants {
                    mark_plan_time_constants_resident(&mut plan);
                }
                set_math_mode(&mut plan, self.math_mode)?;
                Ok(plan)
            },
        )?;
        let cpu_reference = std::env::var("PROXIMA_METAL_COMPARE_BOUND_NODE")
            .ok()
            .and_then(|value| value.parse::<u32>().ok())
            .map(NodeId)
            .and_then(|selected| {
                let mut scratch = proxima_tensor::cpu::BufferPools::default();
                let mut validated = None;
                let expected = if exact_activations {
                    evaluate_quantized_named_exact_with_scratch_and_experts_with_binder(
                        program,
                        symbols,
                        named,
                        &profile_outputs,
                        &mut scratch,
                        &mut validated,
                        Some(expert_sources),
                        omega::cpu_step::cpu_step_binder,
                    )
                } else {
                    evaluate_quantized_named_with_scratch_and_experts_with_binder(
                        program,
                        symbols,
                        named,
                        &profile_outputs,
                        &mut scratch,
                        &mut validated,
                        Some(expert_sources),
                        omega::cpu_step::cpu_step_binder,
                    )
                }
                .ok()?;
                let (values, _) = expected.get(selected)?;
                let mut reference = BTreeMap::new();
                reference.insert(selected, values.to_vec());
                Some(reference)
            });
        Ok(execute_plan_named_metal_op_timed_with_expert_sources(
            plan,
            named,
            expert_sources,
            cpu_reference.as_ref(),
        )?)
    }
}

/// The CPU-direct runtime a build without the `metal` feature keeps --
/// `omega` is not even a dependency in that build (`Cargo.toml`'s `metal`
/// feature is the only thing that turns `dep:omega` on), so this calls
/// [`evaluate_quantized_named_with_scratch`] exactly as
/// [`LoadedModel::generate`] always has. `free_buffers`/`validated_weight_nodes`
/// are the same scratch this loop's local variables used to own directly --
/// moved onto this struct so [`LoadedModel::generate_with_serving_config`]'s
/// loop body reads identically whether or not `metal` is compiled in.
#[cfg(not(feature = "gpu"))]
pub(crate) struct BackendRuntime {
    pub(super) free_buffers: proxima_tensor::cpu::BufferPools,
    pub(super) validated_weight_nodes: Option<BTreeSet<NodeId>>,
    /// `ServingConfig::exact_activations`, read once at construction --
    /// see that field's own doc.
    pub(super) exact_activations: bool,
    /// The numeric policy CPU steps bind under: bit exact except for the one permission a caller grants.
    cpu_numeric_policy: proxima_numeric::NumericPolicy,
    /// One bound step per `(program hash, new-token count)` class: the decode width and
    /// each prompt width keep their own, so a step changes only the symbols the plan
    /// patches, never the plan.
    cpu_plans: alloc::collections::BTreeMap<(u64, usize), proxima_tensor::cpu::CpuStepPlan>,
    /// Whether the cached K/V range of a `(program hash, new-token count)` class binds
    /// padded to its capacity bucket, as `proxima_tensor::cpu::probe_kv_padding` decided.
    kv_pad: alloc::collections::BTreeMap<(u64, usize), bool>,
    /// See the gpu runtime's field of the same name.
    pub(super) prefix_retention: PrefixRetention,
}

#[cfg(all(not(feature = "gpu"), feature = "std", feature = "proxima-autograd"))]
type HandoffLeaves<'names> = &'names [(NodeId, &'names str)];

#[cfg(not(feature = "gpu"))]
impl BackendRuntime {
    const CPU_PLAN_CLASSES: usize = 8;

    pub(crate) fn new(_config: &ServingConfig) -> Self {
        Self {
            free_buffers: proxima_tensor::cpu::BufferPools::default(),
            validated_weight_nodes: None,
            exact_activations: _config.exact_activations,
            cpu_numeric_policy: proxima_numeric::NumericPolicy::bit_exact()
                .with_activation_quantization(!_config.exact_activations)
                .with_flash_narrowing(_config.numeric_policy.flash_narrowing)
                .with_reassociation(_config.numeric_policy.reassociation)
                .with_approx_functions(_config.numeric_policy.approx_functions),
            cpu_plans: alloc::collections::BTreeMap::new(),
            kv_pad: alloc::collections::BTreeMap::new(),
            prefix_retention: PrefixRetention::Keep,
        }
    }

    /// Full binds the retained CPU steps have performed, summed over classes.
    #[cfg(test)]
    pub(super) fn cpu_plan_binds(&self) -> u64 {
        self.cpu_plans
            .values()
            .map(proxima_tensor::cpu::CpuStepPlan::binds)
            .sum()
    }

    #[cfg(all(
        feature = "metal",
        feature = "metal-output-placement",
        target_os = "macos"
    ))]
    pub(super) fn bind_grant(
        &self,
    ) -> Result<proxima_tensor::Executes, omega::backend::BackendError> {
        Ok(proxima_tensor::Executes::CPU)
    }

    pub(crate) fn uses_gpu(&self) -> bool {
        false
    }

    /// The host runtime keeps no device residency and no segment plans, so there is nothing to end.
    #[cfg(all(feature = "std", feature = "proxima-autograd"))]
    pub(crate) fn release_call_residents_of(&mut self, _names: &[&str], _program_key: usize) {}

    /// The host runtime caches no segment plans, so there is nothing to drop.
    #[cfg(all(feature = "std", feature = "proxima-autograd"))]
    pub(crate) fn drop_segment_plans(&mut self) {}

    /// Plan-cache `(hits, misses)`: always `(0, 0)`, the host segment path keeps no plan cache.
    #[cfg(all(feature = "std", feature = "proxima-autograd"))]
    pub(crate) fn plan_counts(&self) -> (usize, usize) {
        (0, 0)
    }

    /// The host runtime has no device buffer to hand an output off in.
    #[cfg(all(feature = "std", feature = "proxima-autograd"))]
    #[allow(clippy::unused_self)] // same signature on every backend
    pub(crate) fn retains_handoffs(&self) -> bool {
        false
    }

    /// The host form of the gpu runtime's `evaluate_segment_handoff`: every handed-off output comes
    /// back in the [`Evaluated`] beside `outputs`, and the consumer binds it by name as a host block.
    #[cfg(all(feature = "std", feature = "proxima-autograd"))]
    pub(crate) fn evaluate_segment_handoff(
        &mut self,
        (_program_key, program): (usize, &[Op]),
        symbols: &[u64],
        named: &[(&str, QuantizedBlock<'_>)],
        outputs: &[NodeId],
        resident_names: &BTreeSet<&str>,
        handoff: (HandoffLeaves<'_>, HandoffLeaves<'_>),
    ) -> Result<Evaluated, InteropError> {
        let mut host_outputs = outputs.to_vec();
        host_outputs.extend(handoff.0.iter().map(|(node, _)| *node));
        self.evaluate_segment(program, symbols, named, &host_outputs, resident_names, None)
    }

    /// Bytes the selected device has allocated; always `None` on the host runtime.
    #[cfg(feature = "proxima-autograd")]
    pub(crate) fn allocated_bytes(&self) -> Option<u64> {
        None
    }

    pub(super) fn carries_state_on_device(&self) -> bool {
        false
    }

    pub(super) fn set_state_carry(&mut self, _pairs: Vec<(NodeId, NodeId)>) {}

    pub(super) fn drain_state_carry(&mut self) -> Result<Vec<(NodeId, Vec<f32>)>, InteropError> {
        Ok(Vec::new())
    }

    pub(crate) fn set_kv_carry(
        &mut self,
        _pairs: Vec<(NodeId, NodeId, NumericFormat)>,
        _cached_rows: u64,
    ) {
    }

    pub(crate) fn set_kv_cached_rows(&mut self, _cached_rows: u64) {}

    pub(crate) fn kv_carry_accepted(&self) -> bool {
        false
    }

    pub(super) fn accept_kv_rows(&mut self, _kept: u64) -> Result<(), InteropError> {
        Ok(())
    }

    pub(crate) fn drain_kv_carry(&mut self) -> Result<Vec<(NodeId, Vec<f32>)>, InteropError> {
        Ok(Vec::new())
    }

    /// Whether the cached K/V range binds padded: only once the probe found every reader
    /// of the cache a fused cached attention, whose runtime bound excludes the pad rows.
    pub(crate) fn pads_cached_kv(&self, program_hash: u64, new_count: usize) -> bool {
        self.kv_pad
            .get(&(program_hash, new_count))
            .copied()
            .unwrap_or(false)
    }

    /// Decides the padding of `program` at `new_count` rows by binding at `symbols`
    /// without executing, so the first call of a class already binds its range padded.
    pub(crate) fn settle_kv_padding<Roots: AsRef<[NodeId]>>(
        &mut self,
        program: &[Op],
        program_hash: u64,
        symbols: &[u64],
        outputs: impl FnOnce() -> Roots,
    ) {
        let key = (program_hash, symbols[0] as usize);
        if self.kv_pad.contains_key(&key) {
            return;
        }
        match shapes_at(program, symbols, None).and_then(|shapes| {
            proxima_tensor::cpu::probe_kv_padding(program, &shapes, outputs().as_ref(), |name| {
                name.starts_with(KV_CACHE_INPUT_PREFIX)
            })
        }) {
            Ok(pads) => {
                self.kv_pad.insert(key, pads);
            }
            Err(error) => debug!(
                error = %error,
                new_count = symbols[0],
                "kv padding probe could not bind, the width binds exact"
            ),
        }
    }

    /// `resident_names` is unused on this backend: the CPU evaluator has no
    /// device buffer to cache, so there is nothing to mark resident. Carried
    /// anyway so both `BackendRuntime::evaluate` impls share one signature
    /// and the decode loop's call site never needs a `cfg` of its own.
    pub(super) fn evaluate(
        &mut self,
        (program, program_hash): (&[Op], u64),
        symbols: &[u64],
        named: &[(&str, QuantizedBlock<'_>)],
        outputs: &[NodeId],
        _resident_names: &BTreeSet<&str>,
        expert_sources: Option<
            &alloc::collections::BTreeMap<NodeId, proxima_tensor::cpu::ExpertSource<'_>>,
        >,
    ) -> Result<Evaluated, InteropError> {
        trace!(rows = symbols[0], "backend evaluation");
        let key = (program_hash, symbols[0] as usize);
        if !self.cpu_plans.contains_key(&key) && self.cpu_plans.len() >= Self::CPU_PLAN_CLASSES {
            self.cpu_plans.clear();
        }
        let policy = self.cpu_numeric_policy;
        let plan = self
            .cpu_plans
            .entry(key)
            .or_insert_with(|| omega::cpu_step::cpu_step_plan(policy));
        let evaluated = plan.execute(
            (program, program_hash),
            (symbols, outputs),
            named,
            &mut self.free_buffers,
            expert_sources,
        )?;
        debug!(
            program_hash = program_hash,
            new_count = symbols[0],
            kv_extent = symbols.get(1).copied().unwrap_or_default(),
            binds = plan.binds(),
            refits = plan.refits(),
            refusals = plan.refusals(),
            "cpu step plan resolved"
        );
        Ok(evaluated)
    }

    /// Evaluates one graph partition through the same reusable CPU scratch
    /// state as the decode path. The partition owns its node numbering and
    /// therefore cannot share the decode path's plan classes, so it binds per call.
    pub(crate) fn evaluate_segment(
        &mut self,
        program: &[Op],
        symbols: &[u64],
        named: &[(&str, QuantizedBlock<'_>)],
        outputs: &[NodeId],
        _resident_names: &BTreeSet<&str>,
        expert_sources: Option<
            &alloc::collections::BTreeMap<NodeId, proxima_tensor::cpu::ExpertSource<'_>>,
        >,
    ) -> Result<Evaluated, InteropError> {
        if self.exact_activations {
            return Ok(
                evaluate_quantized_named_exact_with_scratch_and_experts_with_binder(
                    program,
                    symbols,
                    named,
                    outputs,
                    &mut self.free_buffers,
                    &mut self.validated_weight_nodes,
                    expert_sources,
                    omega::cpu_step::cpu_step_binder,
                )?,
            );
        }
        Ok(
            proxima_tensor::cpu::evaluate_quantized_named_with_kernel_policy(
                program,
                symbols,
                named,
                outputs,
                (&mut self.free_buffers, &mut self.validated_weight_nodes),
                expert_sources,
                false,
                self.cpu_numeric_policy,
                omega::cpu_step::cpu_step_binder,
            )?,
        )
    }
}

/// Pops a pending lease only after its retire resolves, so a cancelled await
/// leaves the lease queued; `Stale` means an earlier attempt already retired it.
#[cfg(all(feature = "cuda", feature = "interop-bgpool"))]
async fn retire_pending_cuda_plans<Owner>(
    service: &CudaGpuService<Owner>,
    pending: &mut Vec<PlanLease>,
) -> Result<(), PlanRegistryError>
where
    Owner: Future<Output = Result<(), ProximaError>> + Send,
{
    while let Some(lease) = pending.last() {
        match service.retire_cuda_plan(lease).await {
            Ok(()) | Err(PlanRegistryError::Stale) => {}
            Err(error) => return Err(error),
        }
        pending.pop();
    }
    Ok(())
}

#[cfg(all(test, feature = "cuda", feature = "interop-bgpool"))]
mod resident_strided_identity_tests {
    use super::*;
    use crate::cuda_async::OwnedByteBudget;
    use proxima_numeric::codec::Codec;

    const EXPERTS: usize = 3;
    const RUN_BYTES: usize = 144;

    fn fused_gate_up() -> Vec<u8> {
        (0..EXPERTS * 2 * RUN_BYTES)
            .map(|index| (index % 251) as u8)
            .collect()
    }

    fn up_half(fused: &[u8]) -> QuantizedBlock<'_> {
        QuantizedBlock::PackedStrided {
            codec: Codec::Q4K,
            bytes: &fused[RUN_BYTES..RUN_BYTES + (EXPERTS - 1) * 2 * RUN_BYTES + RUN_BYTES],
            expert_bytes: RUN_BYTES,
            stride_bytes: 2 * RUN_BYTES,
        }
    }

    #[test]
    fn a_strided_block_has_one_identity_first_byte_and_gathered_length() {
        let fused = fused_gate_up();
        let block = up_half(&fused);
        let QuantizedBlock::PackedStrided { bytes, .. } = block else {
            unreachable!("up_half builds a strided block");
        };
        assert_ne!(
            bytes.len(),
            EXPERTS * RUN_BYTES,
            "control: the span is not the gathered length"
        );

        assert_eq!(
            resident_source_identity(block),
            (bytes.as_ptr() as usize, EXPERTS * RUN_BYTES),
            "a strided block keys on its first byte and its gathered runs"
        );
    }

    #[proxima::test]
    async fn a_strided_resident_block_is_unchanged_on_the_second_identical_call() {
        let fused = fused_gate_up();
        let block = up_half(&fused);
        let budget = OwnedByteBudget::new(1 << 20).expect("valid test byte budget");
        let owned = budget
            .copy_named_blocks(&[("blk.0.ffn_up_exps.weight", block)])
            .await
            .expect("strided block should be admitted");
        let cached_identity = resident_source_identity(block);

        let second_identity = resident_source_identity(block);
        let payload_unchanged = resident_payload_matches(&owned.blocks[0].block, block);

        assert_eq!(
            second_identity, cached_identity,
            "identity is stable across calls"
        );
        assert!(
            payload_unchanged,
            "the gathered Packed bytes the cuda path owns equal the strided source's runs"
        );
    }

    #[proxima::test]
    async fn a_strided_resident_block_whose_expert_bytes_differ_is_changed() {
        let mut fused = fused_gate_up();
        let budget = OwnedByteBudget::new(1 << 20).expect("valid test byte budget");
        let owned = budget
            .copy_named_blocks(&[("blk.0.ffn_up_exps.weight", up_half(&fused))])
            .await
            .expect("strided block should be admitted");
        fused[RUN_BYTES + 2 * RUN_BYTES + 7] ^= 0xff;

        assert!(
            !resident_payload_matches(&owned.blocks[0].block, up_half(&fused)),
            "control: a flipped byte inside a gathered run is a payload change"
        );
    }

    #[proxima::test]
    async fn a_strided_resident_block_whose_skipped_half_differs_is_unchanged() {
        let mut fused = fused_gate_up();
        let budget = OwnedByteBudget::new(1 << 20).expect("valid test byte budget");
        let owned = budget
            .copy_named_blocks(&[("blk.0.ffn_up_exps.weight", up_half(&fused))])
            .await
            .expect("strided block should be admitted");
        fused[2 * RUN_BYTES + 7] ^= 0xff;

        assert!(
            resident_payload_matches(&owned.blocks[0].block, up_half(&fused)),
            "a byte in the other half is outside the gathered runs and is not part of the payload"
        );
    }
}

#[cfg(all(test, feature = "cuda", feature = "interop-bgpool"))]
mod omega_async_serving_tests {
    use super::*;
    use crate::cuda_async::{
        CudaExecutionError, CudaPlanRegistrationError, GpuPipeError, OwnedInputError,
    };
    use omega::config::{RuntimeConfig, SelectionMode};
    use prime::os::core_shard::{current_core, spawn_on_current_core};
    use prime::os::runtime::PrimeRuntime;
    use proxima::CoreId;
    use proxima_numeric::{DType, NumericPolicy};
    use proxima_primitives::pipe::CreditAcquireError;
    use proxima_tensor::ScalarOp;
    use proxima_tensor::map::{self, IndexMap};
    use std::boxed::Box;
    use std::sync::mpsc;
    use std::time::Duration;

    fn program() -> Vec<Op> {
        vec![
            Op::Input {
                dtype: DType::FLOAT32,
                shape: vec![Extent::Symbolic(0)],
                name: Some(String::from("values")),
            },
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Negate,
                operands: vec![(NodeId(0), IndexMap::Affine(map::projection(1, &[0])))],
                name: Some(String::from("negated")),
            },
        ]
    }

    fn runtime() -> BackendRuntime {
        BackendRuntime::new(&ServingConfig {
            gpu_layers: GPU_LAYERS_ALL,
            ..ServingConfig::default()
        })
    }

    #[proxima::test]
    async fn test_omega_async_serving_pending_retire_clears_after_the_owner_retires() {
        let service = CudaGpuService::start_fake().expect("fake owner should start");
        let inputs = service
            .copy_named_blocks(&[])
            .await
            .expect("an empty input set should fit the byte budget");
        let lease = service
            .register_graph(
                &program(),
                &[2, 1],
                &[NodeId(1)],
                CudaPlanOptions {
                    numeric_policy: NumericPolicy::bit_exact(),
                    exact_activations: false,
                    omega_runtime: None,
                },
                &inputs,
            )
            .await
            .expect("fake owner should register the graph");
        let mut pending = vec![lease.clone()];

        retire_pending_cuda_plans(&service, &mut pending)
            .await
            .expect("owner should retire the pending lease");
        let repeat = service.retire_cuda_plan(&lease).await;
        service.shutdown().await.expect("fake owner should drain");

        assert!(pending.is_empty());
        assert!(matches!(repeat, Err(PlanRegistryError::Stale)));
    }

    #[proxima::test]
    async fn test_omega_async_plan_config_forwards_configured_cuda_inputs() {
        let service = CudaGpuService::start_fake().expect("fake owner should start");
        let mut configured = RuntimeConfig {
            engine: String::from("gpu"),
            gpu_driver: String::from("cuda"),
            allow_fusion: true,
            exact_activations: false,
            ..RuntimeConfig::default()
        };
        configured.constraints.max_host_tensor_bytes = Some(4096);
        let serving_config = ServingConfig {
            gpu_layers: GPU_LAYERS_ALL,
            omega_runtime: Some(&configured),
            numeric_policy: configured.numeric,
            exact_activations: configured.exact_activations,
            ..ServingConfig::default()
        };
        let mut async_runtime = BackendRuntime::new(&serving_config);
        let values = [3.0_f32, -4.0];
        let named = [("values", QuantizedBlock::Float32(&values))];
        let graph = program();
        let async_result = async_runtime
            .evaluate_async(
                &service,
                CudaGraphRequest {
                    program: &graph,
                    program_hash: 0,
                    symbols: &[2, 1],
                    named: &named,
                    outputs: &[NodeId(1)],
                },
                &BTreeSet::new(),
                None,
            )
            .await;
        let planned = service.fake_plan_inputs();
        let executed = service.fake_execute_count();
        service.shutdown().await.expect("fake owner should drain");

        let mut cpu_configured = configured.clone();
        cpu_configured.engine = String::from("cpu");
        cpu_configured.gpu_driver = String::from("auto");
        let cpu_serving = ServingConfig {
            gpu_layers: 0,
            omega_runtime: Some(&cpu_configured),
            numeric_policy: cpu_configured.numeric,
            exact_activations: cpu_configured.exact_activations,
            ..ServingConfig::default()
        };
        let mut sync_runtime = BackendRuntime::new(&cpu_serving);
        let sync_result = sync_runtime
            .evaluate(
                (&graph, 0),
                &[2, 1],
                &named,
                &[NodeId(1)],
                &BTreeSet::new(),
                None,
            )
            .expect("configured CPU incumbent should evaluate");
        assert_eq!(sync_result.root(), &[-3.0, 4.0]);
        assert_eq!(
            async_result
                .expect("fake owner should evaluate configured graph")
                .root(),
            &[-3.0, 4.0]
        );
        assert_eq!(planned.len(), 1);
        assert_eq!(planned[0].omega_runtime.as_ref(), Some(&configured));
        assert_eq!(planned[0].numeric_policy, cpu_configured.numeric);
        assert_eq!(
            planned[0].exact_activations,
            cpu_configured.exact_activations
        );
        assert_eq!(sync_runtime.numeric_policy, planned[0].numeric_policy);
        assert_eq!(sync_runtime.exact_activations, planned[0].exact_activations);
        assert_eq!(executed, 1);
    }

    #[proxima::test]
    async fn test_omega_async_plan_config_preserves_legacy_exact_activation_choice() {
        let service = CudaGpuService::start_fake().expect("fake owner should start");
        let values = [3.0_f32, -4.0];
        let named = [("values", QuantizedBlock::Float32(&values))];
        let graph = program();
        for exact_activations in [false, true] {
            let gpu_serving = ServingConfig {
                gpu_layers: GPU_LAYERS_ALL,
                exact_activations,
                ..ServingConfig::default()
            };
            let mut async_runtime = BackendRuntime::new(&gpu_serving);
            let async_result = async_runtime
                .evaluate_async(
                    &service,
                    CudaGraphRequest {
                        program: &graph,
                        program_hash: 0,
                        symbols: &[2, 1],
                        named: &named,
                        outputs: &[NodeId(1)],
                    },
                    &BTreeSet::new(),
                    None,
                )
                .await
                .expect("legacy CUDA request should evaluate");
            let cpu_serving = ServingConfig {
                gpu_layers: 0,
                exact_activations,
                ..ServingConfig::default()
            };
            let mut sync_runtime = BackendRuntime::new(&cpu_serving);
            let sync_result = sync_runtime
                .evaluate(
                    (&graph, 0),
                    &[2, 1],
                    &named,
                    &[NodeId(1)],
                    &BTreeSet::new(),
                    None,
                )
                .expect("CPU incumbent should evaluate chosen activation policy");
            assert_eq!(sync_runtime.exact_activations, exact_activations);
            assert_eq!(sync_result.root(), &[-3.0, 4.0]);
            assert_eq!(async_result.root(), &[-3.0, 4.0]);
        }
        let planned = service.fake_plan_inputs();
        let executed = service.fake_execute_count();
        service.shutdown().await.expect("fake owner should drain");

        assert_eq!(planned.len(), 2);
        assert!(planned.iter().all(|inputs| inputs.omega_runtime.is_none()));
        assert_eq!(
            planned
                .iter()
                .map(|inputs| inputs.exact_activations)
                .collect::<Vec<_>>(),
            [false, true]
        );
        assert_eq!(executed, 2);
    }

    #[test]
    fn hip_and_rocm_driver_selections_pass_the_async_plan_option_check() {
        for name in ["hip", "rocm"] {
            let runtime = RuntimeConfig {
                engine: String::from("gpu"),
                gpu_driver: String::from(name),
                ..RuntimeConfig::default()
            };

            let checked = validate_cuda_plan_options(
                runtime.numeric,
                runtime.exact_activations,
                Some(&runtime),
            );

            assert!(checked.is_ok(), "{name} must be accepted: {checked:?}");
        }
    }

    #[proxima::test]
    async fn test_omega_async_plan_config_refuses_unsupported_modes_before_owner_work() {
        let service = CudaGpuService::start_fake().expect("fake owner should start");
        let configured = RuntimeConfig {
            engine: String::from("gpu"),
            gpu_driver: String::from("cuda"),
            ..RuntimeConfig::default()
        };
        let mut measured = configured.clone();
        measured.selection.mode = SelectionMode::MinimumMeasuredWallTime;
        let mut other_driver = configured.clone();
        other_driver.gpu_driver = String::from("metal");
        let mut other_engine = configured.clone();
        other_engine.engine = String::from("cpu");
        let mut other_activation = configured.clone();
        other_activation.exact_activations = false;
        let cases = [
            (measured, "candidate measurement selection"),
            (other_driver, "non-cuda driver selection"),
            (other_engine, "non-gpu engine"),
            (other_activation, "conflicting numeric or activation policy"),
        ];
        let values = [3.0_f32, -4.0];
        let named = [("values", QuantizedBlock::Float32(&values))];
        let graph = program();
        let available_before = service.available_owned_host_bytes();
        for (runtime_config, expected_mode) in &cases {
            let serving_config = ServingConfig {
                gpu_layers: GPU_LAYERS_ALL,
                omega_runtime: Some(runtime_config),
                numeric_policy: configured.numeric,
                exact_activations: configured.exact_activations,
                ..ServingConfig::default()
            };
            let mut runtime = BackendRuntime::new(&serving_config);
            let result = runtime
                .evaluate_async(
                    &service,
                    CudaGraphRequest {
                        program: &graph,
                        program_hash: 0,
                        symbols: &[2, 1],
                        named: &named,
                        outputs: &[NodeId(1)],
                    },
                    &BTreeSet::new(),
                    None,
                )
                .await;
            assert!(matches!(
                result,
                Err(InteropError::AsyncCudaRegistration(
                    CudaPlanRegistrationError::UnsupportedMode { mode }
                )) if mode == *expected_mode
            ));
            assert_eq!((runtime.plan_misses, runtime.plan_hits), (0, 0));
        }
        let planned = service.fake_plan_inputs();
        let executed = service.fake_execute_count();
        let available_after = service.available_owned_host_bytes();
        service.shutdown().await.expect("fake owner should drain");

        assert!(planned.is_empty());
        assert_eq!(executed, 0);
        assert_eq!(available_after, available_before);
    }

    #[proxima::test]
    async fn test_omega_async_prime_graph_progress_runs_unrelated_task_before_owner_release() {
        let (service, control) =
            CudaGpuService::start_fake_held().expect("held fake owner should start");
        let prime = PrimeRuntime::new(1).expect("one Prime core should start");
        let values = [3.0_f32, -4.0];
        let named = [("values", QuantizedBlock::Float32(&values))];
        let baseline = proxima_tensor::cpu::evaluate_quantized_named(
            &program(),
            &[2, 1],
            &named,
            &[NodeId(1)],
        )
        .expect("CPU incumbent should evaluate");
        assert_eq!(baseline.root(), &[-3.0, 4.0]);

        let (result_sender, result_receiver) = mpsc::channel();
        prime
            .spawn_typed_on_core(CoreId(0), async move {
                spawn_on_current_core(Box::pin(async move {
                    let mut backend = runtime();
                    let result = backend
                        .evaluate_async(
                            &service,
                            CudaGraphRequest {
                                program: &program(),
                                program_hash: 0,
                                symbols: &[2, 1],
                                named: &[("values", QuantizedBlock::Float32(&values))],
                                outputs: &[NodeId(1)],
                            },
                            &BTreeSet::new(),
                            None,
                        )
                        .await
                        .expect("async graph should complete after owner release");
                    let output = result.root().to_vec();
                    service.shutdown().await.expect("service should drain");
                    result_sender
                        .send(output)
                        .expect("result receiver should remain available");
                }));
            })
            .expect("async graph future should enter Prime core");

        control
            .accepted
            .recv_timeout(Duration::from_secs(2))
            .expect("service owner should receive the accepted graph before release");
        let (progress_sender, progress_receiver) = mpsc::channel();
        prime
            .spawn_typed_on_core(CoreId(0), async move {
                progress_sender
                    .send(current_core())
                    .expect("progress receiver should remain available");
            })
            .expect("unrelated task should enter Prime core");
        assert_eq!(
            progress_receiver
                .recv_timeout(Duration::from_secs(2))
                .expect("unrelated task should complete before owner release"),
            Some(CoreId(0))
        );
        assert!(matches!(
            result_receiver.try_recv(),
            Err(mpsc::TryRecvError::Empty)
        ));
        control
            .release
            .send(())
            .expect("owner release signal should be accepted");
        assert_eq!(
            result_receiver
                .recv_timeout(Duration::from_secs(2))
                .expect("original graph task should wake after completion"),
            [-3.0, 4.0]
        );
    }

    #[proxima::test]
    async fn test_omega_async_serving_literal_graph_results_match_cpu_and_reuse_lease() {
        let service = CudaGpuService::start_fake().expect("fake owner should start");
        let program = program();
        let mut runtime = runtime();
        for (input, expected) in [([3.0, -4.0], [-3.0, 4.0]), ([5.0, -6.0], [-5.0, 6.0])] {
            let named = [("values", QuantizedBlock::Float32(&input))];
            let baseline = proxima_tensor::cpu::evaluate_quantized_named(
                &program,
                &[2, 1],
                &named,
                &[NodeId(1)],
            )
            .expect("cpu graph should evaluate");
            let actual = runtime
                .evaluate_async(
                    &service,
                    CudaGraphRequest {
                        program: &program,
                        program_hash: 0,
                        symbols: &[2, 1],
                        named: &named,
                        outputs: &[NodeId(1)],
                    },
                    &BTreeSet::new(),
                    None,
                )
                .await
                .expect("async graph should evaluate");
            assert_eq!(actual.root(), &expected);
            assert_eq!(actual.root(), baseline.root());
            assert_eq!(actual.shape(), baseline.shape());
        }
        let mut resident_values = [7.0, 8.0];
        let residents = BTreeSet::from(["values"]);
        let available_before = service.available_owned_host_bytes();
        for _ in 0..2 {
            let actual = runtime
                .evaluate_async(
                    &service,
                    CudaGraphRequest {
                        program: &program,
                        program_hash: 0,
                        symbols: &[2, 1],
                        named: &[("values", QuantizedBlock::Float32(&resident_values))],
                        outputs: &[NodeId(1)],
                    },
                    &residents,
                    None,
                )
                .await
                .expect("resident graph should evaluate");
            assert_eq!(actual.root(), &[-7.0, -8.0]);
            assert_eq!(available_before - service.available_owned_host_bytes(), 14);
        }
        resident_values.copy_from_slice(&[9.0, -10.0]);
        let changed = runtime
            .evaluate_async(
                &service,
                CudaGraphRequest {
                    program: &program,
                    program_hash: 0,
                    symbols: &[2, 1],
                    named: &[("values", QuantizedBlock::Float32(&resident_values))],
                    outputs: &[NodeId(1)],
                },
                &residents,
                None,
            )
            .await
            .expect("changed resident values should evaluate");
        assert_eq!(changed.root(), &[-9.0, 10.0]);
        assert_eq!(available_before - service.available_owned_host_bytes(), 14);
        let previous_owned = runtime
            .cuda_resident_inputs
            .as_ref()
            .expect("resident copy")
            .clone();
        let replacement = [9.0, -10.0];
        let replaced = runtime
            .evaluate_async(
                &service,
                CudaGraphRequest {
                    program: &program,
                    program_hash: 0,
                    symbols: &[2, 1],
                    named: &[("values", QuantizedBlock::Float32(&replacement))],
                    outputs: &[NodeId(1)],
                },
                &residents,
                None,
            )
            .await
            .expect("new resident source should evaluate");
        assert_eq!(replaced.root(), &[-9.0, 10.0]);
        assert!(!Arc::ptr_eq(
            &previous_owned.blocks,
            &runtime
                .cuda_resident_inputs
                .as_ref()
                .expect("replacement copy")
                .blocks,
        ));
        assert_eq!(available_before - service.available_owned_host_bytes(), 28);
        drop(previous_owned);
        assert_eq!(available_before - service.available_owned_host_bytes(), 14);
        assert_eq!((runtime.plan_misses, runtime.plan_hits), (4, 2));

        let first_owner = Arc::new(());
        let first_owner_weak = Arc::downgrade(&first_owner);
        let owner_values = [11.0, -12.0];
        let owner_named = [("values", QuantizedBlock::Float32(&owner_values))];
        let owner_baseline = proxima_tensor::cpu::evaluate_quantized_named(
            &program,
            &[2, 1],
            &owner_named,
            &[NodeId(1)],
        )
        .expect("cpu owner graph should evaluate");
        let owner_request = || CudaGraphRequest {
            program: &program,
            program_hash: 0,
            symbols: &[2, 1],
            named: &owner_named,
            outputs: &[NodeId(1)],
        };
        let first_owned_result = runtime
            .evaluate_async_with_resident_owner(
                &service,
                owner_request(),
                &residents,
                None,
                Some(&first_owner),
            )
            .await
            .expect("first immutable owner graph should evaluate");
        assert_eq!(first_owned_result.root(), &[-11.0, 12.0]);
        assert_eq!(first_owned_result.root(), owner_baseline.root());
        assert!(first_owner_weak.upgrade().is_some());
        let identity_count_after_first_owner = runtime.resident_source_identity_materializations;
        let comparison_count_after_first_owner = runtime.resident_payload_comparison_passes;
        let owned_blocks = Arc::clone(
            &runtime
                .cuda_resident_inputs
                .as_ref()
                .expect("first owner resident copy")
                .blocks,
        );
        let repeated_owned_result = runtime
            .evaluate_async_with_resident_owner(
                &service,
                owner_request(),
                &residents,
                None,
                Some(&first_owner),
            )
            .await
            .expect("repeated immutable owner graph should evaluate");
        assert_eq!(repeated_owned_result.root(), &[-11.0, 12.0]);
        assert_eq!(repeated_owned_result.root(), owner_baseline.root());
        assert!(Arc::ptr_eq(
            &owned_blocks,
            &runtime
                .cuda_resident_inputs
                .as_ref()
                .expect("reused owner resident copy")
                .blocks,
        ));
        assert_eq!(
            runtime.resident_source_identity_materializations,
            identity_count_after_first_owner
        );
        assert_eq!(
            runtime.resident_payload_comparison_passes,
            comparison_count_after_first_owner
        );

        let second_owner = Arc::new(());
        let second_owner_values = [9.0, -10.0];
        let second_owner_named = [("values", QuantizedBlock::Float32(&second_owner_values))];
        let second_owner_baseline = proxima_tensor::cpu::evaluate_quantized_named(
            &program,
            &[2, 1],
            &second_owner_named,
            &[NodeId(1)],
        )
        .expect("cpu replacement owner graph should evaluate");
        let second_owner_request = || CudaGraphRequest {
            program: &program,
            program_hash: 0,
            symbols: &[2, 1],
            named: &second_owner_named,
            outputs: &[NodeId(1)],
        };
        let replaced_owner_result = runtime
            .evaluate_async_with_resident_owner(
                &service,
                second_owner_request(),
                &residents,
                None,
                Some(&second_owner),
            )
            .await
            .expect("replacement immutable owner graph should evaluate");
        assert_eq!(replaced_owner_result.root(), &[-9.0, 10.0]);
        assert_eq!(replaced_owner_result.root(), second_owner_baseline.root());
        assert_eq!(
            runtime.resident_source_identity_materializations,
            identity_count_after_first_owner
        );
        assert_eq!(
            runtime.resident_payload_comparison_passes,
            comparison_count_after_first_owner
        );
        assert!(!Arc::ptr_eq(
            &owned_blocks,
            &runtime
                .cuda_resident_inputs
                .as_ref()
                .expect("replacement owner resident copy")
                .blocks,
        ));
        drop(first_owner);
        assert!(first_owner_weak.upgrade().is_none());
        service.shutdown().await.expect("owner should drain");
    }

    #[proxima::test]
    async fn test_omega_async_serving_closed_admission_returns_typed_error() {
        let service = CudaGpuService::start_fake().expect("fake owner should start");
        service.close_admission();
        let mut runtime = runtime();
        let values = [3.0, -4.0];
        let result = runtime
            .evaluate_async(
                &service,
                CudaGraphRequest {
                    program: &program(),
                    program_hash: 0,
                    symbols: &[2, 1],
                    named: &[("values", QuantizedBlock::Float32(&values))],
                    outputs: &[NodeId(1)],
                },
                &BTreeSet::new(),
                None,
            )
            .await;
        assert!(matches!(
            result,
            Err(InteropError::AsyncCudaInput(OwnedInputError::Budget(
                CreditAcquireError::Closed
            )))
        ));
        assert_eq!((runtime.plan_misses, runtime.plan_hits), (0, 0));
        service.shutdown().await.expect("owner should drain");
    }

    #[proxima::test]
    async fn test_omega_async_serving_shape_miss_retires_old_lease() {
        let service = CudaGpuService::start_fake().expect("fake owner should start");
        let program = program();
        let mut runtime = runtime();
        let first = [1.0, 2.0];
        runtime
            .evaluate_async(
                &service,
                CudaGraphRequest {
                    program: &program,
                    program_hash: 0,
                    symbols: &[2, 1],
                    named: &[("values", QuantizedBlock::Float32(&first))],
                    outputs: &[NodeId(1)],
                },
                &BTreeSet::new(),
                None,
            )
            .await
            .expect("first shape should evaluate");
        let previous = runtime
            .cuda_plans
            .values()
            .next()
            .expect("first lease")
            .clone();
        let second = [4.0, 5.0, 6.0];
        let actual = runtime
            .evaluate_async(
                &service,
                CudaGraphRequest {
                    program: &program,
                    program_hash: 0,
                    symbols: &[3, 1],
                    named: &[("values", QuantizedBlock::Float32(&second))],
                    outputs: &[NodeId(1)],
                },
                &BTreeSet::new(),
                None,
            )
            .await
            .expect("second shape should evaluate");
        assert_eq!(actual.root(), &[-4.0, -5.0, -6.0]);
        assert_eq!((runtime.plan_misses, runtime.plan_hits), (2, 0));
        let owned = service
            .copy_named_blocks(&[("values", QuantizedBlock::Float32(&first))])
            .await
            .expect("old input copy should fit");
        let stale = service.execute_cuda(&previous, owned).await;
        assert!(matches!(
            stale,
            Err(GpuPipeError::Execution(CudaExecutionError::Plan(
                omega::device_owner::PlanRegistryError::Stale
            )))
        ));
        let current = runtime
            .cuda_plans
            .values()
            .next()
            .expect("second lease")
            .clone();
        runtime.invalidate_async_program();
        let refreshed = runtime
            .evaluate_async(
                &service,
                CudaGraphRequest {
                    program: &program,
                    program_hash: 0,
                    symbols: &[3, 1],
                    named: &[("values", QuantizedBlock::Float32(&second))],
                    outputs: &[NodeId(1)],
                },
                &BTreeSet::new(),
                None,
            )
            .await
            .expect("invalidated graph should register again");
        assert_eq!(refreshed.root(), &[-4.0, -5.0, -6.0]);
        let stale = service
            .execute_cuda(
                &current,
                service
                    .copy_named_blocks(&[("values", QuantizedBlock::Float32(&second))])
                    .await
                    .expect("input copy should fit"),
            )
            .await;
        assert!(matches!(
            stale,
            Err(GpuPipeError::Execution(CudaExecutionError::Plan(
                omega::device_owner::PlanRegistryError::Stale
            )))
        ));
        assert_eq!((runtime.plan_misses, runtime.plan_hits), (3, 0));
        let current = runtime
            .cuda_plans
            .values()
            .next()
            .expect("third lease")
            .clone();
        let mut changed_program = program.clone();
        let Op::Elementwise { body, .. } = &mut changed_program[1] else {
            panic!("second operation must be elementwise");
        };
        *body = ScalarOp::Identity;
        let changed = runtime
            .evaluate_async(
                &service,
                CudaGraphRequest {
                    program: &changed_program,
                    program_hash: 0,
                    symbols: &[3, 1],
                    named: &[("values", QuantizedBlock::Float32(&second))],
                    outputs: &[NodeId(1)],
                },
                &BTreeSet::new(),
                None,
            )
            .await
            .expect("changed program should register again");
        assert_eq!(changed.root(), &second);
        assert_eq!((runtime.plan_misses, runtime.plan_hits), (4, 0));
        let stale = service
            .execute_cuda(
                &current,
                service
                    .copy_named_blocks(&[("values", QuantizedBlock::Float32(&second))])
                    .await
                    .expect("input copy should fit"),
            )
            .await;
        assert!(matches!(
            stale,
            Err(GpuPipeError::Execution(CudaExecutionError::Plan(
                omega::device_owner::PlanRegistryError::Stale
            )))
        ));
        service.shutdown().await.expect("owner should drain");
    }
}

impl<'file> Pipe for LoadedModel<'file> {
    type In = (String, usize);
    type Out = (Vec<u32>, String, bool);
    type Err = InteropError;

    fn call(
        &self,
        input: (String, usize),
    ) -> impl Future<Output = Result<(Vec<u32>, String, bool), InteropError>> {
        async move {
            let (prompt, max_tokens) = input;
            self.generate(&prompt, max_tokens)
        }
    }
}

/// One decode step surfaced to a caller AS it happens, instead of only
/// after [`LoadedModel::generate_streaming`] returns -- the payload
/// `decode_until_stop_or_budget` hands to its `on_token` callback every
/// step, teaching a caller (a CLI's "loading / thinking / answering"
/// indicator) exactly what that loop already knows at that point and
/// nothing it has to re-derive.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TokenEvent<'piece> {
    pub token_id: u32,
    /// This token's own decoded text, continuing on from whatever
    /// `decode_until_stop_or_budget` has already handed back for earlier
    /// tokens -- concatenating every `text_piece` across a whole decode
    /// reproduces [`proxima_tokenizer::decode`]'s own output on the same
    /// ids exactly (`decode_streamed_piece`'s own doc: incomplete
    /// multi-byte tails carry forward instead of resolving to U+FFFD mid
    /// stream).
    pub text_piece: &'piece str,
    pub phase: Phase,
    /// `0`-indexed decode step this event belongs to.
    pub step: usize,
    /// Milliseconds since this call's decode loop started (`step` `0`'s own
    /// first [`std::time::Instant::now`] reading), not this step's own
    /// duration -- a caller computes both a running tok/s and a single
    /// step's latency from two consecutive events' `elapsed_ms` without
    /// this loop tracking either itself. Plain [`std::time::Instant`]
    /// rather than `proxima_tensor::instrument`'s tick counters: those only
    /// exist behind this crate's diagnostic-only `instrument` feature
    /// (`proxima-tensor/src/lib.rs`'s own `#[cfg(feature = "instrument")]`
    /// on that module), and a live "what's running" indicator must work on
    /// every build that reaches [`LoadedModel::generate_streaming`] at all,
    /// not only one compiled for op-level profiling.
    pub elapsed_ms: u64,
    /// The same instant as [`TokenEvent::elapsed_ms`] in nanoseconds
    /// (`elapsed_ms == elapsed_ns / 1_000_000`), so a caller that needs a
    /// sub-millisecond time to first token reads it from the loop's own clock
    /// instead of the millisecond truncation.
    pub elapsed_ns: u64,
}

/// Per-call speculative-decode counters, read directly from the decode loop's
/// own verify branch (`LoadedModel::run_decode_loop_observed_seeded`'s
/// `speculative_step` arm) rather than scraped from a telemetry log: the same
/// `draft_len`/`accepted` values that branch's own `speculative_verify`
/// `debug!` event carries, accumulated across every verify step one decode
/// call makes. `examples/speculative_bench.rs` reads this struct so a bench
/// run does not depend on the telemetry ring surviving the whole decode
/// (`speculative_decode_parity.rs`'s own doc on that ring silently dropping
/// events under metal's per-dispatch `debug!` volume).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SpeculativeDecodeStats {
    /// Future chunks with no outstanding reads at demand.
    pub affine_ready: u64,
    /// Future chunks examined for sparse page reads.
    pub affine_lookaheads: u64,
    /// Distinct file pages per chunk submitted to the background pool.
    pub affine_pages_queued: u64,
    /// Packed expert bytes submitted for eviction at request completion.
    pub expert_release_bytes: u64,
    /// Previously released expert bytes submitted for advisory read-ahead.
    pub expert_prefetch_bytes: u64,
    /// Number of times the speculative verify branch ran at all (zero on a
    /// decode that never drafted anything).
    pub verify_steps: u64,
    /// Sum of `speculative_draft.len()` across every verify step -- tokens
    /// the drafter proposed, whether or not they were accepted.
    pub drafted_total: u64,
    /// Sum of `accepted` (`emitted.len() - 1`) across every verify step --
    /// drafted tokens that matched `select_decoded_token`'s own choice.
    pub accepted_total: u64,
    /// Per-`SpeculativeType` breakdown of the same two totals, indexed by
    /// `speculative_ngram_type_index` -- lets a caller (`speculative_bench.rs`)
    /// attribute drafted/accepted counts to whichever `DrafterSet` member
    /// actually won each verify step, when more than one n-gram type is
    /// enabled at once.
    pub per_type: [SpeculativeTypeStats; SPECULATIVE_NGRAM_TYPE_COUNT],
    /// second-model proposals, kept apart from the five n-gram families.
    pub draft_simple: SpeculativeTypeStats,
    /// Predictions from a checkpoint's appended layer.
    pub draft_mtp: SpeculativeTypeStats,
    /// Subset of MTP proposals obtained by byte continuation.
    pub mtp_bytes: SpeculativeTypeStats,
    /// Serving-machine evaluations that entered `ServingState::Prefill`: the
    /// prompt's own evaluation (one per decode call; cacheless
    /// architectures re-enter it every step).
    pub prefill_steps: u64,
    /// Serving-machine evaluations that entered `ServingState::Decode` and
    /// ran as one single-row step (a step that drafted enters `Verify`
    /// instead).
    pub decode_steps: u64,
    /// Verify steps whose every drafted row matched, so the machine settled
    /// into `ServingState::Accept`.
    pub accept_steps: u64,
    /// Verify steps that rejected a drafted row, so the machine settled into
    /// `ServingState::Rollback` and the cache rewound.
    pub rollback_steps: u64,
}

/// The five n-gram [`SpeculativeType`] variants the decode loop's own
/// `DrafterSet` can report as its active drafter. Second-model totals are
/// carried separately in [`SpeculativeDecodeStats::draft_simple`].
pub const SPECULATIVE_NGRAM_TYPE_COUNT: usize = 5;

/// [`SpeculativeDecodeStats::per_type`]'s index for `type_id` -- `None` for
/// any [`SpeculativeType`] not one of the five wired n-gram types (never
/// produced by `DrafterSet::active_type`).
#[must_use]
pub fn speculative_ngram_type_index(type_id: crate::SpeculativeType) -> Option<usize> {
    match type_id {
        crate::SpeculativeType::NgramSimple => Some(0),
        crate::SpeculativeType::NgramMapK => Some(1),
        crate::SpeculativeType::NgramMapK4v => Some(2),
        crate::SpeculativeType::NgramMod => Some(3),
        crate::SpeculativeType::NgramCache => Some(4),
        _ => None,
    }
}

/// One `SpeculativeType`'s own drafted/accepted totals, part of
/// [`SpeculativeDecodeStats::per_type`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SpeculativeTypeStats {
    pub drafted: u64,
    pub accepted: u64,
}

impl SpeculativeTypeStats {
    fn since(self, initial: Self) -> Self {
        Self {
            drafted: self.drafted.saturating_sub(initial.drafted),
            accepted: self.accepted.saturating_sub(initial.accepted),
        }
    }
}

impl SpeculativeDecodeStats {
    /// The counts accrued after `initial` was copied out of this same
    /// accumulator: one request's own totals when the caller reuses one
    /// `SpeculativeDecodeStats` across requests.
    pub(super) fn since(&self, initial: &Self) -> Self {
        Self {
            expert_prefetch_bytes: self.expert_prefetch_bytes.saturating_sub(initial.expert_prefetch_bytes),
            expert_release_bytes: self.expert_release_bytes.saturating_sub(initial.expert_release_bytes),
            affine_pages_queued: self.affine_pages_queued.saturating_sub(initial.affine_pages_queued),
            affine_lookaheads: self.affine_lookaheads.saturating_sub(initial.affine_lookaheads),
            affine_ready: self.affine_ready.saturating_sub(initial.affine_ready),
            verify_steps: self.verify_steps.saturating_sub(initial.verify_steps),
            drafted_total: self.drafted_total.saturating_sub(initial.drafted_total),
            accepted_total: self.accepted_total.saturating_sub(initial.accepted_total),
            per_type: core::array::from_fn(|index| {
                self.per_type[index].since(initial.per_type[index])
            }),
            draft_simple: self.draft_simple.since(initial.draft_simple),
            draft_mtp: self.draft_mtp.since(initial.draft_mtp),
            mtp_bytes: self.mtp_bytes.since(initial.mtp_bytes),
            prefill_steps: self.prefill_steps.saturating_sub(initial.prefill_steps),
            decode_steps: self.decode_steps.saturating_sub(initial.decode_steps),
            accept_steps: self.accept_steps.saturating_sub(initial.accept_steps),
            rollback_steps: self.rollback_steps.saturating_sub(initial.rollback_steps),
        }
    }

    /// Counts the serving-machine state one decode step is about to evaluate
    /// (`Prefill`, `Decode`) or just settled into (`Accept`, `Rollback`); a
    /// `Verify` evaluation is counted by [`Self::record_verify_step`] and
    /// `Done` evaluates nothing.
    pub fn record_state(&mut self, state: &ServingState<u32, usize>) {
        match state {
            ServingState::Prefill { .. } => self.prefill_steps += 1,
            ServingState::Decode { .. } => self.decode_steps += 1,
            ServingState::Accept { .. } => self.accept_steps += 1,
            ServingState::Rollback { .. } => self.rollback_steps += 1,
            ServingState::Verify { .. } | ServingState::Done { .. } => {}
        }
    }

    /// One verify step's own readout: `drafted` is `speculative_draft.len()`
    /// before verification, `accepted` is `emitted.len() - 1` after it.
    pub fn record_verify_step(&mut self, drafted: usize, accepted: usize) {
        self.verify_steps += 1;
        self.drafted_total += drafted as u64;
        self.accepted_total += accepted as u64;
    }

    /// Attributes one verify step's counts to the `SpeculativeType` that
    /// actually drafted it -- a no-op for a type
    /// `speculative_ngram_type_index` does not recognise.
    pub fn record_per_type(
        &mut self,
        type_id: crate::SpeculativeType,
        drafted: usize,
        accepted: usize,
    ) {
        if type_id == crate::SpeculativeType::DraftMtp {
            self.draft_mtp.drafted += drafted as u64;
            self.draft_mtp.accepted += accepted as u64;
            return;
        }
        if type_id == crate::SpeculativeType::DraftSimple {
            self.draft_simple.drafted += drafted as u64;
            self.draft_simple.accepted += accepted as u64;
            return;
        }
        if let Some(index) = speculative_ngram_type_index(type_id) {
            self.per_type[index].drafted += drafted as u64;
            self.per_type[index].accepted += accepted as u64;
        }
    }

    /// Read one `SpeculativeType`'s own totals -- zero for a type
    /// `speculative_ngram_type_index` does not recognise.
    #[must_use]
    pub fn per_type_stats(&self, type_id: crate::SpeculativeType) -> SpeculativeTypeStats {
        if type_id == crate::SpeculativeType::DraftMtp {
            return self.draft_mtp;
        }
        if type_id == crate::SpeculativeType::DraftSimple {
            return self.draft_simple;
        }
        speculative_ngram_type_index(type_id)
            .map(|index| self.per_type[index])
            .unwrap_or_default()
    }
}

/// Allocation-free decode evidence assembled from the events a caller already
/// receives. The labels preserve provenance when a record is written beside
/// measurements from another runtime or benchmark harness.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecodeMetrics {
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub elapsed_ms: u64,
    pub tokens_per_second: f64,
    pub per_token_latency_ms: f64,
    pub peak_rss_bytes: u64,
    pub cpu_percent: f64,
    pub error_count: u64,
    pub covariance: f64,
    pub timing_source: &'static str,
    pub memory_source: &'static str,
    pub resource_source: &'static str,
}

impl DecodeMetrics {
    /// Builds one record without allocating or re-reading the model output.
    /// `elapsed_ms` is the final cumulative [`TokenEvent`] timestamp, so the
    /// throughput and latency fields describe the same observed interval.
    pub fn from_events(
        events: &[TokenEvent<'_>],
        peak_rss_bytes: u64,
        cpu_percent: f64,
        error_count: u64,
        covariance: f64,
    ) -> Self {
        let mut prompt_tokens = 0;
        let mut generated_tokens = 0;
        let mut elapsed_ms = 0;
        for event in events {
            match event.phase {
                Phase::Prefill {
                    prompt_tokens: count,
                } => prompt_tokens = count,
                Phase::Token => generated_tokens += 1,
            }
            elapsed_ms = event.elapsed_ms;
        }
        let elapsed_seconds = elapsed_ms as f64 / 1000.0;
        let tokens_per_second = if elapsed_seconds > 0.0 {
            generated_tokens as f64 / elapsed_seconds
        } else {
            0.0
        };
        let per_token_latency_ms = if generated_tokens > 0 {
            elapsed_ms as f64 / generated_tokens as f64
        } else {
            0.0
        };
        Self {
            prompt_tokens,
            generated_tokens,
            elapsed_ms,
            tokens_per_second,
            per_token_latency_ms,
            peak_rss_bytes,
            cpu_percent,
            error_count,
            covariance,
            timing_source: "TokenEvent::elapsed_ms",
            memory_source: "caller_peak_rss_bytes",
            resource_source: "caller_cpu_percent_and_error_count",
        }
    }
}

/// [`TokenEvent::phase`]: which part of the decode loop produced this
/// event.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    /// Emitted exactly once, at decode step `0` -- the one step whose
    /// forward pass evaluates the whole encoded prompt rather than a single
    /// new token (`LoadedModel::run_decode_loop_observed`'s own doc on
    /// `new_positions == prompt_length` on the first step).
    Prefill {
        /// The encoded prompt's own token count (`ids.len()` before
        /// decoding starts), so a caller can show "127 prompt tokens"
        /// without re-encoding the prompt itself.
        prompt_tokens: usize,
    },
    /// Every decode step, prefill included -- carries the token that step
    /// produced.
    Token,
}

/// One [`TokenEvent::text_piece`] worth of text for `token_id`, carrying
/// forward any UTF-8 tail [`proxima_tokenizer::bpe::decode_ids`] left
/// incomplete in `pending` from a previous call -- byte-level BPE has no
/// obligation to keep a multibyte character inside one token
/// ([`proxima_tokenizer::pipe::decode`]'s own doc), so a caller watching
/// tokens arrive one at a time needs the same "flag, don't drop" contract
/// that one-shot decode gives the whole sequence, just deferred: an
/// incomplete tail waits here for the token that completes it instead of
/// resolving to U+FFFD before decoding is known to be finished.
///
/// Never returns [`proxima_tokenizer::TokenizerError::InvalidUtf8`] over a
/// pending tail that turns out unresolvable -- a decode step producing a
/// token id that does not validly continue an earlier incomplete lead byte
/// is a normal outcome of autoregressive sampling, not corruption
/// (guiding-principles principle 15: an error type is not the "correct
/// treatment" for a case the caller cannot act on). Draining is
/// [`proxima_tokenizer::drain_lossy_utf8`] itself -- the same routine
/// [`proxima_tokenizer::pipe::decode`] uses for the one-shot whole-sequence
/// case -- so a genuinely invalid run resolves to one U+FFFD and draining
/// resumes on whatever bytes remain after it here exactly as it does there;
/// the only difference is this call site leaves an incomplete trailing
/// sequence in `pending` for a future token to complete, instead of
/// flushing it immediately.
pub(super) fn decode_streamed_piece(
    vocab: &Vocab,
    token_id: u32,
    pending: &mut Vec<u8>,
) -> Result<String, InteropError> {
    let bytes = proxima_tokenizer::bpe::decode_ids(&[token_id], vocab)?;
    pending.extend_from_slice(&bytes);
    let mut piece = String::new();
    proxima_tokenizer::drain_lossy_utf8(pending, &mut piece);
    Ok(if vocab.is_unigram() || vocab.is_char_level_bpe() {
        proxima_tokenizer::unigram::replace_space_markers(&piece)
    } else {
        piece
    })
}

/// The decode loop's termination policy, isolated from the forward pass
/// that produces each token: pulls up to `max_tokens` ids out of
/// `produce_next_token` (one call per step, `0`-indexed), appending each
/// to the result unless it is `vocab`'s end-of-sequence id, in which case
/// decoding stops immediately without appending that id. Returns the
/// accumulated ids plus whether the stop was the model's own signal
/// (`true`) rather than the budget running out (`false`) -- a caller
/// [`ControlFlow::Break`] collapses into the same `false` as budget
/// exhaustion, since neither is the model's own eos.
///
/// Every step, after producing that step's token, calls `on_token` once (an
/// extra [`Phase::Prefill`] call at step `0`, ahead of that step's own
/// [`Phase::Token`] call) -- [`LoadedModel::generate_with_serving_config`]'s
/// own `&mut |_| ControlFlow::Continue(())` never observes a difference
/// from this function's pre-streaming behavior;
/// [`LoadedModel::generate_streaming`] is the same loop with a real
/// callback.
///
/// Factored out so this policy -- the exact defect this module's
/// [`LoadedModel::generate`] fixed (a loop with no termination condition
/// besides the budget) -- is provable against a scripted token source,
/// without paying for a real forward pass per test.
#[cfg(any(test, all(feature = "metal-output-placement", target_os = "macos")))]
pub(super) fn decode_until_stop_or_budget(
    vocab: &Vocab,
    max_tokens: usize,
    prompt_token_count: usize,
    mut produce_next_token: impl FnMut(usize) -> Result<u32, InteropError>,
    on_token: &mut dyn FnMut(TokenEvent<'_>) -> ControlFlow<(), ()>,
) -> Result<(Vec<u32>, bool), InteropError> {
    let mut generated_ids = Vec::with_capacity(max_tokens);
    let mut stopped_by_eos = false;
    let mut pending_bytes: Vec<u8> = Vec::new();
    let mut unigram_leading_space_trimmed = false;
    let loop_started = std::time::Instant::now();
    for step in 0..max_tokens {
        let token_id = produce_next_token(step)?;
        let elapsed_ns = u64::try_from(loop_started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        let delivery = deliver_token(
            vocab,
            token_id,
            step,
            prompt_token_count,
            elapsed_ns,
            &mut pending_bytes,
            &mut unigram_leading_space_trimmed,
            &mut generated_ids,
            on_token,
        )?;
        if let ControlFlow::Break(by_eos) = delivery {
            stopped_by_eos = by_eos;
            break;
        }
    }
    Ok((generated_ids, stopped_by_eos))
}

/// One token's trip through the termination policy [`decode_until_stop_or_budget`]
/// loops over, callable by a loop that settles several tokens per forward
/// pass (the serving loop in `run_decode_loop_from_ids`): decodes the visible
/// piece, reports the step-`0` [`Phase::Prefill`] event, stops on the
/// vocab's end-of-sequence id without recording it, otherwise records the id
/// and reports [`Phase::Token`]. `pending_bytes`, `unigram_leading_space_trimmed`
/// and `generated_ids` are the policy's state, owned by the caller's loop and
/// passed by reference so no carrier type exists.
///
/// [`ControlFlow::Break`] carries whether the stop was the model's own
/// end-of-sequence (`true`) or the caller's `on_token` breaking (`false`).
#[allow(clippy::too_many_arguments)] // the policy state is three caller-owned locals, not a type
#[cfg(any(test, all(feature = "metal-output-placement", target_os = "macos")))]
pub(super) fn deliver_token(
    vocab: &Vocab,
    token_id: u32,
    step: usize,
    prompt_token_count: usize,
    elapsed_ns: u64,
    pending_bytes: &mut Vec<u8>,
    unigram_leading_space_trimmed: &mut bool,
    generated_ids: &mut Vec<u32>,
    on_token: &mut dyn FnMut(TokenEvent<'_>) -> ControlFlow<(), ()>,
) -> Result<ControlFlow<bool, ()>, InteropError> {
    let elapsed_ms = elapsed_ns / 1_000_000;
    let is_eos = vocab.is_eog(token_id);
    // `is_eos` is any end-of-generation id (the checkpoint's `Vocab::is_eog`),
    // not only the EOS id. Other control tokens are structural, not content --
    // never in decoded TEXT, but they do not stop generation: the id still
    // enters `generated_ids` below, only its visible piece is empty.
    let is_control = vocab.token_type(token_id) == Some(TokenType::Control);
    let mut text_piece = if is_eos || is_control {
        String::new()
    } else {
        decode_streamed_piece(vocab, token_id, pending_bytes)?
    };
    // Mirrors `proxima_tokenizer::pipe::decode`'s own one-time leading-
    // space trim (SentencePiece's `escape` always prepends one), applied
    // to the FIRST non-empty piece this whole call ever emits rather
    // than every piece -- a later piece starting with the space marker
    // is a real inter-word space, not that artifact.
    if !*unigram_leading_space_trimmed && vocab.is_unigram() && !text_piece.is_empty() {
        *unigram_leading_space_trimmed = true;
        if text_piece.starts_with(' ') {
            text_piece.remove(0);
        }
    }
    if step == 0 {
        let control = on_token(TokenEvent {
            token_id,
            text_piece: &text_piece,
            phase: Phase::Prefill {
                prompt_tokens: prompt_token_count,
            },
            step,
            elapsed_ms,
            elapsed_ns,
        });
        if control == ControlFlow::Break(()) {
            return Ok(ControlFlow::Break(false));
        }
    }
    if is_eos {
        proxima_telemetry::debug!(
            token_id = token_id,
            step = step,
            generated_before = generated_ids.len(),
            "stopped on an end-of-generation id; it is not recorded in generated_ids"
        );
        return Ok(ControlFlow::Break(true));
    }
    generated_ids.push(token_id);
    let control = on_token(TokenEvent {
        token_id,
        text_piece: &text_piece,
        phase: Phase::Token,
        step,
        elapsed_ms,
        elapsed_ns,
    });
    Ok(match control {
        ControlFlow::Break(()) => ControlFlow::Break(false),
        ControlFlow::Continue(()) => ControlFlow::Continue(()),
    })
}

/// Statically dispatched async sink for generation token events.
///
/// `LoadedModel::generate_async_streaming_with_serving_config` awaits each
/// event before advancing the token loop; `Break(())` stops the request after
/// the current event without allocating a boxed future.
pub trait AsyncTokenProducer {
    fn produce(&mut self, event: TokenEvent<'_>) -> impl Future<Output = ControlFlow<(), ()>>;
}

/// Asynchronous form of [`deliver_token`], with static producer dispatch so
/// event delivery adds no boxed future to the per-token loop.
#[allow(clippy::too_many_arguments)]
pub(super) async fn deliver_token_async<Producer: AsyncTokenProducer>(
    vocab: &Vocab,
    token_id: u32,
    step: usize,
    prompt_token_count: usize,
    elapsed_ns: u64,
    pending_bytes: &mut Vec<u8>,
    unigram_leading_space_trimmed: &mut bool,
    generated_ids: &mut Vec<u32>,
    producer: &mut Producer,
) -> Result<ControlFlow<bool, ()>, InteropError> {
    let elapsed_ms = elapsed_ns / 1_000_000;
    let is_eos = vocab.is_eog(token_id);
    let is_control = vocab.token_type(token_id) == Some(TokenType::Control);
    let mut text_piece = if is_eos || is_control {
        String::new()
    } else {
        decode_streamed_piece(vocab, token_id, pending_bytes)?
    };
    if !*unigram_leading_space_trimmed && vocab.is_unigram() && !text_piece.is_empty() {
        *unigram_leading_space_trimmed = true;
        if text_piece.starts_with(' ') {
            text_piece.remove(0);
        }
    }
    if step == 0 {
        let control = producer
            .produce(TokenEvent {
                token_id,
                text_piece: &text_piece,
                phase: Phase::Prefill {
                    prompt_tokens: prompt_token_count,
                },
                step,
                elapsed_ms,
                elapsed_ns,
            })
            .await;
        if control == ControlFlow::Break(()) {
            return Ok(ControlFlow::Break(false));
        }
    }
    if is_eos {
        proxima_telemetry::debug!(
            token_id = token_id,
            step = step,
            generated_before = generated_ids.len(),
            "stopped on an end-of-generation id; it is not recorded in generated_ids"
        );
        return Ok(ControlFlow::Break(true));
    }
    generated_ids.push(token_id);
    let control = producer
        .produce(TokenEvent {
            token_id,
            text_piece: &text_piece,
            phase: Phase::Token,
            step,
            elapsed_ms,
            elapsed_ns,
        })
        .await;
    Ok(match control {
        ControlFlow::Break(()) => ControlFlow::Break(false),
        ControlFlow::Continue(()) => ControlFlow::Continue(()),
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod decode_control_suppression_tests {
    use alloc::string::String;
    use alloc::vec::Vec;
    use core::future::Future;
    use core::ops::ControlFlow;

    use super::{
        AsyncTokenProducer, Phase, TokenEvent, TokenType, Vocab, decode_until_stop_or_budget,
        deliver_token_async,
    };

    struct AsyncEventCollector {
        events: Vec<(u32, String, Phase, usize)>,
    }

    impl AsyncTokenProducer for AsyncEventCollector {
        fn produce(&mut self, event: TokenEvent<'_>) -> impl Future<Output = ControlFlow<(), ()>> {
            async move {
                self.events.push((
                    event.token_id,
                    String::from(event.text_piece),
                    event.phase,
                    event.step,
                ));
                ControlFlow::Continue(())
            }
        }
    }

    /// A small vocab with one [`TokenType::Control`] entry (`"<turn|>"`,
    /// the sliding-pattern family's real turn-boundary marker) among ordinary text tokens --
    /// built directly, no model or checkpoint needed
    /// (`decode_until_stop_or_budget`'s own doc: "provable against a
    /// scripted token source").
    fn vocab_with_control_marker() -> Vocab {
        let tokens = alloc::vec![
            String::from("h"),
            String::from("i"),
            String::from("<turn|>"),
        ];
        let vocab =
            Vocab::new(tokens, &[], None, None, None).expect("small vocab with no merges builds");
        let token_types = alloc::vec![TokenType::Normal, TokenType::Normal, TokenType::Control];
        vocab
            .with_token_types(token_types)
            .expect("token type array length matches vocab length")
    }

    /// Pre-fix, this loop never consulted `token_type` and the control
    /// id's own bytes (`"<turn|>"`) leaked into `text_piece` like any other
    /// token, so this call's accumulated text was `"h<turn|>i"`. Post-fix
    /// the control id still enters `generated_ids` (it is structural
    /// signal a caller may want to see, just not render), but contributes
    /// zero characters to the decoded text, leaving `"hi"`.
    #[test]
    fn decode_until_stop_or_budget_suppresses_control_text_but_keeps_the_id() {
        let vocab = vocab_with_control_marker();
        let h_id = vocab.token_id("h").expect("h token exists");
        let i_id = vocab.token_id("i").expect("i token exists");
        let control_id = vocab.token_id("<turn|>").expect("control token exists");
        let script = [h_id, control_id, i_id];

        // Only `Phase::Token` events are accumulated -- step 0 additionally
        // fires a `Phase::Prefill` event carrying the same `text_piece`
        // (`decode_until_stop_or_budget`'s own doc), and a real caller
        // renders text from one phase, not both, to avoid double-counting
        // step 0's piece.
        let mut text = String::new();
        let (generated_ids, stopped_by_eos) = decode_until_stop_or_budget(
            &vocab,
            script.len(),
            0,
            |step| Ok(script[step]),
            &mut |event: TokenEvent<'_>| {
                if event.phase == Phase::Token {
                    text.push_str(event.text_piece);
                }
                ControlFlow::Continue(())
            },
        )
        .expect("decode succeeds against a scripted token source");

        assert_eq!(
            generated_ids,
            script.to_vec(),
            "the control id still enters generated_ids"
        );
        assert!(!stopped_by_eos, "no eos id in this script");
        assert_eq!(
            text, "hi",
            "the control token must contribute zero characters to decoded text"
        );
        assert!(
            !text.contains("<turn|>"),
            "no literal control marker leaks into decoded text"
        );
    }

    #[proxima::test]
    async fn async_token_delivery_reports_eos_and_does_not_record_it() {
        let vocab = Vocab::new(alloc::vec![String::from("<eos>")], &[], None, Some(0), None)
            .expect("single eos vocabulary builds");
        let mut producer = AsyncEventCollector { events: Vec::new() };
        let mut pending_bytes = Vec::new();
        let mut trimmed = false;
        let mut generated_ids = Vec::new();
        let delivery = deliver_token_async(
            &vocab,
            0,
            0,
            1,
            0,
            &mut pending_bytes,
            &mut trimmed,
            &mut generated_ids,
            &mut producer,
        )
        .await
        .expect("async eos delivery succeeds");

        assert_eq!(delivery, ControlFlow::Break(true));
        assert!(generated_ids.is_empty());
        assert_eq!(
            producer.events,
            [(0, String::new(), Phase::Prefill { prompt_tokens: 1 }, 0)]
        );
    }
}

/// [`Vocab::add_bos_token`]'s own fallback when the checkpoint's metadata
/// carries no `tokenizer.ggml.add_bos_token` opinion at all: default to
/// requesting BOS only when the vocab actually HAS a
/// [`Vocab::bos_token_id`] to add. Every dense checkpoint this crate has
/// bound so far declares one (openchat-3.5, SmolLM2), so this reproduces
/// this crate's pre-existing unconditional `true` default for them
/// byte-for-byte; the real Qwen3.5 checkpoint declares neither the policy
/// key nor a `tokenizer.ggml.bos_token_id` key at all (confirmed via
/// `strings` on the real file -- Qwen's own tokenizer has no BOS token,
/// chat turns open on `<|im_start|>` instead), so defaulting to `true`
/// there would ask [`proxima_tokenizer::encode_with_bos_eos`] to prepend an
/// id that does not exist, surfacing
/// [`proxima_tokenizer::TokenizerError::MissingMetadataKey`] on every
/// prompt rather than the tokenizer's own real, silent policy.
pub(super) fn wants_bos(vocab: &Vocab) -> bool {
    vocab
        .add_bos_token()
        .unwrap_or_else(|| vocab.bos_token_id().is_some())
}

pub(super) struct CurrentExpertSources {
    pub(super) decisions: [crate::residency::ServeDecision; 16],
    pub(super) len: usize,
}

impl CurrentExpertSources {
    pub(super) fn new() -> Self {
        Self {
            decisions: [crate::residency::ServeDecision {
                address: crate::residency::ExpertAddress {
                    layer: 0,
                    expert: 0,
                },
                precision: crate::residency::ServePrecision::Low,
            }; 16],
            len: 0,
        }
    }

    pub(super) fn clear(&mut self) {
        self.len = 0;
    }

    pub(super) fn push(
        &mut self,
        family: &str,
        decision: crate::residency::ServeDecision,
    ) -> Result<(), InteropError> {
        let Some(slot) = self.decisions.get_mut(self.len) else {
            return Err(InteropError::PreGatherExecutionUnsupported {
                architecture: String::from(family),
                reason: String::from("router decision count exceeded the fixed staging bound"),
            });
        };
        *slot = decision;
        self.len += 1;
        Ok(())
    }

    pub(super) fn as_slice(&self) -> &[crate::residency::ServeDecision] {
        &self.decisions[..self.len]
    }
}

/// A router logits tensor and the `[positions, experts]` shape it was
/// evaluated with, grouped so the functions that consume both keep their
/// argument count under clippy's threshold.
pub(super) struct RouterLogits<'values> {
    pub(super) values: &'values [f32],
    pub(super) shape: &'values [u64],
}

/// The router's family label, configured expert count, and the top-k it
/// selects per position, grouped so the functions that consume them keep
/// their argument count under clippy's threshold. `family` is the
/// `general.architecture` name every typed error from the router carries.
pub(super) struct RouterExpertCounts<'family> {
    pub(super) family: &'family str,
    pub(super) expert_count: usize,
    pub(super) expert_used_count: usize,
}

pub(super) fn visit_moe_router_selections<BeforeGather>(
    layer: usize,
    position_offset: usize,
    logits: RouterLogits<'_>,
    counts: RouterExpertCounts<'_>,
    scratch: &mut Vec<crate::residency::RoutedExpert>,
    before_gather: &mut BeforeGather,
) -> Result<(), InteropError>
where
    BeforeGather: FnMut(usize, u64, &[crate::residency::RoutedExpert]) -> Result<(), InteropError>,
{
    let RouterLogits {
        values: logits,
        shape,
    } = logits;
    let RouterExpertCounts {
        family,
        expert_count,
        expert_used_count,
    } = counts;
    let [positions, shaped_experts] = shape else {
        return Err(InteropError::PreGatherExecutionUnsupported {
            architecture: String::from(family),
            reason: alloc::format!(
                "layer {layer} router logits have shape {shape:?}, expected [positions, experts]"
            ),
        });
    };
    let positions =
        usize::try_from(*positions).map_err(|_| InteropError::PreGatherExecutionUnsupported {
            architecture: String::from(family),
            reason: alloc::format!("layer {layer} router position extent does not fit usize"),
        })?;
    let shaped_experts = usize::try_from(*shaped_experts).map_err(|_| {
        InteropError::PreGatherExecutionUnsupported {
            architecture: String::from(family),
            reason: alloc::format!("layer {layer} router expert extent does not fit usize"),
        }
    })?;
    let expected_values = positions.checked_mul(expert_count).ok_or_else(|| {
        InteropError::PreGatherExecutionUnsupported {
            architecture: String::from(family),
            reason: alloc::format!("layer {layer} router shape overflows usize"),
        }
    })?;
    if shaped_experts != expert_count
        || logits.len() != expected_values
        || expert_used_count == 0
        || expert_used_count > expert_count
    {
        return Err(InteropError::PreGatherExecutionUnsupported {
            architecture: String::from(family),
            reason: alloc::format!(
                "layer {layer} router has shape {shape:?}, {} values, expert_count {expert_count}, and expert_used_count {expert_used_count}",
                logits.len()
            ),
        });
    }

    for (local_position, row) in logits.chunks_exact(expert_count).enumerate() {
        proxima_telemetry::trace!(
            layer = layer as u64,
            position = position_offset.saturating_add(local_position) as u64,
            min = row.iter().copied().fold(f32::INFINITY, f32::min),
            max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max),
            nan_count = row.iter().filter(|value| value.is_nan()).count() as u64,
            "router logits row summary before top-k selection"
        );
        scratch.clear();
        for (expert, &importance) in row.iter().enumerate() {
            let candidate = crate::residency::RoutedExpert { expert, importance };
            if scratch.len() < expert_used_count {
                scratch.push(candidate);
            } else {
                let last = scratch[expert_used_count - 1];
                if importance.total_cmp(&last.importance).is_gt()
                    || (importance.total_cmp(&last.importance).is_eq() && expert < last.expert)
                {
                    scratch[expert_used_count - 1] = candidate;
                } else {
                    continue;
                }
            }
            scratch.sort_unstable_by(|left, right| {
                right
                    .importance
                    .total_cmp(&left.importance)
                    .then_with(|| left.expert.cmp(&right.expert))
            });
        }
        before_gather(
            layer,
            position_offset.saturating_add(local_position) as u64,
            scratch,
        )?;
    }
    Ok(())
}

pub(super) fn visit_moe_router_boundary<'file, BeforeGather>(
    layer: usize,
    position_offset: usize,
    logits: RouterLogits<'_>,
    counts: RouterExpertCounts<'_>,
    scratch: &mut Vec<crate::residency::RoutedExpert>,
    expert_slab: &mut crate::expert_slab::ExpertSlab<'file>,
    before_gather: &mut BeforeGather,
) -> Result<(), InteropError>
where
    BeforeGather: FnMut(
        usize,
        u64,
        &[crate::residency::RoutedExpert],
        &mut crate::expert_slab::ExpertSlab<'file>,
    ) -> Result<(), InteropError>,
{
    visit_moe_router_selections(
        layer,
        position_offset,
        logits,
        counts,
        scratch,
        &mut |layer, position, routes| {
            // Legitimately pauses the caller's own open `StepGuard` scope
            // for exactly this callback -- see [`ExpertSlab::open_step`]'s
            // own doc for why this is the one place a step reopens outside
            // [`ExpertSlab::begin_step`] itself.
            expert_slab.close_step();
            let boundary_result = before_gather(layer, position, routes, expert_slab);
            if boundary_result.is_ok() {
                expert_slab.open_step();
            }
            boundary_result
        },
    )
}

#[cfg(all(
    feature = "cuda",
    not(all(feature = "metal-output-placement", target_os = "macos"))
))]
impl Drop for BackendRuntime {
    fn drop(&mut self) {
        if let Some((home, identity)) = self.cuda_home.take() {
            home.put(identity, core::mem::take(&mut self.plans));
        }
    }
}

#[cfg(all(test, feature = "instrument"))]
mod host_cache_format_tests {
    use super::packed_rows_bytes;
    use crate::gemma4_fixture::SLIDING_HEAD_DIM;
    use crate::kv_cache_format;
    use proxima_numeric::{NumericFormat, PackedRows};

    /// A sliding gemma4 layer under the binary16 serving default: the host rows are the format's packed
    /// bytes, 2 bytes an element, the same as the device cache holds for the same rows.
    #[test]
    fn binary16_serving_quant_holds_host_bytes_and_device_bytes_at_two() {
        let row_elements = SLIDING_HEAD_DIM as usize;
        let even_plane = vec![0.5f32; row_elements / 2];
        let odd_plane = vec![-0.25f32; row_elements / 2];
        let value_row = vec![1.0f32; row_elements];
        let half = NumericFormat::Float16;

        let held = |plane: &[f32]| {
            packed_rows_bytes(&PackedRows::from_values(&half, plane).expect("binary16 encodes"))
        };
        let host = held(&even_plane) + held(&odd_plane) + held(&value_row);
        let device = kv_cache_format::step_write_bytes(
            (&half, &half),
            1,
            [(SLIDING_HEAD_DIM / 2, SLIDING_HEAD_DIM)],
        );

        assert_eq!(host, 2 * 2 * SLIDING_HEAD_DIM);
        assert_eq!(device, 2 * 2 * SLIDING_HEAD_DIM);
    }
}

// a test names its failure with expect, as the crate's other test modules do
#[cfg(all(test, feature = "gpu", feature = "proxima-autograd"))]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod segment_handoff_tests {
    use super::*;
    use crate::families::encoder_decoder::ACTIVATION;
    use proxima_tensor::ScalarOp;
    use proxima_tensor::map::{self, IndexMap};

    const WIDTH: u32 = 4;
    const PRODUCER_KEY: usize = 101;
    const CONSUMER_KEY: usize = 102;
    const ROUND_TRIP_KEY: usize = 103;

    fn negate_program(input: &str) -> Vec<Op> {
        let mut program = vec![
            Op::Input {
                dtype: ACTIVATION,
                shape: vec![Extent::Static(WIDTH)],
                name: Some(String::from(input)),
            },
            Op::Elementwise {
                dtype: ACTIVATION,
                body: ScalarOp::Negate,
                operands: vec![(NodeId(0), IndexMap::Affine(map::projection(1, &[0])))],
                name: None,
            },
        ];
        program.push(Op::Elementwise {
            dtype: ACTIVATION,
            body: ScalarOp::Negate,
            operands: vec![(NodeId(1), IndexMap::Affine(map::projection(1, &[0])))],
            name: None,
        });
        program
    }

    fn runtime(layers: i32) -> BackendRuntime {
        BackendRuntime::new(&ServingConfig {
            gpu_layers: layers,
            ..ServingConfig::default()
        })
    }

    fn produce(runtime: &mut BackendRuntime, activations: QuantizedBlock<'_>) -> Evaluated {
        runtime
            .evaluate_segment_handoff(
                (PRODUCER_KEY, &negate_program("activations")),
                &[],
                &[("activations", activations)],
                &[NodeId(2)],
                &BTreeSet::new(),
                (&[(NodeId(1), "handed")], &[]),
            )
            .expect("the producer evaluates")
    }

    fn consume(runtime: &mut BackendRuntime) -> Evaluated {
        runtime
            .evaluate_segment_handoff(
                (CONSUMER_KEY, &negate_program("handed")),
                &[],
                &[],
                &[NodeId(1)],
                &BTreeSet::new(),
                (&[], &[(NodeId(0), "handed")]),
            )
            .expect("the consumer reads the handed-off buffer by name")
    }

    fn host_round_trip(runtime: &mut BackendRuntime, activations: QuantizedBlock<'_>) -> Evaluated {
        let produced = runtime
            .evaluate_segment_keyed(
                (ROUND_TRIP_KEY, &negate_program("activations")),
                &[],
                &[("activations", activations)],
                &[NodeId(1)],
                &BTreeSet::new(),
                None,
            )
            .expect("the producer evaluates on the host path");
        let handed = produced
            .get(NodeId(1))
            .expect("the host path reads the output")
            .0
            .to_vec();
        runtime
            .evaluate_segment_keyed(
                (ROUND_TRIP_KEY + 1, &negate_program("handed")),
                &[],
                &[("handed", QuantizedBlock::from(handed.as_slice()))],
                &[NodeId(1)],
                &BTreeSet::new(),
                None,
            )
            .expect("the consumer evaluates the host round trip")
    }

    #[test]
    fn a_runtime_without_output_placement_hands_the_output_back_to_the_host() {
        let activations = vec![1.0, -2.5, 3.25, 0.5];

        let produced = produce(
            &mut runtime(0),
            QuantizedBlock::from(activations.as_slice()),
        );

        let (values, _) = produced
            .get(NodeId(1))
            .expect("the host path returns the handed-off output");
        let expected: Vec<_> = activations.iter().map(|value| -value).collect();
        assert_eq!(values, expected.as_slice());
    }

    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
    #[test]
    fn a_handed_off_output_feeds_the_next_segment_without_a_host_read() {
        let mut device = runtime(GPU_LAYERS_ALL);
        assert!(
            device.retains_handoffs(),
            "the metal driver retains handed-off outputs"
        );
        let activations = vec![1.0, -2.5, 3.25, 0.5];

        let produced = produce(&mut device, QuantizedBlock::from(activations.as_slice()));
        let consumed = consume(&mut device);

        assert!(
            produced.get(NodeId(1)).is_none(),
            "the handed-off output is not in the host read set"
        );
        assert!(
            produced.is_placed(NodeId(1)),
            "the output was written into the session buffer"
        );
        assert!(
            produced.get(NodeId(2)).is_some(),
            "the output the host asked for is read"
        );
        let (values, _) = consumed
            .get(NodeId(1))
            .expect("the consumer output is read");
        let round_trip = host_round_trip(
            &mut runtime(GPU_LAYERS_ALL),
            QuantizedBlock::from(activations.as_slice()),
        );
        let (expected, _) = round_trip
            .get(NodeId(1))
            .expect("the round trip output is read");
        assert_eq!(values, expected, "the handoff equals the host round trip");
        assert_eq!(values, activations.as_slice());
    }

    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
    #[test]
    fn the_session_buffer_is_rewritten_in_place_by_each_producer_run() {
        let mut device = runtime(GPU_LAYERS_ALL);
        for activations in [vec![1.0, -2.5, 3.25, 0.5], vec![-0.125, 8.0, -16.5, 0.0]] {
            produce(&mut device, QuantizedBlock::from(activations.as_slice()));

            let consumed = consume(&mut device);

            let (values, _) = consumed
                .get(NodeId(1))
                .expect("the consumer output is read");
            assert_eq!(values, activations.as_slice());
        }
        assert_eq!(
            device.handoffs.len(),
            1,
            "one session buffer served both runs"
        );
        assert_eq!(
            device.plan_counts().1,
            2,
            "the producer and consumer plans were each built once"
        );
    }

    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
    #[test]
    fn a_device_written_name_offered_as_a_host_block_is_refused() {
        let mut device = runtime(GPU_LAYERS_ALL);
        let activations = vec![1.0, -2.5, 3.25, 0.5];
        produce(&mut device, QuantizedBlock::from(activations.as_slice()));

        let refusal = device
            .evaluate_segment_handoff(
                (CONSUMER_KEY, &negate_program("handed")),
                &[],
                &[("handed", QuantizedBlock::from(activations.as_slice()))],
                &[NodeId(1)],
                &BTreeSet::new(),
                (&[], &[(NodeId(0), "handed")]),
            )
            .expect_err("a name cannot be both device-written and host-sourced");

        assert!(
            matches!(refusal, InteropError::HandoffNameIsHostSourced { .. }),
            "{refusal:?}"
        );
    }
}
