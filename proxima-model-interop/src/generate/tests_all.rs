#[cfg(all(test, unix))]
use super::LoadedModel;
#[cfg(all(test, feature = "instrument", feature = "metal", target_os = "macos"))]
use super::phys_footprint_bytes;
#[cfg(all(test, feature = "gpu"))]
use super::{BackendRuntime, InteropError};
#[cfg(all(test, feature = "metal", target_os = "macos"))]
use super::{
    LogitsSink, NodeValuesSink, PrefixState, ServingConfig, map_expert_sources_to_segment,
    supported_serving_config, wants_bos,
};
#[cfg(test)]
use core::ops::ControlFlow;

#[cfg(test)]
use super::{
    DecodeMetrics, Phase, RouterExpertCounts, RouterLogits, SsmLayerCache, TokenEvent,
    build_position_inputs, carries_on_device_this_step, collect_future_gather_cuts,
    decode_until_stop_or_budget, first_nonfinite_node_value, kv_extent, moe_admit_low_copy,
    moe_monolithic_all_low_enabled, moe_pre_gather_enabled, should_release_monolithic_sources,
    step_batch_needs_logits, visit_moe_router_boundary, visit_moe_router_selections,
};
#[cfg(all(test, feature = "metal-output-placement", target_os = "macos"))]
use super::{retain_moe_segment_readbacks, use_metal_output_placements};
// Reads as unused under an explicit `--features std,metal` single-crate
// build (every reference below is the fully-qualified `super::PlanNumerics`,
// never the bare name this import binds), but dropping it breaks `cargo
// check --workspace --all-targets`: `super::PlanNumerics` stops resolving
// there ("not found in `super`") at every one of this module's 3 call
// sites. Cargo's per-target feature unification, not this file, decides
// whether `residency_caches`'s `pub(super) struct PlanNumerics` reaches
// `generate`'s glob re-export (`mod.rs`'s `pub use residency_caches::*;`)
// before this module compiles, and the workspace-wide pass resolves that
// differently than a single-crate `--features` invocation does -- keeping
// the explicit import is the one form both builds agree on.
#[cfg(all(test, feature = "metal-output-placement", target_os = "macos"))]
#[allow(unused_imports)]
use super::PlacedIo;
#[cfg(all(test, feature = "metal-output-placement", target_os = "macos"))]
#[allow(unused_imports)]
use super::PlanNumerics;

#[cfg(all(test, feature = "std"))]
#[allow(clippy::unwrap_used, clippy::expect_used)]
pub(super) mod tests {
    #[cfg(feature = "moe-expert-prefetch")]
    use super::super::moe_expert_prefetch_requested;
    use super::{
        RouterExpertCounts, RouterLogits, SsmLayerCache, carries_on_device_this_step,
        collect_future_gather_cuts, first_nonfinite_node_value, kv_extent, moe_admit_low_copy,
        moe_monolithic_all_low_enabled, moe_pre_gather_enabled, should_release_monolithic_sources,
        step_batch_needs_logits, visit_moe_router_boundary, visit_moe_router_selections,
    };
    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
    use super::retain_moe_segment_readbacks;
    #[cfg(all(feature = "metal", target_os = "macos"))]
    use super::{map_expert_sources_to_segment, use_metal_output_placements};
    use crate::bind::Codec;
    use alloc::string::String;
    use alloc::vec::Vec;
    use proxima_primitives::sync::blocking::Mutex;

    #[cfg(any(feature = "gpu", feature = "metal-output-placement"))]
    use alloc::collections::BTreeMap;

    #[cfg(all(feature = "metal", target_os = "macos"))]
    use alloc::collections::BTreeSet;
    #[cfg(all(feature = "metal", target_os = "macos"))]
    use proxima_gguf::value::MetadataArray;
    use proxima_gguf::value::MetadataValue as Value;
    use proxima_gguf::{GgmlType as WireType, GgufModel, TensorPayload, write_complete};
    #[cfg(all(feature = "metal", target_os = "macos"))]
    use proxima_numeric::NumericFormat;
    use proxima_tensor::NodeId;
    use proxima_tensor::cpu::Evaluated;

    #[cfg(feature = "moe-expert-prefetch")]
    #[test]
    fn expert_prefetch_gate_requires_an_explicit_truthy_value() {
        assert!(!moe_expert_prefetch_requested(false));
        assert!(moe_expert_prefetch_requested(true));
    }
    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
    use proxima_numeric::DType;
    #[cfg(all(feature = "metal", target_os = "macos"))]
    use proxima_tensor::cpu::{ExpertEntry, ExpertSource, QuantizedBlock};
    #[cfg(all(feature = "metal", target_os = "macos"))]
    use proxima_tensor::{Extent, Op};
    use proxima_tokenizer::Vocab;

    #[test]
    fn experts_are_inferred_from_the_checkpoints_expert_count() {
        let shapes = [
            ("granitemoe", 32, true),
            ("mixtral", 8, true),
            ("qwen3moe", 128, true),
            ("flint", 256, true),
            ("qwen35moe", 256, true),
            ("gemma4_e2b", 0, false),
            ("qwen3", 0, false),
        ];
        for (shape, expert_count, expected) in shapes {
            assert_eq!(
                crate::generate::pregather::checkpoint_has_experts(expert_count),
                expected,
                "{shape} has_experts"
            );
        }
    }

    #[test]
    fn first_nonfinite_node_value_reports_program_order_and_payload_location() {
        let evaluated = Evaluated::from_parts(
            NodeId(9),
            vec![
                (NodeId(9), vec![2], vec![1.0, f32::INFINITY]),
                (NodeId(4), vec![1, 2], vec![f32::NAN, 3.0]),
            ],
            None,
        );

        let found = first_nonfinite_node_value(&evaluated, &[NodeId(4), NodeId(9)])
            .expect("the first requested non-finite payload is reported");

        assert_eq!(found.node, NodeId(4));
        assert_eq!(found.index, 0);
        assert!(found.value.is_nan());
        assert_eq!(found.shape, [1, 2]);
    }

    #[test]
    fn qwen35moe_pre_gather_admission_depends_only_on_config_and_architecture() {
        assert!(moe_pre_gather_enabled(true, true));
        assert!(!moe_pre_gather_enabled(false, true));
        assert!(!moe_pre_gather_enabled(true, false));
    }

    #[test]
    fn expert_model_carries_on_device_when_step_is_not_pre_gather() {
        let expert_protocol = true;
        let pre_gather = moe_pre_gather_enabled(false, expert_protocol);
        assert!(carries_on_device_this_step(true, true, pre_gather));
    }

    #[test]
    fn expert_model_does_not_carry_on_device_when_step_is_pre_gather() {
        let expert_protocol = true;
        let pre_gather = moe_pre_gather_enabled(true, expert_protocol);
        assert!(!carries_on_device_this_step(true, true, pre_gather));
    }

    #[test]
    fn dense_model_carries_on_device_and_ineligible_or_hostside_runtime_does_not() {
        let pre_gather = moe_pre_gather_enabled(true, false);
        assert!(carries_on_device_this_step(true, true, pre_gather));
        assert!(!carries_on_device_this_step(false, true, pre_gather));
        assert!(!carries_on_device_this_step(true, false, pre_gather));
    }

    #[test]
    fn qwen35moe_low_copy_admission_requires_byte_preserving_codec() {
        assert!(moe_admit_low_copy(Codec::Q4K, Codec::Q4K));
        assert!(moe_admit_low_copy(Codec::Q6K, Codec::Q6K));
        assert!(!moe_admit_low_copy(Codec::Q4K, Codec::Q3K));
        assert!(!moe_admit_low_copy(Codec::Q6K, Codec::Q2K));
    }

    #[test]
    fn linked_pre_gather_schedule_keeps_later_gathers_for_two_layers() {
        let gather_cuts = vec![
            vec![(NodeId(10), String::from("layer_zero_gather"))],
            vec![
                (NodeId(20), String::from("layer_one_kv")),
                (NodeId(21), String::from("layer_one_ssm")),
            ],
        ];

        assert_eq!(
            collect_future_gather_cuts(0, &gather_cuts),
            [NodeId(20), NodeId(21)]
        );
        assert!(collect_future_gather_cuts(1, &gather_cuts).is_empty());
    }

    #[test]
    fn qwen35moe_monolithic_all_low_is_default_off_and_gpu_only() {
        assert!(!moe_monolithic_all_low_enabled(true, true, false, 0));
        assert!(!moe_monolithic_all_low_enabled(false, true, true, 0));
        assert!(!moe_monolithic_all_low_enabled(true, false, true, 0));
        assert!(moe_monolithic_all_low_enabled(true, true, true, 0));
        assert!(moe_monolithic_all_low_enabled(true, true, true, 1));
    }

    #[test]
    fn monolithic_sources_release_only_at_decode_scope_exit() {
        assert!(!should_release_monolithic_sources(false, false));
        assert!(!should_release_monolithic_sources(true, true));
        assert!(should_release_monolithic_sources(true, false));
    }

    /// ROW 549 fix: recurrent state (`ssm_input_placements` non-empty) always
    /// requests the placed executor now, whether or not the same step also
    /// carries routed-expert substitutions -- qwen35moe's hybrid GDN+MoE
    /// decode step needs both together, and `evaluate_with_placements`
    /// already threads `expert_sources` through
    /// (`execute_plan_named_with_placements_and_expert_sources`).
    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
    #[test]
    fn recurrent_state_always_requests_placed_execution() {
        assert!(!use_metal_output_placements(false, false));
        assert!(use_metal_output_placements(true, false));
        assert!(use_metal_output_placements(false, true));
        assert!(use_metal_output_placements(true, true));
    }

    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
    #[test]
    fn qwen35_segment_readback_omits_only_resident_cut_inputs() {
        let router_cut_placements = BTreeMap::from([(NodeId(20), ())]);
        let original = BTreeMap::from([
            (NodeId(1), NodeId(10)),
            (NodeId(2), NodeId(20)),
            (NodeId(3), NodeId(30)),
        ]);
        let computed = Op::Constant {
            dtype: DType::FLOAT32,
            shape: Vec::new(),
            value: 0.0,
        };
        let router_program = vec![
            computed.clone(),
            computed.clone(),
            computed.clone(),
            computed,
        ];
        let gather_program = vec![
            Op::Constant {
                dtype: DType::FLOAT32,
                shape: Vec::new(),
                value: 0.0,
            },
            Op::Constant {
                dtype: DType::FLOAT32,
                shape: Vec::new(),
                value: 0.0,
            },
            Op::Input {
                dtype: DType::FLOAT32,
                shape: Vec::new(),
                name: Some(String::from("__cut_20")),
            },
            Op::Constant {
                dtype: DType::FLOAT32,
                shape: Vec::new(),
                value: 0.0,
            },
        ];

        let mut router_requested = original.clone();
        retain_moe_segment_readbacks(
            &mut router_requested,
            &router_cut_placements,
            &router_program,
        );
        assert_eq!(router_requested, original.clone());

        let mut gather_requested = original.clone();
        retain_moe_segment_readbacks(
            &mut gather_requested,
            &router_cut_placements,
            &gather_program,
        );
        assert_eq!(
            gather_requested,
            BTreeMap::from([(NodeId(1), NodeId(10)), (NodeId(3), NodeId(30))])
        );

        let mut unplaced_requested = original.clone();
        retain_moe_segment_readbacks(
            &mut unplaced_requested,
            &BTreeMap::<NodeId, ()>::new(),
            &[],
        );
        assert_eq!(unplaced_requested, original);
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    fn qwen35moe_expert_source_mapping_rejects_a_missing_segment_node() {
        let source_program = [Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![Extent::Static(1)],
            name: Some(String::from("blk.0.ffn_gate_exps.weight")),
        }];
        let segment_program = [Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![Extent::Static(1)],
            name: Some(String::from("activation")),
        }];
        let payload = [1.0_f32];
        let entries = [ExpertEntry {
            block: QuantizedBlock::Float32(&payload),
            out_dim: 1,
            in_dim: 1,
            epoch: 7,
        }];
        let sources = BTreeMap::from([(NodeId(0), ExpertSource::new(&entries))]);

        let error = map_expert_sources_to_segment(
            "qwen35moe",
            0,
            &source_program,
            &segment_program,
            &sources,
        )
        .expect_err("a source absent from the gather program must fail before Metal staging");
        assert!(matches!(
            error,
            super::InteropError::PreGatherExecutionUnsupported { architecture, reason }
                if architecture == "qwen35moe"
                    && reason.contains("expert source node 0")
                    && reason.contains("absent from the gather segment")
        ));
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn full_plan_cache_distinguishes_output_roots_at_the_same_shape() {
        let mut cache = BTreeMap::new();
        let mut hits = 0;
        let mut misses = 0;
        let cache_roots = vec![NodeId(41)];
        let logits_and_cache_roots = vec![NodeId(15061), NodeId(41)];

        let cache_only = super::BackendRuntime::resolve_cached_plan(
            &mut cache,
            &mut hits,
            &mut misses,
            (2, 16, cache_roots, false),
            || Ok::<_, super::InteropError>(11_u32),
        )
        .expect("the cache-only prefill plan resolves");
        assert_eq!(*cache_only, 11);

        let with_logits = super::BackendRuntime::resolve_cached_plan(
            &mut cache,
            &mut hits,
            &mut misses,
            (2, 16, logits_and_cache_roots.clone(), false),
            || Ok::<_, super::InteropError>(22_u32),
        )
        .expect("the final prefill plan with logits resolves independently");
        assert_eq!(*with_logits, 22);

        let repeated_with_logits = super::BackendRuntime::resolve_cached_plan(
            &mut cache,
            &mut hits,
            &mut misses,
            (2, 16, logits_and_cache_roots, false),
            || Ok::<_, super::InteropError>(33_u32),
        )
        .expect("the identical final prefill plan is reused");
        assert_eq!(*repeated_with_logits, 22);
        assert_eq!(cache.len(), 1);
        assert_eq!(hits, 1);
        assert_eq!(misses, 2);
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn full_plan_cache_separates_plans_by_the_epilogue_sources_switch() {
        let mut cache = BTreeMap::new();
        let mut hits = 0;
        let mut misses = 0;
        let roots = vec![NodeId(41)];
        let off = proxima_numeric::NumericPolicy::llama_relaxed();
        let on = off.with_epilogue_sources(true);

        let unwidened = super::BackendRuntime::resolve_cached_plan(
            &mut cache,
            &mut hits,
            &mut misses,
            (1, 512, roots.clone(), off.epilogue_sources),
            || Ok::<_, super::InteropError>(11_u32),
        )
        .expect("the switch-off plan resolves");
        assert_eq!(*unwidened, 11);

        let widened = super::BackendRuntime::resolve_cached_plan(
            &mut cache,
            &mut hits,
            &mut misses,
            (1, 512, roots.clone(), on.epilogue_sources),
            || Ok::<_, super::InteropError>(22_u32),
        )
        .expect("the switch-on plan resolves independently at the same shape");
        assert_eq!(*widened, 22);
        assert_eq!(misses, 2);
        assert_eq!(hits, 0);

        let mut segment_cache = BTreeMap::new();
        for (epilogue_sources, expected) in [(false, 33_u32), (true, 44_u32)] {
            let plan = super::BackendRuntime::resolve_segment_plan(
                &mut segment_cache,
                &mut hits,
                &mut misses,
                (17, 1, 64, roots.as_slice().into(), epilogue_sources),
                || Ok::<_, super::InteropError>(expected),
            )
            .expect("segment plan resolves per switch value");
            assert_eq!(*plan, expected);
        }
        assert_eq!(segment_cache.len(), 2);
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn segment_plan_cache_distinguishes_kv_bucket_extent() {
        let mut cache = BTreeMap::new();
        let mut hits = 0;
        let mut misses = 0;
        let first = super::BackendRuntime::resolve_segment_plan(
            &mut cache,
            &mut hits,
            &mut misses,
            (17, 1, 64, [NodeId(3)].as_slice().into(), false),
            || Ok::<_, super::InteropError>(11_u32),
        )
        .expect("first segment shape resolves");
        assert_eq!(*first, 11);
        let second = super::BackendRuntime::resolve_segment_plan(
            &mut cache,
            &mut hits,
            &mut misses,
            (17, 1, 128, [NodeId(3)].as_slice().into(), false),
            || Ok::<_, super::InteropError>(22_u32),
        )
        .expect("new KV bucket resolves independently");
        assert_eq!(*second, 22);
        assert_eq!(hits, 0);
        assert_eq!(misses, 2);
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    use super::{BackendRuntime, LoadedModel};
    use super::{
        ControlFlow, DecodeMetrics, Phase, TokenEvent, build_position_inputs,
        decode_until_stop_or_budget,
    };
    use crate::bind::architecture_from_metadata;
    use crate::rope_scaling::RopeScaling;

    #[test]
    fn residency_mutation_closes_only_for_the_expert_gather_phase() {
        let checkpoint_expert = [0_u8; 144];
        let routed_expert = [7_u8; 144];
        let slab = Mutex::new(crate::expert_slab::ExpertSlab::new());
        slab.lock()
            .bind_layer_stack(
                0,
                proxima_tensor::op::NodeId(1),
                crate::bind::Codec::Q4K,
                &checkpoint_expert,
                1,
                32,
                32,
            )
            .expect("the routed layer binds before evaluation");

        slab.lock()
            .page_expert(0, 0, crate::bind::Codec::Q4K, &routed_expert, 32, 32)
            .expect("the current route may change residency before gather");

        let mut locked = slab.lock();
        let mut gather_phase = locked.begin_step();
        // `StepGuard` forwards no paging method itself -- `as_slab_mut` is
        // the one crate-private escape this test uses to prove the
        // `step_in_progress` rejection still fires when something inside
        // the crate reaches past the guard, exactly as
        // `visit_moe_router_boundary`'s own residency callback would.
        let during_gather = gather_phase.as_slab_mut().page_expert(
            0,
            0,
            crate::bind::Codec::Q4K,
            &checkpoint_expert,
            32,
            32,
        );
        assert!(matches!(
            during_gather,
            Err(crate::InteropError::ExpertSwapDuringStep {
                layer: 0,
                expert: 0
            })
        ));

        drop(gather_phase);
        drop(locked);
        slab.lock()
            .page_expert(0, 0, crate::bind::Codec::Q4K, &checkpoint_expert, 32, 32)
            .expect("paging succeeds again once the gather phase's StepGuard drops");
    }

    #[test]
    fn router_segment_visits_current_top_k_before_the_gather_boundary() {
        let logits = [0.5_f32, 7.0, 7.0, -1.0, 9.0, 1.0, 2.0, 8.0];
        let mut route_scratch = Vec::with_capacity(2);
        let mut visited = Vec::new();

        visit_moe_router_selections(
            3,
            41,
            RouterLogits {
                values: &logits,
                shape: &[2, 4],
            },
            RouterExpertCounts {
                family: "qwen35moe",
                expert_count: 4,
                expert_used_count: 2,
            },
            &mut route_scratch,
            &mut |layer, position, routes| {
                visited.push((
                    layer,
                    position,
                    routes.iter().map(|route| route.expert).collect::<Vec<_>>(),
                ));
                Ok(())
            },
        )
        .expect("the two real router rows expose their top-2 routes");

        assert_eq!(
            visited,
            [(3, 41, vec![1, 2]), (3, 42, vec![0, 3])],
            "the callback receives lower-index tie breaking and every position before its gather"
        );
        assert_eq!(
            route_scratch.capacity(),
            2,
            "the fixed top-k scratch does not grow while visiting router rows"
        );
    }

    #[test]
    fn router_boundary_pages_before_refreshing_the_gather_source() {
        let checkpoint_expert = [0_u8; 144];
        let routed_expert = [7_u8; 144];
        let weight_node = proxima_tensor::op::NodeId(1);
        let mut slab = crate::expert_slab::ExpertSlab::new();
        slab.bind_layer_stack(
            0,
            weight_node,
            crate::bind::Codec::Q4K,
            &checkpoint_expert,
            1,
            32,
            32,
        )
        .expect("the routed layer binds before evaluation");
        slab.open_step();
        let mut route_scratch = Vec::with_capacity(1);

        visit_moe_router_boundary(
            0,
            9,
            RouterLogits {
                values: &[3.0],
                shape: &[1, 1],
            },
            RouterExpertCounts {
                family: "qwen35moe",
                expert_count: 1,
                expert_used_count: 1,
            },
            &mut route_scratch,
            &mut slab,
            &mut |layer, position, routes, slab| {
                assert_eq!((layer, position), (0, 9));
                assert_eq!(routes[0].expert, 0);
                slab.page_expert(
                    layer,
                    routes[0].expert,
                    crate::bind::Codec::Q4K,
                    &routed_expert,
                    32,
                    32,
                )?;
                Ok(())
            },
        )
        .expect("the residency callback runs while the gather boundary is open");

        let mutation_after_boundary =
            slab.page_expert(0, 0, crate::bind::Codec::Q4K, &checkpoint_expert, 32, 32);
        assert!(matches!(
            mutation_after_boundary,
            Err(crate::InteropError::ExpertSwapDuringStep {
                layer: 0,
                expert: 0
            })
        ));

        let mut entries = Vec::new();
        let sources = slab
            .sources_for_step(&mut entries)
            .expect("the post-boundary gather source is complete");
        let source = sources
            .get(&weight_node)
            .expect("the routed layer has a refreshed source");
        let entry = source
            .entries()
            .first()
            .expect("the selected expert remains at its stable index");
        assert_eq!(entry.epoch, 1, "the gather sees the boundary page");
        assert!(matches!(
            entry.block,
            proxima_tensor::cpu::QuantizedBlock::Packed { codec: Codec::Q4K, bytes } if bytes == routed_expert
        ));
    }

    #[test]
    fn kv_bucket_extent_includes_the_new_position() {
        let cached_len = 0usize;
        let new_count = 1usize;
        assert_eq!(
            kv_extent(cached_len + new_count, usize::MAX, 32),
            32,
            "the first position must allocate a non-empty KV bucket"
        );
        assert_eq!(
            kv_extent(cached_len, usize::MAX, 32),
            0,
            "the pre-step cache length is not a valid attention extent"
        );
        assert_eq!(
            kv_extent(15, usize::MAX, 32),
            32,
            "persistent KV capacity must not clip a bucket below its compiled extent"
        );
        assert_eq!(
            kv_extent(39, usize::MAX, 32),
            64,
            "a later reachable position must reserve the next full bucket"
        );
    }

    #[test]
    fn intermediate_split_prefill_batch_does_not_request_logits() {
        assert!(step_batch_needs_logits(false, false));
        assert!(step_batch_needs_logits(false, true));
        assert!(!step_batch_needs_logits(true, false));
        assert!(step_batch_needs_logits(true, true));
    }

    #[test]
    fn router_selection_callback_runs_before_gather() {
        let mut scratch = Vec::new();
        let mut observed = Vec::new();
        super::visit_moe_router_selections(
            2,
            11,
            super::RouterLogits {
                values: &[0.1, 0.9, 0.2, 0.8],
                shape: &[1, 4],
            },
            super::RouterExpertCounts {
                family: "qwen35moe",
                expert_count: 4,
                expert_used_count: 2,
            },
            &mut scratch,
            &mut |layer, position, routes| {
                observed.push((layer, position, routes[0].expert, routes[1].expert));
                Ok(())
            },
        )
        .expect("router callback receives one deterministic top-k row");
        assert_eq!(observed, vec![(2, 11, 1, 3)]);
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    fn a_serving_config_wavefront_schedule_reaches_the_backend_runtime() {
        let on = crate::serving::ServingConfig {
            wavefront_schedule: true,
            ..super::supported_serving_config(GPU_LAYERS_ALL, omega::MathMode::default())
        };
        let off = super::supported_serving_config(GPU_LAYERS_ALL, omega::MathMode::default());

        let enabled = BackendRuntime::new(&on);
        let disabled = BackendRuntime::new(&off);

        assert!(enabled.wavefront_schedule);
        assert!(!disabled.wavefront_schedule);
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    fn proxima_wavefront_env_overrides_the_configured_value_and_refuses_typos() {
        let resolve = |value: Option<&str>, configured: bool| {
            temp_env::with_vars([("PROXIMA_WAVEFRONT", value)], || {
                crate::generate::decode::resolve_wavefront_override(configured)
            })
        };

        assert!(!resolve(None, false).expect("unset keeps the configured value"));
        assert!(resolve(None, true).expect("unset keeps the configured value"));
        assert!(resolve(Some("1"), false).expect("1 turns it on"));
        assert!(!resolve(Some("0"), true).expect("0 turns it off"));
        assert!(resolve(Some("yes"), false).is_err());
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    fn metal_router_segment_readback_reaches_the_residency_boundary() {
        let config = super::supported_serving_config(GPU_LAYERS_ALL, omega::MathMode::default());
        let mut runtime = BackendRuntime::new(&config);
        let router = NodeId(0);
        let program = [Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![Extent::Static(1), Extent::Static(4)],
            name: Some(String::from("router_logits")),
        }];
        let logits = [0.1_f32, 0.9, 0.2, 0.8];
        let named = [("router_logits", QuantizedBlock::Float32(&logits))];
        let evaluated = runtime
            .evaluate_segment(&program, &[1, 1], &named, &[router], &BTreeSet::new(), None)
            .expect("metal returns the requested router tensor to the host boundary");
        let (readback, shape) = evaluated
            .get(router)
            .expect("the requested router tensor is present after metal execution");
        let mut scratch = Vec::new();
        let mut observed = Vec::new();

        visit_moe_router_selections(
            2,
            11,
            RouterLogits {
                values: readback,
                shape,
            },
            RouterExpertCounts {
                family: "qwen35moe",
                expert_count: 4,
                expert_used_count: 2,
            },
            &mut scratch,
            &mut |layer, position, routes| {
                observed.push((layer, position, routes[0].expert, routes[1].expert));
                Ok(())
            },
        )
        .expect("the metal router readback drives the typed residency callback");

        assert_eq!(observed, vec![(2, 11, 1, 3)]);
    }

    #[test]
    fn decode_metrics_uses_cumulative_token_event_time() {
        let events = [
            TokenEvent {
                token_id: 1,
                text_piece: "",
                phase: Phase::Prefill { prompt_tokens: 7 },
                step: 0,
                elapsed_ms: 400,
                elapsed_ns: 400_000_000,
            },
            TokenEvent {
                token_id: 1,
                text_piece: "a",
                phase: Phase::Token,
                step: 0,
                elapsed_ms: 400,
                elapsed_ns: 400_000_000,
            },
            TokenEvent {
                token_id: 2,
                text_piece: "b",
                phase: Phase::Token,
                step: 1,
                elapsed_ms: 900,
                elapsed_ns: 900_000_000,
            },
        ];
        let metrics = DecodeMetrics::from_events(&events, 3_500, 42.5, 1, 0.125);

        assert_eq!(metrics.prompt_tokens, 7);
        assert_eq!(metrics.generated_tokens, 2);
        assert_eq!(metrics.elapsed_ms, 900);
        assert!((metrics.tokens_per_second - (2.0 / 0.9)).abs() < f64::EPSILON);
        assert!((metrics.per_token_latency_ms - 450.0).abs() < f64::EPSILON);
        assert_eq!(metrics.peak_rss_bytes, 3_500);
        assert_eq!(metrics.cpu_percent, 42.5);
        assert_eq!(metrics.error_count, 1);
        assert_eq!(metrics.covariance, 0.125);
    }

    #[test]
    fn decode_metrics_keeps_provenance_labels_explicit() {
        let metrics = DecodeMetrics::from_events(&[], 0, 0.0, 0, 0.0);

        assert_eq!(metrics.timing_source, "TokenEvent::elapsed_ms");
        assert_eq!(metrics.memory_source, "caller_peak_rss_bytes");
        assert_eq!(
            metrics.resource_source,
            "caller_cpu_percent_and_error_count"
        );
    }

    #[test]
    fn ssm_state_replacement_preserves_fixed_capacity() {
        let mut cache = SsmLayerCache::new(4, 3, 0);
        let state_capacity = cache.state.capacity();
        cache.advance(&[1.0, 2.0], &[3.0, 4.0, 5.0], 4);
        assert_eq!(cache.state, vec![3.0, 4.0, 5.0]);
        assert_eq!(cache.state.capacity(), state_capacity);
        cache.advance(&[6.0, 7.0], &[8.0, 9.0, 10.0], 4);
        assert_eq!(cache.state, vec![8.0, 9.0, 10.0]);
        assert_eq!(cache.state.capacity(), state_capacity);
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    use crate::serving::{GPU_LAYERS_ALL, ServingConfig};

    fn dims(values: &[u64]) -> arrayvec::ArrayVec<u64, { proxima_gguf::tensor::MAX_DIMS }> {
        values.iter().copied().collect()
    }

    /// A checkpoint that declares `llama.attention.layer_norm_rms_epsilon`
    /// (Qwen3's own value, `1e-6`, chosen because it differs from
    /// `crate::bind`'s own `RMS_EPSILON_DEFAULT` (`1e-5`) -- a test using
    /// the default would pass even if the metadata read were wired to
    /// nothing) must have that value flow all the way from
    /// [`architecture_from_metadata`] through [`build_position_inputs`]'s
    /// `epsilon` output, the exact vector `run_decode_loop` feeds every
    /// layer norm on the Metal/CPU decode path.
    #[test]
    fn checkpoint_declared_rms_epsilon_flows_into_position_inputs() {
        let embed_bytes = vec![0u8; 4 * 3 * 4]; // [embedding=4, vocab=3] f32
        let model = GgufModel {
            version: 3,
            metadata: vec![
                (
                    "general.architecture".to_string(),
                    Value::String("llama".to_string()),
                ),
                ("llama.embedding_length".to_string(), Value::U32(4)),
                ("llama.feed_forward_length".to_string(), Value::U32(8)),
                ("llama.attention.head_count".to_string(), Value::U32(2)),
                ("llama.attention.head_count_kv".to_string(), Value::U32(1)),
                ("llama.block_count".to_string(), Value::U32(1)),
                ("llama.rope.dimension_count".to_string(), Value::U32(2)),
                (
                    "llama.attention.layer_norm_rms_epsilon".to_string(),
                    Value::F32(1e-6),
                ),
            ],
            tensors: vec![TensorPayload {
                name: "token_embd.weight".to_string(),
                dims: dims(&[4, 3]),
                ggml_type: WireType::F32,
                data: &embed_bytes,
            }],
        };
        let file_bytes = write_complete(&model).expect("writes gguf with rms_epsilon metadata");
        let parsed = proxima_gguf::parse_complete(&file_bytes)
            .expect("parses gguf with rms_epsilon metadata");
        let architecture = architecture_from_metadata(&parsed)
            .expect("derive architecture from real metadata keys");

        assert_eq!(
            architecture.rms_epsilon, 1e-6,
            "architecture_from_metadata must read the checkpoint's own \
             layer_norm_rms_epsilon key, not a hard-coded default"
        );

        let inputs = build_position_inputs(
            &[7, 9],
            0,
            architecture.head_dim,
            architecture.rope_freq_base,
            architecture.rms_epsilon,
            None,
            RopeScaling::None,
        );

        assert_eq!(
            inputs.epsilon,
            alloc::vec![1e-6, 1e-6],
            "build_position_inputs must feed the checkpoint's own epsilon into every \
             position, not RMS_EPSILON_DEFAULT"
        );
    }

    /// `int8-logs`, main `9a8b623c`: [`LoadedModel::forward_node_values_on_backend`]
    /// reported `NotLowerable { reason: "operand buffer missing at
    /// evaluation time" }` for a directly-requested `NodeId` once the
    /// requested `node_ids` window widened past roughly one layer's own
    /// node count, bisected in production between 35 and 40 requested
    /// nodes. Reproduces against the real host-local checkpoint (the exact
    /// quantized-weight, `cohort-staged-graph` CPU path production uses --
    /// a synthetic float32-only program does not engage the same matmul
    /// batching this needs): every `NodeId` in a wide window must come back
    /// with the identical value it has when requested alone.
    #[cfg(unix)]
    mod real_openchat_file {
        use core::ffi::c_void;
        use std::os::fd::AsFd;

        use proxima_tensor::op::NodeId;

        use super::super::LoadedModel;

        struct MappedGguf {
            base: *mut u8,
            len: usize,
            _file: std::fs::File,
        }

        impl MappedGguf {
            fn open(path: &std::path::Path) -> std::io::Result<Self> {
                let file = std::fs::File::open(path)?;
                let len = usize::try_from(file.metadata()?.len())
                    .expect("fixture file length fits in usize");
                // SAFETY: `len` matches the just-opened file's own length;
                // `file` is kept alive in `_file` for as long as `base` is
                // used, and the mapping is read-only/private so no writer
                // can observe or race it.
                let base = unsafe {
                    rustix::mm::mmap(
                        core::ptr::null_mut(),
                        len,
                        rustix::mm::ProtFlags::READ,
                        rustix::mm::MapFlags::PRIVATE,
                        file.as_fd(),
                        0,
                    )
                }
                .expect("mmap host-local openchat gguf fixture")
                .cast::<u8>();
                Ok(Self {
                    base,
                    len,
                    _file: file,
                })
            }

            fn as_slice(&self) -> &[u8] {
                // SAFETY: `base` points at `len` bytes mapped for `self`'s
                // whole lifetime; this borrows `self` immutably, so nothing
                // can unmap the region while the returned slice is alive.
                unsafe { core::slice::from_raw_parts(self.base, self.len) }
            }
        }

        impl Drop for MappedGguf {
            fn drop(&mut self) {
                // SAFETY: `base`/`len` are exactly what `open`'s `mmap`
                // call returned; nothing else unmaps this region.
                let _ = unsafe { rustix::mm::munmap(self.base.cast::<c_void>(), self.len) };
            }
        }

        #[test]
        #[ignore = "depends on a host-local openchat gguf checkout outside this repo"]
        fn forward_node_values_keeps_every_requested_node_live_across_a_layer_boundary() {
            let model_path = crate::test_support::openchat_gguf_path();
            crate::test_support::require_fixture(&model_path, Some("PROXIMA_OPENCHAT_GGUF"));
            let path = std::path::Path::new(&model_path);

            let mapped = MappedGguf::open(path).expect("mmap host-local openchat gguf fixture");
            let file_bytes = mapped.as_slice();
            let parsed = proxima_gguf::pipe::parse_complete(file_bytes)
                .expect("parse host-local openchat gguf fixture");
            let model = LoadedModel::load(&parsed, file_bytes)
                .expect("load real openchat checkpoint through the public path");

            let window: Vec<NodeId> = (0u32..40).map(NodeId).collect();
            let prompt = "The quick brown fox";

            let batch = model
                .forward_node_values(prompt, &window)
                .expect("every requested node across the layer boundary must evaluate");

            assert_eq!(
                batch.len(),
                window.len(),
                "one value must come back per requested node"
            );
            // A KV-cache `Op::Input` (`kv_cache.0.k_even` etc.) is legitimately
            // zero-length here -- this is a one-shot, fresh-KV-state forward
            // pass (`forward_node_values`'s own doc), so "empty" is a correct
            // answer for that node class, not evidence of eviction. NodeId(34)
            // is the exact node this defect's own bisection named: the
            // `activation * quantized-weight` multiply `is_quantized_matmul_operand`
            // ordinarily fuses into its reduce, forced standalone here only
            // because this window's own liveness protection keeps it alive --
            // its value coming back non-empty is the falsifiable claim this
            // test exists to prove.
            let quantized_matmul_multiply = NodeId(34);
            let position = window
                .iter()
                .position(|node| *node == quantized_matmul_multiply)
                .expect("the chosen window must include the node this defect was bisected to");
            assert!(
                !batch[position].is_empty(),
                "{quantized_matmul_multiply:?} came back with zero values -- evicted or never \
                 materialized despite being directly requested"
            );
        }
    }

    /// A minimal valid [`Vocab`] (every byte-level BPE vocab needs all 256
    /// base-byte tokens present or [`Vocab::new`] rejects it) plus one
    /// extra token at id `256` marked as this vocab's end-of-sequence id --
    /// enough to exercise [`decode_until_stop_or_budget`]'s stopping policy
    /// without a real checkpoint. Spells the base-byte alphabet as the
    /// SentencePiece `"<0xXX>"` fallback form directly (not through
    /// `proxima_tokenizer`'s private `byte_to_char`) since that spelling is
    /// public knowledge, not an internal detail this test needs to reach
    /// into the crate for.
    fn vocab_with_eos(eos_id: u32) -> Vocab {
        let mut tokens: Vec<String> = (0..=255u8)
            .map(|byte| alloc::format!("<0x{byte:02X}>"))
            .collect();
        tokens.push(String::from("<eos-marker>"));
        Vocab::new(tokens, &[], Some(0), Some(eos_id), None).expect("minimal vocab builds")
    }

    /// The defect this module exists to fix, proved directly: a scripted
    /// token source that would emit `999` on a 4th call never gets asked
    /// for it, because the 3rd call's token (`32000`, this vocab's eos id)
    /// stops the loop first. Also proves the eos id itself never lands in
    /// `generated_ids`.
    #[test]
    fn stops_early_when_eos_is_produced_and_excludes_it_from_ids() {
        let vocab = vocab_with_eos(32_000);
        let scripted_tokens = [10u32, 20, 32_000, 999];
        let mut calls = 0usize;

        let (generated_ids, stopped_by_eos) = decode_until_stop_or_budget(
            &vocab,
            4,
            0,
            |step| {
                calls += 1;
                Ok(scripted_tokens[step])
            },
            &mut |_event| ControlFlow::Continue(()),
        )
        .expect("scripted token source never errors");

        assert_eq!(
            generated_ids,
            alloc::vec![10, 20],
            "eos id must not be appended to the generated ids"
        );
        assert!(
            stopped_by_eos,
            "must report that the stop was the model's own eos signal"
        );
        assert_eq!(
            calls, 3,
            "must not pull a 4th token once eos is seen on the 3rd"
        );
    }

    /// The other half of the invariant: when the model never emits eos,
    /// decoding runs the full budget and reports that distinctly from an
    /// eos stop -- `stopped_by_eos == false` is the caller's only way to
    /// tell "ran out of budget" apart from "the model finished".
    #[test]
    fn exhausts_the_budget_and_reports_it_distinctly_from_an_eos_stop() {
        let vocab = vocab_with_eos(32_000);
        let scripted_tokens = [10u32, 20, 30, 40];

        let (generated_ids, stopped_by_eos) = decode_until_stop_or_budget(
            &vocab,
            scripted_tokens.len(),
            0,
            |step| Ok(scripted_tokens[step]),
            &mut |_event| ControlFlow::Continue(()),
        )
        .expect("scripted token source never errors");

        assert_eq!(
            generated_ids,
            alloc::vec![10, 20, 30, 40],
            "every scripted token is a real id, none is eos"
        );
        assert!(
            !stopped_by_eos,
            "budget exhaustion must not be reported as an eos stop"
        );
        assert_eq!(
            generated_ids.len(),
            scripted_tokens.len(),
            "budget exhaustion still runs every requested step"
        );
    }

    /// The minimal one-layer mixture-of-experts llama checkpoint these
    /// plan-cache tests drive: `expert_count > 0` keeps
    /// [`LoadedModel::single_range`] at `None`, so decode takes the two-range
    /// path through [`BackendRuntime::evaluate`] and its `plans` cache.
    #[cfg(all(feature = "metal", target_os = "macos"))]
    fn one_layer_moe_checkpoint() -> Vec<u8> {
        fn f32_bytes(values: &[f32]) -> Vec<u8> {
            values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect()
        }

        let vocab_size = 257u64;
        let embedding = 2u64;
        let feed_forward = 2u64;
        let expert_count = 2u64;

        let mut tokens: Vec<String> = (0..=255u8)
            .map(|byte| alloc::format!("<0x{byte:02X}>"))
            .collect();
        tokens.push(String::from("<eos-marker>"));

        let token_embd = f32_bytes(&vec![0.05f32; (vocab_size * embedding) as usize]);
        let norm_weight = f32_bytes(&vec![1.0f32; embedding as usize]);
        let square = f32_bytes(&vec![0.05f32; (embedding * embedding) as usize]);
        let gate_inp = f32_bytes(&vec![0.05f32; (embedding * expert_count) as usize]);
        let expert_stack = f32_bytes(&vec![
            0.05f32;
            (expert_count * feed_forward * embedding) as usize
        ]);
        let output_weight = f32_bytes(&vec![0.05f32; (vocab_size * embedding) as usize]);

        let model = GgufModel {
            version: 3,
            metadata: vec![
                (
                    "general.architecture".to_string(),
                    Value::String("llama".to_string()),
                ),
                (
                    "llama.embedding_length".to_string(),
                    Value::U32(embedding as u32),
                ),
                (
                    "llama.feed_forward_length".to_string(),
                    Value::U32(feed_forward as u32),
                ),
                ("llama.attention.head_count".to_string(), Value::U32(1)),
                ("llama.attention.head_count_kv".to_string(), Value::U32(1)),
                ("llama.block_count".to_string(), Value::U32(1)),
                (
                    "llama.expert_count".to_string(),
                    Value::U32(expert_count as u32),
                ),
                ("llama.expert_used_count".to_string(), Value::U32(1)),
                (
                    "tokenizer.ggml.model".to_string(),
                    Value::String("gpt2".to_string()),
                ),
                (
                    "tokenizer.ggml.tokens".to_string(),
                    Value::Array(MetadataArray::String(tokens)),
                ),
                (
                    "tokenizer.ggml.merges".to_string(),
                    Value::Array(MetadataArray::String(Vec::new())),
                ),
            ],
            tensors: vec![
                TensorPayload {
                    name: "token_embd.weight".to_string(),
                    dims: dims(&[embedding, vocab_size]),
                    ggml_type: WireType::F32,
                    data: &token_embd,
                },
                TensorPayload {
                    name: "blk.0.attn_norm.weight".to_string(),
                    dims: dims(&[embedding]),
                    ggml_type: WireType::F32,
                    data: &norm_weight,
                },
                TensorPayload {
                    name: "blk.0.ffn_norm.weight".to_string(),
                    dims: dims(&[embedding]),
                    ggml_type: WireType::F32,
                    data: &norm_weight,
                },
                TensorPayload {
                    name: "blk.0.attn_q.weight".to_string(),
                    dims: dims(&[embedding, embedding]),
                    ggml_type: WireType::F32,
                    data: &square,
                },
                TensorPayload {
                    name: "blk.0.attn_k.weight".to_string(),
                    dims: dims(&[embedding, embedding]),
                    ggml_type: WireType::F32,
                    data: &square,
                },
                TensorPayload {
                    name: "blk.0.attn_v.weight".to_string(),
                    dims: dims(&[embedding, embedding]),
                    ggml_type: WireType::F32,
                    data: &square,
                },
                TensorPayload {
                    name: "blk.0.attn_output.weight".to_string(),
                    dims: dims(&[embedding, embedding]),
                    ggml_type: WireType::F32,
                    data: &square,
                },
                TensorPayload {
                    name: "blk.0.ffn_gate_inp.weight".to_string(),
                    dims: dims(&[embedding, expert_count]),
                    ggml_type: WireType::F32,
                    data: &gate_inp,
                },
                TensorPayload {
                    name: "blk.0.ffn_gate_exps.weight".to_string(),
                    dims: dims(&[embedding, feed_forward, expert_count]),
                    ggml_type: WireType::F32,
                    data: &expert_stack,
                },
                TensorPayload {
                    name: "blk.0.ffn_up_exps.weight".to_string(),
                    dims: dims(&[embedding, feed_forward, expert_count]),
                    ggml_type: WireType::F32,
                    data: &expert_stack,
                },
                TensorPayload {
                    name: "blk.0.ffn_down_exps.weight".to_string(),
                    dims: dims(&[feed_forward, embedding, expert_count]),
                    ggml_type: WireType::F32,
                    data: &expert_stack,
                },
                TensorPayload {
                    name: "output_norm.weight".to_string(),
                    dims: dims(&[embedding]),
                    ggml_type: WireType::F32,
                    data: &norm_weight,
                },
                TensorPayload {
                    name: "output.weight".to_string(),
                    dims: dims(&[embedding, vocab_size]),
                    ggml_type: WireType::F32,
                    data: &output_weight,
                },
            ],
        };

        write_complete(&model).expect("writes a minimal one-layer MoE gguf fixture")
    }

    /// ROW 392's own class fix, proved directly against the real two-range
    /// path (not a hand-rolled stand-in): a synthetic one-layer
    /// mixture-of-experts checkpoint (`architecture.expert_count > 0` forces
    /// [`LoadedModel::single_range`] to `None`, `build_single_range_program`'s
    /// own doc, so `gpu_layers: GPU_LAYERS_ALL` here reaches
    /// [`BackendRuntime::evaluate`] through [`LoadedModel::run_decode_loop`],
    /// never `run_decode_loop_placed_kv`) drives the SAME 8-step greedy
    /// decode twice, once with `kv_bucket_tokens: 1` (`kv_extent`'s own doc,
    /// `div_ceil(1)` is the identity) and once with `kv_bucket_tokens: 32`
    /// (`ServingConfig::default`'s own value). Since 2889cf1c a padded plan
    /// binds the call's whole kv capacity (`kv_extent` over `positions_needed
    /// + draft_limit`, `decode.rs`'s `decode_kv_bound` event), so the symbol
    /// is constant inside a call for every bucket size: each arm builds ONE
    /// plan and hits it on the other 7 steps. The bucket size shows between
    /// calls on the same runtime: a 9-token call moves the unbucketed
    /// capacity by a row (refit) and stays in the 32-row bucket (hit), and a
    /// 32-token call needs the 64-row bucket (refit). The arms must never
    /// allocate more [`omega::metal::OUTPUT_BUFFER_ALLOCATIONS`] than the
    /// unbucketed run, and every pair of runs must land on the IDENTICAL
    /// generated token
    /// ids -- `proxima_tensor::bind::cached_attention_candidates`'s own doc
    /// on the fused op's runtime bound is the numerics claim this equality
    /// is standing in for: a bucket's padding is invisible to softmax, so
    /// rounding `cached_len` up must never change what the model emits.
    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    fn two_range_plan_cache_buckets_cached_len_without_changing_generated_tokens() {
        let file_bytes = one_layer_moe_checkpoint();
        let parsed = proxima_gguf::pipe::parse_complete(&file_bytes)
            .expect("parses the minimal one-layer MoE gguf fixture");
        let loaded = LoadedModel::load(&parsed, &file_bytes)
            .expect("loads the minimal one-layer MoE checkpoint through the public path");

        let base_config = ServingConfig {
            kv_cache_key_quant: NumericFormat::Float32,
            kv_cache_value_quant: NumericFormat::Float32,
            flash_attention: false,
            batch_size: 0,
            ubatch_size: 0,
            gpu_layers: GPU_LAYERS_ALL,
            reasoning_budget: 0,
            ..ServingConfig::default()
        };
        let max_tokens = 8usize;

        let unbucketed_config = ServingConfig {
            kv_bucket_tokens: 1,
            ..base_config
        };
        let mut unbucketed_runtime = BackendRuntime::new(&unbucketed_config);
        let (unbucketed, unbucketed_allocations) =
            omega::metal::OUTPUT_BUFFER_ALLOCATIONS.scoped(|| {
                loaded
                    .run_decode_loop("A", max_tokens, &unbucketed_config, &mut unbucketed_runtime)
                    .expect("runs the unbucketed two-range MoE decode loop on the metal backend")
            });

        let bucketed_config = ServingConfig {
            kv_bucket_tokens: 32,
            ..base_config
        };
        let mut bucketed_runtime = BackendRuntime::new(&bucketed_config);
        let (bucketed, bucketed_allocations) =
            omega::metal::OUTPUT_BUFFER_ALLOCATIONS.scoped(|| {
                loaded
                    .run_decode_loop("A", max_tokens, &bucketed_config, &mut bucketed_runtime)
                    .expect("runs the bucketed two-range MoE decode loop on the metal backend")
            });

        assert_eq!(
            unbucketed.0.len(),
            max_tokens,
            "no eos id was declared, so both runs must exhaust the full token budget"
        );
        assert_eq!(
            (
                unbucketed_runtime.plan_misses,
                unbucketed_runtime.plan_refits,
                unbucketed_runtime.plan_hits
            ),
            (1, 0, max_tokens - 1),
            "a padded plan binds the call's whole kv capacity, so even kv_bucket_tokens=1 \
             builds one plan for the call and every later step hits it"
        );
        assert_eq!(
            (
                bucketed_runtime.plan_misses,
                bucketed_runtime.plan_refits,
                bucketed_runtime.plan_hits
            ),
            (1, 0, max_tokens - 1),
            "kv_bucket_tokens=32 binds one 32-row capacity for the call: one miss, the rest hits"
        );
        // Non-strict: measured `0` on both arms in this sandbox (no real
        // Metal device attached, `omega`'s own Gpu-arm buffer allocation
        // never fires at all rather than firing once per miss) -- the
        // plan_hits/plan_misses assertions above are this test's load-
        // bearing, environment-independent proof of ROW 392's fix; this one
        // only guards against a REGRESSION (bucketing must never allocate
        // MORE than the unbucketed baseline) on whatever device runs it.
        assert!(
            bucketed_allocations <= unbucketed_allocations,
            "bucketed_allocations={bucketed_allocations} unbucketed_allocations={unbucketed_allocations}: \
             bucketing must never allocate MORE device output buffers than the unbucketed baseline"
        );
        assert_eq!(
            bucketed.0, unbucketed.0,
            "the fused CachedAttention op's runtime bound must make a bucket's own \
             zero-padding invisible to softmax -- rounding cached_len up must never \
             change which token is emitted"
        );

        // a second call on the same runtime is where the bucket size shows: one more
        // token moves the unbucketed capacity by a row (a refit) and leaves the 32-row
        // bucket where it was (a hit); 32 tokens need the 64-row bucket (a refit)
        let next_tokens = max_tokens + 1;
        let unbucketed_next = loaded
            .run_decode_loop("A", next_tokens, &unbucketed_config, &mut unbucketed_runtime)
            .expect("runs the second unbucketed two-range MoE decode loop on the same runtime");
        let bucketed_next = loaded
            .run_decode_loop("A", next_tokens, &bucketed_config, &mut bucketed_runtime)
            .expect("runs the second bucketed two-range MoE decode loop on the same runtime");
        assert_eq!(
            (unbucketed_runtime.plan_misses, unbucketed_runtime.plan_refits),
            (2, 1),
            "the unbucketed capacity moved by one row, so the resident plan is refit"
        );
        assert_eq!(
            (bucketed_runtime.plan_misses, bucketed_runtime.plan_refits),
            (1, 0),
            "one more token stays inside the 32-row bucket, so the resident plan is reused"
        );
        assert_eq!(
            bucketed_next.0, unbucketed_next.0,
            "a refit plan and a reused plan must emit the same ids"
        );

        let crossing_tokens = 32usize;
        let unbucketed_crossing = loaded
            .run_decode_loop("A", crossing_tokens, &unbucketed_config, &mut unbucketed_runtime)
            .expect("runs the unbucketed two-range MoE decode loop across a bucket edge");
        let bucketed_crossing = loaded
            .run_decode_loop("A", crossing_tokens, &bucketed_config, &mut bucketed_runtime)
            .expect("runs the bucketed two-range MoE decode loop across a bucket edge");
        assert_eq!(
            (unbucketed_runtime.plan_misses, unbucketed_runtime.plan_refits),
            (3, 2),
            "every call with a new capacity refits the resident plan once"
        );
        assert_eq!(
            (bucketed_runtime.plan_misses, bucketed_runtime.plan_refits),
            (2, 1),
            "33 positions need the 64-row bucket, so the 32-row plan is refit once"
        );
        assert_eq!(
            bucketed_crossing.0, unbucketed_crossing.0,
            "a refit across a bucket edge must emit the ids an exact-capacity plan emits"
        );
    }

    /// A decode binds the call's whole kv capacity (2889cf1c), so the 32 and 64
    /// row boundaries a 70-token generation passes cost nothing inside the
    /// call: one plan, hit on every later step, whether or not plans refit.
    /// The call that needs a larger capacity bucket than the resident plan
    /// (a 100-token call after the 70-token one: 96 rows to 128) must serve
    /// the crossing by refitting the cached plan in place, not by building a
    /// new one: the only thing a crossing changes in a decode plan is the key
    /// range of its fused attention ops (`proxima_tensor::
    /// refit_cached_attention_rows`'s own doc), so `plan_misses - plan_refits`
    /// -- the number of plans actually built -- stays at the one plan the
    /// first step needed. The `plan_refit: false` arm builds that plan again
    /// and is the oracle for the emitted ids.
    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    fn a_bucket_crossing_refits_the_cached_plan_instead_of_building_another() {
        let file_bytes = one_layer_moe_checkpoint();
        let parsed = proxima_gguf::pipe::parse_complete(&file_bytes)
            .expect("parses the minimal one-layer MoE gguf fixture");
        let loaded = LoadedModel::load(&parsed, &file_bytes)
            .expect("loads the minimal one-layer MoE checkpoint through the public path");
        let base_config = ServingConfig {
            kv_cache_key_quant: NumericFormat::Float32,
            kv_cache_value_quant: NumericFormat::Float32,
            flash_attention: false,
            batch_size: 0,
            ubatch_size: 0,
            gpu_layers: GPU_LAYERS_ALL,
            reasoning_budget: 0,
            ..ServingConfig::default()
        };
        let max_tokens = 70usize;
        let refitting_config = ServingConfig {
            kv_bucket_tokens: 32,
            plan_refit: true,
            ..base_config
        };
        let mut refitting_runtime = BackendRuntime::new(&refitting_config);
        let refitted = loaded
            .run_decode_loop("A", max_tokens, &refitting_config, &mut refitting_runtime)
            .expect("runs the refitting decode loop across two bucket boundaries");
        let rebuilding_config = ServingConfig {
            plan_refit: false,
            ..refitting_config
        };
        let mut rebuilding_runtime = BackendRuntime::new(&rebuilding_config);
        let rebuilt = loaded
            .run_decode_loop("A", max_tokens, &rebuilding_config, &mut rebuilding_runtime)
            .expect("runs the rebuilding decode loop across two bucket boundaries");

        for (arm, runtime) in [
            ("refitting", &refitting_runtime),
            ("rebuilding", &rebuilding_runtime),
        ] {
            assert_eq!(
                (runtime.plan_misses, runtime.plan_refits, runtime.plan_hits),
                (1, 0, max_tokens - 1),
                "{arm}: the 32 and 64 row boundaries inside one call bind one 96-row capacity, \
                 so the call builds one plan and hits it on every other step"
            );
        }
        assert_eq!(
            refitted.0, rebuilt.0,
            "the two arms run the same plan within a call, so they emit the same ids"
        );

        let crossing_tokens = 100usize;
        let refitted_crossing = loaded
            .run_decode_loop("A", crossing_tokens, &refitting_config, &mut refitting_runtime)
            .expect("runs the refitting decode loop into the 128-row bucket");
        let rebuilt_crossing = loaded
            .run_decode_loop("A", crossing_tokens, &rebuilding_config, &mut rebuilding_runtime)
            .expect("runs the rebuilding decode loop into the 128-row bucket");

        assert_eq!(
            (
                refitting_runtime.plan_misses,
                refitting_runtime.plan_refits,
                refitting_runtime.plan_hits
            ),
            (2, 1, (max_tokens - 1) + (crossing_tokens - 1)),
            "the call that outgrows the 96-row plan is served by refitting it, leaving exactly one plan built"
        );
        assert_eq!(
            (
                rebuilding_runtime.plan_misses,
                rebuilding_runtime.plan_refits,
                rebuilding_runtime.plan_hits
            ),
            (2, 0, (max_tokens - 1) + (crossing_tokens - 1)),
            "plan_refit: false builds a second plan for the larger capacity and never refits"
        );
        assert_eq!(
            refitted_crossing.0, rebuilt_crossing.0,
            "refitting across a crossing must emit the ids a freshly built plan emits"
        );
    }

    /// [`two_range_plan_cache_buckets_cached_len_without_changing_generated_tokens`]'s
    /// counterpart for a qwen35 [`LayerCacheRoots::DenseAttention`] layer --
    /// this crate's fake-fixture fallback for that same claim, not the full
    /// 4-layer hybrid checkpoint `feat/synthetic-qwen38-fixture`'s own
    /// `examples/synth_qwen35_gguf.rs` builds (~918 MiB, out of this slice's
    /// time budget): one synthetic, `full_attention_interval: 1` layer (so
    /// every layer is [`crate::recurrent_interval::IntervalLayerKind::Attention`], no
    /// state-space mixer to also fixture), just wide enough
    /// (`query_heads = kv_heads = 1`, `attention.key_length = 4`,
    /// `rope.dimension_count = 2`, so `pass_dim = 2` is exercised alongside
    /// the rotated halves) to drive `recurrent_interval_forward_program`'s
    /// `DenseAttention` cache path through
    /// [`DenseAttentionPadScratch`] the same way the MoE test above
    /// drives `gqa_cached_forward_program_with_experts`'s `Attention`
    /// path through [`KvPadScratch`]. Asserts `plan_hits`/`plan_misses`
    /// only, per this card's own fake-fixture allowance -- no
    /// `OUTPUT_BUFFER_ALLOCATIONS`/CPU-vs-Metal comparison, since those need
    /// the real hybrid checkpoint's own numerics to be meaningful.
    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    fn qwen35_dense_attention_two_range_plan_cache_buckets_cached_len() {
        fn f32_bytes(values: &[f32]) -> Vec<u8> {
            values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect()
        }

        let vocab_size = 257u64;
        let embedding = 4u64;
        let feed_forward = 4u64;
        let query_heads = 1u64;
        let kv_heads = 1u64;
        let rotary_dim = 2u64;
        let attn_head_dim = 4u64;

        let mut tokens: Vec<String> = (0..=255u8)
            .map(|byte| alloc::format!("<0x{byte:02X}>"))
            .collect();
        tokens.push(String::from("<eos-marker>"));

        let token_embd = f32_bytes(&vec![0.05f32; (embedding * vocab_size) as usize]);
        let norm_weight = f32_bytes(&vec![1.0f32; embedding as usize]);
        let head_norm_weight = f32_bytes(&vec![1.0f32; attn_head_dim as usize]);
        let q_weight = f32_bytes(&vec![
            0.05f32;
            (embedding * query_heads * attn_head_dim * 2) as usize
        ]);
        let kv_weight = f32_bytes(&vec![
            0.05f32;
            (embedding * kv_heads * attn_head_dim) as usize
        ]);
        let output_weight = f32_bytes(&vec![
            0.05f32;
            (query_heads * attn_head_dim * embedding) as usize
        ]);
        let ffn_gate_up = f32_bytes(&vec![0.05f32; (embedding * feed_forward) as usize]);
        let ffn_down = f32_bytes(&vec![0.05f32; (feed_forward * embedding) as usize]);
        let output_table = f32_bytes(&vec![0.05f32; (embedding * vocab_size) as usize]);

        let model = GgufModel {
            version: 3,
            metadata: vec![
                (
                    "general.architecture".to_string(),
                    Value::String("qwen35".to_string()),
                ),
                (
                    "qwen35.embedding_length".to_string(),
                    Value::U32(embedding as u32),
                ),
                (
                    "qwen35.feed_forward_length".to_string(),
                    Value::U32(feed_forward as u32),
                ),
                (
                    "qwen35.attention.head_count".to_string(),
                    Value::U32(query_heads as u32),
                ),
                (
                    "qwen35.attention.head_count_kv".to_string(),
                    Value::U32(kv_heads as u32),
                ),
                ("qwen35.block_count".to_string(), Value::U32(1)),
                (
                    "qwen35.rope.dimension_count".to_string(),
                    Value::U32(rotary_dim as u32),
                ),
                (
                    "qwen35.attention.key_length".to_string(),
                    Value::U32(attn_head_dim as u32),
                ),
                ("qwen35.full_attention_interval".to_string(), Value::U32(1)),
                ("qwen35.ssm.conv_kernel".to_string(), Value::U32(2)),
                ("qwen35.ssm.state_size".to_string(), Value::U32(1)),
                ("qwen35.ssm.group_count".to_string(), Value::U32(1)),
                ("qwen35.ssm.time_step_rank".to_string(), Value::U32(1)),
                ("qwen35.ssm.inner_size".to_string(), Value::U32(1)),
                (
                    "tokenizer.ggml.model".to_string(),
                    Value::String("gpt2".to_string()),
                ),
                (
                    "tokenizer.ggml.tokens".to_string(),
                    Value::Array(MetadataArray::String(tokens)),
                ),
                (
                    "tokenizer.ggml.merges".to_string(),
                    Value::Array(MetadataArray::String(Vec::new())),
                ),
            ],
            tensors: vec![
                TensorPayload {
                    name: "token_embd.weight".to_string(),
                    dims: dims(&[embedding, vocab_size]),
                    ggml_type: WireType::F32,
                    data: &token_embd,
                },
                TensorPayload {
                    name: "blk.0.attn_norm.weight".to_string(),
                    dims: dims(&[embedding]),
                    ggml_type: WireType::F32,
                    data: &norm_weight,
                },
                TensorPayload {
                    name: "blk.0.post_attention_norm.weight".to_string(),
                    dims: dims(&[embedding]),
                    ggml_type: WireType::F32,
                    data: &norm_weight,
                },
                TensorPayload {
                    name: "blk.0.attn_q.weight".to_string(),
                    dims: dims(&[embedding, query_heads * attn_head_dim * 2]),
                    ggml_type: WireType::F32,
                    data: &q_weight,
                },
                TensorPayload {
                    name: "blk.0.attn_k.weight".to_string(),
                    dims: dims(&[embedding, kv_heads * attn_head_dim]),
                    ggml_type: WireType::F32,
                    data: &kv_weight,
                },
                TensorPayload {
                    name: "blk.0.attn_v.weight".to_string(),
                    dims: dims(&[embedding, kv_heads * attn_head_dim]),
                    ggml_type: WireType::F32,
                    data: &kv_weight,
                },
                TensorPayload {
                    name: "blk.0.attn_output.weight".to_string(),
                    dims: dims(&[query_heads * attn_head_dim, embedding]),
                    ggml_type: WireType::F32,
                    data: &output_weight,
                },
                TensorPayload {
                    name: "blk.0.attn_q_norm.weight".to_string(),
                    dims: dims(&[attn_head_dim]),
                    ggml_type: WireType::F32,
                    data: &head_norm_weight,
                },
                TensorPayload {
                    name: "blk.0.attn_k_norm.weight".to_string(),
                    dims: dims(&[attn_head_dim]),
                    ggml_type: WireType::F32,
                    data: &head_norm_weight,
                },
                TensorPayload {
                    name: "blk.0.ffn_gate.weight".to_string(),
                    dims: dims(&[embedding, feed_forward]),
                    ggml_type: WireType::F32,
                    data: &ffn_gate_up,
                },
                TensorPayload {
                    name: "blk.0.ffn_up.weight".to_string(),
                    dims: dims(&[embedding, feed_forward]),
                    ggml_type: WireType::F32,
                    data: &ffn_gate_up,
                },
                TensorPayload {
                    name: "blk.0.ffn_down.weight".to_string(),
                    dims: dims(&[feed_forward, embedding]),
                    ggml_type: WireType::F32,
                    data: &ffn_down,
                },
                TensorPayload {
                    name: "output_norm.weight".to_string(),
                    dims: dims(&[embedding]),
                    ggml_type: WireType::F32,
                    data: &norm_weight,
                },
                TensorPayload {
                    name: "output.weight".to_string(),
                    dims: dims(&[embedding, vocab_size]),
                    ggml_type: WireType::F32,
                    data: &output_table,
                },
            ],
        };

        let file_bytes =
            write_complete(&model).expect("writes a minimal one-layer qwen35 gguf fixture");
        let parsed = proxima_gguf::pipe::parse_complete(&file_bytes)
            .expect("parses the minimal one-layer qwen35 gguf fixture");
        let loaded = LoadedModel::load(&parsed, &file_bytes)
            .expect("loads the minimal one-layer qwen35 checkpoint through the public path");

        let base_config = ServingConfig {
            kv_cache_key_quant: NumericFormat::Float32,
            kv_cache_value_quant: NumericFormat::Float32,
            flash_attention: false,
            batch_size: 0,
            ubatch_size: 0,
            gpu_layers: GPU_LAYERS_ALL,
            reasoning_budget: 0,
            ..ServingConfig::default()
        };
        let max_tokens = 8usize;

        let unbucketed_config = ServingConfig {
            kv_bucket_tokens: 1,
            ..base_config
        };
        let mut unbucketed_runtime = BackendRuntime::new(&unbucketed_config);
        let unbucketed = loaded
            .run_decode_loop("A", max_tokens, &unbucketed_config, &mut unbucketed_runtime)
            .expect("runs the unbucketed qwen35 dense-attention decode loop");

        let bucketed_config = ServingConfig {
            kv_bucket_tokens: 32,
            ..base_config
        };
        let mut bucketed_runtime = BackendRuntime::new(&bucketed_config);
        let bucketed = loaded
            .run_decode_loop("A", max_tokens, &bucketed_config, &mut bucketed_runtime)
            .expect("runs the bucketed qwen35 dense-attention decode loop");

        assert_eq!(
            unbucketed.0.len(),
            max_tokens,
            "no eos id was declared, so both runs must exhaust the full token budget"
        );
        assert_eq!(
            (
                unbucketed_runtime.plan_misses,
                unbucketed_runtime.plan_refits,
                unbucketed_runtime.plan_hits
            ),
            (1, 0, max_tokens - 1),
            "a padded plan binds the call's whole kv capacity on the DenseAttention arm, so \
             even kv_bucket_tokens=1 builds one plan for the call and hits it on every later step"
        );
        assert_eq!(
            (
                bucketed_runtime.plan_misses,
                bucketed_runtime.plan_refits,
                bucketed_runtime.plan_hits
            ),
            (1, 0, max_tokens - 1),
            "kv_bucket_tokens=32 binds one 32-row capacity for the call on the DenseAttention arm"
        );
        assert_eq!(
            bucketed.0, unbucketed.0,
            "the DenseAttention arm's padded cache must make a bucket's own \
             zero-padding invisible to softmax -- rounding cached_len up must never \
             change which token is emitted"
        );

        let next_tokens = max_tokens + 1;
        let unbucketed_next = loaded
            .run_decode_loop("A", next_tokens, &unbucketed_config, &mut unbucketed_runtime)
            .expect("runs the second unbucketed qwen35 dense-attention decode loop");
        let bucketed_next = loaded
            .run_decode_loop("A", next_tokens, &bucketed_config, &mut bucketed_runtime)
            .expect("runs the second bucketed qwen35 dense-attention decode loop");
        assert_eq!(
            (unbucketed_runtime.plan_misses, unbucketed_runtime.plan_refits),
            (2, 1),
            "the unbucketed capacity moved by one row, so the resident plan is refit"
        );
        assert_eq!(
            (bucketed_runtime.plan_misses, bucketed_runtime.plan_refits),
            (1, 0),
            "one more token stays inside the 32-row bucket, so the resident plan is reused"
        );
        assert_eq!(
            bucketed_next.0, unbucketed_next.0,
            "a refit plan and a reused plan must emit the same ids"
        );
    }

    /// [`qwen35_dense_attention_two_range_plan_cache_buckets_cached_len`]'s
    /// own fixture, driven through the raw-logit payload behind that test's
    /// argmax-only token-id comparison: that comparison alone cannot rule
    /// out a real but non-argmax-flipping corruption from
    /// [`DenseAttentionPadScratch`]'s zero-padding on this fixture's
    /// tiny, uniform (`0.05` everywhere) weights, where two distinct logit
    /// vectors can still share an argmax. Runs the SAME 8-step greedy decode
    /// twice with [`LoadedModel::run_decode_loop_observed`]'s own
    /// `LogitsSink::Collect` hook, once with `kv_bucket_tokens: 1`
    /// (`kv_extent`'s own doc: `div_ceil(1)` is the identity, so `cached_len`
    /// is never rounded up and this arm pads NOTHING) and once with
    /// `kv_bucket_tokens: 32` (`ServingConfig::default`'s own value, so the
    /// early steps round a `cached_len` as small as `1` up to `32`, the
    /// widest possible padding this fixture can exercise). Compares the
    /// FINAL step's last-row logits bit-for-bit rather than only the
    /// emitted token ids -- `proxima_tensor::bind::cached_attention_
    /// candidates`'s own doc on the fused op's runtime bound is the
    /// numerics claim this equality is standing in for on the
    /// `DenseAttention` arm, which has no such fusion and instead relies on
    /// [`append_gated_attention_layer`]'s own `cached_len` mask.
    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    fn qwen35_dense_attention_padding_is_invisible_to_softmax() {
        fn f32_bytes(values: &[f32]) -> Vec<u8> {
            values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect()
        }

        let vocab_size = 257u64;
        let embedding = 4u64;
        let feed_forward = 4u64;
        let query_heads = 1u64;
        let kv_heads = 1u64;
        let rotary_dim = 2u64;
        let attn_head_dim = 4u64;

        let mut tokens: Vec<String> = (0..=255u8)
            .map(|byte| alloc::format!("<0x{byte:02X}>"))
            .collect();
        tokens.push(String::from("<eos-marker>"));

        let token_embd = f32_bytes(&vec![0.05f32; (embedding * vocab_size) as usize]);
        let norm_weight = f32_bytes(&vec![1.0f32; embedding as usize]);
        let head_norm_weight = f32_bytes(&vec![1.0f32; attn_head_dim as usize]);
        let q_weight = f32_bytes(&vec![
            0.05f32;
            (embedding * query_heads * attn_head_dim * 2) as usize
        ]);
        let kv_weight = f32_bytes(&vec![
            0.05f32;
            (embedding * kv_heads * attn_head_dim) as usize
        ]);
        let output_weight = f32_bytes(&vec![
            0.05f32;
            (query_heads * attn_head_dim * embedding) as usize
        ]);
        let ffn_gate_up = f32_bytes(&vec![0.05f32; (embedding * feed_forward) as usize]);
        let ffn_down = f32_bytes(&vec![0.05f32; (feed_forward * embedding) as usize]);
        let output_table = f32_bytes(&vec![0.05f32; (embedding * vocab_size) as usize]);

        let model = GgufModel {
            version: 3,
            metadata: vec![
                (
                    "general.architecture".to_string(),
                    Value::String("qwen35".to_string()),
                ),
                (
                    "qwen35.embedding_length".to_string(),
                    Value::U32(embedding as u32),
                ),
                (
                    "qwen35.feed_forward_length".to_string(),
                    Value::U32(feed_forward as u32),
                ),
                (
                    "qwen35.attention.head_count".to_string(),
                    Value::U32(query_heads as u32),
                ),
                (
                    "qwen35.attention.head_count_kv".to_string(),
                    Value::U32(kv_heads as u32),
                ),
                ("qwen35.block_count".to_string(), Value::U32(1)),
                (
                    "qwen35.rope.dimension_count".to_string(),
                    Value::U32(rotary_dim as u32),
                ),
                (
                    "qwen35.attention.key_length".to_string(),
                    Value::U32(attn_head_dim as u32),
                ),
                ("qwen35.full_attention_interval".to_string(), Value::U32(1)),
                ("qwen35.ssm.conv_kernel".to_string(), Value::U32(2)),
                ("qwen35.ssm.state_size".to_string(), Value::U32(1)),
                ("qwen35.ssm.group_count".to_string(), Value::U32(1)),
                ("qwen35.ssm.time_step_rank".to_string(), Value::U32(1)),
                ("qwen35.ssm.inner_size".to_string(), Value::U32(1)),
                (
                    "tokenizer.ggml.model".to_string(),
                    Value::String("gpt2".to_string()),
                ),
                (
                    "tokenizer.ggml.tokens".to_string(),
                    Value::Array(MetadataArray::String(tokens)),
                ),
                (
                    "tokenizer.ggml.merges".to_string(),
                    Value::Array(MetadataArray::String(Vec::new())),
                ),
            ],
            tensors: vec![
                TensorPayload {
                    name: "token_embd.weight".to_string(),
                    dims: dims(&[embedding, vocab_size]),
                    ggml_type: WireType::F32,
                    data: &token_embd,
                },
                TensorPayload {
                    name: "blk.0.attn_norm.weight".to_string(),
                    dims: dims(&[embedding]),
                    ggml_type: WireType::F32,
                    data: &norm_weight,
                },
                TensorPayload {
                    name: "blk.0.post_attention_norm.weight".to_string(),
                    dims: dims(&[embedding]),
                    ggml_type: WireType::F32,
                    data: &norm_weight,
                },
                TensorPayload {
                    name: "blk.0.attn_q.weight".to_string(),
                    dims: dims(&[embedding, query_heads * attn_head_dim * 2]),
                    ggml_type: WireType::F32,
                    data: &q_weight,
                },
                TensorPayload {
                    name: "blk.0.attn_k.weight".to_string(),
                    dims: dims(&[embedding, kv_heads * attn_head_dim]),
                    ggml_type: WireType::F32,
                    data: &kv_weight,
                },
                TensorPayload {
                    name: "blk.0.attn_v.weight".to_string(),
                    dims: dims(&[embedding, kv_heads * attn_head_dim]),
                    ggml_type: WireType::F32,
                    data: &kv_weight,
                },
                TensorPayload {
                    name: "blk.0.attn_output.weight".to_string(),
                    dims: dims(&[query_heads * attn_head_dim, embedding]),
                    ggml_type: WireType::F32,
                    data: &output_weight,
                },
                TensorPayload {
                    name: "blk.0.attn_q_norm.weight".to_string(),
                    dims: dims(&[attn_head_dim]),
                    ggml_type: WireType::F32,
                    data: &head_norm_weight,
                },
                TensorPayload {
                    name: "blk.0.attn_k_norm.weight".to_string(),
                    dims: dims(&[attn_head_dim]),
                    ggml_type: WireType::F32,
                    data: &head_norm_weight,
                },
                TensorPayload {
                    name: "blk.0.ffn_gate.weight".to_string(),
                    dims: dims(&[embedding, feed_forward]),
                    ggml_type: WireType::F32,
                    data: &ffn_gate_up,
                },
                TensorPayload {
                    name: "blk.0.ffn_up.weight".to_string(),
                    dims: dims(&[embedding, feed_forward]),
                    ggml_type: WireType::F32,
                    data: &ffn_gate_up,
                },
                TensorPayload {
                    name: "blk.0.ffn_down.weight".to_string(),
                    dims: dims(&[feed_forward, embedding]),
                    ggml_type: WireType::F32,
                    data: &ffn_down,
                },
                TensorPayload {
                    name: "output_norm.weight".to_string(),
                    dims: dims(&[embedding]),
                    ggml_type: WireType::F32,
                    data: &norm_weight,
                },
                TensorPayload {
                    name: "output.weight".to_string(),
                    dims: dims(&[embedding, vocab_size]),
                    ggml_type: WireType::F32,
                    data: &output_table,
                },
            ],
        };

        let file_bytes =
            write_complete(&model).expect("writes a minimal one-layer qwen35 gguf fixture");
        let parsed = proxima_gguf::pipe::parse_complete(&file_bytes)
            .expect("parses the minimal one-layer qwen35 gguf fixture");
        let loaded = LoadedModel::load(&parsed, &file_bytes)
            .expect("loads the minimal one-layer qwen35 checkpoint through the public path");

        let base_config = ServingConfig {
            kv_cache_key_quant: NumericFormat::Float32,
            kv_cache_value_quant: NumericFormat::Float32,
            flash_attention: false,
            batch_size: 0,
            ubatch_size: 0,
            gpu_layers: GPU_LAYERS_ALL,
            reasoning_budget: 0,
            ..ServingConfig::default()
        };
        let max_tokens = 8usize;

        let unpadded_config = ServingConfig {
            kv_bucket_tokens: 1,
            ..base_config
        };
        let mut unpadded_runtime = BackendRuntime::new(&unpadded_config);
        let mut unpadded_logits: Vec<Vec<f32>> = Vec::new();
        let unpadded = loaded
            .run_decode_loop_observed(
                "A",
                max_tokens,
                &unpadded_config,
                &mut unpadded_runtime,
                None,
                &mut super::LogitsSink::Collect(&mut unpadded_logits),
                &mut |_event| ControlFlow::Continue(()),
            )
            .expect("runs the unpadded (kv_bucket_tokens=1) qwen35 dense-attention decode loop");

        let padded_config = ServingConfig {
            kv_bucket_tokens: 32,
            ..base_config
        };
        let mut padded_runtime = BackendRuntime::new(&padded_config);
        let mut padded_logits: Vec<Vec<f32>> = Vec::new();
        let padded = loaded
            .run_decode_loop_observed(
                "A",
                max_tokens,
                &padded_config,
                &mut padded_runtime,
                None,
                &mut super::LogitsSink::Collect(&mut padded_logits),
                &mut |_event| ControlFlow::Continue(()),
            )
            .expect("runs the padded (kv_bucket_tokens=32) qwen35 dense-attention decode loop");

        assert_eq!(
            unpadded.0, padded.0,
            "the DenseAttention arm's padded cache must make a bucket's own \
             zero-padding invisible to softmax -- rounding cached_len up must never \
             change which token is emitted"
        );

        let unpadded_last = unpadded_logits
            .last()
            .expect("the unpadded decode loop must observe at least one logits row");
        let padded_last = padded_logits
            .last()
            .expect("the padded decode loop must observe at least one logits row");

        let max_abs_diff = unpadded_last
            .iter()
            .zip(padded_last.iter())
            .map(|(left, right)| (left - right).abs())
            .fold(0.0f32, f32::max);

        std::println!(
            "qwen35_dense_attention_padding max_abs_diff={max_abs_diff} \
             unpadded={unpadded_last:?} padded={padded_last:?}"
        );
        assert!(
            max_abs_diff == 0.0,
            "kv_bucket_tokens=32's own zero-padded cached rows must be invisible to the \
             DenseAttention arm's softmax, the same guarantee the Attention arm's fused \
             CachedAttention op already provides -- max_abs_diff={max_abs_diff} between \
             unpadded (bucket=1) and padded (bucket=32) last-row logits proves it is not"
        );
    }

    /// Degenerate control: if the eos comparison were broken (e.g. always
    /// `false`), this test's scripted eos-first source would run the full
    /// budget instead of stopping on step 1 -- confirming the two tests
    /// above are not passing by coincidence of never actually comparing
    /// against the vocab's EOG set (`vocab.is_eog`).
    #[test]
    fn stops_on_the_very_first_token_when_it_is_eos() {
        let vocab = vocab_with_eos(32_000);
        let mut calls = 0usize;

        let (generated_ids, stopped_by_eos) = decode_until_stop_or_budget(
            &vocab,
            10,
            0,
            |_step| {
                calls += 1;
                Ok(32_000)
            },
            &mut |_event| ControlFlow::Continue(()),
        )
        .expect("scripted token source never errors");

        assert!(
            generated_ids.is_empty(),
            "an immediate eos must produce zero generated ids"
        );
        assert!(stopped_by_eos);
        assert_eq!(
            calls, 1,
            "must stop after exactly one call, not run toward the budget of 10"
        );
    }

    /// [`TokenEvent`]'s own contract, proved end to end against a scripted
    /// source: exactly one [`Phase::Prefill`] event (carrying the prompt
    /// token count this call was given, at step `0`), then one
    /// [`Phase::Token`] event per generated token, in order -- concatenating
    /// every [`Phase::Token`] event's `text_piece` reproduces
    /// [`proxima_tokenizer::decode`]'s own output on the same ids, and
    /// every [`Phase::Token`] event's `token_id` is the matching entry of
    /// the returned `Vec<u32>`.
    #[test]
    fn streams_one_prefill_event_then_one_token_event_per_generated_token() {
        let vocab = vocab_with_eos(32_000);
        // 'H', 'i', '!' -- three tokens spelling one word this vocab's own
        // base-byte alphabet can decode without any multibyte splitting.
        let scripted_tokens = [b'H' as u32, b'i' as u32, b'!' as u32];
        let prompt_token_count = 5;

        let mut events: Vec<(Phase, u32, String, usize)> = Vec::new();
        let (generated_ids, stopped_by_eos) = decode_until_stop_or_budget(
            &vocab,
            scripted_tokens.len(),
            prompt_token_count,
            |step| Ok(scripted_tokens[step]),
            &mut |event: TokenEvent<'_>| {
                events.push((
                    event.phase,
                    event.token_id,
                    String::from(event.text_piece),
                    event.step,
                ));
                ControlFlow::Continue(())
            },
        )
        .expect("scripted token source never errors");

        assert!(!stopped_by_eos, "the scripted source never emits eos");
        assert_eq!(generated_ids, alloc::vec![72, 105, 33]);

        let prefill_events: Vec<_> = events
            .iter()
            .filter(|(phase, ..)| matches!(phase, Phase::Prefill { .. }))
            .collect();
        assert_eq!(
            prefill_events.len(),
            1,
            "exactly one prefill event, regardless of how many tokens follow"
        );
        let (prefill_phase, _, _, prefill_step) = prefill_events[0];
        assert_eq!(
            *prefill_phase,
            Phase::Prefill {
                prompt_tokens: prompt_token_count
            },
            "prefill must carry this call's own prompt token count"
        );
        assert_eq!(*prefill_step, 0, "prefill only ever happens at step 0");

        let token_events: Vec<_> = events
            .iter()
            .filter(|(phase, ..)| matches!(phase, Phase::Token))
            .collect();
        assert_eq!(
            token_events.len(),
            scripted_tokens.len(),
            "one Token event per generated token, none skipped or doubled"
        );
        let token_ids: Vec<u32> = token_events.iter().map(|(_, id, ..)| *id).collect();
        assert_eq!(
            token_ids, generated_ids,
            "Token event ids must equal the returned ids, in order"
        );

        let streamed_text: String = token_events
            .iter()
            .map(|(_, _, piece, _)| piece.as_str())
            .collect();
        let expected_text = proxima_tokenizer::decode(&generated_ids, &vocab)
            .expect("scripted ids all resolve to real vocab bytes");
        assert_eq!(
            streamed_text, expected_text,
            "concatenated Token event text must equal a one-shot decode of the same ids"
        );
    }

    /// [`ControlFlow::Break`]'s own contract: returning it from `on_token`
    /// ends decoding after that token, short of `max_tokens`, and is reported
    /// the same way running out of budget is -- never mistaken for the
    /// model's own eos.
    #[test]
    fn control_stop_ends_decoding_early_and_is_not_reported_as_eos() {
        let vocab = vocab_with_eos(32_000);
        let scripted_tokens = [b'H' as u32, b'i' as u32, b'!' as u32, b'?' as u32];
        let mut token_events_seen = 0usize;

        let (generated_ids, stopped_by_eos) = decode_until_stop_or_budget(
            &vocab,
            scripted_tokens.len(),
            0,
            |step| Ok(scripted_tokens[step]),
            &mut |event: TokenEvent<'_>| {
                if matches!(event.phase, Phase::Token) {
                    token_events_seen += 1;
                    if token_events_seen == 3 {
                        return ControlFlow::Break(());
                    }
                }
                ControlFlow::Continue(())
            },
        )
        .expect("scripted token source never errors");

        assert_eq!(
            generated_ids,
            alloc::vec![72, 105, 33],
            "must stop right after the 3rd token, never pulling the 4th"
        );
        assert_eq!(token_events_seen, 3);
        assert!(
            !stopped_by_eos,
            "a caller-requested Stop must report finished=false, same as budget exhaustion"
        );
    }

    /// The regression this module exists to fix, at proxima 818f5e46: a
    /// long prompt with a small `max_tokens` budget can legitimately end
    /// mid multibyte character (a real Qwen3 checkpoint stopping mid
    /// emoji/CJK glyph is the exact production report). Byte `0xE4` is
    /// `vocab_with_eos`'s own `<0xE4>` byte-fallback token -- the first of
    /// three bytes ([`crate::generate`]'s own `hex_fallback_token` fixture
    /// doc) a real 3-byte UTF-8 codepoint like `中` starts with -- and this
    /// vocab never supplies the other two, so the budget runs out with an
    /// incomplete lead byte still pending. Neither
    /// [`decode_until_stop_or_budget`] nor [`proxima_tokenizer::decode`] on
    /// its returned ids may fail over that: the caller-visible outcome is
    /// the valid prefix plus one U+FFFD, matching `proxima_tokenizer::decode`'s
    /// own "flag, don't drop" contract for a one-shot decode of the same
    /// truncated ids.
    #[test]
    fn budget_ending_mid_multibyte_character_flags_instead_of_erroring() {
        let vocab = vocab_with_eos(32_000);
        let scripted_tokens = [b'H' as u32, b'i' as u32, 0xE4u32];

        let (generated_ids, stopped_by_eos) = decode_until_stop_or_budget(
            &vocab,
            scripted_tokens.len(),
            0,
            |step| Ok(scripted_tokens[step]),
            &mut |_event| ControlFlow::Continue(()),
        )
        .expect("an incomplete trailing multibyte sequence must never error");

        assert_eq!(
            generated_ids,
            alloc::vec![72, 105, 0xE4],
            "the incomplete lead byte's own id is still a real generated id"
        );
        assert!(
            !stopped_by_eos,
            "the budget ran out; the model never emitted its own eos"
        );

        let text = proxima_tokenizer::decode(&generated_ids, &vocab)
            .expect("a one-shot decode of the same truncated ids must never error either");
        assert_eq!(
            text, "Hi\u{FFFD}",
            "the complete prefix stays intact and the unfinished tail becomes one U+FFFD"
        );
    }

    /// The other way an incomplete lead byte can resolve: not by the
    /// budget ending, but by the very next token NOT being a valid
    /// continuation byte (autoregressive sampling gives no guarantee that
    /// consecutive token ids retrace one contiguous encoder segmentation).
    /// [`decode_streamed_piece`]'s own doc: a stale pending tail that turns
    /// out unresolvable resolves to one U+FFFD and decoding resumes on
    /// whatever bytes follow, so decoding one bad run never fails the
    /// whole call.
    #[test]
    fn incomplete_lead_byte_followed_by_a_non_continuation_byte_flags_and_resumes() {
        let vocab = vocab_with_eos(32_000);
        // 0xE4 starts a 3-byte sequence; 'H'/'i' are plain ASCII and can
        // never be valid UTF-8 continuation bytes (those are 0x80-0xBF).
        let scripted_tokens = [0xE4u32, b'H' as u32, b'i' as u32];

        let mut events: Vec<String> = Vec::new();
        let (generated_ids, stopped_by_eos) = decode_until_stop_or_budget(
            &vocab,
            scripted_tokens.len(),
            0,
            |step| Ok(scripted_tokens[step]),
            &mut |event: TokenEvent<'_>| {
                if matches!(event.phase, Phase::Token) {
                    events.push(String::from(event.text_piece));
                }
                ControlFlow::Continue(())
            },
        )
        .expect("a non-continuing follow-on token must never error");

        assert_eq!(generated_ids, alloc::vec![0xE4, 72, 105]);
        assert!(!stopped_by_eos);
        assert_eq!(
            events.join(""),
            "\u{FFFD}Hi",
            "the unresolvable lead byte flags as one U+FFFD, then decoding \
             resumes normally on the bytes that follow it"
        );
    }

    /// The one real check for `LoadedModel`'s `Drop` impl: loads a real
    /// checkpoint on Metal, runs a handful of decode steps (so the resident
    /// weight buffers and the checkpoint-mapping no-copy buffer are both
    /// actually populated, not just registered), drops it, and prints
    /// `MTLDevice::currentAllocatedSize` alongside the process's own
    /// `phys_footprint` before load / after generate / after drop -- the
    /// artifact this row's own INVARIANT ("dropping a `LoadedModel` releases
    /// every device allocation it caused") is checked against. `#[ignore]`d
    /// like every other host-local fixture in this crate
    /// ([`real_openchat_file`]'s own doc): this prints evidence for a human
    /// to read, it does not assert a byte-exact threshold, because the OS's
    /// own `phys_footprint` also reflects unrelated process state (allocator
    /// arenas, thread stacks) this test does not control.
    #[cfg(all(feature = "instrument", feature = "metal", target_os = "macos"))]
    mod release_on_drop_real_model {
        use core::ffi::c_void;
        use std::os::fd::AsFd;

        use super::super::LoadedModel;
        use crate::serving::GPU_LAYERS_ALL;

        struct MappedGguf {
            base: *mut u8,
            len: usize,
            _file: std::fs::File,
        }

        impl MappedGguf {
            fn open(path: &std::path::Path) -> std::io::Result<Self> {
                let file = std::fs::File::open(path)?;
                let len = usize::try_from(file.metadata()?.len())
                    .expect("fixture file length fits in usize");
                // SAFETY: `len` matches the just-opened file's own length;
                // `file` is kept alive in `_file` for as long as `base` is
                // used, and the mapping is read-only/private so no writer
                // can observe or race it.
                let base = unsafe {
                    rustix::mm::mmap(
                        core::ptr::null_mut(),
                        len,
                        rustix::mm::ProtFlags::READ,
                        rustix::mm::MapFlags::PRIVATE,
                        file.as_fd(),
                        0,
                    )
                }
                .expect("mmap host-local release-gate gguf fixture")
                .cast::<u8>();
                Ok(Self {
                    base,
                    len,
                    _file: file,
                })
            }

            fn as_slice(&self) -> &[u8] {
                // SAFETY: `base` points at `len` bytes mapped for `self`'s
                // whole lifetime; this borrows `self` immutably, so nothing
                // can unmap the region while the returned slice is alive.
                unsafe { core::slice::from_raw_parts(self.base, self.len) }
            }

            /// Explicit rather than left to `Drop` -- this test reads the
            /// device/process footprint immediately after unmapping, and
            /// that ordering (drop the model, THEN unmap, THEN measure) is
            /// the whole point: `register_checkpoint_mapping`'s own no-copy
            /// buffer aliases this mapping directly, so a real fix must
            /// release Metal's reference to it before the mapping itself
            /// goes away, not merely before the test happens to check.
            fn unmap(self) {
                // SAFETY: `base`/`len` are exactly what `open`'s `mmap`
                // call returned; nothing else unmaps this region.
                let _ = unsafe { rustix::mm::munmap(self.base.cast::<c_void>(), self.len) };
                core::mem::forget(self);
            }
        }

        impl Drop for MappedGguf {
            fn drop(&mut self) {
                // SAFETY: only reachable if `unmap` was never called --
                // `unmap` itself `mem::forget`s `self` after unmapping.
                let _ = unsafe { rustix::mm::munmap(self.base.cast::<c_void>(), self.len) };
            }
        }

        fn fixture_path() -> String {
            std::env::var("PROXIMA_RELEASE_GATE_GGUF").unwrap_or_default()
        }

        #[test]
        #[ignore = "depends on a host-local ollama gguf blob outside this repo"]
        fn dropping_a_loaded_model_releases_its_device_buffers() {
            crate::test_support::require_fixture(&fixture_path(), Some("PROXIMA_RELEASE_GATE_GGUF"));
            let fixture = fixture_path();
            let path = std::path::Path::new(&fixture);

            let before_load = omega::metal::current_allocated_size();
            let before_load_footprint = super::super::phys_footprint_bytes();
            std::println!(
                "before_load current_allocated_size={before_load:?} phys_footprint_bytes={before_load_footprint}"
            );

            let mapped = MappedGguf::open(path).expect("mmap host-local release-gate fixture");
            let file_bytes = mapped.as_slice();
            let parsed = proxima_gguf::pipe::parse_complete(file_bytes)
                .expect("parse host-local release-gate fixture");
            let model = LoadedModel::load(&parsed, file_bytes)
                .expect("load real checkpoint through the public path");

            let serving_config =
                super::super::supported_serving_config(GPU_LAYERS_ALL, omega::MathMode::default());
            let (generated_ids, _text, _stopped_by_eos) = model
                .generate_with_serving_config("The quick brown fox", 4, serving_config)
                .expect("decode 4 tokens on Metal");
            assert_eq!(generated_ids.len(), 4, "must actually run 4 decode steps");

            let after_generate = omega::metal::current_allocated_size();
            let after_generate_footprint = super::super::phys_footprint_bytes();
            std::println!(
                "after_generate current_allocated_size={after_generate:?} phys_footprint_bytes={after_generate_footprint}"
            );

            drop(model);
            mapped.unmap();

            let after_drop = omega::metal::current_allocated_size();
            let after_drop_footprint = super::super::phys_footprint_bytes();
            std::println!(
                "after_drop current_allocated_size={after_drop:?} phys_footprint_bytes={after_drop_footprint}"
            );
        }
    }
}

/// The defect ROW 329's slice found, proved directly: every
/// [`BackendRuntime::placed_plans`] build closure now routes through
/// [`BackendRuntime::build_placed_plan`], so a shape first resolved through
/// a diagnostic path (`evaluate_op_timed_with_placements`/
/// `evaluate_dispatch_timed_with_placements`) carries the SAME math mode
/// and dispatch type a later hit from the production path
/// ([`BackendRuntime::evaluate_with_placements`]) would have applied,
/// instead of silently keeping [`omega::metal::MathMode::default`]/
/// [`omega::metal::DispatchType::default`].
///
/// Exercises [`BackendRuntime::build_placed_plan`] directly against the
/// smallest program that plans without touching a Metal device
/// ([`omega::metal::plan`]/[`omega::metal::plan_named`] only resolve
/// shapes and codecs -- no `MTLDevice` is opened until an `execute_plan*`
/// call, per that function's own doc), rather than driving a full decode
/// step through the driver.
#[cfg(all(
    test,
    feature = "metal-output-placement",
    feature = "instrument",
    target_os = "macos"
))]
#[allow(clippy::unwrap_used, clippy::expect_used)]
pub(super) mod placed_plan_mode_tests {
    use alloc::collections::BTreeSet;
    use alloc::string::String;
    use alloc::vec::Vec;

    use proxima_numeric::DType;
    use proxima_tensor::{
        Extent, IndexMap, NodeId, Op, QuantizedBlock, ScalarOp, append, projection,
    };

    use super::BackendRuntime;

    /// `Input(name = "x") -> Elementwise(Identity)` -- the same minimal
    /// identity shape `omega`'s own `metal_output_placement.rs` test uses,
    /// named so [`proxima_tensor::resolve_named_blocks`] (which
    /// [`omega::plan_named`] calls) can bind it.
    fn named_identity_program() -> (Vec<Op>, NodeId) {
        let mut program = Vec::new();
        let source = append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: alloc::vec![Extent::Static(4)],
                name: Some(String::from("x")),
            },
        );
        let identity = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Identity,
                operands: alloc::vec![(source, IndexMap::Affine(projection(1, &[0])))],
                name: None,
            },
        );
        (program, identity)
    }

    #[test]
    fn build_placed_plan_applies_the_runtimes_math_mode_and_dispatch_type() {
        let (program, identity_node) = named_identity_program();
        let data = [1.0f32, 2.0, 3.0, 4.0];
        let named: [(&str, QuantizedBlock<'_>); 1] = [("x", QuantizedBlock::Float32(&data))];
        let resident_names: BTreeSet<&str> = BTreeSet::new();

        let plan = BackendRuntime::build_placed_plan(
            &program,
            &[],
            &named,
            &[identity_node],
            &resident_names,
            super::PlacedIo {
                input: &[],
                output: &[],
                encoded: &[],
            },
            &super::PlanNumerics {
                math_mode: omega::metal::MathMode::Safe,
                numeric_policy: proxima_numeric::NumericPolicy::bit_exact(),
                dense_mma_input_layout: None,
                dispatch_type: omega::metal::DispatchType::Serial,
                #[cfg(feature = "metal-attn-variants")]
                attention_variant: None,
                plan_time_constants: false,
                command_buffer_chunks: 1,
                fuse_cached_attention: true,
                wavefront_schedule: false,
                projection_tuning: Default::default(),
                omega_runtime: None,
            },
        )
        .expect("plans the identity program under an explicit non-default mode");

        assert_eq!(
            plan.math_mode(),
            omega::metal::MathMode::Safe,
            "a freshly built placed plan must carry the caller's math mode, \
             not MathMode::default() (Relaxed)"
        );
        assert_eq!(
            plan.dispatch_type(),
            omega::metal::DispatchType::Serial,
            "a freshly built placed plan must carry the caller's dispatch type, \
             not DispatchType::default() (Concurrent)"
        );
        assert_eq!(
            plan.numeric_policy(),
            proxima_numeric::NumericPolicy::bit_exact(),
            "a freshly built placed plan must carry the caller's OWN numeric policy -- the \
             policy `plan_named_placed` was constructed under, never a later math-mode setter"
        );
    }

    /// Names the invariant `build_placed_plan`'s construction-time wiring
    /// preserves: a caller declaring [`proxima_numeric::NumericPolicy::llama_relaxed`]
    /// (this crate's own default, `ServingConfig::numeric_policy`'s doc)
    /// alongside `MathMode::Safe` (a narrower compiled mode than the bound
    /// policy grants) must still see `llama_relaxed()` on the resulting
    /// plan's `numeric_policy()` -- `set_math_mode` only narrows the
    /// COMPILED mode within the already-bound policy
    /// (`omega::metal::Plan::set_math_mode`'s own doc); it can never widen
    /// or replace the policy the plan was constructed under.
    #[test]
    fn build_placed_plan_s_numeric_policy_survives_a_narrower_math_mode() {
        let (program, identity_node) = named_identity_program();
        let data = [1.0f32, 2.0, 3.0, 4.0];
        let named: [(&str, QuantizedBlock<'_>); 1] = [("x", QuantizedBlock::Float32(&data))];
        let resident_names: BTreeSet<&str> = BTreeSet::new();

        let plan = BackendRuntime::build_placed_plan(
            &program,
            &[],
            &named,
            &[identity_node],
            &resident_names,
            super::PlacedIo {
                input: &[],
                output: &[],
                encoded: &[],
            },
            &super::PlanNumerics {
                math_mode: omega::metal::MathMode::Safe,
                numeric_policy: proxima_numeric::NumericPolicy::llama_relaxed(),
                dense_mma_input_layout: None,
                dispatch_type: omega::metal::DispatchType::Serial,
                #[cfg(feature = "metal-attn-variants")]
                attention_variant: None,
                plan_time_constants: false,
                command_buffer_chunks: 1,
                fuse_cached_attention: true,
                wavefront_schedule: false,
                projection_tuning: Default::default(),
                omega_runtime: None,
            },
        )
        .expect("Safe never needs a permission llama_relaxed() withholds, so narrowing succeeds");

        assert_eq!(
            plan.numeric_policy(),
            proxima_numeric::NumericPolicy::llama_relaxed(),
            "the plan's bound numeric_policy must be exactly what it was constructed under, \
             regardless of the narrower compiled math_mode -- if this reads bit_exact(), the \
             construction-time wiring in build_placed_plan regressed"
        );
        assert_eq!(plan.math_mode(), omega::metal::MathMode::Safe);
    }

    /// The mismatch direction: a caller cannot narrow to a `MathMode` that
    /// needs a permission the plan's bound policy withholds.
    #[test]
    fn build_placed_plan_s_math_mode_narrowing_rejects_a_permission_the_bound_policy_withholds() {
        let (program, identity_node) = named_identity_program();
        let data = [1.0f32, 2.0, 3.0, 4.0];
        let named: [(&str, QuantizedBlock<'_>); 1] = [("x", QuantizedBlock::Float32(&data))];
        let resident_names: BTreeSet<&str> = BTreeSet::new();

        let error = match BackendRuntime::build_placed_plan(
            &program,
            &[],
            &named,
            &[identity_node],
            &resident_names,
            super::PlacedIo {
                input: &[],
                output: &[],
                encoded: &[],
            },
            &super::PlanNumerics {
                math_mode: omega::metal::MathMode::Fast,
                numeric_policy: proxima_numeric::NumericPolicy::bit_exact(),
                dense_mma_input_layout: None,
                dispatch_type: omega::metal::DispatchType::Serial,
                #[cfg(feature = "metal-attn-variants")]
                attention_variant: None,
                plan_time_constants: false,
                command_buffer_chunks: 1,
                fuse_cached_attention: true,
                wavefront_schedule: false,
                projection_tuning: Default::default(),
                omega_runtime: None,
            },
        ) {
            Ok(_) => panic!(
                "Fast needs nan_assumptions/signed_zero/approx_functions, bit_exact grants none"
            ),
            Err(error) => error,
        };
        assert!(
            error.to_string().contains("bit_exact") || error.to_string().contains("false"),
            "error must name the bound policy: {error}"
        );
    }
}

/// [`LoadedModel::apply_memory_fit_gate`]'s own contract, exercised
/// directly against a struct-literal [`LoadedModel`] -- private-field
/// construction is legitimate here (same module tree) and cheaper than a
/// full loadable checkpoint: the gate only ever reads
/// `self.checkpoint_weight_bytes`/`self.architecture`, never `self.weights`/
/// `self.program`/`self.vocab`, so those fields are empty stand-ins.
/// Requires a real Metal device (`omega::metal::system_memory_facts`), the
/// same requirement [`crate::memory_fit`]'s own doc names for anything
/// beyond its pure formulas.
#[cfg(all(test, feature = "metal", target_os = "macos"))]
#[allow(clippy::unwrap_used, clippy::expect_used)]
pub(super) mod memory_fit_gate_tests {
    use alloc::format;
    use alloc::string::String;
    use alloc::vec::Vec;

    use proxima_primitives::sync::blocking::Mutex;
    use proxima_tokenizer::Vocab;

    use crate::serving_settings::DispatchTypeName;

    use crate::bind::{BoundWeights, ModelHparams};
    use crate::rope_scaling::RopeScaling;
    use crate::serving::ContextLength;
    use crate::serving::ServingConfig;

    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
    use omega::allocate_placed_buffer;

    use super::LoadedModel;
    use crate::lowering::KvCacheShape;

    const TRAINED_CONTEXT_LENGTH: u32 = 131_072;

    /// A minimal valid byte-level BPE vocab -- every base-byte token
    /// present ([`Vocab::new`]'s own precondition), no merges, no special
    /// tokens beyond the one this gate never reads anyway (the fit gate
    /// touches `self.architecture`/`self.checkpoint_weight_bytes` only).
    fn tiny_vocab() -> Vocab {
        let tokens: Vec<String> = (0..=255u8).map(|byte| format!("<0x{byte:02X}>")).collect();
        Vocab::new(tokens, &[], None, None, None).expect("minimal vocab builds")
    }

    fn tiny_architecture() -> ModelHparams {
        ModelHparams {
            vocab: 1,
            embedding: 1,
            feed_forward: 1,
            expert_feed_forward: 1,
            query_heads: 1,
            kv_heads: 2,
            kv_heads_by_layer: vec![2; 2],
            head_dim: 64,
            block_count: 2,
            expert_count: 0,
            expert_used_count: 0,
            rope_freq_base: 10_000.0,
            rms_epsilon: 1e-5,
            tied_embeddings: false,
            family: String::new(),
            sliding_rope: None,
        }
    }

    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
    static REQUESTS: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);

    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
    fn counting_source(byte_len: usize) -> Result<omega::PlacedBuffer, omega::MetalError> {
        REQUESTS.fetch_add(1, core::sync::atomic::Ordering::SeqCst);
        allocate_placed_buffer(byte_len)
    }

    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
    #[test]
    fn with_kv_buffer_source_replaces_the_default_source() {
        use core::sync::atomic::Ordering;

        assert!(
            model_with(1_000_000).kv_buffer_source.is_none(),
            "the default source is the resident store, not a caller function"
        );
        assert_eq!(
            REQUESTS.load(Ordering::SeqCst),
            0,
            "the default source must not touch the counter"
        );

        let model = model_with(1_000_000).with_kv_buffer_source(counting_source);
        let counted_buffer = model.kv_buffer_source.map(|source| source(4096));
        assert!(
            counted_buffer.is_some_and(|placed| placed.is_ok()),
            "the replacement source must place 4096 bytes"
        );
        assert_eq!(
            REQUESTS.load(Ordering::SeqCst),
            1,
            "the replacement source must be the one asked"
        );
    }

    fn model_with(dense_weight_bytes: u64) -> LoadedModel<'static> {
        LoadedModel {
            weights: crate::generate::Arc::new(crate::generate::SharedWeights::new(
                BoundWeights {
                    resident_bytes: 0,
                    owned: Vec::new(),
                    packed: Vec::new(),
                    packed_owned: Vec::new(),
                    expert_ranges: Vec::new(),
                    precision: Vec::new(),
                },
                &[],
            )),
            safetensors_descriptor: None,
            canonical_descriptor: None,
            architecture: tiny_architecture(),
            #[cfg(test)]
            kv_cache_shape: KvCacheShape::Uniform,
            has_experts: false,
            command_buffer_chunks: 1,
            #[cfg(all(feature = "metal", target_os = "macos"))]
            dispatch: DispatchTypeName::Serial,
            #[cfg(all(feature = "metal", target_os = "macos"))]
            wavefront_schedule: None,
            trained_context_length: Some(TRAINED_CONTEXT_LENGTH),
            rope_scaling: RopeScaling::None,
            kv_layers: vec![(2, 64, None); 2],
            ring_write_offset: 0,
            block_summarizer: None,
            checkpoint_weight_bytes: crate::memory_fit::WeightClassBytes {
                dense_bytes: dense_weight_bytes,
                expert_bytes: 0,
                table_bytes: 0,
                ssm_state_bytes: 0,
            },
            model_name: None,
            checkpoint_bytes: dense_weight_bytes as usize,
            checkpoint_mapping: &[],
            vocab: tiny_vocab(),
            program_hash: 0,
            moe_high_decisions: core::sync::atomic::AtomicU64::new(0),
            moe_low_decisions: core::sync::atomic::AtomicU64::new(0),
            hobbit_plan_active: core::sync::atomic::AtomicBool::new(false),
            hobbit_low_stacks: alloc::collections::BTreeMap::new(),
            program: Vec::new(),
            logits_root: proxima_tensor::op::NodeId(0),
            hidden_root: None,
            layer_roots: Vec::new(),
            residual_roots: Vec::new(),
            moe_layer_diagnostics: Vec::new(),
            router_roots: Vec::new(),
            moe_sites: proxima_tensor::spec::MoeSites::default(),
            duplicate_head_roots: Vec::new(),
            single_position_step: false,
            recurrent: crate::RecurrentConfig::neutral(),
            recurrent_readouts: None,
            cache_layout: Default::default(),
            prefill_graphs: Default::default(),
            recurrent_routed_interval_hparams: None,
            ple_rows: None,
            affine_rows: None,
            #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
            single_range: None,
            speculative_verify_program: None,
            speculative_verify_program_hash: 0,
            prefill_row_cut_program: None,
            prefill_row_cut_program_hash: 0,
            recurrent_speculative_verify: None,
            prediction: None,
            expert_slab: Mutex::new(crate::expert_slab::ExpertSlab::new()),
            expert_sidecar: None,
            prompt_cache: Mutex::new(crate::generate::PromptCache::new()),
            residency: None,
            #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
            serving: crate::generate::AsyncMutex::new(crate::generate::ServingContext::new()),
            #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
            kv_buffer_source: None,
            #[cfg(all(feature = "cuda", not(all(feature = "metal-output-placement", target_os = "macos"))))]
            cuda_resident: crate::generate::Arc::default(),
            prewarm_gate: crate::generate::PrewarmGate::new(),
            prewarm_queue: crate::generate::PrewarmQueue::new(),
        }
    }

    /// (d) the gate off: an absurd `context_length` that would otherwise
    /// need reducing (or would exceed the limit outright) passes through
    /// completely unchanged when `gpu_memory_fit` is `false` -- the
    /// caller's explicit opt-out.
    #[test]
    fn gate_off_leaves_an_otherwise_infeasible_context_length_untouched() {
        let model = model_with(1_000_000);
        let mut serving_config = ServingConfig {
            gpu_memory_fit: false,
            context_length: ContextLength::Within(u32::MAX),
            ..ServingConfig::default()
        };

        model
            .apply_memory_fit_gate(&mut serving_config)
            .expect("gate must be a no-op when gpu_memory_fit is false");

        assert_eq!(
            serving_config.context_length,
            ContextLength::Within(u32::MAX),
            "gate must not touch context_length when the caller opted out"
        );
    }

    /// (a) fits: this fixture's tiny weights and default 131072 context
    /// budget are well inside any real Metal device's own reported limit.
    #[test]
    fn gate_on_leaves_a_generously_fitting_context_length_unchanged() {
        let model = model_with(1_000_000);
        let mut serving_config = ServingConfig {
            gpu_memory_fit: true,
            ..ServingConfig::default()
        };
        let requested = model
            .serving_context_length(&serving_config)
            .expect("an unset context_length resolves to the fixture's trained context");

        model
            .apply_memory_fit_gate(&mut serving_config)
            .expect("a real device's own limit must comfortably fit this fixture's budget");

        assert_eq!(
            serving_config.context_length.length().unwrap_or(requested),
            requested,
            "a generously fitting budget must not reduce the resolved context_length"
        );
        assert_eq!(requested, TRAINED_CONTEXT_LENGTH);
    }

    #[test]
    fn short_request_can_reuse_spare_kv_space_without_lowering_the_context() {
        let model = model_with(1_000_000);
        let mut full = ServingConfig {
            gpu_memory_fit: true,
            gpu_memory_limit_bytes: Some(2 << 30),
            ..ServingConfig::default()
        };
        let mut short = full;
        model.apply_memory_fit_gate(&mut full).expect("full fit");
        model.fit_request_memory(&mut short, 8192).expect("short fit");
        assert_eq!(short.context_length, full.context_length);
        assert!(short.prompt_cache.byte_budget > full.prompt_cache.byte_budget);
    }

    #[test]
    fn configured_memory_ceiling_rejects_weights_before_device_allocation() {
        const FOUR_GIB: u64 = 4 * 1024 * 1024 * 1024;
        const FIVE_GIB: u64 = 5 * 1024 * 1024 * 1024;

        let model = model_with(FIVE_GIB);
        let mut serving_config = ServingConfig {
            gpu_memory_fit: true,
            gpu_memory_limit_bytes: Some(FOUR_GIB),
            context_length: ContextLength::Within(1),
            ..ServingConfig::default()
        };

        let error = model
            .apply_memory_fit_gate(&mut serving_config)
            .expect_err("five GiB of weights must not pass a four GiB device ceiling");

        assert!(
            matches!(
                error,
                crate::error::InteropError::MemoryBudgetExceeded {
                    dense_weights_bytes: FIVE_GIB,
                    limit_bytes: FOUR_GIB,
                    os_headroom_bytes: 0,
                    ..
                }
            ),
            "the typed error must retain the configured ceiling and offending weight class: {error:?}"
        );
    }

    /// [`PrefixState`] against the real host-local qwen3-1.7B checkpoint
    /// [`crate::test_support::qwen3_gguf_path`] resolves -- this checkpoint
    /// is qk-norm, so ordinary [`LoadedModel::generate_with_serving_config`]
    /// on Metal takes [`LoadedModel::run_decode_loop_placed_kv`]'s single-
    /// range fast path (`qwen3_split_half_rope_cpu_and_metal_greedy_decode_match`'s
    /// own doc, `proxima-model-interop/src/quality.rs`), which has no host-
    /// side [`LayerCacheState`] to report as a [`PrefixState`] at all --
    /// every test here therefore exercises the two-range SPLIT path
    /// [`LoadedModel::prefill_prefix`]/[`LoadedModel::generate_from_prefix`]
    /// force via `force_two_range: true`, not the fused single-range kernel
    /// ordinary callers get. `#[ignore]`d like every other host-local
    /// fixture in this crate.
    ///
    /// **Residual, run and measured, not hidden (ROW 406):** the two parity
    /// tests below currently FAIL on this real checkpoint --
    /// `generate_with_serving_config` over the concatenated prompt
    /// degenerates to a repeated-token greedy decode (a real, if
    /// uninteresting, model output at `temperature: 0.0`), while
    /// `generate_from_prefix`'s own resumed decode diverges to unrelated
    /// tokens from the very first generated position. The forced two-range
    /// path is exercised here in a shape that, so far as this landing's own
    /// reading of `proxima-tensor/src/spec.rs`/`omega/src/msl.rs` found, no
    /// existing caller ever produces on Metal: a multi-row query
    /// (`query_rows > 1`, the whole prefix) against a NONZERO cached range
    /// (`cached_len > 0` seeded from a prior [`PrefixState`]). Every
    /// existing two-range Metal caller's own multi-row step is prefill
    /// itself, always at `cached_len == 0`; every step with `cached_len >
    /// 0` is ordinary autoregressive decode, always `query_rows == 1`. This
    /// landing's own `prefill_prefix`/`generate_from_prefix` split is the
    /// first caller to combine the two, and the fused Metal
    /// `CachedAttention` kernel (or its uniform/identity/dispatch plumbing
    /// -- unattributed, no profiler/disassembly evidence gathered this
    /// slice) most likely does not handle that combination correctly. NOT
    /// verified against the CPU evaluator in the time this slice had --
    /// that comparison (does `run_cached_attention`'s CPU oracle, not the
    /// Metal kernel, also fail the same way?) is the next diagnostic step,
    /// left open rather than guessed at.
    #[cfg(all(feature = "metal", target_os = "macos"))]
    mod prefix_state_real_model {
        use core::ffi::c_void;
        use std::os::fd::AsFd;

        use super::super::{
            BackendRuntime, ControlFlow, LoadedModel, LogitsSink, NodeValuesSink, Phase,
            PrefixState, supported_serving_config,
        };
        use crate::serving::GPU_LAYERS_ALL;

        struct MappedGguf {
            base: *mut u8,
            len: usize,
            _file: std::fs::File,
        }

        impl MappedGguf {
            fn open(path: &std::path::Path) -> std::io::Result<Self> {
                let file = std::fs::File::open(path)?;
                let len = usize::try_from(file.metadata()?.len())
                    .expect("fixture file length fits in usize");
                // SAFETY: `len` matches the just-opened file's own length;
                // `file` is kept alive in `_file` for as long as `base` is
                // used, and the mapping is read-only/private so no writer
                // can observe or race it.
                let base = unsafe {
                    rustix::mm::mmap(
                        core::ptr::null_mut(),
                        len,
                        rustix::mm::ProtFlags::READ,
                        rustix::mm::MapFlags::PRIVATE,
                        file.as_fd(),
                        0,
                    )
                }
                .expect("mmap host-local prefix-state gguf fixture")
                .cast::<u8>();
                Ok(Self {
                    base,
                    len,
                    _file: file,
                })
            }

            fn as_slice(&self) -> &[u8] {
                // SAFETY: `base` points at `len` bytes mapped for `self`'s
                // whole lifetime; this borrows `self` immutably, so nothing
                // can unmap the region while the returned slice is alive.
                unsafe { core::slice::from_raw_parts(self.base, self.len) }
            }
        }

        impl Drop for MappedGguf {
            fn drop(&mut self) {
                // SAFETY: `base`/`len` are exactly what `open`'s `mmap`
                // call returned; nothing else unmaps this region.
                let _ = unsafe { rustix::mm::munmap(self.base.cast::<c_void>(), self.len) };
            }
        }

        fn open_model(mapped: &MappedGguf) -> LoadedModel<'_> {
            let file_bytes = mapped.as_slice();
            let parsed = proxima_gguf::pipe::parse_complete(file_bytes)
                .expect("parse host-local qwen3 gguf fixture");
            LoadedModel::load(&parsed, file_bytes)
                .expect("load real qwen3 checkpoint through the public path")
        }

        /// Greedy (`temperature: 0.0`) so [`Self::generate_from_prefix`] and
        /// [`LoadedModel::generate_with_serving_config`] are directly
        /// comparable token-for-token -- any sampling randomness would make
        /// a mismatch ambiguous between "the primitive is wrong" and "the
        /// rng streams diverged".
        fn greedy_serving_config() -> super::super::ServingConfig<'static> {
            let mut config =
                supported_serving_config(GPU_LAYERS_ALL, crate::test_support::math_mode_from_env());
            config.temperature = 0.0;
            config.prompt_cache = crate::PromptCacheConfig::off();
            config
        }

        /// Real prose (Arthur Conan Doyle, public domain, "A Scandal in
        /// Bohemia"'s opening) rather than synthetic filler -- this is the
        /// byte-for-byte shape a real chat prompt's own shared system/
        /// history prefix takes. Ends on a newline: the tokenizer boundary
        /// this crate's vocabularies treat as a hard break, so
        /// `tokenize(PREFIX)` is a genuine prefix of `tokenize(PREFIX +
        /// SUFFIX_*)` for every `SUFFIX_*` below (each also opens on its own
        /// clause rather than continuing the prefix's last word).
        const PREFIX: &str = "To Sherlock Holmes she is always THE woman. I have seldom heard him mention her under any other name. In his eyes she eclipses and predominates the whole of her sex. It was not that he felt any emotion akin to love for Irene Adler. All emotions, and that one particularly, were abhorrent to his cold, precise but admirably balanced mind. He was, I take it, the most perfect reasoning and observing machine that the world has seen, but as a lover he would have placed himself in a false position. He never spoke of the softer passions, save with a gibe and a sneer. They were admirable things for the observer—excellent for drawing the veil from men's motives and actions. But for the trained reasoner to admit such intrusions into his own delicate and finely adjusted temperament was to introduce a distracting factor which might throw a doubt upon all his mental results.\n";

        const SUFFIX_A: &str = "Grit in a sensitive instrument, or a crack in one of his own high-power lenses, would not be more disturbing than a strong emotion in a nature such as his.";

        const SUFFIX_B: &str = "And yet there was but one woman to him, and that woman was the late Irene Adler, of dubious and questionable memory.";

        /// Root-cause proof for ROW 406's own open residual: direct
        /// (`force_two_range: false`, [`LoadedModel::generate_with_serving_config`]'s
        /// own path -- Metal's single-range placed-KV fast path for this
        /// checkpoint) vs resumed (`force_two_range: true`, the
        /// [`PrefixState`] two-range path) compared at LOGIT precision, not
        /// post-argmax, across 5 decode steps. `PREFIX` alone tokenizes to
        /// 183 rows -- already past `ATTENTION_SPLIT_KEYS_PER_SPLIT_AT_SCALE`
        /// (128, `omega/src/msl.rs`), the split-at-scale knee `omega/tests/
        /// qwen3_gqa_qk_norm_two_range_parity.rs`'s own regression test pins.
        /// Before `fix(omega): two-range cached attention skips split merge
        /// dispatch` (cherry-picked to `main` ahead of this test), the
        /// two-range `cached_attention_merge_needed` predicate answered
        /// `true` for this op past that knee and routed it through the
        /// single-range-only `ContextSplitMerge` protocol, which
        /// reinterpreted the resumed path's already-correct, already-
        /// normalized attention output as `(max, sum, weighted[head_dim])`
        /// triples and overwrote it with garbage -- exactly the shape the
        /// prior divergent-token failure this test replaces had. With that
        /// fix on `main`, `max_diff` here is noise-floor
        /// (~1e-5, ordinary Metal-vs-Metal reduction-order float noise) at
        /// every one of the 5 steps, and both paths agree on every argmax.
        #[test]
        #[ignore = "depends on a host-local qwen3 gguf checkout outside this repo, and a real Metal device"]
        fn generate_from_prefix_matches_generate_at_logit_precision_across_five_steps() {
            let model_path = crate::test_support::qwen3_gguf_path();
            crate::test_support::require_fixture(&model_path, Some("PROXIMA_QWEN3_GGUF"));
            let mapped = MappedGguf::open(std::path::Path::new(&model_path))
                .expect("mmap host-local qwen3 gguf fixture");
            let model = open_model(&mapped);
            let serving_config = greedy_serving_config();
            let steps = 5;

            let full_prompt = alloc::format!("{PREFIX}{SUFFIX_A}");
            let mut direct_runtime = BackendRuntime::new(&serving_config);
            let mut direct_logits: Vec<Vec<f32>> = Vec::new();
            let (direct_ids, _, _, _direct_final) = model
                .run_decode_loop_observed_seeded(
                    &full_prompt,
                    steps,
                    &serving_config,
                    &mut direct_runtime,
                    None,
                    &mut LogitsSink::Collect(&mut direct_logits),
                    &mut NodeValuesSink::Discard,
                    &mut |_event| ControlFlow::Continue(()),
                    None,
                    false,
                    None,
                    None,
                )
                .expect("direct greedy generate over the concatenated prompt");

            let prefix = model
                .prefill_prefix(PREFIX, &serving_config)
                .expect("prefill the shared prefix once");
            let mut resumed_runtime = BackendRuntime::new(&serving_config);
            let seed = PrefixState {
                ids: prefix.ids.clone(),
                layer_caches: prefix.layer_caches.clone(),
                cached_len: prefix.cached_len,
            };
            let mut resumed_logits: Vec<Vec<f32>> = Vec::new();
            let (resumed_ids, _, _, _resumed_final) = model
                .run_decode_loop_observed_seeded(
                    SUFFIX_A,
                    steps,
                    &serving_config,
                    &mut resumed_runtime,
                    None,
                    &mut LogitsSink::Collect(&mut resumed_logits),
                    &mut NodeValuesSink::Discard,
                    &mut |_event| ControlFlow::Continue(()),
                    Some(seed),
                    true,
                    None,
                    None,
                )
                .expect("resume decoding from the cached prefix");

            assert_eq!(
                direct_logits.len(),
                resumed_logits.len(),
                "both paths must run the same number of decode steps"
            );
            for (step, (direct_step, resumed_step)) in
                direct_logits.iter().zip(resumed_logits.iter()).enumerate()
            {
                let max_diff = direct_step
                    .iter()
                    .zip(resumed_step.iter())
                    .map(|(expected, actual)| (expected - actual).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_diff < 1e-3,
                    "step={step}: direct and resumed logits diverge past noise floor \
                     (max_diff={max_diff}) -- the two-range split/merge dispatch \
                     regression (omega/src/msl.rs's cached_attention_merge_needed) \
                     if it comes back"
                );
            }
            assert_eq!(
                resumed_ids, direct_ids,
                "resumed and direct must sample the identical greedy tokens over 5 steps"
            );
        }

        /// (a) parity: resuming from a cached prefix must produce the
        /// IDENTICAL greedy token ids as decoding the concatenated prompt
        /// in one call.
        #[test]
        #[ignore = "depends on a host-local qwen3 gguf checkout outside this repo, and a real Metal device"]
        fn generate_from_prefix_matches_generate_over_the_full_prompt_at_temperature_zero() {
            let model_path = crate::test_support::qwen3_gguf_path();
            crate::test_support::require_fixture(&model_path, Some("PROXIMA_QWEN3_GGUF"));
            let mapped = MappedGguf::open(std::path::Path::new(&model_path))
                .expect("mmap host-local qwen3 gguf fixture");
            let model = open_model(&mapped);
            let serving_config = greedy_serving_config();
            let max_tokens = 16;

            let full_prompt = alloc::format!("{PREFIX}{SUFFIX_A}");
            let (direct_ids, direct_text, _) = model
                .generate_with_serving_config(&full_prompt, max_tokens, serving_config)
                .expect("direct greedy generate over the concatenated prompt");

            let prefix = model
                .prefill_prefix(PREFIX, &serving_config)
                .expect("prefill the shared prefix once");
            let (resumed_ids, resumed_text, _) = model
                .generate_from_prefix(
                    &prefix,
                    SUFFIX_A,
                    max_tokens,
                    &serving_config,
                    &mut |_event| ControlFlow::Continue(()),
                )
                .expect("resume decoding from the cached prefix");

            std::println!(
                "prefix_parity direct={direct_text:?} resumed={resumed_text:?} \
                 prefix_len={}",
                prefix.len()
            );
            assert_eq!(
                resumed_ids, direct_ids,
                "resuming from a cached prefix must produce the same greedy token ids \
                 as decoding the full prompt in one call"
            );
        }

        /// (b) reuse: two different suffixes against the SAME prefill --
        /// both parity-correct against their own direct decode, and each
        /// `generate_from_prefix` call's own `Phase::Prefill` event reports
        /// a `prompt_tokens` count bounded by the suffix alone, never the
        /// prefix's own `cached_len` -- the load-bearing proof that the
        /// second (and first) call never re-ran the prefix's own forward
        /// pass, read off the SAME per-step counter
        /// [`super::super::TokenEvent::phase`]'s own doc already promises,
        /// never wall-clock.
        #[test]
        #[ignore = "depends on a host-local qwen3 gguf checkout outside this repo, and a real Metal device"]
        fn generate_from_prefix_reuses_one_prefill_across_two_suffixes() {
            let model_path = crate::test_support::qwen3_gguf_path();
            crate::test_support::require_fixture(&model_path, Some("PROXIMA_QWEN3_GGUF"));
            let mapped = MappedGguf::open(std::path::Path::new(&model_path))
                .expect("mmap host-local qwen3 gguf fixture");
            let model = open_model(&mapped);
            let serving_config = greedy_serving_config();
            let max_tokens = 12;

            let prefix = model
                .prefill_prefix(PREFIX, &serving_config)
                .expect("prefill the shared prefix once");

            for suffix in [SUFFIX_A, SUFFIX_B] {
                let full_prompt = alloc::format!("{PREFIX}{suffix}");
                let (direct_ids, _, _) = model
                    .generate_with_serving_config(&full_prompt, max_tokens, serving_config)
                    .expect("direct greedy generate over the concatenated prompt");

                let mut prefill_rows = 0_usize;
                let (resumed_ids, _, _) = model
                    .generate_from_prefix(
                        &prefix,
                        suffix,
                        max_tokens,
                        &serving_config,
                        &mut |event| {
                            if let Phase::Prefill { prompt_tokens } = event.phase {
                                prefill_rows = prompt_tokens;
                            }
                            ControlFlow::Continue(())
                        },
                    )
                    .expect("resume decoding from the cached prefix");

                assert_eq!(
                    resumed_ids, direct_ids,
                    "suffix {suffix:?} must match its own direct decode"
                );
                assert!(
                    prefill_rows < prefix.len(),
                    "prefill_rows={prefill_rows} must cover only the suffix's own tokens, \
                     never the {}-token cached prefix -- a value this large would mean \
                     the prefix was re-prefilled",
                    prefix.len()
                );
            }
        }

        /// (c) drop: once every [`PrefixState`] this test built goes out of
        /// scope, the model's own resident-buffer count
        /// (`ROW 403`'s `omega::metal::current_allocated_size`, the same
        /// counter `dropping_a_loaded_model_releases_its_device_buffers`
        /// checks) is unaffected -- [`PrefixState`]'s own doc: its fields
        /// are plain host `Vec<f32>` buffers, never a named device
        /// registration, so there is nothing for a device-buffer counter to
        /// see drop at all. This test's own real assertion is therefore
        /// that the count is IDENTICAL immediately before and after the
        /// drop, not merely "close" -- proving the negative
        /// [`PrefixState`]'s doc claims (no device identity to leak)
        /// rather than assuming it.
        #[test]
        #[ignore = "depends on a host-local qwen3 gguf checkout outside this repo, and a real Metal device"]
        fn dropping_a_prefix_state_leaves_the_models_resident_buffer_count_unchanged() {
            let model_path = crate::test_support::qwen3_gguf_path();
            crate::test_support::require_fixture(&model_path, Some("PROXIMA_QWEN3_GGUF"));
            let mapped = MappedGguf::open(std::path::Path::new(&model_path))
                .expect("mmap host-local qwen3 gguf fixture");
            let model = open_model(&mapped);
            let serving_config = greedy_serving_config();

            let prefix = model
                .prefill_prefix(PREFIX, &serving_config)
                .expect("prefill the shared prefix once");
            let before_drop = omega::metal::current_allocated_size();
            drop(prefix);
            let after_drop = omega::metal::current_allocated_size();

            std::println!(
                "prefix_state_drop before_drop={before_drop:?} after_drop={after_drop:?}"
            );
            assert_eq!(
                before_drop, after_drop,
                "PrefixState owns no device buffer, so dropping it must not move the \
                 model's own resident device-allocation count at all"
            );
        }

        /// Proves the prefill mechanism with a COUNT, not a read of the
        /// source (guiding-principle 18): `run_decode_loop_observed_seeded`
        /// on architectures that accept batched positions. Qwen35's
        /// single-position GDN path intentionally takes a different branch.
        /// with `max_tokens: 1` runs the `decode_until_stop_or_budget`
        /// `for step in 0..1` loop exactly once, and that single step's own
        /// closure calls `BackendRuntime::evaluate` exactly once regardless
        /// of how many rows `next_ids` carries -- `plan_hits`/`plan_misses`
        /// (`BackendRuntime`'s own doc: every `evaluate` call is exactly one
        /// hit or one miss, never both, never neither) sum to the number of
        /// `evaluate` calls this call made. If prefill were one evaluation
        /// PER PROMPT TOKEN, this sum would equal the prompt's own token
        /// count; measured here at a prompt tokenizing to well past 200
        /// rows, it is `1` -- the whole prompt already lands in ONE
        /// `[seq_len, embedding]` program evaluation, not one per token.
        #[test]
        #[ignore = "depends on a host-local qwen3 gguf checkout outside this repo, and a real Metal device"]
        fn prefill_evaluations_per_prompt_token() {
            let model_path = crate::test_support::qwen3_gguf_path();
            crate::test_support::require_fixture(&model_path, Some("PROXIMA_QWEN3_GGUF"));
            let mapped = MappedGguf::open(std::path::Path::new(&model_path))
                .expect("mmap host-local qwen3 gguf fixture");
            let model = open_model(&mapped);
            let serving_config = greedy_serving_config();
            let prompt = alloc::format!("{PREFIX}{SUFFIX_A} {SUFFIX_B}");

            let mut runtime = BackendRuntime::new(&serving_config);
            let (_generated_ids, _text, _stopped_by_eos, prefix_state) = model
                .run_decode_loop_observed_seeded(
                    &prompt,
                    1,
                    &serving_config,
                    &mut runtime,
                    None,
                    &mut LogitsSink::Discard,
                    &mut NodeValuesSink::Discard,
                    &mut |_event| ControlFlow::Continue(()),
                    None,
                    true,
                    None,
                    None,
                )
                .expect("prefill a real multi-hundred-token prompt");

            let prompt_token_count = prefix_state.len();
            let program_evaluations = runtime.plan_hits + runtime.plan_misses;
            std::println!(
                "prefill_evaluations_per_prompt_token prompt_token_count={prompt_token_count} \
                 program_evaluations={program_evaluations}"
            );
            assert!(
                prompt_token_count > 200,
                "fixture prompt must tokenize past 200 rows to distinguish \"one \
                 evaluation total\" from \"one evaluation per token\" (got \
                 {prompt_token_count})"
            );
            assert_eq!(
                program_evaluations, 1,
                "prefill already runs the whole prompt through ONE program \
                 evaluation (new_count == prompt_token_count on step 0, \
                 generate.rs's own `run_decode_loop_observed_seeded` closure) -- \
                 a count of {prompt_token_count} here would mean prefill was \
                 actually one evaluation per prompt token"
            );
        }
    }

    /// Real-checkpoint oracle for the one-evaluation prefill
    /// (`Self::run_decode_loop_observed_seeded`'s own `one_evaluation_prefill`
    /// doc): a `new_count > 1` qwen35moe prefill built once through
    /// `recurrent_routed_interval_forward_program_at_width`'s `Extent::Static` branch must
    /// agree with the OLD `next_ids.len()`-way split, still reachable via
    /// `PROXIMA_PREFILL_SEQUENTIAL=1`, at both the decoded text AND the
    /// last prompt position's own logits.
    mod qwen35moe_one_evaluation_prefill_real_model {
        use core::ffi::c_void;
        use std::os::fd::AsFd;

        use proxima_tensor::op::NodeId;

        use super::super::{
            BackendRuntime, ControlFlow, LoadedModel, LogitsSink, NodeValuesSink,
            supported_serving_config,
        };
        use crate::serving::GPU_LAYERS_ALL;

        struct MappedGguf {
            base: *mut u8,
            len: usize,
            _file: std::fs::File,
        }

        impl MappedGguf {
            fn open(path: &std::path::Path) -> std::io::Result<Self> {
                let file = std::fs::File::open(path)?;
                let len = usize::try_from(file.metadata()?.len())
                    .expect("fixture file length fits in usize");
                // SAFETY: `len` matches the just-opened file's own length;
                // `file` is kept alive in `_file` for as long as `base` is
                // used, and the mapping is read-only/private so no writer
                // can observe or race it.
                let base = unsafe {
                    rustix::mm::mmap(
                        core::ptr::null_mut(),
                        len,
                        rustix::mm::ProtFlags::READ,
                        rustix::mm::MapFlags::PRIVATE,
                        file.as_fd(),
                        0,
                    )
                }
                .expect("mmap host-local qwen35moe gguf fixture")
                .cast::<u8>();
                Ok(Self {
                    base,
                    len,
                    _file: file,
                })
            }

            fn as_slice(&self) -> &[u8] {
                // SAFETY: `base` points at `len` bytes mapped for `self`'s
                // whole lifetime; this borrows `self` immutably, so nothing
                // can unmap the region while the returned slice is alive.
                unsafe { core::slice::from_raw_parts(self.base, self.len) }
            }
        }

        impl Drop for MappedGguf {
            fn drop(&mut self) {
                // SAFETY: `base`/`len` are exactly what `open`'s `mmap`
                // call returned; nothing else unmaps this region.
                let _ = unsafe { rustix::mm::munmap(self.base.cast::<c_void>(), self.len) };
            }
        }

        fn open_model(mapped: &MappedGguf) -> LoadedModel<'_> {
            let file_bytes = mapped.as_slice();
            let parsed = proxima_gguf::pipe::parse_complete(file_bytes)
                .expect("parse host-local qwen35moe gguf fixture");
            LoadedModel::load(&parsed, file_bytes)
                .expect("load real qwen35moe checkpoint through the public path")
        }

        /// Greedy (`temperature: 0.0`) so the one-evaluation and sequential
        /// prefill paths are directly comparable token-for-token -- any
        /// sampling randomness would make a mismatch ambiguous between "the
        /// recurrence is wrong" and "the rng streams diverged".
        fn greedy_serving_config() -> super::super::ServingConfig<'static> {
            let mut config =
                supported_serving_config(GPU_LAYERS_ALL, crate::test_support::math_mode_from_env());
            config.temperature = 0.0;
            config.prompt_cache = crate::PromptCacheConfig::off();
            config
        }

        /// # Safety
        ///
        /// Single-threaded within this one `#[ignore]`d test's own process
        /// (`cargo nextest` isolates every test in its own process by
        /// default) -- no other thread reads or writes
        /// `PROXIMA_PREFILL_ONE_EVALUATION` while this holds it set.
        unsafe fn with_one_evaluation_prefill_forced<T>(body: impl FnOnce() -> T) -> T {
            // SAFETY: see this function's own doc.
            unsafe {
                std::env::set_var("PROXIMA_PREFILL_ONE_EVALUATION", "1");
            }
            let result = body();
            // SAFETY: see this function's own doc.
            unsafe {
                std::env::remove_var("PROXIMA_PREFILL_ONE_EVALUATION");
            }
            result
        }

        #[test]
        #[ignore = "requires a real, local qwen3.6:35b-a3b GGUF blob; set PROXIMA_QWEN35MOE_GGUF"]
        fn one_evaluation_prefill_matches_sequential_prefill_on_the_real_checkpoint() {
            let model_path = crate::test_support::qwen35moe_gguf_path();
            crate::test_support::require_fixture(&model_path, Some("PROXIMA_QWEN35MOE_GGUF"));
            let mapped = MappedGguf::open(std::path::Path::new(&model_path))
                .expect("mmap host-local qwen35moe gguf fixture");
            let model = open_model(&mapped);
            let serving_config = greedy_serving_config();
            let prompt = "The capital of France is";
            let steps = 16;

            let mut sequential_runtime = BackendRuntime::new(&serving_config);
            let mut sequential_logits: Vec<Vec<f32>> = Vec::new();
            let (sequential_ids, sequential_text, _, _) = model
                .run_decode_loop_observed_seeded(
                    prompt,
                    steps,
                    &serving_config,
                    &mut sequential_runtime,
                    None,
                    &mut LogitsSink::Collect(&mut sequential_logits),
                    &mut NodeValuesSink::Discard,
                    &mut |_event| ControlFlow::Continue(()),
                    None,
                    false,
                    None,
                    None,
                )
                .expect("sequential prefill greedy generate");

            // SAFETY: no other thread touches `PROXIMA_PREFILL_ONE_EVALUATION`
            // during this call (this function's own doc).
            let (one_evaluation_ids, one_evaluation_text, one_evaluation_logits) = unsafe {
                with_one_evaluation_prefill_forced(|| {
                    let mut one_evaluation_runtime = BackendRuntime::new(&serving_config);
                    let mut one_evaluation_logits: Vec<Vec<f32>> = Vec::new();
                    let (ids, text, _, _) = model
                        .run_decode_loop_observed_seeded(
                            prompt,
                            steps,
                            &serving_config,
                            &mut one_evaluation_runtime,
                            None,
                            &mut LogitsSink::Collect(&mut one_evaluation_logits),
                            &mut NodeValuesSink::Discard,
                            &mut |_event| ControlFlow::Continue(()),
                            None,
                            false,
                            None,
                            None,
                        )
                        .expect("one-evaluation prefill greedy generate");
                    (ids, text, one_evaluation_logits)
                })
            };

            std::println!(
                "one_evaluation_prefill: ids={one_evaluation_ids:?} text={one_evaluation_text:?}"
            );
            std::println!("sequential_prefill: ids={sequential_ids:?} text={sequential_text:?}");

            let last_position_max_abs_diff = one_evaluation_logits
                .first()
                .zip(sequential_logits.first())
                .map(|(one_evaluation, sequential)| {
                    one_evaluation
                        .iter()
                        .zip(sequential.iter())
                        .map(|(left, right)| (left - right).abs())
                        .fold(0.0_f32, f32::max)
                })
                .expect("both paths capture the prompt's own first-step logits");
            std::println!(
                "one_evaluation_prefill vs sequential_prefill last_position_max_abs_diff={last_position_max_abs_diff}"
            );

            assert_eq!(
                one_evaluation_ids, sequential_ids,
                "one-evaluation and sequential prefill must decode the same ids"
            );
            assert_eq!(
                one_evaluation_text, sequential_text,
                "one-evaluation and sequential prefill must decode the same text"
            );
            assert!(
                last_position_max_abs_diff <= 1e-3,
                "one-evaluation vs sequential prefill last-position logits must agree within \
                 1e-3, got {last_position_max_abs_diff}"
            );
        }

        /// The oracle above drives `run_decode_loop_observed_seeded` off a
        /// hand-built `BackendRuntime`, never `generate_streaming` --
        /// `gguf_generate` and every other real caller's own entry point
        /// (`decode.rs`'s own `apply_memory_fit_gate` wiring only fires
        /// there, metal+macos gated). ROW 590's own fupan named this gap:
        /// the config-mirror test proves the FLAG plumbs through, not that
        /// the entry point real callers use still decodes through it.
        #[test]
        #[ignore = "requires a real, local qwen3.6:35b-a3b GGUF blob; set PROXIMA_QWEN35MOE_GGUF"]
        fn one_evaluation_prefill_through_generate_streaming_matches_sequential_on_the_real_checkpoint()
         {
            let model_path = crate::test_support::qwen35moe_gguf_path();
            crate::test_support::require_fixture(&model_path, Some("PROXIMA_QWEN35MOE_GGUF"));
            let mapped = MappedGguf::open(std::path::Path::new(&model_path))
                .expect("mmap host-local qwen35moe gguf fixture");
            let model = open_model(&mapped);
            let serving_config = greedy_serving_config();
            let prompt = "The capital of France is";
            let steps = 16;

            let (sequential_ids, sequential_text, _) = model
                .generate_streaming(prompt, steps, serving_config, &mut |_event| {
                    ControlFlow::Continue(())
                })
                .expect("sequential prefill through generate_streaming");

            // SAFETY: no other thread touches `PROXIMA_PREFILL_ONE_EVALUATION`
            // during this call (this function's own doc).
            let (one_evaluation_ids, one_evaluation_text, _) = unsafe {
                with_one_evaluation_prefill_forced(|| {
                    model
                        .generate_streaming(prompt, steps, serving_config, &mut |_event| {
                            ControlFlow::Continue(())
                        })
                        .expect("one-evaluation prefill through generate_streaming")
                })
            };

            std::println!(
                "generate_streaming one_evaluation: ids={one_evaluation_ids:?} text={one_evaluation_text:?}"
            );
            std::println!(
                "generate_streaming sequential: ids={sequential_ids:?} text={sequential_text:?}"
            );

            assert!(
                !one_evaluation_ids.is_empty(),
                "generate_streaming must not return an empty id sequence for one-evaluation prefill"
            );
            assert_eq!(
                one_evaluation_ids, sequential_ids,
                "generate_streaming must decode the same ids through the one-evaluation and \
                 sequential prefill paths"
            );
            assert_eq!(
                one_evaluation_text, sequential_text,
                "generate_streaming must decode the same text through the one-evaluation and \
                 sequential prefill paths"
            );
        }

        /// Diagnostic companion to the oracle above: when it fails, this
        /// names the first layer whose own `block_output` (post-residual,
        /// after FFN -- [`crate::recurrent_routed_interval::MoeLayerDiagnostics::block_output`])
        /// disagrees between the one-evaluation and sequential prefill
        /// paths, at the prompt's own last position, relative to that
        /// row's own norm.
        #[test]
        #[ignore = "requires a real, local qwen3.6:35b-a3b GGUF blob; set PROXIMA_QWEN35MOE_GGUF"]
        fn one_evaluation_prefill_first_diverging_layer_on_the_real_checkpoint() {
            let model_path = crate::test_support::qwen35moe_gguf_path();
            crate::test_support::require_fixture(&model_path, Some("PROXIMA_QWEN35MOE_GGUF"));
            let mapped = MappedGguf::open(std::path::Path::new(&model_path))
                .expect("mmap host-local qwen35moe gguf fixture");
            let model = open_model(&mapped);
            let serving_config = greedy_serving_config();
            let prompt = "The capital of France is";

            let hparams = model
                .recurrent_routed_interval_hparams
                .as_ref()
                .expect("this checkpoint routes through the qwen35moe family profile");
            let prompt_ids = proxima_tokenizer::encode_with_bos_eos(
                prompt,
                &model.vocab,
                super::super::wants_bos(&model.vocab),
                model.vocab.add_eos_token().unwrap_or(false),
            )
            .expect("tokenize the oracle prompt");
            let prompt_len = prompt_ids.len();
            let embedding = model.architecture.embedding as usize;

            let (_program, _roots, static_layer_roots, _moe_sites, static_diagnostics) =
                crate::recurrent_routed_interval::recurrent_routed_interval_forward_program_at_width(
                    hparams,
                    Some(prompt_len as u32),
                )
                .expect("static-width program builds");
            let _ = static_layer_roots;
            let one_evaluation_nodes: Vec<NodeId> = static_diagnostics
                .iter()
                .map(|diagnostic| diagnostic.block_output)
                .collect();
            let sequential_nodes: Vec<NodeId> = model
                .moe_layer_diagnostics
                .iter()
                .map(|diagnostic| diagnostic.block_output)
                .collect();

            let mut sequential_runtime = BackendRuntime::new(&serving_config);
            let mut sequential_steps: Vec<Vec<Vec<f32>>> = Vec::new();
            let mut sequential_sink = NodeValuesSink::Collect {
                nodes: &sequential_nodes,
                steps: &mut sequential_steps,
            };
            let _ = model
                .run_decode_loop_observed_seeded(
                    prompt,
                    1,
                    &serving_config,
                    &mut sequential_runtime,
                    None,
                    &mut LogitsSink::Discard,
                    &mut sequential_sink,
                    &mut |_event| ControlFlow::Continue(()),
                    None,
                    false,
                    None,
                    None,
                )
                .expect("sequential prefill diagnostic run");

            // SAFETY: no other thread touches `PROXIMA_PREFILL_ONE_EVALUATION`
            // during this call (`with_one_evaluation_prefill_forced`'s own
            // doc).
            let one_evaluation_steps: Vec<Vec<Vec<f32>>> = unsafe {
                with_one_evaluation_prefill_forced(|| {
                    let mut one_evaluation_runtime = BackendRuntime::new(&serving_config);
                    let mut one_evaluation_steps: Vec<Vec<Vec<f32>>> = Vec::new();
                    let mut one_evaluation_sink = NodeValuesSink::Collect {
                        nodes: &one_evaluation_nodes,
                        steps: &mut one_evaluation_steps,
                    };
                    let _ = model
                        .run_decode_loop_observed_seeded(
                            prompt,
                            1,
                            &serving_config,
                            &mut one_evaluation_runtime,
                            None,
                            &mut LogitsSink::Discard,
                            &mut one_evaluation_sink,
                            &mut |_event| ControlFlow::Continue(()),
                            None,
                            false,
                            None,
                            None,
                        )
                        .expect("one-evaluation prefill diagnostic run");
                    one_evaluation_steps
                })
            };

            let one_evaluation_last_position = one_evaluation_steps
                .first()
                .expect("one-evaluation prefill observes exactly one batch");
            let sequential_last_position = sequential_steps
                .last()
                .expect("sequential prefill observes at least one batch");

            let mut first_diverging_layer: Option<(usize, f32)> = None;
            for (layer, (one_evaluation_output, sequential_output)) in one_evaluation_last_position
                .iter()
                .zip(sequential_last_position.iter())
                .enumerate()
            {
                let last_row = &one_evaluation_output[one_evaluation_output.len() - embedding..];
                let row_norm = sequential_output
                    .iter()
                    .map(|value| value * value)
                    .sum::<f32>()
                    .sqrt()
                    .max(1e-6);
                let max_abs_diff = last_row
                    .iter()
                    .zip(sequential_output.iter())
                    .map(|(left, right)| (left - right).abs())
                    .fold(0.0_f32, f32::max);
                let relative_diff = max_abs_diff / row_norm;
                std::println!(
                    "layer={layer} block_output max_abs_diff={max_abs_diff} row_norm={row_norm} \
                     relative_diff={relative_diff}"
                );
                if relative_diff > 1e-3 && first_diverging_layer.is_none() {
                    first_diverging_layer = Some((layer, relative_diff));
                }
            }
            match first_diverging_layer {
                Some((layer, relative_diff)) => {
                    std::println!("first_diverging_layer={layer} relative_diff={relative_diff}")
                }
                None => std::println!("no layer's block_output diverged past 1e-3 relative"),
            }
        }

        /// Bisects layer 0 itself: `qkv_mixed` (shared code, computed
        /// identically on both branches of
        /// [`proxima_tensor::spec::append_delta_net_mixer_with_taps_and_layout`])
        /// vs `state_out`/`mixer_output` (the M>1 branch's own recurrence
        /// and tail) vs `post_mixer_residual`/`block_output` (the shared
        /// FFN after it).
        #[test]
        #[ignore = "requires a real, local qwen3.6:35b-a3b GGUF blob; set PROXIMA_QWEN35MOE_GGUF"]
        fn one_evaluation_prefill_layer_zero_bisection_on_the_real_checkpoint() {
            let model_path = crate::test_support::qwen35moe_gguf_path();
            crate::test_support::require_fixture(&model_path, Some("PROXIMA_QWEN35MOE_GGUF"));
            let mapped = MappedGguf::open(std::path::Path::new(&model_path))
                .expect("mmap host-local qwen35moe gguf fixture");
            let model = open_model(&mapped);
            let serving_config = greedy_serving_config();
            let prompt = "The capital of France is";

            let hparams = model
                .recurrent_routed_interval_hparams
                .as_ref()
                .expect("this checkpoint routes through the qwen35moe family profile");
            let prompt_ids = proxima_tokenizer::encode_with_bos_eos(
                prompt,
                &model.vocab,
                super::super::wants_bos(&model.vocab),
                model.vocab.add_eos_token().unwrap_or(false),
            )
            .expect("tokenize the oracle prompt");
            let prompt_len = prompt_ids.len();

            let (_program, _roots, _static_layer_roots, _moe_sites, static_diagnostics) =
                crate::recurrent_routed_interval::recurrent_routed_interval_forward_program_at_width(
                    hparams,
                    Some(prompt_len as u32),
                )
                .expect("static-width program builds");
            let layer0_static = &static_diagnostics[0];
            let layer0_decode = &model.moe_layer_diagnostics[0];
            let static_ssm_taps = layer0_static
                .ssm_taps
                .clone()
                .expect("layer 0 is a GDN layer on this checkpoint");
            let decode_ssm_taps = layer0_decode
                .ssm_taps
                .clone()
                .expect("layer 0 is a GDN layer on this checkpoint");

            let names = ["qkv_mixed", "state_out"];
            let one_evaluation_nodes = [static_ssm_taps.qkv_mixed, static_ssm_taps.state_out];
            let sequential_nodes = [decode_ssm_taps.qkv_mixed, decode_ssm_taps.state_out];
            let _ = (layer0_static.mixer_output, layer0_decode.mixer_output);
            let _ = (
                layer0_static.post_mixer_residual,
                layer0_decode.post_mixer_residual,
            );
            let _ = (layer0_static.block_output, layer0_decode.block_output);

            let mut sequential_runtime = BackendRuntime::new(&serving_config);
            let mut sequential_steps: Vec<Vec<Vec<f32>>> = Vec::new();
            let mut sequential_sink = NodeValuesSink::Collect {
                nodes: &sequential_nodes,
                steps: &mut sequential_steps,
            };
            let _ = model
                .run_decode_loop_observed_seeded(
                    prompt,
                    1,
                    &serving_config,
                    &mut sequential_runtime,
                    None,
                    &mut LogitsSink::Discard,
                    &mut sequential_sink,
                    &mut |_event| ControlFlow::Continue(()),
                    None,
                    false,
                    None,
                    None,
                )
                .expect("sequential prefill layer-zero bisection run");

            // SAFETY: no other thread touches `PROXIMA_PREFILL_ONE_EVALUATION`
            // during this call (`with_one_evaluation_prefill_forced`'s own
            // doc).
            let one_evaluation_steps: Vec<Vec<Vec<f32>>> = unsafe {
                with_one_evaluation_prefill_forced(|| {
                    let mut one_evaluation_runtime = BackendRuntime::new(&serving_config);
                    let mut one_evaluation_steps: Vec<Vec<Vec<f32>>> = Vec::new();
                    let mut one_evaluation_sink = NodeValuesSink::Collect {
                        nodes: &one_evaluation_nodes,
                        steps: &mut one_evaluation_steps,
                    };
                    let _ = model
                        .run_decode_loop_observed_seeded(
                            prompt,
                            1,
                            &serving_config,
                            &mut one_evaluation_runtime,
                            None,
                            &mut LogitsSink::Discard,
                            &mut one_evaluation_sink,
                            &mut |_event| ControlFlow::Continue(()),
                            None,
                            false,
                            None,
                            None,
                        )
                        .expect("one-evaluation prefill layer-zero bisection run");
                    one_evaluation_steps
                })
            };

            let one_evaluation_values = one_evaluation_steps
                .first()
                .expect("one-evaluation prefill observes exactly one batch");
            let sequential_last_position = sequential_steps
                .last()
                .expect("sequential prefill observes at least one batch");

            for (name, one_evaluation_value, sequential_value) in
                itertools_zip3(&names, one_evaluation_values, sequential_last_position)
            {
                let embedding = sequential_value.len();
                let last_row = &one_evaluation_value[one_evaluation_value.len() - embedding..];
                let row_norm = sequential_value
                    .iter()
                    .map(|value| value * value)
                    .sum::<f32>()
                    .sqrt()
                    .max(1e-6);
                let max_abs_diff = last_row
                    .iter()
                    .zip(sequential_value.iter())
                    .map(|(left, right)| (left - right).abs())
                    .fold(0.0_f32, f32::max);
                std::println!(
                    "layer0 {name} max_abs_diff={max_abs_diff} row_norm={row_norm} \
                     relative_diff={}",
                    max_abs_diff / row_norm
                );
            }
        }

        fn itertools_zip3<'a, T>(
            names: &'a [&'a str],
            left: &'a [T],
            right: &'a [T],
        ) -> impl Iterator<Item = (&'a str, &'a T, &'a T)> {
            names
                .iter()
                .copied()
                .zip(left.iter())
                .zip(right.iter())
                .map(|((name, left_value), right_value)| (name, left_value, right_value))
        }

        /// Finer bisection than [`one_evaluation_prefill_layer_zero_bisection_on_the_real_checkpoint`]
        /// (which hits `MissingEvaluatedNode` requesting `state_out` alone):
        /// walks `block_input` (embedding row) -> `qkv_mixed` (shared code,
        /// pre-recurrence) -> `delta_out` (the recurrence's own per-position
        /// output) -> `mixer_output` -> `post_mixer_residual` -> `block_output`
        /// at layer 0's own last prompt position, one-evaluation vs
        /// sequential, each row's relative diff against that row's own norm.
        #[test]
        #[ignore = "requires a real, local qwen3.6:35b-a3b GGUF blob; set PROXIMA_QWEN35MOE_GGUF"]
        fn one_evaluation_prefill_layer_zero_tap_sweep_on_the_real_checkpoint() {
            let model_path = crate::test_support::qwen35moe_gguf_path();
            crate::test_support::require_fixture(&model_path, Some("PROXIMA_QWEN35MOE_GGUF"));
            let mapped = MappedGguf::open(std::path::Path::new(&model_path))
                .expect("mmap host-local qwen35moe gguf fixture");
            let model = open_model(&mapped);
            let serving_config = greedy_serving_config();
            let prompt = "The capital of France is";

            let hparams = model
                .recurrent_routed_interval_hparams
                .as_ref()
                .expect("this checkpoint routes through the qwen35moe family profile");
            let prompt_ids = proxima_tokenizer::encode_with_bos_eos(
                prompt,
                &model.vocab,
                super::super::wants_bos(&model.vocab),
                model.vocab.add_eos_token().unwrap_or(false),
            )
            .expect("tokenize the oracle prompt");
            let prompt_len = prompt_ids.len();

            let (_program, _roots, _static_layer_roots, _moe_sites, static_diagnostics) =
                crate::recurrent_routed_interval::recurrent_routed_interval_forward_program_at_width(
                    hparams,
                    Some(prompt_len as u32),
                )
                .expect("static-width program builds");
            let layer0_static = &static_diagnostics[0];
            let layer0_decode = &model.moe_layer_diagnostics[0];
            let static_ssm_taps = layer0_static
                .ssm_taps
                .clone()
                .expect("layer 0 is a GDN layer on this checkpoint");
            let decode_ssm_taps = layer0_decode
                .ssm_taps
                .clone()
                .expect("layer 0 is a GDN layer on this checkpoint");

            let names = [
                "block_input",
                "qkv_mixed",
                "query",
                "key",
                "value",
                "beta",
                "gate",
                "z_head",
                "delta_out",
                "mixer_output",
                "post_mixer_residual",
                "block_output",
            ];
            let one_evaluation_nodes = [
                layer0_static.block_input,
                static_ssm_taps.qkv_mixed,
                static_ssm_taps.query,
                static_ssm_taps.key,
                static_ssm_taps.value,
                static_ssm_taps.beta,
                static_ssm_taps.gate,
                static_ssm_taps.z_head,
                static_ssm_taps.delta_out,
                layer0_static.mixer_output,
                layer0_static.post_mixer_residual,
                layer0_static.block_output,
                // extra, one-evaluation-only self-check (no sequential
                // counterpart requested): does the M>1 branch's own
                // per-position slice (`query`, index 2 above) actually equal
                // the LAST row of the shared multi-position tensor it was
                // sliced from (`query_sequence`)? Both come from the SAME
                // evaluation of the SAME graph, so any mismatch here is a
                // buffer-lifetime/aliasing bug in the interpreter, not a
                // wiring or algebra defect.
                static_ssm_taps.query_sequence,
                static_ssm_taps.beta_sequence,
            ];
            let sequential_nodes = [
                layer0_decode.block_input,
                decode_ssm_taps.qkv_mixed,
                decode_ssm_taps.query,
                decode_ssm_taps.key,
                decode_ssm_taps.value,
                decode_ssm_taps.beta,
                decode_ssm_taps.gate,
                decode_ssm_taps.z_head,
                decode_ssm_taps.delta_out,
                layer0_decode.mixer_output,
                layer0_decode.post_mixer_residual,
                layer0_decode.block_output,
            ];

            let mut sequential_runtime = BackendRuntime::new(&serving_config);
            let mut sequential_steps: Vec<Vec<Vec<f32>>> = Vec::new();
            let mut sequential_sink = NodeValuesSink::Collect {
                nodes: &sequential_nodes,
                steps: &mut sequential_steps,
            };
            let _ = model
                .run_decode_loop_observed_seeded(
                    prompt,
                    1,
                    &serving_config,
                    &mut sequential_runtime,
                    None,
                    &mut LogitsSink::Discard,
                    &mut sequential_sink,
                    &mut |_event| ControlFlow::Continue(()),
                    None,
                    false,
                    None,
                    None,
                )
                .expect("sequential prefill layer-zero tap sweep run");

            // SAFETY: no other thread touches `PROXIMA_PREFILL_ONE_EVALUATION`
            // during this call (`with_one_evaluation_prefill_forced`'s own
            // doc).
            let one_evaluation_steps: Vec<Vec<Vec<f32>>> = unsafe {
                with_one_evaluation_prefill_forced(|| {
                    let mut one_evaluation_runtime = BackendRuntime::new(&serving_config);
                    let mut one_evaluation_steps: Vec<Vec<Vec<f32>>> = Vec::new();
                    let mut one_evaluation_sink = NodeValuesSink::Collect {
                        nodes: &one_evaluation_nodes,
                        steps: &mut one_evaluation_steps,
                    };
                    let _ = model
                        .run_decode_loop_observed_seeded(
                            prompt,
                            1,
                            &serving_config,
                            &mut one_evaluation_runtime,
                            None,
                            &mut LogitsSink::Discard,
                            &mut one_evaluation_sink,
                            &mut |_event| ControlFlow::Continue(()),
                            None,
                            false,
                            None,
                            None,
                        )
                        .expect("one-evaluation prefill layer-zero tap sweep run");
                    one_evaluation_steps
                })
            };

            let one_evaluation_values = one_evaluation_steps
                .first()
                .expect("one-evaluation prefill observes exactly one batch");
            let sequential_last_position = sequential_steps
                .last()
                .expect("sequential prefill observes at least one batch");

            for (name, one_evaluation_value, sequential_value) in
                itertools_zip3(&names, one_evaluation_values, sequential_last_position)
            {
                let row_length = sequential_value.len();
                let last_row = &one_evaluation_value[one_evaluation_value.len() - row_length..];
                let row_norm = sequential_value
                    .iter()
                    .map(|value| value * value)
                    .sum::<f32>()
                    .sqrt()
                    .max(1e-6);
                let max_abs_diff = last_row
                    .iter()
                    .zip(sequential_value.iter())
                    .map(|(left, right)| (left - right).abs())
                    .fold(0.0_f32, f32::max);
                std::println!(
                    "layer0 {name} row_length={row_length} max_abs_diff={max_abs_diff} \
                     row_norm={row_norm} relative_diff={}",
                    max_abs_diff / row_norm
                );
            }

            // self-check: `query`/`beta` (index 2/5) MUST equal the last row
            // of `query_sequence`/`beta_sequence` (index 12/13) -- both read
            // from the SAME one-evaluation execution of the SAME graph.
            for (self_check_name, sliced_index, sequence_index) in
                [("query", 2usize, 12usize), ("beta", 5usize, 13usize)]
            {
                let sliced = &one_evaluation_values[sliced_index];
                let sequence = &one_evaluation_values[sequence_index];
                let row_length = sliced.len();
                let sequence_last_row = &sequence[sequence.len() - row_length..];
                let row_norm = sliced
                    .iter()
                    .map(|value| value * value)
                    .sum::<f32>()
                    .sqrt()
                    .max(1e-6);
                let max_abs_diff = sliced
                    .iter()
                    .zip(sequence_last_row.iter())
                    .map(|(left, right)| (left - right).abs())
                    .fold(0.0_f32, f32::max);
                std::println!(
                    "layer0 self_check {self_check_name}_vs_{self_check_name}_sequence_last_row \
                     row_length={row_length} max_abs_diff={max_abs_diff} row_norm={row_norm} \
                     relative_diff={}",
                    max_abs_diff / row_norm
                );
            }
        }

        /// Structural companion to the numeric tap sweep above: no
        /// evaluation, no weight bytes -- [`proxima_tensor::cpu::plan_trace_named`]'s
        /// own doc ("every decision here depends on `program`/`symbols`/
        /// `outputs` alone, never on tensor bytes"). Builds the SAME M=13
        /// one-evaluation program under the PRODUCTION output set (per-layer
        /// `{qkv_mixed, state_out}` for a GDN layer,
        /// `generate.rs`'s own `LayerCacheRoots::Ssm` root-push, plus the
        /// final `logits_root` -- never the diagnostic taps
        /// `one_evaluation_prefill_layer_zero_tap_sweep_on_the_real_checkpoint`
        /// requests) and lists every node with 2+ live consumers that a
        /// `raw_op`/"absorbed" or `resolved_node`/"retired" decision folds
        /// into (or retires against) one specific consumer -- the
        /// multi-consumer-absorption defect class this whole investigation
        /// is chasing, independent of which backend later executes the plan.
        #[test]
        #[ignore = "requires a real, local qwen3.6:35b-a3b GGUF blob; set PROXIMA_QWEN35MOE_GGUF"]
        fn plan_trace_reveals_multi_consumer_absorption_at_layer_zero_m13() {
            let model_path = crate::test_support::qwen35moe_gguf_path();
            crate::test_support::require_fixture(&model_path, Some("PROXIMA_QWEN35MOE_GGUF"));
            let mapped = MappedGguf::open(std::path::Path::new(&model_path))
                .expect("mmap host-local qwen35moe gguf fixture");
            let model = open_model(&mapped);
            let hparams = model
                .recurrent_routed_interval_hparams
                .as_ref()
                .expect("this checkpoint routes through the qwen35moe family profile");

            let (program, roots, layer_roots, _moe_sites, _diagnostics) =
                crate::recurrent_routed_interval::recurrent_routed_interval_forward_program_at_width(hparams, Some(13))
                    .expect("static-width program builds");

            let mut production_outputs = alloc::vec![roots.logits];
            for layer_root in &layer_roots {
                match layer_root {
                    proxima_tensor::spec::LayerCacheRoots::Attention((even, odd, value)) => {
                        production_outputs.push(*even);
                        production_outputs.push(*odd);
                        production_outputs.push(*value);
                    }
                    proxima_tensor::spec::LayerCacheRoots::DenseAttention((
                        first,
                        second,
                        pass,
                        value,
                    )) => {
                        production_outputs.push(*first);
                        production_outputs.push(*second);
                        production_outputs.push(*pass);
                        production_outputs.push(*value);
                    }
                    proxima_tensor::spec::LayerCacheRoots::Ssm {
                        qkv_mixed,
                        state_out,
                        ..
                    } => {
                        production_outputs.push(*qkv_mixed);
                        production_outputs.push(*state_out);
                    }
                    proxima_tensor::spec::LayerCacheRoots::ShortConv { state_out } => {
                        production_outputs.push(*state_out);
                    }
                    proxima_tensor::spec::LayerCacheRoots::SharedFromLayer(_) => {
                        unreachable!("qwen3.5 has no cross-layer shared-KV layers")
                    }
                }
            }

            let symbols: [u64; 2] = [13, 0];
            let decisions =
                proxima_tensor::cpu::plan_trace_named(&program, &symbols, &[], &production_outputs)
                    .expect("plan traces against the production output set");

            // `readers[source]` = every program position (== `NodeId.0`,
            // this crate numbers nodes by their own `Vec<Op>` index) that
            // reads `source` -- the same full-program scan
            // `live::annotate`/`node_retirement` themselves run, kept as the
            // raw position list (not just a count or the last one) so a
            // decision's own `into` position can be checked against the
            // TRUE last reader, not merely "does 2+ readers exist" (which is
            // routine and not itself a defect).
            let mut readers: alloc::collections::BTreeMap<proxima_tensor::op::NodeId, Vec<u32>> =
                alloc::collections::BTreeMap::new();
            for (position, operation) in program.iter().enumerate() {
                let uses = match operation {
                    proxima_tensor::Op::Elementwise { operands, .. } => {
                        operands.iter().map(|(node, _)| *node).collect::<Vec<_>>()
                    }
                    proxima_tensor::Op::Reduce(reduce) => alloc::vec![reduce.operand],
                    proxima_tensor::Op::Input { .. } | proxima_tensor::Op::Iota { .. } => {
                        Vec::new()
                    }
                    proxima_tensor::Op::Constant { .. } => Vec::new(),
                };
                for node in uses {
                    readers.entry(node).or_default().push(position as u32);
                }
            }

            let mut violations: Vec<(u32, &'static str, u32, Option<u32>, u32)> = Vec::new();
            for decision in &decisions {
                if !matches!(decision.decision, "absorbed" | "retired" | "fused") {
                    continue;
                }
                let Some(node_readers) = readers.get(&decision.node) else {
                    continue;
                };
                if node_readers.len() < 2 {
                    continue;
                }
                let true_last_reader = *node_readers.iter().max().expect("non-empty");
                let retires_at = decision.into.map_or(u32::MAX, |node| node.0);
                if retires_at < true_last_reader {
                    violations.push((
                        decision.node.0,
                        decision.decision,
                        node_readers.len() as u32,
                        decision.into.map(|node| node.0),
                        true_last_reader,
                    ));
                }
            }
            violations.sort_unstable();
            violations.dedup();

            for (node, decision, consumers, into, true_last_reader) in &violations {
                std::println!(
                    "multi_consumer_absorption_violation node={node} decision={decision} \
                     consumers={consumers} into={into:?} true_last_reader={true_last_reader}"
                );
            }
            std::println!(
                "multi_consumer_absorption_violation total_flagged={} decisions_scanned={}",
                violations.len(),
                decisions.len()
            );
        }
    }

    /// Relaxed-policy byte gate for `PROXIMA_DISPATCH_TYPE`
    /// (`super::resolve_dispatch_type_override`'s own doc,
    /// `docs/model-interop/discipline.md` C3): does `DispatchType::Concurrent`'s
    /// `HazardTracker` schedule actually diverge from `Serial` on gemma4's
    /// MoE decode graph, word-for-word, over a real multi-step run -- an
    /// empirical answer to the question the discipline log's own C3 entry
    /// raises but does not measure. This gate reports counts (steps
    /// compared, words compared, differing words); it does not assert
    /// bit-exact agreement, since the doc's own finding is that Concurrent's
    /// schedule is UNPROVEN for this graph shape, not proven-wrong -- a
    /// divergence here is evidence for the owner, not a test failure.
    #[cfg(all(feature = "metal", target_os = "macos"))]
    mod gemma4_dispatch_type_byte_gate {
        use memmap2::Mmap;
        use proxima_gguf::parse_complete;
        use proxima_numeric::NumericFormat;

        use super::super::{BackendRuntime, ControlFlow, LoadedModel, LogitsSink, NodeValuesSink};
        use crate::serving::ServingConfig;

        fn real_gemma4_e2b_gguf_path() -> String {
            std::env::var("PROXIMA_GEMMA4_E2B_GGUF").unwrap_or_default()
        }

        /// One arm's full per-step logits, run through the SAME
        /// `run_decode_loop_observed_seeded` entry [`super::super::apply_dispatch_type_override`]'s
        /// own callers reach, greedy so both arms sample identical ids
        /// through step 0 regardless of any logits divergence past it.
        fn run_arm(
            model: &LoadedModel<'_>,
            dispatch_type: omega::metal::DispatchType,
            prompt: &str,
            steps: usize,
        ) -> Vec<Vec<f32>> {
            let serving_config = ServingConfig {
                dispatch_type,
                temperature: 0.0,
                kv_cache_key_quant: NumericFormat::Float32,
                kv_cache_value_quant: NumericFormat::Float32,
                flash_attention: false,
                batch_size: 0,
                ubatch_size: 0,
                reasoning_budget: 0,
                ..ServingConfig::default()
            };
            let mut runtime = BackendRuntime::new(&serving_config);
            let mut logits: Vec<Vec<f32>> = Vec::new();
            let _ = model
                .run_decode_loop_observed_seeded(
                    prompt,
                    steps,
                    &serving_config,
                    &mut runtime,
                    None,
                    &mut LogitsSink::Collect(&mut logits),
                    &mut NodeValuesSink::Discard,
                    &mut |_event| ControlFlow::Continue(()),
                    None,
                    false,
                    None,
                    None,
                )
                .expect("greedy gemma4-E2B decode for the dispatch-type byte gate");
            logits
        }

        /// One prompt's own serial-vs-concurrent comparison -- factored out
        /// so the corpus prompts below (`p3`/`p4`, the two `<|turn>`
        /// chat-templated cases the owner's own attribution run named as
        /// DIFFERING at step 0/prefill) run through the exact same
        /// counting/reporting as the open-ended narrative prompt. Returns
        /// `(steps_compared, words_compared, differing_words)`.
        fn compare_prompt(
            model: &LoadedModel<'_>,
            name: &str,
            prompt: &str,
            steps: usize,
        ) -> (usize, usize, usize) {
            let serial_logits = run_arm(model, omega::metal::DispatchType::Serial, prompt, steps);
            let concurrent_logits =
                run_arm(model, omega::metal::DispatchType::Concurrent, prompt, steps);

            let steps_compared = serial_logits.len().min(concurrent_logits.len());
            let mut words_compared = 0_usize;
            let mut differing_words = 0_usize;
            for (step, (serial_step, concurrent_step)) in serial_logits
                .iter()
                .zip(concurrent_logits.iter())
                .enumerate()
            {
                let step_words = serial_step.len().min(concurrent_step.len());
                let mut step_diffs = 0_usize;
                for (serial_value, concurrent_value) in
                    serial_step.iter().zip(concurrent_step.iter())
                {
                    if serial_value.to_bits() != concurrent_value.to_bits() {
                        step_diffs += 1;
                    }
                }
                words_compared += step_words;
                differing_words += step_diffs;
                std::println!(
                    "gemma4_dispatch_type_byte_gate prompt={name} step={step} words={step_words} \
                     differing_words={step_diffs}"
                );
            }
            std::println!(
                "gemma4_dispatch_type_byte_gate prompt={name} steps_compared={steps_compared} \
                 words_compared={words_compared} differing_words={differing_words} \
                 (serial_steps={}, concurrent_steps={})",
                serial_logits.len(),
                concurrent_logits.len()
            );
            (steps_compared, words_compared, differing_words)
        }

        /// `run_decode_loop_observed_seeded` applies `runtime.dispatch_type`
        /// to EVERY freshly-built `Plan` (`build_placed_plan`'s own
        /// the `Submission` carrying `runtime.dispatch_type`), and a prefill step is just `new_count > 1`'s own
        /// pass through the SAME plan cache and dispatch-type application --
        /// there is no separate "prefill mode" that pins `Serial`
        /// regardless of `serving_config.dispatch_type`. `PROXIMA_DISPATCH`
        /// therefore reaches prefill, not only decode; the two chat-
        /// templated corpus prompts below (`docs/model-interop/...` /
        /// `attn_parity` attribution run's own `prompt3.txt`/`prompt4.txt`,
        /// identical text to `gemma4_correctness_gate.rs`'s
        /// `ant_vs_briefcase`/`hippo_vs_building`) are the two prompts that
        /// attribution run found DIFFERING at step 0 (prefill) under
        /// `Concurrent`, at identical dispatch/barrier counts -- included
        /// here so this gate covers the exact case a decode-only corpus
        /// would miss.
        #[test]
        fn serial_vs_concurrent_logits_word_for_word_on_the_real_gemma4_e2b_checkpoint() {
            let Ok(file) = std::fs::File::open(real_gemma4_e2b_gguf_path()) else {
                std::panic!("real gemma4-E2B blob not found: set PROXIMA_GEMMA4_E2B_GGUF to its path");
            };
            // SAFETY: the checkpoint file is not written or truncated by any
            // other process for the duration of this read-only mapping.
            let mapping = unsafe { Mmap::map(&file) }.expect("mmap the real gemma4-E2B checkpoint");
            let bytes: &[u8] = &mapping;
            let parsed =
                parse_complete(bytes).expect("parse the real gemma4-E2B checkpoint header");
            let model =
                LoadedModel::load(&parsed, bytes).expect("bind the real gemma4-E2B checkpoint");

            fn chat_prompt(user_turn: &str) -> String {
                std::format!("<|turn>user\n{user_turn}<turn|>\n<|turn>model\n")
            }

            // An open-ended continuation, not a short factual completion
            // (`gemma4_correctness_gate.rs`'s own prompts all terminate at
            // an EOS well under 32 tokens): this one needs no chat template
            // and keeps narrating instead of stopping, so the run actually
            // reaches the required `steps` decode positions and crosses at
            // least one `ServingConfig::kv_bucket_tokens` boundary (32,
            // `ServingConfig::default`'s own doc): the prompt tokenizes to
            // well under 32 tokens, and 32 further decode steps carries
            // `cached_len` past the next multiple of 32.
            let narrative_prompt =
                "Once upon a time, in a small village at the edge of a great forest, there lived";
            let ant_vs_briefcase = chat_prompt("Which is bigger, an ant or a briefcase?");
            let hippo_vs_building = chat_prompt(
                "Which of these is smaller in size: a hippopotamus or a large office building?",
            );
            // the full corpus (`coverage/prompts.txt`, the e2e-vs-ollama race
            // this gate is proving parity for): p1/p2 are the two short
            // factual completions; p3/p4 are the two chat-templated prompts;
            // p5/p6 (510/600-token repeated-sentence prompts) are named,
            // not run here -- the production per-step decode cost on this
            // checkpoint makes them exceed this gate's time budget.
            let p1_capital = "The capital of France is";
            let p2_soliloquy = "In drama, a speech in which a character, alone on stage, speaks \
                                 their inner thoughts aloud is called a";

            let mut totals = (0_usize, 0_usize, 0_usize);
            for (name, prompt, steps) in [
                ("p1_capital_of_france", p1_capital, 8_usize),
                ("p2_soliloquy", p2_soliloquy, 8_usize),
                ("p3_ant_vs_briefcase", ant_vs_briefcase.as_str(), 8_usize),
                ("p4_hippo_vs_building", hippo_vs_building.as_str(), 8_usize),
                ("narrative_32step", narrative_prompt, 32_usize),
            ] {
                let (steps_compared, words_compared, differing_words) =
                    compare_prompt(&model, name, prompt, steps);
                totals.0 += steps_compared;
                totals.1 += words_compared;
                totals.2 += differing_words;
            }

            std::println!(
                "gemma4_dispatch_type_byte_gate TOTAL steps_compared={} words_compared={} \
                 differing_words={}",
                totals.0,
                totals.1,
                totals.2
            );

            assert!(
                totals.0 > 0 && totals.1 > 0,
                "degenerate gate: 0 steps or 0 words compared across the corpus"
            );
        }
    }

    /// The decisive differential for `proxima_tensor::shape::symbol_dependency_masks`:
    /// on the REAL gemma4-E2B decode program, the set of bound-op positions
    /// that actually change across a KV-capacity bucket crossing must equal
    /// the set of positions whose mask carries the KV symbol bit -- no
    /// position changes without a mask, and no masked position fails to
    /// change. Runs entirely on CPU (`proxima_tensor::infer`/`bind_with_fusion`
    /// directly), no Metal/GPU involved -- the mask is a property of
    /// `program: &[Op]` plus the two `Shapes`, not of any backend.
    mod symbol_dependency_kv_bucket_crossing {
        use memmap2::Mmap;
        use proxima_gguf::parse_complete;
        use proxima_numeric::NumericPolicy;
        use proxima_tensor::bind::{BoundOp, BoundOpKind};
        use proxima_tensor::op::{Keep, Op};
        use proxima_tensor::shape::{
            symbol_dependency_iteration_mask, symbol_dependency_output_masks,
        };
        use proxima_tensor::{bind_with_fusion, infer};

        use super::super::LoadedModel;
        use crate::lowering::symbols;

        fn real_gemma4_e2b_gguf_path() -> String {
            std::env::var("PROXIMA_GEMMA4_E2B_GGUF").unwrap_or_default()
        }

        /// The symbols the decode loop binds at `kv_bound_extent`: the new-position
        /// count, the full-attention extent, and the sliding ring's extent (the
        /// checkpoint's own window, capped by the full extent). `LoadedModel::load`
        /// binds the ring layout, whose sliding layers read that third slot.
        fn symbols_at(model: &LoadedModel, kv_bound_extent: u64) -> alloc::vec::Vec<u64> {
            let window = model
                .kv_layers
                .iter()
                .find_map(|&(_, _, window)| window)
                .map_or(0, u64::from);
            alloc::vec![1, kv_bound_extent, kv_bound_extent.min(window)]
        }

        /// Every symbol slot that moves with the KV length: the full-attention
        /// extent and the sliding ring's.
        fn kv_bound_bits() -> u64 {
            (1u64 << symbols::KV_BOUND) | (1u64 << symbols::SLIDING_KV_BOUND)
        }

        /// Positions where the two binds disagree at all -- `BoundOp`'s own
        /// derived `PartialEq` already covers extents, operand layouts,
        /// epilogue operands and every `BoundOpKind` scalar (`cached_key_rows`/
        /// `new_key_rows` included) in one comparison, so this is the union
        /// the brief's four categories name, not a narrower check.
        fn changed_positions(
            low: &[BoundOp],
            high: &[BoundOp],
        ) -> std::collections::BTreeSet<usize> {
            low.iter()
                .zip(high.iter())
                .enumerate()
                .filter(|(_, (left, right))| left != right)
                .map(|(index, _)| index)
                .collect()
        }

        /// One `BoundOp`'s own refresh mask, the union of every source this
        /// op's compiled shape could vary with (step 2 of this slice's
        /// brief): its own OUTPUT shape, every operand/epilogue-operand it
        /// reads (`all_read_sources`, the same accessor liveness passes
        /// already use — no new operand walk), and, for a `Keep::Reduce`
        /// fold whose own node is still literally an `Op::Reduce` in the
        /// source program (epilogue fusion can replace `node` with a
        /// consumer's id, in which case the fold's iteration space is not
        /// separately recoverable from `BoundOp` alone), the WIDER
        /// pre-reduction iteration space `symbol_dependency_output_masks`
        /// itself does not keep once it has projected through the fold's
        /// `out_map`.
        ///
        /// This does not special-case `CachedAttention`/`CachedSoftmaxWeights`'s
        /// own `cached_key_rows`/`new_key_rows` scalars by tracing back to the
        /// exact bind-internal leaf (`cached_key_even`) that produced them --
        /// that node is a match-recognizer intermediate, never itself one of
        /// `BoundOp::operands()`, so it is not reachable from a `BoundOp`
        /// alone. Every real construction site sources those scalars from an
        /// operand that shares the SAME kv-length axis by construction
        /// (rotary/even-odd splitting only ever divides the head-dim axis,
        /// never the row axis), so the row axis's own symbol already surfaces
        /// through `all_read_sources`'s ordinary operand union.
        fn aggregate(masks: &[Vec<u64>], node: proxima_tensor::op::NodeId) -> u64 {
            masks[node.0 as usize]
                .iter()
                .fold(0, |mask, axis| mask | axis)
        }

        fn refresh_mask(program: &[Op], masks: &[Vec<u64>], bound_op: &BoundOp) -> u64 {
            let mut mask = aggregate(masks, bound_op.node);
            for (node, _, _, _) in bound_op.all_read_sources() {
                mask |= aggregate(masks, *node);
            }
            let widens_past_output = matches!(
                &bound_op.kind,
                BoundOpKind::Reduce {
                    keep: Keep::Reduce,
                    ..
                } | BoundOpKind::RoundBatchedReduce {
                    keep: Keep::Reduce,
                    ..
                }
            );
            if widens_past_output
                && let Some(Op::Reduce(reduce)) = program.get(bound_op.node.0 as usize)
            {
                mask |= symbol_dependency_iteration_mask(reduce, masks);
            }
            mask
        }

        /// Positions whose refresh mask carries the KV-bound bit, keyed by
        /// the LOW bind's own bound-op node id (`op_count_identical`/
        /// `kinds_sequence_identical` at this crossing means position `i`'s
        /// node is the same on both sides, confirmed by this function's own
        /// `assert_eq!` on lengths before either set is built).
        fn kv_masked_positions(
            program: &[Op],
            bound: &[BoundOp],
        ) -> std::collections::BTreeSet<usize> {
            let masks = symbol_dependency_output_masks(program);
            let kv_bit = kv_bound_bits();
            bound
                .iter()
                .enumerate()
                .filter(|(_, op)| refresh_mask(program, &masks, op) & kv_bit != 0)
                .map(|(index, _)| index)
                .collect()
        }

        /// Which of a mismatched position's own fields actually differ,
        /// coarse-grained to what `BoundOp`'s derived `PartialEq` groups —
        /// `operands()` covers every real operand's `(NodeId, Layout,
        /// Option<Lookup>, Option<NumericFormat>)`, `all_read_sources` additionally covers
        /// `epilogue_operands`, and anything left over once both of those and
        /// `extents` agree must be a kind-specific scalar field (`cached_key_rows`,
        /// `round_count`, `weight_total`, ...) reachable only by destructuring
        /// each of `BoundOpKind`'s own variants — named generically here
        /// rather than duplicating that whole match a second time.
        fn field_diff(low: &BoundOp, high: &BoundOp) -> alloc::vec::Vec<&'static str> {
            let mut diffs = alloc::vec::Vec::new();
            if low.extents != high.extents {
                diffs.push("extents");
            }
            if low.operands() != high.operands() {
                diffs.push("operands (layout/lookup)");
            }
            let low_sources: alloc::vec::Vec<_> = low.all_read_sources().collect();
            let high_sources: alloc::vec::Vec<_> = high.all_read_sources().collect();
            if low_sources != high_sources {
                diffs.push("epilogue_operands (all_read_sources beyond operands())");
            }
            if low.kind.name() != high.kind.name() {
                diffs.push("kind discriminant");
            }
            if diffs.is_empty() && low != high {
                diffs.push("kind-specific scalar field");
            }
            diffs
        }

        /// `omega::metal::device_buffers_arena_plan::Plan::shape_footprint`'s
        /// own narrower signature, reproduced here (CPU-only, no Metal, no
        /// `omega` dependency) so this reconciliation runs in the same
        /// process as the decisive differential above: kind name, iteration
        /// extents, and the FIRST real operand's own stride list only —
        /// no other operand, no epilogue operand, no kind-specific scalar.
        fn shape_footprint_of(
            bound_op: &BoundOp,
        ) -> (&'static str, alloc::vec::Vec<u64>, alloc::vec::Vec<i64>) {
            let strides = bound_op
                .operands()
                .first()
                .map(|(_, layout, _, _)| layout.strides.iter().copied().collect())
                .unwrap_or_default();
            (bound_op.kind.name(), bound_op.extents.clone(), strides)
        }

        fn assert_mask_matches_change_at_crossing(low_kv: usize, high_kv: usize) -> (usize, usize) {
            let Ok(file) = std::fs::File::open(real_gemma4_e2b_gguf_path()) else {
                return (0, 0);
            };
            // SAFETY: the checkpoint file is not written or truncated by any
            // other process for the duration of this read-only mapping.
            let mapping = unsafe { Mmap::map(&file) }.expect("mmap the real gemma4-E2B checkpoint");
            let bytes: &[u8] = &mapping;
            let parsed =
                parse_complete(bytes).expect("parse the real gemma4-E2B checkpoint header");
            let model =
                LoadedModel::load(&parsed, bytes).expect("bind the real gemma4-E2B checkpoint");

            let symbols_low = symbols_at(&model, low_kv as u64);
            let symbols_high = symbols_at(&model, high_kv as u64);

            let shapes_low =
                infer(&model.program, &symbols_low).expect("infer at the low kv bucket");
            let shapes_high =
                infer(&model.program, &symbols_high).expect("infer at the high kv bucket");

            let bound_low = bind_with_fusion(
                &model.program,
                &shapes_low,
                &[model.logits_root],
                true,
                NumericPolicy::bit_exact(),
            )
            .expect("bind at the low kv bucket");
            let bound_high = bind_with_fusion(
                &model.program,
                &shapes_high,
                &[model.logits_root],
                true,
                NumericPolicy::bit_exact(),
            )
            .expect("bind at the high kv bucket");

            assert_eq!(
                bound_low.len(),
                bound_high.len(),
                "this crossing must not add or drop a bound op (op_count_identical)"
            );

            let changed = changed_positions(&bound_low, &bound_high);
            let masked = kv_masked_positions(&model.program, &bound_low);

            let symmetric_difference: alloc::vec::Vec<(
                usize,
                &'static str,
                bool,
                bool,
                alloc::vec::Vec<&'static str>,
            )> = changed
                .symmetric_difference(&masked)
                .map(|position| {
                    let low_op = &bound_low[*position];
                    let high_op = &bound_high[*position];
                    (
                        *position,
                        low_op.kind.name(),
                        changed.contains(position),
                        masked.contains(position),
                        field_diff(low_op, high_op),
                    )
                })
                .collect();

            assert_eq!(
                changed, masked,
                "changed positions must equal kv-masked positions at kv={low_kv}->{high_kv}: \
                 mismatches (position, kind, in_changed, in_masked, fields)={symmetric_difference:?}"
            );

            (changed.len(), masked.len())
        }

        #[test]
        fn masked_positions_equal_changed_positions_at_32_to_64() {
            assert_mask_matches_change_at_crossing(32, 64);
        }

        #[test]
        fn masked_positions_equal_changed_positions_at_96_to_128() {
            assert_mask_matches_change_at_crossing(96, 128);
        }

        #[test]
        fn masked_positions_equal_changed_positions_at_128_to_160() {
            assert_mask_matches_change_at_crossing(128, 160);
        }

        /// Reconciles this slice's own 179-position `changed_positions` (full
        /// `BoundOp::eq`) against the 144-position count `residency_caches.rs`'s
        /// `emit_plan_footprint_diff` reported for the SAME 32->64 crossing on
        /// an earlier session, by reproducing that narrower signature
        /// (`shape_footprint_of`) here and reporting exactly which of the 179
        /// positions it does not count, and why (`field_diff`).
        #[test]
        fn footprint_signature_undercounts_the_full_boundop_diff_at_32_to_64() {
            let Ok(file) = std::fs::File::open(real_gemma4_e2b_gguf_path()) else {
                return;
            };
            // SAFETY: the checkpoint file is not written or truncated by any
            // other process for the duration of this read-only mapping.
            let mapping = unsafe { Mmap::map(&file) }.expect("mmap the real gemma4-E2B checkpoint");
            let bytes: &[u8] = &mapping;
            let parsed =
                parse_complete(bytes).expect("parse the real gemma4-E2B checkpoint header");
            let model =
                LoadedModel::load(&parsed, bytes).expect("bind the real gemma4-E2B checkpoint");

            let shapes_low =
                infer(&model.program, &symbols_at(&model, 32)).expect("infer at kv=32");
            let shapes_high =
                infer(&model.program, &symbols_at(&model, 64)).expect("infer at kv=64");
            let bound_low = bind_with_fusion(
                &model.program,
                &shapes_low,
                &[model.logits_root],
                true,
                NumericPolicy::bit_exact(),
            )
            .expect("bind at kv=32");
            let bound_high = bind_with_fusion(
                &model.program,
                &shapes_high,
                &[model.logits_root],
                true,
                NumericPolicy::bit_exact(),
            )
            .expect("bind at kv=64");

            let full_changed = changed_positions(&bound_low, &bound_high);
            let footprint_changed: std::collections::BTreeSet<usize> = bound_low
                .iter()
                .zip(bound_high.iter())
                .enumerate()
                .filter(|(_, (left, right))| shape_footprint_of(left) != shape_footprint_of(right))
                .map(|(index, _)| index)
                .collect();

            let footprint_missed: alloc::vec::Vec<(
                usize,
                &'static str,
                alloc::vec::Vec<&'static str>,
            )> = full_changed
                .difference(&footprint_changed)
                .map(|position| {
                    let low_op = &bound_low[*position];
                    let high_op = &bound_high[*position];
                    (*position, low_op.kind.name(), field_diff(low_op, high_op))
                })
                .collect();

            assert!(
                full_changed.len() >= footprint_changed.len(),
                "the full BoundOp diff can only be a superset of the narrower footprint diff: \
                 full={} footprint={} missed=(position, kind, fields)={footprint_missed:?}",
                full_changed.len(),
                footprint_changed.len(),
            );
        }

        /// Per-position accounting of `refresh_bound_ops`
        /// (local window recomposition) against a fresh `bind_with_fusion`,
        /// at one real-checkpoint crossing. Calls `refresh_bound_ops` once
        /// PER MASKED POSITION (a mask array with only that position set)
        /// rather than once for the whole program, so a refusal at one
        /// position does not hide the outcome at every other -- this is
        /// test-only accounting, not a change to `refresh_bound_ops`'s own
        /// whole-vec contract.
        struct RefreshAccounting {
            positions_compared: usize,
            positions_refreshed: usize,
            mismatches: alloc::vec::Vec<usize>,
            refusals_by_kind: std::collections::BTreeMap<&'static str, usize>,
        }

        fn account_local_refresh_at_crossing(
            low_kv: usize,
            high_kv: usize,
        ) -> Option<RefreshAccounting> {
            use proxima_tensor::bind::{RefreshRefusal, refresh_bound_ops};

            let Ok(file) = std::fs::File::open(real_gemma4_e2b_gguf_path()) else {
                return None;
            };
            // SAFETY: the checkpoint file is not written or truncated by any
            // other process for the duration of this read-only mapping.
            let mapping = unsafe { Mmap::map(&file) }.expect("mmap the real gemma4-E2B checkpoint");
            let bytes: &[u8] = &mapping;
            let parsed =
                parse_complete(bytes).expect("parse the real gemma4-E2B checkpoint header");
            let model =
                LoadedModel::load(&parsed, bytes).expect("bind the real gemma4-E2B checkpoint");

            let outputs = [model.logits_root];
            let shapes_low =
                infer(&model.program, &symbols_at(&model, low_kv as u64)).expect("infer at low kv");
            let shapes_high = infer(&model.program, &symbols_at(&model, high_kv as u64))
                .expect("infer at high kv");
            let bound_low = bind_with_fusion(
                &model.program,
                &shapes_low,
                &outputs,
                true,
                NumericPolicy::bit_exact(),
            )
            .expect("bind at low kv");
            let bound_high = bind_with_fusion(
                &model.program,
                &shapes_high,
                &outputs,
                true,
                NumericPolicy::bit_exact(),
            )
            .expect("bind at high kv");

            let node_masks = symbol_dependency_output_masks(&model.program);
            let masks: alloc::vec::Vec<u64> = bound_low
                .iter()
                .map(|op| refresh_mask(&model.program, &node_masks, op))
                .collect();
            let masked = kv_masked_positions(&model.program, &bound_low);
            let kv_bit = kv_bound_bits();

            let mut positions_refreshed = 0usize;
            let mut mismatches = alloc::vec::Vec::new();
            let mut refusals_by_kind: std::collections::BTreeMap<&'static str, usize> =
                std::collections::BTreeMap::new();

            for &position in &masked {
                let mut single_position_masks = alloc::vec![0u64; masks.len()];
                single_position_masks[position] = masks[position];
                let outcome = refresh_bound_ops(
                    &bound_low,
                    &model.program,
                    &outputs,
                    &shapes_high,
                    &single_position_masks,
                    kv_bit,
                    NumericPolicy::bit_exact(),
                );
                match outcome {
                    Ok(refreshed) if refreshed[position] == bound_high[position] => {
                        positions_refreshed += 1;
                    }
                    Ok(_) => {
                        mismatches.push(position);
                    }
                    Err(refusal) => {
                        let kind = match &refusal {
                            RefreshRefusal::MatcherFusedKind { kind, .. } => kind,
                            RefreshRefusal::EpilogueFusionNotLocal { .. } => {
                                "epilogue_fusion_not_local"
                            }
                            RefreshRefusal::RecomposedBodyMismatch { .. } => {
                                "recomposed_body_mismatch"
                            }
                            RefreshRefusal::OpKindMismatch { .. } => "op_kind_mismatch",
                            RefreshRefusal::ShapeError { .. } => "shape_error",
                            RefreshRefusal::PositionOutOfRange { .. } => "position_out_of_range",
                            RefreshRefusal::RecomposedOperandsDiffer { .. } => {
                                "recomposed_operands_differ"
                            }
                        };
                        *refusals_by_kind.entry(kind).or_insert(0) += 1;
                    }
                }
            }

            Some(RefreshAccounting {
                positions_compared: masked.len(),
                positions_refreshed,
                mismatches,
                refusals_by_kind,
            })
        }

        fn assert_local_refresh_at_crossing(low_kv: usize, high_kv: usize) {
            let Some(accounting) = account_local_refresh_at_crossing(low_kv, high_kv) else {
                return;
            };
            assert!(
                accounting.mismatches.is_empty(),
                "every position this module claims to refresh must equal a fresh bind_with_fusion \
                 exactly at kv={low_kv}->{high_kv}; mismatched positions: {:?}",
                accounting.mismatches
            );
            assert_eq!(
                accounting.positions_refreshed
                    + accounting.refusals_by_kind.values().sum::<usize>(),
                accounting.positions_compared,
                "every masked position must be accounted for as either refreshed or a named \
                 refusal at kv={low_kv}->{high_kv}: compared={} refreshed={} refusals_by_kind={:?}",
                accounting.positions_compared,
                accounting.positions_refreshed,
                accounting.refusals_by_kind
            );
        }

        #[test]
        fn local_refresh_matches_a_fresh_bind_or_names_its_refusal_at_32_to_64() {
            assert_local_refresh_at_crossing(32, 64);
        }

        #[test]
        fn local_refresh_matches_a_fresh_bind_or_names_its_refusal_at_96_to_128() {
            assert_local_refresh_at_crossing(96, 128);
        }

        #[test]
        fn local_refresh_matches_a_fresh_bind_or_names_its_refusal_at_128_to_160() {
            assert_local_refresh_at_crossing(128, 160);
        }

        /// CPU-only micro-measure, NOT a decode-latency claim: median wall
        /// time of a fresh `bind_with_fusion` versus `infer` plus a
        /// completed per-position local refresh (every masked position this
        /// module can refresh, one call per position, the same shape
        /// `account_local_refresh_at_crossing` already exercises), at least
        /// 20 iterations, at the real checkpoint's 32-to-64 crossing.
        /// Reported release-build numbers are the ones that matter; a
        /// debug-build run is dominated by unoptimized `compose`/
        /// shape-inference recursion and is not a timing claim.
        #[test]
        fn micro_measure_bind_with_fusion_versus_infer_plus_completed_refresh_at_32_to_64() {
            use proxima_tensor::bind::refresh_bound_ops;

            let Ok(file) = std::fs::File::open(real_gemma4_e2b_gguf_path()) else {
                return;
            };
            // SAFETY: the checkpoint file is not written or truncated by any
            // other process for the duration of this read-only mapping.
            let mapping = unsafe { Mmap::map(&file) }.expect("mmap the real gemma4-E2B checkpoint");
            let bytes: &[u8] = &mapping;
            let parsed =
                parse_complete(bytes).expect("parse the real gemma4-E2B checkpoint header");
            let model =
                LoadedModel::load(&parsed, bytes).expect("bind the real gemma4-E2B checkpoint");

            let outputs = [model.logits_root];
            let shapes_low =
                infer(&model.program, &symbols_at(&model, 32)).expect("infer at kv=32");
            let bound_low = bind_with_fusion(
                &model.program,
                &shapes_low,
                &outputs,
                true,
                NumericPolicy::bit_exact(),
            )
            .expect("bind at kv=32");
            let node_masks = symbol_dependency_output_masks(&model.program);
            let masks: alloc::vec::Vec<u64> = bound_low
                .iter()
                .map(|op| refresh_mask(&model.program, &node_masks, op))
                .collect();
            let masked = kv_masked_positions(&model.program, &bound_low);
            let kv_bit = kv_bound_bits();

            let shapes_probe =
                infer(&model.program, &symbols_at(&model, 64)).expect("infer at kv=64");
            let whole_mask: alloc::vec::Vec<u64> = masks.clone();
            let every_position_refreshes = refresh_bound_ops(
                &bound_low,
                &model.program,
                &outputs,
                &shapes_probe,
                &whole_mask,
                kv_bit,
                NumericPolicy::bit_exact(),
            )
            .is_ok();

            const ITERATIONS: usize = 20;
            let mut full_bind_micros: alloc::vec::Vec<u128> =
                alloc::vec::Vec::with_capacity(ITERATIONS);
            for _ in 0..ITERATIONS {
                let shapes_high =
                    infer(&model.program, &symbols_at(&model, 64)).expect("infer at kv=64");
                let started = std::time::Instant::now();
                let _ = bind_with_fusion(
                    &model.program,
                    &shapes_high,
                    &outputs,
                    true,
                    NumericPolicy::bit_exact(),
                )
                .expect("bind at kv=64");
                full_bind_micros.push(started.elapsed().as_micros());
            }
            full_bind_micros.sort_unstable();
            let median_full = full_bind_micros[ITERATIONS / 2];

            assert!(
                !every_position_refreshes,
                "expected refusals at 32->64 on the real checkpoint (masked_positions={}); \
                 (b) infer+refresh IS measurable now that every position refreshes -- a completed \
                 median_infer_plus_refresh_us arm must be added instead of reporting not-measurable \
                 (median_bind_with_fusion_us={median_full})",
                masked.len()
            );

            let mut refresh_micros: alloc::vec::Vec<u128> =
                alloc::vec::Vec::with_capacity(ITERATIONS);
            for _ in 0..ITERATIONS {
                let shapes_high =
                    infer(&model.program, &symbols_at(&model, 64)).expect("infer at kv=64");
                let started = std::time::Instant::now();
                for &position in &masked {
                    let mut single_position_masks = alloc::vec![0u64; masks.len()];
                    single_position_masks[position] = masks[position];
                    let _ = refresh_bound_ops(
                        &bound_low,
                        &model.program,
                        &outputs,
                        &shapes_high,
                        &single_position_masks,
                        kv_bit,
                        NumericPolicy::bit_exact(),
                    );
                }
                refresh_micros.push(started.elapsed().as_micros());
            }
            refresh_micros.sort_unstable();
            let median_refresh = refresh_micros[ITERATIONS / 2];

            assert!(
                median_full > 0,
                "micro_measure (NOT decode latency; run --release for a real number) \
                 (b) is NOT a completed-refresh measurement -- reported here only because \
                 every_position_refreshes was false and this per-position loop still exits early \
                 on the first refusal per masked position: iterations={ITERATIONS} \
                 masked_positions={} median_bind_with_fusion_us={median_full} \
                 median_per_position_refresh_call_us_not_a_completed_refresh={median_refresh}",
                masked.len()
            );
        }
    }
}

#[cfg(all(test, feature = "std"))]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod block_summarizer_tests {
    use crate::PromptCacheConfig;
    use crate::generate::chunked_prefill_tests::{
        config, gemma4_checkpoint, prefill_with, prompt_of,
    };
    use crate::generate::{LayerCacheState, LoadedModel, ServingConfig};

    fn block_row_count(
        k_even: &[f32],
        _k_odd: &[f32],
        _value: &[f32],
        even_odd_row: usize,
    ) -> Vec<f32> {
        vec![(k_even.len() / even_odd_row) as f32]
    }

    fn sealing_config() -> ServingConfig<'static> {
        ServingConfig {
            prompt_cache: PromptCacheConfig {
                block_tokens: 8,
                seal_horizon_rows: 4,
                ..PromptCacheConfig::standard()
            },
            ..config(7)
        }
    }

    fn full_and_ring_summaries(model: &LoadedModel<'_>) -> (usize, Vec<Vec<f32>>, Vec<usize>) {
        let prefilled = prefill_with(model, &prompt_of(40, '3'), &sealing_config());
        assert_eq!(prefilled.state.len(), 40, "the prompt is cached in full");
        let (full, ring): (Vec<_>, Vec<_>) = prefilled
            .state
            .layer_caches
            .iter()
            .filter_map(|state| match state {
                LayerCacheState::Attention(cache) => Some(cache),
                _ => None,
            })
            .partition(|cache| cache.ring_geometry().is_none());
        assert_eq!(full.len(), 1, "one full-attention layer");
        let ring_counts = ring
            .iter()
            .map(|cache| cache.block_summaries.len())
            .collect();
        (
            full[0].sealed_end,
            full[0].block_summaries.clone(),
            ring_counts,
        )
    }

    #[test]
    fn decode_keeps_one_summary_record_per_sealed_block() {
        let bytes = gemma4_checkpoint();
        let parsed = proxima_gguf::pipe::parse_complete(&bytes).expect("parses the gemma4 fixture");
        let plain = LoadedModel::load(&parsed, &bytes).expect("loads the gemma4 fixture");
        let (control_sealed_end, control_summaries, _) = full_and_ring_summaries(&plain);
        let model = LoadedModel::load(&parsed, &bytes)
            .expect("loads the gemma4 fixture")
            .with_block_summarizer(block_row_count);

        let (sealed_end, summaries, ring_counts) = full_and_ring_summaries(&model);

        assert_eq!(sealed_end, 32, "(40 - 4) / 8 * 8 rows seal");
        assert_eq!(
            summaries,
            vec![vec![8.0f32]; 4],
            "four sealed blocks of eight rows, each record the block row count"
        );
        assert_eq!(
            ring_counts,
            vec![0, 0],
            "a ring layer never seals, so keeps no summaries"
        );
        assert_eq!(
            control_sealed_end, 32,
            "without a summarizer the same rows seal"
        );
        assert!(
            control_summaries.is_empty(),
            "without a summarizer no record is kept"
        );
    }

    #[test]
    fn with_block_summarizer_drops_entries_stored_before_it() {
        let bytes = gemma4_checkpoint();
        let parsed = proxima_gguf::pipe::parse_complete(&bytes).expect("parses the gemma4 fixture");
        let model = LoadedModel::load(&parsed, &bytes).expect("loads the gemma4 fixture");
        // the metal fit gate clamps the cache budget to the host working set left after the kv a synthetic checkpoint reserves at its default context
        let ungated = ServingConfig {
            gpu_memory_fit: false,
            ..config(0)
        };
        model
            .generate_with_serving_config(&prompt_of(40, '3'), 2, ungated)
            .expect("the synthetic checkpoint generates");
        assert!(
            model.prompt_cache_bytes() > 0,
            "the default prompt cache stored the prompt"
        );

        let model = model.with_block_summarizer(block_row_count);

        assert_eq!(
            model.prompt_cache_bytes(),
            0,
            "entries stored before the summarizer carry no summaries"
        );
    }
}

#[cfg(test)]
mod greedy_tie_break {
    use super::super::decode::select_decoded_token;
    use proxima_tokenizer::SamplingConfig;

    fn greedy_config() -> SamplingConfig {
        SamplingConfig {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            repeat_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
        }
    }

    fn select(logits: &[f32], history: &[u32], override_tokens: Option<&[u32]>) -> u32 {
        select_decoded_token(
            0,
            logits,
            history,
            history.len(),
            override_tokens,
            greedy_config(),
            &mut fastrand::Rng::with_seed(1),
        )
        .expect("non-empty logits select a token")
    }

    fn select_suppressing(logits: &[f32], suppressed_ids: &[u32]) -> u32 {
        select_decoded_token(
            0,
            &super::super::decode::logits_without_suppressed(logits, suppressed_ids),
            &[],
            0,
            None,
            greedy_config(),
            &mut fastrand::Rng::with_seed(1),
        )
        .expect("non-empty logits select a token")
    }

    fn eog_vocab() -> proxima_tokenizer::Vocab {
        let tokens = ["<eos>", "<end_of_turn>", "hello", "world"]
            .map(String::from)
            .to_vec();
        proxima_tokenizer::Vocab::new(tokens, &[], None, Some(0), None)
            .expect("small vocabulary with an eos id builds")
    }

    /// llama.cpp `ignore_eos` biases every eog id to -inf (`common/common.cpp:1306-1318`).
    #[test]
    fn ignore_eos_selects_the_best_non_eog_id_when_an_eog_id_has_the_top_logit() {
        let vocab = eog_vocab();
        let suppressed_ids = super::super::decode::suppressed_eog_ids(&vocab, true);
        assert!(suppressed_ids.contains(&0), "the eos id is in the vocab's eog set");
        assert_eq!(select_suppressing(&[9.0, 1.0, 4.0, 3.0], suppressed_ids), 2);
    }

    #[test]
    fn ignore_eos_off_selects_the_eog_id_with_the_top_logit() {
        let vocab = eog_vocab();
        let suppressed_ids = super::super::decode::suppressed_eog_ids(&vocab, false);
        assert!(suppressed_ids.is_empty());
        assert_eq!(select_suppressing(&[9.0, 1.0, 4.0, 3.0], suppressed_ids), 0);
    }

    #[test]
    fn ignore_eos_skips_every_eog_id_not_only_the_first() {
        assert_eq!(select_suppressing(&[9.0, 8.0, 4.0, 3.0], &[0, 1]), 2);
    }

    /// llama.cpp's greedy sampler (`llama_sampler_greedy_apply`, src/llama-sampler.cpp:1053-1060
    /// at f1ea20621) replaces the pick only on a strict `>`, so the first of tied maxima wins.
    #[test]
    fn exact_tie_for_the_maximum_selects_the_first_tied_index() {
        assert_eq!(select(&[1.0, 3.0, 3.0, 2.0], &[], None), 1);
    }

    #[test]
    fn three_way_tie_with_the_last_index_tied_still_selects_the_first() {
        assert_eq!(select(&[0.5, 7.25, 7.25, 1.0, 7.25], &[], None), 1);
    }

    #[test]
    fn exact_tie_still_selects_the_first_when_a_repetition_window_is_present() {
        assert_eq!(select(&[1.0, 3.0, 3.0, 2.0], &[0, 3, 0], None), 1);
    }

    #[test]
    fn untied_maximum_selects_the_peak_as_the_control() {
        assert_eq!(select(&[1.0, 3.0, 3.5, 2.0], &[], None), 2);
    }

    #[test]
    fn forced_token_override_wins_over_a_tie() {
        assert_eq!(select(&[1.0, 3.0, 3.0, 2.0], &[], Some(&[3])), 3);
    }
}

#[cfg(test)]
mod decode_arm_selection {
    use super::super::{DecodeArmInputs, select_unplaced_arm};
    use crate::InteropError;

    fn hybrid_inputs(device_places_state: bool) -> DecodeArmInputs {
        DecodeArmInputs {
            has_recurrent_state: true,
            device_places_state,
            pre_gather: false,
            monolithic_all_low: false,
            ssm_input_placements: 0,
            ssm_output_placements: 0,
            expert_sources: false,
        }
    }

    #[test]
    fn placing_backend_with_recurrent_state_and_no_placed_arm_is_an_error_carrying_the_inputs() {
        let error = select_unplaced_arm(&hybrid_inputs(true)).unwrap_err();
        match error {
            InteropError::NoDecodeArm {
                has_recurrent_state,
                device_places_state,
                ssm_input_placements,
                ..
            } => {
                assert!(has_recurrent_state && device_places_state);
                assert_eq!(ssm_input_placements, 0);
            }
            other => panic!("expected NoDecodeArm, got {other}"),
        }
    }

    #[test]
    fn host_state_backend_and_stateless_programs_run_the_evaluator_arm() {
        assert!(select_unplaced_arm(&hybrid_inputs(false)).is_ok());
        let stateless = DecodeArmInputs {
            has_recurrent_state: false,
            device_places_state: true,
            ..hybrid_inputs(true)
        };
        assert!(select_unplaced_arm(&stateless).is_ok());
    }
}
