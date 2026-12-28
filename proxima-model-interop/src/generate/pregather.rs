use super::*;
use proxima_tensor::bind::shapes_at;
use proxima_tensor::shape::Shapes;

/// The descriptor [`LoadedModel::load_from_safetensors`] lowers a dense
/// decoder's single safetensors file with: the family profile over the
/// architecture's own shape, per-head Q/K norm off. A descriptor handed to the
/// descriptor-aware loader that equals it takes the same placed single-range
/// program; any other does not.
fn canonical_safetensors_descriptor(
    architecture: &ModelHparams,
    manifest: &proxima_safetensors::Manifest,
) -> Result<ModelDescriptor, InteropError> {
    let names: Vec<&str> = manifest.tensors.iter().map(|tensor| tensor.name.as_str()).collect();
    let profile =
        crate::inferred_profile::resolved_profile_from_hf(&serde_json::json!({}), &architecture.family, &names)?;
    let measured = measured_serving_defaults(&architecture.family)?;
    Ok(measured.apply_to_descriptor(gqa_descriptor_from_shape(
        architecture.vocab,
        architecture.embedding,
        architecture.feed_forward,
        architecture.query_heads,
        architecture.kv_heads,
        architecture.head_dim,
        architecture.block_count,
        architecture.expert_count,
        architecture.expert_used_count,
        crate::hf_bind::safetensors_has_qk_norm(manifest),
        false,
        false,
        false,
        &profile,
    )))
}

/// `{arch}.expert_count` (or a descriptor's `expert_count`) above zero is the
/// whole of what "this checkpoint has experts" means; the expert protocol
/// (sidecars, residency, pre-gather, segment evaluation) keys off it.
pub(super) const fn checkpoint_has_experts(expert_count: u32) -> bool {
    expert_count > 0
}

/// What [`LoadedModel::install_checkpoint_mapping`] hands a loader: the
/// serving context that owns the no-copy mapping registration. It is
/// cfg-gated, so a build without it carries an empty value.
struct MappingInstall<'file> {
    file_bytes: &'file [u8],
    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
    serving_context: ServingContext,
}

impl<'file> LoadedModel<'file> {
    /// Fits, advises and registers `file_bytes` as the checkpoint
    /// mapping, for every loader that serves weights as borrowed views of it.
    /// `source` names the other shards a directory checkpoint maps; `None` is
    /// a single-file checkpoint whose mapped size is `file_bytes.len()`.
    ///
    /// # Errors
    ///
    /// The fit gate's refusal.
    fn install_checkpoint_mapping(
        file_bytes: &'file [u8],
        source: Option<&WeightSource<'_, 'file>>,
    ) -> Result<MappingInstall<'file>, InteropError> {
        // the fit gate refuses a mapping the host cannot hold;
        // `PROXIMA_MAPPING_FIT_OVERRIDE=1` skips it, for a measurement run.
        // residency of the pages the GPU reads is omega's residency set, taken
        // when the no-copy buffer is created, not a load-time pass.
        #[cfg(all(feature = "metal", target_os = "macos"))]
        {
            if std::env::var_os("PROXIMA_MAPPING_FIT_OVERRIDE").is_none()
                && let Ok(facts) = omega::metal::system_memory_facts()
            {
                let limit = crate::memory_fit::HostMemoryLimit {
                    limit_bytes: facts
                        .recommended_max_working_set_size
                        .min(facts.physical_memory_bytes),
                    os_headroom_bytes: omega::sized::LOAD_TIME_FIT_OS_HEADROOM_BYTES,
                };
                let mapped_bytes = source.map_or(file_bytes.len() as u64, |weights| {
                    weights.mapped_bytes(file_bytes)
                });
                crate::memory_fit::fit_mapping_bytes(mapped_bytes, limit)?;
            }
            // Whole-file read-ahead can block on host-only tables. Let the
            // device request its partition when creating the no-copy buffer.
        }
        #[cfg(not(all(feature = "metal", target_os = "macos")))]
        let _ = (file_bytes, source);
        // registers `file_bytes` -- the checkpoint's own mmap, page-aligned
        // at its base by construction -- as the single mapping every packed
        // tensor's borrowed slice can be addressed into by OFFSET instead of
        // copied into its own device buffer; see
        // `omega::metal::register_checkpoint_mapping`'s own doc. `omega` is
        // an optional dependency gated behind the `metal` feature, so this
        // registration is a no-op (compiled out) when that feature is off.
        // the model owns the mapping registration: a thread serving it later activates this context
        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
        let mut serving_context = ServingContext::new();
        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
        serving_context.register_checkpoint_mapping(file_bytes);
        #[cfg(all(feature = "gpu", not(all(feature = "metal-output-placement", target_os = "macos"))))]
        omega::backend::register_checkpoint_mapping(file_bytes);
        Ok(MappingInstall {
            file_bytes,
            #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
            serving_context,
        })
    }

    #[must_use]
    pub fn vocab(&self) -> &Vocab {
        &self.vocab
    }

    #[must_use]
    pub fn token_id_for_piece(&self, piece: &str) -> Option<u32> {
        self.vocab.token_id(piece)
    }

    /// `true` when [`Self::load`] built a device-resident, single-range
    /// program for this checkpoint ([`Self::single_range`]'s own doc) --
    /// the ROW 373 evidence hook: a qk-norm (Qwen3) checkpoint returned
    /// `false` here before that row (rejected by
    /// `append_gqa_single_range_cached_layer`, `build_single_range_program`
    /// falling back to `Ok(None)`) and returns `true` after it, WITHOUT this
    /// crate's own decode output changing (`Self::run_decode_loop`'s own
    /// `Some(single_range)` branch is what a Metal decode step then takes).
    #[cfg(all(test, feature = "metal-output-placement", target_os = "macos"))]
    pub(crate) fn takes_placed_kv_path(&self) -> bool {
        self.single_range.is_some()
    }

    /// The family string the checkpoint declares (`general.architecture` on
    /// the GGUF path, `model_type` on the HF path), the label every typed
    /// error from a family-specific path carries.
    pub(super) fn family(&self) -> &str {
        &self.architecture.family
    }

    /// `general.name` off the checkpoint this call loaded, when the
    /// checkpoint declared one -- a live "what's running" indicator's own
    /// label ([`Self::model_name`]'s field doc). `None` on a safetensors
    /// checkpoint, or a GGUF checkpoint that omits the key.
    #[must_use]
    pub fn model_name(&self) -> Option<&str> {
        self.model_name.as_deref()
    }

    /// This checkpoint's pre-`lm_head` hidden-state root
    /// (`proxima_tensor::spec::ForwardRoots::hidden`), when the load path
    /// named one -- `None` on the recurrent-interval hybrid path
    /// (`proxima_tensor::spec::build_forward` over `crate::recurrent_interval::descriptor_from_architecture` carries no named
    /// hidden-state root yet). A caller composes this with
    /// [`Self::forward_node_values`] to read that tensor's row out
    /// directly; proxima names the node, it does not decide how a caller
    /// pools it (last-token, mean, or otherwise is the caller's own
    /// policy).
    #[must_use]
    pub fn hidden_root(&self) -> Option<NodeId> {
        self.hidden_root
    }
    /// The recurrence and LoopCD policy this model's graph was lowered under;
    /// neutral for an ordinary forward.
    #[must_use]
    pub fn recurrent_config(&self) -> RecurrentConfig {
        self.recurrent
    }

    /// Refuses a serving call whose recurrence policy names a different graph
    /// than the one this model lowered, before any plan lookup, prefill or
    /// cache write: the policy is part of the lowered program, so a call cannot
    /// retarget it mid-prefix. An ordinary model refuses any non-neutral policy
    /// as unsupported instead.
    ///
    /// # Errors
    ///
    /// [`InteropError::UnsupportedRecurrentConfig`] when an ordinary model is
    /// asked for recurrence; [`InteropError::InvalidRecurrentConfig`] when a
    /// recurrent model is asked for a different depth, mode, strength or
    /// reference pass than it resolved.
    pub(super) fn admit_recurrent(&self, config: &ServingConfig) -> Result<(), InteropError> {
        if self.recurrent.matches_model(config.recurrent) {
            return Ok(());
        }
        if self.recurrent.is_neutral() {
            return Err(InteropError::UnsupportedRecurrentConfig {
                family: self.architecture.family.clone(),
            });
        }
        Err(InteropError::InvalidRecurrentConfig {
            reason: "serving policy names a different recurrent graph than the loaded model",
        })
    }

    /// The vocabulary-logits root a generation step samples from, one row of
    /// `vocab` values (`ForwardProgram::logits`); a caller requests it as an
    /// output node of [`Self::forward_node_values_from_ids`].
    #[must_use]
    pub fn logits_root(&self) -> NodeId {
        self.logits_root
    }

    /// The roots for the completed recurrence boundaries of this graph, when
    /// it recurs: the raw and normalized states and the logits at the
    /// reference and terminal passes. `None` for an ordinary forward.
    #[must_use]
    pub fn recurrent_readout_roots(&self) -> Option<&proxima_tensor::spec::RecurrentReadoutRoots> {
        self.recurrent_readouts.as_ref()
    }

    /// Router-logit roots aligned with the routed layers of this model.
    /// These are the exact nodes already used by the production MoE graph;
    /// an empty slice means the loaded architecture has no exposed
    /// pre-gather roots.
    #[must_use]
    pub fn router_roots(&self) -> &[NodeId] {
        &self.router_roots
    }

    /// Evaluates the bound recurrent-routed router roots for one prompt position.
    /// The returned vectors are the graph's actual per-layer router logits in
    /// layer order, so DynaExq can make a residency decision from execution
    /// data rather than from a duplicated host-side router. This diagnostic
    /// does not claim a memory reduction: it uses the ordinary evaluator
    /// until the production per-layer pre-gather path is enabled.
    pub fn moe_router_logits(
        &self,
        prompt: &str,
        gpu_layers: i32,
    ) -> Result<Vec<Vec<f32>>, InteropError> {
        if self.router_roots.is_empty() || !self.has_experts {
            return Err(InteropError::PreGatherExecutionUnsupported {
                architecture: String::from(self.family()),
                reason: String::from("the bound model does not expose routed-expert router roots"),
            });
        }
        self.forward_node_values_on_backend(prompt, &self.router_roots, gpu_layers)
    }

    /// Builds the graph cuts that surround each recurrent-routed routed layer. The
    /// cuts are plan-time data: callers evaluate one producer, apply the
    /// residency transition, then evaluate its consumer with the borrowed
    /// activation handoff. No cut is built for another architecture.
    pub fn moe_layer_boundaries(
        &self,
        shapes: &Shapes,
    ) -> Result<Vec<crate::recurrent_routed_interval::execution::LayerProgramBoundary>, InteropError>
    {
        if self.moe_layer_diagnostics.is_empty() || !self.has_experts {
            return Err(InteropError::PreGatherExecutionUnsupported {
                architecture: String::from(self.family()),
                reason: String::from("the bound model has no routed-expert layer diagnostics"),
            });
        }
        self.moe_layer_diagnostics
            .iter()
            .map(|diagnostic| {
                crate::recurrent_routed_interval::execution::split_layer_program(
                    &self.program,
                    shapes,
                    diagnostic.router_logits,
                    diagnostic.routed_output,
                )
                .map_err(InteropError::from)
            })
            .collect()
    }

    /// Builds dense router and gather programs for every routed layer in
    /// execution order. Each layer starts from the prior layer's block output,
    /// so callers can evaluate one layer, change resident expert sources, and
    /// continue without retaining a full-program suffix.
    pub fn moe_layer_segments(
        &self,
        shapes: &Shapes,
    ) -> Result<
        Vec<(
            crate::recurrent_routed_interval::execution::ProgramSegment,
            crate::recurrent_routed_interval::execution::ProgramSegment,
        )>,
        InteropError,
    > {
        if self.moe_layer_diagnostics.is_empty() || !self.has_experts {
            return Err(InteropError::PreGatherExecutionUnsupported {
                architecture: String::from(self.family()),
                reason: String::from("the bound model has no routed-expert layer diagnostics"),
            });
        }
        let mut segments = Vec::with_capacity(self.moe_layer_diagnostics.len());
        let mut previous_output = None;
        for diagnostic in &self.moe_layer_diagnostics {
            let pair =
                crate::recurrent_routed_interval::execution::split_router_and_gather_segments(
                    &self.program,
                    shapes,
                    previous_output,
                    diagnostic.router_logits,
                    diagnostic.block_output,
                )
                .map_err(InteropError::from)?;
            segments.push(pair);
            previous_output = Some(diagnostic.block_output);
        }
        Ok(segments)
    }

    /// Builds one routed layer's segments on demand. The caller can drop the
    /// pair after the layer gather, keeping graph metadata bounded by one
    /// layer instead of materializing all 40 layer segments at once.
    pub fn moe_layer_segment(
        &self,
        layer: usize,
        shapes: &Shapes,
        previous_layer_output: Option<NodeId>,
    ) -> Result<
        (
            crate::recurrent_routed_interval::execution::ProgramSegment,
            crate::recurrent_routed_interval::execution::ProgramSegment,
        ),
        InteropError,
    > {
        let diagnostic = self.moe_layer_diagnostics.get(layer).ok_or_else(|| {
            InteropError::PreGatherExecutionUnsupported {
                architecture: String::from(self.family()),
                reason: String::from("requested routed layer is outside the bound diagnostics"),
            }
        })?;
        crate::recurrent_routed_interval::execution::split_router_and_gather_segments(
            &self.program,
            shapes,
            previous_layer_output,
            diagnostic.router_logits,
            diagnostic.block_output,
        )
        .map_err(InteropError::from)
    }

    pub(super) fn moe_pre_gather_plan(
        &self,
        symbols: &[u64],
        gdn_backend: GdnPrefillBackend,
        persistent_cuts: bool,
    ) -> Result<PreGatherPlan, InteropError> {
        let last_layer_output = self
            .moe_layer_diagnostics
            .last()
            .map(|diagnostic| diagnostic.block_output)
            .ok_or_else(|| InteropError::PreGatherExecutionUnsupported {
                architecture: String::from(self.family()),
                reason: String::from("the bound graph has no routed layer boundary"),
            })?;
        let shapes = shapes_at(&self.program, symbols, None).map_err(InteropError::from)?;
        let suffix = crate::recurrent_routed_interval::execution::split_mapped_layer_segment(
            &self.program,
            &shapes,
            Some(last_layer_output),
            self.logits_root,
        )
        .map_err(InteropError::from)?;

        let mut layer_parts = Vec::with_capacity(self.moe_layer_diagnostics.len());
        let mut prefix_required_nodes = BTreeSet::new();
        let mut previous_output = None;
        for diagnostic in &self.moe_layer_diagnostics {
            let router = crate::recurrent_routed_interval::execution::split_mapped_layer_segment(
                &self.program,
                &shapes,
                previous_output,
                diagnostic.router_logits,
            )
            .map_err(InteropError::from)?;
            let gather = crate::recurrent_routed_interval::execution::split_mapped_layer_segment(
                &self.program,
                &shapes,
                Some(diagnostic.router_logits),
                diagnostic.block_output,
            )
            .map_err(InteropError::from)?;
            let gather_next_router = self
                .moe_layer_diagnostics
                .get(layer_parts.len() + 1)
                .map(|next| {
                    crate::recurrent_routed_interval::execution::split_gather_and_next_router_segment(
                        &self.program,
                        &shapes,
                        diagnostic.router_logits,
                        diagnostic.block_output,
                        next.router_logits,
                    )
                })
                .transpose()
                .map_err(InteropError::from)?;
            #[cfg(feature = "moe-linked-suffix")]
            let gather = if diagnostic.block_output == last_layer_output {
                crate::recurrent_routed_interval::execution::split_gather_and_suffix_segment(
                    &self.program,
                    &shapes,
                    diagnostic.router_logits,
                    diagnostic.block_output,
                    self.logits_root,
                )
                .map_err(InteropError::from)?
            } else {
                gather
            };
            for (node, _) in &router.1 {
                if !matches!(
                    self.program[node.0 as usize],
                    proxima_tensor::op::Op::Input { .. }
                ) {
                    prefix_required_nodes.insert(*node);
                }
            }
            layer_parts.push((router, gather, gather_next_router));
            previous_output = Some(diagnostic.block_output);
        }

        // layer zero's router is already the complete graph prefix, so a
        // second prefix segment would execute the same operations twice.
        let first_entry_mapping =
            layer_parts
                .first()
                .ok_or_else(|| InteropError::PreGatherExecutionUnsupported {
                    architecture: String::from(self.family()),
                    reason: String::from("the bound graph has no first router segment"),
                })?;
        let first_entry_mapping = &first_entry_mapping.0.2;
        let prefix_carried_nodes = first_entry_mapping
            .keys()
            .filter(|node| prefix_required_nodes.contains(node))
            .copied()
            .collect();
        let global_cut_nodes = self
            .program
            .iter()
            .enumerate()
            .filter_map(|(index, operation)| {
                operation
                    .name()
                    .is_some_and(|name| name.starts_with("__cut_"))
                    .then_some(NodeId(index as u32))
            })
            .collect();

        let gather_cuts = layer_parts
            .iter()
            .map(|part| part.1.1.clone())
            .collect::<Vec<_>>();
        let mut layers = Vec::with_capacity(layer_parts.len());
        for layer in 0..layer_parts.len() {
            let (router, gather, gather_next_router) = layer_parts[layer].clone();
            let future_gather_cuts = collect_future_gather_cuts(layer, &gather_cuts);
            let mut future_cuts = layer_parts[layer + 1..]
                .iter()
                .flat_map(|part| part.0.1.iter().chain(part.1.1.iter()))
                .cloned()
                .collect::<Vec<_>>();
            future_cuts.extend(suffix.1.iter().cloned());
            future_cuts.sort_by_key(|(node, _)| *node);
            future_cuts.dedup_by_key(|(node, _)| *node);
            let mut router_future_cuts = gather.1.clone();
            router_future_cuts.extend(future_cuts.iter().cloned());
            router_future_cuts.sort_by_key(|(node, _)| *node);
            router_future_cuts.dedup_by_key(|(node, _)| *node);
            #[cfg(feature = "gpu")]
            let layer_window = if layer % 2 == 0 {
                self.moe_layer_diagnostics
                    .get(layer + 1)
                    .map(|next| {
                        crate::recurrent_routed_interval::execution::split_two_layer_window_segment(
                            &self.program,
                            &shapes,
                            (layer > 0).then(|| self.moe_layer_diagnostics[layer - 1].block_output),
                            self.moe_layer_diagnostics[layer].router_logits,
                            next.router_logits,
                            next.block_output,
                        )
                    })
                    .transpose()
                    .map_err(InteropError::from)?
            } else {
                None
            };
            layers.push(MoeLayerSegments {
                router,
                gather,
                gather_next_router,
                #[cfg(feature = "gpu")]
                layer_window,
                router_future_cuts,
                next_cuts: future_cuts,
                future_gather_cuts,
            });
        }

        for (layer, segments) in layers.iter().enumerate() {
            if layer < 3 {
                trace!(
                    layer = layer as u64,
                    router_cuts = ?segments.router.1,
                    gather_cuts = ?segments.gather.1,
                    router_future = ?segments.router_future_cuts,
                    map = ?segments
                        .gather
                        .2
                        .iter()
                        .filter(|(_, mapped)| {
                            let maximum = std::env::var("PROXIMA_DEBUG_MOE_PLAN_MAX_MAPPED")
                                .ok()
                                .and_then(|value| value.parse::<u32>().ok())
                                .unwrap_or(24);
                            mapped.0 <= maximum
                        })
                        .collect::<Vec<_>>(),
                    op493 = ?self.program.get(493),
                    gather_ops = ?segments
                        .gather
                        .0
                        .iter()
                        .enumerate()
                        .map(|(index, operation)| (index, operation.name()))
                        .collect::<Vec<_>>(),
                    "moe_plan"
                );
            }
        }

        #[cfg(feature = "instrument")]
        debug!(
            symbol_count = symbols.len() as u64,
            layer_count = layers.len() as u64,
            source_program_ops = self.program.len() as u64,
            cached_segment_ops = (layers
                .iter()
                .map(|segments| segments.router.0.len() + segments.gather.0.len())
                .sum::<usize>()
                + suffix.0.len()) as u64,
            "pre-gather partitions built because the concrete shape changed"
        );

        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
        let router_cut_placements = if persistent_cuts {
            let mut boundary_nodes = BTreeSet::new();
            for (layer, segments) in layers.iter().enumerate() {
                let diagnostic = &self.moe_layer_diagnostics[layer];
                boundary_nodes.insert(diagnostic.router_logits);
                boundary_nodes.insert(diagnostic.block_output);
                boundary_nodes.extend(segments.router.1.iter().map(|(node, _)| *node));
                boundary_nodes.extend(segments.gather.1.iter().map(|(node, _)| *node));
                boundary_nodes.extend(segments.router_future_cuts.iter().map(|(node, _)| *node));
                boundary_nodes.extend(segments.next_cuts.iter().map(|(node, _)| *node));
                boundary_nodes.extend(segments.future_gather_cuts.iter().copied());
                if let Some(fused) = &segments.gather_next_router {
                    boundary_nodes.extend(fused.1.iter().map(|(node, _)| *node));
                }
            }
            let mut produced_cuts = BTreeSet::new();
            let mut consumed_cuts = BTreeSet::new();
            for segments in &layers {
                let mut segment_maps = vec![
                    (&segments.router.0, &segments.router.2),
                    (&segments.gather.0, &segments.gather.2),
                ];
                if let Some(fused) = &segments.gather_next_router {
                    segment_maps.push((&fused.0, &fused.2));
                }
                for (program, mapping) in segment_maps {
                    for (original, mapped) in mapping {
                        if !boundary_nodes.contains(original) {
                            continue;
                        }
                        match program.get(mapped.0 as usize) {
                            Some(Op::Input { .. }) => {
                                consumed_cuts.insert(*original);
                            }
                            Some(_) => {
                                produced_cuts.insert(*original);
                            }
                            None => {}
                        }
                    }
                }
            }
            let placed_boundary_cuts = produced_cuts
                .intersection(&consumed_cuts)
                .copied()
                .collect::<BTreeSet<_>>();
            debug!(
                produced = produced_cuts.len() as u64,
                consumed = consumed_cuts.len() as u64,
                placed = ?placed_boundary_cuts,
                "moe_placement_candidates"
            );
            let mut placements = BTreeMap::new();
            for node in placed_boundary_cuts {
                if matches!(
                    self.program.get(node.0 as usize),
                    Some(Op::Constant { .. } | Op::Input { .. })
                ) {
                    continue;
                }
                if !boundary_nodes.contains(&node) {
                    continue;
                }
                let element_count = shapes
                    .of(node)
                    .iter()
                    .try_fold(1usize, |product, extent| {
                        usize::try_from(*extent)
                            .ok()
                            .and_then(|extent| product.checked_mul(extent))
                    })
                    .ok_or_else(|| InteropError::PreGatherExecutionUnsupported {
                        architecture: String::from(self.family()),
                        reason: alloc::format!(
                            "boundary cut {node:?} shape does not fit a placed buffer"
                        ),
                    })?;
                placements.insert(
                    node,
                    allocate_placed_buffer(
                        element_count
                            .checked_mul(core::mem::size_of::<f32>())
                            .ok_or_else(|| InteropError::PreGatherExecutionUnsupported {
                                architecture: String::from(self.family()),
                                reason: alloc::format!(
                                    "boundary cut {node:?} byte size overflowed"
                                ),
                            })?,
                    )?,
                );
            }
            placements
        } else {
            BTreeMap::new()
        };

        Ok(PreGatherPlan {
            symbols: symbols.to_vec(),
            gdn_backend,
            persistent_cuts,
            layers,
            suffix,
            prefix_carried_nodes,
            global_cut_nodes,
            #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
            router_cut_placements,
        })
    }

    pub(super) fn evaluate_moe_pre_gather<'mapping, BeforeGather>(
        &self,
        runtime: &mut BackendRuntime,
        plan: &PreGatherPlan,
        symbols: &[u64],
        context: PreGatherContext<'_, 'mapping, 'file>,
        mut before_gather: BeforeGather,
    ) -> Result<Evaluated, InteropError>
    where
        BeforeGather: FnMut(
            usize,
            u64,
            &[crate::residency::RoutedExpert],
            &mut crate::expert_slab::ExpertSlab<'file>,
        ) -> Result<(), InteropError>,
    {
        let PreGatherContext {
            named,
            outputs,
            resident_names,
            expert_slab,
            sidecar_read_scratch,
            current_sources,
            position_offset,
            layer_window,
            marker: _,
            #[cfg(feature = "gpu")]
            sidecar,
            #[cfg(feature = "gpu")]
            all_low_expert_scratch,
            #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
            ssm_placement,
        } = context;
        #[cfg(not(feature = "gpu"))]
        let _ = layer_window;
        let mut carried: BTreeMap<NodeId, (Vec<u64>, Vec<f32>)> = BTreeMap::new();
        let mut results: BTreeMap<NodeId, (Vec<u64>, Vec<f32>)> = BTreeMap::new();
        let mut placed_results = BTreeSet::new();
        let mut routed_experts = Vec::with_capacity(self.architecture.expert_used_count as usize);
        #[cfg(feature = "instrument")]
        let mut segment_execution_count = 0_u64;
        #[cfg(feature = "instrument")]
        let mut router_elapsed_us = 0_u64;
        #[cfg(feature = "instrument")]
        let mut gather_elapsed_us = 0_u64;
        #[cfg(feature = "instrument")]
        let mut router_readback_bytes = 0_u64;
        #[cfg(feature = "instrument")]
        let mut gather_readback_bytes = 0_u64;
        debug!(
            nodes = ?outputs
                .iter()
                .map(|node| {
                    (
                        node.0,
                        self.program
                            .get(node.0 as usize)
                            .and_then(|operation| operation.name()),
                    )
                })
                .collect::<Vec<_>>(),
            "moe_pre_gather_roots"
        );
        for (index, operation) in self.program.iter().enumerate() {
            if let proxima_tensor::op::Op::Constant { value, .. } = operation {
                carried.insert(NodeId(index as u32), (Vec::new(), vec![*value]));
            }
        }
        #[cfg(feature = "gpu")]
        let pair_window_enabled = layer_window == 2
            && plan
                .layers
                .iter()
                .any(|segments| segments.layer_window.is_some());
        let mut layer = 0usize;
        while layer < self.moe_layer_diagnostics.len() {
            let debug_layer = std::env::var("PROXIMA_DEBUG_EXPERT_GATHER_LAYER")
                .ok()
                .and_then(|value| value.parse::<usize>().ok())
                .unwrap_or(0);
            // A prompt segment contains several rows, each with its own
            // router result. Build one union before the gather snapshot so
            // no row reads an unselected descriptor.
            let segments = &plan.layers[layer];
            #[cfg(feature = "gpu")]
            if pair_window_enabled
                && layer.is_multiple_of(2)
                && layer + 1 < self.moe_layer_diagnostics.len()
            {
                let sidecar =
                    sidecar.ok_or_else(|| InteropError::PreGatherExecutionUnsupported {
                        architecture: String::from(self.family()),
                        reason: String::from(
                            "moe_layer_window=2 requires an attached exact sidecar",
                        ),
                    })?;
                if !sidecar.preserves_source_codecs() {
                    return Err(InteropError::PreGatherExecutionUnsupported {
                        architecture: String::from(self.family()),
                        reason: String::from(
                            "moe_layer_window=2 requires byte-preserving sidecar codecs",
                        ),
                    });
                }
                let window = segments.layer_window.as_ref().ok_or_else(|| {
                    InteropError::PreGatherExecutionUnsupported {
                        architecture: String::from(self.family()),
                        reason: alloc::format!(
                            "layer {layer} has no two-layer segment despite window=2"
                        ),
                    }
                })?;
                let all_low_sources = expert_slab.all_low_sources_for_layers(
                    sidecar,
                    layer,
                    2,
                    all_low_expert_scratch,
                )?;
                let mapped_expert_sources = map_expert_sources_to_segment(
                    self.family(),
                    layer,
                    &self.program,
                    &window.0,
                    &all_low_sources,
                )?;
                let mut segment_named: Vec<(&str, QuantizedBlock<'_>)> = named
                    .iter()
                    .copied()
                    .filter(|(name, _)| {
                        window
                            .0
                            .iter()
                            .any(|operation| operation.name() == Some(*name))
                    })
                    .collect();
                for (node, name) in &window.1 {
                    if segment_named
                        .iter()
                        .any(|(candidate, _)| *candidate == name)
                        || name.contains("_exps.weight")
                    {
                        continue;
                    }
                    let (_, values) = carried.get(node).ok_or_else(|| {
                        InteropError::PreGatherExecutionUnsupported {
                            architecture: String::from(self.family()),
                            reason: alloc::format!(
                                "two-layer window missing cut node {node:?} ({name})"
                            ),
                        }
                    })?;
                    segment_named.push((name.as_str(), QuantizedBlock::Float32(values)));
                }
                let first_router = self.moe_layer_diagnostics[layer].router_logits;
                let second_router = self.moe_layer_diagnostics[layer + 1].router_logits;
                let second_output = self.moe_layer_diagnostics[layer + 1].block_output;
                let first_router_mapped = window
                    .2
                    .get(&first_router)
                    .copied()
                    .ok_or(InteropError::MissingEvaluatedNode { node: first_router })?;
                let second_router_mapped = window.2.get(&second_router).copied().ok_or(
                    InteropError::MissingEvaluatedNode {
                        node: second_router,
                    },
                )?;
                let second_output_mapped = window.2.get(&second_output).copied().ok_or(
                    InteropError::MissingEvaluatedNode {
                        node: second_output,
                    },
                )?;
                let mut requested = BTreeMap::from([
                    (first_router_mapped, first_router),
                    (second_router_mapped, second_router),
                    (second_output_mapped, second_output),
                ]);
                for original in segments
                    .next_cuts
                    .iter()
                    .map(|(node, _)| *node)
                    .chain(segments.future_gather_cuts.iter().copied())
                    .chain(plan.global_cut_nodes.iter().copied())
                    .chain(outputs.iter().copied())
                {
                    if let Some(mapped) = window.2.get(&original).copied()
                        && !matches!(
                            window.0.get(mapped.0 as usize),
                            Some(proxima_tensor::op::Op::Input { .. })
                        )
                    {
                        requested.insert(mapped, original);
                    }
                }
                let requested_nodes: Vec<NodeId> = requested.keys().copied().collect();
                let evaluated = runtime.evaluate_segment(
                    &window.0,
                    symbols,
                    &segment_named,
                    &requested_nodes,
                    resident_names,
                    Some(&mapped_expert_sources),
                )?;
                #[cfg(feature = "instrument")]
                {
                    segment_execution_count += 1;
                }
                let (first_logits, first_shape) = evaluated
                    .get(first_router_mapped)
                    .ok_or(InteropError::MissingEvaluatedNode { node: first_router })?;
                visit_moe_router_boundary(
                    layer,
                    position_offset,
                    RouterLogits {
                        values: first_logits,
                        shape: first_shape,
                    },
                    RouterExpertCounts {
                        family: self.family(),
                        expert_count: self.architecture.expert_count as usize,
                        expert_used_count: self.architecture.expert_used_count as usize,
                    },
                    &mut routed_experts,
                    expert_slab,
                    &mut before_gather,
                )?;
                let (second_logits, second_shape) = evaluated.get(second_router_mapped).ok_or(
                    InteropError::MissingEvaluatedNode {
                        node: second_router,
                    },
                )?;
                visit_moe_router_boundary(
                    layer + 1,
                    position_offset,
                    RouterLogits {
                        values: second_logits,
                        shape: second_shape,
                    },
                    RouterExpertCounts {
                        family: self.family(),
                        expert_count: self.architecture.expert_count as usize,
                        expert_used_count: self.architecture.expert_used_count as usize,
                    },
                    &mut routed_experts,
                    expert_slab,
                    &mut before_gather,
                )?;
                evaluated
                    .get(second_output_mapped)
                    .ok_or(InteropError::MissingEvaluatedNode {
                        node: second_output,
                    })?;
                for (mapped, original) in requested {
                    let (values, shape) = evaluated
                        .get(mapped)
                        .ok_or(InteropError::MissingEvaluatedNode { node: original })?;
                    carried.insert(original, (shape.to_vec(), values.to_vec()));
                    if outputs.contains(&original) {
                        results.insert(original, (shape.to_vec(), values.to_vec()));
                    }
                }
                omega::backend::clear_expert_source_cache();
                layer += 2;
                continue;
            }
            let router = &segments.router;
            let gather = &segments.gather;
            let next_cuts = &segments.next_cuts;
            let future_gather_cuts = &segments.future_gather_cuts;
            // The linked boundary is the correctness-preserving default for
            // the routed decode path: it removes one command-buffer round
            // trip per layer while retaining the explicit router/gather
            // transition. Placed recurrent/dense buffers still fall back to
            // the unfused segments below.
            let fused_boundary_requested = segments
                .gather_next_router
                .as_ref()
                .is_some_and(|segment| fused_segment_experts_are_current_layer(segment, layer));
            #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
            let has_ssm_placement = ssm_placement
                .is_some_and(|placement| placement.buffers.iter().any(Option::is_some));
            #[cfg(not(all(feature = "metal-output-placement", target_os = "macos")))]
            let has_ssm_placement = false;
            // A linked boundary is only valid while every carried state is a
            // graph value. Placed recurrent outputs live in caller-owned
            // buffers, so keep the explicit router/gather boundary whenever
            // that placement is active.
            let fused_boundary_mode = fused_boundary_requested && !has_ssm_placement;
            if layer < 3 {
                debug!(
                    layer = layer as u64,
                    requested = fused_boundary_requested,
                    enabled = fused_boundary_mode,
                    has_segment = segments.gather_next_router.is_some(),
                    ssm = has_ssm_placement,
                    "moe_fused_boundary"
                );
            }
            for phase_index in 0..2 {
                let is_router = phase_index == 0;
                if fused_boundary_mode && is_router && layer > 0 {
                    continue;
                }
                let fused_gather = fused_boundary_mode
                    && !is_router
                    && layer + 1 < self.moe_layer_diagnostics.len();
                let phase_layer = if fused_gather { layer + 1 } else { layer };
                let diagnostic = self.moe_layer_diagnostics[phase_layer].clone();
                let (program, cuts, mapping, future_cuts, segment_output) = if fused_gather {
                    let fused = segments.gather_next_router.as_ref().ok_or_else(|| {
                        InteropError::PreGatherExecutionUnsupported {
                            architecture: String::from(self.family()),
                            reason: String::from("fused boundary segment is absent"),
                        }
                    })?;
                    (
                        &fused.0,
                        &fused.1,
                        &fused.2,
                        segments.router_future_cuts.as_slice(),
                        diagnostic.router_logits,
                    )
                } else if is_router {
                    (
                        &router.0,
                        &router.1,
                        &router.2,
                        segments.router_future_cuts.as_slice(),
                        diagnostic.router_logits,
                    )
                } else {
                    (
                        &gather.0,
                        &gather.1,
                        &gather.2,
                        next_cuts.as_slice(),
                        diagnostic.block_output,
                    )
                };
                let mut segment_named: Vec<(&str, QuantizedBlock<'_>)> = named
                    .iter()
                    .copied()
                    .filter(|(name, _)| {
                        program
                            .iter()
                            .any(|operation| operation.name() == Some(*name))
                    })
                    .collect();
                for (node, name) in cuts {
                    if segment_named
                        .iter()
                        .any(|(candidate, _)| *candidate == name)
                    {
                        continue;
                    }
                    if name.contains("_exps.weight") {
                        // The mapped expert source supplies this input at
                        // execution time; a placeholder would make the
                        // resolver classify the node as an ordinary f32
                        // binding and bypass the source table.
                        continue;
                    }
                    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
                    if plan.router_cut_placements.contains_key(node) {
                        if !is_router && let Some((_, values)) = carried.get(node) {
                            // gdn scan outputs are produced on the host before
                            // the gather; bind those bytes instead of the
                            // caller-owned placement.
                            segment_named
                                .push((name.as_str(), QuantizedBlock::Float32(values.as_slice())));
                        }
                        // The placement-aware plan and resolver accept a
                        // missing named block and bind its caller-owned
                        // buffer directly. No host placeholder is needed.
                        continue;
                    }
                    let (_, values) = carried.get(node).ok_or_else(|| {
                        InteropError::PreGatherExecutionUnsupported {
                            architecture: String::from(self.family()),
                            reason: alloc::format!(
                                "layer {layer} missing cut node {node:?} ({name})"
                            ),
                        }
                    })?;
                    trace!(
                        layer = layer as u64,
                        phase = if is_router { "router" } else { "gather" },
                        node = node.0,
                        name = %name,
                        elements = values.len() as u64,
                        first4 = ?values.iter().take(4).copied().collect::<Vec<_>>(),
                        "gdn_gather_cut"
                    );
                    segment_named.push((name.as_str(), QuantizedBlock::Float32(values)));
                }

                if layer == 3
                    && is_router
                    && let Some(Op::Reduce(reduce)) = self.program.get(
                        self.moe_layer_diagnostics[layer]
                            .dense_attention_taps
                            .map_or(NodeId(u32::MAX), |taps| taps.q_split)
                            .0 as usize,
                    )
                    && let Some(Op::Elementwise { operands, .. }) =
                        self.program.get(reduce.operand.0 as usize)
                    && let Some((q_product, _)) = operands.first()
                    && let Some(mapped_product) = mapping.get(q_product)
                {
                    trace!(
                        original_product = q_product.0,
                        mapped_product = mapped_product.0,
                        local_op = ?program.get(mapped_product.0 as usize),
                        original_operands = ?operands,
                        local_operands = ?program
                            .get(mapped_product.0 as usize)
                            .and_then(|operation| match operation {
                                Op::Elementwise { operands, .. } => Some(operands.as_slice()),
                                _ => None,
                            })
                            .unwrap_or(&[]),
                        named_q = ?segment_named
                            .iter()
                            .map(|(name, block)| (*name, core::mem::discriminant(block)))
                            .filter(|(name, _)| name.contains("attn_q"))
                            .collect::<Vec<_>>(),
                        "dense_segment_qg_layout"
                    );
                    if let Some(Op::Reduce(local_reduce)) = program.get(mapped_product.0 as usize) {
                        trace!(
                            original_operand = self.program
                                .get(q_product.0 as usize)
                                .and_then(|operation| match operation {
                                    Op::Reduce(reduce) => Some(reduce.operand.0),
                                    _ => None,
                                })
                                .unwrap_or(u32::MAX),
                            mapped_operand = local_reduce.operand.0,
                            original_operand_op = ?self.program
                                .get(q_product.0 as usize)
                                .and_then(|operation| match operation {
                                    Op::Reduce(reduce) =>
                                        self.program.get(reduce.operand.0 as usize),
                                    _ => None,
                                }),
                            local_operand_op = ?program.get(local_reduce.operand.0 as usize),
                            "dense_segment_qg_reduce"
                        );
                        trace!(
                            local_activation = ?program.get(39),
                            local_weight = ?program.get(16),
                            "dense_segment_qg_inputs"
                        );
                        trace!(
                            original = ?self.program.get(1233),
                            local = ?program.get(16),
                            "dense_segment_qg_weight"
                        );
                        for (index, operation) in program.iter().enumerate() {
                            if let Op::Input { name, .. } = operation {
                                trace!(node = index as u64, name = ?name, "dense_segment_qg_input_node");
                            }
                        }
                    }
                }

                if !is_router
                    && layer == 0
                    && let Some((route_node, route_name)) = cuts
                        .iter()
                        .find(|(node, _)| *node == diagnostic.router_logits)
                    && let Some((route_shape, route_values)) = carried.get(route_node)
                {
                    debug!(
                        original = ?route_node,
                        name = %route_name,
                        shape = ?route_shape,
                        first = ?route_values.get(..route_values.len().min(8)).unwrap_or_default(),
                        min = route_values.iter().copied().fold(f32::INFINITY, f32::min),
                        max = route_values.iter().copied().fold(f32::NEG_INFINITY, f32::max),
                        finite = route_values.iter().all(|value| value.is_finite()),
                        "moe_gather_route_input"
                    );
                }

                let mut requested = BTreeMap::new();
                let prefix_carried_nodes =
                    (layer == 0 && is_router).then_some(&plan.prefix_carried_nodes);
                for node in future_cuts
                    .iter()
                    .filter(|(_, name)| !named.iter().any(|(candidate, _)| *candidate == name))
                    .map(|(node, _)| node)
                    .chain(prefix_carried_nodes.into_iter().flatten())
                    .chain(plan.global_cut_nodes.iter())
                    .chain(future_gather_cuts.iter())
                    .chain(outputs)
                    .filter(|node| {
                        if outputs.contains(node) {
                            return true;
                        }
                        mapping.get(node).is_some_and(|mapped| {
                            !matches!(
                                program.get(mapped.0 as usize),
                                Some(proxima_tensor::op::Op::Input { .. })
                            )
                        })
                    })
                {
                    if let Some(mapped) = mapping.get(node).copied() {
                        requested.insert(mapped, *node);
                    }
                }
                requested.insert(
                    mapping.get(&segment_output).copied().ok_or(
                        InteropError::MissingEvaluatedNode {
                            node: segment_output,
                        },
                    )?,
                    segment_output,
                );
                #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
                retain_moe_segment_readbacks(
                    &mut requested,
                    &plan.router_cut_placements,
                    program,
                );
                let mut requested_nodes: Vec<NodeId> = requested.keys().copied().collect();
                #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
                let mut segment_input_placements = Vec::new();
                #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
                let mut segment_output_placements = Vec::new();
                #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
                for (node, buffer) in &plan.router_cut_placements {
                    trace!(
                        phase = if is_router { "router" } else { "gather" },
                        layer = layer as u64,
                        original = ?node,
                        mapped = ?mapping.get(node),
                        "moe_placement"
                    );
                    if let Some(mapped) = mapping.get(node).copied() {
                        if layer == 39 && *node == NodeId(15) {
                            debug!(
                                original = ?node,
                                mapped = ?mapped,
                                op = ?program.get(mapped.0 as usize),
                                "moe_placement_detail"
                            );
                        }
                        if matches!(program.get(mapped.0 as usize), Some(Op::Input { .. })) {
                            if !is_router && carried.contains_key(node) {
                                // A gdn scan produced this boundary on the
                                // host. Let its carried block bind normally;
                                // an input placement would override it with
                                // the zero placeholder.
                                continue;
                            }
                            segment_input_placements.push((mapped, buffer, 0));
                        } else {
                            segment_output_placements.push((mapped, buffer, 0));
                        }
                    }
                }
                #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
                if layer == 39 && is_router {
                    debug!(
                        layer = 39,
                        inputs = ?segment_input_placements
                            .iter()
                            .map(|(node, _, offset)| (*node, *offset))
                            .collect::<Vec<_>>(),
                        outputs = ?segment_output_placements
                            .iter()
                            .map(|(node, _, offset)| (*node, *offset))
                            .collect::<Vec<_>>(),
                        "moe_placement_bindings"
                    );
                }
                #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
                if let Some(placement) = ssm_placement
                    && placement
                        .maximum_layer
                        .is_none_or(|maximum| layer <= maximum)
                    && let (
                        LayerCacheRoots::Ssm { state_out, .. },
                        Some(state_input),
                        Some((first_buffer, second_buffer)),
                    ) = (
                        &self.layer_roots[layer],
                        placement.input_nodes[layer],
                        placement.buffers[layer].as_ref(),
                    )
                {
                    let (input_buffer, output_buffer) = if placement.use_second_as_input {
                        (second_buffer, first_buffer)
                    } else {
                        (first_buffer, second_buffer)
                    };
                    if let Some(mapped_input) = mapping.get(&state_input).copied() {
                        segment_input_placements.push((mapped_input, input_buffer, 0));
                    }
                    if let Some(mapped_output) = mapping.get(state_out).copied() {
                        segment_output_placements.push((mapped_output, output_buffer, 0));
                        requested_nodes.push(mapped_output);
                    }
                }
                if layer == 3
                    && is_router
                    && std::env::var_os("PROXIMA_DEBUG_DENSE_GRAPH").is_some()
                    && let Some(Op::Reduce(reduce)) = self.program.get(
                        self.moe_layer_diagnostics[layer]
                            .dense_attention_taps
                            .map_or(NodeId(u32::MAX), |taps| taps.q_split)
                            .0 as usize,
                    )
                    && let Some(Op::Elementwise { operands, .. }) =
                        self.program.get(reduce.operand.0 as usize)
                    && let Some((q_product, _)) = operands.first()
                    && let Some(mapped) = mapping.get(q_product)
                {
                    requested_nodes.push(*mapped);
                    for node in [NodeId(39), NodeId(16), NodeId(14), NodeId(15)] {
                        requested_nodes.push(node);
                    }
                }
                requested_nodes.sort_unstable_by_key(|node| node.0);
                requested_nodes.dedup();
                trace!(
                    phase = if is_router { "router" } else { "gather" },
                    layer = layer as u64,
                    program_ops = program.len() as u64,
                    named_inputs = segment_named.len() as u64,
                    requested_nodes = requested_nodes.len() as u64,
                    future_cuts = future_cuts.len() as u64,
                    global_cuts = plan.global_cut_nodes.len() as u64,
                    outputs = outputs.len() as u64,
                    "moe_segment_requests"
                );
                if layer == debug_layer
                    && !is_router
                    && std::env::var_os("PROXIMA_DEBUG_EXPERT_GATHER_PARITY").is_some()
                {
                    if let Some(debug_node) = std::env::var("PROXIMA_DEBUG_EXPERT_GATHER_NODE")
                        .ok()
                        .and_then(|value| value.parse::<u32>().ok())
                    {
                        let mut pending = vec![NodeId(debug_node)];
                        let mut visited = BTreeSet::new();
                        while let Some(debug_node) = pending.pop() {
                            if !visited.insert(debug_node) {
                                continue;
                            }
                            requested_nodes.push(debug_node);
                            match program.get(debug_node.0 as usize) {
                                Some(Op::Elementwise { operands, .. }) => {
                                    pending.extend(operands.iter().map(|(node, _)| *node));
                                }
                                Some(Op::Reduce(reduce)) => pending.push(reduce.operand),
                                _ => {}
                            }
                        }
                    }
                    requested_nodes.sort_unstable_by_key(|node| node.0);
                    requested_nodes.dedup();
                }
                let debug_nonfinite = layer == debug_layer
                    && !is_router
                    && std::env::var_os("PROXIMA_DEBUG_EXPERT_GATHER_NONFINITE").is_some();
                let evaluated = if is_router && !fused_gather {
                    let segment_started = std::time::Instant::now();
                    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
                    let result = if segment_input_placements.is_empty()
                        && segment_output_placements.is_empty()
                    {
                        #[cfg(feature = "instrument")]
                        if routed_segment_profile_selected(layer, "router") {
                            let (evaluated, timings) = runtime.evaluate_segment_op_timed(
                                program,
                                symbols,
                                &segment_named,
                                &requested_nodes,
                                resident_names,
                                &BTreeMap::new(),
                            )?;
                            report_op_timings(position_offset, &timings, program);
                            Ok(evaluated)
                        } else {
                            runtime.evaluate_segment(
                                program,
                                symbols,
                                &segment_named,
                                &requested_nodes,
                                resident_names,
                                None,
                            )
                        }
                        #[cfg(not(feature = "instrument"))]
                        runtime.evaluate_segment(
                            program,
                            symbols,
                            &segment_named,
                            &requested_nodes,
                            resident_names,
                            None,
                        )
                    } else {
                        let empty_expert_sources = BTreeMap::new();
                        #[cfg(feature = "instrument")]
                        if routed_segment_profile_selected(layer, "router") {
                            let (evaluated, timings) = runtime
                                .evaluate_segment_op_timed_with_placements(
                                    program,
                                    symbols,
                                    &segment_named,
                                    &requested_nodes,
                                    resident_names,
                                    SegmentPlacements {
                                        input_placements: &segment_input_placements,
                                        output_placements: &segment_output_placements,
                                    },
                                )?;
                            report_op_timings(position_offset, &timings, program);
                            Ok(evaluated)
                        } else {
                            runtime.evaluate_segment_with_placements_and_expert_sources(
                                program,
                                symbols,
                                &segment_named,
                                &requested_nodes,
                                resident_names,
                                &SegmentMetalBindings {
                                    input_placements: &segment_input_placements,
                                    output_placements: &segment_output_placements,
                                    expert_sources: &empty_expert_sources,
                                },
                            )
                        }
                        #[cfg(not(feature = "instrument"))]
                        runtime.evaluate_segment_with_placements_and_expert_sources(
                            program,
                            symbols,
                            &segment_named,
                            &requested_nodes,
                            resident_names,
                            &SegmentMetalBindings {
                                input_placements: &segment_input_placements,
                                output_placements: &segment_output_placements,
                                expert_sources: &empty_expert_sources,
                            },
                        )
                    };
                    #[cfg(not(all(feature = "metal-output-placement", target_os = "macos")))]
                    let result = runtime.evaluate_segment(
                        program,
                        symbols,
                        &segment_named,
                        &requested_nodes,
                        resident_names,
                        None,
                    );
                    #[cfg(feature = "instrument")]
                    {
                        router_elapsed_us += segment_started.elapsed().as_micros() as u64;
                    }
                    debug!(
                        phase = "router",
                        layer = layer as u64,
                        elapsed_us = segment_started.elapsed().as_micros() as u64,
                        "moe_segment"
                    );
                    let evaluated = result?;
                    if layer == 3
                        && std::env::var_os("PROXIMA_DEBUG_DENSE_GRAPH").is_some()
                        && let Some(Op::Reduce(reduce)) = self.program.get(
                            self.moe_layer_diagnostics[layer]
                                .dense_attention_taps
                                .map_or(NodeId(u32::MAX), |taps| taps.q_split)
                                .0 as usize,
                        )
                        && let Some(Op::Elementwise { operands, .. }) =
                            self.program.get(reduce.operand.0 as usize)
                        && let Some((q_product, _)) = operands.first()
                        && let Some(mapped_product) = mapping.get(q_product)
                    {
                        let mut exact_scratch = proxima_tensor::cpu::BufferPools::default();
                        let mut exact_validated = None;
                        let exact =
                            evaluate_quantized_named_exact_with_scratch_and_experts_with_binder(
                                program,
                                symbols,
                                &segment_named,
                                &requested_nodes,
                                &mut exact_scratch,
                                &mut exact_validated,
                                None,
                                omega::cpu_step::cpu_step_binder,
                            )?;
                        trace!(
                            mapped = mapped_product.0,
                            runtime = ?evaluated.get(*mapped_product).map(|(values, _)| values
                                .iter()
                                .take(4)
                                .copied()
                                .collect::<Vec<_>>()),
                            exact = ?exact.get(*mapped_product).map(|(values, _)| values
                                .iter()
                                .take(4)
                                .copied()
                                .collect::<Vec<_>>()),
                            "dense_segment_qg_compare"
                        );
                        for node in [NodeId(39), NodeId(16), NodeId(14), NodeId(15)] {
                            trace!(
                                node = node.0,
                                runtime = ?evaluated.get(node).map(|(values, shape)| (
                                    shape.to_vec(),
                                    values.iter().take(4).copied().collect::<Vec<_>>(),
                                )),
                                exact = ?exact.get(node).map(|(values, shape)| (
                                    shape.to_vec(),
                                    values.iter().take(4).copied().collect::<Vec<_>>(),
                                )),
                                "dense_segment_qg_local"
                            );
                        }
                    }
                    if std::env::var_os("PROXIMA_DEBUG_EXPERT_ROUTER_PARITY").is_some()
                        && layer == debug_layer
                    {
                        let mut scratch = proxima_tensor::cpu::BufferPools::default();
                        let mut validated = None;
                        let expected =
                            evaluate_quantized_named_exact_with_scratch_and_experts_with_binder(
                                program,
                                symbols,
                                &segment_named,
                                &requested_nodes,
                                &mut scratch,
                                &mut validated,
                                None,
                                omega::cpu_step::cpu_step_binder,
                            )?;
                        let mapped_output = mapping.get(&segment_output).copied().ok_or(
                            InteropError::MissingEvaluatedNode {
                                node: segment_output,
                            },
                        )?;
                        if let (Some((actual_values, _)), Some((expected_values, _))) =
                            (evaluated.get(mapped_output), expected.get(mapped_output))
                        {
                            let (index, maximum) = actual_values
                                .iter()
                                .zip(expected_values)
                                .enumerate()
                                .map(|(index, (actual, expected))| {
                                    (index, (actual - expected).abs())
                                })
                                .max_by(|left, right| left.1.total_cmp(&right.1))
                                .unwrap_or((0, 0.0));
                            debug!(
                                layer = layer as u64,
                                node = segment_output.0,
                                max_abs = maximum,
                                index = index as u64,
                                metal = actual_values.get(index).copied().unwrap_or_default(),
                                cpu = expected_values.get(index).copied().unwrap_or_default(),
                                shape = actual_values.len() as u64,
                                "moe_router_parity"
                            );
                        }
                    }
                    evaluated
                } else {
                    let selected_sidecar = if let Some(sidecar) = &self.expert_sidecar
                        && (sidecar.uses_file_reads() || sidecar.has_checkpoint_file())
                    {
                        #[cfg(feature = "instrument")]
                        let sidecar_read_started = read_ticks();
                        self.touch_region(crate::mapped_residency::EXPERT_SIDECAR_REGION);
                        sidecar.read_selected_with_checkpoint_admitting(
                            layer,
                            expert_slab.selected_experts(layer),
                            expert_slab,
                            &mut *sidecar_read_scratch,
                            &crate::expert_sidecar::CheckpointAdmission {
                                checkpoint_mapping: Some(self.checkpoint_mapping),
                                current_decisions: current_sources.borrow().as_slice(),
                                admit_low_copy: moe_admit_low_copy,
                            },
                        )?;
                        {
                            #[cfg(feature = "instrument")]
                            let sidecar_read_elapsed_us =
                                ticks_to_nanos(elapsed_ticks(sidecar_read_started)) / 1_000;
                            #[cfg(not(feature = "instrument"))]
                            let sidecar_read_elapsed_us = 0;
                            trace!(
                                layer = layer as u64,
                                ranges = sidecar_read_scratch.ranges_read,
                                bytes = sidecar_read_scratch.bytes_read,
                                low_ranges = sidecar_read_scratch.low_ranges_read,
                                high_ranges = sidecar_read_scratch.high_ranges_read,
                                high_cache_hits = sidecar_read_scratch.high_cache_hits,
                                high_cache_misses = sidecar_read_scratch.high_cache_misses,
                                elapsed_us = sidecar_read_elapsed_us,
                                "moe_bounded_expert_reads"
                            );
                        }
                        Some(&*sidecar_read_scratch)
                    } else {
                        None
                    };
                    #[cfg(feature = "gpu")]
                    let sidecar_mapping = self
                        .expert_sidecar
                        .as_ref()
                        .map(crate::expert_sidecar::MappedExpertSidecar::mapping_bytes);
                    #[cfg(not(feature = "gpu"))]
                    let sidecar_mapping = None;
                    let mut expert_entries_scratch = Vec::with_capacity(3);
                    let expert_sources = expert_slab.sources_for_layer_with_sidecar(
                        layer,
                        sidecar_mapping,
                        selected_sidecar,
                        &mut expert_entries_scratch,
                    )?;
                    let mapped_expert_sources =
                        if std::env::var_os("PROXIMA_DEBUG_DISABLE_EXPERT_SOURCES").is_some() {
                            BTreeMap::new()
                        } else {
                            map_expert_sources_to_segment(
                                self.family(),
                                layer,
                                &self.program,
                                program,
                                &expert_sources,
                            )?
                        };
                    trace!(
                        nodes = ?mapped_expert_sources.keys().collect::<Vec<_>>(),
                        "moe_mapped_expert_source"
                    );
                    let segment_started = std::time::Instant::now();
                    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
                    let result = if segment_input_placements.is_empty()
                        && segment_output_placements.is_empty()
                    {
                        #[cfg(feature = "instrument")]
                        if routed_segment_profile_selected(layer, "gather") {
                            let (evaluated, timings) = runtime.evaluate_segment_op_timed(
                                program,
                                symbols,
                                &segment_named,
                                &requested_nodes,
                                resident_names,
                                &mapped_expert_sources,
                            )?;
                            report_op_timings(position_offset, &timings, program);
                            Ok(evaluated)
                        } else {
                            runtime.evaluate_segment(
                                program,
                                symbols,
                                &segment_named,
                                &requested_nodes,
                                resident_names,
                                Some(&mapped_expert_sources),
                            )
                        }
                        #[cfg(not(feature = "instrument"))]
                        runtime.evaluate_segment(
                            program,
                            symbols,
                            &segment_named,
                            &requested_nodes,
                            resident_names,
                            Some(&mapped_expert_sources),
                        )
                    } else {
                        runtime.evaluate_segment_with_placements_and_expert_sources(
                            program,
                            symbols,
                            &segment_named,
                            &requested_nodes,
                            resident_names,
                            &SegmentMetalBindings {
                                input_placements: &segment_input_placements,
                                output_placements: &segment_output_placements,
                                expert_sources: &mapped_expert_sources,
                            },
                        )
                    };
                    #[cfg(all(
                        feature = "instrument",
                        feature = "metal",
                        target_os = "macos",
                        not(feature = "metal-output-placement")
                    ))]
                    let result = if routed_segment_profile_selected(layer, "gather") {
                        let (evaluated, timings) = runtime.evaluate_segment_op_timed(
                            program,
                            symbols,
                            &segment_named,
                            &requested_nodes,
                            resident_names,
                            &mapped_expert_sources,
                        )?;
                        report_op_timings(position_offset, &timings, program);
                        Ok(evaluated)
                    } else {
                        runtime.evaluate_segment(
                            program,
                            symbols,
                            &segment_named,
                            &requested_nodes,
                            resident_names,
                            Some(&mapped_expert_sources),
                        )
                    };
                    #[cfg(not(any(
                        all(feature = "metal-output-placement", target_os = "macos"),
                        all(
                            feature = "instrument",
                            feature = "metal",
                            target_os = "macos",
                            not(feature = "metal-output-placement")
                        )
                    )))]
                    let result = runtime.evaluate_segment(
                        program,
                        symbols,
                        &segment_named,
                        &requested_nodes,
                        resident_names,
                        Some(&mapped_expert_sources),
                    );
                    if layer == 3
                        && is_router
                        && std::env::var_os("PROXIMA_DEBUG_DENSE_GRAPH").is_some()
                        && let Some(Op::Reduce(reduce)) = self.program.get(
                            self.moe_layer_diagnostics[layer]
                                .dense_attention_taps
                                .map_or(NodeId(u32::MAX), |taps| taps.q_split)
                                .0 as usize,
                        )
                        && let Some(Op::Elementwise { operands, .. }) =
                            self.program.get(reduce.operand.0 as usize)
                        && let Some((q_product, _)) = operands.first()
                        && let Some(mapped_product) = mapping.get(q_product)
                    {
                        let mut exact_scratch = proxima_tensor::cpu::BufferPools::default();
                        let mut exact_validated = None;
                        let exact =
                            evaluate_quantized_named_exact_with_scratch_and_experts_with_binder(
                                program,
                                symbols,
                                &segment_named,
                                &requested_nodes,
                                &mut exact_scratch,
                                &mut exact_validated,
                                Some(&mapped_expert_sources),
                                omega::cpu_step::cpu_step_binder,
                            )?;
                        trace!(
                            mapped = mapped_product.0,
                            runtime = ?result.as_ref().ok().and_then(|values| {
                                values.get(*mapped_product).map(|(values, _)| {
                                    values.iter().take(4).copied().collect::<Vec<_>>()
                                })
                            }),
                            exact = ?exact.get(*mapped_product).map(|(values, _)| values
                                .iter()
                                .take(4)
                                .copied()
                                .collect::<Vec<_>>()),
                            "dense_segment_qg_compare"
                        );
                    }
                    if (layer == debug_layer
                        && std::env::var_os("PROXIMA_DEBUG_EXPERT_GATHER_PARITY").is_some())
                        || debug_nonfinite
                    {
                        let mut scratch = proxima_tensor::cpu::BufferPools::default();
                        let mut validated = None;
                        let expected =
                            evaluate_quantized_named_exact_with_scratch_and_experts_with_binder(
                                program,
                                symbols,
                                &segment_named,
                                &requested_nodes,
                                &mut scratch,
                                &mut validated,
                                Some(&mapped_expert_sources),
                                omega::cpu_step::cpu_step_binder,
                            )?;
                        if debug_nonfinite && let Ok(actual) = &result {
                            let first_actual = first_nonfinite_node_value(actual, &requested_nodes);
                            let first_cpu = first_nonfinite_node_value(&expected, &requested_nodes);
                            let first = first_actual.as_ref().or(first_cpu.as_ref());
                            if let Some(first) = first {
                                let cpu_counterpart = expected
                                    .get(first.node)
                                    .and_then(|(values, _)| values.get(first.index))
                                    .copied();
                                let metal_counterpart = actual
                                    .get(first.node)
                                    .and_then(|(values, _)| values.get(first.index))
                                    .copied();
                                debug!(
                                    layer = layer as u64,
                                    local_node = ?first.node,
                                    name = ?program[first.node.0 as usize].name(),
                                    op = ?program[first.node.0 as usize],
                                    element = first.index as u64,
                                    value = first.value,
                                    shape = ?first.shape,
                                    metal = ?metal_counterpart,
                                    cpu = ?cpu_counterpart,
                                    "moe_first_nonfinite_gather"
                                );
                                if let Some(Op::Elementwise { operands, .. }) =
                                    program.get(first.node.0 as usize)
                                {
                                    for (operand, _) in operands {
                                        let metal_value = actual
                                            .get(*operand)
                                            .and_then(|(values, _)| values.get(first.index))
                                            .copied();
                                        let cpu_value = expected
                                            .get(*operand)
                                            .and_then(|(values, _)| values.get(first.index))
                                            .copied();
                                        debug!(
                                            local = ?operand,
                                            op = ?program.get(operand.0 as usize),
                                            metal = ?metal_value,
                                            cpu = ?cpu_value,
                                            "moe_nonfinite_operand"
                                        );
                                    }
                                }
                            } else {
                                debug!(
                                    layer = layer as u64,
                                    result = "none",
                                    local_nodes = requested_nodes.len() as u64,
                                    "moe_first_nonfinite_gather"
                                );
                            }
                        }
                        let debug_local_node = std::env::var("PROXIMA_DEBUG_EXPERT_GATHER_NODE")
                            .ok()
                            .and_then(|value| value.parse::<u32>().ok())
                            .map(NodeId);
                        let parity_node = debug_local_node
                            .and_then(|local| {
                                mapping.iter().find_map(|(original, mapped)| {
                                    (*mapped == local).then_some(*original)
                                })
                            })
                            .unwrap_or(segment_output);
                        let mapped_output = mapping
                            .get(&parity_node)
                            .copied()
                            .ok_or(InteropError::MissingEvaluatedNode { node: parity_node })?;
                        if let (Ok(actual), Some((expected_values, _))) =
                            (&result, expected.get(mapped_output))
                            && let Some((actual_values, _)) = actual.get(mapped_output)
                        {
                            let (index, maximum) = actual_values
                                .iter()
                                .zip(expected_values)
                                .enumerate()
                                .map(|(index, (actual, expected))| {
                                    (index, (actual - expected).abs())
                                })
                                .max_by(|left, right| left.1.total_cmp(&right.1))
                                .unwrap_or((0, 0.0));
                            debug!(
                                layer = layer as u64,
                                node = parity_node.0,
                                original_op = ?self.program
                                    .get(parity_node.0 as usize)
                                    .map(|operation| operation.name()),
                                max_abs = maximum,
                                index = index as u64,
                                metal = actual_values.get(index).copied().unwrap_or_default(),
                                cpu = expected_values.get(index).copied().unwrap_or_default(),
                                "moe_gather_parity"
                            );
                        }
                        if let Ok(actual) = &result {
                            if std::env::var_os("PROXIMA_DEBUG_EXPERT_GATHER_DIGEST").is_some() {
                                for node in &requested_nodes {
                                    let Some((actual_values, actual_shape)) = actual.get(*node)
                                    else {
                                        continue;
                                    };
                                    let Some((expected_values, expected_shape)) =
                                        expected.get(*node)
                                    else {
                                        continue;
                                    };
                                    let maximum = actual_values
                                        .iter()
                                        .zip(expected_values)
                                        .map(|(actual, expected)| (actual - expected).abs())
                                        .fold(0.0_f32, f32::max);
                                    trace!(
                                        layer = layer as u64,
                                        node = ?node,
                                        name = ?program[node.0 as usize].name(),
                                        actual_shape = ?actual_shape,
                                        expected_shape = ?expected_shape,
                                        max_abs = maximum,
                                        actual_first = ?actual_values.iter().take(4).copied().collect::<Vec<_>>(),
                                        expected_first = ?expected_values.iter().take(4).copied().collect::<Vec<_>>(),
                                        "moe_gather_digest"
                                    );
                                }
                            }
                            if std::env::var_os("PROXIMA_DEBUG_EXPERT_GATHER_GRAPH").is_some() {
                                let graph_root =
                                    std::env::var("PROXIMA_DEBUG_EXPERT_GATHER_GRAPH_NODE")
                                        .ok()
                                        .and_then(|value| value.parse::<u32>().ok())
                                        .map(NodeId)
                                        .unwrap_or(parity_node);
                                let mut pending = vec![graph_root];
                                let mut visited = BTreeSet::new();
                                while let Some(node) = pending.pop() {
                                    if !visited.insert(node) {
                                        continue;
                                    }
                                    let Some(operation) = program.get(node.0 as usize) else {
                                        continue;
                                    };
                                    match operation {
                                        proxima_tensor::op::Op::Input { name, .. } => {
                                            trace!(node = ?node, name = ?name, "moe_gather_graph_input");
                                        }
                                        proxima_tensor::op::Op::Elementwise {
                                            operands, ..
                                        } => {
                                            pending.extend(
                                                operands.iter().map(|(operand, _)| *operand),
                                            );
                                        }
                                        proxima_tensor::op::Op::Reduce(reduce) => {
                                            pending.push(reduce.operand)
                                        }
                                        _ => {}
                                    }
                                }
                            }
                            for node in &requested_nodes {
                                let Some((actual_values, _)) = actual.get(*node) else {
                                    continue;
                                };
                                let Some((expected_values, _)) = expected.get(*node) else {
                                    continue;
                                };
                                let maximum = actual_values
                                    .iter()
                                    .zip(expected_values)
                                    .map(|(actual, expected)| (actual - expected).abs())
                                    .fold(0.0_f32, f32::max);
                                if maximum > 1.0e-3 {
                                    debug!(
                                        layer = layer as u64,
                                        node = ?node,
                                        name = ?program[node.0 as usize].name(),
                                        op = ?program[node.0 as usize],
                                        max_abs = maximum,
                                        "moe_first_gather_divergence"
                                    );
                                    if let proxima_tensor::op::Op::Elementwise {
                                        operands, ..
                                    } = &program[node.0 as usize]
                                    {
                                        for (operand_index, (operand, _)) in
                                            operands.iter().enumerate()
                                        {
                                            if let (
                                                Some((actual_operand, _)),
                                                Some((expected_operand, _)),
                                            ) = (actual.get(*operand), expected.get(*operand))
                                            {
                                                let operand_maximum = actual_operand
                                                    .iter()
                                                    .zip(expected_operand)
                                                    .map(|(actual, expected)| {
                                                        (actual - expected).abs()
                                                    })
                                                    .fold(0.0_f32, f32::max);
                                                debug!(
                                                    node = ?operand,
                                                    index = operand_index as u64,
                                                    max_abs = operand_maximum,
                                                    "moe_gather_operand"
                                                );
                                            }
                                        }
                                    }
                                    break;
                                }
                            }
                        }
                    }
                    #[cfg(feature = "instrument")]
                    {
                        gather_elapsed_us += segment_started.elapsed().as_micros() as u64;
                    }
                    debug!(
                        phase = "gather",
                        layer = layer as u64,
                        elapsed_us = segment_started.elapsed().as_micros() as u64,
                        "moe_segment"
                    );
                    result?
                };
                if layer == 3
                    && is_router
                    && std::env::var_os("PROXIMA_DEBUG_DENSE_GRAPH").is_some()
                    && let Some(Op::Reduce(reduce)) = self.program.get(
                        self.moe_layer_diagnostics[layer]
                            .dense_attention_taps
                            .map_or(NodeId(u32::MAX), |taps| taps.q_split)
                            .0 as usize,
                    )
                    && let Some(Op::Elementwise { operands, .. }) =
                        self.program.get(reduce.operand.0 as usize)
                    && let Some((q_product, _)) = operands.first()
                    && let Some(mapped) = mapping.get(q_product)
                    && let Some((values, shape)) = evaluated.get(*mapped)
                {
                    trace!(
                        mode = if position_offset > 0 { "cached" } else { "scan" },
                        layer = 3,
                        phase = "router",
                        node = q_product.0,
                        mapped = mapped.0,
                        shape = ?shape,
                        first4 = ?values.iter().take(4).copied().collect::<Vec<_>>(),
                        "dense_segment_qg_product"
                    );
                }
                #[cfg(feature = "instrument")]
                {
                    segment_execution_count += 1;
                    let readback_bytes = requested_nodes
                        .iter()
                        .filter_map(|node| evaluated.get(*node))
                        .map(|(values, _)| values.len() as u64 * core::mem::size_of::<f32>() as u64)
                        .sum::<u64>();
                    if is_router {
                        router_readback_bytes += readback_bytes;
                    } else {
                        gather_readback_bytes += readback_bytes;
                    }
                    debug!(
                        layer = layer as u64,
                        phase = if is_router { "router" } else { "gather" },
                        requested_nodes = requested_nodes.len() as u64,
                        readback_bytes,
                        "pre-gather segment returned requested payload bytes"
                    );
                    if event_enabled(module_path!(), Level::TRACE) {
                        let mut returned = requested
                            .iter()
                            .filter_map(|(mapped, original)| {
                                evaluated.get(*mapped).map(|(values, shape)| {
                                    (
                                        original.0,
                                        mapped.0,
                                        values.len() as u64 * core::mem::size_of::<f32>() as u64,
                                        shape.to_vec(),
                                        program
                                            .get(mapped.0 as usize)
                                            .and_then(|operation| operation.name()),
                                    )
                                })
                            })
                            .collect::<Vec<_>>();
                        returned.sort_unstable_by_key(|entry| core::cmp::Reverse(entry.2));
                        trace!(
                            phase = if is_router { "router" } else { "gather" },
                            layer = layer as u64,
                            nodes = ?returned,
                            "moe_segment_returned_bytes"
                        );
                    }
                }
                if is_router || fused_gather {
                    let mapped_router = mapping.get(&diagnostic.router_logits).copied().ok_or(
                        InteropError::MissingEvaluatedNode {
                            node: diagnostic.router_logits,
                        },
                    )?;
                    let (router_logits, router_shape) =
                        evaluated
                            .get(mapped_router)
                            .ok_or(InteropError::MissingEvaluatedNode {
                                node: diagnostic.router_logits,
                            })?;
                    visit_moe_router_boundary(
                        phase_layer,
                        position_offset,
                        RouterLogits {
                            values: router_logits,
                            shape: router_shape,
                        },
                        RouterExpertCounts {
                            family: self.family(),
                            expert_count: self.architecture.expert_count as usize,
                            expert_used_count: self.architecture.expert_used_count as usize,
                        },
                        &mut routed_experts,
                        expert_slab,
                        &mut before_gather,
                    )?;
                }
                for (mapped, original) in requested {
                    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
                    if plan.router_cut_placements.contains_key(&original) {
                        continue;
                    }
                    if evaluated.is_placed(mapped) {
                        // `finish` deliberately omits caller-owned output buffers from
                        // `Evaluated`; retain the original graph identity so the
                        // aggregate result preserves that placement contract.
                        placed_results.insert(original);
                        continue;
                    }
                    let (values, shape) = evaluated.get(mapped).ok_or_else(|| {
                        {
                            #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
                            let placed = plan.router_cut_placements.contains_key(&original);
                            #[cfg(not(all(
                                feature = "metal-output-placement",
                                target_os = "macos"
                            )))]
                            let placed = false;
                            debug!(
                                phase = if is_router { "router" } else { "gather" },
                                original = ?original,
                                mapped = ?mapped,
                                placed,
                                op = ?self.program.get(original.0 as usize),
                                "moe_missing_evaluated_node"
                            );
                        }
                        InteropError::MissingEvaluatedNode { node: original }
                    })?;
                    if future_cuts.iter().any(|(node, _)| *node == original)
                        || future_gather_cuts.contains(&original)
                        || plan.prefix_carried_nodes.contains(&original)
                        || plan.global_cut_nodes.contains(&original)
                        || original == segment_output
                    {
                        carried.insert(original, (shape.to_vec(), values.to_vec()));
                    }
                    if outputs.contains(&original) {
                        results.insert(original, (shape.to_vec(), values.to_vec()));
                    }
                }
                let output_id = mapping.get(&segment_output).copied().ok_or(
                    InteropError::MissingEvaluatedNode {
                        node: segment_output,
                    },
                )?;
                if let Some((values, shape)) = evaluated.get(output_id) {
                    if !is_router && values.iter().any(|value| !value.is_finite()) {
                        let first_nonfinite = values
                            .iter()
                            .enumerate()
                            .find(|(_, value)| !value.is_finite())
                            .map(|(index, value)| (index, *value));
                        warn!(
                            layer = layer as u64,
                            node = ?segment_output,
                            first = ?first_nonfinite,
                            "moe_nonfinite_gather"
                        );
                        return Err(InteropError::PreGatherExecutionUnsupported {
                            architecture: String::from(self.family()),
                            reason: alloc::format!(
                                "layer {layer} node {segment_output:?} expert gather produced a non-finite value first={first_nonfinite:?}"
                            ),
                        });
                    }
                    {
                        let nan_count = values.iter().filter(|value| value.is_nan()).count();
                        let min = values.iter().copied().fold(f32::INFINITY, f32::min);
                        let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        trace!(
                            layer = layer as u64,
                            phase = if is_router { "router" } else { "gather" },
                            node = ?segment_output,
                            elements = values.len() as u64,
                            nan_count = nan_count as u64,
                            min,
                            max,
                            first = ?values.get(..values.len().min(4)).unwrap_or_default(),
                            "moe_segment_output"
                        );
                    }
                    carried.insert(segment_output, (shape.to_vec(), values.to_vec()));
                }
            }
            #[cfg(unix)]
            if std::env::var("PROXIMA_EXPERT_SIDECAR_DISCARD_PER_LAYER")
                .ok()
                .as_deref()
                == Some("1")
                && let Some(sidecar) = &self.expert_sidecar
            {
                sidecar.discard_resident_pages()?;
            }
            // Sidecar payloads are an mmap, so leaving every low-codec page
            // resident turns a bounded device slab into an unbounded host
            // footprint over a long decode. Discard only the routes consumed
            // by this layer; `KEEP_PAGES` is an explicit diagnostic opt-out.
            #[cfg(all(feature = "metal", target_os = "macos"))]
            if std::env::var_os("PROXIMA_EXPERT_SIDECAR_KEEP_PAGES").is_none()
                && let Some(sidecar) = &self.expert_sidecar
            {
                let mut discarded = BTreeSet::new();
                for route in &routed_experts {
                    let address = crate::residency::ExpertAddress {
                        layer,
                        expert: route.expert,
                    };
                    if discarded.insert((address.layer, address.expert)) {
                        sidecar.discard_expert_low(address)?;
                    }
                }
            }
            #[cfg(all(feature = "metal", target_os = "macos"))]
            if std::env::var_os("PROXIMA_CHECKPOINT_DISCARD_PER_LAYER").is_some() {
                let discard = if std::env::var_os("PROXIMA_CHECKPOINT_DISCARD_PER_LAYER_IMMEDIATE")
                    .is_some()
                {
                    omega::discard_checkpoint_mmap_range_immediate
                } else {
                    omega::discard_checkpoint_mmap_range
                };
                discard(self.checkpoint_mapping).map_err(|error| {
                    InteropError::PreGatherExecutionUnsupported {
                        architecture: String::from(self.family()),
                        reason: error.to_string(),
                    }
                })?;
            }
            let keep: BTreeSet<NodeId> = next_cuts.iter().map(|(node, _)| *node).collect();
            // A gather segment may carry an intermediate produced by the
            // preceding layer's gather rather than by its router. Retain
            // every such cut until its consumer layer instead of assuming
            // the next router cut list is complete.
            let keep: BTreeSet<NodeId> = keep
                .into_iter()
                .chain(segments.future_gather_cuts.iter().copied())
                .collect();
            // Keep only the handful of graph inputs that every layer may
            // reference, plus the explicit next-segment cuts. Expert stack
            // inputs are excluded above and can never enter this carry set.
            carried.retain(|node, _| {
                plan.prefix_carried_nodes.contains(node)
                    || keep.contains(node)
                    || matches!(
                        self.program[node.0 as usize],
                        proxima_tensor::op::Op::Constant { .. }
                    )
            });
            layer += 1;
        }

        let (suffix_program, suffix_cuts, suffix_mapping) = &plan.suffix;
        let mut requested = BTreeMap::new();
        for &node in outputs {
            if results.contains_key(&node) || placed_results.contains(&node) {
                continue;
            }
            if let Some(mapped) = suffix_mapping.get(&node).copied() {
                requested.insert(mapped, node);
            }
        }
        let suffix_executed = !requested.is_empty();
        if suffix_executed {
            let mut suffix_named: Vec<(&str, QuantizedBlock<'_>)> = named
                .iter()
                .copied()
                .filter(|(name, _)| {
                    suffix_program
                        .iter()
                        .any(|operation| operation.name() == Some(*name))
                })
                .collect();
            for (node, name) in suffix_cuts {
                if suffix_named.iter().any(|(candidate, _)| *candidate == name) {
                    continue;
                }
                let (_, values) = carried.get(node).ok_or_else(|| {
                    InteropError::PreGatherExecutionUnsupported {
                        architecture: String::from(self.family()),
                        reason: alloc::format!("suffix missing cut node {node:?} ({name})"),
                    }
                })?;
                suffix_named.push((name.as_str(), QuantizedBlock::Float32(values)));
            }
            let requested_nodes: Vec<NodeId> = requested.keys().copied().collect();
            let evaluated = runtime.evaluate_segment(
                suffix_program,
                symbols,
                &suffix_named,
                &requested_nodes,
                resident_names,
                None,
            )?;
            #[cfg(feature = "instrument")]
            {
                segment_execution_count += 1;
            }
            for (mapped, original) in requested {
                let (values, shape) = evaluated.get(mapped).ok_or_else(|| {
                    debug!(
                        phase = "suffix",
                        node = ?original,
                        mapped = ?mapped,
                        "moe_missing_evaluated_node"
                    );
                    InteropError::MissingEvaluatedNode { node: original }
                })?;
                results.insert(original, (shape.to_vec(), values.to_vec()));
            }
        }
        #[cfg(feature = "instrument")]
        {
            debug!(
                position_offset = position_offset as u64,
                layer_count = plan.layers.len() as u64,
                segment_execution_count,
                suffix_executed,
                router_elapsed_us,
                gather_elapsed_us,
                router_readback_bytes,
                gather_readback_bytes,
                "pre-gather segment census recorded after requested outputs completed"
            );
            debug!(
                position = position_offset as u64,
                layers = plan.layers.len() as u64,
                segments = segment_execution_count,
                suffix_executed,
                router_elapsed_us,
                gather_elapsed_us,
                router_readback_bytes,
                gather_readback_bytes,
                "moe_segment_summary"
            );
        }

        let ordered_results = outputs
            .iter()
            .filter(|node| !placed_results.contains(node))
            .map(|node| {
                results
                    .remove(node)
                    .map(|(shape, values)| (*node, shape, values))
                    .ok_or(InteropError::MissingEvaluatedNode { node: *node })
            })
            .collect::<Result<Vec<_>, _>>()?;
        #[cfg(unix)]
        if std::env::var("PROXIMA_EXPERT_SIDECAR_DISCARD")
            .ok()
            .as_deref()
            == Some("1")
            && let Some(sidecar) = &self.expert_sidecar
        {
            sidecar.discard_resident_pages()?;
        }
        Ok(Evaluated::from_parts_with_placed(
            self.logits_root,
            ordered_results,
            None,
            placed_results,
        ))
    }

    /// Graph-level producer boundaries for every recurrent-routed layer, in layer
    /// order. Non-recurrent-routed models return an empty slice.
    #[must_use]
    pub fn moe_layer_diagnostics(
        &self,
    ) -> &[crate::recurrent_routed_interval::MoeLayerDiagnostics] {
        &self.moe_layer_diagnostics
    }

    /// This checkpoint's own transformer block count
    /// (`{architecture}.block_count`, [`ModelHparams::block_count`]).
    #[must_use]
    pub fn layer_count(&self) -> u32 {
        self.architecture.block_count
    }

    /// How many ops the forward program this load lowered holds; a config
    /// edit that changes the schedule changes this count.
    #[must_use]
    pub fn op_count(&self) -> usize {
        self.program.len()
    }

    /// The checkpoint file's own byte length at load time (`file_bytes.len()`
    /// passed to [`Self::load`]/[`Self::load_from_safetensors`]) -- the
    /// on-disk size a live indicator reports, not this call's resident
    /// memory footprint (weights may be memory-mapped rather than copied;
    /// see `crate::bind_leaves::bind_program_leaves`'s own doc for which tensors are
    /// borrowed versus owned).
    #[must_use]
    pub fn checkpoint_bytes(&self) -> usize {
        self.checkpoint_bytes
    }

    /// Content hash of the decode program this model runs. Two loads with
    /// the same checkpoint, descriptor and rule set produce the same value;
    /// a rule that retargets a recoded leaf changes it.
    #[must_use]
    pub const fn program_hash(&self) -> u64 {
        self.program_hash
    }

    /// `(high, low)` HOBBIT route decisions the last decode observed. Both
    /// zero when `moe_expert_precision.enabled` is false or the model has no
    /// attached low-codec sidecar.
    #[must_use]
    pub fn moe_precision_counts(&self) -> (u64, u64) {
        (
            self.moe_high_decisions
                .load(core::sync::atomic::Ordering::Relaxed),
            self.moe_low_decisions
                .load(core::sync::atomic::Ordering::Relaxed),
        )
    }

    /// Builds the universal per-expert plan from one selection snapshot.
    /// The calibration run must have populated
    /// `proxima_tensor::cpu`'s routed-expert counter; the snapshot drains it.
    #[must_use]
    pub fn hobbit_plan_from_selection(
        &self,
        low_expert_ppm: u32,
    ) -> crate::hobbit_plan::HobbitExpertPlan {
        let counts = self.hobbit_selection_snapshot();
        self.hobbit_plan_from_counts(&counts, low_expert_ppm)
    }

    /// Drains the routed-expert selection counter into a local snapshot. A
    /// calibration run must have populated it; an empty snapshot means the
    /// calibration used a path that does not record selections.
    #[must_use]
    pub fn hobbit_selection_snapshot(&self) -> alloc::vec::Vec<crate::hobbit_plan::HobbitSelection> {
        let layers = self.architecture.block_count as usize;
        let experts = self.architecture.expert_count as usize;
        proxima_tensor::cpu::snapshot_expert_selection_top_n(layers.saturating_mul(experts).max(1))
            .into_iter()
            .map(|(node, expert, count, ema)| crate::hobbit_plan::HobbitSelection {
                node,
                expert,
                count,
                ema_fixed: crate::fixed_point!(ema),
            })
            .collect()
    }

    /// Builds the per-layer universal plan from an explicit snapshot.
    #[must_use]
    pub fn hobbit_layer_plan_from_counts(
        &self,
        counts: &[crate::hobbit_plan::HobbitSelection],
        low_layer_ppm: u32,
    ) -> crate::hobbit_plan::HobbitLayerPlan {
        let slab = self.expert_slab.lock();
        crate::hobbit_plan::HobbitLayerPlan::from_selection(
            counts,
            |node| slab.model_layer_for_weight_node(node),
            self.architecture.block_count,
            low_layer_ppm,
        )
    }

    /// Builds the plan from an explicit snapshot.
    #[must_use]
    pub fn hobbit_plan_from_counts(
        &self,
        counts: &[crate::hobbit_plan::HobbitSelection],
        low_expert_ppm: u32,
    ) -> crate::hobbit_plan::HobbitExpertPlan {
        let slab = self.expert_slab.lock();
        crate::hobbit_plan::HobbitExpertPlan::from_selection(
            counts,
            |node| slab.model_layer_for_weight_node(node),
            self.architecture.block_count,
            self.architecture.expert_count,
            low_expert_ppm,
        )
    }

    /// Installs the plan's low experts into the attached sidecar view. Every
    /// expert outside the set keeps the checkpoint copy; the slab's own
    /// `sources_for_step` then returns the mixed table on both CPU and GPU.
    ///
    /// # Errors
    ///
    /// [`InteropError::UnsupportedServingConfig`] when no sidecar is attached;
    /// the sidecar's typed address/range errors when a plan entry is outside
    /// the checkpoint.
    pub fn apply_hobbit_expert_plan(
        &self,
        plan: &crate::hobbit_plan::HobbitExpertPlan,
    ) -> Result<(), InteropError> {
        let sidecar = self.expert_sidecar.as_ref().ok_or_else(|| {
            InteropError::UnsupportedServingConfig(String::from(
                "the universal HOBBIT plan needs an attached low-codec sidecar",
            ))
        })?;
        let low: std::collections::BTreeSet<(usize, usize)> = plan.addresses().collect();
        let mut slab = self.expert_slab.lock();
        sidecar.install_low_copies_for(
            &mut slab,
            &low,
            self.architecture.block_count as usize,
            self.architecture.expert_count as usize,
        )?;
        self.hobbit_plan_active
            .store(true, core::sync::atomic::Ordering::Relaxed);
        Ok(())
    }

    /// Installs a per-layer plan as contiguous low expert stacks. Every
    /// expert of a low layer is concatenated from the sidecar into one
    /// uniform packed stack, and the decode's weight table substitutes it
    /// under the same tensor name; the grouped GEMM then reads a uniform
    /// codec on every backend.
    ///
    /// # Errors
    ///
    /// [`InteropError::UnsupportedServingConfig`] without a sidecar, or the
    /// sidecar's typed range/address errors.
    pub fn apply_hobbit_layer_plan(
        &mut self,
        plan: &crate::hobbit_plan::HobbitLayerPlan,
    ) -> Result<(), InteropError> {
        let sidecar = self.expert_sidecar.clone().ok_or_else(|| {
            InteropError::UnsupportedServingConfig(String::from(
                "the per-layer HOBBIT plan needs an attached low-codec sidecar",
            ))
        })?;
        self.hobbit_low_stacks.clear();
        let expert_count = self.architecture.expert_count as usize;
        for &layer in &plan.low_layers {
            for projection in crate::expert_slab::ExpertProjection::ALL {
                let (bytes, codec) =
                    sidecar.stack_for_layer(layer, projection, expert_count)?;
                let name = alloc::format!(
                    "blk.{layer}.{projection}_exps.weight",
                    projection = projection.name()
                );
                self.hobbit_low_stacks.insert(name, (bytes, codec));
            }
        }
        self.hobbit_plan_active
            .store(true, core::sync::atomic::Ordering::Relaxed);
        Ok(())
    }

    /// Clears the installed per-layer low stacks.
    pub fn clear_hobbit_layer_plan(&mut self) {
        self.hobbit_low_stacks.clear();
        self.hobbit_plan_active
            .store(false, core::sync::atomic::Ordering::Relaxed);
    }

    /// Number of installed contiguous low stacks.
    #[must_use]
    pub fn hobbit_low_stack_count(&self) -> usize {
        self.hobbit_low_stacks.len()
    }

    /// Number of installed low expert projections, for the driver and a
    /// real-model assertion that the plan reached the slab.
    #[must_use]
    pub fn hobbit_low_copy_count(&self) -> usize {
        let slab = self.expert_slab.lock();
        let mut count = 0;
        for layer in 0..self.architecture.block_count as usize {
            for expert in 0..self.architecture.expert_count as usize {
                for projection in crate::expert_slab::ExpertProjection::ALL {
                    if slab
                        .uses_mapped_low(layer, expert, projection)
                        .unwrap_or(false)
                    {
                        count += 1;
                    }
                }
            }
        }
        count
    }

    /// Whether [`Self::apply_hobbit_expert_plan`] installed a mixed table.
    #[must_use]
    pub fn hobbit_plan_active(&self) -> bool {
        self.hobbit_plan_active
            .load(core::sync::atomic::Ordering::Relaxed)
    }

    /// Every bound tensor a configured
    /// [`crate::ServingConfig::weight_precision`] rule recoded, as
    /// `(<name>@<codec>, byte length)`. Empty when every rule was absent,
    /// non-matching, or already satisfied by the on-disk codec. This is the
    /// reader a caller uses to prove a rule reached the real load path.
    #[must_use]
    pub fn recoded_weights(&self) -> alloc::vec::Vec<(alloc::string::String, usize)> {
        self.weights.recoded_weights()
    }

    /// One post-layer residual root per dense layer
    /// (`crate::lowering::BoundProgram::residual_roots`'s own doc) --
    /// empty on the recurrent-interval hybrid path, which exposes no single per-layer
    /// residual node. `examples/compare_local.rs`/`examples/embed_local.rs`
    /// walk this to compare CPU/GPU at the first divergent layer instead of
    /// guessing [`NodeId`] arithmetic.
    #[must_use]
    pub fn layer_residual_roots(&self) -> &[NodeId] {
        &self.residual_roots
    }

    /// How many nodes the forward program holds. [`Self::node_kind`],
    /// [`Self::node_name`], [`Self::node_description`] and
    /// [`Self::node_dependencies`] index the program directly, so this is the
    /// bound a caller walks the ids to.
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.program.len()
    }

    /// Every computed [`NodeId`] the program needs to evaluate `through`,
    /// inclusive. `self.program` is a flat, topologically-ordered slice
    /// (`op::append`'s own doc: "the last element is the root", by
    /// construction backwards-only), so the prefix `0..=through.0` is exactly
    /// that set -- no graph walk required. `Op::Input` leaves are bound data,
    /// not computed values, and a device backend holds a quantized one as raw
    /// bytes it cannot read back as `f32`, so they are left out.
    #[must_use]
    pub fn computed_node_ids_through(&self, through: NodeId) -> Vec<NodeId> {
        (0..=through.0)
            .map(NodeId)
            .filter(|node| self.program[node.0 as usize].kind() != "input")
            .collect()
    }

    /// This node's op kind (`Op::kind`), for diagnostics that print a
    /// divergent node without matching on the whole [`Op`] enum.
    #[must_use]
    pub fn node_kind(&self, node: NodeId) -> &'static str {
        self.program[node.0 as usize].kind()
    }

    /// This node's identity name (`Op::name`), when the underlying op
    /// carries one -- `None` for a computed leaf (`Op::Iota`/`Op::Constant`)
    /// or an unnamed intermediate.
    #[must_use]
    pub fn node_name(&self, node: NodeId) -> Option<&str> {
        self.program[node.0 as usize].name()
    }

    /// A full `Debug` rendering of this node's op, for a diagnostic that
    /// needs more than [`Self::node_kind`]/[`Self::node_name`] to identify
    /// which computation produced a divergent value.
    #[must_use]
    pub fn node_description(&self, node: NodeId) -> String {
        alloc::format!("{:?}", self.program[node.0 as usize])
    }

    /// This node's operand [`NodeId`]s (`Op::dependencies`), in the order
    /// the op itself addresses them.
    #[must_use]
    pub fn node_dependencies(&self, node: NodeId) -> Vec<NodeId> {
        self.program[node.0 as usize].dependencies()
    }

    /// Binds every weight the cached forward program needs out of
    /// `parsed`/`file_bytes` (`crate::bind_leaves::bind_program_leaves`), derives
    /// [`ModelHparams`] from `parsed`'s own metadata
    /// ([`crate::bind::architecture_from_metadata`]), builds the vocab
    /// from the same metadata, and compiles the cached forward program
    /// once. Pays the whole load cost; every [`Pipe::call`] after reuses
    /// the result.
    ///
    /// # Errors
    ///
    /// Whatever [`crate::bind::architecture_from_metadata`],
    /// [`proxima_tokenizer::gguf::vocab_from_metadata`], or
    /// [`proxima_tensor::spec::gqa_cached_forward_program_with_experts`]
    /// can fail with.
    pub fn load(parsed: &ParsedGguf, file_bytes: &'file [u8]) -> Result<Self, InteropError> {
        Self::load_inner(
            parsed,
            file_bytes,
            KvLayout::SlidingRing,
            None,
            WeightSource::Gguf,
            None,
        )
    }

    /// [`Self::load`] with the sliding-window layers' KV layout chosen
    /// explicitly. [`Self::load`] is this call with [`KvLayout::SlidingRing`];
    /// [`KvLayout::Full`] is the pre-ring layout (every position stored, the
    /// window mask hiding the evicted ones), kept as the control arm a ring
    /// parity check compares against. Both decode to the same tokens.
    ///
    /// Hidden from docs because production callers want [`Self::load`]; this
    /// is the seam `examples/gemma4_ring_parity.rs` reaches the control
    /// through.
    ///
    /// # Errors
    ///
    /// Same as [`Self::load`].
    #[doc(hidden)]
    pub fn load_with_kv_layout(
        parsed: &ParsedGguf,
        file_bytes: &'file [u8],
        layout: KvLayout,
    ) -> Result<Self, InteropError> {
        Self::load_inner(parsed, file_bytes, layout, None, WeightSource::Gguf, None)
    }

    /// Writes every sliding-ring row `offset` slots away from where the read
    /// looks for it, which corrupts the window the ring hands the program.
    /// The control that proves a ring parity check can fail: with offset `0`
    /// it passes, with any other it must not. Not for production use, and
    /// hidden from docs for that reason; `examples/gemma4_ring_parity.rs`
    /// (`--ring-offset`) is its only caller, and a parameter here rather than
    /// in [`crate::ServingConfig`] keeps it off the config surface.
    #[doc(hidden)]
    #[must_use]
    pub fn with_ring_write_offset_for_parity_control(mut self, offset: usize) -> Self {
        self.ring_write_offset = offset;
        self
    }

    /// The seal hook's summary slot, `LayerCache::summarize_sealed` in `residency_caches.rs`: every sealed block of a full-attention layer is folded to one record by `summarizer`, a plain `fn` the caller supplies. Entries stored in the prompt cache before it are dropped because their sealed blocks carry no summaries; a model built without it keeps none.
    #[must_use]
    pub fn with_block_summarizer(mut self, summarizer: BlockSummarizer) -> Self {
        self.clear_prompt_cache();
        self.block_summarizer = Some(summarizer);
        self
    }

    /// The placement hook of the device kv, `DeviceKv::adopt` in `device_kv.rs`: replaces where its buffers come from. Compose it with [`omega::allocate_placed_buffer_over`] to put the kv in memory you own; the default, [`omega::allocate_placed_buffer`], reproduces today's allocation. A replaced source is asked for every buffer of every generation and its buffers are freed with the generation; only the default source feeds the resident store (`ServingConfig::resident_kv_bytes`).
    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
    #[must_use]
    pub fn with_kv_buffer_source(
        mut self,
        source: fn(usize) -> Result<omega::PlacedBuffer, omega::MetalError>,
    ) -> Self {
        self.kv_buffer_source = Some(source);
        self
    }

    /// [`Self::load`] with the paired gate/up reduce
    /// (`proxima_tensor::spec::append_gqa_cached_layer`'s
    /// `paired_gate_up_reduce`) flipped on: one `Op::Reduce` per layer over
    /// `blk.{layer}.ffn_gate_up.weight` (`crate::bind::bind_matmul_weight_paired`)
    /// in place of today's two independent `ffn_gate`/`ffn_up` matvecs.
    /// `false` at [`Self::load`] reproduces this crate's forward program
    /// byte-for-byte; this constructor is the seam a caller (or a future
    /// [`crate::serving::ServingConfig`] field) flips to measure the other
    /// side. No effect on a `recurrent-interval` checkpoint (that branch never reads
    /// this flag) or a mixture-of-experts checkpoint (routed FFN weights are
    /// untouched by this flag either way).
    ///
    /// # Errors
    ///
    /// Same as [`Self::load`].
    pub fn load_with_paired_gate_up_reduce(
        parsed: &ParsedGguf,
        file_bytes: &'file [u8],
        paired_gate_up_reduce: bool,
    ) -> Result<Self, InteropError> {
        Self::load_with_reduce_flags(parsed, file_bytes, paired_gate_up_reduce, false)
    }

    /// [`Self::load`] with the fused Q/K/V reduce
    /// (`proxima_tensor::spec::append_gqa_cached_layer`'s
    /// `fused_qkv_reduce`) flipped on: one `Op::Reduce` per layer over
    /// `blk.{layer}.attn_qkv.weight` (`crate::bind::bind_matmul_weight_triple`)
    /// in place of today's three independent `attn_q`/`attn_k`/`attn_v`
    /// matvecs. Unlike [`Self::load_with_paired_gate_up_reduce`], this does
    /// NOT remove dispatches -- q/k/v's three different GQA row counts mean
    /// none of them can be read back out of the shared reduce at zero
    /// extra cost (`append_gqa_cached_layer`'s `fused_qkv_reduce` doc
    /// traces the exact `shape::infer` limit this hits), so the measured
    /// effect, if any, is per-dispatch bandwidth on the one larger reduce,
    /// not fewer kernel launches. No effect on a `recurrent-interval` checkpoint or a
    /// mixture-of-experts checkpoint, same carve-outs as the paired flag.
    ///
    /// # Errors
    ///
    /// Same as [`Self::load`].
    pub fn load_with_fused_qkv_reduce(
        parsed: &ParsedGguf,
        file_bytes: &'file [u8],
        fused_qkv_reduce: bool,
    ) -> Result<Self, InteropError> {
        Self::load_with_reduce_flags(parsed, file_bytes, false, fused_qkv_reduce)
    }

    /// The two diagnostic reduce flags are fields of the descriptor, so a load
    /// that sets one is a config load over the header's own descriptor
    /// ([`Self::load_with_descriptor`]). Only a family whose header reader is
    /// the uniform one lowers through the engine that reads them; every other
    /// schedule source loads as [`Self::load`] does, which is the "no effect on
    /// a `recurrent-interval` checkpoint" the two constructors above document.
    fn load_with_reduce_flags(
        parsed: &ParsedGguf,
        file_bytes: &'file [u8],
        paired_gate_up_reduce: bool,
        fused_qkv_reduce: bool,
    ) -> Result<Self, InteropError> {
        let family = metadata_str(parsed, "general.architecture")?;
        if crate::inferred_profile::resolved_profile(parsed, family)?.schedule_source != ScheduleSource::Uniform {
            return Self::load(parsed, file_bytes);
        }
        let header = crate::lowering::header_descriptor(parsed, KvLayout::SlidingRing)?;
        let descriptor = ModelDescriptor {
            paired_gate_up_reduce,
            fused_qkv_reduce,
            ..header
        };
        Self::load_inner(
            parsed,
            file_bytes,
            KvLayout::SlidingRing,
            Some(&descriptor),
            WeightSource::Gguf,
            None,
        )
    }

    /// [`Self::load`] with the forward program lowered from `descriptor`
    /// instead of the one the checkpoint's own header derives: the weights
    /// still bind from the GGUF tensor directory, the op graph, the verify
    /// program and the placed single-range program follow the config. The KV
    /// layout is the config's too ([`ModelDescriptor::sliding_kv_ring`]).
    ///
    /// Teaching pointer: build the descriptor with
    /// `conflaguration::builder().value(base).env().file(path).validate()`
    /// over a header-derived base (`dense_descriptor_from_gguf`,
    /// `sliding_pattern::descriptor_from_gguf`), or load a whole hand-written TOML with
    /// `conflaguration::from_file`; a variant model is a config edit.
    ///
    /// # Errors
    ///
    /// Whatever [`Self::load`] can fail with, plus
    /// [`proxima_tensor::spec::build_forward`] refusing the config.
    pub fn load_with_descriptor(
        parsed: &ParsedGguf,
        file_bytes: &'file [u8],
        descriptor: &ModelDescriptor,
    ) -> Result<Self, InteropError> {
        let kv_layout = if descriptor.sliding_kv_ring {
            KvLayout::SlidingRing
        } else {
            KvLayout::Full
        };
        Self::load_inner(
            parsed,
            file_bytes,
            kv_layout,
            Some(descriptor),
            WeightSource::Gguf,
            None,
        )
    }

    /// [`Self::load`] with the recurrence and LoopCD the caller names instead
    /// of the header's: the descriptor is the header's own edited by
    /// [`crate::recurrent_descriptor`], so a depth or guidance change is a
    /// different lowered graph over the same weights. The model resolves the
    /// policy once here; every serving call must name the same one
    /// (`Self::admit_recurrent`).
    ///
    /// # Errors
    ///
    /// Whatever [`crate::recurrent_descriptor`] and [`Self::load_with_descriptor`]
    /// can fail with.
    pub fn load_with_recurrent_config(
        parsed: &ParsedGguf,
        file_bytes: &'file [u8],
        recurrent: crate::recurrent_config::RecurrentConfig,
    ) -> Result<Self, InteropError> {
        let descriptor =
            crate::lowering::recurrent_descriptor(parsed, KvLayout::SlidingRing, recurrent)?;
        Self::load_with_descriptor(parsed, file_bytes, &descriptor)
    }

    /// [`Self::load`] for a Hugging Face directory: the weights bind out of
    /// `shards` under the family's binding profile
    /// ([`crate::bind_hf_checkpoint`], [`crate::bind_safetensors_shards`]) and
    /// `vocab` is the one the directory's own `tokenizer.json` builds. The
    /// descriptor and hyperparameters come from `header_source`'s metadata,
    /// the family profile's header reader, because a `config.json` carries
    /// them for the uniform dense shape only
    /// ([`crate::architecture_from_hf_config`]); `header_bytes` is the GGUF those
    /// bytes parse to, read only for the binding profile's `extra` tables.
    ///
    /// Compose the primitives directly when the checkpoint is a GGUF
    /// ([`Self::load`]) or a single-buffer uniform dense safetensors file
    /// ([`Self::load_from_safetensors`]); this is the one that reads a sharded
    /// export. For prediction use [`Self::load_from_hf_directory_with_serving`].
    ///
    /// # Errors
    ///
    /// Whatever [`Self::load`] and [`crate::bind_hf_checkpoint`] can fail
    /// with; [`InteropError::UnknownTensor`] for a weight no shard stores.
    pub fn load_from_hf_directory(
        header_source: &ParsedGguf,
        header_bytes: &'file [u8],
        shards: &[HfShard<'file>],
        vocab: Vocab,
    ) -> Result<Self, InteropError> {
        let registered = Self::largest_shard(shards);
        Self::load_inner(
            header_source,
            registered,
            KvLayout::SlidingRing,
            None,
            WeightSource::Directory {
                header_bytes,
                shards,
                mappings: &[],
                table: None,
                binding: None,
                host_bytes: 0,
            },
            Some(vocab),
        )
    }

    pub(super) fn load_inner(
        parsed: &ParsedGguf,
        file_bytes: &'file [u8],
        kv_layout: KvLayout,
        descriptor: Option<&ModelDescriptor>,
        source: WeightSource<'_, 'file>,
        vocab: Option<Vocab>,
    ) -> Result<Self, InteropError> {
        Self::load_inner_serving(
            parsed, file_bytes, kv_layout, descriptor, source, vocab, None,
        )
    }

    /// [`Self::load`] with the operator's serving overrides in hand: the
    /// measured defaults for this architecture
    /// ([`crate::serving_defaults::MeasuredServingDefaults`]) with every `Some`
    /// override on `serving_config` applied before the program is lowered.
    ///
    /// `speculative_verify_override` and `activation_override` shape the lowered
    /// program, so a load that sets either builds from the header descriptor
    /// with them applied; `kv_cache_shape_override` decides the single-range
    /// gate. With every override `None` this is [`Self::load`] exactly.
    /// Compose the primitives directly ([`Self::load_with_descriptor`]) when
    /// the descriptor is hand-written.
    ///
    /// # Errors
    ///
    /// Whatever [`Self::load`] can fail with.
    pub fn load_with_serving(
        parsed: &ParsedGguf,
        file_bytes: &'file [u8],
        serving_config: &ServingConfig<'_>,
    ) -> Result<Self, InteropError> {
        Self::load_configured(parsed, file_bytes, WeightSource::Gguf, None, serving_config, None)
    }

    /// Bind both trunk and requested prediction weights from the supplied shards.
    ///
    /// # Errors
    /// Fails if the descriptor, shard layout or requested head cannot bind.
    pub fn load_from_hf_directory_with_serving(
        parsed: &ParsedGguf,
        header_bytes: &'file [u8],
        shards: &[HfShard<'file>],
        vocab: Vocab,
        config: &ServingConfig<'_>,
    ) -> Result<Self, InteropError> {
        let registered = Self::largest_shard(shards);
        let source = WeightSource::Directory {
            header_bytes, shards, mappings: &[], table: None, binding: None, host_bytes: 0,
        };
        Self::load_configured(parsed, registered, source, Some(vocab), config, None)
    }

    /// Stream a named gather-only input from a validated affine row table.
    /// The directory retains mixed shards and registers only device inputs.
    ///
    /// # Errors
    /// Refuses a missing, shared or incompatible gather or an invalid directory.
    pub fn load_from_hf_directory_with_rows(
        parsed: &ParsedGguf,
        header_bytes: &'file [u8],
        shards: &mut [HfShard<'file>],
        vocab: Vocab,
        config: &ServingConfig<'_>,
        table: (&'file str, crate::AffineRows<'file>),
    ) -> Result<Self, InteropError> {
        Self::load_from_hf_directory_with_binding(
            parsed, header_bytes, shards, vocab, config, Vec::new(), Some(table),
        )
    }

    /// Use one physical directory profile for the trunk and prediction head.
    /// Directory aliases precede the embedded family rules. The combined
    /// profile is shared by all binding passes and released before serving.
    ///
    /// # Errors
    /// Returns a binding error for invalid aliases, missing or ambiguous weights.
    pub fn load_from_hf_directory_with_binding(
        parsed: &ParsedGguf,
        header_bytes: &'file [u8],
        shards: &mut [HfShard<'file>],
        vocab: Vocab,
        config: &ServingConfig<'_>,
        layout: impl Into<DirectoryLayout>,
        table: Option<(&'file str, crate::AffineRows<'file>)>,
    ) -> Result<Self, InteropError> {
        Self::load_from_hf_directory_with_mappings(
            parsed, header_bytes, (shards, &[]), vocab, config, layout, table,
        )
    }

    /// Bind directory views with their open source mappings. A plane outside
    /// those mappings uses the full content key. Mapping order is immaterial.
    ///
    /// # Errors
    /// Returns the same validation and binding errors as the slice-only loader.
    pub fn load_from_hf_directory_with_mappings(
        parsed: &ParsedGguf,
        header_bytes: &'file [u8],
        (shards, mappings): (&mut [HfShard<'file>], &[crate::CheckpointMapping]),
        vocab: Vocab,
        config: &ServingConfig<'_>,
        layout: impl Into<DirectoryLayout>,
        table: Option<(&'file str, crate::AffineRows<'file>)>,
    ) -> Result<Self, InteropError> {
        let mut layout = layout.into();
        let mut profile = crate::profiles::binding_profile(metadata_str(parsed, "general.architecture")?)?;
        if !layout.aliases.is_empty() || !layout.decode_host.is_empty() {
            profile.extend_host_decodes(core::mem::take(&mut layout.decode_host));
            profile.aliases.splice(..0, core::mem::take(&mut layout.aliases));
            conflaguration::Validate::validate(&profile).map_err(|_| {
                InteropError::InvalidRecurrentConfig { reason: "invalid directory binding profile" }
            })?;
        }
        let (shards, host) = match &table {
            Some((_, rows)) => rows.partition_shards(shards),
            None => shards.split_at(shards.len()),
        };
        let source = WeightSource::Directory {
            header_bytes, shards, mappings, table, binding: Some(&profile),
            host_bytes: host.iter().map(|file| file.1.len()).sum(),
        };
        Self::load_configured(parsed, Self::largest_shard(shards), source, Some(vocab), config, Some(layout))
    }

    fn largest_shard(shards: &[HfShard<'file>]) -> &'file [u8] {
        shards.iter().map(|s| s.1).max_by_key(|b| b.len()).unwrap_or(&[])
    }

    fn load_configured(
        parsed: &ParsedGguf,
        file_bytes: &'file [u8],
        source: WeightSource<'_, 'file>,
        vocab: Option<Vocab>,
        serving_config: &ServingConfig<'_>,
        layout: Option<DirectoryLayout>,
    ) -> Result<Self, InteropError> {
        let family = metadata_str(parsed, "general.architecture")?;
        let measured = measured_serving_defaults(family)?;
        let mut effective = measured.with_overrides(serving_config);
        if prediction::requested(serving_config) {
            effective.speculative_verify = true;
        }
        let block = match &source {
            WeightSource::Directory { shards, .. } => crate::hf_bind::affine_gate::routed_block(shards)?,
            WeightSource::Gguf => 0,
        };
        if block == 0 && layout.is_none() && effective.speculative_verify == measured.speculative_verify
            && effective.activation == measured.activation
        {
            return Self::load_inner_serving(
                parsed,
                file_bytes,
                KvLayout::SlidingRing,
                None,
                source,
                vocab,
                Some(serving_config),
            );
        }
        let header = crate::lowering::header_descriptor(parsed, KvLayout::SlidingRing)?;
        let mut descriptor = effective.apply_to_descriptor(header);
        if let Some(layout) = layout {
            descriptor.v_head_reordered = layout.v_head_reordered.unwrap_or(descriptor.v_head_reordered);
            descriptor.ssm_out_head_major = layout.ssm_out_head_major.unwrap_or(descriptor.ssm_out_head_major);
            descriptor.fused_recurrent_projections = layout.fused_recurrent_projections
                .unwrap_or(descriptor.fused_recurrent_projections);
        }
        if block != 0 {
            descriptor.routed_hadamard_block = block;
            if let WeightSource::Directory { shards, binding: Some(profile), .. } = &source {
                descriptor.shared_gate_up_basis = crate::hf_bind::affine_gate::shares_basis(
                    shards, profile, descriptor.block_count,
                );
            }
        }
        let kv_layout = if descriptor.sliding_kv_ring {
            KvLayout::SlidingRing
        } else {
            KvLayout::Full
        };
        Self::load_inner_serving(
            parsed,
            file_bytes,
            kv_layout,
            Some(&descriptor),
            source,
            vocab,
            Some(serving_config),
        )
    }

    fn load_inner_serving(
        parsed: &ParsedGguf,
        file_bytes: &'file [u8],
        kv_layout: KvLayout,
        descriptor: Option<&ModelDescriptor>,
        source: WeightSource<'_, 'file>,
        vocab: Option<Vocab>,
        serving_config: Option<&ServingConfig<'_>>,
    ) -> Result<Self, InteropError> {
        // `crate::memory_fit`'s own load-time gate needs these three sums
        // long after `parsed` has gone out of scope -- computed once, here,
        // before any weight is bound, shared by both the recurrent-interval and dense
        // branches below.
        #[cfg(all(feature = "metal", target_os = "macos"))]
        let (dense_weight_bytes, expert_weight_bytes, table_weight_bytes) =
            source.weight_class_bytes(parsed, file_bytes);
        // A full-device request already knows its fixed weight floor. Reject
        // impossible budgets before registration, packing or read-ahead. The
        // request gate still accounts for KV, recurrent state and the arena.
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if let Some(config) = serving_config
            && config.gpu_memory_fit
            && config.gpu_layers == crate::GPU_LAYERS_ALL
            && let Some(limit_bytes) = config.gpu_memory_limit_bytes
            && dense_weight_bytes
                .saturating_add(expert_weight_bytes)
                .saturating_add(table_weight_bytes) > limit_bytes
        {
            return Err(InteropError::MemoryBudgetExceeded {
                dense_weights_bytes: dense_weight_bytes,
                expert_weights_bytes: expert_weight_bytes,
                table_weights_bytes: table_weight_bytes,
                kv_cache_bytes: 0,
                ssm_state_bytes: 0,
                arena_allowance_bytes: 0,
                limit_bytes,
                os_headroom_bytes: 0,
            });
        }
        let mapping_install = Self::install_checkpoint_mapping(file_bytes, Some(&source))?;
        #[cfg(not(all(feature = "metal", target_os = "macos")))]
        let _ = mapping_install;
        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
        let serving_context = mapping_install.serving_context;
        // The checkpoint's own `general.architecture` keys its family profile,
        // which names the header reader, the cache shape, the routing and the
        // chunk default; `crate::lowering` binds and lowers from that one
        // config, so no per-family branch exists here.
        let architecture_name = metadata_str(parsed, "general.architecture")?;
        let profile = crate::inferred_profile::resolved_profile(parsed, architecture_name)?;
        let measured = serving_config.map_or_else(
            || measured_serving_defaults(architecture_name),
            |config| Ok(measured_serving_defaults(architecture_name)?.with_overrides(config)),
        )?;
        let weight_precision = serving_config.map_or(&[][..], |config| config.weight_precision);
        let bound = source.bind(
            parsed,
            file_bytes,
            kv_layout,
            descriptor,
            weight_precision,
        )?;
        let expert_count =
            descriptor.map_or(bound.architecture.expert_count, |config| config.expert_count);
        let has_experts = checkpoint_has_experts(expert_count);
        debug!(
            family = ?profile.schedule_source,
            kv_cache_shape = ?measured.kv_cache_shape,
            experts = expert_count,
            "family_route"
        );
        #[cfg(all(feature = "metal", target_os = "macos"))]
        let step_state = crate::lowering::step_state(parsed)?;
        // The single-range program is dense-uniform-only
        // (`SingleRangeProgram`'s own field doc): it has no concept of
        // recurrent layers, and `build_single_range_program` itself already
        // turns away any mixture-of-experts checkpoint. A family whose profile
        // names a cache shape other than `Uniform` is excluded for the same
        // reason: the E2B/E4B checkpoint (dense, `expert_count == 0`) declare shared-KV
        // layers, and `gqa_single_range_cached_forward_program` declares a
        // uniform `attn_k.weight`/`attn_k_norm.weight`/`attn_v.weight`
        // `Op::Input` leaf for every layer 0..block_count with no concept of
        // `KeySourceKind::SharedFromLayer` -- it would declare
        // `blk.15.attn_k.weight` for the real `e2b-it-qat` checkpoint
        // even though that tensor never exists on disk and the leaf binder
        // correctly never binds it, so `run_decode_loop_placed_kv` would
        // execute a graph asking for a weight that was never bound
        // (`TensorError::UnboundInputName`, measured against the real
        // checkpoint on Metal). The two-range path (`self.program`) already
        // implements the SharedFromLayer contract correctly, so excluding the
        // family here falls through to that proven-correct path rather than
        // porting cross-layer KV reuse into the placed-KV single-range cache
        // scheme (a materially different device-buffer design, not a
        // mechanical port).
        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
        let single_range = if measured.kv_cache_shape != KvCacheShape::Uniform {
            None
        } else {
            let qk_norm = descriptor.map_or_else(
                || crate::bind::checkpoint_has_qk_norm(parsed),
                |config| config.qk_norm,
            );
            build_single_range_program(&bound.architecture, qk_norm)?
        };
        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
        debug!(
            kv_cache_shape = ?measured.kv_cache_shape,
            built = single_range.is_some(),
            "single_range_program: built only for a uniform kv cache shape the single-range builder admits"
        );
        // Armed by the descriptor ([`ModelDescriptor::verify`]), never by a
        // name: a config decides directly, and without one the family's
        // header descriptor does.
        let header;
        let decode = match descriptor {
            Some(config) => config,
            None => {
                header = crate::lowering::header_descriptor(parsed, kv_layout)?;
                &header
            }
        };
        // These variants change row extents only. Reuse the validated decode
        // bindings, including any precision overrides, for both sources.
        let lower_rows = |config: &ModelDescriptor, cut| {
            let mut forward = crate::weight_store::graph::build_forward_with_row_cut(config, cut)?;
            crate::retarget_recoded_leaves(&mut forward.program, &bound.weights);
            Ok::<_, InteropError>((forward.program, forward.logits, forward.layer_roots))
        };
        let speculative_verify_program = decode.verify()
            .map(|verify| lower_rows(&verify, false))
            .transpose()?;
        // expert prefill slices its pre-gather plan from `program`'s own node
        // ids, which a second graph does not share, so a model with experts
        // keeps one prefill program
        let prefill_row_cut_program = (!has_experts && decode.has_prefill_row_cut())
            .then(|| lower_rows(decode, true))
            .transpose()?;
        let recurrent_speculative_verify =
            crate::lowering::recurrent_speculative_verify(parsed, kv_layout, Some(decode))?;
        let prediction =
            if let Some(config) = serving_config.filter(|config| prediction::requested(config)) {
                let trunk = recurrent_speculative_verify.as_ref().ok_or(
                    InteropError::InvalidRecurrentConfig {
                        reason: "prediction requires a recurrent verifier",
                    },
                )?;
                Some(prediction::Head::load(
                    &source,
                    parsed,
                    file_bytes,
                    trunk,
                    config,
                    weight_precision,
                    (&bound.program, &bound.weights),
                )?)
            } else {
                None
            };
        let checkpoint_bytes = source.checkpoint_bytes(file_bytes);
        let vocab = match vocab {
            Some(vocab) => vocab,
            None => proxima_tokenizer::gguf::vocab_from_metadata(parsed)?,
        };
        let expert_slab =
            crate::bind::build_expert_slab(&bound.architecture, &bound.program, &bound.weights);
        let rope_scaling = RopeScaling::from_gguf(parsed)?;
        let kv_layers = kv_layers_for_layout(
            kv_layout,
            crate::lowering::kv_layers(parsed)?.repeat(
                bound
                    .recurrent
                    .iterations
                    .map_or(1, |iterations| iterations as usize),
            ),
        );
        Self {
            expert_slab: Mutex::new(expert_slab),
            expert_sidecar: None,
            prompt_cache: Mutex::new(PromptCache::new()),
            residency: None,
            #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
            
            serving: AsyncMutex::new(serving_context),
            #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
            kv_buffer_source: None,
            #[cfg(all(feature = "cuda", not(all(feature = "metal-output-placement", target_os = "macos"))))]
            cuda_resident: Arc::default(),
            prewarm_gate: PrewarmGate::new(),
            prewarm_queue: PrewarmQueue::new(),
            weights: Arc::new(SharedWeights::new(bound.weights, file_bytes)),
            safetensors_descriptor: None,
            canonical_descriptor: None,
            architecture: bound.architecture,
            #[cfg(test)]
            kv_cache_shape: measured.kv_cache_shape,
            has_experts,
            command_buffer_chunks: measured.command_buffer_chunks,
            #[cfg(all(feature = "metal", target_os = "macos"))]
            dispatch: measured.dispatch,
            #[cfg(all(feature = "metal", target_os = "macos"))]
            wavefront_schedule: measured.wavefront_schedule,
            trained_context_length: crate::lowering::trained_context_length(parsed),
            rope_scaling,
            kv_layers,
            ring_write_offset: 0,
            block_summarizer: None,
            #[cfg(all(feature = "metal", target_os = "macos"))]
            checkpoint_weight_bytes: crate::memory_fit::WeightClassBytes {
                dense_bytes: dense_weight_bytes,
                expert_bytes: expert_weight_bytes,
                table_bytes: table_weight_bytes,
                ssm_state_bytes: step_state.as_ref().map_or(0, |state| state.ssm_state_bytes),
            },
            vocab,
            program_hash: program_hash(&bound.program),
            moe_high_decisions: core::sync::atomic::AtomicU64::new(0),
            moe_low_decisions: core::sync::atomic::AtomicU64::new(0),
            hobbit_plan_active: core::sync::atomic::AtomicBool::new(false),
            hobbit_low_stacks: alloc::collections::BTreeMap::new(),
            program: bound.program,
            logits_root: bound.logits_root,
            hidden_root: bound.hidden_root,
            layer_roots: bound.layer_roots,
            residual_roots: bound.residual_roots,
            moe_layer_diagnostics: bound.moe_layer_diagnostics,
            router_roots: bound.router_roots,
            moe_sites: bound.moe_sites,
            duplicate_head_roots: bound.duplicate_head_roots,
            single_position_step: bound.single_position_step,
            recurrent: bound.recurrent,
            recurrent_readouts: bound.readouts,
            cache_layout: Default::default(),
            prefill_graphs: Default::default(),
            recurrent_routed_interval_hparams: has_experts
                .then(|| crate::recurrent_routed_interval::hparams::from_metadata(parsed).ok())
                .flatten()
                .map(|mut params| {
                    // Width-specialized prefill must read the same physical leaves as decode.
                    params.v_head_reordered = decode.v_head_reordered;
                    params.ssm_out_head_major = decode.ssm_out_head_major;
                    params.fused_recurrent_projections = decode.fused_recurrent_projections;
                    params.routed_hadamard_block = decode.routed_hadamard_block;
                    params.shared_gate_up_basis = decode.shared_gate_up_basis;
                    params
                }),
            ple_rows: super::hashed_ngram_rows::HashedNgramRows::from_header(parsed)?,
            affine_rows: match source {
                WeightSource::Directory { table, .. } => table,
                WeightSource::Gguf => None,
            },
            model_name: crate::bind::metadata_str_opt(parsed, "general.name").map(String::from),
            checkpoint_bytes,
            #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
            single_range,
            speculative_verify_program_hash: speculative_verify_program
                .as_ref()
                .map_or(0, |(program, ..)| program_hash(program)),
            speculative_verify_program,
            prefill_row_cut_program_hash: prefill_row_cut_program
                .as_ref()
                .map_or(0, |(program, ..)| program_hash(program)),
            prefill_row_cut_program,
            recurrent_speculative_verify,
            prediction,
            checkpoint_mapping: file_bytes,
        }
        .validated()
    }

    /// [`Self::load`]'s HF/safetensors counterpart: binds every weight out
    /// of a single safetensors buffer's [`proxima_safetensors::Manifest`]
    /// (`crate::hf_bind::bind_all_weights_from_safetensors`) instead of a
    /// `ParsedGguf` tensor directory, and takes `architecture`/`vocab`
    /// already built rather than deriving them from the checkpoint itself --
    /// unlike GGUF, safetensors carries neither: `architecture` comes from
    /// `config.json` ([`crate::hf_config::architecture_from_hf_config`]),
    /// and HF's own vocabulary lives in `tokenizer.json`/`tokenizer_config.json`,
    /// files this crate has no reader for yet (out of scope for this
    /// change -- a caller builds its own [`Vocab`] however it can, the same
    /// way any [`Pipe`] caller owns its own setup-path inputs).
    ///
    /// `data_start` (`8 + header_len`) is the byte offset into `file_bytes`
    /// where tensor data begins -- `manifest`'s own `data_offsets` are
    /// relative to that point, never to the start of the file (see
    /// `crate::hf_bind::bind_all_weights_from_safetensors`'s doc); a
    /// caller who just parsed `file_bytes`'s header into `manifest` already
    /// has this value.
    ///
    /// # Errors
    ///
    /// [`InteropError::HfMoeWeightsUnsupported`] if `architecture.expert_count`
    /// is nonzero; otherwise whatever
    /// `crate::hf_bind::bind_all_weights_from_safetensors` or
    /// [`proxima_tensor::spec::gqa_cached_forward_program_with_experts`] can fail with.
    pub fn load_from_safetensors(
        manifest: &proxima_safetensors::Manifest,
        file_bytes: &'file [u8],
        data_start: u64,
        architecture: ModelHparams,
        vocab: Vocab,
    ) -> Result<Self, InteropError> {
        let weights =
            bind_all_weights_from_safetensors(manifest, file_bytes, data_start, &architecture)?;
        let descriptor = canonical_safetensors_descriptor(&architecture, manifest)?;
        Self::from_safetensors_weights(
            Arc::new(SharedWeights::new(weights, file_bytes)),
            architecture,
            vocab,
            &descriptor,
            &descriptor,
            None,
            Self::install_checkpoint_mapping(file_bytes, None)?,
        )
    }

    /// [`Self::load_from_safetensors`] whose causal masks also skip the keys of
    /// the padding token `key_pad_id` ([`proxima_tensor::spec::build_forward_with_key_pad`]):
    /// the reference text encoders mask their pad positions, so a downstream
    /// cross-attention reads hidden states built without them.
    ///
    /// # Errors
    ///
    /// Whatever [`Self::load_from_safetensors`] can fail with.
    pub fn load_from_safetensors_with_key_pad(
        manifest: &proxima_safetensors::Manifest,
        file_bytes: &'file [u8],
        data_start: u64,
        architecture: ModelHparams,
        vocab: Vocab,
        key_pad_id: u32,
    ) -> Result<Self, InteropError> {
        let weights =
            bind_all_weights_from_safetensors(manifest, file_bytes, data_start, &architecture)?;
        let descriptor = canonical_safetensors_descriptor(&architecture, manifest)?;
        Self::from_safetensors_weights(
            Arc::new(SharedWeights::new(weights, file_bytes)),
            architecture,
            vocab,
            &descriptor,
            &descriptor,
            Some(key_pad_id),
            Self::install_checkpoint_mapping(file_bytes, None)?,
        )
    }

    /// [`Self::load_from_safetensors`] for a schedule the caller's `descriptor`
    /// states: the weights bind by what each layer of it needs (rows reordered
    /// only for an adjacent RoPE pairing, per-head Q/K norms only where
    /// `qk_norm` is set, the second branch norms of a sandwich-normed block
    /// where its FFN flags say so), and the forward program is
    /// [`proxima_tensor::spec::build_forward`] over it, recurrence included. The
    /// descriptor keeps the physical schedule; the model's depth and cache
    /// owners follow its recurrence.
    ///
    /// # Errors
    ///
    /// Whatever [`Self::load_from_safetensors`] can fail with, plus
    /// [`proxima_tensor::spec::build_forward`] refusing the descriptor.
    pub fn load_from_safetensors_with_descriptor(
        manifest: &proxima_safetensors::Manifest,
        file_bytes: &'file [u8],
        data_start: u64,
        architecture: ModelHparams,
        vocab: Vocab,
        descriptor: &ModelDescriptor,
    ) -> Result<Self, InteropError> {
        let weights = crate::hf_bind::bind_all_weights_from_safetensors_with_descriptor(
            manifest,
            file_bytes,
            data_start,
            &architecture,
            descriptor,
        )?;
        let canonical = canonical_safetensors_descriptor(&architecture, manifest)?;
        Self::from_safetensors_weights(
            Arc::new(SharedWeights::new(weights, file_bytes)),
            architecture,
            vocab,
            descriptor,
            &canonical,
            None,
            Self::install_checkpoint_mapping(file_bytes, None)?,
        )
    }

    /// Another forward graph over this model's already bound weights, for a
    /// `descriptor` that differs from the one it was loaded with in its
    /// recurrence and LoopCD alone: depth and guidance change the lowered
    /// program, not the checkpoint, so the weights are shared rather than bound
    /// again.
    ///
    /// # Errors
    ///
    /// [`InteropError::InvalidRecurrentConfig`] when this model did not load
    /// from safetensors, or `descriptor` changes anything the weights were
    /// bound by; whatever [`proxima_tensor::spec::build_forward`] refuses.
    pub fn with_forward_descriptor(
        &self,
        descriptor: &ModelDescriptor,
    ) -> Result<Self, InteropError> {
        let origin =
            self.safetensors_descriptor
                .as_ref()
                .ok_or(InteropError::InvalidRecurrentConfig {
                    reason: "forward descriptor reuse requires a safetensors origin",
                })?;
        let admitted = ModelDescriptor {
            recurrence: descriptor.recurrence,
            loopcd: descriptor.loopcd,
            ..origin.clone()
        };
        if &admitted != descriptor {
            return Err(InteropError::InvalidRecurrentConfig {
                reason: "forward descriptor changes the physical weight binding",
            });
        }
        let physical = ModelHparams {
            block_count: origin.block_count,
            kv_heads_by_layer: alloc::vec![self.architecture.kv_heads; origin.block_count as usize],
            ..self.architecture.clone()
        };
        Self::from_safetensors_weights(
            Arc::clone(&self.weights),
            physical,
            self.vocab.clone(),
            descriptor,
            self.canonical_descriptor.as_ref().unwrap_or(origin),
            None,
            MappingInstall {
                file_bytes: self.checkpoint_mapping,
                #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
                serving_context: {
                    let mut context = ServingContext::new();
                    context.register_checkpoint_mapping(self.checkpoint_mapping);
                    context
                },
            },
        )
    }

    fn from_safetensors_weights(
        weights: Arc<SharedWeights<'file>>,
        architecture: ModelHparams,
        vocab: Vocab,
        descriptor: &ModelDescriptor,
        canonical: &ModelDescriptor,
        key_pad_id: Option<u32>,
        install: MappingInstall<'file>,
    ) -> Result<Self, InteropError> {
        let file_bytes = install.file_bytes;
        #[cfg(not(all(feature = "metal", target_os = "macos")))]
        let _ = install;
        let ForwardProgram {
            program,
            logits: logits_root,
            layer_roots,
            moe_sites,
            layer_residuals,
            hidden: hidden_root,
            readouts,
            ..
        } = proxima_tensor::spec::build_forward_with_key_pad(descriptor, key_pad_id)?;
        let recurrent = crate::lowering::resolved_recurrence(descriptor);
        let physical_kv_layers = alloc::vec![
            (architecture.kv_heads, architecture.head_dim, None);
            architecture.block_count as usize
        ];
        let kv_layers = physical_kv_layers.repeat(
            descriptor
                .recurrence
                .map_or(1, |recurrence| recurrence.iterations as usize),
        );
        #[cfg(not(all(feature = "metal-output-placement", target_os = "macos")))]
        let _ = canonical;
        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
        let single_range = if descriptor == canonical {
            build_single_range_program(&architecture, false)?
        } else {
            None
        };
        let architecture = architecture.logical(descriptor.recurrence);
        let expert_slab = crate::bind::build_expert_slab(&architecture, &program, &weights);
        Self {
            expert_slab: Mutex::new(expert_slab),
            expert_sidecar: None,
            prompt_cache: Mutex::new(PromptCache::new()),
            residency: None,
            #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
            serving: AsyncMutex::new(install.serving_context),
            #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
            kv_buffer_source: None,
            #[cfg(all(feature = "cuda", not(all(feature = "metal-output-placement", target_os = "macos"))))]
            cuda_resident: Arc::default(),
            prewarm_gate: PrewarmGate::new(),
            prewarm_queue: PrewarmQueue::new(),
            weights,
            safetensors_descriptor: Some(descriptor.clone()),
            canonical_descriptor: Some(canonical.clone()),
            architecture,
            #[cfg(test)]
            kv_cache_shape: KvCacheShape::Uniform,
            has_experts: false,
            command_buffer_chunks: 1,
            #[cfg(all(feature = "metal", target_os = "macos"))]
            dispatch: DispatchTypeName::Serial,
            #[cfg(all(feature = "metal", target_os = "macos"))]
            wavefront_schedule: None,
            // safetensors carries no context_length or rope.scaling key this
            // crate reads (`crate::hf_config::architecture_from_hf_config`
            // parses neither), so the limit is the memory fit alone.
            trained_context_length: None,
            rope_scaling: RopeScaling::None,
            kv_layers,
            ring_write_offset: 0,
            block_summarizer: None,
            // safetensors carries no `_exps.`-style naming convention this
            // crate has confirmed against a real checkpoint the way
            // `crate::bind::tensor_bytes_by_class` has for GGUF -- every
            // byte counts as dense here rather than guessing a split;
            // `expert_bytes`/`table_bytes` stay `0` until a real HF MoE
            // checkpoint proves what its own expert-tensor names look like.
            #[cfg(all(feature = "metal", target_os = "macos"))]
            checkpoint_weight_bytes: crate::memory_fit::WeightClassBytes {
                dense_bytes: file_bytes.len() as u64,
                expert_bytes: 0,
                table_bytes: 0,
                ssm_state_bytes: 0,
            },
            vocab,
            program_hash: program_hash(&program),
            moe_high_decisions: core::sync::atomic::AtomicU64::new(0),
            moe_low_decisions: core::sync::atomic::AtomicU64::new(0),
            hobbit_plan_active: core::sync::atomic::AtomicBool::new(false),
            hobbit_low_stacks: alloc::collections::BTreeMap::new(),
            program,
            logits_root,
            hidden_root,
            layer_roots,
            residual_roots: layer_residuals,
            moe_layer_diagnostics: Vec::new(),
            router_roots: Vec::new(),
            moe_sites,
            duplicate_head_roots: Vec::new(),
            single_position_step: false,
            recurrent,
            recurrent_readouts: readouts,
            cache_layout: Default::default(),
            prefill_graphs: Default::default(),
            recurrent_routed_interval_hparams: None,
            ple_rows: None,
            affine_rows: None,
            // safetensors carries no `general.name`-equivalent key this
            // crate reads (`Self::model_name`'s own doc).
            model_name: None,
            checkpoint_bytes: file_bytes.len(),
            #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
            single_range,
            // safetensors carries no GGUF `general.architecture` this crate
            // maps to the sliding-pattern schedule source -- never eligible (same reasoning as
            // `Self::load`'s dense-path `None` above).
            speculative_verify_program: None,
            speculative_verify_program_hash: 0,
            prefill_row_cut_program: None,
            prefill_row_cut_program_hash: 0,
            recurrent_speculative_verify: None,
            prediction: None,
            checkpoint_mapping: file_bytes,
        }
        .validated()
    }
}

/// Regression coverage for the SECOND forward crash on the E2B checkpoint
/// (`Metal(Tensor(UnboundInputName("blk.15.attn_k.weight")))`, measured
/// against the real `e2b-it-qat` checkpoint on Metal): `Self::load`'s
/// `measured.kv_cache_shape != KvCacheShape::Uniform` gate above
/// (the sliding-pattern architecture's measured `kv_cache_shape` is
/// `KvCacheShape::Custom`) is what stops
/// `build_single_range_program` from ever running for sliding-pattern, and this
/// module proves both halves of why that gate is necessary, without
/// loading any checkpoint.
#[cfg(all(test, feature = "metal-output-placement", target_os = "macos"))]
mod gemma4_single_range_exclusion_tests;

pub(crate) enum LogitsSink<'sink> {
    Discard,
    Collect(&'sink mut Vec<Vec<f32>>),
    /// the newest row only: a draft model reads one row of logits per evaluation.
    Last(&'sink mut Vec<f32>),
    /// `real_openchat_file::decode_text_is_deterministic_across_repeated_runs`'s
    /// own sink: that test is `#[cfg(feature = "metal")]`, so this variant
    /// carries the same gate (plus `test`, `std` and `unix`, the gate of its
    /// `real_openchat_file` module) rather than sitting dead in a test build
    /// where that module is absent.
    #[cfg(all(test, feature = "metal", feature = "std", unix))]
    SumBarriers(&'sink mut u64),
}
