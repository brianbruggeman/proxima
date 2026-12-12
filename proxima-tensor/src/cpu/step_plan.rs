use super::*;

/// The identity of one weight block that shapes a prepared step: its node and the
/// packed layout it carries. Float and integer inputs carry no layout decision.
type WeightKind = (NodeId, Codec, usize, usize);

struct PlanState {
    program_key: u64,
    symbols: Vec<u64>,
    outputs: Vec<NodeId>,
    weight_kinds: Vec<WeightKind>,
    options: StepOptions,
    prepared: StepPrepared,
    template: Option<bind::SymbolsTemplate>,
}

/// A CPU step that is bound once per structural class and executed many times.
///
/// [`evaluate_quantized_named_with_scratch_and_experts`] re-runs `infer`, `bind`,
/// the retirement schedule and the fusion schedules on every call. This type keeps
/// that work between calls: a call with the same program key, outputs and weight
/// kinds reuses it outright when the symbols are unchanged, and patches only the
/// bound ops a changed symbol reaches ([`bind::refresh_bound_ops`]) when they move.
/// A call whose class differs, or whose patch is refused, binds afresh.
pub struct CpuStepPlan {
    numeric_policy: NumericPolicy,
    state: Option<PlanState>,
    binds: u64,
    refits: u64,
    refusals: u64,
    /// What a caller that already lowered this program handed over: the symbols, then the shapes,
    /// planning outputs, step options, leaf formats and bound ops of that one bind. The first
    /// full bind at those symbols takes it when its own request matches; every other one binds.
    // the entry's one bind spelled as its own six parts; a named type would only carry them
    #[allow(clippy::type_complexity)]
    seed: Option<(
        Vec<u64>,
        shape::Shapes,
        Vec<NodeId>,
        StepOptions,
        bind::LeafFormats,
        Vec<BoundOp>,
    )>,
    // a fn-pointer binder spells its whole signature; a type alias is barred here
    #[allow(clippy::type_complexity)]
    binder: fn(
        &[Op],
        &shape::Shapes,
        &[NodeId],
        StepOptions,
        &bind::LeafFormats,
    ) -> Result<Vec<BoundOp>, TensorError>,
    finish: fn(&mut [BoundOp], NumericPolicy) -> Result<(), TensorError>,
}

impl Default for CpuStepPlan {
    fn default() -> Self {
        Self::new()
    }
}

impl CpuStepPlan {
    #[must_use]
    pub fn new() -> Self {
        Self::with_numeric_policy(NumericPolicy::bit_exact())
    }

    /// A plan whose kernels run under `numeric_policy`. Its steps BIND bit exact plus the
    /// policy's `flash_narrowing` (so a caller that grants the f32 online attention gets the
    /// arithmetic a gpu binds); `reassociation` and `approx_functions` reach the kernels only,
    /// exactly as `evaluate_quantized_named_with_kernel_policy` splits them for a one-shot step.
    #[must_use]
    pub fn with_numeric_policy(numeric_policy: NumericPolicy) -> Self {
        Self {
            numeric_policy,
            state: None,
            binds: 0,
            refits: 0,
            refusals: 0,
            seed: None,
            binder: bind_step_ops,
            finish: finish_step_ops,
        }
    }

    /// Hands this plan the bind a caller already ran at `symbols`: `(shapes, planning_outputs,
    /// options, leaf_formats, bound_ops)`. The first full bind at those symbols whose own request
    /// equals that key reuses the shapes and the ops, inferring and binding nothing; a call at
    /// other symbols, or under a different key, binds exactly as an unseeded plan does.
    #[must_use]
    pub fn with_bound(
        mut self,
        symbols: &[u64],
        bound: (
            shape::Shapes,
            Vec<NodeId>,
            StepOptions,
            bind::LeafFormats,
            Vec<BoundOp>,
        ),
    ) -> Self {
        let (shapes, outputs, options, formats, ops) = bound;
        self.seed = Some((symbols.to_vec(), shapes, outputs, options, formats, ops));
        self
    }

    fn step_options(&self) -> StepOptions {
        StepOptions {
            fuse_cached_attention: true,
            allow_fusion: true,
            numeric_policy: self.bind_policy(),
        }
    }

    /// Replaces how this plan binds. `binder` runs on every full bind in place of
    /// [`bind_step_ops`]; `finish` then sees the bound ops of every full bind and of every
    /// refit patch, before the step is assembled. The defaults are [`bind_step_ops`] and the layout correction it ends with.
    #[must_use]
    // the binder signature is spelled in full; a type alias is barred here
    #[allow(clippy::type_complexity)]
    pub fn with_binder(
        mut self,
        binder: fn(
            &[Op],
            &shape::Shapes,
            &[NodeId],
            StepOptions,
            &bind::LeafFormats,
        ) -> Result<Vec<BoundOp>, TensorError>,
        finish: fn(&mut [BoundOp], NumericPolicy) -> Result<(), TensorError>,
    ) -> Self {
        self.binder = binder;
        self.finish = finish;
        self
    }

    /// The policy the binder sees: a rewrite the kernel policy permits must not change which ops bind.
    fn bind_policy(&self) -> NumericPolicy {
        NumericPolicy::bit_exact()
            .with_flash_narrowing(self.numeric_policy.flash_narrowing)
            .with_activation_quantization(self.numeric_policy.activation_quantization)
    }

    /// Full binds performed so far: the first call of a class, and every refused patch.
    #[must_use]
    pub fn binds(&self) -> u64 {
        self.binds
    }

    /// Calls served by patching the retained bound ops at new symbols.
    #[must_use]
    pub fn refits(&self) -> u64 {
        self.refits
    }

    /// Patches [`bind::refresh_bound_ops`] refused, each followed by a full bind.
    #[must_use]
    pub fn refusals(&self) -> u64 {
        self.refusals
    }

    /// Runs one step. `program` is `(ops, key)`; the key names the program so a
    /// plan never serves a different one. `shape` is `(symbols, outputs)`.
    ///
    /// # Errors
    /// Whatever [`evaluate_quantized_named_with_scratch_and_experts`] rejects.
    pub fn execute(
        &mut self,
        program: (&[Op], u64),
        shape: (&[u64], &[NodeId]),
        named: &[(&str, QuantizedBlock<'_>)],
        scratch: &mut BufferPools,
        expert_sources: Option<&BTreeMap<NodeId, ExpertSource<'_>>>,
        exact_activations: bool,
    ) -> Result<Evaluated, TensorError> {
        let (ops, program_key) = program;
        let (symbols, outputs) = shape;
        let blocks = resolve_named_blocks_with_experts(ops, named, expert_sources)?;
        self.settle(ops, program_key, symbols, outputs, &blocks)?;
        let state = self.state.as_ref().ok_or(TensorError::Empty)?;
        let mut inputs = bind_step_blocks(ops, &state.prepared.shapes, &blocks, &mut scratch.1)?;
        materialize_step_inputs(ops, &state.prepared, &mut inputs, &mut scratch.0)?;
        run_prepared_step(
            &state.prepared,
            ops,
            inputs,
            scratch,
            expert_sources,
            (cpu_executes(exact_activations), None),
            #[cfg(feature = "instrument")]
            0,
        )
    }

    fn settle(
        &mut self,
        ops: &[Op],
        program_key: u64,
        symbols: &[u64],
        outputs: &[NodeId],
        blocks: &[QuantizedBlock<'_>],
    ) -> Result<(), TensorError> {
        let weight_kinds = weight_kinds_of(ops, blocks)?;
        let options = self.step_options();
        let same_class = |state: &PlanState| {
            state.program_key == program_key
                && state.outputs == outputs
                && state.weight_kinds == weight_kinds
        };
        match self.state.take() {
            Some(state) if same_class(&state) && state.symbols == symbols => {
                self.state = Some(state);
            }
            Some(state) if same_class(&state) => {
                self.state = Some(self.refit_or_bind(state, ops, symbols, blocks)?);
            }
            _ => {
                let seed = self
                    .seed
                    .take()
                    .filter(|(seeded_symbols, ..)| seeded_symbols == symbols);
                let inferred = seed.as_ref().map(|(_, shapes, ..)| shapes.clone());
                let mut held = seed;
                let mut reused = false;
                let fallback = self.binder;
                let prepared = bind_class(
                    (ops, symbols, inferred),
                    outputs,
                    blocks,
                    options,
                    |program, shapes, planning, bind_options, formats| match held.take() {
                        Some((_, seed_shapes, seed_outputs, seed_options, seed_formats, bound))
                            if seed_shapes == *shapes
                                && seed_outputs == planning
                                && seed_options == bind_options
                                && seed_formats == *formats =>
                        {
                            reused = true;
                            Ok(bound)
                        }
                        _ => fallback(program, shapes, planning, bind_options, formats),
                    },
                    self.finish,
                )?;
                if !reused {
                    self.binds += 1;
                }
                self.state = Some(PlanState {
                    program_key,
                    symbols: symbols.to_vec(),
                    outputs: outputs.to_vec(),
                    weight_kinds,
                    options,
                    prepared,
                    template: None,
                });
            }
        }
        if let Some(state) = self.state.as_mut() {
            state.prepared.numeric_policy = self.numeric_policy;
        }
        Ok(())
    }

    fn refit_or_bind(
        &mut self,
        mut state: PlanState,
        ops: &[Op],
        symbols: &[u64],
        blocks: &[QuantizedBlock<'_>],
    ) -> Result<PlanState, TensorError> {
        let quantized_weights = class_weights(ops, blocks)?;
        if state.template.is_none() {
            state.template = bind::learn_shapes_template(ops, &state.symbols);
        }
        let template = state.template.take();
        let next_shapes = bind::shapes_at(ops, symbols, template.as_ref())?;
        match refit_unadjusted(&state, ops, &next_shapes) {
            Ok(mut unadjusted) => {
                self.refits += 1;
                (self.finish)(&mut unadjusted, state.options.numeric_policy)?;
                let PlanState {
                    program_key,
                    outputs,
                    weight_kinds,
                    options,
                    prepared,
                    ..
                } = state;
                let request = (
                    next_shapes,
                    prepared.root,
                    prepared.effective_outputs,
                    prepared.planning_outputs,
                );
                Ok(PlanState {
                    program_key,
                    symbols: symbols.to_vec(),
                    outputs,
                    weight_kinds,
                    options,
                    template,
                    prepared: assemble_step(
                        ops,
                        &quantized_weights,
                        request,
                        unadjusted,
                        options.numeric_policy,
                    ),
                })
            }
            Err(_) => {
                self.refusals += 1;
                self.binds += 1;
                let prepared = prepare_step(
                    ops,
                    next_shapes,
                    &quantized_weights,
                    &state.outputs,
                    state.options,
                    self.binder,
                    self.finish,
                )?;
                Ok(PlanState {
                    symbols: symbols.to_vec(),
                    prepared,
                    template,
                    ..state
                })
            }
        }
    }
}

fn refit_unadjusted(
    state: &PlanState,
    ops: &[Op],
    next_shapes: &shape::Shapes,
) -> Result<Vec<BoundOp>, bind::RefreshRefusal> {
    let previous = &state.prepared;
    let changed: BTreeSet<NodeId> = (0..ops.len() as u32)
        .map(NodeId)
        .filter(|node| previous.shapes.of(*node) != next_shapes.of(*node))
        .collect();
    let masks: Vec<u64> = previous
        .unadjusted
        .iter()
        .map(|bound| u64::from(bind::touches_changed(bound, ops, &changed)))
        .collect();
    bind::refresh_bound_ops(
        &previous.unadjusted,
        ops,
        &previous.planning_outputs,
        next_shapes,
        &masks,
        1,
        state.options.numeric_policy,
    )
}

fn weight_kinds_of(
    ops: &[Op],
    blocks: &[QuantizedBlock<'_>],
) -> Result<Vec<WeightKind>, TensorError> {
    let nodes = block_node_ids(ops);
    if nodes.len() != blocks.len() {
        return Err(TensorError::InputCountMismatch {
            expected: nodes.len(),
            found: blocks.len(),
        });
    }
    Ok(nodes
        .iter()
        .zip(blocks)
        .filter_map(|(node, block)| match *block {
            QuantizedBlock::Packed { codec, .. } => Some((*node, codec, 0, 0)),
            QuantizedBlock::PackedStrided {
                codec,
                expert_bytes,
                stride_bytes,
                ..
            } => Some((*node, codec, expert_bytes, stride_bytes)),
            QuantizedBlock::Float32(_) | QuantizedBlock::Int32(_) => None,
        })
        .collect())
}

fn class_weights<'call>(
    ops: &[Op],
    blocks: &[QuantizedBlock<'call>],
) -> Result<BTreeMap<NodeId, QuantizedBlock<'call>>, TensorError> {
    let nodes = block_node_ids(ops);
    Ok(nodes
        .iter()
        .zip(blocks.iter().copied())
        .filter(|(_, block)| {
            matches!(
                block,
                QuantizedBlock::Packed { .. } | QuantizedBlock::PackedStrided { .. }
            )
        })
        .map(|(node, block)| (*node, block))
        .collect())
}

fn bind_class(
    request: (&[Op], &[u64], Option<shape::Shapes>),
    outputs: &[NodeId],
    blocks: &[QuantizedBlock<'_>],
    options: StepOptions,
    binder: impl FnMut(
        &[Op],
        &shape::Shapes,
        &[NodeId],
        StepOptions,
        &bind::LeafFormats,
    ) -> Result<Vec<BoundOp>, TensorError>,
    finish: impl Fn(&mut [BoundOp], NumericPolicy) -> Result<(), TensorError>,
) -> Result<StepPrepared, TensorError> {
    let (ops, symbols, inferred) = request;
    let shapes = match inferred {
        Some(shapes) => shapes,
        None => shape::infer(ops, symbols)?,
    };
    let quantized_weights = class_weights(ops, blocks)?;
    let weight_nodes: BTreeSet<NodeId> = quantized_weights.keys().copied().collect();
    reject_non_float32(ops, &weight_nodes)?;
    prepare_step(
        ops,
        shapes,
        &quantized_weights,
        outputs,
        options,
        binder,
        finish,
    )
}

/// Whether `program` bound at `symbols` reads every K/V cache input `is_kv_input`
/// accepts only through a fused cached attention, which bounds its own live rows
/// at run time: the condition under which a caller may bind the cached range
/// padded to a capacity bucket so the plan survives every step of a call.
/// Binds without executing; the answer is the one a [`CpuStepPlan`] would give.
///
/// # Errors
/// Shape inference or binding failures at `symbols`.
#[cfg(feature = "cached-attention-streaming")]
pub fn probe_kv_padding(
    program: &[Op],
    symbols: &[u64],
    outputs: &[NodeId],
    is_kv_input: impl Fn(&str) -> bool,
) -> Result<bool, TensorError> {
    probe_kv_padding_for(
        program,
        symbols,
        outputs,
        NumericPolicy::bit_exact(),
        &bind::Executes::CPU,
        is_kv_input,
    )
}

/// [`probe_kv_padding`] against the forms one driver actually executes. The program is
/// inferred and its fused readers are matched against `executes`; nothing is bound or
/// emitted, so a caller can ask before building a backend plan.
///
/// # Errors
/// Shape inference or the effective-output rewrite fails at `symbols`.
#[cfg(feature = "cached-attention-streaming")]
pub fn probe_kv_padding_for(
    program: &[Op],
    symbols: &[u64],
    outputs: &[NodeId],
    numeric_policy: NumericPolicy,
    executes: &bind::Executes,
    is_kv_input: impl Fn(&str) -> bool,
) -> Result<bool, TensorError> {
    let shapes = shape::infer(program, symbols)?;
    let (_, effective_outputs) = effective_step_outputs(program, outputs)?;
    Ok(bind::kv_read_only_by_fused_attention_for_target(
        program,
        &shapes,
        &effective_outputs,
        numeric_policy,
        executes,
        is_kv_input,
    ))
}

/// Without cached-attention streaming nothing is fused, so no cache range can bind padded.
#[cfg(not(feature = "cached-attention-streaming"))]
#[expect(
    clippy::missing_errors_doc,
    reason = "the streaming-enabled build documents the errors"
)]
pub fn probe_kv_padding(
    _program: &[Op],
    _symbols: &[u64],
    _outputs: &[NodeId],
    _is_kv_input: impl Fn(&str) -> bool,
) -> Result<bool, TensorError> {
    Ok(false)
}

/// Without cached-attention streaming nothing is fused, for any target.
#[cfg(not(feature = "cached-attention-streaming"))]
#[expect(
    clippy::missing_errors_doc,
    reason = "the streaming-enabled build documents the errors"
)]
pub fn probe_kv_padding_for(
    _program: &[Op],
    _symbols: &[u64],
    _outputs: &[NodeId],
    _numeric_policy: NumericPolicy,
    _executes: &bind::Executes,
    _is_kv_input: impl Fn(&str) -> bool,
) -> Result<bool, TensorError> {
    Ok(false)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use crate::map::{self, IndexMap};
    use crate::op::{Extent, Keep, ReduceInit, append};
    use core::sync::atomic::{AtomicUsize, Ordering};
    use proxima_numeric::DType;

    const INNER: usize = 8;
    const COLUMNS: usize = 4;

    fn matmul() -> (Vec<Op>, NodeId, NodeId) {
        let mut program = Vec::new();
        let lhs = append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: vec![Extent::Symbolic(0), Extent::Static(INNER as u32)],
                name: Some("lhs".into()),
            },
        );
        let rhs = append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: vec![Extent::Static(INNER as u32), Extent::Static(COLUMNS as u32)],
                name: Some("rhs".into()),
            },
        );
        let product = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Multiply,
                operands: vec![
                    (lhs, IndexMap::Affine(map::projection(3, &[0, 2]))),
                    (rhs, IndexMap::Affine(map::projection(3, &[2, 1]))),
                ],
                name: None,
            },
        );
        let sum = append(
            &mut program,
            Op::Reduce(crate::op::Reduce {
                dtype: DType::FLOAT32,
                body: ScalarOp::Add,
                init: ReduceInit::Zero,
                operand: product,
                in_map: IndexMap::Affine(map::projection(3, &[0, 1, 2])),
                out_map: IndexMap::Affine(map::projection(3, &[0, 1])),
                keep: Keep::Reduce,
                name: None,
            }),
        );
        (program, product, sum)
    }

    fn activations(rows: usize) -> Vec<f32> {
        (0..rows * INNER)
            .map(|index| (index as f32 * 0.37).sin())
            .collect()
    }

    fn weights() -> Vec<f32> {
        (0..INNER * COLUMNS)
            .map(|index| (index as f32 * 0.11).cos())
            .collect()
    }

    fn one_shot(program: &[Op], rows: usize, outputs: &[NodeId]) -> Evaluated {
        let (lhs, rhs) = (activations(rows), weights());
        let named = [
            ("lhs", QuantizedBlock::Float32(&lhs)),
            ("rhs", QuantizedBlock::Float32(&rhs)),
        ];
        evaluate_quantized_named_with_scratch_and_experts(
            program,
            &[rows as u64],
            &named,
            outputs,
            &mut BufferPools::default(),
            &mut None,
            None,
        )
        .expect("the one-shot evaluation runs")
    }

    fn planned(
        plan: &mut CpuStepPlan,
        key: u64,
        program: &[Op],
        rows: usize,
        outputs: &[NodeId],
    ) -> Result<Evaluated, TensorError> {
        let (lhs, rhs) = (activations(rows), weights());
        let named = [
            ("lhs", QuantizedBlock::Float32(&lhs)),
            ("rhs", QuantizedBlock::Float32(&rhs)),
        ];
        plan.execute(
            (program, key),
            (&[rows as u64], outputs),
            &named,
            &mut BufferPools::default(),
            None,
            false,
        )
    }

    fn assert_bits_equal(left: &Evaluated, right: &Evaluated, node: NodeId) {
        let (left_values, left_shape) = left.get(node).expect("planned output present");
        let (right_values, right_shape) = right.get(node).expect("one-shot output present");
        assert_eq!(left_shape, right_shape, "output shape of {node:?}");
        let left_bits: Vec<u32> = left_values.iter().map(|value| value.to_bits()).collect();
        let right_bits: Vec<u32> = right_values.iter().map(|value| value.to_bits()).collect();
        assert_eq!(left_bits, right_bits, "output bits of {node:?}");
    }

    #[test]
    fn repeating_the_symbols_reuses_the_bound_step_without_a_second_bind() {
        let (program, _, sum) = matmul();
        let mut plan = CpuStepPlan::new();

        let first = planned(&mut plan, 7, &program, 3, &[sum]).expect("first call");
        let second = planned(&mut plan, 7, &program, 3, &[sum]).expect("second call");

        assert_eq!((plan.binds(), plan.refits()), (1, 0));
        assert_bits_equal(&first, &one_shot(&program, 3, &[sum]), sum);
        assert_bits_equal(&second, &one_shot(&program, 3, &[sum]), sum);
    }

    #[test]
    fn moving_a_symbol_patches_the_bound_step_and_matches_a_fresh_bind_bit_for_bit() {
        let (program, _, sum) = matmul();
        let mut plan = CpuStepPlan::new();

        planned(&mut plan, 7, &program, 3, &[sum]).expect("bind at three rows");
        let patched = planned(&mut plan, 7, &program, 5, &[sum]).expect("patch to five rows");

        assert_eq!((plan.binds(), plan.refits(), plan.refusals()), (1, 1, 0));
        assert_bits_equal(&patched, &one_shot(&program, 5, &[sum]), sum);
    }

    #[test]
    fn a_refit_takes_the_learned_template_shapes_and_they_equal_inference() {
        let (program, _, sum) = matmul();
        let mut plan = CpuStepPlan::new();

        for rows in [32_u64, 33, 34, 35] {
            planned(&mut plan, 7, &program, rows as usize, &[sum]).expect("the plan steps");
            let state = plan.state.as_ref().expect("the plan is bound");
            let inferred = shape::infer(&program, &[rows]).expect("the program infers");
            assert_eq!(
                state.prepared.shapes, inferred,
                "the shapes the plan holds at {rows} rows"
            );
            if rows != 32 {
                assert!(
                    state.template.is_some(),
                    "the learned template is held at {rows} rows"
                );
            }
        }
    }

    static BINDER_CALLS: AtomicUsize = AtomicUsize::new(0);
    static FINISH_CALLS: AtomicUsize = AtomicUsize::new(0);

    fn counting_binder(
        program: &[Op],
        shapes: &shape::Shapes,
        planning_outputs: &[NodeId],
        options: StepOptions,
        leaf_formats: &bind::LeafFormats,
    ) -> Result<Vec<BoundOp>, TensorError> {
        BINDER_CALLS.fetch_add(1, Ordering::Relaxed);
        bind_step_ops(program, shapes, planning_outputs, options, leaf_formats)
    }

    fn counting_finish(
        _ops: &mut [BoundOp],
        _numeric_policy: NumericPolicy,
    ) -> Result<(), TensorError> {
        FINISH_CALLS.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    #[test]
    fn a_plan_with_supplied_hooks_binds_and_refits_exactly_as_the_default_plan_does() {
        let (program, _, sum) = matmul();
        let mut default_plan = CpuStepPlan::new();
        let mut hooked_plan = CpuStepPlan::new().with_binder(counting_binder, counting_finish);

        for rows in [3, 5] {
            let expected =
                planned(&mut default_plan, 7, &program, rows, &[sum]).expect("default plan runs");
            let actual =
                planned(&mut hooked_plan, 7, &program, rows, &[sum]).expect("hooked plan runs");
            assert_bits_equal(&actual, &expected, sum);
            let default_ops = &default_plan
                .state
                .as_ref()
                .expect("default plan is bound")
                .prepared
                .unadjusted;
            let hooked_ops = &hooked_plan
                .state
                .as_ref()
                .expect("hooked plan is bound")
                .prepared
                .unadjusted;
            assert_eq!(hooked_ops, default_ops, "the bound ops at {rows} rows");
        }

        assert_eq!(
            (
                hooked_plan.binds(),
                hooked_plan.refits(),
                hooked_plan.refusals()
            ),
            (
                default_plan.binds(),
                default_plan.refits(),
                default_plan.refusals()
            ),
        );
        assert_eq!(
            BINDER_CALLS.load(Ordering::Relaxed),
            1,
            "one full bind reached the binder"
        );
        assert_eq!(
            FINISH_CALLS.load(Ordering::Relaxed),
            2,
            "the full bind and the refit each reached finish"
        );
    }

    #[test]
    fn a_different_output_set_is_a_different_class_and_binds_again() {
        let (program, product, sum) = matmul();
        let mut plan = CpuStepPlan::new();

        planned(&mut plan, 7, &program, 3, &[sum]).expect("sum class");
        let other = planned(&mut plan, 7, &program, 3, &[product]).expect("product class");

        assert_eq!((plan.binds(), plan.refits()), (2, 0));
        assert_bits_equal(&other, &one_shot(&program, 3, &[product]), product);
    }

    #[test]
    fn a_different_program_key_binds_again_even_at_identical_symbols() {
        let (program, _, sum) = matmul();
        let mut plan = CpuStepPlan::new();

        planned(&mut plan, 7, &program, 3, &[sum]).expect("first program");
        planned(&mut plan, 8, &program, 3, &[sum]).expect("second program key");

        assert_eq!(plan.binds(), 2);
    }

    #[test]
    fn a_relaxed_plan_binds_the_ops_a_bit_exact_plan_binds_and_hands_only_its_kernels_the_permissions()
     {
        let (program, _, sum) = matmul();
        let relaxed = NumericPolicy::fast().with_flash_narrowing(true);
        let exact = NumericPolicy::bit_exact().with_flash_narrowing(true);
        let mut relaxed_plan = CpuStepPlan::with_numeric_policy(relaxed);
        let mut exact_plan = CpuStepPlan::with_numeric_policy(exact);

        for rows in [3, 5] {
            planned(&mut relaxed_plan, 7, &program, rows, &[sum]).expect("relaxed plan runs");
            planned(&mut exact_plan, 7, &program, rows, &[sum]).expect("exact plan runs");
            let relaxed_state = relaxed_plan.state.as_ref().expect("relaxed plan is bound");
            let exact_state = exact_plan.state.as_ref().expect("exact plan is bound");

            assert_eq!(
                relaxed_state.options.numeric_policy, exact,
                "the bind policy of a relaxed plan is bit exact plus its flash narrowing at {rows} rows"
            );
            assert_eq!(
                relaxed_state.prepared.unadjusted, exact_state.prepared.unadjusted,
                "the bound ops do not depend on the kernel permissions at {rows} rows"
            );
            assert_eq!(
                relaxed_state.prepared.numeric_policy, relaxed,
                "the kernels of a relaxed plan keep its permissions at {rows} rows"
            );
            assert_eq!(exact_state.prepared.numeric_policy, exact);
        }
        assert_eq!(
            (relaxed_plan.binds(), relaxed_plan.refits()),
            (1, 1),
            "the second width patches, not rebinds"
        );
    }

    #[test]
    fn a_plan_hands_the_policy_it_was_built_with_to_the_bound_step() {
        let (program, _, sum) = matmul();
        let policies = [
            NumericPolicy::bit_exact(),
            NumericPolicy::llama_relaxed(),
            NumericPolicy::fast(),
        ];

        for policy in policies {
            let mut plan = CpuStepPlan::with_numeric_policy(policy);
            planned(&mut plan, 7, &program, 3, &[sum]).expect("bind under the policy");
            let bound = plan
                .state
                .as_ref()
                .map(|state| state.prepared.numeric_policy);
            assert_eq!(
                bound,
                Some(policy),
                "the bound step carries the plan's policy"
            );
        }
    }

    /// The element dtype `matmul` binds, read off its first input rather than spelled.
    fn element_dtype() -> DType {
        let (program, _, _) = matmul();
        match &program[0] {
            Op::Input { dtype, .. } => *dtype,
            other => panic!("matmul starts with an input, not {other:?}"),
        }
    }

    /// `sum_k exp(scores[h,q,k] - shift[h,q])`: the reduce a softmax denominator is.
    fn sum_of_exp_shifted() -> (Vec<Op>, NodeId) {
        let dtype = element_dtype();
        let all_axes = || IndexMap::Affine(map::projection(3, &[0, 1, 2]));
        let row_axes = || IndexMap::Affine(map::projection(3, &[0, 1]));
        let mut program = Vec::new();
        let scores = append(
            &mut program,
            Op::Input {
                dtype,
                shape: vec![
                    Extent::Symbolic(0),
                    Extent::Symbolic(1),
                    Extent::Symbolic(2),
                ],
                name: Some("scores".into()),
            },
        );
        let shift = append(
            &mut program,
            Op::Input {
                dtype,
                shape: vec![Extent::Symbolic(0), Extent::Symbolic(1)],
                name: Some("shift".into()),
            },
        );
        let shifted = append(
            &mut program,
            Op::Elementwise {
                dtype,
                body: ScalarOp::Subtract,
                operands: vec![(scores, all_axes()), (shift, row_axes())],
                name: None,
            },
        );
        let exponent = append(
            &mut program,
            Op::Elementwise {
                dtype,
                body: ScalarOp::Exponential,
                operands: vec![(shifted, all_axes())],
                name: None,
            },
        );
        let sum = append(
            &mut program,
            Op::Reduce(crate::op::Reduce {
                dtype,
                body: ScalarOp::Add,
                init: ReduceInit::Zero,
                operand: exponent,
                in_map: all_axes(),
                out_map: row_axes(),
                keep: Keep::Reduce,
                name: None,
            }),
        );
        (program, sum)
    }

    /// Runs the sum of exponentials at `extents` under an exact and a fast policy and
    /// checks each against the naive k-order libm sum: bit for bit, then within the
    /// documented 5e-6 relative tolerance (ggml's 1.95 ulp per exp, plus the shifted accumulation).
    fn assert_sum_of_exp(extents: [usize; 3]) {
        let [heads, queries, keys] = extents;
        let total = heads * queries * keys;
        let scores: Vec<_> = activations(total.div_ceil(INNER) + 1)
            .iter()
            .cycle()
            .take(total)
            .map(|value| value * 6.0)
            .collect();
        let shifts: Vec<_> = scores
            .chunks(keys)
            .map(|row| {
                row.iter()
                    .copied()
                    .fold(row[0], |best, value| best.max(value))
            })
            .collect();
        let expected: Vec<_> = scores
            .chunks(keys)
            .zip(&shifts)
            .map(|(row, shift)| {
                let mut sum = 0.0;
                for value in row {
                    sum += (value - shift).exp();
                }
                sum
            })
            .collect();
        let (program, sum) = sum_of_exp_shifted();
        let named = [
            ("scores", scores.as_slice().into()),
            ("shift", shifts.as_slice().into()),
        ];
        let symbols = extents.map(|extent| extent as u64);
        let run = |policy: NumericPolicy| -> Vec<_> {
            let evaluated = CpuStepPlan::with_numeric_policy(policy)
                .execute(
                    (&program, 11),
                    (&symbols, &[sum]),
                    &named,
                    &mut BufferPools::default(),
                    None,
                    false,
                )
                .expect("the sum of exponentials runs");
            evaluated.get(sum).expect("sum present").0.to_vec()
        };

        let exact = run(NumericPolicy::bit_exact());
        let relaxed = run(NumericPolicy::fast());

        let exact_bits: Vec<_> = exact.iter().map(|value| value.to_bits()).collect();
        let expected_bits: Vec<_> = expected.iter().map(|value| value.to_bits()).collect();
        assert_eq!(
            exact_bits, expected_bits,
            "an exact policy keeps libm exp and the k-order sum"
        );
        let worst = relaxed
            .iter()
            .zip(&expected)
            .map(|(got, want)| ((got - want) / want).abs())
            .fold(
                0.0,
                |worst, error| if error > worst { error } else { worst },
            );
        assert!(
            worst <= 5.0e-6,
            "relaxed sum of exp drifted {worst} relative to libm"
        );
        assert_ne!(
            relaxed, exact,
            "the relaxed policy never reached the approximate exp"
        );
    }

    #[test]
    fn the_sum_of_exp_over_a_ragged_attention_row_is_exact_or_within_tolerance_by_policy() {
        assert_sum_of_exp([3, 37, 129]);
    }

    #[test]
    fn the_sum_of_exp_over_a_whisper_encoder_score_block_is_exact_or_within_tolerance_by_policy() {
        assert_sum_of_exp([6, 1500, 1500]);
    }

    #[test]
    fn an_unbound_input_name_is_refused_and_leaves_the_plan_unbound() {
        let (program, _, sum) = matmul();
        let mut plan = CpuStepPlan::new();
        let lhs = activations(3);
        let named = [("lhs", QuantizedBlock::Float32(&lhs))];

        let outcome = plan.execute(
            (&program, 7),
            (&[3], &[sum]),
            &named,
            &mut BufferPools::default(),
            None,
            false,
        );

        assert!(
            matches!(outcome, Err(TensorError::UnboundInputName(_))),
            "{outcome:?}"
        );
        assert_eq!(plan.binds(), 0);
    }
}
