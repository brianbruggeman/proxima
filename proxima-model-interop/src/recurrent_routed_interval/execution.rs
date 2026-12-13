//! Typed phase boundary for a routed `recurrent-routed` decode step.
//!
//! The router and expert gather cannot be represented as one opaque callback
//! when a residency policy must run between them.  These consuming phase
//! values make the ordering explicit without a heap allocation or dynamic
//! dispatch.  The graph evaluator remains owned by the caller: this module
//! only carries the router result and the source table across the boundary.

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;

use proxima_tensor::cpu::{Evaluated, QuantizedBlock};
use proxima_tensor::error::TensorError;
use proxima_tensor::op::{NodeId, Op};
use proxima_tensor::partition::{partition_at, partition_between, partition_between_with_mapping};
use proxima_tensor::shape::Shapes;

use crate::residency::{ExpertAddress, ServeDecision};

/// A dense op program paired with the named cut inputs it expects.
pub(crate) type ProgramSegment = (Vec<Op>, Vec<(NodeId, String)>);

/// The two graph halves surrounding one routed layer's router output.
///
/// `router_program` produces the activation named by `cut_inputs`; the
/// `gather_program` accepts that activation as a named input.  The vectors
/// are built once, while the activation bytes remain caller-owned, so the
/// boundary can be reused by a CPU or device evaluator without a boxed
/// callback or a dynamic graph object.
#[derive(Debug, Clone)]
pub struct LayerProgramBoundary {
    router_program: Vec<Op>,
    cut_inputs: Vec<(NodeId, String)>,
    gather_program: Vec<Op>,
    router_output: NodeId,
    gather_output: NodeId,
}

/// A caller-owned activation crossing from the router program to the gather
/// program.  The evaluator may use `values` directly; `shape` documents the
/// concrete cut contract without copying the tensor or allocating a buffer.
#[derive(Debug, Clone, Copy)]
pub struct ActivationHandoff<'data> {
    name: &'data str,
    values: &'data [f32],
    shape: &'data [usize],
}

impl<'data> ActivationHandoff<'data> {
    /// Names and exposes the producer output for a consumer binding.
    #[must_use]
    pub const fn new(name: &'data str, values: &'data [f32], shape: &'data [usize]) -> Self {
        Self {
            name,
            values,
            shape,
        }
    }

    #[must_use]
    pub const fn name(&self) -> &'data str {
        self.name
    }

    #[must_use]
    pub const fn values(&self) -> &'data [f32] {
        self.values
    }

    #[must_use]
    pub const fn shape(&self) -> &'data [usize] {
        self.shape
    }
}

impl LayerProgramBoundary {
    /// Borrows producer cut values in the named-block representation consumed
    /// by the next segment. No activation copy is made.
    pub fn cut_bindings<'data>(
        &'data self,
        evaluated: &'data Evaluated,
    ) -> Result<Vec<(&'data str, QuantizedBlock<'data>)>, NodeId> {
        self.cut_inputs
            .iter()
            .map(|(node, name)| {
                let (values, _) = evaluated.get(*node).ok_or(*node)?;
                Ok((name.as_str(), QuantizedBlock::Float32(values)))
            })
            .collect()
    }

    /// Splits a graph immediately after `router_output`.  `gather_output`
    /// must be a later node in the same graph; this prevents a caller from
    /// accidentally treating a router-only result as the completed layer.
    pub fn split(
        program: &[Op],
        shapes: &Shapes,
        router_output: NodeId,
        gather_output: NodeId,
    ) -> Result<Self, TensorError> {
        if gather_output.0 <= router_output.0 {
            return Err(TensorError::UnknownOutput(gather_output));
        }
        let (router_program, cut_inputs, gather_program) =
            partition_at(program, shapes, router_output)?;
        let gather_output = NodeId(
            cut_inputs
                .len()
                .saturating_add(gather_output.0 as usize)
                .saturating_sub(router_output.0 as usize + 1) as u32,
        );
        Ok(Self {
            router_program,
            cut_inputs,
            gather_program,
            router_output,
            gather_output,
        })
    }

    /// The producer program, evaluated before the residency boundary.
    #[must_use]
    pub fn router_program(&self) -> &[Op] {
        &self.router_program
    }

    /// The consumer program, evaluated after expert sources are selected.
    #[must_use]
    pub fn gather_program(&self) -> &[Op] {
        &self.gather_program
    }

    /// Producer node/name pairs used to bind the activation into the gather.
    #[must_use]
    pub fn cut_inputs(&self) -> &[(NodeId, String)] {
        &self.cut_inputs
    }

    /// Returns the consumer-side input name for an original producer node.
    /// A routed layer can cross several values at once (logits, selected
    /// experts, and routing weights); callers must bind each by identity
    /// rather than assuming the router value is the first cut.
    #[must_use]
    pub fn cut_input_name(&self, node: NodeId) -> Option<&str> {
        self.cut_inputs
            .iter()
            .find(|(cut_node, _)| *cut_node == node)
            .map(|(_, name)| name.as_str())
    }

    /// Turns a producer result into the zero-copy activation handoff accepted
    /// by the gather evaluator.
    pub fn activation_handoff<'data>(
        &'data self,
        values: &'data [f32],
        shape: &'data [usize],
    ) -> Result<ActivationHandoff<'data>, TensorError> {
        let (_, name) = self
            .cut_inputs
            .iter()
            .find(|(node, _)| *node == self.router_output)
            .ok_or(TensorError::UnknownOutput(self.router_output))?;
        Ok(ActivationHandoff::new(name, values, shape))
    }

    /// The producer-side router node to request from the first evaluation.
    #[must_use]
    pub const fn router_output(&self) -> NodeId {
        self.router_output
    }

    /// The renumbered gather root to request from the second evaluation.
    #[must_use]
    pub const fn gather_output(&self) -> NodeId {
        self.gather_output
    }
}

/// Builds the explicit router/gather handoff used by the recurrent-routed family's per-layer
/// pre-gather execution.  This is deliberately a thin named wrapper around
/// the tensor partition algebra so future routed architectures share the
/// same cut semantics.
pub fn split_layer_program(
    program: &[Op],
    shapes: &Shapes,
    router_output: NodeId,
    gather_output: NodeId,
) -> Result<LayerProgramBoundary, TensorError> {
    LayerProgramBoundary::split(program, shapes, router_output, gather_output)
}

/// Builds one sequential layer segment from the previous layer boundary to
/// the current router. Unlike [`split_layer_program`], this does not retain
/// the entire remaining graph, so a chain of routed layers can be evaluated
/// without duplicating suffix programs.
pub fn split_layer_segment(
    program: &[Op],
    shapes: &Shapes,
    previous_output: Option<NodeId>,
    current_output: NodeId,
) -> Result<ProgramSegment, TensorError> {
    partition_between(program, shapes, previous_output, current_output)
}

/// A sequential segment plus the original-to-dense ids produced by its
/// stable topological ordering.
pub type MappedLayerSegment = (Vec<Op>, Vec<(NodeId, String)>, BTreeMap<NodeId, NodeId>);

/// [`split_layer_segment`] with the node mapping required by execution.
pub fn split_mapped_layer_segment(
    program: &[Op],
    shapes: &Shapes,
    previous_output: Option<NodeId>,
    current_output: NodeId,
) -> Result<MappedLayerSegment, TensorError> {
    partition_between_with_mapping(program, shapes, previous_output, current_output)
}

/// Uses [`partition_between_with_mapping`] to retain the final gather and
/// logits suffix in one program; the router remains an external cut.
#[cfg(feature = "moe-linked-suffix")]
pub(crate) fn split_gather_and_suffix_segment(
    program: &[Op],
    shapes: &Shapes,
    router_output: NodeId,
    layer_output: NodeId,
    logits_output: NodeId,
) -> Result<MappedLayerSegment, TensorError> {
    if layer_output.0 <= router_output.0 {
        return Err(TensorError::UnknownOutput(layer_output));
    }
    if logits_output.0 <= layer_output.0 {
        return Err(TensorError::UnknownOutput(logits_output));
    }
    let segment =
        partition_between_with_mapping(program, shapes, Some(router_output), logits_output)?;
    if !segment.2.contains_key(&layer_output) {
        return Err(TensorError::UnknownOutput(layer_output));
    }
    Ok(segment)
}

/// Builds the boundary segment that starts at one router result and ends at
/// the next layer's router result.  The partition therefore contains the
/// current layer's gather and the next mixer/router, while retaining one
/// dense node map for the executor.  Keeping this as a graph operation (and
/// not a second host-side gather) is the seam used by the layer working-set
/// scheduler.
pub(crate) fn split_gather_and_next_router_segment(
    program: &[Op],
    shapes: &Shapes,
    current_router: NodeId,
    current_block_output: NodeId,
    next_router: NodeId,
) -> Result<MappedLayerSegment, TensorError> {
    if current_block_output.0 <= current_router.0 {
        return Err(TensorError::UnknownOutput(current_block_output));
    }
    if next_router.0 <= current_block_output.0 {
        return Err(TensorError::UnknownOutput(next_router));
    }
    let segment = proxima_tensor::partition::partition_between_with_mapping_ancestor_closed(
        program,
        shapes,
        Some(current_router),
        next_router,
    )?;
    if !segment.2.contains_key(&current_block_output) {
        return Err(TensorError::UnknownOutput(current_block_output));
    }
    Ok(segment)
}

/// Builds one exact two-layer execution window. The partition starts at the
/// previous layer's carried boundary and ends at the second layer's block
/// output, so both router roots remain addressable in the returned mapping
/// while the expert source table can cover only those two layers.
#[cfg(feature = "gpu")]
pub(crate) fn split_two_layer_window_segment(
    program: &[Op],
    shapes: &Shapes,
    previous_layer_output: Option<NodeId>,
    first_router: NodeId,
    second_router: NodeId,
    second_layer_output: NodeId,
) -> Result<MappedLayerSegment, TensorError> {
    if second_router.0 <= first_router.0 || second_layer_output.0 <= second_router.0 {
        return Err(TensorError::UnknownOutput(second_layer_output));
    }
    let segment =
        split_mapped_layer_segment(program, shapes, previous_layer_output, second_layer_output)?;
    if !segment.2.contains_key(&first_router) || !segment.2.contains_key(&second_router) {
        return Err(TensorError::UnknownOutput(second_router));
    }
    Ok(segment)
}

/// Builds executable router and gather segments with their dense node maps.
pub fn split_mapped_router_and_gather_segments(
    program: &[Op],
    shapes: &Shapes,
    previous_layer_output: Option<NodeId>,
    router_output: NodeId,
    layer_output: NodeId,
) -> Result<(MappedLayerSegment, MappedLayerSegment), TensorError> {
    let router = split_mapped_layer_segment(program, shapes, previous_layer_output, router_output)?;
    let gather = split_mapped_layer_segment(program, shapes, Some(router_output), layer_output)?;
    Ok((router, gather))
}

/// Builds the two sequential segments for one routed layer. The first ends
/// at the router output; the second continues through the routed block output.
/// Keeping these as separate dense programs is what lets a caller apply a
/// residency transition between them without retaining the complete suffix.
pub fn split_router_and_gather_segments(
    program: &[Op],
    shapes: &Shapes,
    previous_layer_output: Option<NodeId>,
    router_output: NodeId,
    layer_output: NodeId,
) -> Result<(ProgramSegment, ProgramSegment), TensorError> {
    let router = split_layer_segment(program, shapes, previous_layer_output, router_output)?;
    let gather = split_layer_segment(program, shapes, Some(router_output), layer_output)?;
    Ok((router, gather))
}

/// The ordinary decode path evaluates one graph and does not use the
/// pre-gather protocol.  `PreGather` opts a caller into the phase seam.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MoeExecutionMode {
    SinglePass,
    PreGather,
}

/// Starts one pre-gather step.
#[derive(Debug, Clone, Copy, Default)]
pub struct PreGatherStep;

/// Router output handed to the residency boundary.
#[derive(Debug, Clone, Copy)]
pub struct RouterResult<'routes> {
    routes: &'routes [ServeDecision],
}

impl<'routes> RouterResult<'routes> {
    /// The routes selected by the router prepass.
    #[must_use]
    pub fn routes(&self) -> &'routes [ServeDecision] {
        self.routes
    }
}

/// The only phase in which a caller may apply HOBBIT/DynaExq actions.
#[derive(Debug, Clone, Copy)]
pub struct ResidencyBoundary<'routes> {
    result: RouterResult<'routes>,
}

impl PreGatherStep {
    /// Creates the first phase of a pre-gather step.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Completes the router prepass and opens the step-boundary phase.
    #[must_use]
    pub const fn router_complete<'routes>(
        self,
        routes: &'routes [ServeDecision],
    ) -> ResidencyBoundary<'routes> {
        ResidencyBoundary {
            result: RouterResult { routes },
        }
    }
}

impl<'routes> ResidencyBoundary<'routes> {
    /// Returns the router output that the residency policy must inspect.
    #[must_use]
    pub fn router_result(&self) -> RouterResult<'routes> {
        self.result
    }

    /// Applies the caller's already-computed boundary transition and opens
    /// the expert-gather phase.  The source table is generic so a fixed slab,
    /// an mmap-backed table, or another statically known representation can
    /// cross the boundary without `dyn` or boxing.
    #[must_use]
    pub const fn residency_complete<Source>(self, sources: Source) -> GatherPhase<'routes, Source> {
        GatherPhase {
            routes: self.result,
            sources,
        }
    }
}

/// Permission to evaluate the expert gather after residency has changed.
#[derive(Debug, Clone, Copy)]
pub struct GatherPhase<'routes, Source> {
    routes: RouterResult<'routes>,
    sources: Source,
}

/// Executes the three consuming phases of a routed step.  The callbacks are
/// deliberately supplied by the runtime: the router callback is the only
/// place that may produce routes, the boundary callback is the only place
/// that may change expert sources, and the gather callback cannot run until
/// both have returned.  This keeps the ordering usable with a fixed slab,
/// mmap view, or another caller-owned source table without `dyn` or boxing.
pub fn execute_pre_gather<Routes, Source, Output, Error, Router, Boundary, Gather>(
    router: Router,
    boundary: Boundary,
    gather: Gather,
) -> Result<Output, Error>
where
    Router: FnOnce() -> Result<Routes, Error>,
    Routes: AsRef<[ServeDecision]>,
    Boundary: FnOnce(RouterResult<'_>) -> Result<Source, Error>,
    Gather: FnOnce(GatherPhase<'_, Source>) -> Result<Output, Error>,
{
    // A callback-owned route buffer cannot be borrowed across this generic
    // boundary without imposing a lifetime on every caller.  The concrete
    // runtime uses `Vec<ServeDecision>` and this adapter keeps the phase
    // protocol itself independent of that storage choice.
    let routes = router()?;
    let route_result = RouterResult {
        routes: routes.as_ref(),
    };
    let source = boundary(route_result)?;
    gather(GatherPhase {
        routes: route_result,
        sources: source,
    })
}

impl<'routes, Source> GatherPhase<'routes, Source> {
    /// Returns the source table selected for this gather.
    #[must_use]
    pub const fn sources(&self) -> &Source {
        &self.sources
    }

    /// Returns the routes that caused this source selection.
    #[must_use]
    pub fn routes(&self) -> &'routes [ServeDecision] {
        self.routes.routes
    }

    /// Consumes the permit at the point where the caller invokes the gather.
    #[must_use]
    pub fn into_parts(self) -> (RouterResult<'routes>, Source) {
        (self.routes, self.sources)
    }
}

/// Makes a route address available to a policy without exposing the
/// internals of the phase values.
#[must_use]
pub const fn route_address(decision: ServeDecision) -> ExpertAddress {
    decision.address
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    #[cfg(feature = "moe-linked-suffix")]
    use alloc::collections::BTreeMap;
    use alloc::vec;

    use proxima_tensor::cpu;
    use proxima_numeric::DType;
    use proxima_tensor::map::{self, IndexMap};
    use proxima_tensor::op::{Extent, NodeId, Op, ScalarOp, append};
    use proxima_tensor::shape::{self, Shapes};

    #[cfg(feature = "moe-linked-suffix")]
    use super::{MappedLayerSegment, split_gather_and_suffix_segment};
    use super::{
        MoeExecutionMode, execute_pre_gather, route_address, split_gather_and_next_router_segment,
        split_layer_program, split_layer_segment, split_mapped_layer_segment,
        split_mapped_router_and_gather_segments, split_router_and_gather_segments,
    };
    use crate::residency::{ExpertAddress, ServeDecision, ServePrecision};
    use core::cell::Cell;

    fn shapes_of(program: &[Op]) -> Shapes {
        shape::infer(program, &[]).expect("the test program infers")
    }
    #[cfg(feature = "moe-linked-suffix")]
    use proxima_tensor::error::TensorError;

    #[cfg(feature = "moe-linked-suffix")]
    #[test]
    fn linked_final_gather_keeps_routes_sources_and_logits_bit_exact() {
        let identity = IndexMap::Affine(map::projection(1, &[0]));
        let input = |name: &str| Op::Input {
            dtype: DType::FLOAT32,
            shape: vec![Extent::Static(2)],
            name: Some(name.into()),
        };
        let binary = |name: &str, body, first, second| Op::Elementwise {
            dtype: DType::FLOAT32,
            body,
            operands: vec![(first, identity.clone()), (second, identity.clone())],
            name: Some(name.into()),
        };
        let program = vec![
            input("activation"),
            binary("router_zero", ScalarOp::Add, NodeId(0), NodeId(0)),
            input("blk.0.ffn_up_exps.weight"),
            binary("gather_zero", ScalarOp::Multiply, NodeId(1), NodeId(2)),
            binary("router_one", ScalarOp::Add, NodeId(3), NodeId(0)),
            input("blk.1.ffn_up_exps.weight"),
            binary("gather_one", ScalarOp::Multiply, NodeId(4), NodeId(5)),
            binary("logits", ScalarOp::Add, NodeId(6), NodeId(0)),
        ];
        let first_router =
            split_mapped_layer_segment(&program, &shapes_of(&program), None, NodeId(1))
                .expect("first router retains the activation prefix");
        let first_gather =
            split_mapped_layer_segment(&program, &shapes_of(&program), Some(NodeId(1)), NodeId(3))
                .expect("first gather starts after its residency boundary");
        let second_router =
            split_mapped_layer_segment(&program, &shapes_of(&program), Some(NodeId(3)), NodeId(4))
                .expect("second router consumes the first gather and original activation");
        let second_gather =
            split_mapped_layer_segment(&program, &shapes_of(&program), Some(NodeId(4)), NodeId(6))
                .expect("second gather starts after its residency boundary");
        let suffix =
            split_mapped_layer_segment(&program, &shapes_of(&program), Some(NodeId(6)), NodeId(7))
                .expect("suffix consumes the final gather and original activation");
        let linked = split_gather_and_suffix_segment(
            &program,
            &shapes_of(&program),
            NodeId(4),
            NodeId(6),
            NodeId(7),
        )
        .expect("final gather and suffix share one partition");
        assert!(second_gather.1.iter().all(|cut| linked.1.contains(cut)));
        assert!(linked.1.contains(&(NodeId(0), String::from("activation"))));
        assert!(matches!(
            linked.0[linked.2[&NodeId(4)].0 as usize],
            Op::Input { .. }
        ));
        assert_eq!(
            linked.0[linked.2[&NodeId(5)].0 as usize].name(),
            Some("blk.1.ffn_up_exps.weight")
        );
        assert!(!linked.2.contains_key(&NodeId(2)));
        assert!(linked.2.contains_key(&NodeId(6)));
        assert!(linked.2.contains_key(&NodeId(7)));

        let activation = [1.25_f32, -2.5];
        let source_zero = [0.5_f32, 3.0];
        let source_one = [-4.0_f32, 0.25];
        let named = [
            ("activation", activation.as_slice()),
            ("blk.0.ffn_up_exps.weight", source_zero.as_slice()),
            ("blk.1.ffn_up_exps.weight", source_one.as_slice()),
        ];
        let execute = |segments: &[&MappedLayerSegment]| {
            let mut carried: BTreeMap<NodeId, Vec<f32>> = BTreeMap::new();
            let mut executions = 0;
            for segment in segments {
                let mut bindings = named.to_vec();
                for (original, name) in &segment.1 {
                    if !bindings.iter().any(|(candidate, _)| *candidate == name) {
                        bindings.push((
                            name.as_str(),
                            carried
                                .get(original)
                                .expect("prior partition produced its cut"),
                        ));
                    }
                }
                let outputs = segment.2.values().copied().collect::<Vec<_>>();
                let evaluated = cpu::evaluate_named(&segment.0, &[], &bindings, &outputs)
                    .expect("partition evaluates from original-id cut bindings");
                executions += 1;
                for (original, mapped) in &segment.2 {
                    carried.insert(
                        *original,
                        evaluated
                            .get(*mapped)
                            .expect("requested node is returned")
                            .0
                            .to_vec(),
                    );
                }
            }
            (carried, executions)
        };
        let (incumbent, incumbent_executions) = execute(&[
            &first_router,
            &first_gather,
            &second_router,
            &second_gather,
            &suffix,
        ]);
        let (candidate, candidate_executions) =
            execute(&[&first_router, &first_gather, &second_router, &linked]);
        assert_eq!(incumbent_executions, 5);
        assert_eq!(candidate_executions, 4);
        for node in [NodeId(1), NodeId(3), NodeId(4), NodeId(6), NodeId(7)] {
            assert_eq!(
                candidate[&node]
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                incumbent[&node]
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                "router, gather, and logits payload bits retain original node {node:?}"
            );
        }
        assert_eq!(candidate[&NodeId(7)], vec![-8.75, -6.875]);
    }

    #[cfg(feature = "moe-linked-suffix")]
    #[test]
    fn linked_final_gather_rejects_reversed_boundaries_before_partitioning() {
        assert!(matches!(
            split_gather_and_suffix_segment(
                &[],
                &Shapes::default(),
                NodeId(4),
                NodeId(3),
                NodeId(7)
            ),
            Err(TensorError::UnknownOutput(NodeId(3)))
        ));
        assert!(matches!(
            split_gather_and_suffix_segment(
                &[],
                &Shapes::default(),
                NodeId(4),
                NodeId(6),
                NodeId(6)
            ),
            Err(TensorError::UnknownOutput(NodeId(6)))
        ));
        assert!(matches!(
            split_gather_and_suffix_segment(
                &[],
                &Shapes::default(),
                NodeId(4),
                NodeId(6),
                NodeId(7)
            ),
            Err(TensorError::UnknownOutput(NodeId(7)))
        ));
    }

    #[test]
    fn phases_force_router_boundary_then_source_gather() {
        let events = [const { Cell::new("unset") }; 3];
        let selected = [ServeDecision {
            address: ExpertAddress {
                layer: 2,
                expert: 7,
            },
            precision: ServePrecision::Low,
        }];
        let output = execute_pre_gather(
            || {
                events[0].set("router");
                Ok::<_, ()>(selected)
            },
            |router| {
                events[1].set("boundary");
                assert_eq!(router.routes(), &selected);
                assert_eq!(
                    route_address(selected[0]),
                    ExpertAddress {
                        layer: 2,
                        expert: 7
                    }
                );
                Ok::<_, ()>(["low-q2-expert-7"])
            },
            |gather| {
                events[2].set("gather");
                assert_eq!(gather.sources(), &["low-q2-expert-7"]);
                assert_eq!(gather.routes(), &selected);
                Ok::<_, ()>(gather.sources()[0])
            },
        )
        .expect("pre-gather phases execute in order");
        assert_eq!(output, "low-q2-expert-7");
        assert_eq!(
            events.map(|event| event.get()),
            ["router", "boundary", "gather"]
        );
    }

    #[test]
    fn default_mode_does_not_require_the_pre_gather_protocol() {
        assert_eq!(MoeExecutionMode::SinglePass, MoeExecutionMode::SinglePass);
        assert_ne!(MoeExecutionMode::SinglePass, MoeExecutionMode::PreGather);
    }

    #[test]
    fn layer_split_hands_router_activation_to_gather_on_cpu() {
        let identity = IndexMap::Affine(map::projection(1, &[0]));
        let mut program = Vec::new();
        let activation = append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: vec![Extent::Static(2)],
                name: Some("activation".into()),
            },
        );
        let router = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Add,
                operands: vec![
                    (activation, identity.clone()),
                    (activation, identity.clone()),
                ],
                name: Some("router".into()),
            },
        );
        let scale = append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: vec![Extent::Static(2)],
                name: Some("scale".into()),
            },
        );
        let gather = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Multiply,
                operands: vec![(router, identity.clone()), (scale, identity.clone())],
                name: Some("gather".into()),
            },
        );
        let boundary = split_layer_program(&program, &shapes_of(&program), router, gather)
            .expect("router/gather boundary is representable");
        assert_eq!(boundary.cut_inputs().len(), 1);
        assert_eq!(boundary.cut_input_name(router), Some("router"));
        assert_eq!(boundary.cut_input_name(gather), None);
        let (segment, segment_cuts) =
            split_layer_segment(&program, &shapes_of(&program), Some(activation), gather)
                .expect("the sequential segment is representable");
        assert_eq!(segment.len(), 4);
        assert_eq!(segment_cuts, vec![(activation, String::from("activation"))]);
        let ((router_segment, router_cuts), (gather_segment, gather_cuts)) =
            split_router_and_gather_segments(&program, &shapes_of(&program), None, router, gather)
                .expect("router and gather segments are representable");
        assert!(!router_segment.is_empty());
        assert!(!gather_segment.is_empty());

        let router_segment_root = NodeId((router_segment.len() - 1) as u32);
        let segmented_router = cpu::evaluate_named(
            &router_segment,
            &[],
            &[("activation", &[2.0_f32, 3.0])],
            &[router_segment_root],
        )
        .expect("router segment executes independently");
        let (segmented_router_values, _) = segmented_router
            .get(router_segment_root)
            .expect("router segment returns its boundary value");
        assert!(router_cuts.is_empty());
        assert_eq!(gather_cuts, vec![(router, String::from("router"))]);
        let gather_segment_root = NodeId((gather_segment.len() - 1) as u32);
        let segmented_gather = cpu::evaluate_named(
            &gather_segment,
            &[],
            &[
                ("router", segmented_router_values),
                ("scale", &[5.0_f32, 7.0]),
            ],
            &[gather_segment_root],
        )
        .expect("gather segment executes from the current router handoff");
        assert_eq!(segmented_gather.root(), &[20.0, 42.0]);

        let activation_data = [2.0_f32, 3.0];
        let routed = cpu::evaluate(
            boundary.router_program(),
            &[],
            &[&activation_data],
            &[boundary.router_output()],
        )
        .expect("router prepass evaluates");
        let (router_data, _) = routed
            .get(boundary.router_output())
            .expect("router activation is returned");
        let router_shape = [2_usize];
        let handoff = boundary
            .activation_handoff(router_data, &router_shape)
            .expect("router output crosses the boundary");
        assert_eq!(handoff.shape(), &router_shape);
        let cut_bindings = boundary
            .cut_bindings(&routed)
            .expect("producer result supplies every named cut");
        assert_eq!(cut_bindings.len(), 1);
        assert_eq!(cut_bindings[0].0, "router");
        let gathered = cpu::evaluate_named(
            boundary.gather_program(),
            &[],
            &[
                (handoff.name(), handoff.values()),
                ("scale", &[5.0_f32, 7.0]),
            ],
            &[boundary.gather_output()],
        )
        .expect("gather evaluates from the handed-off activation");
        assert_eq!(gathered.root(), &[20.0, 42.0]);
    }

    #[test]
    fn first_router_segment_is_the_graph_prefix() {
        let identity = IndexMap::Affine(map::projection(1, &[0]));
        let mut program = Vec::new();
        let activation = append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: vec![Extent::Static(2)],
                name: Some("activation".into()),
            },
        );
        let router = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Add,
                operands: vec![
                    (activation, identity.clone()),
                    (activation, identity.clone()),
                ],
                name: Some("router".into()),
            },
        );
        let gather = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Multiply,
                operands: vec![(router, identity.clone()), (activation, identity)],
                name: Some("gather".into()),
            },
        );

        let prefix = split_mapped_layer_segment(&program, &shapes_of(&program), None, router)
            .expect("the graph prefix reaches the first router");
        let (first_router, _) = split_mapped_router_and_gather_segments(
            &program,
            &shapes_of(&program),
            None,
            router,
            gather,
        )
        .expect("the first routed layer has executable segments");

        assert_eq!(
            first_router, prefix,
            "executing a separate prefix would repeat the first router segment"
        );
    }

    #[test]
    fn fused_gather_next_router_keeps_both_layer_boundaries() {
        let identity = IndexMap::Affine(map::projection(1, &[0]));
        let mut program = Vec::new();
        let activation = append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: vec![Extent::Static(2)],
                name: Some("activation".into()),
            },
        );
        let router = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Add,
                operands: vec![
                    (activation, identity.clone()),
                    (activation, identity.clone()),
                ],
                name: Some("router0".into()),
            },
        );
        let block_output = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Multiply,
                operands: vec![(router, identity.clone()), (activation, identity.clone())],
                name: Some("block0".into()),
            },
        );
        let _dead_future_expert = append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: vec![Extent::Static(2)],
                name: Some("blk.1.ffn_gate_exps.weight".into()),
            },
        );
        let next_router = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Add,
                operands: vec![(block_output, identity.clone()), (activation, identity)],
                name: Some("router1".into()),
            },
        );

        let fused = split_gather_and_next_router_segment(
            &program,
            &shapes_of(&program),
            router,
            block_output,
            next_router,
        )
        .expect("the boundary segment contains gather and next router");
        assert!(fused.2.contains_key(&block_output));
        assert!(fused.2.contains_key(&next_router));
        assert!(
            !fused
                .0
                .iter()
                .any(|operation| operation.name() == Some("blk.1.ffn_gate_exps.weight"))
        );
    }
}
