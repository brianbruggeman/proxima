use alloc::collections::BTreeMap;
use alloc::vec::Vec;

use proxima_numeric::DType;
pub use proxima_numeric::codec::Codec;
use proxima_numeric::{NumericPolicy, NumericRewrite, admit};
use proxima_tensor::Op;
use proxima_tensor::{
    BoundOp, BoundOpKind, Executes, Keep, NodeId, ReduceLimits, ScalarOp, gathered_operand_count,
};

/// What buffer index `n` in `Kernel::bindings` is for, in dispatch order:
/// index `0..operands.len()` are inputs, then one `Indices` buffer per
/// gathered operand (in operand order), then the output, then the uniforms
/// blob (extents/strides/bases for this dispatch — see the module doc), then
/// — only when the op gathers — the fault buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Binding {
    Input(NodeId),
    /// Codec-specific payload bytes for a mixed expert source. The matching
    /// [`Self::ExpertDescriptors`] binding selects the byte span and decoder
    /// for each routed expert index.
    ExpertPayloads(NodeId),
    /// Per-expert codec and byte-span records for a mixed expert source.
    /// Kept separate from [`Self::ExpertPayloads`] so the payloads remain
    /// borrowed mapped ranges rather than one concatenated staging
    /// allocation.
    ExpertDescriptors(NodeId),
    /// The `indices` buffer a gathered operand fetches from.
    Indices(NodeId),
    Output(NodeId),
    Uniforms,
    /// Present only when `gather_count` is nonzero: a `gather_count`-long
    /// zero-initialized `atomic_uint` array. The kernel `atomic_fetch_max`s
    /// an out-of-range fetched index (plus one, so zero means "no fault")
    /// into its gathered operand's slot; the driver reads this back after
    /// dispatch and turns a nonzero slot into the same
    /// `TensorError::GatherIndexOutOfRange` `cpu::evaluate` would report —
    /// see `push_gather_fetch`'s doc for how the check is emitted.
    Fault,
    /// `CachedAttention`'s cross-threadgroup key-split scratch — present
    /// only when `cached_attention_merge_needed` admits
    /// `NumericRewrite::ContextSplitMerge`. The split kernel WRITES it
    /// (this binding replaces `Binding::Output` in that kernel's own
    /// `bindings` list, since the split no longer writes the op's real
    /// output directly); the merge kernel READS it. Not `NodeId`-keyed —
    /// unlike every other binding, this buffer has no program node of its
    /// own, so the identity a hazard tracker needs comes from
    /// `crate::metal`'s own scratch-buffer pointer, resolved outside
    /// `device_buffers` (see that crate's `BufferArena` scratch slot).
    Scratch,
}

pub fn is_cooperative_reduce_op(op: ScalarOp) -> bool {
    matches!(
        op,
        ScalarOp::Add | ScalarOp::Multiply | ScalarOp::Maximum | ScalarOp::Minimum
    )
}

pub fn reduction_dims(resolved: &BoundOp, output_axes: &[u16]) -> Vec<u16> {
    (0..resolved.extents.len() as u16)
        .filter(|dim| !output_axes.contains(dim))
        .collect()
}

const INLINE_REDUCTION_RANK: usize = 16;

/// [`reduction_dims`] without the heap allocation, for the per-dispatch
/// shape and cache-key paths that run once per encoded op: the axes live in
/// a stack array for any rank up to [`INLINE_REDUCTION_RANK`].
pub fn with_reduction_dims<Output>(
    resolved: &BoundOp,
    output_axes: &[u16],
    visit: impl FnOnce(&[u16]) -> Output,
) -> Output {
    let rank = resolved.extents.len();
    if rank > INLINE_REDUCTION_RANK {
        return visit(&reduction_dims(resolved, output_axes));
    }
    let mut axes = [0u16; INLINE_REDUCTION_RANK];
    let mut count = 0;
    for dim in (0..rank as u16).filter(|dim| !output_axes.contains(dim)) {
        axes[count] = dim;
        count += 1;
    }
    visit(&axes[..count])
}

pub fn gather_count(resolved: &BoundOp) -> usize {
    gathered_operand_count(resolved)
}

/// For each operand, `Some(slot)` if it gathers: `slot` is its position
/// among only the gathered operands, matching the order [`dispatch_bindings`]
/// appends `Indices` buffers and the order the `Uniforms` gather arrays are
/// packed in.
pub fn gather_slots(resolved: &BoundOp) -> Vec<Option<usize>> {
    let mut next = 0usize;
    resolved
        .operands()
        .iter()
        .map(|(_, _, gather, _)| {
            gather.as_ref().map(|_| {
                let slot = next;
                next += 1;
                slot
            })
        })
        .collect()
}

/// A route selected by the token axis has zero stride in contracted
/// dimensions, so one fetched expert index can be shared by all lanes. Any
/// nonzero stride would select different experts during the reduction and is
/// therefore kept on the serial path.
pub fn gather_is_reduction_invariant(resolved: &BoundOp, output_axes: &[u16]) -> bool {
    with_reduction_dims(resolved, output_axes, |reduce_dims| {
        resolved.operands().iter().all(|(_, _, lookup, _)| {
            lookup.as_ref().is_none_or(|lookup| {
                reduce_dims
                    .iter()
                    .all(|&dim| lookup.index_layout.stride(dim) == 0)
            })
        })
    })
}

/// The fold fields `lower` reads, shared by `Reduce` and `RoundBatchedReduce` (a batched reduce
/// is scheduled as its per-round fold: its extents and axes are round 0's own).
fn fold_fields(resolved: &BoundOp) -> Option<(Keep, ScalarOp, &[u16])> {
    match &resolved.kind {
        BoundOpKind::Reduce {
            keep,
            reduce_op,
            output_axes,
            ..
        }
        | BoundOpKind::RoundBatchedReduce {
            keep,
            reduce_op,
            output_axes,
            ..
        } => Some((*keep, *reduce_op, output_axes)),
        _ => None,
    }
}

/// Whether `resolved` is a `Keep::Reduce` fold (a `Reduce`, or a `RoundBatchedReduce` read as its
/// per-round fold) whose op is associative and commutative and whose gathered operands are
/// invariant over the reduction: the shape a cooperative lane fold may take.
pub(crate) fn reduce_shape_is_cooperative(resolved: &BoundOp) -> bool {
    match fold_fields(resolved) {
        Some((Keep::Reduce, reduce_op, output_axes)) => {
            is_cooperative_reduce_op(reduce_op)
                && gather_is_reduction_invariant(resolved, output_axes)
        }
        _ => false,
    }
}

/// Picks each op's reduce schedule (serial or tree) from its shape, `policy` and the device's `executes`; runs once after bind, on every backend.
///
/// Writes the reduce schedule onto every op in `ops`:[`BoundOp::reduce_admits_tree`] from the
/// shape and the device's fold-length limits, [`BoundOp::reduce_folds_as_tree`] from that plus
/// `policy` and the device's tree width. A `RoundBatchedReduce` is scheduled as its per-round fold
/// (round 0's extents and axes), so a backend that renders it as round 0's `Reduce` copies the
/// two fields. Pure in its inputs and idempotent; run it after the last
/// rewrite of `ops`' extents, or the stored decision goes stale.
pub fn lower(ops: &mut [BoundOp], policy: NumericPolicy, executes: &Executes) {
    let limits = executes.reduce;
    let granted = admit(policy, NumericRewrite::TreeReduce).is_ok();
    for op in ops {
        let admits = reduce_shape_is_cooperative(op) && fold_length_admits(op, limits.as_ref());
        op.reduce_admits_tree = admits;
        op.reduce_folds_as_tree = admits && granted && tree_width_admits(limits.as_ref());
    }
}

fn tree_width_admits(limits: Option<&ReduceLimits>) -> bool {
    limits.is_none_or(|limits| limits.tree_width.is_some() && !limits.serial_only)
}

fn fold_length_admits(resolved: &BoundOp, limits: Option<&ReduceLimits>) -> bool {
    let (Some(limits), Some((_, _, output_axes))) = (limits, fold_fields(resolved)) else {
        return true;
    };
    let length = with_reduction_dims(resolved, output_axes, |dims| {
        dims.iter()
            .map(|&dim| resolved.extents[dim as usize])
            .product::<u64>()
    });
    let outputs: u64 = output_axes
        .iter()
        .map(|&dim| resolved.extents[dim as usize])
        .product();
    let short = limits.serial_min_outputs != 0
        && length < limits.serial_below_len
        && outputs >= limits.serial_min_outputs;
    length >= limits.min_fold_len && !short
}

/// The buffer list every backend binds: reads (including fused epilogue
/// operands), one `Indices` buffer per gathered operand, the output, the
/// uniforms blob, and the fault buffer when the op gathers.
pub fn dispatch_bindings(resolved: &BoundOp) -> Vec<Binding> {
    let mut bindings: Vec<Binding> = resolved
        .all_read_sources()
        .map(|(node, _, _, _)| Binding::Input(*node))
        .collect();
    for (_, _, gather, _) in resolved.operands() {
        if let Some(gather_access) = gather {
            bindings.push(Binding::Indices(gather_access.indices));
        }
    }
    bindings.push(Binding::Output(resolved.node));
    bindings.push(Binding::Uniforms);
    if gather_count(resolved) > 0 {
        bindings.push(Binding::Fault);
    }
    bindings
}

/// The dtype each plain operand's buffer holds, keyed by the node that wrote it: the one table
/// every emitter reads to convert an elementwise operand whose dtype differs from the op's own.
/// An absent node reads in the op's own dtype ([`operand_dtype`]). Build it with
/// [`operand_dtypes`]; the backend supplies only how it names a node's dtype.
pub type OperandDtypes = BTreeMap<NodeId, DType>;

/// The table for `resolved`: every operand whose fourth slot carries no format (an operand with a
/// format is read through it, [`BoundOp::operand_formats`]), mapped to `dtype_of(node)` when that names one. Backend-neutral; Metal, CUDA and
/// WGSL differ only in the closure they pass.
pub fn operand_dtypes(
    resolved: &[BoundOp],
    mut dtype_of: impl FnMut(NodeId) -> Option<DType>,
) -> OperandDtypes {
    resolved
        .iter()
        .flat_map(|bound| bound.operands().iter())
        .filter(|(_, _, _, format)| format.is_none())
        .map(|(node, _, _, _)| *node)
        .filter_map(|node| dtype_of(node).map(|dtype| (node, dtype)))
        .collect()
}

/// The dtype `node` is read in, or `fallback` for a node `table` never recorded.
#[must_use]
pub fn operand_dtype(table: &OperandDtypes, node: NodeId, fallback: DType) -> DType {
    table.get(&node).copied().unwrap_or(fallback)
}

/// Read host leaves from the program, but consume the actual dtype of every bound producer.
pub(crate) fn bound_operand_dtypes(program: &[Op], resolved: &[BoundOp]) -> OperandDtypes {
    let mut dtypes = operand_dtypes(resolved, |node| program.get(node.0 as usize).map(Op::dtype));
    let formatted = |node: NodeId| {
        resolved
            .iter()
            .flat_map(|bound| bound.operands().iter())
            .any(|(operand, _, _, format)| *operand == node && format.is_some())
    };
    for bound in resolved {
        if let Some(dtype) = dtypes.get_mut(&bound.node) {
            *dtype = bound.dtype;
        } else if bound.node.0 as usize >= program.len() && !formatted(bound.node) {
            // a bind rewrite may introduce a producer with no source-program node
            dtypes.insert(bound.node, bound.dtype);
        }
    }
    dtypes
}

/// The producer table on a refreshed CUDA bind, where only a replacement ops slice is held.
#[cfg(feature = "cuda")]
pub fn program_operand_dtypes(
    program: &[Op],
    resolved: &[BoundOp],
    numeric_policy: NumericPolicy,
    executes: &Executes,
) -> OperandDtypes {
    let policy = crate::bind_plan::binding_policy(numeric_policy, executes);
    let program = proxima_tensor::bind::narrow_accumulations(program, policy);
    bound_operand_dtypes(&program, resolved)
}

#[cfg(test)]
mod tests {
    use proxima_numeric::{NumericPolicy, NumericRewrite, admit};

    fn policy_from_bits(bits: u8) -> NumericPolicy {
        NumericPolicy::bit_exact()
            .with_contraction(bits & 0b0000_0001 != 0)
            .with_reassociation(bits & 0b0000_0010 != 0)
            .with_nan_assumptions(bits & 0b0000_0100 != 0)
            .with_signed_zero(bits & 0b0000_1000 != 0)
            .with_approx_functions(bits & 0b0001_0000 != 0)
            .with_epilogue_sources(bits & 0b0010_0000 != 0)
            .with_activation_quantization(bits & 0b0100_0000 != 0)
            .with_input_rounding(bits & 0b1000_0000 != 0)
    }

    #[test]
    fn reassociating_rewrites_are_admitted_exactly_when_reassociation_is_granted() {
        let rewrites = [
            NumericRewrite::TreeReduce,
            NumericRewrite::ContextChunkMerge,
            NumericRewrite::ContextSplitMerge,
        ];
        for bits in 0..=u8::MAX {
            let policy = policy_from_bits(bits);
            for rewrite in rewrites {
                assert_eq!(
                    admit(policy, rewrite).is_ok(),
                    policy.reassociation,
                    "{rewrite:?} under {policy:?}"
                );
            }
        }
    }

    #[test]
    fn cuda_build_policies_agree_between_admit_and_the_reassociation_flag() {
        let policies = [
            NumericPolicy::default(),
            NumericPolicy::bit_exact(),
            NumericPolicy::bit_exact().with_activation_quantization(true),
            NumericPolicy::llama_relaxed(),
            NumericPolicy::llama_relaxed().with_activation_quantization(true),
            NumericPolicy::fast(),
        ];
        for policy in policies {
            assert_eq!(
                admit(policy, NumericRewrite::TreeReduce).is_ok(),
                policy.reassociation,
                "{policy:?}"
            );
        }
    }

    mod reduce_schedule {
        use proxima_numeric::{NumericPolicy, NumericRewrite, admit};
        use proxima_tensor::{BoundOp, BoundOpKind, Executes, NodeId, ReduceLimits, ScalarOp};

        use crate::lowering::{lower, reduce_shape_is_cooperative};
        use crate::msl::tests::{
            elementwise_tanh_op, matmul_op_with_reduce, rowwise_sum_op, selection_folded_matmul_op,
            single_axis_sum_op,
        };

        fn metal_facts() -> Executes {
            Executes::BASE.with_reduce(ReduceLimits {
                tree_width: Some(32),
                min_fold_len: 2,
                serial_below_len: 32,
                serial_min_outputs: 65_536,
                serial_only: false,
            })
        }

        struct Case {
            name: &'static str,
            op: BoundOp,
            admits_tree: bool,
            folds_under_relaxed: bool,
        }

        fn case(name: &'static str, op: BoundOp, admits_tree: bool, folds: bool) -> Case {
            Case {
                name,
                op,
                admits_tree,
                folds_under_relaxed: folds,
            }
        }

        fn round_batched(reduce: BoundOp) -> BoundOp {
            let BoundOpKind::Reduce {
                element_body,
                reduce_op,
                init,
                keep,
                operands,
                output_axes,
                out_layout,
                out_scatter,
                epilogue_body,
                epilogue_operands,
                epilogue_broadcast_axes,
                ..
            } = reduce.kind
            else {
                unreachable!("the fixture is a reduce")
            };
            BoundOp {
                kind: BoundOpKind::RoundBatchedReduce {
                    element_body,
                    reduce_op,
                    init,
                    keep,
                    operands,
                    output_axes,
                    out_layout,
                    out_scatter,
                    epilogue_body,
                    epilogue_operands,
                    epilogue_broadcast_axes,
                    round_count: 2,
                    round_routes: vec![NodeId(0), NodeId(0)],
                    round_outputs: vec![NodeId(1), NodeId(1)],
                },
                ..reduce
            }
        }

        fn round_batched_sources() -> Vec<Case> {
            vec![
                case(
                    "round_batched_long_sum",
                    single_axis_sum_op(4096),
                    true,
                    true,
                ),
                case(
                    "round_batched_short_fold_many_outputs_prefers_serial",
                    rowwise_sum_op(1_024_000, 8),
                    false,
                    false,
                ),
                case(
                    "round_batched_gathered_route_moves_along_reduction",
                    selection_folded_matmul_op(512, 8, 32, 128, 256),
                    false,
                    false,
                ),
                case(
                    "round_batched_subtract_is_not_associative",
                    matmul_op_with_reduce(4, 8, 3, ScalarOp::Subtract),
                    false,
                    false,
                ),
            ]
        }

        fn representative_ops() -> Vec<Case> {
            let batched = round_batched_sources().into_iter().map(|source| Case {
                op: round_batched(source.op),
                ..source
            });
            let mut cases = unbatched_ops();
            cases.extend(batched);
            cases
        }

        #[test]
        fn a_round_batched_reduce_lowers_to_the_fields_of_its_unbatched_fold() {
            let mut checked = 0;
            for source in round_batched_sources() {
                let batched = round_batched(source.op.clone());
                for policy in [NumericPolicy::default(), NumericPolicy::llama_relaxed()] {
                    for executes in [metal_facts(), Executes::BASE] {
                        let plain = lowered(source.op.clone(), policy, &executes);
                        let rolled = lowered(batched.clone(), policy, &executes);
                        assert_eq!(
                            (rolled.reduce_admits_tree, rolled.reduce_folds_as_tree),
                            (plain.reduce_admits_tree, plain.reduce_folds_as_tree),
                            "{} under {policy:?}",
                            source.name
                        );
                        checked += 1;
                    }
                }
            }
            assert_eq!(checked, 16);
        }

        fn unbatched_ops() -> Vec<Case> {
            vec![
                case("long_sum", single_axis_sum_op(4096), true, true),
                case(
                    "unit_axis_sum_below_min_fold_len",
                    single_axis_sum_op(1),
                    false,
                    false,
                ),
                case(
                    "short_fold_many_outputs_prefers_serial",
                    rowwise_sum_op(1_024_000, 8),
                    false,
                    false,
                ),
                case(
                    "short_fold_few_outputs_stays_tree",
                    rowwise_sum_op(1024, 8),
                    true,
                    true,
                ),
                case(
                    "output_threshold_edge_prefers_serial",
                    rowwise_sum_op(65_536, 8),
                    false,
                    false,
                ),
                case(
                    "long_fold_many_outputs_stays_tree",
                    rowwise_sum_op(1_024_000, 64),
                    true,
                    true,
                ),
                case(
                    "max",
                    matmul_op_with_reduce(4, 256, 5, ScalarOp::Maximum),
                    true,
                    true,
                ),
                case(
                    "subtract_is_not_associative",
                    matmul_op_with_reduce(4, 8, 3, ScalarOp::Subtract),
                    false,
                    false,
                ),
                case(
                    "gathered_route_moves_along_reduction",
                    selection_folded_matmul_op(512, 8, 32, 128, 256),
                    false,
                    false,
                ),
                case(
                    "elementwise_has_no_reduce",
                    elementwise_tanh_op(8),
                    false,
                    false,
                ),
            ]
        }

        fn lowered(mut op: BoundOp, policy: NumericPolicy, executes: &Executes) -> BoundOp {
            lower(std::slice::from_mut(&mut op), policy, executes);
            op
        }

        #[test]
        fn lower_is_idempotent() {
            for case in representative_ops() {
                for policy in [NumericPolicy::default(), NumericPolicy::llama_relaxed()] {
                    let once = lowered(case.op.clone(), policy, &metal_facts());
                    let twice = lowered(once.clone(), policy, &metal_facts());
                    assert_eq!(once, twice, "{} under {policy:?}", case.name);
                }
            }
        }

        #[test]
        fn lower_with_metal_facts_matches_the_expected_schedule_truth_table() {
            for case in representative_ops() {
                let relaxed = lowered(
                    case.op.clone(),
                    NumericPolicy::llama_relaxed(),
                    &metal_facts(),
                );
                assert_eq!(
                    relaxed.reduce_admits_tree, case.admits_tree,
                    "{} admits",
                    case.name
                );
                assert_eq!(
                    relaxed.reduce_folds_as_tree, case.folds_under_relaxed,
                    "{} folds under relaxed",
                    case.name
                );
                let exact = lowered(case.op.clone(), NumericPolicy::default(), &metal_facts());
                assert_eq!(
                    exact.reduce_admits_tree, case.admits_tree,
                    "{} admits",
                    case.name
                );
                assert!(
                    !exact.reduce_folds_as_tree,
                    "{} folds under bit-exact",
                    case.name
                );
            }
        }

        #[test]
        fn lower_without_reduce_limits_matches_the_shared_cuda_predicates() {
            for case in representative_ops() {
                for policy in [NumericPolicy::default(), NumericPolicy::llama_relaxed()] {
                    let bound = lowered(case.op.clone(), policy, &Executes::BASE);
                    assert_eq!(
                        bound.reduce_admits_tree,
                        reduce_shape_is_cooperative(&case.op),
                        "{}",
                        case.name
                    );
                    assert_eq!(
                        bound.reduce_folds_as_tree,
                        reduce_shape_is_cooperative(&case.op)
                            && admit(policy, NumericRewrite::TreeReduce).is_ok(),
                        "{} under {policy:?}",
                        case.name
                    );
                }
            }
        }

        #[test]
        fn lower_keeps_every_fold_serial_under_a_bit_exact_policy() {
            for case in representative_ops() {
                for executes in [metal_facts(), Executes::BASE] {
                    let bound = lowered(case.op.clone(), NumericPolicy::bit_exact(), &executes);
                    assert!(!bound.reduce_folds_as_tree, "{}", case.name);
                }
            }
        }

        #[test]
        fn lower_keeps_a_fold_serial_when_the_device_has_no_tree_width_or_forces_serial() {
            let op = single_axis_sum_op(4096);
            let relaxed = NumericPolicy::llama_relaxed();
            let base = metal_facts();
            let limits = base.reduce.expect("metal facts carry reduce limits");
            let no_width = base.with_reduce(ReduceLimits {
                tree_width: None,
                ..limits
            });
            let forced = base.with_reduce(ReduceLimits {
                serial_only: true,
                ..limits
            });
            for executes in [no_width, forced] {
                let bound = lowered(op.clone(), relaxed, &executes);
                assert!(bound.reduce_admits_tree);
                assert!(!bound.reduce_folds_as_tree);
            }
        }
    }
}
