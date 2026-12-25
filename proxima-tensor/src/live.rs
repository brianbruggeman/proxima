//! Exact liveness for a tensor program: which nodes retire at which position.
//!
//! [`annotate`] runs one backward scan over the whole program and returns,
//! per expression, the set of node ids whose *last* use is that expression —
//! after that position nothing in the program reads them again. A node
//! nothing ever references retires at its own position (dead code). A
//! requested output never retires.
//!
//! This is computed where the whole program is in hand — the batch driver,
//! locally, in this crate; a remote producer, before the wire, later, for a
//! partitioned program. [`bind::BoundOpBuilder`](crate::bind::BoundOpBuilder) and
//! [`cpu::evaluate_with_binder`](crate::cpu::evaluate_with_binder) are consumers of the result: they
//! obey the kill flag a retire set carries and never guess whether a value is
//! still needed. A different retention policy is a different upstream
//! annotator producing a different `Vec<Vec<NodeId>>` — this crate ships
//! exactly one, the exact one.

use alloc::collections::BTreeSet;
use alloc::vec;
use alloc::vec::Vec;

use crate::map::IndexMap;
use crate::op::{NodeId, Op};

/// One retire set per program position: `result[p]` is every node whose last
/// use is `program[p]`.
#[must_use]
pub fn annotate(program: &[Op], outputs: &[NodeId]) -> Vec<Vec<NodeId>> {
    // Dead expressions retire at their own position until a reader overrides it.
    let mut last_use: Vec<usize> = (0..program.len()).collect();

    for (position, expr) in program.iter().enumerate() {
        for used in uses(expr) {
            last_use[used.0 as usize] = position;
        }
    }

    // A requested output outlives every position, including its last reader.
    for output in outputs {
        if let Some(position) = last_use.get_mut(output.0 as usize) {
            *position = program.len();
        }
    }
    let mut retires: Vec<Vec<NodeId>> = vec![Vec::new(); program.len()];
    for (index, retire_at) in last_use.into_iter().enumerate() {
        if let Some(retiring) = retires.get_mut(retire_at) {
            retiring.push(NodeId(index as u32));
        }
    }
    retires
}

/// Every node reachable from `outputs` through `uses` — operands, gather
/// indices, and a data-dependent reduce `out_map`'s own indices. This is
/// `bind::bind_plain_with_fusion`'s reachability pass: a
/// program built once and bound for several output sets (ROW 541,
/// `docs/discipline.md` — a prefill tap a decode-only `outputs` never
/// requests) only ever binds the ops this set names, never the whole
/// program. Backward-only references (this module's own doc, and
/// [`crate::op`]'s) are what make a plain worklist sufficient here — no
/// node visits twice, and nothing later in `program` can ever point back
/// into a node this walk has already resolved.
#[must_use]
pub fn reachable(program: &[Op], outputs: &[NodeId]) -> BTreeSet<NodeId> {
    let mut visited: BTreeSet<NodeId> = BTreeSet::new();
    let mut pending: Vec<NodeId> = outputs.to_vec();
    while let Some(node) = pending.pop() {
        if !visited.insert(node) {
            continue;
        }
        if let Some(expr) = program.get(node.0 as usize) {
            pending.extend(uses(expr));
        }
    }
    visited
}

/// Binding visits every program position. Keep membership in node order,
/// marking on enqueue so overlapping roots never expand a shared input twice.
pub(crate) fn reachable_mask(program: &[Op], outputs: &[NodeId]) -> Vec<bool> {
    let mut marked = vec![false; program.len()];
    let mut pending = Vec::with_capacity(outputs.len());
    let mut visit = |pending: &mut Vec<usize>, node: NodeId| {
        let index = node.0 as usize;
        if let Some(seen) = marked.get_mut(index)
            && !core::mem::replace(seen, true)
        {
            pending.push(index);
        }
    };
    for &output in outputs {
        visit(&mut pending, output);
    }
    while let Some(index) = pending.pop() {
        for source in uses(&program[index]) {
            visit(&mut pending, source);
        }
    }
    marked
}

/// Unlike operand-only dependencies, include computed input and output indices.
pub(crate) fn uses(expr: &Op) -> impl Iterator<Item = NodeId> + '_ {
    fn index(map: &IndexMap) -> Option<NodeId> {
        match map {
            IndexMap::Computed { indices, .. } => Some(*indices),
            IndexMap::Affine(_) => None,
        }
    }
    let (operands, reduction) = match expr {
        Op::Elementwise { operands, .. } => (operands.as_slice(), None),
        Op::Reduce(reduce) => (&[][..], Some(reduce)),
        Op::Input { .. } | Op::Iota { .. } | Op::Constant { .. } => (&[][..], None),
    };
    operands
        .iter()
        .flat_map(|(node, map)| core::iter::once(*node).chain(index(map)))
        .chain(reduction.into_iter().flat_map(|reduce| {
            core::iter::once(reduce.operand)
                .chain(index(&reduce.in_map))
                .chain(index(&reduce.out_map))
        }))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use crate::map;
    use crate::op::{Extent, Keep, Reduce, ReduceInit, ScalarOp, append};
    use proxima_numeric::DType;

    fn leaf(program: &mut Vec<Op>) -> NodeId {
        append(
            program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: alloc::vec![Extent::Static(4)],
                name: None,
            },
        )
    }

    #[test]
    fn rewritten_graph_tracks_both_index_maps_and_overlapping_roots() {
        let mut program = Vec::new();
        let root = leaf(&mut program);
        let source = leaf(&mut program);
        let gather = leaf(&mut program);
        let scatter = leaf(&mut program);
        let dead = leaf(&mut program);
        let computed = |indices| IndexMap::Computed {
            indices,
            index_map: map::projection(1, &[0]),
            base: map::projection(1, &[0]),
            gathered_dim: 0,
        };
        program[root.0 as usize] = Op::Reduce(Reduce {
            dtype: program[source.0 as usize].dtype(),
            body: ScalarOp::Add,
            init: ReduceInit::Zero,
            operand: source,
            in_map: computed(gather),
            out_map: computed(scatter),
            keep: Keep::Reduce,
            name: None,
        });
        let roots = [root, source, root];
        assert!(uses(&program[0]).eq([source, gather, scatter]));
        assert_eq!(
            reachable_mask(&program, &roots),
            [true, true, true, true, false]
        );
        let retired = annotate(&program, &roots);
        assert_eq!(retired[0], [gather, scatter]);
        assert_eq!(retired[dead.0 as usize], [dead]);
        assert!(reachable_mask(&program, &[]).iter().all(|live| !live));
    }

    #[test]
    fn a_single_use_operand_retires_at_its_consumer() {
        let mut program = Vec::new();
        let source = leaf(&mut program);
        let map = IndexMap::Affine(map::projection(1, &[0]));
        let consumer = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Negate,
                operands: alloc::vec![(source, map)],
                name: None,
            },
        );

        let retires = annotate(&program, &[]);
        assert!(retires[consumer.0 as usize].contains(&source));
    }

    #[test]
    fn a_requested_output_never_retires() {
        let mut program = Vec::new();
        let source = leaf(&mut program);
        let map = IndexMap::Affine(map::projection(1, &[0]));
        let consumer = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Negate,
                operands: alloc::vec![(source, map)],
                name: None,
            },
        );

        let retires = annotate(&program, &[source]);
        assert!(retires.into_iter().flatten().all(|node| node != source));
        let _ = consumer;
    }

    #[test]
    fn dead_code_retires_at_its_own_position() {
        let mut program = Vec::new();
        let never_used = leaf(&mut program);

        let retires = annotate(&program, &[]);
        assert_eq!(retires[never_used.0 as usize], alloc::vec![never_used]);
    }

    #[test]
    fn a_reduce_operand_retires_at_the_reduce() {
        let mut program = Vec::new();
        let source = leaf(&mut program);
        let in_map = IndexMap::Affine(map::projection(1, &[0]));
        let out_map = IndexMap::Affine(map::projection(1, &[]));
        let reduced = append(
            &mut program,
            Op::Reduce(Reduce {
                dtype: DType::FLOAT32,
                body: ScalarOp::Add,
                init: ReduceInit::Zero,
                operand: source,
                in_map,
                out_map,
                keep: Keep::Reduce,
                name: None,
            }),
        );

        let retires = annotate(&program, &[]);
        assert!(retires[reduced.0 as usize].contains(&source));
    }

    #[test]
    fn a_multiply_used_operand_retires_at_its_last_use_not_its_first() {
        let mut program = Vec::new();
        let shared = leaf(&mut program);
        let map = IndexMap::Affine(map::projection(1, &[0]));
        let first = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Negate,
                operands: alloc::vec![(shared, map.clone())],
                name: None,
            },
        );
        let second = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Negate,
                operands: alloc::vec![(shared, map)],
                name: None,
            },
        );

        let retires = annotate(&program, &[]);
        assert!(!retires[first.0 as usize].contains(&shared));
        assert!(retires[second.0 as usize].contains(&shared));
    }
}
