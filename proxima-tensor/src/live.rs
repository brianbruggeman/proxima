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
    let outputs: BTreeSet<NodeId> = outputs.iter().copied().collect();
    let mut last_use: Vec<Option<usize>> = vec![None; program.len()];

    for (position, expr) in program.iter().enumerate() {
        for used in uses(expr) {
            last_use[used.0 as usize] = Some(position);
        }
    }

    let mut retires: Vec<Vec<NodeId>> = vec![Vec::new(); program.len()];
    for (index, use_position) in last_use.into_iter().enumerate() {
        let node = NodeId(index as u32);
        if outputs.contains(&node) {
            continue;
        }
        let retire_at = use_position.unwrap_or(index);
        retires[retire_at].push(node);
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

pub(crate) fn uses(expr: &Op) -> Vec<NodeId> {
    match expr {
        Op::Input { .. } | Op::Iota { .. } | Op::Constant { .. } => Vec::new(),
        Op::Elementwise { operands, .. } => operands
            .iter()
            .flat_map(|(node, map)| map_uses(*node, map))
            .collect(),
        Op::Reduce(reduce) => {
            let mut used = map_uses(reduce.operand, &reduce.in_map);
            if let IndexMap::Computed { indices, .. } = &reduce.out_map {
                used.push(*indices);
            }
            used
        }
    }
}

fn map_uses(operand: NodeId, map: &IndexMap) -> Vec<NodeId> {
    let mut used = vec![operand];
    if let IndexMap::Computed { indices, .. } = map {
        used.push(*indices);
    }
    used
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
