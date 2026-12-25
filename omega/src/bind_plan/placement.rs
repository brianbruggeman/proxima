//! Order placed writes before readers of the same storage.
use super::{BoundOp, NodeId, Vec};

/// Move each output immediately after its latest dispatched dependency.
/// A leaf-only output stays put because it can read an aliased earlier write.
/// The input must be in topological order with one dispatch per producer.
pub fn promote_output_placed_nodes(resolved: &mut [BoundOp], outputs: &[NodeId]) {
    promote(
        resolved,
        |op| outputs.contains(&op.node),
        |op, producer| {
            // Fused epilogues and gather indices are materialized reads too.
            op.all_read_sources().any(|(source, _, gather, _)| {
                *source == producer.node
                    || gather
                        .as_ref()
                        .is_some_and(|lookup| lookup.indices == producer.node)
            })
        },
    );
}

fn promote<T>(ops: &mut [T], selected: impl Fn(&T) -> bool, reads: impl Fn(&T, &T) -> bool) {
    // Moving an output earlier only permutes the prefix. The unvisited
    // suffix stays in original order, including the next candidate.
    let mut order = Vec::<usize>::new();
    for (current, op) in ops.iter().enumerate() {
        if !selected(op) {
            continue;
        }
        let latest = if order.is_empty() {
            ops[..current].iter().rposition(|prior| reads(op, prior))
        } else {
            order[..current]
                .iter()
                .rposition(|&index| reads(op, &ops[index]))
        };
        let Some(target) = latest.map(|index| index + 1) else {
            continue;
        };
        if target < current {
            // Only allocate on the first move. Keep large bound ops stationary.
            if order.is_empty() {
                order.extend(0..ops.len());
            }
            order[target..=current].rotate_right(1);
        }
    }
    // Each slot points to the original op it needs. Close one cycle at
    // a time, marking visited slots as identity without a second bitmap.
    for start in 0..order.len() {
        let mut slot = start;
        while order[slot] != start {
            let source = order[slot];
            ops.swap(slot, source);
            order[slot] = slot;
            slot = source;
        }
        order[slot] = slot;
    }
}

#[test]
fn promotion_matches_sequential_moves_for_every_five_node_dag_and_output_set() {
    const N: usize = 5;
    const EDGES: usize = N * (N - 1) / 2;
    for edges in 0..1usize << EDGES {
        let reads = |&op: &usize, &prior: &usize| {
            prior < op && edges & (1 << (op * (op - 1) / 2 + prior)) != 0
        };
        for outputs in 0..1usize << N {
            let selected = |&op: &usize| outputs & (1 << op) != 0;
            let original = core::array::from_fn::<_, N, _>(|i| i);
            let mut expected = original;
            for op in original.iter().filter(|op| selected(op)) {
                let current = expected.iter().position(|id| id == op).unwrap();
                if let Some(last) = expected.iter().rposition(|prior| reads(op, prior)) {
                    expected[last + 1..=current].rotate_right(1);
                }
            }
            let mut actual = original;
            promote(&mut actual, selected, reads);
            assert_eq!(actual, expected, "edges {edges} outputs {outputs}");
        }
    }
}
