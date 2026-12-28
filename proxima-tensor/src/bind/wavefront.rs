use super::*;

/// Predecessor graph in CSR form: the producers of op `index` are
/// `targets[offsets[index]..offsets[index + 1]]`, all `< index`. A chain bit adds an edge from the
/// previous op carrying the same bit.
#[must_use]
pub fn dependency_csr(
    resolved: &[BoundOp],
    node_count: usize,
    chains: &[u32],
) -> (Vec<u32>, Vec<u32>) {
    let mut producer = vec![u32::MAX; node_count];
    let mut offsets = Vec::with_capacity(resolved.len() + 1);
    let mut targets = Vec::new();
    let mut stamp = vec![u32::MAX; resolved.len()];
    let mut last_in_chain = [u32::MAX; u32::BITS as usize];
    offsets.push(0);
    for (index, bound) in resolved.iter().enumerate() {
        let mut add = |source: u32, targets: &mut Vec<u32>| {
            if source != u32::MAX
                && source as usize != index
                && stamp[source as usize] != index as u32
            {
                stamp[source as usize] = index as u32;
                targets.push(source);
            }
        };
        op_read_nodes(bound, |read| {
            if let Some(source) = producer.get(read.0 as usize) {
                add(*source, &mut targets);
            }
        });
        let mut mask = chains.get(index).copied().unwrap_or(0);
        while mask != 0 {
            let last = &mut last_in_chain[mask.trailing_zeros() as usize];
            add(*last, &mut targets);
            *last = index as u32;
            mask &= mask - 1;
        }
        if let Some(slot) = producer.get_mut(bound.node.0 as usize) {
            *slot = index as u32;
        }
        for (extra, _) in extra_output_nodes(bound) {
            if let Some(slot) = producer.get_mut(extra.0 as usize) {
                *slot = index as u32;
            }
        }
        offsets.push(targets.len() as u32);
    }
    (offsets, targets)
}

/// `level[index] = 1 + max(level[producer])`, 0 with none. Program order is topological, so one
/// forward pass suffices; the level count is the DAG depth, the minimum barrier count.
#[must_use]
pub fn wavefront_levels(offsets: &[u32], targets: &[u32]) -> Vec<u32> {
    let mut levels = vec![0u32; offsets.len().saturating_sub(1)];
    for index in 0..levels.len() {
        let producers = &targets[offsets[index] as usize..offsets[index + 1] as usize];
        levels[index] = producers
            .iter()
            .map(|producer| levels[*producer as usize] + 1)
            .max()
            .unwrap_or(0);
    }
    levels
}

/// Stable counting sort by `(level, original index)`: the new order and, per level, the position of
/// its first op.
#[must_use]
pub fn wavefront_order(levels: &[u32]) -> (Vec<u32>, Vec<u32>) {
    let level_count = levels
        .iter()
        .max()
        .map_or(0, |deepest| *deepest as usize + 1);
    let mut level_starts = vec![0u32; level_count + 1];
    for level in levels {
        level_starts[*level as usize + 1] += 1;
    }
    for level in 0..level_count {
        level_starts[level + 1] += level_starts[level];
    }
    let mut cursor = level_starts.clone();
    let mut order = vec![0u32; levels.len()];
    for (index, level) in levels.iter().enumerate() {
        order[cursor[*level as usize] as usize] = index as u32;
        cursor[*level as usize] += 1;
    }
    level_starts.pop();
    (order, level_starts)
}

/// Last position of the level holding `position`.
fn level_end(level_starts: &[u32], total: usize, position: usize) -> usize {
    let next = level_starts.partition_point(|start| *start as usize <= position);
    level_starts
        .get(next)
        .map_or(total, |start| *start as usize)
        - 1
}

/// Moves every retirement to the last position of its level, so a slot released inside a level is
/// not reusable inside it (that reuse would be a WAR barrier inside one concurrent run).
#[must_use]
pub fn defer_retires_to_level_end(
    retires: Vec<Vec<NodeId>>,
    level_starts: &[u32],
) -> Vec<Vec<NodeId>> {
    let total = retires.len();
    let mut deferred = vec![Vec::new(); total];
    for (position, retired) in retires.into_iter().enumerate() {
        deferred[level_end(level_starts, total, position)].extend(retired);
    }
    deferred
}

/// Snaps each ascending chunk boundary to the nearest level start at or before it, so a command
/// buffer never cuts between independent ops of one level. Empty `level_starts` is program order.
#[must_use]
pub fn snap_to_level_starts(boundaries: &[usize], level_starts: &[u32]) -> Vec<usize> {
    let mut snapped: Vec<usize> = boundaries
        .iter()
        .map(|boundary| {
            let after = level_starts.partition_point(|start| *start as usize <= *boundary);
            after
                .checked_sub(1)
                .map_or(*boundary, |index| level_starts[index] as usize)
        })
        .collect();
    snapped.dedup();
    snapped
}

/// The reordered program and its level starts, or `None` when `admits` declines the reorder
/// (program order stands). `chains` are opaque per-op bit sets; ops sharing a bit keep program
/// order.
#[must_use]
pub fn wavefront_schedule(
    resolved: &[BoundOp],
    chains: &[u32],
    node_count: usize,
    admits: impl FnOnce(&[BoundOp], &[u32]) -> bool,
) -> Option<(Vec<BoundOp>, Vec<u32>)> {
    let (offsets, targets) = dependency_csr(resolved, node_count, chains);
    let levels = wavefront_levels(&offsets, &targets);
    let (order, level_starts) = wavefront_order(&levels);
    let reordered: Vec<BoundOp> = order
        .iter()
        .map(|index| resolved[*index as usize].clone())
        .collect();
    if !admits(&reordered, &level_starts) {
        return None;
    }
    Some((reordered, level_starts))
}

// Every swap places one operation at its final destination. Carry the
// destination with the displaced operation to finish cycles of any length.
fn permute<T>(items: &mut [T], destinations: &mut [u32]) {
    for i in 0..items.len() {
        while destinations[i] as usize != i {
            let next = destinations[i] as usize;
            items.swap(i, next);
            destinations.swap(i, next);
        }
    }
}

impl BoundOp {
    /// Schedule an owned plan without cloning its operations or nested layouts.
    /// A declined schedule leaves the input in its original order.
    #[must_use]
    pub fn schedule_wavefront_in_place(
        resolved: &mut [Self],
        chains: &[u32],
        node_count: usize,
        admits: impl FnOnce(&[Self], &[u32]) -> bool,
    ) -> Option<Vec<u32>> {
        let mut levels = {
            let (offsets, targets) = dependency_csr(resolved, node_count, chains);
            wavefront_levels(&offsets, &targets)
        };
        let (mut order, starts) = wavefront_order(&levels);
        // Reuse the level buffer for the inverse permutation. The original
        // order maps each scheduled position back to its former position.
        for (to, &from) in order.iter().enumerate() {
            levels[from as usize] = to as u32;
        }
        permute(resolved, &mut levels);
        if admits(resolved, &starts) {
            Some(starts)
        } else {
            permute(resolved, &mut order);
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Producer positions (window positions 56..75 as 0..19) from the design's section 4 edge list.
    const WINDOW_PREDS: [&[u32]; 20] = [
        &[],
        &[0],
        &[0],
        &[0],
        &[3],
        &[4],
        &[2],
        &[6],
        &[7, 5, 1],
        &[8],
        &[9],
        &[10],
        &[11],
        &[10, 12],
        &[13],
        &[14],
        &[10],
        &[16],
        &[17],
        &[15, 18],
    ];

    fn csr(preds: &[&[u32]]) -> (Vec<u32>, Vec<u32>) {
        let mut offsets = vec![0];
        let mut targets = Vec::new();
        for each in preds {
            targets.extend_from_slice(each);
            offsets.push(targets.len() as u32);
        }
        (offsets, targets)
    }

    #[test]
    fn order_is_a_permutation_with_forward_edges_and_partitioned_levels() {
        let (offsets, targets) = csr(&WINDOW_PREDS);
        let levels = wavefront_levels(&offsets, &targets);

        let (order, level_starts) = wavefront_order(&levels);

        let mut sorted = order.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..20).collect::<Vec<u32>>());
        let slot_of: Vec<usize> = (0..20)
            .map(|index| {
                order
                    .iter()
                    .position(|each| *each == index)
                    .expect("every op is placed")
            })
            .collect();
        for (index, preds) in WINDOW_PREDS.iter().enumerate() {
            assert!(
                preds
                    .iter()
                    .all(|pred| slot_of[*pred as usize] < slot_of[index])
            );
        }
        assert_eq!(level_starts[0], 0);
        assert!(level_starts.windows(2).all(|pair| pair[0] < pair[1]));
    }

    #[test]
    fn flag_off_empty_level_starts_leave_boundaries_in_program_order() {
        let boundaries = [24, 60, 120];

        let snapped = snap_to_level_starts(&boundaries, &[]);

        assert_eq!(snapped, boundaries);
    }

    #[test]
    fn boundaries_snap_back_to_the_start_of_their_level() {
        let (offsets, targets) = csr(&WINDOW_PREDS);
        let (_, level_starts) = wavefront_order(&wavefront_levels(&offsets, &targets));

        let snapped = snap_to_level_starts(&[2, 7], &level_starts);

        assert_eq!(snapped, [1, 6]);
    }

    #[test]
    fn retires_defer_to_the_last_position_of_their_level() {
        let (offsets, targets) = csr(&WINDOW_PREDS);
        let (_, level_starts) = wavefront_order(&wavefront_levels(&offsets, &targets));
        let mut retires = vec![Vec::new(); 20];
        retires[1].push(NodeId(7));

        let deferred = defer_retires_to_level_end(retires, &level_starts);

        assert_eq!(deferred[3], [NodeId(7)]);
        assert!(deferred[1].is_empty());
    }
}
