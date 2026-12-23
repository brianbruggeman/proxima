//! First-fit storage reuse for operations scheduled in program order.

use alloc::vec;
use alloc::vec::Vec;

/// A balanced interval tree stored in start order. Each midpoint is the root
/// of its slice. An empty subtree has no last reader.
#[derive(Clone, Copy, Default)]
struct RangeNode {
    latest: Option<usize>,
    offset: usize,
    bytes: usize,
}

fn record(mut nodes: &mut [RangeNode], mut index: usize, last: usize, offset: usize, bytes: usize) {
    loop {
        let mid = nodes.len() / 2;
        let node = &mut nodes[mid];
        node.latest = node.latest.max(Some(last));
        if index == mid {
            node.offset = offset;
            node.bytes = bytes;
            return;
        }
        if index < mid {
            nodes = &mut nodes[..mid];
        } else {
            nodes = &mut nodes[mid + 1..];
            index -= mid + 1;
        }
    }
}

fn overlaps(
    nodes: &[RangeNode],
    spans: &[(usize, usize)],
    (first, last): (usize, usize),
    occupied: &mut Vec<(usize, usize)>,
) {
    let mid = nodes.len() / 2;
    if nodes.is_empty() || nodes[mid].latest < Some(first) || spans[0].0 > last {
        return;
    }
    let node = nodes[mid];
    let (start, end) = spans[mid];
    if node.bytes != 0 && start <= last && first <= end {
        occupied.push((node.offset, node.bytes));
    }
    overlaps(&nodes[..mid], &spans[..mid], (first, last), occupied);
    if start <= last {
        overlaps(
            &nodes[mid + 1..],
            &spans[mid + 1..],
            (first, last),
            occupied,
        );
    }
}

/// Stream (allocation index, offset, reserved bytes) in placement order.
/// Lifetimes are inclusive and sorted by first writer. Each requested index
/// must occur once. Callers supply extents including their own alignment
/// and guard bytes. No storage is allocated per query.
///
/// # Panics
/// Panics for an invalid index or an address space too large for usize.
pub fn pack(
    spans: &[(usize, usize)],
    requests: impl Iterator<Item = (usize, usize)>,
) -> impl Iterator<Item = (usize, usize, usize)> {
    debug_assert!(spans.windows(2).all(|pair| pair[0].0 <= pair[1].0));
    let mut nodes = vec![RangeNode::default(); spans.len()];
    let mut occupied = Vec::with_capacity(spans.len());
    requests.map(move |(index, bytes)| {
        let span = spans[index];
        occupied.clear();
        overlaps(&nodes, spans, span, &mut occupied);
        occupied.sort_unstable();
        let mut offset = 0usize;
        for &(start, size) in &occupied {
            if offset.checked_add(bytes).is_some_and(|end| end <= start) {
                break;
            }
            offset = offset.max(start + size);
        }
        assert!(offset.checked_add(bytes).is_some());
        record(&mut nodes, index, span.1, offset, bytes);
        (index, offset, bytes)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indexed_offsets_equal_a_full_scan_including_ties_and_permanent_rows() {
        for count in 0..=128 {
            let spans: Vec<_> = (0..count)
                .map(|i| {
                    let first = i / 3;
                    (
                        first,
                        if i % 23 == 0 {
                            usize::MAX
                        } else {
                            first + (i * 19) % 11
                        },
                    )
                })
                .collect();
            let mut requests: Vec<_> = (0..count)
                .filter(|i| i % 7 != 4)
                .map(|i| (i, 1 + (i * 13) % 9))
                .collect();
            requests.sort_by_key(|&(_, size)| core::cmp::Reverse(size));
            let mut placed: Vec<(usize, usize, usize)> = Vec::new();
            for (index, offset, size) in pack(&spans, requests.into_iter()) {
                let mut occupied: Vec<_> = placed
                    .iter()
                    .copied()
                    .filter(|&(other, _, _)| {
                        spans[other].0 <= spans[index].1 && spans[index].0 <= spans[other].1
                    })
                    .map(|(_, start, len)| (start, len))
                    .collect();
                occupied.sort_unstable();
                let mut expected = 0;
                for (start, len) in occupied {
                    if expected + size <= start {
                        break;
                    }
                    expected = expected.max(start + len);
                }
                assert_eq!(offset, expected);
                placed.push((index, offset, size));
            }
        }
    }
}
