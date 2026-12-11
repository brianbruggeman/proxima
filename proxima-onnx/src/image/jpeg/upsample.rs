//! `h2v2_fancy_upsample`, `jdsample.c:382`: the triangle filter,
//! `(thiscolsum * 3 + lastcolsum + 8) >> 4` and `(thiscolsum * 3 + nextcolsum + 7) >> 4`, with the first
//! column `(thiscolsum * 4 + 8) >> 4` and the last `(thiscolsum * 4 + 7) >> 4`.
//!
//! The rows above the first and below the last real chroma row are copies of that row
//! (`make_funny_pointers`, `jdmainct.c:174`: `xbuf0[i - rgroup] = xbuf0[0]`; `set_bottom_pointers`,
//! `jdmainct.c:217`: `xbuf[rows_left + i] = xbuf[rows_left - 1]`).

use alloc::vec::Vec;

fn column_sums(near: &[u8], far: &[u8]) -> Vec<i32> {
    near.iter()
        .zip(far)
        .map(|(near, far)| i32::from(*near) * 3 + i32::from(*far))
        .collect()
}

/// The two outputs for input column `index`. `this` is `thiscolsum`, the previous sum is
/// `lastcolsum` and the next is `nextcolsum`; the first and last column use the 4-weight forms.
fn output_pair(sums: &[i32], index: usize) -> [u8; 2] {
    let this = sums[index];
    let first = match index.checked_sub(1) {
        Some(previous) => (this * 3 + sums[previous] + 8) >> 4,
        None => (this * 4 + 8) >> 4,
    };
    let second = match sums.get(index + 1) {
        Some(next) => (this * 3 + next + 7) >> 4,
        None => (this * 4 + 7) >> 4,
    };
    [first as u8, second as u8]
}

/// One output row: `near` is the input row nearest the output row and `far` the next nearest (the
/// row above for an even output row, below for an odd one).
pub fn upsample_row(near: &[u8], far: &[u8]) -> Vec<u8> {
    let sums = column_sums(near, far);
    (0..sums.len())
        .flat_map(|index| output_pair(&sums, index))
        .collect()
}

/// A whole plane: output row `n` has input row `n / 2` as `near`, and `far` is the row above for
/// even `n` and below for odd `n`, clamped to the real rows. Rows past `height` are dropped.
pub fn upsample_plane(rows: &[Vec<u8>], height: usize) -> Vec<Vec<u8>> {
    let last = rows.len().saturating_sub(1);
    (0..rows.len() * 2)
        .take(height)
        .map(|output| {
            let near = output / 2;
            let far = if output % 2 == 0 {
                near.saturating_sub(1)
            } else {
                (near + 1).min(last)
            };
            upsample_row(&rows[near], &rows[far])
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fancy_upsample_row_weights_nine_three_three_one_with_edge_columns() {
        // column sums near * 3 + far: 80, 120, 160
        let row = upsample_row(&[10, 20, 30], &[50, 60, 70]);
        assert_eq!(row, [20, 22, 28, 32, 38, 40]);
    }

    #[test]
    fn fancy_upsample_row_altered_expectation_does_not_match() {
        let row = upsample_row(&[10, 20, 30], &[50, 60, 70]);
        assert_ne!(row, [20, 22, 28, 32, 38, 41]);
    }

    #[test]
    fn plane_edges_repeat_the_first_and_last_row() {
        let rows = alloc::vec![alloc::vec![8u8, 8, 8], alloc::vec![16, 16, 16]];
        let plane = upsample_plane(&rows, 4);
        assert_eq!(plane[0], upsample_row(&rows[0], &rows[0]));
        assert_eq!(plane[3], upsample_row(&rows[1], &rows[1]));
        assert_eq!(plane[1], upsample_row(&rows[0], &rows[1]));
    }
}
