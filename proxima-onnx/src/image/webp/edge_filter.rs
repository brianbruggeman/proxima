//! The per-sample edge filters of libwebp `dsp_dec.c:495-558`: `DoFilter2_C`, `DoFilter4_C`,
//! `DoFilter6_C`, `Hev`, `NeedsFilter_C` and `NeedsFilter2_C`, each working on the samples either
//! side of an edge `step` apart (`p[-step]` is `back(.., 1)`, `p[0]` is `ahead(.., 0)`).
//!
//! The clip tables `VP8kclip1`, `VP8ksclip1`, `VP8ksclip2` and `VP8kabs0` (`dsp_dsp.h:260-264`) are
//! clamps to `[0, 255]`, `[-128, 127]`, `[-16, 15]` and the absolute value.

fn clip_byte(value: i32) -> u8 {
    value.clamp(0, 255) as u8
}

fn back(plane: &[u8], position: usize, step: usize, count: usize) -> i32 {
    i32::from(plane[position - count * step])
}

fn ahead(plane: &[u8], position: usize, step: usize, count: usize) -> i32 {
    i32::from(plane[position + count * step])
}

pub fn filter_two(plane: &mut [u8], position: usize, step: usize) {
    let (before_one, before, after, after_one) = (
        back(plane, position, step, 2),
        back(plane, position, step, 1),
        ahead(plane, position, step, 0),
        ahead(plane, position, step, 1),
    );
    let value = 3 * (after - before) + (before_one - after_one).clamp(-128, 127);
    let first = ((value + 4) >> 3).clamp(-16, 15);
    let second = ((value + 3) >> 3).clamp(-16, 15);
    plane[position - step] = clip_byte(before + second);
    plane[position] = clip_byte(after - first);
}

pub fn filter_four(plane: &mut [u8], position: usize, step: usize) {
    let (before_one, before, after, after_one) = (
        back(plane, position, step, 2),
        back(plane, position, step, 1),
        ahead(plane, position, step, 0),
        ahead(plane, position, step, 1),
    );
    let value = 3 * (after - before);
    let first = ((value + 4) >> 3).clamp(-16, 15);
    let second = ((value + 3) >> 3).clamp(-16, 15);
    let third = (first + 1) >> 1;
    plane[position - 2 * step] = clip_byte(before_one + third);
    plane[position - step] = clip_byte(before + second);
    plane[position] = clip_byte(after - first);
    plane[position + step] = clip_byte(after_one - third);
}

pub fn filter_six(plane: &mut [u8], position: usize, step: usize) {
    let before_two = back(plane, position, step, 3);
    let before_one = back(plane, position, step, 2);
    let before = back(plane, position, step, 1);
    let after = ahead(plane, position, step, 0);
    let after_one = ahead(plane, position, step, 1);
    let after_two = ahead(plane, position, step, 2);
    let value = (3 * (after - before) + (before_one - after_one).clamp(-128, 127)).clamp(-128, 127);
    let first = (27 * value + 63) >> 7;
    let second = (18 * value + 63) >> 7;
    let third = (9 * value + 63) >> 7;
    plane[position - 3 * step] = clip_byte(before_two + third);
    plane[position - 2 * step] = clip_byte(before_one + second);
    plane[position - step] = clip_byte(before + first);
    plane[position] = clip_byte(after - first);
    plane[position + step] = clip_byte(after_one - second);
    plane[position + 2 * step] = clip_byte(after_two - third);
}

pub fn high_edge_variance(plane: &[u8], position: usize, step: usize, threshold: i32) -> bool {
    let (before_one, before) = (
        back(plane, position, step, 2),
        back(plane, position, step, 1),
    );
    let (after, after_one) = (
        ahead(plane, position, step, 0),
        ahead(plane, position, step, 1),
    );
    (before_one - before).abs() > threshold || (after_one - after).abs() > threshold
}

pub fn needs_simple_filter(plane: &[u8], position: usize, step: usize, threshold: i32) -> bool {
    let (before_one, before) = (
        back(plane, position, step, 2),
        back(plane, position, step, 1),
    );
    let (after, after_one) = (
        ahead(plane, position, step, 0),
        ahead(plane, position, step, 1),
    );
    4 * (before - after).abs() + (before_one - after_one).abs() <= threshold
}

pub fn needs_normal_filter(
    plane: &[u8],
    position: usize,
    step: usize,
    thresholds: (i32, i32),
) -> bool {
    if !needs_simple_filter(plane, position, step, thresholds.0) {
        return false;
    }
    let samples = [
        back(plane, position, step, 4),
        back(plane, position, step, 3),
        back(plane, position, step, 2),
        back(plane, position, step, 1),
        ahead(plane, position, step, 0),
        ahead(plane, position, step, 1),
        ahead(plane, position, step, 2),
        ahead(plane, position, step, 3),
    ];
    samples
        .windows(2)
        .enumerate()
        .filter(|(index, _)| *index != 3)
        .all(|(_, pair)| (pair[1] - pair[0]).abs() <= thresholds.1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_tap_filter_pulls_a_step_edge_together() {
        let mut plane = [100, 100, 110, 110];
        filter_two(&mut plane, 2, 1);
        assert_eq!(plane, [100, 102, 107, 110]);
    }

    #[test]
    fn altered_expectation_on_the_filtered_edge_sample_is_wrong() {
        let mut plane = [100, 100, 110, 110];
        filter_two(&mut plane, 2, 1);
        assert_ne!(plane[1], 103);
    }

    #[test]
    fn a_hard_edge_is_filtered_only_at_or_above_its_weighted_difference() {
        let plane = [0, 0, 255, 255];
        assert!(!needs_simple_filter(&plane, 2, 1, 1274));
        assert!(needs_simple_filter(&plane, 2, 1, 1275));
    }
}
