//! The in-loop deblocking filter of libwebp: `PrecomputeFilterStrengths` and `DoFilter`
//! (`dec_frame_dec.c:220-300`) with the simple and normal edge filters of `dsp_dec.c:495-703`
//! (RFC 6386 section 15).
//!
//! Names map to libwebp as: `limit` is `f_limit`, `inner_level` is `f_ilevel`, `inner` is
//! `f_inner`, `hev_threshold` is `hev_thresh`; `across` is the step perpendicular to an edge (the
//! C `hstride` in `FilterLoop26_C`) and `along` the step along it (`vstride`). The per-sample
//! filters live in `edge_filter`.

use super::edge_filter::{
    filter_four, filter_six, filter_two, high_edge_variance, needs_normal_filter,
    needs_simple_filter,
};
use super::header::{FilterHeader, FilterKind, SegmentHeader};
use super::reconstruct::Frame;

const SEGMENTS: usize = 4;
const MACROBLOCK: usize = 16;
const CHROMA_BLOCK: usize = 8;
const INNER_EDGES: usize = 3;
const MAX_LEVEL: i32 = 63;

/// The filter parameters of one macroblock; `limit` zero means the macroblock is not filtered.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FilterInfo {
    limit: i32,
    inner_level: i32,
    hev_threshold: i32,
    inner: bool,
}

#[derive(Clone, Copy)]
struct Thresholds {
    edge: i32,
    inner: i32,
    hev: i32,
}

impl FilterInfo {
    pub fn or_inner(mut self, extra: bool) -> Self {
        self.inner |= extra;
        self
    }

    fn thresholds(self, edge: i32) -> Thresholds {
        Thresholds {
            edge,
            inner: self.inner_level,
            hev: self.hev_threshold,
        }
    }
}

fn base_level(filter: &FilterHeader, segment: &SegmentHeader, index: usize) -> i32 {
    if !segment.use_segment {
        return filter.level;
    }
    let level = segment.filter_strength[index];
    if segment.absolute_delta {
        level
    } else {
        level + filter.level
    }
}

fn inner_level_for(level: i32, sharpness: i32) -> i32 {
    let mut inner_level = level;
    if sharpness > 0 {
        inner_level >>= if sharpness > 4 { 2 } else { 1 };
        inner_level = inner_level.min(9 - sharpness);
    }
    inner_level.max(1)
}

fn strength_of(filter: &FilterHeader, base: i32, subblocks: bool) -> FilterInfo {
    let mut level = base;
    if filter.use_lf_delta {
        level += filter.delta_for_reference[0];
        if subblocks {
            level += filter.delta_for_mode[0];
        }
    }
    let level = level.clamp(0, MAX_LEVEL);
    if level == 0 {
        return FilterInfo {
            inner: subblocks,
            ..FilterInfo::default()
        };
    }
    let inner_level = inner_level_for(level, filter.sharpness);
    FilterInfo {
        limit: 2 * level + inner_level,
        inner_level,
        hev_threshold: match level {
            40.. => 2,
            15.. => 1,
            _ => 0,
        },
        inner: subblocks,
    }
}

/// `PrecomputeFilterStrengths`: indexed `[segment][predicts luma per subblock]`.
pub fn strengths(filter: &FilterHeader, segment: &SegmentHeader) -> [[FilterInfo; 2]; SEGMENTS] {
    [0, 1, 2, 3].map(|index| {
        let base = base_level(filter, segment, index);
        [false, true].map(|subblocks| strength_of(filter, base, subblocks))
    })
}

fn simple_edge(plane: &mut [u8], start: usize, steps: (usize, usize), threshold: i32) {
    let limit = 2 * threshold + 1;
    for index in 0..MACROBLOCK {
        let position = start + index * steps.1;
        if needs_simple_filter(plane, position, steps.0, limit) {
            filter_two(plane, position, steps.0);
        }
    }
}

fn simple_inner_edges(plane: &mut [u8], start: usize, steps: (usize, usize), threshold: i32) {
    for edge in 1..=INNER_EDGES {
        simple_edge(plane, start + 4 * edge * steps.0, steps, threshold);
    }
}

fn normal_edge(
    plane: &mut [u8],
    start: usize,
    steps: (usize, usize),
    size_and_width: (usize, bool),
    thresholds: Thresholds,
) {
    let limit = 2 * thresholds.edge + 1;
    for index in 0..size_and_width.0 {
        let position = start + index * steps.1;
        if !needs_normal_filter(plane, position, steps.0, (limit, thresholds.inner)) {
            continue;
        }
        if high_edge_variance(plane, position, steps.0, thresholds.hev) {
            filter_two(plane, position, steps.0);
        } else if size_and_width.1 {
            filter_six(plane, position, steps.0);
        } else {
            filter_four(plane, position, steps.0);
        }
    }
}

fn normal_luma_inner_edges(
    plane: &mut [u8],
    start: usize,
    steps: (usize, usize),
    thresholds: Thresholds,
) {
    for edge in 1..=INNER_EDGES {
        let position = start + 4 * edge * steps.0;
        normal_edge(plane, position, steps, (MACROBLOCK, false), thresholds);
    }
}

fn filter_simple(
    luma: &mut [u8],
    stride: usize,
    start: usize,
    info: FilterInfo,
    edges: (bool, bool),
) {
    if edges.0 {
        simple_edge(luma, start, (1, stride), info.limit + 4);
    }
    if info.inner {
        simple_inner_edges(luma, start, (1, stride), info.limit);
    }
    if edges.1 {
        simple_edge(luma, start, (stride, 1), info.limit + 4);
    }
    if info.inner {
        simple_inner_edges(luma, start, (stride, 1), info.limit);
    }
}

struct Target<'plane> {
    luma: &'plane mut [u8],
    chroma_u: &'plane mut [u8],
    chroma_v: &'plane mut [u8],
    luma_stride: usize,
    chroma_stride: usize,
}

fn filter_normal(
    target: &mut Target<'_>,
    starts: (usize, usize),
    info: FilterInfo,
    edges: (bool, bool),
) {
    let (luma_start, chroma_start) = starts;
    let (luma_stride, chroma_stride) = (target.luma_stride, target.chroma_stride);
    let on_edge = info.thresholds(info.limit + 4);
    let inside = info.thresholds(info.limit);
    let directions = [
        (edges.0, (1, luma_stride), (1, chroma_stride)),
        (edges.1, (luma_stride, 1), (chroma_stride, 1)),
    ];
    for (has_edge, luma_steps, chroma_steps) in directions {
        if has_edge {
            normal_edge(
                target.luma,
                luma_start,
                luma_steps,
                (MACROBLOCK, true),
                on_edge,
            );
            for plane in [&mut *target.chroma_u, &mut *target.chroma_v] {
                normal_edge(
                    plane,
                    chroma_start,
                    chroma_steps,
                    (CHROMA_BLOCK, true),
                    on_edge,
                );
            }
        }
        if info.inner {
            normal_luma_inner_edges(target.luma, luma_start, luma_steps, inside);
            for plane in [&mut *target.chroma_u, &mut *target.chroma_v] {
                let position = chroma_start + 4 * chroma_steps.0;
                normal_edge(plane, position, chroma_steps, (CHROMA_BLOCK, false), inside);
            }
        }
    }
}

/// Filters every macroblock in raster order: left edge, inner vertical edges, top edge, inner
/// horizontal edges, as `DoFilter` does row by row.
pub fn filter_frame(frame: &mut Frame, kind: FilterKind) {
    if kind == FilterKind::Off {
        return;
    }
    let columns = frame.macroblock_columns;
    let planes = &mut frame.planes;
    let (luma_stride, chroma_stride) = (planes.luma_stride, planes.chroma_stride);
    let mut target = Target {
        luma: &mut planes.luma,
        chroma_u: &mut planes.chroma_u,
        chroma_v: &mut planes.chroma_v,
        luma_stride,
        chroma_stride,
    };
    for (index, &info) in frame.filter_info.iter().enumerate() {
        if info.limit == 0 {
            continue;
        }
        let (column, row) = (index % columns, index / columns);
        let luma_start = row * MACROBLOCK * luma_stride + column * MACROBLOCK;
        let chroma_start = row * CHROMA_BLOCK * chroma_stride + column * CHROMA_BLOCK;
        let edges = (column > 0, row > 0);
        match kind {
            FilterKind::Simple => filter_simple(target.luma, luma_stride, luma_start, info, edges),
            _ => filter_normal(&mut target, (luma_start, chroma_start), info, edges),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strength_of_level_twenty_has_limit_sixty_and_hev_threshold_one() {
        let filter = FilterHeader {
            level: 20,
            ..FilterHeader::default()
        };
        let table = strengths(&filter, &SegmentHeader::default());
        assert_eq!(
            table[0][0],
            FilterInfo {
                limit: 60,
                inner_level: 20,
                hev_threshold: 1,
                inner: false,
            }
        );
        assert!(table[3][1].inner);
    }

    #[test]
    fn sharpness_caps_the_inner_level() {
        assert_eq!(inner_level_for(20, 5), 4);
        assert_eq!(inner_level_for(20, 2), 7);
        assert_eq!(inner_level_for(1, 7), 1);
    }
}
