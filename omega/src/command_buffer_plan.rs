//! Where a chunked decode step cuts its program into command buffers.
//!
//! Composes nothing at run time: it is a pure function from an op count to the
//! op indices at which the Metal executor (`metal::placements_execute_named`)
//! commits a command buffer and starts encoding the next. It lives outside the
//! `metal` module so the schedule is testable, and reusable by any backend
//! that encodes ahead of the device, without a GPU. The two policy numbers
//! come from `omega-runtime.toml`'s `[command_buffer]` section through
//! `crate::sized`; callers pass them in.

use alloc::vec::Vec;

const FIXED_POINT_ONE: u128 = 1_000_000_000;
const PERMILLE_ONE: u32 = 1000;
const GROWTH_PERMILLE_CEILING: u32 = 4000;

/// Op indices at which a program of `total_ops` ops is cut into `chunk_count`
/// contiguous command buffers: a head of `head_ops` ops, then the remaining ops
/// split into `chunk_count - 1` chunks whose sizes grow by `growth_permille`
/// per chunk (1000 is an even split, 1500 makes each chunk 1.5x the last).
///
/// A short head starts the device early; the growth keeps each chunk's device
/// time longer than the next chunk's encode time, so the host never stalls the
/// device between buffers. `head_ops == 0`, `head_ops >= total_ops` or
/// `chunk_count <= 2` means no head: all ops split evenly, growth ignored,
/// because without a head there is no short first buffer to cover. Returns the
/// empty vector for `chunk_count <= 1` or `total_ops == 0` without allocating.
/// Boundaries that collapse onto each other (more chunks than ops) are dropped
/// rather than producing an empty chunk.
///
/// Cost: one pass over `chunk_count` terms, once per plan; no per-dispatch
/// work. `growth_permille` is clamped to 1000..=4000.
#[must_use]
pub fn chunk_boundaries(
    total_ops: usize,
    chunk_count: usize,
    head_ops: usize,
    growth_permille: u32,
) -> Vec<usize> {
    let plan = ChunkPlan::new(total_ops, chunk_count, head_ops, growth_permille);
    let mut cuts = Vec::with_capacity(chunk_count.min(total_ops).saturating_sub(1));
    cuts.extend(plan.cuts());
    cuts
}

/// Fixed-point schedule shared by targets that encode ahead of execution.
/// The normalization is computed once. Each cursor carries only scalars.
pub struct ChunkPlan {
    total: usize,
    head: usize,
    chunks: usize,
    growth: u128,
    series: u128,
}

impl ChunkPlan {
    /// Empty programs and single submissions have no interior cuts.
    #[must_use]
    pub fn new(total: usize, count: usize, head: usize, growth: u32) -> Self {
        let headed = head > 0 && head < total && count > 2;
        let head = if headed { head } else { 0 };
        let chunks = if total == 0 {
            0
        } else {
            count - usize::from(headed)
        };
        let growth = if headed {
            growth.clamp(PERMILLE_ONE, GROWTH_PERMILLE_CEILING)
        } else {
            PERMILLE_ONE
        };
        let growth = u128::from(growth);
        let series = if growth == u128::from(PERMILLE_ONE) {
            chunks as u128 * FIXED_POINT_ONE
        } else {
            series_total(chunks, growth)
        };
        Self {
            total,
            head,
            chunks,
            growth,
            series,
        }
    }

    /// Stream unique interior positions, including the optional first cut.
    pub fn cuts(&self) -> impl Iterator<Item = usize> + '_ {
        let mut weight = FIXED_POINT_ONE;
        let mut cumulative = 0u128;
        let mut previous = self.head;
        let span = (self.total - self.head) as u128;
        let head = (self.head != 0).then_some(self.head);
        // Every partial sum and weight is bounded by the series. Check both products
        // once so ordinary schedules use native division throughout the cursor.
        let narrow = self.series.saturating_mul(span.max(self.growth)) <= u128::from(u64::MAX);
        head.into_iter()
            .chain((1..self.chunks).filter_map(move |_| {
                cumulative = cumulative.saturating_add(weight);
                let offset = if narrow {
                    weight =
                        u128::from(weight as u64 * self.growth as u64 / u64::from(PERMILLE_ONE));
                    (span as u64 * cumulative as u64 / self.series as u64) as usize
                } else {
                    weight = weight.saturating_mul(self.growth) / u128::from(PERMILLE_ONE);
                    (span.saturating_mul(cumulative) / self.series) as usize
                };
                let cut = self.head + offset;
                if cut <= previous || cut >= self.total {
                    return None;
                }
                previous = cut;
                Some(cut)
            }))
    }
}

/// Move ascending cuts to dependency boundaries. Positions before the first
/// level stay unchanged. Drop zero and duplicate cuts to avoid empty buffers.
pub fn level_cuts<'a>(
    cuts: impl Iterator<Item = usize> + 'a,
    levels: &'a [u32],
) -> impl Iterator<Item = usize> + 'a {
    let mut previous = 0;
    cuts.filter_map(move |cut| {
        let after = levels.partition_point(|&start| start as usize <= cut);
        let aligned = after.checked_sub(1).map_or(cut, |i| levels[i] as usize);
        if aligned <= previous {
            return None;
        }
        previous = aligned;
        Some(aligned)
    })
}

fn series_total(chunks: usize, growth: u128) -> u128 {
    (0..chunks)
        .scan(FIXED_POINT_ONE, |weight, _| {
            let current = *weight;
            *weight = u64::try_from(current)
                .ok()
                .and_then(|term| term.checked_mul(growth as u64))
                .map_or_else(
                    || current.saturating_mul(growth) / u128::from(PERMILLE_ONE),
                    |product| u128::from(product / u64::from(PERMILLE_ONE)),
                );
            Some(current)
        })
        .fold(0u128, u128::saturating_add)
}
