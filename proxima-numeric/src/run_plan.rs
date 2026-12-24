//! The device-neutral shape a run of consecutive elements resolves to: the one derivation the host
//! walker ([`crate::decode_run`]) and the device dialects (`omega::render`) both consume, so the two
//! can never disagree on which planes are affine in the lane or which loads stay inside the block.
//!
//! The arithmetic is the description's own. A plane whose first moving digit has a radix divisible
//! by `count` reads `address(index) + lane * stride` over a count-aligned run ([`lane_stride_of`]);
//! a run stays inside one scale run and one sub-block exactly when [`run_admits`] holds. The
//! hoisted-unit plan ([`run_plane`]) lifts the widest aligned load the executing dialect can spell,
//! bounded by the in-block rule that keeps IQ1_S's high plane from over-reading.
//!
//! Teaching pointer: [`crate::decode_plan::DecodePlan`] resolves its per-plane accesses from these;
//! `omega::render::block` renders the same [`run_plane`] units into device functions.

use crate::block_layout::{BlockLayout, Digit, Plane};
use crate::format::NumericFormat;

/// Bits per byte: the phase a plane's address is reduced modulo.
pub const BYTE_BITS: u32 = 8;

/// Load widths, widest first, a plane may be read with.
const RUN_UNIT_WIDTHS: [u8; 4] = [8, 4, 2, 1];

/// Greatest common divisor of `left` and `right`.
pub fn gcd(left: u32, right: u32) -> u32 {
    if right == 0 {
        left
    } else {
        gcd(right, left % right)
    }
}

/// The first digit of `plane` whose radix moves the address: the digit that sets the lane stride.
pub(crate) fn first_moving_digit(plane: &Plane) -> Option<&Digit> {
    plane.digits.iter().find(|digit| digit.radix > 1)
}

/// Bits a plane's address moves per lane inside a sub-run (zero when no digit moves).
pub fn lane_stride(plane: &Plane) -> usize {
    first_moving_digit(plane).map_or(0, |digit| usize::from(digit.stride_bits))
}

/// The lane stride when `address(index + lane) = address(index) + lane * stride` for every
/// count-aligned `index` and `lane < count`: the first digit with radix above one must be divisible
/// by `count`, so no lane carries into the next digit.
pub fn lane_stride_of(plane: &Plane, count: u16) -> Option<u32> {
    let first = plane.digits.iter().find(|digit| digit.radix > 1)?;
    first
        .radix
        .is_multiple_of(count)
        .then_some(u32::from(first.stride_bits))
}

/// The bit offset inside its byte at which the run starting at `index` begins; the emitted
/// `{name}_phase_{p}` function computes the same `address(index) % 8`.
pub fn run_phase(plane: &Plane, index: usize) -> u32 {
    plane.address(index) as u32 % BYTE_BITS
}

fn divides(count: u16, unit: u16) -> bool {
    unit > 0 && unit.is_multiple_of(count)
}

fn block_run_admits(layout: &BlockLayout, count: u16) -> bool {
    let sub_span = match layout.sub {
        None => Some(layout.elements),
        Some(sub) => layout.elements.checked_div(sub.count),
    };
    divides(count, layout.run_elements())
        && sub_span.is_some_and(|span| divides(count, span))
        && layout
            .sub
            .is_none_or(|sub| layout.elements.is_multiple_of(sub.count))
}

/// Whether a run of `count` consecutive elements, starting at a multiple of `count`, stays inside
/// one scale run and one sub-block of `format`, so a schedule can decode that run's scale,
/// sub-block scale and min once for all of them.
///
/// The geometry is the description's own: [`BlockLayout::run_elements`] for the scale run and the
/// sub-block span `elements / sub.count`; a scalar format has no scale and its unit is
/// [`NumericFormat::packed_elements`]. A schedule admits a format by this predicate, never by name.
#[must_use]
pub fn run_admits(format: &NumericFormat, count: u16) -> bool {
    if count == 0 {
        return false;
    }
    match format {
        NumericFormat::Scalar(layout) => {
            let width = layout.width();
            let flat = width.is_multiple_of(u8::BITS as u8) || u32::from(width) <= 2 * BYTE_BITS;
            flat && divides(count, format.packed_elements())
        }
        NumericFormat::Block(layout) => block_run_admits(layout, count),
        NumericFormat::Levels(levels) => block_run_admits(&levels.layout, count),
    }
}

/// The load a hoisted run reads a plane with: `bytes` wide, `count` of them, back to back from
/// byte `address(run start) / 8` of the block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RunUnit {
    pub bytes: u8,
    pub count: u32,
}

/// How one plane of a run of `count` lanes is read: lane `l` of the run at count-aligned `index`
/// sits at bit `address(index) + l * stride_bits`. `unit` is `None` when the width predicate spells
/// no load width the plane's alignment allows, or every such width would read past the block at
/// some run (the run's unit count is the widest span over all runs), so the lanes keep the per-byte
/// chain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RunPlane {
    pub stride_bits: u32,
    pub unit: Option<RunUnit>,
}

/// Plans the hoisted read of `plane` for runs of `count` lanes in blocks of `layout`, or `None`
/// when the plane is not affine in the lane. `widths` names which load widths the executing
/// dialect can spell.
#[must_use]
pub fn run_plane(
    layout: &BlockLayout,
    plane: &Plane,
    count: u16,
    widths: impl Fn(u8) -> bool,
) -> Option<RunPlane> {
    let stride_bits = lane_stride_of(plane, count)?;
    let starts = || (0..usize::from(layout.elements)).step_by(usize::from(count));
    let lane_span = u32::from(count - 1) * stride_bits + u32::from(plane.bits);
    let span_bytes = starts()
        .map(|index| (lane_span + plane.address(index) as u32 % BYTE_BITS).div_ceil(BYTE_BITS))
        .max()?;
    let align_bytes = starts().fold(u32::from(layout.block_bytes), |align, index| {
        gcd(align, plane.address(index) as u32 / BYTE_BITS)
    });
    let inside_block = |bytes: u8| {
        let loaded = span_bytes.div_ceil(u32::from(bytes)) * u32::from(bytes);
        starts().all(|index| {
            plane.address(index) as u32 / BYTE_BITS + loaded <= u32::from(layout.block_bytes)
        })
    };
    let unit = RUN_UNIT_WIDTHS
        .into_iter()
        .find(|bytes| {
            align_bytes.is_multiple_of(u32::from(*bytes)) && inside_block(*bytes) && widths(*bytes)
        })
        .map(|bytes| RunUnit {
            bytes,
            count: span_bytes.div_ceil(u32::from(bytes)),
        });
    Some(RunPlane { stride_bits, unit })
}

/// A plane a run reads once with [`RunUnit`] loads: the plane, its load and the lane stride.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Hoisted {
    pub plane: Plane,
    pub unit: RunUnit,
    pub stride_bits: u32,
}

/// The planes of `layout`'s element code a run of `count` reads with wide loads, or `None` for a
/// radix-packed code, which keeps the per-lane chain.
#[cfg(feature = "alloc")]
#[must_use]
pub fn run_code_planes(layout: &BlockLayout) -> Option<alloc::vec::Vec<Plane>> {
    let coded = &layout.element;
    (coded.packed_radix <= 1).then(|| {
        [Some(coded.low), coded.high]
            .into_iter()
            .flatten()
            .collect()
    })
}

/// The planes of `layout`'s element code a run of `count` reads with wide loads, deduplicated by
/// plane equality. `widths` names which load widths the executing dialect can spell; a plane the
/// plan declines is absent and keeps the per-lane read.
#[cfg(feature = "alloc")]
#[must_use]
pub fn run_hoisted(
    layout: &BlockLayout,
    count: u16,
    widths: impl Fn(u8) -> bool,
) -> alloc::vec::Vec<Hoisted> {
    let mut hoisted: alloc::vec::Vec<Hoisted> = alloc::vec::Vec::new();
    for plane in run_code_planes(layout).unwrap_or_default() {
        let planned = run_plane(layout, &plane, count, &widths);
        let Some((stride_bits, unit)) =
            planned.and_then(|plan| plan.unit.map(|unit| (plan.stride_bits, unit)))
        else {
            continue;
        };
        if !hoisted.iter().any(|known| known.plane == plane) {
            hoisted.push(Hoisted {
                plane,
                unit,
                stride_bits,
            });
        }
    }
    hoisted
}

/// A complete packed reduction with narrow offsets relative to a wide row base.
/// Each pass interleaves one wave from every cooperating group.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AffineSweep {
    /// Number of iterations executed by each group.
    pub passes: u32,
    /// Logical elements covered by a single wave.
    pub elements: u32,
    /// Physical bytes between successive waves, including headers.
    pub bytes: u32,
}

impl AffineSweep {
    /// Require whole lane runs, whole blocks per wave, and equal work for
    /// all groups. Both the activation and packed byte extent must fit.
    #[must_use]
    pub fn derive(
        format: NumericFormat,
        reduction: u64,
        lanes: u32,
        run: u32,
        groups: u32,
    ) -> Option<Self> {
        let layout = AffineRun::layout(format)?;
        let width = u32::from(layout.elements);
        let reduction = u32::try_from(reduction).ok()?;
        let elements = lanes.checked_mul(run)?;
        let span = elements.checked_mul(groups)?;
        if span == 0
            || width == 0
            || reduction == 0
            || !width.is_multiple_of(run)
            || !elements.is_multiple_of(width)
            || !reduction.is_multiple_of(span)
        {
            return None;
        }
        let bytes = (elements / width).checked_mul(u32::from(layout.block_bytes))?;
        bytes.checked_mul(reduction / elements)?;
        Some(Self {
            passes: reduction / span,
            elements,
            bytes,
        })
    }
}

/// One wave partitions a reduction into equal groups. Each lane owns
/// consecutive codes in each round, sharing one affine header across rounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AffineStripes {
    /// Lanes that jointly cover one group.
    pub lanes_per_group: u32,
    /// Groups covered simultaneously.
    pub groups_per_wave: u32,
    /// Number of waves for the full reduction.
    pub waves: u32,
    /// Consecutive codes consumed by one lane per round.
    pub run: u32,
    /// Number of rounds under the same scale and bias.
    pub rounds: u32,
}

impl AffineStripes {
    /// Resolve exact coverage from a canonical byte codec and target geometry.
    /// Refuse partial groups, waves, or runs. The caller must separately
    /// obtain permission for scale factoring before changing arithmetic order.
    #[must_use]
    pub fn derive(
        format: NumericFormat,
        reduction: u64,
        lanes: u32,
        run: u32,
        rounds: u32,
    ) -> Option<Self> {
        let layout = AffineRun::layout(format)?;
        let width = u32::from(layout.elements);
        let span = run.checked_mul(rounds)?;
        if layout.contiguous_byte_codes()?.code_bytes != 1
            || lanes == 0
            || span == 0
            || width == 0
            || !width.is_multiple_of(span)
            || reduction == 0
        {
            return None;
        }
        let lanes_per_group = width / span;
        if !lanes.is_multiple_of(lanes_per_group) {
            return None;
        }
        let groups_per_wave = lanes / lanes_per_group;
        let sweep = u64::from(groups_per_wave) * u64::from(width);
        if !reduction.is_multiple_of(sweep) {
            return None;
        }
        Some(Self {
            lanes_per_group,
            groups_per_wave,
            waves: u32::try_from(reduction / sweep).ok()?,
            run,
            rounds,
        })
    }
}

/// Four contiguous unsigned codes with a single affine scale and bias.
/// All addresses and shifts are derived from the same plane as the host decoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AffineRun {
    /// First payload byte within a group.
    pub payload: usize,
    /// Aligned loads making up one four-code run.
    pub unit: RunUnit,
    /// Low bit of each code relative to the start of this run.
    pub shifts: [u32; 4],
    /// Unshifted code mask.
    pub mask: u32,
}

impl AffineRun {
    /// Require the complete canonical description, including both field offsets.
    #[must_use]
    pub fn layout(format: NumericFormat) -> Option<BlockLayout> {
        let NumericFormat::Block(layout) = format else {
            return None;
        };
        let bits = layout.element.low.bits;
        if !run_admits(&format, 4) || !(4 * u32::from(bits)).is_multiple_of(BYTE_BITS) {
            return None;
        }
        let canonical =
            BlockLayout::group_affine(bits, layout.elements, layout.scale.layout).ok()?;
        (canonical == layout).then_some(layout)
    }

    /// The widest in-bounds loads the target supports within a 32-bit word.
    #[must_use]
    pub fn derive(format: NumericFormat, widths: impl Fn(u8) -> bool) -> Option<Self> {
        let layout = Self::layout(format)?;
        let plane = layout.element.low;
        let plan = run_plane(&layout, &plane, 4, |bytes| bytes <= 4 && widths(bytes))?;
        let unit = plan.unit?;
        if u32::from(unit.bytes) * unit.count * BYTE_BITS != 4 * plan.stride_bits {
            return None;
        }
        Some(Self {
            payload: plane.address(0) / 8,
            unit,
            shifts: [0, 1, 2, 3].map(|i| i * plan.stride_bits),
            mask: (1u32 << plane.bits) - 1,
        })
    }

    /// Split an aligned four-code word into two fields per halfword.
    /// Each returned pair is a mask and the inverse power-of-two exponent
    /// to apply to the corresponding activation before multiplication.
    #[must_use]
    pub fn halfword_fields(&self) -> Option<[(u16, u32); 4]> {
        if self.unit.bytes != 4
            || self.unit.count != 1
            || self.mask != u32::from(u8::MAX)
            || self.shifts != [0, 8, 16, 24]
        {
            return None;
        }
        Some(self.shifts.map(|bit| {
            let shift = bit % u16::BITS;
            ((self.mask << shift) as u16, shift)
        }))
    }

    /// Two three-byte runs admit overlapping four-byte reads at offsets
    /// zero and two. Neither read crosses the pair or requires padding.
    #[must_use]
    pub fn paired_word(&self, elements: u16, block_bytes: u16) -> bool {
        self.unit.bytes == 1
            && self.unit.count == 3
            && elements.is_multiple_of(8)
            && elements != 0
            && self.payload.is_multiple_of(2)
            && block_bytes.is_multiple_of(2)
            && self.payload + usize::from(elements / 4) * 3 == usize::from(block_bytes)
    }

    /// Four 24-bit runs fill three aligned words without group padding.
    #[must_use]
    pub fn four_run_words(&self, elements: u16, block_bytes: u16) -> bool {
        self.paired_word(elements, block_bytes)
            && elements.is_multiple_of(16)
            && self.payload.is_multiple_of(4)
            && block_bytes.is_multiple_of(4)
    }

    /// Word index, source shift and activation compensation exponent for
    /// each code in four aligned runs. Only straddling codes move to bit zero.
    #[must_use]
    pub fn word_masks(&self, elements: u16, block_bytes: u16) -> Option<[[(u32, u32, u32); 4]; 4]> {
        if !self.four_run_words(elements, block_bytes)
            || self.shifts != [0, 6, 12, 18]
            || self.mask != 63
        {
            return None;
        }
        Some([0, 1, 2, 3].map(|run| {
            self.shifts.map(|shift| {
                let bit = run * 24 + shift;
                let offset = bit % 32;
                (bit / 32, offset, if offset + 6 > 32 { 0 } else { offset })
            })
        }))
    }

    /// Permission to replace sum(x * (code * scale + bias)) with
    /// scale * sum(x * code) + bias * sum(x). Rounding can differ.
    #[must_use]
    pub fn permits_factoring(policy: crate::NumericPolicy) -> bool {
        crate::admit(policy, crate::NumericRewrite::DequantScaleFactoring).is_ok()
    }
}

#[cfg(test)]
mod affine_run_tests {
    use super::*;
    use crate::{NumericPolicy, float_layout::FloatLayout};
    use crate::decode::HostElement;

    fn scale_layouts(host: NumericFormat) -> impl Iterator<Item = FloatLayout> {
        let word = host.element_layout().expect("scalar accumulator");
        crate::float_layout::NAMED_LAYOUTS.iter()
            .map(|&(layout, _)| layout)
            .filter(move |layout| layout.is_mantissa_prefix_of(&word))
    }

    #[test]
    fn affine_sweep_checks_both_address_spaces_and_every_partition() {
        for bits in [4, 6, 8] {
            let scale = scale_layouts(NumericFormat::host_element()).min_by_key(FloatLayout::width).unwrap();
            let layout = BlockLayout::group_affine(bits, 64, scale).unwrap();
            let codec = NumericFormat::Block(layout);
            for lanes in [8, 16, 32, 64] {
                for groups in [1, 2, 4, 8] {
                    let n = 4096;
                    let plan = AffineSweep::derive(codec, n, lanes, 8, groups).unwrap();
                    let waves = plan.passes * groups;
                    assert_eq!(u64::from(waves * plan.elements), n);
                    let blocks = u32::try_from(n).unwrap() / u32::from(layout.elements);
                    assert_eq!(waves * plan.bytes, blocks * u32::from(layout.block_bytes));
                    assert!(AffineSweep::derive(codec, n - 1, lanes, 8, groups).is_none());
                }
            }
            for (n, lanes, run, groups) in [
                (0, 32, 8, 1),
                (64, 0, 8, 1),
                (64, 32, 0, 1),
                (64, 32, 8, 0),
                (64, 4, 8, 1),
                (256, 32, 8, 2),
                (192, 64, 3, 1),
                (1 << 32, 32, 8, 1),
                (256, u32::MAX, 8, 1),
                (256, 32, 8, u32::MAX),
            ] {
                assert!(AffineSweep::derive(codec, n, lanes, run, groups).is_none());
            }
            if bits == 8 {
                assert!(AffineSweep::derive(codec, (1 << 32) - 256, 32, 8, 1).is_none());
            }
        }
    }

    #[test]
    fn affine_stripes_cover_every_code_once() {
        for width in [32u16, 64, 128] {
            let codec = NumericFormat::Block(
                BlockLayout::group_affine(8, width,
                    scale_layouts(NumericFormat::host_element()).min_by_key(FloatLayout::width).unwrap()
                ).unwrap(),
            );
            for lanes in [8u32, 16, 32, 64] {
                for (run, rounds) in [(4, 4), (8, 2), (16, 1)] {
                    let n = u32::from(width) * lanes;
                    let plan = AffineStripes::derive(codec, n.into(), lanes, run, rounds).unwrap();
                    let mut seen = alloc::vec![false; n as usize];
                    for wave in 0..plan.waves {
                        for lane in 0..lanes {
                            let group = wave * plan.groups_per_wave + lane / plan.lanes_per_group;
                            for part in 0..plan.rounds {
                                let j = (part * plan.lanes_per_group + lane % plan.lanes_per_group)
                                    * plan.run;
                                assert!(j + plan.run <= u32::from(width));
                                for offset in 0..plan.run {
                                    let k = group * u32::from(width) + j + offset;
                                    assert!(!core::mem::replace(&mut seen[k as usize], true));
                                }
                            }
                        }
                    }
                    assert!(seen.iter().all(|v| *v));
                    assert!(
                        AffineStripes::derive(codec, u64::from(n - 1), lanes, run, rounds)
                            .is_none()
                    );
                }
            }
            for (lanes, run, rounds) in [
                (0, 8, 2),
                (7, 8, 2),
                (32, 0, 2),
                (32, 8, 0),
                (32, u32::MAX, 2),
            ] {
                assert!(AffineStripes::derive(codec, 2048, lanes, run, rounds).is_none());
            }
        }
    }

    #[test]
    fn affine_runs_cover_exactly_the_payload() {
        for scale in scale_layouts(NumericFormat::host_element()) {
            for elements in [32, 64, 128] {
                for bits in [2, 3, 4, 5, 6, 8] {
                    let Ok(layout) = BlockLayout::group_affine(bits, elements, scale) else {
                        panic!("valid affine geometry");
                    };
                    let format = NumericFormat::Block(layout);
                    let planned = AffineRun::derive(format, |_| true);
                    if matches!(bits, 3 | 5) {
                        assert!(planned.is_none());
                        continue;
                    }
                    let Some(run) = planned else {
                        panic!("missing {bits}-bit run")
                    };
                    let bytes = usize::from(run.unit.bytes) * run.unit.count as usize;
                    assert_eq!(
                        run.payload + usize::from(elements / 4) * bytes,
                        usize::from(layout.block_bytes)
                    );
                    assert_eq!(run.mask, (1u32 << bits) - 1);
                    assert_eq!(run.paired_word(elements, layout.block_bytes), bits == 6);
                    assert_eq!(run.four_run_words(elements, layout.block_bytes), bits == 6);
                    let fields = run.halfword_fields();
                    assert_eq!(fields.is_some(), bits == 8 && run.unit.bytes == 4);
                    if let Some(fields) = fields {
                        for (i, (mask, shift)) in fields.into_iter().enumerate() {
                            for code in 0..=255u32 {
                                let packed = !(255u32 << (8 * i)) | (code << (8 * i));
                                let half = (packed >> (16 * (i / 2))) as u16;
                                assert_eq!(u32::from(half & mask) >> shift, code);
                            }
                        }
                    }
                    let masks = run.word_masks(elements, layout.block_bytes);
                    assert_eq!(masks.is_some(), bits == 6);
                    if let Some(plan) = masks {
                        for (i, (word, offset, exp)) in plan.into_iter().flatten().enumerate() {
                            for code in 0..64u128 {
                                // Set all neighboring bits to expose mask leakage.
                                let packed = !(63u128 << (6 * i)) | (code << (6 * i));
                                let window = packed >> (32 * word);
                                let value = if exp == offset {
                                    window as u32
                                } else {
                                    assert!(word < 2);
                                    (window >> offset) as u32
                                };
                                let scaled = (value & (run.mask << exp)) as HostElement;
                                assert_eq!(scaled * HostElement::powi(2., -(exp as i32)), code as HostElement);
                            }
                        }
                    }
                    if run.paired_word(elements, layout.block_bytes) {
                        for lane in 0..usize::from(elements / 4) {
                            let start = run.payload + 3 * lane - (lane & 1);
                            assert!(
                                start >= run.payload
                                    && start + 4 <= usize::from(layout.block_bytes)
                            );
                            assert_eq!(start % 2, 0);
                            for (code, shift) in run.shifts.iter().copied().enumerate() {
                                assert_eq!(
                                    (start + (lane & 1)) * 8 + shift as usize,
                                    layout.element.low.address(lane * 4 + code)
                                );
                            }
                        }
                    }
                    for i in 0..usize::from(elements) {
                        let offset = (run.payload + (i / 4) * bytes) * 8;
                        assert_eq!(
                            offset + run.shifts[i % 4] as usize,
                            layout.element.low.address(i)
                        );
                    }
                    assert!(AffineRun::derive(format, |_| false).is_none());
                    let mut changed = layout;
                    changed.min_multiplier = -1;
                    assert!(AffineRun::layout(NumericFormat::Block(changed)).is_none());
                }
            }
        }
    }

    #[test]
    fn factoring_obeys_the_numeric_rewrite_grant() {
        let policy = NumericPolicy::llama_relaxed();
        assert!(AffineRun::permits_factoring(policy));
        assert!(!AffineRun::permits_factoring(
            policy.with_reassociation(false)
        ));
        assert!(!AffineRun::permits_factoring(NumericPolicy::bit_exact()));
    }
}
