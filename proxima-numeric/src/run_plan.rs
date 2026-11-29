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
