//! One lowering per format: a [`DecodePlan`] is derived once from a [`NumericFormat`]'s own
//! description and executed by [`decode_block`] as a per-run loop.
//!
//! The reference semantics are the per-element walker kept under `cfg(test)` in
//! [`crate::decode`] (`value(i) = base(code(i), i) * scale(i) + min(i)`). The plan hoists
//! everything that is constant over a run of consecutive elements out of the element loop: the
//! scale and min term (decoded once per run), the sub-block index rule, the plane address
//! arithmetic (a plane whose address is affine in the lane over a run is `base + lane * stride`;
//! any other keeps the division-free [`crate::block_layout::PlaneCursor`]), the level table
//! (resolved once) and, for a grid, the `2^-unit_shift` multiply folded into the run scale.
//! `2^-k` is exact in binary floating point, so the plan is bit-exact with the walker.
//!
//! The plan holds no `Vec` and borrows only the `'static` tables a [`LevelTable`] already
//! borrows, so it is `Copy` and allocation free. The `widths` predicate given to
//! [`DecodePlan::new`] names which load widths a dialect can spell, and each strided plane
//! records the widest aligned load that stays inside the block.
//!
//! The execution half lives in [`crate::decode_run`]: the one run loop, parameterized by the
//! `crate::decode_run::STRIDED_SHAPES` table resolved here. The value map (`Values`) is the
//! matrix; the run loop is its register gather.
//!
//! Teaching pointer: the stride rule is [`crate::run_plan`]'s `lane_stride_of`/`run_plane`, shared
//! so one derivation serves the host walker and every device dialect.

use crate::block_layout::{BlockLayout, Coded, Field, Plane};
use crate::decode::{
    MAX_SUB_BLOCKS, bits_at, code_at, format_name, geometry_fits, le_code, pieces_code,
    subtracts_min,
};
use crate::error::NumericError;
use crate::float_layout::FloatLayout;
use crate::format::{LevelTable, NumericFormat};
use crate::run_plan::{RunUnit, first_moving_digit, gcd, run_plane};

// the run loop lives in `decode_run`; these are its public surface, re-exported so the one
// `decode_plan` module remains the caller's single entry point
pub use crate::decode_run::{Executor, LaneOps, decode_block, decode_payload};

/// How a plane is read over a run of lanes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlaneAccess {
    pub plane: Plane,
    /// `Some(stride)` when `address(start + lane) = address(start) + lane * stride` for every
    /// run start; `None` keeps the division-free cursor.
    pub lane_stride: Option<u32>,
    /// The widest aligned load the width predicate admits that never reads past the block, for a
    /// strided plane.
    pub unit: Option<RunUnit>,
}

/// Fewest lanes a sub-run must hold for its planes' addresses to be derived once per sub-run
/// instead of stepped per lane by the cursor.
pub(crate) const MIN_CODE_GROUP: usize = 8;

// the sub-run length over which every code plane is linear in the lane: no lane of a sub-run
// carries into the plane's next digit
fn code_group(coded: &Coded, run_len: usize) -> usize {
    [Some(&coded.low), coded.high.as_ref()]
        .into_iter()
        .flatten()
        .filter_map(first_moving_digit)
        .fold(run_len, |group, digit| {
            gcd(group as u32, u32::from(digit.radix)) as usize
        })
}

impl PlaneAccess {
    fn new(layout: &BlockLayout, plane: &Plane, count: u16, widths: &impl Fn(u8) -> bool) -> Self {
        let planned = run_plane(layout, plane, count, widths);
        Self {
            plane: *plane,
            lane_stride: planned.map(|plan| plan.stride_bits),
            unit: planned.and_then(|plan| plan.unit),
        }
    }
}

/// Bit addresses of one sub-block-indexed coded value, resolved once per plan.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CodedAddresses {
    low: [u32; MAX_SUB_BLOCKS],
    high: [u32; MAX_SUB_BLOCKS],
}

impl CodedAddresses {
    pub(crate) fn new(coded: &Coded, count: usize) -> Self {
        let mut addresses = Self {
            low: [0; MAX_SUB_BLOCKS],
            high: [0; MAX_SUB_BLOCKS],
        };
        for sub_block in 0..count.min(MAX_SUB_BLOCKS) {
            addresses.low[sub_block] = coded.low.address(sub_block) as u32;
            if let Some(high) = &coded.high {
                addresses.high[sub_block] = high.address(sub_block) as u32;
            }
        }
        addresses
    }

    #[inline(always)]
    pub(crate) fn code(&self, coded: &Coded, sub_block: usize, block: &[u8]) -> u32 {
        if coded.packed_radix > 1 {
            return code_at(coded, sub_block, block);
        }
        let low = bits_at(block, self.low[sub_block] as usize, coded.low.bits);
        match &coded.high {
            Some(high) => {
                low | (bits_at(block, self.high[sub_block] as usize, high.bits) << coded.low.bits)
            }
            None => low,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct SubPlan {
    pub(crate) scale_multiplier: i16,
    pub(crate) scale: Coded,
    pub(crate) scale_addresses: CodedAddresses,
    pub(crate) min: Option<(Coded, CodedAddresses)>,
}

/// The code table of a grid: one entry per lane group.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Grid {
    Narrow(&'static [u32]),
    Wide(&'static [u64]),
}

impl Grid {
    pub(crate) fn entry(&self, code: usize) -> Option<u64> {
        match self {
            Self::Narrow(grid) => grid.get(code).map(|entry| u64::from(*entry)),
            Self::Wide(grid) => grid.get(code).copied(),
        }
    }

    // direct index: the plan proves the code range fits, so the bounds check is against the
    // compile-time slice length and the error path is gone
    pub(crate) fn index(&self, code: usize) -> u64 {
        match self {
            Self::Narrow(grid) => u64::from(grid[code]),
            Self::Wide(grid) => grid[code],
        }
    }

    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Narrow(grid) => grid.len(),
            Self::Wide(grid) => grid.len(),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct SignPlan {
    pub(crate) access: PlaneAccess,
    pub(crate) table: Option<&'static [u8]>,
    // the row index is the same for all eight elements of a group
    pub(crate) shared: bool,
}

/// What a code is worth before the run's scale, resolved once.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Values {
    Affine {
        multiplier: i16,
        bias: i16,
    },
    Ladder {
        count: u32,
        zero_point: i32,
        step: i32,
    },
    Explicit(&'static [i8]),
    Signed {
        grid: Grid,
        lanes: usize,
        sign: SignPlan,
        // the grid entry is the same for every element of a lane group
        shared: bool,
    },
    Delta {
        grid: &'static [u64],
        delta: PlaneAccess,
        unit: i16,
        shift: u8,
        shared: bool,
    },
}

/// The lowered block of a [`DecodePlan`]: opaque, reached through [`DecodePlan::executor`].
#[derive(Debug, Clone, Copy)]
pub struct BlockPlan {
    pub(crate) layout: BlockLayout,
    pub(crate) run_len: usize,
    pub(crate) runs: usize,
    pub(crate) subtracts_min: bool,
    pub(crate) min_multiplier: u8,
    pub(crate) low: PlaneAccess,
    pub(crate) high: Option<PlaneAccess>,
    // Lanes in a sub-run over which every code plane's address is linear: the gcd of the run
    // length and each plane's first moving radix. A run is cut into sub-runs of this many lanes.
    pub(crate) code_group: usize,
    pub(crate) values: Values,
    // `2^-unit_shift` folded into the run scale: exact, so the product's bits do not change
    pub(crate) scale_fold: Option<u8>,
    pub(crate) sub: Option<SubPlan>,
}

/// A format lowered once. See the module docs.
#[derive(Debug, Clone, Copy)]
pub struct DecodePlan {
    pub(crate) format: NumericFormat,
    pub(crate) block: Option<BlockPlan>,
}

// the widths a dialect spells as one four-bit mask: the key a lowered plan is cached under
#[cfg(feature = "std")]
fn width_mask(widths: &impl Fn(u8) -> bool) -> u8 {
    let mut mask = 0u8;
    for (bit, bytes) in [1u8, 2, 4, 8].into_iter().enumerate() {
        if widths(bytes) {
            mask |= 1 << bit;
        }
    }
    mask
}

// A lowering is a pure function of the description and the dialect's widths, so the same plan is
// rebuilt on every call unless it is kept. This is the cache a work-stealing decode asks for when
// it loads the same model again: one plan per (description, widths) on this thread.
#[cfg(feature = "std")]
mod lowering_cache {
    use super::{DecodePlan, NumericFormat};
    use std::cell::RefCell;

    thread_local! {
        static CACHE: RefCell<Vec<(NumericFormat, u8, DecodePlan)>> = const { RefCell::new(Vec::new()) };
    }

    pub fn get(format: &NumericFormat, widths: u8) -> Option<DecodePlan> {
        CACHE.with(|cache| {
            cache
                .borrow()
                .iter()
                .find(|(known, mask, _)| known == format && *mask == widths)
                .map(|entry| entry.2)
        })
    }

    pub fn put(format: &NumericFormat, widths: u8, plan: DecodePlan) {
        CACHE.with(|cache| cache.borrow_mut().push((*format, widths, plan)));
    }
}

pub(crate) fn unsound(format: &NumericFormat, reason: &'static str) -> NumericError {    NumericError::InvalidGeometry {
        format: format_name(format),
        reason,
    }
}

// a plane whose first moving digit never moves the address inside a lane group names one value
// for the whole group
fn constant_over(plane: &Plane, group: usize) -> bool {
    match plane.digits.iter().find(|digit| digit.radix > 1) {
        Some(digit) => digit.stride_bits == 0 && usize::from(digit.radix).is_multiple_of(group),
        None => true,
    }
}

fn lane_group(run_len: usize, group: usize) -> usize {
    if group > 0 && run_len.is_multiple_of(group) {
        group
    } else {
        1
    }
}

impl DecodePlan {
    /// Lowers `format`. Runs the geometry check once; every later [`decode_block`] indexes bytes
    /// directly on the strength of it.
    ///
    /// `widths` says which unsigned load widths (in bytes: 8, 4, 2, 1) the executing dialect can
    /// spell; the host walker reads bytes and ignores the chosen units.
    ///
    /// # Errors
    /// [`NumericError::InvalidGeometry`] and the codec-domain errors of the geometry check,
    /// exactly as [`crate::decode_blocks`] reports them.
    pub fn new(format: &NumericFormat, widths: impl Fn(u8) -> bool) -> Result<Self, NumericError> {
        #[cfg(feature = "std")]
        let key = width_mask(&widths);
        #[cfg(feature = "std")]
        if let Some(plan) = lowering_cache::get(format, key) {
            return Ok(plan);
        }
        geometry_fits(format)?;
        let block = match format {
            NumericFormat::Scalar(_) => None,
            NumericFormat::Block(layout) => Some(plan_block(format, layout, None, &widths)?),
            NumericFormat::Levels(levels) => Some(plan_block(
                format,
                &levels.layout,
                Some(&levels.levels),
                &widths,
            )?),
        };
        let plan = Self {
            format: *format,
            block,
        };
        #[cfg(feature = "std")]
        lowering_cache::put(format, key, plan);
        Ok(plan)
    }

    /// The plan bound to `ops`, with the code table built (an affine code of at most eight bits):
    /// keep it across the blocks of a row or payload and call [`Executor::decode_block`]. `None`
    /// for a scalar format, which has no block plan.
    #[must_use]
    pub fn executor<'run, Real, Decode, FromInt, MulAdd, MinTerm, ScaledSub>(
        &'run self,
        ops: &'run LaneOps<Decode, FromInt, MulAdd, MinTerm, ScaledSub>,
    ) -> Option<Executor<'run, Real, Decode, FromInt, MulAdd, MinTerm, ScaledSub>>
    where
        Real: Copy
            + core::ops::Mul<Output = Real>
            + core::ops::Sub<Output = Real>
            + core::ops::Neg<Output = Real>
            + core::ops::Div<Output = Real>,
        Decode: Fn(u32, FloatLayout) -> Real,
        FromInt: Fn(i32) -> Real,
        MulAdd: Fn(Real, Real, Real) -> Real,
        MinTerm: Fn(Real, Real) -> Real,
        ScaledSub: Fn(Real, Real, Real) -> Real,
    {
        self.block
            .as_ref()
            .map(|block_plan| Executor::new(&self.format, block_plan, ops, true))
    }

    /// The format this plan lowers.
    #[must_use]
    pub const fn format(&self) -> &NumericFormat {
        &self.format
    }

    /// The access of the element code's low plane; `None` for a scalar.
    #[must_use]
    pub fn low_plane(&self) -> Option<&PlaneAccess> {
        self.block.as_ref().map(|plan| &plan.low)
    }

    /// Whether a run decodes through the per-sub-run strided loop instead of the per-element
    /// reader path: an affine code map over planes that are linear in sub-runs of at least
    /// `MIN_CODE_GROUP` lanes.
    #[must_use]
    pub fn strided_codes(&self) -> bool {
        self.block.as_ref().is_some_and(|plan| {
            matches!(plan.values, Values::Affine { .. })
                && plan.layout.element.packed_radix <= 1
                && plan.code_group >= MIN_CODE_GROUP
        })
    }

    /// Consecutive elements that share one scale and min term; `None` for a scalar.
    #[must_use]
    pub fn run_len(&self) -> Option<usize> {
        self.block.as_ref().map(|plan| plan.run_len)
    }
}

fn plan_block(
    format: &NumericFormat,
    layout: &BlockLayout,
    table: Option<&LevelTable>,
    widths: &impl Fn(u8) -> bool,
) -> Result<BlockPlan, NumericError> {
    let run_len = layout.sub.map_or_else(
        || usize::from(layout.run_elements()),
        |sub| usize::from(layout.elements / sub.count),
    );
    let runs = usize::from(layout.elements) / run_len.max(1);
    let count = run_len as u16;
    let coded = &layout.element;
    let low = PlaneAccess::new(layout, &coded.low, count, widths);
    let high = coded
        .high
        .as_ref()
        .map(|plane| PlaneAccess::new(layout, plane, count, widths));
    let codes_constant = |group: usize| {
        coded.packed_radix <= 1
            && constant_over(&coded.low, group)
            && coded
                .high
                .as_ref()
                .is_none_or(|plane| constant_over(plane, group))
    };
    let (values, scale_fold) = match table {
        None => (
            Values::Affine {
                multiplier: layout.multiplier,
                bias: coded.bias,
            },
            None,
        ),
        Some(table) => lower_levels(format, layout, table, count, widths, &codes_constant)?,
    };
    Ok(BlockPlan {
        layout: *layout,
        run_len,
        runs,
        subtracts_min: subtracts_min(layout),
        min_multiplier: layout.min_multiplier.unsigned_abs(),
        low,
        high,
        code_group: code_group(coded, run_len),
        values,
        scale_fold,
        sub: layout.sub.map(|sub| SubPlan {
            scale_multiplier: sub.scale_multiplier,
            scale: sub.scale,
            scale_addresses: CodedAddresses::new(&sub.scale, usize::from(sub.count)),
            min: sub
                .min
                .map(|min| (min, CodedAddresses::new(&min, usize::from(sub.count)))),
        }),
    })
}

// a shift the sixteen-bit unit `2^shift` can hold; the reciprocal is formed at decode time
fn checked_shift(format: &NumericFormat, shift: u8) -> Result<u8, NumericError> {
    1u16.checked_shl(u32::from(shift))
        .map(|_| shift)
        .ok_or_else(|| unsound(format, "a level shift wider than a sixteen-bit unit"))
}

fn lower_levels(
    format: &NumericFormat,
    layout: &BlockLayout,
    table: &LevelTable,
    count: u16,
    widths: &impl Fn(u8) -> bool,
    codes_constant: &impl Fn(usize) -> bool,
) -> Result<(Values, Option<u8>), NumericError> {
    let run_len = usize::from(count);
    let sign_plan = |sign: &Plane, table: Option<&'static [u8]>| SignPlan {
        access: PlaneAccess::new(layout, sign, count, widths),
        table,
        shared: table.is_some() && constant_over(sign, 8),
    };
    Ok(match *table {
        LevelTable::Linear {
            count: levels,
            zero_point,
            step,
        } => (
            Values::Ladder {
                count: u32::from(levels),
                zero_point: i32::from(zero_point),
                step: i32::from(step),
            },
            None,
        ),
        LevelTable::Explicit(values) => (Values::Explicit(values), None),
        LevelTable::SignedGrid {
            grid,
            lanes,
            sign,
            sign_table,
            unit_shift,
        } => {
            let group = lane_group(run_len, usize::from(lanes));
            (
                Values::Signed {
                    grid: Grid::Narrow(grid),
                    lanes: usize::from(lanes),
                    sign: sign_plan(&sign, sign_table),
                    shared: group > 1 && codes_constant(group),
                },
                Some(checked_shift(format, unit_shift)?),
            )
        }
        LevelTable::SignedGrid64 {
            grid,
            sign,
            sign_table,
            unit_shift,
        } => {
            let group = lane_group(run_len, 8);
            (
                Values::Signed {
                    grid: Grid::Wide(grid),
                    lanes: 8,
                    sign: sign_plan(&sign, sign_table),
                    shared: group > 1 && codes_constant(group),
                },
                Some(checked_shift(format, unit_shift)?),
            )
        }
        LevelTable::DeltaGrid {
            grid,
            delta,
            delta_shift,
        } => {
            // |level| * 2^shift + 1 must fit the i16 numerator the walker forms
            if delta_shift > 7 {
                return Err(unsound(
                    format,
                    "a delta shift the i16 numerator cannot hold",
                ));
            }
            let group = lane_group(run_len, 8);
            (
                Values::Delta {
                    grid,
                    delta: PlaneAccess::new(layout, &delta, count, widths),
                    unit: 1i16 << delta_shift,
                    shift: checked_shift(format, delta_shift)?,
                    shared: group > 1 && codes_constant(group),
                },
                None,
            )
        }
    })
}

/// A stored scale or min: the layout's value of its bits, or one for a field of no bits.
#[inline(always)]
pub(crate) fn field_with<Real, Decode, FromInt, MulAdd, MinTerm, ScaledSub>(
    ops: &LaneOps<Decode, FromInt, MulAdd, MinTerm, ScaledSub>,
    field: &Field,
    block: &[u8],
) -> Real
where
    Decode: Fn(u32, FloatLayout) -> Real,
    FromInt: Fn(i32) -> Real,
{
    let width = usize::from(field.layout.width());
    if width == 0 {
        return (ops.from_int)(1);
    }
    let code = match &field.pieces {
        Some(pieces) => pieces_code(pieces, width, block),
        None => {
            let offset = usize::from(field.byte_offset);
            le_code(&block[offset..offset + width.div_ceil(8)])
        }
    };
    (ops.decode)(code, field.layout)
}

/// A code through its layout, multiplied and biased: the affine map of an element code and of a
/// sub-block scale or min code alike.
#[inline(always)]
pub(crate) fn affine_with<Real, Decode, FromInt, MulAdd, MinTerm, ScaledSub>(
    ops: &LaneOps<Decode, FromInt, MulAdd, MinTerm, ScaledSub>,
    coded: &Coded,
    multiplier: i16,
    code: u32,
) -> Real
where
    Real: core::ops::Mul<Output = Real> + core::ops::Sub<Output = Real>,
    Decode: Fn(u32, FloatLayout) -> Real,
    FromInt: Fn(i32) -> Real,
{
    (ops.decode)(code, coded.code) * (ops.from_int)(i32::from(multiplier))
        - (ops.from_int)(i32::from(coded.bias))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode::{ValueMap, walk};
    use crate::decode_run::{CodeShape, NARROW_LANE_BLOCK, STRIDED_SHAPES};
    use crate::float_layout_codec;
    use crate::run_plan::lane_stride;

    struct SplitMix(u64);

    impl SplitMix {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut mixed = self.0;
            mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            mixed ^ (mixed >> 31)
        }
    }

    #[test]
    fn plan_matches_the_reference_walker_bit_for_bit_on_every_format() {
        // the per-element walker: a scalar through the codec, every other arm through `walk`
        let reference = |format: &NumericFormat,
                         block: &[u8],
                         out: &mut [_]|
         -> Result<(), NumericError> {
            match format {
                NumericFormat::Scalar(layout) => {
                    out[0] = float_layout_codec::decode(le_code(block), *layout);
                    Ok(())
                }
                NumericFormat::Block(layout) => walk(format, layout, ValueMap::Affine, block, out),
                NumericFormat::Levels(levels) => walk(
                    format,
                    &levels.layout,
                    ValueMap::Levels(&levels.levels),
                    block,
                    out,
                ),
            }
        };
        let ops = LaneOps {
            decode: float_layout_codec::decode,
            from_int: |value: i32| value as _,
            mul_add: crate::fused::mul_add,
            min_term: crate::fused::min_term,
            scaled_sub: crate::fused::scaled_sub,
        };
        let mut compared = 0usize;
        let mut tables_checked = 0usize;
        let mut decoded = 0usize;
        let mut refused = 0usize;
        for format in NumericFormat::ALL {
            let plan = DecodePlan::new(&format, |_| true).expect("every shipped format plans");
            let bytes = usize::from(format.bytes_per_block());
            let elements = usize::from(format.elements_per_block());
            let mut generator = SplitMix(0x5eed ^ format.tag().map_or(0, u64::from));
            for _ in 0..256 {
                let payload: [u8; 512] = core::array::from_fn(|_| generator.next() as u8);
                let block = &payload[..bytes];
                let mut expected = [0.0; 512];
                let mut actual = [0.0; 512];
                let reference = reference(&format, block, &mut expected[..elements]);
                let planned = decode_block(&plan, block, &mut actual[..elements], &ops);
                assert_eq!(planned, reference, "{}", format_name(&format));
                // the executor's tabulated path decodes the same bits as the per-call path
                let mut tabulated = [0.0; 512];
                let through_table = match plan.executor(&ops) {
                    Some(executor) => {
                        tables_checked += 1;
                        executor.decode_block(block, &mut tabulated[..elements])
                    }
                    None => decode_block(&plan, block, &mut tabulated[..elements], &ops),
                };
                assert_eq!(
                    through_table,
                    reference,
                    "{} (executor)",
                    format_name(&format)
                );
                if reference.is_ok() {
                    assert!(
                        expected[..elements]
                            .iter()
                            .zip(&tabulated[..elements])
                            .all(|(left, right)| left.to_bits() == right.to_bits()),
                        "{} executor bits",
                        format_name(&format)
                    );
                    decoded += 1;
                    for (index, (left, right)) in expected[..elements]
                        .iter()
                        .zip(&actual[..elements])
                        .enumerate()
                    {
                        assert_eq!(
                            left.to_bits(),
                            right.to_bits(),
                            "{} element {index}",
                            format_name(&format)
                        );
                    }
                } else {
                    refused += 1;
                }
                compared += 1;
            }
        }
        assert_eq!(compared, NumericFormat::ALL.len() * 256);
        assert!(decoded > 0, "no payload decoded");
        assert!(tables_checked > 0, "no executor decoded");
        assert_eq!(decoded + refused, compared);
    }

    // the (width, stride) pairs of every strided plane in the shipped descriptions, read back
    // from the plans: the const-generic run's instantiations must be exactly this set, and every
    // such group must be a whole number of lane blocks so none falls to the runtime loop
    #[test]
    fn the_const_run_shapes_are_exactly_the_strided_shapes_of_the_shipped_formats() {
        let mut observed: Vec<CodeShape> = Vec::new();
        let mut strided_formats = 0usize;
        for format in NumericFormat::ALL {
            let plan = DecodePlan::new(&format, |_| true).expect("every shipped format plans");
            let Some(block) = plan.block.as_ref().filter(|_| plan.strided_codes()) else {
                continue;
            };
            strided_formats += 1;
            assert!(
                block.code_group.is_multiple_of(NARROW_LANE_BLOCK),
                "{} sub-run of {} lanes",
                format_name(&format),
                block.code_group
            );
            let shape = |access: &PlaneAccess| (access.plane.bits, lane_stride(&access.plane));
            let pair = (shape(&block.low), block.high.as_ref().map(shape));
            if !observed.contains(&pair) {
                observed.push(pair);
            }
        }
        assert!(strided_formats > 0, "no strided format");
        for pair in &observed {
            assert!(STRIDED_SHAPES.contains(pair), "{pair:?} is not instantiated");
        }
        for pair in &STRIDED_SHAPES {
            assert!(
                observed.contains(pair),
                "{pair:?} is instantiated but no format has it"
            );
        }
    }

    #[test]
    fn a_byte_plane_run_is_strided_and_a_nibble_split_run_keeps_the_cursor() {
        let q8 = DecodePlan::new(&NumericFormat::Block(BlockLayout::Q8_0), |_| true)
            .expect("q8_0 plans");
        let q4 = DecodePlan::new(&NumericFormat::Block(BlockLayout::Q4_0), |_| true)
            .expect("q4_0 plans");
        assert_eq!(
            q8.low_plane().and_then(|access| access.lane_stride),
            Some(8)
        );
        assert_eq!(q4.low_plane().and_then(|access| access.lane_stride), None);
        assert_eq!(q4.run_len(), Some(32));
    }

    #[test]
    fn a_dialect_with_no_wide_loads_gets_byte_units_or_none() {
        let q8 = DecodePlan::new(&NumericFormat::Block(BlockLayout::Q8_0), |bytes| bytes == 1)
            .expect("q8_0 plans");
        let unit = q8.low_plane().and_then(|access| access.unit);
        assert_eq!(unit.map(|unit| unit.bytes), Some(1));
    }
}
