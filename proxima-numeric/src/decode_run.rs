//! The one run loop a [`crate::decode_plan::DecodePlan`] lowers to: `for lane { code =
//! extract(shape); base = value_map[code]; out = scale * base + min }`. The shape (code
//! extraction width and stride, low and high plane, and the value-map arm) is resolved once by
//! the plan; this module executes it.
//!
//! The per-element reference semantics live in [`crate::decode`]'s `walk`, the bit-exact oracle
//! every loop here is checked against. The value map is the plan's `Values` matrix; the run
//! loop is its register gather, never a materialized one-hot.
//!
//! Teaching pointer: `const_run` is the const-generic realization of `walk`'s
//! `base(code) * scale + min`, one instantiation per shipped strided shape (the single
//! `STRIDED_SHAPES` table), so the compiler still emits the unrolled single-multiply code.

use crate::block_layout::{Coded, Field, Plane, PlaneCursor};
use crate::decode::{bits_at, format_name, le_code, packed_radix_code};
use crate::decode_plan::{
    BlockPlan, DecodePlan, Grid, PlaneAccess, SignPlan, Values, affine_with, field_with, unsound,
};
use crate::error::NumericError;
use crate::float_layout::{FloatLayout, SignEncoding};
use crate::format::NumericFormat;
use crate::run_plan::lane_stride;

/// A plane read over consecutive elements: `base + lane * stride` when strided over the run, the
/// division-free odometer otherwise.
#[derive(Debug, Clone, Copy)]
struct Reader {
    access: PlaneAccess,
    cursor: PlaneCursor,
    base: usize,
}

impl Reader {
    fn new(access: &PlaneAccess) -> Self {
        Self {
            access: *access,
            cursor: access.plane.cursor(),
            base: 0,
        }
    }

    fn begin_run(&mut self, start: usize) {
        if self.access.lane_stride.is_some() {
            self.base = self.access.plane.address(start);
        }
    }

    #[inline(always)]
    fn take(&mut self, lane: usize) -> usize {
        match self.access.lane_stride {
            Some(stride) => self.base + lane * stride as usize,
            None => {
                let address = self.cursor.address();
                self.cursor.advance();
                address
            }
        }
    }
}

#[inline(always)]
fn read_bits(block: &[u8], address: usize, bits: u8) -> u32 {
    if bits > 8 {
        return bits_at(block, address, bits);
    }
    let shift = address % 8;
    let byte = address / 8;
    let mut value = u32::from(block[byte]) >> shift;
    if shift + usize::from(bits) > 8 {
        value |= u32::from(block[byte + 1]) << (8 - shift);
    }
    value & ((1u32 << bits) - 1)
}

/// Widest lanes a const-generic run extracts and converts together: a whole-byte-stride plane
/// reads sixteen bytes as one window, and one load feeds sixteen converts.
const WIDE_LANE_BLOCK: usize = 16;

/// The block a code group narrower than [`WIDE_LANE_BLOCK`] uses.
pub(crate) const NARROW_LANE_BLOCK: usize = 8;

/// A code's planes as (width, lane stride): the low plane, then the high plane when it has one.
pub(crate) type CodeShape = ((u8, usize), Option<(u8, usize)>);

/// The strided shapes of the shipped formats. The one list: the `shape_run` dispatch below reads
/// these rows by index, and the census test reads this same table back from `NumericFormat::ALL`,
/// so a shape cannot drift out of the const path without the test noticing.
pub(crate) const STRIDED_SHAPES: [CodeShape; 8] = [
    ((2, 8), None),
    ((2, 8), Some((1, 8))),
    ((4, 8), None),
    ((4, 8), Some((1, 8))),
    ((4, 8), Some((2, 8))),
    ((4, 8), Some((1, 1))),
    ((8, 8), None),
    ((6, 6), None),
];

// `read_bits` for a width known at compile time (at most eight bits): the mask is a constant
#[inline(always)]
fn read_const<const BITS: u32>(block: &[u8], address: usize) -> u32 {
    let shift = address % 8;
    let byte = address / 8;
    let mut value = u32::from(block[byte]) >> shift;
    if shift as u32 + BITS > 8 {
        value |= u32::from(block[byte + 1]) << (8 - shift);
    }
    value & ((1u32 << BITS) - 1)
}

// lane `lane` of a plane at `base`: a whole-byte stride keeps every lane at the same bit shift
// within its byte, so the shift is the base's and the spill into the next byte is decided by
// constants and that one shift
#[inline(always)]
fn read_lane<const BITS: u32, const STRIDE: usize>(block: &[u8], base: usize, lane: usize) -> u32 {
    if !STRIDE.is_multiple_of(8) {
        return read_const::<BITS>(block, base + lane * STRIDE);
    }
    let shift = base % 8;
    let byte = base / 8 + lane * (STRIDE / 8);
    let mut value = u32::from(block[byte]) >> shift;
    if shift as u32 + BITS > 8 {
        value |= u32::from(block[byte + 1]) << (8 - shift);
    }
    value & ((1u32 << BITS) - 1)
}

// The codes of lane step `step`: a whole-byte-stride plane reads its `BLOCK` bytes as one window,
// a sub-byte-stride plane whose whole block fits a word reads one word, and both extract every
// lane with a constant shift so the loops have no bounds check and the compiler widens them.
#[inline(always)]
fn read_lanes<const BITS: u32, const STRIDE: usize, const BLOCK: usize>(
    block: &[u8],
    base: usize,
    step: usize,
) -> [u32; BLOCK] {
    let mask = (1u32 << BITS) - 1;
    let first_bit = base + step * BLOCK * STRIDE;
    if STRIDE == 8 && base % 8 + BITS as usize <= 8 {
        let shift = (base % 8) as u32;
        let first = first_bit / 8;
        if let Some(window) = block.get(first..first + BLOCK) {
            let mut codes = [0u32; BLOCK];
            for (code, byte) in codes.iter_mut().zip(window) {
                *code = (u32::from(*byte) >> shift) & mask;
            }
            return codes;
        }
    }
    if STRIDE < 8 && (BLOCK as u32 - 1) * STRIDE as u32 + BITS + 7 <= 64 {
        let first = first_bit / 8;
        let offset = (first_bit % 8) as u32;
        if let Some(bytes) = block.get(first..first + 8) {
            let word = u64::from_le_bytes([
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ]) >> offset;
            let mut codes = [0u32; BLOCK];
            for (lane, code) in codes.iter_mut().enumerate() {
                *code = (word >> (lane * STRIDE)) as u32 & mask;
            }
            return codes;
        }
    }
    let mut codes = [0u32; BLOCK];
    for (offset, code) in codes.iter_mut().enumerate() {
        *code = read_lane::<BITS, STRIDE>(block, base, step * BLOCK + offset);
    }
    codes
}

// bits a grid plane's address advances per lane group: the group-constant digits have stride zero
// (`shared` means the first moving digit never moves within the group), so the first stride-bearing
// digit's stride is the step, read from the plane's own digits rather than any format
#[inline(always)]
fn group_step(plane: &Plane) -> usize {
    plane
        .digits
        .iter()
        .find(|digit| digit.radix > 1 && digit.stride_bits > 0)
        .map_or(0, |digit| usize::from(digit.stride_bits))
}

// bits a sign plane's address advances per eight elements, when the address is affine in the
// eight-element group: exactly one moving digit and the group aligns with its divisor. `None`
// falls back to `Plane::address` per group (iq3_xxs has a second moving digit that wraps).
fn sign_group_stride(plane: &Plane) -> Option<usize> {
    let mut moving = plane
        .digits
        .iter()
        .filter(|digit| digit.radix > 1 && digit.stride_bits > 0);
    let stride = usize::from(moving.next()?.stride_bits);
    if moving.next().is_some() {
        return None;
    }
    let below = plane
        .digits
        .iter()
        .take_while(|digit| digit.radix > 1 && digit.stride_bits == 0)
        .map(|digit| usize::from(digit.radix))
        .product::<usize>();
    (8usize.is_multiple_of(below)).then_some(8 / below * stride)
}

struct Readers {
    low: Reader,
    high: Option<Reader>,
    side: Option<Reader>,
}

// the grid entry and sign row last read: they hold across a lane group
struct Held {
    entry: u64,
    row: u8,
}

impl BlockPlan {
    pub(crate) fn side_access(&self) -> Option<&PlaneAccess> {
        match &self.values {
            Values::Signed { sign, .. } => Some(&sign.access),
            Values::Delta { delta, .. } => Some(delta),
            _ => None,
        }
    }
}

/// The element-type operations a decode needs beyond the field operators. Like
/// [`crate::fit_scalar::FitOps`], the element type is the caller's: a call site that already names
/// its output slice builds the one value from [`crate::float_layout_codec::decode`] and the
/// [`crate::fused`] rules, and the element type is inferred from those function items.
///
/// Each field is generic over its own callable instead of being a `fn` pointer. A function item is
/// a zero-sized type, so `decode_block` monomorphizes per call site and every `ops.decode`,
/// `ops.mul_add` and the rest is a direct call the compiler can inline into the lane loop; a
/// stored `fn` pointer is an indirect call per element and blocks that. No trait is needed (the
/// bounds are the standard `Fn` family), so no `impl` names the element type.
#[derive(Clone, Copy)]
pub struct LaneOps<Decode, FromInt, MulAdd, MinTerm, ScaledSub> {
    /// A code through its scalar layout: `Fn(u32, FloatLayout) -> Real`.
    pub decode: Decode,
    /// A small integer as an element, for every constant and level a plan holds:
    /// `Fn(i32) -> Real`.
    pub from_int: FromInt,
    /// `factor * scale + min`, fused where the target fuses ([`crate::fused::mul_add`]).
    pub mul_add: MulAdd,
    /// A sub-block's min term ([`crate::fused::min_term`]).
    pub min_term: MinTerm,
    /// `scale * code - term` ([`crate::fused::scaled_sub`]).
    pub scaled_sub: ScaledSub,
}

/// A block format's [`DecodePlan`] bound to the operations of one element type: the constants
/// and, for an affine code of at most eight bits, the table of every code's value, built once.
/// [`DecodePlan::executor`] makes one; keep it across the blocks of a row or payload so the table
/// is built once, then call [`Executor::decode_block`] per block.
pub struct Executor<'run, Real, Decode, FromInt, MulAdd, MinTerm, ScaledSub> {
    format: NumericFormat,
    plan: &'run BlockPlan,
    ops: &'run LaneOps<Decode, FromInt, MulAdd, MinTerm, ScaledSub>,
    min_multiplier: Real,
    multiplier: Real,
    bias: Real,
    // `2^-shift` of a grid: folded into the run scale (signed) or multiplied into the level (delta)
    inverse: Option<Real>,
    // `table[code] = decode(code) * multiplier - bias`, the walker's own expression, for an affine
    // code of at most `TABLE_CODE_BITS` bits: the lane then extracts, looks up and combines
    table: Option<[Real; 1 << TABLE_CODE_BITS]>,
    // a unit-step integer code layout: the code's value is `(code << shift) as i32 >> shift`
    // (shift zero for an unsigned layout), so a lane converts and multiplies instead of gathering
    integer_shift: Option<u32>,
    // the offset-binary bias of an integer code whose multiplier is one: `decode(code) - bias` is
    // the exact integer `sign_extend(code) - bias`, so the lane subtracts before the single
    // convert instead of multiplying by one and subtracting in the float domain
    integer_offset: Option<i32>,
    // whether the integer code is two's complement, so its lane sign-extends before the convert
    integer_signed: bool,
    // whether two code groups share one byte window (the pair path), decided once per executor
    pair_share: bool,
}

/// Widest affine code a plan tabulates: every code of at most this many bits has its value
/// computed once per executor.
const TABLE_CODE_BITS: u32 = 8;

impl<Real, Decode, FromInt, MulAdd, MinTerm, ScaledSub> core::ops::Deref
    for Executor<'_, Real, Decode, FromInt, MulAdd, MinTerm, ScaledSub>
{
    type Target = BlockPlan;

    fn deref(&self) -> &BlockPlan {
        self.plan
    }
}

impl<'run, Real, Decode, FromInt, MulAdd, MinTerm, ScaledSub>
    Executor<'run, Real, Decode, FromInt, MulAdd, MinTerm, ScaledSub>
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
    pub(crate) fn new(
        format: &NumericFormat,
        plan: &'run BlockPlan,
        ops: &'run LaneOps<Decode, FromInt, MulAdd, MinTerm, ScaledSub>,
        tabulate: bool,
    ) -> Self {
        let make = |value: i32| (ops.from_int)(value);
        let (multiplier, bias) = match plan.values {
            Values::Affine { multiplier, bias } => {
                (make(i32::from(multiplier)), make(i32::from(bias)))
            }
            _ => (make(0), make(0)),
        };
        let coded = &plan.layout.element;
        let code_bits =
            u32::from(coded.low.bits) + coded.high.map_or(0, |high| u32::from(high.bits));
        let narrow_affine = matches!(plan.values, Values::Affine { .. })
            && coded.packed_radix <= 1
            && code_bits <= TABLE_CODE_BITS;
        let integer_shift = (narrow_affine
            && coded.code.is_integer()
            && u32::from(coded.code.width()) >= code_bits
            && matches!(
                coded.code.sign,
                SignEncoding::Absent | SignEncoding::TwosComplement
            ))
        .then(|| match coded.code.sign {
            SignEncoding::TwosComplement => u32::BITS - u32::from(coded.code.width()),
            _ => 0,
        });
        let table = (tabulate && narrow_affine && integer_shift.is_none()).then(|| {
            let mut table = [make(0); 1 << TABLE_CODE_BITS];
            for (code, slot) in table.iter_mut().enumerate().take(1usize << code_bits) {
                *slot = (ops.decode)(code as u32, coded.code) * multiplier - bias;
            }
            table
        });
        let shift = match plan.values {
            Values::Signed { .. } => plan.scale_fold,
            Values::Delta { shift, .. } => Some(shift),
            _ => None,
        };
        let integer_offset = integer_shift.and_then(|_| match plan.values {
            Values::Affine {
                multiplier: 1,
                bias,
            } => Some(i32::from(bias)),
            _ => None,
        });
        let integer_signed = integer_shift.is_some()
            && matches!(coded.code.sign, SignEncoding::TwosComplement);
        let mut executor = Self {
            format: *format,
            plan,
            ops,
            min_multiplier: make(i32::from(plan.min_multiplier)),
            multiplier,
            bias,
            inverse: shift.map(|bits| make(1) / make(1i32 << bits)),
            table,
            integer_shift,
            integer_offset,
            integer_signed,
            pair_share: false,
        };
        executor.pair_share = executor.pairs_share_bytes();
        executor
    }

    #[inline(always)]
    fn field(&self, field: &Field, block: &[u8]) -> Real {
        field_with(self.ops, field, block)
    }

    #[inline(always)]
    fn affine(&self, coded: &Coded, multiplier: i16, code: u32) -> Real {
        affine_with(self.ops, coded, multiplier, code)
    }

    #[inline(always)]
    fn run_scale(&self, run: usize, block_scale: Real, block: &[u8]) -> Real {
        let layout = &self.layout;
        let mut scale = block_scale;
        if layout.scale_runs.is_some() {
            let field = Field {
                byte_offset: layout.run_scale_byte(run as u16) as u16,
                ..layout.scale
            };
            scale = self.field(&field, block);
        }
        if let Some(sub) = &self.sub {
            let code = sub.scale_addresses.code(&sub.scale, run, block);
            scale = block_scale * self.affine(&sub.scale, sub.scale_multiplier, code);
        }
        scale
    }

    #[inline(always)]
    fn run_min(&self, run: usize, offset: Real, block: &[u8]) -> Real {
        match self.sub.as_ref().and_then(|sub| sub.min.as_ref()) {
            Some((coded, addresses)) => {
                let sub_min = self.affine(coded, 1, addresses.code(coded, run, block));
                if self.subtracts_min {
                    (self.ops.min_term)(offset, sub_min)
                } else {
                    offset * sub_min
                }
            }
            None => offset,
        }
    }

    #[inline(always)]
    fn run_terms(
        &self,
        run: usize,
        block_scale: Real,
        offset: Option<Real>,
        block: &[u8],
    ) -> (Real, Option<Real>) {
        let scale = self.run_scale(run, block_scale, block);
        let term = offset.map(|value| self.min_multiplier * self.run_min(run, value, block));
        let scale = self
            .scale_fold
            .and(self.inverse)
            .map_or(scale, |fold| scale * fold);
        (scale, term)
    }

    fn decode(
        &self,
        format: &NumericFormat,
        block: &[u8],
        out: &mut [Real],
    ) -> Result<(), NumericError> {
        let layout = &self.layout;
        let block_scale = self.field(&layout.scale, block);
        let offset = layout.min.map(|field| self.field(&field, block));
        let mut readers = Readers {
            low: Reader::new(&self.low),
            high: self.high.as_ref().map(Reader::new),
            side: self.side_access().map(Reader::new),
        };
        let mut held = Held { entry: 0, row: 0 };
        // decided once per block: every code plane is linear over sub-runs of `code_group` lanes,
        // so no run needs a reader, a level lookup or a typed error per element
        let strided_codes = matches!(self.values, Values::Affine { .. })
            && self.layout.element.packed_radix <= 1
            && self.code_group >= crate::decode_plan::MIN_CODE_GROUP;
        // an explicit level table over a four-bit, byte-strided code: a register-sized gather
        let explicit_codes = matches!(self.values, Values::Explicit(_))
            && self.layout.element.packed_radix <= 1
            && self.code_group >= crate::decode_plan::MIN_CODE_GROUP
            && self.strided_shape() == Some(((4, 8), None));
        // a signed grid whose entry holds a whole lane group and whose sign is one byte per eight
        let grid_codes = match self.values {
            Values::Signed {
                shared: true,
                lanes,
                ..
            } => self.run_len.is_multiple_of(8) && 8 % lanes == 0,
            _ => false,
        };
        // a packed-radix code whose every region is one byte-aligned run of `radix` digits per
        // byte: decode one byte to its digits as a group, no per-element region walk
        let radix_codes = self.layout.element.packed_radix > 1
            && matches!(self.values, Values::Ladder { .. })
            && self.radix_byte_runs();
        // a sub-byte low field means several code groups share one byte window: emit them together
        if strided_codes && self.pair_share {
            self.paired_decode(out, block_scale, offset, block);
            return Ok(());
        }
        for (run, chunk) in out
            .chunks_exact_mut(self.run_len)
            .enumerate()
            .take(self.runs)
        {
            let start = run * self.run_len;
            let (scale, term) = self.run_terms(run, block_scale, offset, block);
            if strided_codes {
                self.strided_affine_run(chunk, start, (scale, term), block);
                continue;
            }
            if explicit_codes {
                self.explicit_run(chunk, start, (scale, term), block);
                continue;
            }
            if grid_codes {
                self.grid_run(chunk, start, (scale, term), block)?;
                continue;
            }
            if radix_codes {
                self.radix_run(chunk, start, (scale, term), block);
                continue;
            }
            readers.low.begin_run(start);
            for reader in readers.high.iter_mut().chain(readers.side.iter_mut()) {
                reader.begin_run(start);
            }
            for (lane, slot) in chunk.iter_mut().enumerate() {
                let base = self.base(format, &mut readers, &mut held, lane, start + lane, block)?;
                *slot = self.combine(base, scale, term);
            }
        }
        Ok(())
    }

    // A sub-byte low field makes several code groups read one byte window: the groups pair up and
    // each byte supplies both fields, so one load feeds two runs' codes. True only when every pair
    // shares its window and every window is inside the block.
    fn pairs_share_bytes(&self) -> bool {
        let group = self.code_group;
        if group == 0
            || !self.run_len.is_multiple_of(group)
            || self.low.plane.bits >= 8
            || lane_stride(&self.low.plane) != 8
            || self.integer_offset.is_none()
            || self.integer_signed
        {
            return false;
        }
        let groups = usize::from(self.layout.elements) / group;
        if !groups.is_multiple_of(2) {
            return false;
        }
        let high_ok = self.high.as_ref().is_none_or(|access| {
            let plane = &access.plane;
            lane_stride(plane) == 8
        });
        let block_len = usize::from(self.layout.block_bytes);
        high_ok
            && (0..groups / 2).all(|pair| {
                let left = self.low.plane.address(2 * pair * group);
                let right = self.low.plane.address((2 * pair + 1) * group);
                if left / 8 != right / 8 || left / 8 + group > block_len {
                    return false;
                }
                let high_fits = |index: usize| match &self.high {
                    None => true,
                    Some(access) => {
                        let bit = access.plane.address(index);
                        let span = match lane_stride(&access.plane) {
                            8 => group,
                            _ => (bit % 8 + group).div_ceil(8),
                        };
                        bit / 8 + span <= block_len
                    }
                };
                high_fits(2 * pair * group) && high_fits((2 * pair + 1) * group)
            })
    }

    fn paired_decode(
        &self,
        out: &mut [Real],
        block_scale: Real,
        offset: Option<Real>,
        block: &[u8],
    ) {
        let group = self.code_group;
        let integer_offset = self.integer_offset.unwrap_or(0);
        let base_of = |code: u32| (self.ops.from_int)(code as i32 - integer_offset);
        let zero = (self.ops.from_int)(0);
        let groups = usize::from(self.layout.elements) / group;
        let high = match self.high.as_ref().map(|access| lane_stride(&access.plane)) {
            None => 0u8,
            Some(8) => 1,
            _ => 2,
        };
        for pair in 0..groups / 2 {
            let first = 2 * pair * group;
            let run0 = first / self.run_len;
            let run1 = (first + group) / self.run_len;
            let (scale0, term0) = self.run_terms(run0, block_scale, offset, block);
            let (scale1, term1) = self.run_terms(run1, block_scale, offset, block);
            let (left, rest) = out[first..].split_at_mut(group);
            let right = &mut rest[..group];
            match (high, term0) {
                (0, None) => self.pick_terms::<0>(left, right, first, block, &base_of, [(scale0, zero), (scale1, zero)]),
                (0, Some(term0)) => self.pick_terms::<0>(left, right, first, block, &base_of, [(scale0, term0), (scale1, term1.unwrap_or(zero))]),
                (1, None) => self.pick_terms::<1>(left, right, first, block, &base_of, [(scale0, zero), (scale1, zero)]),
                (1, Some(term0)) => self.pick_terms::<1>(left, right, first, block, &base_of, [(scale0, term0), (scale1, term1.unwrap_or(zero))]),
                (_, None) => self.pick_terms::<2>(left, right, first, block, &base_of, [(scale0, zero), (scale1, zero)]),
                (_, Some(term0)) => self.pick_terms::<2>(left, right, first, block, &base_of, [(scale0, term0), (scale1, term1.unwrap_or(zero))]),
            }
        }
    }

    fn pick_terms<const HIGH: u8>(
        &self,
        left: &mut [Real],
        right: &mut [Real],
        first: usize,
        block: &[u8],
        base_of: &impl Fn(u32) -> Real,
        factors: [(Real, Real); 2],
    ) {
        if self.layout.min.is_none() {
            self.pair_body::<HIGH, 0>(left, right, first, block, base_of, factors);
        } else if self.subtracts_min {
            self.pair_body::<HIGH, 1>(left, right, first, block, base_of, factors);
        } else {
            self.pair_body::<HIGH, 2>(left, right, first, block, base_of, factors);
        }
    }

    // Two groups from one byte window: `HIGH` is 0 for no high plane, 1 for a byte-per-lane high
    // plane, 2 for a bit-per-lane one; `TERM` is 0 for none, 1 for the min subtracted, 2 for added.
    fn pair_body<const HIGH: u8, const TERM: u8>(
        &self,
        left: &mut [Real],
        right: &mut [Real],
        first: usize,
        block: &[u8],
        base_of: &impl Fn(u32) -> Real,
        factors: [(Real, Real); 2],
    ) {
        let group = self.code_group;
        let low0 = self.low.plane.address(first);
        let low1 = self.low.plane.address(first + group);
        let low_bytes = &block[low0 / 8..low0 / 8 + group];
        let low_bits = u32::from(self.low.plane.bits);
        let low_mask = (1u32 << low_bits) - 1;
        let shift = [(low0 % 8) as u32, (low1 % 8) as u32];
        let high = self.high.as_ref().map(|access| {
            let bits = u32::from(access.plane.bits);
            (
                access.plane.address(first),
                access.plane.address(first + group),
                if bits == 0 { 0 } else { (1u32 << bits) - 1 },
            )
        });
        let high_base = [high.map_or(0, |entry| entry.0), high.map_or(0, |entry| entry.1)];
        let high_mask = high.map_or(0, |entry| entry.2);
        let high_byte = [high_base[0] / 8, high_base[1] / 8];
        let high_shift = [(high_base[0] % 8) as u32, (high_base[1] % 8) as u32];
        let high_word = [0usize, 1].map(|side| {
            if HIGH != 2 {
                return 0u64;
            }
            let byte = high_byte[side];
            let span = (high_shift[side] as usize + group).div_ceil(8).min(8);
            let mut packed = [0u8; 8];
            packed[..span].copy_from_slice(&block[byte..byte + span]);
            u64::from_le_bytes(packed)
        });
        let base = |code: u32| base_of(code);
        let combine0 = |code: u32| self.combine_term::<TERM>(factors[0].0, factors[0].1, base(code));
        let combine1 = |code: u32| self.combine_term::<TERM>(factors[1].0, factors[1].1, base(code));
        let lanes = left.iter_mut().zip(right.iter_mut()).zip(low_bytes);
        match HIGH {
            0 => {
                for ((slot0, slot1), &low) in lanes {
                    let value = u32::from(low);
                    *slot0 = combine0((value >> shift[0]) & low_mask);
                    *slot1 = combine1((value >> shift[1]) & low_mask);
                }
            }
            1 => {
                let high0 = &block[high_byte[0]..high_byte[0] + group];
                let high1 = &block[high_byte[1]..high_byte[1] + group];
                for (((slot0, slot1), &low), (&byte0, &byte1)) in
                    lanes.zip(high0.iter().zip(high1))
                {
                    let value = u32::from(low);
                    let extra0 = (u32::from(byte0) >> high_shift[0]) & high_mask;
                    let extra1 = (u32::from(byte1) >> high_shift[1]) & high_mask;
                    *slot0 = combine0(((value >> shift[0]) & low_mask) | (extra0 << low_bits));
                    *slot1 = combine1(((value >> shift[1]) & low_mask) | (extra1 << low_bits));
                }
            }
            _ => {
                for (lane, ((slot0, slot1), &low)) in lanes.enumerate() {
                    let value = u32::from(low);
                    let extra0 =
                        ((high_word[0] >> (high_shift[0] as usize + lane)) as u32) & high_mask;
                    let extra1 =
                        ((high_word[1] >> (high_shift[1] as usize + lane)) as u32) & high_mask;
                    *slot0 = combine0(((value >> shift[0]) & low_mask) | (extra0 << low_bits));
                    *slot1 = combine1(((value >> shift[1]) & low_mask) | (extra1 << low_bits));
                }
            }
        }
    }

    #[inline(always)]
    fn combine_term<const TERM: u8>(&self, scale: Real, term: Real, base: Real) -> Real {
        match TERM {
            0 => base * scale,
            1 => (self.ops.scaled_sub)(scale, base, term),
            _ => (self.ops.mul_add)(base, scale, term),
        }
    }

    // One run of an affine format whose code planes are all strided. The planes' code width and
    // lane stride are numbers read from the plan; when the pair is one that occurs in a shipped
    // description (`STRIDED_SHAPES`, checked against `NumericFormat::ALL` by a test), the run
    // takes the const-generic loop whose shifts and masks are constants, else the runtime loop
    // below.
    fn strided_affine_run(
        &self,
        chunk: &mut [Real],
        start: usize,
        terms: (Real, Option<Real>),
        block: &[u8],
    ) {
        if self.code_group.is_multiple_of(NARROW_LANE_BLOCK) && self.block_fits(NARROW_LANE_BLOCK)
        {
            self.shape_run::<NARROW_LANE_BLOCK>(chunk, start, terms, block);
        } else if self.code_group.is_multiple_of(WIDE_LANE_BLOCK)
            && self.block_fits(WIDE_LANE_BLOCK)
        {
            self.shape_run::<WIDE_LANE_BLOCK>(chunk, start, terms, block);
        } else {
            self.runtime_run(chunk, start, terms, block);
        }
    }

    // whether every code plane of the run reads a block of `lanes` with one window load
    fn block_fits(&self, lanes: usize) -> bool {
        let fits = |access: &PlaneAccess| {
            let plane = &access.plane;
            let stride = lane_stride(plane);
            let bits = u32::from(plane.bits);
            (stride == 8 && bits <= 8)
                || (stride < 8 && (lanes as u32 - 1) * stride as u32 + bits + 7 <= 64)
        };
        fits(&self.low) && self.high.as_ref().is_none_or(fits)
    }

    // Dispatch the code's plane shape to its const-generic loop at a block width. Each arm's
    // shape guard reads the [`STRIDED_SHAPES`] row the census test checks, so the dispatch and the
    // test cannot drift.
    fn shape_run<const BLOCK: usize>(
        &self,
        chunk: &mut [Real],
        start: usize,
        terms: (Real, Option<Real>),
        block: &[u8],
    ) {
        match self.strided_shape() {
            Some(shape) if shape == STRIDED_SHAPES[0] => {
                self.const_run::<2, 8, 0, 0, BLOCK>(chunk, start, terms, block);
            }
            Some(shape) if shape == STRIDED_SHAPES[1] => {
                self.const_run::<2, 8, 1, 8, BLOCK>(chunk, start, terms, block);
            }
            Some(shape) if shape == STRIDED_SHAPES[2] => {
                self.const_run::<4, 8, 0, 0, BLOCK>(chunk, start, terms, block);
            }
            Some(shape) if shape == STRIDED_SHAPES[3] => {
                self.const_run::<4, 8, 1, 8, BLOCK>(chunk, start, terms, block);
            }
            Some(shape) if shape == STRIDED_SHAPES[4] => {
                self.const_run::<4, 8, 2, 8, BLOCK>(chunk, start, terms, block);
            }
            Some(shape) if shape == STRIDED_SHAPES[5] => {
                self.const_run::<4, 8, 1, 1, BLOCK>(chunk, start, terms, block);
            }
            Some(shape) if shape == STRIDED_SHAPES[6] => {
                self.const_run::<8, 8, 0, 0, BLOCK>(chunk, start, terms, block);
            }
            Some(shape) if shape == STRIDED_SHAPES[7] => {
                self.const_run::<6, 6, 0, 0, BLOCK>(chunk, start, terms, block);
            }
            _ => self.runtime_run(chunk, start, terms, block),
        }
    }

    // The planes' (width, lane stride): low, then high when the code has one.
    fn strided_shape(&self) -> Option<CodeShape> {
        let shape = |access: &PlaneAccess| (access.plane.bits, lane_stride(&access.plane));
        Some((shape(&self.low), self.high.as_ref().map(shape)))
    }

    // The same loop with the widths, strides and lane block as constants. A block of `BLOCK`
    // lanes is extracted into a fixed array (every shift and mask a constant), then the values are
    // converted and combined, so each inner loop has a fixed trip count the compiler can unroll
    // and vectorize. `HIGH_BITS == 0` is a code with no high plane. Same arithmetic as
    // `runtime_run`, so the bits are the walker's.
    fn const_run<
        const LOW_BITS: u32,
        const LOW_STRIDE: usize,
        const HIGH_BITS: u32,
        const HIGH_STRIDE: usize,
        const BLOCK: usize,
    >(
        &self,
        chunk: &mut [Real],
        start: usize,
        (scale, term): (Real, Option<Real>),
        block: &[u8],
    ) {
        // the term mode is description data (whether a min is stored, and its sign), read once
        // per run and dispatched to a `TERM` const instantiation so the lane loop holds no runtime
        // term select: a no-min shape compiles to the one-`fmul` `base * scale` body
        let zero = (self.ops.from_int)(0);
        let term_mode = match (self.layout.min.is_some(), self.subtracts_min) {
            (false, _) => 0u8,
            (true, false) => 2u8,
            (true, true) => 1u8,
        };
        let term_value = term.unwrap_or(zero);
        match term_mode {
            0 => self.const_run_term::<LOW_BITS, LOW_STRIDE, HIGH_BITS, HIGH_STRIDE, BLOCK, 0>(
                chunk,
                start,
                (scale, zero),
                block,
            ),
            1 => self.const_run_term::<LOW_BITS, LOW_STRIDE, HIGH_BITS, HIGH_STRIDE, BLOCK, 1>(
                chunk,
                start,
                (scale, term_value),
                block,
            ),
            _ => self.const_run_term::<LOW_BITS, LOW_STRIDE, HIGH_BITS, HIGH_STRIDE, BLOCK, 2>(
                chunk,
                start,
                (scale, term_value),
                block,
            ),
        }
    }

    // `const_run` with the term mode a compile-time constant: `TERM` is 0 for no min (the lane is
    // `out = scale * base`), 1 for a subtracted min, 2 for an added one, the same axis
    // [`combine_term`] reads.
    fn const_run_term<
        const LOW_BITS: u32,
        const LOW_STRIDE: usize,
        const HIGH_BITS: u32,
        const HIGH_STRIDE: usize,
        const BLOCK: usize,
        const TERM: u8,
    >(
        &self,
        chunk: &mut [Real],
        start: usize,
        (scale, term): (Real, Real),
        block: &[u8],
    ) {
        let layout = self.layout.element.code;
        if let Some(shift) = self.integer_shift {
            let offset = self.integer_offset.unwrap_or(0);
            if self.integer_signed {
                if self.integer_offset.is_some() {
                    self.const_integer::<LOW_BITS, LOW_STRIDE, HIGH_BITS, HIGH_STRIDE, BLOCK, true, true, TERM>(
                        (chunk, start, block),
                        (scale, term),
                        (shift, offset),
                    );
                } else {
                    self.const_integer::<LOW_BITS, LOW_STRIDE, HIGH_BITS, HIGH_STRIDE, BLOCK, false, true, TERM>(
                        (chunk, start, block),
                        (scale, term),
                        (shift, offset),
                    );
                }
            } else if self.integer_offset.is_some() {
                self.const_integer::<LOW_BITS, LOW_STRIDE, HIGH_BITS, HIGH_STRIDE, BLOCK, true, false, TERM>(
                    (chunk, start, block),
                    (scale, term),
                    (shift, offset),
                );
            } else {
                self.const_integer::<LOW_BITS, LOW_STRIDE, HIGH_BITS, HIGH_STRIDE, BLOCK, false, false, TERM>(
                    (chunk, start, block),
                    (scale, term),
                    (shift, offset),
                );
            }
        } else {
            self.const_lanes::<LOW_BITS, LOW_STRIDE, HIGH_BITS, HIGH_STRIDE, BLOCK>(
                (chunk, start, block),
                |code| self.affine_base(code, layout),
                |base| self.combine_term::<TERM>(scale, term, base),
            );
        }
    }

    // An integer code's lane: `IDENTITY` says the multiplier is one and the bias was folded into
    // the integer offset, `SIGNED` says the code is two's complement, so the lane converts one
    // integer and the float multiply, subtract and sign-extension shift are gone. `TERM` is the
    // same const axis [`combine_term`] reads. Every choice is a compile-time constant, so the lane
    // loop still holds no branch.
    fn const_integer<
        const LOW_BITS: u32,
        const LOW_STRIDE: usize,
        const HIGH_BITS: u32,
        const HIGH_STRIDE: usize,
        const BLOCK: usize,
        const IDENTITY: bool,
        const SIGNED: bool,
        const TERM: u8,
    >(
        &self,
        lanes: (&mut [Real], usize, &[u8]),
        (scale, term): (Real, Real),
        (shift, offset): (u32, i32),
    ) {
        let base = |code| {
            let value = if SIGNED {
                ((code << shift) as i32) >> shift
            } else {
                code as i32
            };
            if IDENTITY {
                (self.ops.from_int)(value - offset)
            } else {
                (self.ops.from_int)(value) * self.multiplier - self.bias
            }
        };
        self.const_lanes::<LOW_BITS, LOW_STRIDE, HIGH_BITS, HIGH_STRIDE, BLOCK>(
            lanes,
            base,
            |value| self.combine_term::<TERM>(scale, term, value),
        );
    }

    // `base_of` and `combine` are chosen once per run by `const_run`, so the lane loop holds no
    // branch: extract `BLOCK` codes, convert, fuse
    #[inline(always)]
    fn const_lanes<
        const LOW_BITS: u32,
        const LOW_STRIDE: usize,
        const HIGH_BITS: u32,
        const HIGH_STRIDE: usize,
        const BLOCK: usize,
    >(
        &self,
        (chunk, start, block): (&mut [Real], usize, &[u8]),
        base_of: impl Fn(u32) -> Real,
        combine: impl Fn(Real) -> Real,
    ) {
        // every code plane is one byte per lane: read the run's codes as a flat byte window, so
        // the lane loop is the plain `out[i] = combine(base(code(byte[i])))` shape the reference
        // dequantizers are, and the compiler vectorizes it the same way
        let flat = LOW_STRIDE == 8 && (HIGH_BITS == 0 || HIGH_STRIDE == 8);
        // a one-bit high plane: one byte carries eight lanes, so the group reads its high bytes
        // once and each byte supplies eight bits by constant shift
        let bit_high = LOW_STRIDE == 8 && HIGH_STRIDE == 1 && HIGH_BITS == 1;
        for (group, lanes) in chunk.chunks_exact_mut(self.code_group).enumerate() {
            let first = start + group * self.code_group;
            let low_base = self.low.plane.address(first);
            let high_base = self
                .high
                .as_ref()
                .map_or(0, |access| access.plane.address(first));
            if flat {
                let low_shift = (low_base % 8) as u32;
                let high_shift = (high_base % 8) as u32;
                let low_bytes = block.get(low_base / 8..low_base / 8 + self.code_group);
                let high_bytes = block.get(high_base / 8..high_base / 8 + self.code_group);
                if low_shift + LOW_BITS <= 8 && (HIGH_BITS == 0 || high_shift + HIGH_BITS <= 8) {
                    let high: Option<Option<(&[u8], u32)>> = if HIGH_BITS == 0 {
                        Some(None)
                    } else {
                        Some(high_bytes.map(|bytes| (bytes, high_shift)))
                    };
                    if let (Some(low_bytes), Some(high)) = (low_bytes, high) {
                        Self::flat_lanes_any::<LOW_BITS, HIGH_BITS>(
                            lanes,
                            (low_bytes, low_shift),
                            high,
                            &base_of,
                            &combine,
                        );
                        continue;
                    }
                }
            }
            if bit_high && (low_base % 8) as u32 + LOW_BITS <= 8 && high_base.is_multiple_of(8) {
                let low_bytes = block.get(low_base / 8..low_base / 8 + self.code_group);
                let high_bytes = block.get(high_base / 8..high_base / 8 + self.code_group / 8);
                if let (Some(low_bytes), Some(high_bytes)) = (low_bytes, high_bytes) {
                    Self::bit_lanes::<LOW_BITS>(
                        lanes,
                        (low_bytes, (low_base % 8) as u32),
                        high_bytes,
                        &base_of,
                        &combine,
                    );
                    continue;
                }
            }
            for (step, block_lanes) in lanes.as_chunks_mut::<BLOCK>().0.iter_mut().enumerate() {
                let mut codes = read_lanes::<LOW_BITS, LOW_STRIDE, BLOCK>(block, low_base, step);
                if HIGH_BITS > 0 {
                    let high = read_lanes::<HIGH_BITS, HIGH_STRIDE, BLOCK>(block, high_base, step);
                    for (code, plane) in codes.iter_mut().zip(high) {
                        *code |= plane << LOW_BITS;
                    }
                }
                for (slot, code) in block_lanes.iter_mut().zip(codes) {
                    *slot = combine(base_of(code));
                }
            }
        }
    }

    // One group of a one-byte-per-lane run: the same plain loop over a byte window that the
    // reference dequantizers write, with a fixed sixteen-lane inner body so the compiler emits the
    // reference's four vector iterations instead of one
    #[inline(always)]
    fn flat_lanes_any<const LOW_BITS: u32, const HIGH_BITS: u32>(
        lanes: &mut [Real],
        (low_bytes, low_shift): (&[u8], u32),
        high: Option<(&[u8], u32)>,
        base_of: &impl Fn(u32) -> Real,
        combine: &impl Fn(Real) -> Real,
    ) {
        let low_mask = (1u32 << LOW_BITS) - 1;
        match high {
            Some((high_bytes, high_shift)) => {
                let high_mask = (1u32 << HIGH_BITS) - 1;
                for (slot, (&low, &high)) in lanes.iter_mut().zip(low_bytes.iter().zip(high_bytes))
                {
                    let code = ((u32::from(low) >> low_shift) & low_mask)
                        | (((u32::from(high) >> high_shift) & high_mask) << LOW_BITS);
                    *slot = combine(base_of(code));
                }
            }
            None => {
                for (slot, &low) in lanes.iter_mut().zip(low_bytes) {
                    *slot = combine(base_of((u32::from(low) >> low_shift) & low_mask));
                }
            }
        }
    }

    // One group of a one-bit-high-plane run: each high byte supplies eight lanes by constant shift
    #[inline(always)]
    fn bit_lanes<const LOW_BITS: u32>(
        lanes: &mut [Real],
        (low_bytes, low_shift): (&[u8], u32),
        high_bytes: &[u8],
        base_of: &impl Fn(u32) -> Real,
        combine: &impl Fn(Real) -> Real,
    ) {
        let low_mask = (1u32 << LOW_BITS) - 1;
        let groups = lanes
            .as_chunks_mut::<8>()
            .0
            .iter_mut()
            .zip(low_bytes.as_chunks::<8>().0)
            .zip(high_bytes);
        for ((chunk, lows), &high_byte) in groups {
            let high = u32::from(high_byte);
            for (bit, (slot, &low)) in chunk.iter_mut().zip(lows).enumerate() {
                let code = ((u32::from(low) >> low_shift) & low_mask)
                    | (((high >> bit) & 1) << LOW_BITS);
                *slot = combine(base_of(code));
            }
        }
    }

    #[inline(always)]
    fn integer_base(&self, code: u32, shift: u32) -> Real {
        let value = ((code << shift) as i32) >> shift;
        match self.integer_offset {
            Some(offset) => (self.ops.from_int)(value - offset),
            None => (self.ops.from_int)(value) * self.multiplier - self.bias,
        }
    }

    // Lane `l` of a plane is at bit `address(start) + l * stride`: shift, mask, convert, combine
    // over a plain slice, with no reader state, no `Result` and no match per element. Same
    // arithmetic as `base` + `combine`, so the bits are the walker's.
    fn runtime_run(
        &self,
        chunk: &mut [Real],
        start: usize,
        (scale, term): (Real, Option<Real>),
        block: &[u8],
    ) {
        let coded = &self.layout.element;
        let low_stride = lane_stride(&self.low.plane);
        let high = self
            .high
            .as_ref()
            .map(|access| (&access.plane, lane_stride(&access.plane)));
        // a sub-run is `code_group` lanes: inside it each plane's address is its sub-run base
        // plus `lane * stride`, because no lane carries into the plane's next digit
        for (group, lanes) in chunk.chunks_exact_mut(self.code_group).enumerate() {
            let first = start + group * self.code_group;
            let low_base = self.low.plane.address(first);
            let high_base = high.map(|(plane, stride)| (plane.address(first), stride, plane.bits));
            for (lane, slot) in lanes.iter_mut().enumerate() {
                let mut code = read_bits(block, low_base + lane * low_stride, coded.low.bits);
                if let Some((high_base, high_stride, high_bits)) = high_base {
                    code |= read_bits(block, high_base + lane * high_stride, high_bits)
                        << coded.low.bits;
                }
                let base = self.affine_base(code, coded.code);
                *slot = self.combine(base, scale, term);
            }
        }
    }

    // An explicit level table over a four-bit byte-strided code: the same flat const-generic lane
    // loop as `strided_affine_run`, with the base a register-sized table gather instead of the
    // affine map. The table length is its code space (checked at plan time), so the index never
    // leaves the table and there is no `Result` or per-lane `match`.
    fn explicit_run(
        &self,
        chunk: &mut [Real],
        start: usize,
        (scale, term): (Real, Option<Real>),
        block: &[u8],
    ) {
        let Values::Explicit(values) = self.values else {
            return;
        };
        let base_of = |code: u32| (self.ops.from_int)(i32::from(values[code as usize]));
        let combine = |base: Real| self.combine(base, scale, term);
        match self.strided_shape() {
            Some(((4, 8), None)) => {
                self.const_lanes::<4, 8, 0, 0, NARROW_LANE_BLOCK>((chunk, start, block), base_of, combine);
            }
            _ => self.runtime_run(chunk, start, (scale, term), block),
        }
    }

    // The code of a grid's lane group from its hoisted addresses: the low plane is one byte load at
    // the group's strided address, the high plane's bits are held per sub-block and passed in, so no
    // per-group division runs and the gather is one load plus a register-held high value
    #[inline(always)]
    fn group_code(&self, low_address: usize, high_value: u32, block: &[u8]) -> u32 {
        let coded = &self.layout.element;
        read_bits(block, low_address, coded.low.bits) | (high_value << coded.low.bits)
    }

    // One sign byte for the eight elements at `index`: the byte itself for a one-bit-per-element
    // sign plane, the table row the plane's index names otherwise. Both give bit `lane % 8` as the
    // sign of element `index + lane`, so the lane loop holds constant shifts.
    #[inline(always)]
    fn sign_byte(&self, sign: &SignPlan, address: usize, block: &[u8]) -> Result<u8, NumericError> {
        let Some(rows) = sign.table else {
            return Ok(read_bits(block, address, 8) as u8);
        };
        let raw = read_bits(block, address, sign.access.plane.bits);
        rows.get(raw as usize).copied().ok_or_else(|| NumericError::LevelOutOfTable {
            format: format_name(&self.format),
            code: raw,
        })
    }

    // A signed grid decoded by lane group: one grid entry per `lanes` elements, its bytes the lane
    // magnitudes, each negated per its bit in the group's sign byte. No reader, `Result` or match
    // per element; the grid lookup is a direct index once the plan proves the code range fits.
    fn grid_run(
        &self,
        chunk: &mut [Real],
        start: usize,
        (scale, term): (Real, Option<Real>),
        block: &[u8],
    ) -> Result<(), NumericError> {
        let (grid, lanes, sign) = match self.values {
            Values::Signed {
                grid,
                lanes,
                sign,
                shared: true,
            } => (grid, lanes, sign),
            _ => return Ok(()),
        };
        let zero = (self.ops.from_int)(0);
        let term_mode = match (self.layout.min.is_some(), self.subtracts_min) {
            (false, _) => 0u8,
            (true, false) => 2u8,
            (true, true) => 1u8,
        };
        let term_value = term.unwrap_or(zero);
        match (term_mode, lanes) {
            (0, 4) => self.grid_run_lanes::<4, 0>(grid, sign, chunk, start, (scale, zero), block),
            (0, 8) => self.grid_run_lanes::<8, 0>(grid, sign, chunk, start, (scale, zero), block),
            (1, 4) => {
                self.grid_run_lanes::<4, 1>(grid, sign, chunk, start, (scale, term_value), block)
            }
            (1, 8) => {
                self.grid_run_lanes::<8, 1>(grid, sign, chunk, start, (scale, term_value), block)
            }
            (2, 4) => {
                self.grid_run_lanes::<4, 2>(grid, sign, chunk, start, (scale, term_value), block)
            }
            (2, 8) => {
                self.grid_run_lanes::<8, 2>(grid, sign, chunk, start, (scale, term_value), block)
            }
            (_, lanes) => {
                let out_of_table = |code: u32| NumericError::LevelOutOfTable {
                    format: format_name(&self.format),
                    code,
                };
                let low_step = group_step(&self.low.plane);
                let low_address = self.low.plane.address(start);
                let high = self.high.as_ref().map(|access| {
                    (
                        access.plane.address(start),
                        group_step(&access.plane),
                        access.plane.bits,
                    )
                });
                let entries = 8 / lanes;
                for (eight, slots) in chunk.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                    let index = start + eight * 8;
                    let sign_byte =
                        self.sign_byte(&sign, sign.access.plane.address(index), block)?;
                    for entry_index in 0..entries {
                        let entry = eight * entries + entry_index;
                        let high_value = high.map_or(0, |(base, step, bits)| {
                            read_bits(block, base + entry * step, bits)
                        });
                        let code =
                            self.group_code(low_address + entry * low_step, high_value, block);
                        let grid_word = grid
                            .entry(code as usize)
                            .ok_or_else(|| out_of_table(code))?;
                        for lane in 0..lanes {
                            let magnitude = ((grid_word >> (8 * lane)) & 0xff) as i32;
                            let negative = (sign_byte >> (entry_index * lanes + lane)) & 1;
                            let signed = if negative == 0 { magnitude } else { -magnitude };
                            let base = (self.ops.from_int)(signed);
                            slots[entry_index * lanes + lane] = self.combine(base, scale, term);
                        }
                    }
                }
                Ok(())
            }
        }
    }

    // whether a code, masked by its bit width, can never reach the grid's length: then the lane
    // group reads its entry with a direct index and no error path
    fn grid_direct(&self, grid: Grid) -> bool {
        let code_bits = u32::from(self.layout.element.low.bits)
            + self.layout.element.high.map_or(0, |plane| u32::from(plane.bits));
        code_bits < usize::BITS && grid.len() >= (1usize << code_bits)
    }

    #[inline(always)]
    fn grid_run_lanes<const LANES: usize, const TERM: u8>(
        &self,
        grid: Grid,
        sign: SignPlan,
        chunk: &mut [Real],
        start: usize,
        (scale, term): (Real, Real),
        block: &[u8],
    ) -> Result<(), NumericError> {
        let direct = self.grid_direct(grid);
        let out_of_table = |code: u32| NumericError::LevelOutOfTable {
            format: format_name(&self.format),
            code,
        };
        let low_step = group_step(&self.low.plane);
        let low_address = self.low.plane.address(start);
        // the high plane held once per run in one register-sized load: each entry extracts its bits
        // by constant shift from the held word, so no per-entry re-read and no per-entry division
        let high = self.high.as_ref().map(|access| {
            let plane = &access.plane;
            let bits = u32::from(plane.bits);
            let address = plane.address(start);
            let byte = address / 8;
            let held = match block.get(byte..byte + 4) {
                Some(bytes) => u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
                None => 0,
            };
            (held, address % 8, group_step(plane), (1u32 << bits) - 1)
        });
        let entries = 8 / LANES;
        let sign_base = sign.access.plane.address(start);
        let sign_stride = sign_group_stride(&sign.access.plane);
        for (eight, slots) in chunk.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            let sign_address = match sign_stride {
                Some(stride) => sign_base + eight * stride,
                None => sign.access.plane.address(start + eight * 8),
            };
            let sign_byte = self.sign_byte(&sign, sign_address, block)?;
            for entry_index in 0..entries {
                let entry = eight * entries + entry_index;
                let high_value = high.map_or(0, |(held, shift, step, mask)| {
                    (held >> (shift + entry * step)) & mask
                });
                let code = self.group_code(low_address + entry * low_step, high_value, block);
                let grid_word = if direct {
                    grid.index(code as usize)
                } else {
                    grid.entry(code as usize).ok_or_else(|| out_of_table(code))?
                };
                for lane in 0..LANES {
                    let magnitude = ((grid_word >> (8 * lane)) & 0xff) as i32;
                    let negative = (sign_byte >> (entry_index * LANES + lane)) & 1;
                    let signed = if negative == 0 { magnitude } else { -magnitude };
                    let base = (self.ops.from_int)(signed);
                    slots[entry_index * LANES + lane] = self.combine_term::<TERM>(scale, term, base);
                }
            }
        }
        Ok(())
    }

    // whether every packed-radix region is one byte-aligned run: byte `local % run`, digit
    // `(local / run) % trits`, so a group decode reads `run` bytes and emits `trits` lanes each
    fn radix_byte_runs(&self) -> bool {
        let coded = &self.layout.element;
        if coded.packed_radix <= 1 || self.runs != 1 {
            return false;
        }
        coded
            .regions
            .iter()
            .take(usize::from(coded.region_count))
            .all(|region| {
                let source = &region.source;
                source.bits == 8
                    && source.base_bits % 8 == 0
                    && usize::from(region.digit_axis) == 1
                    && source.digits[0].radix > 1
                    && source.digits[0].stride_bits == 8
                    && source.digits[1].radix > 1
                    && source.digits[1].stride_bits == 0
                    && usize::from(region.elements)
                        == usize::from(source.digits[0].radix)
                            * usize::from(source.digits[1].radix)
            })
    }

    // A packed-radix code decoded one byte at a time: each region is `run` bytes, each byte yields
    // `trits` digits by the reference's `(byte * radix^position mod 256) * radix >> 8`, written to
    // `position * run + byte`. One read and one power per byte, no reader, `Result` or match.
    fn radix_run(
        &self,
        chunk: &mut [Real],
        start: usize,
        (scale, term): (Real, Option<Real>),
        block: &[u8],
    ) {
        let Values::Ladder {
            zero_point, step, ..
        } = self.values
        else {
            return;
        };
        let coded = &self.layout.element;
        let radix = u32::from(coded.packed_radix);
        for region in coded.regions.iter().take(usize::from(coded.region_count)) {
            let run = usize::from(region.source.digits[0].radix);
            let trits = usize::from(region.source.digits[1].radix);
            let byte_base = region.source.base_bits as usize / 8;
            let first = usize::from(region.start) - start;
            let bytes = &block[byte_base..byte_base + run];
            let mut power = 1u32;
            for position in 0..trits {
                let slots = &mut chunk[first + position * run..first + (position + 1) * run];
                for (slot, &byte) in slots.iter_mut().zip(bytes) {
                    let code = ((u32::from(byte).wrapping_mul(power) & 0xff) * radix) >> 8;
                    let base = (self.ops.from_int)(zero_point + step * code as i32);
                    *slot = self.combine(base, scale, term);
                }
                power *= radix;
            }
        }
    }

    // an affine code's value before the run's scale: from the table when the executor has one
    #[inline(always)]
    fn affine_base(&self, code: u32, layout: FloatLayout) -> Real {
        if let Some(shift) = self.integer_shift {
            return self.integer_base(code, shift);
        }
        match &self.table {
            Some(table) => table[usize::from(code as u8)],
            None => (self.ops.decode)(code, layout) * self.multiplier - self.bias,
        }
    }

    /// Decode one block of the plan's format into `out`.
    ///
    /// # Errors
    /// [`NumericError::BlockSizeMismatch`], [`NumericError::OutputSizeMismatch`] and
    /// [`NumericError::LevelOutOfTable`] for a code outside the ladder.
    pub fn decode_block(&self, block: &[u8], out: &mut [Real]) -> Result<(), NumericError> {
        check_sizes(&self.format, block.len(), out.len())?;
        self.decode(&self.format, block, out)
    }

    #[inline(always)]
    fn combine(&self, base: Real, scale: Real, term: Option<Real>) -> Real {
        match term {
            None => base * scale,
            Some(term) if self.subtracts_min => (self.ops.scaled_sub)(scale, base, term),
            Some(term) => (self.ops.mul_add)(base, scale, term),
        }
    }

    #[inline(always)]
    fn code(&self, readers: &mut Readers, lane: usize, index: usize, block: &[u8]) -> u32 {
        let coded = &self.layout.element;
        if coded.packed_radix > 1 {
            return packed_radix_code(coded, index, block);
        }
        let mut raw = read_bits(block, readers.low.take(lane), coded.low.bits);
        if let (Some(reader), Some(plane)) = (readers.high.as_mut(), &coded.high) {
            raw |= read_bits(block, reader.take(lane), plane.bits) << coded.low.bits;
        }
        raw
    }

    // consumes one position of every code plane without reading bits
    #[inline(always)]
    fn skip_code(&self, readers: &mut Readers, lane: usize) {
        if self.layout.element.packed_radix > 1 {
            return;
        }
        readers.low.take(lane);
        if let Some(reader) = readers.high.as_mut() {
            reader.take(lane);
        }
    }

    #[inline(always)]
    fn base(
        &self,
        format: &NumericFormat,
        readers: &mut Readers,
        held: &mut Held,
        lane: usize,
        index: usize,
        block: &[u8],
    ) -> Result<Real, NumericError> {
        let out_of_table = |code: u32| NumericError::LevelOutOfTable {
            format: format_name(format),
            code,
        };
        let coded = &self.layout.element;
        let make = |value: i32| (self.ops.from_int)(value);
        Ok(match &self.values {
            Values::Affine { .. } => {
                let code = self.code(readers, lane, index, block);
                self.affine_base(code, coded.code)
            }
            Values::Ladder {
                count,
                zero_point,
                step,
            } => {
                let code = self.code(readers, lane, index, block);
                if code >= *count {
                    return Err(out_of_table(code));
                }
                make(zero_point + step * code as i32)
            }
            Values::Explicit(values) => {
                let code = self.code(readers, lane, index, block);
                values
                    .get(code as usize)
                    .map(|level| make(i32::from(*level)))
                    .ok_or_else(|| out_of_table(code))?
            }
            Values::Signed {
                grid,
                lanes,
                sign,
                shared,
            } => {
                let group = if *shared { *lanes } else { 1 };
                self.refresh_entry(readers, held, group, (lane, index), block, |code| {
                    grid.entry(code as usize).ok_or_else(|| out_of_table(code))
                })?;
                let magnitude = make(((held.entry >> (8 * (index % lanes))) & 0xff) as i32);
                if self.negative(readers, sign, held, (lane, index), block, &out_of_table)? {
                    -magnitude
                } else {
                    magnitude
                }
            }
            Values::Delta {
                grid,
                delta,
                unit,
                shared,
                ..
            } => {
                let group = if *shared { 8 } else { 1 };
                self.refresh_entry(readers, held, group, (lane, index), block, |code| {
                    grid.get(code as usize)
                        .copied()
                        .ok_or_else(|| out_of_table(code))
                })?;
                let level = i32::from(((held.entry >> (8 * (index % 8))) & 0xff) as u8 as i8);
                let bit = readers.side.as_mut().map_or(0, |reader| {
                    read_bits(block, reader.take(lane), delta.plane.bits)
                });
                let sign = if bit != 0 { -1 } else { 1 };
                // the walker formed this numerator in i16; shifts above seven are refused at plan time
                let inverse = self.inverse.unwrap_or_else(|| make(1));
                make(level * i32::from(*unit) + sign) * inverse
            }
        })
    }

    #[inline(always)]
    fn refresh_entry(
        &self,
        readers: &mut Readers,
        held: &mut Held,
        group: usize,
        (lane, index): (usize, usize),
        block: &[u8],
        lookup: impl FnOnce(u32) -> Result<u64, NumericError>,
    ) -> Result<(), NumericError> {
        if index.is_multiple_of(group) {
            let code = self.code(readers, lane, index, block);
            held.entry = lookup(code)?;
        } else {
            self.skip_code(readers, lane);
        }
        Ok(())
    }

    #[inline(always)]
    fn negative(
        &self,
        readers: &mut Readers,
        sign: &SignPlan,
        held: &mut Held,
        (lane, index): (usize, usize),
        block: &[u8],
        out_of_table: &impl Fn(u32) -> NumericError,
    ) -> Result<bool, NumericError> {
        let Some(reader) = readers.side.as_mut() else {
            return Ok(false);
        };
        let address = reader.take(lane);
        let Some(rows) = sign.table else {
            return Ok(read_bits(block, address, sign.access.plane.bits) != 0);
        };
        if !sign.shared || lane == 0 || index.is_multiple_of(8) {
            let raw = read_bits(block, address, sign.access.plane.bits);
            held.row = *rows.get(raw as usize).ok_or_else(|| out_of_table(raw))?;
        }
        Ok((held.row >> (index % 8)) & 1 == 1)
    }
}

fn check_sizes(
    format: &NumericFormat,
    block_len: usize,
    out_len: usize,
) -> Result<(), NumericError> {
    let expected_bytes = usize::from(format.bytes_per_block());
    if block_len != expected_bytes {
        return Err(NumericError::BlockSizeMismatch {
            format: format_name(format),
            found: block_len,
            expected: expected_bytes,
        });
    }
    let expected_values = usize::from(format.elements_per_block());
    if out_len != expected_values {
        return Err(NumericError::OutputSizeMismatch {
            found: out_len,
            expected: expected_values,
        });
    }
    Ok(())
}

/// Decode one block through a lowered plan. `block` must be `bytes_per_block` bytes and `out`
/// must hold `elements_per_block` values.
///
/// # Errors
/// [`NumericError::BlockSizeMismatch`], [`NumericError::OutputSizeMismatch`] and
/// [`NumericError::LevelOutOfTable`] for a code outside the ladder.
pub fn decode_block<Real, Decode, FromInt, MulAdd, MinTerm, ScaledSub>(
    plan: &DecodePlan,
    block: &[u8],
    out: &mut [Real],
    ops: &LaneOps<Decode, FromInt, MulAdd, MinTerm, ScaledSub>,
) -> Result<(), NumericError>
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
    let format = &plan.format;
    check_sizes(format, block.len(), out.len())?;
    match (&plan.block, format) {
        // a single block does not repay building a code table: none is made here
        (Some(block_plan), _) => {
            Executor::new(format, block_plan, ops, false).decode(format, block, out)
        }
        (None, NumericFormat::Scalar(layout)) => {
            out[0] = (ops.decode)(le_code(block), *layout);
            Ok(())
        }
        (None, _) => Err(unsound(
            format,
            "a block format planned without a block plan",
        )),
    }
}

/// Decode `data`, a whole number of blocks, through `plan`: [`decode_block`] per block with no
/// per-block setup. Returns the block count.
///
/// # Errors
/// [`NumericError::InputNotBlockMultiple`], [`NumericError::OutputSizeMismatch`] and what
/// [`decode_block`] reports.
pub fn decode_payload<Real, Decode, FromInt, MulAdd, MinTerm, ScaledSub>(
    plan: &DecodePlan,
    data: &[u8],
    out: &mut [Real],
    ops: &LaneOps<Decode, FromInt, MulAdd, MinTerm, ScaledSub>,
) -> Result<usize, NumericError>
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
    let format = &plan.format;
    let block_bytes = usize::from(format.bytes_per_block());
    let elements = usize::from(format.elements_per_block());
    if block_bytes == 0 || !data.len().is_multiple_of(block_bytes) {
        return Err(NumericError::InputNotBlockMultiple {
            format: format_name(format),
            found: data.len(),
            block_bytes,
        });
    }
    let block_count = data.len() / block_bytes;
    if out.len() != block_count * elements {
        return Err(NumericError::OutputSizeMismatch {
            found: out.len(),
            expected: block_count * elements,
        });
    }
    let blocks = data
        .chunks_exact(block_bytes)
        .zip(out.chunks_exact_mut(elements));
    // one executor for the payload: its code table is built once, not per block
    match plan.executor(ops) {
        Some(executor) => {
            for (block, chunk) in blocks {
                executor.decode_block(block, chunk)?;
            }
        }
        None => {
            for (block, chunk) in blocks {
                decode_block(plan, block, chunk, ops)?;
            }
        }
    }
    Ok(block_count)
}
