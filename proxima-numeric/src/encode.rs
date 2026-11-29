//! The inverse of [`crate::decode`]: `f32` values into any format this crate can describe.
//!
//! Reading is exact and total; writing is quantization, so every arm either produces bytes or
//! names what it cannot express. The matrix this module fills:
//!
//! - `Scalar(layout)` — one value per element, through [`crate::float_layout_codec::encode`],
//!   whose rounding and special-value policy are the format's own.
//! - `Block(layout)` with integer codes — a run of codes under a shared absolute-maximum scale,
//!   fitted per run and written back through the layout's own planes. A layout that
//!   [`FormatCodec::for_format`] resolves with [`FormatCodec::can_encode`] is encoded by that codec
//!   ([`crate::block_codec`], whose bytes match llama.cpp's `quantize_row_*_ref` for Q4_0, Q5_0,
//!   Q8_0, Q8_1 and TQ2_0); only the layouts the table cannot encode run the walker in this module.
//!   `proxima-gguf`'s `block_layout_encode` is a thin adapter over [`encode_blocks`].
//! - `Block(layout)` with float codes — the OCP MX and NV `E2M1` fields and the FP6 `E3M2` field:
//!   the code is a small float, so the nearest code is the nearest representable value, chosen
//!   through [`crate::float_layout_codec::encode`] rather than by rounding a ratio.
//! - mixed-radix packings (`TQ1_0`, `PTQ1_0`) — a code is a base-3 lane of a shared storage word,
//!   so the writer assembles the whole word and stores it once; `pack_digits` is the exact inverse
//!   of the decoder's lane extraction, checked over every digit string the packings can produce.
//! - `Levels` with a linear ladder (ternary) — the same machinery as an integer code: a trit *is*
//!   a narrow integer code under the layout's bias and step.
//! - `Levels(Explicit)` — IQ4_NL's trained 16-entry ladder: the scale is fitted so the block peak
//!   lands on the largest table magnitude, and every code is the nearest table entry.
//!
//! The census test pins which of the 36 formats land in which arm. Two families refuse, each
//! because one shared absolute-maximum scale is the wrong model rather than because the code is
//! missing: the K-quants (a sub-block scale and a stored min per sub-block, chosen by a
//! quantization-aware search) and the trained codebooks (`IQ1_*`..`IQ4_XS`, whose tables the
//! walker does not carry).
//!
//! The walker divides each value by the scale already rounded to its stored width; llama.cpp
//! multiplies by the inverse of the unrounded scale (and Q4_0 and Q5_0 fit the signed maximum, not
//! the peak). The two differ by a code on some elements, which is why a layout with a codec never
//! takes the walker: the walker is the encoder of last resort, not a second encoder. The one
//! exception is a layout that holds `Q8_1`'s stored-sum slot without a codec (`Q8_1_GROUPED`, four
//! `Q8_1` runs behind one header): it is `Q8_1` by definition, so each run takes llama's
//! unrounded-scale inverse and the sum is taken against the unrounded scale, as in the flat codec.

use crate::block_codec::is_float_rule;
use crate::block_layout::{BlockLayout, Plane, PlaneCursor};
use crate::convert::{Overflow, Rounding};
use crate::encode_rule::{CodeRounding, EncodeRule, ScaleRounding};
use crate::error::NumericError;
use crate::float_layout::FloatLayout;
use crate::float_layout_codec;
use crate::format::{LevelTable, NumericFormat};
use crate::format_codec::FormatCodec;
use crate::block_layout::SubFit;
use crate::fit_scalar::FitOps;
use crate::fused;
use crate::range_fit::nearest_even;
use crate::two_level::{encode_symmetric, encode_two_level, put_float};

const MAX_CODE_BITS: u8 = 12;
const SUM_BYTES: usize = 2;

/// Which writer a layout's element codes need.
#[derive(Debug, Clone, Copy)]
enum Codes {
    /// Narrow integers under the layout's multiplier and bias: every one-, two-, four- and
    /// eight-bit code this workspace stores.
    Integer { lowest: i32, highest: i32 },
    /// A float layout's own values: the OCP MX and NV `E2M1` and FP6 `E3M2` fields, whose code is
    /// a small float rather than an integer, so the nearest code is the nearest *representable
    /// value* and not a rounded ratio.
    Float,
}

/// A layout's code range and value mapping, read once per run of blocks.
#[derive(Debug, Clone, Copy)]
struct Linear {
    codes: Codes,
    code_layout: FloatLayout,
    reach: f32,
    multiplier: f32,
    bias: f32,
    sum_gap: Option<usize>,
}

fn code_bits(layout: &BlockLayout) -> u8 {
    layout.element.low.bits + layout.element.high.map_or(0, |plane| plane.bits)
}

/// How many codes a layout holds: a mixed-radix packing names its radix, every other code its
/// plane width.
fn code_space(layout: &BlockLayout) -> u32 {
    if layout.element.packed_radix > 1 {
        u32::from(layout.element.packed_radix)
    } else {
        1u32 << code_bits(layout)
    }
}

/// The lowest and highest value a code stands for, over the layout's whole code space. Codes that
/// decode to a non-finite value are not levels and are skipped.
fn code_value_range(layout: &BlockLayout) -> (f32, f32) {
    (0..code_space(layout)).fold(
        (f32::INFINITY, f32::NEG_INFINITY),
        |(lowest, highest), raw| {
            let value = float_layout_codec::decode(raw, layout.element.code);
            if value.is_finite() {
                (lowest.min(value), highest.max(value))
            } else {
                (lowest, highest)
            }
        },
    )
}

fn check_linear(layout: &BlockLayout) -> Result<bool, &'static str> {
    if layout.sub.is_some() {
        return Err("sub-blocks carry their own scales");
    }
    if layout.min.is_some() {
        return Err("a stored min is not an absolute-maximum scale");
    }
    if layout.element.packed_radix > 1 && layout.runs() > 1 {
        return Err("mixed-radix codes spread over several scale runs");
    }
    if code_bits(layout) > MAX_CODE_BITS {
        return Err("element codes wider than the encoder walks");
    }
    if layout.element.code.exponent_bits == 0 {
        return Ok(false);
    }
    float_layout_codec::layout_supported(&layout.element.code)
        .map(|()| true)
        .map_err(|_| "element codes outside the scalar codec")
}

fn touches(plane: &Plane, elements: usize, bytes: core::ops::Range<usize>) -> bool {
    (0..elements).any(|index| bytes.contains(&(plane.address(index) / 8)))
}

/// llama's `Q8_1` carries `s = d * sum(q)` in the two bytes after the scale; a layout that leaves
/// those bytes free -- no code there, and no other run's scale there -- is the one place a
/// consumer reads it.
fn sum_slot(layout: &BlockLayout) -> Option<usize> {
    let gap = usize::from(layout.scale.layout.width()).div_ceil(8);
    let elements = usize::from(layout.elements);
    let planes = [Some(layout.element.low), layout.element.high];
    let free = (0..layout.runs()).all(|run| {
        let start = layout.run_scale_byte(run) + gap;
        let bytes = start..start + SUM_BYTES;
        bytes.end <= usize::from(layout.block_bytes)
            && planes
                .iter()
                .flatten()
                .all(|plane| !touches(plane, elements, bytes.clone()))
            && (0..layout.runs()).all(|other| {
                let at = layout.run_scale_byte(other);
                bytes.end <= at || bytes.start >= at + gap
            })
    });
    free.then_some(gap)
}

fn linear(layout: &BlockLayout) -> Result<Linear, &'static str> {
    let float_codes = check_linear(layout)?;
    let (lowest_code, highest_code) = code_value_range(layout);
    let multiplier = f32::from(layout.multiplier);
    let bias = f32::from(layout.element.bias);
    let value_low = multiplier * lowest_code - bias;
    let value_high = multiplier * highest_code - bias;
    let reach = value_high.min(-value_low);
    if reach <= 0.0 {
        return Err("no code magnitude on both sides of zero");
    }
    let codes = if float_codes {
        Codes::Float
    } else {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "a narrow integer code decodes to its own integer, so the walk is exact"
        )]
        Codes::Integer {
            lowest: lowest_code as i32,
            highest: highest_code as i32,
        }
    };
    Ok(Linear {
        codes,
        code_layout: layout.element.code,
        reach,
        multiplier,
        bias,
        sum_gap: sum_slot(layout),
    })
}

impl Linear {
    fn code_for(&self, value: f32, scale: f32, (lowest, highest): (i32, i32)) -> i32 {
        let scaled = if scale == 0.0 { 0.0 } else { value / scale };
        #[expect(
            clippy::cast_possible_truncation,
            reason = "the quotient is clamped into the code range immediately after"
        )]
        let code = libm::roundf((scaled + self.bias) / self.multiplier) as i32;
        code.clamp(lowest, highest)
    }

    /// llama's `Q8_1` rule (`quantize_row_q8_1_ref`, `quantize_mmq_q8_1`): the code is
    /// `roundf(value * (1 / d))` with `d` the unrounded `peak / reach`, so the stored half-width
    /// scale never enters the codes. A `d` that stores as zero or with a non-finite inverse codes
    /// every value as zero, the same fill [`crate::block_codec`] gives a flat `Q8_1`.
    fn code_by_inverse(&self, value: f32, stored: f32, scale: f32, (lowest, highest): (i32, i32)) -> i32 {
        let degenerate = scale == 0.0 || stored == 0.0 || !(1.0 / stored).is_finite();
        let inverse = if degenerate { 0.0 } else { 1.0 / scale };
        #[expect(
            clippy::cast_possible_truncation,
            reason = "the product is clamped into the code range immediately after"
        )]
        let code = libm::roundf((value * inverse + self.bias) / self.multiplier) as i32;
        code.clamp(lowest, highest)
    }

    fn value_of(&self, code: i32) -> f32 {
        self.multiplier * code as f32 - self.bias
    }
}

fn put_bits(plane: &Plane, cursor: &mut PlaneCursor, bits: u32, block: &mut [u8]) {
    put_bits_at(plane.bits, cursor.address(), bits, block);
    cursor.advance();
}

pub(crate) fn put_bits_at(width: u8, at: usize, bits: u32, block: &mut [u8]) {
    let mask = (1u32 << width) - 1;
    let mut value = bits & mask;
    let mut address = at;
    let mut written = 0u32;
    while written < u32::from(width) {
        let within = (address % 8) as u32;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "a byte-wide write of the low eight bits"
        )]
        {
            block[address / 8] |= (value << within) as u8;
        }
        value >>= 8 - within;
        written += 8 - within;
        address += usize::from(8 - within as u8);
    }
}

pub(crate) fn cursors_of(layout: &BlockLayout) -> [PlaneCursor; 2] {
    let mut cursors = [layout.element.low.cursor(), layout.element.low.cursor()];
    if let Some(high) = &layout.element.high {
        cursors[1] = high.cursor();
    }
    cursors
}

pub(crate) fn put_code(layout: &BlockLayout, cursors: &mut [PlaneCursor; 2], raw: u32, block: &mut [u8]) {
    let element = &layout.element;
    put_bits(&element.low, &mut cursors[0], raw, block);
    if let Some(high) = &element.high {
        put_bits(high, &mut cursors[1], raw >> element.low.bits, block);
    }
}

fn put_scale(layout: &BlockLayout, offset: usize, code: u32, block: &mut [u8]) {
    let bytes = usize::from(layout.scale.layout.width().div_ceil(8));
    for byte in 0..bytes {
        block[offset + byte] = (code >> (8 * byte)) as u8;
    }
}

/// The scale a block's peak is stored at, read back so the codes round against the value the
/// decoder will use.
///
/// A scale with a mantissa rounds to the nearest stored value; that is the incumbent's rule and it
/// keeps the top element within one code step. A scale with **no** mantissa (`E8M0`, one bit of
/// resolution) cannot: rounding `peak / reach` down to the nearest power of two is a 41% error and
/// the peak then clamps to the largest code, so the quotient is rounded *away from zero* instead
/// and the block peak always lands inside the code range.
fn stored_scale(peak: f32, reach: f32, layout: FloatLayout) -> (u32, f32) {
    let rounding = if layout.mantissa_bits == 0 {
        Rounding::AwayFromZero
    } else {
        Rounding::NearestTiesEven
    };
    let mut nan_count = 0;
    let code = float_layout_codec::encode_with(
        peak / reach,
        layout,
        rounding,
        Overflow::Format,
        &mut nan_count,
    );
    (code, float_layout_codec::decode(code, layout))
}

/// The finite value of each code of a float-coded layout, in code order; a code that is not a
/// finite number (a NaN or infinity of the layout's specials) is infinite here, so the nearest-code
/// search never picks it.
struct CodeGrid {
    levels: [f32; MAX_GRID],
    count: usize,
}

/// The most codes a rule-fitted float code can have: eight bits.
const MAX_GRID: usize = 256;

impl CodeGrid {
    fn of(layout: &BlockLayout) -> Self {
        let count = code_space(layout).min(MAX_GRID as u32) as usize;
        let mut levels = [f32::INFINITY; MAX_GRID];
        for (raw, level) in levels.iter_mut().enumerate().take(count) {
            let value = float_layout_codec::decode(raw as u32, layout.element.code);
            if value.is_finite() {
                *level = value;
            }
        }
        Self { levels, count }
    }

    /// The first code, in code order, whose value times `scale` is nearest `value` in `f32`.
    fn nearest(&self, scale: f32, value: f32) -> u32 {
        let mut best = 0usize;
        let mut best_error = (self.levels[0] * scale - value).abs();
        for (code, level) in self.levels.iter().enumerate().take(self.count).skip(1) {
            let error = (level * scale - value).abs();
            if error < best_error {
                best = code;
                best_error = error;
            }
        }
        best as u32
    }
}

/// `floor(log2(value))` of a positive `f32`, read from its exponent field (and, below the normal
/// range, its leading mantissa bit), so it never rounds a value just under a power of two up to it.
fn floor_log2(value: f32) -> i32 {
    let bits = value.to_bits();
    let exponent = ((bits >> 23) & 0xff) as i32;
    if exponent == 0 {
        let mantissa = bits & 0x7f_ffff;
        return 31 - mantissa.leading_zeros() as i32 - 149;
    }
    exponent - 127
}

/// The value a block's scale field is asked to store for `peak`, under `rule`.
fn scale_target(rule: &EncodeRule, peak: f32, reach: f32) -> (f32, Rounding) {
    let (target, rounding) = unfloored_scale_target(rule, peak, reach);
    match rule.min_scale_exponent {
        Some(floor) => (target.max(libm::ldexpf(1.0, i32::from(floor))), rounding),
        None => (target, rounding),
    }
}

fn unfloored_scale_target(rule: &EncodeRule, peak: f32, reach: f32) -> (f32, Rounding) {
    match rule.scale_rounding {
        ScaleRounding::Stored => (peak / reach, Rounding::NearestTiesEven),
        ScaleRounding::PowerOfTwoCeil if peak > 0.0 => (peak / reach, Rounding::AwayFromZero),
        ScaleRounding::PowerOfTwoCeil => (0.0, Rounding::NearestTiesEven),
        ScaleRounding::PowerOfTwoFloor => {
            if peak > 0.0 {
                let exponent = (floor_log2(peak) - floor_log2(reach)).clamp(-149, 127);
                (libm::ldexpf(1.0, exponent), Rounding::NearestTiesEven)
            } else {
                (0.0, Rounding::NearestTiesEven)
            }
        }
    }
}

/// The scale code a block run stores for its `peak` and the value that code decodes to.
fn rule_scale(rule: &EncodeRule, peak: f32, reach: f32, layout: FloatLayout) -> (u32, f32) {
    let (target, rounding) = scale_target(rule, peak, reach);
    let mut nan_count = 0;
    let code = float_layout_codec::encode_with(target, layout, rounding, Overflow::Format, &mut nan_count);
    (code, float_layout_codec::decode(code, layout))
}

/// The magnitude peak of a run in element order; a NaN never raises it, as in llama.cpp's
/// `if (amax < fabsf(v))`.
fn run_peak(run: &[f32]) -> f32 {
    run.iter().fold(0.0f32, |peak, value| {
        let magnitude = value.abs();
        if peak < magnitude { magnitude } else { peak }
    })
}

/// One block of a float-coded layout written by `rule`: each scale run fitted to its own peak,
/// every element then coded under the stored scale. The one host arithmetic of a float rule; the
/// device encode is rendered from the same fields.
fn quantize_rule_block(
    layout: &BlockLayout,
    rule: &EncodeRule,
    reach: f32,
    grid: &CodeGrid,
    input: &[f32],
    block: &mut [u8],
) {
    block.fill(0);
    let mut cursors = cursors_of(layout);
    for (run, group) in input.chunks(usize::from(layout.run_elements())).enumerate() {
        let (scale_code, scale) = rule_scale(rule, run_peak(group), reach, layout.scale.layout);
        #[expect(clippy::cast_possible_truncation, reason = "a block holds at most 32 runs")]
        put_scale(layout, layout.run_scale_byte(run as u16), scale_code, block);
        for value in group {
            let raw = match rule.rounding {
                CodeRounding::NearestCodeValue => grid.nearest(scale, *value),
                _ => {
                    let target = if scale == 0.0 { 0.0 } else { value / scale };
                    float_layout_codec::encode(target, layout.element.code)
                }
            };
            put_code(layout, &mut cursors, raw, block);
        }
    }
}

/// Encodes whole blocks of `values` into the front of `out` by a float `rule`; `reach` is
/// [`reach`] of the layout. The caller has checked the element count and the window.
pub(crate) fn encode_rule_blocks(
    layout: &BlockLayout,
    rule: &EncodeRule,
    reach: f32,
    values: &[f32],
    out: &mut [u8],
) {
    let grid = CodeGrid::of(layout);
    let block_bytes = usize::from(layout.block_bytes);
    for (group, block) in values
        .chunks(usize::from(layout.elements))
        .zip(out.chunks_mut(block_bytes))
    {
        quantize_rule_block(layout, rule, reach, &grid, group, block);
    }
}

fn quantize_run(
    layout: &BlockLayout,
    shape: &Linear,
    bounds: (i32, i32),
    run: u16,
    input: &[f32],
    cursors: &mut [PlaneCursor; 2],
    block: &mut [u8],
) {
    let peak = input
        .iter()
        .fold(0.0f32, |peak, value| peak.max(value.abs()));
    let (scale_code, stored) = stored_scale(peak, shape.reach, layout.scale.layout);
    let scale_at = layout.run_scale_byte(run);
    put_scale(layout, scale_at, scale_code, block);
    let scale = if shape.sum_gap.is_some() { peak / shape.reach } else { stored };
    let mut value_sum = 0.0f32;
    for value in input {
        let code = if shape.sum_gap.is_some() {
            shape.code_by_inverse(*value, stored, scale, bounds)
        } else {
            shape.code_for(*value, scale, bounds)
        };
        put_code(
            layout,
            cursors,
            float_layout_codec::encode(code as f32, layout.element.code),
            block,
        );
        value_sum += shape.value_of(code);
    }
    if let Some(gap) = shape.sum_gap {
        let at = scale_at + gap;
        let code = float_layout_codec::encode(scale * value_sum, FloatLayout::F16);
        block[at..at + SUM_BYTES].copy_from_slice(&(code as u16).to_le_bytes());
    }
}

fn quantize_block(
    layout: &BlockLayout,
    shape: &Linear,
    input: &[f32],
    block: &mut [u8],
) -> Result<(), NumericError> {
    if layout.element.packed_radix > 1 {
        return quantize_radix_block(layout, shape, input, block);
    }
    if matches!(shape.codes, Codes::Float) {
        if let Some(rule) = layout.encode_rule().filter(is_float_rule) {
            if input.iter().any(|value| !value.is_finite()) {
                return Err(NumericError::NonFinite { format: format_of(layout) });
            }
            encode_rule_blocks(layout, &rule, shape.reach, input, block);
            return Ok(());
        }
        let code_layout = shape.code_layout;
        return quantize_coded_block(layout, shape.reach, input, block, |target| {
            float_layout_codec::encode(target, code_layout)
        });
    }
    if input.iter().any(|value| !value.is_finite()) {
        return Err(NumericError::NonFinite {
            format: format_of(layout),
        });
    }
    let Codes::Integer { lowest, highest } = shape.codes else {
        return Err(NumericError::UnsupportedEncode {
            format: format_of(layout),
            reason: "a non-integer code reached the integer writer",
        });
    };
    block.fill(0);
    let mut cursors = cursors_of(layout);
    for (run, group) in input
        .chunks(usize::from(layout.run_elements()))
        .enumerate()
    {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "a block holds at most 32 runs and each is at most 256 elements"
        )]
        quantize_run(
            layout,
            shape,
            (lowest, highest),
            run as u16,
            group,
            &mut cursors,
            block,
        );
    }
    Ok(())
}

/// The most lanes a shared storage word carries (`TQ1_0` packs five trits into one byte).
const MAX_LANES: usize = 8;

/// The digits a storage word holds, read exactly as [`crate::decode`] reads them.
fn unpack_digits(word: u32, lanes: usize, radix: u32, bits: u8, out: &mut [u32]) {
    let span = (1u32 << bits) - 1;
    for (lane, slot) in out.iter_mut().take(lanes).enumerate() {
        let factor = radix.pow(lane as u32);
        let residue = word.wrapping_mul(factor) & span;
        *slot = (residue * radix) >> bits;
    }
}

/// The storage word whose lanes unpack to `digits`, or `None` when no byte of the word space
/// carries exactly this digit string.
///
/// The ideal word is the base-`radix` integer scaled into `bits`; the floor of that can lose the
/// last lane, so the candidates around it are tried and the first exact one wins. The exhaustive
/// test covers every digit string the workspace's packings can produce.
fn pack_digits(digits: &[u32], radix: u32, bits: u8) -> Option<u32> {
    let span = 1u32 << bits;
    let lanes = digits.len();
    let total = radix.checked_pow(lanes as u32)?;
    let mut integer = 0u32;
    for digit in digits {
        integer = integer * radix + *digit;
    }
    let base = integer.saturating_mul(span) / total;
    let mut candidate = base.saturating_sub(1);
    let mut unpacked = [0u32; MAX_LANES];
    while candidate <= base + 2 && candidate < span {
        unpack_digits(candidate, lanes, radix, bits, &mut unpacked);
        if unpacked[..lanes] == *digits {
            return Some(candidate);
        }
        candidate += 1;
    }
    None
}

/// A block whose codes share storage words: `TQ1_0` and `PTQ1_0` pack five base-3 digits into one
/// byte, so a code is a lane of a word rather than a field of its own. One scale per block, the
/// same absolute-maximum rule as every other block format.
fn quantize_radix_block(
    layout: &BlockLayout,
    shape: &Linear,
    input: &[f32],
    block: &mut [u8],
) -> Result<(), NumericError> {
    if input.iter().any(|value| !value.is_finite()) {
        return Err(NumericError::NonFinite {
            format: format_of(layout),
        });
    }
    block.fill(0);
    let peak = input
        .iter()
        .fold(0.0f32, |peak, value| peak.max(value.abs()));
    let (scale_code, scale) = stored_scale(peak, shape.reach, layout.scale.layout);
    put_scale(layout, layout.run_scale_byte(0), scale_code, block);
    let Codes::Integer { lowest, highest } = shape.codes else {
        return Err(NumericError::UnsupportedEncode {
            format: format_of(layout),
            reason: "a non-integer code reached the mixed-radix writer",
        });
    };
    let bounds = (lowest, highest);
    let coded = &layout.element;
    let radix = u32::from(coded.packed_radix);
    for region in coded
        .regions
        .iter()
        .take(usize::from(coded.region_count))
    {
        let axis = usize::from(region.digit_axis);
        let lanes = usize::from(region.source.digits[axis].radix);
        let before = region
            .source
            .digits
            .iter()
            .take(axis)
            .fold(1usize, |product, digit| product * usize::from(digit.radix));
        let start = usize::from(region.start);
        let elements = usize::from(region.elements);
        for word in 0..before.min(elements) {
            let mut digits = [0u32; MAX_LANES];
            let mut present = 0usize;
            for (lane, slot) in digits.iter_mut().take(lanes).enumerate() {
                let local = word + lane * before;
                if local >= elements {
                    break;
                }
                let code = shape.code_for(input[start + local], scale, bounds);
                *slot = float_layout_codec::encode(code as f32, coded.code);
                present += 1;
            }
            let Some(packed) = pack_digits(&digits[..present], radix, region.source.bits) else {
                return Err(NumericError::UnsupportedEncode {
                    format: format_of(layout),
                    reason: "a packed-radix word with no exact storage",
                });
            };
            put_bits_at(region.source.bits, region.source.address(word), packed, block);
        }
    }
    Ok(())
}

/// A block whose code is picked from a discrete set rather than computed as a ratio: a trained
/// ladder (`IQ4_NL`), or a float element layout (`E2M1`, `E3M2`). The scale places the block peak
/// on `reach`, then `choose` maps the scaled value to its code.
fn quantize_coded_block(
    layout: &BlockLayout,
    reach: f32,
    input: &[f32],
    block: &mut [u8],
    choose: impl Fn(f32) -> u32,
) -> Result<(), NumericError> {
    if input.iter().any(|value| !value.is_finite()) {
        return Err(NumericError::NonFinite {
            format: format_of(layout),
        });
    }
    if layout.element.packed_radix > 1 {
        return Err(NumericError::UnsupportedEncode {
            format: format_of(layout),
            reason: "a discrete ladder over mixed-radix codes needs the region writer",
        });
    }
    block.fill(0);
    let mut cursors = cursors_of(layout);
    for (run, group) in input
        .chunks(usize::from(layout.run_elements()))
        .enumerate()
    {
        let peak = group
            .iter()
            .fold(0.0f32, |peak, value| peak.max(value.abs()));
        let (scale_code, scale) = stored_scale(peak, reach, layout.scale.layout);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "a block holds at most 32 runs"
        )]
        let scale_at = layout.run_scale_byte(run as u16);
        put_scale(layout, scale_at, scale_code, block);
        for value in group {
            let target = if scale == 0.0 { 0.0 } else { value / scale };
            put_code(layout, &mut cursors, choose(target), block);
        }
    }
    Ok(())
}

pub(crate) fn format_of(layout: &BlockLayout) -> &'static str {
    NumericFormat::ALL
        .iter()
        .find(|format| format.block_layout().as_ref() == Some(layout))
        .and_then(NumericFormat::name)
        .unwrap_or("block")
}

/// The largest value magnitude `layout` reaches on both sides of zero, in units of its scale: the
/// divisor of the block maximum, and the test of whether this module encodes `layout` at all.
///
/// # Errors
/// [`NumericError::UnsupportedEncode`] naming what the layout has that a shared absolute-maximum
/// scale cannot express.
pub fn reach(layout: &BlockLayout) -> Result<f32, NumericError> {
    linear(layout)
        .map(|shape| shape.reach)
        .map_err(|reason| NumericError::UnsupportedEncode {
            format: format_of(layout),
            reason,
        })
}

fn packed_geometry(
    format: &NumericFormat,
    values: &[f32],
    out: &[u8],
) -> Result<(usize, usize, usize), NumericError> {
    let elements = usize::from(format.elements_per_block());
    let block_bytes = usize::from(format.bytes_per_block());
    if elements == 0 || block_bytes == 0 {
        return Err(NumericError::InvalidGeometry {
            format: format.name().unwrap_or("unnamed"),
            reason: "a format with no elements or bytes",
        });
    }
    if !values.len().is_multiple_of(elements) {
        return Err(NumericError::InputNotElementMultiple {
            format: format.name().unwrap_or("unnamed"),
            found: values.len(),
            elements,
        });
    }
    let block_count = values.len() / elements;
    let expected = block_count * block_bytes;
    if out.len() != expected {
        return Err(NumericError::OutputSizeMismatch {
            found: out.len(),
            expected,
        });
    }
    crate::decode::geometry_fits(format)?;
    Ok((elements, block_bytes, block_count))
}

// a scalar's geometry is its layout, so a named layout needs no geometry check beyond encode_slice's own
#[inline]
fn encode_scalar_blocks(
    format: &NumericFormat,
    layout: &FloatLayout,
    values: &[f32],
    out: &mut [u8],
) -> Result<usize, NumericError> {
    float_layout_codec::encode_slice(layout, values, out)
        .map_err(|fault| fault.into_error(layout, format.name().unwrap_or("unnamed")))?;
    Ok(values.len().checked_div(usize::from(format.packed_elements())).unwrap_or(0))
}

// the codec writes into the front of a window and takes any value; this entry keeps its contract of an
// exact-size output and a typed refusal of a nan or infinity
fn encode_with_codec(
    format: &NumericFormat,
    codec: &FormatCodec,
    values: &[f32],
    out: &mut [u8],
) -> Result<usize, NumericError> {
    let (_elements, _block_bytes, block_count) = packed_geometry(format, values, out)?;
    if values.iter().any(|value| !value.is_finite()) {
        return Err(NumericError::NonFinite {
            format: format.block_layout().as_ref().map_or("block", format_of),
        });
    }
    codec.encode(values, out)?;
    Ok(block_count)
}

/// Encode `values` into `format`, writing `bytes_per_block` bytes per `elements_per_block` values,
/// and returns the block count.
///
/// One value per block for a scalar format; a whole block of `f32` for every block and level-set
/// format whose geometry a shared absolute-maximum scale can express.
///
/// # Errors
/// [`NumericError::InputNotElementMultiple`] when `values` is not a whole number of blocks,
/// [`NumericError::OutputSizeMismatch`] when `out` is not exactly the packed byte count,
/// [`NumericError::UnsupportedEncode`] for a format this module cannot quantize, and
/// [`NumericError::NonFinite`] for a NaN or infinite block element.
pub fn encode_blocks(
    format: &NumericFormat,
    values: &[f32],
    out: &mut [u8],
) -> Result<usize, NumericError> {
    if !matches!(format, NumericFormat::Scalar(_))
        && let Some(codec) = FormatCodec::for_format(format).filter(FormatCodec::can_encode)
    {
        return encode_with_codec(format, &codec, values, out);
    }
    match format {
        NumericFormat::Scalar(layout) => encode_scalar_blocks(format, layout, values, out),
        NumericFormat::Block(layout) => {
            let (elements, block_bytes, block_count) = packed_geometry(format, values, out)?;
            if let Some(search) = layout.sub.and_then(|sub| sub.search).filter(|search| search.kind != SubFit::MinMax) {
                let ops = FitOps {
                    group_max_eps: 1e-15,
                    mul_add: fused::fma,
                    magnitude: libm::fabsf,
                    nearest: nearest_even,
                    is_number: |value| value.is_finite(),
                };
                for (group, block) in values.chunks(elements).zip(out.chunks_mut(block_bytes)) {
                    encode_symmetric(layout, &search, &ops, group, block, |block, offset, value| {
                        put_float(layout.scale.layout, offset, value, block)
                    })?;
                }
                return Ok(block_count);
            }
            if let Some(rule) = layout.encode_rule().filter(|rule| rule.sub.is_some()) {
                for (group, block) in values.chunks(elements).zip(out.chunks_mut(block_bytes)) {
                    encode_two_level(layout, &rule, group, block)?;
                }
                return Ok(block_count);
            }
            let shape = linear(layout).map_err(|reason| NumericError::UnsupportedEncode {
                format: format.name().unwrap_or("block"),
                reason,
            })?;
            for (group, block) in values.chunks(elements).zip(out.chunks_mut(block_bytes)) {
                quantize_block(layout, &shape, group, block)?;
            }
            Ok(block_count)
        }
        NumericFormat::Levels(levels) => {
            let (elements, block_bytes, block_count) = packed_geometry(format, values, out)?;
            let name = format.name().unwrap_or("levels");
            let layout = levels.packing();
            match levels.levels {
                LevelTable::Linear { .. } => {
                    let shape = linear(&layout).map_err(|reason| NumericError::UnsupportedEncode {
                        format: name,
                        reason,
                    })?;
                    for (group, block) in values.chunks(elements).zip(out.chunks_mut(block_bytes))
                    {
                        quantize_block(&layout, &shape, group, block)?;
                    }
                    Ok(block_count)
                }
                LevelTable::Explicit(_) if layout.sub.is_some() => {
                    Err(NumericError::UnsupportedEncode {
                        format: name,
                        reason: "this ladder sits under sub-block scales the encoder does not fit",
                    })
                }
                LevelTable::Explicit(table) => {
                    let reach = ladder_reach(table);
                    for (group, block) in values.chunks(elements).zip(out.chunks_mut(block_bytes))
                    {
                        quantize_coded_block(&layout, reach, group, block, |target| {
                            nearest_level(table, target)
                        })?;
                    }
                    Ok(block_count)
                }
                LevelTable::SignedGrid { .. }
                | LevelTable::SignedGrid64 { .. }
                | LevelTable::DeltaGrid { .. } => {
                    Err(NumericError::UnsupportedEncode {
                        format: name,
                        reason: "this codebook has no inverse in this crate",
                    })
                }
            }
        }
    }
}

/// The magnitude a trained ladder reaches on both sides of zero, in table units.
fn ladder_reach(values: &[i8]) -> f32 {
    let low = values.iter().copied().min().unwrap_or(0) as f32;
    let high = values.iter().copied().max().unwrap_or(0) as f32;
    high.min(-low).max(1.0)
}

fn nearest_level(values: &[i8], target: f32) -> u32 {
    let mut best = 0usize;
    let mut best_distance = f32::INFINITY;
    for (index, level) in values.iter().enumerate() {
        let distance = (f32::from(*level) - target).abs();
        if distance < best_distance {
            best_distance = distance;
            best = index;
        }
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "a trained ladder has at most 256 entries"
    )]
    {
        best as u32
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block_layout::BlockLayout;
    use crate::encode_rule::ScaleArithmetic;
    use crate::numeric::NumericPolicy;
    use crate::decode::decode_blocks;

    /// half of a binary16 ulp at 1.0: every stored scale is a binary16, so the scale itself is
    /// only known to this much and every value inherits that relative error
    const F16_EPSILON: f32 = 1.0 / 1024.0;

    fn values(count: usize, seed: u64) -> std::vec::Vec<f32> {
        let mut state = seed | 1;
        (0..count)
            .map(|index| {
                state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
                let mut mixed = state;
                mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                mixed ^= mixed >> 31;
                let unit = (mixed >> 11) as f32 / (1u64 << 53) as f32;
                let signed = unit * 2.0 - 1.0;
                4.0 * signed * (1.0 + (index % 7) as f32)
            })
            .collect()
    }

    fn packed(format: &NumericFormat, input: &[f32]) -> std::vec::Vec<u8> {
        let elements = usize::from(format.elements_per_block());
        let bytes = usize::from(format.bytes_per_block());
        let mut out = std::vec![0u8; input.len() / elements * bytes];
        encode_blocks(format, input, &mut out).expect("a supported format encodes");
        out
    }

    fn decoded(format: &NumericFormat, packed: &[u8]) -> std::vec::Vec<f32> {
        let elements = usize::from(format.elements_per_block());
        let bytes = usize::from(format.bytes_per_block());
        let mut out = std::vec![0.0; packed.len() / bytes * elements];
        decode_blocks(format, packed, &mut out).expect("the bytes this encoder wrote decode");
        out
    }

    /// The scale the decoder reads back, for the formats whose scale is a binary16.
    fn grid_scale(peak: f32, reach: f32) -> f32 {
        stored_scale(peak, reach, FloatLayout::F16).1
    }

    fn peak_of(block: &[f32]) -> f32 {
        block.iter().fold(0.0f32, |peak, value| peak.max(value.abs()))
    }

    #[test]
    fn a_scalar_format_round_trips_every_code_its_layout_holds() {
        let format = NumericFormat::BFloat16;
        let input: std::vec::Vec<f32> = (0..512)
            .map(|step| crate::float_layout_codec::decode(step % 0x8000, FloatLayout::BF16))
            .collect();
        let bytes = packed(&format, &input);
        assert_eq!(bytes.len(), 512 * 2, "one binary16 per value");
        for (original, restore) in input.iter().zip(decoded(&format, &bytes)) {
            if original.is_nan() {
                assert!(restore.is_nan(), "a stored nan decodes to a nan");
            } else {
                assert_eq!(original.to_bits(), restore.to_bits());
            }
        }
    }

    #[test]
    fn q4_0_round_trips_within_half_a_code_of_its_block_peak() {
        let format = NumericFormat::Q4_0;
        let input = values(32 * 5, 0x5eed);
        let stated = reach(&BlockLayout::Q4_0).expect("q4_0 is a shared-scale layout");
        let restored = decoded(&format, &packed(&format, &input));
        for (originals, decodes) in input.chunks(32).zip(restored.chunks(32)) {
            let peak = peak_of(originals);
            let bound = (peak / stated) / 2.0 + 2.0 * peak * F16_EPSILON;
            for (original, restore) in originals.iter().zip(decodes) {
                assert!(
                    (original - restore).abs() <= bound,
                    "{original} decoded to {restore}, bound {bound}"
                );
            }
        }
    }

    #[test]
    fn encoding_a_decoded_q4_0_run_reproduces_its_own_bytes() {
        let format = NumericFormat::Q4_0;
        let first = packed(&format, &values(32 * 4, 0xfeed));
        let second = packed(&format, &decoded(&format, &first));
        assert_eq!(first, second, "the quantizer is idempotent on its own grid");
    }

    #[test]
    fn ternary_round_trips_onto_its_three_levels() {
        let format = NumericFormat::Tq20;
        let input = values(256 * 2, 0x7a1);
        let restored = decoded(&format, &packed(&format, &input));
        for (originals, decodes) in input.chunks(256).zip(restored.chunks(256)) {
            let peak = peak_of(originals);
            let bound = peak / 2.0 + 2.0 * peak * F16_EPSILON;
            let scale = grid_scale(peak, 1.0);
            for (original, restore) in originals.iter().zip(decodes) {
                assert!(
                    (original - restore).abs() <= bound,
                    "{original} decoded to {restore}, bound {bound}"
                );
                let units = restore / scale;
                assert!(
                    (units - units.round()).abs() < 1.0e-5,
                    "a trit lands on a whole level, not {units}"
                );
            }
        }
    }

    #[test]
    fn iq4_nl_round_trips_through_its_trained_ladder() {
        let format = NumericFormat::Iq4Nl;
        let input = values(32 * 4, 0x1a4);
        let table = crate::tables::KVALUES_IQ4_NL;
        let restored = decoded(&format, &packed(&format, &input));
        for (originals, decodes) in input.chunks(32).zip(restored.chunks(32)) {
            let peak = peak_of(originals);
            let scale = grid_scale(peak, ladder_reach(&table));
            let bound = 12.5 * scale + 2.0 * peak * F16_EPSILON;
            for (original, restore) in originals.iter().zip(decodes) {
                assert!(
                    (original - restore).abs() <= bound,
                    "{original} decoded to {restore}, bound {bound}"
                );
                let units = restore / scale;
                assert!(
                    table
                        .iter()
                        .any(|level| (f32::from(*level) - units).abs() < 1.0e-5),
                    "a code lands on a trained level, not {units}"
                );
            }
        }
    }

    /// The OCP MX v1.0 `E2M1` magnitude grid (§5.3.2 Table 4), ascending: the code for each is the
    /// index, and the sign bit is code 8.
    const E2M1_GRID: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

    #[test]
    fn mxfp4_writes_the_ocp_mx_block_byte_for_byte() {
        // one shared E8M0 scale byte (127 = 2^0), then element i in the low nibble of byte 1+(i%16)
        // and element i+16 in its high nibble; the grid is its own code, so the block is the codes
        // in order
        let mut input = std::vec![0.0; 32];
        for (index, value) in E2M1_GRID.iter().enumerate() {
            input[index] = *value;
            input[index + 8] = -*value;
        }
        let mut block = std::vec![0u8; 17];
        encode_blocks(&NumericFormat::Mxfp4, &input, &mut block).expect("mxfp4 encodes");
        // -0.0 takes code 0, not the sign-bit zero: the nearest-code search keeps the first of two
        // equally near codes, as llama.cpp's best_index_mxfp4 does
        let mut expected = std::vec![127u8, 0, 1, 2, 3, 4, 5, 6, 7, 0];
        expected.extend(9u8..16);
        assert_eq!(block, expected, "OCP MX E2M1 grid at scale 2^0");
    }

    #[test]
    fn nvfp4_writes_one_e4m3_scale_per_sixteen_and_six_bit_fields_do_not_straddle() {
        let mut input = std::vec![0.0; 64];
        for (index, value) in E2M1_GRID.iter().enumerate() {
            input[index] = *value;
            input[index + 8] = -*value;
        }
        let mut block = std::vec![0u8; 36];
        encode_blocks(&NumericFormat::Nvfp4, &input, &mut block).expect("nvfp4 encodes");
        // E4M3FN(1.0) is code 56, and the three runs above zero keep a zero scale
        let mut expected = std::vec![56u8, 0, 0, 0];
        expected.extend((0u8..8).map(|byte| byte | ((8 + byte) << 4)));
        expected.extend(std::iter::repeat_n(0u8, 24));
        assert_eq!(block, expected, "one E4M3 scale per 16 elements");
    }

    #[test]
    fn fp6_e3m2_writes_six_bit_fields_across_byte_boundaries() {
        // 28 is E3M2's largest magnitude (2^4 * 1.75, §5.3.2 Table 4), so a block of ones sits on
        // the top code 0b011111; six-bit fields do not divide a byte, so laid LSB-first they repeat
        // with period 3 bytes: byte0 111_01111, byte1 11_01111_1, byte2 1_01111_11
        let input = std::vec![1.0; 32];
        let mut block = std::vec![0u8; 26];
        encode_blocks(&NumericFormat::Fp6E3M2, &input, &mut block).expect("fp6 e3m2 encodes");
        let scale = uint16_bytes(&block[0..2]);
        let straddled: std::vec::Vec<u8> = (0..24).map(|step| [0xdf, 0xf7, 0x7d][step % 3]).collect();
        assert_eq!(&block[2..], &straddled[..], "six-bit top codes across byte borders");
        let mut wide = std::vec![0.0; 32];
        decode_blocks(&NumericFormat::Fp6E3M2, &block, &mut wide).expect("it decodes");
        for value in &wide {
            assert_eq!(value.to_bits(), (28.0 * scale).to_bits(), "the top code is 28");
        }
        assert!(
            (scale * 28.0 - 1.0).abs() < 1.0e-3,
            "the f16 scale carries the peak over the largest code, got {scale}"
        );
    }

    fn uint16_bytes(bytes: &[u8]) -> f32 {
        float_layout_codec::decode(u32::from(u16::from_le_bytes([bytes[0], bytes[1]])), FloatLayout::F16)
    }

    #[test]
    fn every_encodable_format_round_trips_its_own_values_and_the_census_is_pinned() {
        let mut encodable = std::vec::Vec::new();
        let mut refused = std::vec::Vec::new();
        for format in NumericFormat::ALL {
            let elements = usize::from(format.elements_per_block());
            let bytes = usize::from(format.bytes_per_block());
            let input: std::vec::Vec<f32> = (0..elements)
                .map(|index| (index % 7) as f32 / 4.0 - 0.75)
                .collect();
            let mut packed = std::vec![0u8; bytes];
            match encode_blocks(&format, &input, &mut packed) {
                Ok(blocks) => {
                    assert_eq!(blocks, 1, "{format:?} is one block");
                    let mut wide = std::vec![0.0; elements];
                    decode_blocks(&format, &packed, &mut wide).expect("what this encoder wrote decodes");
                    let mut again = std::vec![0u8; bytes];
                    encode_blocks(&format, &wide, &mut again).expect("a decoded block re-encodes");
                    let mut twice = std::vec![0.0; elements];
                    decode_blocks(&format, &again, &mut twice).expect("the second pass decodes");
                    for (once, twice) in wide.iter().zip(&twice) {
                        assert_eq!(
                            once.to_bits(),
                            twice.to_bits(),
                            "{format:?} drifted on a second pass"
                        );
                    }
                    encodable.push(format.name().unwrap_or("?"));
                }
                Err(NumericError::UnsupportedEncode { reason, .. }) => {
                    assert!(!reason.is_empty(), "{format:?} refuses without a reason");
                    refused.push(format.name().unwrap_or("?"));
                }
                Err(other) => panic!("{format:?} refused with {other:?}, not UnsupportedEncode"),
            }
        }
        assert_eq!(
            refused,
            [
                "iq1_s", "iq1_m",
                "iq2_xxs", "iq2_xs", "iq2_s", "iq3_xxs", "iq3_s", "iq4_xs",
            ],
            "pinned: the formats a shared scale cannot express"
        );
        assert_eq!(
            encodable.len() + refused.len(),
            NumericFormat::ALL.len(),
            "pinned: every format is classified"
        );
        assert_eq!(encodable.len(), 28, "pinned: formats with an encoder");
    }

    fn oracle_block() -> std::vec::Vec<f32> {
        (0..32).map(|index| (((index * 37) % 64) as f32 - 20.0) / 16.0).collect()
    }

    fn hex_of(bytes: &[u8]) -> std::string::String {
        bytes.iter().map(|byte| std::format!("{byte:02x}")).collect()
    }

    #[test]
    fn q4_1_matches_llama_cpp_b12110_quantize_row_q4_1_ref_on_the_oracle_block() {
        let bytes = packed(&NumericFormat::Q4_1, &oracle_block());

        assert_eq!(hex_of(&bytes), "333400bd40d962fb952eb751da730c953ec851ea");
    }

    #[test]
    fn q5_1_matches_llama_cpp_b12110_quantize_row_q5_1_ref_on_the_oracle_block() {
        let bytes = packed(&NumericFormat::Q5_1, &oracle_block());

        assert_eq!(hex_of(&bytes), "113000bd2ab55aa980a2d5f72a4c7f91c4e6193b6e80b3d5");
    }

    #[test]
    fn q4_1_rounds_an_exact_half_up_where_ties_to_even_would_give_zero() {
        let mut block = std::vec![0.0; 32];
        block[1] = 30.0;
        block[2] = 1.0;

        let bytes = packed(&NumericFormat::Q4_1, &block);

        // d = 30/15 = 2 (0x4000), min 0; (1.0-0)*0.5+0.5 = 1.0 truncates to code 1; 30 maps to 15
        let mut expected = std::vec![0u8; 20];
        expected[..4].copy_from_slice(&[0x00, 0x40, 0x00, 0x00]);
        expected[4 + 1] = 0x0f;
        expected[4 + 2] = 0x01;
        assert_eq!(bytes, expected);
    }

    #[test]
    fn stored_min_formats_round_trip_the_oracle_block_within_half_a_step() {
        for format in [NumericFormat::Q4_1, NumericFormat::Q5_1] {
            let input = oracle_block();
            let bytes = packed(&format, &input);
            let step = half::f16::from_le_bytes([bytes[0], bytes[1]]).to_f32();

            let output = decoded(&format, &bytes);

            for (index, (before, after)) in input.iter().zip(&output).enumerate() {
                assert!((before - after).abs() <= step / 2.0 + 1e-6, "{format:?} element {index}: {before} -> {after}");
            }
        }
    }

    #[test]
    fn every_legal_base_three_word_has_an_exact_storage() {
        // five trits in a byte is 3^5 = 243 digit strings; four trits (TQ1_0's last region) is 81
        let mut checked = 0;
        for (lanes, total) in [(5usize, 243u32), (4, 81)] {
            for integer in 0..total {
                let mut digits = [0u32; MAX_LANES];
                let mut rest = integer;
                for lane in (0..lanes).rev() {
                    digits[lane] = rest % 3;
                    rest /= 3;
                }
                let packed = pack_digits(&digits[..lanes], 3, 8)
                    .unwrap_or_else(|| panic!("{lanes} trits {integer} have no exact byte"));
                let mut back = [0u32; MAX_LANES];
                unpack_digits(packed, lanes, 3, 8, &mut back);
                assert_eq!(back[..lanes], digits[..lanes], "trits {integer}");
                checked += 1;
            }
        }
        assert_eq!(checked, 324, "pinned: every base-3 word this workspace packs");
    }

    #[test]
    fn ternary_radix_round_trips_onto_three_trits() {
        for format in [NumericFormat::Tq10, NumericFormat::Ptq1_0] {
            let input = values(usize::from(format.elements_per_block()) * 2, 0x723);
            let bytes = packed(&format, &input);
            let restored = decoded(&format, &bytes);
            let elements = usize::from(format.elements_per_block());
            for (originals, decodes) in input.chunks(elements).zip(restored.chunks(elements)) {
                let peak = peak_of(originals);
                let scale = grid_scale(peak, 1.0);
                let bound = peak / 2.0 + 2.0 * peak * F16_EPSILON;
                for (original, restore) in originals.iter().zip(decodes) {
                    assert!(
                        (original - restore).abs() <= bound,
                        "{format:?}: {original} decoded to {restore}, bound {bound}"
                    );
                    let trit = restore / scale;
                    assert!(
                        (trit - trit.round()).abs() < 1.0e-5 && trit.abs() <= 1.0,
                        "{format:?}: {trit} is not a trit"
                    );
                }
            }
        }
    }

    #[test]
    fn layouts_a_shared_scale_cannot_express_are_a_typed_error() {
        for (layout, reason) in [
            (
                BlockLayout::Q4_1,
                "a stored min is not an absolute-maximum scale",
            ),
            (BlockLayout::Q4_K, "sub-blocks carry their own scales"),
        ] {
            let error = reach(&layout).expect_err("not a shared-scale linear layout");
            assert_eq!(
                error,
                NumericError::UnsupportedEncode {
                    format: format_of(&layout),
                    reason,
                }
            );
        }
    }

    #[test]
    fn a_trained_grid_has_no_encoder_in_this_crate() {
        for format in [NumericFormat::Iq2Xs, NumericFormat::Iq3Xxs] {
            let elements = usize::from(format.elements_per_block());
            let mut out = std::vec![0u8; usize::from(format.bytes_per_block())];
            let error = encode_blocks(&format, &values(elements, 3), &mut out)
                .expect_err("a grid code needs a search over its codebook");
            assert!(
                matches!(error, NumericError::UnsupportedEncode { .. }),
                "{error:?}"
            );
        }
    }

    #[test]
    fn a_non_finite_block_element_is_a_typed_error() {
        let format = NumericFormat::Q8_0;
        let mut input = values(32, 3);
        input[5] = f32::NAN;
        let error = encode_blocks(&format, &input, &mut std::vec![0u8; 34])
            .expect_err("nan has no code");
        assert_eq!(
            error,
            NumericError::NonFinite {
                format: format_of(&BlockLayout::Q8_0),
            }
        );
    }

    #[test]
    fn a_layout_that_cannot_address_its_own_block_is_refused_not_indexed() {
        let mut lying = BlockLayout::Q4_0;
        lying.block_bytes = 1;
        let format = NumericFormat::Block(lying);
        let error = encode_blocks(&format, &values(32, 11), &mut std::vec![0u8; 1])
            .expect_err("32 nibbles do not fit in one byte");
        assert!(
            matches!(error, NumericError::InvalidGeometry { .. }),
            "{error:?}"
        );
    }

    #[test]
    fn a_discrete_ladder_over_mixed_radix_codes_is_refused_rather_than_zeroed() {
        // a caller-built ternary whose level table is explicit instead of the packed ladder: the
        // code lives in a base-3 region the discrete writer does not address, and writing it
        // through the bit planes silently stored code 0 for every element
        let format = NumericFormat::Levels(crate::LevelFormat::from_layout(
            &BlockLayout::TQ1_0,
            crate::LevelTable::Explicit(&[-1, 0, 1]),
        ));
        let error = encode_blocks(&format, &values(256, 0x723), &mut std::vec![0u8; 54])
            .expect_err("mixed-radix codes need the region writer");
        assert!(
            matches!(error, NumericError::UnsupportedEncode { .. }),
            "{error:?}"
        );
    }

    #[test]
    fn a_partial_block_and_a_wrong_sized_output_are_typed() {
        let format = NumericFormat::Q8_0;
        let short = encode_blocks(&format, &values(31, 9), &mut std::vec![0u8; 34])
            .expect_err("31 values is not a whole block");
        assert_eq!(
            short,
            NumericError::InputNotElementMultiple {
                format: "q8_0",
                found: 31,
                elements: 32,
            }
        );
        let mis_sized = encode_blocks(&format, &values(32, 9), &mut std::vec![0u8; 33])
            .expect_err("q8_0 is 34 bytes per 32 values");
        assert_eq!(
            mis_sized,
            NumericError::OutputSizeMismatch {
                found: 33,
                expected: 34,
            }
        );
    }

    /// A 128-value activation row: gaussian-ish with two outlier channels per 64, the shape of a
    /// real key row, from splitmix64 seeded 0x6b76_5f72_6f77_0001 and a sum of twelve uniforms.
    fn activation_row() -> std::vec::Vec<f32> {
        let mut state = 0x6b76_5f72_6f77_0001u64;
        let mut unit = || {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut mixed = state;
            mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            ((mixed ^ (mixed >> 31)) >> 40) as f32 / (1u64 << 24) as f32
        };
        (0..128)
            .map(|index| {
                let gaussian = (0..12).map(|_| unit()).sum::<f32>() - 6.0;
                if matches!(index % 64, 5 | 37) { gaussian * 24.0 } else { gaussian }
            })
            .collect()
    }

    // quantize_row_{q4_0,q5_0,q8_0,q8_1}_ref of activation_row(), as llama.cpp itself writes them:
    // libggml-base.dylib (built 2026-09-06 14:34 local, llama.cpp checkout
    // f1ea206218210afb913ae2f5d2c51faed35915da) called through dlopen by the xcheck-enc harness
    const LLAMA_Q4_0: [u8; 72] = [
        0xc1, 0x3c, 0x98, 0xa7, 0x88, 0x78, 0x77, 0x80, 0x88, 0x89, 0xb8, 0x87, 0xa6, 0x89, 0x98, 0x78, 0x98, 0x78,
        0x6a, 0x43, 0x88, 0x88, 0x98, 0x98, 0x88, 0x80, 0x87, 0x88, 0x98, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88,
        0x91, 0x3e, 0x89, 0x89, 0x87, 0x88, 0x98, 0x90, 0x88, 0x68, 0x98, 0x87, 0x77, 0x88, 0x98, 0x79, 0x87, 0x99,
        0x4e, 0x41, 0x78, 0x87, 0x87, 0x98, 0x88, 0x80, 0x78, 0x98, 0x88, 0x88, 0x88, 0x98, 0x88, 0x88, 0x88, 0x78,
    ];
    const LLAMA_Q5_0: [u8; 88] = [
        0xc1, 0x38, 0x8c, 0xd9, 0xe7, 0x5f, 0x2f, 0x3e, 0x01, 0xe1, 0xfe, 0x00, 0x0f, 0x02, 0x50, 0x1e, 0x3c, 0x12,
        0x10, 0xef, 0x21, 0xf1, 0x6a, 0x3f, 0x9f, 0xfe, 0xdd, 0x3d, 0x01, 0xf0, 0x10, 0x11, 0x00, 0xf0, 0x0e, 0x00,
        0x1f, 0xf0, 0x00, 0x00, 0x00, 0x00, 0xf1, 0xf1, 0x91, 0x3a, 0x9b, 0xb9, 0x7f, 0xd9, 0x11, 0x03, 0x0e, 0x00,
        0x30, 0x10, 0x1f, 0xd0, 0x10, 0xff, 0xfe, 0x01, 0x10, 0xe2, 0x0e, 0x22, 0x4e, 0x3d, 0xd9, 0xf7, 0xbe, 0x3a,
        0xf0, 0x1f, 0x0f, 0x11, 0x01, 0x00, 0xf0, 0x10, 0xf0, 0x00, 0xf0, 0x1f, 0x10, 0x00, 0xf0, 0xe0,
    ];
    const LLAMA_Q8_0: [u8; 136] = [
        0xcb, 0x2c, 0xf8, 0xee, 0x07, 0x08, 0xef, 0x81, 0xfb, 0x0f, 0x03, 0xec, 0xe1, 0x10, 0xff, 0xfb, 0x08, 0x06,
        0x0f, 0x1b, 0x02, 0xf3, 0xf6, 0x03, 0xfe, 0xff, 0x29, 0x06, 0x18, 0x07, 0x08, 0xf3, 0x0f, 0xf6, 0x79, 0x33,
        0x06, 0x01, 0xfd, 0x04, 0xff, 0x81, 0xf3, 0x03, 0xf9, 0xfc, 0x03, 0x03, 0x00, 0x01, 0x04, 0x06, 0x02, 0xfa,
        0x08, 0x08, 0x02, 0xfa, 0x00, 0x00, 0x0a, 0xfc, 0xfc, 0x00, 0x01, 0x00, 0xfb, 0xf9, 0x9e, 0x2e, 0x0b, 0x15,
        0xf3, 0xff, 0xfe, 0x81, 0xfb, 0xff, 0x04, 0xf5, 0xf0, 0x06, 0xfe, 0x0d, 0xef, 0x0c, 0x06, 0xfe, 0x00, 0x01,
        0x17, 0x09, 0x06, 0xe5, 0x09, 0xfc, 0xf7, 0x03, 0x09, 0xf3, 0x01, 0x12, 0x58, 0x31, 0x01, 0xf8, 0xf5, 0x06,
        0x07, 0x81, 0xff, 0x03, 0x01, 0xfe, 0x03, 0xf8, 0x00, 0x00, 0xfd, 0xff, 0xf4, 0x06, 0x00, 0x0c, 0x04, 0xff,
        0xf5, 0x08, 0xf9, 0xfc, 0xfb, 0x0b, 0x05, 0xfe, 0xfb, 0xf4,
    ];
    const LLAMA_Q8_1: [u8; 144] = [
        0xcb, 0x2c, 0x3e, 0xc5, 0xf8, 0xee, 0x07, 0x08, 0xef, 0x81, 0xfb, 0x0f, 0x03, 0xec, 0xe1, 0x10, 0xff, 0xfb,
        0x08, 0x06, 0x0f, 0x1b, 0x02, 0xf3, 0xf6, 0x03, 0xfe, 0xff, 0x29, 0x06, 0x18, 0x07, 0x08, 0xf3, 0x0f, 0xf6,
        0x79, 0x33, 0x4c, 0xcf, 0x06, 0x01, 0xfd, 0x04, 0xff, 0x81, 0xf3, 0x03, 0xf9, 0xfc, 0x03, 0x03, 0x00, 0x01,
        0x04, 0x06, 0x02, 0xfa, 0x08, 0x08, 0x02, 0xfa, 0x00, 0x00, 0x0a, 0xfc, 0xfc, 0x00, 0x01, 0x00, 0xfb, 0xf9,
        0x9e, 0x2e, 0x11, 0xc9, 0x0b, 0x15, 0xf3, 0xff, 0xfe, 0x81, 0xfb, 0xff, 0x04, 0xf5, 0xf0, 0x06, 0xfe, 0x0d,
        0xef, 0x0c, 0x06, 0xfe, 0x00, 0x01, 0x17, 0x09, 0x06, 0xe5, 0x09, 0xfc, 0xf7, 0x03, 0x09, 0xf3, 0x01, 0x12,
        0x58, 0x31, 0x64, 0xce, 0x01, 0xf8, 0xf5, 0x06, 0x07, 0x81, 0xff, 0x03, 0x01, 0xfe, 0x03, 0xf8, 0x00, 0x00,
        0xfd, 0xff, 0xf4, 0x06, 0x00, 0x0c, 0x04, 0xff, 0xf5, 0x08, 0xf9, 0xfc, 0xfb, 0x0b, 0x05, 0xfe, 0xfb, 0xf4,
    ];

    #[test]
    fn activation_row_bytes_equal_llama_cpp_quantize_row_ref_for_q4_0_q5_0_q8_0_and_q8_1() {
        let row = activation_row();
        let cases: [(NumericFormat, &[u8]); 4] = [
            (NumericFormat::Q4_0, &LLAMA_Q4_0),
            (NumericFormat::Q5_0, &LLAMA_Q5_0),
            (NumericFormat::Q8_0, &LLAMA_Q8_0),
            (NumericFormat::Q8_1, &LLAMA_Q8_1),
        ];
        for (format, expected) in cases {
            assert_eq!(packed(&format, &row), expected, "{:?}", format.name());
        }
    }

    #[test]
    fn encode_blocks_writes_the_codec_bytes_for_every_layout_the_codec_encodes() {
        let input = values(256 * 4, 21);
        let mut routed = 0usize;
        for format in NumericFormat::ALL.iter().filter(|format| !matches!(format, NumericFormat::Scalar(_))) {
            let Some(codec) = FormatCodec::for_format(format).filter(FormatCodec::can_encode) else {
                continue;
            };
            let blocks = input.len() / codec.elements();
            let mut expected = std::vec![0u8; blocks * codec.block_bytes()];
            codec.encode(&input, &mut expected).expect("the codec sizes match");

            assert_eq!(packed(format, &input), expected, "{:?}", format.name());
            routed += 1;
        }
        assert!(routed >= 8, "only {routed} formats resolved an encoder");
    }

    /// Four runs of llama's `block_q8_1_mmq` (`Q8_1_GROUPED`), each chosen so the f16 the scale
    /// stores as sits on the other side of a rounding tie from the f32 `d = amax / 127`.
    ///
    /// Run 0, `d = 1 + 5/16384 = 1.000305176` (exact in f32, `amax = 127 d = 127.03875732`): f16
    /// stores 1.0 (`0x3c00`), smaller than `d`. Element 0 is `5.500278`, ratio `x / d = 5.4986`, so
    /// llama codes 5; dividing by the stored 1.0 gives 5.500278 and the old walker coded 6. Element
    /// 1 is `amax`, code 127. `sum(q) = 132`, `s = f16(d * 132 = 132.0403) = 132.0 = 0x5820`.
    ///
    /// Run 1, `d = 1 + 3/4096 = 1.000732422` (`amax = 127.09301758`): f16 stores `1 + 4/4096`
    /// (`0x3c01`), larger than `d`. Element 3 is `-73.500015 d`, ratio `-73.500015`, so llama codes
    /// -74; dividing by the stored scale gives -73.48 and the old walker coded -73. Element 0 is
    /// `amax`, code 127. `sum(q) = 53`, `s = f16(53.0388) = 53.03125 = 0x52a1`. The f32 error of
    /// forming and dividing that element is at most about 1.2e-5, inside the 1.5e-5 the ratio
    /// clears the tie by.
    ///
    /// Run 2 is zero: `d = 0`, every code 0, header `00 00 00 00`.
    ///
    /// Run 3, `d = 1`: elements 2.5 and -2.5 are exact ties and round half away from zero to 3 and
    /// -3, element 2 is `amax = 127`. `sum(q) = 127`, `s = 127.0 = 0x57f0`, scale `0x3c00`.
    ///
    /// Header bytes (little endian, `d` then `s` per run, stride 4):
    /// `00 3c 20 58 | 01 3c a1 52 | 00 00 00 00 | 00 3c f0 57`.
    #[test]
    fn q8_1_grouped_equals_four_flat_q8_1_runs_and_the_cuda_arithmetic_at_near_ties() {
        let scale_zero = 1.0 + 5.0 / 16384.0;
        let scale_one = 1.0 + 3.0 / 4096.0;
        let mut input = [0.0; 128];
        input[0] = 5.500_278;
        input[1] = 127.0 * scale_zero;
        input[32] = 127.0 * scale_one;
        input[35] = -73.500_015 * scale_one;
        input[96] = 2.5;
        input[97] = -2.5;
        input[98] = 127.0;
        let mut expected_codes = [0i8; 128];
        expected_codes[0] = 5;
        expected_codes[1] = 127;
        expected_codes[32] = 127;
        expected_codes[35] = -74;
        expected_codes[96] = 3;
        expected_codes[97] = -3;
        expected_codes[98] = 127;
        let expected_header: [u8; 16] = [0x00, 0x3c, 0x20, 0x58, 0x01, 0x3c, 0xa1, 0x52, 0, 0, 0, 0, 0x00, 0x3c, 0xf0, 0x57];

        let mut grouped = [0u8; 144];
        let blocks = encode_blocks(&NumericFormat::Block(BlockLayout::Q8_1_GROUPED), &input, &mut grouped)
            .expect("grouped q8_1 encodes finite values");
        let mut flat = [0u8; 144];
        FormatCodec::block(&BlockLayout::Q8_1)
            .expect("q8_1 has a codec")
            .encode(&input, &mut flat)
            .expect("the codec sizes match");

        assert_eq!(blocks, 1);
        let mut repacked = [0u8; 144];
        for (run, flat_run) in flat.chunks(36).enumerate() {
            repacked[run * 4..run * 4 + 4].copy_from_slice(&flat_run[..4]);
            repacked[16 + run * 32..16 + run * 32 + 32].copy_from_slice(&flat_run[4..]);
        }
        assert_eq!(grouped, repacked, "grouped must be four flat q8_1 runs behind one header");
        assert_eq!(&grouped[..16], &expected_header);
        let grouped_codes: std::vec::Vec<i8> = grouped[16..].iter().map(|&byte| byte as i8).collect();
        assert_eq!(grouped_codes, expected_codes);

        for (run, group) in input.chunks(32).enumerate() {
            let amax = group.iter().fold(0.0, |peak, value| libm::fmaxf(peak, value.abs()));
            let delta = amax / 127.0;
            for (index, &value) in group.iter().enumerate() {
                let code = if amax == 0.0 { 0 } else { (value / delta).round() as i8 };
                assert_eq!(grouped[16 + run * 32 + index] as i8, code, "run {run} element {index}");
            }
            let stored = float_layout_codec::encode(delta, FloatLayout::F16) as u16;
            assert_eq!(&grouped[run * 4..run * 4 + 2], &stored.to_le_bytes(), "run {run} scale");
        }
    }

    /// Test-side port of llama.cpp `quantize_row_q8_1_ref` (ggml-quants.c): per 32 values `d =
    /// amax / 127`, `id = 1 / d` (0 when `d` is 0), `q = roundf(x * id)`, `s = f16(sum(q) * d)`.
    /// Returns one 36-byte flat block per 32 values: `d` and `s` little endian, then the codes.
    fn llama_quantize_row_q8_1_ref(row: &[f32]) -> std::vec::Vec<u8> {
        let half = |value| (float_layout_codec::encode(value, BlockLayout::Q8_1.scale.layout) as u16).to_le_bytes();
        let mut out = std::vec::Vec::new();
        for group in row.chunks(32) {
            let amax = group.iter().fold(0.0, |peak, value| libm::fmaxf(peak, value.abs()));
            let scale = amax / 127.0;
            let inverse = if scale != 0.0 { 1.0 / scale } else { 0.0 };
            let codes: std::vec::Vec<i8> = group.iter().map(|value| libm::roundf(value * inverse) as i8).collect();
            let sum: i32 = codes.iter().map(|code| i32::from(*code)).sum();
            out.extend_from_slice(&half(scale));
            out.extend_from_slice(&half(sum as f32 * scale));
            out.extend(codes.iter().map(|code| *code as u8));
        }
        out
    }

    fn near_tie_row() -> [f32; 128] {
        let scale_zero = 1.0 + 5.0 / 16384.0;
        let scale_one = 1.0 + 3.0 / 4096.0;
        let mut input = [0.0; 128];
        input[0] = 5.500_278;
        input[1] = 127.0 * scale_zero;
        input[32] = 127.0 * scale_one;
        input[35] = -73.500_015 * scale_one;
        input[96] = 2.5;
        input[97] = -2.5;
        input[98] = 127.0;
        input
    }

    #[test]
    fn flat_and_grouped_q8_1_equal_the_llama_row_reference_on_near_ties_and_a_real_row() {
        let tie = near_tie_row();
        let real = activation_row();
        let swept = values(128 * 64, 0x51_71);
        for (name, row) in [("near ties", &tie[..]), ("activation row", &real[..]), ("sweep", &swept[..])] {
            let expected = llama_quantize_row_q8_1_ref(row);
            assert_eq!(packed(&NumericFormat::Block(BlockLayout::Q8_1), row), expected, "{name}: flat q8_1");
            let grouped = packed(&NumericFormat::Block(BlockLayout::Q8_1_GROUPED), row);
            for (block, (group, runs)) in grouped.chunks(144).zip(expected.chunks(144)).enumerate() {
                for (run, flat) in runs.chunks(36).enumerate() {
                    assert_eq!(&group[run * 4..run * 4 + 4], &flat[..4], "{name} block {block} run {run} header");
                    assert_eq!(&group[16 + run * 32..16 + run * 32 + 32], &flat[4..], "{name} block {block} run {run} codes");
                }
            }
        }
    }

    const UNIT_PEAK_TIES: [u32; 6] = [0x3d11_2244, 0x3d31_62c5, 0x3d51_a346, 0x3d71_e3c7, 0x3f30_60c1, 0x3f50_a142];
    const WIDE_PEAK_TIES: [u32; 6] = [0x3d32_ff98, 0x3d95_2a54, 0x3dd0_d4dc, 0x3e06_3fb2, 0x3e24_14f6, 0x3e41_ea3a];
    const UNIT_RECIPROCAL_CODES: [i8; 6] = [4, 5, 6, 7, 87, 103];
    const UNIT_QUOTIENT_CODES: [i8; 6] = [5, 6, 7, 8, 88, 104];
    const WIDE_RECIPROCAL_CODES: [i8; 6] = [2, 3, 4, 5, 6, 7];
    const WIDE_QUOTIENT_CODES: [i8; 6] = [1, 2, 3, 4, 5, 6];

    fn near_tie_groups() -> [f32; 64] {
        let mut values = [0.0; 64];
        values[0] = 1.0;
        values[32] = 3.7;
        for (first, ties) in [(1, UNIT_PEAK_TIES), (33, WIDE_PEAK_TIES)] {
            for (lane, bits) in ties.iter().enumerate() {
                values[first + lane] = f32::from_bits(*bits);
            }
        }
        values
    }

    fn q8_1_under(arithmetic: ScaleArithmetic, values: &[f32]) -> std::vec::Vec<u8> {
        let layout = BlockLayout::Q8_1;
        let rule = EncodeRule { arithmetic, ..layout.encode_rule().expect("q8_1 has a rule") };
        let codec = FormatCodec::block_with_rule(&layout, rule).expect("q8_1 is in the table under an integer rule");
        let mut out = std::vec![0u8; codec.packed_len(values.len()).expect("whole blocks")];
        codec.encode(values, &mut out).expect("the host encodes the groups");
        out
    }

    fn tie_codes(packed: &[u8], group: usize) -> std::vec::Vec<i8> {
        let block = BlockLayout::Q8_1.block_bytes as usize;
        packed[group * block + 4..][1..7].iter().map(|byte| *byte as i8).collect()
    }

    #[test]
    fn the_scale_arithmetic_of_the_rule_picks_the_llama_codes_on_near_ties() {
        let values = near_tie_groups();
        let reciprocal = q8_1_under(ScaleArithmetic::ReciprocalMultiply, &values);
        let quotient = q8_1_under(ScaleArithmetic::Quotient, &values);
        assert_eq!(tie_codes(&reciprocal, 0), UNIT_RECIPROCAL_CODES);
        assert_eq!(tie_codes(&reciprocal, 1), WIDE_RECIPROCAL_CODES);
        assert_eq!(tie_codes(&quotient, 0), UNIT_QUOTIENT_CODES);
        assert_eq!(tie_codes(&quotient, 1), WIDE_QUOTIENT_CODES);
        assert_ne!(reciprocal, quotient);
    }

    #[test]
    fn the_own_rule_of_a_layout_is_the_inverse_of_the_scale_and_block_with_rule_runs_it_unchanged() {
        let layout = BlockLayout::Q8_1;
        let own = layout.encode_rule().expect("q8_1 has a rule");
        assert_eq!(own.arithmetic, ScaleArithmetic::InverseOfScale);
        let values = near_tie_groups();
        assert_eq!(q8_1_under(ScaleArithmetic::InverseOfScale, &values), packed(&NumericFormat::Block(BlockLayout::Q8_1), &values));
    }

    #[test]
    fn a_zero_group_is_zero_under_every_arithmetic_and_rows_choose_like_llama() {
        let zeros = [0.0; 32];
        for arithmetic in [ScaleArithmetic::InverseOfScale, ScaleArithmetic::Quotient, ScaleArithmetic::ReciprocalMultiply] {
            assert!(q8_1_under(arithmetic, &zeros).iter().all(|byte| *byte == 0), "{arithmetic:?}");
        }
        let limit = 3;
        let unset = NumericPolicy::bit_exact();
        let named = unset.with_reciprocal_activation_scale_above_rows(Some(limit)).with_activation_scale_arithmetic(ScaleArithmetic::Quotient);
        assert_eq!(ScaleArithmetic::for_rows(limit as u64, named), ScaleArithmetic::Quotient);
        assert_eq!(ScaleArithmetic::for_rows(limit as u64 + 1, named), ScaleArithmetic::ReciprocalMultiply);
        assert_eq!(ScaleArithmetic::for_rows(limit as u64 + 1, unset), ScaleArithmetic::InverseOfScale);
        assert_eq!(ScaleArithmetic::for_rows(limit as u64 + 1, unset.with_reciprocal_activation_scale_above_rows(Some(limit))), ScaleArithmetic::ReciprocalMultiply);
    }

    const FLINT_EXPERT_ROWS: &str =
        include_str!("../tests/fixtures/flint_blk46_expert_gated_activation_rows.txt");

    /// llama.cpp `llama-graph.cpp` 1716-1751: `2^clamp(ceil(log2(amax / 1024)), 0, 127)`.
    fn llama_row_exponent(row: &[f32]) -> i32 {
        let amax = row.iter().fold(0.0f64, |peak, value| peak.max(f64::from(value.abs())));
        if amax == 0.0 {
            return 0;
        }
        ((amax / 1024.0).log2().ceil() as i32).clamp(0, 127)
    }

    fn flint_rows() -> Vec<Vec<f32>> {
        FLINT_EXPERT_ROWS
            .lines()
            .map(|line| {
                line.split(|ch: char| !(ch.is_ascii_digit() || matches!(ch, '-' | '.' | 'e' | 'E' | '+')))
                    .filter(|word| !word.is_empty())
                    .map(|word| word.parse::<f32>().expect("fixture words are f32"))
                    .collect()
            })
            .collect()
    }

    fn staging_rule() -> EncodeRule {
        EncodeRule {
            divisor: 1024,
            min_scale_exponent: Some(0),
            scale_rounding: ScaleRounding::PowerOfTwoCeil,
            ..BlockLayout::row_scaled(FloatLayout::F16, 512).encode_rule().expect("a row layout has a rule")
        }
    }

    fn plain_binary16(row: &[f32]) -> Vec<f32> {
        row.iter()
            .map(|value| {
                let mut nan_count = 0;
                let code = float_layout_codec::encode_with(
                    *value,
                    FloatLayout::F16,
                    Rounding::NearestTiesEven,
                    Overflow::Format,
                    &mut nan_count,
                );
                float_layout_codec::decode(code, FloatLayout::F16)
            })
            .collect()
    }

    fn staged(row: &[f32]) -> (i32, Vec<f32>) {
        let layout = BlockLayout::row_scaled(FloatLayout::F16, row.len() as u16);        let codec = FormatCodec::coded(&layout, staging_rule()).expect("the row rule fits the row layout");
        let mut bytes = vec![0u8; codec.block_bytes()];
        codec.encode(row, &mut bytes).expect("one whole row encodes");
        let mut restored = vec![0.0; row.len()];
        decode_blocks(&NumericFormat::Block(layout), &bytes, &mut restored).expect("the row decodes");
        (i32::from(bytes[0]) - 127, restored)
    }

    fn relative_error(original: &[f32], restored: &[f32]) -> f64 {
        let (square_error, square_signal) = original.iter().zip(restored).fold((0.0f64, 0.0f64), |(error, signal), (left, right)| {
            let difference = f64::from(*left) - f64::from(*right);
            (error + difference * difference, signal + f64::from(*left) * f64::from(*left))
        });
        (square_error / square_signal).sqrt()
    }

    #[test]
    fn row_scaled_binary16_chooses_llamas_scale_and_stays_finite_on_flint_expert_rows() {
        let mut rows = flint_rows();
        let fitting = rows[0].iter().map(|value| value / 256.0).collect::<Vec<f32>>();
        rows.push(fitting);
        assert_eq!(rows.len(), 3, "two fixture rows and one derived row that fits binary16");
        let mut plain_inf = 0usize;
        let mut fitting_rows = 0usize;
        for row in &rows {
            let (exponent, restored) = staged(row);
            assert_eq!(exponent, llama_row_exponent(row), "scale exponent, row peak {}", row.iter().fold(0.0f32, |peak, value| peak.max(value.abs())));
            assert_eq!(restored.iter().filter(|value| !value.is_finite()).count(), 0);
            let plain = plain_binary16(row);
            let plain_nonfinite = plain.iter().filter(|value| !value.is_finite()).count();
            plain_inf += plain_nonfinite;
            if plain_nonfinite == 0 {
                fitting_rows += 1;
                assert!(relative_error(row, &restored) <= relative_error(row, &plain) * 1.001);
            } else {
                assert!(relative_error(row, &restored).is_finite());
            }
            eprintln!("row peak {:?} exponent {exponent} plain non-finite {plain_nonfinite}", row.iter().fold(0.0f32, |peak, value| peak.max(value.abs())));
        }
        assert!(plain_inf > 0, "control: plain binary16 must overflow on the large rows");
        assert!(fitting_rows >= 1, "the error comparison needs a row binary16 holds");
    }
}

#[cfg(test)]
mod float_rule_tests {
    use std::vec::Vec;
    use std::{eprintln, format, vec};

    use super::*;
    use crate::decode::decode_blocks;

    include!("../tests/support/llama_fp4_reference.rs");

    /// K/V-shaped rows: per-head magnitudes that differ by orders of magnitude, a few outlier
    /// channels, sign-symmetric spread, the shape of a projected and rotated attention row.
    fn attention_rows(seed: u64, rows: usize, width: usize) -> Vec<f32> {
        let mut state = seed;
        let mut next = move || {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            ((state >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
        };
        let mut values = Vec::with_capacity(rows * width);
        for row in 0..rows {
            let head_scale = [0.04f32, 0.5, 3.0, 24.0][row % 4];
            for column in 0..width {
                let outlier = if column % 61 == 7 { 12.0 } else { 1.0 };
                values.push(next() * head_scale * outlier);
            }
        }
        values
    }

    /// The rule the previous MXFP4 encoder ran: the scale rounded away from zero so the peak never
    /// clamps, each element the nearest-even code of its quotient.
    fn away_from_zero_rule() -> EncodeRule {
        EncodeRule {
            scale_rounding: ScaleRounding::PowerOfTwoCeil,
            rounding: CodeRounding::NearestEvenQuotient,
            ..BlockLayout::MXFP4.encode_rule().expect("mxfp4 has a rule")
        }
    }

    fn encode_with_rule(layout: &BlockLayout, rule: EncodeRule, values: &[f32]) -> Vec<u8> {
        let codec = FormatCodec::coded(layout, rule).expect("the rule fits the layout");
        let mut out = vec![0u8; codec.packed_len(values.len()).expect("whole blocks")];
        codec.encode(values, &mut out).expect("the host encodes the rows");
        out
    }

    fn decoded(format: &NumericFormat, bytes: &[u8], count: usize) -> Vec<f32> {
        let mut out = vec![0.0; count];
        decode_blocks(format, bytes, &mut out).expect("whole blocks decode");
        out
    }

    fn error_of(original: &[f32], restored: &[f32]) -> (f64, f64) {
        let mut square_error = 0.0f64;
        let mut square_signal = 0.0f64;
        let mut peak_error = 0.0f64;
        for (left, right) in original.iter().zip(restored) {
            let difference = f64::from(*left) - f64::from(*right);
            square_error += difference * difference;
            square_signal += f64::from(*left) * f64::from(*left);
            peak_error = peak_error.max(difference.abs());
        }
        ((square_error / square_signal).sqrt(), peak_error)
    }

    #[test]
    fn the_mxfp4_rule_is_the_ocp_shared_exponent_with_the_nearest_code() {
        let rule = BlockLayout::MXFP4.encode_rule().expect("mxfp4 has a rule");

        assert_eq!(rule.statistic, crate::encode_rule::ScaleStatistic::PeakMagnitude);
        assert_eq!(rule.scale_rounding, ScaleRounding::PowerOfTwoFloor);
        assert_eq!(rule.rounding, CodeRounding::NearestCodeValue);
        assert_eq!(reach(&BlockLayout::MXFP4), Ok(6.0), "the reach is E2M1's largest magnitude");
    }

    #[test]
    fn the_nvfp4_rule_stores_the_peak_over_the_reach_and_rounds_the_quotient() {
        let rule = BlockLayout::NVFP4.encode_rule().expect("nvfp4 has a rule");

        assert_eq!(rule.scale_rounding, ScaleRounding::Stored);
        assert_eq!(rule.rounding, CodeRounding::NearestEvenQuotient);
        assert_eq!(BlockLayout::NVFP4.runs(), 4);
    }

    #[test]
    fn mxfp4_host_encode_equals_llama_quantize_row_mxfp4_ref_on_kv_rows() {
        let mut values = attention_rows(0x5eed, 512, 256);
        values.extend(attention_rows(0xface, 64, 128));
        let codec = FormatCodec::for_format(&NumericFormat::Mxfp4).expect("mxfp4 resolves");
        let mut ours = vec![0u8; codec.packed_len(values.len()).expect("whole blocks")];
        codec.encode(&values, &mut ours).expect("mxfp4 encodes");

        let reference: Vec<u8> = values.chunks(32).flat_map(llama_quantize_block_mxfp4).collect();

        let differing = ours.iter().zip(&reference).filter(|(left, right)| left != right).count();
        eprintln!("mxfp4 host vs llama: {} values, {} bytes, {differing} differing", values.len(), ours.len());
        assert_eq!(ours.len(), reference.len());
        assert_eq!(differing, 0, "mxfp4 bytes against quantize_row_mxfp4_ref");
    }

    #[test]
    fn the_llama_mxfp4_control_differs_from_the_away_from_zero_variant() {
        let values = attention_rows(0x5eed, 64, 256);
        let ours = encode_with_rule(&BlockLayout::MXFP4, away_from_zero_rule(), &values);
        let reference: Vec<u8> = values.chunks(32).flat_map(llama_quantize_block_mxfp4).collect();

        assert_ne!(ours, reference, "a control that should fail: the other scale rounding writes other bytes");
    }

    #[test]
    fn the_away_from_zero_variant_writes_the_bytes_the_previous_mxfp4_encoder_wrote() {
        let values = attention_rows(0xface, 64, 128);
        let ceil_rule = away_from_zero_rule();
        let layout = BlockLayout::MXFP4;
        let shape = linear(&layout).expect("mxfp4 is walkable");
        let mut previous = vec![0u8; values.len() / 32 * 17];
        for (group, block) in values.chunks(32).zip(previous.chunks_mut(17)) {
            quantize_coded_block(&layout, shape.reach, group, block, |target| {
                float_layout_codec::encode(target, shape.code_layout)
            })
            .expect("finite rows");
        }

        let ours = encode_with_rule(&layout, ceil_rule, &values);

        assert_eq!(ours, previous);
    }

    #[test]
    fn mxfp4_error_of_the_ocp_rule_and_the_away_from_zero_rule_on_kv_rows() {
        let mut values = attention_rows(0x5eed, 512, 256);
        values.extend(attention_rows(0xface, 64, 128));
        let floor_rule = BlockLayout::MXFP4.encode_rule().expect("rule");
        let ceil_rule = away_from_zero_rule();
        let mut report = std::string::String::new();
        for (label, rule) in [("ocp floor + nearest code", floor_rule), ("away from zero + nearest even", ceil_rule)] {
            let restored = decoded(&NumericFormat::Mxfp4, &encode_with_rule(&BlockLayout::MXFP4, rule, &values), values.len());
            let (relative_rms, peak_error) = error_of(&values, &restored);
            report.push_str(&format!("{label}: relative rms {relative_rms:.5}, peak abs error {peak_error:.5}\n"));
            assert!(relative_rms < 0.5, "{label}: {relative_rms}");
        }
        eprintln!("mxfp4 error on {} kv-shaped values:\n{report}", values.len());
    }

    #[test]
    fn the_exponent_form_of_floor_log2_differs_from_log2f_only_just_below_a_power_of_two() {
        let mut differing = Vec::new();
        for exponent in -126i32..=127 {
            let power = f32::from_bits(((exponent + 127) as u32) << 23);
            let below = f32::from_bits(power.to_bits() - 1);
            for value in [power, below, power * 1.5, power * 1.999_999_9] {
                let exact = floor_log2(value);
                let rounded = value.log2().floor() as i32;
                if exact != rounded {
                    differing.push((value.to_bits(), exact, rounded));
                }
            }
        }
        eprintln!("floor_log2 vs floorf(log2f): {} of 1016 probes differ", differing.len());
        let mut widest = 0u32;
        let mut band_values = 0u64;
        for exponent in -126i32..=127 {
            let power = f32::from_bits(((exponent + 127) as u32) << 23);
            for ulps_below in 1..=4096u32 {
                let value = f32::from_bits(power.to_bits() - ulps_below);
                if floor_log2(value) != value.log2().floor() as i32 {
                    widest = widest.max(ulps_below);
                    band_values += 1;
                }
            }
        }
        eprintln!("floor_log2 vs floorf(log2f): widest disagreement {widest} ulps below a power of two, {band_values} values over 254 exponents");
        assert!(
            differing.iter().all(|(bits, exact, _)| f32::from_bits(*bits) < f32::from_bits(((exact + 128) as u32) << 23)),
            "{differing:?}"
        );
    }

    #[test]
    fn nvfp4_decodes_what_llama_quantize_row_nvfp4_ref_wrote() {
        let values = attention_rows(0xbeef, 16, 64);
        for group in values.chunks(64) {
            let block = llama_quantize_block_nvfp4(group);
            let mut ours = [0.0; 64];
            crate::decode::decode_blocks(&NumericFormat::Nvfp4, &block, &mut ours).expect("one block decodes");
            let reference = llama_dequantize_block_nvfp4(&block);
            assert_eq!(ours.to_vec(), reference.to_vec(), "dequantize_row_nvfp4 against the nvfp4 layout's decode");
        }
    }

    #[test]
    fn mxfp4_decodes_what_llama_quantize_row_mxfp4_ref_wrote() {
        for group in attention_rows(0xbeef, 16, 32).chunks(32) {
            let block = llama_quantize_block_mxfp4(group);
            let mut ours = [0.0; 32];
            crate::decode::decode_blocks(&NumericFormat::Mxfp4, &block, &mut ours).expect("one block decodes");
            assert_eq!(ours.to_vec(), llama_dequantize_block_mxfp4(&block).to_vec());
        }
    }

    /// The reference of NVIDIA's NVFP4 definition (a 16-element E4M3 scale of `amax / 6` rounded to
    /// nearest even, each element the nearest-even E2M1 value of `x / scale`), searched by brute
    /// force over the decoded grids so that it shares no code with the codec's bit arithmetic.
    fn nearest_even_in(grid: &[(u32, f32)], target: f32) -> u32 {
        let mut best = grid[0];
        for entry in &grid[1..] {
            let (best_distance, distance) = ((best.1 - target).abs(), (entry.1 - target).abs());
            if distance < best_distance || (distance == best_distance && entry.0.is_multiple_of(2) && !best.0.is_multiple_of(2)) {
                best = *entry;
            }
        }
        best.0
    }

    fn nvfp4_by_definition(group: &[f32]) -> [u8; 36] {
        let scales: Vec<(u32, f32)> = (0u32..0x7f).map(|code| (code, float_layout_codec::decode(code, FloatLayout::E4M3FN))).collect();
        let magnitudes: Vec<(u32, f32)> = (0u32..8).map(|code| (code, float_layout_codec::decode(code, FloatLayout::E2M1))).collect();
        let element = |target: f32| nearest_even_in(&magnitudes, target.abs()) | if target.is_sign_negative() { 8 } else { 0 };
        let mut block = [0u8; 36];
        for (run, values) in group.chunks(16).enumerate() {
            let peak = values.iter().fold(0.0f32, |peak, value| peak.max(value.abs()));
            let (scale_code, scale) = {
                let code = nearest_even_in(&scales, peak / 6.0);
                (code, float_layout_codec::decode(code, FloatLayout::E4M3FN))
            };
            block[run] = scale_code as u8;
            for index in 0..8 {
                let low = element(if scale == 0.0 { 0.0 } else { values[index] / scale });
                let high = element(if scale == 0.0 { 0.0 } else { values[index + 8] / scale });
                block[4 + run * 8 + index] = (low | (high << 4)) as u8;
            }
        }
        block
    }

    #[test]
    fn nvfp4_host_encode_equals_the_published_definition_on_kv_rows() {
        let values = attention_rows(0x5eed, 256, 256);
        let codec = FormatCodec::for_format(&NumericFormat::Nvfp4).expect("nvfp4 resolves");
        let mut ours = vec![0u8; codec.packed_len(values.len()).expect("whole blocks")];
        codec.encode(&values, &mut ours).expect("nvfp4 encodes");

        let reference: Vec<u8> = values.chunks(64).flat_map(nvfp4_by_definition).collect();

        let differing = ours.iter().zip(&reference).filter(|(left, right)| left != right).count();
        eprintln!("nvfp4 host vs definition: {} values, {} bytes, {differing} differing", values.len(), ours.len());
        assert_eq!(differing, 0);
    }
}
