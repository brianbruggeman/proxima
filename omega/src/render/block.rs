//! The one renderer of "element `i` of a block of any [`NumericFormat`]".
//!
//! A format is a description ([`proxima_numeric::block_layout::BlockLayout`] and
//! [`proxima_numeric::LevelTable`]); this walks it and a [`Dialect`] spells it, so a backend adds a
//! dialect and never a format. The arithmetic is `proxima_numeric::decode` step for step:
//! `value(i) = base(code(i), i) * scale(i) + min(i)`, with the code assembled from its planes (or
//! packed-radix regions), the base the layout's affine `code * multiplier - bias` or a level table
//! entry, the scale the block scale times the sub-block scale, and the min the block min times the
//! sub-block min.
//!
//! Teaching pointer: [`super::load`] is the flat-code decode every code and scale goes through;
//! [`element`] adds the addressing around it and [`read`] is the call an emitter writes instead of
//! splitting an element offset into a block and an index by hand.

use alloc::borrow::Cow;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Display;

use proxima_numeric::LevelTable;
use proxima_numeric::NumericFormat::{self, Block, Levels, Scalar};
use proxima_numeric::block_layout::{
    BlockLayout, CodeRegion, Coded, Digit, Field, MAX_DIGITS, Plane,
};
use proxima_numeric::float_layout::FloatLayout;
use proxima_numeric::run_plan::{Hoisted, run_hoisted};

use super::dialect::{Dialect, Intrinsic};
use super::hardware::HardwareScalar;
use super::layout::load;
use super::refusal::Refusal;

pub use proxima_numeric::run_plan::run_admits;

const BYTE_BITS: u32 = u8::BITS;
const TABLE_WORD_BYTES: u8 = (u32::BITS / u8::BITS) as u8;
const WORD_LANES: u32 = u32::BITS / u8::BITS;
const WIDE_LANES: u32 = u64::BITS / u8::BITS;
const SIGN_BIT: u32 = 1 << (u8::BITS - 1);
const MAX_SHIFT: u8 = 27;

fn mask_of(bits: u8) -> u32 {
    if u32::from(bits) >= u32::BITS {
        u32::MAX
    } else {
        (1u32 << bits) - 1
    }
}

/// The K-format shape `decode` subtracts: a negative min multiplier over a per-sub-block min.
fn subtracts_min(layout: &BlockLayout) -> bool {
    layout.min_multiplier < 0 && layout.sub.is_some_and(|sub| sub.min.is_some())
}

/// Bytes a field of `plane` can touch for any element: one when it sits inside a byte, more when
/// a field straddles a byte boundary.
fn plane_byte_span(plane: &Plane) -> u32 {
    let elements: usize = plane
        .digits
        .iter()
        .map(|digit| usize::from(digit.radix).max(1))
        .product();
    (0..elements)
        .map(|index| {
            (plane.address(index) as u32 % BYTE_BITS + u32::from(plane.bits)).div_ceil(BYTE_BITS)
        })
        .max()
        .unwrap_or(1)
}

/// Where the element accessor is being written: the dialect, the wide scalar every step computes
/// in, the helper functions and tables that must precede the accessor, and its body.
struct Walk<'walk, D: Dialect> {
    dialect: &'walk D,
    wide: HardwareScalar,
    ty: Cow<'static, str>,
    word: Cow<'static, str>,
    signed: Cow<'static, str>,
    table_word: Cow<'static, str>,
    suffix: &'static str,
    at: String,
    buffer: &'walk str,
    name: &'walk str,
    helpers: String,
    body: String,
    hoisted: Vec<Hoisted>,
}

impl<'walk, D: Dialect> Walk<'walk, D> {
    fn new(
        dialect: &'walk D,
        wide: HardwareScalar,
        buffer: &'walk str,
        name: &'walk str,
    ) -> Result<Self, Refusal> {
        let integer = |found: Option<Cow<'static, str>>, bytes: u8| {
            found.ok_or(Refusal::NoIntegerOfWidth { bytes })
        };
        Ok(Self {
            dialect,
            wide,
            ty: dialect.scalar(wide).ok_or(Refusal::NoWideScalar)?,
            word: integer(dialect.unsigned(wide.bytes()), wide.bytes())?,
            signed: integer(dialect.signed(wide.bytes()), wide.bytes())?,
            table_word: integer(dialect.unsigned(TABLE_WORD_BYTES), TABLE_WORD_BYTES)?,
            suffix: dialect.unsigned_suffix(),
            at: String::from("index"),
            buffer,
            name,
            helpers: String::new(),
            body: String::new(),
            hoisted: Vec::new(),
        })
    }

    fn with_hoisted(mut self, hoisted: &[Hoisted]) -> Self {
        self.hoisted = hoisted.to_vec();
        self
    }

    fn unsigned_literal(&self, value: impl Display) -> String {
        format!("{value}{}", self.suffix)
    }

    fn whole(&self, value: i32) -> String {
        format!(
            "({})",
            self.dialect.literal(self.wide, &format!("{value}.0"))
        )
    }

    fn pick(&self, condition: &str, then: &str, otherwise: &str) -> String {
        format!("({})", self.dialect.select(condition, then, otherwise))
    }

    fn push(&mut self, ty: &str, binding: &str, value: &str) {
        let statement = self.dialect.declare(ty, binding, value);
        self.body.push_str(&format!("    {statement}\n"));
    }

    fn push_word(&mut self, binding: &str, value: &str) {
        let word = self.word.clone();
        self.push(&word, binding, value);
    }

    fn push_wide(&mut self, binding: &str, value: &str) {
        let ty = self.ty.clone();
        self.push(&ty, binding, value);
    }

    fn byte(&self, offset: &str) -> String {
        let read = self
            .dialect
            .byte_at(self.buffer, &format!("base + {offset}"));
        self.dialect.cast(&self.word, &read)
    }

    fn table(&mut self, element: &str, part: &str, entries: &[String]) -> String {
        let table = format!("{}_{part}", self.name);
        let text = self.dialect.table(element, &table, entries);
        self.helpers.push_str(&format!("\n{text}\n"));
        table
    }

    fn unsigned_entries<I: IntoIterator<Item = u32>>(&self, words: I) -> Vec<String> {
        words
            .into_iter()
            .map(|word| format!("{word:#010x}{}", self.suffix))
            .collect()
    }

    fn load_helper(&mut self, layout: FloatLayout, part: &str) -> Result<String, Refusal> {
        let helper = format!("{}_{part}", self.name);
        let text = load(self.dialect, self.wide, layout, &helper)?;
        self.helpers.push_str(&text);
        Ok(helper)
    }

    fn address(&self, plane: &Plane, index: &str) -> String {
        let mut terms = Vec::from([self.unsigned_literal(plane.base_bits)]);
        let mut prefix = 1u32;
        for digit in plane.digits.iter().filter(|digit| digit.radix > 0) {
            let radix = u32::from(digit.radix);
            if radix > 1 && digit.stride_bits > 0 {
                let divided = if prefix == 1 {
                    String::from(index)
                } else {
                    format!("({index} / {})", self.unsigned_literal(prefix))
                };
                let (radix_text, stride) = (
                    self.unsigned_literal(radix),
                    self.unsigned_literal(digit.stride_bits),
                );
                terms.push(format!("(({divided} % {radix_text}) * {stride})"));
            }
            prefix *= radix;
        }
        format!("({})", terms.join(" + "))
    }

    fn read_bits(&mut self, address: &str, bits: u8, span: u32, binding: &str) {
        let at = format!("{binding}_address");
        self.push_word(&at, address);
        let (eight, shift) = (
            self.unsigned_literal(BYTE_BITS),
            format!("{at} % {}", self.unsigned_literal(BYTE_BITS)),
        );
        let first = self.byte(&format!("{at} / {eight}"));
        let joined = (1..span).fold(first, |joined, byte| {
            let reach = format!(
                "{shift} + {} > {}",
                self.unsigned_literal(bits),
                self.unsigned_literal(byte * BYTE_BITS)
            );
            let next = self.byte(&format!("{at} / {eight} + {}", self.unsigned_literal(byte)));
            let moved = format!("{next} << {}", self.unsigned_literal(byte * BYTE_BITS));
            let gated = self.pick(&reach, &moved, &self.unsigned_literal(0));
            format!("{joined} | {gated}")
        });
        let mask = format!("{:#x}", mask_of(bits));
        self.push_word(
            binding,
            &format!("(({joined}) >> ({shift})) & {mask}{}", self.suffix),
        );
    }

    fn plane(&mut self, plane: &Plane, index: &str, binding: &str) {
        let address = self.address(plane, index);
        self.read_bits(&address, plane.bits, plane_byte_span(plane), binding);
    }

    fn code_plane(&mut self, plane: &Plane, index: &str, binding: &str) {
        match self.hoisted.iter().position(|known| known.plane == *plane) {
            Some(position) => self.hoisted_plane(position, binding),
            None => self.plane(plane, index, binding),
        }
    }

    /// The unit parameter names of hoisted plane `position`, then nothing else: the phase is
    /// `phase_{position}`.
    fn unit_names(hoist: &Hoisted, position: usize) -> Vec<String> {
        (0..hoist.unit.count)
            .map(|unit| format!("codes_{position}_{unit}"))
            .collect()
    }

    /// The unit named by `key` among `entries` (`(key, name)`), as a nested select that ends in
    /// the last entry.
    fn choose_unit(&self, key: &str, entries: &[(u32, String)]) -> String {
        let Some((last, rest)) = entries.split_last() else {
            return self.unsigned_literal(0);
        };
        rest.iter().rev().fold(last.1.clone(), |chain, (position, name)| {
            let hit = format!("{key} == {}", self.unsigned_literal(position));
            self.pick(&hit, name, &chain)
        })
    }

    /// Binds `binding` to the code bits of hoisted plane `position` for lane `lane`, read from the
    /// units and phase the function was handed.
    fn hoisted_plane(&mut self, position: usize, binding: &str) {
        let hoist = self.hoisted[position];
        let names = Self::unit_names(&hoist, position);
        let unit_bits = u32::from(hoist.unit.bytes) * BYTE_BITS;
        let at = format!("{binding}_position");
        let stride = self.unsigned_literal(hoist.stride_bits);
        self.push_word(&at, &format!("phase_{position} + {LANE} * {stride}"));
        let mask = format!("{:#x}{}", mask_of(hoist.plane.bits), self.suffix);
        let Some(only) = names.first().filter(|_| names.len() == 1) else {
            return self.straddling_plane(&names, &at, unit_bits, hoist.plane.bits, binding, &mask);
        };
        let low = self.dialect.cast(&self.word, &format!("({only} >> {at})"));
        self.push_word(binding, &format!("{low} & {mask}"));
    }

    fn straddling_plane(
        &mut self,
        names: &[String],
        at: &str,
        unit_bits: u32,
        bits: u8,
        binding: &str,
        mask: &str,
    ) {
        let width = self.unsigned_literal(unit_bits);
        let (unit, shift) = (format!("{binding}_unit"), format!("{binding}_shift"));
        self.push_word(&unit, &format!("{at} / {width}"));
        self.push_word(&shift, &format!("{at} % {width}"));
        let current: Vec<(u32, String)> = names.iter().cloned().zip(0..).map(|(name, key)| (key, name)).collect();
        let following: Vec<(u32, String)> = current
            .iter()
            .skip(1)
            .map(|(key, name)| (key - 1, name.clone()))
            .collect();
        let first = self.choose_unit(&unit, &current);
        let second = self.choose_unit(&unit, &following);
        let low = self.dialect.cast(&self.word, &format!("({first} >> {shift})"));
        let reach = format!("{shift} + {} > {width}", self.unsigned_literal(bits));
        let upper = self.dialect.cast(&self.word, &second);
        let moved = format!("{upper} << ({width} - {shift})");
        let high = self.pick(&reach, &moved, &self.unsigned_literal(0));
        self.push_word(binding, &format!("({low} | {high}) & {mask}"));
    }

    /// The parameters a hoisted run function takes after `(buffer, base, index)`: every plane's
    /// units, then every plane's phase.
    fn hoist_parameters(&self) -> Result<Vec<String>, Refusal> {
        let mut parameters = Vec::new();
        for (position, hoist) in self.hoisted.iter().enumerate() {
            let ty = self
                .dialect
                .unsigned(hoist.unit.bytes)
                .ok_or(Refusal::NoIntegerOfWidth {
                    bytes: hoist.unit.bytes,
                })?;
            for name in Self::unit_names(hoist, position) {
                parameters.push(self.dialect.parameter(&ty, &name));
            }
        }
        for position in 0..self.hoisted.len() {
            parameters.push(self.dialect.parameter(&self.word, &format!("phase_{position}")));
        }
        Ok(parameters)
    }

    fn code(&mut self, coded: &Coded, index: &str, binding: &str) -> Result<(), Refusal> {
        if coded.packed_radix > 1 {
            return self.radix_code(coded, index, binding);
        }
        let low = format!("{binding}_low");
        self.code_plane(&coded.low, index, &low);
        let Some(high) = &coded.high else {
            self.push_word(binding, &low);
            return Ok(());
        };
        let upper = format!("{binding}_high");
        self.code_plane(high, index, &upper);
        let moved = self.unsigned_literal(coded.low.bits);
        self.push_word(binding, &format!("({low} | ({upper} << {moved}))"));
        Ok(())
    }

    fn radix_code(&mut self, coded: &Coded, index: &str, binding: &str) -> Result<(), Refusal> {
        let count = usize::from(coded.region_count).min(coded.regions.len());
        let mut chosen = self.unsigned_literal(0);
        for position in (0..count).rev() {
            let region = &coded.regions[position];
            let region_binding = format!("{binding}_region{position}");
            let condition = self.region(coded.packed_radix, region, index, &region_binding)?;
            chosen = self.pick(&condition, &region_binding, &chosen);
        }
        self.push_word(binding, &chosen);
        Ok(())
    }

    /// Binds `binding` to the digit region `region` selects and returns the condition that the
    /// region holds `index`. The region's reads run for every element, so the local index is
    /// clamped to zero outside it and no read leaves the block.
    fn region(
        &mut self,
        radix: u8,
        region: &CodeRegion,
        index: &str,
        binding: &str,
    ) -> Result<String, Refusal> {
        let axis = usize::from(region.digit_axis);
        let lane_radix = u32::from(
            region
                .source
                .digits
                .get(axis)
                .ok_or(Refusal::Malformed("a region digit axis outside the plane"))?
                .radix,
        );
        let start = u32::from(region.start);
        let end = start + u32::from(region.elements);
        let (low, high) = (self.unsigned_literal(start), self.unsigned_literal(end));
        let condition = format!("({index} >= {low} && {index} < {high})");
        let local = format!("{binding}_index");
        let shifted = self.pick(
            &condition,
            &format!("{index} - {low}"),
            &self.unsigned_literal(0),
        );
        self.push_word(&local, &shifted);
        let packed = format!("{binding}_packed");
        self.plane(&region.source, &local, &packed);
        let divisor = region
            .source
            .digits
            .iter()
            .take(axis)
            .fold(1u32, |product, digit| product * u32::from(digit.radix));
        let lane = self.lane(&local, divisor, lane_radix)?;
        let factor = self.power_chain(u32::from(radix), lane_radix, &lane)?;
        let storage = u32::from(region.source.bits);
        let residue = format!(
            "(({packed} * {factor}) & {:#x}{})",
            mask_of(region.source.bits),
            self.suffix
        );
        let digit = format!(
            "(({residue} * {}) >> {})",
            self.unsigned_literal(radix),
            self.unsigned_literal(storage)
        );
        self.push_word(binding, &digit);
        Ok(condition)
    }

    fn lane(&self, local: &str, divisor: u32, lane_radix: u32) -> Result<String, Refusal> {
        if lane_radix == 0 || divisor == 0 {
            return Err(Refusal::Malformed("a region digit of radix zero"));
        }
        let divided = if divisor == 1 {
            String::from(local)
        } else {
            format!("({local} / {})", self.unsigned_literal(divisor))
        };
        Ok(format!(
            "({divided} % {})",
            self.unsigned_literal(lane_radix)
        ))
    }

    fn power_chain(&self, radix: u32, lane_radix: u32, lane: &str) -> Result<String, Refusal> {
        let power = |exponent: u32| {
            radix.checked_pow(exponent).ok_or(Refusal::Malformed(
                "a packed radix whose power overflows the word",
            ))
        };
        let mut chain = self.unsigned_literal(power(lane_radix - 1)?);
        for exponent in (0..lane_radix - 1).rev() {
            let hit = format!("{lane} == {}", self.unsigned_literal(exponent));
            chain = self.pick(&hit, &self.unsigned_literal(power(exponent)?), &chain);
        }
        Ok(chain)
    }

    /// Binds the wide scalar `binding` to a stored field: whole bytes at the field's offset (or the
    /// offset of the run holding `index`), or the scattered pieces the field's plane names.
    fn field(
        &mut self,
        field: &Field,
        binding: &str,
        runs: Option<(u16, u16)>,
    ) -> Result<(), Refusal> {
        let width = field.layout.width();
        if width == 0 {
            let unit = self.dialect.literal(self.wide, "1.0");
            self.push_wide(binding, &unit);
            return Ok(());
        }
        let helper = self.load_helper(field.layout, binding)?;
        let code = match &field.pieces {
            Some(pieces) => self.pieces_code(pieces, width, binding)?,
            None => self.stored_code(field, runs),
        };
        self.push_wide(binding, &format!("{helper}({code})"));
        Ok(())
    }

    fn stored_code(&self, field: &Field, runs: Option<(u16, u16)>) -> String {
        let first = self.unsigned_literal(field.byte_offset);
        let offset = match runs {
            None => first,
            Some((span, stride)) => format!(
                "{first} + (index / {}) * {}",
                self.unsigned_literal(span),
                self.unsigned_literal(stride)
            ),
        };
        let bytes = u32::from(field.layout.width()).div_ceil(BYTE_BITS);
        let gathered: Vec<String> = (0..bytes)
            .map(|byte| {
                let read = self.byte(&format!("{offset} + {}", self.unsigned_literal(byte)));
                format!("({read} << {})", self.unsigned_literal(byte * BYTE_BITS))
            })
            .collect();
        format!("({})", gathered.join(" | "))
    }

    fn pieces_code(&mut self, pieces: &Plane, width: u8, binding: &str) -> Result<String, Refusal> {
        if pieces.bits == 0 || !width.is_multiple_of(pieces.bits) {
            return Err(Refusal::Malformed(
                "a field whose pieces do not tile its width",
            ));
        }
        let mut parts = Vec::new();
        for piece in 0..usize::from(width / pieces.bits) {
            let at = pieces.address(piece);
            let span = (at as u32 % BYTE_BITS + u32::from(pieces.bits)).div_ceil(BYTE_BITS);
            let name = format!("{binding}_piece{piece}");
            self.read_bits(&self.unsigned_literal(at), pieces.bits, span, &name);
            let moved = self.unsigned_literal(piece * usize::from(pieces.bits));
            parts.push(format!("({name} << {moved})"));
        }
        Ok(format!("({})", parts.join(" | ")))
    }

    fn inverse_power(&self, shift: u8) -> Result<String, Refusal> {
        if shift == 0 {
            return Ok(self.whole(1));
        }
        if shift > MAX_SHIFT {
            return Err(Refusal::ScaleUnrepresentable);
        }
        let digits = 5u64.pow(u32::from(shift));
        let places = usize::from(shift);
        Ok(format!(
            "({})",
            self.dialect
                .literal(self.wide, &format!("0.{digits:0>places$}"))
        ))
    }
}

impl<D: Dialect> Walk<'_, D> {
    fn negative(&mut self, sign: &Plane, sign_table: Option<&[u8]>) -> String {
        let zero = self.unsigned_literal(0);
        let Some(entries) = sign_table else {
            let at = self.at.clone();
            self.plane(sign, &at, "negative");
            return format!("negative != {zero}");
        };
        let word = self.table_word.clone();
        let table = self.table(
            &word,
            "signs",
            &self.unsigned_entries(entries.iter().map(|entry| u32::from(*entry))),
        );
        let at = self.at.clone();
        self.plane(sign, &at, "sign_index");
        let lane = format!("{at} % {}", self.unsigned_literal(BYTE_BITS));
        format!(
            "((({table}[sign_index] >> ({lane})) & {}) != {zero})",
            self.unsigned_literal(1)
        )
    }

    fn signed_level(
        &mut self,
        magnitude: &str,
        negative: &str,
        unit_shift: u8,
    ) -> Result<(), Refusal> {
        self.push_word("magnitude", magnitude);
        let as_wide = self.dialect.cast(&self.ty, "magnitude");
        let scaled = match unit_shift {
            0 => as_wide,
            shift => format!("{as_wide} * {}", self.inverse_power(shift)?),
        };
        self.push_wide("unit_level", &scaled);
        let level = self.pick(negative, "-unit_level", "unit_level");
        self.push_wide("level", &level);
        Ok(())
    }

    fn grid(
        &mut self,
        grid: &[u32],
        lanes: u8,
        sign: &Plane,
        sign_table: Option<&[u8]>,
        unit_shift: u8,
    ) -> Result<(), Refusal> {
        if lanes == 0 {
            return Err(Refusal::Malformed("a grid with no lanes"));
        }
        let word = self.table_word.clone();
        let entries = self.unsigned_entries(grid.iter().copied());
        let table = self.table(&word, "grid", &entries);
        let entry = self.dialect.cast(&self.word, &format!("{table}[code]"));
        let lane = format!("{} % {}", self.at, self.unsigned_literal(lanes));
        let moved = format!("{} * ({lane})", self.unsigned_literal(BYTE_BITS));
        let magnitude = format!(
            "(({entry} >> ({moved})) & {:#x}{})",
            mask_of(u8::BITS as u8),
            self.suffix
        );
        let negative = self.negative(sign, sign_table);
        self.signed_level(&magnitude, &negative, unit_shift)
    }

    /// The byte of the wide grid entry `code` selects for element `index`, as a word expression.
    fn wide_grid_byte(&mut self, grid: &[u64]) -> String {
        let entries = self.unsigned_entries(
            grid.iter()
                .flat_map(|entry| [*entry as u32, (*entry >> u32::BITS) as u32]),
        );
        let word = self.table_word.clone();
        let table = self.table(&word, "grid", &entries);
        let (pair, one) = (self.unsigned_literal(2), self.unsigned_literal(1));
        let low = self
            .dialect
            .cast(&self.word, &format!("{table}[code * {pair}]"));
        let high = self
            .dialect
            .cast(&self.word, &format!("{table}[code * {pair} + {one}]"));
        let lane = format!("({} % {})", self.at, self.unsigned_literal(WIDE_LANES));
        let upper = format!("{lane} >= {}", self.unsigned_literal(WORD_LANES));
        let entry = self.pick(&upper, &high, &low);
        let within = format!("({lane} % {})", self.unsigned_literal(WORD_LANES));
        let moved = format!("{} * {within}", self.unsigned_literal(BYTE_BITS));
        format!(
            "(({entry} >> ({moved})) & {:#x}{})",
            mask_of(u8::BITS as u8),
            self.suffix
        )
    }

    fn wide_grid(
        &mut self,
        grid: &[u64],
        sign: &Plane,
        sign_table: Option<&[u8]>,
        unit_shift: u8,
    ) -> Result<(), Refusal> {
        let magnitude = self.wide_grid_byte(grid);
        let negative = self.negative(sign, sign_table);
        self.signed_level(&magnitude, &negative, unit_shift)
    }

    fn delta_grid(&mut self, grid: &[u64], delta: &Plane, delta_shift: u8) -> Result<(), Refusal> {
        let byte = self.wide_grid_byte(grid);
        self.push_word("lane_byte", &byte);
        let flip = format!("{}", SIGN_BIT);
        let widened = self.dialect.cast(&self.signed, "lane_byte");
        let signed_lane = format!("(({widened} ^ {flip}) - {flip})");
        let lane = self.dialect.cast(&self.ty, &signed_lane);
        let at = self.at.clone();
        self.plane(delta, &at, "delta_bit");
        let step = self.inverse_power(delta_shift)?;
        let flagged = format!("delta_bit != {}", self.unsigned_literal(0));
        let signed_step = self.pick(&flagged, &format!("-{step}"), &step);
        self.push_wide("level", &format!("{lane} + {signed_step}"));
        Ok(())
    }

    fn level(&mut self, layout: &BlockLayout, levels: Option<&LevelTable>) -> Result<(), Refusal> {
        let at = self.at.clone();
        self.code(&layout.element, &at, "code")?;
        match levels {
            None => self.affine(layout),
            Some(LevelTable::Linear {
                zero_point, step, ..
            }) => {
                let coded = self.dialect.cast(&self.signed, "code");
                let ladder = format!("(({zero_point}) + ({step}) * {coded})");
                self.push_wide("level", &self.dialect.cast(&self.ty, &ladder));
                Ok(())
            }
            Some(LevelTable::Explicit(values)) => {
                let entries = values
                    .iter()
                    .map(|value| format!("{value}"))
                    .collect::<Vec<_>>();
                let signed = self.signed.clone();
                let table = self.table(&signed, "levels", &entries);
                self.push_wide(
                    "level",
                    &self.dialect.cast(&self.ty, &format!("{table}[code]")),
                );
                Ok(())
            }
            Some(LevelTable::SignedGrid {
                grid,
                lanes,
                sign,
                sign_table,
                unit_shift,
            }) => self.grid(grid, *lanes, sign, *sign_table, *unit_shift),
            Some(LevelTable::SignedGrid64 {
                grid,
                sign,
                sign_table,
                unit_shift,
            }) => self.wide_grid(grid, sign, *sign_table, *unit_shift),
            Some(LevelTable::DeltaGrid {
                grid,
                delta,
                delta_shift,
            }) => self.delta_grid(grid, delta, *delta_shift),
        }
    }

    fn affine(&mut self, layout: &BlockLayout) -> Result<(), Refusal> {
        let helper = self.load_helper(layout.element.code, "code")?;
        let multiplier = self.whole(i32::from(layout.multiplier));
        let bias = self.whole(i32::from(layout.element.bias));
        self.push_wide("level", &format!("{helper}(code) * {multiplier} - {bias}"));
        Ok(())
    }

    fn sub_value(&mut self, coded: &Coded, multiplier: i16, binding: &str) -> Result<(), Refusal> {
        let code = format!("{binding}_code");
        self.code(coded, "sub_block", &code)?;
        let helper = self.load_helper(coded.code, binding)?;
        let (times, bias) = (
            self.whole(i32::from(multiplier)),
            self.whole(i32::from(coded.bias)),
        );
        self.push_wide(binding, &format!("{helper}({code}) * {times} - {bias}"));
        Ok(())
    }

    fn scale(&mut self, layout: &BlockLayout) -> Result<&'static str, Refusal> {
        let runs = layout
            .scale_runs
            .map(|runs| (layout.run_elements(), runs.stride_bytes));
        self.field(&layout.scale, "scale", runs)?;
        let Some(sub) = layout.sub else {
            return Ok("scale");
        };
        self.sub_block_index(layout)?;
        self.sub_value(&sub.scale, sub.scale_multiplier, "sub_scale")?;
        self.push_wide("effective_scale", "scale * sub_scale");
        Ok("effective_scale")
    }

    fn sub_block_index(&mut self, layout: &BlockLayout) -> Result<(), Refusal> {
        let Some(sub) = layout.sub else {
            return Ok(());
        };
        let span = layout
            .elements
            .checked_div(sub.count)
            .filter(|span| *span > 0)
            .ok_or(Refusal::Malformed(
                "sub-blocks that do not divide the block",
            ))?;
        self.push_word(
            "sub_block",
            &format!("index / {}", self.unsigned_literal(span)),
        );
        Ok(())
    }

    /// The min term of `proxima_numeric::decode::walk`: `|min_multiplier|` times the block min, or
    /// times the sub-block product (negated first when the layout subtracts it, as `fused::min_term`).
    fn minimum(&mut self, layout: &BlockLayout, min: &Field) -> Result<(), Refusal> {
        self.field(min, "minimum", None)?;
        let mut mins = "minimum";
        if let Some(sub_min) = layout.sub.and_then(|sub| sub.min) {
            self.sub_value(&sub_min, 1, "sub_min")?;
            let head = if subtracts_min(layout) {
                "(-minimum)"
            } else {
                "minimum"
            };
            self.push_wide("effective_min", &format!("{head} * sub_min"));
            mins = "effective_min";
        }
        let times = self.whole(i32::from(layout.min_multiplier.unsigned_abs()));
        self.push_wide("term", &format!("{times} * {mins}"));
        Ok(())
    }

    fn block(
        &mut self,
        layout: &BlockLayout,
        levels: Option<&LevelTable>,
    ) -> Result<&'static str, Refusal> {
        if layout.elements == 0 {
            return Err(Refusal::Malformed("a block of no elements"));
        }
        self.level(layout, levels)?;
        let scale = self.scale(layout)?;
        if let Some(min) = &layout.min {
            self.minimum(layout, min)?;
        }
        let value = self.combine(layout, scale);
        self.push_wide("value", &value);
        Ok("value")
    }

    /// `level` joined to the scale and the min term, as the last step of `proxima_numeric::decode`.
    fn combine(&self, layout: &BlockLayout, scale: &str) -> String {
        if layout.min.is_none() {
            return format!("level * {scale}");
        }
        let (first, second) = if subtracts_min(layout) {
            (scale, "level")
        } else {
            ("level", scale)
        };
        self.dialect
            .intrinsic(Intrinsic::Fma, &[first, second, "term"])
    }

    /// One scalar element of a dense run: a synthetic plane whose one digit steps by the width.
    fn scalar(&mut self, format: &NumericFormat, layout: FloatLayout) -> Result<String, Refusal> {
        let width = layout.width();
        let elements = format.packed_elements();
        if elements == 0
            || (!width.is_multiple_of(u8::BITS as u8) && u32::from(width) > 2 * BYTE_BITS)
        {
            return Err(Refusal::NoFlatAddress { width });
        }
        let helper = self.load_helper(layout, "value")?;
        let idle = Digit {
            radix: 1,
            stride_bits: 0,
        };
        let mut digits = [idle; MAX_DIGITS];
        digits[0] = Digit {
            radix: elements,
            stride_bits: u16::from(width),
        };
        let at = self.at.clone();
        self.plane(
            &Plane {
                bits: width,
                base_bits: 0,
                digits,
            },
            &at,
            "code",
        );
        Ok(format!("{helper}(code)"))
    }

    fn finish(self, returned: &str) -> String {
        self.finish_with(&[], &[], returned)
    }

    /// [`Self::finish`] with `words` (unsigned) and `wides` (wide scalar) parameters after `index`.
    fn finish_with(self, words: &[&str], wides: &[&str], returned: &str) -> String {
        let extra_words = words
            .iter()
            .map(|word| self.dialect.parameter(&self.word, word));
        let extra_wides = wides
            .iter()
            .map(|wide| self.dialect.parameter(&self.ty, wide));
        let extras: Vec<String> = extra_words.chain(extra_wides).collect();
        let returns = self.ty.clone();
        self.finish_as(&returns, extras, returned)
    }

    /// The function returning `returns`, with the already spelled parameters `extras` after
    /// `(buffer, base, index)`.
    fn finish_as(self, returns: &str, extras: Vec<String>, returned: &str) -> String {
        let parameters = self
            .dialect
            .byte_buffer(self.buffer)
            .into_iter()
            .chain([
                self.dialect.parameter(&self.word, "base"),
                self.dialect.parameter(&self.word, "index"),
            ])
            .chain(extras)
            .collect::<Vec<_>>()
            .join(", ");
        let head = self.dialect.function(returns, self.name, &parameters);
        format!(
            "{}\n{head} {{\n{}    return {returned};\n}}\n",
            self.helpers, self.body
        )
    }
}

/// Renders the device function `name` that returns element `index` (in the `wide` scalar) of the
/// block starting at byte `base` of `buffer`.
///
/// The parameters are `(buffer, base, index)` when the dialect can spell a byte-buffer parameter
/// and `(base, index)` over the module-scope `buffer` when it cannot. Every byte read goes through
/// [`Dialect::byte_at`]; every table is a [`Dialect::table`] named from `name`.
///
/// # Errors
/// [`Refusal::Malformed`] for a
/// description that contradicts itself, and whatever [`super::load`] refuses.
#[must_use = "the refusal names why the format could not be rendered"]
pub fn element<D: Dialect>(
    dialect: &D,
    wide: HardwareScalar,
    format: &NumericFormat,
    buffer: &str,
    name: &str,
) -> Result<String, Refusal> {
    let mut walk = Walk::new(dialect, wide, buffer, name)?;
    let returned = match format {
        Scalar(layout) => walk.scalar(format, *layout)?,
        Block(layout) => String::from(walk.block(layout, None)?),
        Levels(levels) => String::from(walk.block(&levels.layout, Some(&levels.levels))?),
    };
    Ok(walk.finish(&returned))
}

const LANE: &str = "lane";
const RUN_SCALE: &str = "run_scale";

/// The load widths a dialect spells, as the predicate [`run_hoisted`] and the run tests ask for.
fn load_widths<D: Dialect>(dialect: &D) -> impl Fn(u8) -> bool + '_ {
    |bytes| dialect.load("buffer", "0", bytes).is_some()
}

impl<D: Dialect> Walk<'_, D> {
    fn run_head(mut self, layout: &BlockLayout) -> Result<String, Refusal> {
        let scale = self.scale(layout)?;
        Ok(self.finish(scale))
    }

    fn run_term(mut self, layout: &BlockLayout, min: &Field) -> Result<String, Refusal> {
        self.sub_block_index(layout)?;
        self.minimum(layout, min)?;
        Ok(self.finish("term"))
    }

    /// Unit `unit` of hoisted plane `position`: the one aligned load that carries its bits for the
    /// whole run, from byte `address(index) / 8` of the block.
    fn run_codes(
        mut self,
        hoist: &Hoisted,
        unit: u32,
    ) -> Result<String, Refusal> {
        let address = self.address(&hoist.plane, "index");
        self.push_word("address", &address);
        let bytes = u32::from(hoist.unit.bytes);
        let offset = format!(
            "base + address / {} + {}",
            self.unsigned_literal(BYTE_BITS),
            self.unsigned_literal(unit * bytes)
        );
        let read = self
            .dialect
            .load(self.buffer, &offset, hoist.unit.bytes)
            .ok_or(Refusal::NoIntegerOfWidth {
                bytes: hoist.unit.bytes,
            })?;
        let returns = self
            .dialect
            .unsigned(hoist.unit.bytes)
            .ok_or(Refusal::NoIntegerOfWidth {
                bytes: hoist.unit.bytes,
            })?;
        Ok(self.finish_as(&returns, Vec::new(), &read))
    }

    fn run_phase_text(mut self, hoist: &Hoisted) -> String {
        let address = self.address(&hoist.plane, "index");
        self.push_word("address", &address);
        let returned = format!("address % {}", self.unsigned_literal(BYTE_BITS));
        let returns = self.word.clone();
        self.finish_as(&returns, Vec::new(), &returned)
    }

    /// The code level of element `index + lane`, from the run's hoisted units and phases.
    fn run_level(
        mut self,
        layout: &BlockLayout,
        levels: Option<&LevelTable>,
    ) -> Result<String, Refusal> {
        self.begin_lane();
        self.level(layout, levels)?;
        let mut extras = self.hoist_parameters()?;
        extras.push(self.dialect.parameter(&self.word, LANE));
        let returns = self.ty.clone();
        Ok(self.finish_as(&returns, extras, "level"))
    }

    /// One lane of a run: element `index + lane`, its `level` from `level_name` joined to the run's
    /// hoisted `run_scale` and `term` with the arithmetic of [`Walk::block`].
    fn run_lane(
        mut self,
        layout: &BlockLayout,
        level_name: &str,
    ) -> Result<String, Refusal> {
        let mut extras = self.hoist_parameters()?;
        extras.push(self.dialect.parameter(&self.word, LANE));
        let hoist_arguments = (0..self.hoisted.len())
            .flat_map(|position| Self::unit_names(&self.hoisted[position], position))
            .chain((0..self.hoisted.len()).map(|position| format!("phase_{position}")));
        let arguments = self
            .dialect
            .byte_buffer(self.buffer)
            .map(|_| String::from(self.buffer))
            .into_iter()
            .chain([String::from("base"), String::from("index")])
            .chain(hoist_arguments)
            .chain([String::from(LANE)])
            .collect::<Vec<_>>()
            .join(", ");
        self.push_wide("level", &format!("{level_name}({arguments})"));
        let value = self.combine(layout, RUN_SCALE);
        self.push_wide("value", &value);
        for wide in [RUN_SCALE].into_iter().chain(layout.min.is_some().then_some("term")) {
            extras.push(self.dialect.parameter(&self.ty, wide));
        }
        let returns = self.ty.clone();
        Ok(self.finish_as(&returns, extras, "value"))
    }

    fn run_scalar(
        mut self,
        format: &NumericFormat,
        layout: FloatLayout,
    ) -> Result<String, Refusal> {
        self.begin_lane();
        let returned = self.scalar(format, layout)?;
        Ok(self.finish_with(&[LANE], &[], &returned))
    }

    fn begin_lane(&mut self) {
        self.push_word("lane_index", &format!("index + {LANE}"));
        self.at = String::from("lane_index");
    }
}

/// Renders the functions that decode a run of `count` consecutive elements, the first at a
/// multiple of `count`, of the block starting at byte `base` of `buffer`: the same walk as
/// [`element`], with the scale work and the code loads lifted out of the lane.
///
/// A device function cannot return `count` values in every dialect (WGSL has no pointer to a
/// storage buffer), so a run is one function per value, each taking `(buffer, base, index)` first:
/// `{name}_scale` (the block scale times the sub-block scale, absent for a scalar format),
/// `{name}_term` (the min term, present only when the format has a min), and for each plane the
/// plan reads with wide loads ([`proxima_numeric::run_plan::run_plane`]: affine in the lane, its
/// unit width spelled by the dialect's load widths, every load inside the block) `{name}_codes_{p}_{k}`
/// (unit `k` of plane `p`,
/// one aligned load) and `{name}_phase_{p}` (the plane's `address(index) % 8`). Then
/// `{name}_level(units.., phases.., lane)` returns the level of element `index + lane` and
/// `{name}_lane(units.., phases.., lane, scale, term)` joins it to the scale and term. A schedule
/// calls everything but the lane once per run (see [`run_call`]) and the lane `count` times; each
/// lane equals `element` at `index + lane` bit for bit because it runs the same steps, the code
/// bits taken from the loaded units. A plane the plan declines keeps the per-lane byte reads.
///
/// Over-read contract: a unit load may read bytes of the block that no lane of this run uses, but
/// never outside the block, so the buffer base need only be aligned to the widest unit a format
/// uses, as for the loads before the plan.
///
/// # Errors
/// [`Refusal::RunCrossesScaleUnit`] when [`run_admits`] is false, and whatever [`element`] refuses.
///
/// Teaching pointer: [`element`] is the single-element walk; this is it split at the scale and the
/// code load.
#[must_use = "the refusal names why the run could not be rendered"]
pub fn run<D: Dialect>(
    dialect: &D,
    wide: HardwareScalar,
    format: &NumericFormat,
    buffer: &str,
    name: &str,
    count: u16,
) -> Result<String, Refusal> {
    if !run_admits(format, count) {
        return Err(Refusal::RunCrossesScaleUnit { count });
    }
    let (scale_name, term_name, level_name, lane_name) = (
        format!("{name}_scale"),
        format!("{name}_term"),
        format!("{name}_level"),
        format!("{name}_lane"),
    );
    let (layout, levels) = match format {
        Scalar(layout) => {
            return Walk::new(dialect, wide, buffer, &lane_name)?.run_scalar(format, *layout);
        }
        Block(layout) => (layout, None),
        Levels(table) => (&table.layout, Some(&table.levels)),
    };
    let hoisted = run_hoisted(layout, count, load_widths(dialect));
    let mut parts = Vec::from([Walk::new(dialect, wide, buffer, &scale_name)?.run_head(layout)?]);
    if let Some(min) = &layout.min {
        parts.push(Walk::new(dialect, wide, buffer, &term_name)?.run_term(layout, min)?);
    }
    for (position, hoist) in hoisted.iter().enumerate() {
        for unit in 0..hoist.unit.count {
            let codes_name = format!("{name}_codes_{position}_{unit}");
            parts.push(Walk::new(dialect, wide, buffer, &codes_name)?.run_codes(hoist, unit)?);
        }
    }
    for (position, hoist) in hoisted.iter().enumerate() {
        let phase_name = format!("{name}_phase_{position}");
        parts.push(Walk::new(dialect, wide, buffer, &phase_name)?.run_phase_text(hoist));
    }
    parts.push(
        Walk::new(dialect, wide, buffer, &level_name)?
            .with_hoisted(&hoisted)
            .run_level(layout, levels)?,
    );
    parts.push(
        Walk::new(dialect, wide, buffer, &lane_name)?
            .with_hoisted(&hoisted)
            .run_lane(layout, &level_name)?,
    );
    Ok(parts.join("\n"))
}

/// The statements that fill `out[0..count]` from the run of `count` elements starting at element
/// `offset` (a multiple of `count`) of the packed tensor in `buffer`, calling the functions
/// [`run`] rendered under `name`: the block base and index as [`read`] splits them, the scale,
/// term, every hoisted unit and phase once, then one straight-line `out[lane] = {name}_lane(..)`
/// per lane. The hoisted list is [`run`]'s own, so the call and the functions cannot disagree.
///
/// Emitters call this instead of writing the split and the calls; the text is one braced block
/// whose locals are named `run_*`.
///
/// Teaching pointer: [`read`] is the one-element call; this is the run's.
#[must_use]
pub fn run_call<D: Dialect>(
    dialect: &D,
    format: &NumericFormat,
    buffer: &str,
    offset: &str,
    name: &str,
    count: u16,
    out: &str,
) -> String {
    run_call_into(dialect, format, buffer, offset, name, count, &RunSink::Values(out))
}

/// [`run_call`] for a schedule that applies the scale and the min term outside its multiply: fills
/// `levels_out[0..count]` with the integer levels (`{name}_level`, unscaled), then sets `scale_out`
/// to the run's scale and, when the format has a min, `term_out` to its term. The value of lane `i`
/// is `scale_out * levels_out[i] + term_out`, which is what [`run_call`] stores bit for bit.
///
/// The format must be a block format [`run`] rendered under `name` for the same `count`; because
/// [`run_admits`] holds, the scale and term are constant over the whole run.
///
/// Teaching pointer: [`run_call`] is the run's value call; this is the same call split before the
/// scale join, for an engine whose multiplicand takes the level exactly
/// (`proxima_numeric::level_exact_in`).
#[must_use]
pub fn run_levels_call<D: Dialect>(
    dialect: &D,
    format: &NumericFormat,
    buffer: &str,
    offset: &str,
    name: &str,
    count: u16,
    outputs: &RunLevelOutputs<'_>,
) -> String {
    run_call_into(dialect, format, buffer, offset, name, count, &RunSink::Levels(*outputs))
}

/// Where [`run_levels_call`] leaves the run: the level array, the scale scalar and the min term scalar.
#[derive(Debug, Clone, Copy)]
pub struct RunLevelOutputs<'a> {
    pub levels: &'a str,
    pub scale: &'a str,
    pub term: &'a str,
}

enum RunSink<'a> {
    Values(&'a str),
    Levels(RunLevelOutputs<'a>),
}

fn run_call_into<D: Dialect>(
    dialect: &D,
    format: &NumericFormat,
    buffer: &str,
    offset: &str,
    name: &str,
    count: u16,
    sink: &RunSink<'_>,
) -> String {
    let wide_row = HardwareScalar::widest(dialect);
    let word = wide_row.and_then(|wide| dialect.unsigned(wide.bytes()));
    let wide = wide_row.and_then(|wide| dialect.scalar(wide));
    let cast = |value: &str| match &word {
        Some(word) => dialect.cast(word, value),
        None => String::from(value),
    };
    let word_type = word.as_deref().unwrap_or("auto");
    let wide_type = wide.as_deref().unwrap_or("auto");
    let suffix = dialect.unsigned_suffix();
    let elements = format!("{}{suffix}", format.packed_elements());
    let bytes = format!("{}{suffix}", format.packed_bytes());
    let head: Vec<String> = dialect
        .byte_buffer(buffer)
        .map(|_| String::from(buffer))
        .into_iter()
        .chain([String::from("run_base"), String::from("run_index")])
        .collect();
    let call = |function: &str, extra: &[String]| {
        let arguments: Vec<String> = head.iter().chain(extra).cloned().collect();
        format!("{name}_{function}({})", arguments.join(", "))
    };
    let (layout, hoisted) = match format {
        Scalar(_) => (None, Vec::new()),
        Block(layout) => (
            Some(layout),
            run_hoisted(layout, count, load_widths(dialect)),
        ),
        Levels(table) => (
            Some(&table.layout),
            run_hoisted(&table.layout, count, load_widths(dialect)),
        ),
    };
    let mut lines = Vec::from([
        String::from("{"),
        dialect.declare(
            word_type,
            "run_base",
            &cast(&format!("((({offset}) / {elements}) * {bytes})")),
        ),
        dialect.declare(
            word_type,
            "run_index",
            &cast(&format!("(({offset}) % {elements})")),
        ),
    ]);
    let mut lane_arguments: Vec<String> = Vec::new();
    for (position, hoist) in hoisted.iter().enumerate() {
        let ty = dialect
            .unsigned(hoist.unit.bytes)
            .map_or_else(|| String::from("auto"), Cow::into_owned);
        for unit in 0..hoist.unit.count {
            let local = format!("run_codes_{position}_{unit}");
            let value = call(&format!("codes_{position}_{unit}"), &[]);
            lines.push(dialect.declare(&ty, &local, &value));
            lane_arguments.push(local);
        }
    }
    for position in 0..hoisted.len() {
        let local = format!("run_phase_{position}");
        let value = call(&format!("phase_{position}"), &[]);
        lines.push(dialect.declare(word_type, &local, &value));
        lane_arguments.push(local);
    }
    let mut after_lane: Vec<String> = Vec::new();
    if layout.is_some() {
        lines.push(dialect.declare(wide_type, "run_scale", &call("scale", &[])));
        after_lane.push(String::from("run_scale"));
    }
    if layout.is_some_and(|layout| layout.min.is_some()) {
        lines.push(dialect.declare(wide_type, "run_term", &call("term", &[])));
        after_lane.push(String::from("run_term"));
    }
    match sink {
        RunSink::Values(out) => {
            for lane in 0..count {
                let arguments: Vec<String> = lane_arguments
                    .iter()
                    .cloned()
                    .chain([format!("{lane}{suffix}")])
                    .chain(after_lane.iter().cloned())
                    .collect();
                lines.push(format!("{out}[{lane}] = {};", call("lane", &arguments)));
            }
        }
        RunSink::Levels(outputs) => {
            for lane in 0..count {
                let arguments: Vec<String> = lane_arguments
                    .iter()
                    .cloned()
                    .chain([format!("{lane}{suffix}")])
                    .collect();
                lines.push(format!(
                    "{}[{lane}] = {};",
                    outputs.levels,
                    call("level", &arguments)
                ));
            }
            if layout.is_some() {
                lines.push(format!("{} = run_scale;", outputs.scale));
            }
            if layout.is_some_and(|layout| layout.min.is_some()) {
                lines.push(format!("{} = run_term;", outputs.term));
            }
        }
    }
    lines.push(String::from("}"));
    lines.join("\n")
}

/// Whether [`element`] renders `format` for the reference dialect ([`crate::msl::dialect::Msl`]),
/// which spells every row the model admits: the one support predicate drivers and bind admission
/// call instead of keeping a list of formats.
#[must_use]
pub fn lowers(format: &NumericFormat) -> bool {
    let dialect = crate::msl::dialect::Msl;
    HardwareScalar::widest(&dialect)
        .is_some_and(|wide| element(&dialect, wide, format, "buffer", "probe").is_ok())
}

/// The packed format `block` carries when [`lowers`] renders it: the one answer every driver
/// (Metal, CUDA) takes to "is this operand packed, and under which format". `None` for the
/// dense carriers and for a format no dialect spells; no list of formats lives here.
#[cfg(all(
    test,
    feature = "std",
    any(
        all(feature = "metal", target_os = "macos"),
        feature = "wgpu-backend",
        feature = "cuda-driver"
    )
))]
#[must_use]
pub(crate) fn packed_format(block: &proxima_tensor::QuantizedBlock<'_>) -> Option<NumericFormat> {
    carried_format(block).filter(lowers)
}

/// The format `block` carries, read without rendering. [`lowers`] renders a whole accessor, so a
/// per-execute path must not call it: admission ([`packed_format`]) runs once at bind, and an
/// execute reads the format the block states.
#[cfg(all(
    feature = "std",
    any(
        all(test, feature = "wgpu-backend"),
        all(feature = "metal", target_os = "macos"),
        feature = "cuda-driver"
    )
))]
#[must_use]
pub(crate) fn carried_format(block: &proxima_tensor::QuantizedBlock<'_>) -> Option<NumericFormat> {
    let (proxima_tensor::QuantizedBlock::Packed { codec, .. }
    | proxima_tensor::QuantizedBlock::PackedStrided { codec, .. }) = block
    else {
        return None;
    };
    Some(*codec)
}

/// The call expression that reads element `offset` of a packed tensor in `buffer` through the
/// accessor `name` [`element`] rendered: block `offset / elements`, byte base `block * bytes`,
/// index `offset % elements`, each cast to the accessor's word.
///
/// Emitters call this instead of writing the split, so a layout change is one edit here.
#[must_use]
pub fn read<D: Dialect>(
    dialect: &D,
    format: &NumericFormat,
    buffer: &str,
    offset: &str,
    name: &str,
) -> String {
    let word = HardwareScalar::widest(dialect).and_then(|wide| dialect.unsigned(wide.bytes()));
    let suffix = dialect.unsigned_suffix();
    let cast = |value: &str| match &word {
        Some(word) => dialect.cast(word, value),
        None => String::from(value),
    };
    let elements = format!("{}{suffix}", format.packed_elements());
    let bytes = format!("{}{suffix}", format.packed_bytes());
    let base = format!("(({offset}) / {elements}) * {bytes}");
    let index = format!("({offset}) % {elements}");
    let arguments = dialect
        .byte_buffer(buffer)
        .map(|_| String::from(buffer))
        .into_iter()
        .chain([cast(&format!("({base})")), cast(&format!("({index})"))])
        .collect::<Vec<_>>()
        .join(", ");
    format!("{name}({arguments})")
}

#[cfg(test)]
mod tests {
    use alloc::string::ToString;

    use super::*;
    #[cfg(feature = "cuda")]
    use crate::backend::cuda::dialect::Cuda;
    #[cfg(feature = "wgpu-backend")]
    use crate::backend::wgpu::dialect::Wgsl;
    #[cfg(feature = "cuda")]
    use crate::cuda::target::Target;
    use crate::msl::dialect::Msl;
    use proxima_numeric::run_plan::{RunUnit, run_code_planes, run_phase, run_plane};

    fn renders<D: Dialect>(dialect: &D) -> Vec<(NumericFormat, Result<String, Refusal>)> {
        let wide = HardwareScalar::widest(dialect).expect("every dialect spells a wide row");
        NumericFormat::every()
            .enumerate()
            .map(|(position, format)| {
                let name = format!("element_{position}");
                (format, element(dialect, wide, &format, "buffer", &name))
            })
            .collect()
    }

    fn assert_all_render<D: Dialect>(dialect: &D) -> usize {
        let results = renders(dialect);
        let refused: Vec<_> = results
            .iter()
            .filter_map(|(format, result)| result.as_ref().err().map(|why| (format.name(), *why)))
            .collect();
        assert!(refused.is_empty(), "refused: {refused:?}");
        results.len()
    }

    #[cfg(feature = "cuda")]
    fn cuda_renders() -> (usize, usize) {
        let cuda = Cuda {
            target: Target::CUDA,
        };
        let hip = Cuda {
            target: Target::HIP,
        };
        (assert_all_render(&cuda) + assert_all_render(&hip), 2)
    }

    #[cfg(not(feature = "cuda"))]
    fn cuda_renders() -> (usize, usize) {
        (0, 0)
    }

    #[cfg(feature = "wgpu-backend")]
    fn wgsl_renders() -> (usize, usize) {
        (assert_all_render(&Wgsl::default()), 1)
    }

    #[cfg(not(feature = "wgpu-backend"))]
    fn wgsl_renders() -> (usize, usize) {
        (0, 0)
    }

    #[test]
    fn every_format_renders_in_every_dialect() {
        let (cuda, cuda_dialects) = cuda_renders();
        let (wgsl, wgsl_dialects) = wgsl_renders();

        let rendered = assert_all_render(&Msl) + cuda + wgsl;

        let dialects = 1 + cuda_dialects + wgsl_dialects;
        assert_eq!(rendered, NumericFormat::every().count() * dialects);
    }

    #[cfg(feature = "wgpu-backend")]
    #[test]
    fn wgsl_text_validates_in_naga_for_every_format() {
        let mut failures = Vec::new();
        let mut validated = 0;
        for (format, result) in renders(&Wgsl::default()) {
            let text = result.expect("every format renders in wgsl");
            let source = format!(
                "@group(0) @binding(0) var<storage, read> buffer: array<u32>;\n{text}\n@compute @workgroup_size(1)\nfn main() {{}}\n"
            );
            let verdict = naga::front::wgsl::parse_str(&source)
                .map_err(|error| error.emit_to_string(&source))
                .and_then(|module| {
                    naga::valid::Validator::new(
                        naga::valid::ValidationFlags::all(),
                        naga::valid::Capabilities::all(),
                    )
                    .validate(&module)
                    .map(|_| ())
                    .map_err(|error| format!("{error:?}"))
                });
            validated += 1;
            if let Err(why) = verdict {
                failures.push(format!("{}: {why}", format.name().unwrap_or("unnamed")));
            }
        }

        assert_eq!(validated, NumericFormat::every().count());
        assert!(failures.is_empty(), "{}", failures.join("\n---\n"));
    }

    const RUN_COUNTS: [u16; 2] = [4, 8];

    fn run_text<D: Dialect>(
        dialect: &D,
        format: &NumericFormat,
        count: u16,
    ) -> Result<String, Refusal> {
        let wide = HardwareScalar::widest(dialect).expect("every dialect spells a wide row");
        run(dialect, wide, format, "buffer", "run_probe", count)
    }

    fn assert_run_renders_iff_admitted<D: Dialect>(dialect: &D) -> [usize; 2] {
        let mut admitted = [0; 2];
        for (slot, count) in RUN_COUNTS.into_iter().enumerate() {
            for format in NumericFormat::every() {
                let rendered = run_text(dialect, &format, count);
                let admits = run_admits(&format, count);
                assert_eq!(
                    rendered.is_ok(),
                    admits,
                    "{:?} count {count}: {rendered:?}",
                    format.name()
                );
                if let Ok(text) = rendered {
                    assert!(!text.contains("_element"), "{text}");
                    admitted[slot] += 1;
                }
            }
        }
        admitted
    }

    #[test]
    fn run_renders_exactly_the_formats_run_admits_in_msl() {
        let admitted = assert_run_renders_iff_admitted(&Msl);

        assert!(admitted.iter().all(|found| *found > 0), "{admitted:?}");
        assert!(admitted[1] <= admitted[0], "{admitted:?}");
        eprintln!(
            "admitted per run length [4, 8]: {admitted:?} of {}",
            NumericFormat::every().count()
        );
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn run_renders_exactly_the_formats_run_admits_in_cuda_and_hip() {
        for target in [Target::CUDA, Target::HIP] {
            let admitted = assert_run_renders_iff_admitted(&Cuda { target });

            assert_eq!(admitted, assert_run_renders_iff_admitted(&Msl));
        }
    }

    #[cfg(feature = "wgpu-backend")]
    #[test]
    fn run_text_validates_in_naga_for_every_admitted_format() {
        let mut validated = 0;
        for count in RUN_COUNTS {
            for format in NumericFormat::every().filter(|format| run_admits(format, count)) {
                let text = run_text(&Wgsl::default(), &format, count).expect("an admitted run renders");
                let source = format!(
                    "@group(0) @binding(0) var<storage, read> buffer: array<u32>;\n{text}\n@compute @workgroup_size(1)\nfn main() {{}}\n"
                );
                let module = naga::front::wgsl::parse_str(&source)
                    .unwrap_or_else(|error| panic!("{}", error.emit_to_string(&source)));
                naga::valid::Validator::new(
                    naga::valid::ValidationFlags::all(),
                    naga::valid::Capabilities::all(),
                )
                .validate(&module)
                .unwrap_or_else(|error| panic!("{:?} {error:?}\n{source}", format.name()));
                validated += 1;
            }
        }

        assert!(validated > 0);
        assert_eq!(
            assert_run_renders_iff_admitted(&Wgsl::default()),
            assert_run_renders_iff_admitted(&Msl)
        );
    }

    /// `run_admits` against the geometry `proxima_numeric` states: every run of `count` elements
    /// must have one scale-run index and one sub-block index across its first and last element.
    fn run_stays_in_one_scale_unit(layout: &BlockLayout, count: u16) -> bool {
        let run_elements = layout.run_elements();
        let span = layout
            .sub
            .map_or(layout.elements, |sub| layout.elements / sub.count);
        (0..layout.elements)
            .step_by(usize::from(count))
            .all(|start| {
                let last = start + count - 1;
                last < layout.elements
                    && start / run_elements == last / run_elements
                    && start / span == last / span
            })
    }

    #[test]
    fn run_admits_agrees_with_the_numeric_block_geometry() {
        let mut compared = 0;
        for count in RUN_COUNTS {
            for format in NumericFormat::every() {
                let (Block(layout) | Levels(proxima_numeric::LevelFormat { layout, .. })) = &format
                else {
                    continue;
                };
                assert_eq!(
                    run_admits(&format, count),
                    run_stays_in_one_scale_unit(layout, count),
                    "{:?} count {count}",
                    format.name()
                );
                compared += 1;
            }
        }

        assert!(compared > 0);
    }

    const HOIST_COUNTS: [u16; 3] = [4, 8, 16];

    fn deterministic_block(bytes: u16) -> Vec<u8> {
        let mut state = 0x9e37_79b9_u32;
        (0..bytes)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (state >> 24) as u8
            })
            .collect()
    }

    fn bit_of(bytes: &[u8], position: usize) -> u32 {
        u32::from(bytes[position / 8] >> (position % 8)) & 1
    }

    fn bits_at(bytes: &[u8], position: usize, width: u8) -> u32 {
        (0..usize::from(width)).fold(0, |code, bit| code | bit_of(bytes, position + bit) << bit)
    }

    fn little_endian_units(block: &[u8], first_byte: usize, unit: RunUnit) -> Vec<u8> {
        let width = usize::from(unit.bytes);
        let mut units = Vec::new();
        for slot in 0..unit.count as usize {
            let offset = first_byte + slot * width;
            assert_eq!(offset % width, 0, "unit offset {offset} not aligned to {width}");
            assert!(offset + width <= block.len(), "unit at {offset} width {width} slot {slot} of {unit:?} first_byte {first_byte} leaves the {} byte block", block.len());
            units.extend_from_slice(&block[offset..offset + width]);
        }
        units
    }

    fn check_hoisted_plane<D: Dialect>(
        dialect: &D,
        layout: &BlockLayout,
        plane: &Plane,
        count: u16,
        block: &[u8],
    ) -> Option<usize> {
        let planned = run_plane(layout, plane, count, |bytes| {
            dialect.load("buffer", "0", bytes).is_some()
        });
        std::println!("plan count {count} plane bits {}: {planned:?}", plane.bits);
        let plan = planned?;
        let unit = plan.unit?;
        let mut compared = 0;
        for index in (0..usize::from(layout.elements)).step_by(usize::from(count)) {
            let first_byte = plane.address(index) / 8;
            let units = little_endian_units(block, first_byte, unit);
            for lane in 0..usize::from(count) {
                let position = run_phase(plane, index) as usize + lane * plan.stride_bits as usize;
                let hoisted = bits_at(&units, position, plane.bits);
                let direct = bits_at(block, plane.address(index + lane), plane.bits);
                assert_eq!(hoisted, direct, "index {index} lane {lane} count {count}");
                compared += 1;
            }
        }
        Some(compared)
    }

    fn block_layout_of(format: &NumericFormat) -> Option<&BlockLayout> {
        match format {
            Block(layout) => Some(layout),
            Levels(levels) => Some(&levels.layout),
            Scalar(_) => None,
        }
    }

    fn assert_hoisted_reads_match<D: Dialect>(dialect: &D) -> usize {
        let mut compared = 0;
        for count in HOIST_COUNTS {
            for format in NumericFormat::every().filter(|format| run_admits(format, count)) {
                let Some(layout) = block_layout_of(&format) else {
                    continue;
                };
                let block = deterministic_block(layout.block_bytes);
                let Some(planes) = run_code_planes(layout) else {
                    std::println!("declined {:?} count {count}: packed radix", format.name());
                    continue;
                };
                std::println!("format {:?} count {count}", format.name());
                for plane in &planes {
                    match check_hoisted_plane(dialect, layout, plane, count, &block) {
                        Some(done) => compared += done,
                        None => std::println!(
                            "declined {:?} count {count}: plane bits {} not linear or no unit",
                            format.name(),
                            plane.bits
                        ),
                    }
                }
            }
        }
        compared
    }

    #[test]
    fn hoisted_run_reads_equal_plane_address_reads() {
        let compared = assert_hoisted_reads_match(&Msl);

        std::println!("compared lanes {compared}");
        assert!(compared > 0);
        #[cfg(feature = "wgpu-backend")]
        assert!(assert_hoisted_reads_match(&Wgsl::default()) > 0);
    }

    #[test]
    fn hand_worked_plans_at_count_eight() {
        let mut checked = 0;
        for line in include_str!("run_plan_examples.txt").lines() {
            let mut fields = line.split_whitespace();
            let name = fields.next().expect("each line starts with a format name");
            let expected: Vec<(u8, u32)> = fields
                .map(|field| {
                    let (bytes, count) = field.split_once('x').expect("width x count");
                    (bytes.parse().expect("width"), count.parse().expect("count"))
                })
                .collect();
            let format = NumericFormat::from_name(name).expect("fixture names a known format");
            let layout = block_layout_of(&format).expect("fixture names a block format");
            let planes = run_code_planes(layout).expect("fixture formats are not radix-packed");
            let plans: Vec<(u8, u32)> = planes
                .iter()
                .map(|plane| {
                    let plan = run_plane(layout, plane, 8, |bytes| {
                        Msl.load("buffer", "0", bytes).is_some()
                    })
                    .expect("linear at count 8");
                    let unit = plan.unit.expect("msl spells every width");
                    (unit.bytes, unit.count)
                })
                .collect();
            std::println!("{name}: {plans:?}");
            assert_eq!(plans, expected, "{name}");
            checked += 1;
        }
        assert_eq!(checked, 6);
    }

    fn body_lines(text: &str) -> Vec<String> {
        text.lines()
            .filter(|line| line.starts_with("    "))
            .map(|line| {
                line.trim()
                    .replace("lane_index", "index")
                    .replace("probe_lane_", "probe_")
                    .replace("probe_level_", "probe_")
                    .replace("effective_scale", "scale")
                    .replace("run_scale", "scale")
            })
            .collect()
    }

    fn assert_lane_repeats_element_arithmetic(format: &NumericFormat) {
        let wide = HardwareScalar::widest(&Msl).expect("msl spells a wide row");
        let element_text = element(&Msl, wide, format, "buffer", "probe").expect("element renders");
        let lane_text = run(&Msl, wide, format, "buffer", "probe", 4).expect("run renders");
        let lane_lines = body_lines(&lane_text);
        let level_lines: Vec<String> = body_lines(&element_text)
            .into_iter()
            .filter(|line| {
                let binds_level =
                    line.contains("code") || line.contains("level") || line.contains("value");
                binds_level
                    && !line.contains("sub_")
                    && !line.contains("min")
                    && !line.contains("index =")
                    && !line.contains("_address")
                    && !line.contains("code_low =")
                    && !line.contains("code_high =")
            })
            .collect();
        let layout = block_layout_of(format).expect("a block or level format");
        let hoisted = run_hoisted(layout, 4, |bytes| Msl.load("buffer", "0", bytes).is_some());
        assert_eq!(
            lane_text.contains("probe_codes_0_0("),
            !hoisted.is_empty(),
            "{:?}: hoisted planes and unit functions disagree\n{lane_text}",
            format.name()
        );

        assert!(
            level_lines.len() >= 2,
            "{:?}: {level_lines:?}",
            format.name()
        );
        for line in &level_lines {
            assert!(
                lane_lines.contains(line),
                "{:?}: lane lacks `{line}`\n{lane_text}",
                format.name()
            );
        }
    }

    #[test]
    fn run_level_and_lane_repeat_the_element_level_and_combine_steps() {
        let block = NumericFormat::every()
            .find(|format| matches!(format, Block(layout) if layout.sub.is_some() && layout.min.is_some()))
            .expect("a block format with sub-blocks and a min exists");
        let levels = NumericFormat::every()
            .find(|format| matches!(format, Levels(_)) && run_admits(format, 4))
            .expect("a level format admits a run of 4");

        assert_lane_repeats_element_arithmetic(&block);
        assert_lane_repeats_element_arithmetic(&levels);
    }

    #[test]
    fn run_of_zero_elements_is_never_admitted() {
        assert!(NumericFormat::every().all(|format| !run_admits(&format, 0)));
    }

    #[test]
    fn read_splits_an_offset_into_block_base_and_index() {
        let format = NumericFormat::every()
            .find(|format| format.packed_elements() > 1)
            .expect("a packed format exists");

        let call = read(&Msl, &format, "weights", "offset", "accessor");

        assert!(call.starts_with("accessor(weights, "), "{call}");
        assert!(call.contains(&format.packed_bytes().to_string()), "{call}");
    }
}
