//! A numeric format resolved once into the two slice conversions that carry it.
//!
//! Teaching pointer: [`crate::float_layout_codec`] holds the scalar slice loop (`encode_body`,
//! `decode_body`) and [`crate::block_codec`] the block loops (`encode_run`, `decode_run`).
//! [`FormatCodec::scalar`] instantiates the scalar loop once per row of the named-layout table
//! (`crate::float_layout::named_layout_table`) and [`FormatCodec::block`] the block loops once per
//! row of the block table (`crate::block_layout::named_block_table`), each with the layout as a
//! literal constant, so every shift, mask, plane address and magic number is folded from the
//! layout's fields. Resolve at allocation time and keep the `Copy` value: a call is then one
//! indirect jump, where [`crate::encode::encode_blocks`] re-resolves the format on every call and
//! routes a block or level format here when [`FormatCodec::can_encode`] (adding a typed refusal of
//! non-finite input and an exact-size output). A scalar layout without a name resolves to the same
//! loop with the layout as data, so every supported scalar layout has a codec; a float-coded block
//! layout (the OCP MX and NV `E2M1` fields, `E3M2`) resolves to [`FormatCodec::coded`], its
//! [`crate::encode_rule::EncodeRule`] run with the layout as data, in the table or not. A block
//! layout outside the table with no rule has none and keeps [`crate::decode::decode_blocks`] for
//! decode, and a block layout whose fit has no instantiation (a stored min, K-quants, mixed-radix)
//! has a decode instantiation only and keeps the walker in [`crate::encode::encode_blocks`] for
//! encode.
//!
//! One window contract serves every caller. [`FormatCodec::encode`] writes the packed form of
//! `values` into the front of `out`, [`FormatCodec::decode`] reads the packed range for `out.len()`
//! elements from the front of `data`, and each returns the byte count. The codec derives the range
//! from the element count, so a caller holding a byte window over a whole allocation passes it
//! as is and sizes nothing itself; an exact-size buffer is the window that ends at the range. A
//! window shorter than the range, or an element count that is not whole blocks, is an error and
//! nothing is written; bytes past the range are untouched by encode and unread by decode. A caller
//! that needs the buffer to be exactly the range asserts the returned count.

use core::mem::MaybeUninit;

use crate::block_codec::{
    BlockDecodeFn, BlockEncodeFn, BlockRuledEncodeFn, DecodeFn, EncodeFn, is_float_rule,
};
use crate::block_layout::BlockLayout;
use crate::convert::{Overflow, Rounding};
use crate::decode::decode_blocks;
use crate::encode::{encode_rule_blocks, reach as code_reach};
use crate::encode_rule::{EncodeRule, ScaleRounding, ScaleStatistic};
use crate::error::NumericError;
use crate::float_layout::{FloatLayout, named_layout_table};
use crate::float_layout_codec::{
    SOURCE_LAYOUT, decode_body, dispatch_named_layout, element_bytes, encode_body, is_dense,
    is_storable, narrow_code, narrow_supported, storage_unit,
};
use crate::format::NumericFormat;
use crate::narrow_fields::is_wide_target;

const UNNAMED: &str = "unnamed";

/// The most elements a data-route block holds: its decode stages one block in a stack buffer.
const MAX_CODED_ELEMENTS: u16 = 4096;

// the element count up to which an identity decode copies inline: a vector loop avoids the libc memcpy call, which wins from
// some larger size; the decode f32 cells of benches/bench_kv_cache_codec.rs (KV_BENCH_INTERLEAVED=1 KV_BENCH_CELLS=decode:f32)
// time 256 and 512 against 262144 and 2097152 elements, and no cell sits between, so the bound itself is not located there
const IDENTITY_INLINE_ELEMENTS: usize = 8192;

#[derive(Clone, Copy)]
#[expect(
    clippy::large_enum_variant,
    reason = "the data route holds the whole layout so the codec stays Copy; a codec is resolved once per cache and called by reference, so the size is paid at resolution only"
)]
enum Route {
    Scalar {
        encode: Option<EncodeFn>,
        decode: DecodeFn,
    },
    Block {
        encode: Option<BlockEncodeFn>,
        ruled: Option<BlockRuledEncodeFn>,
        decode: BlockDecodeFn,
    },
    /// A table block run by a rule other than its own: the integer rule a bind chose.
    Ruled {
        run: BlockRuledEncodeFn,
        rule: EncodeRule,
        decode: BlockDecodeFn,
    },
    Identity,
    Layout(FloatLayout),
    /// A scalar layout wider than the slice codec executes: it takes wide codes through
    /// [`FormatCodec::encode_wide`] and has no `f32` route either way.
    Wide,
    /// A float-coded block encoded by its [`EncodeRule`] with the layout as data; decode is the
    /// table instantiation when the layout is in the table, else the walker.
    Coded {
        layout: BlockLayout,
        rule: EncodeRule,
        reach: f32,
        decode: Option<BlockDecodeFn>,
    },
}

/// The encode and decode of one numeric format: plain function pointers to table instantiations
/// with the layout as a literal (a named scalar layout or a table block layout), or the scalar
/// layout as data for any other storable layout. No allocation, no trait object.
///
/// A scalar is a block of one element, so one type and one window check serve both: a call sizes
/// the packed range from the element count, checks the window holds it, then makes one indirect
/// call. The scalar and identity routes size the range inline by `len * width`, and a block route
/// inside its instantiation, where the element count and block bytes are literals, so no route
/// divides at run time; only a layout with no compile-time instantiation takes the out-of-line path.
///
/// Example: a 16-bit layout storing 512 values takes 1 KiB of output; `Q4_0` storing 64 values
/// takes 36 bytes.
#[derive(Clone, Copy)]
pub struct FormatCodec {
    route: Route,
    elements: usize,
    block_bytes: usize,
    format: &'static str,
    /// The scalar layout this codec stores, the target of [`Self::encode_wide`]; `None` for a block.
    layout: Option<FloatLayout>,
}

impl FormatCodec {
    pub(crate) const fn scalar_table(
        encode: Option<EncodeFn>,
        decode: DecodeFn,
        unit: (usize, usize),
    ) -> Self {
        Self {
            route: Route::Scalar { encode, decode },
            elements: unit.0,
            block_bytes: unit.1,
            format: UNNAMED,
            layout: None,
        }
    }

    pub(crate) const fn block_table(
        encode: Option<BlockEncodeFn>,
        ruled: Option<BlockRuledEncodeFn>,
        decode: BlockDecodeFn,
        elements: usize,
        block_bytes: usize,
    ) -> Self {
        Self {
            route: Route::Block {
                encode,
                ruled,
                decode,
            },
            elements,
            block_bytes,
            format: UNNAMED,
            layout: None,
        }
    }

    const fn identity() -> Self {
        Self {
            route: Route::Identity,
            elements: 1,
            block_bytes: element_bytes(&SOURCE_LAYOUT),
            format: UNNAMED,
            layout: None,
        }
    }

    fn named_as(mut self, format: &NumericFormat) -> Self {
        self.format = format.name().unwrap_or(UNNAMED);
        self
    }

    /// The codec for a scalar layout the slice codec can execute: the named instantiation when the
    /// layout has a name, the layout-as-data loop otherwise; `None` for a layout wider than 32 bits
    /// or empty ([`Self::for_format`] resolves a wide one for [`Self::encode_wide`]).
    #[must_use]
    pub fn scalar(layout: &FloatLayout) -> Option<Self> {
        let codec = Self::scalar_route(layout)?;
        Some(Self {
            layout: Some(*layout),
            ..codec
        })
    }

    fn wide_route(layout: &FloatLayout) -> Option<Self> {
        is_wide_target(layout).then(|| Self {
            route: Route::Wide,
            elements: 1,
            block_bytes: element_bytes(layout),
            format: UNNAMED,
            layout: Some(*layout),
        })
    }

    fn scalar_route(layout: &FloatLayout) -> Option<Self> {
        if layout.is_identity_of(&SOURCE_LAYOUT) {
            return Some(Self::identity().named_as(&NumericFormat::Scalar(*layout)));
        }
        let codec = named_layout_table!(dispatch_named_layout!(
            *layout,
            NAMED => Some(Self::scalar_table(
                Some(|values, out| encode_body(NAMED, values, out)),
                |data, out| {
                    decode_body(NAMED, data, out, |slot, value| {
                        slot.write(value);
                    });
                },
                storage_unit(&NAMED),
            )),
            else is_storable(layout).then(|| Self {
                route: Route::Layout(*layout),
                elements: storage_unit(layout).0,
                block_bytes: storage_unit(layout).1,
                format: UNNAMED,
                layout: None,
            }),
        ));
        codec.map(|resolved| resolved.named_as(&NumericFormat::Scalar(*layout)))
    }

    /// The instantiation for a layout in the block table, `None` for any other.
    #[must_use]
    pub fn block(layout: &BlockLayout) -> Option<Self> {
        crate::block_codec::resolve_block(layout)
            .map(|resolved| resolved.named_as(&NumericFormat::Block(*layout)))
    }

    /// The codec for an integer-coded table layout encoded by `rule`, `None` for a layout outside the
    /// block table or a float rule. [`Self::block`] runs the layout's own rule; this is the same loop
    /// with another one, for instance the layout's rule with another [`crate::ScaleArithmetic`].
    #[must_use]
    pub fn block_with_rule(layout: &BlockLayout, rule: EncodeRule) -> Option<Self> {
        let table = crate::block_codec::resolve_block(layout)?;
        let Route::Block {
            ruled: Some(run),
            decode,
            ..
        } = table.route
        else {
            return None;
        };
        if is_float_rule(&rule) {
            return None;
        }
        Some(
            Self {
                route: Route::Ruled { run, rule, decode },
                ..table
            }
            .named_as(&NumericFormat::Block(*layout)),
        )
    }

    /// The codec for a float-coded block layout encoded by `rule`, `None` unless `rule` is a float
    /// rule this layout can run: its element code a small float of at most eight bits, its scale a
    /// float field (with no mantissa when the rule rounds the scale to a power of two), the peak
    /// magnitude of each scale run as the statistic, and at most 256 elements.
    ///
    /// [`Self::for_format`] resolves a float-coded layout with the rule [`BlockLayout::encode_rule`]
    /// fills in; this is the same codec with another rule, for instance the default MXFP4 rule with
    /// [`ScaleRounding::PowerOfTwoCeil`] to keep the block peak inside the code range. Decode is the
    /// table instantiation when the layout is in the table, the walker otherwise. Teaching pointer:
    /// [`crate::encode::encode_blocks`] reaches the same arithmetic for a format.
    #[must_use]
    pub fn coded(layout: &BlockLayout, rule: EncodeRule) -> Option<Self> {
        let exponent_only_scale = layout.scale.layout.mantissa_bits == 0;
        let valid = layout
            .encode_rule()
            .is_some_and(|fill| is_float_rule(&fill))
            && is_float_rule(&rule)
            && matches!(rule.statistic, ScaleStatistic::PeakMagnitude)
            && (matches!(rule.scale_rounding, ScaleRounding::Stored) || exponent_only_scale)
            && layout.elements <= MAX_CODED_ELEMENTS
            && crate::decode::geometry_fits(&NumericFormat::Block(*layout)).is_ok();
        if !valid {
            return None;
        }
        let table_decode = match crate::block_codec::resolve_block(layout).map(|table| table.route)
        {
            Some(Route::Block { decode, .. }) => Some(decode),
            _ => None,
        };
        Some(Self {
            route: Route::Coded {
                layout: *layout,
                rule,
                // a stated divisor replaces the reach, so a wide code is never walked for one
                reach: if rule.divisor == 0 {
                    code_reach(layout).ok()?
                } else {
                    rule.divisor as f32
                },
                decode: table_decode,
            },
            elements: usize::from(layout.elements),
            block_bytes: usize::from(layout.block_bytes),
            format: UNNAMED,
            layout: None,
        })
    }

    /// The codec for a [`NumericFormat`]: a scalar layout, a block format, or a linear-ladder level
    /// format over a table layout. `None` for codebooks, explicit tables and any layout the table
    /// does not hold. Resolving a format says nothing about which consumers can read it.
    #[must_use]
    pub fn for_format(format: &NumericFormat) -> Option<Self> {
        match format {
            NumericFormat::Scalar(layout) => {
                Self::scalar(layout).or_else(|| Self::wide_route(layout))
            }
            NumericFormat::Block(_) | NumericFormat::Levels(_) => {
                crate::block_codec::block_for_format(format)
            }
        }
        .map(|resolved| resolved.named_as(format))
    }

    /// Elements per block; 1 for a scalar.
    #[must_use]
    pub const fn elements(&self) -> usize {
        self.elements
    }

    /// Stored bytes per block; the element width for a scalar.
    #[must_use]
    pub const fn block_bytes(&self) -> usize {
        self.block_bytes
    }

    /// The format's name for error text, `"unnamed"` when the format has none.
    #[must_use]
    pub const fn format_name(&self) -> &'static str {
        self.format
    }

    /// Whether this format has an encode instantiation.
    #[must_use]
    pub const fn can_encode(&self) -> bool {
        !matches!(
            self.route,
            Route::Scalar { encode: None, .. } | Route::Block { encode: None, .. } | Route::Wide
        )
    }

    /// Packed bytes for `elements` values, `None` when `elements` is not whole blocks. A scalar
    /// multiplies by its element width only; the block divide runs for blocks alone.
    #[must_use]
    #[inline]
    pub fn packed_len(&self, elements: usize) -> Option<usize> {
        if self.elements == 1 {
            return Some(elements * self.block_bytes);
        }
        if !elements.is_multiple_of(self.elements) {
            return None;
        }
        Some(elements / self.elements * self.block_bytes)
    }

    /// Encodes `values` into the front of `out`, little-endian, and returns the packed byte count.
    /// The packed range comes from `values`, so a caller holding a byte window over a whole
    /// allocation sizes nothing itself and the codec sizes and checks once; bytes past the range
    /// are untouched. An exact-size `out` is the window that ends at the range.
    ///
    /// # Errors
    /// [`NumericError::UnsupportedEncode`] for a layout with no encode instantiation,
    /// [`NumericError::InputNotElementMultiple`] when `values` is not whole blocks,
    /// [`NumericError::OutputSizeMismatch`] when `out` is shorter than the packed byte count; `out`
    /// is unwritten in each case.
    #[must_use = "an error leaves the output unwritten"]
    #[inline(always)]
    pub fn encode(&self, values: &[f32], out: &mut [u8]) -> Result<usize, NumericError> {
        // a scalar route's width is at most four bytes, so the product of a slice length and the
        // width cannot wrap
        match &self.route {
            Route::Scalar {
                encode: Some(run), ..
            } => {
                let Some(bytes) = self.packed_len(values.len()) else {
                    return Err(self.encode_fault(values.len(), out.len()));
                };
                let Some(window) = out.get_mut(..bytes) else {
                    return Err(self.encode_fault(values.len(), out.len()));
                };
                run(values, window);
                Ok(bytes)
            }
            Route::Block {
                encode: Some(run), ..
            } => self.encode_block(*run, values, out),
            Route::Ruled { run, rule, .. } => self.encode_ruled(*run, rule, values, out),
            Route::Identity => {
                let bytes = values.len() * element_bytes(&SOURCE_LAYOUT);
                let Some(window) = out.get_mut(..bytes) else {
                    return Err(self.encode_fault(values.len(), out.len()));
                };
                encode_body(SOURCE_LAYOUT, values, window);
                Ok(bytes)
            }
            Route::Layout(layout) => self.encode_layout(layout, values, out),
            Route::Coded {
                layout,
                rule,
                reach,
                ..
            } => self.encode_coded(layout, rule, *reach, values, out),
            Route::Scalar { encode: None, .. } | Route::Block { encode: None, .. } => {
                Err(self.unsupported_encode())
            }
            Route::Wide => Err(self.wide_only()),
        }
    }

    /// Encodes `codes`, values of the exponent layout `source` of up to 64 bits, into the front of
    /// `out` in this codec's layout, little-endian, rounding each once to nearest even with the
    /// layout's own overflow policy, and returns the packed byte count. The same codec as
    /// [`Self::encode`] and the same window contract, with the value a `u64` code instead of an `f32`:
    /// it is how a value wider than binary32 reaches a layout without passing through it.
    ///
    /// # Errors
    /// [`NumericError::UnsupportedEncode`] when this codec is not a scalar layout, when the pair is
    /// refused by [`crate::float_layout_codec::narrow_supported`], or when the layout is not a whole
    /// number of bytes wide; [`NumericError::OutputSizeMismatch`] when `out` is too short.
    #[must_use = "an error leaves the output unwritten"]
    pub fn encode_wide(
        &self,
        codes: &[u64],
        source: &FloatLayout,
        out: &mut [u8],
    ) -> Result<usize, NumericError> {
        let target = self.wide_target(source)?;
        let width = self.block_bytes;
        let bytes = codes.len() * width;
        let found = out.len();
        let window = out
            .get_mut(..bytes)
            .ok_or(NumericError::OutputSizeMismatch {
                found,
                expected: bytes,
            })?;
        for (code, chunk) in codes.iter().zip(window.chunks_exact_mut(width)) {
            let narrowed = narrow_code(
                *code,
                source,
                target,
                Rounding::NearestTiesEven,
                Overflow::Format,
            );
            chunk.copy_from_slice(&narrowed.to_le_bytes()[..width]);
        }
        Ok(bytes)
    }

    fn wide_target(&self, source: &FloatLayout) -> Result<FloatLayout, NumericError> {
        let target = self.layout.ok_or(NumericError::UnsupportedEncode {
            format: self.format,
            reason: "wide codes encode into a scalar layout, not a block",
        })?;
        narrow_supported(source, &target)?;
        if is_dense(&target) {
            return Err(NumericError::UnsupportedEncode {
                format: self.format,
                reason: "a wide code is stored in a whole number of bytes",
            });
        }
        Ok(target)
    }

    #[cold]
    #[inline(never)]
    fn wide_only(&self) -> NumericError {
        NumericError::UnsupportedEncode {
            format: self.format,
            reason: "layout is wider than the value route; encode_wide takes its codes",
        }
    }

    #[inline(never)]
    fn encode_coded(
        &self,
        layout: &BlockLayout,
        rule: &EncodeRule,
        reach: f32,
        values: &[f32],
        out: &mut [u8],
    ) -> Result<usize, NumericError> {
        let Some(bytes) = self.packed_len(values.len()) else {
            return Err(self.encode_fault(values.len(), out.len()));
        };
        let Some(window) = out.get_mut(..bytes) else {
            return Err(self.encode_fault(values.len(), out.len()));
        };
        encode_rule_blocks(layout, rule, reach, values, window);
        Ok(bytes)
    }

    #[inline(never)]
    fn decode_coded(
        &self,
        layout: &BlockLayout,
        data: &[u8],
        out: &mut [MaybeUninit<f32>],
    ) -> Result<usize, NumericError> {
        let Some(bytes) = self.packed_len(out.len()) else {
            return Err(self.decode_fault(data.len(), out.len()));
        };
        let Some(window) = data.get(..bytes) else {
            return Err(self.decode_fault(data.len(), out.len()));
        };
        let format = NumericFormat::Block(*layout);
        let mut staged = [0.0f32; MAX_CODED_ELEMENTS as usize];
        let elements = self.elements;
        for (block, slots) in window
            .chunks_exact(self.block_bytes)
            .zip(out.chunks_exact_mut(elements))
        {
            decode_blocks(&format, block, &mut staged[..elements])?;
            for (slot, value) in slots.iter_mut().zip(&staged) {
                slot.write(*value);
            }
        }
        Ok(bytes)
    }

    // the instantiation sizes and checks the window against literals, so no divide runs here; the fault
    // is built on the cold path from the lengths this call saw
    #[inline(always)]
    fn encode_ruled(
        &self,
        run: BlockRuledEncodeFn,
        rule: &EncodeRule,
        values: &[f32],
        out: &mut [u8],
    ) -> Result<usize, NumericError> {
        let window_len = out.len();
        run(rule, values, out).ok_or_else(|| self.encode_fault(values.len(), window_len))
    }

    #[inline(always)]
    fn encode_block(
        &self,
        run: BlockEncodeFn,
        values: &[f32],
        out: &mut [u8],
    ) -> Result<usize, NumericError> {
        let window_len = out.len();
        run(values, out).ok_or_else(|| self.encode_fault(values.len(), window_len))
    }

    #[inline(always)]
    fn decode_block(
        &self,
        run: BlockDecodeFn,
        data: &[u8],
        out: &mut [MaybeUninit<f32>],
    ) -> Result<usize, NumericError> {
        run(data, out).ok_or_else(|| self.decode_fault(data.len(), out.len()))
    }

    #[inline(never)]
    fn encode_layout(
        &self,
        layout: &FloatLayout,
        values: &[f32],
        out: &mut [u8],
    ) -> Result<usize, NumericError> {
        // a layout is a scalar of at most four bytes, so the product cannot wrap
        let Some(bytes) = self.packed_len(values.len()) else {
            return Err(self.encode_fault(values.len(), out.len()));
        };
        let Some(window) = out.get_mut(..bytes) else {
            return Err(self.encode_fault(values.len(), out.len()));
        };
        encode_body(*layout, values, window);
        Ok(bytes)
    }

    /// Decodes the packed range for `out.len()` elements from the front of `data` into the
    /// caller-owned, possibly uninitialised `out`, initialising every slot, and returns the byte
    /// count read. The range comes from `out`, so a caller holding a byte window over a whole
    /// allocation sizes nothing itself and the codec sizes and checks once; bytes past the range
    /// are unread. An exact-size `data` is the window that ends at the range.
    ///
    /// # Errors
    /// [`NumericError::InputNotElementMultiple`] when `out` is not whole blocks,
    /// [`NumericError::InputNotBlockMultiple`] or [`NumericError::OutputSizeMismatch`] when `data`
    /// is shorter than the packed byte count; nothing is written in either case.
    #[must_use = "an error leaves the output uninitialised"]
    #[inline(always)]
    pub fn decode(&self, data: &[u8], out: &mut [MaybeUninit<f32>]) -> Result<usize, NumericError> {
        match &self.route {
            Route::Scalar { decode, .. } => {
                let Some(bytes) = self.packed_len(out.len()) else {
                    return Err(self.decode_fault(data.len(), out.len()));
                };
                let Some(window) = data.get(..bytes) else {
                    return Err(self.decode_fault(data.len(), out.len()));
                };
                decode(window, out);
                Ok(bytes)
            }
            Route::Block { decode, .. } => self.decode_block(*decode, data, out),
            Route::Ruled { decode, .. } => self.decode_block(*decode, data, out),
            Route::Identity => {
                let bytes = out.len() * element_bytes(&SOURCE_LAYOUT);
                let Some(window) = data.get(..bytes) else {
                    return Err(self.decode_fault(data.len(), out.len()));
                };
                if out.len() <= IDENTITY_INLINE_ELEMENTS {
                    Self::decode_identity_copy(window, out);
                } else {
                    Self::decode_identity(window, out);
                }
                Ok(bytes)
            }
            Route::Layout(layout) => self.decode_layout_general(layout, data, out),
            Route::Coded {
                decode: Some(run), ..
            } => self.decode_block(*run, data, out),
            Route::Coded {
                layout,
                decode: None,
                ..
            } => self.decode_coded(layout, data, out),
            Route::Wide => Err(NumericError::NoDecoder {
                format: self.format,
            }),
        }
    }

    #[inline(never)]
    fn decode_layout_general(
        &self,
        layout: &FloatLayout,
        data: &[u8],
        out: &mut [MaybeUninit<f32>],
    ) -> Result<usize, NumericError> {
        // a layout is a scalar of at most four bytes, so the product cannot wrap
        let Some(bytes) = self.packed_len(out.len()) else {
            return Err(self.decode_fault(data.len(), out.len()));
        };
        let Some(window) = data.get(..bytes) else {
            return Err(self.decode_fault(data.len(), out.len()));
        };
        Self::decode_layout(layout, window, out);
        Ok(bytes)
    }

    #[inline(always)]
    fn decode_identity_copy(data: &[u8], out: &mut [MaybeUninit<f32>]) {
        decode_body(SOURCE_LAYOUT, data, out, |slot, value| {
            slot.write(value);
        });
    }

    // out of line so the copy loop keeps its noalias arguments and lowers to one memcpy; inlined, the
    // optimiser cannot prove the packed bytes and the slots are disjoint and emits a checked vector loop
    #[inline(never)]
    fn decode_identity(data: &[u8], out: &mut [MaybeUninit<f32>]) {
        Self::decode_identity_copy(data, out);
    }

    // out of line so the layout-as-data loop's register pressure stays out of the inlined named path
    #[inline(never)]
    fn decode_layout(layout: &FloatLayout, data: &[u8], out: &mut [MaybeUninit<f32>]) {
        decode_body(*layout, data, out, |slot, value| {
            slot.write(value);
        });
    }

    #[cold]
    #[inline(never)]
    fn unsupported_encode(&self) -> NumericError {
        NumericError::UnsupportedEncode {
            format: self.format,
            reason: "no compile-time encode for this layout's fit",
        }
    }

    #[cold]
    #[inline(never)]
    fn encode_fault(&self, values: usize, out: usize) -> NumericError {
        match self.packed_len(values) {
            Some(expected) => NumericError::OutputSizeMismatch {
                found: out,
                expected,
            },
            None => NumericError::InputNotElementMultiple {
                format: self.format,
                found: values,
                elements: self.elements,
            },
        }
    }

    #[cold]
    #[inline(never)]
    fn decode_fault(&self, data: usize, slots: usize) -> NumericError {
        if self.packed_len(slots).is_none() {
            return NumericError::InputNotElementMultiple {
                format: self.format,
                found: slots,
                elements: self.elements,
            };
        }
        if self.elements != 1 && !data.is_multiple_of(self.block_bytes) {
            return NumericError::InputNotBlockMultiple {
                format: self.format,
                found: data,
                block_bytes: self.block_bytes,
            };
        }
        NumericError::OutputSizeMismatch {
            found: slots,
            expected: data / self.block_bytes * self.elements,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::string::String;
    use std::vec::Vec;
    use std::{format, vec};

    use super::*;
    use crate::encode::encode_blocks;

    fn kv_values(count: usize) -> Vec<f32> {
        let mut state = 0x9e37_79b9_u32;
        (0..count)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                f32::from_bits(state ^ (state << 13))
            })
            .collect()
    }

    #[test]
    fn resolved_codec_matches_encode_blocks_bit_for_bit_for_every_named_scalar() {
        let values = kv_values(4100);
        for layout in [
            FloatLayout::BF32,
            FloatLayout::F16,
            FloatLayout::BF16,
            FloatLayout::E5M2_SATURATING,
            FloatLayout::E5M2,
            FloatLayout::E4M3FN,
            FloatLayout::E3M2,
            FloatLayout::E2M1,
        ] {
            let format = NumericFormat::Scalar(layout);
            let codec = FormatCodec::scalar(&layout).expect("a named layout resolves");
            let mut expected = vec![0u8; codec.packed_len(values.len()).expect("whole units")];
            let mut resolved = vec![0u8; expected.len()];

            encode_blocks(&format, &values, &mut expected).expect("encode_blocks encodes");
            codec.encode(&values, &mut resolved).expect("sizes match");

            assert_eq!(resolved, expected, "{layout:?}");
        }
    }

    #[test]
    fn resolved_decode_reads_only_the_range_its_slots_name_and_refuses_more_slots_than_data() {
        let values = kv_values(1000);
        let codec = FormatCodec::scalar(&FloatLayout::F16).expect("f16 resolves");
        let mut packed = vec![0u8; values.len() * 2];
        codec.encode(&values, &mut packed).expect("sizes match");
        let mut fewer = vec![MaybeUninit::uninit(); 999];
        let mut more = vec![MaybeUninit::uninit(); 1001];

        let read = codec.decode(&packed, &mut fewer);
        let refused = codec.decode(&packed, &mut more);

        assert_eq!(read, Ok(1998));
        assert_eq!(
            refused,
            Err(NumericError::OutputSizeMismatch {
                found: 1001,
                expected: 1000
            })
        );
    }

    #[test]
    fn a_layout_with_no_name_resolves_to_the_same_bytes_as_its_named_spelling() {
        let values = kv_values(4100);
        let unnamed = FloatLayout {
            bias_override: Some(FloatLayout::F16.bias()),
            ..FloatLayout::F16
        };
        let named = FormatCodec::scalar(&FloatLayout::F16).expect("f16 resolves");
        let respelled =
            FormatCodec::scalar(&unnamed).expect("an unnamed supported layout resolves");
        let mut from_named = vec![0u8; values.len() * 2];
        let mut from_respelled = vec![0u8; values.len() * 2];

        named.encode(&values, &mut from_named).expect("sizes match");
        respelled
            .encode(&values, &mut from_respelled)
            .expect("sizes match");

        assert_eq!(from_respelled, from_named);
        assert_eq!(respelled.format_name(), UNNAMED);
    }

    #[test]
    fn every_named_scalar_layout_that_resolves_gets_the_compile_time_instantiation() {
        let mut resolved = Vec::new();
        for (layout, name) in crate::float_layout::NAMED_LAYOUTS {
            if let Some(codec) = FormatCodec::scalar(&layout) {
                assert!(
                    matches!(codec.route, Route::Scalar { .. } | Route::Identity),
                    "{name} must take a compile-time route"
                );
                resolved.push(name);
            }
        }

        assert!(resolved.len() >= 8, "the scan reached only {resolved:?}");
        assert!(resolved.contains(&"bfloat16") && resolved.contains(&"float8_e4m3fn"));
    }

    #[test]
    fn a_layout_that_is_the_source_layout_encodes_as_a_byte_copy_and_keeps_a_signalling_nan_payload()
     {
        let codec = FormatCodec::scalar(&SOURCE_LAYOUT).expect("the source layout resolves");
        let signalling = f32::from_bits(0x7fa0_1234);
        let mut packed = [0u8; 8];

        codec
            .encode(&[1.5, signalling], &mut packed)
            .expect("sizes match");

        assert!(matches!(codec.route, Route::Identity));
        assert_eq!(packed[..4], 1.5_f32.to_le_bytes());
        assert_eq!(packed[4..], 0x7fa0_1234_u32.to_le_bytes());
    }

    fn route_codecs() -> Vec<(&'static str, FormatCodec)> {
        let respelled = FloatLayout {
            bias_override: Some(FloatLayout::F16.bias()),
            ..FloatLayout::F16
        };
        vec![
            (
                "identity",
                FormatCodec::scalar(&SOURCE_LAYOUT).expect("the source layout resolves"),
            ),
            (
                "named scalar",
                FormatCodec::scalar(&FloatLayout::BF16).expect("bf16 resolves"),
            ),
            (
                "layout as data",
                FormatCodec::scalar(&respelled).expect("a respelled f16 resolves"),
            ),
            (
                "block",
                FormatCodec::block(&BlockLayout::Q4_0).expect("q4_0 resolves"),
            ),
        ]
    }

    #[test]
    fn a_longer_window_gets_the_packed_range_and_the_count_and_keeps_its_tail() {
        let values = kv_values(256);
        for (route, codec) in route_codecs() {
            let packed_len = codec.packed_len(values.len()).expect("whole blocks");
            let mut exact = vec![0u8; packed_len];
            let mut window = vec![0xAB_u8; packed_len + 17];
            let exact_written = codec
                .encode(&values, &mut exact)
                .expect("the buffer is the packed range");

            let window_written = codec
                .encode(&values, &mut window)
                .expect("the window holds the packed range");

            assert_eq!(
                (exact_written, window_written),
                (packed_len, packed_len),
                "{route} encode count"
            );
            assert_eq!(window[..packed_len], exact, "{route} encode bytes");
            assert!(
                window[packed_len..].iter().all(|byte| *byte == 0xAB),
                "{route} encode tail"
            );
            let mut from_exact = vec![MaybeUninit::<f32>::uninit(); values.len()];
            let mut from_window = vec![MaybeUninit::<f32>::uninit(); values.len()];

            let exact_read = codec
                .decode(&exact, &mut from_exact)
                .expect("the buffer is the packed range");
            let window_read = codec
                .decode(&window, &mut from_window)
                .expect("the window holds the packed range");

            assert_eq!(
                (exact_read, window_read),
                (packed_len, packed_len),
                "{route} decode count"
            );
        }
    }

    #[test]
    fn a_window_shorter_than_the_packed_range_is_refused_and_written_nowhere() {
        let values = kv_values(256);
        for (route, codec) in route_codecs() {
            let packed_len = codec.packed_len(values.len()).expect("whole blocks");
            let mut window = vec![0xAB_u8; packed_len - 1];

            let encode_refused = codec.encode(&values, &mut window);
            let mut slots = vec![MaybeUninit::<f32>::uninit(); values.len()];
            let decode_refused = codec.decode(&window, &mut slots);

            assert!(
                matches!(encode_refused, Err(NumericError::OutputSizeMismatch { found, expected }) if found == packed_len - 1 && expected == packed_len),
                "{route} encode: {encode_refused:?}"
            );
            assert!(
                window.iter().all(|byte| *byte == 0xAB),
                "{route} wrote into a refused window"
            );
            assert!(
                decode_refused.is_err(),
                "{route} decode: {decode_refused:?}"
            );
        }
    }

    #[test]
    fn a_count_that_is_not_whole_blocks_is_refused_over_any_window() {
        let codec = FormatCodec::block(&BlockLayout::Q4_0).expect("q4_0 resolves");
        let values = kv_values(33);
        let mut window = vec![0u8; 1024];
        let mut slots = vec![MaybeUninit::<f32>::uninit(); 33];

        let encode_refused = codec.encode(&values, &mut window);
        let decode_refused = codec.decode(&window, &mut slots);

        assert!(matches!(
            encode_refused,
            Err(NumericError::InputNotElementMultiple {
                found: 33,
                elements: 32,
                ..
            })
        ));
        assert!(matches!(
            decode_refused,
            Err(NumericError::InputNotElementMultiple {
                found: 33,
                elements: 32,
                ..
            })
        ));
    }

    #[test]
    fn a_respelled_layout_takes_the_layout_as_data_route() {
        let respelled = FloatLayout {
            bias_override: Some(FloatLayout::F16.bias()),
            ..FloatLayout::F16
        };

        let codec = FormatCodec::scalar(&respelled).expect("a respelled f16 resolves");

        assert!(matches!(codec.route, Route::Layout(_)));
    }

    #[test]
    fn a_layout_the_slice_codec_cannot_execute_does_not_resolve() {
        assert!(FormatCodec::scalar(&FloatLayout::INT64).is_none());
    }

    #[test]
    fn a_scalar_is_a_block_of_one_element_and_a_block_format_packs_whole_blocks() {
        let scalar = FormatCodec::scalar(&FloatLayout::BF16).expect("bf16 resolves");
        let block = FormatCodec::for_format(&NumericFormat::Q4_0).expect("q4_0 resolves");

        assert_eq!((scalar.elements(), scalar.block_bytes()), (1, 2));
        assert_eq!(scalar.packed_len(7), Some(14));
        assert_eq!((block.elements(), block.block_bytes()), (32, 18));
        assert_eq!(block.packed_len(64), Some(36));
        assert_eq!(block.packed_len(33), None);
    }

    #[test]
    fn a_block_error_names_the_format_that_raised_it() {
        let codec = FormatCodec::for_format(&NumericFormat::Q4_0).expect("q4_0 resolves");
        let mut out = [0u8; 18];

        let refused = codec.encode(&kv_values(33), &mut out);

        assert_eq!(
            refused,
            Err(NumericError::InputNotElementMultiple {
                format: "q4_0",
                found: 33,
                elements: 32
            })
        );
        assert_eq!(codec.format_name(), "q4_0");
    }

    #[test]
    fn a_block_format_with_no_encode_names_itself_in_the_unsupported_encode_error() {
        let codec = FormatCodec::for_format(&NumericFormat::Block(BlockLayout::Q8_K))
            .expect("q8_k resolves");
        let mut out = [0u8; 292];

        let refused = codec.encode(&kv_values(256), &mut out);

        assert!(
            !codec.can_encode(),
            "q8_k fits by its own sum, so it resolves for decode only"
        );
        assert_eq!(
            refused,
            Err(NumericError::UnsupportedEncode {
                format: "q8_k",
                reason: "no compile-time encode for this layout's fit",
            })
        );
    }

    #[test]
    fn decoding_a_partial_block_names_the_format_that_raised_it() {
        let codec = FormatCodec::for_format(&NumericFormat::Q4_0).expect("q4_0 resolves");
        let mut slots = [MaybeUninit::<f32>::uninit(); 32];

        let refused = codec.decode(&[0u8; 17], &mut slots);

        assert_eq!(
            refused,
            Err(NumericError::InputNotBlockMultiple {
                format: "q4_0",
                found: 17,
                block_bytes: 18
            })
        );
    }

    const FORMAT_NAMES: [&str; 4] = ["Float32", "Float16", "BFloat16", "BFloat8"];

    include!("../tests/support/production_text.rs");

    fn identifiers_after<'text>(text: &'text str, prefix: &str) -> Vec<&'text str> {
        text.match_indices(prefix)
            .map(|(offset, _)| {
                let tail = &text[offset + prefix.len()..];
                let end = tail
                    .find(|character: char| !character.is_alphanumeric() && character != '_')
                    .unwrap_or(tail.len());
                &tail[..end]
            })
            .collect()
    }

    fn format_name_tokens(text: &str) -> Vec<String> {
        ["NumericFormat::", "Codec::"]
            .into_iter()
            .flat_map(|prefix| {
                identifiers_after(text, prefix)
                    .into_iter()
                    .filter(|name| FORMAT_NAMES.contains(name))
                    .map(move |name| format!("{prefix}{name}"))
            })
            .collect()
    }

    fn layout_constants(text: &str) -> Vec<&str> {
        identifiers_after(text, "FloatLayout::")
            .into_iter()
            .filter(|name| name.starts_with(|first: char| first.is_ascii_uppercase()))
            .collect()
    }

    #[test]
    fn the_format_codec_and_the_layout_codec_name_no_format_and_one_source_layout() {
        let codec = production_of(include_str!("float_layout_codec.rs"));
        let bridge = production_of(include_str!("format_codec.rs"));

        assert_eq!(format_name_tokens(&codec), Vec::<String>::new());
        assert_eq!(format_name_tokens(&bridge), Vec::<String>::new());
        assert_eq!(
            layout_constants(&codec),
            ["BF32", "F16"],
            "the documented source layout, SOURCE_LAYOUT, and the one the cpu converts natively, NATIVE_HALF_LAYOUT"
        );
        assert_eq!(layout_constants(&bridge), Vec::<&str>::new());
    }

    #[test]
    fn the_scan_sees_a_format_name_when_one_is_present() {
        let planted = "fn f(format: &Codec) -> bool { *format == Codec::BFloat16 || NumericFormat::Float32 == *format }";

        assert_eq!(
            format_name_tokens(planted),
            ["NumericFormat::Float32", "Codec::BFloat16"]
        );
        assert_eq!(
            layout_constants("FloatLayout::E5M2 FloatLayout::from_name"),
            ["E5M2"]
        );
    }

    #[test]
    fn a_wrong_sized_output_is_an_error_not_a_partial_write() {
        let codec = FormatCodec::scalar(&FloatLayout::BF16).expect("bf16 resolves");
        let mut out = [0u8; 3];

        assert!(codec.encode(&[1.0, 2.0], &mut out).is_err());
        assert_eq!(out, [0, 0, 0]);
    }
}
