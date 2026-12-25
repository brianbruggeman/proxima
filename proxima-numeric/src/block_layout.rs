//! A block layout describes how a run of stored numbers is packed: how many elements share one
//! scale (and optional min), where each bit plane of an element's code lives, how sub-blocks of
//! the block carry their own scale and min, and how a code becomes a value,
//! `(multiplier * code - bias) * scale * sub_scale + min_multiplier * (min * sub_min)`.
//!
//! Teaching pointer: [`FloatLayout`] is the data of one stored number; this is the data of a
//! block of them, and it is the payload of [`crate::NumericFormat::Block`]. One walker
//! ([`crate::decode`]) reads it, so a new block format is a constant here plus its parity
//! fixture, not a decoder. Where the bits of a code live is an affine map from the element
//! index: the index is split into mixed-radix digits and each digit moves the bit address by a
//! stride, which expresses contiguous runs, nibble-split pairs, and the interleaved lanes of the
//! K formats with one rule.

use crate::encode_rule::{FitError, FitWeighting, RangeFit};
use crate::error::NumericError;
use crate::float_layout::{FloatLayout, NanPolicy, SignEncoding, Specials};
use crate::format::{LevelFormat, LevelTable};

/// One digit of an element index: `radix` values, each moving the bit address by `stride_bits`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct Digit {
    pub radix: u16,
    pub stride_bits: u16,
}

/// The most digits a plane's address map uses (Q3_K needs four).
pub const MAX_DIGITS: usize = 4;

/// Maximum disjoint element ranges needed by current packed block layouts.
pub const MAX_CODE_REGIONS: usize = 3;

/// One bit plane of a code: `bits` wide, at the bit address
/// `base_bits + sum(digit_value * stride_bits)`, with the index split least significant digit
/// first. Unused digits have radix 1.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct Plane {
    pub bits: u8,
    pub base_bits: u32,
    pub digits: [Digit; MAX_DIGITS],
}

impl Plane {
    /// The bit address of the plane's value for element `index`.
    #[must_use]
    #[inline(always)]
    pub const fn address(&self, index: usize) -> usize {
        let mut remaining = index;
        let mut address = self.base_bits as usize;
        let mut position = 0;
        while position < MAX_DIGITS {
            let digit = self.digits[position];
            let radix = digit.radix as usize;
            address += (remaining % radix) * digit.stride_bits as usize;
            remaining /= radix;
            position += 1;
        }
        address
    }
}

/// A code assembled from one or two planes (the second holds the bits above the first).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct Coded {
    /// Layout of the assembled code: unsigned for offset-binary codes, `TwosComplement` for i8.
    pub code: FloatLayout,
    pub low: Plane,
    pub high: Option<Plane>,
    /// Subtracted from the multiplied code.
    pub bias: i16,
    /// Zero uses the low/high bit planes directly; a value above one extracts a mixed-radix
    /// digit from each region's packed word before applying the shared code layout.
    pub packed_radix: u8,
    /// Source maps for code ranges whose packed word stores multiple radix digits.
    pub regions: [CodeRegion; MAX_CODE_REGIONS],
    /// Number of active source maps in `regions`.
    pub region_count: u8,
}

/// A logical element range that reads one packed word and selects one mixed-radix digit from it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct CodeRegion {
    pub start: u16,
    pub elements: u16,
    pub source: Plane,
    pub digit_axis: u8,
}

/// A scale or min stored once per block: its layout and byte offset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct Field {
    pub layout: FloatLayout,
    pub byte_offset: u16,
    /// A field whose bits are not contiguous: the stored number is `layout.width() / pieces.bits`
    /// pieces, piece `j` (low bits first) read at `pieces.address(j)`, and `byte_offset` is 0 and
    /// unused. IQ1_M's f16 super-scale is four nibbles, each the top nibble of one of four
    /// 16-bit sub-block scale words (`ggml-quants.c:2703`). `None` for every field that
    /// sits whole at `byte_offset`.
    pub pieces: Option<Plane>,
}

impl Field {
    /// A scale that occupies no byte and multiplies by one: the field a block carries when its
    /// codes are already its values (bool). [`crate::decode`] reads a zero-width field as 1.0, so
    /// every reader of `scale.layout.width()` sees zero bytes and none needs a special case.
    pub const UNIT: Self = Self {
        layout: FloatLayout {
            exponent_bits: 0,
            mantissa_bits: 0,
            specials: Specials::None,
            bias_override: None,
            sign: SignEncoding::Absent,
            nan: NanPolicy::IEEE,
        },
        byte_offset: 0,
        pieces: None,
    };
}

/// Sub-blocks of the block, each with its own scale code and optionally a min code, indexed by
/// `element / (elements / count)` and addressed by the planes of the codes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct SubBlocks {
    pub count: u16,
    /// Multiplies the sub-block scale code before its bias: 2 for IQ3_S, whose sub-block scale is
    /// `2 * code + 1` (`bias = -1`); 1 for every format whose scale is the code less its bias.
    pub scale_multiplier: i16,
    /// How the encoder fits each sub-block's scale and min: the quantizer's definition, which no
    /// layout field implies. `None` for a layout whose sub-block fit is not described.
    #[serde(default)]
    pub search: Option<SubSearch>,
    pub scale: Coded,
    pub min: Option<Coded>,
}

/// The search a sub-block is fitted with, as integer data so a layout stays `Eq + Hash`: ggml's
/// `make_qkx2_quants` parameters (ggml-quants.c:808-887) in tenths. [`SubSearch::range_fit`] is the
/// [`RangeFit`] that [`crate::range_fit::fit_range`] runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct SubSearch {
    pub kind: SubFit,
    /// `rmin` in tenths: `-10` is `-1.0`.
    pub rmin_tenths: i16,
    /// `rdelta` in tenths: `1` is `0.1`.
    pub rdelta_tenths: i16,
    pub nstep: u32,
    pub error: FitError,
    pub weighting: FitWeighting,
}

/// Which of ggml's sub-block fits a [`SubSearch`] parameterizes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum SubFit {
    /// `make_qkx2_quants`: a scale and a min per sub-block (`rmin`, `rdelta`, `nstep`, error,
    /// weighting apply).
    MinMax,
    /// `make_qx_quants` with `x*x` weights (Q6_K): signed codes `-nmax..nmax-1` under one scale,
    /// the peak-mapped scale refined over `iscale = -(nmax + rdelta*is)/max` for `is` in
    /// `-nstep..=nstep` (`is != 0`). Only `rdelta_tenths` and `nstep` apply.
    SymmetricScan,
    /// `make_q3_quants` with `do_rmse` (Q3_K): signed codes under one scale, refined by up to
    /// `nstep` passes of single-code swaps weighted by `x*x`. Only `nstep` applies.
    SymmetricRefine,
}

impl SubSearch {
    /// `make_qx_quants(16, 32, ..., rmse_type 1)` from `quantize_row_q6_K_ref` (ggml-quants.c:1869):
    /// `0.1` steps over `is` in `-9..=9`.
    pub const Q6_K: Self = Self {
        kind: SubFit::SymmetricScan,
        rmin_tenths: 0,
        rdelta_tenths: 1,
        nstep: 9,
        error: FitError::Squared,
        weighting: FitWeighting::Uniform,
    };

    /// `make_q3_quants(16, 4, ..., do_rmse)` from `quantize_row_q3_K_ref` (ggml-quants.c:1229):
    /// five refinement passes.
    pub const Q3_K: Self = Self {
        kind: SubFit::SymmetricRefine,
        rmin_tenths: 0,
        rdelta_tenths: 0,
        nstep: 5,
        error: FitError::Squared,
        weighting: FitWeighting::Uniform,
    };

    /// `quantize_row_q4_K_ref` (ggml-quants.c:1486): `rmin -1`, `rdelta 0.1`, `nstep 20`, squared
    /// error, `av_x + |x|` weights.
    pub const Q4_K: Self = Self {
        kind: SubFit::MinMax,
        rmin_tenths: -10,
        rdelta_tenths: 1,
        nstep: 20,
        error: FitError::Squared,
        weighting: FitWeighting::MeanPlusAbs,
    };

    /// `quantize_row_q5_K_ref` (ggml-quants.c:1654-1718, call at 1670): `rmin -0.5`, `rdelta 0.1`,
    /// `nstep 15`, squared error, `av_x + |x|` weights.
    pub const Q5_K: Self = Self {
        kind: SubFit::MinMax,
        rmin_tenths: -5,
        rdelta_tenths: 1,
        nstep: 15,
        error: FitError::Squared,
        weighting: FitWeighting::MeanPlusAbs,
    };

    /// `quantize_row_q2_K_ref` (ggml-quants.c:900-968, call at 914): `rmin -0.5`, `rdelta 0.1`,
    /// `nstep 15`, absolute error (`use_mad`), `|x|` weights.
    pub const Q2_K: Self = Self {
        kind: SubFit::MinMax,
        rmin_tenths: -5,
        rdelta_tenths: 1,
        nstep: 15,
        error: FitError::Absolute,
        weighting: FitWeighting::Abs,
    };

    /// The search as the fit that runs it; a tenth is the correctly rounded `f32` of the decimal.
    #[must_use]
    pub const fn range_fit(&self) -> RangeFit {
        RangeFit {
            rmin: self.rmin_tenths as f32 / 10.0,
            rdelta: self.rdelta_tenths as f32 / 10.0,
            nstep: self.nstep,
            error: self.error,
            weighting: self.weighting,
        }
    }
}

/// A block that holds `count` runs of codes, each with its own copy of the scale field (and of
/// whatever the layout stores beside it) `stride_bytes` after the previous run's.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct ScaleRuns {
    pub count: u16,
    pub stride_bytes: u16,
}

/// The packing of one block of `elements` codes under a shared scale.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct BlockLayout {
    /// Elements per block; 32 for Q4_0, 256 for the K formats.
    pub elements: u16,
    /// Bytes per block; 18 for Q4_0, 144 for Q4_K.
    pub block_bytes: u16,
    /// The element code; its `bias` is the offset-binary bias (8 for Q4_0, 32 for Q6_K).
    pub element: Coded,
    /// Multiplies the code before the bias: 2 for Q1_0, whose value is `(2 * code - 1) * scale`.
    pub multiplier: i16,
    pub scale: Field,
    pub min: Option<Field>,
    /// Applied to the min term: 1 where the min is added (Q4_1), -1 where it is subtracted (Q4_K).
    pub min_multiplier: i8,
    pub sub: Option<SubBlocks>,
    /// Independent scale fields, one per run of `elements / count` codes, for a block that packs
    /// several runs behind aligned headers; excludes `sub` and `min`.
    pub scale_runs: Option<ScaleRuns>,
}

const F16_SCALE: Field = field_at(FloatLayout::F16, 0);

const fn field_at(layout: FloatLayout, byte_offset: u16) -> Field {
    Field {
        layout,
        byte_offset,
        pieces: None,
    }
}

const NO_DIGIT: Digit = Digit {
    radix: 1,
    stride_bits: 0,
};

const EMPTY_PLANE: Plane = plane(1, 0, [NO_DIGIT; MAX_DIGITS]);
const EMPTY_CODE_REGION: CodeRegion = CodeRegion {
    start: 0,
    elements: 0,
    source: EMPTY_PLANE,
    digit_axis: 0,
};

const fn digit(radix: u16, stride_bits: u16) -> Digit {
    Digit { radix, stride_bits }
}

const fn plane(bits: u8, base_bits: u32, digits: [Digit; MAX_DIGITS]) -> Plane {
    Plane {
        bits,
        base_bits,
        digits,
    }
}

const fn coded(code: FloatLayout, low: Plane, high: Option<Plane>, bias: i16) -> Coded {
    Coded {
        code,
        low,
        high,
        bias,
        packed_radix: 0,
        regions: [EMPTY_CODE_REGION; MAX_CODE_REGIONS],
        region_count: 0,
    }
}

const fn radix_coded(
    code: FloatLayout,
    radix: u8,
    regions: [CodeRegion; MAX_CODE_REGIONS],
    region_count: u8,
    bias: i16,
) -> Coded {
    Coded {
        code,
        low: EMPTY_PLANE,
        high: None,
        bias,
        packed_radix: radix,
        regions,
        region_count,
    }
}

const fn code_region(start: u16, elements: u16, source: Plane, digit_axis: u8) -> CodeRegion {
    CodeRegion {
        start,
        elements,
        source,
        digit_axis,
    }
}

const fn nibbles(base_bits: u32, span: u16) -> Plane {
    plane(
        4,
        base_bits,
        [digit(span, 8), digit(2, 4), NO_DIGIT, NO_DIGIT],
    )
}

const fn run(bits: u8, base_bits: u32, elements: u16) -> Plane {
    plane(
        bits,
        base_bits,
        [digit(elements, bits as u16), NO_DIGIT, NO_DIGIT, NO_DIGIT],
    )
}

const fn linear(
    elements: u16,
    block_bytes: u16,
    element: Coded,
    multiplier: i16,
    min: Option<Field>,
) -> BlockLayout {
    BlockLayout {
        elements,
        block_bytes,
        element,
        multiplier,
        scale: F16_SCALE,
        min,
        min_multiplier: 1,
        scale_runs: None,
        sub: None,
    }
}

const QK_QS_PAIR_LANES: [Digit; MAX_DIGITS] = [digit(32, 8), digit(2, 4), digit(4, 256), NO_DIGIT];

const K4_SCALE_BASE: u32 = 32;

const fn k4_sub_blocks(search: Option<SubSearch>) -> SubBlocks {
    let scale = coded(
        FloatLayout::UINT6,
        plane(
            4,
            K4_SCALE_BASE,
            [digit(4, 8), digit(2, 64), NO_DIGIT, NO_DIGIT],
        ),
        Some(plane(
            2,
            K4_SCALE_BASE + 4,
            [digit(4, 8), digit(2, 2), NO_DIGIT, NO_DIGIT],
        )),
        0,
    );
    let min = coded(
        FloatLayout::UINT6,
        plane(
            4,
            K4_SCALE_BASE + 32,
            [digit(4, 8), digit(2, 36), NO_DIGIT, NO_DIGIT],
        ),
        Some(plane(
            2,
            K4_SCALE_BASE + 36,
            [digit(4, 8), digit(2, 2), NO_DIGIT, NO_DIGIT],
        )),
        0,
    );
    SubBlocks {
        count: 8,
        scale_multiplier: 1,
        search,
        scale,
        min: Some(min),
    }
}

impl BlockLayout {
    pub const Q4_0: Self = linear(
        32,
        18,
        coded(FloatLayout::UINT4, nibbles(16, 16), None, 8),
        1,
        None,
    );
    pub const Q4_1: Self = linear(
        32,
        20,
        coded(FloatLayout::UINT4, nibbles(32, 16), None, 0),
        1,
        Some(field_at(FloatLayout::F16, 2)),
    );
    pub const Q5_0: Self = linear(
        32,
        22,
        coded(
            FloatLayout::UINT5,
            nibbles(48, 16),
            Some(run(1, 16, 32)),
            16,
        ),
        1,
        None,
    );
    pub const Q5_1: Self = linear(
        32,
        24,
        coded(FloatLayout::UINT5, nibbles(64, 16), Some(run(1, 32, 32)), 0),
        1,
        Some(field_at(FloatLayout::F16, 2)),
    );
    pub const Q8_0: Self = linear(
        32,
        34,
        coded(FloatLayout::INT8, run(8, 16, 32), None, 0),
        1,
        None,
    );
    pub const Q8_1: Self = linear(
        32,
        36,
        coded(FloatLayout::INT8, run(8, 32, 32), None, 0),
        1,
        None,
    );
    /// One byte per element holding the code 0 or 1, no scale: bool as a two-level ladder.
    pub const BOOL: Self = Self {
        scale: Field::UNIT,
        ..linear(
            1,
            1,
            coded(FloatLayout::UINT1, run(1, 0, 1), None, 0),
            1,
            None,
        )
    };
    pub const Q1_0: Self = linear(
        128,
        18,
        coded(FloatLayout::UINT1, run(1, 16, 128), None, 1),
        2,
        None,
    );
    pub const Q2_0: Self = linear(
        64,
        18,
        coded(FloatLayout::UINT2, run(2, 16, 64), None, 1),
        1,
        None,
    );
    const fn two_bit_run(elements: u16) -> Self {
        let mut layout = Self::Q2_0;
        let plane = layout.element.low;
        let bits = plane.base_bits + elements as u32 * plane.bits as u32;
        layout.elements = elements;
        layout.block_bytes = bits.div_ceil(u8::BITS) as u16;
        layout.element.low = run(plane.bits, plane.base_bits, elements);
        layout
    }
    /// A short two-bit run for a 32-element plane with an independent scale.
    pub const SHORT_TWO_BIT: Self = Self::two_bit_run(32);
    pub const PQ2_0: Self = Self::two_bit_run(128);
    pub const TQ2_0: Self = Self {
        elements: 256,
        block_bytes: 66,
        element: coded(
            FloatLayout::UINT2,
            plane(2, 0, [digit(32, 8), digit(4, 2), digit(2, 256), NO_DIGIT]),
            None,
            1,
        ),
        multiplier: 1,
        scale: field_at(FloatLayout::F16, 64),
        min: None,
        min_multiplier: 1,
        scale_runs: None,
        sub: None,
    };
    pub const TQ1_0: Self = Self {
        elements: 256,
        block_bytes: 54,
        element: radix_coded(
            FloatLayout::UINT2,
            3,
            [
                code_region(
                    0,
                    160,
                    plane(8, 0, [digit(32, 8), digit(5, 0), NO_DIGIT, NO_DIGIT]),
                    1,
                ),
                code_region(
                    160,
                    80,
                    plane(8, 256, [digit(16, 8), digit(5, 0), NO_DIGIT, NO_DIGIT]),
                    1,
                ),
                code_region(
                    240,
                    16,
                    plane(8, 384, [digit(4, 8), digit(4, 0), NO_DIGIT, NO_DIGIT]),
                    1,
                ),
            ],
            3,
            1,
        ),
        multiplier: 1,
        scale: field_at(FloatLayout::F16, 52),
        min: None,
        min_multiplier: 1,
        scale_runs: None,
        sub: None,
    };

    pub const PTQ1_0: Self = Self {
        elements: 128,
        block_bytes: 28,
        element: radix_coded(
            FloatLayout::UINT2,
            3,
            [
                code_region(
                    0,
                    80,
                    plane(8, 0, [digit(16, 8), digit(5, 0), NO_DIGIT, NO_DIGIT]),
                    1,
                ),
                code_region(
                    80,
                    40,
                    plane(8, 128, [digit(8, 8), digit(5, 0), NO_DIGIT, NO_DIGIT]),
                    1,
                ),
                code_region(
                    120,
                    8,
                    plane(8, 192, [digit(2, 8), digit(4, 0), NO_DIGIT, NO_DIGIT]),
                    1,
                ),
            ],
            3,
            1,
        ),
        multiplier: 1,
        scale: field_at(FloatLayout::F16, 26),
        min: None,
        min_multiplier: 1,
        scale_runs: None,
        sub: None,
    };

    pub const Q2_K: Self = Self {
        elements: 256,
        block_bytes: 84,
        element: coded(
            FloatLayout::UINT2,
            plane(
                2,
                128,
                [digit(16, 8), digit(2, 128), digit(4, 2), digit(2, 256)],
            ),
            None,
            0,
        ),
        multiplier: 1,
        scale: field_at(FloatLayout::F16, 80),
        min: Some(field_at(FloatLayout::F16, 82)),
        min_multiplier: -1,
        scale_runs: None,
        sub: Some(SubBlocks {
            count: 16,
            scale_multiplier: 1,
            search: Some(SubSearch::Q2_K),
            scale: coded(
                FloatLayout::UINT4,
                plane(4, 0, [digit(16, 8), NO_DIGIT, NO_DIGIT, NO_DIGIT]),
                None,
                0,
            ),
            min: Some(coded(
                FloatLayout::UINT4,
                plane(4, 4, [digit(16, 8), NO_DIGIT, NO_DIGIT, NO_DIGIT]),
                None,
                0,
            )),
        }),
    };
    pub const Q3_K: Self = Self {
        elements: 256,
        block_bytes: 110,
        element: coded(
            FloatLayout::UINT3,
            plane(
                2,
                256,
                [digit(16, 8), digit(2, 128), digit(4, 2), digit(2, 256)],
            ),
            Some(plane(
                1,
                0,
                [digit(16, 8), digit(2, 128), digit(4, 1), digit(2, 4)],
            )),
            4,
        ),
        multiplier: 1,
        scale: field_at(FloatLayout::F16, 108),
        min: None,
        min_multiplier: 1,
        scale_runs: None,
        sub: Some(SubBlocks {
            count: 16,
            scale_multiplier: 1,
            search: Some(SubSearch::Q3_K),
            scale: coded(
                FloatLayout::UINT6,
                plane(4, 768,[digit(4, 8), digit(2, 32), digit(2, 4), NO_DIGIT]),
                Some(plane(
                    2,
                    832,
                    [digit(4, 8), digit(4, 2), NO_DIGIT, NO_DIGIT],
                )),
                32,
            ),
            min: None,
        }),
    };
    pub const Q4_K: Self = Self {
        elements: 256,
        block_bytes: 144,
        element: coded(FloatLayout::UINT4, plane(4, 128, QK_QS_PAIR_LANES), None, 0),
        multiplier: 1,
        scale: F16_SCALE,
        min: Some(field_at(FloatLayout::F16, 2)),
        min_multiplier: -1,
        scale_runs: None,
        sub: Some(k4_sub_blocks(Some(SubSearch::Q4_K))),
    };
    pub const Q5_K: Self = Self {
        elements: 256,
        block_bytes: 176,
        element: coded(
            FloatLayout::UINT5,
            plane(4, 384, QK_QS_PAIR_LANES),
            Some(plane(
                1,
                128,
                [digit(32, 8), digit(2, 1), digit(4, 2), NO_DIGIT],
            )),
            0,
        ),
        multiplier: 1,
        scale: F16_SCALE,
        min: Some(field_at(FloatLayout::F16, 2)),
        min_multiplier: -1,
        scale_runs: None,
        sub: Some(k4_sub_blocks(Some(SubSearch::Q5_K))),
    };
    pub const Q6_K: Self = Self {
        elements: 256,
        block_bytes: 210,
        element: coded(
            FloatLayout::UINT6,
            plane(
                4,
                0,
                [digit(32, 8), digit(2, 256), digit(2, 4), digit(2, 512)],
            ),
            Some(plane(
                2,
                1024,
                [digit(32, 8), digit(4, 2), digit(2, 256), NO_DIGIT],
            )),
            32,
        ),
        multiplier: 1,
        scale: field_at(FloatLayout::F16, 208),
        min: None,
        min_multiplier: 1,
        scale_runs: None,
        sub: Some(SubBlocks {
            count: 16,
            scale_multiplier: 1,
            search: Some(SubSearch::Q6_K),
            scale: coded(
                FloatLayout::INT8,
                plane(8, 1536, [digit(16, 8), NO_DIGIT, NO_DIGIT, NO_DIGIT]),
                None,
                0,
            ),
            min: None,
        }),
    };
    /// Four `Q8_1` runs behind one 16-byte header, so every run's 32 codes start on a 16-byte
    /// boundary: the activation layout of llama's `block_q8_1_mmq`.
    pub const Q8_1_GROUPED: Self = Self {
        elements: 128,
        block_bytes: 144,
        element: coded(
            FloatLayout::INT8,
            plane(8, 128, [digit(32, 8), digit(4, 256), NO_DIGIT, NO_DIGIT]),
            None,
            0,
        ),
        multiplier: 1,
        scale: F16_SCALE,
        min: None,
        min_multiplier: 1,
        sub: None,
        scale_runs: Some(ScaleRuns {
            count: 4,
            stride_bytes: 4,
        }),
    };
    pub const Q8_K: Self = Self {
        elements: 256,
        block_bytes: 292,
        element: coded(FloatLayout::INT8, run(8, 32, 256), None, 0),
        multiplier: 1,
        scale: field_at(FloatLayout::BF32, 0),
        min: None,
        min_multiplier: 1,
        scale_runs: None,
        sub: None,
    };
    /// iq4_nl: Q4_0's byte-identical nibble packing, 18 bytes per 32 elements. A nibble's value
    /// comes from the format's explicit level table, so the code carries no bias of its own.
    pub const IQ4_NL: Self = linear(
        32,
        18,
        coded(FloatLayout::UINT4, nibbles(16, 16), None, 0),
        1,
        None,
    );
    /// iq4_xs: `block_iq4_xs` (`ggml-common.h:454-459`, sizeof 136 by the `static_assert` at :460).
    /// `d` f16 at byte 0; `scales_h` (`uint16_t`, byte 2) holds the high two bits of each of eight
    /// sub-block scales, `scales_l[QK_K/64]` (byte 4) the low nibbles, two per byte; `qs[QK_K/2]`
    /// (byte 8) holds the codes, a 32-element sub-block's first 16 in the low nibbles of its 16
    /// bytes and its last 16 in the high nibbles. The sub-block scale is `ls - 32` with
    /// `ls = low | high << 4` (`ggml-quants.c:2753-2755`); a nibble's level is
    /// `KVALUES_IQ4_NL[nibble]`, so the code bias is 0.
    pub const IQ4_XS: Self = Self {
        elements: 256,
        block_bytes: 136,
        element: coded(
            FloatLayout::UINT4,
            plane(4, 64, [digit(16, 8), digit(2, 4), digit(8, 128), NO_DIGIT]),
            None,
            0,
        ),
        multiplier: 1,
        scale: F16_SCALE,
        min: None,
        min_multiplier: 1,
        scale_runs: None,
        sub: Some(SubBlocks {
            count: 8,
            scale_multiplier: 1,
            search: None,
            scale: coded(
                FloatLayout::UINT6,
                plane(4, 32, [digit(2, 4), digit(4, 8), NO_DIGIT, NO_DIGIT]),
                Some(plane(2, 16, [digit(8, 2), NO_DIGIT, NO_DIGIT, NO_DIGIT])),
                32,
            ),
            min: None,
        }),
    };
    /// iq3_s: `block_iq3_s` (`ggml-common.h:415-421`, sizeof 110 by the `static_assert` at :422).
    /// `d` f16 at byte 0; `qs[QK_K/4]` (byte 2) is the low byte of one grid index per four
    /// elements; `qh[QK_K/32]` (byte 66) is the ninth index bit, bit `i % 8` of byte `i / 8` for
    /// index `i`; `signs[QK_K/8]` (byte 74) is one sign bit per element, described by
    /// [`crate::LevelTable::SignedGrid`]; `scales[QK_K/64]` (byte 106) holds eight 4-bit sub-block
    /// scales, two per byte, worth `2 * nibble + 1` (`ggml-quants.c:2619-2620`).
    pub const IQ3_S: Self = Self {
        elements: 256,
        block_bytes: 110,
        element: coded(
            FloatLayout::UINT9,
            plane(8, 16, [digit(4, 0), digit(64, 8), NO_DIGIT, NO_DIGIT]),
            Some(plane(1, 528, [digit(4, 0), digit(64, 1), NO_DIGIT, NO_DIGIT])),
            0,
        ),
        multiplier: 1,
        scale: F16_SCALE,
        min: None,
        min_multiplier: 1,
        scale_runs: None,
        sub: Some(SubBlocks {
            count: 8,
            scale_multiplier: 2,
            search: None,
            scale: coded(
                FloatLayout::UINT4,
                plane(4, 848, [digit(2, 4), digit(4, 8), NO_DIGIT, NO_DIGIT]),
                None,
                -1,
            ),
            min: None,
        }),
    };
    /// The sign plane of [`Self::IQ3_S`]: one bit per element at byte 74.
    pub const IQ3_S_SIGNS: Plane = run(1, 592, 256);
    /// iq2_xxs: `block_iq2_xxs` (`ggml-common.h:381-384`, sizeof 66 by the `static_assert` at
    /// :385). `d` f16 at byte 0; `qs[QK_K/8]` (`uint16_t`, byte 2) is eight 8-byte records, one per
    /// 32 elements: four grid-index bytes, then a 32-bit word whose bits 0..27 are four 7-bit sign
    /// indices (7 bits per eight elements, see [`Self::IQ2_XXS_SIGN_INDEX`]) and whose bits 28..31
    /// are the record's 4-bit scale. The sub-block scale is `d * (0.5 + nibble) * 0.25`
    /// (`ggml-quants.c:2517`), i.e. `(2 * nibble + 1)` times `2^-3`: `scale_multiplier = 2`,
    /// `bias = -1`, and the `2^-3` is the level table's `unit_shift`.
    pub const IQ2_XXS: Self = Self {
        elements: 256,
        block_bytes: 66,
        element: coded(
            FloatLayout::UINT8,
            plane(8, 16, [digit(8, 0), digit(4, 8), digit(8, 64), NO_DIGIT]),
            None,
            0,
        ),
        multiplier: 1,
        scale: F16_SCALE,
        min: None,
        min_multiplier: 1,
        scale_runs: None,
        sub: Some(SubBlocks {
            count: 8,
            scale_multiplier: 2,
            search: None,
            scale: coded(
                FloatLayout::UINT4,
                plane(4, 76, [digit(8, 64), NO_DIGIT, NO_DIGIT, NO_DIGIT]),
                None,
                -1,
            ),
            min: None,
        }),
    };
    /// The sign-index plane of [`Self::IQ2_XXS`]: seven bits per eight elements, at bit `7 * l` of
    /// the record's second 32-bit word (`ggml-quants.c:2520`,
    /// `(aux32[1] >> 7*l) & 127`), indexing `ksigns_iq2xs`.
    pub const IQ2_XXS_SIGN_INDEX: Plane =
        plane(7, 48, [digit(8, 0), digit(4, 7), digit(8, 64), NO_DIGIT]);
    /// iq2_s: `block_iq2_s` (`ggml-common.h:396-401`, sizeof 82 by the `static_assert` at :402).
    /// `d` f16 at byte 0; `qs[QK_K/4]` (byte 2) is 32 grid-index low bytes followed by 32 sign
    /// bytes (`signs = qs + QK_K/8`, `ggml-quants.c:2570`, see [`Self::IQ2_S_SIGNS`]);
    /// `qh[QK_K/32]` (byte 66) carries two more index bits per eight elements, bits `2 * l` of
    /// `qh[ib32]` (`ggml-quants.c:2577`); `scales[QK_K/32]` (byte 74) holds sixteen 4-bit
    /// sub-block scales, low nibble first, each `d * (0.5 + nibble) * 0.25` over 16 elements
    /// (`ggml-quants.c:2573-2574`): `scale_multiplier = 2`, `bias = -1`, `unit_shift = 3`.
    pub const IQ2_S: Self = Self {
        elements: 256,
        block_bytes: 82,
        element: coded(
            FloatLayout::UINT10,
            plane(8, 16, [digit(8, 0), digit(32, 8), NO_DIGIT, NO_DIGIT]),
            Some(plane(2, 528, [digit(8, 0), digit(4, 2), digit(8, 8), NO_DIGIT])),
            0,
        ),
        multiplier: 1,
        scale: F16_SCALE,
        min: None,
        min_multiplier: 1,
        scale_runs: None,
        sub: Some(SubBlocks {
            count: 16,
            scale_multiplier: 2,
            search: None,
            scale: coded(
                FloatLayout::UINT4,
                plane(4, 592, [digit(16, 4), NO_DIGIT, NO_DIGIT, NO_DIGIT]),
                None,
                -1,
            ),
            min: None,
        }),
    };
    /// The sign plane of [`Self::IQ2_S`]: one bit per element, bit `i % 8` of byte `34 + i / 8`.
    pub const IQ2_S_SIGNS: Plane = run(1, 272, 256);
    /// iq2_xs: `block_iq2_xs` (`ggml-common.h:387-392`, sizeof 74 by the `static_assert` at :393).
    /// `d` f16 at byte 0; `qs[QK_K/8]` (`uint16_t`, byte 2) is one word per eight elements whose
    /// bits 0..8 are the grid index (`qs & 511`) and bits 9..15 the sign index
    /// ([`Self::IQ2_XS_SIGN_INDEX`], `qs >> 9`); `scales[QK_K/32]` (byte 66) holds sixteen 4-bit
    /// sub-block scales, low nibble first, each `d * (0.5 + nibble) * 0.25` over 16 elements
    /// (`ggml-quants.c:2544-2545`): `scale_multiplier = 2`, `bias = -1`, `unit_shift = 3`.
    pub const IQ2_XS: Self = Self {
        elements: 256,
        block_bytes: 74,
        element: coded(
            FloatLayout::UINT9,
            plane(8, 16, [digit(8, 0), digit(32, 16), NO_DIGIT, NO_DIGIT]),
            Some(plane(1, 24, [digit(8, 0), digit(32, 16), NO_DIGIT, NO_DIGIT])),
            0,
        ),
        multiplier: 1,
        scale: F16_SCALE,
        min: None,
        min_multiplier: 1,
        scale_runs: None,
        sub: Some(SubBlocks {
            count: 16,
            scale_multiplier: 2,
            search: None,
            scale: coded(
                FloatLayout::UINT4,
                plane(4, 528, [digit(16, 4), NO_DIGIT, NO_DIGIT, NO_DIGIT]),
                None,
                -1,
            ),
            min: None,
        }),
    };
    /// The sign-index plane of [`Self::IQ2_XS`]: seven bits per eight elements, bits 9..15 of the
    /// group's `qs` word (`ggml-quants.c:2548`, `qs >> 9`), indexing `ksigns_iq2xs`.
    pub const IQ2_XS_SIGN_INDEX: Plane =
        plane(7, 25, [digit(8, 0), digit(32, 16), NO_DIGIT, NO_DIGIT]);
    /// iq3_xxs: `block_iq3_xxs` (`ggml-common.h:405-410`, sizeof 98 by the `static_assert` at
    /// :411). `d` f16 at byte 0; `qs[3*QK_K/8]` (byte 2) is 64 grid-index bytes, one per four
    /// elements (`qs[2*l]` and `qs[2*l+1]` feed the two halves of an eight-element group,
    /// `ggml-quants.c:2606-2607`), then eight 32-bit words (byte 66), one per 32 elements: bits
    /// `7 * l` are four 7-bit sign indices ([`Self::IQ3_XXS_SIGN_INDEX`]) and bits 28..31 the
    /// 4-bit sub-block scale, worth `d * (0.5 + nibble) * 0.5` (`ggml-quants.c:2603`):
    /// `scale_multiplier = 2`, `bias = -1`, `unit_shift = 2`.
    pub const IQ3_XXS: Self = Self {
        elements: 256,
        block_bytes: 98,
        element: coded(
            FloatLayout::UINT8,
            plane(8, 16, [digit(4, 0), digit(64, 8), NO_DIGIT, NO_DIGIT]),
            None,
            0,
        ),
        multiplier: 1,
        scale: F16_SCALE,
        min: None,
        min_multiplier: 1,
        scale_runs: None,
        sub: Some(SubBlocks {
            count: 8,
            scale_multiplier: 2,
            search: None,
            scale: coded(
                FloatLayout::UINT4,
                plane(4, 556, [digit(8, 32), NO_DIGIT, NO_DIGIT, NO_DIGIT]),
                None,
                -1,
            ),
            min: None,
        }),
    };
    /// The sign-index plane of [`Self::IQ3_XXS`]: seven bits per eight elements, at bit `7 * l`
    /// of the sub-block's 32-bit word (`ggml-quants.c:2605`, `(aux32 >> 7*l) & 127`), indexing
    /// `ksigns_iq2xs`.
    pub const IQ3_XXS_SIGN_INDEX: Plane =
        plane(7, 528, [digit(8, 0), digit(4, 7), digit(8, 32), NO_DIGIT]);
    /// iq1_s: `block_iq1_s` (`ggml-common.h:425-429`, sizeof 50 by the `static_assert` at :430).
    /// `d` f16 at byte 0; `qs[QK_K/8]` (byte 2) is the low byte of one grid index per eight
    /// elements; `qh[QK_K/32]` (`uint16_t`, byte 34) is one word per 32 elements: bits `3 * l`
    /// (three each, `l` in 0..4) are the index's high bits, bits 12..14 the 3-bit sub-block scale
    /// (`d * (2 * s + 1)`, `ggml-quants.c:2677`), bit 15 the sign of the sub-block delta
    /// ([`Self::IQ1_S_DELTA`]).
    pub const IQ1_S: Self = Self {
        elements: 256,
        block_bytes: 50,
        element: coded(
            FloatLayout::UINT11,
            plane(8, 16, [digit(8, 0), digit(32, 8), NO_DIGIT, NO_DIGIT]),
            Some(plane(3, 272, [digit(8, 0), digit(4, 3), digit(8, 16), NO_DIGIT])),
            0,
        ),
        multiplier: 1,
        scale: F16_SCALE,
        min: None,
        min_multiplier: 1,
        scale_runs: None,
        sub: Some(SubBlocks {
            count: 8,
            scale_multiplier: 2,
            search: None,
            scale: coded(
                FloatLayout::UINT3,
                plane(3, 284, [digit(8, 16), NO_DIGIT, NO_DIGIT, NO_DIGIT]),
                None,
                -1,
            ),
            min: None,
        }),
    };
    /// The delta-sign plane of [`Self::IQ1_S`]: bit 15 of the sub-block's `qh` word, shared by its
    /// 32 elements; a set bit is `-IQ1S_DELTA` (`ggml-quants.c:2678`).
    pub const IQ1_S_DELTA: Plane = plane(1, 287, [digit(32, 0), digit(8, 16), NO_DIGIT, NO_DIGIT]);
    /// iq1_m: `block_iq1_m` (`ggml-common.h:433-437`, sizeof 56 by the `static_assert` at :438).
    /// There is no `d` field. `qs[QK_K/8]` (byte 0) is the low byte of one grid index per eight
    /// elements; `qh[QK_K/16]` (byte 32) is one nibble per eight elements: bits 0..2 the index's
    /// high three bits, bit 3 the delta sign ([`Self::IQ1_M_DELTA`]) (`ggml-quants.c:2713-2720`);
    /// `scales[QK_K/32]` (byte 48) is four `uint16_t` words of 3-bit sub-block scales, sixteen of
    /// them (one per 16 elements), `d * (2 * s + 1)` (`ggml-quants.c:2710-2711`), `s` at bit
    /// `6 * (ib % 2) + 3 * h` of word `ib / 2`. The f16 super-scale is scattered over the top
    /// nibbles of those four words (`ggml-quants.c:2703`), so `scale` is a
    /// [`Field::pieces`] field.
    pub const IQ1_M: Self = Self {
        elements: 256,
        block_bytes: 56,
        element: coded(
            FloatLayout::UINT11,
            plane(8, 0, [digit(8, 0), digit(32, 8), NO_DIGIT, NO_DIGIT]),
            Some(plane(3, 256, [digit(8, 0), digit(32, 4), NO_DIGIT, NO_DIGIT])),
            0,
        ),
        multiplier: 1,
        scale: Field {
            layout: FloatLayout::F16,
            byte_offset: 0,
            pieces: Some(plane(4, 396, [digit(4, 16), NO_DIGIT, NO_DIGIT, NO_DIGIT])),
        },
        min: None,
        min_multiplier: 1,
        scale_runs: None,
        sub: Some(SubBlocks {
            count: 16,
            scale_multiplier: 2,
            search: None,
            scale: coded(
                FloatLayout::UINT3,
                plane(3, 384, [digit(2, 3), digit(2, 6), digit(4, 16), NO_DIGIT]),
                None,
                -1,
            ),
            min: None,
        }),
    };
    /// The delta-sign plane of [`Self::IQ1_M`]: bit 3 of each `qh` nibble, one per eight elements.
    pub const IQ1_M_DELTA: Plane = plane(1, 259, [digit(8, 0), digit(32, 4), NO_DIGIT, NO_DIGIT]);
    /// fp6 e3m2: 32 six-bit E3M2 fields under one f16 scale at byte 0, 26 bytes per block. A
    /// six-bit field straddles byte boundaries, so a plane read spans the bytes it covers.
    pub const FP6_E3M2: Self = linear(
        32,
        26,
        coded(FloatLayout::E3M2, run(6, 16, 32), None, 0),
        1,
        None,
    );
    /// MXFP4: 32 E2M1 fields under one E8M0 block scale at byte 0, 17 bytes per block (OCP MX
    /// v1.0, section 5.3.3: one shared-exponent byte then 16 nibble bytes).
    pub const MXFP4: Self = Self {
        elements: 32,
        block_bytes: 17,
        element: coded(FloatLayout::E2M1, nibbles(8, 16), None, 0),
        multiplier: 1,
        scale: field_at(FloatLayout::F8_E8M0, 0),
        min: None,
        min_multiplier: 1,
        scale_runs: None,
        sub: None,
    };
    /// NVFP4: 64 E2M1 fields in 32 nibble bytes after four E4M3 sub-block scales, one per 16
    /// elements, 36 bytes per block (the per-tensor global scale is a tensor property, not a
    /// block one). Inside each 16-element run, byte `j` holds element `j` in its low nibble and
    /// element `j + 8` in its high nibble, as ggml's `block_nvfp4` does
    /// (`dequantize_row_nvfp4`, ggml-quants.c).
    pub const NVFP4: Self = Self {
        elements: 64,
        block_bytes: 36,
        element: coded(
            FloatLayout::E2M1,
            plane(4, 32, [digit(8, 8), digit(2, 4), digit(4, 64), NO_DIGIT]),
            None,
            0,
        ),
        multiplier: 1,
        scale: field_at(FloatLayout::E4M3FN, 0),
        min: None,
        min_multiplier: 1,
        scale_runs: Some(ScaleRuns {
            count: 4,
            stride_bytes: 1,
        }),
        sub: None,
    };
}

impl BlockLayout {
    /// The linear level ladder this layout's declaration implies: a code is worth
    /// `step * code - bias`. The ternary formats and the sg95/ggml one- and two-bit codes match
    /// their declared level set by this rule; a non-linear table overrides it.
    #[must_use]
    pub const fn levels(&self) -> LevelTable {
        LevelFormat::ladder(self)
    }

    /// Bits in the optional high plane above the code's low plane; Q5_0's fifth bit, Q3_K's
    /// third plane. `None` when one plane carries the whole code.
    #[must_use]
    pub const fn high_bits(&self) -> Option<u8> {
        match &self.element.high {
            Some(plane) => Some(plane.bits),
            None => None,
        }
    }
}

/// The one list of block layouts the compile-time block codec instantiates, as constant names and
/// spellings: `named_block_table!(callback!(prefix...))` expands to
/// `callback! { prefix... [ (NAME, "spelling"), ... ] }`, as `named_layout_table!` does for scalars.
/// A row is admitted by [`BlockLayout::is_simple`] (checked at compile time where the codec expands
/// it); the K-quant, grouped and codebook families keep the runtime walker. Whether a row also
/// instantiates an encode is decided by its layout alone (`fit_of` in the block codec): a layout
/// whose fit is not one of the known rules decodes only. `tq2_0` rounds with `lroundf`, half away
/// from zero, as the fit does (ggml-quants.c:2382-2411), so it encodes like every other row.
macro_rules! named_block_table {
    ($callback:ident ! ( $($prefix:tt)* )) => {
        $callback! {
            $($prefix)*
            [
                (Q4_0, "q4_0"),
                (Q4_1, "q4_1"),
                (Q5_0, "q5_0"),
                (Q5_1, "q5_1"),
                (Q8_0, "q8_0"),
                (Q8_1, "q8_1"),
                (Q8_K, "q8_k"),
                (Q1_0, "q1_0"),
                (Q2_0, "q2_0"),
                (SHORT_TWO_BIT, "short_two_bit"),
                (PQ2_0, "pq2_0"),
                (TQ2_0, "tq2_0"),
                (MXFP4, "mxfp4"),
                (FP6_E3M2, "fp6_e3m2"),
            ]
        }
    };
}

pub(crate) use named_block_table;

impl BlockLayout {
    /// One row as one block: `elements` codes of `element` after a single E8M0 scale at byte 0, so
    /// the block length is the row length (the reduction dimension) and not a format constant. A
    /// row of binary16 under this layout is llama's row-scaled activation staging once an
    /// [`crate::EncodeRule`] with a divisor and a scale floor fits it. Build it per row length;
    /// the result is plain data, so a config map names the same layout.
    #[must_use]
    pub const fn row_scaled(element: FloatLayout, elements: u16) -> Self {
        let bits = element.width();
        Self {
            elements,
            block_bytes: 1 + (elements as u32 * bits as u32).div_ceil(8) as u16,
            element: coded(element, run(bits, 8, elements), None, 0),
            multiplier: 1,
            scale: field_at(FloatLayout::F8_E8M0, 0),
            min: None,
            min_multiplier: 1,
            scale_runs: None,
            sub: None,
        }
    }
}

const GROUP_AFFINE: &str = "group-affine";

const fn group_affine_refusal(bits: u8, group: u16, scale: FloatLayout) -> Option<&'static str> {
    if !matches!(bits, 2 | 3 | 4 | 5 | 6 | 8) {
        return Some("bits is not one of 2, 3, 4, 5, 6, 8");
    }
    if !matches!(group, 32 | 64 | 128) {
        return Some("group is not one of 32, 64, 128");
    }
    let scale_bits = scale.width();
    if scale_bits == 0 || !scale_bits.is_multiple_of(8) {
        return Some("scale is not a whole number of bytes");
    }
    None
}

impl BlockLayout {
    /// A group of `group` `bits`-wide unsigned codes under one scale and one min, both stored
    /// as `scale` layouts at the head of the block: `value = scale * code + min`. Bytes
    /// `[0, w)` are the scale, `[w, 2w)` the min (`w` = the scale's width in bytes), then the
    /// codes as a little-endian bit stream, so 3, 5 and 6-bit codes straddle bytes. This is the
    /// Q4_1 shape ([`BlockLayout::Q4_1`]) with the bit width, group and scale format as
    /// parameters; `run` places the codes and [`crate::decode`] reads it, so the layout needs
    /// no decoder of its own.
    ///
    /// # Errors
    /// [`NumericError::InvalidGeometry`] when `bits` is not 2, 3, 4, 5, 6 or 8, `group` is not
    /// 32, 64 or 128, or `scale` is not a whole number of bytes wide.
    pub const fn group_affine(
        bits: u8,
        group: u16,
        scale: FloatLayout,
    ) -> Result<Self, NumericError> {
        if let Some(reason) = group_affine_refusal(bits, group, scale) {
            return Err(NumericError::InvalidGeometry {
                format: GROUP_AFFINE,
                reason,
            });
        }
        let width = (scale.width() / 8) as u16;
        let header_bits = 2 * width as u32 * 8;
        Ok(Self {
            elements: group,
            block_bytes: 2 * width + group * bits as u16 / 8,
            element: coded(
                FloatLayout::integer(bits, SignEncoding::Absent),
                run(bits, header_bits, group),
                None,
                0,
            ),
            multiplier: 1,
            scale: field_at(scale, 0),
            min: Some(field_at(scale, width)),
            min_multiplier: 1,
            scale_runs: None,
            sub: None,
        })
    }
}

impl BlockLayout {
    /// A layout with one scale (and at most one min) for the whole block and codes read straight
    /// from bit planes: no sub-blocks, no per-run scales, no mixed-radix words. The family the
    /// compile-time block codec instantiates.
    #[must_use]
    pub const fn is_simple(&self) -> bool {
        self.sub.is_none() && self.scale_runs.is_none() && self.element.packed_radix <= 1
    }

    /// Runs that carry their own scale: one for a layout without [`ScaleRuns`], and one for a
    /// layout that declares zero runs (a caller-built layout; [`crate::decode::decode_blocks`]
    /// rejects it) so the division below stays total.
    #[must_use]
    pub const fn runs(&self) -> u16 {
        match self.scale_runs {
            Some(runs) if runs.count > 0 => runs.count,
            Some(_) | None => 1,
        }
    }

    /// Codes per run.
    #[must_use]
    pub const fn run_elements(&self) -> u16 {
        self.elements / self.runs()
    }

    /// Byte offset of run `run`'s scale field.
    #[must_use]
    pub const fn run_scale_byte(&self, run: u16) -> usize {
        let stride = match self.scale_runs {
            Some(runs) => runs.stride_bytes as usize,
            None => 0,
        };
        self.scale.byte_offset as usize + run as usize * stride
    }

    /// Byte offset of run `run`'s first code, for a layout whose codes are one byte-aligned run
    /// per scale run.
    #[must_use]
    pub const fn run_code_byte(&self, run: u16) -> usize {
        self.element.low.address(run as usize * self.run_elements() as usize) / 8
    }
}

/// Walks a plane's addresses for consecutive element indexes without dividing: the digits are an
/// odometer, so each step adds one stride and carries.
#[derive(Debug, Clone, Copy)]
pub struct PlaneCursor {
    plane: Plane,
    counters: [u16; MAX_DIGITS],
    address: usize,
}

impl Plane {
    /// A cursor positioned at element 0.
    #[must_use]
    pub const fn cursor(&self) -> PlaneCursor {
        PlaneCursor {
            plane: *self,
            counters: [0; MAX_DIGITS],
            address: self.base_bits as usize,
        }
    }
}

impl PlaneCursor {
    /// The bit address of the current element.
    #[must_use]
    pub const fn address(&self) -> usize {
        self.address
    }

    /// Moves to the next element index.
    pub const fn advance(&mut self) {
        let mut position = 0;
        while position < MAX_DIGITS {
            let digit = self.plane.digits[position];
            let next = self.counters[position] + 1;
            if next < digit.radix {
                self.counters[position] = next;
                self.address += digit.stride_bits as usize;
                return;
            }
            self.counters[position] = 0;
            self.address -= (digit.radix as usize - 1) * digit.stride_bits as usize;
            position += 1;
        }
    }
}

/// Codes that are whole bytes laid end to end: the first code's byte offset in the block and the
/// bytes each code takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ByteCodes {
    pub base_byte: usize,
    pub code_bytes: usize,
}

impl BlockLayout {
    /// The byte address arithmetic of a layout whose single code plane is whole bytes laid end to
    /// end (Q8_0, Q8_1): code `index` sits at `base_byte + index * code_bytes`. `None` for a
    /// plane narrower than a byte, split across planes, mixed-radix or interleaved, which are the
    /// layouts the plane walk in [`Plane::address`] has to answer element by element.
    #[must_use]
    pub const fn contiguous_byte_codes(&self) -> Option<ByteCodes> {
        let plane = self.element.low;
        let bits = plane.bits as usize;
        if self.element.high.is_some() || self.element.packed_radix != 0 || bits == 0 || !bits.is_multiple_of(8) {
            return None;
        }
        let base = plane.address(0);
        if !base.is_multiple_of(8) {
            return None;
        }
        let mut index = 1;
        while index < self.elements as usize {
            if plane.address(index) != base + index * bits {
                return None;
            }
            index += 1;
        }
        Some(ByteCodes {
            base_byte: base / 8,
            code_bytes: bits / 8,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{BlockLayout, ByteCodes};
    use crate::decode::decode_blocks;
    use crate::error::NumericError;
    use crate::float_layout::{FloatLayout, NAMED_LAYOUTS, SignEncoding};
    use crate::format::NumericFormat;

    #[test]
    fn q8_0_codes_are_whole_bytes_after_the_two_byte_scale() {
        assert_eq!(
            BlockLayout::Q8_0.contiguous_byte_codes(),
            Some(ByteCodes { base_byte: 2, code_bytes: 1 })
        );
    }

    #[test]
    fn nibble_and_split_plane_layouts_have_no_byte_code_run() {
        for layout in [BlockLayout::Q4_0, BlockLayout::Q5_0, BlockLayout::Q5_1, BlockLayout::Q4_K, BlockLayout::Q6_K] {
            assert_eq!(layout.contiguous_byte_codes(), None, "{layout:?}");
        }
    }

    #[test]
    fn moving_the_first_code_one_byte_moves_the_base_byte() {
        let mut moved = BlockLayout::Q8_0;
        moved.element.low.base_bits += 8;
        assert_eq!(moved.contiguous_byte_codes().map(|codes| codes.base_byte), Some(3));
    }

    const AFFINE_BITS: [u8; 6] = [2, 3, 4, 5, 6, 8];
    const AFFINE_GROUPS: [u16; 3] = [32, 64, 128];

    /// The block scales a group-affine layout accepts here: floats wider than a byte and narrower
    /// than a double, chosen by property so no format is named.
    fn affine_scales() -> impl Iterator<Item = FloatLayout> + Clone {
        let byte = u8::BITS as u8;
        let double = u64::BITS as u8;
        NAMED_LAYOUTS
            .into_iter()
            .map(|(layout, _)| layout)
            .filter(move |layout| layout.is_float() && layout.width() > byte && layout.width() < double)
    }

    /// The narrow scale of the paper blocks: the scale that is a mantissa prefix of the widest one.
    fn paper_scale(mut scales: impl Iterator<Item = FloatLayout> + Clone) -> FloatLayout {
        let widest = scales.clone().max_by_key(FloatLayout::width).expect("a wide scale layout");
        scales
            .find(|scale| scale.width() < widest.width() && scale.is_mantissa_prefix_of(&widest))
            .expect("a narrow scale layout sharing the widest one's exponent")
    }

    /// Narrow scale 0.25 = 0x3E80, narrow min -1.5 = 0xBFC0, both little-endian; sixteen 4-bit codes
    /// ascending 0..=15 then descending 15..=0, the low nibble first. `value = 0.25 * code - 1.5`,
    /// every product and sum exact in binary32, so fused and unfused arithmetic agree.
    const FOUR_BIT_BLOCK: [u8; 20] = [
        0x80, 0x3E, 0xC0, 0xBF, 0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE, 0xEF, 0xCD, 0xAB,
        0x89, 0x67, 0x45, 0x23, 0x01,
    ];

    /// Narrow scale 0.5 = 0x3F00, narrow min -1.75 = 0xBFE0; thirty-two 3-bit codes, two runs of 0..=7
    /// ascending then two runs descending. Eight codes are 24 bits: ascending is 0xFAC688 (code 2
    /// straddles bytes 0 and 1, code 5 bytes 1 and 2), descending is 0x053977, both little-endian.
    /// `value = 0.5 * code - 1.75`.
    const THREE_BIT_BLOCK: [u8; 16] = [
        0x00, 0x3F, 0xE0, 0xBF, 0x88, 0xC6, 0xFA, 0x88, 0xC6, 0xFA, 0x77, 0x39, 0x05, 0x77, 0x39,
        0x05,
    ];

    // the expected array fixes the element type; decode_blocks' output slice then resolves it.
    macro_rules! assert_decodes_bit_for_bit {
        ($layout:expr, $block:expr, $expected:expr) => {{
            let expected = $expected;
            let mut found = expected;
            let blocks = decode_blocks(&NumericFormat::Block($layout), &$block, &mut found)
                .expect("a paper block under a sound layout decodes");
            assert_eq!(blocks, 1);
            for (index, (left, right)) in found.iter().zip(expected.iter()).enumerate() {
                assert_eq!(left.to_bits(), right.to_bits(), "element {index}: {left} vs {right}");
            }
        }};
    }

    #[test]
    fn group_affine_geometry_is_two_scale_widths_plus_the_code_bytes_for_every_combination() {
        let mut combinations = 0;
        for bits in AFFINE_BITS {
            for group in AFFINE_GROUPS {
                for scale in affine_scales() {
                    let layout = BlockLayout::group_affine(bits, group, scale).expect("allowed geometry");
                    let width = u16::from(scale.width() / 8);
                    assert_eq!(layout.block_bytes, 2 * width + group * u16::from(bits) / 8);
                    assert_eq!(layout.elements, group);
                    combinations += 1;
                }
            }
        }
        assert_eq!(combinations, 54);
    }

    #[test]
    fn group_affine_zero_block_decodes_for_every_combination_so_the_geometry_is_addressable() {
        let mut decoded = 0;
        for bits in AFFINE_BITS {
            for group in AFFINE_GROUPS {
                for scale in affine_scales() {
                    let layout = BlockLayout::group_affine(bits, group, scale).expect("allowed geometry");
                    let block = [0u8; 136];
                    let mut out = [1.0; 128];
                    let format = NumericFormat::Block(layout);
                    let count = decode_blocks(
                        &format,
                        &block[..usize::from(layout.block_bytes)],
                        &mut out[..usize::from(group)],
                    );
                    assert_eq!(count, Ok(1), "bits {bits} group {group}");
                    assert!(out[..usize::from(group)].iter().all(|value| *value == 0.0));
                    decoded += 1;
                }
            }
        }
        assert_eq!(decoded, 54);
    }

    #[test]
    fn four_bit_group_of_32_narrow_scale_decodes_to_the_paper_values_bit_for_bit() {
        let layout = BlockLayout::group_affine(4, 32, paper_scale(affine_scales())).expect("allowed geometry");
        assert_eq!(layout.block_bytes, 20);
        assert_decodes_bit_for_bit!(
            layout,
            FOUR_BIT_BLOCK,
            [
                -1.5, -1.25, -1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75,
                2.0, 2.25, 2.25, 2.0, 1.75, 1.5, 1.25, 1.0, 0.75, 0.5, 0.25, 0.0, -0.25, -0.5,
                -0.75, -1.0, -1.25, -1.5,
            ]
        );
    }

    #[test]
    fn three_bit_group_of_32_narrow_scale_with_byte_straddling_codes_decodes_to_the_paper_values_bit_for_bit() {
        let layout = BlockLayout::group_affine(3, 32, paper_scale(affine_scales())).expect("allowed geometry");
        assert_eq!(layout.block_bytes, 16);
        assert_decodes_bit_for_bit!(
            layout,
            THREE_BIT_BLOCK,
            [
                -1.75, -1.25, -0.75, -0.25, 0.25, 0.75, 1.25, 1.75, -1.75, -1.25, -0.75, -0.25,
                0.25, 0.75, 1.25, 1.75, 1.75, 1.25, 0.75, 0.25, -0.25, -0.75, -1.25, -1.75, 1.75,
                1.25, 0.75, 0.25, -0.25, -0.75, -1.25, -1.75,
            ]
        );
    }

    #[test]
    fn group_affine_refuses_bits_group_and_scale_widths_outside_the_allowed_sets() {
        let scale = paper_scale(affine_scales());
        let refused = [
            BlockLayout::group_affine(7, 32, scale),
            BlockLayout::group_affine(4, 48, scale),
            BlockLayout::group_affine(4, 32, FloatLayout::integer(3, SignEncoding::Absent)),
        ];
        for result in refused {
            assert!(matches!(
                result,
                Err(NumericError::InvalidGeometry { format: "group-affine", .. })
            ));
        }
        assert_eq!(refused.len(), 3);
    }
}
