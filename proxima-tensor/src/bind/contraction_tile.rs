use proxima_numeric::NumericFormat;

use super::ContractionForm;

/// How a contraction tile reads its weight into the halves the multiply takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Staging {
    /// The stored element already is the device's mma operand: copied, never decoded.
    Raw,
    /// Integer levels exact in the operand: the scale and min term stay outside the multiply.
    Levels,
    /// The decoded value, split into operand high and low parts so the product keeps accuracy.
    Values,
}

/// The tensor-core contraction tile `lower` admits for one op: which form serves it, which
/// operand is the weight and in what format, how that weight stages, and the int8 slab size
/// when the tile runs on integer codes. `None` on the op when no tile serves it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContractionTile {
    /// Tiled or grouped, never rowwise: the tile a backend renders.
    pub form: ContractionForm,
    /// Operand slot holding the weight.
    pub weight_slot: usize,
    /// Format the weight operand reads, or the format a plain weight stages as.
    pub weight_format: NumericFormat,
    /// How the tile reads the weight into its staged halves.
    pub staging: Staging,
    /// The weight is an unpacked float operand read straight from its buffer.
    pub plain_weight: bool,
    /// The activation stages once, as the single operand the multiply takes.
    pub single_activation: bool,
    /// 32-element chunks per int8 slab when the tile runs on integer codes, e.g. `Some(4)`.
    pub int8_slab_chunks: Option<u32>,
}
