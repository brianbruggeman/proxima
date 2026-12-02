//! The one hardware table: the float layouts a device scalar type equals field by field.
//!
//! Teaching pointer: the rows are looked up from `proxima_numeric::float_layout::NAMED_LAYOUTS` by
//! property, never spelled here. A dialect names a row ([`crate::render::Dialect::scalar`]); this
//! table only says which layouts have one.

use proxima_numeric::float_layout::{FloatLayout, HARDWARE};

pub(crate) use proxima_numeric::float_layout::HARDWARE_COUNT;

use super::dialect::Dialect;

const _: () = assert!(HARDWARE_COUNT <= u32::BITS as usize);

/// The facts a device carries about the hardware table: bit `index` of the mask is set when
/// `dialect` spells that row, and the word is the row `dialect` computes a layout without a
/// narrower row in. Feeds `Executes::with_hardware_rows` and `Executes::with_word_layout`.
#[must_use]
pub fn hardware_facts<D: Dialect>(dialect: &D) -> (u32, Option<FloatLayout>) {
    let rows = HardwareScalar::all(dialect).fold(0_u32, |mask, row| mask | (1 << row.index()));
    (rows, Some(dialect.word().layout()))
}

/// One row of `HARDWARE`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HardwareScalar(u8);

impl HardwareScalar {
    /// The row at `index` of `HARDWARE`; a dialect states its word through it, as a constant, so
    /// an index past the table fails the build and never a run.
    #[must_use]
    pub(crate) const fn row(index: u8) -> Self {
        assert!((index as usize) < HARDWARE_COUNT);
        Self(index)
    }

    /// Every row of the table, in table order.
    pub(crate) fn rows() -> impl Iterator<Item = Self> {
        (0..HARDWARE_COUNT).filter_map(|index| u8::try_from(index).ok().map(Self))
    }

    /// Every row `dialect` spells, in table order.
    pub fn all<D: Dialect>(dialect: &D) -> impl Iterator<Item = Self> {
        Self::rows().filter(|row| dialect.scalar(*row).is_some())
    }

    /// The widest row `dialect` spells: the scalar every layout without a narrower row is
    /// computed in.
    #[must_use]
    pub fn widest<D: Dialect>(dialect: &D) -> Option<Self> {
        Self::all(dialect).max_by_key(|scalar| scalar.bytes())
    }

    /// The narrowest row `dialect` spells, the first such row in table order: the scalar a narrow operand keeps.
    #[must_use]
    pub fn narrowest<D: Dialect>(dialect: &D) -> Option<Self> {
        Self::all(dialect).min_by_key(|scalar| scalar.bytes())
    }

    /// The row `dialect` spells whose fields equal `layout`'s, compared field by field and never
    /// by name.
    #[must_use]
    pub fn of<D: Dialect>(dialect: &D, layout: &FloatLayout) -> Option<Self> {
        Self::of_spellable(dialect, layout).filter(|row| dialect.scalar(*row).is_some())
    }

    /// The row the language spells under some capability whose fields equal `layout`'s: the
    /// classification [`HardwareScalar::of`] narrows to the rows `dialect` spells now.
    #[must_use]
    pub fn of_spellable<D: Dialect>(dialect: &D, layout: &FloatLayout) -> Option<Self> {
        Self::rows()
            .filter(|row| dialect.spellable(*row))
            .find(|scalar| {
                let row = scalar.layout();
                row.exponent_bits == layout.exponent_bits
                    && row.mantissa_bits == layout.mantissa_bits
                    && row.specials == layout.specials
                    && row.bias() == layout.bias()
                    && row.sign == layout.sign
            })
    }

    /// Its position in `HARDWARE`; a dialect's spelling table is indexed by it.
    #[must_use]
    pub fn index(self) -> usize {
        usize::from(self.0)
    }

    /// The layout this row stands for.
    #[must_use]
    pub fn layout(self) -> FloatLayout {
        HARDWARE[self.index()]
    }

    /// The code of positive infinity in this row: every exponent bit set over a zero mantissa.
    #[must_use]
    pub fn infinity_bits(self) -> u64 {
        let layout = self.layout();
        ((1u64 << layout.exponent_bits) - 1) << layout.mantissa_bits
    }

    /// The code of negative infinity in this row: [`HardwareScalar::infinity_bits`] with the sign
    /// bit set.
    #[must_use]
    pub fn negative_infinity_bits(self) -> u64 {
        self.infinity_bits() | (1u64 << (self.layout().width() - 1))
    }

    /// Bytes one element occupies.
    #[must_use]
    pub fn bytes(self) -> u8 {
        self.layout().width() / 8
    }
}
