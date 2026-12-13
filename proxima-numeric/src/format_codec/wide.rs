//! The wide-code route of [`FormatCodec`]: a scalar layout wider than the slice codec executes
//! takes `u64` codes through [`FormatCodec::encode_wide`], narrowed by
//! [`crate::float_layout_codec::narrow_code`].

use super::{FormatCodec, Route, UNNAMED};
use crate::convert::{Overflow, Rounding};
use crate::error::NumericError;
use crate::float_layout::FloatLayout;
use crate::float_layout_codec::{element_bytes, is_dense, narrow_code, narrow_supported};
use crate::narrow_fields::is_wide_target;

impl FormatCodec {
    pub(super) fn wide_route(layout: &FloatLayout) -> Option<Self> {
        is_wide_target(layout).then(|| Self {
            route: Route::Wide,
            elements: 1,
            block_bytes: element_bytes(layout),
            format: UNNAMED,
            layout: Some(*layout),
        })
    }

    /// Encodes `codes`, values of the exponent layout `source` of up to 64 bits, into the front of
    /// `out` in this codec's layout, little-endian, rounding each once to nearest even with the
    /// layout's own overflow policy, and returns the packed byte count. The same codec as
    /// [`Self::encode`] and the same window contract, with the value a `u64` code instead of a
    /// single-precision value: it is how a value wider than binary32 reaches a layout without
    /// passing through it.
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
    pub(super) fn wide_only(&self) -> NumericError {
        NumericError::UnsupportedEncode {
            format: self.format,
            reason: "layout is wider than the value route; encode_wide takes its codes",
        }
    }
}
