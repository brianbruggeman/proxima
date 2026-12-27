//! An owned run of values held as packed bytes in one [`NumericFormat`].
//!
//! Composes [`FormatCodec`] (`for_format`, `packed_len`, `encode`) for the write and
//! [`decode_blocks`] for the read: the bytes are the store, and a consumer that needs wide values
//! decodes the range it reads into a scratch it owns. [`Numeric`] is the borrowed
//! value that carries a format over wide values; this is the owned container that carries a
//! format over the packed bytes, so a binary32 run is just the format whose codec packs four
//! bytes per value. No branch here names a format.

use alloc::sync::Arc;
use alloc::vec::Vec;

use crate::convert::{Overflow, Rounding};
use crate::decode::decode_blocks;
use crate::error::NumericError;
use crate::format::NumericFormat;
use crate::format_codec::FormatCodec;
use crate::sized::CONVERT_WINDOW_ELEMENTS;
use crate::value::Numeric;

const fn lcm(left: usize, right: usize) -> usize {
    let (mut high, mut low) = (left, right);
    while low != 0 {
        (high, low) = (low, high % low);
    }
    left / high * right
}

/// Values stored as the packed bytes of one format.
pub struct PackedRows {
    revision: Arc<()>,
    // shared and heap-held: a `NumericFormat` is hundreds of bytes and would bloat every plane
    format: Arc<NumericFormat>,
    bytes: Vec<u8>,
    // Encoded zeros available for bucketed reads, never committed rows.
    padding: usize,
    elements: usize,
}

/// An append-only prefix witness. Holds no row data. A different run,
/// including a clone, must establish its own witness before reusing a decode.
pub struct PackedPrefix {
    revision: Arc<()>,
    elements: usize,
}

impl PackedPrefix {
    /// Number of values present when the witness was issued.
    #[must_use]
    pub fn elements(&self) -> usize {
        self.elements
    }

    /// Exact identity survives reallocation and appends. Mutating an existing
    /// element detaches the row store from all outstanding witnesses.
    #[must_use]
    pub fn matches(&self, rows: &PackedRows) -> bool {
        self.elements <= rows.elements && Arc::ptr_eq(&self.revision, &rows.revision)
    }
}

impl Clone for PackedRows {
    fn clone(&self) -> Self {
        Self {
            revision: Arc::new(()),
            format: Arc::clone(&self.format),
            bytes: self.as_bytes().to_vec(),
            padding: 0,
            elements: self.elements,
        }
    }
}

impl core::fmt::Debug for PackedRows {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter
            .debug_struct("PackedRows")
            .field("format", &self.format)
            .field("elements", &self.elements)
            .finish()
    }
}

impl PartialEq for PackedRows {
    fn eq(&self, other: &Self) -> bool {
        self.format == other.format
            && self.elements == other.elements
            && self.as_bytes() == other.as_bytes()
    }
}

impl PackedRows {
    /// Record the current prefix without copying or hashing packed bytes.
    #[must_use]
    pub fn prefix(&self) -> PackedPrefix {
        PackedPrefix {
            revision: Arc::clone(&self.revision),
            elements: self.elements,
        }
    }

    /// An empty run of `format`.
    ///
    /// # Errors
    /// [`NumericError::UnsupportedEncode`] when `format` has no slice codec that encodes.
    pub fn new(format: &NumericFormat) -> Result<Self, NumericError> {
        Self::resolve(format)?;
        Ok(Self {
            format: Arc::new(*format),
            revision: Arc::new(()),
            bytes: Vec::new(),
            padding: 0,
            elements: 0,
        })
    }

    // the codec is resolved per call, not stored: a stored one made every plane carry its function table
    fn resolve(format: &NumericFormat) -> Result<FormatCodec, NumericError> {
        match FormatCodec::for_format(format) {
            Some(codec) if codec.can_encode() => Ok(codec),
            _ => Err(NumericError::UnsupportedEncode {
                format: format.name().unwrap_or("unnamed"),
                reason: "no slice codec that encodes",
            }),
        }
    }

    fn codec(&self) -> Result<FormatCodec, NumericError> {
        Self::resolve(&self.format)
    }

    /// A run of `format` holding `values`, encoded.
    ///
    /// # Errors
    /// Whatever [`Self::new`] and [`Self::extend`] report.
    pub fn from_values(format: &NumericFormat, values: &[f32]) -> Result<Self, NumericError> {
        let mut rows = Self::new(format)?;
        rows.extend(values)?;
        Ok(rows)
    }

    /// A run of `format` over bytes that are already packed in it.
    ///
    /// # Errors
    /// [`NumericError::InputNotBlockMultiple`] when `bytes` is not whole blocks.
    pub fn from_bytes(format: &NumericFormat, bytes: Vec<u8>) -> Result<Self, NumericError> {
        let codec = Self::resolve(format)?;
        let mut rows = Self::new(format)?;
        let block_bytes = codec.block_bytes();
        if block_bytes == 0 || !bytes.len().is_multiple_of(block_bytes) {
            return Err(NumericError::InputNotBlockMultiple {
                format: codec.format_name(),
                found: bytes.len(),
                block_bytes,
            });
        }
        rows.elements = bytes.len() / block_bytes * codec.elements();
        rows.bytes = bytes;
        Ok(rows)
    }

    /// The format the bytes are packed in.
    #[must_use]
    pub fn format(&self) -> &NumericFormat {
        &self.format
    }

    /// Elements held.
    #[must_use]
    pub const fn elements(&self) -> usize {
        self.elements
    }

    /// Whether no element is held.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.elements == 0
    }

    /// The packed bytes, exactly as the format's encoder wrote them.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes[..self.bytes.len() - self.padding]
    }

    /// Physical storage initialized by the codec, including the zero tail
    /// reserved by [`Self::padded_bytes`]. Use [`Self::as_bytes`] for live history.
    #[must_use]
    pub fn initialized_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Bytes the allocation reserves.
    #[must_use]
    pub fn capacity_bytes(&self) -> usize {
        self.bytes.capacity()
    }

    fn not_whole_blocks(codec: &FormatCodec, found: usize) -> NumericError {
        NumericError::InputNotElementMultiple {
            format: codec.format_name(),
            found,
            elements: codec.elements(),
        }
    }

    fn range_bytes(
        &self,
        start: usize,
        len: usize,
    ) -> Result<core::ops::Range<usize>, NumericError> {
        let end = start
            .checked_add(len)
            .filter(|&end| end <= self.elements)
            .ok_or_else(|| NumericError::OutputSizeMismatch {
                found: start.saturating_add(len),
                expected: self.elements,
            })?;
        let codec = self.codec()?;
        let from = codec
            .packed_len(start)
            .ok_or_else(|| Self::not_whole_blocks(&codec, start))?;
        let upto = codec
            .packed_len(end)
            .ok_or_else(|| Self::not_whole_blocks(&codec, len))?;
        Ok(from..upto)
    }

    /// Encodes `values` onto the end.
    ///
    /// # Errors
    /// [`NumericError::InputNotElementMultiple`] when `values` is not whole blocks; the encoder's
    /// own error otherwise. The run is unchanged on error.
    pub fn extend(&mut self, values: &[f32]) -> Result<(), NumericError> {
        let codec = self.codec()?;
        let at = self.as_bytes().len();
        let added = codec
            .packed_len(values.len())
            .ok_or_else(|| Self::not_whole_blocks(&codec, values.len()))?;
        if added > self.padding {
            self.bytes.resize(at + added, 0);
        }
        self.padding = self.padding.saturating_sub(added);
        if let Err(error) = codec.encode(values, &mut self.bytes[at..at + added]) {
            self.bytes.truncate(at);
            self.padding = 0;
            return Err(error);
        }
        self.elements += values.len();
        Ok(())
    }

    /// Encodes `values` over the elements starting at `start`, which must already be held.
    ///
    /// # Errors
    /// [`NumericError::OutputSizeMismatch`] when the range runs past what is held; the encoder's
    /// own error otherwise.
    pub fn overwrite(&mut self, start: usize, values: &[f32]) -> Result<(), NumericError> {
        let range = self.range_bytes(start, values.len())?;
        Arc::make_mut(&mut self.revision);
        self.codec()?.encode(values, &mut self.bytes[range])?;
        Ok(())
    }

    /// Appends `len` elements of `source` starting at element `start`, byte for byte: nothing is
    /// decoded or re-encoded, so the rows are exactly what `source` held.
    ///
    /// # Errors
    /// [`NumericError::OutputSizeMismatch`] when `source` is another format or the range runs past
    /// what it holds; [`NumericError::InputNotElementMultiple`] when it is not whole blocks.
    pub fn extend_from(
        &mut self,
        source: &Self,
        start: usize,
        len: usize,
    ) -> Result<(), NumericError> {
        let range = self.same_format_range(source, start, len)?;
        let at = self.as_bytes().len();
        let end = at + range.len();
        if end > self.bytes.len() {
            self.bytes.resize(end, 0);
        }
        self.padding = self.bytes.len() - end;
        self.bytes[at..end].copy_from_slice(&source.bytes[range]);
        self.elements += len;
        Ok(())
    }

    /// [`Self::overwrite`] with `len` elements of `source` starting at `source_start`, byte for byte.
    ///
    /// # Errors
    /// As [`Self::extend_from`], plus [`NumericError::OutputSizeMismatch`] when the destination
    /// range runs past what is held.
    pub fn overwrite_from(
        &mut self,
        start: usize,
        source: &Self,
        source_start: usize,
        len: usize,
    ) -> Result<(), NumericError> {
        let from = self.same_format_range(source, source_start, len)?;

        let to = self.range_bytes(start, len)?;
        Arc::make_mut(&mut self.revision);
        self.bytes[to].copy_from_slice(&source.bytes[from]);
        Ok(())
    }

    fn same_format_range(
        &self,
        source: &Self,
        start: usize,
        len: usize,
    ) -> Result<core::ops::Range<usize>, NumericError> {
        if source.format != self.format {
            return Err(NumericError::OutputSizeMismatch {
                found: start.saturating_add(len),
                expected: source.elements,
            });
        }
        source.range_bytes(start, len)
    }

    /// Expose an initialized bucket without advancing the logical sequence.
    /// Subsequent appends consume the padding. Rollback drops the entire tail.
    ///
    /// # Errors
    /// Rejects a shorter bucket, partial blocks, an unsupported encoding,
    /// or a bucket whose storage cannot be reserved.
    pub fn padded_bytes(&mut self, elements: usize) -> Result<&[u8], NumericError> {
        if elements < self.elements {
            return Err(NumericError::OutputSizeMismatch {
                found: self.elements,
                expected: elements,
            });
        }
        let codec = self.codec()?;
        let end = codec
            .packed_len(elements)
            .ok_or_else(|| Self::not_whole_blocks(&codec, elements))?;
        if end > self.bytes.len() {
            // Zero can have nonzero storage bits. Encode one block in the
            // destination, then double the initialized prefix of the tail.
            static ZERO: [crate::decode::HostElement; CONVERT_WINDOW_ELEMENTS] =
                [0.; CONVERT_WINDOW_ELEMENTS];
            let old = self.bytes.len();
            self.bytes.try_reserve(end - old).map_err(|_| NumericError::OutputSizeMismatch {
                found: end,
                expected: self.bytes.capacity(),
            })?;
            let overflow;
            let input = if let Some(slice) = ZERO.get(..codec.elements()) {
                slice
            } else {
                overflow = alloc::vec![0.; codec.elements()];
                &overflow
            };
            self.bytes.resize(end, 0);
            let tail = &mut self.bytes[old..];
            let mut filled = codec.block_bytes();
            if let Err(error) = codec.encode(input, &mut tail[..filled]) {
                self.bytes.truncate(old);
                return Err(error);
            }
            while filled < tail.len() {
                let count = filled.min(tail.len() - filled);
                tail.copy_within(..count, filled);
                filled += count;
            }
            self.padding += end - old;
        }
        Ok(&self.bytes[..end])
    }

    /// Grows to `elements` with encoded zeros; never shrinks.
    ///
    /// # Errors
    /// Whatever [`Self::padded_bytes`] reports.
    pub fn grow_zeroed(&mut self, elements: usize) -> Result<(), NumericError> {
        if elements <= self.elements {
            return Ok(());
        }
        let end = self.padded_bytes(elements)?.len();
        self.padding = self.bytes.len() - end;
        self.elements = elements;
        Ok(())
    }

    /// Drops everything past `elements`; a no-op when no more than that is held.
    ///
    /// # Errors
    /// [`NumericError::InputNotElementMultiple`] when `elements` is not whole blocks.
    pub fn truncate(&mut self, elements: usize) -> Result<(), NumericError> {
        if elements >= self.elements {
            return Ok(());
        }
        let codec = self.codec()?;
        let keep = codec
            .packed_len(elements)
            .ok_or_else(|| Self::not_whole_blocks(&codec, elements))?;
        Arc::make_mut(&mut self.revision);
        self.bytes.truncate(keep);
        self.padding = 0;
        self.elements = elements;
        Ok(())
    }

    /// The packed bytes of the first `elements` elements.
    ///
    /// # Errors
    /// [`NumericError::OutputSizeMismatch`] when fewer are held; [`NumericError::InputNotElementMultiple`]
    /// when `elements` is not whole blocks.
    pub fn bytes_of(&self, elements: usize) -> Result<&[u8], NumericError> {
        if elements > self.elements {
            return Err(NumericError::OutputSizeMismatch {
                found: elements,
                expected: self.elements,
            });
        }
        let range = self.range_bytes(0, elements)?;
        Ok(&self.bytes[range])
    }

    /// Gives back the allocation's unused tail, so [`Self::capacity_bytes`] is the packed length.
    pub fn shrink_to_fit(&mut self) {
        self.bytes.truncate(self.as_bytes().len());
        self.padding = 0;
        self.bytes.shrink_to_fit();
    }

    /// Empties the run, keeping the allocation.
    pub fn clear(&mut self) {
        Arc::make_mut(&mut self.revision);
        self.bytes.clear();
        self.padding = 0;
        self.elements = 0;
    }

    /// Empties the run and frees the allocation, so a later fill sizes to what it holds.
    pub fn release(&mut self) {
        Arc::make_mut(&mut self.revision);
        self.bytes = Vec::new();
        self.padding = 0;
        self.elements = 0;
    }

    /// Decodes `out.len()` elements starting at element `start` into the caller's `out`.
    ///
    /// # Errors
    /// [`NumericError::OutputSizeMismatch`] when the range runs past what is held; the decoder's
    /// own error otherwise.
    pub fn decode_range(&self, start: usize, out: &mut [f32]) -> Result<(), NumericError> {
        let range = self.range_bytes(start, out.len())?;
        decode_blocks(&self.format, &self.bytes[range], out)?;
        Ok(())
    }

    /// Decodes every element into `out`, resized to fit.
    ///
    /// # Errors
    /// Whatever [`Self::decode_range`] reports.
    pub fn decode_all(&self, out: &mut Vec<f32>) -> Result<(), NumericError> {
        out.clear();
        out.resize(self.elements, 0.0);
        self.decode_range(0, out)
    }

    /// Stream a checked range through whole source and destination blocks.
    /// Each callback gets a destination byte offset relative to the range
    /// and host values borrowed until it returns. Scratch is independent of
    /// the length of the range.
    ///
    /// # Errors
    /// Returns invalid range or alignment errors before visiting any window,
    /// then propagates the first decoder or sink error.
    pub fn visit_decoded_range(
        &self,
        start: usize,
        len: usize,
        target: &FormatCodec,
        mut visit: impl FnMut(usize, &[crate::decode::HostElement]) -> Result<(), NumericError>,
    ) -> Result<(), NumericError> {
        let range = self.range_bytes(start, len)?;
        target
            .packed_len(len)
            .ok_or_else(|| Self::not_whole_blocks(target, len))?;
        if len == 0 {
            return Ok(());
        }
        let source = self.codec()?;
        let window = Self::window(source.elements(), target.elements()).min(len);
        let step = source
            .packed_len(window)
            .ok_or_else(|| Self::not_whole_blocks(&source, window))?;
        let stride = target
            .packed_len(window)
            .ok_or_else(|| Self::not_whole_blocks(target, window))?;
        let mut local = [0.; CONVERT_WINDOW_ELEMENTS];
        // A custom build can configure less space than one common block.
        let mut spill;
        let scratch = if window <= local.len() {
            &mut local[..window]
        } else {
            spill = alloc::vec![0.; window];
            &mut spill[..]
        };
        for (index, chunk) in self.bytes[range].chunks(step).enumerate() {
            let values = &mut scratch[..window.min(len - index * window)];
            decode_blocks(&self.format, chunk, values)?;
            visit(index * stride, values)?;
        }
        Ok(())
    }

    /// This run re-encoded in [`NumericFormat::host_element`]: one decode and one encode now, so
    /// no later view of the bytes needs either.
    ///
    /// # Errors
    /// Whatever [`Self::decode_all`] or the encode reports.
    pub fn to_host_element(&self) -> Result<Self, NumericError> {
        self.convert(
            &NumericFormat::host_element(),
            Rounding::NearestTiesEven,
            Overflow::Format,
        )
    }

    /// This run re-encoded in `target`, streamed through a window of
    /// [`CONVERT_WINDOW_ELEMENTS`] wide values (rounded down to a whole number of the source's and
    /// the target's blocks, never below one of each): each window is [`decode_blocks`]-decoded,
    /// then narrowed once by [`Numeric::to`] under `rounding` and `overflow`, so no whole-run wide
    /// buffer exists. A `target` that is the source format, or a scalar identity of it
    /// ([`NumericFormat::is_identity_of`]), returns the bytes unchanged. A target that is the host
    /// element takes the codec's own encode, which stores a decoded value exactly (a `NaN` too).
    ///
    /// # Errors
    /// [`NumericError::UnsupportedEncode`] when `target` has no slice codec that encodes;
    /// [`NumericError::InputNotElementMultiple`] when the run is not whole blocks of `target`; the
    /// decode's or [`Numeric::to`]'s own error otherwise (a `NaN` into a format that cannot store one).
    pub fn convert(
        &self,
        target: &NumericFormat,
        rounding: Rounding,
        overflow: Overflow,
    ) -> Result<Self, NumericError> {
        let target_codec = Self::resolve(target)?;
        if *self.format == *target || self.format.is_identity_of(target) {
            return Ok(Self {
                format: Arc::new(*target),
                revision: Arc::new(()),
                bytes: self.as_bytes().to_vec(),
                padding: 0,
                elements: self.elements,
            });
        }
        let source_codec = self.codec()?;
        let total_bytes = target_codec
            .packed_len(self.elements)
            .ok_or_else(|| Self::not_whole_blocks(&target_codec, self.elements))?;
        let window =
            Self::window(source_codec.elements(), target_codec.elements()).min(self.elements);
        let mut wide = Vec::new();
        wide.resize_with(window, Default::default);
        let mut bytes = alloc::vec![0u8; total_bytes];
        let mut written = 0;
        for start in (0..self.elements).step_by(window.max(1)) {
            let len = window.min(self.elements - start);
            let values = &mut wide[..len];
            decode_blocks(
                &self.format,
                &self.bytes[self.range_bytes(start, len)?],
                values,
            )?;
            let packed = target_codec
                .packed_len(len)
                .ok_or_else(|| Self::not_whole_blocks(&target_codec, len))?;
            let out = &mut bytes[written..written + packed];
            written += packed;
            if target.is_host_element() {
                target_codec.encode(values, out)?;
            } else {
                Numeric::new(&self.format, values)?.to(target, rounding, overflow, out)?;
            }
        }
        Ok(Self {
            format: Arc::new(*target),
            revision: Arc::new(()),
            bytes,
            padding: 0,
            elements: self.elements,
        })
    }

    // the largest whole number of both formats' blocks within the configured window, at least one
    fn window(source_elements: usize, target_elements: usize) -> usize {
        let block = lcm(source_elements.max(1), target_elements.max(1));
        (CONVERT_WINDOW_ELEMENTS / block).max(1) * block
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::float_layout::NAMED_LAYOUTS;

    #[test]
    fn decoded_windows_preserve_nonzero_start_tail_and_destination_offsets() {
        let len = CONVERT_WINDOW_ELEMENTS * 2 + 1;
        let input = activations(len + 1);
        let source = PackedRows::from_values(&NumericFormat::host_element(), &input).unwrap();
        let target = PackedRows::resolve(&compact_scalar(2)).unwrap();
        let mut seen = 0;
        source
            .visit_decoded_range(1, len, &target, |offset, values| {
                assert_eq!(Some(offset), target.packed_len(seen));
                assert!(values.len() <= CONVERT_WINDOW_ELEMENTS);
                assert_eq!(values, &input[1 + seen..1 + seen + values.len()]);
                seen += values.len();
                Ok(())
            })
            .unwrap();
        assert_eq!(seen, len);
        assert!(
            source
                .visit_decoded_range(2, len, &target, |_, _| panic!())
                .is_err()
        );
    }

    #[test]
    fn every_block_destination_gets_whole_windows_and_correct_byte_offsets()
    -> Result<(), NumericError> {
        for format in encodable_blocks() {
            let codec = PackedRows::resolve(&format)?;
            let block = codec.elements();
            let len = (CONVERT_WINDOW_ELEMENTS / block + 2) * block;
            let src = host_rows(len);
            let mut seen = 0;
            src.visit_decoded_range(0, len, &codec, |offset, values| {
                assert_eq!(codec.packed_len(seen), Some(offset));
                assert!(values.len().is_multiple_of(block));
                seen += values.len();
                Ok(())
            })?;
            assert_eq!(seen, len);
            if block > 1 {
                assert!(
                    src.visit_decoded_range(0, len - 1, &codec, |_, _| panic!())
                        .is_err()
                );
            }
        }
        Ok(())
    }

    fn every_format() -> impl Iterator<Item = NumericFormat> {
        NAMED_LAYOUTS
            .iter()
            .map(|(layout, _)| NumericFormat::Scalar(*layout))
            .chain(NumericFormat::ALL)
    }

    fn row_formats(width: usize) -> impl Iterator<Item = NumericFormat> {
        every_format().filter(move |format| {
            (format.is_float() || usize::from(format.elements_per_block()) == width)
                && PackedRows::new(format).is_ok()
        })
    }

    fn compact_scalar(bytes: usize) -> NumericFormat {
        row_formats(1).find(|f| f.is_float() && f.size_bytes() == bytes).expect("compact scalar")
    }

    fn activations(count: usize) -> Vec<f32> {
        (0..count)
            .map(|index| ((index as f32) * 0.37).sin() * 3.1 + ((index as f32) * 0.011).cos())
            .collect()
    }

    #[test]
    fn packed_ranges_reject_overflow_before_mutation() -> Result<(), NumericError> {
        let mut rows = PackedRows::from_values(&compact_scalar(size_of::<u16>()), &[1.0, 2.0])?;
        let original = rows.clone();
        let prefix = rows.prefix();
        rows.padded_bytes(8)?;
        assert!(rows.decode_range(usize::MAX, &mut [0.0]).is_err());
        assert!(rows.overwrite(usize::MAX, &[0.0]).is_err());
        assert!(rows.extend_from(&original, usize::MAX, 1).is_err());
        assert_eq!(rows, original);
        assert!(prefix.matches(&rows));
        Ok(())
    }

    #[test]
    fn padded_reads_preserve_history_and_reuse_the_tail() -> Result<(), NumericError> {
        for format in row_formats(32) {
            let mut rows = PackedRows::from_values(&format, &[1.; 32])?;
            let original = rows.clone();
            let witness = rows.prefix();
            let mut expected = original.clone();
            expected.extend(&[0.; 96])?;
            let padded = rows.padded_bytes(128)?;
            assert_eq!(padded, expected.as_bytes());
            let ptr = padded.as_ptr();
            assert_eq!(rows.as_bytes().as_ptr(), ptr);
            assert_eq!(rows, original);
            assert_eq!(rows.clone(), original);
            assert!(rows.padded_bytes(31).is_err());
            assert!(rows.padded_bytes(usize::MAX).is_err());
            assert!(rows.grow_zeroed(usize::MAX).is_err());
            assert_eq!(rows, original);
            let mut promoted = rows.clone();
            promoted.padded_bytes(128)?;
            promoted.grow_zeroed(64)?;
            assert_eq!(promoted.as_bytes(), expected.bytes_of(64)?);
            assert_eq!(promoted.padded_bytes(128)?, expected.as_bytes());
            rows.extend(&[2.; 32])?;
            rows.extend_from(&original, 0, 32)?;
            assert!(witness.matches(&rows));
            assert_eq!(rows.elements(), 96);
            assert_eq!(rows.padded_bytes(128)?.as_ptr(), ptr);
            rows.truncate(32)?;
            assert!(!witness.matches(&rows));
            assert_eq!(rows.padded_bytes(128)?, expected.as_bytes());
            rows.shrink_to_fit();
            assert_eq!(rows.capacity_bytes(), original.as_bytes().len());
            rows.padded_bytes(128)?;
            rows.clear();
            assert!(rows.as_bytes().is_empty());
            rows.padded_bytes(64)?;
            rows.release();
            assert_eq!(rows.capacity_bytes(), 0);
        }
        Ok(())
    }

    #[test]
    fn packed_prefix_tracks_only_unmodified_history() -> Result<(), NumericError> {
        for format in row_formats(32) {
            let data = activations(64);
            let mut rows = PackedRows::from_values(&format, &data)?;
            let fork = rows.clone();
            let before = rows.prefix();
            assert!(!before.matches(&fork));
            rows.extend(&data)?;
            rows.extend_from(&fork, 0, 64)?;
            rows.shrink_to_fit();
            assert!(before.matches(&rows));
            assert_eq!(before.elements(), 64);
            rows.truncate(32)?;
            rows.extend_from(&fork, 0, 32)?;
            assert!(!before.matches(&rows));
            let before = rows.prefix();
            rows.overwrite(0, &data)?;
            assert!(!before.matches(&rows));
            let before = rows.prefix();
            rows.overwrite_from(0, &fork, 0, 64)?;
            assert!(!before.matches(&rows));
            for reset in [PackedRows::clear, PackedRows::release] {
                let before = rows.prefix();
                reset(&mut rows);
                rows.extend(&data)?;
                assert!(!before.matches(&rows));
            }
        }
        Ok(())
    }

    #[test]
    fn a_binary32_run_is_four_bytes_a_value_and_reads_back_exactly() {
        let values = activations(64);
        let rows =
            PackedRows::from_values(&NumericFormat::host_element(), &values).expect("host encodes");
        let mut back = Vec::new();
        rows.decode_all(&mut back).expect("binary32 decodes");

        assert_eq!(rows.as_bytes().len(), 64 * 4);
        assert_eq!(back, values);
    }

    #[test]
    fn release_frees_the_allocation_where_clear_keeps_it_and_the_run_refills() {
        let values = activations(4096);
        let mut cleared =
            PackedRows::from_values(&compact_scalar(size_of::<u16>()), &values).expect("compact scalar encodes");
        let mut released = cleared.clone();
        let held = cleared.capacity_bytes();

        cleared.clear();
        released.release();

        assert!(held >= 4096 * 2);
        assert_eq!(cleared.capacity_bytes(), held);
        assert_eq!(released.capacity_bytes(), 0);
        assert_eq!((cleared.elements(), released.elements()), (0, 0));
        released.extend(&values).expect("a released run refills");
        assert_eq!(released.as_bytes().len(), 4096 * 2);
    }

    #[test]
    fn a_q8_0_run_is_one_block_of_bytes_a_block_and_reads_back_what_the_codec_gives() {
        let values = activations(96);
        let rows = PackedRows::from_values(&NumericFormat::Q8_0, &values).expect("q8_0 encodes");
        let mut wide = Vec::new();
        rows.decode_all(&mut wide).expect("q8_0 decodes");
        let mut again = PackedRows::from_values(&NumericFormat::Q8_0, &wide).expect("re-encodes");
        let mut twice = Vec::new();
        again.decode_all(&mut twice).expect("decodes");

        assert_eq!(rows.as_bytes().len(), 3 * 34);
        assert_eq!(rows.elements(), 96);
        assert_eq!(wide, twice, "a decoded block re-encodes to the same values");
        again.clear();
        assert!(again.is_empty());
    }

    #[test]
    fn a_partial_block_is_refused_and_leaves_the_run_unchanged() {
        let mut rows = PackedRows::new(&NumericFormat::Q8_0).expect("q8_0 encodes");

        let refused = rows.extend(&activations(31));

        assert!(refused.is_err());
        assert_eq!(rows.elements(), 0);
        assert!(rows.as_bytes().is_empty());
    }

    #[test]
    fn truncate_overwrite_and_extend_from_address_whole_blocks_by_element() {
        let format = NumericFormat::Q8_0;
        let mut rows = PackedRows::from_values(&format, &activations(128)).expect("encodes");
        let donor = PackedRows::from_values(&format, &activations(64)).expect("encodes");

        rows.overwrite_from(32, &donor, 0, 32)
            .expect("a whole block moves");
        let mut block = alloc::vec![0.0f32; 32];
        let mut expected = alloc::vec![0.0f32; 32];
        rows.decode_range(32, &mut block).expect("decodes");
        donor.decode_range(0, &mut expected).expect("decodes");
        assert_eq!(block, expected);

        rows.truncate(64).expect("a block boundary");
        rows.extend_from(&donor, 32, 32)
            .expect("a whole block appends");
        assert_eq!(rows.elements(), 96);
        assert!(
            rows.truncate(40).is_err(),
            "40 elements is not whole blocks"
        );
    }

    #[test]
    fn grow_zeroed_holds_encoded_zeros_and_never_shrinks() {
        let mut rows = PackedRows::new(&NumericFormat::Float16).expect("binary16 encodes");

        rows.grow_zeroed(8).expect("grows");
        rows.grow_zeroed(4).expect("never shrinks");
        let mut back = Vec::new();
        rows.decode_all(&mut back).expect("decodes");

        assert_eq!(back, alloc::vec![0.0f32; 8]);
    }

    #[test]
    fn bytes_of_another_format_are_not_a_run_of_this_one() {
        let donor =
            PackedRows::from_values(&compact_scalar(size_of::<u16>()), &activations(32)).expect("encodes");
        let mut rows = PackedRows::new(&NumericFormat::Float32).expect("encodes");

        assert!(rows.extend_from(&donor, 0, 32).is_err());
    }

    #[test]
    fn only_the_decoders_own_scalar_layout_is_the_host_element() {
        let host = NumericFormat::host_element();
        let (native, other): (Vec<NumericFormat>, Vec<NumericFormat>) =
            every_format().partition(NumericFormat::is_host_element);

        assert!(host.is_host_element());
        assert!(!native.is_empty());
        assert!(!other.is_empty());
        assert!(native.iter().all(|format| format.is_identity_of(&host)));
        assert!(other.iter().all(|format| !format.is_identity_of(&host)));
    }

    #[test]
    fn every_format_re_encodes_to_the_host_element_with_the_values_it_decoded() {
        let values = activations(64);
        let mut compared = 0;
        for format in every_format() {
            let Ok(rows) = PackedRows::from_values(&format, &values) else {
                continue;
            };
            let mut decoded = Vec::new();
            rows.decode_all(&mut decoded).expect("the run decodes");

            let host = rows.to_host_element().expect("the run re-encodes");
            let mut again = Vec::new();
            host.decode_all(&mut again).expect("the host run decodes");

            assert!(host.format().is_host_element());
            assert_eq!(again.len(), decoded.len());
            assert!(
                again
                    .iter()
                    .zip(&decoded)
                    .all(|(left, right)| left.to_bits() == right.to_bits()
                        || (left.is_nan() && right.is_nan())),
                "{format:?} changed a value"
            );
            compared += 1;
        }
        assert!(compared > 0, "no format encoded the run");
    }

    #[test]
    fn a_host_element_run_keeps_its_bytes() {
        let values = activations(64);
        let native = PackedRows::from_values(&NumericFormat::host_element(), &values)
            .expect("host element encodes");

        let kept = native.to_host_element().expect("host element re-encodes");

        assert!(!kept.as_bytes().is_empty());
        assert_eq!(kept.as_bytes(), native.as_bytes());
    }

    fn convert_nearest(
        rows: &PackedRows,
        target: &NumericFormat,
    ) -> Result<PackedRows, NumericError> {
        rows.convert(target, Rounding::NearestTiesEven, Overflow::Format)
    }

    // block formats the slice codec encodes, in the order the format table lists them
    fn encodable_blocks() -> Vec<NumericFormat> {
        NumericFormat::ALL
            .into_iter()
            .filter(|format| {
                matches!(format, NumericFormat::Block(_)) && PackedRows::new(format).is_ok()
            })
            .collect()
    }

    fn host_rows(count: usize) -> PackedRows {
        PackedRows::from_values(&NumericFormat::host_element(), &activations(count))
            .expect("host encodes")
    }

    #[test]
    fn convert_host_to_every_scalar_layout_and_back_matches_the_layout_codecs_narrowing() {
        let values = activations(256);
        let host = host_rows(256);
        let mut compared = 0;
        for (layout, _) in NAMED_LAYOUTS
            .iter()
            .filter(|(layout, _)| FormatCodec::scalar(layout).is_some())
        {
            let narrow = NumericFormat::Scalar(*layout);
            let back = convert_nearest(
                &convert_nearest(&host, &narrow).expect("narrows"),
                &NumericFormat::host_element(),
            )
            .expect("widens");
            let mut got = Vec::new();
            back.decode_all(&mut got).expect("decodes");

            let expected: Vec<_> = values
                .iter()
                .map(|value| {
                    crate::convert::narrow_to_layout(
                        *value,
                        *layout,
                        Rounding::NearestTiesEven,
                        Overflow::Format,
                    )
                })
                .collect::<Result<_, _>>()
                .expect("layout narrows");
            assert_eq!(
                got.iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
                expected
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                "{layout:?} differs from narrow_to_layout"
            );
            compared += 1;
        }
        assert!(compared > 0, "no scalar layout was compared");
    }

    #[test]
    fn convert_host_to_a_block_and_back_matches_encode_blocks_then_decode_blocks() {
        let block = encodable_blocks().remove(0);
        let count = usize::from(block.elements_per_block()) * 3;
        let values = activations(count);
        let host = host_rows(count);

        let quantized = convert_nearest(&host, &block).expect("block converts");
        let back =
            convert_nearest(&quantized, &NumericFormat::host_element()).expect("host converts");

        let mut packed = alloc::vec![0u8; 3 * usize::from(block.bytes_per_block())];
        crate::encode::encode_blocks(&block, &values, &mut packed).expect("encodes");
        let mut expected = Vec::new();
        expected.resize_with(count, Default::default);
        decode_blocks(&block, &packed, &mut expected).expect("decodes");
        let mut got = Vec::new();
        back.decode_all(&mut got).expect("decodes");
        assert_eq!(quantized.as_bytes(), packed.as_slice());
        assert_eq!(got, expected);
    }

    #[test]
    fn convert_between_two_block_formats_lands_in_the_target_geometry() {
        let blocks = encodable_blocks();
        let (first, second) = blocks
            .iter()
            .zip(blocks.iter().skip(1))
            .next()
            .expect("two block formats");
        let count = usize::from(first.elements_per_block())
            .max(usize::from(second.elements_per_block()))
            * 8;
        let source = convert_nearest(&host_rows(count), first).expect("scalar to block");

        let target = convert_nearest(&source, second).expect("block to block");

        let blocks_held = count / usize::from(second.elements_per_block());
        assert_eq!(target.elements(), count);
        assert_eq!(
            target.as_bytes().len(),
            blocks_held * usize::from(second.bytes_per_block())
        );
    }

    #[test]
    fn convert_to_the_same_format_returns_identical_bytes() {
        let block = encodable_blocks().remove(0);
        let narrow = NumericFormat::ALL
            .into_iter()
            .find(|format| {
                !format.is_host_element()
                    && matches!(format, NumericFormat::Scalar(_))
                    && PackedRows::new(format).is_ok()
            })
            .expect("a narrow scalar format");
        for format in [NumericFormat::host_element(), narrow, block] {
            let count = usize::from(format.elements_per_block()) * 4;
            let rows = PackedRows::from_values(&format, &activations(count)).expect("encodes");

            let same = convert_nearest(&rows, &format).expect("identity converts");

            assert_eq!(same, rows);
        }
    }

    #[test]
    fn convert_to_a_format_no_codec_encodes_is_a_typed_error() {
        let unsupported = NumericFormat::ALL
            .into_iter()
            .find(|format| PackedRows::new(format).is_err())
            .expect("some format has no encoding codec");

        let refused = convert_nearest(&host_rows(256), &unsupported);

        assert!(matches!(
            refused,
            Err(NumericError::UnsupportedEncode { .. })
        ));
    }

    #[test]
    fn convert_streams_a_run_larger_than_the_window_as_that_window_repeated() {
        let target = encodable_blocks().remove(0);
        let block = usize::from(target.elements_per_block());
        let window = PackedRows::window(1, block);
        let rows = host_rows(window * 2 + block);

        let whole = convert_nearest(&rows, &target).expect("converts");

        let mut stitched = PackedRows::new(&target).expect("new");
        let mut start = 0;
        while start < rows.elements() {
            let len = window.min(rows.elements() - start);
            let mut piece = PackedRows::new(rows.format()).expect("new");
            piece.extend_from(&rows, start, len).expect("slice");
            let converted = convert_nearest(&piece, &target).expect("converts");
            stitched.extend_from(&converted, 0, len).expect("append");
            start += len;
        }
        assert!(rows.elements() > window);
        assert_eq!(whole, stitched);
    }

    #[test]
    fn the_window_is_a_whole_number_of_both_formats_blocks() {
        let window = PackedRows::window(3, 256);

        assert_eq!(window % 3, 0);
        assert_eq!(window % 256, 0);
        assert!(window >= 768);
    }
}
