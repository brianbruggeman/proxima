//! Resolve storage with the same NumericFormat that writes the KV rows.
//! A typed load is an optimization. Other encodings keep the complete
//! description, including scale fields and level tables, for packed reads.
use proxima_numeric::{FloatLayout, FormatCodec, NumericFormat};

#[derive(Clone, Copy)]
pub(crate) struct CacheLayout(pub(crate) NumericFormat);

impl CacheLayout {
    pub(crate) fn lower(format: &NumericFormat) -> Result<Self, &'static str> {
        let codec = FormatCodec::for_format(format).ok_or("no host codec resolves the layout")?;
        if !codec.can_encode() {
            return Err("the host codec has no encode, so the device cache cannot be filled");
        }
        Ok(Self(*format))
    }

    pub(crate) fn scalar(self) -> Option<FloatLayout> {
        let NumericFormat::Scalar(layout) = self.0 else {
            return None;
        };
        matches!(layout.width(), 8 | 16 | 32).then_some(layout)
    }
}
