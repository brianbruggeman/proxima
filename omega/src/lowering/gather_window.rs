//! A packed gather can use a temporary device window if every address for
//! one lookup stays inside a whole, independently encoded row.
use super::Codec;
use proxima_tensor::{BoundOperand, NodeId};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GatherWindow {
    pub indices: NodeId,
    pub stride: usize,
    pub rows: usize,
}

impl GatherWindow {
    pub fn lower(
        operand: &BoundOperand,
        extents: &[u64],
        codec: Codec,
        bytes: usize,
    ) -> Option<Self> {
        let (_, layout, lookup, format) = operand;
        let lookup = lookup.as_ref()?;
        let elements = usize::try_from(lookup.element_stride).ok()?;
        let rows = usize::try_from(lookup.extent).ok()?;
        let stride = codec.packed_len(elements)?;
        if stride == 0
            || rows == 0
            || stride.checked_mul(rows)? != bytes
            || *format != Some(codec)
            || layout.strides.len() != extents.len()
            || layout.base < 0
            || layout.strides.iter().any(|&s| s < 0)
            || layout.reach(extents)? >= elements as u64
        {
            return None;
        }
        Some(Self {
            indices: lookup.indices,
            stride,
            rows,
        })
    }

    pub fn offset(self, row: usize) -> Option<usize> {
        (row < self.rows).then(|| row * self.stride)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proxima_tensor::{Layout, Lookup};

    #[test]
    fn only_independently_addressable_rows_are_streamed() {
        let codec = Codec::every()
            .find(|c| {
                c.elements_per_block() > 1 && proxima_numeric::FormatCodec::for_format(c).is_some()
            })
            .expect("encodable packed block");
        let row = i64::from(codec.elements_per_block());
        let len = usize::from(codec.bytes_per_block());
        let layout = Layout {
            base: 0,
            strides: [1].into_iter().collect(),
        };
        let mut operand = (
            NodeId(1),
            layout.clone(),
            Some(Lookup {
                indices: NodeId(2),
                index_layout: layout,
                element_stride: row,
                extent: 3,
            }),
            Some(codec),
        );
        let lower = |op: &BoundOperand, width, size| GatherWindow::lower(op, &[width], codec, size);
        let window = lower(&operand, row as u64, len * 3).expect("whole rows");
        assert_eq!(window.offset(2), Some(len * 2));
        assert_eq!(window.offset(3), None);
        assert!(lower(&operand, row as u64 + 1, len * 3).is_none());
        assert!(lower(&operand, row as u64, len * 3 - 1).is_none());
        operand.1.base = 1;
        assert!(lower(&operand, row as u64, len * 3).is_none());
        operand.2 = None;
        assert!(lower(&operand, 1, len * 3).is_none());
    }
}
