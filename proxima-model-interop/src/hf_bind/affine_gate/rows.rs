//! Numbered affine matrices form a logical row space. Only metadata is
//! retained alongside the borrowed planes. No payload is joined at load.
use super::*;

#[cfg(all(feature = "gpu", feature = "proxima-storage", unix))]
mod pages;

const PART: &[u8] = b".shards.";

struct Part<'f> {
    start: usize,
    codes: &'f [u8],
    groups: Groups<'f>,
}

/// A validated directory table. The packed result uses the same numeric
/// layout as a whole-matrix bind, in the order requested by the caller.
pub struct AffineRows<'f> {
    #[cfg(all(feature = "gpu", feature = "proxima-storage", unix))]
    pages: pages::Pages<'f>,
    parts: Vec<Part<'f>>,
    rows: usize,
    row_bytes: usize,
    layout: BlockLayout,
}

impl<'f> AffineRows<'f> {
    /// Resolve numbered parts by exact module prefix, independent of file order.
    ///
    /// # Errors
    /// Refuses gaps, duplicates, incompatible planes and incorrect logical extents.
    pub async fn bind(
        shards: &[HfShard<'f>],
        module: &[u8],
        rows: u32,
        columns: u32,
    ) -> Result<Self, InteropError> {
        let invalid = |reason| InteropError::AffineShapeMismatch {
            rows: rows as usize,
            columns: columns as usize,
            reason,
        };
        let mut parts = Vec::new();
        for (manifest, file_bytes, data_start) in shards {
            let gate = ReadGate { manifest, file_bytes, data_start: *data_start, shards };
            for entry in &manifest.tensors {
                let Some(digits) = entry.name.as_bytes().strip_prefix(module)
                    .and_then(|tail| tail.strip_prefix(PART))
                    .and_then(|tail| tail.strip_suffix(WEIGHT))
                else { continue };
                if digits.is_empty() || (digits.len() > 1 && digits[0] == b'0') {
                    return Err(invalid("invalid affine part number"));
                }
                let number = digits.iter().try_fold(0usize, |n, &d| {
                    let digit = d.checked_sub(b'0').filter(|&v| v < 10)?;
                    n.checked_mul(10)?.checked_add(usize::from(digit))
                }).ok_or_else(|| invalid("invalid affine part number"))?;
                let [height, _] = entry.shape.as_slice() else {
                    return Err(invalid("expected matrix parts"));
                };
                let height = u32::try_from(*height).map_err(|_| invalid("oversized part"))?;
                let shape = [Extent::Static(height), Extent::Static(columns)];
                let view = gate.call(Request {
                    folded: false,
                    leaf: &entry.name, shape: &shape, role: Role::Gathered, entry, part: None,
                }).await?;
                let groups = view.affine.ok_or_else(|| invalid("expected affine codes"))?;
                parts.push(Part { start: number, codes: view.bytes, groups });
            }
        }
        parts.sort_unstable_by_key(|p| p.start);
        let layout = parts.first().ok_or_else(|| invalid("missing affine table"))?.groups.layout;
        let per_row = columns as usize / usize::from(layout.elements);
        let mut total = 0usize;
        for (index, part) in parts.iter_mut().enumerate() {
            if part.start != index || part.groups.layout != layout {
                return Err(invalid("missing, repeated or incompatible affine part"));
            }
            part.start = total;
            let height = part.groups.scales.len() / part.groups.width / per_row;
            total = total.checked_add(height).ok_or_else(|| invalid("row count overflow"))?;
        }
        if total != rows as usize {
            return Err(invalid("affine table height differs from descriptor"));
        }
        let row_bytes = per_row.checked_mul(usize::from(layout.block_bytes))
            .ok_or_else(|| invalid("packed row length overflow"))?;
        Ok(Self {
            parts, rows: total, row_bytes, layout,
            #[cfg(all(feature = "gpu", feature = "proxima-storage", unix))]
            pages: Default::default(),
        })
    }

    /// Packed bytes needed for one selected row.
    #[must_use]
    pub const fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    pub(crate) fn dimensions(&self) -> (usize, usize) {
        (self.rows, self.row_bytes / usize::from(self.layout.block_bytes) * usize::from(self.layout.elements))
    }

    /// Partition borrowed descriptors into device and row-only files, in
    /// that order. Mixed files stay in the device budget in full. Only exact
    /// source slices already owned by this row plan qualify for exclusion.
    /// The caller retains the row plan for every gather in the lowered graph.
    pub fn partition_shards<'s>(
        &self,
        shards: &'s mut [HfShard<'f>],
    ) -> (&'s [HfShard<'f>], &'s [HfShard<'f>]) {
        let mut device = 0;
        for i in 0..shards.len() {
            let (manifest, file, offset) = &shards[i];
            let only_rows = !manifest.tensors.is_empty() && manifest.tensors.iter().all(|entry| {
                let Ok(bytes) = tensor_bytes(file, *offset, entry) else { return false };
                !bytes.is_empty() && self.parts.iter().any(|part| {
                    [part.codes, part.groups.scales, part.groups.biases]
                        .into_iter().any(|plane| core::ptr::eq(plane, bytes))
                })
            });
            if !only_rows {
                shards.swap(i, device);
                device += 1;
            }
        }
        shards.split_at(device)
    }

    /// Validate the entire request before writing any bytes. The result
    /// borrows only caller scratch and can be bound on any target.
    pub fn gather<'a>(&'a self) -> impl Pipe<
        In = (&'a [i32], &'a mut [u8]), Out = QuantizedBlock<'a>, Err = InteropError,
    > {
        Gather(self)
    }
}

struct Gather<'a, 'f>(&'a AffineRows<'f>);

impl<'a> Pipe for Gather<'a, '_> {
    type In = (&'a [i32], &'a mut [u8]);
    type Out = QuantizedBlock<'a>;
    type Err = InteropError;

    async fn call(&self, (ids, out): Self::In) -> Result<Self::Out, Self::Err> {
        let table = self.0;
        let block = usize::from(table.layout.block_bytes);
        let groups = table.row_bytes / block;
        if ids.len().checked_mul(table.row_bytes) != Some(out.len())
            || ids.iter().any(|&id| id < 0 || id as usize >= table.rows)
        {
            return Err(InteropError::AffineShapeMismatch {
                rows: table.rows,
                columns: groups * usize::from(table.layout.elements),
                reason: "invalid affine row or destination length",
            });
        }
        for (&id, row) in ids.iter().zip(out.chunks_exact_mut(table.row_bytes)) {
            let index = table.parts.partition_point(|p| p.start <= id as usize);
            let part = &table.parts[index - 1];
            let first = (id as usize - part.start) * groups;
            for (i, mut dst) in row.chunks_exact_mut(block).enumerate() {
                for plane in part.groups.block_parts(part.codes, first + i) {
                    let (head, tail) = dst.split_at_mut(plane.len());
                    head.copy_from_slice(plane);
                    dst = tail;
                }
            }
        }
        Ok(QuantizedBlock::Packed { codec: Codec::Block(table.layout), bytes: out })
    }
}
