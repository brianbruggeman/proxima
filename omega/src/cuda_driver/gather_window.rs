//! Stage only the selected packed rows when all weights cannot fit on the
//! device. Keep their original offsets so emitted gathers and faults agree.
use super::*;
use crate::lowering::gather_window::GatherWindow;

pub(super) fn plan(
    nodes: &[NodeId],
    blocks: &[QuantizedBlock<'_>],
    resolved: &[BoundOp],
    outputs: &[NodeId],
    capacity: usize,
) -> BTreeMap<NodeId, usize> {
    let mut streamed = BTreeMap::new();
    let total = blocks
        .iter()
        .fold(0usize, |sum, b| sum.saturating_add(block_length(b)));
    if total <= capacity {
        return streamed;
    }
    for (slot, (&node, block)) in nodes.iter().zip(blocks).enumerate() {
        let QuantizedBlock::Packed { codec, bytes, .. } = block else {
            continue;
        };
        if outputs.contains(&node) {
            continue;
        }
        let mut seen = false;
        let valid = resolved.iter().all(|op| {
            op.all_read_sources().all(|operand| {
                if operand.0 != node {
                    return true;
                }
                seen = true;
                GatherWindow::lower(operand, &op.extents, *codec, bytes.len()).is_some()
            })
        });
        if seen && valid {
            streamed.insert(node, slot);
        }
    }
    streamed
}

#[derive(Debug)]
pub(super) struct Windows<R: GpuRuntime> {
    free: Vec<Arc<R::Buffer<u8>>>,
    indices: Option<(NodeId, Vec<f32>)>,
}

impl<R: GpuRuntime> Default for Windows<R> {
    fn default() -> Self {
        Self {
            free: Vec::new(),
            indices: None,
        }
    }
}

impl<R: GpuRuntime> Windows<R>
where
    CudaDriverError: From<R::Error> + From<R::BuildError>,
{
    pub(super) fn stage(
        &mut self,
        driver: &CudaDriver<R>,
        arena: &mut CudaF32Arena<R>,
        bound: &BoundOp,
        blocks: &[QuantizedBlock<'_>],
    ) -> Result<(), CudaDriverError> {
        for operand in bound.all_read_sources() {
            let node = operand.0;
            let Some(&slot) = arena.streamed.get(&node) else {
                continue;
            };
            let changed = || CudaDriverError::InputContractChanged {
                node,
                reason: "packed gather no longer addresses independent rows",
            };
            let QuantizedBlock::Packed { bytes, codec, .. } = &blocks[slot] else {
                return Err(changed());
            };
            let window = GatherWindow::lower(operand, &bound.extents, *codec, bytes.len())
                .ok_or_else(changed)?;
            let Some(CudaGraphBuffer::Activation(index)) = arena.buffers.get(&window.indices)
            else {
                return Err(CudaDriverError::MissingBuffer(window.indices));
            };
            if self.indices.as_ref().map(|v| v.0) != Some(window.indices) {
                // The same scalar conversion as an ordinary device readback,
                // including the emitter's word representation of integer IDs.
                let mut rows = driver.download_values::<f32>(index.dtype, &index.bytes)?;
                rows.sort_unstable_by(f32::total_cmp);
                rows.dedup();
                self.indices = Some((window.indices, rows));
            }
            let (_, rows) = self.indices.as_ref().ok_or_else(changed)?;
            if !arena.buffers.contains_key(&node) {
                let buffer = match self.free.pop() {
                    Some(b) if R::len(&b) >= bytes.len() => b,
                    _ => {
                        arena.allocations += 1;
                        Arc::new(driver.alloc_bytes(bytes.len())?)
                    }
                };
                arena.buffers.insert(node, CudaGraphBuffer::Bytes(buffer));
            }
            let Some(CudaGraphBuffer::Bytes(storage)) = arena.buffers.get_mut(&node) else {
                return Err(changed());
            };
            let buffer = Arc::get_mut(storage).ok_or_else(changed)?;
            for &value in rows {
                let row = value as usize;
                // Invalid indices must still take the kernel's ordinary fault path.
                let Some(offset) = window.offset(row) else {
                    continue;
                };
                let source = &bytes[offset..offset + window.stride];
                driver.runtime.upload_at(source, buffer, offset)?;
                driver
                    .packed_upload_bytes
                    .fetch_add(source.len() as u64, Ordering::Relaxed);
                driver.graph_uploads.fetch_add(1, Ordering::Relaxed);
                crate::backend::record_block_copied(source.len() as u64);
            }
        }
        Ok(())
    }

    pub(super) fn retire(&mut self, arena: &mut CudaF32Arena<R>, bound: &BoundOp) {
        // Uploads and launches are ordered by the same stream.
        for (node, ..) in bound.all_read_sources() {
            if arena.streamed.contains_key(node)
                && let Some(CudaGraphBuffer::Bytes(b)) = arena.buffers.remove(node)
            {
                self.free.push(b);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proxima_tensor::{Extent, IndexMap, ScalarOp, append, projection};
    #[test]
    #[ignore = "requires a CUDA device"]
    fn sparse_gather_matches_full_upload_on_device() {
        let driver = CudaDriver::new(0).expect("device");
        let format = Codec::Q4_0;
        let width = usize::from(format.elements_per_block());
        let rows = 16;
        let program = embedding_lookup_program(rows as u32, width as u32, 4);
        let values: Vec<f32> = (0..width * rows).map(|v| (v % 31) as f32).collect();
        let mut packed = vec![0u8; format.packed_len(values.len()).unwrap()];
        proxima_numeric::FormatCodec::for_format(&format)
            .unwrap()
            .encode(&values, &mut packed)
            .unwrap();
        let table = QuantizedBlock::Packed {
            codec: format,
            bytes: &packed,
        };
        let named = [
            ("table", table),
            ("ids", QuantizedBlock::Int32(&[1, 15, 1, 0])),
        ];
        let mut full = driver
            .plan(&program, &[], &[], NumericPolicy::default(), &named)
            .unwrap();
        let mut sparse = driver
            .plan(&program, &[], &[], NumericPolicy::default(), &named)
            .unwrap();
        let blocks = resolve_named_blocks(&program, &named).unwrap();
        sparse.arena.streamed = plan(
            &sparse.block_nodes,
            &blocks,
            &sparse.resolved,
            &sparse.outputs,
            0,
        );
        assert_eq!(sparse.arena.streamed.len(), 1);
        for ids in [[1, 15, 1, 0], [5, 7, 6, 6]] {
            let named = [("table", table), ("ids", QuantizedBlock::Int32(&ids))];
            let expected = full.execute_named(&named, None).unwrap();
            let before = driver.packed_upload_bytes();
            let actual = sparse.execute_named(&named, None).unwrap();
            assert_eq!(expected.root(), actual.root());
            assert_eq!(
                driver.packed_upload_bytes() - before,
                3 * u64::from(format.bytes_per_block())
            );
        }
        let bad = [
            ("table", table),
            ("ids", QuantizedBlock::Int32(&[0, 99, 0, 0])),
        ];
        assert!(matches!(
            sparse.execute_named(&bad, None),
            Err(CudaDriverError::GatherIndexOutOfRange { .. })
        ));
    }
    fn embedding_lookup_program(vocab: u32, dim: u32, seq: u32) -> Vec<Op> {
        use proxima_tensor::{AxisIndex, AxisTerm, IndexPattern};

        let mut program = Vec::new();
        let table = append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: vec![Extent::Static(vocab), Extent::Static(dim)],
                name: Some("table".into()),
            },
        );
        let ids = append(
            &mut program,
            Op::Input {
                dtype: DType::INT32,
                shape: vec![Extent::Static(seq)],
                name: Some("ids".into()),
            },
        );
        let gathered_map = IndexMap::Computed {
            indices: ids,
            index_map: projection(2, &[0]),
            base: IndexPattern {
                iter_rank: 2,
                axes: vec![
                    AxisIndex::default(),
                    AxisIndex {
                        terms: vec![AxisTerm::projection(1)].into(),
                        offset: 0,
                        len: None,
                    },
                ],
            },
            gathered_dim: 0,
        };
        append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Identity,
                operands: vec![(table, gathered_map)],
                name: None,
            },
        );
        program
    }
}
