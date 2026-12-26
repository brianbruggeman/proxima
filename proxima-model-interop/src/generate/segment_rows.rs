//! Per-session row storage for a segment with a fixed number of cache edges.
//! The host and placed forms use identical output roots and write offsets.
use super::*;

type Edge = (&'static str, NodeId, usize);

impl<const N: usize> SegmentRows<proxima_numeric::decode::HostElement, N> {
    /// Borrow the immutable checkpoint once. Placed execution writes straight
    /// into the segment buffers. Host execution needs writable suffix space.
    pub(super) fn restore_host_prefix(
        &mut self,
        planes: &[Vec<proxima_numeric::decode::HostElement>; N],
        host_count: usize,
    ) -> Result<(), InteropError> {
        for (dst, rows) in self.host.iter_mut().zip(planes).take(host_count) {
            dst.clear();
            dst.extend_from_slice(rows);
        }
        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
        for ((_, buffer, _), rows) in self.buffers.iter().zip(planes).skip(host_count) {
            omega::try_write_placed_buffer_host(buffer, 0, rows)?;
        }
        Ok(())
    }
}

pub(super) struct SegmentRows<T, const N: usize> {
    pub(super) host: [Vec<T>; N],
    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
    buffers: arrayvec::ArrayVec<(NodeId, PlacedBuffer, usize), N>,
    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
    capacity: usize,
    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
    last_row: Option<(PlacedBuffer, usize)>,
}

#[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
fn geometry() -> InteropError {
    InteropError::InvalidRecurrentConfig {
        reason: "invalid segment cache geometry",
    }
}

impl<T, const N: usize> Default for SegmentRows<T, N> {
    fn default() -> Self {
        Self {
            host: core::array::from_fn(|_| Vec::new()),
            #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
            buffers: arrayvec::ArrayVec::new(),
            #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
            capacity: 0,
            #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
            last_row: None,
        }
    }
}

pub(super) struct SegmentCall<'a, const N: usize> {
    pub program: &'a [Op],
    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
    pub graph_hash: u64,
    pub edges: &'a [Edge; N],
    pub start: usize,
    pub count: usize,
    pub extent: usize,
    pub outputs: &'a [NodeId],
    pub resident: &'a BTreeSet<&'a str>,
    /// Input, output and row width of a transient edge between adjacent
    /// segments. The producer writes all rows and the consumer reads the last.
    pub link: Option<(NodeId, NodeId, usize)>,
}

impl<T, const N: usize> SegmentRows<T, N> {
    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
    pub(super) fn prepare(
        &mut self,
        runtime: &BackendRuntime,
        call: &SegmentCall<'_, N>,
        capacity: usize,
        bucket: usize,
    ) -> Result<usize, InteropError> {
        if !runtime.retains_handoffs() {
            return Ok(N);
        }
        let required = call
            .start
            .checked_add(call.count)
            .ok_or_else(geometry)?
            .max(call.extent);
        if self.buffers.is_empty() {
            let capacity = capacity
                .max(required)
                .checked_next_multiple_of(bucket.max(1))
                .ok_or_else(geometry)?;
            let mut buffers = arrayvec::ArrayVec::new();
            for &(name, _, width) in call.edges {
                let (input, dtype) = call
                    .program
                    .iter()
                    .enumerate()
                    .find_map(|(i, op)| {
                        let Op::Input { dtype, .. } = op else {
                            return None;
                        };
                        (op.name() == Some(name)).then_some((i, *dtype))
                    })
                    .ok_or_else(geometry)?;
                if !dtype.is_float() || dtype.size_bytes() != size_of::<T>() {
                    return Err(geometry());
                }
                let input = u32::try_from(input).map_err(|_| geometry())?;
                let stride = width.checked_mul(dtype.size_bytes()).ok_or_else(geometry)?;
                let bytes = capacity.checked_mul(stride).ok_or_else(geometry)?;
                let buffer = allocate_placed_buffer(bytes)?;
                omega::zero_placed_buffer(&buffer, bytes)?;
                buffers.push((NodeId(input), buffer, stride));
            }
            self.buffers = buffers;
            self.capacity = capacity;
        }
        if required > self.capacity {
            return Err(geometry());
        }
        if let Some((_, output, width)) = call.link {
            if call.outputs.contains(&output) {
                let stride = width.checked_mul(size_of::<T>()).ok_or_else(geometry)?;
                let bytes = call.count.checked_mul(stride).ok_or_else(geometry)?;
                let offset = bytes.checked_sub(stride).ok_or_else(geometry)?;
                if let Some((buffer, previous)) = self.last_row.as_mut()
                    && omega::placed_buffer_len(buffer) >= bytes
                {
                    *previous = offset;
                } else {
                    self.last_row = Some((allocate_placed_buffer(bytes)?, offset));
                }
            } else if call.count != 1 || self.last_row.is_none() {
                return Err(geometry());
            }
        }
        Ok(0)
    }

    #[cfg(not(all(feature = "metal-output-placement", target_os = "macos")))]
    pub(super) fn prepare(
        &mut self,
        _: &BackendRuntime,
        _: &SegmentCall<'_, N>,
        _: usize,
        _: usize,
    ) -> Result<usize, InteropError> {
        Ok(N)
    }

    pub(super) fn evaluate<const SLOTS: usize>(
        &self,
        runtime: &mut BackendRuntime,
        call: &SegmentCall<'_, N>,
        named: &[(&str, QuantizedBlock<'_>)],
    ) -> Result<Evaluated, InteropError> {
        let symbols = crate::lowering::symbols::reserved(call.count, call.extent);
        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
        if !self.buffers.is_empty() {
            const { assert!(SLOTS > N) }
            let mut inputs = arrayvec::ArrayVec::<_, SLOTS>::new();
            let mut writes = arrayvec::ArrayVec::<_, SLOTS>::new();
            for ((input, buffer, stride), &(_, root, _)) in self.buffers.iter().zip(call.edges) {
                inputs.push((*input, buffer, 0));
                if call.outputs.contains(&root) {
                    writes.push((root, buffer, call.start * stride));
                }
            }
            if let Some((input, output, _)) = call.link {
                let (buffer, offset) = self.last_row.as_ref().ok_or_else(geometry)?;
                if call.outputs.contains(&output) {
                    writes.push((output, buffer, 0));
                } else {
                    inputs.push((input, buffer, *offset));
                }
            }
            return runtime.evaluate_segment_with_placements_keyed(
                (resident_plans::SegmentKey::Graph(call.graph_hash), call.program),
                &symbols,
                named,
                call.outputs,
                call.resident,
                &SegmentMetalBindings {
                    input_placements: &inputs,
                    output_placements: &writes,
                    expert_sources: &Default::default(),
                },
            );
        }
        runtime.evaluate_segment(
            call.program,
            &symbols,
            named,
            call.outputs,
            call.resident,
            None,
        )
    }
}

#[cfg(all(test, feature = "metal-output-placement", target_os = "macos"))]
#[test]
#[allow(clippy::expect_used)]
fn shorter_segment_reuses_the_buffer_and_selects_its_own_last_row() {
    let runtime = BackendRuntime::new(&ServingConfig {
        gpu_layers: crate::GPU_LAYERS_ALL,
        ..ServingConfig::default()
    });
    let mut rows = SegmentRows::<HostElement, 1>::default();
    let program = [Op::Input {
        name: Some("cache".into()),
        dtype: proxima_numeric::NumericFormat::host_element().to_dtype().expect("host type"),
        shape: vec![Extent::Symbolic(0)],
    }];
    let mut call = SegmentCall {
        program: &program,
        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
        graph_hash: program_hash(&program),
        edges: &[("cache", NodeId(1), 1)],
        start: 0,
        count: 1,
        extent: 1,
        outputs: &[],
        resident: &BTreeSet::new(),
        link: Some((NodeId(2), NodeId(3), 4)),
    };
    let mut prepare = |call: &SegmentCall<'_, 1>| {
        rows.prepare(&runtime, call, 8, 1)?;
        let (buffer, offset) = rows.last_row.as_ref().expect("device edge");
        Ok::<_, InteropError>((core::ptr::from_ref(&**buffer), *offset))
    };
    assert!(prepare(&call).is_err());
    call.outputs = &[NodeId(3)];
    call.count = 5;
    let (first, offset) = prepare(&call).expect("producer");
    let stride = 4 * size_of::<HostElement>();
    assert_eq!(offset, 4 * stride);
    call.count = 2;
    let (second, offset) = prepare(&call).expect("short producer");
    assert!(core::ptr::eq(first, second));
    assert_eq!(offset, stride);
    call.count = 1;
    call.outputs = &[];
    assert_eq!(prepare(&call).expect("consumer").1, stride);
}

#[cfg(test)]
#[test]
fn host_segment_borrows_a_checkpoint_again_after_mutating_the_suffix() {
    let planes = [vec![1., 2.], vec![3., 4.]];
    let mut segment = SegmentRows::default();
    for _ in 0..2 {
        assert!(segment.restore_host_prefix(&planes, planes.len()).is_ok());
        assert_eq!(segment.host, planes);
        segment.host[0].fill(0.);
        segment.host[1].push(5.);
    }
    assert_eq!(planes[0], [1., 2.]);
    assert_eq!(planes[1], [3., 4.]);
}
