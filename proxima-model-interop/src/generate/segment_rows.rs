//! Per-session row storage for a segment with a fixed number of cache edges.
//! The host and placed forms use identical output roots and write offsets.
use super::*;

type Edge = (&'static str, NodeId, usize);

pub(super) struct SegmentRows<T, const N: usize> {
    pub(super) host: [Vec<T>; N],
    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
    buffers: arrayvec::ArrayVec<(NodeId, PlacedBuffer, usize), N>,
    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
    capacity: usize,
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
        }
    }
}

pub(super) struct SegmentCall<'a, const N: usize> {
    pub program: &'a [Op],
    pub edges: &'a [Edge; N],
    pub start: usize,
    pub count: usize,
    pub extent: usize,
    pub outputs: &'a [NodeId],
    pub resident: &'a BTreeSet<&'a str>,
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

    pub(super) fn evaluate(
        &self,
        runtime: &mut BackendRuntime,
        call: &SegmentCall<'_, N>,
        named: &[(&str, QuantizedBlock<'_>)],
    ) -> Result<Evaluated, InteropError> {
        let symbols = crate::lowering::symbols::reserved(call.count, call.extent);
        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
        if !self.buffers.is_empty() {
            let mut inputs = arrayvec::ArrayVec::<_, N>::new();
            let mut writes = arrayvec::ArrayVec::<_, N>::new();
            for ((input, buffer, stride), &(_, root, _)) in self.buffers.iter().zip(call.edges) {
                inputs.push((*input, buffer, 0));
                if call.outputs.contains(&root) {
                    writes.push((root, buffer, call.start * stride));
                }
            }
            return runtime.evaluate_segment_with_placements_keyed(
                (call.program.as_ptr() as usize, call.program),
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
