//! Committed pooled index rows follow the ordinary attention prefix. A
//! checkpoint needs only the open sum, since completed keys are append-only.
use super::{InteropError, LayerCacheState, NodeId, PrefixState};
use alloc::{boxed::Box, vec::Vec};
use proxima_numeric::{NumericFormat, PackedRows, decode::HostElement};
use proxima_primitives::pipe::Pipe;
use proxima_tensor::spec::IndexUpdates;

#[derive(Clone)]
pub(super) struct IndexCache {
    keys: PackedRows,
    sum: Vec<HostElement>,
    width: usize,
    channels: usize,
    position: usize,
}

pub(super) struct IndexMark {
    pub(super) layer: usize,
    sum: Box<[HostElement]>,
    elements: usize,
    width: usize,
    channels: usize,
}

fn mismatch() -> InteropError {
    InteropError::InvalidRecurrentConfig {
        reason: "pooled index rows disagree with the attention prefix",
    }
}

impl IndexCache {
    pub(super) fn byte_len(&self) -> usize {
        size_of::<Self>() + self.keys.capacity_bytes() + self.sum.capacity() * size_of::<HostElement>()
    }

    pub(super) fn mark(&self, layer: usize, position: usize) -> Option<IndexMark> {
        (self.position == position).then(|| IndexMark {
            layer,
            sum: self.sum.as_slice().into(),
            elements: self.keys.elements(),
            width: self.width,
            channels: self.channels,
        })
    }

    fn new(format: &NumericFormat, channels: usize, width: usize) -> Result<Self, InteropError> {
        Ok(Self {
            keys: PackedRows::new(format)?,
            sum: Vec::with_capacity(channels),
            channels,
            width,
            position: 0,
        })
    }

    fn stage<'a>(
        &mut self,
        position: usize,
        keys: impl Iterator<Item = Result<&'a [HostElement], InteropError>>,
        sum: Option<&[HostElement]>,
    ) -> Result<(), InteropError> {
        if position <= self.position
            || sum.is_some() == position.is_multiple_of(self.width)
            || sum.is_some_and(|row| row.len() != self.channels)
        {
            return Err(mismatch());
        }
        let mark = self.keys.elements();
        for key in keys {
            let write = key.and_then(|row| {
                if row.len() != self.channels {
                    return Err(mismatch());
                }
                self.keys.extend(row)?;
                Ok(())
            });
            if let Err(error) = write {
                self.keys.truncate(mark)?;
                return Err(error);
            }
        }
        Ok(())
    }

    fn finish(&mut self, position: usize, sum: Option<&[HostElement]>) {
        self.sum.clear();
        if let Some(sum) = sum {
            self.sum.extend_from_slice(sum);
        }
        self.position = position;
    }
}

impl IndexMark {
    pub(super) fn bytes(&self) -> usize {
        size_of::<Self>() + size_of_val(self.sum.as_ref())
    }

    pub(super) fn restore(&self, state: &mut PrefixState, position: usize) -> Result<(), InteropError> {
        let Some(LayerCacheState::DenseAttention(layer)) = state.layer_caches.get_mut(self.layer) else {
            return Err(mismatch());
        };
        let cache = layer.index.as_mut().ok_or_else(mismatch)?;
        if self.width != cache.width || self.channels != cache.channels
            || self.elements > cache.keys.elements() || position > cache.position
        {
            return Err(mismatch());
        }
        cache.keys.truncate(self.elements)?;
        cache.sum.clear();
        cache.sum.extend_from_slice(&self.sum);
        cache.position = position;
        Ok(())
    }
}

impl PrefixState {
    /// Borrow completed keys and the partial raw sum for the next graph.
    /// No key is exposed across a position mismatch.
    #[must_use]
    pub fn pooled_history(&self, layer: usize) -> Option<(&PackedRows, &[HostElement])> {
        let LayerCacheState::DenseAttention(cache) = self.layer_caches.get(layer)? else {
            return None;
        };
        let index = cache.index.as_ref()?;
        (index.position == self.cached_len).then_some((&index.keys, index.sum.as_slice()))
    }

    /// Commit only the index outputs for the delivered prefix after the
    /// ordinary cache has accepted its rows. No rejected root is read.
    ///
    /// # Errors
    /// Refuses stale steps, absent outputs, changes of format or geometry,
    /// and rows not representable by the selected numeric codec.
    pub async fn commit_pooled_history<'a, const ROWS: usize>(
        &mut self,
        layer: usize,
        updates: &IndexUpdates<ROWS>,
        delivered: usize,
        format: &NumericFormat,
        mut read: impl FnMut(NodeId) -> Option<&'a [HostElement]>,
    ) -> Result<(), InteropError> {
        let (past, width) = updates.origin();
        let Some(LayerCacheState::DenseAttention(cache)) = self.layer_caches.get_mut(layer) else {
            return Err(mismatch());
        };
        if past.checked_add(delivered) != Some(self.cached_len)
            || cache.index.as_ref().map_or(past != 0, |index| {
                index.width != width || index.position != past || index.keys.format() != format
            })
        {
            return Err(mismatch());
        }
        if delivered == 0 {
            return Ok(());
        }
        let mut row = |node| read(node).ok_or(InteropError::MissingEvaluatedNode { node });
        let (mut accepted, tail) = updates.stream().call(delivered).await?;
        let key = accepted.next().map(&mut row).transpose()?;
        let sum = tail.map(&mut row).transpose()?;
        let keys = key.into_iter().map(Ok).chain(accepted.map(row));
        if let Some(index) = &mut cache.index {
            index.stage(self.cached_len, keys, sum)?;
            index.finish(self.cached_len, sum);
            return Ok(());
        }
        let channels = key.or(sum).filter(|r| !r.is_empty()).ok_or_else(mismatch)?.len();
        let mut index = IndexCache::new(format, channels, width)?;
        index.stage(self.cached_len, keys, sum)?;
        index.finish(self.cached_len, sum);
        cache.index = Some(Box::new(index));
        Ok(())
    }
}

use super::{PositionPlan, RopeScaling, host_from_u32};
use crate::recurrent_routed_interval::{IndexPorts, RecurrentRoutedIntervalHparams};
use proxima_tensor::{Op, QuantizedBlock, spec::ForwardProgram};

/// A position-specialized graph with immutable rotary operands and live
/// prefix bindings. No prompt data is retained by the compiled window.
pub struct IndexedWindow<const ROWS: usize> {
    forward: ForwardProgram,
    ports: Vec<(usize, IndexPorts)>,
    updates: Vec<(usize, IndexUpdates<ROWS>)>,
    past: usize,
    channels: usize,
    width: usize,
    epsilon: [HostElement; 1],
    scale: [HostElement; 1],
    partner: Vec<i32>,
    cosine: Vec<HostElement>,
    signed_sine: Vec<HostElement>,
}

impl<const ROWS: usize> IndexedWindow<ROWS> {
    /// Compile once for a prefix length. Use the same scaling and optional
    /// per-pair divisors as the trunk. Only the leading rotary channels mix.
    pub fn compile(
        h: &RecurrentRoutedIntervalHparams,
        past: usize,
        scaling: RopeScaling,
        factors: Option<&[HostElement]>,
    ) -> Result<Self, InteropError> {
        let index = h.indexer.ok_or_else(mismatch)?;
        let heads = index.heads.ok_or_else(mismatch)? as usize;
        let dim = index.channels.ok_or_else(mismatch)?;
        let channels = dim as usize;
        let rotary = h.rope_dims as usize;
        let width = index.pool.width();
        if rotary > channels || !rotary.is_multiple_of(2) || channels > i32::MAX as usize {
            return Err(mismatch());
        }
        let mut ports = Vec::new();
        let mut updates = Vec::new();
        let forward = h.indexed_with_ports(
            past,
            NumericFormat::host_element().to_dtype().ok_or_else(mismatch)?,
            proxima_tensor::cpu::TypedBuffer::Int32(Vec::new()).dtype(),
            |layer, nodes| ports.push((layer as usize, nodes)),
            |layer, roots| updates.push((layer as usize, roots)),
        )?;
        if ports.is_empty() || ports.len() != updates.len() {
            return Err(mismatch());
        }
        let plan = PositionPlan::new(h.rope_dims, h.rope_freq_base, h.rms_epsilon, scaling);
        let half = rotary / 2;
        let mut partner = Vec::with_capacity(channels);
        partner.extend((0..channels).map(|i| {
            let other = if i < half { i + half } else if i < rotary { i - half } else { i };
            other as i32
        }));
        let size = ROWS.checked_mul(heads).and_then(|n| n.checked_add(1))
            .and_then(|n| n.checked_mul(channels)).ok_or_else(mismatch)?;
        let mut cosine = alloc::vec![1.; size];
        let mut signed_sine = alloc::vec![0.; size];
        // Row zero belongs to the open key pool. Rotate later keys at their
        // first query position, as recorded by the common projection graph.
        let mut rotate = |offset: usize, position: usize| {
            plan.rotary_row(position, factors, |pair, c, s| {
                let a = offset + pair;
                let b = a + half;
                cosine[a] = c;
                cosine[b] = c;
                signed_sine[a] = -s;
                signed_sine[b] = s;
            });
        };
        rotate(0, past - past % width);
        for row in 0..ROWS {
            rotate((1 + row * heads) * channels, past + row);
        }
        for table in [&mut cosine, &mut signed_sine] {
            for row in table[channels..].chunks_exact_mut(heads * channels) {
                let (first, remaining) = row.split_at_mut(channels);
                for head in remaining.chunks_exact_mut(channels) {
                    head.copy_from_slice(first);
                }
            }
        }
        Ok(Self {
            forward, ports, updates, past, width, channels, partner, cosine, signed_sine,
            epsilon: [h.rms_epsilon],
            scale: [host_from_u32(dim).sqrt().recip()],
        })
    }

    /// Graph for the ordinary weight binder and execution backend.
    pub fn forward(&self) -> &ForwardProgram {
        &self.forward
    }

    /// Candidate outputs in trunk order. Commit only rows accepted by the target.
    pub fn updates(&self) -> impl Iterator<Item = (usize, &IndexUpdates<ROWS>)> {
        self.updates.iter().map(|(layer, updates)| (*layer, updates))
    }

    /// Request only completed keys and the final open sum for known input.
    /// Speculative verification needs every possible stopping point instead.
    pub fn prefill_roots(&self) -> impl Iterator<Item = NodeId> + '_ {
        self.updates().flat_map(|(_, updates)| {
            let (keys, sum) = updates.accepted(ROWS).expect("full window is in bounds");
            keys.chain(sum)
        })
    }

    /// Commit outputs from any evaluator after the ordinary prefix settles.
    /// A missing or invalid row leaves all pooled histories at the old position.
    pub fn settlement<'a: 'buf, 'buf>(
        &'a self,
        evaluated: &'a proxima_tensor::cpu::Evaluated,
        format: &'a NumericFormat,
    ) -> impl Pipe<In = &'buf mut PrefixState, Out = (), Err = InteropError> + 'buf {
        IndexSettlement { window: self, evaluated, format, prefix: core::marker::PhantomData }
    }

    /// Append borrowed operands to the normal step buffer. A stale or missing
    /// layer leaves the caller's other bindings untouched.
    pub fn inputs<'a: 'buf, 'buf>(&'a self, prefix: &'a PrefixState) -> impl Pipe<
        In = &'buf mut Vec<(&'a str, QuantizedBlock<'a>)>, Out = (), Err = InteropError,
    > + 'buf {
        IndexFeed { window: self, prefix, buffer: core::marker::PhantomData }
    }

    fn name(&self, id: NodeId) -> Result<&str, InteropError> {
        match self.forward.program.get(id.0 as usize) {
            Some(Op::Input { name: Some(name), .. }) => Ok(name),
            _ => Err(mismatch()),
        }
    }
}

struct IndexSettlement<'a, 'buf, const ROWS: usize> {
    window: &'a IndexedWindow<ROWS>,
    evaluated: &'a proxima_tensor::cpu::Evaluated,
    format: &'a NumericFormat,
    prefix: core::marker::PhantomData<&'buf ()>,
}

impl<'buf, const ROWS: usize> Pipe for IndexSettlement<'_, 'buf, ROWS> {
    type In = &'buf mut PrefixState;
    type Out = ();
    type Err = InteropError;

    async fn call(&self, prefix: Self::In) -> Result<(), Self::Err> {
        let window = self.window;
        let position = prefix.cached_len;
        let delivered = position.checked_sub(window.past).filter(|&n| n <= ROWS).ok_or_else(mismatch)?;
        if delivered == 0 {
            return Ok(());
        }
        let read = |node| {
            let (row, _) = self.evaluated.get(node).ok_or(InteropError::MissingEvaluatedNode { node })?;
            if row.len() != window.channels {
                return Err(mismatch());
            }
            Ok(row)
        };
        // Keep open sums untouched until the last fallible packed write succeeds.
        let mut staged = 0;
        let result = window.updates().try_for_each(|(layer, updates)| {
            let Some(LayerCacheState::DenseAttention(cache)) = prefix.layer_caches.get_mut(layer) else {
                return Err(mismatch());
            };
            let (keys, tail) = updates.accepted(delivered)?;
            let sum = tail.map(read).transpose()?;
            if let Some(index) = &mut cache.index {
                if index.position != window.past || index.width != window.width
                    || index.channels != window.channels || index.keys.format() != self.format
                {
                    return Err(mismatch());
                }
                index.stage(position, keys.map(read), sum)?;
            } else {
                if window.past != 0 {
                    return Err(mismatch());
                }
                let mut index = IndexCache::new(self.format, window.channels, window.width)?;
                index.stage(position, keys.map(read), sum)?;
                cache.index = Some(Box::new(index));
            }
            staged += 1;
            Ok(())
        });
        for (layer, updates) in window.updates().take(staged) {
            let LayerCacheState::DenseAttention(cache) = &mut prefix.layer_caches[layer] else {
                return Err(mismatch());
            };
            if result.is_err() && window.past == 0 {
                cache.index = None;
                continue;
            }
            let index = cache.index.as_mut().ok_or_else(mismatch)?;
            if result.is_err() {
                index.keys.truncate(window.past / window.width * window.channels)?;
            } else {
                // The evaluator is immutable and this tail was checked above.
                let (_, tail) = updates.accepted(delivered)?;
                index.finish(position, tail.map(read).transpose()?);
            }
        }
        result
    }
}

struct IndexFeed<'a, 'buf, const ROWS: usize> {
    window: &'a IndexedWindow<ROWS>,
    prefix: &'a PrefixState,
    buffer: core::marker::PhantomData<&'buf ()>,
}

impl<'a: 'buf, 'buf, const ROWS: usize> Pipe for IndexFeed<'a, 'buf, ROWS> {
    type In = &'buf mut Vec<(&'a str, QuantizedBlock<'a>)>;
    type Out = ();
    type Err = InteropError;

    async fn call(&self, out: Self::In) -> Result<(), Self::Err> {
        let mark = out.len();
        let result = self.append(out);
        if result.is_err() {
            out.truncate(mark);
        }
        result
    }
}

impl<'a, const ROWS: usize> IndexFeed<'a, '_, ROWS> {
    fn append(&self, out: &mut Vec<(&'a str, QuantizedBlock<'a>)>) -> Result<(), InteropError> {
        let w = self.window;
        if self.prefix.len() != w.past {
            return Err(mismatch());
        }
        let (key_cos, query_cos) = w.cosine.split_at(w.channels);
        let (key_sin, query_sin) = w.signed_sine.split_at(w.channels);
        let blocks = [
            QuantizedBlock::from(w.epsilon.as_slice()),
            QuantizedBlock::from(w.scale.as_slice()),
            QuantizedBlock::Int32(&w.partner),
            QuantizedBlock::from(key_cos),
            QuantizedBlock::from(key_sin),
            QuantizedBlock::from(query_cos),
            QuantizedBlock::from(query_sin),
        ];
        for (node, block) in w.ports[0].1.common.into_iter().zip(blocks) {
            out.push((w.name(node)?, block));
        }
        for &(layer, ports) in &w.ports {
            if w.past == 0 {
                out.push((w.name(ports.keys)?, QuantizedBlock::from([].as_slice())));
                continue;
            }
            let Some(LayerCacheState::DenseAttention(cache)) = self.prefix.layer_caches.get(layer) else {
                return Err(mismatch());
            };
            let index = cache.index.as_ref().ok_or_else(mismatch)?;
            if index.position != w.past || index.width != w.width || index.channels != w.channels
                || index.keys.elements() != (w.past / w.width) * w.channels
                || index.sum.len() != ports.sum.map_or(0, |_| w.channels)
            {
                return Err(mismatch());
            }
            let keys = QuantizedBlock::Packed {
                codec: *index.keys.format(),
                bytes: index.keys.as_bytes(),
            }.host_view();
            out.push((w.name(ports.keys)?, keys));
            if let Some(node) = ports.sum {
                out.push((w.name(node)?, QuantizedBlock::from(index.sum.as_slice())));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "needs PROXIMA_INDEXED_DIRECTORY_BINDING and PROXIMA_HYPER_CONNECTION_GGUF"]
    fn indexed_window_uses_the_weights_loaded_from_the_directory() {
        use crate::test_support::{hyper_connection_gguf_path, parsed_gguf_header};
        use crate::{CheckpointMapping, DirectoryLayout, DirectoryTable, MappedDirectory, ServingConfig};
        use std::{fs::File, path::PathBuf};
        #[derive(serde::Deserialize)]
        struct Source {
            directory: PathBuf,
            layout: PathBuf,
            table: Option<DirectoryTable>,
        }
        let path = PathBuf::from(std::env::var_os("PROXIMA_INDEXED_DIRECTORY_BINDING").unwrap());
        let source: Source = serde_json::from_reader(File::open(&path).unwrap()).unwrap();
        let layout: DirectoryLayout = serde_json::from_reader(
            File::open(path.parent().unwrap().join(source.layout)).unwrap(),
        ).unwrap();
        let header = parsed_gguf_header(&hyper_connection_gguf_path());
        let mapped = CheckpointMapping::open_file(std::path::Path::new(&hyper_connection_gguf_path())).unwrap();
        let directory = MappedDirectory::open(&source.directory, source.table).unwrap();
        let loaded = directory.load(&header, mapped.bytes(), &ServingConfig::default(), layout).unwrap();
        let h = loaded.recurrent_routed_interval_hparams.as_ref().unwrap();
        let past = h.indexer.unwrap().pool.dense_limit();
        let window = IndexedWindow::<2>::compile(h, past, crate::RopeScaling::None, None).unwrap();
        let names = loaded.weights.names();
        let mut matched = 0;
        for op in &window.forward().program {
            if let Op::Input { name: Some(name), .. } = op
                && name.contains(".indexer.")
            {
                assert!(names.contains(name.as_str()), "missing {name}");
                matched += 1;
            }
        }
        assert!(matched > 0);
        assert_eq!(matched, window.updates().count() * 4);
        assert_eq!(names.iter().filter(|name| name.contains(".indexer.")).count(), matched);
        eprintln!("indexed projection leaves available from the mapped directory: {matched}");
    }

    #[test]
    #[ignore = "needs PROXIMA_HYPER_CONNECTION_GGUF"]
    fn pooled_prefix_binds_only_committed_index_history() {
        use crate::{IndexedWindow, RopeScaling, recurrent_routed_interval::from_metadata};
        use crate::test_support::{hyper_connection_gguf_path, parsed_gguf_header};
        use proxima_primitives::{driver::block_on, pipe::Pipe};
        use alloc::vec;
        let header = parsed_gguf_header(&hyper_connection_gguf_path());
        let h = from_metadata(&header).unwrap();
        let geometry = h.indexer.unwrap();
        let channels = geometry.channels.unwrap() as usize;
        let heads = geometry.heads.unwrap() as usize;
        assert_eq!(geometry.pool.width(), 4);
        let mut branch = PrefixState {
            ids: vec![1, 2, 3],
            cached_len: 3,
            layer_caches: (0..h.layer_kinds.len())
                .map(|_| LayerCacheState::DenseAttention(super::super::DenseAttentionCache::test_new())).collect(),
        };
        let format = proxima_numeric::float_layout::NAMED_LAYOUTS.into_iter()
            .map(|(layout, _)| NumericFormat::Scalar(layout))
            .find(|codec| codec.is_float() && codec.bits() == u8::BITS as usize)
            .expect("one-byte floating key format");
        let initial = IndexedWindow::<3>::compile(&h, 0, RopeScaling::None, None).unwrap();
        let open = IndexedWindow::<2>::compile(&h, 3, RopeScaling::None, None).unwrap();
        let count = open.updates().count();
        let row = vec![1.; channels];
        for (i, (layer, updates)) in initial.updates().enumerate() {
            if i + 1 == count {
                let mut out = vec![("existing", QuantizedBlock::from(row.as_slice()))];
                assert!(block_on(open.inputs(&branch).call(&mut out)).is_err());
                assert_eq!(out.len(), 1);
            }
            block_on(branch.commit_pooled_history(layer, updates, 3, &format, |node| {
                (node == updates.roots()[2]).then_some(row.as_slice())
            })).unwrap();
        }
        {
            let mut out = Vec::new();
            block_on(open.inputs(&branch).call(&mut out)).unwrap();
            assert_eq!(out.len(), 7 + 2 * count);
            let (key_sin, query_sin) = open.signed_sine.split_at(channels);
            assert_eq!(out[4].1.element_count().unwrap(), key_sin.len());
            assert_eq!(out[6].1.element_count().unwrap(), query_sin.len());
            assert!(key_sin.iter().all(|&v| v == 0.));
            assert_eq!(query_sin.len(), 2 * heads * channels);
            assert_eq!(&query_sin[..channels], &query_sin[channels..2 * channels]);
            assert_eq!(query_sin[0], -HostElement::from(3_u8).sin());
            assert_eq!(query_sin[heads * channels], -HostElement::from(4_u8).sin());
            assert!(query_sin[h.rope_dims as usize..channels].iter().all(|&v| v == 0.));
        }
        branch.ids.push(4);
        branch.cached_len = 4;
        use proxima_tensor::cpu::Evaluated;
        assert_eq!(initial.prefill_roots().count(), count);
        let outputs = |layers| {
            let rows = open.updates().take(layers)
                .map(|(_, u)| (u.roots()[0], vec![channels as u64], row.clone())).collect();
            Evaluated::from_parts(open.prefill_roots().next().unwrap(), rows, None)
        };
        assert!(block_on(open.settlement(&outputs(count - 1), &format).call(&mut branch)).is_err());
        branch.cached_len = 3;
        for (layer, _) in open.updates() {
            let (keys, sum) = branch.pooled_history(layer).unwrap();
            assert_eq!(keys.elements(), 0);
            assert_eq!(sum, row);
        }
        branch.cached_len = 4;
        let accepted = outputs(count);
        block_on(open.settlement(&accepted, &format).call(&mut branch)).unwrap();
        assert!(block_on(open.settlement(&accepted, &format).call(&mut branch)).is_err());
        let closed = IndexedWindow::<1>::compile(&h, 4, RopeScaling::None, None).unwrap();
        let mut out = Vec::new();
        assert!(block_on(open.inputs(&branch).call(&mut out)).is_err());
        block_on(closed.inputs(&branch).call(&mut out)).unwrap();
        assert_eq!(out.len(), 7 + count);
        for ((layer, _), (_, block)) in closed.updates().zip(&out[7..]) {
            let (keys, sum) = branch.pooled_history(layer).unwrap();
            assert!(sum.is_empty());
            assert_eq!(block.packed_bytes().unwrap().as_ptr(), keys.as_bytes().as_ptr());
            assert_eq!(keys.as_bytes().len(), channels);
        }
    }
}
