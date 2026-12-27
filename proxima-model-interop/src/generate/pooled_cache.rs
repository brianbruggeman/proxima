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
        Self::build(h, past, scaling, factors, false, false)
    }

    fn build(
        h: &RecurrentRoutedIntervalHparams,
        past: usize,
        scaling: RopeScaling,
        factors: Option<&[HostElement]>,
        verify: bool,
        recent: bool,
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
            verify,
            recent,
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
        let cosine = alloc::vec![1.; size];
        let signed_sine = alloc::vec![0.; size];
        let mut window = Self {
            forward, ports, updates, past, width, channels, partner, cosine, signed_sine,
            epsilon: [h.rms_epsilon],
            scale: [host_from_u32(dim).sqrt().recip()],
        };
        window.rotate_at(past, &plan, factors, heads, half);
        Ok(window)
    }

    fn rotate_at(
        &mut self,
        past: usize,
        plan: &PositionPlan,
        factors: Option<&[HostElement]>,
        heads: usize,
        half: usize,
    ) {
        self.past = past;
        let width = self.width;
        let channels = self.channels;
        let cosine = &mut self.cosine;
        let signed_sine = &mut self.signed_sine;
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
        for table in [cosine, signed_sine] {
            for row in table[channels..].chunks_exact_mut(heads * channels) {
                let (first, remaining) = row.split_at_mut(channels);
                for head in remaining.chunks_exact_mut(channels) {
                    head.copy_from_slice(first);
                }
            }
        }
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
        IndexFeed { window: self, layers: &prefix.layer_caches, position: prefix.cached_len, buffer: core::marker::PhantomData }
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
        self.apply(&mut prefix.layer_caches, prefix.cached_len)
    }
}

impl<const ROWS: usize> IndexSettlement<'_, '_, ROWS> {
    fn apply(&self, layers: &mut [LayerCacheState], position: usize) -> Result<(), InteropError> {
        let window = self.window;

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
            let Some(LayerCacheState::DenseAttention(cache)) = layers.get_mut(layer) else {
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
            let LayerCacheState::DenseAttention(cache) = &mut layers[layer] else {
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
    layers: &'a [LayerCacheState],
    position: usize,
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
        if self.position != w.past {
            return Err(mismatch());
        }
        let (key_cos, query_cos) = w.cosine.split_at(w.channels);
        let (key_sin, query_sin) = w.signed_sine.split_at(w.channels);
        let blocks = [
            QuantizedBlock::from(w.epsilon.as_slice()),
            QuantizedBlock::from(w.scale.as_slice()),
            QuantizedBlock::from(key_cos),
            QuantizedBlock::from(key_sin),
            QuantizedBlock::from(query_cos),
            QuantizedBlock::from(query_sin),
        ];
        for (node, block) in w.ports[0].1.common.into_iter().zip(blocks) {
            out.push((w.name(node)?, block));
        }
        if let Some(partner) = w.ports[0].1.partner {
            out.push((w.name(partner)?, QuantizedBlock::Int32(&w.partner)));
        }
        for &(layer, ports) in &w.ports {
            if w.past == 0 {
                if ports.keys.is_some() { return Err(mismatch()); }
                continue;
            }
            let Some(LayerCacheState::DenseAttention(cache)) = self.layers.get(layer) else {
                return Err(mismatch());
            };
            let index = cache.index.as_ref().ok_or_else(mismatch)?;
            if index.position != w.past || index.width != w.width || index.channels != w.channels
                || index.keys.elements() != (w.past / w.width) * w.channels
                || index.sum.len() != ports.sum.map_or(0, |_| w.channels)
            {
                return Err(mismatch());
            }
            if let Some(node) = ports.keys {
                let keys = QuantizedBlock::Packed {
                    codec: *index.keys.format(),
                    bytes: index.keys.as_bytes(),
                }.host_view();
                out.push((w.name(node)?, keys));
            }
            if let Some(node) = ports.sum {
                out.push((w.name(node)?, QuantizedBlock::from(index.sum.as_slice())));
            }
        }
        Ok(())
    }
}

// Specialize only the graph builder. The evaluator, placement and sampler stay
// shared. Tile a final partial chunk without padding the live causal prefix.
macro_rules! batch_widths {
    ($($variant:ident = $width:literal),+) => {
        pub(super) enum IndexBatch {
            $($variant(IndexedWindow<$width>)),+
        }

        impl IndexBatch {
            pub(super) const MAX_DRAFT: usize = super::prediction::ADAPTIVE_MAX;
            pub(super) fn compile(
                h: &RecurrentRoutedIntervalHparams,
                past: usize,
                rows: usize,
                scaling: RopeScaling,
                factors: Option<&[HostElement]>,
                verify: bool,
                recent: bool,
            ) -> Result<Self, InteropError> {
                match rows {
                    $($width => Ok(Self::$variant(IndexedWindow::build(h, past, scaling, factors, verify, recent)?)),)+
                    _ => Err(mismatch()),
                }
            }

            // Only called inside one prompt with the same descriptor and scaling.
            // Dense update roots depend on the phase within a pool. Sparse
            // selection embeds the absolute key count and must be recompiled.
            pub(super) fn advance_dense(
                &mut self,
                h: &RecurrentRoutedIntervalHparams,
                past: usize,
                rows: usize,
                scaling: RopeScaling,
                factors: Option<&[HostElement]>,
            ) -> bool {
                let Some(index) = h.indexer else { return false };
                let Some(heads) = index.heads else { return false };
                let limit = index.pool.dense_limit();
                if past.checked_add(rows).is_none_or(|end| end > limit) {
                    return false;
                }
                match self {
                    $(Self::$variant(w) => {
                        if rows != $width || w.past + rows > limit
                            || past % w.width != w.past % w.width
                        {
                            return false;
                        }
                        let plan = PositionPlan::new(h.rope_dims, h.rope_freq_base, h.rms_epsilon, scaling);
                        w.rotate_at(past, &plan, factors, heads as usize, h.rope_dims as usize / 2);
                    }),+
                }
                true
            }

            pub(super) fn tile(available: usize) -> usize {
                [$($width),+].into_iter().rev().find(|&n| n <= available).unwrap_or(0)
            }

            // Preserve the dense boundary even if a single prompt tile would
            // otherwise cross it without an existing sparse prefix.
            pub(super) fn tiles(
                total: usize, chunk: usize, past: usize, dense: usize,
            ) -> impl Iterator<Item = core::ops::Range<usize>> + Clone {
                let mut start = 0;
                core::iter::from_fn(move || {
                    if start >= total {
                        return None;
                    }
                    let remaining = dense.saturating_sub(past).saturating_sub(start);
                    let limit = if remaining == 0 { chunk } else { chunk.min(remaining) };
                    let width = Self::tile((total - start).min(limit.max(1)));
                    let range = start..start + width;
                    start = range.end;
                    Some(range)
                })
            }

            pub(super) fn graph(&self) -> &ForwardProgram {
                match self { $(Self::$variant(w) => w.forward()),+ }
            }

            pub(super) fn roots(&self, roots: &mut Vec<NodeId>, verify: bool) {
                match self {
                    $(Self::$variant(w) => {
                        if verify {
                            for (_, updates) in w.updates() {
                                roots.extend_from_slice(updates.roots());
                            }
                        } else {
                            roots.extend(w.prefill_roots());
                        }
                    }),+
                }
            }

            pub(super) fn feed<'a>(
                &'a self,
                layers: &'a [LayerCacheState],
                position: usize,
                out: &mut Vec<(&'a str, QuantizedBlock<'a>)>,
            ) -> Result<(), InteropError> {
                match self {
                    $(Self::$variant(window) => IndexFeed {
                        window, layers, position, buffer: core::marker::PhantomData,
                    }.append(out)),+
                }
            }

            pub(super) fn settle(
                &self,
                layers: &mut [LayerCacheState],
                delivered: usize,
                evaluated: &proxima_tensor::cpu::Evaluated,
            ) -> Result<(), InteropError> {
                let format = NumericFormat::host_element();
                match self {
                    $(Self::$variant(window) => IndexSettlement {
                        window, evaluated, format: &format, prefix: core::marker::PhantomData,
                    }.apply(layers, window.past.checked_add(delivered).ok_or_else(mismatch)?)),+
                }
            }
        }
    };
}

batch_widths!(Single = 1, Pair = 2, Triple = 3, Quad = 4, Five = 5, Six = 6, Seven = 7, Eight = 8, Sixteen = 16, ThirtyTwo = 32);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "needs PROXIMA_INDEXED_DIRECTORY_BINDING and PROXIMA_HYPER_CONNECTION_GGUF"]
    fn indexed_window_uses_the_weights_loaded_from_the_directory() {
        use crate::test_support::{hyper_connection_gguf_path, parsed_gguf_header};
        use crate::{CheckpointMapping, DirectoryLayout, DirectoryTable, MappedDirectory};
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
        #[cfg(all(feature = "metal", target_os = "macos"))]
        let settings = {
            use conflaguration::Settings;
            crate::ServingSettings::from_env().unwrap()
        };
        #[cfg(all(feature = "metal", target_os = "macos"))]
        let config = {
            let mut config = settings.as_serving_config(&[]);
            config.temperature = 0.;
            config.gpu_layers = crate::GPU_LAYERS_ALL;
            config.speculative_verify_override = Some(true);
            config.prefill_one_evaluation = true;
            config.prefill_chunk_positions = 4;
            config.attention.read = crate::ReadSpec::Operand;
            config
        };
        #[cfg(not(all(feature = "metal", target_os = "macos")))]
        let config = crate::ServingConfig::default();
        let loaded = directory.load(&header, mapped.bytes(), &config, layout).unwrap();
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
        #[cfg(all(feature = "metal", target_os = "macos"))]
        {
            let mut loaded = loaded;
            let mut config = config;
            let prompt = "The capital of France is";
            let mut dense_config = config;
            dense_config.attention.read = crate::ReadSpec::Dense;
            let mut serial_config = dense_config;
            serial_config.prefill_one_evaluation = false;
            let expected = loaded.generate_with_serving_config(prompt, 4, serial_config).unwrap();
            assert!(expected.1.contains("Paris"));
            for mode in [config, dense_config, config] {
                let actual = loaded.generate_with_serving_config(prompt, 4, mode).unwrap();
                assert_eq!(actual.0, expected.0);
            }
            let prefix = loaded.prefill_prefix("The capital of France", &config).unwrap();
            for (layer, _) in window.updates() {
                let (keys, sum) = prefix.pooled_history(layer).unwrap();
                assert_eq!(keys.elements(), prefix.len() / window.width * window.channels);
                assert_eq!(sum.len(), if prefix.len() % window.width == 0 { 0 } else { window.channels });
            }
            let answer = loaded.generate_from_prefix(&prefix, " is", 3, &config,
                &mut |_| core::ops::ControlFlow::Continue(())).unwrap();
            config.attention.read = crate::ReadSpec::Dense;
            let dense = loaded.prefill_prefix("The capital of France", &config).unwrap();
            assert_eq!(prefix.ids, dense.ids);
            let reference = loaded.generate_from_prefix(&dense, " is", 3, &config,
                &mut |_| core::ops::ControlFlow::Continue(())).unwrap();
            assert_eq!(answer.0, reference.0);
            assert_eq!(answer.0, expected.0[..3]);

            // Exercise selection in a short checkpoint fixture, including a
            // prompt wider than the dense region and speculative settlement.
            let geometry = loaded.recurrent_routed_interval_hparams.as_mut().unwrap()
                .indexer.as_mut().unwrap();
            let width = geometry.pool.width();
            geometry.pool = proxima_tensor::spec::KeyPool::new(width, width).unwrap();
            config.attention.read = crate::ReadSpec::Operand;
            config.prefill_chunk_positions = width * 2;
            let prompt = prefix.ids.repeat((width * 2 + 1).div_ceil(prefix.len()));
            let serial = loaded.generate_from_ids(&prompt, 5, &config,
                &mut |_| core::ops::ControlFlow::Continue(())).unwrap();
            let mut stats = crate::SpeculativeDecodeStats::default();
            let verified = loaded.generate_from_ids_with_speculative_stats(&prompt, 5, &config,
                &mut |_| core::ops::ControlFlow::Continue(()), &mut stats, Some(2)).unwrap();
            assert!(stats.verify_steps > 0);
            assert_eq!(serial.0, verified.0);
        }
    }

    #[test]
    fn index_tiles_preserve_dense_history_and_tail() {
        assert!(IndexBatch::tiles(13, 8, 0, 4).eq([0..4, 4..12, 12..13]));
        assert!(IndexBatch::tiles(6, 8, 2, 4).eq([0..2, 2..6]));
        assert!(IndexBatch::tiles(0, 8, 0, 4).next().is_none());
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
        // Index projections are step inputs, but never token-addressed KV
        // rows. A non-attention read of a KV row rules out capacity padding.
        fn check_ports<const N: usize>(h: &crate::recurrent_routed_interval::RecurrentRoutedIntervalHparams, window: &IndexedWindow<N>, inputs: &[(&str, QuantizedBlock<'_>)]) {
            let descriptor = crate::recurrent_routed_interval::descriptor_from_architecture(h, Some(N as u32)).unwrap();
            let runtime = crate::lowering::step_input_names(&descriptor, &window.forward().program);
            assert!(runtime.iter().any(|name| name.starts_with("kv_cache.")));
            for (name, _) in inputs {
                assert!(!name.starts_with("kv_cache."), "{name}");
                assert!(runtime.iter().any(|input| input == name), "{name}");
            }
        }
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
            assert_eq!(out.len(), 7 + count);
            check_ports(&h, &open, &out);
            let (key_sin, query_sin) = open.signed_sine.split_at(channels);
            assert_eq!(out[3].1.element_count().unwrap(), key_sin.len());
            assert_eq!(out[5].1.element_count().unwrap(), query_sin.len());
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
        let operands = closed.ports[0].1.common.len();
        assert!(closed.ports[0].1.partner.is_none());
        assert_eq!(out.len(), operands);
        let first = IndexedWindow::<1>::compile(&h, 0, RopeScaling::None, None).unwrap();
        assert_eq!(first.forward.program, closed.forward.program);
        assert_ne!(first.signed_sine, closed.signed_sine);

        let mut batch = IndexBatch::Single(first);
        let storage = batch.graph().program.as_ptr();
        assert!(!batch.advance_dense(&h, 3, 1, RopeScaling::None, None));
        assert!(!batch.advance_dense(&h, 4, 2, RopeScaling::None, None));
        assert!(!batch.advance_dense(&h, h.selection_bound().unwrap(), 1, RopeScaling::None, None));
        assert!(batch.advance_dense(&h, 4, 1, RopeScaling::None, None));
        assert_eq!(storage, batch.graph().program.as_ptr());
        let IndexBatch::Single(reused) = batch else { unreachable!() };
        assert_eq!(reused.cosine, closed.cosine);
        assert_eq!(reused.signed_sine, closed.signed_sine);
        assert_eq!(reused.past, closed.past);

        let mut sparse = h;
        sparse.indexer.as_mut().unwrap().pool = proxima_tensor::spec::KeyPool::new(4, 4).unwrap();
        let selecting = IndexedWindow::<4>::compile(&sparse, 4, RopeScaling::None, None).unwrap();
        let mut out = Vec::new();
        block_on(selecting.inputs(&branch).call(&mut out)).unwrap();
        check_ports(&sparse, &selecting, &out);
        let operands = selecting.ports[0].1.common.len() + 1;
        assert_eq!(out.len(), operands + count);
        for ((layer, _), (_, block)) in selecting.updates().zip(&out[operands..]) {
            let (keys, sum) = branch.pooled_history(layer).unwrap();
            assert!(sum.is_empty());
            assert_eq!(block.packed_bytes().unwrap().as_ptr(), keys.as_bytes().as_ptr());
            assert_eq!(keys.as_bytes().len(), channels);
        }
    }
}
