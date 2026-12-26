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

    fn append(
        &mut self,
        position: usize,
        key: Option<&[HostElement]>,
        sum: Option<&[HostElement]>,
    ) -> Result<(), InteropError> {
        let closed = position / self.width != self.position / self.width;
        if position <= self.position
            || position - self.position > self.width
            || key.is_some() != closed
            || sum.is_some() == position.is_multiple_of(self.width)
            || key.into_iter().chain(sum).any(|row| row.len() != self.channels)
        {
            return Err(mismatch());
        }
        if let Some(key) = key {
            self.keys.extend(key)?;
        }
        self.sum.clear();
        if let Some(sum) = sum {
            self.sum.extend_from_slice(sum);
        }
        self.position = position;
        Ok(())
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
        let Some(commit) = updates.call(delivered).await? else { return Ok(()) };
        let mut row = |node| read(node).ok_or(InteropError::MissingEvaluatedNode { node });
        let key = commit.key.map(&mut row).transpose()?;
        let sum = commit.sum.map(row).transpose()?;
        if let Some(index) = &mut cache.index {
            return index.append(self.cached_len, key, sum);
        }
        let channels = key.or(sum).filter(|r| !r.is_empty()).ok_or_else(mismatch)?.len();
        let mut index = IndexCache {
            keys: PackedRows::new(format)?,
            sum: Vec::with_capacity(channels),
            channels,
            width,
            position: 0,
        };
        index.append(self.cached_len, key, sum)?;
        cache.index = Some(Box::new(index));
        Ok(())
    }
}
