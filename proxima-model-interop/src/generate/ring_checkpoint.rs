//! Sliding-window checkpoints: the ring rows a window needs at one position,
//! kept so a prompt cache entry can rewind past its ring's slack
//! (`proxima-tensor/specs/prefix-cache-reuse/SPEC.md`).
//!
//! A full-attention layer stores every position, so rewinding it is a
//! truncate. A ring layer keeps only `window + slack` recent rows and
//! overwrites the rest, so a rewind past the slack finds rows that no longer
//! exist. A [`RingCheckpoint`] holds, per ring layer, the `min(position,
//! window)` rows ending at its position; restoring writes them back and the
//! layer is exactly as it was at that position. llama-server does the same for
//! its sliding-window and recurrent memory: `slot.prompt.checkpoints`, searched
//! newest first for one whose `pos_min` lies below `pos_min_thold` and whose
//! `pos_max` does not exceed the target (`tools/server/server-context.cpp:
//! 3276-3365`, upstream `f1ea20621`); a checkpoint past the target is erased
//! (`:3367-3378`).
//!
//! This composes the ring's own two primitives rather than adding a third:
//! [`LayerCache::unroll_live_rows`] reads the live window oldest first, and
//! [`LayerCache::append_at`] writes a block of rows to their ring slots, so a
//! checkpoint is the first one's output fed to the second. Reach for
//! [`PrefixState::rewind_to`] when the rewind fits the slack; a checkpoint is
//! for the rewind that does not.

use super::*;

/// One layer's rows, oldest first: a ring layer's live window at a checkpoint
/// position, or the rows of a chunk a request moves ([`super::chunk_shift`]).
pub(super) struct LayerRows {
    pub(super) layer: usize,
    pub(super) k_even: PackedRows,
    pub(super) k_odd: PackedRows,
    pub(super) v: PackedRows,
}

/// The ring rows every sliding layer needs at `position` tokens.
pub(super) struct RingCheckpoint {
    pub(super) prediction: Option<prediction::Prefix>,
    position: usize,
    layers: Vec<LayerRows>,
    fixed_layers: Vec<(usize, LayerCacheState)>,
    indexes: Vec<super::pooled_cache::IndexMark>,
}

impl RingCheckpoint {
    /// Tokens the checkpoint covers: restoring it leaves a state at this
    /// `cached_len`.
    pub(super) const fn position(&self) -> usize {
        self.position
    }

    /// Host bytes held, by allocated capacity.
    pub(super) fn byte_len(&self) -> usize {
        self.layers
            .iter()
            .map(|rows| {
                rows.k_even.capacity_bytes() + rows.k_odd.capacity_bytes() + rows.v.capacity_bytes()
            })
            .sum::<usize>()
            + self
                .fixed_layers
                .iter()
                .map(|(_, cache)| fixed_layer_bytes(cache))
                .sum::<usize>()
            + self.indexes.iter().map(|index| index.bytes()).sum::<usize>()
            + self.prediction.as_ref().map_or(0, prediction::Prefix::bytes)
    }

    /// Snapshots `state` at its current `cached_len`. `None` when a snapshot
    /// could not restore the state: nothing is cached, a layer is recurrent or
    /// dense (their state is not a window of rows), a ring is displaced
    /// ([`KvRing::write_offset`]), or no layer is a ring (a rewind never needs
    /// one).
    pub(super) fn capture(state: &PrefixState) -> Option<Self> {
        let position = state.cached_len;
        let mut layers = Vec::new();
        for (layer, entry) in state.layer_caches.iter().enumerate() {
            match entry {
                LayerCacheState::SharedFromLayer => {}
                LayerCacheState::Attention(cache) => {
                    if let Some(rows) = LayerRows::capture(layer, cache, position)? {
                        layers.push(rows);
                    }
                }
                LayerCacheState::DenseAttention(_)
                | LayerCacheState::ShortConv(_)
                | LayerCacheState::Ssm(_) => return None,
            }
        }
        (position > 0 && !layers.is_empty()).then_some(Self {
            prediction: None,
            position,
            layers,
            fixed_layers: Vec::new(),
            indexes: Vec::new(),
        })
    }

    /// Fixed state needs the same history as a speculative rollback. Keep
    /// append-only models on the ring-only policy and skip empty prefixes.
    pub(super) fn capture_for_prompt(state: &PrefixState) -> Option<Self> {
        if state.cached_len == 0 {
            return None;
        }
        if state.layer_caches.iter().any(|layer| {
            matches!(layer, LayerCacheState::Ssm(_) | LayerCacheState::ShortConv(_))
                || matches!(layer, LayerCacheState::DenseAttention(cache) if cache.index.is_some())
        }) {
            Self::capture_for_speculation(state)
        } else {
            Self::capture(state)
        }
    }

    /// Snapshots `state` so a speculative branch can rewind to its current
    /// `cached_len`: ring layers keep their live window, fixed-size recurrent
    /// and short-convolution layers are copied whole, and append-only layers
    /// keep nothing because truncation rewinds them. `None` when a ring is
    /// displaced ([`KvRing::write_offset`]). Unlike [`Self::capture`] it needs
    /// no ring to be present and accepts position zero.
    pub(super) fn capture_for_speculation(state: &PrefixState) -> Option<Self> {
        let position = state.cached_len;
        let mut layers = Vec::new();
        let mut fixed_layers = Vec::new();
        let mut indexes = Vec::new();
        for (layer, entry) in state.layer_caches.iter().enumerate() {
            match entry {
                LayerCacheState::Attention(cache) => {
                    if let Some(rows) = LayerRows::capture(layer, cache, position)? {
                        layers.push(rows);
                    }
                }
                LayerCacheState::Ssm(_) | LayerCacheState::ShortConv(_) => {
                    fixed_layers.push((layer, entry.clone()));
                }
                LayerCacheState::DenseAttention(cache) => {
                    if let Some(index) = &cache.index {
                        indexes.push(index.mark(layer, position)?);
                    }
                }
                LayerCacheState::SharedFromLayer => {}
            }
        }
        Some(Self {
            prediction: None,
            position,
            layers,
            fixed_layers,
            indexes,
        })
    }
}

fn fixed_layer_bytes(cache: &LayerCacheState) -> usize {
    match cache {
        LayerCacheState::Ssm(ssm) => {
            (ssm.conv_history.capacity() + ssm.state.capacity() + ssm.stage_history.capacity())
                * size_of::<f32>()
        }
        LayerCacheState::ShortConv(short_conv) => {
            short_conv.history.capacity() * size_of::<f32>()
                + short_conv.roll_indices.capacity() * size_of::<i32>()
        }
        _ => 0,
    }
}

impl LayerRows {
    /// `Some(None)` for a full-attention layer (nothing to keep), `None` when
    /// the ring cannot be read back.
    fn capture(layer: usize, cache: &LayerCache, position: usize) -> Option<Option<Self>> {
        let Some(ring) = cache.ring_geometry() else {
            return Some(None);
        };
        if ring.write_offset != 0 {
            return None;
        }
        let [k_even, k_odd, v] = cache.unroll_live_packed(position).ok()??;
        Some(Some(Self {
            layer,
            k_even,
            k_odd,
            v,
        }))
    }
}

impl PrefixState {
    /// Rewinds this state to `checkpoint`'s position: full-attention layers
    /// truncate, each ring layer gets its snapshot rows written back, and the
    /// ids and `cached_len` follow. The caller owns the preconditions: the
    /// checkpoint was captured from a state whose first `position` tokens are
    /// this state's, and `position <= cached_len`.
    pub(super) fn restore_checkpoint(
        &mut self,
        checkpoint: &RingCheckpoint,
        widths: &[LayerPadRowWidths],
    ) -> Result<(), InteropError> {
        let position = checkpoint.position;
        for mark in &checkpoint.indexes {
            mark.restore(self, position)?;
        }
        if position == 0 {
            for layer in &mut self.layer_caches {
                if let LayerCacheState::DenseAttention(cache) = layer {
                    cache.index = None;
                }
            }
        }
        for (state, width) in self.layer_caches.iter_mut().zip(widths) {
            match (state, width) {
                (
                    LayerCacheState::Attention(cache),
                    LayerPadRowWidths::Attention {
                        even_odd_row,
                        v_row,
                    },
                ) => cache.truncate(position, *even_odd_row, *v_row)?,
                (
                    LayerCacheState::DenseAttention(cache),
                    LayerPadRowWidths::DenseAttention {
                        even_odd_row,
                        pass_row,
                        v_row,
                    },
                ) => {
                    cache.k_first.truncate(position * even_odd_row)?;
                    cache.k_second.truncate(position * even_odd_row)?;
                    cache.k_pass.truncate(position * pass_row)?;
                    cache.v.truncate(position * v_row)?;
                }
                _ => {}
            }
        }
        for rows in &checkpoint.layers {
            if let Some(LayerCacheState::Attention(cache)) = self.layer_caches.get_mut(rows.layer)
                && let Some(ring) = cache.ring_geometry().copied()
            {
                let first = position - ring.live_rows(position);
                cache.append_packed_at(first, [&rows.k_even, &rows.k_odd, &rows.v])?;
            }
        }
        for (layer, snapshot) in &checkpoint.fixed_layers {
            if let Some(entry) = self.layer_caches.get_mut(*layer) {
                entry.clone_from(snapshot);
            }
        }
        self.ids.truncate(position);
        self.cached_len = position;
        Ok(())
    }
}

/// Checkpoints kept out of `positions` (ascending) under a cap of `max`: the
/// earliest is pinned when there is room for it, because it is the position
/// nearest the start of the conversation (a system prompt boundary) and a
/// rewind to it is the one no later checkpoint can stand in for; of the rest,
/// the oldest are evicted first, the way llama-server drops the front of
/// `slot.prompt.checkpoints` (`server-context.cpp`, `ctx_checkpoints` cap).
pub(super) fn retain_checkpoints<T>(positions: &mut Vec<T>, max: usize) {
    if positions.len() > max {
        let pinned = usize::from(max > 1);
        positions.drain(pinned..positions.len() - max + pinned);
    }
}

#[cfg(test)]
fn retained_positions(positions: &[usize], max: usize) -> Vec<usize> {
    let mut kept = positions.to_vec();
    retain_checkpoints(&mut kept, max);
    kept
}

/// The positions a request should snapshot while it prefills `resume_len..
/// prompt_len`, ascending: the point it resumes at (the previous turn's end,
/// which the next request may want to come back to) when nothing already
/// covers it, every caller-marked turn end, and every multiple of `interval`
/// inside the range, keeping only those that survive [`retain_checkpoints`]
/// beside the `existing` checkpoints. A position equal to `prompt_len` is
/// never planned: the request has to forward at least its last token to have
/// logits to sample from.
pub(super) fn planned_positions(
    existing: &[usize],
    resume_len: usize,
    prompt_len: usize,
    marks: &[usize],
    config: &PromptCacheConfig,
) -> Vec<usize> {
    let max = config.max_checkpoints as usize;
    let interval = config.checkpoint_interval as usize;
    if max == 0 || config.ring_rewind_slack == 0 || resume_len >= prompt_len {
        return Vec::new();
    }
    // Keep the pinned minimum and newest tail in the result buffer. Adding
    // another position can never make a discarded interior point survive.
    let mut kept = Vec::new();
    let mut offer = |position| {
        let Err(mut slot) = kept.binary_search(&position) else { return };
        if kept.len() == max {
            let victim = usize::from(max > 1);
            if slot == victim {
                return;
            }
            // A new minimum replaces the pin itself, leaving the tail intact.
            kept.remove(victim.min(slot));
            slot = slot.saturating_sub(1);
        }
        kept.insert(slot, position);
    };
    for &position in existing {
        offer(position);
    }
    for position in core::iter::once(resume_len).chain(marks.iter().copied()) {
        if position > 0 && (resume_len..prompt_len).contains(&position) {
            offer(position);
        }
    }
    if let Some(before) = resume_len.checked_div(interval) {
        // Skip the interior even for a million-token prompt at interval one.
        let last = (prompt_len - 1) / interval;
        if last > before {
            let first = before + 1;
            if max > 1 {
                offer(first * interval);
            }
            let tail = max.saturating_sub(1).max(1);
            for index in (last.saturating_sub(tail - 1).max(first))..=last {
                offer(index * interval);
            }
        }
    }
    kept.retain(|position| !existing.contains(position));
    kept
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    const WINDOW: usize = 8;
    const SLACK: usize = 4;
    const EVEN_ODD_ROW: usize = 2;
    const V_ROW: usize = 3;

    fn marker(position: usize) -> f32 {
        position as f32 + 1.0
    }

    fn ring_layer(positions: usize) -> LayerCache {
        let ring = KvRing::new(WINDOW, SLACK, EVEN_ODD_ROW, V_ROW, 0);
        let mut cache = LayerCache::test_ring(ring, positions);
        (0..positions).for_each(|position| {
            let value = marker(position);
            cache.append_at(
                position,
                &[value; EVEN_ODD_ROW],
                &[value; EVEN_ODD_ROW],
                &[value; V_ROW],
            ).expect("kv rows store");
        });
        cache
    }

    fn full_layer(positions: usize) -> LayerCache {
        let mut cache = LayerCache::test_new();
        (0..positions).for_each(|position| {
            let value = marker(position);
            cache.append(
                &[value; EVEN_ODD_ROW],
                &[value; EVEN_ODD_ROW],
                &[value; V_ROW],
            ).expect("kv rows store");
        });
        cache
    }

    fn state(stored_len: usize) -> PrefixState {
        PrefixState {
            ids: (0..stored_len as u32).collect(),
            layer_caches: vec![
                LayerCacheState::Attention(ring_layer(stored_len)),
                LayerCacheState::Attention(full_layer(stored_len)),
                LayerCacheState::SharedFromLayer,
            ],
            cached_len: stored_len,
        }
    }

    fn widths() -> Vec<LayerPadRowWidths> {
        let attention = || LayerPadRowWidths::Attention {
            even_odd_row: EVEN_ODD_ROW,
            v_row: V_ROW,
        };
        vec![attention(), attention(), LayerPadRowWidths::SharedFromLayer]
    }

    fn ring_marker_at(state: &PrefixState, position: usize) -> f32 {
        match &state.layer_caches[0] {
            LayerCacheState::Attention(cache) => {
                let ring = cache.ring_geometry().expect("layer 0 is a ring");
                wide(&cache.k_even)[(position % ring.capacity) * EVEN_ODD_ROW]
            }
            _ => 0.0,
        }
    }

    fn config(interval: u32, max_checkpoints: u32) -> PromptCacheConfig {
        PromptCacheConfig {
            byte_budget: 1 << 20,
            checkpoint_interval: interval,
            max_checkpoints,
            ..PromptCacheConfig::off()
        }
    }

    #[test]
    fn bounded_plan_matches_full_sort_with_marks_and_retained_snapshots() {
        let existing = [5, 17];
        let marks = [29, 11, 17, 2, 11, 0, 31];
        for resume in 0..=31 {
            for interval in 0..=8 {
                for max in 0..=8 {
                    let mut all = existing.to_vec();
                    all.extend((resume.max(1)..31).filter(|&p| {
                        p == resume || marks.contains(&p) || (interval > 0 && p % interval == 0)
                    }));
                    all.sort_unstable();
                    all.dedup();
                    let mut expected = retained_positions(&all, max);
                    expected.retain(|p| !existing.contains(p));
                    assert_eq!(
                        planned_positions(&existing, resume, 31, &marks, &config(interval as u32, max as u32)),
                        expected
                    );
                }
            }
        }
        let end = usize::MAX;
        assert_eq!(planned_positions(&[], 0, end, &[], &config(1, 3)), [1, end - 2, end - 1]);
    }

    /// A checkpoint taken at 20 tokens restores the ring layer to exactly the
    /// window rows 12..20, even after the ring wrote 24 more positions over
    /// them, and truncates the full layer, the ids and `cached_len` to 20.
    #[test]
    fn restoring_a_checkpoint_brings_back_the_window_the_ring_overwrote() {
        let checkpoint = RingCheckpoint::capture(&state(20)).expect("a ring layer is captured");
        let mut later = state(44);
        assert_ne!(ring_marker_at(&later, 12), marker(12));

        later.restore_checkpoint(&checkpoint, &widths()).expect("kv rows store");

        assert_eq!(later.cached_len, 20);
        assert_eq!(later.ids.len(), 20);
        assert!(
            (12..20).all(|position| ring_marker_at(&later, position) == marker(position)),
            "every window row ending at position 20 reads back its own marker"
        );
        match &later.layer_caches[1] {
            LayerCacheState::Attention(cache) => {
                assert_eq!(cache.k_even.elements(), 20 * EVEN_ODD_ROW);
            }
            _ => panic!("layer 1 is a full-attention layer"),
        }
    }

    #[test]
    fn a_checkpoint_inside_the_first_window_holds_only_the_rows_that_exist() {
        let checkpoint = RingCheckpoint::capture(&state(5)).expect("a ring layer is captured");

        let bytes = (5 * EVEN_ODD_ROW * 2 + 5 * V_ROW) * size_of::<f32>();
        assert_eq!(checkpoint.position(), 5);
        assert_eq!(checkpoint.byte_len(), bytes);
    }

    #[test]
    fn a_checkpoint_is_refused_for_state_a_window_of_rows_cannot_restore() {
        let recurrent = PrefixState {
            ids: vec![1, 2, 3],
            layer_caches: vec![LayerCacheState::Ssm(SsmLayerCache::new(4, 4, 0))],
            cached_len: 3,
        };
        let empty = PrefixState {
            ids: Vec::new(),
            layer_caches: vec![LayerCacheState::Attention(ring_layer(0))],
            cached_len: 0,
        };
        let full_only = PrefixState {
            ids: vec![1, 2],
            layer_caches: vec![LayerCacheState::Attention(full_layer(2))],
            cached_len: 2,
        };

        assert!(RingCheckpoint::capture(&recurrent).is_none());
        assert!(RingCheckpoint::capture(&empty).is_none());
        assert!(RingCheckpoint::capture(&full_only).is_none());
    }

    fn dense_layer(positions: usize) -> DenseAttentionCache {
        let mut cache = DenseAttentionCache::test_new();
        for position in 0..positions {
            let value = marker(position);
            cache.append(
                &[value; 2],
                &[value + 10.0; 2],
                &[value + 20.0],
                &[value + 30.0; 3],
            ).expect("kv rows store");
        }
        cache
    }

    fn recurrent_dense_widths() -> [LayerPadRowWidths; 2] {
        [
            LayerPadRowWidths::Ssm {
                conv_history_len: 4,
                state_len: 3,
                stage_history_len: 2,
                stage_history_row: 1,
            },
            LayerPadRowWidths::DenseAttention {
                even_odd_row: 2,
                pass_row: 1,
                v_row: 3,
            },
        ]
    }

    #[test]
    fn pooled_prefix_restores_partial_sum_after_a_speculative_close() {
        use proxima_primitives::driver::block_on;
        use proxima_tensor::spec::{IndexProjection, KeyPool, count_constant, input_leaf};
        let mut graph = Vec::new();
        let pool = KeyPool::new(8, 4).unwrap();
        let d = Extent::Static(2);
        let row = Extent::Static(1);
        let dimension = count_constant(&mut graph, 2);
        let int = proxima_tensor::cpu::TypedBuffer::Int32(Vec::new()).dtype();
        let partner = input_leaf(&mut graph, int, vec![d], "partner");
        let dtype = KvFormats::binary32().key.to_dtype().expect("fixture uses scalar keys");
        let mut leaf = |name, shape| input_leaf(&mut graph, dtype, shape, name);
        let hidden = leaf("hidden", vec![Extent::Static(4), d]);
        let sum = leaf("sum", vec![row, d]);
        let key = IndexProjection {
            weight: leaf("weight", vec![d, d]),
            gamma: leaf("gamma", vec![d]),
            dimension,
            epsilon: leaf("epsilon", vec![]),
            partner,
            cosine: leaf("cos", vec![row, d]),
            signed_sine: leaf("sin", vec![row, d]),
        };
        let first = key.stage::<4>(&mut graph, pool, 0, hidden, None).unwrap();
        let next_sum = Some(sum);
        let next = key.stage::<4>(&mut graph, pool, 2, hidden, Some(sum)).unwrap();
        let format = KvFormats::binary32().key;
        let mut branch = PrefixState {
            ids: vec![1, 2],
            layer_caches: vec![LayerCacheState::DenseAttention(dense_layer(2))],
            cached_len: 2,
        };
        let initial = [1., 2.];
        block_on(branch.commit_pooled_history(0, &first, 2, &format, |n| {
            (n == first.roots()[1]).then_some(initial.as_slice())
        })).unwrap();
        assert!(block_on(branch.commit_pooled_history(0, &first, 2, &format, |_| None)).is_err());
        let saved = RingCheckpoint::capture_for_prompt(&branch).unwrap();
        let LayerCacheState::DenseAttention(cache) = &mut branch.layer_caches[0] else { unreachable!() };
        for _ in 2..5 {
            cache.append(&[0.; 2], &[0.; 2], &[0.], &[0.; 3]).unwrap();
        }
        branch.ids.extend_from_slice(&[3, 4, 5]);
        branch.cached_len = 5;
        let closed = [4., 6.];
        let partial = [5., 7.];
        assert!(block_on(branch.commit_pooled_history(0, &next, 3, &format, |n| {
            (n == next.roots()[1]).then_some(closed.as_slice())
        })).is_err());
        block_on(branch.commit_pooled_history(0, &next, 3, &format, |n| {
            if n == next.roots()[1] { Some(&closed) }
            else { (n == next.roots()[2]).then_some(partial.as_slice()) }
        })).unwrap();
        let (rows, sum) = branch.pooled_history(0).unwrap();
        assert_eq!(wide(rows), closed);
        assert_eq!(sum, partial);
        branch.restore_checkpoint(&saved, &recurrent_dense_widths()[1..]).unwrap();
        let (rows, sum) = branch.pooled_history(0).unwrap();
        assert_eq!(rows.elements(), 0);
        assert_eq!(sum, initial);

        // Two closed pools, one open row and one rejected proposal.
        let span = input_leaf(&mut graph, dtype, vec![Extent::Static(8), d], "span");
        let updates = key.stage_span::<8>(&mut graph, pool, 2, span, next_sum, &[key; 8]).unwrap();
        let LayerCacheState::DenseAttention(cache) = &mut branch.layer_caches[0] else { unreachable!() };
        for _ in 2..9 {
            cache.append(&[0.; 2], &[0.; 2], &[0.], &[0.; 3]).unwrap();
        }
        branch.ids.extend_from_slice(&[3, 4, 5, 6, 7, 8, 9]);
        branch.cached_len = 9;
        let roots = updates.roots();
        let later = [9., 10.];
        for fail in [true, false] {
            let result = block_on(branch.commit_pooled_history(0, &updates, 7, &format, |node| {
                if node == roots[1] { Some(&closed) }
                else if node == roots[5] { (!fail).then_some(later.as_slice()) }
                else if node == roots[6] { Some(&partial) }
                else { panic!("read an uncommitted root") }
            }));
            assert_eq!(result.is_err(), fail);
        }
        let (rows, tail) = branch.pooled_history(0).unwrap();
        assert_eq!(wide(rows), [4., 6., 9., 10.]);
        assert_eq!(tail, partial);
        branch.restore_checkpoint(&saved, &recurrent_dense_widths()[1..]).unwrap();
        let (rows, tail) = branch.pooled_history(0).unwrap();
        assert_eq!(rows.elements(), 0);
        assert_eq!(tail, initial);
    }

    #[test]
    fn speculative_checkpoint_restores_recurrent_and_dense_without_a_ring() {
        let mut recurrent = SsmLayerCache::new(4, 3, 2);
        recurrent.conv_history.replace_from(&[4.0, 5.0, 6.0, 7.0]);
        recurrent.stage_history.replace_from(&[1.0, 2.0]);
        recurrent.state.copy_from_slice(&[10.0, 20.0, 30.0]);
        let mut branch = PrefixState {
            ids: vec![1, 2],
            layer_caches: vec![
                LayerCacheState::Ssm(recurrent),
                LayerCacheState::DenseAttention(dense_layer(2)),
            ],
            cached_len: 2,
        };
        assert!(RingCheckpoint::capture(&branch).is_none());
        let checkpoint = RingCheckpoint::capture_for_speculation(&branch)
            .expect("a recurrent and dense branch can rewind without a ring");
        assert_eq!(checkpoint.position(), 2);
        assert_eq!(checkpoint.byte_len(), 9 * size_of::<f32>());
        match &mut branch.layer_caches[0] {
            LayerCacheState::Ssm(cache) => cache.advance(&[8.0, 9.0], &[40.0, 50.0, 60.0], 4),
            _ => panic!("the first fixture layer is recurrent"),
        }
        branch.layer_caches[1] = LayerCacheState::DenseAttention(dense_layer(5));
        branch.ids.extend_from_slice(&[3, 4, 5]);
        branch.cached_len = 5;

        branch.restore_checkpoint(&checkpoint, &recurrent_dense_widths()).expect("kv rows store");

        assert_eq!(branch.cached_len, 2);
        assert_eq!(branch.ids, [1, 2]);
        match &branch.layer_caches[0] {
            LayerCacheState::Ssm(cache) => {
                assert_eq!(cache.conv_history.as_slice(), [4.0, 5.0, 6.0, 7.0]);
                assert_eq!(cache.stage_history.as_slice(), [1.0, 2.0]);
                assert_eq!(cache.state, [10.0, 20.0, 30.0]);
            }
            _ => panic!("the restored first layer remains recurrent"),
        }
        match &branch.layer_caches[1] {
            LayerCacheState::DenseAttention(cache) => {
                assert_eq!(wide(&cache.k_first), [1.0, 1.0, 2.0, 2.0]);
                assert_eq!(wide(&cache.k_second), [11.0, 11.0, 12.0, 12.0]);
                assert_eq!(wide(&cache.k_pass), [21.0, 22.0]);
                assert_eq!(wide(&cache.v), [31.0, 31.0, 31.0, 32.0, 32.0, 32.0]);
            }
            _ => panic!("the restored second layer remains dense attention"),
        }
    }

    #[test]
    fn speculative_checkpoint_full_attention_only_keeps_no_kv_copy() {
        let mut branch = PrefixState {
            ids: vec![1, 2],
            layer_caches: vec![LayerCacheState::Attention(full_layer(2))],
            cached_len: 2,
        };
        let checkpoint = RingCheckpoint::capture_for_speculation(&branch)
            .expect("an append-only full attention branch needs no copied payload");
        assert_eq!(checkpoint.byte_len(), 0);
        branch.layer_caches[0] = LayerCacheState::Attention(full_layer(5));
        branch.ids.extend_from_slice(&[3, 4, 5]);
        branch.cached_len = 5;

        branch.restore_checkpoint(
            &checkpoint,
            &[LayerPadRowWidths::Attention {
                even_odd_row: EVEN_ODD_ROW,
                v_row: V_ROW,
            }],
        ).expect("kv rows store");

        assert_eq!(branch.ids, [1, 2]);
        assert_eq!(branch.cached_len, 2);
        match &branch.layer_caches[0] {
            LayerCacheState::Attention(cache) => {
                assert_eq!(wide(&cache.k_even), [1.0, 1.0, 2.0, 2.0]);
                assert_eq!(wide(&cache.v), [1.0, 1.0, 1.0, 2.0, 2.0, 2.0]);
            }
            _ => panic!("the full attention fixture keeps its cache kind"),
        }
    }

    #[test]
    fn speculative_checkpoint_restores_zero_position() {
        let mut branch = PrefixState {
            ids: Vec::new(),
            layer_caches: vec![
                LayerCacheState::Ssm(SsmLayerCache::new(4, 3, 2)),
                LayerCacheState::DenseAttention(dense_layer(0)),
            ],
            cached_len: 0,
        };
        let checkpoint = RingCheckpoint::capture_for_speculation(&branch)
            .expect("an empty position can seed a speculative branch");
        assert_eq!(checkpoint.position(), 0);
        match &mut branch.layer_caches[0] {
            LayerCacheState::Ssm(cache) => cache.advance(&[8.0, 9.0], &[40.0, 50.0, 60.0], 4),
            _ => panic!("the fixture layer is recurrent"),
        }
        branch.layer_caches[1] = LayerCacheState::DenseAttention(dense_layer(2));
        branch.ids.extend_from_slice(&[1, 2]);
        branch.cached_len = 2;

        branch.restore_checkpoint(&checkpoint, &recurrent_dense_widths()).expect("kv rows store");

        assert!(branch.ids.is_empty());
        assert_eq!(branch.cached_len, 0);
        match &branch.layer_caches[0] {
            LayerCacheState::Ssm(cache) => {
                assert_eq!(cache.conv_history.as_slice(), [0.0; 4]);
                assert_eq!(cache.stage_history.as_slice(), [0.0; 2]);
                assert_eq!(cache.state, [0.0; 3]);
            }
            _ => panic!("the restored fixture layer is recurrent"),
        }
    }

    #[test]
    fn speculative_checkpoint_rejects_a_displaced_ring() {
        let displaced = KvRing::new(WINDOW, SLACK, EVEN_ODD_ROW, V_ROW, 1);
        let branch = PrefixState {
            ids: vec![1, 2],
            layer_caches: vec![LayerCacheState::Attention(LayerCache::test_ring(displaced, 2))],
            cached_len: 2,
        };

        assert!(RingCheckpoint::capture_for_speculation(&branch).is_none());
    }

    #[test]
    fn retention_pins_the_earliest_and_evicts_the_oldest_of_the_rest() {
        let positions = [512, 1024, 1536, 2048, 2560];

        assert_eq!(
            retained_positions(&positions, 3),
            vec![512, 2048, 2560],
            "the earliest stays, the two newest fill the rest"
        );
        assert_eq!(retained_positions(&positions, 5), positions.to_vec());
        assert_eq!(retained_positions(&positions, 1), vec![2560]);
        assert!(retained_positions(&positions, 0).is_empty());
        assert_eq!(retained_positions(&positions, 2), vec![512, 2560]);
    }

    /// Prefilling 0..5000 under a 1024 interval snapshots 1024, 2048, 3072
    /// and 4096; a cap of 3 keeps the earliest and the two newest, so the
    /// 2048 snapshot is never taken at all.
    #[test]
    fn planning_skips_the_snapshots_retention_would_evict() {
        let planned = planned_positions(&[], 0, 5000, &[], &config(1024, 3));

        assert_eq!(planned, vec![1024, 3072, 4096]);
    }

    #[test]
    fn caller_marks_and_the_resume_point_join_the_interval_positions() {
        let planned = planned_positions(&[], 1500, 4000, &[1800, 3999], &config(1024, 8));

        assert_eq!(planned, vec![1500, 1800, 2048, 3072, 3999]);
    }

    #[test]
    fn a_position_already_checkpointed_or_outside_the_prefill_range_is_not_planned() {
        let planned = planned_positions(&[1024], 1024, 3000, &[1024, 7000, 400], &config(1024, 8));

        assert_eq!(planned, vec![2048]);
    }

    #[test]
    fn planning_is_empty_when_checkpoints_are_off_or_the_ring_has_no_slack() {
        assert!(planned_positions(&[], 0, 5000, &[2000], &config(1024, 0)).is_empty());
        let no_slack = PromptCacheConfig {
            ring_rewind_slack: 0,
            ..config(1024, 4)
        };
        assert!(planned_positions(&[], 0, 5000, &[2000], &no_slack).is_empty());
    }

    #[test]
    fn marks_alone_plan_when_the_interval_is_zero() {
        let planned = planned_positions(&[], 0, 5000, &[2000, 3500], &config(0, 4));

        assert_eq!(planned, vec![2000, 3500]);
    }
}
