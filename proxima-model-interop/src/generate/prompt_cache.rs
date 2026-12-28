//! The per-model prompt cache: a bounded, least-recently-used set of
//! [`PrefixState`]s keyed by the token ids they cover, so a request whose
//! prompt shares a prefix with an earlier one prefills only the tokens past
//! the shared part (`proxima-tensor/specs/prefix-cache-reuse/SPEC.md`).
//!
//! This composes [`PrefixState`] (the `(ids, layer_caches, cached_len)` triple
//! [`LoadedModel::prefill_prefix`] already returns) and the seeded decode loop
//! [`LoadedModel::run_decode_loop_observed_seeded`] already resumes from; it
//! adds only the matching and the bookkeeping. Reach for
//! [`LoadedModel::prefill_prefix`] + [`LoadedModel::generate_from_prefix`]
//! when the caller owns the one state and knows the split point; reach for
//! this cache, enabled through [`crate::ServingConfig::prompt_cache`], when
//! requests arrive whole and the shared prefix has to be found.
//!
//! Matching is on token ids, never text. llama-server (`tools/server/
//! server-context.cpp`, upstream `f1ea20621`) keeps `slot.prompt.tokens` as
//! the prompt AND the tokens generated from it and matches the next prompt
//! against that whole sequence (`server-common.cpp:697-709`); the entry stored
//! here is the same sequence ([`PrefixState::ids`] is the prompt plus every
//! generated token the model has forward-passed).
//!
//! The lock is held only to take an entry out, or put one back, never across
//! a decode: a request owns its taken state for the whole generation, so a
//! second request on the same model sees no entry and prefills in full rather
//! than waiting. Taking an entry out also copies and rotates the rows of the
//! chunks a shifting request will move ([`super::chunk_shift`]), host work on
//! those rows alone, before the entry is rewound. [`super::prewarm`] fills the
//! same entries ahead of a request through the same lookup, and
//! [`super::prewarm_gate`] decides who holds the device when a request and a
//! prewarm meet.

use core::ops::{ControlFlow, Range};
use std::collections::BTreeMap;
use std::path::Path;
use std::time::Duration;

use crate::block_file::model_digest;
use crate::disk_cold_tier::DiskColdTier;
use crate::mapped_residency::{MappedResidency, Pinned};
use crate::memory_reclaim::{ReclaimSettings, RegionLedger, Released, monotonic_now, read_used_fraction};

use proxima_telemetry::{debug, error, warn};

use super::block_bloom::{BlockFilter, block_hashes};
use super::chunk_shift::MovedRun;
use super::prefix_trie::{PrefixTrie, SubBlock, TrieError};
use super::prewarm_gate::PendingRequest;
use super::*;

/// Keep the stable preamble when a chat renderer revises recent turns.
/// The two recent boundaries cover a changed question and a rewritten
/// exchange. Each must lie on the original evaluation grid.
const CHAT_ANCHORS: usize = 3;
type ChatStops = arrayvec::ArrayVec<usize, CHAT_ANCHORS>;

fn shared_turn_chunks(ids: &[u32], width: usize, limit: usize, end: impl Fn(u32) -> bool) -> ChatStops {
    let mut stops = ChatStops::new();
    if width == 0 || limit == 0 || ids.len() <= width {
        return stops;
    }
    let ends = ids[width - 1..].iter().enumerate().filter_map(|(offset, &id)| {
        end(id).then(|| (width + offset).min(ids.len() - 1) / width * width)
    });
    let mut ends = ends.peekable();
    if let Some(&first) = ends.peek() {
        stops.push(first);
        if limit > 1 {
            let mut recent = ends.rev();
            let last = recent.next().unwrap_or(first);
            let history = recent.next().unwrap_or(last);
            if limit >= CHAT_ANCHORS && let Some(previous) = recent.nth(1)
                && previous > first && previous < history
            {
                stops.push(previous);
            }
            if history > first {
                stops.push(history);
            }
        }
    }
    stops
}

/// Length of the shared token prefix of `left` and `right`.
pub(super) fn longest_common_prefix(left: &[u32], right: &[u32]) -> usize {
    left.iter()
        .zip(right)
        .take_while(|(left_id, right_id)| left_id == right_id)
        .count()
}

/// Whether an entry whose stored sequence shares `lcp` tokens with a prompt
/// of `prompt_len` tokens may be reused. An entry the prompt extends whole
/// (`lcp == stored_len`) always may: nothing is rewound, so nothing is lost.
/// Otherwise the shared prefix must cover more than `min_similarity_milli`
/// thousandths of the prompt, llama-server's `f_sim_cur > slot_prompt_similarity`
/// with `f_sim_cur = lcp / prompt_len` (`server-context.cpp:1563-1571`);
/// `0` accepts any overlap past the first token.
pub(super) const fn entry_is_reusable(
    lcp: usize,
    stored_len: usize,
    prompt_len: usize,
    min_similarity_milli: u32,
) -> bool {
    lcp > 0 && (lcp == stored_len || lcp * 1000 > min_similarity_milli as usize * prompt_len)
}

/// One rule for choosing which entry a full cache gives up. A rule list is
/// tried in order and the first rule that selects an entry decides.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvictionRule {
    /// Selects the first entry that is an unused follow-up branch.
    Branch,
    /// Selects the entry with the lowest stamp, and always selects one when
    /// any entry exists.
    Oldest,
}

fn rule_victim(
    candidates: impl Iterator<Item = (u64, bool)> + Clone,
    rules: &[EvictionRule],
) -> Option<u64> {
    rules
        .iter()
        .find_map(|rule| match rule {
            EvictionRule::Branch => candidates.clone().find(|&(_, is_branch)| is_branch),
            EvictionRule::Oldest => candidates.clone().next(),
        })
        .map(|(stamp, _)| stamp)
}

/// How a request used the cache (the spec's `cache_path`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CachePath {
    /// The whole stored sequence is a prefix of the prompt: nothing rewound.
    Extend,
    /// The prompt diverges inside the stored sequence: every layer was
    /// rewound to the shared prefix first.
    Rewind,
    /// The prompt diverges further back than the ring layers can rewind: a
    /// checkpoint at or before the shared prefix restored their rows, and the
    /// request prefilled from the checkpoint onward.
    Checkpoint,
    /// Runs of the prompt past the shared prefix were found elsewhere in the
    /// entry and moved to their new positions with their keys re-rotated
    /// ([`crate::PromptCacheConfig::cache_reuse_min`]); the tokens
    /// between them were prefilled.
    Shift,
    /// The entry that served the request came back from a cold tier;
    /// `lcp` and `reused_tokens` say how much of it was used.
    Tier,
    /// The live conversation's device KV served the request in place: rewound to `lcp`, with no
    /// host rows read or written, and only the tokens past `lcp` prefilled.
    Resident,
    /// No entry could be reused; the whole prompt was prefilled.
    Miss,
}

impl CachePath {
    /// The telemetry label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Extend => "extend",
            Self::Rewind => "rewind",
            Self::Checkpoint => "checkpoint",
            Self::Shift => "shift",
            Self::Tier => "tier",
            Self::Resident => "resident",
            Self::Miss => "miss",
        }
    }
}

/// Why a request found nothing to reuse.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MissReason {
    /// The cache holds no entry.
    Empty,
    /// A layer's rows could not be cut back to whole rows of their stored format.
    StoreFault,
    /// Every entry was built under a different `CacheKey`: its rows are not
    /// the rows this request would compute.
    ConfigMismatch,
    /// No entry shares even the first token with the prompt.
    NoCommonPrefix,
    /// Entries share a prefix with the prompt, but none covers enough of it
    /// ([`crate::PromptCacheConfig::min_similarity_milli`]) and none is
    /// extended whole: reusing one would rewind it to a few rows and destroy
    /// what it caches, so the request builds an entry of its own and every
    /// older one stays.
    BelowSimilarity,
    /// A sliding-window layer would need rows its ring has already
    /// overwritten: rewinding `rewind_rows` tokens exceeds the `slack_rows`
    /// the ring keeps past its window.
    RingSlackExceeded {
        /// Tokens the rewind would drop from the stored sequence.
        rewind_rows: usize,
        /// Rows the ring keeps past its window.
        slack_rows: usize,
    },
    /// The entry's ring rows before `restored_at - window` belong to a state a
    /// checkpoint replaced, so a rewind to before `restored_at` would read
    /// them.
    RingRowsStale {
        /// Position of the checkpoint the entry was last restored to.
        restored_at: usize,
    },
    /// A layer holds state that cannot be rewound (a recurrent layer, or a
    /// cache shape this build does not truncate).
    UnrewindableLayer,
    /// The best match was a cold entry whose tier read failed, so the request
    /// prefilled in full.
    TierRestoreFailed,
}

impl MissReason {
    /// The telemetry label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Empty => "empty",
            Self::ConfigMismatch => "config_mismatch",
            Self::NoCommonPrefix => "no_common_prefix",
            Self::BelowSimilarity => "below_similarity",
            Self::RingSlackExceeded { .. } => "ring_slack_exceeded",
            Self::RingRowsStale { .. } => "ring_rows_stale",
            Self::UnrewindableLayer => "unrewindable_layer",
            Self::TierRestoreFailed => "tier_restore_failed",
            Self::StoreFault => "store_fault",
        }
    }
}

/// What one request took from the cache: the numbers behind the spec's
/// `cache_lcp`, `cache_reused_tokens`, `cache_prefilled_tokens`,
/// `cache_path`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheReport {
    /// Tokens the prompt shares with the entry it matched (capped one short
    /// of the prompt, so the last token is always forwarded).
    pub lcp: usize,
    /// Tokens served from the cache without a forward pass: `lcp`, or the
    /// position of the checkpoint restored when the entry came back through a
    /// checkpoint, plus [`Self::shifted_tokens`] when `path` is
    /// [`CachePath::Shift`].
    pub reused_tokens: usize,
    /// Tokens of the prompt the forward pass had to prefill.
    pub prefilled_tokens: usize,
    /// How the entry was used.
    pub path: CachePath,
    /// Why nothing was reused, when `path` is [`CachePath::Miss`].
    pub miss: Option<MissReason>,
    /// Tokens of the reused rows an anticipatory prefill produced
    /// ([`LoadedModel::prewarm`], the end-of-answer trigger) rather than an
    /// earlier request: the part of `reused_tokens` the prewarm paid for.
    pub prewarm_hit_tokens: usize,
    /// How long the request waited for a running prewarm to yield the device
    /// before its own lookup could start; zero when none was running.
    pub prewarm_wait: Duration,
    /// Tokens of the reused rows past the answer, which a drafted follow-up
    /// branch ([`crate::PromptCacheConfig::follow_up_branches`]) had already
    /// prefilled; `0` when the entry was not a branch or the request left it
    /// at the shared answer.
    pub follow_up_hit_tokens: usize,
    /// Tokens of `reused_tokens` that were moved from another position of the
    /// entry rather than kept in place; `0` unless `path` is
    /// [`CachePath::Shift`].
    pub shifted_tokens: usize,
}

impl CacheReport {
    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
    fn resident(keep: usize, prompt_tokens: usize) -> Self {
        Self {
            lcp: keep,
            reused_tokens: keep,
            prefilled_tokens: prompt_tokens - keep,
            path: CachePath::Resident,
            miss: None,
            prewarm_hit_tokens: 0,
            prewarm_wait: Duration::ZERO,
            follow_up_hit_tokens: 0,
            shifted_tokens: 0,
        }
    }

    fn miss(prompt_tokens: usize, reason: MissReason) -> Self {
        Self {
            lcp: 0,
            reused_tokens: 0,
            prefilled_tokens: prompt_tokens,
            path: CachePath::Miss,
            miss: Some(reason),
            prewarm_hit_tokens: 0,
            prewarm_wait: Duration::ZERO,
            follow_up_hit_tokens: 0,
            shifted_tokens: 0,
        }
    }
}

fn relabel_after_tier(report: CacheReport, restored: &Result<bool, InteropError>) -> CacheReport {
    match (restored, report.miss) {
        (Ok(true), None) => CacheReport {
            path: CachePath::Tier,
            ..report
        },
        (Err(_), Some(_)) => CacheReport {
            miss: Some(MissReason::TierRestoreFailed),
            ..report
        },
        _ => report,
    }
}

/// Whether a ring layer that has seen `stored_len` positions still holds
/// every row a window ending at `target_len` reads. Position `p` lives in row
/// `p % capacity`, so it is overwritten once position `p + capacity` has been
/// written; the window needs positions `target_len - window ..` onward, and
/// the first of them survives iff `first_needed + capacity >= stored_len`.
/// For `target_len >= window` that is `stored_len - target_len <= slack`.
///
/// `restored_at` is the checkpoint position the rows were last restored to
/// (`0` for a ring only ever written forward): a restore writes the window
/// ending there and nothing before it, so a window starting earlier than
/// `restored_at - window` would read rows of the state the restore replaced.
fn ring_rewind_fits(
    stored_len: usize,
    target_len: usize,
    restored_at: usize,
    ring: &KvRing,
) -> bool {
    let first_needed = target_len.saturating_sub(ring.window);
    let first_valid = restored_at.saturating_sub(ring.window);
    ring.write_offset == 0
        && first_needed >= first_valid
        && (target_len == 0 || first_needed + ring.capacity >= stored_len)
}

impl PrefixState {
    /// A full copy of this state's rows, for a branch that diverges from it.
    /// This clones every layer's cache, so its cost is the entry's own
    /// [`Self::byte_len`].
    pub(super) fn branch(&self) -> Self {
        Self {
            ids: self.ids.clone(),
            layer_caches: self.layer_caches.clone(),
            cached_len: self.cached_len,
        }
    }

    /// The first reason this state cannot be rewound to `target_len` tokens,
    /// `None` when every layer can. `restored_at` is the checkpoint position
    /// the ring rows were last restored to, `0` when never.
    fn rewind_refusal(
        &self,
        target_len: usize,
        restored_at: usize,
        widths: &[LayerPadRowWidths],
    ) -> Option<MissReason> {
        if widths.len() != self.layer_caches.len() {
            return Some(MissReason::UnrewindableLayer);
        }
        self.layer_caches
            .iter()
            .zip(widths)
            .find_map(|(state, width)| match (state, width) {
                (LayerCacheState::SharedFromLayer, _) => None,
                (LayerCacheState::Attention(cache), _) if cache.ring_geometry().is_some() => cache
                    .ring_geometry()
                    .and_then(|ring| self.ring_refusal(target_len, restored_at, ring)),
                (LayerCacheState::Attention(_), LayerPadRowWidths::Attention { .. }) => None,
                _ => Some(MissReason::UnrewindableLayer),
            })
    }

    fn ring_refusal(
        &self,
        target_len: usize,
        restored_at: usize,
        ring: &KvRing,
    ) -> Option<MissReason> {
        if ring.write_offset != 0 {
            return Some(MissReason::UnrewindableLayer);
        }
        if ring_rewind_fits(self.cached_len, target_len, restored_at, ring) {
            return None;
        }
        let stale =
            target_len.saturating_sub(ring.window) < restored_at.saturating_sub(ring.window);
        Some(if stale {
            MissReason::RingRowsStale { restored_at }
        } else {
            MissReason::RingSlackExceeded {
                rewind_rows: self.cached_len - target_len,
                slack_rows: ring.capacity - ring.window,
            }
        })
    }

    /// Rewinds this state to its first `target_len` tokens: full-attention
    /// layers truncate their rows, ring layers keep theirs (their rows are
    /// addressed by position, so rewinding is `cached_len` going back --
    /// [`LayerCache::truncate`]'s own doc) and are checked to still hold the
    /// window, and a shared-KV layer follows its donor. All-or-nothing: on
    /// `Err` the state is untouched. Past what the ring holds,
    /// [`Self::restore_checkpoint`] is the way back.
    pub(super) fn rewind_to(
        &mut self,
        target_len: usize,
        restored_at: usize,
        widths: &[LayerPadRowWidths],
    ) -> Result<(), MissReason> {
        if target_len >= self.cached_len {
            return Ok(());
        }
        if let Some(reason) = self.rewind_refusal(target_len, restored_at, widths) {
            return Err(reason);
        }
        for (state, width) in self.layer_caches.iter_mut().zip(widths) {
            if let (
                LayerCacheState::Attention(cache),
                LayerPadRowWidths::Attention {
                    even_odd_row,
                    v_row,
                },
            ) = (state, width)
            {
                cache
                    .truncate(target_len, *even_odd_row, *v_row)
                    .map_err(|_| MissReason::StoreFault)?;
            }
        }
        self.ids.truncate(target_len);
        self.cached_len = target_len;
        Ok(())
    }

    /// Host bytes this state holds: its ids plus every layer's cache rows,
    /// counted by allocated capacity because that is what the heap keeps.
    pub(super) fn byte_len(&self) -> usize {
        let float_bytes = |capacities: &[usize]| -> usize {
            capacities
                .iter()
                .map(|capacity| capacity * size_of::<f32>())
                .sum()
        };
        let packed_bytes = |rows: &[&PackedRows]| -> usize {
            rows.iter().map(|rows| rows.capacity_bytes()).sum()
        };
        let layer_bytes: usize = self
            .layer_caches
            .iter()
            .map(|state| match state {
                LayerCacheState::Attention(cache) => {
                    packed_bytes(&[&cache.k_even, &cache.k_odd, &cache.v])
                        + cache.block_summaries.capacity() * size_of::<Vec<f32>>()
                        + cache
                            .block_summaries
                            .iter()
                            .map(|record| record.capacity() * size_of::<f32>())
                            .sum::<usize>()
                }
                LayerCacheState::DenseAttention(cache) => {
                    packed_bytes(&[&cache.k_first, &cache.k_second, &cache.k_pass, &cache.v])
                        + cache.index.as_ref().map_or(0, |index| index.byte_len())
                }
                LayerCacheState::ShortConv(cache) => {
                    float_bytes(&[cache.history.capacity()])
                        + cache.roll_indices.capacity() * size_of::<i32>()
                }
                LayerCacheState::Ssm(cache) => float_bytes(&[
                    cache.conv_history.capacity(),
                    cache.state.capacity(),
                    cache.stage_history.capacity(),
                ]),
                LayerCacheState::SharedFromLayer => 0,
            })
            .sum();
        layer_bytes + self.ids.capacity() * size_of::<u32>()
    }
}

/// Where the prompt cache hands an entry it is evicting, so the entry stays
/// reachable at a cost lower than its rows in memory.
///
/// `PromptCache::store` calls `demote` for each entry its budget evicts. A
/// tier composes `PrefixState::to_block_file` and
/// `PrefixState::from_block_file` with its own file code to keep the copy.
/// The slot is a trait and not a pipe because a demote runs inside the
/// synchronous cache store under the cache lock, and a pipe's call is
/// asynchronous. `install` is a method here and not a `LoadedModel` setter
/// because a tier and the way to install it travel together, and not a
/// `PromptCacheConfig` field because that config is `Copy`. A tier must not
/// call back into the cache: `demote` and `discard` run under its lock.
pub trait ColdTier: Send + Sync {
    /// Takes a copy of an entry the cache is evicting and returns how many
    /// bytes the tier now holds for it; `Err` means it could not take it.
    fn demote(&self, stamp: u64, ids: &[u32], state: &PrefixState) -> Result<u64, InteropError>;

    /// The entry left the cache; the tier frees its copy.
    fn discard(&self, stamp: u64) -> Result<(), InteropError>;

    /// Rebuilds the entry the tier holds for `stamp`, given the ids and
    /// cached length the cache kept for it; `Err` means the tier cannot.
    /// The cache calls this without holding its lock.
    fn promote(
        &self,
        stamp: u64,
        ids: &[u32],
        cached_len: usize,
    ) -> Result<PrefixState, InteropError>;

    /// Makes `model`'s prompt cache hand its evicted entries to this tier.
    /// `max_entries` bounds the cold entries the cache keeps; past it the
    /// oldest cold entry is discarded. `byte_budget` bounds the sum of the
    /// bytes `demote` reported; past it the oldest cold entry is discarded.
    fn install(self: Arc<Self>, model: &LoadedModel<'_>, max_entries: usize, byte_budget: u64)
    where
        Self: Sized + 'static,
    {
        model
            .prompt_cache
            .lock()
            .set_cold(self, max_entries, byte_budget);
    }
}

struct ColdSlot {
    // an open set of tiers behind one slot on the non-generic model type
    tier: Arc<dyn ColdTier>,
    max_entries: usize,
    byte_budget: u64,
}

impl ColdSlot {
    fn demote(&self, stamp: u64, entry: &mut CacheEntry) -> Result<(), InteropError> {
        let bytes = self.tier.demote(stamp, &entry.state.ids, &entry.state)?;
        debug!(
            cache_stamp = stamp,
            tier_bytes = bytes,
            "prompt cache entry moved to its cold tier"
        );
        entry.state.layer_caches = Vec::new();
        entry.prediction = None;
        entry.checkpoints = Vec::new();
        entry.moved = Vec::new();
        entry.prewarmed = None;
        entry.branch_base = None;
        entry.cold = Some(ColdHold {
            tier: Arc::clone(&self.tier),
            stamp,
            bytes,
        });
        Ok(())
    }
}

/// Owns the tier's copy of one cold entry, so every way the entry leaves the
/// cache frees that copy.
struct ColdHold {
    tier: Arc<dyn ColdTier>,
    stamp: u64,
    bytes: u64,
}

impl Drop for ColdHold {
    fn drop(&mut self) {
        if let Err(error) = self.tier.discard(self.stamp) {
            error!(
                cache_stamp = self.stamp,
                tier_error = %error,
                "cold prompt cache entry could not be removed from its tier"
            );
        }
    }
}

/// What the cache lock must not be held across: the tier read of one cold
/// entry. The cache hands this out under its lock, the read runs without it,
/// and [`PromptCache::thaw`] takes the outcome back under the lock.
pub(super) struct ColdRead {
    pub(super) stamp: u64,
    ids: Vec<u32>,
    cached_len: usize,
    tier: Arc<dyn ColdTier>,
}

impl ColdRead {
    fn read(&self) -> Result<PrefixState, InteropError> {
        self.tier.promote(self.stamp, &self.ids, self.cached_len)
    }
}

/// One cached conversation: the state, the checkpoints that let it rewind
/// past its ring's slack, and where the rings were last restored to.
pub(super) struct CacheEntry {
    prediction: Option<prediction::Prefix>,
    pub(super) state: PrefixState,
    /// What `state` was built under; only a request with an equal key may
    /// resume it.
    pub(super) key: CacheKey,
    /// Ascending by position, every one a snapshot of `state.ids[..position]`.
    pub(super) checkpoints: Vec<RingCheckpoint>,
    /// Position of the checkpoint the rings were last restored to, `0` when
    /// they were only ever written forward ([`ring_rewind_fits`]).
    pub(super) restored_at: usize,
    /// The rows of `state` an anticipatory prefill produced, so the request
    /// that reuses them can report what the prewarm saved it.
    pub(super) prewarmed: Option<Range<usize>>,
    /// Set on a drafted follow-up branch: the length of the answer prefix it
    /// shares with the entry it was cloned from. An unused branch is evicted
    /// before any entry a request produced.
    pub(super) branch_base: Option<usize>,
    /// Which content blocks the stored ids hold, set when the cache stores
    /// the entry (`PromptCache::visit_candidates`).
    pub(super) bloom: Option<BlockFilter>,
    /// Chunks the lookup lifted out of the stored rows before it rewound them,
    /// in prompt order; the request writes each at its position as its prefill
    /// reaches it ([`CacheEntry::apply_moved`]).
    pub(super) moved: Vec<MovedRun>,
    cold: Option<ColdHold>,
}

impl CacheEntry {
    pub(super) const fn new(state: PrefixState, key: CacheKey) -> Self {
        Self {
            prediction: None,
            state,
            key,
            checkpoints: Vec::new(),
            restored_at: 0,
            prewarmed: None,
            branch_base: None,
            bloom: None,
            moved: Vec::new(),
            cold: None,
        }
    }

    const fn is_cold(&self) -> bool {
        self.cold.is_some()
    }

    /// An entry holding nothing yet, for a request or prewarm no entry served.
    pub(super) const fn empty(key: CacheKey) -> Self {
        Self::new(
            PrefixState {
                ids: Vec::new(),
                layer_caches: Vec::new(),
                cached_len: 0,
            },
            key,
        )
    }

    /// Records that rows `start..end` came from a prewarm, joining a range
    /// that ends where this one starts.
    pub(super) fn mark_prewarmed(&mut self, start: usize, end: usize) {
        if end <= start {
            return;
        }
        let joined = match self.prewarmed.take() {
            Some(held) if held.end >= start => held.start.min(start)..end,
            _ => start..end,
        };
        self.prewarmed = Some(joined);
    }

    /// Cuts the prewarmed range down to the rows the entry still holds.
    fn clamp_prewarmed(&mut self) {
        let held = self.state.cached_len;
        self.prewarmed = self
            .prewarmed
            .take()
            .map(|range| range.start..range.end.min(held))
            .filter(|range| range.start < range.end);
    }

    pub(super) fn prewarmed_len(&self) -> usize {
        self.prewarmed.as_ref().map_or(0, ExactSizeIterator::len)
    }

    pub(super) fn checkpoint_positions(&self) -> Vec<usize> {
        self.checkpoints
            .iter()
            .map(RingCheckpoint::position)
            .collect()
    }

    pub(super) fn byte_len(&self) -> usize {
        self.state.byte_len()
            + self.prediction.as_ref().map_or(0, prediction::Prefix::bytes)
            + self
                .checkpoints
                .iter()
                .map(RingCheckpoint::byte_len)
                .sum::<usize>()
            + self.bloom.as_ref().map_or(0, BlockFilter::byte_len)
    }

    /// The state to hand a decode loop as its seed, `None` while nothing is
    /// cached yet (the loop builds fresh caches for `None`).
    pub(super) fn take_state(&mut self) -> Option<PrefixState> {
        (self.state.cached_len > 0).then(|| {
            core::mem::replace(
                &mut self.state,
                PrefixState {
                    ids: Vec::new(),
                    layer_caches: Vec::new(),
                    cached_len: 0,
                },
            )
        })
    }

    /// Adds `checkpoint` in position order, then evicts down to `max`
    /// ([`retain_checkpoints`]).
    pub(super) fn insert_checkpoint(&mut self, checkpoint: RingCheckpoint, max: usize) {
        match self.checkpoints.binary_search_by_key(&checkpoint.position(), RingCheckpoint::position) {
            Ok(index) => self.checkpoints[index] = checkpoint,
            Err(index) => self.checkpoints.insert(index, checkpoint),
        }
        retain_checkpoints(&mut self.checkpoints, max);
    }

    /// Brings the entry to `resume_len` tokens: a rewind when the rings hold
    /// the window, otherwise the nearest checkpoint at or before `resume_len`.
    /// Checkpoints past the new length describe a sequence the prompt has left
    /// and are dropped (llama-server erases `pos_max > pos_next`,
    /// `server-context.cpp:3367-3378`). On `Err` the entry is untouched.
    fn resume(
        &mut self,
        resume_len: usize,
        widths: &[LayerPadRowWidths],
    ) -> Result<CachePath, MissReason> {
        let path = if resume_len >= self.state.cached_len {
            CachePath::Extend
        } else {
            CachePath::Rewind
        };
        if resume_len != self.state.cached_len {
            self.prediction = None;
        }
        match self.state.rewind_to(resume_len, self.restored_at, widths) {
            Ok(()) => {
                self.checkpoints
                    .retain(|held| held.position() <= resume_len);
                Ok(path)
            }
            Err(
                reason @ (MissReason::RingSlackExceeded { .. }
                | MissReason::RingRowsStale { .. }
                | MissReason::UnrewindableLayer),
            ) => self.restore_nearest(resume_len, widths).ok_or(reason),
            Err(reason) => Err(reason),
        }
    }

    fn restore_nearest(
        &mut self,
        resume_len: usize,
        widths: &[LayerPadRowWidths],
    ) -> Option<CachePath> {
        if widths.len() != self.state.layer_caches.len() {
            return None;
        }
        let index = self
            .checkpoints
            .iter()
            .rposition(|held| held.position() <= resume_len)?;
        self.checkpoints.truncate(index + 1);
        let position = self.checkpoints[index].position();
        self.state
            .restore_checkpoint(&self.checkpoints[index], widths)
            .ok()?;
        self.restored_at = position;
        Some(CachePath::Checkpoint)
    }
}

/// What lifts the chunks out of an entry the prompt shares past its prefix,
/// given the entry before it is rewound and the prefix length
/// ([`LoadedModel::lift_chunks`]).
pub(super) type Lift<'lift> = &'lift mut dyn FnMut(&CacheEntry, usize) -> Vec<MovedRun>;

/// Keep a uniform evaluation grid. Fit it once to the first reusable
/// full-width terminator, falling back to a short turn only while no
/// full-width anchor exists. A request
/// without a complete turn keeps the caller's maximum width.
pub(super) struct TurnGrid<'a, F> {
    pub(super) ids: &'a [u32],
    pub(super) end: F,
}

impl<F: Fn(u32) -> bool> Pipe for TurnGrid<'_, F> {
    type In = usize;
    type Out = usize;
    type Err = core::convert::Infallible;

    async fn call(&self, width: usize) -> Result<usize, Self::Err> {
        // The configured width is a ceiling. A turn ending just below it
        // can fill one tile and leave the reply header for a cache hit.
        // Reuse the lower bound of a two-tile fit so a short preamble
        // cannot shrink every subsequent evaluation to a handful of rows.
        let minimum = width.div_ceil(2);
        if width == 0 || self.ids.len() <= minimum {
            return Ok(width);
        }
        let complete = &self.ids[..self.ids.len() - 1];
        // Preserve an established multi-tile grid. A short system preamble
        // must not displace the first full turn and increase replay work.
        let Some(offset) = complete.get(width - 1..)
            .and_then(|tail| tail.iter().position(|&id| (self.end)(id)))
        else {
            let head = &complete[minimum - 1..complete.len().min(width - 1)];
            return Ok(head.iter().position(|&id| (self.end)(id))
                .map_or(width, |offset| minimum + offset));
        };
        let anchor = width + offset;
        let parts = anchor.div_ceil(width);
        let fitted = anchor / parts;
        // Keep the larger tile on a tie. A short remainder may already
        // be smaller than the cost of rounding all parts down.
        Ok(if anchor % fitted < anchor % width { fitted } else { width })
    }
}

/// A restored stream already has the early fallback. Advance only to the
/// completed turn before the current question. A lone terminator in the
/// suffix may belong to the question itself. Never split a prefill chunk.
fn chat_stops(ids: &[u32], held: usize, width: usize, limit: usize, end: impl Fn(u32) -> bool) -> ChatStops {
    if held == 0 {
        return shared_turn_chunks(ids, width, limit, end);
    }
    let mut stops = ChatStops::new();
    if limit < 2 || width == 0 || !held.is_multiple_of(width) || ids.len().saturating_sub(held) <= width {
        return stops;
    }
    let mut recent = ids[held..].iter().enumerate().rev().filter(|&(_, &id)| end(id));
    if let Some((offset, _)) = recent.nth(1) {
        // A renderer can rewrite the end of the previous reply when it
        // becomes history. Leave one full evaluation chunk for that edit.
        let complete = ((offset + 1) / width).saturating_sub(1) * width;
        if complete != 0 {
            stops.push(held + complete);
        }
    }
    stops
}

fn ids_in(entries: &BTreeMap<u64, CacheEntry>, stamp: u64) -> Option<&[u32]> {
    entries.get(&stamp).map(|entry| entry.state.ids.as_slice())
}

/// The entries one [`LoadedModel`] keeps, keyed by the stamp each was stored
/// under, so the least recently used is the lowest stamp.
pub(super) struct PromptCache {
    entries: BTreeMap<u64, CacheEntry>,
    index: PrefixTrie,
    next_stamp: u64,
    bloom_bits: u32,
    bloom_hashes: u32,
    last_report: Option<CacheReport>,
    prewarm_suffix: Vec<u32>,
    follow_up_closing: Vec<u32>,
    eviction_rules: Vec<EvictionRule>,
    cold: Option<ColdSlot>,
    ledger: RegionLedger,
    clock: fn() -> Duration,
}

#[cfg(test)]
/// What the per-entry content filters say about a prompt whose prefix stopped
/// matching: how many entries probably hold a block of its later content, and
/// at which of the prompt's blocks.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(super) struct BloomCandidates {
    /// Entries with at least one probable block.
    pub(super) entries: usize,
    /// `(entry stamp, prompt block index)` for every probable block.
    pub(super) blocks: Vec<(u64, usize)>,
}

/// Fan out one borrowed outcome. The first sink publishes it and releases
/// the cache guard before the recorder can run.
fn publish_lookup(
    report: &CacheReport,
    publish: impl FnOnce(&CacheReport),
    counts: Option<(usize, usize)>,
) {
    use core::ops::ControlFlow;
    use proxima_primitives::pipe::{DrainFanOut, DrainSink};

    enum Sink<F> {
        Publish(Option<F>),
        Log(Option<(usize, usize)>),
    }

    impl<F: FnOnce(&CacheReport)> DrainSink for Sink<F> {
        type Item = CacheReport;

        fn accept(&mut self, report: &CacheReport) -> ControlFlow<()> {
            match self {
                Self::Publish(slot) => {
                    if let Some(publish) = slot.take() {
                        publish(report);
                    }
                }
                Self::Log(Some((entries, blocks))) => log_lookup(report, *entries, *blocks),
                Self::Log(None) => {}
            }
            ControlFlow::Continue(())
        }
    }

    DrainFanOut::new([Sink::Publish(Some(publish)), Sink::Log(counts)]).push_best_effort(report);
}

fn log_lookup(report: &CacheReport, entries: usize, blocks: usize) {
    debug!(
        cache_lcp = report.lcp as u64,
        cache_reused_tokens = report.reused_tokens as u64,
        cache_shifted_tokens = report.shifted_tokens as u64,
        cache_prefilled_tokens = report.prefilled_tokens as u64,
        cache_path = report.path.as_str(),
        cache_miss_reason = report.miss.map_or("none", MissReason::as_str),
        prewarm_hit_tokens = report.prewarm_hit_tokens as u64,
        follow_up_hit_tokens = report.follow_up_hit_tokens as u64,
        prewarm_wait_ns = u64::try_from(report.prewarm_wait.as_nanos()).unwrap_or(u64::MAX),
        bloom_candidate_entries = entries as u64,
        bloom_candidate_blocks = blocks as u64,
        "prompt cache lookup"
    );
}

impl PromptCache {
    #[cfg(all(test, feature = "metal", target_os = "macos"))]
    pub(super) fn entry_count(&self) -> usize {
        self.entries.len()
    }

    pub(super) fn new() -> Self {
        let standard = PromptCacheConfig::standard();
        Self {
            entries: BTreeMap::new(),
            index: PrefixTrie::new(
                standard.block_tokens as usize,
                standard.max_entries as usize,
            ),
            next_stamp: 0,
            bloom_bits: standard.bloom_bits_per_entry,
            bloom_hashes: standard.bloom_hashes,
            last_report: None,
            prewarm_suffix: Vec::new(),
            follow_up_closing: Vec::new(),
            eviction_rules: vec![EvictionRule::Branch, EvictionRule::Oldest],
            cold: None,
            ledger: RegionLedger::new(),
            clock: monotonic_now,
        }
    }

    pub(super) fn set_eviction_rules(
        &mut self,
        rules: &[EvictionRule],
    ) -> Result<(), InteropError> {
        if rules.last() != Some(&EvictionRule::Oldest) {
            return Err(InteropError::UnsupportedServingConfig(
                "eviction rules must end with the oldest rule so a full cache always has a victim"
                    .into(),
            ));
        }
        self.eviction_rules = rules.to_vec();
        Ok(())
    }

    pub(super) fn set_cold(
        &mut self,
        tier: Arc<dyn ColdTier>,
        max_entries: usize,
        byte_budget: u64,
    ) {
        self.cold = Some(ColdSlot {
            tier,
            max_entries,
            byte_budget,
        });
    }

    #[cfg(test)]
    pub(super) fn set_clock(&mut self, clock: fn() -> Duration) {
        self.clock = clock;
    }

    /// Moves every hot entry idle for `idle_secs`, then the least recently used while `used_fraction` stays at `pressure_milli`, to the cold tier (or drops it when none is installed).
    pub(super) fn reclaim(
        &mut self,
        idle_secs: u64,
        pressure_milli: u32,
        used_fraction: impl FnMut() -> f64,
    ) -> Result<Vec<Released>, InteropError> {
        let mut ledger = std::mem::take(&mut self.ledger);
        let now = (self.clock)();
        let released = ledger.reclaim(now, idle_secs, pressure_milli, used_fraction, |stamp, _| {
            self.evict(stamp);
            Ok(())
        });
        self.ledger = ledger;
        released
    }

    pub(super) fn set_follow_up_closing(&mut self, closing: &[u32]) {
        self.follow_up_closing = closing.to_vec();
    }

    pub(super) fn follow_up_closing(&self) -> &[u32] {
        &self.follow_up_closing
    }

    pub(super) fn set_prewarm_suffix(&mut self, suffix: &[u32]) {
        self.prewarm_suffix = suffix.to_vec();
    }

    pub(super) fn prewarm_suffix(&self) -> &[u32] {
        &self.prewarm_suffix
    }

    /// [`Self::take_best`] for a prewarm: the lookup is the same, but the
    /// request-facing report it leaves is the previous request's, not this
    /// one's.
    pub(super) fn take_for_prewarm(
        &mut self,
        prompt_ids: &[u32],
        key: &CacheKey,
        widths: &[LayerPadRowWidths],
        min_similarity_milli: u32,
    ) -> (Option<CacheEntry>, CacheReport) {
        let previous = self.last_report;
        let taken = self.take_best(prompt_ids, key, widths, min_similarity_milli);
        self.last_report = previous;
        taken
    }

    /// Takes the entry sharing the longest prefix with `prompt_ids` out of
    /// the cache, among the entries whose [`CacheKey`] equals `key`, brought
    /// to that prefix (or to the checkpoint behind it) and ready to be
    /// resumed from, or reports why none can be. `widths` are the model's
    /// per-layer row widths
    /// ([`LoadedModel::declared_layer_cache_names_and_widths`]).
    ///
    /// An entry is only a candidate when [`entry_is_reusable`] holds for it:
    /// llama-server's `slot_prompt_similarity` rule
    /// (`tools/server/server-context.cpp:1542-1571`), which takes a slot only
    /// when its common prefix covers more than the threshold of the incoming
    /// prompt and otherwise falls to a different slot, leaving the first
    /// slot's context alone (`:1587-1601`). Here the different slot is a new
    /// entry the request builds, and [`Self::store`]'s least-recently-used
    /// eviction decides what makes room for it.
    ///
    /// The candidates come from [`PrefixTrie`], not from comparing every entry
    /// ([`Self::best_candidate`]).
    pub(super) fn take_best(
        &mut self,
        prompt_ids: &[u32],
        key: &CacheKey,
        widths: &[LayerPadRowWidths],
        min_similarity_milli: u32,
    ) -> (Option<CacheEntry>, CacheReport) {
        self.take_best_shifting(prompt_ids, key, widths, min_similarity_milli, None)
    }

    /// [`Self::take_best`] that also lifts the chunks of the entry the prompt
    /// shares past the prefix (`lift`, given the entry before it is rewound
    /// and the prefix length), so the request moves them instead of
    /// prefilling them. A request that lifted any reports
    /// [`CachePath::Shift`].
    pub(super) fn take_best_shifting(
        &mut self,
        prompt_ids: &[u32],
        key: &CacheKey,
        widths: &[LayerPadRowWidths],
        min_similarity_milli: u32,
        lift: Option<Lift<'_>>,
    ) -> (Option<CacheEntry>, CacheReport) {
        let best = self.best_candidate(prompt_ids, key, min_similarity_milli, false);
        let resume = best.map(|(stamp, lcp)| (stamp, lcp.min(prompt_ids.len().saturating_sub(1))));
        let outcome = match resume {
            None => Err(self.miss_reason(prompt_ids, key)),
            Some((_, 0)) => Err(MissReason::NoCommonPrefix),
            Some((stamp, resume_len)) => self
                .resume_at(stamp, resume_len, widths, lift)
                .map(|(entry, path)| (entry, path, resume_len)),
        };
        let (entry, report) = match outcome {
            Ok((mut entry, path, lcp)) => {
                entry.clamp_prewarmed();
                let shifted: usize = entry.moved.iter().map(|moved| moved.run.len).sum();
                let held = entry.state.cached_len;
                let reused = held + shifted;
                let report = CacheReport {
                    lcp,
                    reused_tokens: reused,
                    prefilled_tokens: prompt_ids.len() - reused,
                    path,
                    miss: None,
                    prewarm_hit_tokens: entry.prewarmed_len(),
                    prewarm_wait: Duration::ZERO,
                    follow_up_hit_tokens: entry
                        .branch_base
                        .map_or(0, |base| held.saturating_sub(base)),
                    shifted_tokens: shifted,
                };
                (Some(entry), report)
            }
            Err(reason) => (None, CacheReport::miss(prompt_ids.len(), reason)),
        };
        self.last_report = Some(report);
        (entry, report)
    }

    /// The reusable entry sharing the longest prefix with `prompt_ids`, and
    /// that prefix's length; the most recently stored among equals. The trie
    /// ([`PrefixTrie::best`]) walks the prompt's blocks from the root and
    /// offers the entries of the deepest level first, so the first level with
    /// a reusable entry holds the longest reusable prefix. Entries sharing
    /// less than a block are offered only when such an overlap could still
    /// clear the similarity floor, or the entry is itself shorter than a
    /// block.
    fn best_candidate(
        &self,
        prompt_ids: &[u32],
        key: &CacheKey,
        min_similarity_milli: u32,
        cold: bool,
    ) -> Option<(u64, usize)> {
        let block = self.index.block_tokens();
        let overlap_below_a_block_can_clear_the_floor =
            (block - 1) * 1000 > min_similarity_milli as usize * prompt_ids.len();
        let sub_block = if overlap_below_a_block_can_clear_the_floor {
            SubBlock::FirstToken
        } else {
            SubBlock::ShortOnly
        };
        self.index.best(
            prompt_ids,
            &|stamp| ids_in(&self.entries, stamp),
            sub_block,
            |stamp, from| {
                let entry = self
                    .entries
                    .get(&stamp)
                    .filter(|entry| entry.key == *key && entry.is_cold() == cold)?;
                let ids = &entry.state.ids;
                let lcp = from + longest_common_prefix(ids.get(from..)?, prompt_ids.get(from..)?);
                entry_is_reusable(lcp, ids.len(), prompt_ids.len(), min_similarity_milli)
                    .then_some(lcp)
            },
        )
    }

    /// A ticket to read back the cold entry that shares a strictly longer
    /// prefix with `prompt_ids` than any in-memory entry does; `None` without
    /// a tier or without such an entry.
    pub(super) fn cold_read(
        &self,
        prompt_ids: &[u32],
        key: &CacheKey,
        min_similarity_milli: u32,
    ) -> Option<ColdRead> {
        let slot = self.cold.as_ref()?;
        let (stamp, cold_lcp) = self.best_candidate(prompt_ids, key, min_similarity_milli, true)?;
        let hot_lcp = self
            .best_candidate(prompt_ids, key, min_similarity_milli, false)
            .map_or(0, |(_, lcp)| lcp);
        if cold_lcp <= hot_lcp {
            return None;
        }
        let entry = self.entries.get(&stamp)?;
        Some(ColdRead {
            stamp,
            ids: entry.state.ids.clone(),
            cached_len: entry.state.cached_len,
            tier: Arc::clone(&slot.tier),
        })
    }

    /// Replaces the cold entry `stamp` with what the tier read back. The cold
    /// entry and the tier's copy leave the cache whatever the read returned;
    /// `Ok(false)` says another request already took the entry.
    pub(super) fn thaw(
        &mut self,
        stamp: u64,
        restored: Result<PrefixState, InteropError>,
        key: &CacheKey,
        config: &PromptCacheConfig,
    ) -> Result<bool, InteropError> {
        if self.drop_entry(stamp).is_none() {
            return Ok(false);
        }
        let state = restored?;
        self.store(CacheEntry::new(state, *key), config);
        Ok(true)
    }

    fn miss_reason(&self, prompt_ids: &[u32], key: &CacheKey) -> MissReason {
        if self.entries.is_empty() {
            return MissReason::Empty;
        }
        let mut same_key = self.entries.values().filter(|entry| entry.key == *key);
        let Some(first) = same_key.next() else {
            return MissReason::ConfigMismatch;
        };
        let shares_first_token = core::iter::once(first)
            .chain(same_key)
            .any(|entry| entry.state.ids.first() == prompt_ids.first());
        if shares_first_token {
            MissReason::BelowSimilarity
        } else {
            MissReason::NoCommonPrefix
        }
    }

    /// Takes entry `stamp` out and brings it to `resume_len`; an entry that
    /// cannot get there stays in the cache, under its stamp, for the next
    /// request.
    fn resume_at(
        &mut self,
        stamp: u64,
        resume_len: usize,
        widths: &[LayerPadRowWidths],
        lift: Option<Lift<'_>>,
    ) -> Result<(CacheEntry, CachePath), MissReason> {
        let mut entry = self
            .drop_entry(stamp)
            .ok_or(MissReason::UnrewindableLayer)?;
        let moved = lift.map_or_else(Vec::new, |lift| lift(&entry, resume_len));
        match entry.resume(resume_len, widths) {
            Ok(path) => {
                let path = if moved.is_empty() {
                    path
                } else {
                    CachePath::Shift
                };
                entry.moved = moved;
                Ok((entry, path))
            }
            Err(reason) => {
                self.keep(stamp, entry);
                Err(reason)
            }
        }
    }

    /// Indexes `entry` under `stamp` and holds it; an entry the index cannot
    /// take is dropped, and `false` says so.
    fn keep(&mut self, stamp: u64, entry: CacheEntry) -> bool {
        if !self.index_ids(stamp, &entry.state.ids) {
            debug!(
                cache_stamp = stamp,
                "prompt cache entry dropped, the prefix index could not take it"
            );
            return false;
        }
        self.ledger.register(stamp, entry.byte_len() as u64, (self.clock)());
        self.entries.insert(stamp, entry);
        true
    }

    fn index_ids(&mut self, stamp: u64, ids: &[u32]) -> bool {
        loop {
            let entries = &self.entries;
            match self.index.insert(stamp, ids, &|held| ids_in(entries, held)) {
                Ok(()) => return true,
                Err(TrieError::Full { .. }) => {
                    match self.cold_victim().or_else(|| self.eviction_victim()) {
                        Some(victim) => {
                            self.drop_entry(victim);
                        }
                        None => return false,
                    }
                }
                Err(lost) => {
                    self.rebuild_after(&lost);
                    return false;
                }
            }
        }
    }

    fn drop_entry(&mut self, stamp: u64) -> Option<CacheEntry> {
        self.ledger.forget(stamp);
        let entry = self.entries.remove(&stamp)?;
        let entries = &self.entries;
        if let Err(lost) = self
            .index
            .remove(stamp, &entry.state.ids, &|held| ids_in(entries, held))
        {
            self.rebuild_after(&lost);
        }
        Some(entry)
    }

    /// The entry to evict next, chosen by the first rule that selects one;
    /// the default list is an unused follow-up branch, then the least recently
    /// used.
    fn eviction_victim(&self) -> Option<u64> {
        rule_victim(
            self.entries
                .iter()
                .filter(|(_, entry)| !entry.is_cold())
                .map(|(stamp, entry)| (*stamp, entry.branch_base.is_some())),
            &self.eviction_rules,
        )
    }

    fn cold_victim(&self) -> Option<u64> {
        self.entries
            .iter()
            .find(|(_, entry)| entry.is_cold())
            .map(|(stamp, _)| *stamp)
    }

    fn cold_count(&self) -> usize {
        self.entries
            .values()
            .filter(|entry| entry.is_cold())
            .count()
    }

    fn cold_bytes(&self) -> u64 {
        self.entries
            .values()
            .filter_map(|entry| entry.cold.as_ref())
            .map(|hold| hold.bytes)
            .sum()
    }

    fn trim_cold(&mut self) {
        let limit = self
            .cold
            .as_ref()
            .map_or(usize::MAX, |slot| slot.max_entries);
        let budget = self.cold.as_ref().map_or(u64::MAX, |slot| slot.byte_budget);
        while self.cold_count() > limit || self.cold_bytes() > budget {
            let Some(victim) = self.cold_victim() else {
                return;
            };
            self.drop_entry(victim);
        }
    }

    fn hot_count(&self) -> usize {
        self.entries
            .values()
            .filter(|entry| !entry.is_cold())
            .count()
    }

    /// Moves entry `stamp` to the cold tier when one is installed and takes
    /// it, otherwise drops it.
    fn evict(&mut self, stamp: u64) {
        let (Some(slot), Some(entry)) = (self.cold.as_ref(), self.entries.get_mut(&stamp)) else {
            self.drop_entry(stamp);
            return;
        };
        if let Err(error) = slot.demote(stamp, entry) {
            warn!(
                cache_stamp = stamp,
                tier_error = %error,
                "prompt cache entry dropped, the cold tier could not take it"
            );
            self.drop_entry(stamp);
            return;
        }
        self.ledger.forget(stamp);
        self.trim_cold();
    }

    fn rebuild_after(&mut self, lost: &TrieError) {
        error!(
            prefix_index_error = %lost,
            "prefix index inconsistent with the entries, rebuilding it"
        );
        self.rebuild_index(self.index.block_tokens(), self.index.entry_capacity());
    }

    /// A new trie over the entries held, cut into `block_tokens` blocks and
    /// sized for `entry_capacity` entries (never fewer than are held).
    fn rebuild_index(&mut self, block_tokens: usize, entry_capacity: usize) {
        self.index = PrefixTrie::new(block_tokens, entry_capacity.max(self.entries.len()));
        let stamps: Vec<u64> = self.entries.keys().copied().collect();
        for stamp in stamps {
            let Some(entry) = self.entries.get(&stamp) else {
                continue;
            };
            let entries = &self.entries;
            if let Err(lost) = self
                .index
                .insert(stamp, &entry.state.ids, &|held| ids_in(entries, held))
            {
                error!(
                    prefix_index_error = %lost,
                    cache_stamp = stamp,
                    "prompt cache entry dropped, the rebuilt prefix index could not take it"
                );
                self.entries.remove(&stamp);
            }
        }
    }

    /// The bloom filters' answer for `prompt_ids`: the entries under `key`
    /// that probably hold a block of its content that starts at or past token
    /// `from_token` (the end of the prefix already reused), and which of its
    /// blocks. A filter can say yes wrongly,
    /// never no wrongly ([`BlockFilter`]).
    #[cfg(test)]
    pub(super) fn bloom_candidates(
        &self,
        prompt_ids: &[u32],
        key: &CacheKey,
        from_token: usize,
    ) -> BloomCandidates {
        let mut blocks = Vec::new();
        let (entries, _) = self.visit_candidates(prompt_ids, key, from_token, |stamp, index| {
            blocks.push((stamp, index));
        });
        BloomCandidates { entries, blocks }
    }

    fn lookup_counts(&self, ids: &[u32], key: &CacheKey, reused: usize) -> Option<(usize, usize)> {
        use proxima_telemetry::emit::{CallsiteGate, Coord, global};
        use proxima_telemetry::level::Level;

        static GATE: CallsiteGate = CallsiteGate::new();
        GATE.is_enabled(global::current_generation(), || {
            global::decide(module_path!(), Coord::from(Level::DEBUG))
        })
        .then(|| self.visit_candidates(ids, key, reused, |_, _| {}))
    }

    fn visit_candidates(
        &self,
        prompt_ids: &[u32],
        key: &CacheKey,
        from_token: usize,
        mut visit: impl FnMut(u64, usize),
    ) -> (usize, usize) {
        let block = self.index.block_tokens();
        let first = from_token.div_ceil(block);
        let suffix = prompt_ids
            .get(first.saturating_mul(block)..)
            .unwrap_or_default();
        if suffix.len() < block {
            return (0, 0);
        }
        let mut entries = 0;
        let mut blocks = 0;
        for (&stamp, entry) in &self.entries {
            if entry.key != *key {
                continue;
            }
            let Some(filter) = &entry.bloom else { continue };
            let before = blocks;
            for (offset, hash) in block_hashes(suffix, block).enumerate() {
                if filter.maybe_contains(hash) {
                    visit(stamp, first + offset);
                    blocks += 1;
                }
            }
            entries += usize::from(blocks != before);
        }
        (entries, blocks)
    }

    /// Whole blocks of `prompt_ids` that some entry shares from the start.
    #[cfg(all(test, feature = "metal", target_os = "macos"))]
    pub(super) fn matched_blocks(&self, prompt_ids: &[u32]) -> usize {
        self.index
            .matched_blocks(prompt_ids, &|stamp| ids_in(&self.entries, stamp))
    }

    #[cfg(test)]
    pub(super) fn held(&self) -> Vec<(u64, bool)> {
        self.entries
            .iter()
            .map(|(stamp, entry)| (*stamp, entry.is_cold()))
            .collect()
    }

    #[cfg(test)]
    pub(super) fn entry(&self, stamp: u64) -> Option<&CacheEntry> {
        self.entries.get(&stamp)
    }

    #[cfg(any(test, feature = "test-support"))]
    pub(super) fn index_byte_len(&self) -> usize {
        self.index.byte_len()
    }

    #[cfg(any(test, feature = "test-support"))]
    pub(super) fn index_node_count(&self) -> usize {
        self.index.node_count()
    }

    #[cfg(all(test, feature = "metal", target_os = "macos"))]
    pub(super) fn entry_states(&self) -> impl Iterator<Item = &PrefixState> {
        self.entries.values().map(|entry| &entry.state)
    }

    /// Re-cuts every entry into `config`'s blocks and re-sizes their filters
    /// and the index when the config asks for other ones than it holds.
    fn reconfigure(&mut self, config: &PromptCacheConfig) {
        let block = (config.block_tokens as usize).max(1);
        let entry_capacity =
            config.max_entries as usize + self.cold.as_ref().map_or(0, |slot| slot.max_entries);
        let unchanged = self.index.block_tokens() == block
            && self.index.entry_capacity() >= entry_capacity
            && self.bloom_bits == config.bloom_bits_per_entry
            && self.bloom_hashes == config.bloom_hashes;
        if unchanged {
            return;
        }
        self.bloom_bits = config.bloom_bits_per_entry;
        self.bloom_hashes = config.bloom_hashes;
        let (bits, hashes) = (self.bloom_bits, self.bloom_hashes);
        for entry in self.entries.values_mut() {
            entry.bloom = Some(BlockFilter::of(&entry.state.ids, block, bits, hashes));
        }
        self.rebuild_index(block, entry_capacity);
    }

    /// Puts `entry` back as the most recently used entry, then evicts from
    /// the least recently used end until the entry count and byte budget in
    /// `config` hold, returning how many entries are held; `None` when `entry`
    /// was not stored (it holds nothing, or is larger than the whole budget).
    pub(super) fn store(
        &mut self,
        mut entry: CacheEntry,
        config: &PromptCacheConfig,
    ) -> Option<usize> {
        self.reconfigure(config);
        let budget = usize::try_from(config.byte_budget).unwrap_or(usize::MAX);
        entry.bloom = Some(BlockFilter::of(
            &entry.state.ids,
            self.index.block_tokens(),
            self.bloom_bits,
            self.bloom_hashes,
        ));
        // Optional proposal state must never displace an otherwise admissible target.
        if entry.byte_len() > budget {
            entry.prediction = None;
            for checkpoint in &mut entry.checkpoints {
                checkpoint.prediction = None;
            }
        }
        let state = &entry.state;
        if state.cached_len == 0 || state.layer_caches.is_empty() || entry.byte_len() > budget {
            return None;
        }
        let stamp = self.next_stamp;
        self.next_stamp += 1;
        if !self.keep(stamp, entry) {
            return None;
        }
        let max_entries = config.max_entries as usize;
        while self.hot_count() > max_entries || self.stored_bytes() > budget {
            let victim = self.eviction_victim()?;
            self.evict(victim);
        }
        Some(self.hot_count())
    }

    /// Reclaim space borrowed by a shorter request before allocating a longer one.
    #[cfg(any(test, all(feature = "metal", target_os = "macos")))]
    pub(super) fn trim_to_budget(&mut self, bytes: u64) {
        let budget = usize::try_from(bytes).unwrap_or(usize::MAX);
        while self.stored_bytes() > budget {
            let Some(stamp) = self.eviction_victim() else { break };
            self.evict(stamp);
        }
    }

    pub(super) fn stored_bytes(&self) -> usize {
        self.entries.values().map(CacheEntry::byte_len).sum()
    }

    pub(super) const fn last_report(&self) -> Option<CacheReport> {
        self.last_report
    }

    pub(super) fn clear(&mut self) {
        self.entries.clear();
        self.rebuild_index(self.index.block_tokens(), self.index.entry_capacity());
    }
}

/// A forward that failed after the lookup has partly written the taken
/// entry's rows, so it is dropped rather than put back.
pub(super) fn log_entry_dropped(error: &InteropError) {
    debug!(
        cache_drop_reason = %error,
        "prompt cache entry dropped after a failed forward"
    );
}

/// Brings back the cold entry a prompt reaches, reading the tier outside the
/// cache lock so a slow tier never stalls other requests; `Ok(false)` when no
/// cold entry reaches further than the in-memory ones.
pub(super) fn thaw_best_cold(
    cache: &Mutex<PromptCache>,
    prompt_ids: &[u32],
    key: &CacheKey,
    config: &PromptCacheConfig,
) -> Result<bool, InteropError> {
    let ticket = cache
        .lock()
        .cold_read(prompt_ids, key, config.min_similarity_milli);
    let Some(ticket) = ticket else {
        return Ok(false);
    };
    let restored = ticket.read();
    if let Err(error) = &restored {
        error!(
            cache_stamp = ticket.stamp,
            tier_error = %error,
            "prompt cache tier entry could not be read back, dropped"
        );
    }
    cache.lock().thaw(ticket.stamp, restored, key, config)
}

impl<'file> LoadedModel<'file> {
    /// Drops every entry. A model-level input the key does not carry (the
    /// expert sidecar, [`Self::attach_expert_sidecar`]) just changed, so every
    /// stored row was built under a model this one no longer is.
    pub(super) fn clear_prompt_cache(&mut self) {
        self.prompt_cache.get_mut().clear();
    }

    /// Host bytes the prompt cache holds across all entries.
    #[must_use]
    pub fn prompt_cache_bytes(&self) -> usize {
        self.prompt_cache.lock().stored_bytes()
    }

    /// Sets the ordered rules a full prompt cache uses to pick the entry it
    /// gives up; the first rule that selects an entry decides. It is a setter
    /// and not a [`crate::PromptCacheConfig`] field because that config is
    /// `Copy` and a list is not. Without a call the list is the one
    /// `PromptCache::eviction_victim` documents: an unused follow-up branch,
    /// then the least recently used.
    ///
    /// # Errors
    ///
    /// [`InteropError::UnsupportedServingConfig`] when the list does not end
    /// with [`EvictionRule::Oldest`], because a full cache must always have a
    /// victim.
    pub fn set_eviction_rules(&self, rules: &[EvictionRule]) -> Result<(), InteropError> {
        self.prompt_cache.lock().set_eviction_rules(rules)
    }

    /// The report of the most recent request that went through the prompt
    /// cache, `None` before the first. Concurrent requests overwrite it; read
    /// it right after the request it describes.
    #[must_use]
    pub fn last_prompt_cache_report(&self) -> Option<CacheReport> {
        self.prompt_cache.lock().last_report()
    }

    /// The key a request (or prewarm) under these inputs may reuse rows from.
    pub(super) fn cache_key(
        &self,
        serving_config: &ServingConfig,
        runtime: &BackendRuntime,
        forced_draft_width: Option<u16>,
    ) -> CacheKey {
        CacheKey::of(
            serving_config,
            runtime.uses_gpu(),
            self.effective_rope_scaling(serving_config),
            ring_slack_rows(serving_config, forced_draft_width),
            self.ring_write_offset,
        )
    }

    /// Looks `prompt_ids` up in the cache and emits the spec's per-request
    /// telemetry for the outcome. `waited` is how long the request waited for
    /// a running prewarm; the entry it takes is no longer a prewarm's, so its
    /// prewarmed range is spent.
    pub(super) fn prompt_cache_lookup(
        &self,
        prompt_ids: &[u32],
        key: &CacheKey,
        widths: &[LayerPadRowWidths],
        waited: Duration,
        serving_config: &ServingConfig,
    ) -> (Option<CacheEntry>, CacheReport) {
        let config = serving_config.prompt_cache;
        let mut lift = |entry: &CacheEntry, from: usize| {
            self.lift_chunks(entry, prompt_ids, from, widths, serving_config)
        };
        let shifting = config.cache_reuse_min > 0 && config.ring_rewind_slack > 0;
        let restored = thaw_best_cold(&self.prompt_cache, prompt_ids, key, &config);
        let mut cache = self.prompt_cache.lock();
        let (mut entry, mut report) = cache.take_best_shifting(
            prompt_ids,
            key,
            widths,
            config.min_similarity_milli,
            shifting.then_some(&mut lift as Lift<'_>),
        );
        report = relabel_after_tier(report, &restored);
        report.prewarm_wait = waited;
        let counts = cache.lookup_counts(prompt_ids, key, report.reused_tokens);
        let publish = move |outcome: &CacheReport| {
            cache.last_report = Some(*outcome);
            drop(cache);
        };
        publish_lookup(&report, publish, counts);
        if let Some(taken) = entry.as_mut() {
            taken.prewarmed = None;
            taken.branch_base = None;
        }
        (entry, report)
    }

    /// Runs the idle and pressure reclaim pass over the prompt cache; a request boundary is its cadence. `0` in either threshold turns the pass off.
    pub fn reclaim_prompt_cache(&self, config: &PromptCacheConfig) -> usize {
        if config.idle_secs == 0 || config.pressure_milli == 0 {
            return 0;
        }
        let pressure = || {
            read_used_fraction().unwrap_or_else(|error| {
                warn!(meminfo_error = %error, "memory pressure unreadable, treating it as none");
                0.0
            })
        };
        match self.prompt_cache.lock().reclaim(config.idle_secs, config.pressure_milli, pressure) {
            Ok(released) => released.len(),
            Err(error) => {
                error!(reclaim_error = %error, "prompt cache reclaim pass failed");
                0
            }
        }
    }

    /// Installs the directory-backed cold tier when `settings` names a directory; `false` leaves the cache without one.
    /// `kv_formats` is the `(key, value)` pair the promoted rows are packed in: the serving config's
    /// `kv_cache_key_quant`/`kv_cache_value_quant`.
    pub fn install_cold_tier(
        &self,
        settings: &ReclaimSettings,
        kv_formats: (&NumericFormat, &NumericFormat),
    ) -> Result<bool, InteropError> {
        let Some(directory) = settings.cold_dir.as_deref() else {
            return Ok(false);
        };
        let digest = model_digest(&self.program);
        let tier = Arc::new(DiskColdTier::open(Path::new(directory), digest, kv_formats)?);
        tier.install(self, settings.cold_max_entries as usize, settings.cold_byte_budget);
        Ok(true)
    }

    pub fn with_residency(mut self, residency: Arc<MappedResidency<'file>>) -> Self {
        self.residency = Some(residency);
        self
    }

    pub(super) fn pin_evaluation(&self) -> Option<Pinned<'_, 'file>> {
        self.residency.as_deref().map(MappedResidency::pin)
    }

    /// The only way an entry point obtains a runtime: the pin is returned with it, so evaluation cannot run on released weights.
    pub(super) fn pinned_runtime(&self, serving_config: &ServingConfig) -> (BackendRuntime, Option<Pinned<'_, 'file>>) {
        (self.backend_runtime(serving_config), self.pin_evaluation())
    }

    pub(super) fn touch_region(&self, region: u64) {
        if let Some(residency) = &self.residency {
            residency.touch(region, monotonic_now());
        }
    }

    fn reclaim_mapped_regions(&self) {
        let Some(residency) = &self.residency else {
            return;
        };
        if let Err(error) = residency.reclaim_now() {
            error!(reclaim_error = %error, "mapped region reclaim pass failed");
        }
    }

    /// Hands a finished request's entry to the cache, `true` when it is held.
    pub(super) fn prompt_cache_store(&self, entry: CacheEntry, config: &PromptCacheConfig) -> bool {
        let cached_tokens = entry.state.cached_len;
        let checkpoints = entry.checkpoints.len();
        let entries = self.prompt_cache.lock().store(entry, config);
        self.reclaim_prompt_cache(config);
        self.reclaim_mapped_regions();
        debug!(
            cache_stored_tokens = cached_tokens as u64,
            cache_checkpoints = checkpoints as u64,
            cache_entries = entries.unwrap_or(0) as u64,
            "prompt cache store"
        );
        entries.is_some()
    }

    /// Prefills `ids` up to each of `stops` (ascending), snapshotting the
    /// ring layers at every stop that is also one of `checkpoints`, so the
    /// entry can come back to it later. `after_stop` runs at every stop with
    /// its position and may end the prefill there (`Break`): a request has no
    /// reason to, a prewarm yields to a waiting request. The entry returned
    /// holds whatever was reached.
    ///
    /// Each stretch is a seeded decode of `max_tokens = 1` over the tokens
    /// since the last stop -- the same shape [`Self::prefill_prefix`] uses to
    /// prefill without decoding -- and its sampled token is discarded. A
    /// sampled end-of-sequence token is forwarded and cached, so the state is
    /// rewound the one row back to the stop. That rewind fits the ring's
    /// slack because [`planned_positions`] plans nothing without any.
    ///
    /// The stretches consume the host state they get back, so they run under
    /// [`PrefixRetention::Keep`] whatever the caller's retention is (a lease
    /// would move the rows to a slot and hand back a hollow state); the
    /// caller's retention is restored before this returns, error or not.
    #[allow(clippy::too_many_arguments)] // the seeded decode's own knobs, minus the sinks it fixes
    pub(super) fn prefill_through_stops(
        &self,
        ids: &[u32],
        entry: CacheEntry,
        stops: &[usize],
        checkpoints: &[usize],
        widths: &[LayerPadRowWidths],
        config: &PromptCacheConfig,
        serving_config: &ServingConfig,
        runtime: &mut BackendRuntime,
        forced_draft_width: Option<u16>,
        after_stop: &mut dyn FnMut(usize) -> ControlFlow<(), ()>,
    ) -> Result<CacheEntry, InteropError> {
        let caller_retention = core::mem::replace(&mut runtime.prefix_retention, PrefixRetention::Keep);
        let outcome = self.prefill_stops_keeping_state(
            ids,
            entry,
            stops,
            checkpoints,
            widths,
            config,
            serving_config,
            runtime,
            forced_draft_width,
            after_stop,
        );
        runtime.prefix_retention = caller_retention;
        outcome
    }

    #[allow(clippy::too_many_arguments)] // `prefill_through_stops`'s own, which it forwards to
    fn prefill_stops_keeping_state(
        &self,
        ids: &[u32],
        mut entry: CacheEntry,
        stops: &[usize],
        checkpoints: &[usize],
        widths: &[LayerPadRowWidths],
        config: &PromptCacheConfig,
        serving_config: &ServingConfig,
        runtime: &mut BackendRuntime,
        forced_draft_width: Option<u16>,
        after_stop: &mut dyn FnMut(usize) -> ControlFlow<(), ()>,
    ) -> Result<CacheEntry, InteropError> {
        for &position in stops {
            let held = entry.state.cached_len;
            if position > held {
                let seed = entry.take_state();
                entry.prediction = None;
                let (_, _, _, advanced) = self.run_with_prediction_prefix(
                    ids[held..position].to_vec(),
                    1,
                    serving_config,
                    runtime,
                    None,
                    &mut LogitsSink::Discard,
                    &mut NodeValuesSink::Discard,
                    &mut |_event| ControlFlow::Continue(()),
                    seed,
                    true,
                    None,
                    forced_draft_width,
                    Some(if position == ids.len()
                        || (serving_config.speculative.mtp_checkpoint
                            && serving_config.speculative.mtp_prefill_rows > 1
                            && prediction::requested(serving_config)
                            && config.align_turns
                            && stops.last() == Some(&position)
                            && checkpoints.contains(&position))
                    {
                        prediction::Replay::Prepare(&mut entry.prediction)
                    } else {
                        prediction::Replay::Checkpoint
                    }),
                )?;
                entry.state = advanced;
                entry
                    .state
                    .rewind_to(position, entry.restored_at, widths)
                    .map_err(|reason| InteropError::PromptCacheStopRewind {
                        position,
                        reason: reason.as_str(),
                    })?;
            }
            if checkpoints.contains(&position)
                && let Some(mut checkpoint) = RingCheckpoint::capture_for_prompt(&entry.state)
            {
                if position < ids.len() {
                    checkpoint.prediction = entry.prediction.take();
                }
                debug!(
                    cache_checkpoint_position = position as u64,
                    cache_checkpoint_bytes = checkpoint.byte_len() as u64,
                    "prompt cache checkpoint"
                );
                entry.insert_checkpoint(checkpoint, config.max_checkpoints as usize);
            }
            if after_stop(position).is_break() {
                break;
            }
        }
        Ok(entry)
    }

    /// The decode loop behind every entry point, with the prompt cache in
    /// front of it when `serving_config.prompt_cache` is enabled and nothing
    /// asks the loop to observe the prefill itself (a caller-owned seed, a
    /// forced token stream, or a logits/node-values sink all need the full
    /// prefill to run).
    ///
    /// `turn_ends` are token counts into `ids` where a turn ends (the index
    /// just past an end-of-turn token); the prefill stops there to snapshot
    /// the ring layers ([`RingCheckpoint`]), so a later request that rewrites
    /// from that turn on can restore it. Checkpoints also land every
    /// [`PromptCacheConfig::checkpoint_interval`] tokens and at the point the
    /// request resumed from.
    ///
    /// On the cached path the returned [`PrefixState`] is hollow: the real
    /// one now lives in the cache, and the only caller that wants the state
    /// back ([`Self::prefill_prefix`]) switches the cache off for its call.
    #[allow(clippy::too_many_arguments)] // mirrors `run_decode_loop_from_ids`, which it forwards to
    pub(super) fn run_decode_loop_through_cache(
        &self,
        ids: Vec<u32>,
        turn_ends: &[usize],
        max_tokens: usize,
        serving_config: &ServingConfig,
        runtime: &mut BackendRuntime,
        token_override: Option<&[u32]>,
        logits_sink: &mut LogitsSink,
        node_values_sink: &mut NodeValuesSink,
        on_token: &mut dyn FnMut(TokenEvent<'_>) -> ControlFlow<(), ()>,
        seed: Option<PrefixState>,
        force_two_range: bool,
        speculative_stats: Option<&mut SpeculativeDecodeStats>,
        forced_draft_width: Option<u16>,
    ) -> Result<(Vec<u32>, String, bool, PrefixState), InteropError> {
        // Size from the original input before lookup shortens it to a suffix.
        // The resolved width already participates in both cache identities.
        let scheduled;
        let width = serving_config.prefill.chunk_positions(ids.len(), serving_config.prefill_chunk_positions);
        let serving_config = if width == serving_config.prefill_chunk_positions {
            serving_config
        } else {
            scheduled = ServingConfig { prefill_chunk_positions: width, ..*serving_config };
            &scheduled
        };
        self.admit_recurrent(serving_config)?;
        let pending = self.prewarm_gate.enter_request();
        // the gate serializes requests on this model; the context puts its buffers, mapping and resident plans on this thread for the request
        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
        let mut serving = proxima_primitives::driver::block_on(self.serving.lock());
        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
        let mut active = serving.activate();
        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
        runtime.resume_active();
        let outcome = self.run_decode_loop_through_cache_active(
            #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
            active.slots(),
            ids,
            turn_ends,
            max_tokens,
            serving_config,
            runtime,
            token_override,
            logits_sink,
            node_values_sink,
            on_token,
            seed,
            force_two_range,
            speculative_stats,
            forced_draft_width,
            pending,
        );
        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
        runtime.park_active();
        outcome
    }

    #[allow(clippy::too_many_arguments)] // the wrapper's parameter list plus the request token
    fn run_decode_loop_through_cache_active(
        &self,
        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))] slots: &mut ResidentSlots,
        ids: Vec<u32>,
        turn_ends: &[usize],
        max_tokens: usize,
        serving_config: &ServingConfig,
        runtime: &mut BackendRuntime,
        token_override: Option<&[u32]>,
        logits_sink: &mut LogitsSink,
        node_values_sink: &mut NodeValuesSink,
        on_token: &mut dyn FnMut(TokenEvent<'_>) -> ControlFlow<(), ()>,
        seed: Option<PrefixState>,
        force_two_range: bool,
        speculative_stats: Option<&mut SpeculativeDecodeStats>,
        forced_draft_width: Option<u16>,
        pending: PendingRequest<'_>,
    ) -> Result<(Vec<u32>, String, bool, PrefixState), InteropError> {
        let config = serving_config.prompt_cache;
        let cacheable = config.is_enabled()
            && seed.is_none()
            && token_override.is_none()
            && !ids.is_empty()
            && matches!(logits_sink, LogitsSink::Discard)
            && matches!(node_values_sink, NodeValuesSink::Discard);
        if !cacheable {
            let outcome = self.run_decode_loop_from_ids(
                ids,
                max_tokens,
                serving_config,
                runtime,
                token_override,
                logits_sink,
                node_values_sink,
                on_token,
                seed,
                force_two_range,
                speculative_stats,
                forced_draft_width,
            );
            // a discarding caller the cache cannot serve (a forced stream, a sink) still leaves its device rows for the next request
            #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
            if let Some(slot) = runtime.leased_slot.take() {
                self.lease_slot(slots, slot, serving_config, forced_draft_width);
            }
            return outcome;
        }
        // before the lookup: a request this rejects must not take an entry out
        apply_serving_config(serving_config, ids.len())?;
        let (_, widths) = self.layer_cache_layout();
        // Resolve before lookup so restored state, checkpoints and the
        // verifier all use the width in the numeric cache identity.
        let turn_checkpoints = runtime.prefix_retention == PrefixRetention::Lease
            && config.max_checkpoints > 0
            && config.ring_rewind_slack > 0
            && super::decode::prefill_one_evaluation_requested(serving_config)
            && widths.iter().any(|width| {
                matches!(width, LayerPadRowWidths::Ssm { .. } | LayerPadRowWidths::ShortConv { .. })
            });
        let aligned;
        let serving_config = if config.align_turns && turn_checkpoints {
            let grid = TurnGrid { ids: &ids, end: |id| self.vocab.is_eog(id) };
            let Ok(width) = proxima_primitives::driver::block_on(grid.call(serving_config.prefill_chunk_positions));
            aligned = ServingConfig { prefill_chunk_positions: width, ..*serving_config };
            &aligned
        } else {
            serving_config
        };
        let key = self.cache_key(serving_config, runtime, forced_draft_width);
        // the live conversation first: its device rows serve the request in place, else it is
        // flushed to a host entry the lookup below then finds
        #[cfg(all(feature = "instrument", feature = "metal-output-placement", target_os = "macos"))]
        let resident_take_started = read_ticks();
        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
        let resident = self.resume_resident(slots, &ids, max_tokens, serving_config, runtime, forced_draft_width)?;
        #[cfg(all(feature = "instrument", feature = "metal-output-placement", target_os = "macos"))]
        debug!(
            resident = resident.is_some(),
            ms = ticks_to_nanos(elapsed_ticks(resident_take_started)) as f64 / 1e6,
            "resident_take_ms"
        );
        #[cfg(not(all(feature = "metal-output-placement", target_os = "macos")))]
        let resident: Option<(CacheEntry, usize, PrefixState)> = None;
        let (mut entry, resumed_at, seed_state) = match resident {
            Some((entry, keep, state)) => (entry, keep, Some(state)),
            None => {
                let (found, _) =
                    self.prompt_cache_lookup(&ids, &key, widths, pending.waited(), serving_config);
                let entry = found.unwrap_or_else(|| CacheEntry::empty(key));
                // A recurrent stream cannot lease attention rows alone. Save
                // the shared history and advance it on reuse. Splitting inside
                // an evaluation changes reduction order and can change IDs.
                let automatic;
                let planned;
                let positions = if runtime.prefix_retention == PrefixRetention::Lease {
                    automatic = if turn_checkpoints {
                        chat_stops(
                            &ids,
                            entry.state.cached_len,
                            serving_config.prefill_chunk_positions,
                            config.max_checkpoints as usize,
                            |id| self.vocab.is_eog(id),
                        )
                    } else {
                        ChatStops::new()
                    };
                    automatic.as_slice()
                } else {
                    planned = planned_positions(
                        &entry.checkpoint_positions(),
                        entry.state.cached_len,
                        ids.len(),
                        turn_ends,
                        &config,
                    );
                    planned.as_slice()
                };
                let mut entry = self
                    .prefill_through_runs(
                        &ids,
                        entry,
                        positions,
                        widths,
                        &config,
                        serving_config,
                        runtime,
                        forced_draft_width,
                    )
                    .inspect_err(log_entry_dropped)?;
                let resumed_at = entry.state.cached_len;
                let state = entry.take_state();
                (entry, resumed_at, state)
            }
        };
        let (generated_ids, text, stopped_by_eos, final_state) = self
            .run_with_prediction_prefix(
                ids[resumed_at..].to_vec(),
                max_tokens,
                serving_config,
                runtime,
                None,
                logits_sink,
                node_values_sink,
                on_token,
                seed_state,
                true,
                speculative_stats,
                forced_draft_width,
                entry.prediction.as_ref().or_else(|| {
                    entry.checkpoints.last()
                        .filter(|checkpoint| serving_config.speculative.mtp_checkpoint && checkpoint.position() == resumed_at)
                        .and_then(|checkpoint| checkpoint.prediction.as_ref())
                }).map(prediction::Replay::Resume),
            )
            .inspect_err(log_entry_dropped)?;
        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
        if let Some(mut slot) = runtime.leased_slot.take() {
            slot.checkpoints = core::mem::take(&mut entry.checkpoints);
            self.lease_slot(slots, slot, serving_config, forced_draft_width);
            drop(pending);
            return Ok((generated_ids, text, stopped_by_eos, final_state));
        }
        entry.prediction = None;
        entry.state = final_state;
        let stored = self.prompt_cache_store(entry, &config);
        drop(pending);
        if stored {
            self.queue_prewarm_after_answer(&ids, &generated_ids, key, forced_draft_width);
        }
        let hollow = PrefixState {
            ids: Vec::new(),
            layer_caches: Vec::new(),
            cached_len: 0,
        };
        Ok((generated_ids, text, stopped_by_eos, hollow))
    }

    /// Keeps `slot` resident under the request's limits. The slot a full table gives up is
    /// flushed ([`DeviceKv::flush`]) into a fresh host entry and stored with
    /// [`Self::prompt_cache_store`]: a conversation that is no longer the live one is a host entry
    /// again. A flush that fails costs the cache that entry, never the request's answer.
    ///
    /// Compose [`ResidentSlots::put`] for the table and [`Self::prompt_cache_store`] for the spill.
    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
    fn lease_slot(
        &self,
        slots: &mut ResidentSlots,
        slot: ResidentSlot,
        serving_config: &ServingConfig,
        forced_draft_width: Option<u16>,
    ) {
        slots.limit_to(serving_config.parallel_sequences as usize, serving_config.resident_kv_bytes);
        if let Some(given_up) = slots.put(slot) {
            self.spill_slot(given_up, serving_config, forced_draft_width);
        }
    }

    /// Flushes `slot` to a host entry and stores it: the conversation stops being live and becomes
    /// a [`PromptCache`] entry the host lookup can find. A flush that fails costs that entry only.
    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
    fn spill_slot(&self, slot: ResidentSlot, serving_config: &ServingConfig, forced_draft_width: Option<u16>) {
        let config = serving_config.prompt_cache;
        match self.flushed_entry(slot, serving_config, forced_draft_width) {
            Ok(entry) => {
                self.prompt_cache_store(entry, &config);
            }
            Err(error) => log_entry_dropped(&error),
        }
    }

    /// Takes the live conversation out of `slots` for a request on `ids` and, when it can serve the
    /// request in place, starts the decode loop from its device rows: `Some((entry, keep, seed))`
    /// where `seed` is `keep` positions with hollow host caches, and the device KV waits in
    /// [`BackendRuntime::resident_start`]. `None` means the host path runs: nothing was resident, or
    /// the slot was flushed to a host entry first (another key, a tail past the device step, buffers
    /// too small, a rewind the ring rows no longer cover).
    ///
    /// Composes [`ResidentSlots::take`] and [`DeviceKv::adopt_resident`]; the report is
    /// [`CachePath::Resident`], readable from [`LoadedModel::last_prompt_cache_report`].
    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
    fn resume_resident(
        &self,
        slots: &mut ResidentSlots,
        ids: &[u32],
        max_tokens: usize,
        serving_config: &ServingConfig,
        runtime: &mut BackendRuntime,
        forced_draft_width: Option<u16>,
    ) -> Result<Option<(CacheEntry, usize, PrefixState)>, InteropError> {
        let key = self.cache_key(serving_config, runtime, forced_draft_width);
        let (mut slot, keep) = match slots.take(ids, &key, serving_config.prompt_cache.min_similarity_milli) {
            SlotTake::Empty => return Ok(None),
            SlotTake::Evicted(slot) => {
                self.spill_slot(slot, serving_config, forced_draft_width);
                return Ok(None);
            }
            SlotTake::Reused { slot, keep } => (slot, keep),
        };
        // the loop's seed: the same caches eligibility is judged on there
        let (names, widths) = self.layer_cache_layout();
        let hollow = self.fresh_layer_caches(
            &KvFormats::of(serving_config),
            names,
            widths,
            0,
            ring_slack_rows(serving_config, forced_draft_width),
        )?;
        let draft_limit = speculative_draft_limit(serving_config, forced_draft_width).unwrap_or(0);
        let ask = ResidentAsk { keep, prompt_tokens: ids.len(), max_tokens, draft_limit };
        let admitted = self.admit_resident(&slot.device, ask, serving_config, runtime, &hollow);
        if let Err(refusal) = admitted {
            return Ok(self.refuse_resident(slot, refusal, serving_config, forced_draft_width));
        }
        let mut checkpoints = core::mem::take(&mut slot.checkpoints);
        let (device, outcome, mut held_ids) = DeviceKv::adopt_resident(slot, keep)?;
        match outcome {
            RewindOutcome::InPlace => {}
            RewindOutcome::Checkpoint(checkpoint) => {
                checkpoints.push(checkpoint);
                let slot = device.into_slot(held_ids, key, checkpoints);
                return Ok(self.refuse_resident(slot, ResidentRefusal::RewindNotInPlace, serving_config, forced_draft_width));
            }
            RewindOutcome::Refused(_) => {
                let slot = device.into_slot(held_ids, key, checkpoints);
                return Ok(self.refuse_resident(slot, ResidentRefusal::RewindNotInPlace, serving_config, forced_draft_width));
            }
        }
        runtime.resident_start = Some((device, keep));
        // a checkpoint past `keep` holds ring rows of a sequence this request no longer shares
        checkpoints.retain(|checkpoint| checkpoint.position() <= keep);
        let mut entry = CacheEntry::empty(key);
        entry.checkpoints = checkpoints;
        let report = CacheReport::resident(keep, ids.len());
        self.prompt_cache.lock().last_report = Some(report);
        debug!(
            cache_lcp = report.lcp as u64,
            cache_reused_tokens = report.reused_tokens as u64,
            cache_prefilled_tokens = report.prefilled_tokens as u64,
            cache_path = report.path.as_str(),
            "prompt cache lookup"
        );
        // Slot selection already established the common prefix. Keep the entire
        // history for refusal above and transfer its allocation on success.
        held_ids.truncate(keep);
        let seed = PrefixState { ids: held_ids, layer_caches: hollow, cached_len: keep };
        Ok(Some((entry, keep, seed)))
    }

    /// Whether `device`, sized by the request that left it, can run this request's tail in place.
    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
    pub(super) fn admit_resident(
        &self,
        device: &DeviceKv,
        ask: ResidentAsk,
        serving_config: &ServingConfig,
        runtime: &BackendRuntime,
        seed_caches: &[LayerCacheState],
    ) -> Result<(), ResidentRefusal> {
        // the Metal evaluator always runs the expert protocol, so `has_experts` is the loop's value
        if !self.device_kv_eligible(runtime, serving_config, self.has_experts, seed_caches) {
            return Err(ResidentRefusal::DeviceKvIneligible);
        }
        let ResidentAsk { keep, prompt_tokens, max_tokens, draft_limit } = ask;
        let tail = prompt_tokens - keep;
        let step_rows = device_step_rows(serving_config, draft_limit, tail);
        if tail > step_rows {
            return Err(ResidentRefusal::TailPastDeviceStep { tail, step_rows });
        }
        if !self.device_kv_early_adopt(serving_config) {
            return Err(ResidentRefusal::NarrowCacheDecodesOneRow);
        }
        // the loop adopts for `positions_needed + draft rows`; the slot must hold what that would allocate
        let capacity_positions = prompt_tokens + max_tokens + draft_limit + 1;
        if !device.fits_request(capacity_positions, serving_config.kv_bucket_tokens, step_rows) {
            return Err(ResidentRefusal::BuffersTooSmall);
        }
        Ok(())
    }

    /// Spills a slot the request cannot use in place and reports why; the host path takes over.
    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
    pub(super) fn refuse_resident(
        &self,
        slot: ResidentSlot,
        refusal: ResidentRefusal,
        serving_config: &ServingConfig,
        forced_draft_width: Option<u16>,
    ) -> Option<(CacheEntry, usize, PrefixState)> {
        debug!(resident_refusal = refusal.as_str(), "prompt cache resident slot flushed to a host entry");
        self.spill_slot(slot, serving_config, forced_draft_width);
        None
    }

    /// The host entry a slot's device rows make once flushed into fresh layer caches.
    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
    fn flushed_entry(
        &self,
        slot: ResidentSlot,
        serving_config: &ServingConfig,
        forced_draft_width: Option<u16>,
    ) -> Result<CacheEntry, InteropError> {
        let ResidentSlot { ids, key, device, checkpoints } = slot;
        let (names, widths) = self.layer_cache_layout();
        let cached_len = ids.len();
        let mut layer_caches = self.fresh_layer_caches(
            &KvFormats::of(serving_config),
            names,
            widths,
            cached_len,
            ring_slack_rows(serving_config, forced_draft_width),
        )?;
        device.flush(&mut layer_caches, cached_len, cached_len)?;
        seal_attention_layers(
            &mut layer_caches,
            widths,
            serving_config.prompt_cache.block_tokens as usize,
            serving_config.prompt_cache.seal_horizon_rows as usize,
            self.block_summarizer,
        )?;
        let mut entry = CacheEntry::new(PrefixState { ids, layer_caches, cached_len }, key);
        entry.checkpoints = checkpoints;
        Ok(entry)
    }
}

#[cfg(any(test, feature = "test-support"))]
pub(crate) mod probes;

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use core::cell::Cell;

    use proptest::collection::vec;
    use proptest::test_runner::{Config, TestRunner};
    use proxima_numeric::{NumericFormat, NumericPolicy};

    use super::probes::*;
    use super::super::block_bloom::content_hashes;
    use super::*;
    use crate::generate::chunk_shift::ChunkRun;
    use crate::serving::{ContextLength, GdnPrefillBackend};

    const ANY_OVERLAP: u32 = 0;

    fn stored_conversation_and_squashed_prompt() -> (Vec<u32>, Vec<u32>) {
        let stored: Vec<u32> = (1..=40).collect();
        let prompt: Vec<u32> = (1..=10)
            .chain(100..=103)
            .chain(21..=35)
            .chain([200])
            .collect();
        (stored, prompt)
    }

    fn lifted_run() -> MovedRun {
        MovedRun {
            run: ChunkRun {
                old_start: 20,
                new_start: 14,
                len: 15,
            },
            ids: (21..=35).collect(),
            layers: Vec::new(),
        }
    }

    /// Worked example, by hand. The cache holds 40 tokens (1..=40); the prompt
    /// keeps 1..=10, puts four new tokens (100..=103) where 11..=20 were,
    /// keeps 21..=35 and ends on 200: 30 tokens, a shared prefix of 10. The
    /// lift sees the entry whole (40 rows, before any rewind) and finds the
    /// 15 tokens 21..=35 at stored 20, prompt 14. The entry comes back at the
    /// 10 shared rows with the run attached; the request reports a shift that
    /// reused 10 + 15 = 25 tokens and has 30 - 25 = 5 left to prefill.
    #[test]
    fn a_lifted_run_turns_the_request_into_a_shift_that_counts_the_moved_tokens_as_reused() {
        let (stored, prompt) = stored_conversation_and_squashed_prompt();
        let mut cache = PromptCache::new();
        cache.store(state_with_ids(&stored), &enabled_config());
        let mut lift = |entry: &CacheEntry, from: usize| {
            assert_eq!(from, 10, "the lift gets the shared prefix");
            assert_eq!(
                entry.state.cached_len, 40,
                "the lift runs before the rewind"
            );
            vec![lifted_run()]
        };

        let (entry, report) = cache.take_best_shifting(
            &prompt,
            &base_key(),
            &shared_widths(),
            ANY_OVERLAP,
            Some(&mut lift),
        );

        let entry = entry.expect("the entry is taken");
        assert_eq!(report.path, CachePath::Shift);
        assert_eq!(report.lcp, 10);
        assert_eq!(report.shifted_tokens, 15);
        assert_eq!(report.reused_tokens, 25);
        assert_eq!(report.prefilled_tokens, 5);
        assert_eq!(entry.state.cached_len, 10);
        assert_eq!(entry.moved.len(), 1);
    }

    #[test]
    fn a_lift_that_finds_nothing_leaves_the_path_a_rewind() {
        let (stored, prompt) = stored_conversation_and_squashed_prompt();
        let mut cache = PromptCache::new();
        cache.store(state_with_ids(&stored), &enabled_config());
        let mut lift = |_entry: &CacheEntry, _from: usize| Vec::new();

        let (entry, report) = cache.take_best_shifting(
            &prompt,
            &base_key(),
            &shared_widths(),
            ANY_OVERLAP,
            Some(&mut lift),
        );

        assert_eq!(report.path, CachePath::Rewind);
        assert_eq!(report.shifted_tokens, 0);
        assert_eq!(report.reused_tokens, 10);
        assert!(entry.expect("the entry is taken").moved.is_empty());
    }

    #[test]
    fn without_a_lift_the_same_request_is_a_plain_rewind() {
        let (stored, prompt) = stored_conversation_and_squashed_prompt();
        let mut cache = PromptCache::new();
        cache.store(state_with_ids(&stored), &enabled_config());

        let (_, report) = cache.take_best(&prompt, &base_key(), &shared_widths(), ANY_OVERLAP);

        assert_eq!(report.path, CachePath::Rewind);
        assert_eq!(report.reused_tokens, 10);
    }

    /// A conversation turn extends the previous prompt and its generated
    /// tokens: the whole stored sequence is the shared prefix.
    #[test]
    fn extension_of_the_stored_sequence_takes_the_entry_and_prefills_only_the_new_tokens() {
        let mut cache = PromptCache::new();
        cache.store(
            state_with_ids(&[2, 105, 2364, 107, 9259]),
            &enabled_config(),
        );

        let (state, report) = cache.take_best(
            &[2, 105, 2364, 107, 9259, 106, 107, 105, 4368],
            &base_key(),
            &shared_widths(),
            ANY_OVERLAP,
        );

        assert_eq!(state.expect("entry reused").state.cached_len, 5);
        assert_eq!(report.path, CachePath::Extend);
        assert_eq!(report.lcp, 5);
        assert_eq!(report.prefilled_tokens, 4);
    }

    #[test]
    fn a_prompt_sharing_no_first_token_reports_no_common_prefix() {
        let mut cache = PromptCache::new();
        cache.store(state_with_ids(&[2, 105, 2364]), &enabled_config());

        let (state, report) =
            cache.take_best(&[7, 105, 2364], &base_key(), &shared_widths(), ANY_OVERLAP);

        assert!(state.is_none());
        assert_eq!(report.miss, Some(MissReason::NoCommonPrefix));
        assert_eq!(report.prefilled_tokens, 3);
    }

    #[test]
    fn an_empty_cache_reports_empty_and_prefills_the_whole_prompt() {
        let mut cache = PromptCache::new();

        let (state, report) =
            cache.take_best(&[2, 105, 2364], &base_key(), &shared_widths(), ANY_OVERLAP);

        assert!(state.is_none());
        assert_eq!(report.miss, Some(MissReason::Empty));
        assert_eq!(cache.last_report(), Some(report));
    }

    /// An identical prompt still prefills its last token: the model needs
    /// that row's logits to sample the first new token.
    #[test]
    fn an_identical_prompt_leaves_one_token_to_prefill() {
        let mut cache = PromptCache::new();
        cache.store(state_with_ids(&[2, 105, 2364, 107]), &enabled_config());

        let (state, report) = cache.take_best(
            &[2, 105, 2364, 107],
            &base_key(),
            &shared_widths(),
            ANY_OVERLAP,
        );

        assert_eq!(report.path, CachePath::Rewind);
        assert_eq!(report.lcp, 3);
        assert_eq!(report.prefilled_tokens, 1);
        assert_eq!(state.expect("entry reused").state.ids, vec![2, 105, 2364]);
    }

    fn prewarmed_entry() -> CacheEntry {
        let mut entry = state_with_ids(&[2, 105, 2364, 107, 9259, 106, 107, 105]);
        entry.mark_prewarmed(5, 8);
        entry
    }

    /// The suffix a prewarm appended (end-of-turn, newline, the next user
    /// turn's opener) is what the next prompt shares in full.
    #[test]
    fn a_request_extending_prewarmed_rows_reports_the_rows_the_prewarm_paid_for() {
        let mut cache = PromptCache::new();
        cache.store(prewarmed_entry(), &enabled_config());

        let (_, report) = cache.take_best(
            &[2, 105, 2364, 107, 9259, 106, 107, 105, 4368],
            &base_key(),
            &shared_widths(),
            ANY_OVERLAP,
        );

        assert_eq!(report.path, CachePath::Extend);
        assert_eq!(report.prewarm_hit_tokens, 3);
        assert_eq!(report.prefilled_tokens, 1);
    }

    #[test]
    fn a_rewind_into_prewarmed_rows_counts_only_the_rows_it_kept() {
        let mut cache = PromptCache::new();
        cache.store(prewarmed_entry(), &enabled_config());

        let (_, report) = cache.take_best(
            &[2, 105, 2364, 107, 9259, 106, 9, 9, 9],
            &base_key(),
            &shared_widths(),
            ANY_OVERLAP,
        );

        assert_eq!(report.path, CachePath::Rewind);
        assert_eq!(report.prewarm_hit_tokens, 1);
    }

    #[test]
    fn a_rewind_before_the_prewarmed_rows_reports_no_hit() {
        let mut cache = PromptCache::new();
        cache.store(prewarmed_entry(), &enabled_config());

        let (_, report) = cache.take_best(
            &[2, 105, 2364, 107, 9, 9, 9, 9, 9],
            &base_key(),
            &shared_widths(),
            ANY_OVERLAP,
        );

        assert_eq!(report.prewarm_hit_tokens, 0);
    }

    #[test]
    fn prewarmed_ranges_that_touch_join_and_ranges_that_do_not_replace() {
        let mut entry = state_with_ids(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);

        entry.mark_prewarmed(2, 4);
        entry.mark_prewarmed(4, 6);
        assert_eq!(entry.prewarmed, Some(2..6));

        entry.mark_prewarmed(8, 10);
        assert_eq!(entry.prewarmed, Some(8..10));

        entry.mark_prewarmed(10, 10);
        assert_eq!(entry.prewarmed, Some(8..10));
    }

    #[test]
    fn a_prewarm_lookup_leaves_the_last_requests_report_alone() {
        let mut cache = PromptCache::new();
        cache.store(state_with_ids(&[2, 105, 2364]), &enabled_config());
        let (_, request_report) =
            cache.take_best(&[7, 105], &base_key(), &shared_widths(), ANY_OVERLAP);

        let (taken, _) = cache.take_for_prewarm(
            &[2, 105, 2364, 107],
            &base_key(),
            &shared_widths(),
            ANY_OVERLAP,
        );

        assert!(taken.is_some());
        assert_eq!(cache.last_report(), Some(request_report));
    }

    fn branch_entry(ids: &[u32], base: usize) -> CacheEntry {
        let mut entry = state_with_ids(ids);
        entry.branch_base = Some(base);
        entry
    }

    #[test]
    fn a_request_reusing_a_branch_reports_the_rows_it_took_past_the_answer() {
        let mut cache = PromptCache::new();
        cache.store(state_with_ids(&[2, 105, 2364, 107]), &enabled_config());
        cache.store(
            branch_entry(&[2, 105, 2364, 107, 7, 8, 9], 4),
            &enabled_config(),
        );

        let (taken, report) = cache.take_best(
            &[2, 105, 2364, 107, 7, 8, 55, 56],
            &base_key(),
            &shared_widths(),
            ANY_OVERLAP,
        );

        assert_eq!(report.lcp, 6);
        assert_eq!(report.follow_up_hit_tokens, 2);
        assert_eq!(
            taken.expect("the branch served").state.ids,
            vec![2, 105, 2364, 107, 7, 8]
        );
    }

    #[test]
    fn a_request_that_stops_at_the_shared_answer_has_no_follow_up_hit() {
        let mut cache = PromptCache::new();
        cache.store(
            branch_entry(&[2, 105, 2364, 107, 7, 8, 9], 4),
            &enabled_config(),
        );

        let (_, report) = cache.take_best(
            &[2, 105, 2364, 107, 55, 56],
            &base_key(),
            &shared_widths(),
            ANY_OVERLAP,
        );

        assert_eq!(report.lcp, 4);
        assert_eq!(report.follow_up_hit_tokens, 0);
    }

    #[test]
    fn eviction_rules_default_reproduces_branch_then_oldest() {
        let mixed = [(3, false), (5, true), (7, true), (9, false)];
        let plain = [(3, false), (9, false)];
        let default = [EvictionRule::Branch, EvictionRule::Oldest];

        assert_eq!(rule_victim(mixed.into_iter(), &default), Some(5));
        assert_eq!(
            rule_victim(mixed.into_iter(), &[EvictionRule::Oldest]),
            Some(3)
        );
        assert_eq!(rule_victim(plain.into_iter(), &default), Some(3));
        assert_eq!(rule_victim(std::iter::empty(), &default), None);
        assert_eq!(
            rule_victim(plain.into_iter(), &[EvictionRule::Branch]),
            None
        );
    }

    #[test]
    fn unused_branches_are_evicted_before_entries_a_request_produced() {
        let config = PromptCacheConfig {
            max_entries: 3,
            ..enabled_config()
        };
        let mut cache = PromptCache::new();
        cache.store(state_with_ids(&[1, 1, 1]), &config);
        cache.store(branch_entry(&[1, 1, 1, 5], 3), &config);
        cache.store(state_with_ids(&[2, 2, 2]), &config);

        cache.store(state_with_ids(&[3, 3, 3]), &config);

        let held = |cache: &mut PromptCache, prompt: &[u32]| {
            cache
                .take_best(prompt, &base_key(), &shared_widths(), ANY_OVERLAP)
                .1
                .lcp
        };
        assert_eq!(
            held(&mut cache, &[1, 1, 1, 5, 9]),
            3,
            "only the base kept the answer"
        );
        assert_eq!(held(&mut cache, &[2, 2, 2, 9]), 3);
        assert_eq!(held(&mut cache, &[3, 3, 3, 9]), 3);
    }

    #[test]
    fn eviction_rules_setter_requires_oldest_last() {
        let mut cache = PromptCache::new();

        assert!(matches!(
            cache.set_eviction_rules(&[]),
            Err(InteropError::UnsupportedServingConfig(_))
        ));
        assert!(matches!(
            cache.set_eviction_rules(&[EvictionRule::Branch]),
            Err(InteropError::UnsupportedServingConfig(_))
        ));
        assert!(matches!(
            cache.set_eviction_rules(&[EvictionRule::Oldest]),
            Ok(())
        ));
        assert!(matches!(
            cache.set_eviction_rules(&[EvictionRule::Branch, EvictionRule::Oldest]),
            Ok(())
        ));
    }

    #[test]
    fn eviction_rules_choose_which_entry_a_full_cache_gives_up() {
        let config = PromptCacheConfig {
            max_entries: 3,
            ..enabled_config()
        };
        let filled = |rules: Option<&[EvictionRule]>| {
            let mut cache = PromptCache::new();
            if let Some(rules) = rules {
                cache
                    .set_eviction_rules(rules)
                    .expect("a list ending in oldest is accepted");
            }
            cache.store(state_with_ids(&[1, 1, 1]), &config);
            cache.store(branch_entry(&[1, 1, 1, 5], 3), &config);
            cache.store(state_with_ids(&[2, 2, 2]), &config);
            cache.store(state_with_ids(&[3, 3, 3]), &config);
            cache
        };
        let held = |mut cache: PromptCache| {
            cache
                .take_best(&[1, 1, 1, 5, 9], &base_key(), &shared_widths(), ANY_OVERLAP)
                .1
                .lcp
        };

        assert_eq!(
            held(filled(None)),
            3,
            "the default rules evicted the branch"
        );
        assert_eq!(
            held(filled(Some(&[EvictionRule::Oldest]))),
            4,
            "oldest-only evicted the base and the branch survived"
        );
    }

    const TRACE_A: [u32; 4] = [818, 5279, 529, 7001];
    const TRACE_B: [u32; 4] = [2063, 10779, 78113, 236769];
    const TRACE_C: [u32; 4] = [194618, 6081, 86460, 699];
    const TRACE_D: [u32; 4] = [3459, 1883, 7733, 1156];
    const TRACE_E: [u32; 4] = [5001, 5002, 5003, 5004];

    struct RecordingTier {
        demoted: Mutex<Vec<u64>>,
        discarded: Mutex<Vec<u64>>,
        refuses: bool,
        bytes_per_entry: u64,
        fail_promote: bool,
        held: Mutex<BTreeMap<u64, PrefixState>>,
    }

    impl RecordingTier {
        fn new(refuses: bool, bytes_per_entry: u64) -> Arc<Self> {
            Arc::new(Self {
                demoted: Mutex::new(Vec::new()),
                discarded: Mutex::new(Vec::new()),
                refuses,
                bytes_per_entry,
                fail_promote: false,
                held: Mutex::new(BTreeMap::new()),
            })
        }

        fn failing_promote() -> Arc<Self> {
            Arc::new(Self {
                demoted: Mutex::new(Vec::new()),
                discarded: Mutex::new(Vec::new()),
                refuses: false,
                bytes_per_entry: 0,
                fail_promote: true,
                held: Mutex::new(BTreeMap::new()),
            })
        }
    }

    impl ColdTier for RecordingTier {
        fn demote(
            &self,
            stamp: u64,
            _ids: &[u32],
            state: &PrefixState,
        ) -> Result<u64, InteropError> {
            if self.refuses {
                return Err(InteropError::UnsupportedServingConfig(
                    "recording tier is full".into(),
                ));
            }
            self.demoted.lock().push(stamp);
            self.held.lock().insert(stamp, state.branch());
            Ok(self.bytes_per_entry)
        }

        fn discard(&self, stamp: u64) -> Result<(), InteropError> {
            self.discarded.lock().push(stamp);
            Ok(())
        }

        fn promote(
            &self,
            stamp: u64,
            _ids: &[u32],
            _cached_len: usize,
        ) -> Result<PrefixState, InteropError> {
            if self.fail_promote {
                return Err(InteropError::UnsupportedServingConfig(
                    "recording tier cannot read".into(),
                ));
            }
            self.held
                .lock()
                .get(&stamp)
                .map(PrefixState::branch)
                .ok_or_else(|| {
                    InteropError::UnsupportedServingConfig(
                        "recording tier holds no such entry".into(),
                    )
                })
        }
    }

    fn cache_with_tier(
        tier: &Arc<RecordingTier>,
        max_entries: usize,
        byte_budget: u64,
    ) -> PromptCache {
        let mut cache = PromptCache::new();
        let handle: Arc<RecordingTier> = Arc::clone(tier);
        cache.set_cold(handle, max_entries, byte_budget);
        cache
    }

    fn store_trace(cache: &mut PromptCache) {
        let config = PromptCacheConfig {
            max_entries: 2,
            ..enabled_config()
        };
        for trace in [TRACE_A, TRACE_B, TRACE_C] {
            cache.store(state_with_ids(&trace), &config);
        }
    }

    #[test]
    fn tier_demote_evicted_entry_is_kept_cold_and_handed_to_the_tier() {
        let tier = RecordingTier::new(false, 0);
        let mut cache = cache_with_tier(&tier, 6, 1 << 30);

        store_trace(&mut cache);

        assert_eq!(cache.held(), vec![(0, true), (1, false), (2, false)]);
        let cold = cache
            .entry(0)
            .expect("the evicted entry stays in the cache");
        assert!(cold.state.layer_caches.is_empty());
        assert!(cold.checkpoints.is_empty());
        assert_eq!(cold.state.ids, TRACE_A);
        assert_eq!(*tier.demoted.lock(), vec![0]);
        assert!(tier.discarded.lock().is_empty());
        let mut prompt = TRACE_A.to_vec();
        prompt.push(9);
        let (_, report) = cache.take_best(&prompt, &base_key(), &shared_widths(), ANY_OVERLAP);
        assert_eq!(report.path, CachePath::Miss);
        assert_eq!(report.reused_tokens, 0);
        assert!(cache.held().contains(&(0, true)));
    }

    #[test]
    fn tier_demote_discards_a_cold_entry_when_it_leaves_the_cache() {
        let tier = RecordingTier::new(false, 0);
        let mut cache = cache_with_tier(&tier, 6, 1 << 30);
        store_trace(&mut cache);

        cache.clear();

        assert_eq!(*tier.discarded.lock(), vec![0]);
        let dropped_tier = RecordingTier::new(false, 0);
        let mut dropped = cache_with_tier(&dropped_tier, 6, 1 << 30);
        store_trace(&mut dropped);

        drop(dropped);

        assert_eq!(*dropped_tier.discarded.lock(), vec![0]);
    }

    #[test]
    fn tier_demote_trims_cold_entries_past_the_tier_limit() {
        let tier = RecordingTier::new(false, 0);
        let mut cache = cache_with_tier(&tier, 1, 1 << 30);
        let config = PromptCacheConfig {
            max_entries: 2,
            ..enabled_config()
        };

        for trace in [TRACE_A, TRACE_B, TRACE_C, TRACE_D] {
            cache.store(state_with_ids(&trace), &config);
        }

        assert_eq!(cache.held(), vec![(1, true), (2, false), (3, false)]);
        assert_eq!(*tier.demoted.lock(), vec![0, 1]);
        assert_eq!(*tier.discarded.lock(), vec![0]);
        let wide_tier = RecordingTier::new(false, 0);
        let mut wide = cache_with_tier(&wide_tier, 6, 1 << 30);
        store_trace(&mut wide);
        assert_eq!(wide.index.entry_capacity(), 8);
    }

    #[test]
    fn tier_demote_trims_cold_entries_past_the_tier_byte_budget() {
        let tier = RecordingTier::new(false, 100);
        let mut cache = cache_with_tier(&tier, 8, 150);
        let config = PromptCacheConfig {
            max_entries: 2,
            ..enabled_config()
        };

        for trace in [TRACE_A, TRACE_B, TRACE_C, TRACE_D] {
            cache.store(state_with_ids(&trace), &config);
        }

        assert_eq!(cache.held(), vec![(1, true), (2, false), (3, false)]);
        assert_eq!(*tier.discarded.lock(), vec![0]);
    }

    #[test]
    fn tier_demote_trims_cold_entries_when_the_hot_limit_shrinks() {
        let tier = RecordingTier::new(false, 0);
        let mut cache = cache_with_tier(&tier, 1, 1 << 30);
        let roomy = PromptCacheConfig {
            max_entries: 4,
            ..enabled_config()
        };
        let tight = PromptCacheConfig {
            max_entries: 2,
            ..enabled_config()
        };

        for trace in [TRACE_A, TRACE_B, TRACE_C, TRACE_D] {
            cache.store(state_with_ids(&trace), &roomy);
        }
        cache.store(state_with_ids(&TRACE_E), &tight);

        assert_eq!(cache.held(), vec![(2, true), (3, false), (4, false)]);
        assert_eq!(*tier.demoted.lock(), vec![0, 1, 2]);
        assert_eq!(*tier.discarded.lock(), vec![0, 1]);
    }

    fn restore_config() -> PromptCacheConfig {
        PromptCacheConfig {
            max_entries: 2,
            ..enabled_config()
        }
    }

    fn prompt_after(trace: &[u32]) -> Vec<u32> {
        let mut prompt = trace.to_vec();
        prompt.push(9);
        prompt
    }

    #[test]
    fn tier_restore_cold_entry_is_served_after_reading_outside_the_lock() {
        let tier = RecordingTier::new(false, 0);
        let mut cache = cache_with_tier(&tier, 2, 1 << 30);
        store_trace(&mut cache);
        let shared = Mutex::new(cache);
        let prompt = prompt_after(&TRACE_A);

        let restored = thaw_best_cold(&shared, &prompt, &base_key(), &restore_config());

        assert!(restored.expect("the tier read succeeds"));
        assert_eq!(*tier.discarded.lock(), vec![0]);
        assert_eq!(*tier.demoted.lock(), vec![0, 1]);
        let mut cache = shared.lock();
        assert_eq!(cache.held(), vec![(1, true), (2, false), (3, false)]);
        let (entry, report) = cache.take_best(&prompt, &base_key(), &shared_widths(), ANY_OVERLAP);
        assert_eq!(entry.expect("the restored entry serves").state.ids, TRACE_A);
        assert_eq!(report.path, CachePath::Extend);
        assert_eq!(report.reused_tokens, 4);
        assert_eq!(cache.held(), vec![(1, true), (2, false)]);
    }

    #[test]
    fn tier_restore_answers_false_when_no_cold_entry_matches() {
        let tier = RecordingTier::new(false, 0);
        let mut cache = cache_with_tier(&tier, 2, 1 << 30);
        store_trace(&mut cache);
        let shared = Mutex::new(cache);

        let restored = thaw_best_cold(&shared, &[1, 2, 3], &base_key(), &restore_config());

        assert!(!restored.expect("nothing to read is not an error"));
        assert!(tier.discarded.lock().is_empty());
    }

    #[test]
    fn tier_restore_drops_a_cold_entry_whose_tier_read_fails() {
        let tier = RecordingTier::failing_promote();
        let mut cache = cache_with_tier(&tier, 2, 1 << 30);
        store_trace(&mut cache);
        let shared = Mutex::new(cache);

        let restored = thaw_best_cold(
            &shared,
            &prompt_after(&TRACE_A),
            &base_key(),
            &restore_config(),
        );

        assert!(matches!(
            restored,
            Err(InteropError::UnsupportedServingConfig(_))
        ));
        assert!(!shared.lock().held().iter().any(|(stamp, _)| *stamp == 0));
        assert_eq!(*tier.discarded.lock(), vec![0]);
    }

    #[test]
    fn tier_restore_keeps_nothing_when_another_request_restored_the_entry_first() {
        let tier = RecordingTier::new(false, 0);
        let mut cache = cache_with_tier(&tier, 2, 1 << 30);
        store_trace(&mut cache);
        let ticket = cache
            .cold_read(&prompt_after(&TRACE_A), &base_key(), ANY_OVERLAP)
            .expect("entry 0 is cold and shares four ids");
        cache.drop_entry(0);
        let held_before = cache.held();

        let restored = cache.thaw(
            ticket.stamp,
            Ok(state_with_ids(&TRACE_A).state),
            &base_key(),
            &restore_config(),
        );

        assert!(!restored.expect("a taken entry is not an error"));
        assert_eq!(cache.held(), held_before);
    }

    #[test]
    fn tier_restore_prefers_the_longer_prefix_between_cold_and_hot() {
        let prompt = prompt_after(&TRACE_A);
        let tier = RecordingTier::new(false, 0);
        let mut cache = cache_with_tier(&tier, 4, 1 << 30);
        store_trace(&mut cache);
        cache.store(state_with_ids(&[818, 5279, 99, 99]), &restore_config());
        let shared = Mutex::new(cache);

        let shorter_hot = thaw_best_cold(&shared, &prompt, &base_key(), &restore_config());

        assert!(shorter_hot.expect("the cold prefix is longer"));
        let longer_tier = RecordingTier::new(false, 0);
        let mut longer = cache_with_tier(&longer_tier, 4, 1 << 30);
        store_trace(&mut longer);
        longer.store(
            state_with_ids(&[818, 5279, 529, 7001, 9, 8]),
            &restore_config(),
        );
        let longer_shared = Mutex::new(longer);

        let longer_hot = thaw_best_cold(&longer_shared, &prompt, &base_key(), &restore_config());

        assert!(!longer_hot.expect("the hot prefix is longer"));
    }

    #[test]
    fn tier_demote_drops_an_entry_the_tier_refuses() {
        let tier = RecordingTier::new(true, 0);
        let mut cache = cache_with_tier(&tier, 6, 1 << 30);

        store_trace(&mut cache);

        assert_eq!(cache.held(), vec![(1, false), (2, false)]);
        assert!(tier.demoted.lock().is_empty());
        assert!(tier.discarded.lock().is_empty());
    }

    #[test]
    fn the_least_recently_used_entry_is_evicted_past_max_entries() {
        let config = PromptCacheConfig {
            max_entries: 2,
            ..enabled_config()
        };
        let mut cache = PromptCache::new();
        cache.store(state_with_ids(&[1, 1]), &config);
        cache.store(state_with_ids(&[2, 2]), &config);
        cache.store(state_with_ids(&[3, 3]), &config);

        assert_eq!(
            cache
                .take_best(&[1, 1, 9], &base_key(), &shared_widths(), ANY_OVERLAP)
                .1
                .miss,
            Some(MissReason::NoCommonPrefix)
        );
        assert_eq!(
            cache
                .take_best(&[2, 2, 9], &base_key(), &shared_widths(), ANY_OVERLAP)
                .1
                .path,
            CachePath::Extend
        );
        assert_eq!(
            cache
                .take_best(&[3, 3, 9], &base_key(), &shared_widths(), ANY_OVERLAP)
                .1
                .path,
            CachePath::Extend
        );
    }

    #[test]
    fn a_state_larger_than_the_byte_budget_is_not_stored() {
        let config = PromptCacheConfig {
            byte_budget: 8,
            ..enabled_config()
        };
        let mut cache = PromptCache::new();

        let entries = cache.store(state_with_ids(&[1, 2, 3, 4]), &config);

        assert_eq!(entries, None);
    }

    #[test]
    fn shrinking_headroom_reclaims_existing_entries_before_the_next_store() {
        let mut cache = PromptCache::new();
        let config = enabled_config();
        cache.store(state_with_ids(&[1, 2, 3, 4]), &config);
        let one = cache.stored_bytes();
        cache.store(state_with_ids(&[5, 6, 7, 8]), &config);
        assert!(cache.stored_bytes() > one);
        cache.trim_to_budget(one as u64);
        assert_eq!(cache.stored_bytes(), one);
        cache.trim_to_budget(0);
        assert_eq!(cache.stored_bytes(), 0);
    }

    #[test]
    fn the_byte_budget_evicts_older_entries_to_fit_a_newer_one() {
        let bloom_bytes = size_of::<u64>() as u64;
        let config = PromptCacheConfig {
            byte_budget: 24 + bloom_bytes,
            block_tokens: 4,
            ..enabled_config()
        };
        let mut cache = PromptCache::new();
        cache.store(state_with_ids(&[1, 2, 3, 4]), &config);

        let entries = cache.store(state_with_ids(&[5, 6, 7, 8]), &config);

        assert_eq!(entries, Some(1));
        assert_eq!(
            cache
                .take_best(&[5, 6, 7, 8, 9], &base_key(), &shared_widths(), ANY_OVERLAP)
                .1
                .path,
            CachePath::Extend
        );
    }

    const WINDOW: usize = 8;
    const SLACK: usize = 4;
    const EVEN_ODD_ROW: usize = 2;
    const V_ROW: usize = 3;

    fn marker(position: usize) -> f32 {
        position as f32 + 1.0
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

    fn ring_layer(window: usize, slack: usize, positions: usize) -> LayerCache {
        let ring = KvRing::new(window, slack, EVEN_ODD_ROW, V_ROW, 0);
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

    fn gemma_like_state(stored_len: usize) -> PrefixState {
        PrefixState {
            ids: (0..stored_len as u32).collect(),
            layer_caches: vec![
                LayerCacheState::Attention(ring_layer(WINDOW, SLACK, stored_len)),
                LayerCacheState::Attention(full_layer(stored_len)),
                LayerCacheState::SharedFromLayer,
            ],
            cached_len: stored_len,
        }
    }

    #[test]
    fn prefix_state_byte_len_counts_block_summaries() {
        let baseline = gemma_like_state(8);
        let mut with_records = gemma_like_state(8);
        match &mut with_records.layer_caches[1] {
            LayerCacheState::Attention(cache) => {
                cache.block_summaries = vec![vec![0.0f32; 8], vec![0.0f32; 8]];
            }
            _ => panic!("layer 1 of the gemma-like state is a full attention layer"),
        }

        assert_eq!(
            with_records.byte_len() - baseline.byte_len(),
            2 * size_of::<Vec<f32>>() + 2 * 8 * size_of::<f32>()
        );
    }

    fn gemma_like_widths() -> Vec<LayerPadRowWidths> {
        let attention = || LayerPadRowWidths::Attention {
            even_odd_row: EVEN_ODD_ROW,
            v_row: V_ROW,
        };
        vec![attention(), attention(), LayerPadRowWidths::SharedFromLayer]
    }

    fn full_layer_rows(state: &PrefixState) -> usize {
        match &state.layer_caches[1] {
            LayerCacheState::Attention(cache) => cache.k_even.elements() / EVEN_ODD_ROW,
            _ => 0,
        }
    }

    /// A rewind inside the ring's slack truncates the full layer to the
    /// shared prefix and leaves the ring layer's rows untouched.
    #[test]
    fn rewind_within_ring_slack_truncates_the_full_layer_and_keeps_the_ring() {
        let mut state = gemma_like_state(40);
        let ring_before = match &state.layer_caches[0] {
            LayerCacheState::Attention(cache) => wide(&cache.k_even),
            _ => Vec::new(),
        };

        state
            .rewind_to(36, 0, &gemma_like_widths())
            .expect("a 4-token rewind fits a 4-row slack");

        assert_eq!(state.cached_len, 36);
        assert_eq!(state.ids.len(), 36);
        assert_eq!(full_layer_rows(&state), 36);
        match &state.layer_caches[0] {
            LayerCacheState::Attention(cache) => assert_eq!(wide(&cache.k_even), ring_before),
            _ => panic!("layer 0 is an attention layer"),
        }
    }

    /// Past the slack the ring has overwritten rows the window needs, so
    /// the rewind is refused with the numbers, and the state is untouched.
    #[test]
    fn rewind_beyond_ring_slack_is_refused_and_leaves_the_state_untouched() {
        let mut state = gemma_like_state(40);

        let refusal = state.rewind_to(35, 0, &gemma_like_widths());

        assert_eq!(
            refusal,
            Err(MissReason::RingSlackExceeded {
                rewind_rows: 5,
                slack_rows: SLACK,
            })
        );
        assert_eq!(state.cached_len, 40);
        assert_eq!(state.ids.len(), 40);
        assert_eq!(full_layer_rows(&state), 40);
    }

    /// A rewind into the first window of a ring that never wrapped keeps
    /// every row, however far back it goes.
    #[test]
    fn rewind_of_a_ring_that_never_wrapped_always_fits() {
        let mut state = gemma_like_state(WINDOW + SLACK);

        state
            .rewind_to(3, 0, &gemma_like_widths())
            .expect("a ring holding every position it ever saw can rewind anywhere");

        assert_eq!(state.cached_len, 3);
    }

    /// The closed-form check agrees with the ring's real rows: for every
    /// geometry and every stored/target pair in a small box, the check says
    /// "fits" exactly when every position in `target - window .. target`
    /// still reads back its own marker from the ring after the writes.
    #[test]
    fn ring_rewind_check_matches_the_rows_the_ring_actually_holds() {
        let mut cases = 0;
        for window in 1..=6_usize {
            for slack in 0..=6_usize {
                for stored_len in 0..=30_usize {
                    let cache = ring_layer(window, slack, stored_len);
                    let ring = KvRing::new(window, slack, EVEN_ODD_ROW, V_ROW, 0);
                    for target_len in 0..=stored_len {
                        let rows_survive =
                            (target_len.saturating_sub(window)..target_len).all(|position| {
                                wide(&cache.k_even)[(position % ring.capacity) * EVEN_ODD_ROW]
                                    == marker(position)
                            });
                        assert_eq!(
                            ring_rewind_fits(stored_len, target_len, 0, &ring),
                            rows_survive,
                            "window={window} slack={slack} stored={stored_len} target={target_len}"
                        );
                        cases += 1;
                    }
                }
            }
        }
        assert_eq!(
            cases,
            6 * 7 * (0..=30).map(|stored| stored + 1).sum::<usize>()
        );
    }

    #[test]
    fn a_recurrent_layer_blocks_any_rewind_but_not_an_extension() {
        let mut state = PrefixState {
            ids: vec![1, 2, 3, 4],
            layer_caches: vec![LayerCacheState::Ssm(SsmLayerCache::new(4, 4, 0))],
            cached_len: 4,
        };
        let widths = vec![LayerPadRowWidths::Ssm {
            conv_history_len: 4,
            state_len: 4,
            stage_history_len: 0,
            stage_history_row: 0,
        }];

        assert_eq!(
            state.rewind_to(3, 0, &widths),
            Err(MissReason::UnrewindableLayer)
        );
        assert_eq!(state.rewind_to(4, 0, &widths), Ok(()));
    }

    #[test]
    fn shared_turn_preserves_the_prefill_grid_and_a_nonempty_tail() {
        let ids = [1, 0, 2, 3, 4, 0, 5, 0];
        let plan = |ids: &[u32], width, limit| shared_turn_chunks(ids, width, limit, |id| id == 0);
        assert!(plan(&ids, 0, 3).is_empty());
        assert_eq!(plan(&ids, 4, 3).as_slice(), &[4]);
        assert_eq!(plan(&ids, 3, 3).as_slice(), &[6]);
        assert!(plan(&ids, 8, 3).is_empty());
        assert!(shared_turn_chunks(&ids, 4, 3, |_| false).is_empty());
        assert!(plan(&[], 1, 3).is_empty());
        let chat = [1, 2, 0, 3, 4, 0, 5, 6, 0, 7, 8, 0, 9, 10, 0, 11, 12, 0];
        assert!(plan(&chat, 3, 0).is_empty());
        assert_eq!(plan(&chat, 3, 1).as_slice(), &[3]);
        assert_eq!(plan(&chat, 3, 2).as_slice(), &[3, 15]);
        assert_eq!(plan(&chat, 3, 3).as_slice(), &[3, 9, 15]);
    }

    #[test]
    fn turn_grid_never_loses_reusable_rows_or_changes_after_append() {
        let fit = |ids: &[u32], width| {
            let grid = TurnGrid { ids, end: |id| id == 0 };
            let Ok(value) = proxima_primitives::driver::block_on(grid.call(width));
            value
        };
        let mut ids = [1; 128];
        assert_eq!(fit(&ids, 0), 0);
        assert_eq!(fit(&ids, usize::MAX), usize::MAX);
        assert_eq!(fit(&ids, 16), 16);
        for anchor in 1..ids.len() {
            ids[anchor - 1] = 0;
            for width in 1..=ids.len() {
                let actual = fit(&ids[..=anchor], width);
                assert!((1..=width).contains(&actual));
                assert_eq!(actual, fit(&ids, width));
                assert!(anchor % actual <= anchor % width);
                if anchor < width {
                    assert_eq!(actual, if anchor >= width.div_ceil(2) { anchor } else { width });
                }
                assert_eq!(fit(&ids[..anchor], width), width);
            }
            ids[anchor - 1] = 1;
        }
        assert_eq!(fit(&[1, 1, 1, 1, 1, 0, 1], 4), 3);
        let chat = [0, 1, 1, 1, 0, 1, 1];
        // A short preamble must not hijack a later full-width anchor.
        let mut multi = [1; 30];
        multi[4] = 0;
        multi[20] = 0;
        assert_eq!(fit(&multi, 8), 7);
        let fitted = fit(&chat, 8);
        assert_eq!(fitted, 5);
        assert_eq!(shared_turn_chunks(&chat, fitted, CHAT_ANCHORS, |id| id == 0).as_slice(), &[5]);
    }

    #[test]
    fn growing_history_advances_on_the_original_grid_without_revisiting_old_tokens() {
        let ids = [9, 9, 9, 9, 1, 0, 2, 3, 0, 4, 0, 5];
        let ends = |id| {
            assert_ne!(id, 9, "already restored");
            id == 0
        };
        assert_eq!(chat_stops(&ids, 4, 2, 3, ends).as_slice(), &[6]);
        assert!(chat_stops(&ids, 6, 2, 3, ends).is_empty());
        assert!(chat_stops(&ids, 8, 2, 3, ends).is_empty());
        assert!(chat_stops(&ids, 4, 2, 1, ends).is_empty());
        assert!(chat_stops(&ids, 4, 0, 3, ends).is_empty());
        assert!(chat_stops(&ids, 5, 2, 3, ends).is_empty());
        assert!(chat_stops(&ids[..8], 4, 2, 3, ends).is_empty());
        assert!(chat_stops(&ids, usize::MAX, 1, 3, ends).is_empty());
    }

    #[test]
    fn recurrent_prompt_restores_only_the_shared_turn_and_replays_the_suffix() {
        let mut state = gemma_like_state(16);
        let mut fixed = SsmLayerCache::new(2, 2, 0);
        fixed.advance(&[1.0, 2.0], &[3.0, 4.0], 2);
        state.layer_caches.push(LayerCacheState::Ssm(fixed));
        let snapshot = RingCheckpoint::capture_for_prompt(&state).expect("mixed state");
        let mut later = gemma_like_state(40);
        later
            .layer_caches
            .push(LayerCacheState::Ssm(SsmLayerCache::new(2, 2, 0)));
        let mut widths = gemma_like_widths();
        widths.push(LayerPadRowWidths::Ssm {
            conv_history_len: 2,
            state_len: 2,
            stage_history_len: 0,
            stage_history_row: 0,
        });
        let mut entry = CacheEntry::new(later, base_key());
        entry.insert_checkpoint(snapshot, 2);
        let mut recent = gemma_like_state(32);
        recent.layer_caches.push(LayerCacheState::Ssm(SsmLayerCache::new(2, 2, 0)));
        entry.insert_checkpoint(RingCheckpoint::capture_for_prompt(&recent).unwrap(), 2);
        let mut cache = PromptCache::new();
        cache.store(entry, &enabled_config());
        let (early, _) = cache.take_best(
            &prompt_diverging_after(12, 2),
            &base_key(),
            &widths,
            ANY_OVERLAP,
        );
        assert!(early.is_none());
        let (hit, report) = cache.take_best(
            &prompt_diverging_after(20, 2),
            &base_key(),
            &widths,
            ANY_OVERLAP,
        );
        assert_eq!(report.path, CachePath::Checkpoint);
        assert_eq!((report.reused_tokens, report.prefilled_tokens), (16, 6));
        let restored = hit.expect("prior turn").state;
        assert_eq!(restored.ids, state.ids);
        let Some(LayerCacheState::Ssm(fixed)) = restored.layer_caches.last() else {
            panic!("missing recurrent layer");
        };
        assert_eq!(&fixed.state[..], &[3.0, 4.0]);
    }

    /// A refused rewind leaves the entry in the cache for the next request.
    #[test]
    fn a_refused_rewind_keeps_the_entry_cached() {
        let mut cache = PromptCache::new();
        cache.store(
            CacheEntry::new(gemma_like_state(40), base_key()),
            &enabled_config(),
        );
        let diverging_prompt: Vec<u32> = (0..35).chain([900, 901]).collect();

        let (state, report) = cache.take_best(
            &diverging_prompt,
            &base_key(),
            &gemma_like_widths(),
            ANY_OVERLAP,
        );

        assert!(state.is_none());
        assert_eq!(
            report.miss,
            Some(MissReason::RingSlackExceeded {
                rewind_rows: 5,
                slack_rows: SLACK,
            })
        );
        let extension: Vec<u32> = (0..40).chain([900]).collect();
        let (state, report) =
            cache.take_best(&extension, &base_key(), &gemma_like_widths(), ANY_OVERLAP);
        assert!(state.is_some());
        assert_eq!(report.path, CachePath::Extend);
    }

    fn ring_marker(state: &PrefixState, position: usize) -> f32 {
        match &state.layer_caches[0] {
            LayerCacheState::Attention(cache) => {
                let ring = cache.ring_geometry().expect("layer 0 is a ring");
                wide(&cache.k_even)[(position % ring.capacity) * EVEN_ODD_ROW]
            }
            _ => 0.0,
        }
    }

    fn entry_with_checkpoints(stored_len: usize, positions: &[usize]) -> CacheEntry {
        let mut entry = CacheEntry::new(gemma_like_state(stored_len), base_key());
        for &position in positions {
            let checkpoint = RingCheckpoint::capture(&gemma_like_state(position))
                .expect("a state with a ring layer is captured");
            entry.insert_checkpoint(checkpoint, 8);
        }
        entry
    }

    fn prompt_diverging_after(shared: usize, new_tokens: usize) -> Vec<u32> {
        (0..shared as u32)
            .chain((0..new_tokens as u32).map(|offset| 900 + offset))
            .collect()
    }

    /// Writes real rows for positions `entry.cached_len..to`, the way a
    /// prefill after a restore would.
    fn prefill_to(state: &mut PrefixState, to: usize) {
        for position in state.cached_len..to {
            let value = marker(position);
            for layer in &mut state.layer_caches {
                if let LayerCacheState::Attention(cache) = layer {
                    cache.append_at(
                        position,
                        &[value; EVEN_ODD_ROW],
                        &[value; EVEN_ODD_ROW],
                        &[value; V_ROW],
                    ).expect("kv rows store");
                }
            }
            state.ids.push(position as u32);
        }
        state.cached_len = to;
    }

    /// A rewind of 20 tokens does not fit the 4-row slack, so the entry
    /// restores the newest checkpoint at or before the shared prefix (32 of
    /// 16, 32, 48 for a prefix of 40) and the request prefills from there.
    #[test]
    fn a_rewind_past_the_slack_restores_the_nearest_checkpoint_at_or_before_the_prefix() {
        let mut cache = PromptCache::new();
        cache.store(entry_with_checkpoints(60, &[16, 32, 48]), &enabled_config());

        let (entry, report) = cache.take_best(
            &prompt_diverging_after(40, 2),
            &base_key(),
            &gemma_like_widths(),
            ANY_OVERLAP,
        );

        let entry = entry.expect("a checkpoint at 32 serves a prefix of 40");
        assert_eq!(report.path, CachePath::Checkpoint);
        assert_eq!(report.lcp, 40);
        assert_eq!(report.reused_tokens, 32);
        assert_eq!(report.prefilled_tokens, 42 - 32);
        assert_eq!(entry.state.cached_len, 32);
        assert_eq!(entry.state.ids.len(), 32);
        assert_eq!(entry.checkpoint_positions(), vec![16, 32]);
        assert_eq!(entry.restored_at, 32);
        assert!(
            (24..32).all(|position| ring_marker(&entry.state, position) == marker(position)),
            "the window ending at the checkpoint reads back its own rows"
        );
        assert_eq!(full_layer_rows(&entry.state), 32);
    }

    #[test]
    fn a_checkpoint_exactly_at_the_prefix_is_used_whole() {
        let mut cache = PromptCache::new();
        cache.store(entry_with_checkpoints(60, &[16, 32, 48]), &enabled_config());

        let (entry, report) = cache.take_best(
            &prompt_diverging_after(48, 2),
            &base_key(),
            &gemma_like_widths(),
            ANY_OVERLAP,
        );

        assert!(entry.is_some());
        assert_eq!(report.path, CachePath::Checkpoint);
        assert_eq!(report.reused_tokens, 48);
        assert_eq!(report.prefilled_tokens, 50 - 48);
    }

    /// With every checkpoint after the shared prefix nothing can stand in for
    /// the overwritten rows: the request prefills in full and the entry stays.
    #[test]
    fn a_prefix_before_every_checkpoint_is_a_miss_that_keeps_the_entry() {
        let mut cache = PromptCache::new();
        cache.store(entry_with_checkpoints(60, &[32, 48]), &enabled_config());

        let (entry, report) = cache.take_best(
            &prompt_diverging_after(20, 2),
            &base_key(),
            &gemma_like_widths(),
            ANY_OVERLAP,
        );

        assert!(entry.is_none());
        assert_eq!(
            report.miss,
            Some(MissReason::RingSlackExceeded {
                rewind_rows: 40,
                slack_rows: SLACK,
            })
        );
        assert_eq!(report.prefilled_tokens, 22);
        let (entry, _) = cache.take_best(
            &prompt_diverging_after(48, 2),
            &base_key(),
            &gemma_like_widths(),
            ANY_OVERLAP,
        );
        assert!(entry.is_some(), "the refused entry is still cached");
    }

    /// After a restore at 32 and a prefill to 44 the rings hold rows from 24
    /// on and nothing valid before: a prefix of 20 fits no slack and has no
    /// row to read, so it falls back to the checkpoint at 16, not to the
    /// stale rows a bare slack check would have accepted at a prefix of 30.
    #[test]
    fn rows_a_restore_replaced_are_never_read_by_a_later_rewind() {
        let mut restored = entry_with_checkpoints(60, &[16, 32, 48]);
        restored
            .resume(40, &gemma_like_widths())
            .expect("the checkpoint at 32 restores");
        prefill_to(&mut restored.state, 44);
        let mut cache = PromptCache::new();
        cache.store(restored, &enabled_config());

        let stale = prompt_diverging_after(30, 2);
        let (entry, report) =
            cache.take_best(&stale, &base_key(), &gemma_like_widths(), ANY_OVERLAP);

        let entry = entry.expect("the checkpoint at 16 serves a prefix of 30");
        assert_eq!(report.path, CachePath::Checkpoint);
        assert_eq!(report.reused_tokens, 16);
        assert_eq!(entry.restored_at, 16);
        assert_eq!(entry.checkpoint_positions(), vec![16]);
    }

    #[test]
    fn the_rows_after_a_restore_are_reported_stale_to_a_rewind_without_checkpoints() {
        let mut restored = entry_with_checkpoints(60, &[32]);
        restored
            .resume(40, &gemma_like_widths())
            .expect("the checkpoint at 32 restores");
        prefill_to(&mut restored.state, 36);

        let refusal = restored
            .state
            .rewind_to(30, restored.restored_at, &gemma_like_widths());

        assert_eq!(refusal, Err(MissReason::RingRowsStale { restored_at: 32 }));
        assert_eq!(restored.state.cached_len, 36);
    }

    /// A rewind that fits the slack keeps the checkpoints at or before the
    /// target and drops the ones that described the abandoned tail.
    #[test]
    fn a_rewind_inside_the_slack_drops_only_the_checkpoints_past_the_target() {
        let mut cache = PromptCache::new();
        cache.store(
            entry_with_checkpoints(60, &[16, 32, 48, 58]),
            &enabled_config(),
        );

        let (entry, report) = cache.take_best(
            &prompt_diverging_after(57, 3),
            &base_key(),
            &gemma_like_widths(),
            ANY_OVERLAP,
        );

        let entry = entry.expect("a 3-row rewind fits the slack");
        assert_eq!(report.path, CachePath::Rewind);
        assert_eq!(report.reused_tokens, 57);
        assert_eq!(entry.checkpoint_positions(), vec![16, 32, 48]);
        assert_eq!(entry.restored_at, 0);
    }

    #[test]
    fn an_extension_keeps_every_checkpoint() {
        let mut cache = PromptCache::new();
        cache.store(entry_with_checkpoints(60, &[16, 32, 48]), &enabled_config());

        let (entry, report) = cache.take_best(
            &prompt_diverging_after(60, 0)
                .into_iter()
                .chain([7])
                .collect::<Vec<_>>(),
            &base_key(),
            &gemma_like_widths(),
            ANY_OVERLAP,
        );

        assert_eq!(report.path, CachePath::Extend);
        assert_eq!(
            entry.expect("extended").checkpoint_positions(),
            vec![16, 32, 48]
        );
    }

    /// The cap pins the earliest checkpoint and evicts the oldest of the
    /// rest as newer ones arrive.
    #[test]
    fn checkpoints_past_the_cap_evict_the_oldest_but_the_first() {
        let mut entry = CacheEntry::new(gemma_like_state(60), base_key());
        for position in [8, 16, 24, 32, 40] {
            let checkpoint = RingCheckpoint::capture(&gemma_like_state(position))
                .expect("a state with a ring layer is captured");
            entry.insert_checkpoint(checkpoint, 3);
        }

        assert_eq!(entry.checkpoint_positions(), vec![8, 32, 40]);
    }

    #[test]
    fn checkpoint_bytes_count_against_the_entry_and_the_budget() {
        let plain = CacheEntry::new(gemma_like_state(60), base_key());
        let checkpointed = entry_with_checkpoints(60, &[16, 32]);
        let one_checkpoint = RingCheckpoint::capture(&gemma_like_state(32)).expect("captured");

        assert_eq!(
            checkpointed.byte_len(),
            plain.byte_len()
                + RingCheckpoint::capture(&gemma_like_state(16))
                    .expect("captured")
                    .byte_len()
                + one_checkpoint.byte_len()
        );
        let tight = PromptCacheConfig {
            byte_budget: plain.byte_len() as u64,
            ..enabled_config()
        };
        assert_eq!(PromptCache::new().store(checkpointed, &tight), None);
    }

    /// Over 10,000 generated pairs the prefix length equals a plain
    /// index scan. A six-token vocabulary and a generated shared head make
    /// every case a near-collision, the shape real prompts that differ late
    /// have; the case count is asserted so a zero-case run cannot pass.
    #[test]
    fn longest_common_prefix_equals_a_naive_scan_over_10000_generated_pairs() {
        const CASES: usize = 10_000;
        let mut runner = TestRunner::new(Config {
            cases: CASES as u32,
            failure_persistence: None,
            ..Config::default()
        });
        let executed = Cell::new(0_usize);
        let token_run = || vec(0_u32..6, 0..64);

        runner
            .run(
                &(token_run(), token_run(), token_run()),
                |(head, left_tail, right_tail)| {
                    let left: Vec<u32> = head.iter().chain(&left_tail).copied().collect();
                    let right: Vec<u32> = head.iter().chain(&right_tail).copied().collect();
                    let expected = naive_common_prefix(&left, &right);

                    assert_eq!(longest_common_prefix(&left, &right), expected);
                    assert_eq!(longest_common_prefix(&right, &left), expected);
                    assert!(expected >= head.len());
                    executed.set(executed.get() + 1);
                    Ok(())
                },
            )
            .expect("the shared-prefix scan must agree with the naive scan on every pair");

        assert_eq!(executed.get(), CASES);
    }
    const GEMMA_HEADER: [u32; 5] = [2, 105, 2364, 107, 9259];
    const LLAMA_DEFAULT_MILLI: u32 = 100;

    fn conversation(header: &[u32], body_start: u32, body_len: u32) -> Vec<u32> {
        header
            .iter()
            .copied()
            .chain((0..body_len).map(|offset| body_start + offset))
            .collect()
    }

    /// llama-server's rule (`server-context.cpp:1571`): the prefix must
    /// cover strictly more than the threshold of the incoming prompt.
    #[proxima::test]
    #[case::exactly_at_the_threshold_is_refused(5, 50, 100, false)]
    #[case::one_token_past_the_threshold_is_taken(6, 50, 100, true)]
    #[case::five_tokens_of_a_long_prompt_is_refused(5, 1000, 100, false)]
    #[case::zero_threshold_takes_any_overlap(1, 1000, 0, true)]
    #[case::half_the_prompt_under_a_high_threshold_is_refused(500, 1000, 600, false)]
    #[case::no_overlap_is_refused_at_any_threshold(0, 1000, 0, false)]
    async fn an_entry_is_reusable_only_above_the_similarity_threshold(
        #[case] lcp: usize,
        #[case] prompt_len: usize,
        #[case] min_similarity_milli: u32,
        #[case] reusable: bool,
    ) {
        let stored_len = lcp + 40;

        assert_eq!(
            entry_is_reusable(lcp, stored_len, prompt_len, min_similarity_milli),
            reusable
        );
    }

    #[test]
    fn an_extension_is_reused_whatever_its_share_of_the_prompt() {
        let mut cache = PromptCache::new();
        cache.store(state_with_ids(&GEMMA_HEADER), &enabled_config());
        let long_prompt = conversation(&GEMMA_HEADER, 5000, 995);

        let (taken, report) = cache.take_best(
            &long_prompt,
            &base_key(),
            &shared_widths(),
            LLAMA_DEFAULT_MILLI,
        );

        assert_eq!(report.path, CachePath::Extend);
        assert_eq!(report.reused_tokens, 5);
        assert_eq!(taken.expect("the extension is served").state.cached_len, 5);
    }

    /// The thrash: an unrelated prompt sharing five header tokens with a long
    /// conversation used to rewind it to those five rows.
    #[test]
    fn an_unrelated_prompt_sharing_a_header_misses_and_leaves_the_long_entry_intact() {
        let conversation_a = conversation(&GEMMA_HEADER, 1000, 1000);
        let mut cache = PromptCache::new();
        cache.store(state_with_ids(&conversation_a), &enabled_config());
        let unrelated = conversation(&GEMMA_HEADER, 7000, 200);

        let (taken, report) = cache.take_best(
            &unrelated,
            &base_key(),
            &shared_widths(),
            LLAMA_DEFAULT_MILLI,
        );

        assert!(taken.is_none());
        assert_eq!(report.miss, Some(MissReason::BelowSimilarity));
        assert_eq!(report.prefilled_tokens, unrelated.len());
        let next_turn = conversation(&conversation_a, 3000, 20);
        let (kept, next_report) = cache.take_best(
            &next_turn,
            &base_key(),
            &shared_widths(),
            LLAMA_DEFAULT_MILLI,
        );
        assert_eq!(next_report.path, CachePath::Extend);
        assert_eq!(
            kept.expect("conversation A survived").state.cached_len,
            1005
        );
    }

    /// Two conversations alternating through a cache: each misses once, builds
    /// its own entry, and from then on every turn extends its own.
    #[test]
    fn two_alternating_conversations_each_keep_their_own_entry() {
        let mut cache = PromptCache::new();
        let config = enabled_config();
        let mut turns = [
            conversation(&GEMMA_HEADER, 1000, 400),
            conversation(&GEMMA_HEADER, 7000, 400),
        ];
        let mut paths = Vec::new();

        for round in 0..3_u32 {
            for turn in &mut turns {
                let (taken, report) =
                    cache.take_best(turn, &base_key(), &shared_widths(), LLAMA_DEFAULT_MILLI);
                paths.push(report.path);
                let mut entry = taken.unwrap_or_else(|| CacheEntry::empty(base_key()));
                entry.state = PrefixState {
                    ids: turn.clone(),
                    layer_caches: vec![LayerCacheState::SharedFromLayer],
                    cached_len: turn.len(),
                };
                cache.store(entry, &config);
                turn.extend((0..50).map(|offset| 20_000 + round * 100 + offset));
            }
        }

        assert_eq!(
            paths,
            vec![
                CachePath::Miss,
                CachePath::Miss,
                CachePath::Extend,
                CachePath::Extend,
                CachePath::Extend,
                CachePath::Extend,
            ]
        );
    }

    #[test]
    fn a_zero_threshold_reproduces_the_unconditional_longest_prefix_reuse() {
        let mut cache = PromptCache::new();
        cache.store(
            state_with_ids(&conversation(&GEMMA_HEADER, 1000, 1000)),
            &enabled_config(),
        );

        let (taken, report) = cache.take_best(
            &conversation(&GEMMA_HEADER, 7000, 200),
            &base_key(),
            &shared_widths(),
            ANY_OVERLAP,
        );

        assert_eq!(report.path, CachePath::Rewind);
        assert_eq!(taken.expect("rewound").state.cached_len, 5);
    }

    #[test]
    fn the_most_similar_eligible_entry_serves_the_request() {
        let mut cache = PromptCache::new();
        cache.store(
            state_with_ids(&conversation(&GEMMA_HEADER, 1000, 60)),
            &enabled_config(),
        );
        let mut near = conversation(&GEMMA_HEADER, 2000, 20);
        near.extend(conversation(&[], 9000, 40));
        cache.store(state_with_ids(&near), &enabled_config());
        let prompt = conversation(&near[..45], 8000, 5);

        let (taken, report) =
            cache.take_best(&prompt, &base_key(), &shared_widths(), LLAMA_DEFAULT_MILLI);

        assert_eq!(report.lcp, 45);
        assert_eq!(
            taken.expect("the near entry").state.ids,
            near[..45].to_vec()
        );
    }

    /// A request and a prewarm each take their entry out of the cache for the
    /// whole of their forward, so two parties never write the same rows: the
    /// second sees nothing until the first stores its entry back.
    #[test]
    fn an_entry_taken_by_one_party_is_not_offered_to_another_until_stored_back() {
        let mut cache = PromptCache::new();
        let prompt = conversation(&GEMMA_HEADER, 1000, 200);
        cache.store(state_with_ids(&prompt), &enabled_config());
        let next_turn = conversation(&prompt, 3000, 20);

        let (request_entry, request_report) = cache.take_best(
            &next_turn,
            &base_key(),
            &shared_widths(),
            LLAMA_DEFAULT_MILLI,
        );
        let (prewarm_entry, prewarm_report) = cache.take_for_prewarm(
            &next_turn,
            &base_key(),
            &shared_widths(),
            LLAMA_DEFAULT_MILLI,
        );
        cache.store(
            request_entry.expect("the request held it"),
            &enabled_config(),
        );
        let (after_store, after_report) = cache.take_for_prewarm(
            &next_turn,
            &base_key(),
            &shared_widths(),
            LLAMA_DEFAULT_MILLI,
        );

        assert_eq!(request_report.path, CachePath::Extend);
        assert!(prewarm_entry.is_none());
        assert_eq!(prewarm_report.miss, Some(MissReason::Empty));
        assert!(after_store.is_some());
        assert_eq!(after_report.path, CachePath::Extend);
    }

    /// Over 10,000 generated caches and prompts the block index nominates
    /// the same entry, at the same prefix length, as the scan it replaced. A
    /// four-token vocabulary and four-token blocks make most cases share
    /// several whole blocks and diverge inside one, which is where an index
    /// that drops an entry between two levels would disagree.
    #[test]
    fn the_block_index_picks_the_entry_and_prefix_the_old_scan_picked_over_10000_cases() {
        const CASES: usize = 10_000;
        let mut runner = TestRunner::new(Config {
            cases: CASES as u32,
            failure_persistence: None,
            ..Config::default()
        });
        let executed = Cell::new(0_usize);
        let tokens = |shortest: usize, longest: usize| vec(0_u32..4, shortest..longest);

        runner
            .run(
                &(
                    vec(tokens(0, 40), 0..7),
                    tokens(0, 12),
                    tokens(1, 40),
                    0_u32..400,
                ),
                |(entries, shared_head, prompt_tail, min_similarity_milli)| {
                    let config = indexed_config(4);
                    let mut cache = PromptCache::new();
                    let stored: Vec<Vec<u32>> = entries
                        .iter()
                        .map(|tail| {
                            shared_head
                                .iter()
                                .chain(tail)
                                .copied()
                                .collect::<Vec<u32>>()
                        })
                        .filter(|ids| !ids.is_empty())
                        .collect();
                    stored.iter().for_each(|ids| {
                        cache.store(state_with_ids(ids), &config);
                    });
                    let prompt: Vec<u32> =
                        shared_head.iter().chain(&prompt_tail).copied().collect();
                    let expected = scan_reference(&stored, &prompt, min_similarity_milli)
                        .map(|(position, lcp)| (position, lcp.min(prompt.len() - 1)))
                        .filter(|&(_, resume)| resume > 0);

                    let (taken, report) = cache.take_best(
                        &prompt,
                        &base_key(),
                        &shared_widths(),
                        min_similarity_milli,
                    );

                    match expected {
                        Some((position, resume)) => {
                            let taken = taken.expect("the scan found a reusable entry");
                            assert_eq!(taken.state.ids, stored[position][..resume].to_vec());
                            assert_eq!(report.lcp, resume);
                        }
                        None => assert!(taken.is_none(), "{report:?}"),
                    }
                    executed.set(executed.get() + 1);
                    Ok(())
                },
            )
            .expect("the index must agree with the scan on every case");

        assert_eq!(executed.get(), CASES);
    }

    fn store_in_both(
        cache: &mut PromptCache,
        model: &mut BTreeMap<u64, Vec<u32>>,
        next_stamp: &mut u64,
        entry: CacheEntry,
        config: &PromptCacheConfig,
    ) {
        let ids = entry.state.ids.clone();
        if cache.store(entry, config).is_some() {
            model.insert(*next_stamp, ids);
            *next_stamp += 1;
            while model.len() > config.max_entries as usize {
                model.pop_first();
            }
        }
    }

    /// Stores, evictions, takes and store-backs in one long random run
    /// leave the trie answering what the scan over the entries the cache holds
    /// answers, holding one trie entry per cache entry, and an emptied cache
    /// holds no node.
    #[test]
    fn ten_thousand_stores_evictions_and_takes_keep_the_index_equal_to_the_scan() {
        const OPERATIONS: usize = 10_000;
        let config = PromptCacheConfig {
            max_entries: 5,
            ..indexed_config(4)
        };
        let mut rng = fastrand::Rng::with_seed(29);
        let mut cache = PromptCache::new();
        let mut model: BTreeMap<u64, Vec<u32>> = BTreeMap::new();
        let mut next_stamp = 0_u64;
        let (mut takes, mut hits) = (0_usize, 0_usize);
        let tokens = |rng: &mut fastrand::Rng| -> Vec<u32> {
            (0..rng.usize(1..40)).map(|_| rng.u32(0..3)).collect()
        };

        for _ in 0..OPERATIONS {
            if rng.bool() {
                let entry = state_with_ids(&tokens(&mut rng));
                store_in_both(&mut cache, &mut model, &mut next_stamp, entry, &config);
            } else {
                let prompt = tokens(&mut rng);
                let floor = rng.u32(0..400);
                let stamps: Vec<u64> = model.keys().copied().collect();
                let held: Vec<Vec<u32>> = model.values().cloned().collect();
                let expected = scan_reference(&held, &prompt, floor)
                    .map(|(position, lcp)| (position, lcp.min(prompt.len() - 1)))
                    .filter(|&(_, resume)| resume > 0);

                let (taken, report) =
                    cache.take_best(&prompt, &base_key(), &shared_widths(), floor);

                takes += 1;
                match expected {
                    Some((position, resume)) => {
                        let entry = taken.expect("the scan found a reusable entry");
                        assert_eq!(entry.state.ids, held[position][..resume].to_vec());
                        assert_eq!(report.lcp, resume);
                        model.remove(&stamps[position]);
                        hits += 1;
                        store_in_both(&mut cache, &mut model, &mut next_stamp, entry, &config);
                    }
                    None => assert!(taken.is_none(), "{report:?}"),
                }
            }
            assert_eq!(cache.entries.len(), model.len());
            assert_eq!(cache.index.link_count(), model.len());
        }
        cache.clear();

        assert!(takes > 4_000 && hits > 1_000, "takes={takes} hits={hits}");
        assert_eq!(cache.index.node_count(), 0);
        assert_eq!(cache.index.link_count(), 0);
    }

    /// The false-positive rate of the default filter against blocks no entry
    /// holds, and that it never misses a block it was given.
    #[test]
    fn the_default_bloom_filter_has_no_false_negatives_and_a_low_false_positive_rate() {
        let standard = PromptCacheConfig::standard();
        let mut rng = fastrand::Rng::with_seed(7);
        let block = standard.block_tokens as usize;
        let held: Vec<u32> = (0..128 * block).map(|_| rng.u32(0..262_144)).collect();
        let absent: Vec<u32> = (0..10_000 * block).map(|_| rng.u32(0..262_144)).collect();
        let bloom = BlockFilter::of(
            &held,
            block,
            standard.bloom_bits_per_entry,
            standard.bloom_hashes,
        );

        let missed = content_hashes(&held, block)
            .iter()
            .filter(|hash| !bloom.maybe_contains(**hash))
            .count();
        let false_positives = content_hashes(&absent, block)
            .iter()
            .filter(|hash| bloom.maybe_contains(**hash))
            .count();

        println!(
            "BLOOM held_blocks=128 absent_blocks=10000 false_positives={false_positives} bits={} hashes={}",
            standard.bloom_bits_per_entry, standard.bloom_hashes
        );
        assert_eq!(missed, 0);
        assert!(
            false_positives < 100,
            "{false_positives} of 10000 absent blocks matched"
        );
    }

    #[test]
    fn the_bloom_candidates_name_the_prompt_blocks_an_earlier_entry_holds_after_its_prefix_diverged()
     {
        let mut cache = PromptCache::new();
        let config = indexed_config(4);
        let history: Vec<u32> = (100..140).collect();
        cache.store(state_with_ids(&history), &config);
        let squashed: Vec<u32> = [1, 2, 3, 4]
            .iter()
            .chain(&history[8..24])
            .chain(&[7, 7, 7, 7])
            .copied()
            .collect();

        let candidates = cache.bloom_candidates(&squashed, &base_key(), 4);

        assert_eq!(candidates.entries, 1);
        let blocks: Vec<usize> = candidates.blocks.iter().map(|(_, block)| *block).collect();
        assert_eq!(blocks, [1, 2, 3, 4]);
        assert_eq!(
            cache.visit_candidates(&squashed, &base_key(), 5, |_, _| {}),
            (1, 3)
        );
        assert_eq!(
            cache.visit_candidates(&squashed, &base_key(), usize::MAX, |_, _| {}),
            (0, 0)
        );
    }

    fn float_other_than(format: &NumericFormat) -> NumericFormat {
        if *format == NumericFormat::Float16 { NumericFormat::Float32 } else { NumericFormat::Float16 }
    }

    fn key_under(
        config: &ServingConfig,
        rope: RopeScaling,
        slack: usize,
        offset: usize,
    ) -> CacheKey {
        CacheKey::of(config, false, rope, slack, offset)
    }

    #[test]
    fn prefill_width_change_preserves_the_original_prefix_for_reuse() {
        temp_env::with_vars_unset(["PROXIMA_PREFILL_SEQUENTIAL"], || {
            let key = |prefill_chunk_positions| {
                let config = ServingConfig {
                    prefill_one_evaluation: true,
                    prefill_chunk_positions,
                    ..ServingConfig::default()
                };
                key_under(&config, RopeScaling::None, 0, 0)
            };
            let ids = [2, 105, 2364, 107, 9259];
            let mut cache = PromptCache::new();
            let mut entry = state_with_ids(&ids[..4]);
            entry.key = key(22);
            cache.store(entry, &enabled_config());
            let mut take = |width| cache.take_best(&ids, &key(width), &shared_widths(), ANY_OVERLAP);
            let (wrong, report) = take(16);
            assert!(wrong.is_none());
            assert_eq!(report.miss, Some(MissReason::ConfigMismatch));
            assert!(take(22).0.is_some());
        });
    }

    /// Two requests that differ in one input the rows depend on never share an
    /// entry: the entry stored under the base key is not offered to the
    /// request, which reports `ConfigMismatch` and leaves the entry in place.
    #[proxima::test]
    #[case::rope_linear_scaling(|config| ServingConfig { rope_scaling: Some(RopeScaling::Linear { factor: 2.0 }), ..config })]
    #[case::numeric_policy_bit_exact(|config| ServingConfig { numeric_policy: NumericPolicy::bit_exact(), ..config })]
    #[case::numeric_policy_fast(|config| ServingConfig { numeric_policy: NumericPolicy::fast(), ..config })]
    #[case::exact_activations(|config| ServingConfig { exact_activations: !config.exact_activations, ..config })]
    #[case::cached_attention_fusion(|config| ServingConfig { cached_attention_fusion: !config.cached_attention_fusion, ..config })]
    #[case::gated_delta_net_fusion(|config| ServingConfig { gated_delta_net_fusion: !config.gated_delta_net_fusion, ..config })]
    #[case::moe_topk_fusion(|config| ServingConfig { moe_topk_fusion: !config.moe_topk_fusion, ..config })]
    #[case::gdn_prefill_backend(|config| ServingConfig { gdn_prefill_backend: GdnPrefillBackend::Mlx, ..config })]
    #[case::moe_pre_gather(|config| ServingConfig { moe_pre_gather: !config.moe_pre_gather, ..config })]
    #[case::moe_monolithic_all_low(|config| ServingConfig { moe_monolithic_all_low: !config.moe_monolithic_all_low, ..config })]
    #[case::moe_monolithic_high_mmap(|config| ServingConfig { moe_monolithic_high_mmap: !config.moe_monolithic_high_mmap, ..config })]
    #[case::moe_layer_window(|config| ServingConfig { moe_layer_window: config.moe_layer_window + 1, ..config })]
    #[case::qwen35moe_residency_budget(|config| ServingConfig { moe_residency_budget_bytes: config.moe_residency_budget_bytes + (1 << 30), ..config })]
    #[case::kv_cache_other_float_pair(|config| {
        let other = float_other_than(&config.kv_cache_key_quant);
        ServingConfig { kv_cache_key_quant: other, kv_cache_value_quant: other, ..config }
    })]
    #[case::kv_cache_bf16_pair(|config| ServingConfig { kv_cache_key_quant: NumericFormat::BFloat16, kv_cache_value_quant: NumericFormat::BFloat16, ..config })]
    #[case::kv_cache_q8_0_pair(|config| ServingConfig { kv_cache_key_quant: NumericFormat::Q8_0, kv_cache_value_quant: NumericFormat::Q8_0, ..config })]
    #[case::kv_cache_q4_0_key_beside_f16_value(|config| ServingConfig { kv_cache_key_quant: NumericFormat::Q4_0, kv_cache_value_quant: NumericFormat::Float16, ..config })]
    #[case::kv_cache_value_format_alone(|config| {
        let other = float_other_than(&config.kv_cache_value_quant);
        ServingConfig { kv_cache_value_quant: other, ..config }
    })]
    async fn a_request_differing_in_a_row_affecting_config_field_misses(
        #[case] change: fn(ServingConfig<'static>) -> ServingConfig<'static>,
    ) {
        let base_config = ServingConfig::default();
        let changed_config = change(base_config);
        let mut cache = PromptCache::new();
        cache.store(state_with_ids(&[2, 105, 2364, 107]), &enabled_config());

        let (taken, report) = cache.take_best(
            &[2, 105, 2364, 107, 9259],
            &key_under(
                &changed_config,
                changed_config.rope_scaling.unwrap_or(RopeScaling::None),
                0,
                0,
            ),
            &shared_widths(),
            ANY_OVERLAP,
        );

        assert!(
            taken.is_none(),
            "an entry built under other settings was offered"
        );
        assert_eq!(report.miss, Some(MissReason::ConfigMismatch));
        assert!(
            cache.stored_bytes() > 0,
            "the mismatched entry must stay for its own config"
        );
    }

    #[proxima::test]
    #[case::cpu_versus_metal_route(true, RopeScaling::None, 0, 0)]
    #[case::rope_yarn_scaling(false, RopeScaling::yarn(4.0, 32_768), 0, 0)]
    #[case::speculative_ring_slack(false, RopeScaling::None, 8, 0)]
    #[case::ring_write_offset(false, RopeScaling::None, 0, 3)]
    async fn a_request_differing_in_a_derived_input_misses(
        #[case] uses_gpu: bool,
        #[case] rope: RopeScaling,
        #[case] slack: usize,
        #[case] offset: usize,
    ) {
        let config = ServingConfig::default();
        let mut cache = PromptCache::new();
        cache.store(state_with_ids(&[2, 105, 2364, 107]), &enabled_config());

        let (taken, report) = cache.take_best(
            &[2, 105, 2364, 107, 9259],
            &CacheKey::of(&config, uses_gpu, rope, slack, offset),
            &shared_widths(),
            ANY_OVERLAP,
        );

        assert!(taken.is_none());
        assert_eq!(report.miss, Some(MissReason::ConfigMismatch));
    }

    /// Fields the rows do not depend on: sampling, chunk widths, the memory
    /// gates, scheduling. A request differing only in these reuses the entry.
    #[proxima::test]
    #[case::sampling_temperature_and_seed(|config| ServingConfig { temperature: 0.8, seed: 7, ..config })]
    #[case::ubatch_and_batch_widths(|config| ServingConfig { ubatch_size: 8, batch_size: 64, ..config })]
    #[case::kv_bucket_tokens(|config| ServingConfig { kv_bucket_tokens: 64, ..config })]
    #[case::command_buffer_chunks(|config| ServingConfig { command_buffer_chunks: 4, ..config })]
    #[case::resident_prefill_plan_bytes(|config| ServingConfig { resident_prefill_plan_bytes: 0, ..config })]
    #[case::resident_kv_bytes(|config| ServingConfig { resident_kv_bytes: 0, ..config })]
    #[case::context_length_resolution(|config| ServingConfig { context_length: ContextLength::Within(4096), ..config })]
    #[case::prompt_cache_policy(|config| ServingConfig { prompt_cache: PromptCacheConfig { max_entries: 9, ..config.prompt_cache }, ..config })]
    async fn a_request_differing_only_in_a_row_independent_field_shares_the_entry(
        #[case] change: fn(ServingConfig<'static>) -> ServingConfig<'static>,
    ) {
        let base_config = ServingConfig::default();
        let changed_config = change(base_config);
        let mut cache = PromptCache::new();
        cache.store(state_with_ids(&[2, 105, 2364, 107]), &enabled_config());

        let (taken, report) = cache.take_best(
            &[2, 105, 2364, 107, 9259],
            &key_under(&changed_config, RopeScaling::None, 0, 0),
            &shared_widths(),
            ANY_OVERLAP,
        );

        assert!(
            taken.is_some(),
            "a row-independent setting must not evict reuse"
        );
        assert_eq!(report.path, CachePath::Extend);
    }

    #[test]
    fn entries_under_two_configs_coexist_and_each_serves_its_own() {
        let linear = ServingConfig {
            rope_scaling: Some(RopeScaling::Linear { factor: 2.0 }),
            ..ServingConfig::default()
        };
        let linear_key = key_under(&linear, RopeScaling::Linear { factor: 2.0 }, 0, 0);
        let mut cache = PromptCache::new();
        cache.store(state_with_ids(&[2, 105, 2364, 107]), &enabled_config());
        let mut linear_entry = state_with_ids(&[2, 105, 2364, 107]);
        linear_entry.key = linear_key;
        cache.store(linear_entry, &enabled_config());
        let prompt = [2, 105, 2364, 107, 9259];

        let (base_taken, base_report) =
            cache.take_best(&prompt, &base_key(), &shared_widths(), ANY_OVERLAP);
        let (linear_taken, linear_report) =
            cache.take_best(&prompt, &linear_key, &shared_widths(), ANY_OVERLAP);

        assert_eq!(base_taken.expect("base entry").key, base_key());
        assert_eq!(linear_taken.expect("linear entry").key, linear_key);
        assert_eq!(
            (base_report.path, linear_report.path),
            (CachePath::Extend, CachePath::Extend)
        );
    }

    #[test]
    fn an_empty_cache_reports_empty_not_config_mismatch() {
        let mut cache = PromptCache::new();

        let (_, report) = cache.take_best(&[2, 105], &base_key(), &shared_widths(), ANY_OVERLAP);

        assert_eq!(report.miss, Some(MissReason::Empty));
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    fn a_request_under_another_metal_math_mode_misses() {
        let safe = ServingConfig {
            math_mode: omega::MathMode::Safe,
            ..ServingConfig::default()
        };
        let relaxed = ServingConfig {
            math_mode: omega::MathMode::Relaxed,
            ..ServingConfig::default()
        };
        let mut cache = PromptCache::new();
        let mut entry = state_with_ids(&[2, 105, 2364, 107]);
        entry.key = key_under(&safe, RopeScaling::None, 0, 0);
        cache.store(entry, &enabled_config());

        let (taken, report) = cache.take_best(
            &[2, 105, 2364, 107, 9259],
            &key_under(&relaxed, RopeScaling::None, 0, 0),
            &shared_widths(),
            ANY_OVERLAP,
        );

        assert!(taken.is_none());
        assert_eq!(report.miss, Some(MissReason::ConfigMismatch));
    }

    #[test]
    fn lookup_fanout_publishes_once_with_or_without_diagnostics() {
        for counts in [None, Some((1, 3))] {
            let report = tier_hit_report();
            let mut received = None;
            publish_lookup(
                &report,
                |value| {
                    assert!(received.replace(*value).is_none());
                },
                counts,
            );
            assert_eq!(received, Some(report));
        }
    }

    fn tier_hit_report() -> CacheReport {
        CacheReport {
            path: CachePath::Extend,
            miss: None,
            reused_tokens: 4,
            ..CacheReport::miss(5, MissReason::Empty)
        }
    }

    #[test]
    fn tier_label_names_the_tier_for_a_restored_hit() {
        let relabeled = relabel_after_tier(tier_hit_report(), &Ok(true));

        assert_eq!(relabeled.path, CachePath::Tier);
        assert_eq!(relabeled.reused_tokens, 4);
        assert_eq!(CachePath::Tier.as_str(), "tier");
    }

    #[test]
    fn tier_label_leaves_other_outcomes_alone() {
        let hit = tier_hit_report();
        let miss = CacheReport::miss(5, MissReason::Empty);
        let failure = InteropError::UnsupportedServingConfig("x".into());

        assert_eq!(relabel_after_tier(hit, &Ok(false)), hit);
        assert_eq!(relabel_after_tier(miss, &Ok(true)), miss);
        assert_eq!(relabel_after_tier(hit, &Err(failure)), hit);
    }

    #[test]
    fn tier_failure_restore_error_names_the_miss() {
        let miss = CacheReport::miss(5, MissReason::Empty);
        let failure = InteropError::UnsupportedServingConfig("x".into());

        let named = relabel_after_tier(miss, &Err(failure));

        assert_eq!(named.miss, Some(MissReason::TierRestoreFailed));
        assert_eq!(named.path, CachePath::Miss);
        assert_eq!(
            MissReason::TierRestoreFailed.as_str(),
            "tier_restore_failed"
        );
    }

    #[test]
    fn tier_failure_restore_error_leaves_a_hit_alone() {
        let hit = tier_hit_report();
        let failure = InteropError::UnsupportedServingConfig("x".into());

        assert_eq!(relabel_after_tier(hit, &Err(failure)), hit);
    }
}
