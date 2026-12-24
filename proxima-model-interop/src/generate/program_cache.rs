//! Programs a request derives from the model's own and would otherwise rebuild each time.
//!
//! The greedy argmax program ([`with_greedy_argmax`]) and the direct KV rows program
//! ([`with_direct_kv_rows`]) are each a function of the program they extend, the roots and
//! the vocabulary, never of the prompt. Rebuilding one is a `to_vec` over every op, a shape
//! inference and a SipHash of the result (measured 4.54 ms for the greedy program at the
//! start of a resident repeat request). [`ProgramCache`] keeps them between requests.
//!
//! Home: [`ResidentPlans`](super::resident_plans::ResidentPlans), the same store that keeps
//! the decode plans and the kv buffers. `BackendRuntime` takes the cache when it resumes the
//! context and puts it back when it parks, so the model's serving gate (one request at a
//! time) is the only exclusion needed and no lock is added.
//!
//! A hit needs every input the constructor read to be equal ([`GreedyKey`], and for the
//! direct rows the source hash, the source roots and the two cache formats). A miss rebuilds
//! and replaces; an entry is never reused under a different key.

use super::device_kv::{DirectKvRows, with_direct_kv_rows};
use super::greedy_device::with_greedy_argmax;
use super::*;
use proxima_tensor::bind::shapes_at;
use proxima_tensor::shape::Shapes;

/// Greedy programs kept: the decode program and the prefill-cut program are the two a
/// request's greedy step alternates between, so one entry each is all a request can reuse.
const GREEDY_PROGRAMS_KEPT: usize = 2;
/// Direct rows programs kept at rest: a model has a decode, a verify and a prefill-cut
/// program; past this the map holds hoisted per-step variants and is dropped, not grown.
const DIRECT_KV_PROGRAMS_KEPT: usize = 8;

/// Everything [`with_greedy_argmax`] and the logits buffer's size read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct GreedyKey<'a> {
    /// the program the argmax ops extend, by [`program_hash`]
    program_hash: u64,
    logits_root: NodeId,
    vocab: u32,
    suppressed_ids: alloc::borrow::Cow<'a, [u32]>,
    /// whether the extended program is the prefill cut, which the loop alternates with decode
    from_prefill_cut: bool,
    rows: usize,
}

impl<'a> GreedyKey<'a> {
    pub(super) fn new(
        program_hash: u64,
        logits_root: NodeId,
        vocab: u32,
        suppressed_ids: &'a [u32],
        from_prefill_cut: bool,
    ) -> Self {
        Self {
            program_hash,
            logits_root,
            vocab,
            suppressed_ids: alloc::borrow::Cow::Borrowed(suppressed_ids),
            from_prefill_cut,
            rows: 1,
        }
    }

    pub(super) fn with_rows(mut self, rows: usize) -> Self {
        self.rows = rows;
        self
    }

    pub(super) fn matches_graph(&self, hash: u64, root: NodeId, cut: bool, rows: usize) -> bool {
        self.program_hash == hash
            && self.logits_root == root
            && self.from_prefill_cut == cut
            && self.rows == rows
    }
}

/// A greedy program with the placed logits row its device step writes.
pub(super) struct GreedyProgram {
    key: GreedyKey<'static>,
    pub(super) program: Vec<Op>,
    pub(super) token: NodeId,
    pub(super) finite: NodeId,
    /// owned by the entry, so the row lives exactly as long as the program that writes it and
    /// is freed when the entry is evicted or the serving context clears its plans
    pub(super) logits: PlacedBuffer,
    pub(super) hash: u64,
}

impl GreedyProgram {
    pub(super) fn key(&self) -> &GreedyKey<'_> {
        &self.key
    }

    fn logits_bytes(&self) -> usize {
        self.key.rows * self.key.vocab as usize * core::mem::size_of::<HostElement>()
    }

    /// `None` when the program does not accept the argmax ops.
    fn build(
        key: GreedyKey<'_>,
        program: &[Op],
        shapes: &Shapes,
    ) -> Result<Option<Self>, InteropError> {
        if shapes
            .extents()
            .get(key.logits_root.0 as usize)
            .and_then(|s| s.first())
            .copied()
            != Some(key.rows as u64)
        {
            return Ok(None);
        }
        let Some((extended, token, finite)) = with_greedy_argmax(
            program,
            key.logits_root,
            key.vocab,
            shapes,
            &key.suppressed_ids,
        ) else {
            return Ok(None);
        };
        let Some(bytes) = key
            .rows
            .checked_mul(key.vocab as usize)
            .and_then(|n| n.checked_mul(core::mem::size_of::<HostElement>()))
        else {
            return Ok(None);
        };
        let logits = allocate_placed_buffer(bytes)?;
        let hash = program_hash(&extended);
        Ok(Some(Self {
            // Only a successfully built program outlives the request.
            key: GreedyKey {
                program_hash: key.program_hash,
                logits_root: key.logits_root,
                vocab: key.vocab,
                suppressed_ids: alloc::borrow::Cow::Owned(key.suppressed_ids.into_owned()),
                from_prefill_cut: key.from_prefill_cut,
                rows: key.rows,
            },
            program: extended,
            token,
            finite,
            logits,
            hash,
        }))
    }
}

struct DirectKvEntry {
    /// the layer roots the rows were built from: part of the key beside the source hash
    source_roots: Vec<LayerCacheRoots>,
    built: Option<(u64, DirectKvRows)>,
}

/// [`with_direct_kv_rows`] results by source program hash, valid for one pair of cache formats.
pub(super) struct DirectKvPrograms {
    formats: (NumericFormat, NumericFormat),
    entries: BTreeMap<u64, DirectKvEntry>,
    #[cfg(test)]
    builds: usize,
}

impl DirectKvPrograms {
    fn new(formats: (NumericFormat, NumericFormat), #[cfg(test)] builds: usize) -> Self {
        Self {
            formats,
            entries: BTreeMap::new(),
            #[cfg(test)]
            builds,
        }
    }

    /// The rewritten program and its hash for `source`, built on first use and again whenever
    /// the roots differ from the ones the held entry was built from; `None` when neither
    /// plane's format takes a device row store.
    pub(super) fn rows_for(
        &mut self,
        source: &[Op],
        source_hash: u64,
        source_roots: &[LayerCacheRoots],
    ) -> Result<Option<(u64, &DirectKvRows)>, InteropError> {
        let fresh = self
            .entries
            .get(&source_hash)
            .is_some_and(|held| held.source_roots == source_roots);
        if !fresh {
            let built =
                with_direct_kv_rows(source, source_roots, (&self.formats.0, &self.formats.1))?
                    .map(|rows| (program_hash(&rows.program), rows));
            #[cfg(test)]
            {
                self.builds += 1;
            }
            self.entries.insert(
                source_hash,
                DirectKvEntry {
                    source_roots: source_roots.to_vec(),
                    built,
                },
            );
        }
        Ok(self
            .entries
            .get(&source_hash)
            .and_then(|held| held.built.as_ref())
            .map(|(hash, rows)| (*hash, rows)))
    }
}

/// Entry, op and logits-byte counts of what a [`ProgramCache`] holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ProgramFootprint {
    pub(super) greedy_entries: usize,
    pub(super) greedy_ops: usize,
    pub(super) greedy_logits_bytes: usize,
    pub(super) direct_kv_entries: usize,
    pub(super) direct_kv_ops: usize,
}

/// The programs one model keeps between requests.
#[derive(Default)]
pub(super) struct ProgramCache {
    greedy: [Option<GreedyProgram>; GREEDY_PROGRAMS_KEPT],
    direct_kv: Option<DirectKvPrograms>,
    #[cfg(test)]
    greedy_builds: usize,
}

impl ProgramCache {
    pub(super) fn is_empty(&self) -> bool {
        self.greedy.iter().all(Option::is_none)
            && self
                .direct_kv
                .as_ref()
                .is_none_or(|held| held.entries.is_empty())
    }

    /// The greedy program for `key`: a held one when its key is equal, else built from
    /// `program`. `None` when the program declines the argmax ops. `symbols` are the step's
    /// bound values: a miss enters the shape stage once (`shapes_at`), a hit reads nothing,
    /// because the appended ops are shaped by `[rows, vocab]` with `rows` symbolic.
    pub(super) fn greedy_for(
        &mut self,
        key: GreedyKey<'_>,
        program: &[Op],
        symbols: &[u64],
    ) -> Result<Option<GreedyProgram>, InteropError> {
        for slot in &mut self.greedy {
            if slot.as_ref().is_some_and(|held| held.key == key) {
                return Ok(slot.take());
            }
        }
        #[cfg(test)]
        {
            self.greedy_builds += 1;
        }
        let shapes = shapes_at(program, symbols, None)?;
        GreedyProgram::build(key, program, &shapes)
    }

    /// Keeps `program` for the next request, replacing an entry with its key and evicting the
    /// oldest past [`GREEDY_PROGRAMS_KEPT`].
    pub(super) fn keep_greedy(&mut self, program: GreedyProgram) {
        // Newest first. A checked-out entry leaves a hole, so prefer
        // replacement by key, then a vacant slot, then the oldest entry.
        let end = self
            .greedy
            .iter()
            .position(|slot| slot.as_ref().is_some_and(|held| held.key == program.key))
            .or_else(|| self.greedy.iter().position(Option::is_none))
            .unwrap_or(GREEDY_PROGRAMS_KEPT - 1);
        self.greedy[..=end].rotate_right(1);
        self.greedy[0] = Some(program);
    }

    /// The held direct rows when they were built for `formats`; otherwise an empty set, which
    /// replaces them.
    pub(super) fn take_direct_kv(
        &mut self,
        formats: (NumericFormat, NumericFormat),
    ) -> DirectKvPrograms {
        match self.direct_kv.take() {
            Some(held) if held.formats == formats => held,
            #[cfg(test)]
            Some(held) => DirectKvPrograms::new(formats, held.builds),
            #[cfg(test)]
            None => DirectKvPrograms::new(formats, 0),
            #[cfg(not(test))]
            _ => DirectKvPrograms::new(formats),
        }
    }

    pub(super) fn keep_direct_kv(&mut self, held: DirectKvPrograms) {
        if held.entries.len() <= DIRECT_KV_PROGRAMS_KEPT {
            self.direct_kv = Some(held);
        }
        let footprint = self.footprint();
        debug!(
            greedy_entries = footprint.greedy_entries as u64,
            greedy_ops = footprint.greedy_ops as u64,
            greedy_logits_bytes = footprint.greedy_logits_bytes as u64,
            direct_kv_entries = footprint.direct_kv_entries as u64,
            direct_kv_ops = footprint.direct_kv_ops as u64,
            "program_cache_held"
        );
    }

    /// What the cache holds right now, for the `program_cache_held` event and the tests that
    /// bound it.
    pub(super) fn footprint(&self) -> ProgramFootprint {
        let direct = self.direct_kv.iter().flat_map(|held| held.entries.values());
        let mut greedy_entries = 0;
        let mut greedy_ops = 0;
        let mut greedy_logits_bytes = 0;
        for held in self.greedy.iter().flatten() {
            greedy_entries += 1;
            greedy_ops += held.program.len();
            greedy_logits_bytes += held.logits_bytes();
        }
        let mut direct_kv_entries = 0;
        let mut direct_kv_ops = 0;
        for (_, rows) in direct.filter_map(|entry| entry.built.as_ref()) {
            direct_kv_entries += 1;
            direct_kv_ops += rows.program.len();
        }
        ProgramFootprint {
            greedy_entries,
            greedy_ops,
            greedy_logits_bytes,
            direct_kv_entries,
            direct_kv_ops,
        }
    }

    #[cfg(test)]
    pub(super) fn greedy_builds(&self) -> usize {
        self.greedy_builds
    }

    #[cfg(test)]
    pub(super) fn direct_kv_builds(&self) -> usize {
        self.direct_kv.as_ref().map_or(0, |held| held.builds)
    }
}

#[test]
fn greedy_slots_reuse_borrowed_keys_and_evict_the_oldest() -> Result<(), InteropError> {
    let mut cache = ProgramCache::default();
    let key = |hash| GreedyKey::new(hash, NodeId(0), 4, &[1], false);
    let program = |hash| -> Result<_, InteropError> {
        Ok(GreedyProgram {
            key: key(hash),
            program: Vec::new(),
            token: NodeId(1),
            finite: NodeId(2),
            logits: allocate_placed_buffer(4 * size_of::<HostElement>())?,
            hash,
        })
    };
    cache.keep_greedy(program(1)?);
    cache.keep_greedy(program(2)?);
    let ids = [1];
    let lookup = GreedyKey::new(1, NodeId(0), 4, &ids, false);
    assert_eq!(lookup.suppressed_ids.as_ptr(), ids.as_ptr());
    let hit = cache.greedy_for(lookup, &[], &[])?.expect("cached program");
    assert_eq!(cache.greedy_builds(), 0);
    cache.keep_greedy(hit);
    cache.keep_greedy(program(3)?);
    cache.keep_greedy(program(3)?);
    assert_eq!(cache.footprint().greedy_entries, GREEDY_PROGRAMS_KEPT);
    assert!(cache.greedy_for(key(1), &[], &[])?.is_some());
    assert!(cache.greedy_for(key(3), &[], &[])?.is_some());
    assert!(cache.is_empty());
    Ok(())
}
