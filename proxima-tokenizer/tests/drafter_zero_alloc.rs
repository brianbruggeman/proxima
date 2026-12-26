//! `speculative-decode-llama-parity/SPEC.md`: a drafter's
//! `draft()` call allocates nothing once constructed. [`proxima_test`]'s
//! [`CountingAllocator`] is the workspace's own shared zero-allocation proof
//! gate (`proxima-test/src/alloc_count.rs`) -- reused here rather than
//! re-minting a per-crate counting allocator, per guiding principle 1.
//!
//! One case per n-gram TYPE, per `TASKS.md` slice 21's own note: ngram-simple,
//! ngram-map key-only, ngram-map four-value, ngram-mod, and ngram-cache each
//! land their own test here (five in total) -- `key_only`/`key4v` are the
//! SAME `ngram_map_draft` function ([`ngram_map`]'s own module doc), but
//! they walk different branches (`draft_key_only` vs `draft_k4v`) with
//! independent allocation profiles worth proving separately, matching
//! `README.md`'s own "ngram-map key_only vs k4v divergence" framing of the
//! two as distinct configurations of one port. The `Drafter` enum dispatch
//! itself joins once it exists.
//!
//! `drafter_zero_alloc_ngram_cache` measures the PER-STEP path a real
//! decode loop drives: [`NgramCacheState`], presized via
//! [`NgramCacheState::new`]'s own `max_context_len` bound (`ngram_cache`'s
//! own module doc, "Zero allocation" section), so
//! [`ngram_cache_state_draft`]'s own internal `ngram_cache_update_delta`
//! call -- the maintenance step every earlier version of this test skipped
//! by measuring only a cache built once outside the window -- is now inside
//! the measured 100 000-call loop alongside the draft itself.
//!
//! `#[global_allocator]` is process-wide, so it lives once, at the top of
//! this binary -- `cargo nextest` gives every `tests/*.rs` target its own
//! process, so this counter is never shared with the crate's own
//! `#[cfg(test)]` unit tests.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use proxima_test::alloc_count::{CountingAllocator, allocations};
use proxima_tokenizer::draft::{
    LLAMA_NGRAM_MAX, NgramCacheState, NgramMapConfig, NgramModConfig, NgramSimpleConfig,
    ngram_cache_state_draft, ngram_map_accept, ngram_map_begin, ngram_map_draft, ngram_mod_accept,
    ngram_mod_begin, ngram_mod_draft, ngram_simple_draft,
};
use serde::Deserialize;

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

const ITERATIONS: usize = 100_000;

#[derive(Debug, Deserialize)]
struct StreamsFile {
    streams: Vec<Stream>,
}

#[derive(Debug, Deserialize)]
struct Stream {
    id: u32,
    tokens: Vec<u32>,
}

const STREAMS_JSON: &str = include_str!("fixtures/llama-ngram/fixtures/streams.json");

/// Stream 4 (`streams.json`): 10 502 real gemma4-tokenized ids, the longest
/// stream the fixture generator vendored -- long enough that cycling
/// `position` across it for 100 000 calls exercises many distinct history
/// windows rather than replaying one fixed slice.
fn real_stream() -> Vec<u32> {
    let streams: StreamsFile = serde_json::from_str(STREAMS_JSON).expect("streams.json parses");
    streams
        .streams
        .iter()
        .find(|stream| stream.id == 4)
        .expect("stream 4 exists in streams.json")
        .tokens
        .clone()
}

/// [`ngram_simple_draft`]: stateless, so the proof is a straight loop over
/// real positions in [`real_stream`], `out` pre-sized to `size_m` once
/// before the measured window so every call's `extend_from_slice` writes
/// into existing capacity.
#[test]
fn drafter_zero_alloc_ngram_simple() {
    let tokens = real_stream();
    let config = NgramSimpleConfig {
        size_n: 12,
        size_m: 48,
    };
    let min_len = usize::from(config.size_n) + usize::from(config.size_m) + 2;
    let span = tokens.len() - min_len - 1;

    let mut drafted: Vec<u32> = Vec::with_capacity(usize::from(config.size_m));

    // warm-up outside the measured window: first call into a freshly grown
    // process may still pay one-time allocator bookkeeping (arena carve-out)
    // that is not this function's own allocation.
    let warmup_position = min_len + 1;
    ngram_simple_draft(
        &config,
        &tokens[..warmup_position],
        tokens[warmup_position],
        &mut drafted,
    );

    let before = allocations();
    for step in 0..ITERATIONS {
        let position = min_len + 1 + (step % span);
        let sampled = tokens[position];
        ngram_simple_draft(&config, &tokens[..position], sampled, &mut drafted);
    }
    let after = allocations();

    println!("allocs = {} over {ITERATIONS} calls", after - before);
    assert_eq!(
        after, before,
        "ngram_simple_draft must not allocate on its hot path"
    );
}

/// Shared setup + measured loop for both [`drafter_zero_alloc_ngram_map_key_only`]
/// and [`drafter_zero_alloc_ngram_map_four_value`]: stateful, so construction
/// (`NgramMap::new`) and one `ngram_map_begin` call are the setup path,
/// outside the measured window -- both allocate once, per
/// `NgramMap::new`'s own doc, and that is the allocation budget each test
/// proves is paid exactly once, not per call. `key_only` selects
/// `draft_key_only` vs `draft_k4v` ([`ngram_map`]'s own module doc) --
/// distinct branches with their own allocation profile, so each gets its
/// own proof rather than one test standing in for both.
fn run_ngram_map_zero_alloc(key_only: bool) -> usize {
    let tokens = real_stream();
    let config = NgramMapConfig {
        size_key: 12,
        size_value: 48,
        key_only,
        min_hits: 1,
    };
    let min_len = 2 * usize::from(config.size_key) + usize::from(config.size_value) + 2;
    let span = tokens.len() - min_len - 1;

    let mut map = proxima_tokenizer::draft::NgramMap::new(config, tokens.len());
    let prompt_len = min_len.min(tokens.len() / 2);
    ngram_map_begin(&mut map, &tokens[..prompt_len]);

    let mut drafted: Vec<u32> = Vec::with_capacity(usize::from(config.size_value));

    let before = allocations();
    for step in 0..ITERATIONS {
        let position = min_len + 1 + (step % span);
        let sampled = tokens[position];
        ngram_map_draft(&mut map, &tokens[..position], sampled, &mut drafted);
        ngram_map_accept(&mut map, drafted.len() as u16);
    }
    let after = allocations();
    after - before
}

/// `ngram-map-k`'s own allocation profile: `draft_key_only` always drafts
/// from `values[0]` with no tally loop (`ngram_map`'s own module doc).
#[test]
fn drafter_zero_alloc_ngram_map_key_only() {
    let allocs = run_ngram_map_zero_alloc(true);
    println!("allocs = {allocs} over {ITERATIONS} calls");
    assert_eq!(
        allocs, 0,
        "ngram_map_draft/ngram_map_accept (key_only) must not allocate on their hot path"
    );
}

/// `ngram-map-k4v`'s own allocation profile: `draft_k4v` tallies up to
/// `MAX_VALUES` continuations per key and applies the dominance guard
/// (`ngram_map`'s own module doc) -- a different code path from `key_only`,
/// so it gets its own zero-alloc proof.
#[test]
fn drafter_zero_alloc_ngram_map_four_value() {
    let allocs = run_ngram_map_zero_alloc(false);
    println!("allocs = {allocs} over {ITERATIONS} calls");
    assert_eq!(
        allocs, 0,
        "ngram_map_draft/ngram_map_accept (key4v) must not allocate on their hot path"
    );
}

/// [`ngram_mod_draft`]/[`ngram_mod_begin`]/[`ngram_mod_accept`]: stateful,
/// so construction (`NgramMod::new`, which allocates the fixed
/// `TABLE_SIZE`-entry table once) and one `ngram_mod_begin` call are the
/// setup path, outside the measured window. `drafted` is pre-sized to
/// `n_match + n_max`, the scratch capacity `ngram_mod_draft`'s own doc
/// says it reuses for both the rolling lookahead window and the final
/// draft.
#[test]
fn drafter_zero_alloc_ngram_mod() {
    let tokens = real_stream();
    let config = NgramModConfig {
        n_match: 24,
        n_max: 64,
        n_min: 48,
    };
    let min_len = usize::from(config.n_match);
    let span = tokens.len() - min_len - 1;

    let mut mod_ = proxima_tokenizer::draft::NgramMod::new(config);
    let prompt_len = tokens.len() / 2;
    ngram_mod_begin(&mut mod_, &tokens[..prompt_len]);

    let mut drafted: Vec<u32> =
        Vec::with_capacity(usize::from(config.n_match) + usize::from(config.n_max));

    let before = allocations();
    for step in 0..ITERATIONS {
        let position = min_len + 1 + (step % span);
        let sampled = tokens[position];
        ngram_mod_draft(&mut mod_, &tokens[..position], sampled, &mut drafted);
        ngram_mod_accept(&mut mod_, drafted.len() as u16);
    }
    let after = allocations();

    println!("allocs = {} over {ITERATIONS} calls", after - before);
    assert_eq!(
        after, before,
        "ngram_mod_draft/ngram_mod_accept must not allocate on their hot path"
    );
}

/// [`ngram_cache_state_draft`]'s PER-STEP path: update-then-draft, exactly
/// what a real decode loop drives, not just [`ngram_cache_draft`]'s pure
/// query path against a cache built once outside the window. `history`
/// walks STRICTLY FORWARD across a real token stream cycled out to
/// `ITERATIONS` positions -- `NgramCacheState`'s own `cache_size`
/// bookkeeping requires monotonically growing history (unlike the other
/// drafters' own modulo-cycled position, which would make `cache_size`
/// overtake `history.len()` and underflow
/// [`ngram_cache_update_delta`](proxima_tokenizer::draft::ngram_cache)'s
/// internal subtraction). [`NgramCacheState::new`] presizes the context
/// cache from `tokens.len()`, the exact upper bound on tokens this state
/// will ever see across the measured window (`ngram_cache`'s own module
/// doc, "Zero allocation" section).
#[test]
fn drafter_zero_alloc_ngram_cache() {
    let source = real_stream();
    let min_len = LLAMA_NGRAM_MAX;
    let total_len = min_len + ITERATIONS + 4;
    let tokens: Vec<u32> = source.iter().copied().cycle().take(total_len).collect();

    let mut state = NgramCacheState::new(tokens.len());
    let mut drafted: Vec<u32> = Vec::with_capacity(8);

    // warm-up outside the measured window: first call into a freshly grown
    // process may still pay one-time allocator bookkeeping (arena carve-out)
    // that is not this function's own allocation.
    let warmup_position = min_len + 1;
    ngram_cache_state_draft(
        &mut state,
        &tokens[..warmup_position],
        tokens[warmup_position],
        8,
        &mut drafted,
    );

    let before = allocations();
    for step in 0..ITERATIONS {
        let position = warmup_position + 1 + step;
        let sampled = tokens[position];
        ngram_cache_state_draft(&mut state, &tokens[..position], sampled, 8, &mut drafted);
    }
    let after = allocations();

    println!("allocs = {} over {ITERATIONS} calls", after - before);
    assert_eq!(
        after, before,
        "ngram_cache_state_draft's update+draft per-step path must not allocate"
    );
}

/// Degenerate control: proves [`CountingAllocator`] is actually live and
/// wired to this binary, not silently no-op'd out -- without this, the two
/// tests above asserting `after == before` would pass identically whether
/// the allocator were counting or dead.
#[test]
fn drafter_zero_alloc_control_detects_a_deliberate_allocation() {
    let before = allocations();
    let boxed: Vec<u8> = Vec::with_capacity(1);
    let after = allocations();
    assert!(
        after > before,
        "the counting allocator must observe a deliberate Vec::with_capacity(1) allocation"
    );
    drop(boxed);
}

#[test]
fn byte_window_streams_without_allocations() {
    use proxima_primitives::{block_on, pipe::Pipe};
    use proxima_tokenizer::{
        Vocab,
        draft::byte_window::{ByteIndex, ByteWindow, CopySpan, IndexedWindow, ResolveWindow, WindowError},
    };
    let vocab = Vocab::new(
        [
            "ab",
            "c",
            "!",
            "a",
            "bc",
            "?",
            "<0xF0>",
            "<0x90>",
            "function",
            "implementation",
        ]
        .map(String::from)
        .into(),
        &[],
        None,
        None,
        None,
    )
    .unwrap();
    let find = |history: &[u32], suffix: &[u32], scratch: &mut [u8]| {
        block_on(
            ByteWindow::<8> {
                vocab: &vocab,
                history,
                suffix,
            }
            .call(scratch),
        )
    };
    let mut scratch = [0; 3];
    assert_eq!(find(&[0, 1, 2, 3], &[4], &mut scratch), Ok(Some(2)));
    assert_eq!(find(&[0, 1, 2, 3, 4, 5, 3], &[4], &mut scratch), Ok(None));
    assert_eq!(find(&[6, 7, 2, 6], &[7], &mut scratch[..2]), Ok(Some(2)));
    assert_eq!(find(&[3], &[4], &mut [0; 4]), Ok(None));
    assert_eq!(find(&[0, 1, 2], &[4], &mut scratch[..2]), Ok(Some(2)));
    assert_eq!(find(&[0, 1, 2], &[3], &mut scratch[..1]), Ok(None));
    assert_eq!(find(&[0, 1, 2], &[1], &mut []), Err(WindowError::Shape));
    assert_eq!(
        find(&[0, 1, 2], &[99], &mut scratch),
        Err(WindowError::Draft)
    );
    assert_eq!(find(&[99], &[], &mut scratch), Err(WindowError::History));
    // A candidate seven bytes from the end is admitted, eight is outside.
    assert_eq!(find(&[2, 0, 0, 0, 3], &[2], &mut scratch[..1]), Ok(Some(0)));
    assert_eq!(find(&[2, 0, 0, 0, 0], &[2], &mut scratch[..1]), Ok(None));
    assert_eq!(find(&[99, 0, 0, 0, 0], &[2], &mut scratch[..1]), Ok(None));
    let mut index = ByteIndex::<8>::default();
    let stream = [0, 1, 2, 3, 4, 5, 3, 6, 7, 0, 1, 2, 0, 3, 4, 2, 0, 1, 3, 4];
    let indexed = |index: &mut ByteIndex<8>, history: &[u32], suffix: &[u32], buf: &mut [u8]| {
        block_on(
            IndexedWindow(ByteWindow {
                vocab: &vocab,
                history,
                suffix,
            })
            .call((index, buf)),
        )
    };
    // A miss cannot become a hit by adding context. The second half of
    // scratch acts as a witness that the longer query was not constructed.
    let mut scratch_miss = [u8::MAX; 16];
    let miss = ResolveWindow(ByteWindow::<64> {
        vocab: &vocab,
        history: &[9, 9],
        suffix: &[8],
    });
    let mut postings = ByteIndex::default();
    let before = allocations();
    assert_eq!(
        block_on(miss.call((&mut postings, &mut scratch_miss, 8))),
        Ok(None)
    );
    assert_eq!(scratch_miss[8..], [u8::MAX; 8]);
    // "function" has competing successors. Its preceding context makes
    // the first occurrence unique. Tentative bytes stay out of the index.
    let history = [9, 8, 1, 8, 2, 9];
    let ambiguous = ResolveWindow(ByteWindow::<64> {
        vocab: &vocab,
        history: &history,
        suffix: &[8],
    });
    let mut postings = ByteIndex::default();
    assert_eq!(
        block_on(ambiguous.call((&mut postings, &mut scratch_miss[..8], 8))),
        Ok(None)
    );
    assert_eq!(
        block_on(ambiguous.call((&mut postings, &mut scratch_miss, 8))),
        Ok(Some(1))
    );
    assert_eq!(allocations(), before);
    let pair = CopySpan::<64, 2>(ByteWindow {
        vocab: &vocab,
        history: &history,
        suffix: &[8],
    });
    assert_eq!(
        block_on(pair.call((&mut postings, &mut scratch_miss, 8))),
        Ok(Some([1, 8]))
    );
    assert_eq!(allocations(), before);
    // The four-byte suffix "tion" collides. The full "function" selects 1.
    let short = ResolveWindow(ByteWindow::<64> {
        vocab: &vocab,
        history: &[8, 1, 9, 2],
        suffix: &[8],
    });
    let mut postings = ByteIndex::default();
    assert_eq!(
        block_on(short.call((&mut postings, &mut [0; 4], 4))),
        Ok(None)
    );
    assert_eq!(
        block_on(short.call((&mut postings, &mut [0; 8], 4))),
        Ok(Some(1))
    );
    assert_eq!(allocations(), before);
    // Cold builds and appends must agree with the exact scan even when
    // a single token spans the window or a match crosses the left edge.
    let mixed = [8, 1, 0, 9, 2, 8, 1, 0, 9, 2, 8, 1, 0, 9, 2, 8, 1, 0, 9, 2];
    let before = allocations();
    for width in 1..=16 {
        for start in 8..=mixed.len() {
            let mut cold = ByteIndex::default();
            for end in start..=mixed.len() {
                for suffix in [&[][..], &[8], &[9, 2]] {
                    let history = &mixed[..end];
                    let mut buf = [0; 16];
                    assert_eq!(
                        indexed(&mut cold, history, suffix, &mut buf[..width]),
                        find(history, suffix, &mut buf[..width])
                    );
                }
            }
        }
    }
    assert_eq!(allocations(), before);
    // Compare against the previous two independent scans on every prefix.
    for width in 1..=16 {
        let mut postings = ByteIndex::default();
        for end in 0..=mixed.len() {
            for suffix in [&[][..], &[8], &[9, 2]] {
                let history = &mixed[..end];
                let mut buf = [0; 32];
                let mut expected = find(history, suffix, &mut buf[..width]);
                if expected == Ok(None) {
                    expected = find(history, suffix, &mut buf[..width * 2]);
                }
                let resolve = ResolveWindow(ByteWindow::<8> {
                    vocab: &vocab,
                    history,
                    suffix,
                });
                assert_eq!(
                    block_on(resolve.call((&mut postings, &mut buf, width))),
                    expected
                );
            }
        }
    }
    assert_eq!(allocations(), before);
    // Query tentative branches at every token, including after ring wraps,
    // a rollback, and a jump over a full window. Compare all candidates.
    for width in 1..=12 {
        for end in (0..=stream.len()).chain([3, stream.len()]) {
            for suffix in [&[][..], &[1], &[4], &[6, 7], &[99]] {
                let history = &stream[..end];
                let expected = find(history, suffix, &mut [0; 12][..width]);
                assert_eq!(
                    indexed(&mut index, history, suffix, &mut [0; 12][..width]),
                    expected
                );
            }
        }
    }
    let mut index = ByteIndex::<8>::default();
    let before = allocations();
    for end in 1..=stream.len() {
        let history = &stream[..end];
        assert_eq!(
            indexed(&mut index, history, &[4], &mut scratch),
            find(history, &[4], &mut scratch)
        );
    }
    for i in 0..ITERATIONS {
        let history: &[u32] = if i % 2 == 0 {
            &[0, 1, 2, 3]
        } else {
            &[0, 1, 2, 3, 4, 5, 3]
        };
        let result = find(core::hint::black_box(history), &[4], &mut scratch);
        assert_eq!(result, Ok((i % 2 == 0).then_some(2)));
    }
    assert_eq!(allocations(), before);
}
