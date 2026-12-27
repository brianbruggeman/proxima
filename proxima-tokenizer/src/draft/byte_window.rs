//! Streaming exact byte suffix proposals over complete token boundaries.
//!
//! ```
//! use proxima_primitives::{block_on, pipe::Pipe};
//! use proxima_tokenizer::{Vocab, draft::byte_window::ByteWindow};
//! let vocab = Vocab::new(vec!["ab".into(), "c".into()], &[], None, None, None).unwrap();
//! let window = ByteWindow::<8> { vocab: &vocab, history: &[0, 1, 0], suffix: &[] };
//! assert_eq!(block_on(window.call(&mut [0; 2])), Ok(Some(1)));
//! ```

use crate::Vocab;
use core::future::{Future, ready};
use proxima_primitives::pipe::Pipe;

/// Search at most `WINDOWS` byte offsets. Scratch length sets the query width.
/// Tentative tokens participate in the query only. The history stays borrowed.
pub struct ByteWindow<'a, const WINDOWS: usize> {
    /// Source of raw pieces, including partial code points.
    pub vocab: &'a Vocab,
    /// Committed token IDs, oldest first.
    pub history: &'a [u32],
    /// Tentative IDs extending the query.
    pub suffix: &'a [u32],
}

/// Invalid inputs to a continuation search.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindowError {
    /// The query or search has zero width.
    Shape,
    /// A draft ID was out of bounds.
    Draft,
    /// A committed ID was out of bounds.
    History,
}

impl<'a, const WINDOWS: usize> Pipe for ByteWindow<'a, WINDOWS> {
    type In = &'a mut [u8];
    type Out = Option<u32>;
    type Err = WindowError;

    fn call(&self, query: Self::In) -> impl Future<Output = Result<Self::Out, Self::Err>> {
        ready(self.search(1, query, None, query.len()).map(Match::unique))
    }
}

enum Match<'a> {
    Candidate(Option<&'a [u32]>),
    Ambiguous,
}

impl Match<'_> {
    fn unique(self) -> Option<u32> {
        match self {
            Self::Candidate(id) => id.and_then(|ids| ids.first().copied()),
            Self::Ambiguous => None,
        }
    }
}

impl<'a, const WINDOWS: usize> ByteWindow<'a, WINDOWS> {
    fn search(
        &self,
        count: usize,
        query: &mut [u8],
        index: Option<&mut ByteIndex<WINDOWS>>,
        posting_width: usize,
    ) -> Result<Match<'a>, WindowError> {
        if count == 0 || posting_width == 0 || posting_width > query.len() || WINDOWS == 0 {
            return Err(WindowError::Shape);
        }
        let mut need = query.len();
        for &id in self.suffix.iter().rev() {
            let bytes = self.vocab.token_bytes(id).ok_or(WindowError::Draft)?;
            prepend(&mut need, query, bytes);
        }
        let mut history = self.history;
        while need != 0 {
            let Some((&id, prior)) = history.split_last() else {
                return Ok(Match::Candidate(None));
            };
            let bytes = self.vocab.token_bytes(id).ok_or(WindowError::History)?;
            if bytes.is_empty() {
                return Ok(Match::Candidate(None));
            }
            prepend(&mut need, query, bytes);
            history = prior;
        }

        // Walk backwards one complete candidate at a time. A match may start
        // inside a token, but must end immediately before the proposed ID.
        let indexed = index
            .filter(|_| WINDOWS <= u16::MAX as usize)
            .and_then(|index| {
                index
                    .extend(self.vocab, self.history, posting_width)
                    .then_some(index)
            });
        let mut cursor = indexed.as_ref().map_or(self.history.len(), |index| {
            let tail = &query[query.len() - index.width..];
            index.heads[index.bucket(roll(0, tail))]
        });
        let mut remaining = WINDOWS;
        let mut proposal = None;
        let start = indexed.as_ref().map_or(0, |index| index.start);
        while cursor > start {
            let Some((&id, prior)) = self.history[..cursor].split_last() else {
                break;
            };
            let bytes = self.vocab.token_bytes(id).ok_or(WindowError::History)?;
            if bytes.is_empty() {
                return Ok(Match::Candidate(None));
            }
            // The piece preceding a candidate becomes the next candidate.
            // Charge its bytes only after testing the boundary on its right.
            if let Some(next) = self.history[cursor..].get(..count)
                && bytes.last() == query.last()
            {
                let mut unmatched = &*query;
                let mut piece = bytes;
                let mut earlier = prior;
                loop {
                    let count = piece.len().min(unmatched.len());
                    let Some(rest) = unmatched.strip_suffix(&piece[piece.len() - count..]) else {
                        break;
                    };
                    if rest.is_empty() {
                        if proposal.is_some_and(|old| old != next) {
                            return Ok(Match::Ambiguous);
                        }
                        proposal = Some(next);
                        break;
                    }
                    let Some((&prev, tail)) = earlier.split_last() else {
                        break;
                    };
                    piece = self.vocab.token_bytes(prev).ok_or(WindowError::History)?;
                    if piece.is_empty() {
                        return Ok(Match::Candidate(None));
                    }
                    unmatched = rest;
                    earlier = tail;
                }
            }
            if let Some(index) = &indexed {
                let back = index.links[cursor % WINDOWS];
                if back == 0 {
                    break;
                }
                cursor -= usize::from(back);
            } else if bytes.len() >= remaining {
                break;
            } else {
                remaining -= bytes.len();
                cursor -= 1;
            }
        }
        Ok(Match::Candidate(proposal))
    }
}

/// Request-local postings for an append-only committed history. Each chain
/// links token boundaries sharing a suffix bucket. Positions are one-based so
/// zero terminates a chain. The original bytes always decide matches.
pub struct ByteIndex<const WINDOWS: usize> {
    heads: [usize; u8::MAX as usize + 1],
    links: [u16; WINDOWS],
    start: usize,
    end: usize,
    bytes: usize,
    word: u64,
    width: usize,
}

impl<const WINDOWS: usize> Default for ByteIndex<WINDOWS> {
    fn default() -> Self {
        Self {
            heads: [0; u8::MAX as usize + 1],
            links: [0; WINDOWS],
            start: 0,
            end: 0,
            bytes: 0,
            word: 0,
            width: 0,
        }
    }
}

impl<const WINDOWS: usize> ByteIndex<WINDOWS> {
    fn bucket(&self, word: u64) -> usize {
        if self.width == 1 {
            return word as u8 as usize;
        }
        // Fibonacci hashing. Multiplication moves the suffix's low bits
        // into the high byte. The exact comparison resolves collisions.
        const GOLDEN_RATIO: u64 = 0x9e37_79b9_7f4a_7c15;
        let mask = u64::MAX >> ((size_of::<u64>() - self.width) * u8::BITS as usize);
        ((word & mask).wrapping_mul(GOLDEN_RATIO) >> (u64::BITS - u8::BITS)) as usize
    }

    fn extend(&mut self, vocab: &Vocab, history: &[u32], query_len: usize) -> bool {
        // A valid piece occupies at least one byte. Skip a long prompt's
        // unreachable prefix. Shortening the history invalidates all links.
        let width = query_len.min(size_of::<u64>());
        let floor = history
            .len()
            .saturating_sub(WINDOWS)
            .saturating_sub(width - 1);
        if self.width != width || self.end > history.len() || self.end < floor {
            // On a cold index, skip postings that would be evicted before
            // the first lookup. Keep enough preceding bytes to hash even
            // the oldest eligible boundary across split tokens.
            let mut floor = floor;
            if history.len() >= WINDOWS {
                let mut need = WINDOWS + width - 1;
                for (offset, &id) in history[floor..].iter().enumerate().rev() {
                    let Some(piece) = vocab.token_bytes(id) else {
                        return false;
                    };
                    if piece.is_empty() {
                        return false;
                    }
                    if piece.len() >= need {
                        floor += offset;
                        break;
                    }
                    need -= piece.len();
                }
            }
            self.heads.fill(0);
            self.start = floor;
            self.end = floor;
            self.bytes = 0;
            self.word = 0;
            self.width = width;
        }
        for &id in &history[self.end..] {
            let Some(piece) = vocab.token_bytes(id) else {
                return false;
            };
            if piece.is_empty() {
                return false;
            }
            self.word = roll(self.word, piece);
            self.bytes += piece.len();
            self.end += 1;
            let bucket = self.bucket(self.word);
            let head = &mut self.heads[bucket];
            self.links[self.end % WINDOWS] = if *head > self.start {
                (self.end - *head) as u16
            } else {
                0
            };
            *head = self.end;
            while self.bytes > WINDOWS {
                let Some(first) = vocab.token_bytes(history[self.start]) else {
                    return false;
                };
                if self.bytes - first.len() < WINDOWS {
                    break;
                }
                self.bytes -= first.len();
                self.start += 1;
            }
        }
        true
    }
}

fn roll(word: u64, piece: &[u8]) -> u64 {
    let tail = &piece[piece.len().saturating_sub(size_of::<u64>())..];
    if let Ok(bytes) = tail.try_into() {
        return u64::from_be_bytes(bytes);
    }
    tail.iter()
        .fold(word, |old, &byte| (old << u8::BITS) | u64::from(byte))
}

/// Reuse the same index only within one append-only history and vocabulary.
/// Tentative pieces extend the query without entering the postings.
pub struct IndexedWindow<'a, const WINDOWS: usize>(pub ByteWindow<'a, WINDOWS>);

impl<'a, const WINDOWS: usize> Pipe for IndexedWindow<'a, WINDOWS> {
    type In = (&'a mut ByteIndex<WINDOWS>, &'a mut [u8]);
    type Out = Option<u32>;
    type Err = WindowError;

    fn call(&self, (index, query): Self::In) -> impl Future<Output = Result<Self::Out, Self::Err>> {
        ready(
            self.0
                .search(1, query, Some(index), query.len())
                .map(Match::unique),
        )
    }
}

/// Resolve a suffix, extending it only when distinct continuations compete.
/// Both searches hash the original suffix, even for sub-word queries.
/// The longer comparison filters those same postings without rebuilding.
/// Scratch beyond the chosen width stays untouched on misses and unique hits.
pub struct ResolveWindow<'a, const WINDOWS: usize>(pub ByteWindow<'a, WINDOWS>);

impl<'a, const WINDOWS: usize> Pipe for ResolveWindow<'a, WINDOWS> {
    type In = (&'a mut ByteIndex<WINDOWS>, &'a mut [u8], usize);
    type Out = Option<u32>;
    type Err = WindowError;

    async fn call(&self, (index, scratch, width): Self::In) -> Result<Self::Out, Self::Err> {
        let query = scratch.get_mut(..width).ok_or(WindowError::Shape)?;
        // Every longer match must also match the original suffix.
        match self.0.search(1, query, Some(index), width)? {
            Match::Candidate(id) => Ok(id.and_then(|ids| ids.first().copied())),
            Match::Ambiguous if width <= scratch.len() / 2 => self
                .0
                .search(1, &mut scratch[..width * 2], Some(index), width)
                .map(Match::unique),
            Match::Ambiguous => Ok(None),
        }
    }
}

/// Borrow the same postings as a single-slot lookup. Require a longer
/// suffix and agreement on every token in a complete continuation.
pub struct CopySpan<'a, const WINDOWS: usize, const N: usize>(pub ByteWindow<'a, WINDOWS>);

impl<'a, const WINDOWS: usize, const N: usize> Pipe for CopySpan<'a, WINDOWS, N> {
    type In = (&'a mut ByteIndex<WINDOWS>, &'a mut [u8], usize);
    type Out = Option<[u32; N]>;
    type Err = WindowError;

    async fn call(&self, (index, scratch, width): Self::In) -> Result<Self::Out, Self::Err> {
        let len = width.checked_mul(N).ok_or(WindowError::Shape)?;
        let query = scratch.get_mut(..len).ok_or(WindowError::Shape)?;
        match self.0.search(N, query, Some(index), width)? {
            Match::Candidate(span) => Ok(span.and_then(|ids| ids.first_chunk::<N>()).copied()),
            Match::Ambiguous => Ok(None),
        }
    }
}

/// Look up a complete runtime-sized continuation, borrowing the token history.
/// Scratch holds the full suffix. The posting index uses just its final window.
pub struct BorrowSpan<'a, const WINDOWS: usize>(pub ByteWindow<'a, WINDOWS>);

impl<'a, const WINDOWS: usize> Pipe for BorrowSpan<'a, WINDOWS> {
    type In = (&'a mut ByteIndex<WINDOWS>, &'a mut [u8], usize, usize);
    type Out = Option<&'a [u32]>;
    type Err = WindowError;

    async fn call(&self, (index, scratch, width, count): Self::In) -> Result<Self::Out, Self::Err> {
        match self.0.search(count, scratch, Some(index), width)? {
            Match::Candidate(span) => Ok(span),
            Match::Ambiguous => Ok(None),
        }
    }
}

fn prepend(need: &mut usize, query: &mut [u8], bytes: &[u8]) {
    let take = bytes.len().min(*need);
    query[*need - take..*need].copy_from_slice(&bytes[bytes.len() - take..]);
    *need -= take;
}
