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
        ready(self.search(query))
    }
}

impl<const WINDOWS: usize> ByteWindow<'_, WINDOWS> {
    fn search(&self, query: &mut [u8]) -> Result<Option<u32>, WindowError> {
        if query.is_empty() || WINDOWS == 0 {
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
                return Ok(None);
            };
            let bytes = self.vocab.token_bytes(id).ok_or(WindowError::History)?;
            if bytes.is_empty() {
                return Ok(None);
            }
            prepend(&mut need, query, bytes);
            history = prior;
        }

        // Walk backwards one complete candidate at a time. A match may start
        // inside a token, but must end immediately before the proposed ID.
        let mut remaining = WINDOWS;
        let mut proposal = None;
        let mut candidate = None;
        let mut history = self.history;
        while let Some((&id, prior)) = history.split_last() {
            let bytes = self.vocab.token_bytes(id).ok_or(WindowError::History)?;
            if bytes.is_empty() {
                return Ok(None);
            }
            // The piece preceding a candidate becomes the next candidate.
            // Charge its bytes only after testing the boundary on its right.
            if let Some(next) = candidate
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
                            return Ok(None);
                        }
                        proposal = Some(next);
                        break;
                    }
                    let Some((&prev, tail)) = earlier.split_last() else {
                        break;
                    };
                    piece = self.vocab.token_bytes(prev).ok_or(WindowError::History)?;
                    if piece.is_empty() {
                        return Ok(None);
                    }
                    unmatched = rest;
                    earlier = tail;
                }
            }
            if bytes.len() >= remaining {
                break;
            }
            remaining -= bytes.len();
            candidate = Some(id);
            history = prior;
        }
        Ok(proposal)
    }
}

fn prepend(need: &mut usize, query: &mut [u8], bytes: &[u8]) {
    let take = bytes.len().min(*need);
    query[*need - take..*need].copy_from_slice(&bytes[bytes.len() - take..]);
    *need -= take;
}
