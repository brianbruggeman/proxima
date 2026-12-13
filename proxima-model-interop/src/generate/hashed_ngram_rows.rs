//! The host-side hashed n-gram row producer: per position, `heads` row indices
//! into the per-layer token embedding table, hashed from the token and its
//! predecessors exactly as the reference implementation's per-layer embedding
//! input does (oracle 5e01c729, its `set_input`, :1348-1373). Driven only by
//! the header's `{family}.ple.*` keys, so nothing here names a model.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::ops::Range;

use proxima_gguf::pipe::ParsedGguf;
use proxima_gguf::value::{MetadataArray, MetadataValue};

use crate::bind::{metadata_str, metadata_u32, metadata_u32_optional_or};
use crate::error::InteropError;

/// The `{family}.ple.*` hash constants one checkpoint declares: `heads` row
/// ranges into its per-layer token embedding table, plus the n-gram size and
/// multipliers that hash a context window into them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct HashedNgramRows {
    pub(crate) ngram_size: u32,
    pub(crate) heads_per_ngram: u32,
    layer_multipliers: Vec<u64>,
    head_offsets: Vec<u64>,
    head_vocab_sizes: Vec<u64>,
    eos_token_id: u32,
    image_token_id: u32,
}

impl HashedNgramRows {
    /// Reads the `{family}.ple.*` constants: `None` when the header declares
    /// no `ple.ngram_size`, which is every checkpoint without this embedding.
    ///
    /// # Errors
    ///
    /// [`InteropError::MetadataArrayLengthMismatch`] when an array disagrees
    /// with the count the scalar keys imply, [`InteropError::MissingMetadataKey`]
    /// when a key is absent or mistyped, [`InteropError::HashedNgramConstant`]
    /// when a constant cannot produce an `i32` row index.
    pub(crate) fn from_header(parsed: &ParsedGguf) -> Result<Option<Self>, InteropError> {
        let family = metadata_str(parsed, "general.architecture")?;
        let Some(ngram_size) = optional_u32(parsed, &ple_key(family, "ngram_size"))? else {
            return Ok(None);
        };
        if ngram_size < 2 {
            return Err(InteropError::HashedNgramConstant {
                key: ple_key(family, "ngram_size"),
                detail: format!("{ngram_size} is below the 2 an n-gram hash needs"),
            });
        }
        Self::from_metadata(parsed, family, ngram_size).map(Some)
    }

    fn from_metadata(
        parsed: &ParsedGguf,
        family: &str,
        ngram_size: u32,
    ) -> Result<Self, InteropError> {
        let heads_per_ngram = nonzero_heads_per_ngram(parsed, family)?;
        let mut hashed = Self {
            ngram_size,
            heads_per_ngram,
            layer_multipliers: Vec::new(),
            head_offsets: Vec::new(),
            head_vocab_sizes: Vec::new(),
            eos_token_id: metadata_u32(parsed, &ple_key(family, "eos_token_id"))?,
            image_token_id: metadata_u32_optional_or(parsed, &ple_key(family, "image_token_id"), 0),
        };
        hashed.read_hash_arrays(parsed, family)?;
        Ok(hashed)
    }

    /// Reads the three per-head and per-ngram arrays the header declares and
    /// refuses a head whose offset plus vocab cannot index an `i32` row.
    fn read_hash_arrays(&mut self, parsed: &ParsedGguf, family: &str) -> Result<(), InteropError> {
        let heads = self.heads();
        self.layer_multipliers = checked_u64_array(
            parsed,
            &ple_key(family, "layer_multipliers"),
            self.ngram_size as usize,
        )?;
        self.head_offsets = checked_u64_array(parsed, &ple_key(family, "head_offsets"), heads)?;
        self.head_vocab_sizes =
            checked_u64_array(parsed, &ple_key(family, "head_vocab_sizes"), heads)?;
        refuse_unindexable_heads(
            &self.head_offsets,
            &self.head_vocab_sizes,
            &ple_key(family, "head_vocab_sizes"),
        )
    }

    /// The row count of one position's block: `(ngram_size - 1) * heads_per_ngram`.
    #[must_use]
    pub(super) fn heads(&self) -> usize {
        head_count(self.ngram_size, self.heads_per_ngram)
    }

    /// The exclusive bound of every row this producer can emit: the largest
    /// head's offset plus its vocab.
    #[must_use]
    pub(crate) fn row_bound(&self) -> u64 {
        self.head_offsets
            .iter()
            .zip(&self.head_vocab_sizes)
            .map(|(offset, vocab)| offset + vocab)
            .max()
            .unwrap_or_default()
    }

    /// Clears and fills `out` with `positions.len() * heads()` row indices,
    /// position-major, from the committed `history` (every position's token,
    /// oldest first). Predecessors before the sequence start, and every
    /// predecessor at or after an eos, read as eos -- the token's own eos
    /// does not cut its own context.
    ///
    /// # Errors
    ///
    /// [`InteropError::TokenHistoryTooShort`] when `positions` reaches past
    /// `history`, [`InteropError::EmbeddingFedPosition`] for a position the
    /// header's image token stands in for (an embedding input has no token to
    /// hash).
    pub(super) fn rows(
        &self,
        history: &[u32],
        positions: Range<usize>,
        out: &mut Vec<i32>,
    ) -> Result<(), InteropError> {
        check_history(history, positions.end)?;
        out.clear();
        out.reserve(positions.len() * self.heads());
        let mut context = alloc::vec![0u32; self.ngram_size as usize];
        for position in positions {
            self.push_position_rows(history, position, &mut context, out)?;
        }
        Ok(())
    }

    /// Appends one position's rows: its context window, then every n-gram
    /// window's mix indexed into the per-head row ranges.
    fn push_position_rows(
        &self,
        history: &[u32],
        position: usize,
        context: &mut [u32],
        out: &mut Vec<i32>,
    ) -> Result<(), InteropError> {
        self.refuse_embedding_fed(history, position)?;
        self.context_window(history, position, context);
        for window in 2..=context.len() {
            let mixed = self.mix(&context[..window]);
            self.push_head_rows(mixed, window, out);
        }
        Ok(())
    }

    /// One position's context window: its own token, then each predecessor
    /// back, eos-filled from the first missing or eos predecessor on.
    fn context_window(&self, history: &[u32], position: usize, context: &mut [u32]) {
        context[0] = history[position];
        let mut cut = false;
        for (step, slot) in context.iter_mut().enumerate().skip(1) {
            let predecessor = if cut {
                None
            } else {
                position.checked_sub(step).map(|at| history[at])
            };
            cut = cut || predecessor.is_none() || predecessor == Some(self.eos_token_id);
            *slot = if cut {
                self.eos_token_id
            } else {
                predecessor.unwrap_or(self.eos_token_id)
            };
        }
    }

    /// `ctx[0]*mult[0] ^ ctx[1]*mult[1] ^ ...`, u64 wrapping multiplies and xor.
    fn mix(&self, context: &[u32]) -> u64 {
        let mut mixed = u64::from(context[0]).wrapping_mul(self.layer_multipliers[0]);
        for (token, multiplier) in context.iter().zip(&self.layer_multipliers).skip(1) {
            mixed ^= u64::from(*token).wrapping_mul(*multiplier);
        }
        mixed
    }

    /// Appends the `heads_per_ngram` rows the `window`-gram mix indexes:
    /// `mixed % vocab[head] + offset[head]`, head `(window - 2) * heads_per_ngram + gram`.
    fn push_head_rows(&self, mixed: u64, window: usize, out: &mut Vec<i32>) {
        let base = (window - 2) * self.heads_per_ngram as usize;
        for gram in 0..self.heads_per_ngram as usize {
            let head = base + gram;
            let row = mixed % self.head_vocab_sizes[head] + self.head_offsets[head];
            out.push(row as i32);
        }
    }

    /// Refuses a position fed by an embedding rather than a token. No step
    /// input carries embeddings yet, so the only representation is the
    /// header's image token standing in the history, the same stand-in the
    /// oracle's `tok_of` hashes; an absent image token (0) falls back to eos
    /// there and is indistinguishable from a real eos token here.
    fn refuse_embedding_fed(&self, history: &[u32], position: usize) -> Result<(), InteropError> {
        if self.image_token_id != 0 && history[position] == self.image_token_id {
            return Err(InteropError::EmbeddingFedPosition { position });
        }
        Ok(())
    }
}

fn head_count(ngram_size: u32, heads_per_ngram: u32) -> usize {
    (ngram_size as usize - 1) * heads_per_ngram as usize
}

pub(crate) fn ple_key(family: &str, name: &str) -> String {
    format!("{family}.ple.{name}")
}

fn check_history(history: &[u32], end: usize) -> Result<(), InteropError> {
    if end > history.len() {
        return Err(InteropError::TokenHistoryTooShort {
            position: end,
            history: history.len(),
        });
    }
    Ok(())
}

fn nonzero_heads_per_ngram(parsed: &ParsedGguf, family: &str) -> Result<u32, InteropError> {
    let key = ple_key(family, "heads_per_ngram");
    let heads_per_ngram = metadata_u32(parsed, &key)?;
    if heads_per_ngram == 0 {
        return Err(InteropError::HashedNgramConstant {
            key,
            detail: String::from("a zero head count produces no rows"),
        });
    }
    Ok(heads_per_ngram)
}

fn optional_u32(parsed: &ParsedGguf, key: &str) -> Result<Option<u32>, InteropError> {
    match parsed.metadata_value(key) {
        None => Ok(None),
        Some(MetadataValue::U32(value)) => Ok(Some(*value)),
        Some(_) => Err(InteropError::MissingMetadataKey {
            key: key.to_owned(),
        }),
    }
}

fn checked_u64_array(
    parsed: &ParsedGguf,
    key: &str,
    expected: usize,
) -> Result<Vec<u64>, InteropError> {
    let Some(MetadataValue::Array(MetadataArray::U64(values))) = parsed.metadata_value(key) else {
        return Err(InteropError::MissingMetadataKey {
            key: key.to_owned(),
        });
    };
    if values.len() != expected {
        return Err(InteropError::MetadataArrayLengthMismatch {
            key: key.to_owned(),
            expected,
            found: values.len(),
        });
    }
    Ok(values.clone())
}

fn refuse_unindexable_heads(
    offsets: &[u64],
    vocab_sizes: &[u64],
    key: &str,
) -> Result<(), InteropError> {
    for (head, (&offset, &vocab)) in offsets.iter().zip(vocab_sizes).enumerate() {
        let range = offset.checked_add(vocab);
        if vocab == 0 || range.is_none_or(|range| range > i32::MAX as u64) {
            return Err(InteropError::HashedNgramConstant {
                key: key.to_owned(),
                detail: format!(
                    "head {head} has offset {offset} and vocab {vocab}; the row index must be in 1..={}",
                    i32::MAX
                ),
            });
        }
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use alloc::string::String;
    use alloc::vec;
    use alloc::vec::Vec;

    use proxima_gguf::value::{MetadataArray, MetadataValue};

    use super::HashedNgramRows;
    use crate::error::InteropError;
    use crate::test_support::{hyper_connection_gguf_path, parsed_gguf_header, parsed_header};

    const EXPECTED_REAL_ROWS: usize = 64 * 16;

    fn synthetic(
        ngram_size: u32,
        heads_per_ngram: u32,
        eos_token_id: u32,
        image_token_id: u32,
    ) -> HashedNgramRows {
        let heads = ((ngram_size - 1) * heads_per_ngram) as usize;
        HashedNgramRows {
            ngram_size,
            heads_per_ngram,
            layer_multipliers: (0..ngram_size)
                .map(|slot| 0x9e37_79b9_7f4a_7c15 + u64::from(slot) * 2)
                .collect(),
            head_offsets: (0..heads as u64).map(|head| head * 1_000).collect(),
            head_vocab_sizes: (1..=heads as u64).map(|head| 10_007 + head * 2).collect(),
            eos_token_id,
            image_token_id,
        }
    }

    /// The oracle's 3-gram row for `(token, eos, eos)`, written out here so a
    /// test compares against an independent evaluation rather than the
    /// module's own mix.
    fn expected_three_gram_rows(hashed: &HashedNgramRows, token: u32) -> Vec<i32> {
        let eos = u64::from(hashed.eos_token_id);
        let mixed = u64::from(token).wrapping_mul(hashed.layer_multipliers[0])
            ^ eos.wrapping_mul(hashed.layer_multipliers[1])
            ^ eos.wrapping_mul(hashed.layer_multipliers[2]);
        (0..hashed.heads_per_ngram as usize)
            .map(|gram| {
                let head = hashed.heads_per_ngram as usize + gram;
                (mixed % hashed.head_vocab_sizes[head] + hashed.head_offsets[head]) as i32
            })
            .collect()
    }

    #[test]
    fn an_eos_predecessor_cuts_every_earlier_context() {
        let hashed = synthetic(3, 2, 7, 0);
        let token = 1234u32;
        let mut rows = Vec::new();

        hashed
            .rows(&[7, token], 1..2, &mut rows)
            .expect("a token-fed position");

        let expected = expected_three_gram_rows(&hashed, token);
        assert_eq!(
            &rows[hashed.heads_per_ngram as usize..],
            expected.as_slice(),
            "the eos predecessor must cut the position before it: {rows:?}"
        );
    }

    #[test]
    fn the_first_position_reads_eos_for_missing_predecessors() {
        let hashed = synthetic(3, 2, 7, 0);
        let token = 4321u32;
        let mut rows = Vec::new();

        hashed
            .rows(&[token], 0..1, &mut rows)
            .expect("a token-fed position");

        let expected = expected_three_gram_rows(&hashed, token);
        assert_eq!(
            &rows[hashed.heads_per_ngram as usize..],
            expected.as_slice(),
            "both predecessors are missing, so both read eos: {rows:?}"
        );
    }

    #[test]
    fn an_embedding_fed_position_is_refused() {
        let hashed = synthetic(3, 2, 7, 99);
        let history = [1u32, 2, 3, 99, 5];
        let mut rows = Vec::new();

        let refused = hashed.rows(&history, 3..4, &mut rows);

        assert!(
            matches!(
                refused,
                Err(InteropError::EmbeddingFedPosition { position: 3 })
            ),
            "the image token at position 3 stands in for an embedding input: {refused:?}"
        );
        assert!(
            hashed.rows(&history, 2..3, &mut rows).is_ok(),
            "a token-fed position beside it still computes"
        );
    }

    #[test]
    fn inconsistent_ngram_arrays_are_refused() {
        let header = |multipliers: Vec<u64>, offsets: Vec<u64>| {
            parsed_header(vec![
                (
                    "general.architecture",
                    MetadataValue::String(String::from("synthetic")),
                ),
                ("synthetic.ple.ngram_size", MetadataValue::U32(3)),
                ("synthetic.ple.heads_per_ngram", MetadataValue::U32(2)),
                ("synthetic.ple.eos_token_id", MetadataValue::U32(7)),
                (
                    "synthetic.ple.layer_multipliers",
                    MetadataValue::Array(MetadataArray::U64(multipliers)),
                ),
                (
                    "synthetic.ple.head_offsets",
                    MetadataValue::Array(MetadataArray::U64(offsets)),
                ),
                (
                    "synthetic.ple.head_vocab_sizes",
                    MetadataValue::Array(MetadataArray::U64(vec![5, 5, 5, 5])),
                ),
            ])
        };

        let error = HashedNgramRows::from_header(&header(vec![1, 2, 3], vec![0, 5, 10]))
            .expect_err("the offsets array is short");
        assert!(
            matches!(
                error,
                InteropError::MetadataArrayLengthMismatch {
                    ref key,
                    expected: 4,
                    found: 3,
                } if key == "synthetic.ple.head_offsets"
            ),
            "4 heads come from ngram_size 3 and heads_per_ngram 2: {error:?}"
        );

        let error = HashedNgramRows::from_header(&header(vec![1, 2], vec![0, 5, 10, 15]))
            .expect_err("the multipliers array is short");
        assert!(
            matches!(
                error,
                InteropError::MetadataArrayLengthMismatch {
                    ref key,
                    expected: 3,
                    found: 2,
                } if key == "synthetic.ple.layer_multipliers"
            ),
            "one multiplier per n-gram slot: {error:?}"
        );
    }

    #[test]
    fn a_header_without_the_ngram_size_declares_no_rows() {
        let parsed = parsed_header(vec![(
            "general.architecture",
            MetadataValue::String(String::from("synthetic")),
        )]);

        assert!(
            HashedNgramRows::from_header(&parsed)
                .expect("the header reads")
                .is_none(),
            "no ple.ngram_size means no hashed rows"
        );
    }

    #[test]
    #[ignore = "needs PROXIMA_HYPER_CONNECTION_GGUF"]
    fn hashed_rows_match_an_independent_evaluation() {
        let path = hyper_connection_gguf_path();
        let parsed = parsed_gguf_header(&path);
        let hashed = HashedNgramRows::from_header(&parsed)
            .expect("the real header's ple arrays are consistent")
            .expect("the real header declares ple.ngram_size");
        let eos = hashed.eos_token_id;
        let mut tokens: Vec<u32> = (0..64).map(|index| 1000 + index as u32).collect();
        tokens[20] = eos;

        let ngram = hashed.ngram_size as usize;
        let per_gram = hashed.heads_per_ngram as usize;
        let heads = hashed.heads();
        let mut expected = vec![0i32; tokens.len() * heads];
        for position in 0..tokens.len() {
            let mut context = vec![0u32; ngram];
            context[0] = tokens[position];
            let mut cut = false;
            for (step, slot) in context.iter_mut().enumerate().skip(1) {
                let predecessor = if cut {
                    None
                } else {
                    position.checked_sub(step).map(|at| tokens[at])
                };
                cut = cut || predecessor.is_none() || predecessor == Some(eos);
                *slot = if cut {
                    eos
                } else {
                    predecessor.expect("uncut means a predecessor")
                };
            }
            if position == 20 {
                assert_eq!(
                    &context[1..],
                    &[tokens[19], tokens[18]],
                    "position 20's own eos must not cut its context"
                );
            }
            if position == 21 {
                assert_eq!(
                    &context[1..],
                    &[eos, eos],
                    "position 21 must read eos for both predecessors after the eos at 20"
                );
            }
            if position == 22 {
                assert_eq!(
                    context[2], eos,
                    "position 22 must read eos two back, at the eos at 20"
                );
            }
            for window in 2..=ngram {
                let mut mixed = u64::from(context[0]).wrapping_mul(hashed.layer_multipliers[0]);
                for slot in 1..window {
                    mixed ^= u64::from(context[slot]).wrapping_mul(hashed.layer_multipliers[slot]);
                }
                for gram in 0..per_gram {
                    let head = (window - 2) * per_gram + gram;
                    expected[position * heads + head] =
                        (mixed % hashed.head_vocab_sizes[head] + hashed.head_offsets[head]) as i32;
                }
            }
        }

        let mut actual = Vec::new();
        hashed
            .rows(&tokens, 0..tokens.len(), &mut actual)
            .expect("every position is token-fed");

        assert_eq!(
            actual.len(),
            EXPECTED_REAL_ROWS,
            "N = one row per position and head = {}",
            actual.len()
        );
        assert_eq!(
            actual.len(),
            expected.len(),
            "the independent evaluation covers the same block"
        );
        let differing = actual
            .iter()
            .zip(&expected)
            .filter(|(produced, wanted)| produced != wanted)
            .count();
        assert_eq!(
            differing,
            0,
            "differing rows = {differing} of N = {}",
            actual.len()
        );
    }
}
