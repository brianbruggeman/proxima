//! A constructed byte-level BPE vocabulary: sans-IO, plain owned data. A
//! caller builds one directly ([`Vocab::new`]) or from parsed GGUF metadata
//! (`crate::gguf::vocab_from_metadata`, behind the `gguf` feature) and hands
//! it to [`crate::bpe`]/[`crate::pipe`] — this type never touches a file.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use crate::byte_level::{byte_to_char, char_to_byte};
use crate::error::TokenizerError;
use crate::pretokenize::PreType;

/// Mirrors llama.cpp's `llama_token_type` (`include/llama.h:131-137`) --
/// the GGUF `tokenizer.ggml.token_type` array tags every vocab entry with
/// one of these, and BOS/EOS/UNK handling reads it back to decide whether
/// a token is ordinary text or a control/special marker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenType {
    Undefined,
    Normal,
    Unknown,
    Control,
    UserDefined,
    Unused,
    Byte,
}

impl TokenType {
    /// Maps the raw `i32` GGUF stores (`tokenizer.ggml.token_type`) to a
    /// [`TokenType`]. Unrecognized values fall back to `Undefined` rather
    /// than erroring — the type tag is advisory (it steers whether a token
    /// participates in ordinary BPE merging), not load-bearing for
    /// correctness the way a missing token or merge would be.
    #[must_use]
    pub fn from_raw(raw: i32) -> Self {
        match raw {
            1 => Self::Normal,
            2 => Self::Unknown,
            3 => Self::Control,
            4 => Self::UserDefined,
            5 => Self::Unused,
            6 => Self::Byte,
            _ => Self::Undefined,
        }
    }
}

/// One fully-resolved merge rule: the pair of token ids it fires on, its
/// priority (lower fires first -- the position it held in
/// `tokenizer.ggml.merges`), and the token id the pair collapses into.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MergeRule {
    rank: u32,
    merged_id: u32,
}

/// Which character a vocab's own tokens use to spell a literal space --
/// derived once at construction ([`Vocab::assemble`]) by probing the vocab
/// itself, never from the model name or which constructor built it
/// (`is_unigram` conflates "which engine" with "which alphabet", the exact
/// bug this type exists to split apart -- see `pipe::decode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SpaceMarker {
    /// SentencePiece's `▁` (U+2581), a real vocab entry outside the gpt2
    /// byte-level alphabet -- scores-driven (unigram) and char-level (merges) vocabs both
    /// spell space this way.
    SentencePiece,
    /// GPT-2 byte-level's `Ġ` (U+0120), inside `byte_to_char`'s own private
    /// alphabet remap.
    Gpt2ByteLevel,
}

/// One node of the byte-trie over "added token" markers (vocab entries
/// [`TokenType::Control`]/[`TokenType::UserDefined`] -- see
/// [`Vocab::with_token_types`]) -- built once, walked once per scan
/// position by [`Vocab::longest_added_token_match`]. `token_id` is set
/// exactly on nodes where a marker's bytes end, so a walk that passes
/// through a node with `token_id: None` is mid-marker, not yet a match.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
struct AddedTokenNode {
    children: BTreeMap<u8, AddedTokenNode>,
    token_id: Option<u32>,
}

impl AddedTokenNode {
    fn insert(&mut self, bytes: &[u8], token_id: u32) {
        let mut node = self;
        for &byte in bytes {
            node = node.children.entry(byte).or_default();
        }
        node.token_id = Some(token_id);
    }
}

/// Sorted fingerprints and IDs into the original display table. The bytes
/// break hash ties, so lookup remains logarithmic even in a single bucket.
#[derive(Debug, Clone, PartialEq)]
struct DisplayIndex(Vec<(u32, u32)>);

impl DisplayIndex {
    fn fingerprint(left: &[u8], right: &[u8]) -> u32 {
        // FNV-1a over the concatenation. No separator is part of a merge.
        const OFFSET_BASIS: u32 = 0x811c_9dc5;
        const PRIME: u32 = 0x0100_0193;
        left.iter().chain(right).fold(OFFSET_BASIS, |hash, &byte| {
            (hash ^ u32::from(byte)).wrapping_mul(PRIME)
        })
    }

    fn new(tokens: &[String]) -> Self {
        let mut entries = Vec::with_capacity(tokens.len());
        for (id, token) in tokens.iter().enumerate() {
            entries.push((Self::fingerprint(token.as_bytes(), &[]), id as u32));
        }
        entries.sort_unstable_by(|&(a, i), &(b, j)| {
            a.cmp(&b)
                .then_with(|| tokens[i as usize].as_bytes().cmp(tokens[j as usize].as_bytes()))
                .then_with(|| i.cmp(&j))
        });
        Self(entries)
    }

    fn find(&self, tokens: &[String], left: &[u8], right: &[u8]) -> Option<u32> {
        let hash = Self::fingerprint(left, right);
        // Upper bound selects the last duplicate, just like insertion in order.
        let end = self.0.partition_point(|&(key, id)| {
            key < hash || (key == hash && tokens[id as usize].as_bytes().iter()
                .cmp(left.iter().chain(right)).is_le())
        });
        let &(key, id) = self.0.get(end.checked_sub(1)?)?;
        (key == hash && tokens[id as usize].as_bytes().strip_prefix(left) == Some(right))
            .then_some(id)
    }
}

/// A byte-level BPE vocabulary: every token's display-domain string, its
/// decoded raw bytes, the merge table, and the handful of special token
/// ids callers care about (BOS/EOS/unknown).
#[derive(Debug, Clone, PartialEq)]
pub struct Vocab {
    id_to_token: Vec<String>,
    id_to_bytes: Vec<Vec<u8>>,
    token_to_id: DisplayIndex,
    merge_ranks: BTreeMap<(u32, u32), MergeRule>,
    scores: Vec<f32>,
    base_byte_token_id: [Option<u32>; 256],
    bos_token_id: Option<u32>,
    eos_token_id: Option<u32>,
    eog_token_ids: Vec<u32>,
    unknown_token_id: Option<u32>,
    token_types: Vec<TokenType>,
    added_token_trie: AddedTokenNode,
    add_bos_token: Option<bool>,
    add_eos_token: Option<bool>,
    space_marker: SpaceMarker,
    char_level_bpe: bool,
    pre_type: PreType,
    ignore_merges: bool,
}

impl Vocab {
    /// Builds a vocab from its three GGUF-shaped constituents: the token
    /// list (index == token id), the merge rules in priority order
    /// (`"left right"`, space-separated, display-domain strings exactly as
    /// GGUF stores them), and the optional special token ids.
    ///
    /// # Errors
    ///
    /// [`TokenizerError::MissingBaseByteToken`] if any of the 256
    /// single-byte display tokens is absent (every byte-level BPE vocab
    /// must carry all 256 — that is the alphabet encode/decode is built
    /// on). [`TokenizerError::MalformedMergeRule`],
    /// [`TokenizerError::UnresolvedMerge`], or
    /// [`TokenizerError::UnresolvedMergeResult`] if a merge rule doesn't
    /// resolve against `tokens`.
    pub fn new(
        tokens: Vec<String>,
        merges: &[String],
        bos_token_id: Option<u32>,
        eos_token_id: Option<u32>,
        unknown_token_id: Option<u32>,
    ) -> Result<Self, TokenizerError> {
        Self::assemble(
            tokens,
            merges,
            Vec::new(),
            bos_token_id,
            eos_token_id,
            unknown_token_id,
        )
    }

    /// Builds a SentencePiece-unigram vocab (the scores-driven
    /// `tokenizer.ggml.model`) from its per-token unigram scores instead of an explicit
    /// merge list -- hands to [`crate::unigram::encode_fragment`], which
    /// greedily merges the highest-`token_score` adjacent pair (both
    /// crate-private) (mirroring llama.cpp's `llm_tokenizer_spm_session`)
    /// rather than walking `Vocab::merge_rule`'s precomputed rank table the
    /// way [`crate::bpe::encode_pretoken`] does.
    ///
    /// # Errors
    ///
    /// [`TokenizerError::ScoreArrayLengthMismatch`] if `scores.len() !=
    /// tokens.len()`; anything [`Vocab::new`] itself can fail with
    /// otherwise (a missing base byte token, most likely -- SentencePiece
    /// byte-fallback vocabs spell their 256-byte alphabet as `<0xXX>`
    /// tokens, checked by `hex_fallback_token`, crate-private).
    pub fn new_unigram(
        tokens: Vec<String>,
        scores: Vec<f32>,
        bos_token_id: Option<u32>,
        eos_token_id: Option<u32>,
        unknown_token_id: Option<u32>,
    ) -> Result<Self, TokenizerError> {
        if scores.len() != tokens.len() {
            return Err(TokenizerError::ScoreArrayLengthMismatch {
                tokens_len: tokens.len(),
                scores_len: scores.len(),
            });
        }
        Self::assemble(
            tokens,
            &[],
            scores,
            bos_token_id,
            eos_token_id,
            unknown_token_id,
        )
    }

    fn assemble(
        tokens: Vec<String>,
        merges: &[String],
        scores: Vec<f32>,
        bos_token_id: Option<u32>,
        eos_token_id: Option<u32>,
        unknown_token_id: Option<u32>,
    ) -> Result<Self, TokenizerError> {
        let token_to_id = DisplayIndex::new(&tokens);
        let lookup = |bytes: &[u8]| token_to_id.find(&tokens, bytes, &[]);

        // Probed once, here, against the vocab's own token list -- never the
        // model name or which constructor (`new`/`new_unigram`) built it.
        // `▁` resolving to a real entry means this vocab's merges/scores are
        // keyed on it (unigram, char-level); otherwise it spells space the gpt2
        // way (`Ġ`).
        let space_marker = {
            let mut marker = String::new();
            marker.push(crate::unigram::SPACE_MARKER);
            if lookup(marker.as_bytes()).is_some() {
                SpaceMarker::SentencePiece
            } else {
                SpaceMarker::Gpt2ByteLevel
            }
        };

        // char-level BPE: merges keyed on raw UTF-8 characters with
        // `▁` for space, and `<0xXX>` spelling the byte fallback. The same
        // shape probe as `space_marker`, read off the vocab's own tokens.
        let char_level_bpe = !merges.is_empty()
            && space_marker == SpaceMarker::SentencePiece
            && lookup(hex_fallback_token(b'\n').as_bytes()).is_some();

        let id_to_bytes: Vec<Vec<u8>> = tokens
            .iter()
            .map(|token| {
                if char_level_bpe {
                    char_level_token_bytes(token)
                } else {
                    token_bytes_for(token)
                }
            })
            .collect();

        // A real HF byte-level BPE vocab is NOT guaranteed to carry all 256
        // single-byte display tokens explicitly -- confirmed against the
        // real, on-disk `HuggingFaceTB/SmolLM2-135M-Instruct/tokenizer.json`
        // (49152 tokens), which is missing 21 of them (mostly control bytes
        // and UTF-8 lead/continuation bytes that never occur as a
        // standalone trained token): byte 4, 6, 19, 20, 22, 29, 192, 193,
        // 241..=255. This is not a SmolLM2 quirk -- the original GPT-2
        // `vocab.json` this family's tokenizer descends from has the
        // identical property, for the identical reason (BPE training only
        // ever assigns an id to a symbol that appears as its OWN token
        // somewhere in the corpus; a byte that always occurs merged with a
        // neighbor never needs one). Left as `None` here rather than a hard
        // error: [`Self::base_byte_token`] already tolerates `None`
        // (falls back to token id `0`), so the runtime path this was always
        // going to take is now also the construction-time path, and a
        // vocab this incomplete only actually matters if a caller's real
        // input contains one of these specific rare bytes.
        let mut base_byte_token_id = [None; 256];
        for byte in 0..=255u8 {
            if char_level_bpe {
                base_byte_token_id[byte as usize] =
                    lookup(hex_fallback_token(byte).as_bytes());
                continue;
            }
            // A SentencePiece byte-BPE vocab (e.g. a char-level vocab) spells the
            // space byte as `crate::unigram::SPACE_MARKER` (`▁`, U+2581),
            // never GPT-2's own private-alphabet marker (`Ġ`, U+0120,
            // `byte_to_char(b' ')` below) -- and its merges are keyed on
            // `▁`, not `Ġ`. Tried first, ahead of the GPT-2 candidate, so a
            // vocab that happens to also carry an unrelated literal `Ġ`
            // entry (a real, if merge-orphaned, token in a char-level vocab's actual
            // 262144-token vocab, verified against the real checkpoint)
            // never shadows the marker the vocab's own merge rules
            // actually resolve through -- confirmed against
            // `gguf::tests::real_gemma4_vocab_merges_space_into_the_following_word`,
            // which showed every space byte seeded via `Ġ` (id 245237)
            // instead surviving unmerged between every word.
            let space_marker_id = if byte == b' ' && space_marker == SpaceMarker::SentencePiece {
                let mut marker = String::new();
                marker.push(crate::unigram::SPACE_MARKER);
                lookup(marker.as_bytes())
            } else {
                None
            };

            let display = byte_to_char(byte);
            let mut single_char = [0; char::MAX.len_utf8()];
            let token_id = space_marker_id
                .or_else(|| lookup(display.encode_utf8(&mut single_char).as_bytes()))
                .or_else(|| lookup(hex_fallback_token(byte).as_bytes()));
            base_byte_token_id[byte as usize] = token_id;
        }

        let mut merge_ranks = BTreeMap::new();
        for (rank, merge) in merges.iter().enumerate() {
            let mut halves = merge.split(' ');
            let (Some(left), Some(right), None) = (halves.next(), halves.next(), halves.next())
            else {
                return Err(TokenizerError::MalformedMergeRule {
                    index: rank,
                    merge: merge.clone(),
                });
            };
            let unresolved = || TokenizerError::UnresolvedMerge {
                index: rank,
                left: String::from(left),
                right: String::from(right),
            };
            let left_id = lookup(left.as_bytes()).ok_or_else(unresolved)?;
            let right_id = lookup(right.as_bytes()).ok_or_else(unresolved)?;
            let merged_id = token_to_id.find(&tokens, left.as_bytes(), right.as_bytes())
                .ok_or_else(|| TokenizerError::UnresolvedMergeResult {
                    index: rank,
                    merged: format!("{left}{right}"),
                })?;
            merge_ranks.insert(
                (left_id, right_id),
                MergeRule {
                    rank: rank as u32,
                    merged_id,
                },
            );
        }

        Ok(Self {
            id_to_token: tokens,
            id_to_bytes,
            token_to_id,
            merge_ranks,
            scores,
            base_byte_token_id,
            bos_token_id,
            eos_token_id,
            eog_token_ids: eos_token_id.into_iter().collect(),
            unknown_token_id,
            token_types: Vec::new(),
            added_token_trie: AddedTokenNode::default(),
            add_bos_token: None,
            add_eos_token: None,
            space_marker,
            char_level_bpe,
            pre_type: PreType::GroupedDigits,
            ignore_merges: false,
        })
    }

    /// Attaches per-token [`TokenType`] tags (`tokenizer.ggml.token_type`),
    /// and indexes every [`TokenType::Control`]/[`TokenType::UserDefined`]
    /// entry's raw bytes into a trie so
    /// `Vocab::longest_added_token_match` can recognize it literally in
    /// input text -- see [`crate::pipe::encode`]'s added-token pre-pass.
    /// Optional and additive: a [`Vocab`] built without this call behaves
    /// exactly as before (no literal-marker scanning), matching every
    /// existing caller.
    ///
    /// # Errors
    ///
    /// [`TokenizerError::TokenArrayLengthMismatch`] if `token_types.len()`
    /// does not match the token count this vocab was built with.
    pub fn with_token_types(mut self, token_types: Vec<TokenType>) -> Result<Self, TokenizerError> {
        if token_types.len() != self.id_to_token.len() {
            return Err(TokenizerError::TokenArrayLengthMismatch {
                tokens_len: self.id_to_token.len(),
                token_type_len: token_types.len(),
            });
        }
        let mut added_token_trie = AddedTokenNode::default();
        for (token_id, token_type) in token_types.iter().enumerate() {
            if matches!(token_type, TokenType::Control | TokenType::UserDefined) {
                added_token_trie.insert(&self.id_to_bytes[token_id], token_id as u32);
            }
        }
        self.token_types = token_types;
        self.added_token_trie = added_token_trie;
        Ok(self)
    }

    /// Sets the pre-split rule the byte-level path applies
    /// ([`crate::pretokenize::pretokenize`]). `gguf::vocab_from_metadata`
    /// always sets it from `tokenizer.ggml.pre`; a vocab built any other way
    /// ([`Vocab::new`], HF `tokenizer.json`) keeps [`PreType::GroupedDigits`] until
    /// its caller says otherwise.
    #[must_use]
    pub fn with_pre_type(mut self, pre_type: PreType) -> Self {
        self.pre_type = pre_type;
        self
    }

    /// The pre-split rule [`crate::pipe::encode`] applies to this vocab's
    /// byte-level path. Not consulted by the char-level or unigram
    /// paths, which carry their own splitting.
    #[must_use]
    pub fn pre_type(&self) -> PreType {
        self.pre_type
    }

    /// Sets whether a whole pretoken already in the vocab skips merges
    /// (llama.cpp's `ignore_merges` flag, read off `tokenizer.ggml.pre` by
    /// `gguf::vocab_from_metadata`). Every other constructor keeps `false`.
    #[must_use]
    pub fn with_ignore_merges(mut self, ignore_merges: bool) -> Self {
        self.ignore_merges = ignore_merges;
        self
    }

    /// Whether a whole pretoken already in the vocab skips merges.
    #[must_use]
    pub fn ignores_merges(&self) -> bool {
        self.ignore_merges
    }

    /// Attaches the checkpoint's own BOS/EOS auto-add policy
    /// (`tokenizer.ggml.add_bos_token`/`add_eos_token` on GGUF,
    /// `add_bos_token`/`add_eos_token` in a HF `tokenizer_config.json`).
    /// `None` means the source genuinely did not say -- distinct from
    /// `Some(false)`, which means the checkpoint said "do not add this by
    /// default". A caller deciding what to pass
    /// [`crate::pipe::encode_with_bos_eos`] reads [`Vocab::add_bos_token`]/
    /// [`Vocab::eos_token_id`] rather than guessing. Optional and additive,
    /// same shape as [`Vocab::with_token_types`]: a [`Vocab`] that never
    /// calls this reports `None` from both accessors, matching every
    /// existing caller's behavior exactly.
    #[must_use]
    pub fn with_bos_eos_policy(
        mut self,
        add_bos_token: Option<bool>,
        add_eos_token: Option<bool>,
    ) -> Self {
        self.add_bos_token = add_bos_token;
        self.add_eos_token = add_eos_token;
        self
    }

    /// Whether the checkpoint's own metadata says to prepend BOS by
    /// default. `None` when the source (GGUF or HF `tokenizer_config.json`)
    /// carries no opinion at all -- see [`Vocab::with_bos_eos_policy`].
    #[must_use]
    pub fn add_bos_token(&self) -> Option<bool> {
        self.add_bos_token
    }

    /// Whether the checkpoint's own metadata says to append EOS by
    /// default. `None` when the source carries no opinion at all -- see
    /// [`Vocab::with_bos_eos_policy`].
    #[must_use]
    pub fn add_eos_token(&self) -> Option<bool> {
        self.add_eos_token
    }

    /// The [`TokenType`] tag for `token_id`, if this vocab carries them
    /// ([`Vocab::with_token_types`]) and `token_id` is in range.
    #[must_use]
    pub fn token_type(&self, token_id: u32) -> Option<TokenType> {
        self.token_types.get(token_id as usize).copied()
    }

    /// The longest added-token marker ([`Vocab::with_token_types`]'s
    /// `Control`/`UserDefined` entries) whose bytes prefix-match `bytes`,
    /// as `(token_id, matched_byte_length)`. Walks the prebuilt trie one
    /// byte at a time, so this costs `O(longest matching marker's byte
    /// length)`, never a scan of the vocab. `None` when nothing matches at
    /// all (the common case for ordinary text, and always the case for a
    /// vocab that never called [`Vocab::with_token_types`], since its trie
    /// is empty).
    #[must_use]
    pub(crate) fn longest_added_token_match(&self, bytes: &[u8]) -> Option<(u32, usize)> {
        let mut node = &self.added_token_trie;
        let mut longest_match = None;
        for (offset, byte) in bytes.iter().enumerate() {
            let Some(child) = node.children.get(byte) else {
                break;
            };
            node = child;
            if let Some(token_id) = node.token_id {
                longest_match = Some((token_id, offset + 1));
            }
        }
        longest_match
    }

    /// Number of tokens in the vocab.
    #[must_use]
    pub fn len(&self) -> usize {
        self.id_to_token.len()
    }

    /// Whether the vocab has zero tokens.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.id_to_token.is_empty()
    }

    /// The base single-byte token id for a raw byte -- the seed sequence
    /// BPE merging starts from.
    #[must_use]
    pub(crate) fn base_byte_token(&self, byte: u8) -> u32 {
        // built in `new`: every byte has an entry, or construction failed.
        self.base_byte_token_id[byte as usize].unwrap_or(0)
    }

    /// Whether this vocab merges over raw UTF-8 characters rather
    /// than GPT-2 remapped bytes: merges present, and both `▁` and `<0x0A>`
    /// are tokens. Derived once at construction from the vocab itself.
    /// [`crate::pipe::encode`] routes to [`crate::bpe::encode_char_pretoken`]
    /// on this; every other vocab keeps the byte-seeded path unchanged.
    #[must_use]
    pub fn is_char_level_bpe(&self) -> bool {
        self.char_level_bpe
    }

    /// The `<0xXX>` byte-fallback token for `byte` in a char-level vocab,
    /// `None` when the vocab does not carry it.
    #[must_use]
    pub(crate) fn byte_fallback_token(&self, byte: u8) -> Option<u32> {
        self.base_byte_token_id[byte as usize]
    }

    /// The merge rule for an adjacent token id pair, if one exists.
    #[must_use]
    pub(crate) fn merge_rule(&self, left: u32, right: u32) -> Option<(u32, u32)> {
        self.merge_ranks
            .get(&(left, right))
            .map(|rule| (rule.rank, rule.merged_id))
    }

    /// Whether this vocab was built via [`Vocab::new_unigram`] (carries
    /// per-token scores) rather than [`Vocab::new`] (carries merge rules).
    /// [`crate::pipe::encode`]/[`crate::pipe::decode`] read this to select
    /// [`crate::unigram::encode_fragment`] over
    /// [`crate::bpe::encode_pretoken`] -- the vocab's own shape decides,
    /// never a caller flag.
    #[must_use]
    pub fn is_unigram(&self) -> bool {
        !self.scores.is_empty()
    }

    /// Which character this vocab's own tokens spell a literal space with
    /// ([`SpaceMarker`]) -- derived once at construction by probing the
    /// vocab, independent of which constructor built it. [`crate::pipe::decode`]
    /// reads this to decide whether to run [`crate::unigram::unescape`],
    /// replacing a gate on [`Vocab::is_unigram`] that conflated "which
    /// engine built this vocab" with "which alphabet it spells space in" --
    /// A char-level vocab is merges-engine + SentencePiece-space, the cell that
    /// conflation could not represent.
    #[must_use]
    pub(crate) fn space_marker(&self) -> SpaceMarker {
        self.space_marker
    }

    /// The unigram log-probability score for a token id, if this is a
    /// scores-driven vocab. Higher (less negative) means "merge this pair
    /// first" in [`crate::unigram::encode_fragment`]'s greedy loop.
    #[must_use]
    pub(crate) fn token_score(&self, token_id: u32) -> Option<f32> {
        self.scores.get(token_id as usize).copied()
    }

    /// The display-domain string for a token id.
    #[must_use]
    pub fn token_str(&self, token_id: u32) -> Option<&str> {
        self.id_to_token.get(token_id as usize).map(String::as_str)
    }

    /// The merge table as `(left id, right id)` pairs, highest priority
    /// first -- the inverse of the `"left right"` rules [`Vocab::new`]
    /// resolved, so a writer can spell each rule back out with
    /// [`Vocab::token_str`]. `O(n log n)` in the rule count; cold path.
    #[must_use]
    pub fn merge_pairs(&self) -> Vec<(u32, u32)> {
        let mut ranked: Vec<(u32, (u32, u32))> = self
            .merge_ranks
            .iter()
            .map(|(pair, rule)| (rule.rank, *pair))
            .collect();
        ranked.sort_unstable_by_key(|entry| entry.0);
        ranked.into_iter().map(|(_, pair)| pair).collect()
    }

    /// The raw decoded bytes a token id represents.
    #[must_use]
    pub fn token_bytes(&self, token_id: u32) -> Option<&[u8]> {
        self.id_to_bytes.get(token_id as usize).map(Vec::as_slice)
    }

    /// The token id for an exact display-domain string, if present.
    #[must_use]
    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.token_to_id.find(&self.id_to_token, token.as_bytes(), &[])
    }

    #[must_use]
    pub fn bos_token_id(&self) -> Option<u32> {
        self.bos_token_id
    }

    #[must_use]
    pub fn eos_token_id(&self) -> Option<u32> {
        self.eos_token_id
    }

    /// Re-derives the end-of-generation set from the checkpoint alone
    /// ([`crate::eog`]): eos/eot/eom ids, then the tokens the chat template
    /// emits at the tail of its message loop, then the `add`/`remove` token
    /// texts (config wins). Without this call the set is just the EOS id.
    /// Returns what the derivation saw so the caller can flag a gap.
    #[must_use]
    pub fn with_eog_inference(
        mut self,
        eot: Option<u32>,
        eom: Option<u32>,
        chat_template: Option<&str>,
        add: &[String],
        remove: &[String],
    ) -> (Self, crate::eog::EogEvidence) {
        let (ids, evidence) =
            crate::eog::derive_eog_ids(&self, eot, eom, chat_template, add, remove);
        self.eog_token_ids = ids;
        (self, evidence)
    }

    /// Sorted ids that end generation (see [`Vocab::with_eog_inference`]).
    #[must_use]
    pub fn eog_token_ids(&self) -> &[u32] {
        &self.eog_token_ids
    }

    /// Whether `token_id` ends generation; a stop test should use this, not
    /// a comparison against [`Vocab::eos_token_id`].
    #[must_use]
    pub fn is_eog(&self, token_id: u32) -> bool {
        self.eog_token_ids.binary_search(&token_id).is_ok()
    }

    #[must_use]
    pub fn unknown_token_id(&self) -> Option<u32> {
        self.unknown_token_id
    }
}

/// The SentencePiece byte-fallback token spelling for a raw byte
/// (`"<0x1A>"`, uppercase hex, zero-padded) -- the convention llama.cpp's
/// SentencePiece/unigram vocabs (the scores-driven `tokenizer.ggml.model`) use for
/// their base byte alphabet instead of the GPT-2 display alphabet
/// ([`byte_to_char`]). Checked as a fallback so [`Vocab::new`] accepts
/// either family's base-byte spelling.
fn hex_fallback_token(byte: u8) -> String {
    format!("<0x{byte:02X}>")
}

/// A token's raw byte representation: [`parse_hex_fallback_byte`]'s single
/// byte if `token` is a `"<0xXX>"` byte-fallback spelling (its whole point
/// is naming exactly one raw byte, not six literal display chars),
/// otherwise [`decode_display_string`].
fn token_bytes_for(token: &str) -> Vec<u8> {
    match parse_hex_fallback_byte(token) {
        Some(byte) => alloc::vec![byte],
        None => decode_display_string(token),
    }
}

/// Parses a SentencePiece byte-fallback token's spelling ([`hex_fallback_token`]'s
/// `"<0x1A>"` shape) back to the single raw byte it names, if `token`
/// matches that exact shape.
fn parse_hex_fallback_byte(token: &str) -> Option<u8> {
    let hex = token.strip_prefix("<0x")?.strip_suffix('>')?;
    if hex.len() != 2 {
        return None;
    }
    u8::from_str_radix(hex, 16).ok()
}

/// A char-level vocab token's raw bytes: its UTF-8 as spelled (no GPT-2
/// inverse remap, which would turn a literal `é` into byte 0xE9), or the
/// single byte a `<0xXX>` fallback names.
fn char_level_token_bytes(token: &str) -> Vec<u8> {
    match parse_hex_fallback_byte(token) {
        Some(byte) => alloc::vec![byte],
        None => Vec::from(token.as_bytes()),
    }
}

/// Converts a token's display-domain string back to the raw bytes it
/// represents. A char outside the byte-level alphabet (shouldn't occur for
/// well-formed GGUF vocabs, but special/added tokens are free-form) passes
/// through as its own UTF-8 encoding — the same fallback llama.cpp's
/// `token_to_piece` uses for `USER_DEFINED`/`CONTROL` tokens.
fn decode_display_string(token: &str) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(token.len());
    for character in token.chars() {
        match char_to_byte(character) {
            Some(byte) => bytes.push(byte),
            None => {
                let mut buffer = [0u8; 4];
                bytes.extend_from_slice(character.encode_utf8(&mut buffer).as_bytes());
            }
        }
    }
    bytes
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
pub(crate) mod tests {
    use alloc::vec;

    use super::*;
    use crate::byte_level::byte_to_char;

    #[test]
    fn display_index_checks_collisions_and_uses_the_last_duplicate() {
        let words = ["liquid", "costarring", "liquid", "é界", ""].map(String::from);
        let index = DisplayIndex::new(&words);
        assert_eq!(
            DisplayIndex::fingerprint(b"cost", b"arring"),
            DisplayIndex::fingerprint(b"liquid", &[])
        );
        assert_eq!(index.find(&words, b"cost", b"arring"), Some(1));
        assert_eq!(index.find(&words, b"liq", b"uid"), Some(2));
        assert_eq!(index.find(&words, &[], &[]), Some(4));
        assert_eq!(index.find(&words, "é".as_bytes(), "界".as_bytes()), Some(3));
        let only = DisplayIndex::new(&words[..1]);
        assert_eq!(only.find(&words[..1], b"cost", b"arring"), None);
    }

    /// A tiny vocab covering the base 256 byte tokens plus enough merges
    /// to combine "h" + "i" -> "hi", used across this crate's tests.
    pub(crate) fn tiny_vocab() -> Vocab {
        let mut tokens: Vec<String> = (0..=255u8)
            .map(|byte| String::from(byte_to_char(byte)))
            .collect();
        tokens.push(String::from("hi"));
        let mut space_hi = String::new();
        space_hi.push(byte_to_char(b' '));
        space_hi.push_str("hi");
        tokens.push(space_hi);

        let mut merge_space_hi = String::new();
        merge_space_hi.push(byte_to_char(b' '));
        merge_space_hi.push_str(" hi");

        let merges = vec![String::from("h i"), merge_space_hi];
        Vocab::new(tokens, &merges, Some(1), Some(2), None).expect("tiny vocab builds")
    }

    /// A tiny SentencePiece-unigram vocab: all 256 `<0xXX>` byte-fallback
    /// pieces plus a chained-merge case ("▁"+"h" -> "▁h", "h"+"i" -> "hi"
    /// scored higher so it wins the first pass, then "▁"+"hi" -> "▁hi"
    /// scored highest of all) -- used across this crate's unigram tests.
    pub(crate) fn tiny_unigram_vocab() -> Vocab {
        let mut tokens: Vec<String> = (0..=255u8).map(hex_fallback_token).collect();
        let mut scores = vec![0.0f32; tokens.len()];
        for (word, score) in [
            ("\u{2581}", -3.0),
            ("\u{2581}h", -5.0),
            ("hi", -2.0),
            ("\u{2581}hi", -1.0),
        ] {
            tokens.push(String::from(word));
            scores.push(score);
        }
        Vocab::new_unigram(tokens, scores, Some(1), Some(2), None)
            .expect("tiny unigram vocab builds")
    }

    /// A tiny char-level-shaped vocab: merges-driven ([`Vocab::new`], no
    /// scores) but SentencePiece-spelled (`▁` present, hex-fallback byte
    /// alphabet) -- the cell `is_unigram()` could not represent, since
    /// merges-engine + SentencePiece-space are independent axes.
    pub(crate) fn tiny_gemma4_vocab() -> Vocab {
        let mut tokens: Vec<String> = (0..=255u8).map(hex_fallback_token).collect();
        tokens.push(String::from("\u{2581}"));
        tokens.push(String::from("hi"));
        tokens.push(String::from("\u{2581}hi"));

        let merges = vec![String::from("\u{2581} hi")];
        Vocab::new(tokens, &merges, None, None, None).expect("tiny char-level vocab builds")
    }

    #[test]
    fn a_vocab_with_only_eos_has_just_eos_in_its_eog_set() {
        let (vocab, evidence) = tiny_vocab().with_eog_inference(None, None, None, &[], &[]);
        assert_eq!(vocab.eog_token_ids(), &[2]);
        assert!(vocab.is_eog(2));
        assert!(!vocab.is_eog(1));
        assert!(evidence.template_ids.is_empty());
    }

    #[test]
    fn gemma4_shaped_vocab_derives_sentence_piece_space_marker() {
        let vocab = tiny_gemma4_vocab();
        assert!(
            !vocab.is_unigram(),
            "a char-level vocab is merges-driven, not unigram"
        );
        assert_eq!(vocab.space_marker(), SpaceMarker::SentencePiece);
    }

    #[test]
    fn gpt2_shaped_vocab_derives_gpt2_byte_level_space_marker() {
        assert_eq!(tiny_vocab().space_marker(), SpaceMarker::Gpt2ByteLevel);
    }

    #[test]
    fn llama_shaped_vocab_derives_sentence_piece_space_marker() {
        assert_eq!(
            tiny_unigram_vocab().space_marker(),
            SpaceMarker::SentencePiece
        );
    }

    /// A vocab missing one of the 256 base byte tokens must still build --
    /// real HF byte-level BPE vocabs commonly omit rare/control bytes (see
    /// [`Vocab::assemble`]'s own doc, confirmed against the real SmolLM2
    /// checkpoint's `tokenizer.json`), so this is no longer
    /// [`TokenizerError::MissingBaseByteToken`], and [`Vocab::base_byte_token`]
    /// falls back to token id `0` for the byte this fixture omits.
    #[test]
    fn missing_base_byte_token_builds_with_a_fallback_not_an_error() {
        let tokens: Vec<String> = (0..=254u8)
            .map(|byte| String::from(byte_to_char(byte)))
            .collect();
        let vocab = Vocab::new(tokens, &[], None, None, None)
            .expect("a vocab missing byte 255's token still builds");
        assert_eq!(
            vocab.base_byte_token(255),
            0,
            "the missing byte falls back to token id 0"
        );
    }

    #[test]
    fn malformed_merge_rule_is_an_error() {
        let tokens: Vec<String> = (0..=255u8)
            .map(|byte| String::from(byte_to_char(byte)))
            .collect();
        let merges = vec![String::from("only-one-half")];
        let error = Vocab::new(tokens, &merges, None, None, None).expect_err("malformed merge");
        assert!(matches!(
            error,
            TokenizerError::MalformedMergeRule { index: 0, .. }
        ));
    }

    #[test]
    fn unresolved_merge_is_an_error() {
        let tokens: Vec<String> = (0..=255u8)
            .map(|byte| String::from(byte_to_char(byte)))
            .collect();
        let merges = vec![String::from("h nonexistent-token")];
        let error = Vocab::new(tokens, &merges, None, None, None).expect_err("unresolved merge");
        assert!(matches!(
            error,
            TokenizerError::UnresolvedMerge { index: 0, .. }
        ));
    }

    #[test]
    fn unresolved_merge_result_is_an_error() {
        let tokens: Vec<String> = (0..=255u8)
            .map(|byte| String::from(byte_to_char(byte)))
            .collect();
        let merges = vec![String::from("h i")]; // "hi" never added to `tokens`
        let error =
            Vocab::new(tokens, &merges, None, None, None).expect_err("unresolved merge result");
        assert!(matches!(
            error,
            TokenizerError::UnresolvedMergeResult { index: 0, .. }
        ));
    }

    #[test]
    fn tiny_vocab_resolves_its_merges() {
        let vocab = tiny_vocab();
        assert_eq!(vocab.len(), 258);
        assert_eq!(vocab.bos_token_id(), Some(1));
        assert_eq!(vocab.eos_token_id(), Some(2));
    }

    #[test]
    fn merges_driven_vocab_is_not_unigram() {
        assert!(!tiny_vocab().is_unigram());
    }

    #[test]
    fn scores_driven_vocab_is_unigram() {
        let vocab = tiny_unigram_vocab();
        assert!(vocab.is_unigram());
        let hi_id = vocab.token_id("\u{2581}hi").expect("piece exists");
        assert_eq!(vocab.token_score(hi_id), Some(-1.0));
    }

    #[test]
    fn score_array_length_mismatch_is_an_error() {
        let tokens: Vec<String> = (0..=255u8).map(hex_fallback_token).collect();
        let error = Vocab::new_unigram(tokens, vec![0.0; 10], None, None, None)
            .expect_err("length mismatch");
        assert!(matches!(
            error,
            TokenizerError::ScoreArrayLengthMismatch {
                tokens_len: 256,
                scores_len: 10
            }
        ));
    }

    /// A vocab that never calls [`Vocab::with_bos_eos_policy`] reports
    /// `None` from both accessors -- the "the source said nothing" case,
    /// and also every existing caller's behavior before this policy
    /// existed at all.
    #[test]
    fn a_vocab_that_never_sets_bos_eos_policy_reports_none() {
        let vocab = tiny_vocab();
        assert_eq!(vocab.add_bos_token(), None);
        assert_eq!(vocab.add_eos_token(), None);
    }

    /// `Some(false)` must survive round-trip distinctly from `None` --
    /// the whole point of carrying `Option<bool>` instead of a bare `bool`
    /// with a default. If this collapsed to a `bool`, this exact case
    /// (checkpoint explicitly says "do not auto-add EOS") would be
    /// indistinguishable from "the checkpoint never said".
    #[test]
    fn with_bos_eos_policy_preserves_some_false_distinctly_from_none() {
        let vocab = tiny_vocab().with_bos_eos_policy(Some(true), Some(false));
        assert_eq!(vocab.add_bos_token(), Some(true));
        assert_eq!(vocab.add_eos_token(), Some(false));
        assert_ne!(
            vocab.add_eos_token(),
            None,
            "Some(false) must not read back as None"
        );
    }
}
