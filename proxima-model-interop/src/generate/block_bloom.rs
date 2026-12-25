//! A bounded content index per cached entry over its blocks hashed on content alone
//! (`proxima-tensor/specs/prefix-cache-reuse/SPEC.md`).
//!
//! It answers "does this entry probably hold a block with this content
//! anywhere", the question a prompt whose history was squashed asks after its
//! prefix stopped matching; the prefix itself is found by
//! [`super::prefix_trie::PrefixTrie`], which is exact and position-bound.
//! `PromptCache::visit_candidates` reports the answer;
//! moving the rows (the spec) is not built.
//!
//! Hashing is `xxh3` (the workspace's `xxhash-rust`) over the block's token
//! bytes.

use xxhash_rust::xxh3::xxh3_64_with_seed;

const CONTENT_SEED: u64 = 0;

/// Hash whole blocks lazily. Standard blocks fit on the stack. A larger
/// configured block reuses one buffer, regardless of prompt length.
pub(super) fn block_hashes(
    ids: &[u32],
    block_tokens: usize,
) -> impl ExactSizeIterator<Item = u64> + '_ {
    const INLINE_BYTES: usize =
        crate::PromptCacheConfig::standard().block_tokens as usize * size_of::<u32>();
    let mut local = [0u8; INLINE_BYTES];
    let mut spill = Vec::new();
    ids.chunks_exact(block_tokens).map(move |block| {
        let len = size_of_val(block);
        let bytes = if len <= local.len() {
            &mut local[..len]
        } else {
            spill.resize(len, 0);
            &mut spill[..]
        };
        for (dst, token) in bytes.chunks_exact_mut(size_of::<u32>()).zip(block) {
            dst.copy_from_slice(&token.to_le_bytes());
        }
        xxh3_64_with_seed(bytes, CONTENT_SEED)
    })
}

#[cfg(test)]
pub(super) fn content_hashes(ids: &[u32], block_tokens: usize) -> Vec<u64> {
    block_hashes(ids, block_tokens).collect()
}

/// A fingerprint hit is still only a candidate. It proves neither token
/// equality nor that the cached positions are reusable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum BlockFilter {
    Fingerprints(Vec<u64>),
    Bloom(BlockBloom),
}

fn word_budget(bits: u32) -> usize {
    (bits as usize).div_ceil(u64::BITS as usize).max(1)
}

impl BlockFilter {
    pub(super) fn of(ids: &[u32], block_tokens: usize, bits: u32, hashes: u32) -> Self {
        if ids.len() < block_tokens {
            return Self::Fingerprints(Vec::new());
        }
        let blocks = block_hashes(ids, block_tokens);
        if blocks.len() <= word_budget(bits) {
            let mut keys = Vec::with_capacity(blocks.len());
            keys.extend(blocks);
            keys.sort_unstable();
            keys.dedup();
            Self::Fingerprints(keys)
        } else {
            let mut bloom = BlockBloom::new(bits, hashes);
            blocks.for_each(|hash| bloom.insert(hash));
            Self::Bloom(bloom)
        }
    }

    pub(super) fn maybe_contains(&self, hash: u64) -> bool {
        match self {
            Self::Fingerprints(keys) => keys.binary_search(&hash).is_ok(),
            Self::Bloom(bloom) => bloom.maybe_contains(hash),
        }
    }

    pub(super) fn byte_len(&self) -> usize {
        match self {
            Self::Fingerprints(keys) => keys.capacity() * size_of::<u64>(),
            Self::Bloom(bloom) => bloom.byte_len(),
        }
    }
}

/// A fixed-size bloom filter over 64-bit hashes (which are already uniform, so
/// the probes are double hashing over the one value).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct BlockBloom {
    words: Vec<u64>,
    hashes: u32,
}

impl BlockBloom {
    pub(super) fn new(bits: u32, hashes: u32) -> Self {
        Self {
            words: vec![0; word_budget(bits)],
            hashes: hashes.max(1),
        }
    }

    fn bit_count(&self) -> u64 {
        self.words.len() as u64 * 64
    }

    fn probes(&self, hash: u64) -> impl Iterator<Item = u64> + use<> {
        let bits = self.bit_count();
        let step = hash.rotate_left(32) | 1;
        (0..u64::from(self.hashes))
            .map(move |round| hash.wrapping_add(round.wrapping_mul(step)) % bits)
    }

    pub(super) fn insert(&mut self, hash: u64) {
        for bit in self.probes(hash) {
            self.words[(bit / 64) as usize] |= 1 << (bit % 64);
        }
    }

    pub(super) fn maybe_contains(&self, hash: u64) -> bool {
        self.probes(hash)
            .all(|bit| self.words[(bit / 64) as usize] & (1 << (bit % 64)) != 0)
    }

    pub(super) fn byte_len(&self) -> usize {
        self.words.capacity() * size_of::<u64>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_blocks_content_hash_ignores_the_blocks_before_it() {
        let tail: Vec<u32> = (100..108).collect();
        let behind_head: Vec<u32> = (0..8).chain(tail.iter().copied()).collect();
        let behind_other: Vec<u32> = (50..58).chain(tail.iter().copied()).collect();

        let behind_head_hashes = content_hashes(&behind_head, 8);
        let behind_other_hashes = content_hashes(&behind_other, 8);

        assert_eq!(behind_head_hashes[1], behind_other_hashes[1]);
        assert_ne!(behind_head_hashes[0], behind_other_hashes[0]);
    }

    #[test]
    fn only_whole_blocks_are_hashed() {
        assert_eq!(content_hashes(&(0..20).collect::<Vec<u32>>(), 8).len(), 2);
        assert!(content_hashes(&[1, 2, 3], 8).is_empty());
    }

    #[test]
    fn a_bloom_filter_never_forgets_an_inserted_hash() {
        let mut bloom = BlockBloom::new(1024, 4);
        let hashes = content_hashes(&(0..640).collect::<Vec<u32>>(), 64);

        hashes.iter().for_each(|hash| bloom.insert(*hash));

        assert_eq!(hashes.len(), 10);
        assert!(hashes.iter().all(|hash| bloom.maybe_contains(*hash)));
    }

    #[test]
    fn bounded_filter_switches_only_after_the_last_word() {
        let ids = [1, 2, 1, 2, 3, 4];
        let bits = u64::BITS * 2;
        for end in 0..=ids.len() {
            let filter = BlockFilter::of(&ids[..end], 2, bits, 4);
            assert_eq!(filter.byte_len(), (end / 2).min(2) * size_of::<u64>());
            assert_eq!(matches!(filter, BlockFilter::Bloom(_)), end == ids.len());
            assert!(block_hashes(&ids[..end], 2).all(|key| filter.maybe_contains(key)));
            if let BlockFilter::Fingerprints(keys) = filter {
                assert_eq!(keys.len(), usize::from(end >= 2));
            }
        }
    }

    #[test]
    fn inline_and_oversize_hashes_match_little_endian_token_bytes() {
        let standard = crate::PromptCacheConfig::standard().block_tokens as usize;
        for width in [standard, standard + 1] {
            let ids: Vec<u32> = (0..(width * 2 + 1) as u32).collect();
            for (block, key) in ids.chunks_exact(width).zip(block_hashes(&ids, width)) {
                let bytes: Vec<u8> = block.iter().flat_map(|token| token.to_le_bytes()).collect();
                assert_eq!(key, xxh3_64_with_seed(&bytes, CONTENT_SEED));
            }
        }
    }
}
