//! The cache stage of the entry: the lowered program kept between plans, so planning the same
//! program again under the same facts and bind inputs runs no [`bind_and_lower`](crate::bind_plan::bind_and_lower).
//!
//! It sits between the front ([`lower_under`](crate::backend::lower_under)) and the driver match,
//! so every engine reads it. Like the Metal uniform-buffer cache (`metal::UNIFORM_BUFFERS`,
//! `resident_nocopy_cache.rs`) it is a thread-local `RefCell`: one owner, no lock. It is bounded
//! to [`LOWERED_CACHE_ENTRIES`](crate::sized::LOWERED_CACHE_ENTRIES), least recently used out
//! first. A refused block contract is never kept.

use alloc::borrow::Cow;
use alloc::vec::Vec;
use core::cell::RefCell;

use proxima_numeric::{NumericFormat, NumericPolicy};
use proxima_tensor::{Executes, NodeId, Op, QuantizedBlock};

use crate::bind_plan::Lowered;
use crate::block_contract::BlockContractError;
use crate::config::DenseMmaInputLayout;
use crate::sized::LOWERED_CACHE_ENTRIES;

/// Everything `lower_for` reads: the program, symbols, requested outputs, each block's format
/// and element count (all the bind and the block contract read of a block), the numeric policy,
/// the layout, the fusion knobs, the activation storage, the placed nodes and the facts.
pub(crate) struct LoweredKey<'program, 'a> {
    pub(crate) program: &'program [Op],
    pub(crate) symbols: &'a [u64],
    pub(crate) blocks: &'a [QuantizedBlock<'a>],
    pub(crate) outputs: &'a [NodeId],
    pub(crate) placed: Option<&'a [NodeId]>,
    pub(crate) policy: LoweringPolicy,
}

#[derive(PartialEq)]
pub(crate) struct LoweringPolicy {
    pub(crate) numeric: NumericPolicy,
    pub(crate) layout: Option<DenseMmaInputLayout>,
    pub(crate) fusion: (bool, Option<bool>),
    pub(crate) activation_storage: Option<NumericFormat>,
    pub(crate) facts: Executes,
}

type BlockShape = (Option<NumericFormat>, usize);

struct StoredKey {
    program: Vec<Op>,
    symbols: Vec<u64>,
    blocks: Vec<BlockShape>,
    outputs: Vec<NodeId>,
    placed: Option<Vec<NodeId>>,
    policy: LoweringPolicy,
}

fn shape(block: &QuantizedBlock<'_>) -> Option<BlockShape> {
    Some((block.format(), block.element_count().ok()?))
}

impl LoweredKey<'_, '_> {
    fn matches(&self, stored: &StoredKey) -> bool {
        self.blocks.len() == stored.blocks.len()
            && self.program.len() == stored.program.len()
            && self.symbols == stored.symbols
            && self.outputs == stored.outputs
            && self.placed == stored.placed.as_deref()
            && self.policy == stored.policy
            && self.program == stored.program
            && self
                .blocks
                .iter()
                .zip(&stored.blocks)
                .all(|(block, &expected)| shape(block) == Some(expected))
    }

    // Only a successful miss needs ownership. Never retain the weight buffers.
    fn into_stored(self) -> Option<StoredKey> {
        let mut blocks = Vec::with_capacity(self.blocks.len());
        for block in self.blocks {
            blocks.push(shape(block)?);
        }
        Some(StoredKey {
            program: self.program.to_vec(),
            symbols: self.symbols.to_vec(),
            outputs: self.outputs.to_vec(),
            placed: self.placed.map(<[NodeId]>::to_vec),
            blocks,
            policy: self.policy,
        })
    }
}

struct Entry {
    key: StoredKey,
    // `None` when the lowering ran over the program as given
    narrowed: Option<Vec<Op>>,
    lowered: Lowered,
}

thread_local! {
    static LOWERED: RefCell<Vec<Entry>> = const { RefCell::new(Vec::new()) };
}

/// Borrow inputs for lookup. Malformed block shapes always run uncached.
///
/// # Errors
/// Whatever `lower` returns; an error is not kept.
pub(crate) fn through<'program>(
    key: LoweredKey<'program, '_>,
    lower: impl FnOnce() -> Result<(Cow<'program, [Op]>, Lowered), BlockContractError>,
) -> Result<(Cow<'program, [Op]>, Lowered), BlockContractError> {
    if let Some(hit) = recall(&key) {
        return Ok(hit);
    }
    let (narrowed, lowered) = lower()?;
    let Some(key) = key.into_stored() else {
        return Ok((narrowed, lowered));
    };
    let owned = match &narrowed {
        Cow::Borrowed(_) => None,
        Cow::Owned(ops) => Some(ops.clone()),
    };
    remember(key, owned, &lowered);
    Ok((narrowed, lowered))
}

fn recall<'program>(key: &LoweredKey<'program, '_>) -> Option<(Cow<'program, [Op]>, Lowered)> {
    LOWERED.with(|cache| {
        let mut entries = cache.borrow_mut();
        let position = entries.iter().rposition(|entry| key.matches(&entry.key))?;
        entries[position..].rotate_left(1);
        let entry = entries.last()?;
        let narrowed = entry
            .narrowed
            .as_ref()
            .map_or(Cow::Borrowed(key.program), |ops| Cow::Owned(ops.clone()));
        Some((narrowed, entry.lowered.clone()))
    })
}

fn remember(key: StoredKey, narrowed: Option<Vec<Op>>, lowered: &Lowered) {
    let entry = Entry {
        key,
        narrowed,
        lowered: lowered.clone(),
    };
    LOWERED.with(|cache| {
        let mut entries = cache.borrow_mut();
        if entries.len() >= LOWERED_CACHE_ENTRIES {
            entries.remove(0);
        }
        entries.push(entry);
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lookup_uses_block_shape_and_policy_without_retaining_data() {
        let mut key = LoweredKey {
            program: &[],
            symbols: &[1],
            blocks: &[QuantizedBlock::from(&[1., 2.][..])],
            outputs: &[],
            placed: None,
            policy: LoweringPolicy {
                numeric: NumericPolicy::bit_exact(),
                layout: None,
                fusion: (true, None),
                activation_storage: None,
                facts: Executes::CPU,
            },
        };
        let stored = LoweredKey {
            policy: LoweringPolicy { ..key.policy },
            ..key
        }
        .into_stored()
        .unwrap();
        let replacement = [QuantizedBlock::from(&[3., 4.][..])];
        key.blocks = &replacement;
        assert!(key.matches(&stored));
        key.placed = Some(&[]);
        assert!(!key.matches(&stored));
        key.placed = None;
        key.symbols = &[2];
        assert!(!key.matches(&stored));
        key.symbols = &[1];
        key.policy.fusion.0 = false;
        assert!(!key.matches(&stored));
        key.policy.fusion.0 = true;
        assert!(key.matches(&stored));
        let resized = [QuantizedBlock::from(&[1.][..])];
        key.blocks = &resized;
        assert!(!key.matches(&stored));
        key.blocks = &[];
        assert!(!key.matches(&stored));
    }
}
