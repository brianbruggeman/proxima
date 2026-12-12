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
use crate::config::{DenseMmaInputLayout, RuntimeConfig};
use crate::sized::LOWERED_CACHE_ENTRIES;

/// Everything `lower_for` reads: the program, symbols, requested outputs, each block's format
/// and element count (all the bind and the block contract read of a block), the numeric policy,
/// the layout, the fusion knobs, the activation storage, the placed nodes and the facts.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct LoweredKey {
    pub(crate) program: Vec<Op>,
    pub(crate) symbols: Vec<u64>,
    pub(crate) blocks: Vec<(Option<NumericFormat>, usize)>,
    pub(crate) outputs: Vec<NodeId>,
    pub(crate) numeric: NumericPolicy,
    pub(crate) layout: Option<DenseMmaInputLayout>,
    pub(crate) fusion: (bool, Option<bool>),
    pub(crate) activation_storage: Option<NumericFormat>,
    pub(crate) placed: Option<Vec<NodeId>>,
    pub(crate) facts: Executes,
}

/// A block's format and element count, or `None` when the count is malformed: that plan is
/// refused by the contract and runs uncached.
pub(crate) fn block_shapes(
    blocks: &[QuantizedBlock<'_>],
) -> Option<Vec<(Option<NumericFormat>, usize)>> {
    blocks
        .iter()
        .map(|block| {
            block
                .element_count()
                .ok()
                .map(|count| (block.format(), count))
        })
        .collect()
}

struct Entry {
    key: LoweredKey,
    // `None` when the lowering ran over the program as given
    narrowed: Option<Vec<Op>>,
    lowered: Lowered,
}

thread_local! {
    static LOWERED: RefCell<Vec<Entry>> = const { RefCell::new(Vec::new()) };
}

/// Returns the cached lowering for `key`, or runs `lower` and keeps an `Ok` result. A `None` key
/// runs `lower` uncached.
///
/// # Errors
/// Whatever `lower` returns; an error is not kept.
pub(crate) fn through<'program>(
    key: Option<LoweredKey>,
    program: &'program [Op],
    lower: impl FnOnce() -> Result<(Cow<'program, [Op]>, Lowered), BlockContractError>,
) -> Result<(Cow<'program, [Op]>, Lowered), BlockContractError> {
    let Some(key) = key else {
        return lower();
    };
    if let Some(hit) = recall(&key, program) {
        return Ok(hit);
    }
    let (narrowed, lowered) = lower()?;
    let owned = match &narrowed {
        Cow::Borrowed(_) => None,
        Cow::Owned(ops) => Some(ops.clone()),
    };
    remember(key, owned, &lowered);
    Ok((narrowed, lowered))
}

fn recall<'program>(
    key: &LoweredKey,
    program: &'program [Op],
) -> Option<(Cow<'program, [Op]>, Lowered)> {
    LOWERED.with(|cache| {
        let mut entries = cache.borrow_mut();
        let position = entries.iter().position(|entry| entry.key == *key)?;
        let entry = entries.remove(position);
        let narrowed = entry
            .narrowed
            .as_ref()
            .map_or(Cow::Borrowed(program), |ops| Cow::Owned(ops.clone()));
        let hit = (narrowed, entry.lowered.clone());
        entries.push(entry);
        Some(hit)
    })
}

fn remember(key: LoweredKey, narrowed: Option<Vec<Op>>, lowered: &Lowered) {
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

impl crate::backend::Driver {
    /// The policy this driver's executes bind under: a CPU plan quantizes activations unless the
    /// plan is exact, as the evaluators state it, and a GPU driver binds under `numeric` as given.
    /// The entry lowers and seeds under this one policy, so the first execute's bind key equals
    /// the entry's and takes the lowering.
    pub(crate) fn under(self, numeric: NumericPolicy, exact: bool) -> NumericPolicy {
        match self {
            Self::Cpu => numeric.with_activation_quantization(!exact),
            Self::Gpu(_) => numeric,
        }
    }

    /// [`Self::under`] for a configured plan's numeric policy and exactness.
    pub(crate) fn for_config(self, config: &RuntimeConfig) -> NumericPolicy {
        self.under(config.numeric, config.exact_activations)
    }
}
