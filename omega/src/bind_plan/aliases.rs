//! Resolve repeated graph names to the current step's borrowed values.

use alloc::{collections::BTreeMap, vec::Vec};
use core::ops::Range;
use proxima_tensor::{NodeId, Op};

/// A program's duplicate names. Only node IDs survive compilation.
#[derive(Default)]
pub struct AliasIndex {
    groups: BTreeMap<NodeId, Range<usize>>,
    members: Vec<NodeId>,
}

impl AliasIndex {
    /// Build the index on the first substitution. Ordinary steps without
    /// substitutions skip both name indexing and allocation.
    pub fn bind_cached<'a, T>(
        cache: &'a core::cell::OnceCell<Self>,
        program: &[Op],
        sources: &'a BTreeMap<NodeId, T>,
    ) -> Bindings<'a, T> {
        static EMPTY: AliasIndex = AliasIndex {
            groups: BTreeMap::new(),
            members: Vec::new(),
        };
        let index = if sources.is_empty() {
            &EMPTY
        } else {
            cache.get_or_init(|| Self::compile(program))
        };
        index.bind(sources)
    }

    /// Index named nodes once, in ascending ID order within each group.
    #[must_use]
    pub fn compile(program: &[Op]) -> Self {
        Self::from_names(
            program.iter().enumerate().filter_map(|(position, op)| {
                Some((op.name()?.as_bytes(), NodeId(position as u32)))
            }),
        )
    }

    fn from_names<'a>(names: impl Iterator<Item = (&'a [u8], NodeId)>) -> Self {
        let mut sorted = Vec::new();
        sorted.extend(names);
        sorted.sort_unstable();
        let mut index = Self::default();
        for group in sorted
            .chunk_by(|a, b| a.0 == b.0)
            .filter(|group| group.len() > 1)
        {
            let start = index.members.len();
            let end = start + group.len();
            for &(_, id) in group {
                index.groups.insert(id, start..end);
                index.members.push(id);
            }
        }
        index
    }

    /// Exact bindings win. An unbound duplicate takes the lowest bound ID
    /// in its group, matching an ascending source walk with first-write wins.
    pub fn bind<'a, T>(&'a self, sources: &'a BTreeMap<NodeId, T>) -> Bindings<'a, T> {
        Bindings {
            index: self,
            sources,
        }
    }
}

/// A step view over the index. Values can change without rebuilding the plan.
pub struct Bindings<'a, T> {
    index: &'a AliasIndex,
    sources: &'a BTreeMap<NodeId, T>,
}

impl<'a, T> Bindings<'a, T> {
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.sources.is_empty()
    }

    #[must_use]
    pub fn get(&self, id: &NodeId) -> Option<&'a T> {
        self.sources.get(id).or_else(|| {
            let group = self.index.groups.get(id)?;
            self.index.members[group.start..group.end]
                .iter()
                .find_map(|other| self.sources.get(other))
        })
    }

    /// Each effective binding once, without duplicating any payload.
    pub fn entries(&self) -> impl Iterator<Item = (&NodeId, &T)> {
        let aliases = if self.is_empty() {
            &[][..]
        } else {
            &self.index.members[..]
        };
        self.sources.iter().chain(aliases.iter().filter_map(|id| {
            if self.sources.contains_key(id) {
                return None;
            }
            Some((id, self.get(id)?))
        }))
    }

    /// Return the one bound operand. Repeated reads of the same node count
    /// once. On ambiguity report the lowest bound ID for stable diagnostics.
    pub fn unique(&self, operands: impl Iterator<Item = NodeId>) -> Result<Option<&'a T>, NodeId> {
        if self.is_empty() {
            return Ok(None);
        }
        let mut found = None;
        let mut conflict = false;
        for id in operands {
            if let Some(value) = self.get(&id) {
                if let Some((prior, _)) = found {
                    conflict |= prior != id;
                    if prior <= id {
                        continue;
                    }
                }
                found = Some((id, value));
            }
        }
        match found {
            Some((id, _)) if conflict => Err(id),
            Some((_, value)) => Ok(Some(value)),
            None => Ok(None),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_bindings_win_and_unbound_duplicates_follow_the_first_source() {
        let index = AliasIndex::from_names(
            [
                (&b"w"[..], NodeId(7)),
                (b"w", NodeId(1)),
                (b"w", NodeId(2)),
                (b"v", NodeId(5)),
            ]
            .into_iter(),
        );
        let sources = BTreeMap::from([(NodeId(7), 70), (NodeId(2), 20), (NodeId(9), 90)]);
        let view = index.bind(&sources);
        assert!(
            view.get(&NodeId(1))
                .is_some_and(|v| core::ptr::eq(v, &sources[&NodeId(2)]))
        );
        assert_eq!(view.get(&NodeId(7)), Some(&70));
        assert_eq!(view.get(&NodeId(5)), None);
        assert_eq!(view.entries().count(), 4);
        assert_eq!(
            view.unique([NodeId(7), NodeId(7)].into_iter()),
            Ok(Some(&70))
        );
        assert_eq!(
            view.unique([NodeId(9), NodeId(7), NodeId(1)].into_iter()),
            Err(NodeId(1))
        );
        let next = BTreeMap::from([(NodeId(7), 71)]);
        assert_eq!(index.bind(&next).get(&NodeId(1)), Some(&71));
        assert_eq!(
            index.bind(&BTreeMap::<_, usize>::new()).entries().count(),
            0
        );
    }
}
