use alloc::vec::Vec;

use crate::sized;

/// Forbidden-token sentinel in the transition table.
pub(super) const FORBIDDEN: u32 = u32::MAX;

/// Bounds on [`crate::grammar::compile`]. [`Limits::default`] is the build-time
/// sizing ([`crate::sized`]: `GRAMMAR_MAX_DEPTH`, `GRAMMAR_STATE_CAP`,
/// `GRAMMAR_TABLE_BUDGET`), set from the measured json, arithmetic, list and
/// chess tables over a real vocabulary, so a caller who names nothing gets a
/// depth the incumbent's own output needs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits {
    /// Deepest stack kept. A deeper stack is dropped, so the bound only ever
    /// forbids tokens, never admits one the grammar forbids.
    pub max_depth: usize,
    /// Most states the automaton may intern.
    pub state_cap: usize,
    /// Most bytes the tables may take.
    pub table_budget: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_depth: sized::GRAMMAR_MAX_DEPTH,
            state_cap: sized::GRAMMAR_STATE_CAP,
            table_budget: sized::GRAMMAR_TABLE_BUDGET,
        }
    }
}

/// A dense token-level automaton: one state per canonical grammar position,
/// one mask row per distinct allowed-token set. States are `u32`, state 0 is
/// the start. An EOG token is allowed only in an accepting state and steps to
/// that same state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Automaton {
    pub(super) classes: usize,
    pub(super) class_of: Vec<u32>,
    pub(super) transitions: Vec<u32>,
    pub(super) row_of: Vec<u32>,
    pub(super) rows: Vec<u64>,
    pub(super) row_words: usize,
}

impl Automaton {
    #[must_use]
    pub fn state_count(&self) -> usize {
        self.row_of.len()
    }

    #[must_use]
    pub fn class_count(&self) -> usize {
        self.classes
    }

    #[must_use]
    pub fn row_count(&self) -> usize {
        self.rows.len().checked_div(self.row_words).unwrap_or(0)
    }

    /// The class `token` collapsed into: tokens in one class have the same
    /// successor in every state.
    #[must_use]
    pub fn class_of(&self, token: u32) -> Option<u32> {
        self.class_of.get(token as usize).copied()
    }

    /// The successor of `state` on `token`, or `None` when the grammar
    /// forbids it there. Two indexed loads, no allocation.
    #[must_use]
    pub fn step(&self, state: u32, token: u32) -> Option<u32> {
        let class = *self.class_of.get(token as usize)? as usize;
        let next = *self.transitions.get((state as usize) * self.classes + class)?;
        (next != FORBIDDEN).then_some(next)
    }

    /// The mask row of `state`; states with equal masks share a row.
    #[must_use]
    pub fn row_of(&self, state: u32) -> Option<u32> {
        self.row_of.get(state as usize).copied()
    }

    /// Every distinct mask row, row-major, [`Automaton::row_words`] words
    /// each. Bit `token % 64` of word `token / 64` is set when `token` is
    /// allowed.
    #[must_use]
    pub fn rows(&self) -> &[u64] {
        &self.rows
    }

    #[must_use]
    pub fn row_words(&self) -> usize {
        self.row_words
    }

    /// One mask row by index, as returned by [`Automaton::row_of`].
    #[must_use]
    pub fn row(&self, row: u32) -> Option<&[u64]> {
        let start = (row as usize).checked_mul(self.row_words)?;
        self.rows.get(start..start + self.row_words)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // the defaults are the sizing file's values, which are the measured json
    // depth-12 table rounded up to the next power of two (840.md, 840.3b)
    #[test]
    fn default_limits_are_the_measured_json_depth_twelve_sizing() {
        let limits = Limits::default();

        assert_eq!(limits.max_depth, 12);
        assert_eq!(limits.state_cap, 131_072);
        assert_eq!(limits.table_budget, 268_435_456);
        assert!(limits.state_cap > 100_686, "json at depth 12 interns 100686 states");
        assert!(limits.table_budget > 192_163_248, "json at depth 12 takes 192163248 bytes");
    }
}
