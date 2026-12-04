//! The flat grammar rule IR every surface syntax lowers into.
//!
//! A [`Grammar`] is a list of [`Rule`]s; a rule is alternatives; an
//! alternative is a sequence of [`Element`]s, each a character class or a
//! reference to another rule. Groups and repetitions are already desugared
//! into synthesized rules, so nothing here nests. This is the grammar's own
//! description, not a compute IR: a later stage compiles it to a token-level
//! automaton. [`lower_gbnf`] is the first surface syntax lowered into it.

mod automaton;
mod compile;
mod gbnf;
mod left_recursion;
mod machine;

use alloc::string::String;
use alloc::vec::Vec;

pub use automaton::{Automaton, Limits};
pub use compile::compile;
pub use gbnf::lower_gbnf;

/// Index of a rule in [`Grammar::rules`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RuleId(pub u32);

/// An inclusive range of Unicode code points. A single character is `lo == hi`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CharRange {
    pub lo: u32,
    pub hi: u32,
}

/// A character class: matches a code point inside any range, or outside all
/// of them when `negated`. `.` is `negated` with no ranges.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CharSet {
    pub negated: bool,
    pub ranges: Vec<CharRange>,
}

impl CharSet {
    #[must_use]
    pub fn matches(&self, code_point: u32) -> bool {
        let inside = self
            .ranges
            .iter()
            .any(|range| range.lo <= code_point && code_point <= range.hi);
        inside != self.negated
    }

    /// How much of `lo..=hi` this class matches.
    pub(crate) fn coverage(&self, lo: u32, hi: u32) -> Coverage {
        let mut spans: Vec<(u32, u32)> = self.ranges.iter().map(|range| (range.lo, range.hi)).collect();
        spans.sort_unstable();
        let any = spans.iter().any(|&(start, end)| start <= hi && lo <= end);
        let mut next = Some(lo);
        for (start, end) in spans {
            match next {
                Some(from) if start <= from && end >= from => next = end.checked_add(1),
                _ => {}
            }
        }
        let all = next.is_none_or(|from| from > hi);
        if self.negated {
            Coverage::of(!all, !any)
        } else {
            Coverage::of(any, all)
        }
    }
}

/// How much of a code point interval a [`CharSet`] matches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Coverage {
    None,
    Partial,
    All,
}

impl Coverage {
    fn of(any: bool, all: bool) -> Self {
        match (any, all) {
            (_, true) => Self::All,
            (true, false) => Self::Partial,
            (false, false) => Self::None,
        }
    }
}

/// One step of an alternative.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Element {
    Chars(CharSet),
    Rule(RuleId),
}

/// A named rule; the empty alternative `[]` matches the empty string.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rule {
    pub name: String,
    pub alternatives: Vec<Vec<Element>>,
}

/// A lowered grammar. Every [`Element::Rule`] in it names a defined rule and
/// no rule is left-recursive, which the lowering guarantees.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Grammar {
    pub rules: Vec<Rule>,
    pub root: RuleId,
}

impl Grammar {
    #[must_use]
    pub fn rule(&self, id: RuleId) -> Option<&Rule> {
        self.rules.get(id.0 as usize)
    }

    #[must_use]
    pub fn rule_named(&self, name: &str) -> Option<&Rule> {
        self.rules.iter().find(|rule| rule.name == name)
    }
}
