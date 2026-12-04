//! The character-level engine: llama.cpp-style stacks over the rule IR
//! (`llama-grammar.cpp`, `llama_grammar_advance_stack`), plus the partial
//! UTF-8 decode a token boundary can leave behind. A state of the compiled
//! automaton is one [`Key`].

use alloc::collections::BTreeSet;
use alloc::rc::Rc;
use alloc::vec;
use alloc::vec::Vec;

use crate::grammar::{Coverage, Element, Grammar, RuleId};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Pos {
    rule: u32,
    alt: u32,
    elem: u32,
}

type Stack = Vec<Pos>;
type StackSet = BTreeSet<Stack>;

const MAX_CODE_POINT: u32 = 0x10_FFFF;
const MIN_FOR_LENGTH: [u32; 4] = [0, 0x80, 0x800, 0x1_0000];

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord)]
struct Utf8 {
    acc: u32,
    remaining: u8,
    total: u8,
    // every completion of the prefix leads to the same stacks, which were
    // already advanced when the lead byte was read; only the count of
    // continuation bytes is left, so `acc` and `total` are zero and equal
    // prefixes of any lead byte are one key
    settled: bool,
}

enum Fed {
    Invalid,
    Settled,
    Pending(Utf8),
    Char(u32),
}

impl Utf8 {
    fn feed(self, byte: u8) -> Fed {
        if self.settled {
            if byte & 0xC0 != 0x80 {
                return Fed::Invalid;
            }
            return match self.remaining {
                1 => Fed::Settled,
                _ => Fed::Pending(Self { remaining: self.remaining - 1, ..self }),
            };
        }
        if self.remaining == 0 {
            return match byte {
                0x00..=0x7F => Fed::Char(u32::from(byte)),
                0xC2..=0xDF => Self::open(byte & 0x1F, 1),
                0xE0..=0xEF => Self::open(byte & 0x0F, 2),
                0xF0..=0xF4 => Self::open(byte & 0x07, 3),
                _ => Fed::Invalid,
            };
        }
        if byte & 0xC0 != 0x80 {
            return Fed::Invalid;
        }
        let acc = (self.acc << 6) | u32::from(byte & 0x3F);
        if self.remaining > 1 {
            return Fed::Pending(Self { acc, remaining: self.remaining - 1, ..self });
        }
        let long_enough = acc >= MIN_FOR_LENGTH[usize::from(self.total)];
        if long_enough && char::from_u32(acc).is_some() {
            Fed::Char(acc)
        } else {
            Fed::Invalid
        }
    }

    fn open(acc: u8, remaining: u8) -> Fed {
        Fed::Pending(Self { acc: u32::from(acc), remaining, total: remaining, settled: false })
    }
}

/// A canonical automaton state: the set of live stacks and the pending
/// UTF-8 prefix.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Key {
    stacks: Rc<StackSet>,
    utf8: Utf8,
}

impl Key {
    pub(super) fn is_accepting(&self) -> bool {
        self.utf8.remaining == 0 && self.stacks.contains(&Vec::new())
    }
}

pub(super) struct Machine<'g> {
    grammar: &'g Grammar,
    max_depth: usize,
}

impl<'g> Machine<'g> {
    pub(super) fn new(grammar: &'g Grammar, max_depth: usize) -> Self {
        Self { grammar, max_depth }
    }

    pub(super) fn start(&self) -> Key {
        let alternatives = self.grammar.rule(self.grammar.root).map_or(0, |rule| rule.alternatives.len());
        let mut stacks = StackSet::new();
        for alt in 0..alternatives {
            let pos = Pos { rule: self.grammar.root.0, alt: alt as u32, elem: 0 };
            self.expand(vec![pos], &mut stacks);
        }
        Key { stacks: Rc::new(stacks), utf8: Utf8::default() }
    }

    /// Feeds one byte; `None` when the byte can never be part of an
    /// accepted string from `key`.
    pub(super) fn advance(&self, key: &Key, byte: u8) -> Option<Key> {
        match key.utf8.feed(byte) {
            Fed::Invalid => None,
            Fed::Settled => Some(Key { stacks: Rc::clone(&key.stacks), utf8: Utf8::default() }),
            Fed::Pending(utf8) if utf8.settled => Some(Key { stacks: Rc::clone(&key.stacks), utf8 }),
            Fed::Pending(utf8) => self.pend(key, utf8),
            Fed::Char(code_point) => {
                let stacks = self.step_char(&key.stacks, code_point);
                (!stacks.is_empty()).then(|| Key { stacks: Rc::new(stacks), utf8: Utf8::default() })
            }
        }
    }

    // A partial UTF-8 sequence is refused when no live stack could finish it
    // (`llama_grammar_match_partial_char`), which keeps a dead state per lead
    // byte out of the table. When every live stack top treats the whole span
    // of code points the prefix can still become alike, the stacks are
    // advanced now and only the continuation count is kept: a negated class
    // would otherwise intern one state per distinct prefix, tens of
    // thousands over the 3 and 4 byte leads.
    fn pend(&self, key: &Key, utf8: Utf8) -> Option<Key> {
        let shift = 6 * u32::from(utf8.remaining);
        let low = (utf8.acc << shift).max(MIN_FOR_LENGTH[usize::from(utf8.total)]);
        let high = ((utf8.acc << shift) | ((1 << shift) - 1)).min(MAX_CODE_POINT);
        if low > high {
            return None;
        }
        let mut seen_all = false;
        for stack in key.stacks.iter() {
            let element = stack
                .last()
                .and_then(|&top| self.alternative(top).and_then(|alt| alt.get(top.elem as usize)));
            if let Some(Element::Chars(set)) = element {
                match set.coverage(low, high) {
                    Coverage::None => {}
                    Coverage::All => seen_all = true,
                    Coverage::Partial => return Some(Key { stacks: Rc::clone(&key.stacks), utf8 }),
                }
            }
        }
        if !seen_all {
            return None;
        }
        let stacks = self.step_char(&key.stacks, low);
        let settled = Utf8 { acc: 0, remaining: utf8.remaining, total: 0, settled: true };
        (!stacks.is_empty()).then(|| Key { stacks: Rc::new(stacks), utf8: settled })
    }

    fn alternative(&self, pos: Pos) -> Option<&'g [Element]> {
        let rule = self.grammar.rule(RuleId(pos.rule))?;
        rule.alternatives.get(pos.alt as usize).map(Vec::as_slice)
    }

    fn step_char(&self, stacks: &StackSet, code_point: u32) -> StackSet {
        let mut next = StackSet::new();
        for stack in stacks {
            let Some(&top) = stack.last() else { continue };
            let element = self.alternative(top).and_then(|alt| alt.get(top.elem as usize));
            if let Some(Element::Chars(set)) = element
                && set.matches(code_point)
            {
                let mut moved = stack.clone();
                if let Some(last) = moved.last_mut() {
                    last.elem += 1;
                }
                self.expand(moved, &mut next);
            }
        }
        next
    }

    // Normalises a stack until its top is a char class or it is empty
    // (complete). A reference in last position is a tail call: no return
    // frame is pushed, so right recursion (star loops) keeps a constant depth.
    fn expand(&self, start: Stack, out: &mut StackSet) {
        let mut work = vec![start];
        while let Some(mut stack) = work.pop() {
            loop {
                let Some(&top) = stack.last() else {
                    out.insert(stack);
                    break;
                };
                let Some(alt) = self.alternative(top) else { break };
                let Some(element) = alt.get(top.elem as usize) else {
                    stack.pop();
                    continue;
                };
                match element {
                    Element::Chars(_) => {
                        if stack.len() <= self.max_depth {
                            out.insert(stack);
                        }
                        break;
                    }
                    Element::Rule(target) => {
                        stack.pop();
                        if (top.elem as usize) + 1 < alt.len() {
                            stack.push(Pos { elem: top.elem + 1, ..top });
                        }
                        let alternatives = self.grammar.rule(*target).map_or(0, |rule| rule.alternatives.len());
                        for choice in 0..alternatives {
                            let mut branch = stack.clone();
                            branch.push(Pos { rule: target.0, alt: choice as u32, elem: 0 });
                            work.push(branch);
                        }
                        break;
                    }
                }
            }
        }
    }
}
