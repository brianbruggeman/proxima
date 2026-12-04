use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;

use crate::error::TokenizerError;
use crate::grammar::automaton::{Automaton, FORBIDDEN, Limits};
use crate::grammar::machine::{Key, Machine};
use crate::grammar::Grammar;
use crate::vocab::{TokenType, Vocab};

const NONE: u32 = u32::MAX;

#[derive(Default)]
struct TrieNode {
    children: Vec<(u8, u32)>,
    tokens: Vec<u32>,
}

fn admitted(vocab: &Vocab, token: u32) -> bool {
    let typed_out = matches!(
        vocab.token_type(token),
        Some(TokenType::Control | TokenType::Unknown | TokenType::Unused)
    );
    !typed_out && !vocab.is_eog(token)
}

fn build_trie(vocab: &Vocab) -> Vec<TrieNode> {
    let mut trie = vec![TrieNode::default()];
    for token in 0..vocab.len() as u32 {
        let bytes = vocab.token_bytes(token).unwrap_or_default();
        if bytes.is_empty() || !admitted(vocab, token) {
            continue;
        }
        let mut node = 0usize;
        for &byte in bytes {
            node = match trie[node].children.binary_search_by_key(&byte, |entry| entry.0) {
                Ok(at) => trie[node].children[at].1 as usize,
                Err(at) => {
                    trie.push(TrieNode::default());
                    let child = (trie.len() - 1) as u32;
                    trie[node].children.insert(at, (byte, child));
                    child as usize
                }
            };
        }
        trie[node].tokens.push(token);
    }
    trie
}

// every distinct successor key reachable by one token from `key`, and which
// of them each token reaches (NONE when forbidden).
fn successors(machine: &Machine<'_>, trie: &[TrieNode], key: &Key, vocab_len: usize) -> (Vec<Key>, Vec<u32>) {
    let mut keys: Vec<Key> = Vec::new();
    let mut seen: BTreeMap<Key, u32> = BTreeMap::new();
    let mut reach = vec![NONE; vocab_len];
    let mut work = vec![(0usize, key.clone())];
    while let Some((node, current)) = work.pop() {
        for &(byte, child) in &trie[node].children {
            let Some(next) = machine.advance(&current, byte) else { continue };
            let child = child as usize;
            if !trie[child].tokens.is_empty() {
                let local = *seen.entry(next.clone()).or_insert_with(|| {
                    keys.push(next.clone());
                    (keys.len() - 1) as u32
                });
                for &token in &trie[child].tokens {
                    reach[token as usize] = local;
                }
            }
            if !trie[child].children.is_empty() {
                work.push((child, next));
            }
        }
    }
    (keys, reach)
}

// Partition refinement. A class id is stable once issued; a split keeps the
// old id for its first piece and parents the rest, so a state processed
// early can be re-read over the final classes by walking parents.
struct Refiner {
    class_of: Vec<u32>,
    parent: Vec<u32>,
    tables: Vec<Vec<u32>>,
}

impl Refiner {
    fn new(vocab_len: usize) -> Self {
        Self { class_of: vec![0; vocab_len], parent: vec![0], tables: Vec::new() }
    }

    fn refine(&mut self, successor: &[u32]) {
        let before = self.parent.len();
        let mut claimed = vec![false; before];
        let mut pieces: BTreeMap<(u32, u32), u32> = BTreeMap::new();
        for (class, &next) in self.class_of.iter_mut().zip(successor) {
            let old = *class;
            let id = *pieces.entry((old, next)).or_insert_with(|| {
                if claimed[old as usize] {
                    self.parent.push(old);
                    (self.parent.len() - 1) as u32
                } else {
                    claimed[old as usize] = true;
                    old
                }
            });
            *class = id;
        }
        let mut table = vec![FORBIDDEN; self.parent.len()];
        for (&(_, next), &id) in &pieces {
            table[id as usize] = next;
        }
        self.tables.push(table);
    }

    fn transitions(&self) -> Vec<u32> {
        let classes = self.parent.len();
        let mut dense = Vec::with_capacity(self.tables.len() * classes);
        for table in &self.tables {
            for class in 0..classes {
                let mut ancestor = class;
                while ancestor >= table.len() {
                    ancestor = self.parent[ancestor] as usize;
                }
                dense.push(table[ancestor]);
            }
        }
        dense
    }
}

/// Compiles `grammar` over `vocab` into a token-level [`Automaton`],
/// breadth-first from the root state. EOG tokens are allowed only in
/// accepting states; control, unknown and unused tokens and tokens with no
/// bytes are never allowed.
///
/// # Errors
///
/// [`TokenizerError::MissingRootRule`] if `grammar.root` names no rule;
/// [`TokenizerError::StateCap`] past `limits.state_cap` states;
/// [`TokenizerError::TableBudget`] if the tables exceed `limits.table_budget`.
#[must_use = "the automaton or its refusal is the whole result"]
pub fn compile(grammar: &Grammar, vocab: &Vocab, limits: &Limits) -> Result<Automaton, TokenizerError> {
    if grammar.rule(grammar.root).is_none() {
        return Err(TokenizerError::MissingRootRule);
    }
    let machine = Machine::new(grammar, limits.max_depth);
    let trie = build_trie(vocab);
    let vocab_len = vocab.len();
    let start = machine.start();
    let mut ids: BTreeMap<Key, u32> = BTreeMap::from([(start.clone(), 0)]);
    let mut states = vec![start];
    let mut refiner = Refiner::new(vocab_len);
    let mut cursor = 0;
    while cursor < states.len() {
        let key = states[cursor].clone();
        let (keys, reach) = successors(&machine, &trie, &key, vocab_len);
        let mut global = vec![NONE; keys.len()];
        let mut successor = vec![FORBIDDEN; vocab_len];
        for (token, &local) in reach.iter().enumerate() {
            if local == NONE {
                continue;
            }
            if global[local as usize] == NONE {
                global[local as usize] = intern(&mut ids, &mut states, &keys[local as usize], limits)?;
            }
            successor[token] = global[local as usize];
        }
        if key.is_accepting() {
            for &token in vocab.eog_token_ids() {
                if let Some(slot) = successor.get_mut(token as usize) {
                    *slot = cursor as u32;
                }
            }
        }
        refiner.refine(&successor);
        cursor += 1;
    }
    assemble(&refiner, vocab_len, limits)
}

fn intern(ids: &mut BTreeMap<Key, u32>, states: &mut Vec<Key>, key: &Key, limits: &Limits) -> Result<u32, TokenizerError> {
    if let Some(&id) = ids.get(key) {
        return Ok(id);
    }
    if states.len() >= limits.state_cap {
        return Err(TokenizerError::StateCap { cap: limits.state_cap });
    }
    let id = states.len() as u32;
    ids.insert(key.clone(), id);
    states.push(key.clone());
    Ok(id)
}

fn check_budget(bytes: usize, limits: &Limits) -> Result<(), TokenizerError> {
    if bytes > limits.table_budget {
        return Err(TokenizerError::TableBudget { bytes, budget: limits.table_budget });
    }
    Ok(())
}

// The budget is checked twice, on purpose. Stage one prices what is known
// before any table exists, the transition table, the class map and the row
// index (`(states * classes + vocab + states)` u32 words), and refuses before
// the dense table is allocated. The mask rows are only countable after rows
// are deduplicated, so stage two re-checks with their bytes added. Both
// refusals carry the bytes they measured, so the first is the fixed size and
// the second the total.
fn assemble(refiner: &Refiner, vocab_len: usize, limits: &Limits) -> Result<Automaton, TokenizerError> {
    let states = refiner.tables.len();
    let classes = refiner.parent.len();
    let word = core::mem::size_of::<u32>();
    let fixed = states
        .saturating_mul(classes)
        .saturating_add(vocab_len)
        .saturating_add(states)
        .saturating_mul(word);
    check_budget(fixed, limits)?;
    let transitions = refiner.transitions();
    let row_words = vocab_len.div_ceil(64);
    let mut row_ids: BTreeMap<Vec<u64>, u32> = BTreeMap::new();
    let mut rows: Vec<u64> = Vec::new();
    let mut row_of = Vec::with_capacity(states);
    for state in 0..states {
        let mut row = vec![0u64; row_words];
        for (token, &class) in refiner.class_of.iter().enumerate() {
            if transitions[state * classes + class as usize] != FORBIDDEN {
                row[token / 64] |= 1 << (token % 64);
            }
        }
        let next = row_ids.len() as u32;
        let id = *row_ids.entry(row.clone()).or_insert_with(|| {
            rows.extend_from_slice(&row);
            next
        });
        row_of.push(id);
    }
    check_budget(fixed + rows.len() * core::mem::size_of::<u64>(), limits)?;
    Ok(Automaton { classes, class_of: refiner.class_of.clone(), transitions, row_of, rows, row_words })
}
