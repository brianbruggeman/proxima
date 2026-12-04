//! GBNF text to the rule IR. The grammar semantics follow llama.cpp's
//! `llama_grammar_parser` (`src/llama-grammar.cpp:439-700`), whose repetition
//! desugaring and rule numbering are reproduced so rule counts agree.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;

use crate::error::TokenizerError;
use crate::grammar::left_recursion;
use crate::grammar::{CharRange, CharSet, Element, Grammar, Rule, RuleId};
use crate::sized::MAX_GRAMMAR_REPETITION;

type Alternatives = Vec<Vec<Element>>;

/// Lowers GBNF `text` into the flat [`Grammar`] IR. `triggers` are the lazy
/// sampler's trigger patterns; a non-empty slice is refused because this IR
/// constrains from the first token.
///
/// # Errors
///
/// [`TokenizerError::Syntax`], [`TokenizerError::UndefinedRule`],
/// [`TokenizerError::MissingRootRule`], [`TokenizerError::LeftRecursion`],
/// [`TokenizerError::RepetitionTooLarge`], [`TokenizerError::TokenTerminal`]
/// or [`TokenizerError::LazyGrammar`].
#[must_use = "the lowered grammar or its refusal is the whole result"]
pub fn lower_gbnf(text: &str, triggers: &[&str]) -> Result<Grammar, TokenizerError> {
    if !triggers.is_empty() {
        return Err(TokenizerError::LazyGrammar {
            triggers: triggers.len(),
        });
    }
    let mut parser = Parser::new(text);
    parser.parse_all()?;
    parser.finish()
}

struct Sequence {
    items: Vec<Element>,
    unit_start: usize,
    weight: u64,
}

impl Sequence {
    fn begin_unit(&mut self) {
        self.unit_start = self.items.len();
        self.weight = 1;
    }
}

struct Parser<'a> {
    src: &'a [u8],
    ids: BTreeMap<String, u32>,
    names: Vec<String>,
    rules: Vec<Option<Alternatives>>,
}

fn is_digit(byte: u8) -> bool {
    byte.is_ascii_digit()
}

fn is_word(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'-'
}

fn syntax(offset: usize, expected: &'static str) -> TokenizerError {
    TokenizerError::Syntax { offset, expected }
}

impl<'a> Parser<'a> {
    fn new(text: &'a str) -> Self {
        Self {
            src: text.as_bytes(),
            ids: BTreeMap::new(),
            names: Vec::new(),
            rules: Vec::new(),
        }
    }

    fn byte(&self, pos: usize) -> Option<u8> {
        self.src.get(pos).copied()
    }

    fn space(&self, start: usize, newline_ok: bool) -> usize {
        let mut pos = start;
        while let Some(byte) = self.byte(pos) {
            match byte {
                b' ' | b'\t' => pos += 1,
                b'\r' | b'\n' if newline_ok => pos += 1,
                b'#' => {
                    while self.byte(pos).is_some_and(|b| b != b'\r' && b != b'\n') {
                        pos += 1;
                    }
                }
                _ => break,
            }
        }
        pos
    }

    fn run_of(
        &self,
        start: usize,
        accept: fn(u8) -> bool,
        expected: &'static str,
    ) -> Result<usize, TokenizerError> {
        let mut pos = start;
        while self.byte(pos).is_some_and(accept) {
            pos += 1;
        }
        if pos == start {
            return Err(syntax(start, expected));
        }
        Ok(pos)
    }

    fn number(&self, start: usize, end: usize) -> Result<u64, TokenizerError> {
        let digits = String::from_utf8_lossy(&self.src[start..end]);
        digits
            .parse::<u64>()
            .map_err(|_| TokenizerError::RepetitionTooLarge {
                count: u64::MAX,
                limit: MAX_GRAMMAR_REPETITION,
            })
    }

    fn hex(&self, start: usize, digits: usize) -> Result<(u32, usize), TokenizerError> {
        let mut value = 0u32;
        for offset in 0..digits {
            let digit = self
                .byte(start + offset)
                .and_then(|byte| char::from(byte).to_digit(16))
                .ok_or_else(|| syntax(start + offset, "hex digit"))?;
            value = (value << 4) | digit;
        }
        Ok((value, start + digits))
    }

    fn character(&self, pos: usize) -> Result<(u32, usize), TokenizerError> {
        match self.byte(pos) {
            Some(b'\\') => self.escape(pos),
            Some(_) => {
                let rest = core::str::from_utf8(&self.src[pos..])
                    .map_err(|_| syntax(pos, "utf-8 character"))?;
                let ch = rest
                    .chars()
                    .next()
                    .ok_or_else(|| syntax(pos, "character"))?;
                Ok((u32::from(ch), pos + ch.len_utf8()))
            }
            None => Err(syntax(pos, "character")),
        }
    }

    fn escape(&self, pos: usize) -> Result<(u32, usize), TokenizerError> {
        match self.byte(pos + 1) {
            Some(b'x') => self.hex(pos + 2, 2),
            Some(b'u') => self.hex(pos + 2, 4),
            Some(b'U') => self.hex(pos + 2, 8),
            Some(b't') => Ok((u32::from(b'\t'), pos + 2)),
            Some(b'r') => Ok((u32::from(b'\r'), pos + 2)),
            Some(b'n') => Ok((u32::from(b'\n'), pos + 2)),
            Some(byte @ (b'\\' | b'"' | b'[' | b']' | b'-')) => Ok((u32::from(byte), pos + 2)),
            _ => Err(syntax(pos, "known escape")),
        }
    }

    fn symbol_id(&mut self, name: &str) -> u32 {
        if let Some(&id) = self.ids.get(name) {
            return id;
        }
        let id = self.names.len() as u32;
        self.ids.insert(name.to_string(), id);
        self.names.push(name.to_string());
        id
    }

    fn generate_symbol_id(&mut self, base: &str) -> u32 {
        let id = self.names.len() as u32;
        let name = format!("{base}_{id}");
        self.ids.insert(name.clone(), id);
        self.names.push(name);
        id
    }

    fn add_rule(&mut self, id: u32, alternatives: Alternatives) {
        let slot = id as usize;
        if self.rules.len() <= slot {
            self.rules.resize(slot + 1, None);
        }
        self.rules[slot] = Some(alternatives);
    }

    fn parse_all(&mut self) -> Result<(), TokenizerError> {
        let mut pos = self.space(0, true);
        while pos < self.src.len() {
            pos = self.parse_rule(pos)?;
        }
        Ok(())
    }

    fn parse_rule(&mut self, start: usize) -> Result<usize, TokenizerError> {
        let name_end = self.run_of(start, is_word, "rule name")?;
        let name = String::from_utf8_lossy(&self.src[start..name_end]).into_owned();
        let id = self.symbol_id(&name);
        let pos = self.space(name_end, false);
        if self.src.get(pos..pos + 3) != Some(b"::=") {
            return Err(syntax(pos, "::="));
        }
        let pos = self.space(pos + 3, true);
        let pos = self.parse_alternates(pos, &name, id, false)?;
        let pos = match self.byte(pos) {
            Some(b'\r') if self.byte(pos + 1) == Some(b'\n') => pos + 2,
            Some(b'\r' | b'\n') => pos + 1,
            Some(_) => return Err(syntax(pos, "newline or end")),
            None => pos,
        };
        Ok(self.space(pos, true))
    }

    fn parse_alternates(
        &mut self,
        start: usize,
        rule_name: &str,
        rule_id: u32,
        nested: bool,
    ) -> Result<usize, TokenizerError> {
        let mut alternatives = Alternatives::new();
        let mut pos = start;
        loop {
            let mut sequence = Sequence {
                items: Vec::new(),
                unit_start: 0,
                weight: 1,
            };
            pos = self.parse_sequence(pos, rule_name, &mut sequence, nested)?;
            alternatives.push(sequence.items);
            if self.byte(pos) != Some(b'|') {
                break;
            }
            pos = self.space(pos + 1, true);
        }
        self.add_rule(rule_id, alternatives);
        Ok(pos)
    }

    fn parse_sequence(
        &mut self,
        start: usize,
        rule_name: &str,
        sequence: &mut Sequence,
        nested: bool,
    ) -> Result<usize, TokenizerError> {
        let mut pos = start;
        while let Some(byte) = self.byte(pos) {
            pos = match byte {
                b'"' => self.parse_literal(pos, sequence, nested)?,
                b'[' => self.parse_class(pos, sequence, nested)?,
                b'<' | b'!' => return Err(TokenizerError::TokenTerminal { offset: pos }),
                b'(' => self.parse_group(pos, rule_name, sequence, nested)?,
                b'.' => {
                    sequence.begin_unit();
                    sequence.items.push(Element::Chars(CharSet {
                        negated: true,
                        ranges: Vec::new(),
                    }));
                    self.space(pos + 1, nested)
                }
                b'*' => self.repeat(pos, 0, None, rule_name, sequence, nested)?,
                b'+' => self.repeat(pos, 1, None, rule_name, sequence, nested)?,
                b'?' => self.repeat(pos, 0, Some(1), rule_name, sequence, nested)?,
                b'{' => self.parse_braces(pos, rule_name, sequence, nested)?,
                byte if is_word(byte) => {
                    let end = self.run_of(pos, is_word, "rule name")?;
                    let name = String::from_utf8_lossy(&self.src[pos..end]).into_owned();
                    let id = self.symbol_id(&name);
                    sequence.begin_unit();
                    sequence.items.push(Element::Rule(RuleId(id)));
                    self.space(end, nested)
                }
                _ => break,
            };
        }
        Ok(pos)
    }

    fn parse_literal(
        &mut self,
        start: usize,
        sequence: &mut Sequence,
        nested: bool,
    ) -> Result<usize, TokenizerError> {
        let mut pos = start + 1;
        sequence.begin_unit();
        while self.byte(pos) != Some(b'"') {
            let (code_point, next) = self.character(pos)?;
            let range = CharRange {
                lo: code_point,
                hi: code_point,
            };
            sequence.items.push(Element::Chars(CharSet {
                negated: false,
                ranges: vec![range],
            }));
            pos = next;
        }
        Ok(self.space(pos + 1, nested))
    }

    fn parse_class(
        &mut self,
        start: usize,
        sequence: &mut Sequence,
        nested: bool,
    ) -> Result<usize, TokenizerError> {
        let mut pos = start + 1;
        let negated = self.byte(pos) == Some(b'^');
        if negated {
            pos += 1;
        }
        let mut ranges = Vec::new();
        while self.byte(pos) != Some(b']') {
            let (lo, next) = self.character(pos)?;
            pos = next;
            let mut hi = lo;
            if self.byte(pos) == Some(b'-') && self.byte(pos + 1) != Some(b']') {
                let (upper, after) = self.character(pos + 1)?;
                hi = upper;
                pos = after;
            }
            ranges.push(CharRange { lo, hi });
        }
        sequence.begin_unit();
        // llama.cpp pushes nothing for `[]` and `[^]`: the class vanishes from
        // the sequence (it does not match nothing), and a repetition applied
        // to it is the "item before repetition" refusal.
        if !ranges.is_empty() {
            sequence
                .items
                .push(Element::Chars(CharSet { negated, ranges }));
        }
        Ok(self.space(pos + 1, nested))
    }

    fn parse_group(
        &mut self,
        start: usize,
        rule_name: &str,
        sequence: &mut Sequence,
        nested: bool,
    ) -> Result<usize, TokenizerError> {
        let pos = self.space(start + 1, true);
        let before = self.names.len();
        let sub_id = self.generate_symbol_id(rule_name);
        let pos = self.parse_alternates(pos, rule_name, sub_id, true)?;
        let generated = self.names.len() - before;
        sequence.weight = generated.max(1) as u64;
        sequence.unit_start = sequence.items.len();
        sequence.items.push(Element::Rule(RuleId(sub_id)));
        if self.byte(pos) != Some(b')') {
            return Err(syntax(pos, ")"));
        }
        Ok(self.space(pos + 1, nested))
    }

    fn parse_braces(
        &mut self,
        start: usize,
        rule_name: &str,
        sequence: &mut Sequence,
        nested: bool,
    ) -> Result<usize, TokenizerError> {
        let pos = self.space(start + 1, nested);
        if !self.byte(pos).is_some_and(is_digit) {
            return Err(syntax(pos, "integer"));
        }
        let end = self.run_of(pos, is_digit, "integer")?;
        let min = self.number(pos, end)?;
        let mut pos = self.space(end, nested);
        let mut max = None;
        match self.byte(pos) {
            Some(b'}') => max = Some(min),
            Some(b',') => {
                pos = self.space(pos + 1, nested);
                if self.byte(pos).is_some_and(is_digit) {
                    let end = self.run_of(pos, is_digit, "integer")?;
                    max = Some(self.number(pos, end)?);
                    pos = self.space(end, nested);
                }
                if self.byte(pos) != Some(b'}') {
                    return Err(syntax(pos, "}"));
                }
            }
            _ => return Err(syntax(pos, ",")),
        }
        if min > MAX_GRAMMAR_REPETITION as u64 {
            return Err(TokenizerError::RepetitionTooLarge {
                count: min,
                limit: MAX_GRAMMAR_REPETITION,
            });
        }
        // an upper bound past the limit degrades to unbounded, as llama.cpp does
        let max = max.filter(|bound| *bound <= MAX_GRAMMAR_REPETITION as u64);
        if max.is_some_and(|bound| bound < min) {
            return Err(syntax(pos, "max not below min"));
        }
        let after = self.space(pos + 1, nested);
        self.repeat_at(start, after, min, max, rule_name, sequence)
    }

    fn repeat(
        &mut self,
        pos: usize,
        min: u64,
        max: Option<u64>,
        rule_name: &str,
        sequence: &mut Sequence,
        nested: bool,
    ) -> Result<usize, TokenizerError> {
        let after = self.space(pos + 1, nested);
        self.repeat_at(pos, after, min, max, rule_name, sequence)
    }

    // S{m,n} => S x m, then n-m nested optional rules; S{m,} => S x m, then
    // S' ::= S S' | (empty).
    fn repeat_at(
        &mut self,
        at: usize,
        after: usize,
        min: u64,
        max: Option<u64>,
        rule_name: &str,
        sequence: &mut Sequence,
    ) -> Result<usize, TokenizerError> {
        if sequence.unit_start == sequence.items.len() {
            return Err(syntax(at, "item before repetition"));
        }
        let unit: Vec<Element> = sequence.items[sequence.unit_start..].to_vec();
        let total = match max {
            Some(bound) if bound > 0 => bound,
            _ if min > 0 => min,
            _ => 1,
        };
        let product = sequence.weight.saturating_mul(total);
        if product > MAX_GRAMMAR_REPETITION as u64 {
            return Err(TokenizerError::RepetitionTooLarge {
                count: product,
                limit: MAX_GRAMMAR_REPETITION,
            });
        }
        if min == 0 {
            sequence.items.truncate(sequence.unit_start);
        } else {
            for _ in 1..min {
                sequence.items.extend(unit.iter().cloned());
            }
        }
        let optional = max.map_or(1, |bound| bound - min);
        let mut last = 0u32;
        for step in 0..optional {
            let id = self.generate_symbol_id(rule_name);
            let mut body = unit.clone();
            if step > 0 || max.is_none() {
                body.push(Element::Rule(RuleId(if max.is_none() { id } else { last })));
            }
            self.add_rule(id, vec![body, Vec::new()]);
            last = id;
        }
        if optional > 0 {
            sequence.items.push(Element::Rule(RuleId(last)));
        }
        sequence.weight = product;
        Ok(after)
    }

    fn finish(self) -> Result<Grammar, TokenizerError> {
        let mut rules = Vec::with_capacity(self.names.len());
        for (index, name) in self.names.iter().enumerate() {
            let alternatives = self
                .rules
                .get(index)
                .cloned()
                .flatten()
                .ok_or_else(|| TokenizerError::UndefinedRule { name: name.clone() })?;
            rules.push(Rule {
                name: name.clone(),
                alternatives,
            });
        }
        left_recursion::check(&rules)?;
        let root = self
            .ids
            .get("root")
            .ok_or(TokenizerError::MissingRootRule)?;
        Ok(Grammar {
            rules,
            root: RuleId(*root),
        })
    }
}
