//! `RegexFullMatch(X; pattern)`: per element, whether the pattern matches the whole string, as a
//! `bool` folded leaf. `op_regex_full_match.py` is `regex.fullmatch(x) is not None` over
//! `re.compile(pattern)`.
//!
//! The pattern is compiled with `regex_automata::meta::Regex` (alloc tier, no `regex` crate) as
//! `\A(?:pattern)\z`; the bare pattern is compiled first so an unbalanced group cannot hide inside
//! the wrapper. A pattern the crate rejects (backreference, lookaround) is refused with the
//! crate's error text. Python's `$` also matches before a final `\n` and Rust's does not, so a
//! pattern holding `$` over an element ending in `\n` is refused by name.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use proxima_tensor::Op;
use proxima_tensor::op::ConstantLiteral;
use regex_automata::meta::{BuildError, Regex};

use super::super::{FoldState, LowerError, Value, attr_str};
use super::{bind_numeric_output, operand, refuse};
use crate::messages::NodeProto;
use crate::types::DataType;

fn pattern_of<'node>(node: &'node NodeProto<'_>) -> Result<&'node str, LowerError> {
    let bytes = attr_str(node, "pattern").ok_or_else(|| {
        refuse(
            node,
            String::from("RegexFullMatch has no pattern attribute"),
        )
    })?;
    core::str::from_utf8(bytes)
        .map_err(|_| refuse(node, String::from("RegexFullMatch pattern is not utf-8")))
}

fn compile(node: &NodeProto<'_>, pattern: &str) -> Result<Regex, LowerError> {
    let rejected = |error: BuildError| {
        let cause = error
            .syntax_error()
            .map_or_else(String::new, |cause| format!(": {cause}"));
        refuse(
            node,
            format!("RegexFullMatch pattern {pattern:?} is refused: {error}{cause}"),
        )
    };
    Regex::new(pattern).map_err(rejected)?;
    Regex::new(&format!("\\A(?:{pattern})\\z")).map_err(rejected)
}

fn refuse_dollar_before_newline(
    node: &NodeProto<'_>,
    pattern: &str,
    elements: &[String],
) -> Result<(), LowerError> {
    let hit = elements.iter().find(|element| element.ends_with('\n'));
    match hit {
        Some(element) if pattern.contains('$') => Err(refuse(
            node,
            format!(
                "RegexFullMatch pattern {pattern:?} holds `$` and element {element:?} ends in a newline; Python's `$` matches before a final newline and the automaton's does not"
            ),
        )),
        _ => Ok(()),
    }
}

pub(super) fn fold_regex_full_match(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let (dims, elements) = operand(fold, node, 0)?.clone();
    let pattern = pattern_of(node)?;
    let regex = compile(node, pattern)?;
    refuse_dollar_before_newline(node, pattern, &elements)?;
    let hits = elements
        .iter()
        .map(|element| ConstantLiteral::from(regex.is_match(element.as_str())))
        .collect();
    bind_numeric_output(
        program,
        values,
        fold,
        node,
        dims,
        hits,
        DataType::Bool as i32,
    );
    Ok(())
}
