//! `StringNormalizer`, folded over a lower-time string tensor.
//!
//! `op_string_normalizer.py` runs, per element and in this order: `strip_accents_unicode`
//! (an all-ASCII string is unchanged, otherwise NFKD with every character whose canonical
//! combining class is not 0 dropped), the raw stopwords when `is_case_sensitive`, the case change,
//! then the case-changed stopwords when not `is_case_sensitive`:
//!
//! ```text
//! if is_case_sensitive and len(stops) > 0:
//!     cout[i] = StringNormalizer._remove_stopwords(cout[i], raw_stops)
//! if case_change_action == "LOWER": cout[i] = cout[i].lower()
//! elif case_change_action == "UPPER": cout[i] = cout[i].upper()
//! elif case_change_action != "NONE":
//!     raise RuntimeError(f"Unknown option for case_change_action: {case_change_action!r}.")
//! if not is_case_sensitive and len(stops) > 0: ...
//! ```
//!
//! The `locale` attribute is accepted and ignored: the reference only calls
//! `pylocale.setlocale(pylocale.LC_ALL, slocale)`, and Python's `str.lower` and `str.upper` are
//! the Unicode default full case mappings that `setlocale` does not change, the same mappings as
//! Rust's `to_lowercase` and `to_uppercase`. A rank-1 tensor, or a rank-2 tensor of one row,
//! drops its empty strings and becomes `[""]` when none remain; any other rank is refused with
//! the reference's `RuntimeTypeError` text.
//!
//! Composes [`super::string_tensor`]'s operand lookup and attribute refusal.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use unicode_normalization::UnicodeNormalization;
use unicode_normalization::char::canonical_combining_class;

use super::string_tensor::{StringTensor, operand, refuse, refuse_unknown_attributes};
use super::{FoldState, LowerError, attr_int, attr_str, find_attr};
use crate::messages::NodeProto;

/// How the case change step treats an element.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CaseChange {
    None,
    Lower,
    Upper,
}

impl CaseChange {
    fn apply(self, text: &str) -> String {
        match self {
            Self::None => String::from(text),
            Self::Lower => text.to_lowercase(),
            Self::Upper => text.to_uppercase(),
        }
    }
}

/// The attributes of one node, with the schema defaults applied.
struct Settings {
    case_change: CaseChange,
    case_sensitive: bool,
    stopwords: Vec<String>,
}

fn strip_accents(text: &str) -> String {
    if text.is_ascii() {
        return String::from(text);
    }
    text.nfkd()
        .filter(|&character| canonical_combining_class(character) == 0)
        .collect()
}

fn remove_stopwords(text: &str, stops: &[String]) -> String {
    let kept: Vec<&str> = text
        .split(' ')
        .filter(|word| !stops.iter().any(|stop| stop == word))
        .collect();
    kept.join(" ")
}

impl Settings {
    fn normalize(&self, text: &str) -> String {
        let mut current = strip_accents(text);
        if self.case_sensitive && !self.stopwords.is_empty() {
            current = remove_stopwords(&current, &self.stopwords);
        }
        current = self.case_change.apply(&current);
        if !self.case_sensitive && !self.stopwords.is_empty() {
            let stops: Vec<String> = self
                .stopwords
                .iter()
                .map(|word| self.case_change.apply(word))
                .collect();
            current = remove_stopwords(&current, &stops);
        }
        current
    }
}

fn utf8_attribute(node: &NodeProto<'_>, bytes: &[u8], name: &str) -> Result<String, LowerError> {
    core::str::from_utf8(bytes)
        .map(String::from)
        .map_err(|_| refuse(node, format!("{name} is not utf-8")))
}

fn case_change_of(node: &NodeProto<'_>) -> Result<CaseChange, LowerError> {
    let action = match attr_str(node, "case_change_action") {
        Some(bytes) => utf8_attribute(node, bytes, "case_change_action")?,
        None => String::from("NONE"),
    };
    match action.as_str() {
        "NONE" => Ok(CaseChange::None),
        "LOWER" => Ok(CaseChange::Lower),
        "UPPER" => Ok(CaseChange::Upper),
        other => Err(refuse(
            node,
            format!("Unknown option for case_change_action: '{other}'."),
        )),
    }
}

fn settings_of(node: &NodeProto<'_>) -> Result<Settings, LowerError> {
    refuse_unknown_attributes(
        node,
        &[
            "case_change_action",
            "is_case_sensitive",
            "locale",
            "stopwords",
        ],
    )?;
    let stopwords = find_attr(node, "stopwords")
        .map(|attribute| attribute.strings.as_slice())
        .unwrap_or_default()
        .iter()
        .map(|bytes| utf8_attribute(node, bytes, "stopwords"))
        .collect::<Result<Vec<String>, _>>()?;
    Ok(Settings {
        case_change: case_change_of(node)?,
        case_sensitive: attr_int(node, "is_case_sensitive").unwrap_or(0) != 0,
        stopwords,
    })
}

fn drop_empty(dims: Vec<u64>, elements: Vec<String>) -> StringTensor {
    let kept: Vec<String> = elements
        .into_iter()
        .filter(|element| !element.is_empty())
        .collect();
    if kept.is_empty() {
        let mut shape = dims;
        shape.fill(1);
        return (shape, alloc::vec![String::new()]);
    }
    let mut shape = dims;
    if let Some(last) = shape.last_mut() {
        *last = kept.len() as u64;
    }
    (shape, kept)
}

fn normalize_tensor(
    node: &NodeProto<'_>,
    settings: &Settings,
    input: &StringTensor,
) -> Result<StringTensor, LowerError> {
    let elements: Vec<String> = input
        .1
        .iter()
        .map(|text| settings.normalize(text))
        .collect();
    match input.0.as_slice() {
        [_] | [1, _] => Ok(drop_empty(input.0.clone(), elements)),
        [_, _] => Ok((input.0.clone(), elements)),
        _ => Err(refuse(
            node,
            String::from("x must be a matrix or a vector."),
        )),
    }
}

/// `StringNormalizer(X)` over a lower-time string tensor; `Y` stays in the fold state.
pub(super) fn fold_string_normalizer(
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let settings = settings_of(node)?;
    let normalized = normalize_tensor(node, &settings, operand(fold, node, 0)?)?;
    if let Some(name) = node.output.first() {
        fold.strings.insert(String::from(*name), normalized);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settings(case_change: CaseChange, case_sensitive: bool, stopwords: &[&str]) -> Settings {
        Settings {
            case_change,
            case_sensitive,
            stopwords: stopwords.iter().map(|word| String::from(*word)).collect(),
        }
    }

    #[test]
    fn an_accent_strip_applies_nfkd_and_drops_combining_marks() {
        let ligature_word = "\u{fb01}anc\u{e9}e";
        let decomposed = "fiance\u{301}e";

        assert_eq!(ligature_word.nfkd().collect::<String>(), decomposed);
        assert_eq!(strip_accents(ligature_word), "fiancee");
        assert_ne!(strip_accents(ligature_word), "fianc\u{e9}e");
    }

    #[test]
    fn an_ascii_string_is_unchanged_by_the_accent_strip() {
        assert_eq!(strip_accents("Monday"), "Monday");
        assert_ne!(strip_accents("Monday"), "monday");
    }

    #[test]
    fn a_case_sensitive_stopword_drops_before_the_case_change() {
        let upper = settings(CaseChange::Upper, true, &["monday"]);

        assert_eq!(upper.normalize("monday"), "");
        assert_eq!(upper.normalize("Monday"), "MONDAY");
        assert_ne!(upper.normalize("Monday"), "");
    }

    #[test]
    fn a_case_insensitive_stopword_drops_after_the_case_change() {
        let upper = settings(CaseChange::Upper, false, &["monday"]);

        assert_eq!(upper.normalize("Monday"), "");
        assert_eq!(upper.normalize("tuesday"), "TUESDAY");
        assert_ne!(upper.normalize("tuesday"), "tuesday");
    }

    #[test]
    fn a_stopword_inside_a_phrase_is_filtered_by_space_split() {
        let lower = settings(CaseChange::None, true, &["is"]);

        assert_eq!(lower.normalize("this is  it"), "this  it");
    }
}
