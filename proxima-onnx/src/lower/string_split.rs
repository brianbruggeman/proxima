//! `StringSplit`, folded over a lower-time string tensor.
//!
//! `op_string_split.py` runs `np.char.split(x.astype(np.str_), separator, maxsplit)` with a
//! `delimiter` of `""` mapped to `None`, pads every row with `""` to the longest, and returns the
//! per-element counts as `int64`:
//!
//! ```text
//! if delimiter == "":
//!     delimiter = None
//! split_lists = np.char.split(x.astype(np.str_), separator, maxsplit)
//! num_splits = np.vectorize(len, otypes=[np.int64])(split_lists)
//! ```
//!
//! An explicit delimiter splits exactly like Python's `str.split(sep, maxsplit)`; no delimiter
//! splits on runs of `str.isspace` characters and drops the leading and trailing run, the
//! remainder after `maxsplit` keeping its trailing whitespace. A negative or absent `maxsplit`
//! is unlimited. `Y` stays in [`FoldState::strings`]; `Z` is an `int64` folded leaf through
//! `bind_folded_leaf` with `int64` in [`FoldState::constant_dtypes`].
//!
//! Composes [`super::string_tensor`]'s operand lookup and [`super::bind_folded_leaf`].

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use proxima_tensor::Op;
use proxima_tensor::op::ConstantLiteral;

use super::string_tensor::{StringTensor, operand, refuse, refuse_unknown_attributes};
use super::{
    FoldState, LowerError, Value, attr_int, attr_str, bind_folded_leaf, onnx_dtype_to_op_dtype,
};
use crate::messages::NodeProto;
use crate::types::DataType;

// python's str.isspace is char::is_whitespace plus the information separators
fn python_space(character: char) -> bool {
    character.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&character)
}

fn split_on_whitespace(text: &str, limit: Option<usize>) -> Vec<String> {
    let mut pieces = Vec::new();
    let mut rest = text.trim_start_matches(python_space);
    while !rest.is_empty() {
        let Some(end) = rest
            .find(python_space)
            .filter(|_| limit != Some(pieces.len()))
        else {
            pieces.push(String::from(rest));
            break;
        };
        pieces.push(String::from(&rest[..end]));
        rest = rest[end..].trim_start_matches(python_space);
    }
    pieces
}

fn split_on_delimiter(text: &str, delimiter: &str, limit: Option<usize>) -> Vec<String> {
    let pieces = text.splitn(limit.map_or(usize::MAX, |count| count + 1), delimiter);
    pieces.map(String::from).collect()
}

fn delimiter_of(node: &NodeProto<'_>) -> Result<Option<String>, LowerError> {
    let Some(bytes) = attr_str(node, "delimiter") else {
        return Ok(None);
    };
    let text = core::str::from_utf8(bytes)
        .map_err(|_| refuse(node, String::from("delimiter is not utf-8")))?;
    Ok(Some(String::from(text)).filter(|delimiter| !delimiter.is_empty()))
}

fn limit_of(node: &NodeProto<'_>) -> Option<usize> {
    attr_int(node, "maxsplit").and_then(|count| usize::try_from(count).ok())
}

fn pad_rows(rows: Vec<Vec<String>>) -> (u64, Vec<String>) {
    let width = rows.iter().map(Vec::len).max().unwrap_or(0);
    let padded = rows.into_iter().flat_map(|mut row| {
        row.resize(width, String::new());
        row
    });
    (width as u64, padded.collect())
}

/// Splits every element of `input` as the reference does; returns `Y` and the counts `Z`.
fn split_tensor(
    input: &StringTensor,
    delimiter: Option<&str>,
    limit: Option<usize>,
) -> (StringTensor, Vec<usize>) {
    let rows: Vec<Vec<String>> = input
        .1
        .iter()
        .map(|text| match delimiter {
            Some(separator) => split_on_delimiter(text, separator, limit),
            None => split_on_whitespace(text, limit),
        })
        .collect();
    let counts = rows.iter().map(Vec::len).collect();
    let (width, elements) = pad_rows(rows);
    let mut dims = input.0.clone();
    dims.push(width);
    ((dims, elements), counts)
}

/// `StringSplit(X)` over a lower-time string tensor: `Y` in the fold state, `Z` an `int64` leaf.
pub(super) fn fold_string_split(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    refuse_unknown_attributes(node, &["delimiter", "maxsplit"])?;
    let input = operand(fold, node, 0)?;
    let delimiter = delimiter_of(node)?;
    let (split, counts) = split_tensor(input, delimiter.as_deref(), limit_of(node));
    let lengths_dims = input.0.clone();
    if let Some(name) = node.output.first().filter(|name| !name.is_empty()) {
        fold.strings.insert(String::from(*name), split);
    }
    if let Some(name) = node.output.get(1).filter(|name| !name.is_empty()) {
        let data = counts
            .iter()
            .map(|&count| count as ConstantLiteral)
            .collect();
        let leaf = bind_folded_leaf(program, fold, name, &lengths_dims, data);
        values.insert(String::from(*name), Value::leaf(leaf, lengths_dims));
        let lengths = onnx_dtype_to_op_dtype(DataType::Int64 as i32);
        fold.constant_dtypes.insert(String::from(*name), lengths);
    }
    if node.output.len() > 2 {
        return Err(refuse(
            node,
            format!("StringSplit has 2 outputs, got {}", node.output.len()),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pieces(parts: &[&str]) -> Vec<String> {
        parts.iter().map(|part| String::from(*part)).collect()
    }

    #[test]
    fn an_explicit_delimiter_keeps_empty_pieces_like_python() {
        assert_eq!(
            split_on_delimiter("a..b", ".", None),
            pieces(&["a", "", "b"])
        );
        assert_eq!(split_on_delimiter("", ".", None), pieces(&[""]));
        assert_ne!(split_on_delimiter("a..b", ".", None), pieces(&["a", "b"]));
    }

    #[test]
    fn maxsplit_leaves_the_remainder_unsplit() {
        let got = split_on_delimiter("the quick brown fox", " ", Some(1));
        assert_eq!(got, pieces(&["the", "quick brown fox"]));
        assert_ne!(got, pieces(&["the", "quick", "brown fox"]));
    }

    #[test]
    fn no_delimiter_drops_leading_and_trailing_whitespace_runs() {
        assert_eq!(split_on_whitespace("  a \t b  ", None), pieces(&["a", "b"]));
        assert_eq!(split_on_whitespace("", None), Vec::<String>::new());
        assert_ne!(
            split_on_whitespace("  a b ", None),
            pieces(&["", "a", "b", ""])
        );
    }

    #[test]
    fn whitespace_maxsplit_keeps_the_trailing_whitespace_of_the_remainder() {
        assert_eq!(
            split_on_whitespace("  a b c ", Some(1)),
            pieces(&["a", "b c "])
        );
        assert_eq!(split_on_whitespace("  a b", Some(0)), pieces(&["a b"]));
        assert_ne!(
            split_on_whitespace("  a b c ", Some(1)),
            pieces(&["a", "b c"])
        );
    }

    #[test]
    fn the_information_separators_are_whitespace_like_str_isspace() {
        let text = "a\u{1c}b\u{1d}c\u{1e}d\u{1f}e";
        assert_eq!(
            split_on_whitespace(text, None),
            pieces(&["a", "b", "c", "d", "e"])
        );
        assert_eq!(
            split_on_whitespace("a\u{a0}b\u{2003}c", None),
            pieces(&["a", "b", "c"])
        );
        assert_ne!(split_on_whitespace(text, None), pieces(&[text]));
    }

    #[test]
    fn rows_pad_with_empty_strings_to_the_longest() {
        let rows = vec![pieces(&["a"]), pieces(&["b", "c"])];
        let (width, elements) = pad_rows(rows);
        assert_eq!(width, 2);
        assert_eq!(elements, pieces(&["a", "", "b", "c"]));
    }

    #[test]
    fn an_empty_input_gives_a_trailing_zero_extent() {
        let ((dims, elements), counts) = split_tensor(&(vec![0], Vec::new()), None, None);
        assert_eq!(dims, vec![0, 0]);
        assert!(elements.is_empty() && counts.is_empty());
    }
}
