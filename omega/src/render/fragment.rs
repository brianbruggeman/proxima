//! The matrix-fragment ops a kernel template writes once and a dialect spells.
//!
//! A template names a fragment op with a neutral call, `fragment_load(destination, source, stride)`,
//! `fragment_load(destination, source, stride, true)` (transposed), `fragment_fill(scalar, value)`,
//! `fragment_mma(accumulator, left, right)` or `fragment_store(fragment, destination, stride)`, and a
//! fragment type with `@FRAGMENT_WORD@` / `@FRAGMENT_NARROW@`. [`render_fragments`] rewrites each through
//! the [`Dialect`] methods, so no attention body carries a target's matrix-unit text; a dialect that
//! states no [`Dialect::fragment_shape`] refuses with the op it could not spell.

use alloc::string::String;

use super::dialect::Dialect;
use super::hardware::HardwareScalar;

/// The rows and columns of one matrix-unit fragment: a device fact, e.g. `8x8` for a Metal
/// `simdgroup_matrix`. A dialect whose target has no matrix unit states none.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FragmentShape {
    pub rows: u8,
    pub columns: u8,
}

const OPS: [&str; 4] = [
    "fragment_load(",
    "fragment_fill(",
    "fragment_mma(",
    "fragment_store(",
];

/// `text` with every fragment op and fragment type token spelled by `dialect`; the `Err` names the
/// op the dialect states no spelling for.
pub fn render_fragments<D: Dialect>(dialect: &D, text: &str) -> Result<String, &'static str> {
    let word = HardwareScalar::widest(dialect).ok_or("fragment_type")?;
    let narrow = HardwareScalar::narrowest(dialect).ok_or("fragment_type")?;
    let mut rest = text.replace(
        "@FRAGMENT_WORD@",
        &dialect.fragment_type(word).ok_or("fragment_type")?,
    );
    rest = rest.replace(
        "@FRAGMENT_NARROW@",
        &dialect.fragment_type(narrow).ok_or("fragment_type")?,
    );
    let mut out = String::with_capacity(rest.len());
    let mut cursor = 0;
    while let Some((start, name)) = next_op(&rest, cursor) {
        out.push_str(&rest[cursor..start]);
        let open = start + name.len();
        let close = matching_close(&rest, open).ok_or("unbalanced fragment op")?;
        let args = split_args(&rest[open..close]);
        out.push_str(&spell(dialect, name, &args)?);
        cursor = close + 1;
    }
    out.push_str(&rest[cursor..]);
    Ok(out)
}

fn next_op(text: &str, from: usize) -> Option<(usize, &'static str)> {
    OPS.iter()
        .filter_map(|name| {
            let mut search = from;
            while let Some(found) = text[search..].find(name) {
                let start = search + found;
                let boundary = text[..start]
                    .chars()
                    .next_back()
                    .is_none_or(|before| !(before.is_alphanumeric() || before == '_'));
                if boundary {
                    return Some((start, *name));
                }
                search = start + name.len();
            }
            None
        })
        .min_by_key(|(start, _)| *start)
}

fn matching_close(text: &str, open: usize) -> Option<usize> {
    let mut depth = 1_u32;
    for (offset, symbol) in text[open..].char_indices() {
        match symbol {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    return Some(open + offset);
                }
            }
            _ => {}
        }
    }
    None
}

fn split_args(args: &str) -> alloc::vec::Vec<&str> {
    let mut parts = alloc::vec::Vec::new();
    let (mut depth, mut begin) = (0_i32, 0);
    for (offset, symbol) in args.char_indices() {
        match symbol {
            '(' | '[' => depth += 1,
            ')' | ']' => depth -= 1,
            ',' if depth == 0 => {
                parts.push(args[begin..offset].trim());
                begin = offset + 1;
            }
            _ => {}
        }
    }
    parts.push(args[begin..].trim());
    parts
}

fn spell<D: Dialect>(dialect: &D, name: &'static str, args: &[&str]) -> Result<String, &'static str> {
    let spelled = match (name, args) {
        ("fragment_load(", [dst, src, stride]) => dialect.fragment_load(dst, src, stride, false),
        ("fragment_load(", [dst, src, stride, "true"]) => {
            dialect.fragment_load(dst, src, stride, true)
        }
        ("fragment_fill(", [scalar, value]) => dialect.fragment_fill(scalar, value),
        ("fragment_mma(", [acc, left, right]) => dialect.fragment_mma(acc, left, right),
        ("fragment_store(", [fragment, dst, stride]) => {
            dialect.fragment_store(fragment, dst, stride)
        }
        _ => return Err("fragment op arity"),
    };
    spelled.ok_or(name)
}
