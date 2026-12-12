use alloc::string::String;
use alloc::vec::Vec;

use super::target::Target;
use crate::backend::cuda::dialect::Cuda;
use crate::error::EmitError;
use crate::render::Dialect;

/// One top-level `__device__` definition (a function through its closing `}` at column 0, or a one-line
/// table) and the name it declares.
struct Definition<'text> {
    name: &'text str,
    text: &'text str,
}

enum Segment<'text> {
    Body(&'text str),
    Definition(Definition<'text>),
}

fn declared_name(line: &str) -> Option<&str> {
    let end = line.find(['(', '['])?;
    let name = line[..end].split_whitespace().last()?;
    (!name.is_empty()).then_some(name)
}

fn is_word_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_'
}

fn mentions(text: &str, name: &str) -> bool {
    text.match_indices(name).any(|(at, _)| {
        let before = at.checked_sub(1).map(|index| text.as_bytes()[index]);
        let after = text.as_bytes().get(at + name.len()).copied();
        !before.is_some_and(is_word_byte) && !after.is_some_and(is_word_byte)
    })
}

/// Splits `source` into definitions and the text between them. A definition's trailing blank line
/// travels with it, so dropping one leaves no gap.
fn segments<'text>(source: &'text str, lead: &str) -> Vec<Segment<'text>> {
    let mut found = Vec::new();
    let mut body_start = 0;
    let mut cursor = 0;
    let lines: Vec<&str> = source.split_inclusive('\n').collect();
    let mut index = 0;
    while index < lines.len() {
        let line = lines[index];
        let name = line.starts_with(lead).then(|| declared_name(line)).flatten();
        let Some(name) = name else {
            cursor += line.len();
            index += 1;
            continue;
        };
        let start = cursor;
        let mut last = index;
        if line.trim_end().ends_with('{') {
            while last + 1 < lines.len() && lines[last].trim_end() != "}" {
                last += 1;
            }
        }
        if lines.get(last + 1).is_some_and(|next| *next == "\n") {
            last += 1;
        }
        let length: usize = lines[index..=last].iter().map(|text| text.len()).sum();
        if body_start < start {
            found.push(Segment::Body(&source[body_start..start]));
        }
        found.push(Segment::Definition(Definition { name, text: &source[start..start + length] }));
        cursor = start + length;
        body_start = cursor;
        index = last + 1;
    }
    if body_start < source.len() {
        found.push(Segment::Body(&source[body_start..]));
    }
    found
}

/// Drops every `__device__` function and table the finished text never calls, directly or through
/// another kept definition. The text outside the definitions (kernels, defines, includes) is the
/// root; each definition it names joins the reachable text, so a run's `_lane` pulls in its
/// `_level`, which pulls in its `_codes_*`. No format is named: the rendered text decides.
pub(crate) fn resolve_device_functions(target: Target, source: String) -> Result<String, EmitError> {
    let lead = Cuda { target }
        .function_lead()
        .ok_or(EmitError::CudaDeviceFunctionLeadMissing)?;
    let parts = segments(&source, lead);
    let mut reachable: String = parts
        .iter()
        .filter_map(|part| match part {
            Segment::Body(text) => Some(*text),
            Segment::Definition(_) => None,
        })
        .collect();
    let mut kept = alloc::vec![false; parts.len()];
    loop {
        let mut grew = false;
        for (index, part) in parts.iter().enumerate() {
            let Segment::Definition(definition) = part else { continue };
            if !kept[index] && mentions(&reachable, definition.name) {
                kept[index] = true;
                reachable.push_str(definition.text);
                grew = true;
            }
        }
        if !grew {
            break;
        }
    }
    let mut resolved = String::with_capacity(source.len());
    for (index, part) in parts.iter().enumerate() {
        match part {
            Segment::Body(text) => resolved.push_str(text),
            Segment::Definition(definition) if kept[index] => resolved.push_str(definition.text),
            Segment::Definition(_) => {}
        }
    }
    Ok(resolved)
}
