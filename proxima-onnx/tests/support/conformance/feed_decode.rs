use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use proxima_numeric::DType;
use proxima_onnx::lower::{
    InputStructure, StringTensor, decode_element_payload, decode_string_tensor,
};
use proxima_onnx::{
    GraphProto, OnnxError, OptionalProto, TensorProto, TypeValue, ValueInfoProto, decode_map,
    decode_optional, decode_sequence, decode_tensor,
};

/// An element dtype and the little-endian bytes of a tensor's declared elements, kept beside the
/// word decode so an integer input can be fed at its own width.
pub(super) type Payload = (DType, Vec<u8>);

pub(super) fn pb_files(data_set: &Path, prefix: &str) -> io::Result<Vec<Vec<u8>>> {
    let mut paths = fs::read_dir(data_set)?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| {
            path.file_name().is_some_and(|name| {
                let name = name.to_string_lossy();
                name.starts_with(prefix) && name.ends_with(".pb")
            })
        })
        .collect::<Vec<PathBuf>>();
    paths.sort_by_key(|path| pb_index(path));
    paths.iter().map(fs::read).collect()
}

fn pb_index(path: &Path) -> usize {
    path.file_stem()
        .map(|stem| stem.to_string_lossy().into_owned())
        .and_then(|stem| {
            stem.rsplit('_')
                .next()
                .and_then(|digits| digits.parse().ok())
        })
        .unwrap_or(usize::MAX)
}

// each .pb is read by the type its graph input or output declares; a sequence
// contributes one tensor per element and an absent optional contributes none
pub(super) fn decode_declared<'a>(
    declared: &[&ValueInfoProto<'_>],
    files: &'a [Vec<u8>],
) -> Result<Vec<TensorProto<'a>>, String> {
    let groups = decode_groups(declared, files)?;
    Ok(groups.into_iter().flatten().flatten().collect())
}

// one entry per file: its tensors in element order, or None for an absent optional
pub(super) fn decode_groups<'a>(
    declared: &[&ValueInfoProto<'_>],
    files: &'a [Vec<u8>],
) -> Result<Vec<Option<Vec<TensorProto<'a>>>>, String> {
    files
        .iter()
        .enumerate()
        .map(|(position, bytes)| {
            let value = declared
                .get(position)
                .and_then(|info| info.r#type.as_ref())
                .and_then(|declared_type| declared_type.value.as_ref());
            group_value(value, bytes).map_err(|source| source.to_string())
        })
        .collect()
}

fn group_value<'a>(
    declared: Option<&TypeValue<'_>>,
    bytes: &'a [u8],
) -> Result<Option<Vec<TensorProto<'a>>>, OnnxError> {
    match declared {
        Some(TypeValue::Sequence(_)) => Ok(Some(decode_sequence(bytes)?.tensor_values)),
        Some(TypeValue::Optional(_)) => Ok(group_optional(decode_optional(bytes)?)),
        Some(TypeValue::Map(_)) => Ok(Some(decode_map(bytes)?.values.tensor_values)),
        _ => Ok(Some(vec![decode_tensor(bytes)?])),
    }
}

fn group_optional(optional: OptionalProto<'_>) -> Option<Vec<TensorProto<'_>>> {
    match (optional.tensor_value, optional.sequence_value) {
        (Some(tensor), _) => Some(vec![tensor]),
        (None, Some(sequence)) => Some(sequence.tensor_values),
        (None, None) => None,
    }
}

// the pinned structure of one sequence or optional input from its decoded value
pub(super) fn structure_of(
    declared: Option<&TypeValue<'_>>,
    group: &Option<Vec<TensorProto<'_>>>,
) -> InputStructure {
    let shapes = |tensors: &[TensorProto<'_>]| -> Vec<Vec<u64>> {
        tensors
            .iter()
            .map(|tensor| tensor.dims.iter().map(|&dim| dim as u64).collect())
            .collect()
    };
    match (declared, group) {
        (Some(TypeValue::Optional(_)), None) => InputStructure::Optional(None),
        (Some(TypeValue::Optional(inner)), Some(tensors)) => {
            let inner_value = inner.value.as_ref();
            let payload = structure_of(inner_value, &Some(tensors.clone()));
            InputStructure::Optional(Some(Box::new(payload)))
        }
        (Some(TypeValue::Sequence(_)), Some(tensors)) => InputStructure::Sequence(shapes(tensors)),
        (_, Some(tensors)) => {
            InputStructure::Tensor(shapes(tensors).into_iter().next().unwrap_or_default())
        }
        (_, None) => InputStructure::Optional(None),
    }
}

pub(super) fn declared_inputs<'graph, 'a>(
    graph: &'a GraphProto<'graph>,
) -> Vec<&'a ValueInfoProto<'graph>> {
    graph
        .input
        .iter()
        .filter(|input| {
            !graph
                .initializer
                .iter()
                .any(|tensor| tensor.name == input.name)
        })
        .collect()
}

fn feed_names<'graph>(graph: &GraphProto<'graph>) -> Vec<&'graph str> {
    graph
        .input
        .iter()
        .map(|input| input.name)
        .filter(|name| !graph.initializer.iter().any(|tensor| tensor.name == *name))
        .collect()
}

pub(super) fn payloads_of(group: &Option<Vec<TensorProto<'_>>>) -> Vec<Option<Payload>> {
    group
        .iter()
        .flatten()
        .map(|tensor| decode_element_payload(tensor).ok())
        .collect()
}

pub(super) fn string_input(group: &Option<Vec<TensorProto<'_>>>) -> Result<StringTensor, String> {
    let tensor = group.iter().flatten().next();
    let tensor = tensor.ok_or_else(|| "input: a string input has no tensor".to_string())?;
    decode_string_tensor(tensor).map_err(|source| format!("input: {source}"))
}
