//! String tensors as lower-time structure.
//!
//! A string tensor never enters the IR: no `Op`, no `DType`, no numeric format. Like a sequence
//! ([`super::sequence`]) it lives in [`FoldState::strings`] as `(dims, elements)`, read from a
//! `TensorProto`'s `string_data` ([`decode_string_tensor`]) and pinned per data set as
//! [`super::InputStructure::Strings`]. An op over strings folds here at lower time.
//!
//! Composes [`FoldState`] and [`super::forward`]; the conformance runner compares a string graph
//! output from the [`NamedStrings`] [`super::lower_graph_with_strings`] returns.

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;

use super::{FoldState, LowerError, undecodable};
use crate::messages::{TensorProto, TypeProto, TypeValue};
use crate::types::DataType;

/// A string tensor's dims and its elements in row-major order.
pub type StringTensor = (Vec<u64>, Vec<String>);

/// [`StringTensor`] by value name.
pub type NamedStrings = BTreeMap<String, StringTensor>;

/// Whether `declared` is a tensor of strings.
pub(super) fn is_string_type(declared: Option<&TypeProto<'_>>) -> bool {
    let value = declared.and_then(|type_proto| type_proto.value.as_ref());
    matches!(value, Some(TypeValue::Tensor(tensor)) if tensor.elem_type == DataType::String as i32)
}

/// A `TensorProto`'s `string_data` as a [`StringTensor`]. Non-UTF-8 bytes, a negative dim or an
/// element count other than the dims' product are [`LowerError::UndecodableInitializer`].
///
/// # Errors
///
/// [`LowerError::UndecodableInitializer`] naming the tensor.
pub fn decode_string_tensor(tensor: &TensorProto<'_>) -> Result<StringTensor, LowerError> {
    let dims = tensor
        .dims
        .iter()
        .map(|&dim| u64::try_from(dim).map_err(|_| undecodable(tensor)))
        .collect::<Result<Vec<u64>, _>>()?;
    let elements = tensor
        .string_data
        .iter()
        .map(|bytes| core::str::from_utf8(bytes).map(String::from))
        .collect::<Result<Vec<String>, _>>()
        .map_err(|_| undecodable(tensor))?;
    if elements.len() as u64 != dims.iter().product::<u64>() {
        return Err(undecodable(tensor));
    }
    Ok((dims, elements))
}

/// Records `tensor` as the lower-time string tensor `name`.
pub(super) fn bind_string_input(fold: &mut FoldState, name: &str, tensor: &StringTensor) {
    fold.strings.insert(String::from(name), tensor.clone());
}
