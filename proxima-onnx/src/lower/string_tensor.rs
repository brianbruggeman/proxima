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
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use proxima_tensor::Op;
use proxima_tensor::op::ConstantLiteral;

use super::{FoldState, LowerError, Value, bind_folded_leaf, onnx_dtype_to_op_dtype, undecodable};
use super::{string_normalizer, string_split};
use crate::messages::{NodeProto, TensorProto, TypeProto, TypeValue};
use crate::types::DataType;

mod category_mapper;
mod label_encoder;
mod one_hot_encoder;
mod regex_full_match;

pub(super) use category_mapper::lower_category_mapper_numeric;
pub(super) use label_encoder::refuse_over_numeric;
pub(super) use one_hot_encoder::lower_one_hot_encoder_numeric;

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

pub(super) fn refuse(node: &NodeProto<'_>, reason: String) -> LowerError {
    LowerError::UnsupportedShape {
        name: String::from(node.name),
        op_type: String::from(node.op_type),
        reason,
    }
}

/// Refuses an attribute of `node` that is not in `allowed`, naming it.
pub(super) fn refuse_unknown_attributes(
    node: &NodeProto<'_>,
    allowed: &[&str],
) -> Result<(), LowerError> {
    match node
        .attribute
        .iter()
        .find(|attribute| !allowed.contains(&attribute.name))
    {
        Some(attribute) => Err(refuse(
            node,
            format!("attribute {:?} is not lowered", attribute.name),
        )),
        None => Ok(()),
    }
}

pub(super) fn operand<'fold>(
    fold: &'fold FoldState,
    node: &NodeProto<'_>,
    index: usize,
) -> Result<&'fold StringTensor, LowerError> {
    let name = node.input.get(index).copied().unwrap_or_default();
    fold.strings.get(name).ok_or_else(|| {
        refuse(
            node,
            format!("input {name:?} is not a lower-time string tensor"),
        )
    })
}

fn padded(dims: &[u64], rank: usize) -> Vec<u64> {
    let leading = core::iter::repeat_n(1, rank - dims.len());
    leading.chain(dims.iter().copied()).collect()
}

// numpy broadcasting: dims align on the right and each pair is equal or has a 1
fn broadcast_dims(left: &[u64], right: &[u64]) -> Option<Vec<u64>> {
    let rank = left.len().max(right.len());
    let pairs = padded(left, rank).into_iter().zip(padded(right, rank));
    pairs
        .map(|(near, far)| match (near, far) {
            (same, other) if same == other => Some(same),
            (1, other) | (other, 1) => Some(other),
            _ => None,
        })
        .collect()
}

// the row-major element a broadcast output position reads from an operand of `dims` (padded to the output rank)
fn source_index(position: u64, out: &[u64], dims: &[u64]) -> usize {
    let (mut index, mut out_stride, mut source_stride) = (0, 1, 1);
    for (&extent, &source_extent) in out.iter().zip(dims).rev() {
        let coordinate = (position / out_stride) % extent;
        if source_extent != 1 {
            index += coordinate * source_stride;
        }
        out_stride *= extent;
        source_stride *= source_extent;
    }
    index as usize
}

/// Applies `combine` to every broadcast pair of the node's two string operands.
fn paired<Item>(
    fold: &FoldState,
    node: &NodeProto<'_>,
    combine: impl Fn(&str, &str) -> Item,
) -> Result<(Vec<u64>, Vec<Item>), LowerError> {
    let (left, right) = (operand(fold, node, 0)?, operand(fold, node, 1)?);
    let dims = broadcast_dims(&left.0, &right.0).ok_or_else(|| {
        let reason = format!(
            "string operands {:?} and {:?} do not broadcast",
            left.0, right.0
        );
        refuse(node, reason)
    })?;
    let (near, far) = (padded(&left.0, dims.len()), padded(&right.0, dims.len()));
    let items = (0..dims.iter().product::<u64>())
        .map(|position| {
            let first = &left.1[source_index(position, &dims, &near)];
            let second = &right.1[source_index(position, &dims, &far)];
            combine(first, second)
        })
        .collect();
    Ok((dims, items))
}

/// `StringConcat(X, Y)`: the element-wise concatenation of two lower-time string tensors,
/// broadcast like numpy. `np.char.add(x.astype(np.str_), y.astype(np.str_))` in
/// `op_string_concat.py`.
fn fold_string_concat(fold: &mut FoldState, node: &NodeProto<'_>) -> Result<(), LowerError> {
    let joined = paired(fold, node, |first, second| format!("{first}{second}"))?;
    if let Some(name) = node.output.first() {
        fold.strings.insert(String::from(*name), joined);
    }
    Ok(())
}

/// `Equal(A, B)` over two lower-time string tensors: a `bool` folded leaf of the broadcast
/// shape, `np.equal(a, b)` in `op_equal.py`. The leaf is float-tagged like every folded leaf and a
/// graph output retags it to its declared `bool`; `constant_dtypes` records the `bool` type.
fn fold_string_equal(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let (dims, hits) = paired(fold, node, |first, second| {
        ConstantLiteral::from(first == second)
    })?;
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

/// Binds a folded numeric result as the node's first output leaf and records its declared
/// element type `element_id` in `constant_dtypes`.
fn bind_numeric_output(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
    dims: Vec<u64>,
    data: Vec<ConstantLiteral>,
    element_id: i32,
) {
    if let Some(name) = node.output.first() {
        let leaf = bind_folded_leaf(program, fold, name, &dims, data);
        values.insert(String::from(*name), Value::leaf(leaf, dims));
        let declared = onnx_dtype_to_op_dtype(element_id);
        fold.constant_dtypes.insert(String::from(*name), declared);
    }
}

/// Folds `node` when it reads a lower-time string tensor; false when it reads none.
pub(super) fn fold_over_strings(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<bool, LowerError> {
    if !node
        .input
        .iter()
        .any(|name| fold.strings.contains_key(*name))
    {
        return Ok(false);
    }
    match node.op_type {
        "StringConcat" => fold_string_concat(fold, node).map(|()| true),
        "Equal" => fold_string_equal(program, values, fold, node).map(|()| true),
        "StringNormalizer" => string_normalizer::fold_string_normalizer(fold, node).map(|()| true),
        "StringSplit" => {
            string_split::fold_string_split(program, values, fold, node).map(|()| true)
        }
        "RegexFullMatch" => {
            regex_full_match::fold_regex_full_match(program, values, fold, node).map(|()| true)
        }
        "LabelEncoder" => {
            label_encoder::fold_label_encoder(program, values, fold, node).map(|()| true)
        }
        "CategoryMapper" => {
            category_mapper::fold_category_mapper(program, values, fold, node).map(|()| true)
        }
        "OneHotEncoder" => {
            one_hot_encoder::fold_one_hot_encoder(program, values, fold, node).map(|()| true)
        }
        _ => Ok(false),
    }
}

/// The refusal for a string op that reads no lower-time string tensor.
pub(super) fn refuse_unfolded(node: &NodeProto<'_>) -> Result<(), LowerError> {
    let reason = format!("{} inputs are not lower-time string tensors", node.op_type);
    Err(refuse(node, reason))
}

/// Records `tensor` as the lower-time string tensor `name`.
pub(super) fn bind_string_input(fold: &mut FoldState, name: &str, tensor: &StringTensor) {
    fold.strings.insert(String::from(name), tensor.clone());
}
