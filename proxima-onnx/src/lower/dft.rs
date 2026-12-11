//! `DFT` (opset 17 to 20): the operand and attribute resolution, then one of two lowerings. The
//! complex transform runs through pocketfft's passes ([`super::dft_frame`]); the matrix form
//! ([`super::dft_matrix`]) covers what the passes do not yet.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use proxima_tensor::Op;

use super::dft_frame::lower_complex;
use super::dft_matrix::dft_steps;
use super::extra::reject;
use super::function::lower_body;
use super::{FoldState, LowerError, Value, attr_int, folded_array, lookup, optional_input};
use crate::messages::NodeProto;

/// What one DFT body transforms: operand names, the operand shape (last
/// dimension 1 for real, 2 for complex), and the resolved attributes.
pub(super) struct DftSpec<'name> {
    pub(super) input: &'name str,
    pub(super) output: &'name str,
    pub(super) shape: Vec<u64>,
    pub(super) axis: usize,
    pub(super) length: u64,
    pub(super) onesided: bool,
    pub(super) inverse: bool,
}

/// `DFT(input, dft_length?, axis?)` into `output`.
pub(super) fn lower_dft(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let shape = lookup(values, node, 0)?.shape.clone();
    let axis = dft_axis(node, fold, shape.len())?;
    let onesided = attr_int(node, "onesided").unwrap_or(0) != 0;
    let inverse = attr_int(node, "inverse").unwrap_or(0) != 0;
    let length = dft_length(node, fold, shape[axis], (inverse, onesided))?;
    let input = node.input.first().copied().unwrap_or("");
    let output = node.output.first().copied().unwrap_or("");
    let spec = DftSpec {
        input,
        output,
        shape,
        axis,
        length,
        onesided,
        inverse,
    };
    if lower_complex(program, values, fold, node, &spec)? {
        return Ok(());
    }
    let body = dft_steps(node, &spec)?;
    lower_body(program, values, fold, &body)
}

pub(super) fn constant_scalar(
    node: &NodeProto<'_>,
    fold: &FoldState,
    index: usize,
) -> Result<Option<i64>, LowerError> {
    let Some(name) = optional_input(node, index) else {
        return Ok(None);
    };
    let data = folded_array(fold, name).filter(|data| data.len() == 1);
    let found = data.ok_or_else(|| {
        reject(
            node,
            format!("{} input {index} must be a lower-time scalar", node.op_type),
        )
    })?;
    Ok(Some(found[0] as i64))
}

fn dft_axis(node: &NodeProto<'_>, fold: &FoldState, rank: usize) -> Result<usize, LowerError> {
    let declared = match attr_int(node, "axis") {
        Some(axis) => axis,
        None => constant_scalar(node, fold, 2)?.ok_or_else(|| {
            reject(
                node,
                String::from("DFT axis is neither an attribute nor an input; its default depends on the opset"),
            )
        })?,
    };
    let signed = rank as i64;
    let axis = if declared < 0 {
        declared + signed
    } else {
        declared
    };
    if axis < 0 || axis >= signed - 1 {
        let reason = format!("DFT axis {declared} is outside the signal axes of rank {rank}");
        return Err(reject(node, reason));
    }
    Ok(axis as usize)
}

fn dft_length(
    node: &NodeProto<'_>,
    fold: &FoldState,
    extent: u64,
    (inverse, onesided): (bool, bool),
) -> Result<u64, LowerError> {
    let default = if inverse && onesided {
        2 * extent.saturating_sub(1)
    } else {
        extent
    };
    let length = constant_scalar(node, fold, 1)?.unwrap_or(default as i64);
    if length < 1 {
        return Err(reject(
            node,
            format!("DFT dft_length {length} must be positive"),
        ));
    }
    Ok(length as u64)
}
