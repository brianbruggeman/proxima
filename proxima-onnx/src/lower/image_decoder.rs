//! `ImageDecoder`, folded at lower time.
//!
//! The output extent `[height, width, channels]` is in the encoded bytes' header, so the bytes
//! (input 0) are a lower-time constant (`CONSTANT_SLOTS`, `lower_time_inputs`). [`crate::image`]
//! decodes them and the samples are bound as a folded leaf through `bind_folded_leaf`, tagged
//! `uint8` in `constant_dtypes`. No `Op` and no `ScalarOp` is added. This is `op_image_decoder.py`.

use alloc::collections::BTreeMap;
use alloc::string::ToString;
use alloc::vec::Vec;

use proxima_tensor::op::ConstantLiteral;

use super::extra::reject;
use super::{
    FoldState, LowerError, Value, attr_str, bind_folded_leaf, folded_array, onnx_dtype_to_op_dtype,
};
use crate::image::{self, PixelFormat, Raster};
use crate::messages::NodeProto;
use crate::types::DataType;

fn encoded_bytes(fold: &FoldState, node: &NodeProto<'_>) -> Result<Vec<u8>, LowerError> {
    let name = node.input.first().copied().unwrap_or_default();
    let data = folded_array(fold, name).ok_or_else(|| {
        reject(
            node,
            "ImageDecoder's output shape depends on the encoded bytes, so input 0 must be a lower-time constant"
                .to_string(),
        )
    })?;
    data.iter()
        .map(|&value| {
            let byte = value as u8;
            (value.fract() == 0.0 && ConstantLiteral::from(byte) == value).then_some(byte)
        })
        .collect::<Option<Vec<u8>>>()
        .ok_or_else(|| {
            reject(
                node,
                "the encoded bytes hold a value outside 0..=255".to_string(),
            )
        })
}

fn decoded(fold: &FoldState, node: &NodeProto<'_>) -> Result<Raster, LowerError> {
    let encoded = encoded_bytes(fold, node)?;
    let format = PixelFormat::parse(attr_str(node, "pixel_format"));
    format
        .and_then(|format| image::decode(&encoded)?.into_format(format))
        .map_err(|error| reject(node, error.to_string()))
}

/// `ImageDecoder(encoded)` with `encoded` a lower-time constant: the decoded `uint8` image as
/// `[height, width, channels]`, in the node's `pixel_format` (`RGB` by default, `BGR`, or
/// `Grayscale` with one channel). A container or field [`crate::image`] does not implement errors
/// naming it.
pub(super) fn lower_image_decoder(
    program: &mut Vec<proxima_tensor::Op>,
    values: &mut BTreeMap<alloc::string::String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let raster = decoded(fold, node)?;
    let shape = [raster.height, raster.width, raster.channels].map(|extent| extent as u64);
    let literals: Vec<ConstantLiteral> = raster
        .samples
        .iter()
        .map(|&sample| ConstantLiteral::from(sample))
        .collect();
    if let Some(name) = node.output.first() {
        let leaf = bind_folded_leaf(program, fold, name, &shape, literals);
        fold.constant_dtypes.insert(
            (*name).to_string(),
            onnx_dtype_to_op_dtype(DataType::Uint8 as i32),
        );
        values.insert((*name).into(), Value::leaf(leaf, shape.to_vec()));
    }
    Ok(())
}
