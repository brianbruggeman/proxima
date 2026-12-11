//! Display text of the four errors typed evaluation raises (PROXIMAONNX-88).

use proxima_numeric::{DType, FloatLayout};
use proxima_tensor::{NodeId, TensorError};

fn dtype(name: &str) -> Result<DType, String> {
    let layout = FloatLayout::from_name(name).ok_or_else(|| format!("no layout named {name}"))?;
    Ok(DType::Layout(layout))
}

#[test]
fn format_mismatch_names_node_and_both_dtypes() -> Result<(), String> {
    let error = TensorError::FormatMismatch {
        node: NodeId(3),
        expected: dtype("uint8")?,
        found: dtype("int64")?,
    };
    let want = "node %3 reads a Int64 slot where UInt8 is required";
    (error.to_string() == want)
        .then_some(())
        .ok_or_else(|| error.to_string())
}

#[test]
fn slot_missing_names_node() -> Result<(), String> {
    let error = TensorError::SlotMissing { node: NodeId(7) };
    let want = "node %7 has no slot to read";
    (error.to_string() == want)
        .then_some(())
        .ok_or_else(|| error.to_string())
}

#[test]
fn invalid_bool_byte_names_input_index_and_byte() -> Result<(), String> {
    let error = TensorError::InvalidBoolByte {
        input: "mask".to_string(),
        index: 5,
        byte: 2,
    };
    let want = "input mask element 5 is byte 2, which is neither 0 nor 1";
    (error.to_string() == want)
        .then_some(())
        .ok_or_else(|| error.to_string())
}

#[test]
fn not_representable_names_node_and_dtype() -> Result<(), String> {
    let error = TensorError::NotRepresentable {
        node: NodeId(2),
        dtype: dtype("int32")?,
    };
    let want = "node %2 cannot store a value that Int32 does not represent";
    (error.to_string() == want)
        .then_some(())
        .ok_or_else(|| error.to_string())
}

#[test]
fn past_exact_limit_names_node_dtype_and_limit() -> Result<(), String> {
    let error = TensorError::PastExactLimit {
        node: NodeId(720),
        dtype: dtype("int32")?,
        limit: 16_777_216,
    };
    let want = "node %720 cannot store a value past 16777216 in Int32: the compute word holds integers exactly only below 16777216";
    (error.to_string() == want)
        .then_some(())
        .ok_or_else(|| error.to_string())
}
