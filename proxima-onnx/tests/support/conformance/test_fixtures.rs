#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::fs;

use tempfile::TempDir;

use proxima_onnx::messages::AttributeProto;
use proxima_onnx::{
    Dimension, DimensionValue, GraphProto, ModelProto, NodeProto, OperatorSetIdProto, TensorProto,
    TensorShapeProto, TypeProto, TypeProtoTensor, TypeValue, ValueInfoProto, write_model_proto,
};

pub(super) const SHAPE: [i64; 2] = [2, 3];

// element type is inferred from TensorProto::float_data, never spelled here
pub(super) fn left() -> TensorProto<'static> {
    TensorProto {
        float_data: vec![0.5, -1.25, 2.0, 3.5, -0.75, 10.0],
        ..TensorProto::default()
    }
}

pub(super) fn right() -> TensorProto<'static> {
    TensorProto {
        float_data: vec![1.5, 0.25, -2.0, 0.5, 4.75, -6.0],
        ..TensorProto::default()
    }
}

pub(super) fn sum() -> TensorProto<'static> {
    TensorProto {
        float_data: vec![2.0, -1.0, 0.0, 4.0, 4.0, 4.0],
        ..TensorProto::default()
    }
}

fn float_input(name: &'static str) -> ValueInfoProto<'static> {
    let dim = |extent: i64| Dimension {
        value: Some(DimensionValue::Value(extent)),
        denotation: "",
    };
    ValueInfoProto {
        name,
        r#type: Some(TypeProto {
            value: Some(TypeValue::Tensor(TypeProtoTensor {
                elem_type: 1,
                shape: Some(TensorShapeProto {
                    dim: SHAPE.iter().map(|&extent| dim(extent)).collect(),
                }),
            })),
            denotation: "",
        }),
        doc_string: "",
    }
}

pub(super) fn symbolic_input(name: &'static str, param: &'static str) -> ValueInfoProto<'static> {
    let mut info = float_input(name);
    if let Some(TypeValue::Tensor(tensor)) = info
        .r#type
        .as_mut()
        .and_then(|declared| declared.value.as_mut())
    {
        tensor.shape = Some(TensorShapeProto {
            dim: vec![Dimension {
                value: Some(DimensionValue::Param(param)),
                denotation: "",
            }],
        });
    }
    info
}

pub(super) fn model_bytes(op_type: &'static str, inputs: &[&'static str]) -> Vec<u8> {
    model_bytes_with(op_type, inputs, Vec::new())
}

pub(super) fn model_bytes_with(
    op_type: &'static str,
    inputs: &[&'static str],
    attribute: Vec<AttributeProto<'static>>,
) -> Vec<u8> {
    let node = NodeProto {
        input: inputs.to_vec(),
        output: vec!["sum"],
        name: "node_0",
        op_type,
        attribute,
        ..NodeProto::default()
    };
    let graph = GraphProto {
        node: vec![node],
        name: "test_graph",
        input: inputs.iter().map(|&name| float_input(name)).collect(),
        output: vec![ValueInfoProto {
            name: "sum",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    };
    write_model_proto(&ModelProto {
        ir_version: 8,
        opset_import: vec![OperatorSetIdProto {
            domain: "",
            version: 13,
        }],
        producer_name: "backend-test",
        graph: Some(graph),
        ..ModelProto::default()
    })
}

// the TensorProto layout the suite's own input_0.pb files use: unpacked
// dims (field 1), data_type (2), raw_data (9); every length here is < 128
pub(super) fn tensor_bytes(dims: &[i64], tensor: &TensorProto<'_>) -> Vec<u8> {
    let raw = tensor
        .float_data
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect::<Vec<u8>>();
    let mut bytes = dims
        .iter()
        .flat_map(|&extent| [0x08, extent as u8])
        .collect::<Vec<u8>>();
    bytes.extend([0x10, 0x01, 0x4a, raw.len() as u8]);
    bytes.extend(raw);
    bytes
}

pub(super) fn write_test_dir(
    model: &[u8],
    inputs: &[TensorProto<'_>],
    outputs: &[TensorProto<'_>],
) -> TempDir {
    write_test_dir_with_output_dims(model, inputs, outputs, &SHAPE)
}

pub(super) fn write_test_dir_with_output_dims(
    model: &[u8],
    inputs: &[TensorProto<'_>],
    outputs: &[TensorProto<'_>],
    output_dims: &[i64],
) -> TempDir {
    let root = tempfile::tempdir().expect("tempdir");
    fs::write(root.path().join("model.onnx"), model).expect("write model");
    let data_set = root.path().join("test_data_set_0");
    fs::create_dir(&data_set).expect("create data set");
    for (index, values) in inputs.iter().enumerate() {
        let path = data_set.join(format!("input_{index}.pb"));
        fs::write(path, tensor_bytes(&SHAPE, values)).expect("write input");
    }
    for (index, values) in outputs.iter().enumerate() {
        let path = data_set.join(format!("output_{index}.pb"));
        fs::write(path, tensor_bytes(output_dims, values)).expect("write output");
    }
    root
}

fn typed_output(name: &'static str, elem_type: i32) -> ValueInfoProto<'static> {
    let dim = |extent: i64| Dimension {
        value: Some(DimensionValue::Value(extent)),
        denotation: "",
    };
    ValueInfoProto {
        name,
        r#type: Some(TypeProto {
            value: Some(TypeValue::Tensor(TypeProtoTensor {
                elem_type,
                shape: Some(TensorShapeProto {
                    dim: SHAPE.iter().map(|&extent| dim(extent)).collect(),
                }),
            })),
            denotation: "",
        }),
        doc_string: "",
    }
}

pub(super) fn comparison_model_bytes(op_type: &'static str, output_elem_type: i32) -> Vec<u8> {
    let node = NodeProto {
        input: vec!["x", "y"],
        output: vec!["mask"],
        name: "node_0",
        op_type,
        ..NodeProto::default()
    };
    let graph = GraphProto {
        node: vec![node],
        name: "test_graph",
        input: vec![float_input("x"), float_input("y")],
        output: vec![typed_output("mask", output_elem_type)],
        ..GraphProto::default()
    };
    write_model_proto(&ModelProto {
        ir_version: 8,
        opset_import: vec![OperatorSetIdProto {
            domain: "",
            version: 13,
        }],
        producer_name: "backend-test",
        graph: Some(graph),
        ..ModelProto::default()
    })
}

// a Bool TensorProto the way the suite stores one: dims, data_type, one raw byte per element
fn bool_tensor_bytes(dims: &[i64], values: &[bool], data_type: u8) -> Vec<u8> {
    let mut bytes = dims
        .iter()
        .flat_map(|&extent| [0x08, extent as u8])
        .collect::<Vec<u8>>();
    bytes.extend([0x10, data_type, 0x4a, values.len() as u8]);
    bytes.extend(values.iter().map(|&value| u8::from(value)));
    bytes
}

pub(super) fn write_bool_test_dir(model: &[u8], expected: &[bool], data_type: u8) -> TempDir {
    let root = tempfile::tempdir().expect("tempdir");
    fs::write(root.path().join("model.onnx"), model).expect("write model");
    let data_set = root.path().join("test_data_set_0");
    fs::create_dir(&data_set).expect("create data set");
    for (index, values) in [left(), right()].iter().enumerate() {
        let path = data_set.join(format!("input_{index}.pb"));
        fs::write(path, tensor_bytes(&SHAPE, values)).expect("write input");
    }
    let path = data_set.join("output_0.pb");
    fs::write(path, bool_tensor_bytes(&SHAPE, expected, data_type)).expect("write output");
    root
}

pub(super) const BOOL_ELEM_TYPE: i32 = 9;
pub(super) const LESS_MASK: [bool; 6] = [true, true, false, false, true, false];
