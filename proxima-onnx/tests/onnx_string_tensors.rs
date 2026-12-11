//! String tensors are lower-time structure: a string graph input is read from
//! its `TensorProto`'s `string_data` ([`proxima_onnx::lower::decode_string_tensor`]),
//! pinned as [`proxima_onnx::lower::InputStructure::Strings`], held in the fold
//! state with no IR node, and returned by
//! [`proxima_onnx::lower::lower_graph_with_strings`]. The values are the ONNX
//! node test `test_equal_string`'s real input files; each case has a control
//! that alters the expectation.

#![allow(clippy::expect_used)]

use std::collections::BTreeMap;

use proxima_onnx::lower::{
    InputStructure, LowerError, NamedStrings, NamedStructures, NamedTensors, StringTensor,
    decode_initializers, decode_string_tensor, lower_graph_with_strings,
};
use proxima_onnx::messages::{
    GraphProto, NodeProto, TypeProto, TypeProtoTensor, TypeValue, ValueInfoProto,
};
use proxima_onnx::{Lowered, decode_tensor};

const STRING_ELEMENT_ID: i32 = 8;
const FIRST_INPUT: &[u8] = include_bytes!("fixtures/string_tensors/test_equal_string.input_0.pb");
const SECOND_INPUT: &[u8] = include_bytes!("fixtures/string_tensors/test_equal_string.input_1.pb");

fn string_info(name: &'static str) -> ValueInfoProto<'static> {
    ValueInfoProto {
        name,
        r#type: Some(TypeProto {
            value: Some(TypeValue::Tensor(TypeProtoTensor {
                elem_type: STRING_ELEMENT_ID,
                shape: None,
            })),
            denotation: "",
        }),
        ..ValueInfoProto::default()
    }
}

fn identity_graph() -> GraphProto<'static> {
    let node = NodeProto {
        input: vec!["x"],
        output: vec!["y"],
        op_type: "Identity",
        name: "forward",
        ..NodeProto::default()
    };
    GraphProto {
        node: vec![node],
        input: vec![string_info("x")],
        output: vec![string_info("y")],
        ..GraphProto::default()
    }
}

fn strings_of(bytes: &[u8]) -> StringTensor {
    let tensor = decode_tensor(bytes).expect("node test file is a TensorProto");
    decode_string_tensor(&tensor).expect("node test file holds utf-8 strings")
}

fn lower_identity(input: StringTensor) -> Result<(Lowered, NamedStrings), LowerError> {
    let graph = identity_graph();
    let decoded = decode_initializers(&graph)?;
    let mut structures = NamedStructures::new();
    structures.insert("x".to_string(), InputStructure::Strings(input));
    let pinned = NamedTensors::new();
    lower_graph_with_strings(&graph, &BTreeMap::new(), &decoded, (&pinned, &structures))
}

#[test]
fn a_string_tensor_file_decodes_to_its_dims_and_elements() {
    let (dims, elements) = strings_of(FIRST_INPUT);

    assert_eq!(dims, vec![2]);
    assert_eq!(elements, vec!["string1", "string2"]);
}

#[test]
fn identity_over_a_string_input_round_trips_it_with_no_ir_node() {
    let input = strings_of(FIRST_INPUT);

    let (lowered, strings) = lower_identity(input.clone()).expect("string identity lowers");

    assert_eq!(strings.get("y"), Some(&input));
    assert!(lowered.graph_inputs.is_empty());
    assert!(lowered.graph_outputs.is_empty());
}

#[test]
fn identity_over_other_strings_does_not_return_the_first_file() {
    let first = strings_of(FIRST_INPUT);
    let second = strings_of(SECOND_INPUT);

    let (_, strings) = lower_identity(second).expect("string identity lowers");

    assert_ne!(strings.get("y"), Some(&first));
}

#[test]
fn a_string_input_with_no_pinned_strings_is_refused_by_name() {
    let graph = identity_graph();
    let decoded = decode_initializers(&graph).expect("no initializers");
    let (pinned, structures) = (NamedTensors::new(), NamedStructures::new());

    let refusal =
        lower_graph_with_strings(&graph, &BTreeMap::new(), &decoded, (&pinned, &structures))
            .expect_err("a string input must be pinned");

    assert!(refusal.to_string().contains("\"x\""), "{refusal}");
}
