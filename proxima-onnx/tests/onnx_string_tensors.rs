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
    decode_initializers, decode_string_tensor, element_format, lower_graph_with_strings,
};
use proxima_onnx::messages::{
    GraphProto, NodeProto, TypeProto, TypeProtoTensor, TypeValue, ValueInfoProto,
};
use proxima_onnx::{Lowered, decode_numeric_tensor, decode_tensor};

const STRING_ELEMENT_ID: i32 = 8;
const BOOL_ELEMENT_ID: i32 = 9;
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

macro_rules! node_file {
    ($test:literal, $file:literal) => {
        include_bytes!(concat!(
            "fixtures/string_tensors/",
            $test,
            ".",
            $file,
            ".pb"
        ))
    };
}

fn binary_graph(op_type: &'static str) -> GraphProto<'static> {
    let node = NodeProto {
        input: vec!["x", "y"],
        output: vec!["z"],
        op_type,
        name: "combine",
        ..NodeProto::default()
    };
    GraphProto {
        node: vec![node],
        input: vec![string_info("x"), string_info("y")],
        output: vec![string_info("z")],
        ..GraphProto::default()
    }
}

fn lower_binary(op_type: &'static str, left: &[u8], right: &[u8]) -> Option<StringTensor> {
    let graph = binary_graph(op_type);
    let decoded = decode_initializers(&graph).expect("no initializers");
    let mut structures = NamedStructures::new();
    structures.insert("x".to_string(), InputStructure::Strings(strings_of(left)));
    structures.insert("y".to_string(), InputStructure::Strings(strings_of(right)));
    let pinned = NamedTensors::new();
    let lowering =
        lower_graph_with_strings(&graph, &BTreeMap::new(), &decoded, (&pinned, &structures));
    let (_, mut strings) = lowering.expect("string op lowers");
    strings.remove("z")
}

fn concat_gives(left: &[u8], right: &[u8], want: &[u8]) {
    assert_eq!(
        lower_binary("StringConcat", left, right),
        Some(strings_of(want))
    );
}

#[test]
fn concat_joins_each_pair_of_a_two_element_tensor() {
    concat_gives(
        node_file!("test_string_concat", "input_0"),
        node_file!("test_string_concat", "input_1"),
        node_file!("test_string_concat", "output_0"),
    );
}

#[test]
fn concat_broadcasts_a_one_element_operand_over_three() {
    concat_gives(
        node_file!("test_string_concat_broadcasting", "input_0"),
        node_file!("test_string_concat_broadcasting", "input_1"),
        node_file!("test_string_concat_broadcasting", "output_0"),
    );
}

#[test]
fn concat_with_an_empty_string_keeps_the_other_side() {
    concat_gives(
        node_file!("test_string_concat_empty_string", "input_0"),
        node_file!("test_string_concat_empty_string", "input_1"),
        node_file!("test_string_concat_empty_string", "output_0"),
    );
}

#[test]
fn concat_joins_utf8_elements_without_splitting_a_character() {
    concat_gives(
        node_file!("test_string_concat_utf8", "input_0"),
        node_file!("test_string_concat_utf8", "input_1"),
        node_file!("test_string_concat_utf8", "output_0"),
    );
}

#[test]
fn concat_of_two_scalars_is_a_scalar() {
    concat_gives(
        node_file!("test_string_concat_zero_dimensional", "input_0"),
        node_file!("test_string_concat_zero_dimensional", "input_1"),
        node_file!("test_string_concat_zero_dimensional", "output_0"),
    );
}

#[test]
fn concat_does_not_return_another_cases_expected_output() {
    let got = lower_binary(
        "StringConcat",
        node_file!("test_string_concat", "input_0"),
        node_file!("test_string_concat", "input_1"),
    );

    let other = strings_of(node_file!("test_string_concat_broadcasting", "output_0"));
    assert_ne!(got, Some(other));
}

fn bool_info(name: &'static str) -> ValueInfoProto<'static> {
    let mut info = string_info(name);
    info.r#type = Some(TypeProto {
        value: Some(TypeValue::Tensor(TypeProtoTensor {
            elem_type: BOOL_ELEMENT_ID,
            shape: None,
        })),
        denotation: "",
    });
    info
}

fn lower_equal(left: &[u8], right: &[u8]) -> Lowered {
    let graph = GraphProto {
        output: vec![bool_info("z")],
        ..binary_graph("Equal")
    };
    let decoded = decode_initializers(&graph).expect("no initializers");
    let mut structures = NamedStructures::new();
    structures.insert("x".to_string(), InputStructure::Strings(strings_of(left)));
    structures.insert("y".to_string(), InputStructure::Strings(strings_of(right)));
    let pinned = NamedTensors::new();
    let lowering =
        lower_graph_with_strings(&graph, &BTreeMap::new(), &decoded, (&pinned, &structures));
    lowering.expect("string equal lowers").0
}

fn equal_gives(left: &[u8], right: &[u8], want: &[u8]) {
    let lowered = lower_equal(left, right);
    let expected = decode_tensor(want).expect("node test output is a TensorProto");
    let dims = expected
        .dims
        .iter()
        .map(|&dim| dim as u64)
        .collect::<Vec<_>>();
    let (_, node) = lowered.graph_outputs[0].clone();
    let bool_dtype = element_format(BOOL_ELEMENT_ID)
        .expect("bool has a format")
        .to_dtype();

    assert_eq!(Some(lowered.program[node.0 as usize].dtype()), bool_dtype);
    assert_eq!(lowered.graph_output_shapes[0].1, dims);
    assert_eq!(
        lowered.initializers[0].1,
        decode_numeric_tensor(&expected).expect("bool output decodes")
    );
}

#[test]
fn equal_compares_two_string_tensors_element_by_element() {
    equal_gives(
        node_file!("test_equal_string", "input_0"),
        node_file!("test_equal_string", "input_1"),
        node_file!("test_equal_string", "output_0"),
    );
}

#[test]
fn equal_broadcasts_a_one_element_string_operand() {
    equal_gives(
        node_file!("test_equal_string_broadcast", "input_0"),
        node_file!("test_equal_string_broadcast", "input_1"),
        node_file!("test_equal_string_broadcast", "output_0"),
    );
}

#[test]
fn equal_of_identical_strings_is_not_the_expected_mixed_output() {
    let lowered = lower_equal(
        node_file!("test_equal_string", "input_0"),
        node_file!("test_equal_string", "input_0"),
    );

    let expected = decode_tensor(node_file!("test_equal_string", "output_0")).expect("tensor");
    let words = decode_numeric_tensor(&expected).expect("bool output decodes");
    assert_ne!(lowered.initializers[0].1, words);
}

#[test]
fn a_string_op_this_lowering_lacks_stays_an_unsupported_op() {
    let graph = binary_graph("InventedOpAlpha");
    let decoded = decode_initializers(&graph).expect("no initializers");
    let mut structures = NamedStructures::new();
    let words = strings_of(node_file!("test_string_concat", "input_0"));
    structures.insert("x".to_string(), InputStructure::Strings(words.clone()));
    structures.insert("y".to_string(), InputStructure::Strings(words));
    let pinned = NamedTensors::new();

    let refusal =
        lower_graph_with_strings(&graph, &BTreeMap::new(), &decoded, (&pinned, &structures))
            .expect_err("InventedOpAlpha is not lowered");

    assert!(
        matches!(refusal, LowerError::UnsupportedOp { .. }),
        "{refusal}"
    );
}

#[test]
fn concat_of_operands_that_do_not_broadcast_is_refused_by_name() {
    let graph = binary_graph("StringConcat");
    let decoded = decode_initializers(&graph).expect("no initializers");
    let mut structures = NamedStructures::new();
    let wide = strings_of(node_file!("test_string_concat_broadcasting", "input_0"));
    let narrow = strings_of(node_file!("test_string_concat", "input_0"));
    structures.insert("x".to_string(), InputStructure::Strings(wide));
    structures.insert("y".to_string(), InputStructure::Strings(narrow));
    let pinned = NamedTensors::new();

    let refusal =
        lower_graph_with_strings(&graph, &BTreeMap::new(), &decoded, (&pinned, &structures))
            .expect_err("[3] and [2] do not broadcast");

    assert!(
        refusal.to_string().contains("do not broadcast"),
        "{refusal}"
    );
}
