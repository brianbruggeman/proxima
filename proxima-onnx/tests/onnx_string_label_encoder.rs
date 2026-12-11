//! `LabelEncoder` (`ai.onnx.ml`) over a lower-time string tensor. The attributes are the ONNX node
//! tests `test_ai_onnx_ml_label_encoder_{string_int,string_int_no_default,tensor_mapping,
//! tensor_value_only_mapping}`'s own, the input and expected files are theirs; each case has a
//! control that alters the expectation, and the refusals name their cause.

#![allow(clippy::expect_used)]

use std::collections::BTreeMap;

use proxima_onnx::lower::{
    InputStructure, LowerError, NamedStrings, NamedStructures, NamedTensors, StringTensor,
    decode_initializers, decode_string_tensor, element_format, lower_graph_with_strings,
};
use proxima_onnx::messages::{
    AttributeProto, Dimension, DimensionValue, GraphProto, NodeProto, TensorProto,
    TensorShapeProto, TypeProto, TypeProtoTensor, TypeValue, ValueInfoProto,
};
use proxima_onnx::{Lowered, decode_numeric_tensor, decode_tensor};
use proxima_tensor::op::ConstantLiteral;

const STRING_ELEMENT_ID: i32 = 8;
const INT64_ELEMENT_ID: i32 = 7;
const INT16_ELEMENT_ID: i32 = 5;
const FIRST_INEXACT_INTEGER: i64 = 16_777_217;

type Words = (Vec<u64>, Vec<ConstantLiteral>);

macro_rules! node_file {
    ($test:literal, $file:literal) => {
        include_bytes!(concat!(
            "fixtures/string_tensors/test_ai_onnx_ml_label_encoder_",
            $test,
            ".",
            $file,
            ".pb"
        ))
    };
}

fn info(name: &'static str, elem_type: i32) -> ValueInfoProto<'static> {
    ValueInfoProto {
        name,
        r#type: Some(TypeProto {
            value: Some(TypeValue::Tensor(TypeProtoTensor {
                elem_type,
                shape: None,
            })),
            denotation: "",
        }),
        ..ValueInfoProto::default()
    }
}

fn strings_of(bytes: &[u8]) -> StringTensor {
    let tensor = decode_tensor(bytes).expect("node test file is a TensorProto");
    decode_string_tensor(&tensor).expect("node test file holds utf-8 strings")
}

fn named(name: &'static str) -> AttributeProto<'static> {
    AttributeProto {
        name,
        ..AttributeProto::default()
    }
}

fn keys_strings() -> AttributeProto<'static> {
    AttributeProto {
        strings: vec![b"a", b"b", b"c"],
        ..named("keys_strings")
    }
}

fn values_int64s(ints: Vec<i64>) -> AttributeProto<'static> {
    AttributeProto {
        ints,
        ..named("values_int64s")
    }
}

fn default_int64(value: i64) -> AttributeProto<'static> {
    AttributeProto {
        i: value,
        ..named("default_int64")
    }
}

fn int_attributes(default: i64) -> Vec<AttributeProto<'static>> {
    vec![
        default_int64(default),
        keys_strings(),
        values_int64s(vec![0, 1, 2]),
    ]
}

fn tensor_attribute(name: &'static str, tensor: TensorProto<'static>) -> AttributeProto<'static> {
    AttributeProto {
        t: Some(tensor),
        ..named(name)
    }
}

fn int16_tensor(dims: Vec<i64>, data: Vec<i32>) -> TensorProto<'static> {
    TensorProto {
        dims,
        data_type: INT16_ELEMENT_ID,
        int32_data: data,
        ..TensorProto::default()
    }
}

fn keys_tensor() -> AttributeProto<'static> {
    let tensor = TensorProto {
        dims: vec![3],
        data_type: STRING_ELEMENT_ID,
        string_data: vec![b"a", b"b", b"c"],
        ..TensorProto::default()
    };
    tensor_attribute("keys_tensor", tensor)
}

fn values_tensor() -> AttributeProto<'static> {
    tensor_attribute("values_tensor", int16_tensor(vec![3], vec![0, 1, 2]))
}

fn default_tensor() -> AttributeProto<'static> {
    tensor_attribute("default_tensor", int16_tensor(vec![1], vec![42]))
}

fn encoder_graph(
    attribute: Vec<AttributeProto<'static>>,
    input_type: i32,
    output_type: i32,
) -> GraphProto<'static> {
    let node = NodeProto {
        input: vec!["x"],
        output: vec!["y"],
        op_type: "LabelEncoder",
        name: "encode",
        domain: "ai.onnx.ml",
        attribute,
        ..NodeProto::default()
    };
    GraphProto {
        node: vec![node],
        input: vec![info("x", input_type)],
        output: vec![info("y", output_type)],
        ..GraphProto::default()
    }
}

fn lower_encoder(
    attribute: Vec<AttributeProto<'static>>,
    output_type: i32,
    input: StringTensor,
) -> Result<(Lowered, NamedStrings), LowerError> {
    let graph = encoder_graph(attribute, STRING_ELEMENT_ID, output_type);
    let decoded = decode_initializers(&graph).expect("no initializers");
    let mut structures = NamedStructures::new();
    structures.insert("x".to_string(), InputStructure::Strings(input));
    let pinned = NamedTensors::new();
    lower_graph_with_strings(&graph, &BTreeMap::new(), &decoded, (&pinned, &structures))
}

fn encoded(attribute: Vec<AttributeProto<'static>>, output_type: i32, input: &[u8]) -> Words {
    let (lowered, _) =
        lower_encoder(attribute, output_type, strings_of(input)).expect("label encoder lowers");
    (
        lowered.graph_output_shapes[0].1.clone(),
        lowered.initializers[0].1.clone(),
    )
}

fn expected_of(bytes: &[u8]) -> Words {
    let expected = decode_tensor(bytes).expect("node test output is a TensorProto");
    let dims = expected.dims.iter().map(|&dim| dim as u64).collect();
    let words = decode_numeric_tensor(&expected).expect("integer output decodes");
    (dims, words)
}

#[test]
fn string_keys_map_to_int64_values_with_the_default_for_a_missing_key() {
    let attribute = int_attributes(42);

    let got = encoded(
        attribute,
        INT64_ELEMENT_ID,
        node_file!("string_int", "input_0"),
    );

    let want = expected_of(node_file!("string_int", "output_0"));
    assert_eq!(got, want);
    assert_eq!(got, (vec![5], vec![0.0, 1.0, 42.0, 2.0, 42.0]));
}

#[test]
fn an_absent_default_int64_is_the_schema_default_of_minus_one() {
    let attribute = vec![keys_strings(), values_int64s(vec![0, 1, 2])];

    let got = encoded(
        attribute,
        INT64_ELEMENT_ID,
        node_file!("string_int_no_default", "input_0"),
    );

    let want = expected_of(node_file!("string_int_no_default", "output_0"));
    assert_eq!(got, want);
    assert_eq!(got.1, vec![0.0, 1.0, -1.0, 2.0, -1.0]);
}

#[test]
fn tensor_keys_and_values_map_with_the_default_tensor() {
    let attribute = vec![default_tensor(), keys_tensor(), values_tensor()];

    let got = encoded(
        attribute,
        INT16_ELEMENT_ID,
        node_file!("tensor_mapping", "input_0"),
    );

    let want = expected_of(node_file!("tensor_mapping", "output_0"));
    assert_eq!(got, want);
    assert_eq!(got.1, vec![0.0, 1.0, 42.0, 2.0, 42.0]);
}

#[test]
fn string_keys_with_a_value_tensor_map_with_the_default_tensor() {
    let attribute = vec![default_tensor(), keys_strings(), values_tensor()];

    let got = encoded(
        attribute,
        INT16_ELEMENT_ID,
        node_file!("tensor_value_only_mapping", "input_0"),
    );

    let want = expected_of(node_file!("tensor_value_only_mapping", "output_0"));
    assert_eq!(got, want);
}

#[test]
fn the_output_leaf_carries_the_tensor_values_declared_type() {
    let attribute = vec![default_tensor(), keys_tensor(), values_tensor()];
    let input = strings_of(node_file!("tensor_mapping", "input_0"));

    let (lowered, _) = lower_encoder(attribute, INT16_ELEMENT_ID, input).expect("lowers");

    let (_, node) = lowered.graph_outputs[0].clone();
    let declared = element_format(INT16_ELEMENT_ID)
        .expect("int16 has a format")
        .to_dtype();
    assert_eq!(Some(lowered.program[node.0 as usize].dtype()), declared);
}

#[test]
fn control_a_wrong_default_is_not_the_node_test_output() {
    let attribute = int_attributes(7);

    let got = encoded(
        attribute,
        INT64_ELEMENT_ID,
        node_file!("string_int", "input_0"),
    );

    assert_ne!(got, expected_of(node_file!("string_int", "output_0")));
}

fn default_string(value: &'static str) -> AttributeProto<'static> {
    AttributeProto {
        s: value.as_bytes(),
        ..named("default_string")
    }
}

fn string_values() -> AttributeProto<'static> {
    AttributeProto {
        strings: vec![b"alpha", b"beta", b"gamma"],
        ..named("values_strings")
    }
}

fn encoded_strings(attribute: Vec<AttributeProto<'static>>) -> StringTensor {
    let input = strings_of(node_file!("string_int", "input_0"));
    let (_, mut strings) =
        lower_encoder(attribute, STRING_ELEMENT_ID, input).expect("label encoder lowers");
    strings
        .remove("y")
        .expect("a string output stays in the fold state")
}

#[test]
fn string_values_stay_a_string_output_with_the_named_default() {
    let attribute = vec![default_string("none"), keys_strings(), string_values()];

    let got = encoded_strings(attribute);

    let want = ["alpha", "beta", "none", "gamma", "none"].map(String::from);
    assert_eq!(got, (vec![5], want.to_vec()));
}

#[test]
fn an_absent_default_string_is_the_schema_default_unused() {
    let got = encoded_strings(vec![keys_strings(), string_values()]);

    assert_eq!(got.1[2], "_Unused");
    assert_ne!(got.1[2], "");
}

fn refusal_of(attribute: Vec<AttributeProto<'static>>) -> String {
    let input = strings_of(node_file!("string_int", "input_0"));
    let refusal = lower_encoder(attribute, INT64_ELEMENT_ID, input).expect_err("refused");
    assert!(
        matches!(refusal, LowerError::UnsupportedShape { .. }),
        "{refusal}"
    );
    refusal.to_string()
}

#[test]
fn float_keys_over_a_string_input_are_refused_by_name() {
    let keys = AttributeProto {
        floats: vec![1.0, 2.0],
        ..named("keys_floats")
    };

    let text = refusal_of(vec![keys, values_int64s(vec![0, 1])]);

    assert!(text.contains("keys_floats"), "{text}");
}

#[test]
fn int64_keys_over_a_string_input_are_refused_by_name() {
    let keys = AttributeProto {
        ints: vec![1, 2],
        ..named("keys_int64s")
    };

    let text = refusal_of(vec![keys, values_int64s(vec![0, 1])]);

    assert!(text.contains("keys_int64s"), "{text}");
}

#[test]
fn an_int64_value_beyond_2_pow_24_is_refused_not_rounded() {
    let text = refusal_of(vec![
        keys_strings(),
        values_int64s(vec![0, 1, FIRST_INEXACT_INTEGER]),
    ]);

    assert!(text.contains("16777217") && text.contains("2^24"), "{text}");
}

#[test]
fn control_an_int64_value_at_2_pow_24_lowers_exactly() {
    let limit = FIRST_INEXACT_INTEGER - 1;
    let attribute = vec![keys_strings(), values_int64s(vec![0, 1, limit])];

    let got = encoded(
        attribute,
        INT64_ELEMENT_ID,
        node_file!("string_int", "input_0"),
    );

    assert_eq!(got.1[3], 16_777_216.0);
}

#[test]
fn a_value_tensor_with_no_default_tensor_is_refused_by_name() {
    let text = refusal_of(vec![keys_strings(), values_tensor()]);

    assert!(text.contains("default_tensor"), "{text}");
}

#[test]
fn string_keys_over_a_numeric_input_are_refused_naming_the_keys() {
    let attribute = vec![keys_strings(), values_int64s(vec![0, 1, 2])];
    let mut graph = encoder_graph(attribute, 1, INT64_ELEMENT_ID);
    if let Some(TypeValue::Tensor(tensor)) = graph.input[0]
        .r#type
        .as_mut()
        .and_then(|declared| declared.value.as_mut())
    {
        let extent = Dimension {
            value: Some(DimensionValue::Value(3)),
            denotation: "",
        };
        tensor.shape = Some(TensorShapeProto { dim: vec![extent] });
    }
    let decoded = decode_initializers(&graph).expect("no initializers");
    let structures = NamedStructures::new();
    let mut pinned = NamedTensors::new();
    pinned.insert("x".to_string(), vec![1.0, 2.0, 3.0]);

    let refusal =
        lower_graph_with_strings(&graph, &BTreeMap::new(), &decoded, (&pinned, &structures))
            .expect_err("a numeric input is not a string tensor");

    assert!(refusal.to_string().contains("keys_strings"), "{refusal}");
}
