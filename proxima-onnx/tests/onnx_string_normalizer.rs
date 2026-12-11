//! `StringNormalizer` folds over a lower-time string tensor and its output stays in the fold
//! state. The values are the ONNX node tests `test_strnormalizer_*` real input and output files;
//! each case has a control that alters the expectation.

#![allow(clippy::expect_used)]

use std::collections::BTreeMap;

use proxima_onnx::decode_tensor;
use proxima_onnx::lower::{
    InputStructure, LowerError, NamedStructures, NamedTensors, StringTensor, decode_initializers,
    decode_string_tensor, lower_graph_with_strings,
};
use proxima_onnx::messages::{
    AttributeProto, GraphProto, NodeProto, TypeProto, TypeProtoTensor, TypeValue, ValueInfoProto,
};

const STRING_ELEMENT_ID: i32 = 8;
const MONDAY: &[u8] = b"monday";

macro_rules! node_file {
    ($test:literal, $file:literal) => {
        include_bytes!(concat!(
            "fixtures/string_tensors/test_strnormalizer_",
            $test,
            ".",
            $file,
            ".pb"
        ))
    };
}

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

fn action(text: &'static str) -> AttributeProto<'static> {
    AttributeProto {
        name: "case_change_action",
        s: text.as_bytes(),
        ..AttributeProto::default()
    }
}

fn locale(text: &'static str) -> AttributeProto<'static> {
    AttributeProto {
        name: "locale",
        s: text.as_bytes(),
        ..AttributeProto::default()
    }
}

fn sensitive() -> AttributeProto<'static> {
    AttributeProto {
        name: "is_case_sensitive",
        i: 1,
        ..AttributeProto::default()
    }
}

fn stopwords() -> AttributeProto<'static> {
    AttributeProto {
        name: "stopwords",
        strings: vec![MONDAY],
        ..AttributeProto::default()
    }
}

fn strings_of(bytes: &[u8]) -> StringTensor {
    let tensor = decode_tensor(bytes).expect("node test file is a TensorProto");
    decode_string_tensor(&tensor).expect("node test file holds utf-8 strings")
}

fn normalize(
    input: StringTensor,
    attribute: Vec<AttributeProto<'static>>,
) -> Result<Option<StringTensor>, LowerError> {
    let node = NodeProto {
        input: vec!["x"],
        output: vec!["y"],
        op_type: "StringNormalizer",
        name: "normalize",
        attribute,
        ..NodeProto::default()
    };
    let graph = GraphProto {
        node: vec![node],
        input: vec![string_info("x")],
        output: vec![string_info("y")],
        ..GraphProto::default()
    };
    let decoded = decode_initializers(&graph)?;
    let mut structures = NamedStructures::new();
    structures.insert("x".to_string(), InputStructure::Strings(input));
    let pinned = NamedTensors::new();
    let lowering =
        lower_graph_with_strings(&graph, &BTreeMap::new(), &decoded, (&pinned, &structures));
    lowering.map(|(_, mut strings)| strings.remove("y"))
}

fn normalize_gives(input: &[u8], attribute: Vec<AttributeProto<'static>>, want: &[u8]) {
    let got = normalize(strings_of(input), attribute).expect("StringNormalizer lowers");

    assert_eq!(got, Some(strings_of(want)));
}

#[test]
fn a_case_sensitive_stopword_is_dropped_and_the_rest_lowered() {
    normalize_gives(
        node_file!("export_monday_casesensintive_lower", "input_0"),
        vec![action("LOWER"), sensitive(), stopwords()],
        node_file!("export_monday_casesensintive_lower", "output_0"),
    );
}

#[test]
fn no_case_change_keeps_the_remaining_words_as_they_are() {
    normalize_gives(
        node_file!("export_monday_casesensintive_nochangecase", "input_0"),
        vec![sensitive(), stopwords()],
        node_file!("export_monday_casesensintive_nochangecase", "output_0"),
    );
}

#[test]
fn a_case_sensitive_stopword_is_dropped_and_the_rest_uppered() {
    normalize_gives(
        node_file!("export_monday_casesensintive_upper", "input_0"),
        vec![action("UPPER"), sensitive(), stopwords()],
        node_file!("export_monday_casesensintive_upper", "output_0"),
    );
}

#[test]
fn dropping_every_element_leaves_one_empty_string() {
    normalize_gives(
        node_file!("export_monday_empty_output", "input_0"),
        vec![action("UPPER"), sensitive(), stopwords()],
        node_file!("export_monday_empty_output", "output_0"),
    );
}

#[test]
fn a_one_row_matrix_drops_the_case_insensitive_stopword_and_keeps_rank_two() {
    normalize_gives(
        node_file!("export_monday_insensintive_upper_twodim", "input_0"),
        vec![action("UPPER"), stopwords()],
        node_file!("export_monday_insensintive_upper_twodim", "output_0"),
    );
}

#[test]
fn no_stopwords_and_no_case_change_leave_the_words_alone() {
    normalize_gives(
        node_file!("nostopwords_nochangecase", "input_0"),
        vec![sensitive()],
        node_file!("nostopwords_nochangecase", "output_0"),
    );
}

#[test]
fn a_locale_does_not_change_the_default_case_mapping() {
    normalize_gives(
        node_file!("export_monday_casesensintive_upper", "input_0"),
        vec![action("UPPER"), sensitive(), stopwords(), locale("tr_TR")],
        node_file!("export_monday_casesensintive_upper", "output_0"),
    );
}

#[test]
fn a_normalization_does_not_return_another_cases_expected_output() {
    let input = strings_of(node_file!("export_monday_casesensintive_upper", "input_0"));

    let got = normalize(input, vec![action("UPPER"), sensitive(), stopwords()])
        .expect("StringNormalizer lowers");

    let lowered = strings_of(node_file!("export_monday_casesensintive_lower", "output_0"));
    assert_ne!(got, Some(lowered));
}

#[test]
fn an_unknown_case_change_action_is_refused_with_the_reference_text() {
    let input = strings_of(node_file!("nostopwords_nochangecase", "input_0"));

    let refusal = normalize(input, vec![action("TITLE")]).expect_err("TITLE is not an action");

    let reason = "Unknown option for case_change_action: 'TITLE'.";
    assert!(refusal.to_string().contains(reason), "{refusal}");
}

#[test]
fn a_rank_three_input_is_refused_with_the_reference_text() {
    let cube = (vec![1, 1, 2], vec!["a".to_string(), "b".to_string()]);

    let refusal = normalize(cube, Vec::new()).expect_err("rank 3 is not a matrix or vector");

    assert!(
        refusal
            .to_string()
            .contains("x must be a matrix or a vector."),
        "{refusal}"
    );
}
