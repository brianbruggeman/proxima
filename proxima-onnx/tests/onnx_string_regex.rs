//! `RegexFullMatch` over a lower-time string tensor folds to a `bool` leaf. The values are the
//! ONNX node tests `test_regex_full_match_{basic,email_domain,empty}`'s real input and output
//! files; each case has a control that alters the expectation, and the refusals name their cause.

#![allow(clippy::expect_used)]

use std::collections::BTreeMap;

use proxima_onnx::lower::{
    InputStructure, LowerError, NamedStructures, NamedTensors, StringTensor, decode_initializers,
    decode_string_tensor, element_format, lower_graph_with_strings,
};
use proxima_onnx::messages::{
    AttributeProto, GraphProto, NodeProto, TypeProto, TypeProtoTensor, TypeValue, ValueInfoProto,
};
use proxima_onnx::{Lowered, decode_numeric_tensor, decode_tensor};
use proxima_tensor::op::ConstantLiteral;

const STRING_ELEMENT_ID: i32 = 8;
const BOOL_ELEMENT_ID: i32 = 9;
const BASIC_PATTERN: &str = r"www\.[\w.-]+\.\bcom\b";
const EMAIL_PATTERN: &str = r"(\W|^)[\w.\-]{0,25}@(yahoo|gmail)\.com(\W|$)";

type Words = (Vec<u64>, Vec<ConstantLiteral>);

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

fn match_graph(attribute: Vec<AttributeProto<'static>>) -> GraphProto<'static> {
    let node = NodeProto {
        input: vec!["x"],
        output: vec!["y"],
        op_type: "RegexFullMatch",
        name: "match",
        attribute,
        ..NodeProto::default()
    };
    GraphProto {
        node: vec![node],
        input: vec![info("x", STRING_ELEMENT_ID)],
        output: vec![info("y", BOOL_ELEMENT_ID)],
        ..GraphProto::default()
    }
}

fn lower_graph(graph: &GraphProto<'_>, input: StringTensor) -> Result<Lowered, LowerError> {
    let decoded = decode_initializers(graph).expect("no initializers");
    let mut structures = NamedStructures::new();
    structures.insert("x".to_string(), InputStructure::Strings(input));
    let pinned = NamedTensors::new();
    lower_graph_with_strings(graph, &BTreeMap::new(), &decoded, (&pinned, &structures))
        .map(|(lowered, _)| lowered)
}

fn lower_match(pattern: &'static str, input: StringTensor) -> Result<Lowered, LowerError> {
    let attribute = AttributeProto {
        name: "pattern",
        s: pattern.as_bytes(),
        ..AttributeProto::default()
    };
    lower_graph(&match_graph(vec![attribute]), input)
}

fn match_words(pattern: &'static str, input: &[u8]) -> Words {
    let lowered = lower_match(pattern, strings_of(input)).expect("regex match lowers");
    (
        lowered.graph_output_shapes[0].1.clone(),
        lowered.initializers[0].1.clone(),
    )
}

fn expected_of(bytes: &[u8]) -> Words {
    let expected = decode_tensor(bytes).expect("node test output is a TensorProto");
    let dims = expected.dims.iter().map(|&dim| dim as u64).collect();
    (
        dims,
        decode_numeric_tensor(&expected).expect("bool decodes"),
    )
}

#[test]
fn a_domain_pattern_full_matches_only_the_whole_host() {
    let input = node_file!("test_regex_full_match_basic", "input_0");

    let got = match_words(BASIC_PATTERN, input);

    let want = expected_of(node_file!("test_regex_full_match_basic", "output_0"));
    assert_eq!(got, want);
    assert_eq!(got, (vec![3], vec![1.0, 1.0, 0.0]));
}

#[test]
fn an_email_pattern_with_anchored_alternatives_matches_the_node_test_rows() {
    let input = node_file!("test_regex_full_match_email_domain", "input_0");

    let got = match_words(EMAIL_PATTERN, input);

    let want = expected_of(node_file!("test_regex_full_match_email_domain", "output_0"));
    assert_eq!(got, want);
    assert_eq!(got, (vec![2, 2], vec![1.0, 0.0, 0.0, 1.0]));
}

#[test]
fn an_empty_string_tensor_gives_an_empty_bool_tensor() {
    let input = node_file!("test_regex_full_match_empty", "input_0");

    let got = match_words(EMAIL_PATTERN, input);

    let want = expected_of(node_file!("test_regex_full_match_empty", "output_0"));
    assert_eq!(got, want);
    assert_eq!(got, (vec![2, 0], Vec::new()));
}

#[test]
fn the_output_leaf_carries_the_declared_bool_type() {
    let input = strings_of(node_file!("test_regex_full_match_basic", "input_0"));

    let lowered = lower_match(BASIC_PATTERN, input).expect("regex match lowers");

    let (_, node) = lowered.graph_outputs[0].clone();
    let bool_dtype = element_format(BOOL_ELEMENT_ID)
        .expect("bool has a format")
        .to_dtype();
    assert_eq!(Some(lowered.program[node.0 as usize].dtype()), bool_dtype);
}

#[test]
fn control_the_domain_rows_are_not_the_email_rows() {
    let got = match_words(
        BASIC_PATTERN,
        node_file!("test_regex_full_match_basic", "input_0"),
    );

    let email = expected_of(node_file!("test_regex_full_match_email_domain", "output_0"));
    assert_ne!(got, email);
    assert_ne!(got.1, vec![1.0, 0.0, 0.0]);
}

fn refusal_of(pattern: &'static str, elements: &[&str]) -> String {
    let words = elements.iter().map(ToString::to_string).collect();
    let input = (vec![elements.len() as u64], words);
    let refusal = lower_match(pattern, input).expect_err("pattern is refused");
    assert!(
        matches!(refusal, LowerError::UnsupportedShape { .. }),
        "{refusal}"
    );
    refusal.to_string()
}

#[test]
fn a_backreference_is_refused_with_the_crates_error_text() {
    let text = refusal_of(r"(a)\1", &["aa"]);

    assert!(text.contains(r"(a)\1"), "{text}");
    assert!(text.to_lowercase().contains("backreference"), "{text}");
}

#[test]
fn a_lookaround_is_refused_with_the_crates_error_text() {
    let text = refusal_of(r"a(?=b)", &["ab"]);

    assert!(text.to_lowercase().contains("look-around"), "{text}");
}

#[test]
fn an_unbalanced_group_cannot_hide_inside_the_full_match_wrapper() {
    let text = refusal_of("a)(b", &["ab"]);

    assert!(text.contains("a)(b"), "{text}");
}

#[test]
fn a_dollar_pattern_over_an_element_ending_in_a_newline_is_refused_by_name() {
    let text = refusal_of("abc$", &["abc\n"]);

    assert!(text.contains("`$`") && text.contains("newline"), "{text}");
}

#[test]
fn control_a_dollar_pattern_over_elements_without_a_final_newline_lowers() {
    let input = (vec![2], vec!["abc".to_string(), "abcd".to_string()]);

    let lowered = lower_match("abc$", input).expect("no element ends in a newline");

    assert_eq!(lowered.initializers[0].1, vec![1.0, 0.0]);
}

#[test]
fn a_node_with_no_pattern_attribute_is_refused_by_name() {
    let input = strings_of(node_file!("test_regex_full_match_basic", "input_0"));

    let refusal = lower_graph(&match_graph(Vec::new()), input).expect_err("pattern is required");

    assert!(refusal.to_string().contains("no pattern"), "{refusal}");
}
