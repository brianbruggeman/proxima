//! `StringSplit` folds over a lower-time string tensor: `Y` stays in the fold state and `Z`
//! (the per-element counts) is an `int64` folded leaf. The values are the ONNX node tests
//! `test_string_split_*` real input and output files; each case has a control that alters the
//! expectation.

#![allow(clippy::expect_used)]

use std::collections::BTreeMap;

use proxima_onnx::lower::{
    InputStructure, LowerError, NamedStrings, NamedStructures, NamedTensors, StringTensor,
    decode_initializers, decode_string_tensor, lower_graph_with_strings,
};
use proxima_onnx::messages::{
    AttributeProto, GraphProto, NodeProto, TensorProto, TypeProto, TypeProtoTensor, TypeValue,
    ValueInfoProto,
};
use proxima_onnx::{Lowered, decode_numeric_tensor, decode_tensor};

const STRING_ELEMENT_ID: i32 = 8;
const INT64_ELEMENT_ID: i32 = 7;

macro_rules! node_file {
    ($test:literal, $file:literal) => {
        include_bytes!(concat!(
            "fixtures/string_tensors/test_string_split_",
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

fn split_graph(attribute: Vec<AttributeProto<'static>>) -> GraphProto<'static> {
    let node = NodeProto {
        input: vec!["x"],
        output: vec!["y", "z"],
        op_type: "StringSplit",
        name: "split",
        attribute,
        ..NodeProto::default()
    };
    GraphProto {
        node: vec![node],
        input: vec![info("x", STRING_ELEMENT_ID)],
        output: vec![info("z", INT64_ELEMENT_ID)],
        ..GraphProto::default()
    }
}

fn delimiter(text: &'static str) -> AttributeProto<'static> {
    AttributeProto {
        name: "delimiter",
        s: text.as_bytes(),
        ..AttributeProto::default()
    }
}

fn maxsplit(count: i64) -> AttributeProto<'static> {
    AttributeProto {
        name: "maxsplit",
        i: count,
        ..AttributeProto::default()
    }
}

fn strings_of(bytes: &[u8]) -> StringTensor {
    let tensor = decode_tensor(bytes).expect("node test file is a TensorProto");
    decode_string_tensor(&tensor).expect("node test file holds utf-8 strings")
}

fn counts_of(bytes: &[u8]) -> TensorProto<'_> {
    decode_tensor(bytes).expect("node test output is a TensorProto")
}

fn split(
    input: &[u8],
    attribute: Vec<AttributeProto<'static>>,
) -> Result<(Lowered, NamedStrings), LowerError> {
    let graph = split_graph(attribute);
    let decoded = decode_initializers(&graph)?;
    let mut structures = NamedStructures::new();
    structures.insert("x".to_string(), InputStructure::Strings(strings_of(input)));
    let pinned = NamedTensors::new();
    lower_graph_with_strings(&graph, &BTreeMap::new(), &decoded, (&pinned, &structures))
}

fn split_gives(
    input: &[u8],
    attribute: Vec<AttributeProto<'static>>,
    pieces: &[u8],
    counts: &[u8],
) {
    let (lowered, strings) = split(input, attribute).expect("StringSplit lowers");
    let expected = counts_of(counts);
    let dims = expected
        .dims
        .iter()
        .map(|&dim| dim as u64)
        .collect::<Vec<_>>();

    assert_eq!(strings.get("y"), Some(&strings_of(pieces)));
    assert_eq!(lowered.graph_output_shapes[0].1, dims);
    assert_eq!(
        lowered.initializers[0].1,
        decode_numeric_tensor(&expected).expect("int64 output decodes")
    );
}

#[test]
fn a_delimiter_splits_two_hosts_into_their_labels() {
    split_gives(
        node_file!("basic", "input_0"),
        vec![delimiter(".")],
        node_file!("basic", "output_0"),
        node_file!("basic", "output_1"),
    );
}

#[test]
fn consecutive_delimiters_keep_empty_pieces_padded_to_the_longest() {
    split_gives(
        node_file!("consecutive_delimiters", "input_0"),
        vec![delimiter("-")],
        node_file!("consecutive_delimiters", "output_0"),
        node_file!("consecutive_delimiters", "output_1"),
    );
}

#[test]
fn an_empty_delimiter_splits_on_whitespace_runs() {
    split_gives(
        node_file!("empty_string_delimiter", "input_0"),
        vec![delimiter("")],
        node_file!("empty_string_delimiter", "output_0"),
        node_file!("empty_string_delimiter", "output_1"),
    );
}

#[test]
fn an_empty_tensor_gains_a_trailing_zero_extent() {
    split_gives(
        node_file!("empty_tensor", "input_0"),
        Vec::new(),
        node_file!("empty_tensor", "output_0"),
        node_file!("empty_tensor", "output_1"),
    );
}

#[test]
fn maxsplit_leaves_the_remainder_in_the_last_piece() {
    split_gives(
        node_file!("maxsplit", "input_0"),
        vec![maxsplit(2)],
        node_file!("maxsplit", "output_0"),
        node_file!("maxsplit", "output_1"),
    );
}

#[test]
fn no_delimiter_attribute_splits_on_whitespace_runs() {
    split_gives(
        node_file!("no_delimiter", "input_0"),
        Vec::new(),
        node_file!("no_delimiter", "output_0"),
        node_file!("no_delimiter", "output_1"),
    );
}

#[test]
fn a_split_does_not_return_another_cases_pieces_or_counts() {
    let (lowered, strings) =
        split(node_file!("basic", "input_0"), vec![delimiter(".")]).expect("StringSplit lowers");

    let other_pieces = strings_of(node_file!("consecutive_delimiters", "output_0"));
    let other = counts_of(node_file!("consecutive_delimiters", "output_1"));
    let other_counts = decode_numeric_tensor(&other).expect("int64 output decodes");
    assert_ne!(strings.get("y"), Some(&other_pieces));
    assert_ne!(lowered.initializers[0].1, other_counts);
}

#[test]
fn an_attribute_the_lowering_lacks_is_refused_by_name() {
    let unknown = AttributeProto {
        name: "locale",
        ..AttributeProto::default()
    };

    let refusal = split(node_file!("basic", "input_0"), vec![unknown])
        .expect_err("locale is not a StringSplit attribute");

    assert!(refusal.to_string().contains("\"locale\""), "{refusal}");
}
