//! `TfIdfVectorizer` lowered through its shifted-equality body and evaluated on
//! the CPU backend, on the ONNX node-test tensors: a `[2, 6]` batch counting
//! bigrams only (`test_tfidfvectorizer_tf_batch_onlybigrams_skip5`) and a
//! rank-1 row counting unigrams and bigrams
//! (`test_tfidfvectorizer_tf_uniandbigrams_skip5`). Each check goes through the
//! shared `assert_close!`, whose control alters the expectation and must fail.

// the harness asserts on a successful lowering and evaluation, so a failure there is the test failure
#![allow(clippy::expect_used)]

use proxima_onnx::lower::lower_graph;
use proxima_onnx::messages::{
    AttributeProto, Dimension, DimensionValue, GraphProto, NodeProto, TensorShapeProto, TypeProto,
    TypeProtoTensor, TypeValue, ValueInfoProto,
};
use proxima_onnx::{decode_numeric_tensor, decode_tensor};
use proxima_tensor::cpu::evaluate_named;
use proxima_tensor::op::ConstantLiteral;

#[macro_use]
#[path = "support/compare.rs"]
mod compare;

type Fixture = (Vec<i64>, Vec<ConstantLiteral>);

const INT64_ELEMENT: i32 = 7;

const POOL: [i64; 10] = [2, 3, 5, 4, 5, 6, 7, 8, 6, 7];

macro_rules! node_values {
    ($name:literal, $file:literal) => {{
        let bytes: &[u8] =
            include_bytes!(concat!("fixtures/node_tensors/", $name, ".", $file, ".pb"));
        let tensor = decode_tensor(bytes).expect("fixture is a TensorProto");
        let values = decode_numeric_tensor(&tensor).expect("fixture decodes");
        (tensor.dims.clone(), values)
    }};
}

fn int_attribute(name: &'static str, value: i64) -> AttributeProto<'static> {
    AttributeProto {
        name,
        i: value,
        ..AttributeProto::default()
    }
}

fn ints_attribute(name: &'static str, values: &[i64]) -> AttributeProto<'static> {
    AttributeProto {
        name,
        ints: values.to_vec(),
        ..AttributeProto::default()
    }
}

fn pooled(min_length: i64, skip: i64, mode: &'static [u8]) -> Vec<AttributeProto<'static>> {
    vec![
        int_attribute("min_gram_length", min_length),
        int_attribute("max_gram_length", 2),
        int_attribute("max_skip_count", skip),
        AttributeProto {
            name: "mode",
            s: mode,
            ..AttributeProto::default()
        },
        ints_attribute("ngram_counts", &[0, 4]),
        ints_attribute("ngram_indexes", &[0, 1, 2, 3, 4, 5, 6]),
        ints_attribute("pool_int64s", &POOL),
    ]
}

fn graph_of<'a>(
    input: &Fixture,
    attribute: Vec<AttributeProto<'static>>,
    node: &'a str,
) -> GraphProto<'a> {
    let vectorizer = NodeProto {
        input: vec!["x"],
        output: vec!["y"],
        op_type: "TfIdfVectorizer",
        name: node,
        attribute,
        ..NodeProto::default()
    };
    let dim = |&extent: &i64| Dimension {
        value: Some(DimensionValue::Value(extent)),
        ..Dimension::default()
    };
    let live = ValueInfoProto {
        name: "x",
        r#type: Some(TypeProto {
            value: Some(TypeValue::Tensor(TypeProtoTensor {
                elem_type: INT64_ELEMENT,
                shape: Some(TensorShapeProto {
                    dim: input.0.iter().map(dim).collect(),
                }),
            })),
            ..TypeProto::default()
        }),
        ..ValueInfoProto::default()
    };
    GraphProto {
        node: vec![vectorizer],
        name: "tfidf_graph",
        input: vec![live],
        output: vec![ValueInfoProto {
            name: "y",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    }
}

fn run(input: &Fixture, attribute: Vec<AttributeProto<'static>>) -> Vec<ConstantLiteral> {
    let graph = graph_of(input, attribute, "tfidf");
    let lowered = lower_graph(&graph).expect("the node lowers");
    let named = [("x", input.1.as_slice())];
    let id = lowered.graph_outputs[0].1;
    let evaluated = evaluate_named(&lowered.program, &[], &named, &[id])
        .expect("the lowered program evaluates on the cpu backend");
    let (buffer, _) = evaluated.get_typed(id).expect("the output is present");
    buffer.to_words().expect("the output holds numeric words")
}

#[test]
fn batch_rows_count_skip_bigrams_each_on_their_own_row() {
    let input = node_values!("test_tfidfvectorizer_tf_batch_onlybigrams_skip5", "input_0");
    let counts = run(&input, pooled(2, 5, b"TF"));
    assert_close!(
        "batch counts",
        counts,
        node_values!(
            "test_tfidfvectorizer_tf_batch_onlybigrams_skip5",
            "output_0"
        )
        .1
    );
}

#[test]
fn unigrams_count_once_and_bigrams_count_across_every_skip() {
    let input = node_values!("test_tfidfvectorizer_tf_uniandbigrams_skip5", "input_0");
    let counts = run(&input, pooled(1, 5, b"TF"));
    assert_close!(
        "uni and bigram counts",
        counts,
        node_values!("test_tfidfvectorizer_tf_uniandbigrams_skip5", "output_0").1
    );
}

#[test]
fn a_weighted_mode_is_refused_by_name() {
    let input = node_values!("test_tfidfvectorizer_tf_uniandbigrams_skip5", "input_0");
    let graph = graph_of(&input, pooled(1, 5, b"TFIDF"), "tfidf");
    let refusal = lower_graph(&graph).expect_err("a weighted mode has no lowering");
    assert!(
        refusal.to_string().contains("TfIdfVectorizer mode"),
        "{refusal}"
    );
}
