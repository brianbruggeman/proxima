//! `FeatureVectorizer` lowers through a function body. Each worked example is computed by hand
//! from `op_feature_vectorizer.py:12-31`: a rank 1 input becomes a column, each input is cut
//! (`a[:, :cut]`) or zero-padded to its `inputdimensions` entry, and the results are
//! concatenated on axis 1. Each carries an altered expectation that must not match.

// the harness asserts on a successful lowering and evaluation, so a failure there is the test failure
#![allow(clippy::expect_used)]

use proxima_onnx::lower::{LowerError, lower_graph};
use proxima_onnx::messages::{
    AttributeProto, Dimension, DimensionValue, GraphProto, NodeProto, TensorShapeProto, TypeProto,
    TypeProtoTensor, TypeValue, ValueInfoProto,
};
use proxima_tensor::cpu::evaluate_named;
use proxima_tensor::op::ConstantLiteral;

const NARROW_ELEMENT: i32 = 1;
const INTEGER_ELEMENT: i32 = 6;

struct Feed<'a> {
    name: &'a str,
    dims: &'a [i64],
    element: i32,
}

fn value_info<'a>(name: &'a str, dims: &[i64], element: i32) -> ValueInfoProto<'a> {
    let dim = dims
        .iter()
        .map(|extent| Dimension {
            value: Some(DimensionValue::Value(*extent)),
            denotation: "",
        })
        .collect();
    ValueInfoProto {
        name,
        r#type: Some(TypeProto {
            value: Some(TypeValue::Tensor(TypeProtoTensor {
                elem_type: element,
                shape: Some(TensorShapeProto { dim }),
            })),
            ..TypeProto::default()
        }),
        ..ValueInfoProto::default()
    }
}

fn dimensions(entries: &[i64]) -> AttributeProto<'static> {
    AttributeProto {
        name: "inputdimensions",
        ints: entries.to_vec(),
        ..AttributeProto::default()
    }
}

fn vectorizer_graph<'a>(
    feeds: &[Feed<'a>],
    attribute: AttributeProto<'a>,
    out_dims: &[i64],
) -> GraphProto<'a> {
    let node = NodeProto {
        input: feeds.iter().map(|feed| feed.name).collect(),
        output: vec!["y"],
        op_type: "FeatureVectorizer",
        name: "vectorizer",
        domain: "ai.onnx.ml",
        attribute: vec![attribute],
        ..NodeProto::default()
    };
    let element = feeds.first().map_or(NARROW_ELEMENT, |feed| feed.element);
    GraphProto {
        node: vec![node],
        name: "vectorizer_graph",
        input: feeds
            .iter()
            .map(|feed| value_info(feed.name, feed.dims, feed.element))
            .collect(),
        output: vec![value_info("y", out_dims, element)],
        ..GraphProto::default()
    }
}

fn evaluate(graph: &GraphProto<'_>, feeds: &[(&str, &[ConstantLiteral])]) -> Vec<ConstantLiteral> {
    let lowered = lower_graph(graph).expect("the vectorizer lowers");
    let mut named: Vec<(&str, &[ConstantLiteral])> = lowered
        .initializers
        .iter()
        .map(|(name, data)| (name.as_str(), data.as_slice()))
        .collect();
    named.extend_from_slice(feeds);
    let output_ids: Vec<_> = lowered
        .graph_outputs
        .iter()
        .map(|(_, output_id)| *output_id)
        .collect();
    let evaluated =
        evaluate_named(&lowered.program, &[], &named, &output_ids).expect("the program evaluates");
    let (typed, _) = evaluated
        .get_typed(output_ids[0])
        .expect("the output is present");
    typed.to_words().expect("the output has a word view")
}

fn assert_vectorized(
    (feeds, data): (&[Feed<'_>], &[(&str, &[ConstantLiteral])]),
    (entries, out_dims): (&[i64], &[i64]),
    expected: &[ConstantLiteral],
) {
    let graph = vectorizer_graph(feeds, dimensions(entries), out_dims);
    let got = evaluate(&graph, data);
    assert_eq!(got, expected, "vectorized rows");
    let mut altered = expected.to_vec();
    altered[0] += 1.0;
    assert_ne!(got, altered, "an altered expectation must not match");
}

fn refusal(feeds: &[Feed<'_>], entries: &[i64]) -> String {
    let graph = vectorizer_graph(feeds, dimensions(entries), &[1, 1]);
    let error: LowerError = lower_graph(&graph).expect_err("the vectorizer is refused");
    error.to_string()
}

#[test]
fn a_wide_input_is_cut_and_a_narrow_input_is_zero_padded_then_joined() {
    // op_feature_vectorizer.py:17-18 cuts [1,2,3;4,5,6] to its first 2 columns;
    // :19-22 pads [7,8;9,10] with two zero columns; :30 joins them on axis 1
    let feeds = [
        Feed {
            name: "a",
            dims: &[2, 3],
            element: NARROW_ELEMENT,
        },
        Feed {
            name: "b",
            dims: &[2, 2],
            element: NARROW_ELEMENT,
        },
    ];
    let data: [(&str, &[ConstantLiteral]); 2] = [
        ("a", &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        ("b", &[7.0, 8.0, 9.0, 10.0]),
    ];
    let expected = [1.0, 2.0, 7.0, 8.0, 0.0, 0.0, 4.0, 5.0, 9.0, 10.0, 0.0, 0.0];
    assert_vectorized((&feeds, &data), (&[2, 4], &[2, 6]), &expected);
}

#[test]
fn three_inputs_of_rank_one_and_two_join_as_columns() {
    // op_feature_vectorizer.py:13-14 turns each vector into a column; a keeps its 1 column,
    // b keeps its 2, c pads from 1 column to 2 (:19-22); the rows join as [a, b0, b1, c, 0]
    let feeds = [
        Feed {
            name: "a",
            dims: &[3],
            element: NARROW_ELEMENT,
        },
        Feed {
            name: "b",
            dims: &[3, 2],
            element: NARROW_ELEMENT,
        },
        Feed {
            name: "c",
            dims: &[3],
            element: NARROW_ELEMENT,
        },
    ];
    let data: [(&str, &[ConstantLiteral]); 3] = [
        ("a", &[1.0, 2.0, 3.0]),
        ("b", &[4.0, 5.0, 6.0, 7.0, 8.0, 9.0]),
        ("c", &[10.0, 11.0, 12.0]),
    ];
    let expected = [
        1.0, 4.0, 5.0, 10.0, 0.0, 2.0, 6.0, 7.0, 11.0, 0.0, 3.0, 8.0, 9.0, 12.0, 0.0,
    ];
    assert_vectorized((&feeds, &data), (&[1, 2, 2], &[3, 5]), &expected);
}

#[test]
fn a_vector_cut_below_its_one_column_is_refused_as_a_dimension_below_one() {
    let feeds = [Feed {
        name: "a",
        dims: &[3],
        element: NARROW_ELEMENT,
    }];
    let message = refusal(&feeds, &[0]);
    assert!(
        message.contains("inputdimensions entry 0 is 0, below 1"),
        "{message}"
    );
}

#[test]
fn a_rank_three_input_is_refused_naming_shape_and_rank() {
    let feeds = [Feed {
        name: "a",
        dims: &[2, 2, 2],
        element: NARROW_ELEMENT,
    }];
    let message = refusal(&feeds, &[2]);
    assert!(
        message.contains("[2, 2, 2]") && message.contains("rank 3"),
        "{message}"
    );
}

#[test]
fn mixed_input_element_types_are_refused_naming_both() {
    let feeds = [
        Feed {
            name: "a",
            dims: &[2, 2],
            element: NARROW_ELEMENT,
        },
        Feed {
            name: "b",
            dims: &[2, 2],
            element: INTEGER_ELEMENT,
        },
    ];
    let message = refusal(&feeds, &[2, 2]);
    assert!(message.contains("inputs mix element"), "{message}");
}

#[test]
fn an_absent_dimension_list_is_refused() {
    let feeds = [Feed {
        name: "a",
        dims: &[2, 2],
        element: NARROW_ELEMENT,
    }];
    let message = refusal(&feeds, &[]);
    assert!(message.contains("no input pairs"), "{message}");
}

#[test]
fn a_single_column_matrix_pads_like_a_vector() {
    // op_feature_vectorizer.py:19-22 pads the [3,1] matrix a with one zero column; b is kept
    let feeds = [
        Feed {
            name: "a",
            dims: &[3, 1],
            element: NARROW_ELEMENT,
        },
        Feed {
            name: "b",
            dims: &[3, 1],
            element: NARROW_ELEMENT,
        },
    ];
    let data: [(&str, &[ConstantLiteral]); 2] = [("a", &[1.0, 2.0, 3.0]), ("b", &[4.0, 5.0, 6.0])];
    let expected = [1.0, 0.0, 4.0, 2.0, 0.0, 5.0, 3.0, 0.0, 6.0];
    assert_vectorized((&feeds, &data), (&[2, 1], &[3, 3]), &expected);
}

#[test]
fn a_vector_padded_to_two_columns_gets_a_zero_column() {
    // op_feature_vectorizer.py:13-14 makes a the column [1,2,3]; :19-22 pads it to 2 columns
    let feeds = [
        Feed {
            name: "a",
            dims: &[3],
            element: NARROW_ELEMENT,
        },
        Feed {
            name: "b",
            dims: &[3],
            element: NARROW_ELEMENT,
        },
    ];
    let data: [(&str, &[ConstantLiteral]); 2] = [("a", &[1.0, 2.0, 3.0]), ("b", &[4.0, 5.0, 6.0])];
    let expected = [1.0, 0.0, 4.0, 2.0, 0.0, 5.0, 3.0, 0.0, 6.0];
    assert_vectorized((&feeds, &data), (&[2, 1], &[3, 3]), &expected);
}

#[test]
fn an_input_beyond_the_dimension_list_is_dropped_as_zip_does() {
    // op_feature_vectorizer.py:28 zip(strict=False) stops at the shorter list, so c never joins
    let feeds = [
        Feed {
            name: "a",
            dims: &[2, 2],
            element: NARROW_ELEMENT,
        },
        Feed {
            name: "b",
            dims: &[2, 1],
            element: NARROW_ELEMENT,
        },
        Feed {
            name: "c",
            dims: &[2, 1],
            element: NARROW_ELEMENT,
        },
    ];
    let data: [(&str, &[ConstantLiteral]); 3] = [
        ("a", &[1.0, 2.0, 3.0, 4.0]),
        ("b", &[5.0, 6.0]),
        ("c", &[7.0, 8.0]),
    ];
    let expected = [1.0, 2.0, 5.0, 3.0, 4.0, 6.0];
    assert_vectorized((&feeds, &data), (&[2, 1], &[2, 3]), &expected);
}
