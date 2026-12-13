//! `ZipMap` lowers a `[N, C]` tensor and `C` attribute keys to a sequence of `N` maps. The vectors
//! are Z1-Z3 of the worked file (`PROXIMAONNX-201-203.worked.md`, "# 201 step 2"): column `j` of
//! each row pairs with key `j` in attribute order (`Operators-ml.md:1176-1178`), the output is
//! `seq(map(.., float))` (`Operators-ml.md:1210`), and the keys come back out of band through
//! `lower_graph_with_maps`. Every value case counts its maps, so zero maps is never a pass, and
//! ends with an altered expectation that must not match; each refusal is asserted by its message.

#![allow(clippy::expect_used)]

use std::collections::BTreeMap;

use proxima_onnx::DataType;
use proxima_onnx::lower::{
    LowerError, Lowered, MapKeys, NamedMapKeys, NamedStructures, NamedTensors, decode_initializers,
    lower_graph_with_maps,
};
use proxima_onnx::messages::{
    AttributeProto, Dimension, DimensionValue, GraphProto, NodeProto, TensorShapeProto, TypeProto,
    TypeProtoMap, TypeProtoTensor, TypeValue, ValueInfoProto,
};
use proxima_tensor::cpu::evaluate_named;
use proxima_tensor::op::ConstantLiteral;

fn tensor_type(element: DataType, dims: &[i64]) -> TypeProto<'static> {
    let dim = dims
        .iter()
        .map(|extent| Dimension {
            value: Some(DimensionValue::Value(*extent)),
            denotation: "",
        })
        .collect();
    let tensor = TypeProtoTensor {
        elem_type: element as i32,
        shape: Some(TensorShapeProto { dim }),
    };
    TypeProto {
        value: Some(TypeValue::Tensor(tensor)),
        denotation: "",
    }
}

fn input_info(dims: &[i64]) -> ValueInfoProto<'static> {
    ValueInfoProto {
        name: "x",
        r#type: Some(tensor_type(DataType::Float, dims)),
        ..ValueInfoProto::default()
    }
}

fn output_info(key: DataType) -> ValueInfoProto<'static> {
    let map = TypeProtoMap {
        key_type: key as i32,
        value_type: Some(Box::new(tensor_type(DataType::Float, &[]))),
    };
    let element = TypeProto {
        value: Some(TypeValue::Map(map)),
        denotation: "",
    };
    let sequence = TypeProto {
        value: Some(TypeValue::Sequence(Box::new(element))),
        denotation: "",
    };
    ValueInfoProto {
        name: "z",
        r#type: Some(sequence),
        ..ValueInfoProto::default()
    }
}

fn int_labels(labels: &[i64]) -> AttributeProto<'static> {
    AttributeProto {
        name: "classlabels_int64s",
        ints: labels.to_vec(),
        ..AttributeProto::default()
    }
}

fn text_labels(labels: &[&'static str]) -> AttributeProto<'static> {
    AttributeProto {
        name: "classlabels_strings",
        strings: labels.iter().map(|label| label.as_bytes()).collect(),
        ..AttributeProto::default()
    }
}

fn lower_zip(
    dims: &[i64],
    key: DataType,
    attribute: Vec<AttributeProto<'static>>,
) -> Result<(Lowered, NamedMapKeys), LowerError> {
    let node = NodeProto {
        input: vec!["x"],
        output: vec!["z"],
        op_type: "ZipMap",
        name: "zip_map",
        domain: "ai.onnx.ml",
        attribute,
        ..NodeProto::default()
    };
    let graph = GraphProto {
        node: vec![node],
        input: vec![input_info(dims)],
        output: vec![output_info(key)],
        ..GraphProto::default()
    };
    let decoded = decode_initializers(&graph)?;
    let tensors = NamedTensors::new();
    let structures = NamedStructures::new();
    let structured = (&tensors, &structures);
    lower_graph_with_maps(&graph, &BTreeMap::new(), &decoded, structured)
        .map(|(lowered, _, keys)| (lowered, keys))
}

fn literals(words: &[u32]) -> Vec<ConstantLiteral> {
    words
        .iter()
        .map(|&word| ConstantLiteral::from_bits(word))
        .collect()
}

fn element_words(lowered: &Lowered, input: &[ConstantLiteral]) -> Vec<Vec<u32>> {
    let mut named: Vec<(&str, &[ConstantLiteral])> = lowered
        .initializers
        .iter()
        .map(|(name, data)| (name.as_str(), data.as_slice()))
        .collect();
    named.push(("x", input));
    let output_ids: Vec<_> = lowered
        .graph_outputs
        .iter()
        .map(|(_, output_id)| *output_id)
        .collect();
    let evaluated =
        evaluate_named(&lowered.program, &[], &named, &output_ids).expect("the program evaluates");
    output_ids
        .iter()
        .map(|output_id| {
            let (typed, _) = evaluated
                .get_typed(*output_id)
                .expect("the output is present");
            let words = typed.to_words().expect("the output has a word view");
            words.iter().map(|value| value.to_bits()).collect()
        })
        .collect()
}

fn refusal(result: Result<(Lowered, NamedMapKeys), LowerError>) -> String {
    result.expect_err("the lowering is refused").to_string()
}

fn assert_named(lowered: &Lowered, expected: &[&str]) {
    let names: Vec<&str> = lowered
        .graph_outputs
        .iter()
        .map(|(name, _)| name.as_str())
        .collect();
    assert_eq!(names, expected);
}

#[test]
fn int_labels_zip_each_row_into_one_map() {
    // Z1: classlabels_int64s [10, 20, 30] over [[0.25, 0.5, 0.75], [1.0, 2.0, 4.0]]
    let input = literals(&[
        0x3E80_0000,
        0x3F00_0000,
        0x3F40_0000,
        0x3F80_0000,
        0x4000_0000,
        0x4080_0000,
    ]);

    let (lowered, keys) = lower_zip(&[2, 3], DataType::Int64, vec![int_labels(&[10, 20, 30])])
        .expect("zipmap lowers");

    assert_eq!(lowered.graph_outputs.len(), 2, "one map per row");
    assert_named(&lowered, &["z[0]", "z[1]"]);
    let got = element_words(&lowered, &input);
    assert_eq!(got[0], vec![0x3E80_0000, 0x3F00_0000, 0x3F40_0000]);
    assert_eq!(got[1], vec![0x3F80_0000, 0x4000_0000, 0x4080_0000]);
    let expected_keys = MapKeys::Int64(vec![10, 20, 30]);
    assert_eq!(keys.get("z[0]"), Some(&expected_keys));
    assert_eq!(keys.get("z[1]"), Some(&expected_keys));
    assert_ne!(got[1], vec![0x3F80_0000, 0x4080_0000, 0x4080_0000]);
    assert_ne!(got[0], got[1], "the rows are not swapped");
}

#[test]
fn string_labels_keep_attribute_order_and_pair_by_column() {
    // Z2: classlabels_strings ["cat", "dog", "emu"] over [[1.5, 2.5, 3.5], [0.0, -1.0, 8.0]]
    let input = literals(&[
        0x3FC0_0000,
        0x4020_0000,
        0x4060_0000,
        0x0000_0000,
        0xBF80_0000,
        0x4100_0000,
    ]);

    let (lowered, keys) = lower_zip(
        &[2, 3],
        DataType::String,
        vec![text_labels(&["cat", "dog", "emu"])],
    )
    .expect("zipmap lowers");

    assert_eq!(lowered.graph_outputs.len(), 2, "one map per row");
    let got = element_words(&lowered, &input);
    assert_eq!(got[0], vec![0x3FC0_0000, 0x4020_0000, 0x4060_0000]);
    assert_eq!(got[1], vec![0x0000_0000, 0xBF80_0000, 0x4100_0000]);
    let items = vec!["cat".to_string(), "dog".to_string(), "emu".to_string()];
    let expected_keys = MapKeys::Strings((vec![3], items));
    assert_eq!(keys.get("z[0]"), Some(&expected_keys));
    assert_eq!(keys.get("z[1]"), Some(&expected_keys));
    assert_ne!(got[0], vec![0x4020_0000, 0x3FC0_0000, 0x4060_0000]);
}

#[test]
fn string_labels_that_are_out_of_alphabetical_order_are_not_sorted() {
    // the pairing is by column index, so ["emu", "cat"] keeps emu on column 0
    let (_, keys) = lower_zip(
        &[1, 2],
        DataType::String,
        vec![text_labels(&["emu", "cat"])],
    )
    .expect("zipmap lowers");

    let items = vec!["emu".to_string(), "cat".to_string()];
    assert_eq!(keys.get("z[0]"), Some(&MapKeys::Strings((vec![2], items))));
    let sorted = vec!["cat".to_string(), "emu".to_string()];
    assert_ne!(keys.get("z[0]"), Some(&MapKeys::Strings((vec![2], sorted))));
}

#[test]
fn a_column_count_that_differs_from_the_key_count_is_refused() {
    // Z3a, Operators-ml.md:1178
    let message = refusal(lower_zip(
        &[2, 3],
        DataType::Int64,
        vec![int_labels(&[10, 20])],
    ));

    let lowered = message.to_lowercase();
    for word in ["zipmap", "columns", "3", "2"] {
        assert!(lowered.contains(word), "{message}");
    }
}

#[test]
fn both_label_attributes_are_refused() {
    // Z3b, Operators-ml.md:1177
    let message = refusal(lower_zip(
        &[1, 1],
        DataType::Int64,
        vec![int_labels(&[10]), text_labels(&["cat"])],
    ));

    let lowered = message.to_lowercase();
    assert!(lowered.contains("zipmap"), "{message}");
    assert!(lowered.contains("classlabels"), "{message}");
    assert!(lowered.contains("not both"), "{message}");
}

#[test]
fn neither_label_attribute_is_refused() {
    // Z3c
    let message = refusal(lower_zip(&[1, 1], DataType::Int64, Vec::new()));

    let lowered = message.to_lowercase();
    assert!(lowered.contains("zipmap"), "{message}");
    assert!(lowered.contains("classlabels"), "{message}");
    assert!(lowered.contains("needs one of"), "{message}");
}

#[test]
fn an_input_that_is_not_a_matrix_is_refused_naming_its_shape() {
    let message = refusal(lower_zip(
        &[3],
        DataType::Int64,
        vec![int_labels(&[1, 2, 3])],
    ));

    assert!(message.contains("zipmap"), "{message}");
    assert!(message.contains("[3]"), "{message}");
}

#[test]
fn an_empty_batch_is_refused_rather_than_returning_zero_maps() {
    let message = refusal(lower_zip(
        &[0, 2],
        DataType::Int64,
        vec![int_labels(&[1, 2])],
    ));

    assert!(message.contains("zipmap"), "{message}");
    assert!(message.contains("non-empty"), "{message}");
}

#[test]
fn repeated_labels_are_refused_because_a_map_holds_one_value_per_key() {
    let message = refusal(lower_zip(
        &[1, 2],
        DataType::Int64,
        vec![int_labels(&[5, 5])],
    ));

    assert!(message.contains("zipmap"), "{message}");
    assert!(message.contains("repeat"), "{message}");
}
