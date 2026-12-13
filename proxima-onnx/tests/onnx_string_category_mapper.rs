//! `CategoryMapper` (`ai.onnx.ml`) as a `LabelEncoder` mapping. The schema has no reference op, so
//! the oracle is `Operators-ml.md` CategoryMapper (:201-250). Expected words are worked by hand in
//! `PROXIMAONNX-198-201.worked.md` M1-M3; each value case has a control that alters the expectation.

#![allow(clippy::expect_used)]

use std::collections::BTreeMap;

use proxima_onnx::Lowered;
use proxima_onnx::lower::{
    InputStructure, LowerError, NamedStrings, NamedStructures, NamedTensors, StringTensor,
    decode_initializers, lower_graph_with_strings,
};
use proxima_onnx::messages::{
    AttributeProto, Dimension, DimensionValue, GraphProto, NodeProto, TensorProto,
    TensorShapeProto, TypeProto, TypeProtoTensor, TypeValue, ValueInfoProto,
};
use proxima_tensor::op::ConstantLiteral;

const STRING_ELEMENT_ID: i32 = 8;
const INT64_ELEMENT_ID: i32 = 7;
const EXACT_LIMIT: i64 = 16_777_216;

fn info(name: &'static str, elem_type: i32, dims: &[i64]) -> ValueInfoProto<'static> {
    let dim = dims
        .iter()
        .map(|&extent| Dimension {
            value: Some(DimensionValue::Value(extent)),
            denotation: "",
        })
        .collect();
    ValueInfoProto {
        name,
        r#type: Some(TypeProto {
            value: Some(TypeValue::Tensor(TypeProtoTensor {
                elem_type,
                shape: Some(TensorShapeProto { dim }),
            })),
            denotation: "",
        }),
        ..ValueInfoProto::default()
    }
}

fn named(name: &'static str) -> AttributeProto<'static> {
    AttributeProto {
        name,
        ..AttributeProto::default()
    }
}

fn cats_strings(items: &[&'static str]) -> AttributeProto<'static> {
    AttributeProto {
        strings: items.iter().map(|item| item.as_bytes()).collect(),
        ..named("cats_strings")
    }
}

fn cats_int64s(ints: &[i64]) -> AttributeProto<'static> {
    AttributeProto {
        ints: ints.to_vec(),
        ..named("cats_int64s")
    }
}

fn default_int64(value: i64) -> AttributeProto<'static> {
    AttributeProto {
        i: value,
        ..named("default_int64")
    }
}

fn default_string(value: &'static str) -> AttributeProto<'static> {
    AttributeProto {
        s: value.as_bytes(),
        ..named("default_string")
    }
}

fn mapper_graph(
    attribute: Vec<AttributeProto<'static>>,
    input: ValueInfoProto<'static>,
    output: ValueInfoProto<'static>,
) -> GraphProto<'static> {
    let node = NodeProto {
        input: vec!["x"],
        output: vec!["y"],
        op_type: "CategoryMapper",
        name: "map",
        domain: "ai.onnx.ml",
        attribute,
        ..NodeProto::default()
    };
    GraphProto {
        node: vec![node],
        input: vec![input],
        output: vec![output],
        ..GraphProto::default()
    }
}

fn lower(
    graph: &GraphProto<'static>,
    structures: &NamedStructures,
) -> Result<(Lowered, NamedStrings), LowerError> {
    let decoded = decode_initializers(graph).expect("initializers decode");
    let pinned = NamedTensors::new();
    lower_graph_with_strings(graph, &BTreeMap::new(), &decoded, (&pinned, structures))
}

fn strings_of(dims: Vec<u64>, items: &[&str]) -> StringTensor {
    (dims, items.iter().map(|item| (*item).to_string()).collect())
}

fn string_to_int(
    attribute: Vec<AttributeProto<'static>>,
    input: StringTensor,
) -> Result<Vec<ConstantLiteral>, LowerError> {
    let extents: Vec<i64> = input.0.iter().map(|&extent| extent as i64).collect();
    let graph = mapper_graph(
        attribute,
        info("x", STRING_ELEMENT_ID, &extents),
        info("y", INT64_ELEMENT_ID, &extents),
    );
    let mut structures = NamedStructures::new();
    structures.insert("x".to_string(), InputStructure::Strings(input));
    let (lowered, _) = lower(&graph, &structures)?;
    Ok(lowered.initializers[0].1.clone())
}

fn int_initializer(values: Vec<i64>) -> TensorProto<'static> {
    TensorProto {
        name: "x",
        dims: vec![values.len() as i64],
        data_type: INT64_ELEMENT_ID,
        int64_data: values,
        ..TensorProto::default()
    }
}

fn int_to_string(
    attribute: Vec<AttributeProto<'static>>,
    input: Vec<i64>,
) -> Result<StringTensor, LowerError> {
    let extent = input.len() as i64;
    let mut graph = mapper_graph(
        attribute,
        info("x", INT64_ELEMENT_ID, &[extent]),
        info("y", STRING_ELEMENT_ID, &[extent]),
    );
    graph.initializer = vec![int_initializer(input)];
    let (_, mut strings) = lower(&graph, &NamedStructures::new())?;
    Ok(strings
        .remove("y")
        .expect("a string output stays in the fold state"))
}

fn refusal(result: Result<impl Sized, LowerError>) -> String {
    let error = result.err().expect("the lowering refuses");
    assert!(
        matches!(error, LowerError::UnsupportedShape { .. }),
        "{error}"
    );
    error.to_string()
}

fn animals() -> StringTensor {
    strings_of(vec![2, 3], &["dog", "fish", "cat", "bird", "cat", "emu"])
}

fn animal_attributes(default: i64) -> Vec<AttributeProto<'static>> {
    vec![
        cats_strings(&["cat", "dog", "bird"]),
        cats_int64s(&[10, 20, 30]),
        default_int64(default),
    ]
}

#[test]
fn string_input_maps_to_int64_with_the_default_for_a_missing_key() {
    let got = string_to_int(animal_attributes(-1), animals()).expect("maps");

    // Operators-ml.md:209-210: the int default converts strings to integers; fish and emu are absent
    assert_eq!(got, vec![20.0, -1.0, 10.0, 30.0, 10.0, -1.0]);
}

#[test]
fn control_a_zero_default_is_not_the_minus_one_default() {
    let got = string_to_int(animal_attributes(-1), animals()).expect("maps");

    assert_ne!(got, vec![20.0, 0.0, 10.0, 30.0, 10.0, 0.0]);
}

#[test]
fn a_named_default_int64_replaces_the_schema_default() {
    let got = string_to_int(animal_attributes(-7), animals()).expect("maps");

    assert_eq!(got, vec![20.0, -7.0, 10.0, 30.0, 10.0, -7.0]);
    assert_ne!(got[1], -1.0);
}

#[test]
fn an_absent_default_int64_is_the_schema_default_of_minus_one() {
    let attribute = vec![
        cats_strings(&["cat", "dog", "bird"]),
        cats_int64s(&[10, 20, 30]),
    ];

    let got = string_to_int(attribute, animals()).expect("maps");

    assert_eq!(got[1], -1.0);
}

#[test]
fn int64_input_maps_to_string_with_the_default_for_a_missing_key() {
    let attribute = vec![
        cats_int64s(&[1, 2]),
        cats_strings(&["x", "y"]),
        default_string("_Unused"),
    ];

    let got = int_to_string(attribute, vec![2, 9, 1]).expect("maps");

    assert_eq!(got.0, vec![3]);
    assert_eq!(got.1, ["y", "_Unused", "x"]);
}

#[test]
fn control_an_empty_default_string_is_not_the_schema_default() {
    let attribute = vec![cats_int64s(&[1, 2]), cats_strings(&["x", "y"])];

    let got = int_to_string(attribute, vec![2, 9, 1]).expect("maps");

    assert_eq!(got.1[1], "_Unused");
    assert_ne!(got.1[1], "");
}

#[test]
fn a_named_default_string_replaces_the_schema_default() {
    let attribute = vec![
        cats_int64s(&[1, 2]),
        cats_strings(&["x", "y"]),
        default_string("none"),
    ];

    let got = int_to_string(attribute, vec![2, 9, 1]).expect("maps");

    assert_eq!(got.1, ["y", "none", "x"]);
}

#[test]
fn duplicate_string_keys_are_refused_by_name() {
    let attribute = vec![cats_strings(&["a", "a"]), cats_int64s(&[1, 2])];

    let text = refusal(string_to_int(attribute, strings_of(vec![1], &["a"])));

    assert!(text.contains("duplicate"), "{text}");
    assert!(text.contains("cats_strings"), "{text}");
    assert!(text.contains(" a"), "{text}");
}

#[test]
fn duplicate_int64_keys_are_refused_by_name() {
    let attribute = vec![cats_int64s(&[4, 4]), cats_strings(&["p", "q"])];

    let text = refusal(int_to_string(attribute, vec![4]));

    assert!(text.contains("duplicate"), "{text}");
    assert!(text.contains("cats_int64s"), "{text}");
}

#[test]
fn control_distinct_keys_do_not_refuse() {
    let attribute = vec![cats_strings(&["a", "b"]), cats_int64s(&[1, 2])];

    assert!(string_to_int(attribute, strings_of(vec![1], &["a"])).is_ok());
}

#[test]
fn an_int64_value_beyond_2_pow_24_is_refused_not_rounded() {
    let attribute = vec![cats_strings(&["a"]), cats_int64s(&[EXACT_LIMIT + 1])];

    let text = refusal(string_to_int(attribute, strings_of(vec![1], &["a"])));

    assert!(text.contains("cats_int64s"), "{text}");
    assert!(text.contains("16777217") && text.contains("2^24"), "{text}");
}

#[test]
fn control_an_int64_value_at_2_pow_24_lowers_exactly() {
    let attribute = vec![cats_strings(&["a"]), cats_int64s(&[EXACT_LIMIT])];

    let got = string_to_int(attribute, strings_of(vec![1], &["a"])).expect("maps");

    assert_eq!(got, vec![16_777_216.0]);
}

#[test]
fn int64_to_string_over_a_live_input_is_refused_naming_the_shape() {
    let attribute = vec![cats_int64s(&[1, 2]), cats_strings(&["x", "y"])];
    let graph = mapper_graph(
        attribute,
        info("x", INT64_ELEMENT_ID, &[3]),
        info("y", STRING_ELEMENT_ID, &[3]),
    );

    let text = refusal(lower(&graph, &NamedStructures::new()));

    for word in ["CategoryMapper", "int64", "string", "[3]", "live"] {
        assert!(text.contains(word), "{word} missing from {text}");
    }
}

#[test]
fn a_live_string_input_is_refused() {
    let graph = mapper_graph(
        animal_attributes(-1),
        info("x", STRING_ELEMENT_ID, &[3]),
        info("y", INT64_ELEMENT_ID, &[3]),
    );

    let text = refusal(lower(&graph, &NamedStructures::new()));

    assert!(text.contains("\"x\""), "{text}");
    assert!(text.contains("no pinned structure"), "{text}");
}

#[test]
fn mismatched_category_lists_are_refused_by_name() {
    let attribute = vec![cats_strings(&["a", "b"]), cats_int64s(&[1])];

    let text = refusal(string_to_int(attribute, strings_of(vec![1], &["a"])));

    assert!(
        text.contains("cats_strings") && text.contains("cats_int64s"),
        "{text}"
    );
}
