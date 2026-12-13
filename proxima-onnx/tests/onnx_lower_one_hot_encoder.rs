//! `OneHotEncoder` (`ai.onnx.ml`) lowers as one `Equal` over the categories. The expected words are
//! worked by hand from `op_one_hot_encoder.py` in `PROXIMAONNX-198-201.worked.md` O1-O4; each value
//! case has a control that alters the expectation and must not match.

#![allow(clippy::expect_used)]

use std::collections::BTreeMap;

use proxima_onnx::lower::{
    InputStructure, LowerError, NamedStrings, NamedStructures, NamedTensors, StringTensor,
    decode_initializers, lower_graph, lower_graph_with_strings,
};
use proxima_onnx::messages::{
    AttributeProto, Dimension, DimensionValue, GraphProto, NodeProto, TensorProto,
    TensorShapeProto, TypeProto, TypeProtoTensor, TypeValue, ValueInfoProto,
};
use proxima_onnx::types::DataType;
use proxima_onnx::{Lowered, decode_numeric_tensor};
use proxima_tensor::cpu::evaluate_named;
use proxima_tensor::op::ConstantLiteral;

const EXACT_LIMIT: i64 = 16_777_216;

fn info(name: &'static str, element: DataType, dims: &[i64]) -> ValueInfoProto<'static> {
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
                elem_type: element as i32,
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

fn cats_int64s(ints: &[i64]) -> AttributeProto<'static> {
    AttributeProto {
        ints: ints.to_vec(),
        ..named("cats_int64s")
    }
}

fn cats_strings(items: &[&'static str]) -> AttributeProto<'static> {
    AttributeProto {
        strings: items.iter().map(|item| item.as_bytes()).collect(),
        ..named("cats_strings")
    }
}

fn zeros(value: i64) -> AttributeProto<'static> {
    AttributeProto {
        i: value,
        ..named("zeros")
    }
}

fn encoder_graph(
    attribute: Vec<AttributeProto<'static>>,
    input: ValueInfoProto<'static>,
    output_dims: &[i64],
) -> GraphProto<'static> {
    let node = NodeProto {
        input: vec!["x"],
        output: vec!["y"],
        op_type: "OneHotEncoder",
        name: "encode",
        domain: "ai.onnx.ml",
        attribute,
        ..NodeProto::default()
    };
    GraphProto {
        node: vec![node],
        input: vec![input],
        output: vec![info("y", DataType::Float, output_dims)],
        ..GraphProto::default()
    }
}

fn integers(dims: &[i64], items: &[i64]) -> TensorProto<'static> {
    TensorProto {
        name: "x",
        dims: dims.to_vec(),
        data_type: DataType::Int64 as i32,
        int64_data: items.to_vec(),
        ..TensorProto::default()
    }
}

fn fractions(dims: &[i64], items: &[ConstantLiteral]) -> TensorProto<'static> {
    TensorProto {
        name: "x",
        dims: dims.to_vec(),
        data_type: DataType::Float as i32,
        float_data: items.to_vec(),
        ..TensorProto::default()
    }
}

fn evaluate(lowered: &Lowered, feed: &TensorProto<'_>) -> Vec<ConstantLiteral> {
    let data = decode_numeric_tensor(feed).expect("the feed decodes");
    let mut named: Vec<(&str, &[ConstantLiteral])> = lowered
        .initializers
        .iter()
        .map(|(name, items)| (name.as_str(), items.as_slice()))
        .collect();
    named.push((feed.name, data.as_slice()));
    let ids: Vec<_> = lowered
        .graph_outputs
        .iter()
        .map(|(_, output_id)| *output_id)
        .collect();
    let evaluated = evaluate_named(&lowered.program, &[], &named, &ids).expect("evaluates");
    let (typed, _) = evaluated.get_typed(ids[0]).expect("the output is present");
    typed.to_words().expect("the output has a word view")
}

fn encode_live(
    attribute: Vec<AttributeProto<'static>>,
    feed: &TensorProto<'static>,
    classes: i64,
) -> Result<Vec<ConstantLiteral>, LowerError> {
    let mut dims = feed.dims.clone();
    dims.push(classes);
    let element = DataType::from_wire(feed.data_type).expect("a known element type");
    let input = info("x", element, &feed.dims);
    let lowered = lower_graph(&encoder_graph(attribute, input, &dims))?;
    Ok(evaluate(&lowered, feed))
}

fn strings_of(dims: Vec<u64>, items: &[&str]) -> StringTensor {
    (dims, items.iter().map(|item| (*item).to_string()).collect())
}

fn encode_strings(
    attribute: Vec<AttributeProto<'static>>,
    input: StringTensor,
    classes: i64,
) -> Result<Vec<ConstantLiteral>, LowerError> {
    let mut dims: Vec<i64> = input.0.iter().map(|&extent| extent as i64).collect();
    let feed = info("x", DataType::String, &dims);
    dims.push(classes);
    let graph = encoder_graph(attribute, feed, &dims);
    let decoded = decode_initializers(&graph).expect("initializers decode");
    let mut structures = NamedStructures::new();
    structures.insert("x".to_string(), InputStructure::Strings(input));
    let pinned = NamedTensors::new();
    let (lowered, _): (Lowered, NamedStrings) =
        lower_graph_with_strings(&graph, &BTreeMap::new(), &decoded, (&pinned, &structures))?;
    Ok(lowered.initializers[0].1.clone())
}

fn refusal(result: Result<impl Sized, LowerError>) -> String {
    let error = result.err().expect("the lowering refuses");
    assert!(
        matches!(error, LowerError::UnsupportedShape { .. }),
        "{error}"
    );
    error.to_string()
}

fn assert_words(text: &str, words: &[&str]) {
    for word in words {
        assert!(text.contains(word), "{word} missing from {text}");
    }
}

#[test]
fn int64_input_marks_the_position_of_each_category_and_a_miss_is_a_zero_row() {
    let feed = integers(&[2, 2], &[1, 5, 4, 3]);

    let got = encode_live(vec![cats_int64s(&[5, 1, 3]), zeros(1)], &feed, 3).expect("encodes");

    // op_one_hot_encoder.py:28-33: j is the category's position, and 4 matches none
    let want = [0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
    assert_eq!(got, want);
}

#[test]
fn control_indexing_by_value_instead_of_position_does_not_match() {
    let feed = integers(&[2, 2], &[1, 5, 4, 3]);

    let got = encode_live(vec![cats_int64s(&[5, 1, 3])], &feed, 3).expect("encodes");

    let by_value = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
    assert_ne!(got, by_value);
    assert_eq!(got.len(), 12);
}

#[test]
fn zeros_defaults_to_one_so_a_miss_does_not_refuse() {
    let feed = integers(&[1], &[9]);

    let got = encode_live(vec![cats_int64s(&[5, 1, 3])], &feed, 3).expect("encodes");

    assert_eq!(got, [0.0, 0.0, 0.0]);
}

#[test]
fn float_input_matches_by_equality_so_one_point_five_matches_nothing() {
    let feed = fractions(&[3], &[1.0, 1.5, 3.0]);

    let got = encode_live(vec![cats_int64s(&[5, 1, 3]), zeros(1)], &feed, 3).expect("encodes");

    // op_one_hot_encoder.py:29 classes.get(1.5) misses; Operators-ml.md:731-732 would cast 1.5 to 1
    let reference = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
    assert_eq!(got, reference);
}

#[test]
fn control_the_spec_text_row_for_one_point_five_is_not_the_reference_row() {
    let feed = fractions(&[3], &[1.0, 1.5, 3.0]);

    let got = encode_live(vec![cats_int64s(&[5, 1, 3])], &feed, 3).expect("encodes");

    let spec_text = [0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    assert_ne!(got, spec_text);
}

#[test]
fn string_input_folds_over_string_categories() {
    let input = strings_of(vec![3], &["green", "blue", "red"]);

    let got = encode_strings(vec![cats_strings(&["red", "green"]), zeros(1)], input, 2);

    // op_one_hot_encoder.py:16: classes = {red: 0, green: 1}; blue is a zero row
    assert_eq!(got.expect("folds"), [0.0, 1.0, 0.0, 0.0, 1.0, 0.0]);
}

#[test]
fn control_a_string_miss_is_not_the_first_category() {
    let input = strings_of(vec![3], &["green", "blue", "red"]);

    let got = encode_strings(vec![cats_strings(&["red", "green"])], input, 2).expect("folds");

    assert_ne!(got, [0.0, 1.0, 1.0, 0.0, 1.0, 0.0]);
}

#[test]
fn zeros_zero_raises_for_a_string_with_no_category() {
    let input = strings_of(vec![3], &["green", "blue", "red"]);

    let text = refusal(encode_strings(
        vec![cats_strings(&["red", "green"]), zeros(0)],
        input,
        2,
    ));

    assert_words(&text, &["did not have any defined category", "blue"]);
}

#[test]
fn control_zeros_zero_passes_when_every_string_has_a_category() {
    let input = strings_of(vec![2], &["green", "red"]);

    let got = encode_strings(vec![cats_strings(&["red", "green"]), zeros(0)], input, 2);

    assert_eq!(got.expect("folds"), [0.0, 1.0, 1.0, 0.0]);
}

#[test]
fn duplicate_int_categories_are_refused_by_name() {
    let feed = integers(&[1], &[3]);

    let text = refusal(encode_live(vec![cats_int64s(&[2, 2, 3])], &feed, 3));

    assert_words(&text, &["duplicate", "cats_int64s", "2"]);
}

#[test]
fn duplicate_string_categories_are_refused_by_name() {
    let input = strings_of(vec![1], &["a"]);

    let text = refusal(encode_strings(vec![cats_strings(&["a", "a"])], input, 2));

    assert_words(&text, &["duplicate", "cats_strings", "a"]);
}

#[test]
fn control_distinct_categories_do_not_refuse() {
    let feed = integers(&[1], &[3]);

    assert!(encode_live(vec![cats_int64s(&[2, 4, 3])], &feed, 3).is_ok());
}

#[test]
fn a_category_beyond_2_pow_24_is_refused_in_either_sign() {
    let feed = integers(&[1], &[1]);
    for cat in [EXACT_LIMIT + 1, -EXACT_LIMIT - 1] {
        let text = refusal(encode_live(vec![cats_int64s(&[cat])], &feed, 1));

        assert_words(&text, &["cats_int64s", "16777217", "2^24"]);
    }
}

#[test]
fn control_categories_at_plus_and_minus_2_pow_24_lower() {
    let feed = fractions(&[2], &[16_777_216.0, -16_777_216.0]);

    let got = encode_live(vec![cats_int64s(&[EXACT_LIMIT, -EXACT_LIMIT])], &feed, 2);

    // an int64 feed cannot run here: typed_eval.rs:1180 refuses an integer word at 2^24 itself
    assert_eq!(got.expect("encodes"), [1.0, 0.0, 0.0, 1.0]);
}

#[test]
fn a_category_just_inside_2_pow_24_matches_its_value() {
    let feed = integers(&[1], &[EXACT_LIMIT - 1]);

    let got = encode_live(vec![cats_int64s(&[EXACT_LIMIT - 1, 7])], &feed, 2);

    assert_eq!(got.expect("encodes"), [1.0, 0.0]);
}

#[test]
fn a_wide_float_input_is_refused_naming_its_type() {
    let wide = TensorProto {
        data_type: DataType::Double as i32,
        ..integers(&[2], &[1, 2])
    };

    let text = refusal(encode_live(vec![cats_int64s(&[1, 2])], &wide, 2));

    assert_words(&text, &["OneHotEncoder", "Double"]);
}

#[test]
fn zeros_zero_over_a_live_numeric_input_is_refused_naming_the_shape() {
    let feed = integers(&[4], &[5, 1, 3, 5]);

    let text = refusal(encode_live(
        vec![cats_int64s(&[5, 1, 3]), zeros(0)],
        &feed,
        3,
    ));

    assert_words(&text, &["OneHotEncoder", "zeros", "live", "[4]"]);
}

fn lower_constant(
    attribute: Vec<AttributeProto<'static>>,
    constant: TensorProto<'static>,
) -> Result<(), LowerError> {
    let element = DataType::from_wire(constant.data_type).expect("a known element type");
    let mut graph = encoder_graph(attribute, info("x", element, &constant.dims), &[2, 1]);
    graph.input.clear();
    graph.initializer = vec![constant];
    lower_graph(&graph).map(|_| ())
}

#[test]
fn zeros_zero_over_a_constant_input_is_checked_at_lower_time() {
    let constant = integers(&[2], &[1, 9]);

    let text = refusal(lower_constant(vec![cats_int64s(&[1]), zeros(0)], constant));

    assert_words(&text, &["did not have any defined category", "9"]);
}

#[test]
fn control_zeros_zero_over_a_covered_constant_input_lowers() {
    let constant = integers(&[2], &[1, 1]);

    assert!(lower_constant(vec![cats_int64s(&[1]), zeros(0)], constant).is_ok());
}

#[test]
fn string_categories_over_a_numeric_input_are_refused() {
    let feed = integers(&[1], &[1]);

    let text = refusal(encode_live(vec![cats_strings(&["a"])], &feed, 1));

    assert_words(&text, &["OneHotEncoder", "cats_int64s"]);
}

#[test]
fn an_unlowered_attribute_is_refused_by_name() {
    let feed = integers(&[1], &[1]);
    let unknown = AttributeProto {
        floats: vec![1.0],
        ..named("cats_floats")
    };

    let text = refusal(encode_live(vec![cats_int64s(&[1]), unknown], &feed, 1));

    assert_words(&text, &["cats_floats"]);
}
