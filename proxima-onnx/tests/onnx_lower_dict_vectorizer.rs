//! `DictVectorizer` over a map graph input. The vectors are D1-D5 of the worked file
//! (`PROXIMAONNX-201-203.worked.md`, "# 201 step 2"), computed from `op_dict_vectorizer.py:41-45`:
//! one slot per vocabulary entry in vocabulary order, the map's value or 0, unknown keys ignored,
//! output 1-D `[C]`. The D6 needs-check items are not asserted. Each value case ends with an altered
//! expectation that must not match; each refusal is asserted by its message.

#![allow(clippy::expect_used)]

use proxima_onnx::DataType;
use proxima_onnx::lower::{InputStructure, LowerError, Lowered};
use proxima_onnx::lower::{MapKeys, MapValues, lower_graph_pinned_structured};
use proxima_onnx::messages::{
    AttributeProto, GraphProto, NodeProto, TypeProto, TypeProtoTensor, TypeValue, ValueInfoProto,
};
use proxima_tensor::cpu::evaluate_named;
use proxima_tensor::op::ConstantLiteral;

#[path = "support/map_feed.rs"]
mod map_feed;
#[path = "support/map_wire.rs"]
mod map_wire;

use map_wire::{
    INT_KEYS, INT_VALUES, TEXT_KEYS, TEXT_VALUES, declared_of, int_map, int_structure,
    number_map_info, pinned, text_map,
};

fn int_vocabulary(entries: &[i64]) -> AttributeProto<'static> {
    AttributeProto {
        name: "int64_vocabulary",
        ints: entries.to_vec(),
        ..AttributeProto::default()
    }
}

fn string_vocabulary(entries: &[&'static str]) -> AttributeProto<'static> {
    AttributeProto {
        name: "string_vocabulary",
        strings: entries.iter().map(|entry| entry.as_bytes()).collect(),
        ..AttributeProto::default()
    }
}

fn output_info() -> ValueInfoProto<'static> {
    let declared = TypeProtoTensor {
        elem_type: DataType::Float as i32,
        shape: None,
    };
    ValueInfoProto {
        name: "y",
        r#type: Some(TypeProto {
            value: Some(TypeValue::Tensor(declared)),
            denotation: "",
        }),
        ..ValueInfoProto::default()
    }
}

fn lower_dict(
    info: &ValueInfoProto<'static>,
    structure: InputStructure,
    attributes: Vec<AttributeProto<'static>>,
) -> Result<Lowered, LowerError> {
    let node = NodeProto {
        input: vec!["X"],
        output: vec!["y"],
        op_type: "DictVectorizer",
        name: "dict_vectorizer",
        domain: "ai.onnx.ml",
        attribute: attributes,
        ..NodeProto::default()
    };
    let graph = GraphProto {
        node: vec![node],
        input: vec![info.clone()],
        output: vec![output_info()],
        ..GraphProto::default()
    };
    let decoded = proxima_onnx::lower::decode_initializers(&graph)?;
    let tensors = proxima_onnx::lower::NamedTensors::new();
    let structures = pinned(structure);
    let pins = std::collections::BTreeMap::new();
    lower_graph_pinned_structured(&graph, &pins, &decoded, (&tensors, &structures))
}

fn evaluate(lowered: &Lowered, words: &[ConstantLiteral]) -> Vec<u32> {
    let mut named: Vec<(&str, &[ConstantLiteral])> = lowered
        .initializers
        .iter()
        .map(|(name, data)| (name.as_str(), data.as_slice()))
        .collect();
    named.push(("X.values", words));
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
    let words = typed.to_words().expect("the output has a word view");
    words.iter().map(|value| value.to_bits()).collect()
}

fn run(
    info: &ValueInfoProto<'static>,
    bytes: &[u8],
    attributes: Vec<AttributeProto<'static>>,
) -> Vec<u32> {
    let feed = map_feed::map_feed(declared_of(info), bytes).expect("feed builds");
    let lowered = lower_dict(info, feed.structure, attributes).expect("dictvectorizer lowers");
    evaluate(&lowered, &feed.words)
}

fn refusal(result: Result<Lowered, LowerError>) -> String {
    result.expect_err("the lowering is refused").to_string()
}

fn float_info(key: DataType) -> ValueInfoProto<'static> {
    number_map_info(key, DataType::Float)
}

#[test]
fn an_int64_map_fills_vocabulary_slots_ignores_key_99_and_zeroes_absent_keys() {
    // D1, op_dict_vectorizer.py:44: [x.get(k, 0) for k in [10, 20, 30, 40]] with 99 never looked up
    let info = float_info(DataType::Int64);
    let bytes = int_map(&INT_KEYS, &INT_VALUES);

    let got = run(&info, &bytes, vec![int_vocabulary(&[10, 20, 30, 40])]);

    let expected = vec![0, 0x3FC0_0000, 0, 0x4020_0000];
    assert_eq!(got, expected);
    assert_ne!(got, vec![0x40E0_0000, 0x3FC0_0000, 0, 0x4020_0000]);
    assert_ne!(got, vec![0, 0x4020_0000, 0, 0x4020_0000]);
}

#[test]
fn a_string_map_orders_the_output_by_vocabulary_not_by_key_order() {
    // D2, the spec's own example (Operators-ml.md:264-265) plus the unknown key "q"
    let info = float_info(DataType::String);
    let bytes = text_map(&TEXT_KEYS, &TEXT_VALUES);

    let vocabulary = string_vocabulary(&["a", "c", "b", "z"]);
    let got = run(&info, &bytes, vec![vocabulary]);

    assert_eq!(got, vec![0x4080_0000, 0x4100_0000, 0, 0]);
    assert_ne!(got, vec![0x4080_0000, 0, 0x4100_0000, 0]);
}

#[test]
fn a_non_finite_value_in_an_ignored_key_never_reaches_the_output() {
    // D3: a 0/1 mask multiply would give 0 * NaN = NaN; the gather copies words
    let info = float_info(DataType::Int64);
    let words = [0x7F80_0000, 0x4000_0000, 0x7FC0_0000];
    let bytes = int_map(&[10, 20, 99], &words);

    let got = run(&info, &bytes, vec![int_vocabulary(&[10, 20, 30])]);

    assert_eq!(got, vec![0x7F80_0000, 0x4000_0000, 0]);
    assert!(got.iter().all(|word| *word != 0x7FC0_0000));
    assert_ne!(got, vec![0x7F80_0000, 0x4000_0000, 0x7FC0_0000]);
}

#[test]
fn a_map_naming_no_vocabulary_key_gives_all_zero_slots() {
    // D4: key 5 is ignored, both vocabulary keys are absent
    let info = float_info(DataType::Int64);
    let bytes = int_map(&[5], &[0x3F80_0000]);

    let got = run(&info, &bytes, vec![int_vocabulary(&[1, 2])]);

    assert_eq!(got, vec![0, 0]);
    assert_ne!(got, vec![0x3F80_0000, 0]);
}

#[test]
fn a_wide_valued_map_is_refused_by_the_capability_it_lacks() {
    // D5a and D5b: the live leaf is narrower than the declared values
    let wide = number_map_info(DataType::Int64, DataType::Double);
    let wide_text = number_map_info(DataType::String, DataType::Double);

    let first = lower_dict(
        &wide,
        int_structure(vec![1, 2], 2),
        vec![int_vocabulary(&[1])],
    );
    let keys = MapKeys::Strings((vec![1], vec!["a".to_string()]));
    let structure = InputStructure::Map {
        keys,
        values: MapValues::Live(vec![1]),
    };
    let second = lower_dict(&wide_text, structure, vec![string_vocabulary(&["a"])]);

    for message in [refusal(first), refusal(second)] {
        assert!(message.contains("DictVectorizer"), "{message}");
        assert!(message.contains("wider live leaf"), "{message}");
    }
    let narrow = lower_dict(
        &float_info(DataType::Int64),
        int_structure(vec![1, 2], 2),
        vec![int_vocabulary(&[1])],
    );
    assert!(narrow.is_ok());
}

#[test]
fn live_values_for_a_string_valued_map_are_refused_at_the_boundary() {
    // D5c: strings cannot be live; the boundary refuses before the node is reached
    let info = number_map_info(DataType::Int64, DataType::String);

    let message = refusal(lower_dict(
        &info,
        int_structure(vec![1], 1),
        vec![int_vocabulary(&[1])],
    ));

    let lowered_message = message.to_lowercase();
    assert!(lowered_message.contains("dictvectorizer"), "{message}");
    assert!(lowered_message.contains("string"), "{message}");
    assert!(lowered_message.contains("live"), "{message}");
    assert!(!lowered_message.contains("castmap"), "{message}");
}

#[test]
fn both_vocabularies_or_neither_are_refused() {
    // D5d and D5e, Operators-ml.md:276 and :278: one and only one vocabulary
    let info = float_info(DataType::Int64);
    let structure = || int_structure(vec![1, 2], 2);

    let both = vec![int_vocabulary(&[1]), string_vocabulary(&["a"])];
    let both = refusal(lower_dict(&info, structure(), both));
    let neither = refusal(lower_dict(&info, structure(), Vec::new()));

    for message in [both, neither] {
        assert!(message.contains("DictVectorizer"), "{message}");
        assert!(message.contains("vocabulary"), "{message}");
    }
}

#[test]
fn a_vocabulary_of_another_kind_than_the_map_keys_is_refused() {
    let info = float_info(DataType::Int64);

    let message = refusal(lower_dict(
        &info,
        int_structure(vec![1, 2], 2),
        vec![string_vocabulary(&["a"])],
    ));

    assert!(
        message.contains("differs from the map key kind"),
        "{message}"
    );
}

#[test]
fn string_values_missing_a_vocabulary_key_have_no_default_and_are_refused() {
    let info = number_map_info(DataType::Int64, DataType::String);
    let structure = InputStructure::Map {
        keys: MapKeys::Int64(vec![1, 2]),
        values: MapValues::Strings((vec![2], vec!["x".to_string(), "y".to_string()])),
    };

    let message = refusal(lower_dict(&info, structure, vec![int_vocabulary(&[1, 3])]));

    assert!(message.contains("no default"), "{message}");
}
