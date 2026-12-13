//! `CastMap` over a map graph input. The vectors are C1-C5 of the worked file
//! (`PROXIMAONNX-201-203.worked.md`, "# 201 step 2"): DENSE orders the values by ascending key
//! (`Operators-ml.md:158-159`), SPARSE positions each value at its key over `max_map` slots
//! (`Operators-ml.md:172-174`) and a key past `max_map - 1` is a lower-time error
//! (`Operators-ml.md:160`). C2b, TO_INT64 over fractional values, asserts no word: the spec states
//! no rounding rule. Each value case ends with an altered expectation that must not match; each
//! refusal is asserted by its message.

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

use map_wire::{declared_of, int_map, int_structure, number_map_info, pinned, text_map};

fn text_attribute(name: &'static str, text: &'static str) -> AttributeProto<'static> {
    AttributeProto {
        name,
        s: text.as_bytes(),
        ..AttributeProto::default()
    }
}

fn max_map(length: i64) -> AttributeProto<'static> {
    AttributeProto {
        name: "max_map",
        i: length,
        ..AttributeProto::default()
    }
}

fn attributes(cast_to: &'static str, form: &'static str) -> Vec<AttributeProto<'static>> {
    vec![
        text_attribute("cast_to", cast_to),
        text_attribute("map_form", form),
    ]
}

fn output_info(element: DataType) -> ValueInfoProto<'static> {
    let declared = TypeProtoTensor {
        elem_type: element as i32,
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

fn lower_cast(
    info: &ValueInfoProto<'static>,
    structure: InputStructure,
    attributes: Vec<AttributeProto<'static>>,
) -> Result<Lowered, LowerError> {
    let node = NodeProto {
        input: vec!["X"],
        output: vec!["y"],
        op_type: "CastMap",
        name: "cast_map",
        domain: "ai.onnx.ml",
        attribute: attributes,
        ..NodeProto::default()
    };
    let graph = GraphProto {
        node: vec![node],
        input: vec![info.clone()],
        output: vec![output_info(DataType::Float)],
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

fn run(keys: &[i64], value_words: &[u32], attributes: Vec<AttributeProto<'static>>) -> Vec<u32> {
    let info = number_map_info(proxima_onnx::DataType::Int64, DataType::Float);
    let bytes = int_map(keys, value_words);
    let feed = map_feed::map_feed(declared_of(&info), &bytes).expect("feed builds");
    let lowered = lower_cast(&info, feed.structure, attributes).expect("castmap lowers");
    evaluate(&lowered, &feed.words)
}

fn refusal(result: Result<Lowered, LowerError>) -> String {
    result.expect_err("the lowering is refused").to_string()
}

fn float_info() -> ValueInfoProto<'static> {
    number_map_info(DataType::Int64, DataType::Float)
}

#[test]
fn dense_orders_values_by_ascending_key_whatever_the_feed_order() {
    // C1: argsort([7, 2, 5]) = [1, 2, 0]; max_map applies to SPARSE only, so 2 < 3 entries is fine
    let words = [0x3F00_0000, 0x3FC0_0000, 0x4020_0000];
    let mut given = attributes("TO_FLOAT", "DENSE");
    given.push(max_map(2));

    let got = run(&[7, 2, 5], &words, given);

    assert_eq!(got, vec![0x3FC0_0000, 0x4020_0000, 0x3F00_0000]);
    assert_ne!(got, vec![0x3F00_0000, 0x3FC0_0000, 0x4020_0000]);
}

#[test]
fn dense_to_int64_casts_integer_valued_floats_exactly() {
    // C2: gathered [9.0, 4.0, 3.0] cast to int64 is [9, 4, 3]
    let words = [0x4040_0000, 0x4110_0000, 0x4080_0000];

    let got = run(&[7, 2, 5], &words, attributes("TO_INT64", "DENSE"));

    // an int64 word is the integer's value as a single-precision literal: 9, 4, 3
    assert_eq!(got, vec![0x4110_0000, 0x4080_0000, 0x4040_0000]);
    assert_ne!(got, vec![0x4040_0000, 0x4080_0000, 0x4110_0000]);
}

#[test]
fn dense_to_int64_over_fractional_floats_lowers_to_one_slot_per_entry() {
    // C2b needs-check: the spec has no rounding rule, so only the slot count is asserted
    let words = [0x3FC0_0000, 0xC020_0000, 0x3F00_0000];

    let got = run(&[2, 5, 7], &words, attributes("TO_INT64", "DENSE"));

    assert_eq!(got.len(), 3);
}

#[test]
fn sparse_places_each_value_at_its_key_and_zeroes_the_gaps() {
    // C3: {4: 2.5, 1: 0.5} over max_map 6 gives [0, 0.5, 0, 0, 2.5, 0]
    let mut given = attributes("TO_FLOAT", "SPARSE");
    given.push(max_map(6));

    let got = run(&[4, 1], &[0x4020_0000, 0x3F00_0000], given);

    assert_eq!(got, vec![0, 0x3F00_0000, 0, 0, 0x4020_0000, 0]);
    assert_ne!(got, vec![0, 0x4020_0000, 0, 0, 0x3F00_0000, 0]);
}

#[test]
fn sparse_to_int64_keeps_the_boundary_key_max_map_minus_one() {
    // C4: key 5 = max_map - 1 is allowed; out = [0, 7, 0, 0, 0, 3]
    let mut given = attributes("TO_INT64", "SPARSE");
    given.push(max_map(6));

    let got = run(&[5, 1], &[0x4040_0000, 0x40E0_0000], given);

    assert_eq!(got, vec![0, 0x40E0_0000, 0, 0, 0, 0x4040_0000]);
    assert_ne!(got, vec![0, 0x40E0_0000, 0, 0, 0, 0]);
}

#[test]
fn a_sparse_key_at_or_past_max_map_is_a_lower_time_error() {
    // C5a and C5b, Operators-ml.md:160
    let info = float_info();
    let mut given = attributes("TO_FLOAT", "SPARSE");
    given.push(max_map(6));

    let at_limit = refusal(lower_cast(&info, int_structure(vec![6], 1), given.clone()));
    let past = refusal(lower_cast(&info, int_structure(vec![2, 9], 2), given));

    for (message, key) in [(at_limit, "6"), (past, "9")] {
        let lowered = message.to_lowercase();
        assert!(lowered.contains("castmap"), "{message}");
        assert!(lowered.contains("max_map"), "{message}");
        assert!(lowered.contains(key), "{message}");
    }
}

#[test]
fn to_string_over_live_values_is_refused_by_name() {
    // C5c: a live value cannot become a string
    let message = refusal(lower_cast(
        &float_info(),
        int_structure(vec![1, 2], 2),
        attributes("TO_STRING", "DENSE"),
    ));

    let lowered = message.to_lowercase();
    assert!(lowered.contains("castmap"), "{message}");
    assert!(lowered.contains("to_string"), "{message}");
    assert!(lowered.contains("live"), "{message}");
}

#[test]
fn string_valued_maps_are_refused_for_both_numeric_targets() {
    // C5d and C5e: the spec defines no string parse
    let info = number_map_info(DataType::Int64, DataType::String);
    let structure = || InputStructure::Map {
        keys: MapKeys::Int64(vec![1]),
        values: MapValues::Strings((vec![1], vec!["3".to_string()])),
    };

    for target in ["TO_FLOAT", "TO_INT64"] {
        let message = refusal(lower_cast(&info, structure(), attributes(target, "DENSE")));
        let lowered = message.to_lowercase();
        assert!(lowered.contains("castmap"), "{message}");
        assert!(lowered.contains("string"), "{message}");
    }
}

#[test]
fn string_keys_are_refused_because_the_map_key_must_be_int64() {
    // C5f, Operators-ml.md:158
    let info = number_map_info(DataType::String, DataType::Float);
    let bytes = text_map(&["a"], &[0x3F80_0000]);
    let feed = map_feed::map_feed(declared_of(&info), &bytes).expect("feed builds");

    let message = refusal(lower_cast(
        &info,
        feed.structure,
        attributes("TO_FLOAT", "DENSE"),
    ));

    let lowered = message.to_lowercase();
    assert!(lowered.contains("castmap"), "{message}");
    assert!(lowered.contains("key"), "{message}");
}

#[test]
fn an_unknown_cast_target_and_an_unknown_form_are_refused() {
    let info = float_info();

    let target = refusal(lower_cast(
        &info,
        int_structure(vec![1], 1),
        attributes("TO_THING", "DENSE"),
    ));
    let form = refusal(lower_cast(
        &info,
        int_structure(vec![1], 1),
        attributes("TO_FLOAT", "RAGGED"),
    ));

    assert!(target.contains("TO_THING"), "{target}");
    assert!(form.contains("RAGGED"), "{form}");
}
