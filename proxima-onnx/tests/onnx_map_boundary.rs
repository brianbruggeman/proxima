//! Map graph inputs: a `MapProto` decodes with its key and value counts, its keys pin as
//! lower-time [`InputStructure::Map`] keys, and its values are the live input `<input>.values`
//! (or lower-time strings). The vectors are D1 and D2 of the worked file, listed in
//! `support/map_wire.rs`. Each case has a control that alters the expectation.

use proxima_onnx::lower::{InputStructure, MapKeys, MapValues};
use proxima_onnx::{DataType, decode_map, decode_sequence};
use proxima_tensor::Extent;

#[path = "support/map_feed.rs"]
mod map_feed;
#[path = "support/map_wire.rs"]
mod map_wire;

use map_wire::{
    INT_KEYS, INT_VALUES, TEXT_KEYS, TEXT_VALUES, declared_of, int_keys_field, int_map,
    int_structure, leaf_shape, len_field, lower, map_bytes, number_map_info, pinned, text_map,
    text_tensor, varint_field,
};

fn words(feed: &map_feed::MapFeed) -> Vec<u32> {
    feed.words.iter().map(|value| value.to_bits()).collect()
}

#[test]
fn an_int64_keyed_map_decodes_three_keys_and_three_values() {
    let bytes = int_map(&INT_KEYS, &INT_VALUES);

    let map = decode_map(&bytes).expect("map decodes");

    assert_eq!(map.keys, INT_KEYS.to_vec());
    assert_eq!(map.values.tensor_values.len(), 3);
    assert_ne!(map.keys, vec![20, 40, 98]);
    assert_ne!(map.values.tensor_values.len(), 0);
}

#[test]
fn a_string_keyed_map_decodes_its_keys_as_bytes() {
    let bytes = text_map(&TEXT_KEYS, &TEXT_VALUES);

    let map = decode_map(&bytes).expect("map decodes");

    let keys = map
        .string_keys
        .iter()
        .map(|key| key.to_vec())
        .collect::<Vec<_>>();
    assert_eq!(keys, vec![b"a".to_vec(), b"c".to_vec(), b"q".to_vec()]);
    assert_ne!(keys, vec![b"a".to_vec(), b"b".to_vec(), b"q".to_vec()]);
}

#[test]
fn a_sequence_of_maps_keeps_every_map_instead_of_dropping_them() {
    let first = len_field(6, &int_map(&[20], &[INT_VALUES[0]]));
    let second = len_field(6, &int_map(&[40, 99], &[INT_VALUES[1], INT_VALUES[2]]));

    let bytes = [first, second].concat();
    let sequence = decode_sequence(&bytes).expect("sequence decodes");

    assert_eq!(sequence.map_values.len(), 2);
    assert_eq!(sequence.map_values[1].keys, vec![40, 99]);
    assert_ne!(sequence.map_values.len(), 0);
}

#[test]
fn an_int64_map_feeds_pinned_keys_and_one_live_value_per_key() {
    let info = number_map_info(DataType::Int64, DataType::Float);
    let bytes = int_map(&INT_KEYS, &INT_VALUES);

    let feed = map_feed::map_feed(declared_of(&info), &bytes).expect("feed builds");

    assert_eq!(feed.structure, int_structure(INT_KEYS.to_vec(), 3));
    assert_eq!(words(&feed), INT_VALUES.to_vec());
    assert_ne!(
        words(&feed),
        vec![INT_VALUES[0], INT_VALUES[1], 0x40E0_0001]
    );
    assert_eq!(
        feed.payload.as_ref().map(|(_, bytes)| bytes.len()),
        Some(12)
    );
}

#[test]
fn a_string_keyed_map_feeds_its_keys_as_a_string_tensor() {
    let info = number_map_info(DataType::String, DataType::Float);
    let bytes = text_map(&TEXT_KEYS, &TEXT_VALUES);

    let feed = map_feed::map_feed(declared_of(&info), &bytes).expect("feed builds");

    let keys = MapKeys::Strings((vec![3], TEXT_KEYS.iter().map(ToString::to_string).collect()));
    let expected = InputStructure::Map {
        keys,
        values: MapValues::Live(vec![3]),
    };
    assert_eq!(feed.structure, expected);
    assert_eq!(words(&feed), TEXT_VALUES.to_vec());
    assert_ne!(
        words(&feed),
        vec![TEXT_VALUES[0], TEXT_VALUES[2], TEXT_VALUES[1]]
    );
}

#[test]
fn a_string_valued_map_feeds_lower_time_strings_and_no_live_words() {
    let info = number_map_info(DataType::Int64, DataType::String);
    let tensors = ["x", "y"].map(text_tensor);
    let bytes = map_bytes(DataType::Int64, int_keys_field(&[1, 2]), &tensors);

    let feed = map_feed::map_feed(declared_of(&info), &bytes).expect("feed builds");

    let values = MapValues::Strings((vec![2], vec!["x".to_string(), "y".to_string()]));
    let expected = InputStructure::Map {
        keys: MapKeys::Int64(vec![1, 2]),
        values,
    };
    assert_eq!(feed.structure, expected);
    assert!(feed.words.is_empty());
}

#[test]
fn the_feed_refuses_a_key_count_that_differs_from_the_value_count() {
    let info = number_map_info(DataType::Int64, DataType::Float);
    let bytes = int_map(&[20, 40], &INT_VALUES);

    let message = map_feed::map_feed(declared_of(&info), &bytes)
        .err()
        .expect("refused");

    assert!(message.contains("2 keys and 3 values"), "{message}");
    assert!(!message.contains("3 keys and 3 values"), "{message}");
}

#[test]
fn the_feed_refuses_a_map_with_no_keys() {
    let info = number_map_info(DataType::Int64, DataType::Float);
    let bytes = map_bytes(DataType::Int64, Vec::new(), &[]);

    let message = map_feed::map_feed(declared_of(&info), &bytes)
        .err()
        .expect("refused");

    assert!(message.contains("0 keys and 0 values"), "{message}");
}

#[test]
fn the_feed_refuses_a_value_that_is_not_a_scalar() {
    let info = number_map_info(DataType::Int64, DataType::Float);
    let pair = [
        len_field(1, &[2]),
        varint_field(2, DataType::Float as u64),
        len_field(9, &[0; 8]),
    ];
    let bytes = map_bytes(DataType::Int64, int_keys_field(&[20]), &[pair.concat()]);

    let message = map_feed::map_feed(declared_of(&info), &bytes)
        .err()
        .expect("refused");

    assert!(message.contains("not 1"), "{message}");
}

#[test]
fn the_round_trip_binds_the_values_leaf_at_the_feed_count() {
    let info = number_map_info(DataType::Int64, DataType::Float);
    let feed =
        map_feed::map_feed(declared_of(&info), &int_map(&INT_KEYS, &INT_VALUES)).expect("feed");

    let lowered = lower(&info, &pinned(feed.structure)).expect("map input lowers");

    assert_eq!(lowered.graph_inputs, vec!["X.values"]);
    assert_eq!(
        leaf_shape(&lowered, "X.values"),
        Some(vec![Extent::Static(3)])
    );
    assert_ne!(
        leaf_shape(&lowered, "X.values"),
        Some(vec![Extent::Static(4)])
    );
    assert_eq!(leaf_shape(&lowered, "X"), None);
}

#[test]
fn another_key_set_of_the_same_length_is_a_second_lowering_with_the_same_leaf() {
    let info = number_map_info(DataType::Int64, DataType::Float);
    let bytes = int_map(&[10, 99, 30], &[0x3F80_0000, INT_VALUES[2], 0x4000_0000]);
    let feed = map_feed::map_feed(declared_of(&info), &bytes).expect("feed");

    let lowered = lower(&info, &pinned(feed.structure.clone())).expect("map input lowers");

    assert_eq!(feed.structure, int_structure(vec![10, 99, 30], 3));
    assert_ne!(feed.structure, int_structure(INT_KEYS.to_vec(), 3));
    assert_eq!(lowered.graph_inputs, vec!["X.values"]);
    assert_eq!(words(&feed), vec![0x3F80_0000, 0x40E0_0000, 0x4000_0000]);
}

#[test]
fn a_string_keyed_map_lowers_with_live_values() {
    let info = number_map_info(DataType::String, DataType::Float);
    let feed =
        map_feed::map_feed(declared_of(&info), &text_map(&TEXT_KEYS, &TEXT_VALUES)).expect("feed");

    let lowered = lower(&info, &pinned(feed.structure)).expect("map input lowers");

    assert_eq!(lowered.graph_inputs, vec!["X.values"]);
    assert_eq!(
        leaf_shape(&lowered, "X.values"),
        Some(vec![Extent::Static(3)])
    );
}

#[test]
fn a_string_valued_map_lowers_with_no_live_input() {
    let info = number_map_info(DataType::Int64, DataType::String);
    let tensors = ["x", "y"].map(text_tensor);
    let bytes = map_bytes(DataType::Int64, int_keys_field(&[1, 2]), &tensors);
    let feed = map_feed::map_feed(declared_of(&info), &bytes).expect("feed");

    let lowered = lower(&info, &pinned(feed.structure)).expect("map input lowers");

    assert!(lowered.graph_inputs.is_empty());
    assert_eq!(leaf_shape(&lowered, "X.values"), None);
}
