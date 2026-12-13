//! Map graph input refusals: each case is asserted by its message, and the passing control beside
//! it (a distinct key, an equal count) lowers.

use proxima_onnx::DataType;
use proxima_onnx::lower::{InputStructure, LowerError, Lowered, NamedStructures};

#[path = "support/map_wire.rs"]
mod map_wire;

use map_wire::{int_structure, lower, map_info, number_map_info, pinned};

fn refusal(result: Result<Lowered, LowerError>) -> String {
    match result {
        Err(LowerError::UnsupportedShape { reason, .. }) => reason,
        Err(other) => panic!("expected a shape refusal, got {other}"),
        Ok(_) => panic!("expected a refusal, the map lowered"),
    }
}

#[test]
fn a_map_with_no_pinned_structure_is_refused() {
    let info = number_map_info(DataType::Int64, DataType::Float);

    let reason = refusal(lower(&info, &NamedStructures::new()));

    assert!(reason.contains("no pinned structure"), "{reason}");
}

#[test]
fn a_map_pinned_as_another_structure_is_refused() {
    let info = number_map_info(DataType::Int64, DataType::Float);

    let reason = refusal(lower(&info, &pinned(InputStructure::Tensor(vec![3]))));

    assert!(reason.contains("not pinned as a map"), "{reason}");
}

#[test]
fn keys_that_do_not_match_the_declared_key_type_are_refused() {
    let info = number_map_info(DataType::String, DataType::Float);

    let reason = refusal(lower(&info, &pinned(int_structure(vec![1], 1))));

    assert!(reason.contains("declared key type"), "{reason}");
}

#[test]
fn a_repeated_key_is_refused() {
    let info = number_map_info(DataType::Int64, DataType::Float);

    let reason = refusal(lower(&info, &pinned(int_structure(vec![5, 5], 2))));

    assert!(reason.contains("repeats a key"), "{reason}");
    assert!(lower(&info, &pinned(int_structure(vec![5, 6], 2))).is_ok());
}

#[test]
fn a_map_with_no_entries_is_refused() {
    let info = number_map_info(DataType::Int64, DataType::Float);

    let reason = refusal(lower(&info, &pinned(int_structure(Vec::new(), 0))));

    assert!(reason.contains("no entries"), "{reason}");
}

#[test]
fn values_of_another_length_than_the_keys_are_refused() {
    let info = number_map_info(DataType::Int64, DataType::Float);

    let reason = refusal(lower(&info, &pinned(int_structure(vec![1, 2, 3], 2))));

    assert!(reason.contains("equal length"), "{reason}");
    assert!(lower(&info, &pinned(int_structure(vec![1, 2, 3], 3))).is_ok());
}

#[test]
fn live_values_for_a_string_valued_map_are_refused() {
    let info = number_map_info(DataType::Int64, DataType::String);

    let reason = refusal(lower(&info, &pinned(int_structure(vec![1], 1))));

    assert!(reason.contains("cannot be live"), "{reason}");
}

#[test]
fn a_map_whose_values_are_not_tensors_is_refused() {
    let info = map_info("X", DataType::Int64, None);

    let reason = refusal(lower(&info, &pinned(int_structure(vec![1], 1))));

    assert!(reason.contains("values must be tensors"), "{reason}");
}
