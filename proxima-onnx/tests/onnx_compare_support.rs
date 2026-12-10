//! The shared `assert_close!` comparison: an empty tensor matches an empty
//! expectation of the same shape, and a wrong shape still fails.

use proxima_tensor::op::ConstantLiteral;

#[macro_use]
#[path = "support/compare.rs"]
mod compare;

#[test]
fn assert_close_accepts_an_empty_actual_against_an_empty_expectation_of_shape_zero() {
    let expected: Vec<ConstantLiteral> = Vec::new();
    assert_close!(
        "empty",
        (Vec::<ConstantLiteral>::new(), vec![0usize]),
        expected,
        vec![0usize]
    );
}

#[test]
#[should_panic(expected = "output shape")]
fn assert_close_rejects_an_empty_actual_when_the_expected_shape_is_one() {
    let expected: Vec<ConstantLiteral> = Vec::new();
    assert_close!(
        "empty",
        (Vec::<ConstantLiteral>::new(), vec![0usize]),
        expected,
        vec![1usize]
    );
}

#[test]
#[should_panic(expected = "output shape")]
fn assert_close_rejects_a_longer_shape_for_an_empty_actual() {
    let expected: Vec<ConstantLiteral> = Vec::new();
    assert_close!(
        "empty",
        (Vec::<ConstantLiteral>::new(), vec![0usize, 1]),
        expected,
        vec![0usize]
    );
}

#[test]
fn assert_close_still_alters_a_non_empty_expectation() {
    let expected = vec![1.0, 2.0];
    assert_close!("pair", vec![1.0, 2.0], expected);
}
