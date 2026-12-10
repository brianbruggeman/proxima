//! One tolerance comparison shared by the onnx lowering tests: a result must
//! match its hand-derived expectation, and an altered expectation must not.

use proxima_tensor::op::ConstantLiteral;

pub const TOLERANCE: ConstantLiteral = 1e-5;
pub const ALTERATION: ConstantLiteral = 1e-3;

pub fn max_abs_difference(
    actual: &[ConstantLiteral],
    expected: &[ConstantLiteral],
) -> ConstantLiteral {
    assert_eq!(actual.len(), expected.len(), "element counts differ");
    actual
        .iter()
        .zip(expected)
        .map(|(left, right)| (left - right).abs())
        .fold(0.0, ConstantLiteral::max)
}

pub fn altered(expected: &[ConstantLiteral]) -> Vec<ConstantLiteral> {
    let mut copy = expected.to_vec();
    if let Some(first) = copy.first_mut() {
        *first += ALTERATION;
    }
    copy
}

macro_rules! assert_close {
    ($label:expr, $actual:expr, $expected:expr, $shape:expr) => {{
        let (values, shape) = $actual;

        assert_eq!(shape, $shape, "{}: output shape", $label);
        assert_close!($label, values, $expected);
    }};
    ($label:expr, $actual:expr, $expected:expr) => {{
        let actual = $actual;
        let expected = $expected;

        assert!(
            $crate::compare::max_abs_difference(&actual, &expected[..])
                <= $crate::compare::TOLERANCE,
            "{}: {actual:?}",
            $label
        );
        // an empty expectation has no value to alter, so only non-empty ones get the control
        assert!(
            expected.is_empty()
                || $crate::compare::max_abs_difference(
                    &actual,
                    &$crate::compare::altered(&expected[..])
                ) > $crate::compare::TOLERANCE
        );
    }};
}
