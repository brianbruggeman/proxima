//! `Equal` lowered through [`proxima_onnx::lower::lower_graph`] and evaluated
//! on the CPU backend. Equality is IEEE: an infinity equals itself, a negative
//! zero equals a zero, and a NaN equals nothing. Element types come from
//! inference, so the case spells no scalar type.

// the harness asserts on a successful lowering and evaluation, so a failure there is the test failure
#![allow(clippy::expect_used)]

use proxima_onnx::lower::lower_graph;
use proxima_onnx::messages::{GraphProto, NodeProto, TensorProto, ValueInfoProto};
use proxima_tensor::cpu::evaluate_named;

#[macro_use]
#[path = "support/compare.rs"]
mod compare;

macro_rules! infinity {
    () => {
        1.0 / 0.0
    };
}

macro_rules! not_a_number {
    () => {
        (1.0 / 0.0) + (-1.0 / 0.0)
    };
}

macro_rules! tensor {
    ($name:expr, $data:expr) => {
        TensorProto {
            dims: vec![$data.len() as i64],
            data_type: 1,
            float_data: $data.to_vec(),
            name: $name,
            ..TensorProto::default()
        }
    };
}

macro_rules! evaluate {
    ($initializer:expr) => {{
        let graph = GraphProto {
            node: vec![NodeProto {
                input: vec!["a", "b"],
                output: vec!["y"],
                op_type: "Equal",
                name: "Equal",
                ..NodeProto::default()
            }],
            name: "equal_graph",
            initializer: $initializer,
            output: vec![ValueInfoProto {
                name: "y",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };
        let lowered = lower_graph(&graph).expect("Equal lowers");
        let named: Vec<(&str, &[_])> = lowered
            .initializers
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .collect();
        let output = lowered.graph_outputs[0].1;
        let evaluated = evaluate_named(&lowered.program, &[], &named, &[output])
            .expect("the lowered program evaluates on the cpu backend");
        let (data, shape) = evaluated.get(output).expect("the graph output is present");
        (data.to_vec(), shape.to_vec())
    }};
}

macro_rules! equal_over_special_values {
    () => {{
        let lhs = [infinity!(), -infinity!(), not_a_number!(), -0.0, 1.0];
        let rhs = [infinity!(), -infinity!(), not_a_number!(), 0.0, 2.0];
        evaluate!(vec![tensor!("a", lhs), tensor!("b", rhs)])
    }};
}

#[test]
fn onnx_lower_equal_matches_equal_infinities_and_signed_zeros() {
    assert_close!(
        "Equal",
        equal_over_special_values!(),
        [1.0, 1.0, 0.0, 1.0, 0.0],
        vec![5]
    );
}

#[test]
fn onnx_lower_equal_is_not_the_subtraction_result_for_infinities() {
    let (actual, _) = equal_over_special_values!();
    let subtraction_result = [0.0, 0.0, 0.0, 1.0, 0.0];

    assert!(
        compare::max_abs_difference(&actual, &subtraction_result) > compare::TOLERANCE,
        "{actual:?}"
    );
}
