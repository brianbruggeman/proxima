//! `Det` lowered through [`proxima_onnx::lower::lower_graph`] and evaluated on
//! the CPU backend. The 2x2 cases are the node tests' (`test_det_2d`,
//! `test_det_nd`); the 3x3 needs a pivot swap and the singular one has a zero
//! pivot. Every expectation is derived by cofactor expansion and goes through
//! the shared `assert_close!`, which also asserts that an altered expectation
//! does not match.

// the harness asserts on a successful lowering and evaluation, so a failure there is the test failure
#![allow(clippy::expect_used)]

use proxima_onnx::lower::{LowerError, lower_graph};
use proxima_onnx::messages::{GraphProto, NodeProto, TensorProto, ValueInfoProto};
use proxima_tensor::cpu::evaluate_named;
use proxima_tensor::op::ConstantLiteral;

#[macro_use]
#[path = "support/compare.rs"]
mod compare;

fn run(
    dims: &[i64],
    data: &[ConstantLiteral],
) -> Result<(Vec<ConstantLiteral>, Vec<u64>), LowerError> {
    let graph = GraphProto {
        node: vec![NodeProto {
            input: vec!["x"],
            output: vec!["y"],
            op_type: "Det",
            name: "Det",
            ..NodeProto::default()
        }],
        name: "det_graph",
        initializer: vec![TensorProto {
            dims: dims.to_vec(),
            data_type: 1,
            float_data: data.to_vec(),
            name: "x",
            ..TensorProto::default()
        }],
        output: vec![ValueInfoProto {
            name: "y",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    };
    let lowered = lower_graph(&graph)?;
    let named: Vec<(&str, &[ConstantLiteral])> = lowered
        .initializers
        .iter()
        .map(|(name, data)| (name.as_str(), data.as_slice()))
        .collect();
    let output = lowered.graph_outputs[0].1;
    let evaluated = evaluate_named(&lowered.program, &[], &named, &[output])
        .expect("the lowered program evaluates on the cpu backend");
    let (values, _) = evaluated.get(output).expect("the graph output is present");
    Ok((values.to_vec(), lowered.graph_output_shapes[0].1.clone()))
}

fn det(dims: &[i64], data: &[ConstantLiteral]) -> (Vec<ConstantLiteral>, Vec<u64>) {
    run(dims, data).expect("the matrix lowers")
}

#[test]
fn two_by_two_determinant_is_the_cross_difference() {
    let actual = det(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
    assert_close!("2x2", actual, [-2.0], Vec::<u64>::new());
}

#[test]
fn leading_axes_give_one_determinant_per_matrix() {
    let actual = det(&[2, 2, 2], &[1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 2.0, 1.0]);
    assert_close!("batched", actual, [-2.0, -3.0], vec![2]);
}

#[test]
fn a_matrix_that_needs_a_row_swap_keeps_the_sign_of_the_permutation() {
    let actual = det(&[3, 3], &[0.0, 2.0, 1.0, 1.0, 0.0, 3.0, 2.0, 1.0, 0.0]);
    assert_close!("pivot swap", actual, [13.0], Vec::<u64>::new());
}

#[test]
fn a_singular_matrix_gives_zero_not_nan() {
    let actual = det(&[2, 2], &[1.0, 2.0, 2.0, 4.0]);
    assert_close!("singular", actual, [0.0], Vec::<u64>::new());
}

#[test]
fn a_zero_column_gives_zero_not_nan() {
    let actual = det(&[3, 3], &[0.0, 1.0, 2.0, 0.0, 3.0, 4.0, 0.0, 5.0, 6.0]);
    assert_close!("zero column", actual, [0.0], Vec::<u64>::new());
}

#[test]
fn a_non_square_matrix_is_refused_with_its_shape() {
    let error = run(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).expect_err("2x3 has no determinant");
    assert!(
        matches!(&error, LowerError::UnsupportedShape { reason, .. } if reason.contains("[2, 3]")),
        "{error:?}"
    );
}
