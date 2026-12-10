//! `Einsum` lowered through [`proxima_onnx::lower::lower_graph`] and evaluated
//! on the CPU backend. The equations are the node tests' (`test_einsum_*`)
//! plus the forms they leave out; every expectation is derived by hand on a
//! small tensor and goes through the shared `assert_close!`, which also asserts
//! that an altered expectation does not match.

// the harness asserts on a successful lowering and evaluation, so a failure there is the test failure
#![allow(clippy::expect_used)]

use proxima_onnx::lower::{LowerError, lower_graph};
use proxima_onnx::messages::{AttributeProto, GraphProto, NodeProto, TensorProto, ValueInfoProto};
use proxima_tensor::cpu::evaluate_named;
use proxima_tensor::op::ConstantLiteral;

#[macro_use]
#[path = "support/compare.rs"]
mod compare;

fn float_tensor(
    name: &'static str,
    dims: &[i64],
    data: &[ConstantLiteral],
) -> TensorProto<'static> {
    TensorProto {
        dims: dims.to_vec(),
        data_type: 1,
        float_data: data.to_vec(),
        name,
        ..TensorProto::default()
    }
}

fn einsum(equation: &'static str, inputs: &[&'static str]) -> NodeProto<'static> {
    NodeProto {
        input: inputs.to_vec(),
        output: vec!["y"],
        op_type: "Einsum",
        name: "Einsum",
        attribute: vec![AttributeProto {
            name: "equation",
            s: equation.as_bytes(),
            ..AttributeProto::default()
        }],
        ..NodeProto::default()
    }
}

fn run(
    node: NodeProto<'static>,
    initializer: Vec<TensorProto<'static>>,
) -> Result<(Vec<ConstantLiteral>, Vec<u64>), LowerError> {
    let graph = GraphProto {
        node: vec![node],
        name: "einsum_graph",
        initializer,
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
    let (data, _) = evaluated.get(output).expect("the graph output is present");
    Ok((data.to_vec(), lowered.graph_output_shapes[0].1.clone()))
}

fn single(
    equation: &'static str,
    dims: &[i64],
    data: &[ConstantLiteral],
) -> (Vec<ConstantLiteral>, Vec<u64>) {
    run(
        einsum(equation, &["x"]),
        vec![float_tensor("x", dims, data)],
    )
    .expect("the equation lowers")
}

fn pair(
    equation: &'static str,
    (lhs_dims, lhs): (&[i64], &[ConstantLiteral]),
    (rhs_dims, rhs): (&[i64], &[ConstantLiteral]),
) -> Result<(Vec<ConstantLiteral>, Vec<u64>), LowerError> {
    run(
        einsum(equation, &["x", "z"]),
        vec![
            float_tensor("x", lhs_dims, lhs),
            float_tensor("z", rhs_dims, rhs),
        ],
    )
}

const ONE_TO_SIX: [ConstantLiteral; 6] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
const ONE_TO_FOUR: [ConstantLiteral; 4] = [1.0, 2.0, 3.0, 4.0];
const FIVE_TO_EIGHT: [ConstantLiteral; 4] = [5.0, 6.0, 7.0, 8.0];

#[test]
fn transpose_swaps_the_two_axes() {
    let actual = single("ij->ji", &[2, 3], &ONE_TO_SIX);
    assert_close!(
        "transpose",
        actual,
        [1.0, 4.0, 2.0, 5.0, 3.0, 6.0],
        vec![3, 2]
    );
}

#[test]
fn sum_reduces_the_unnamed_axis() {
    let actual = single("ij->i", &[2, 3], &ONE_TO_SIX);
    assert_close!("sum", actual, [6.0, 15.0], vec![2]);
}

#[test]
fn batched_contraction_runs_per_batch() {
    let actual = pair(
        "bij, bjk -> bik",
        (&[2, 1, 2], &ONE_TO_FOUR),
        (&[2, 2, 1], &FIVE_TO_EIGHT),
    )
    .expect("the equation lowers");
    assert_close!("batched contraction", actual, [17.0, 53.0], vec![2, 1, 1]);
}

#[test]
fn inner_product_without_an_arrow_sums_to_a_scalar() {
    let actual = pair("i,i", (&[3], &[1.0, 2.0, 3.0]), (&[3], &[4.0, 5.0, 6.0]))
        .expect("the equation lowers");
    assert_close!("inner product", actual, [32.0], Vec::<u64>::new());
}

#[test]
fn ellipsis_batch_diagonal_reads_each_square_diagonal() {
    let data = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let actual = single("...ii ->...i", &[2, 2, 2], &data);
    assert_close!("batch diagonal", actual, [1.0, 4.0, 5.0, 8.0], vec![2, 2]);
}

#[test]
fn scalar_equation_passes_the_scalar_through() {
    let actual = single("->", &[], &[3.0]);
    assert_close!("scalar", actual, [3.0], Vec::<u64>::new());
}

#[test]
fn contraction_into_a_permuted_output_orders_the_axes() {
    let actual = pair(
        "ij,jk->ki",
        (&[2, 2], &ONE_TO_FOUR),
        (&[2, 2], &FIVE_TO_EIGHT),
    )
    .expect("the equation lowers");
    assert_close!(
        "permuted contraction",
        actual,
        [19.0, 43.0, 22.0, 50.0],
        vec![2, 2]
    );
}

#[test]
fn implicit_output_keeps_the_letters_seen_once_in_order() {
    let actual = pair("ij,jk", (&[2, 2], &ONE_TO_FOUR), (&[2, 2], &FIVE_TO_EIGHT))
        .expect("the equation lowers");
    assert_close!(
        "implicit output",
        actual,
        [19.0, 22.0, 43.0, 50.0],
        vec![2, 2]
    );
}

#[test]
fn disagreeing_label_extents_are_refused_with_the_equation() {
    let refused = pair("i,i", (&[2], &[1.0, 2.0]), (&[3], &[1.0, 2.0, 3.0]))
        .expect_err("a label spanning 2 and 3 has no contraction");
    let message = refused.to_string();
    assert!(message.contains("\"i,i\""), "{message}");
}

#[test]
fn malformed_equations_are_refused_with_the_equation() {
    let refused = run(
        einsum("i$j->ij", &["x"]),
        vec![float_tensor("x", &[2, 2], &ONE_TO_FOUR)],
    )
    .expect_err("a symbol outside the letters has no meaning");
    assert!(refused.to_string().contains("i$j->ij"), "{refused}");
}
