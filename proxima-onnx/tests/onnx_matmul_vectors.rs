//! `MatMul` with 1-D operands, numpy semantics: a left vector gains a
//! leading unit axis, a right vector a trailing one, and that axis is
//! removed from the result. Lowered through
//! [`proxima_onnx::lower::lower_graph`] and evaluated on the CPU backend.
//! Expectations are hand-derived literals; each case has a control that
//! alters the expected value and must fail.

use proxima_onnx::lower::lower_graph;
use proxima_onnx::messages::{GraphProto, NodeProto, TensorProto, ValueInfoProto};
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

fn product_graph(lhs: TensorProto<'static>, rhs: TensorProto<'static>) -> GraphProto<'static> {
    let node = NodeProto {
        input: vec!["a", "b"],
        output: vec!["y"],
        op_type: "MatMul",
        name: "product_node",
        ..NodeProto::default()
    };
    GraphProto {
        node: vec![node],
        name: "product_graph",
        initializer: vec![lhs, rhs],
        output: vec![ValueInfoProto {
            name: "y",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    }
}

fn product_of(
    lhs: TensorProto<'static>,
    rhs: TensorProto<'static>,
) -> Result<(Vec<ConstantLiteral>, Vec<u64>), String> {
    let graph = product_graph(lhs, rhs);
    let lowered = lower_graph(&graph).map_err(|error| format!("{error:?}"))?;
    let named: Vec<(&str, &[ConstantLiteral])> = lowered
        .initializers
        .iter()
        .map(|(name, data)| (name.as_str(), data.as_slice()))
        .collect();
    let output = lowered.graph_outputs[0].1;
    let evaluated = evaluate_named(&lowered.program, &[], &named, &[output])
        .map_err(|error| format!("{error:?}"))?;
    let (values, shape) = evaluated.get(output).ok_or("the graph output is missing")?;
    Ok((values.to_vec(), shape.to_vec()))
}

const BATCHED: [ConstantLiteral; 8] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];

// test_matmul_1d_1d: the dot product, a rank-0 result: 1*4 + 2*5 + 3*6 = 32
#[test]
fn vector_times_vector_gives_a_scalar() -> Result<(), String> {
    let (actual, shape) = product_of(
        float_tensor("a", &[3], &[1.0, 2.0, 3.0]),
        float_tensor("b", &[3], &[4.0, 5.0, 6.0]),
    )?;

    assert_close!("1d x 1d", (actual, shape), [32.0], Vec::<u64>::new());
    Ok(())
}

// test_matmul_1d_3d: [2] x [2, 2, 2] -> [2, 2], the vector against each batch matrix
#[test]
fn vector_times_cube_drops_the_leading_axis() -> Result<(), String> {
    let (actual, shape) = product_of(
        float_tensor("a", &[2], &[1.0, 2.0]),
        float_tensor("b", &[2, 2, 2], &BATCHED),
    )?;

    assert_close!(
        "1d x 3d",
        (actual, shape),
        [7.0, 10.0, 19.0, 22.0],
        vec![2, 2]
    );
    Ok(())
}

// test_matmul_4d_1d: [1, 2, 2, 2] x [2] -> [1, 2, 2], each matrix times the vector
#[test]
fn hypercube_times_vector_drops_the_trailing_axis() -> Result<(), String> {
    let (actual, shape) = product_of(
        float_tensor("a", &[1, 2, 2, 2], &BATCHED),
        float_tensor("b", &[2], &[1.0, 2.0]),
    )?;

    assert_close!(
        "4d x 1d",
        (actual, shape),
        [5.0, 11.0, 17.0, 23.0],
        vec![1, 2, 2]
    );
    Ok(())
}
