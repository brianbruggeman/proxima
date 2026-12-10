//! `AffineGrid` lowered through [`proxima_onnx::lower::lower_graph`] and
//! evaluated on the CPU backend. The expectations are derived by hand from the
//! reference's base grid (`x` over the last axis, `y` over the one before,
//! then the homogeneous 1) and go through the shared `assert_close!`, which
//! also asserts that an altered expectation does not match.

// the harness asserts on a successful lowering and evaluation, so a failure there is the test failure
#![allow(clippy::expect_used)]

use proxima_onnx::lower::{LowerError, lower_graph};
use proxima_onnx::messages::{AttributeProto, GraphProto, NodeProto, TensorProto, ValueInfoProto};
use proxima_tensor::cpu::evaluate_named;
use proxima_tensor::op::ConstantLiteral;

#[macro_use]
#[path = "support/compare.rs"]
mod compare;

fn grid(
    theta: (&[i64], &[ConstantLiteral]),
    size: &'static [i64],
    align_corners: i64,
) -> Result<(Vec<ConstantLiteral>, Vec<u64>), LowerError> {
    let node = NodeProto {
        input: vec!["theta", "size"],
        output: vec!["y"],
        op_type: "AffineGrid",
        name: "AffineGrid",
        attribute: vec![AttributeProto {
            name: "align_corners",
            i: align_corners,
            ..AttributeProto::default()
        }],
        ..NodeProto::default()
    };
    let initializer = vec![
        TensorProto {
            dims: theta.0.to_vec(),
            data_type: 1,
            float_data: theta.1.to_vec(),
            name: "theta",
            ..TensorProto::default()
        },
        TensorProto {
            dims: vec![size.len() as i64],
            data_type: 7,
            int64_data: size.to_vec(),
            name: "size",
            ..TensorProto::default()
        },
    ];
    evaluate_graph(node, initializer)
}

fn evaluate_graph(
    node: NodeProto<'static>,
    initializer: Vec<TensorProto<'static>>,
) -> Result<(Vec<ConstantLiteral>, Vec<u64>), LowerError> {
    let graph = GraphProto {
        node: vec![node],
        name: "affine_grid_graph",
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

#[test]
fn two_dimensional_grid_scales_and_shifts_the_cell_centres() {
    let theta = (&[1, 2, 3][..], &[2.0, 0.0, 1.0, 0.0, 3.0, 0.0][..]);
    let actual = grid(theta, &[1, 1, 2, 3], 0).expect("the node lowers");
    let third = 1.0 / 3.0;
    let expected = [
        -third,
        -1.5,
        1.0,
        -1.5,
        7.0 * third,
        -1.5,
        -third,
        1.5,
        1.0,
        1.5,
        7.0 * third,
        1.5,
    ];
    assert_close!("2d grid", actual, expected, vec![1, 2, 3, 2]);
}

#[test]
fn three_dimensional_grid_with_aligned_corners_spans_minus_one_to_one() {
    let identity = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let actual = grid((&[1, 3, 4], &identity), &[1, 1, 2, 2, 2], 1).expect("the node lowers");
    let expected = [
        -1.0, -1.0, -1.0, 1.0, -1.0, -1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, -1.0, -1.0, 1.0, 1.0,
        -1.0, 1.0, -1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    ];
    assert_close!("3d grid", actual, expected, vec![1, 2, 2, 2, 3]);
}

#[test]
fn aligned_corners_over_one_cell_is_refused_with_the_size() {
    let theta = (&[1, 2, 3][..], &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0][..]);
    let refused = grid(theta, &[1, 1, 1, 3], 1).expect_err("one cell has no corner span");
    assert!(refused.to_string().contains("[1, 1, 1, 3]"), "{refused}");
}
