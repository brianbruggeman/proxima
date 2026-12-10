//! `NegativeLogLikelihoodLoss` lowered through [`proxima_onnx::lower::lower_graph`]
//! and evaluated on the CPU backend: every reduction, a class weight, an
//! `ignore_index` (negative and out of range too), and 3-D and 4-D inputs. Each
//! case compares through the shared `assert_close!`, whose control alters the
//! expectation and must fail.

// the harness asserts on a successful lowering and evaluation, so a failure there is the test failure
#![allow(clippy::expect_used)]

use proxima_onnx::lower::lower_graph;
use proxima_onnx::messages::{AttributeProto, GraphProto, NodeProto, TensorProto, ValueInfoProto};
use proxima_tensor::cpu::evaluate_named;
use proxima_tensor::op::ConstantLiteral;

#[macro_use]
#[path = "support/compare.rs"]
mod compare;

fn float_tensor<'a>(name: &'a str, dims: &[i64], data: &[ConstantLiteral]) -> TensorProto<'a> {
    TensorProto {
        dims: dims.to_vec(),
        data_type: 1,
        float_data: data.to_vec(),
        name,
        ..TensorProto::default()
    }
}

fn int_tensor<'a>(name: &'a str, dims: &[i64], data: &[i64]) -> TensorProto<'a> {
    TensorProto {
        dims: dims.to_vec(),
        data_type: 7,
        int64_data: data.to_vec(),
        name,
        ..TensorProto::default()
    }
}

fn int_attribute(name: &str, value: i64) -> AttributeProto<'_> {
    AttributeProto {
        name,
        i: value,
        ..AttributeProto::default()
    }
}

fn str_attribute<'a>(name: &'a str, value: &'a [u8]) -> AttributeProto<'a> {
    AttributeProto {
        name,
        s: value,
        ..AttributeProto::default()
    }
}

// the loss output as (data, shape)
fn run(
    inputs: &[&str],
    attribute: Vec<AttributeProto<'_>>,
    initializer: Vec<TensorProto<'_>>,
) -> (Vec<ConstantLiteral>, Vec<u64>) {
    let node = NodeProto {
        input: inputs.to_vec(),
        output: vec!["loss"],
        op_type: "NegativeLogLikelihoodLoss",
        name: "nll",
        attribute,
        ..NodeProto::default()
    };
    let graph = GraphProto {
        node: vec![node],
        name: "nll_graph",
        initializer,
        output: vec![ValueInfoProto {
            name: "loss",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    };
    let lowered = lower_graph(&graph).expect("the node lowers");
    let named: Vec<(&str, &[ConstantLiteral])> = lowered
        .initializers
        .iter()
        .map(|(name, data)| (name.as_str(), data.as_slice()))
        .collect();
    let id = lowered.graph_outputs[0].1;
    let evaluated = evaluate_named(&lowered.program, &[], &named, &[id])
        .expect("the lowered program evaluates on the cpu backend");
    let data = evaluated
        .get(id)
        .expect("the loss output is present")
        .0
        .to_vec();
    (data, lowered.graph_output_shapes[0].1.clone())
}

const CLASS_SCORES: [ConstantLiteral; 6] = [-1.0, -2.0, -3.0, -4.0, -5.0, -6.0];

fn rows(
    target: &[i64],
    attribute: Vec<AttributeProto<'_>>,
    weight: bool,
) -> (Vec<ConstantLiteral>, Vec<u64>) {
    let mut initializer = vec![
        float_tensor("x", &[2, 3], &CLASS_SCORES),
        int_tensor("t", &[2], target),
    ];
    let mut inputs = vec!["x", "t"];
    if weight {
        initializer.push(float_tensor("w", &[3], &[1.0, 2.0, 3.0]));
        inputs.push("w");
    }
    run(&inputs, attribute, initializer)
}

fn reduction(mode: &'static [u8]) -> Vec<AttributeProto<'static>> {
    vec![str_attribute("reduction", mode)]
}

fn ignoring(index: i64, mode: &'static [u8]) -> Vec<AttributeProto<'static>> {
    vec![
        int_attribute("ignore_index", index),
        str_attribute("reduction", mode),
    ]
}

#[test]
fn reduction_none_gives_the_negated_picked_score_per_row() {
    let out = rows(&[0, 2], reduction(b"none"), false);
    assert_close!("nll none", out, [1.0, 6.0], vec![2]);
}

#[test]
fn reduction_sum_adds_the_row_losses_into_a_scalar() {
    let out = rows(&[0, 2], reduction(b"sum"), false);
    assert_close!("nll sum", out, [7.0], Vec::<u64>::new());
}

#[test]
fn reduction_mean_is_the_default_and_divides_by_the_row_count() {
    let out = rows(&[0, 2], Vec::new(), false);
    assert_close!("nll mean", out, [3.5], Vec::<u64>::new());
}

#[test]
fn class_weight_scales_each_row_and_mean_divides_by_the_applied_weights() {
    let none = rows(&[1, 2], reduction(b"none"), true);
    assert_close!("nll weight none", none, [4.0, 18.0], vec![2]);
    let mean = rows(&[1, 2], Vec::new(), true);
    assert_close!("nll weight mean", mean, [4.4], Vec::<u64>::new());
}

#[test]
fn ignore_index_zeroes_its_rows_and_leaves_the_mean_denominator() {
    let none = rows(&[1, 2], ignoring(1, b"none"), false);
    assert_close!("nll ii none", none, [0.0, 6.0], vec![2]);
    let mean = rows(&[1, 2], ignoring(1, b"mean"), false);
    assert_close!("nll ii mean", mean, [6.0], Vec::<u64>::new());
}

#[test]
fn negative_ignore_index_matches_a_negative_target() {
    let none = rows(&[-1, 1], ignoring(-1, b"none"), false);
    assert_close!("nll negative ii none", none, [0.0, 5.0], vec![2]);
    let mean = rows(&[-1, 1], ignoring(-1, b"mean"), true);
    assert_close!(
        "nll negative ii weighted mean",
        mean,
        [5.0],
        Vec::<u64>::new()
    );
}

#[test]
fn ignored_target_outside_the_class_range_is_never_read() {
    let out = rows(&[7, 0], ignoring(7, b"none"), true);
    assert_close!("nll out of range ii", out, [0.0, 4.0], vec![2]);
}

#[test]
fn three_dimensional_input_picks_the_class_per_trailing_position() {
    let scores = float_tensor("x", &[1, 3, 2], &[-1.0, -2.0, -3.0, -4.0, -5.0, -6.0]);
    let target = int_tensor("t", &[1, 2], &[2, 0]);
    let out = run(&["x", "t"], reduction(b"none"), vec![scores, target]);
    assert_close!("nll 3d", out, [5.0, 2.0], vec![1, 2]);
}

#[test]
fn four_dimensional_input_with_mean_reduction() {
    let scores = float_tensor(
        "x",
        &[1, 2, 2, 2],
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
    );
    let target = int_tensor("t", &[1, 2, 2], &[0, 1, 1, 0]);
    let none = run(
        &["x", "t"],
        reduction(b"none"),
        vec![scores.clone(), target.clone()],
    );
    assert_close!("nll 4d none", none, [-1.0, -6.0, -7.0, -4.0], vec![1, 2, 2]);
    let mean = run(&["x", "t"], Vec::new(), vec![scores, target]);
    assert_close!("nll 4d mean", mean, [-4.5], Vec::<u64>::new());
}
