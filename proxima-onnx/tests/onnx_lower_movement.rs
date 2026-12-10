//! `Split`, `Tile`, `GatherElements`, `Pad` and `DepthToSpace` lowered through
//! [`proxima_onnx::lower::lower_graph`] and evaluated on the CPU backend, on
//! the ONNX node-test values. Each case compares through the shared
//! `assert_close!`, whose control alters the expectation and must fail.

// the harness asserts on a successful lowering and evaluation, so a failure there is the test failure
#![allow(clippy::expect_used)]

use proxima_onnx::lower::{Lowered, lower_graph};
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

fn int_tensor<'a>(name: &'a str, data: &[i64]) -> TensorProto<'a> {
    TensorProto {
        dims: vec![data.len() as i64],
        data_type: 7,
        int64_data: data.to_vec(),
        name,
        ..TensorProto::default()
    }
}

fn node<'a>(
    op_type: &'a str,
    input: &[&'a str],
    output: &[&'a str],
    attribute: Vec<AttributeProto<'a>>,
) -> NodeProto<'a> {
    NodeProto {
        input: input.to_vec(),
        output: output.to_vec(),
        op_type,
        name: op_type,
        attribute,
        ..NodeProto::default()
    }
}

fn int_attribute(name: &str, value: i64) -> AttributeProto<'_> {
    AttributeProto {
        name,
        i: value,
        ..AttributeProto::default()
    }
}

fn graph_of<'a>(
    nodes: Vec<NodeProto<'a>>,
    initializer: Vec<TensorProto<'a>>,
    outputs: &[&'a str],
) -> GraphProto<'a> {
    let output = outputs.iter().map(|&name| ValueInfoProto {
        name,
        ..ValueInfoProto::default()
    });
    GraphProto {
        node: nodes,
        name: "movement_graph",
        initializer,
        output: output.collect(),
        ..GraphProto::default()
    }
}

fn named_initializers(
    initializers: &[(String, Vec<ConstantLiteral>)],
) -> Vec<(&str, &[ConstantLiteral])> {
    let named = initializers.iter();
    named
        .map(|(name, data)| (name.as_str(), data.as_slice()))
        .collect()
}

// each named graph output as (data, shape), in the order named
fn run(
    nodes: Vec<NodeProto<'_>>,
    initializer: Vec<TensorProto<'_>>,
    outputs: &[&str],
) -> Vec<(Vec<ConstantLiteral>, Vec<u64>)> {
    let lowered = lower_graph(&graph_of(nodes, initializer, outputs)).expect("the node lowers");
    let datas = evaluate_outputs(&lowered);
    let shapes = lowered
        .graph_output_shapes
        .iter()
        .map(|(_, shape)| shape.clone());
    datas.into_iter().zip(shapes).collect()
}

fn evaluate_outputs(lowered: &Lowered) -> Vec<Vec<ConstantLiteral>> {
    let named = named_initializers(&lowered.initializers);
    let outs = &lowered.graph_outputs;
    let ids: Vec<_> = outs.iter().map(|out| out.1).collect();
    let evaluated = evaluate_named(&lowered.program, &[], &named, &ids)
        .expect("the lowered program evaluates on the cpu backend");
    let read = |&id| {
        evaluated
            .get(id)
            .expect("the graph output is present")
            .0
            .to_vec()
    };
    ids.iter().map(read).collect()
}

#[test]
fn split_equal_parts_1d_cuts_one_chunk_per_output() {
    let nodes = vec![node("Split", &["x"], &["a", "b", "c"], Vec::new())];
    let x = float_tensor("x", &[6], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let out = run(nodes, vec![x], &["a", "b", "c"]);
    assert_close!("a", out[0].clone(), [1.0, 2.0], vec![2]);
    assert_close!("b", out[1].clone(), [3.0, 4.0], vec![2]);
    assert_close!("c", out[2].clone(), [5.0, 6.0], vec![2]);
}

#[test]
fn split_variable_parts_1d_reads_sizes_from_input() {
    let nodes = vec![node("Split", &["x", "sizes"], &["a", "b"], Vec::new())];
    let x = float_tensor("x", &[6], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let out = run(nodes, vec![x, int_tensor("sizes", &[2, 4])], &["a", "b"]);
    assert_close!("a", out[0].clone(), [1.0, 2.0], vec![2]);
    assert_close!("b", out[1].clone(), [3.0, 4.0, 5.0, 6.0], vec![4]);
}

#[test]
fn split_zero_extent_into_zero_sizes_gives_empty_outputs() {
    let nodes = vec![node("Split", &["x", "sizes"], &["a", "b", "c"], Vec::new())];
    let x = float_tensor("x", &[0], &[]);
    let sizes = int_tensor("sizes", &[0, 0, 0]);
    let out = run(nodes, vec![x, sizes], &["a", "b", "c"]);
    assert_eq!(out.len(), 3);
    for (index, name) in ["a", "b", "c"].into_iter().enumerate() {
        assert_close!(
            name,
            out[index].clone(),
            Vec::<ConstantLiteral>::new(),
            vec![0]
        );
    }
}

#[test]
fn split_2d_uneven_num_outputs_leaves_a_smaller_last_chunk() {
    let attribute = vec![int_attribute("axis", 1), int_attribute("num_outputs", 3)];
    let nodes = vec![node("Split", &["x"], &["a", "b", "c"], attribute)];
    let data: Vec<ConstantLiteral> = (1..=16).map(|lane| lane as ConstantLiteral).collect();
    let x = float_tensor("x", &[2, 8], &data);
    let out = run(nodes, vec![x], &["a", "b", "c"]);
    assert_close!(
        "a",
        out[0].clone(),
        [1.0, 2.0, 3.0, 9.0, 10.0, 11.0],
        vec![2, 3]
    );
    assert_close!(
        "b",
        out[1].clone(),
        [4.0, 5.0, 6.0, 12.0, 13.0, 14.0],
        vec![2, 3]
    );
    assert_close!("c", out[2].clone(), [7.0, 8.0, 15.0, 16.0], vec![2, 2]);
}

#[test]
fn split_negative_axis_counts_from_the_end() {
    let attribute = vec![int_attribute("axis", -1)];
    let nodes = vec![node("Split", &["x"], &["a", "b"], attribute)];
    let x = float_tensor("x", &[2, 4], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    let out = run(nodes, vec![x], &["a", "b"]);
    assert_close!("a", out[0].clone(), [1.0, 2.0, 5.0, 6.0], vec![2, 2]);
    assert_close!("b", out[1].clone(), [3.0, 4.0, 7.0, 8.0], vec![2, 2]);
}

#[test]
fn tile_precomputed_repeats_both_axes() {
    let nodes = vec![node("Tile", &["x", "repeats"], &["y"], Vec::new())];
    let x = float_tensor("x", &[2, 2], &[0.0, 1.0, 2.0, 3.0]);
    let out = run(nodes, vec![x, int_tensor("repeats", &[2, 2])], &["y"]);
    let expected = [
        0.0, 1.0, 0.0, 1.0, 2.0, 3.0, 2.0, 3.0, 0.0, 1.0, 0.0, 1.0, 2.0, 3.0, 2.0, 3.0,
    ];
    assert_close!("tile", out[0].clone(), expected, vec![4, 4]);
}

#[test]
fn tile_repeating_one_axis_leaves_the_other_untouched() {
    let nodes = vec![node("Tile", &["x", "repeats"], &["y"], Vec::new())];
    let x = float_tensor("x", &[2, 2], &[0.0, 1.0, 2.0, 3.0]);
    let out = run(nodes, vec![x, int_tensor("repeats", &[1, 2])], &["y"]);
    let expected = [0.0, 1.0, 0.0, 1.0, 2.0, 3.0, 2.0, 3.0];
    assert_close!("tile", out[0].clone(), expected, vec![2, 4]);
}

#[test]
fn tile_1d_repeats_three_times() {
    let nodes = vec![node("Tile", &["x", "repeats"], &["y"], Vec::new())];
    let x = float_tensor("x", &[3], &[1.0, 2.0, 3.0]);
    let out = run(nodes, vec![x, int_tensor("repeats", &[3])], &["y"]);
    let expected = [1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 1.0, 2.0, 3.0];
    assert_close!("tile", out[0].clone(), expected, vec![9]);
}

fn int_matrix<'a>(name: &'a str, dims: &[i64], data: &[i64]) -> TensorProto<'a> {
    TensorProto {
        dims: dims.to_vec(),
        ..int_tensor(name, data)
    }
}

#[test]
fn gather_elements_axis_1_reads_each_row_at_its_indices() {
    let attribute = vec![int_attribute("axis", 1)];
    let nodes = vec![node("GatherElements", &["x", "idx"], &["y"], attribute)];
    let x = float_tensor("x", &[2, 2], &[1.0, 2.0, 3.0, 4.0]);
    let idx = int_matrix("idx", &[2, 2], &[0, 0, 1, 0]);
    let out = run(nodes, vec![x, idx], &["y"]);
    assert_close!(
        "gather_elements",
        out[0].clone(),
        [1.0, 1.0, 4.0, 3.0],
        vec![2, 2]
    );
}

#[test]
fn gather_elements_axis_0_reads_each_column_at_its_indices() {
    let attribute = vec![int_attribute("axis", 0)];
    let nodes = vec![node("GatherElements", &["x", "idx"], &["y"], attribute)];
    let data: Vec<ConstantLiteral> = (1..=9).map(|lane| lane as ConstantLiteral).collect();
    let idx = int_matrix("idx", &[2, 3], &[1, 2, 0, 2, 0, 0]);
    let out = run(nodes, vec![float_tensor("x", &[3, 3], &data), idx], &["y"]);
    let expected = [4.0, 8.0, 3.0, 7.0, 2.0, 3.0];
    assert_close!("gather_elements", out[0].clone(), expected, vec![2, 3]);
}

#[test]
fn gather_elements_negative_indices_count_from_the_end() {
    let attribute = vec![int_attribute("axis", 0)];
    let nodes = vec![node("GatherElements", &["x", "idx"], &["y"], attribute)];
    let data: Vec<ConstantLiteral> = (1..=9).map(|lane| lane as ConstantLiteral).collect();
    let idx = int_matrix("idx", &[2, 3], &[-1, -2, 0, -2, 0, 0]);
    let out = run(nodes, vec![float_tensor("x", &[3, 3], &data), idx], &["y"]);
    let expected = [7.0, 5.0, 3.0, 4.0, 2.0, 3.0];
    assert_close!("gather_elements", out[0].clone(), expected, vec![2, 3]);
}
