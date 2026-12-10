//! `Split`, `Tile`, `GatherElements`, `Pad` and `DepthToSpace` lowered through
//! [`proxima_onnx::lower::lower_graph`] and evaluated on the CPU backend, on
//! the ONNX node-test values. Each case compares through the shared
//! `assert_close!`, whose control alters the expectation and must fail.

// the harness asserts on a successful lowering and evaluation, so a failure there is the test failure
#![allow(clippy::expect_used)]

use proxima_numeric::{Overflow, Rounding, narrow_to_format};
use proxima_onnx::lower::{Lowered, element_format, lower_graph};
use proxima_onnx::messages::{AttributeProto, GraphProto, NodeProto, TensorProto, ValueInfoProto};
use proxima_onnx::{decode_numeric_tensor, decode_tensor};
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
fn split_into_a_full_part_and_a_zero_size_part_keeps_the_input_whole() {
    let nodes = vec![
        node("Split", &["x", "sizes"], &["a", "b"], Vec::new()),
        node(
            "Concat",
            &["a", "b"],
            &["joined"],
            vec![int_attribute("axis", 0)],
        ),
    ];
    let lanes: Vec<ConstantLiteral> = (1..=8).map(|lane| lane as ConstantLiteral).collect();
    let x = float_tensor("x", &[8], &lanes);
    let sizes = int_tensor("sizes", &[8, 0]);
    let out = run(nodes, vec![x, sizes], &["a", "b", "joined"]);
    assert_close!("a", out[0].clone(), lanes.clone(), vec![8]);
    assert_close!("b", out[1].clone(), Vec::<ConstantLiteral>::new(), vec![0]);
    assert_close!("joined", out[2].clone(), lanes, vec![8]);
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

fn str_attribute<'a>(name: &'a str, value: &'a [u8]) -> AttributeProto<'a> {
    AttributeProto {
        name,
        s: value,
        ..AttributeProto::default()
    }
}

const REFLECT_DATA: [ConstantLiteral; 60] = [
    0.0, 0.0, 0.0, -1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, -1.0, 0.0, 0.0, -1.0, 1.0, 1.0, 1.0, 0.0, -1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 1.0, 0.0, 0.0, 1.0, -1.0, -1.0, 0.0, -1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
];
const REFLECT_EXPECTED: [ConstantLiteral; 126] = [
    -1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, -1.0, -1.0, 0.0, -1.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, -1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 1.0, -1.0, 0.0, -1.0, 1.0, 1.0, 1.0, 0.0, -1.0, 1.0, -1.0, 0.0, -1.0, 0.0, 0.0, -1.0,
    1.0, -1.0, 1.0, 1.0, 1.0, 0.0, -1.0, 1.0, -1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0,
    -1.0, 1.0, -1.0, -1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0,
    1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0,
];
const EDGE_DATA: [ConstantLiteral; 60] = [
    1.0, 0.0, 0.0, 2.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
    0.0, -2.0, 0.0, 0.0, 0.0, 2.0, -1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 1.0,
    1.0, 0.0, 0.0, -1.0, -1.0, -1.0, 1.0, 0.0, 0.0, -1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0,
];
const EDGE_EXPECTED: [ConstantLiteral; 126] = [
    1.0, 1.0, 0.0, 0.0, 2.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 2.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    0.0, 0.0, 0.0, 0.0, -2.0, -2.0, 0.0, 0.0, 0.0, 2.0, 2.0, -2.0, -2.0, 0.0, 0.0, 0.0, 2.0, 2.0,
    -1.0, -1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, -1.0, -1.0, -1.0, -1.0, 1.0, 0.0, 0.0, -1.0,
    -1.0, -1.0, -1.0, 1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
];
const WRAP_DATA: [ConstantLiteral; 60] = [
    0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    -1.0, -1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    -1.0, -1.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, -1.0, -1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0,
    0.0, 0.0, 0.0, 0.0, 0.0,
];
const WRAP_EXPECTED: [ConstantLiteral; 126] = [
    -1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0,
    0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, -1.0, -1.0, 0.0, 0.0, 2.0, -1.0, 0.0, 0.0, 0.0,
    2.0, -1.0, 0.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    1.0, -1.0, -1.0, 0.0, 0.0, 2.0, -1.0, 0.0, 0.0, 0.0, 2.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, -1.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0, -1.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0,
    0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0,
];

// the node tests' shape: [1, 3, 4, 5] padded by one on each side of the two trailing axes
fn pad_mode_case(mode: &[u8], data: &[ConstantLiteral]) -> (Vec<ConstantLiteral>, Vec<u64>) {
    let attribute = vec![str_attribute("mode", mode)];
    let nodes = vec![node("Pad", &["x", "pads"], &["y"], attribute)];
    let pads = int_tensor("pads", &[0, 0, 1, 1, 0, 0, 1, 1]);
    run(
        nodes,
        vec![float_tensor("x", &[1, 3, 4, 5], data), pads],
        &["y"],
    )
    .remove(0)
}

#[test]
fn pad_reflect_mode_matches_the_node_test() {
    let out = pad_mode_case(b"reflect", &REFLECT_DATA);
    assert_close!("reflect", out, REFLECT_EXPECTED, vec![1, 3, 6, 7]);
}

#[test]
fn pad_edge_mode_matches_the_node_test() {
    let out = pad_mode_case(b"edge", &EDGE_DATA);
    assert_close!("edge", out, EDGE_EXPECTED, vec![1, 3, 6, 7]);
}

#[test]
fn pad_wrap_mode_matches_the_node_test() {
    let out = pad_mode_case(b"wrap", &WRAP_DATA);
    assert_close!("wrap", out, WRAP_EXPECTED, vec![1, 3, 6, 7]);
}

#[test]
fn pad_constant_with_axes_pads_only_the_named_axes() {
    let inputs = ["x", "pads", "fill", "axes"];
    let nodes = vec![node("Pad", &inputs, &["y"], Vec::new())];
    let initializer = vec![
        float_tensor("x", &[2, 2], &[1.0, 2.0, 3.0, 4.0]),
        int_tensor("pads", &[1, 2]),
        float_tensor("fill", &[], &[9.0]),
        int_tensor("axes", &[1]),
    ];
    let out = run(nodes, initializer, &["y"]).remove(0);
    let expected = [9.0, 1.0, 2.0, 9.0, 9.0, 9.0, 3.0, 4.0, 9.0, 9.0];
    assert_close!("pad_constant", out, expected, vec![2, 5]);
}

#[test]
fn pad_negative_pads_crop_the_axis() {
    let nodes = vec![node("Pad", &["x", "pads"], &["y"], Vec::new())];
    let x = float_tensor("x", &[5], &[1.0, 2.0, 3.0, 4.0, 5.0]);
    let out = run(nodes, vec![x, int_tensor("pads", &[-1, -2])], &["y"]).remove(0);
    assert_close!("pad_crop", out, [2.0, 3.0], vec![2]);
}

#[test]
fn pad_negative_begin_with_positive_end_crops_then_pads() {
    let nodes = vec![node("Pad", &["x", "pads"], &["y"], Vec::new())];
    let x = float_tensor("x", &[4], &[1.0, 2.0, 3.0, 4.0]);
    let out = run(nodes, vec![x, int_tensor("pads", &[-1, 2])], &["y"]).remove(0);
    assert_close!(
        "pad_crop_then_grow",
        out,
        [2.0, 3.0, 4.0, 0.0, 0.0],
        vec![5]
    );
}

// the node tests' input: [1, 8, 2, 3] channels 0..8, rows of three, strided by nine
const DEPTH_DATA: [ConstantLiteral; 48] = [
    0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 18.0, 19.0, 20.0, 21.0, 22.0,
    23.0, 27.0, 28.0, 29.0, 30.0, 31.0, 32.0, 36.0, 37.0, 38.0, 39.0, 40.0, 41.0, 45.0, 46.0, 47.0,
    48.0, 49.0, 50.0, 54.0, 55.0, 56.0, 57.0, 58.0, 59.0, 63.0, 64.0, 65.0, 66.0, 67.0, 68.0,
];

const DEPTH_DCR_EXPECTED: [ConstantLiteral; 48] = [
    0.0, 18.0, 1.0, 19.0, 2.0, 20.0, 36.0, 54.0, 37.0, 55.0, 38.0, 56.0, 3.0, 21.0, 4.0, 22.0, 5.0,
    23.0, 39.0, 57.0, 40.0, 58.0, 41.0, 59.0, 9.0, 27.0, 10.0, 28.0, 11.0, 29.0, 45.0, 63.0, 46.0,
    64.0, 47.0, 65.0, 12.0, 30.0, 13.0, 31.0, 14.0, 32.0, 48.0, 66.0, 49.0, 67.0, 50.0, 68.0,
];

const DEPTH_CRD_EXPECTED: [ConstantLiteral; 48] = [
    0.0, 9.0, 1.0, 10.0, 2.0, 11.0, 18.0, 27.0, 19.0, 28.0, 20.0, 29.0, 3.0, 12.0, 4.0, 13.0, 5.0,
    14.0, 21.0, 30.0, 22.0, 31.0, 23.0, 32.0, 36.0, 45.0, 37.0, 46.0, 38.0, 47.0, 54.0, 63.0, 55.0,
    64.0, 56.0, 65.0, 39.0, 48.0, 40.0, 49.0, 41.0, 50.0, 57.0, 66.0, 58.0, 67.0, 59.0, 68.0,
];

fn depth_case(mode: &[u8]) -> (Vec<ConstantLiteral>, Vec<u64>) {
    let attribute = vec![int_attribute("blocksize", 2), str_attribute("mode", mode)];
    let nodes = vec![node("DepthToSpace", &["x"], &["y"], attribute)];
    let x = float_tensor("x", &[1, 8, 2, 3], &DEPTH_DATA);
    run(nodes, vec![x], &["y"]).remove(0)
}

#[test]
fn depth_to_space_dcr_matches_the_node_test() {
    let out = depth_case(b"DCR");
    assert_close!("dcr", out, DEPTH_DCR_EXPECTED, vec![1, 2, 4, 6]);
}

#[test]
fn depth_to_space_crd_matches_the_node_test() {
    let out = depth_case(b"CRD");
    assert_close!("crd", out, DEPTH_CRD_EXPECTED, vec![1, 2, 4, 6]);
}

// the node test's own example: [1, 1, 4, 6] in, [1, 4, 2, 3] out
const SPACE_EXAMPLE: [ConstantLiteral; 24] = [
    0.0, 6.0, 1.0, 7.0, 2.0, 8.0, 12.0, 18.0, 13.0, 19.0, 14.0, 20.0, 3.0, 9.0, 4.0, 10.0, 5.0,
    11.0, 15.0, 21.0, 16.0, 22.0, 17.0, 23.0,
];

const SPACE_EXAMPLE_EXPECTED: [ConstantLiteral; 24] = [
    0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0,
    17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0,
];

fn space_case(dims: &[i64], data: &[ConstantLiteral]) -> (Vec<ConstantLiteral>, Vec<u64>) {
    let nodes = vec![node(
        "SpaceToDepth",
        &["x"],
        &["y"],
        vec![int_attribute("blocksize", 2)],
    )];
    run(nodes, vec![float_tensor("x", dims, data)], &["y"]).remove(0)
}

#[test]
fn space_to_depth_matches_the_node_test_example() {
    let out = space_case(&[1, 1, 4, 6], &SPACE_EXAMPLE);
    assert_close!("example", out, SPACE_EXAMPLE_EXPECTED, vec![1, 4, 2, 3]);
}

#[test]
fn space_to_depth_inverts_depth_to_space_dcr_over_several_channels() {
    let out = space_case(&[1, 2, 4, 6], &DEPTH_DCR_EXPECTED);
    assert_close!("inverse", out, DEPTH_DATA, vec![1, 8, 2, 3]);
}

// the node tests' input: a 4 x 4 matrix counting 0..16 row by row
const SEQUENCE_DATA: [ConstantLiteral; 16] = [
    0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0,
];

fn reverse_case(axes: (i64, i64), lens: &[i64]) -> (Vec<ConstantLiteral>, Vec<u64>) {
    let attribute = vec![
        int_attribute("time_axis", axes.0),
        int_attribute("batch_axis", axes.1),
    ];
    let nodes = vec![node("ReverseSequence", &["x", "lens"], &["y"], attribute)];
    let x = float_tensor("x", &[4, 4], &SEQUENCE_DATA);
    run(nodes, vec![x, int_tensor("lens", lens)], &["y"]).remove(0)
}

#[test]
fn reverse_sequence_batch_major_mirrors_each_rows_prefix() {
    let out = reverse_case((1, 0), &[1, 2, 3, 4]);
    let expected = [
        0.0, 1.0, 2.0, 3.0, 5.0, 4.0, 6.0, 7.0, 10.0, 9.0, 8.0, 11.0, 15.0, 14.0, 13.0, 12.0,
    ];
    assert_close!("batch", out, expected, vec![4, 4]);
}

#[test]
fn reverse_sequence_time_major_mirrors_each_columns_prefix() {
    let out = reverse_case((0, 1), &[4, 3, 2, 1]);
    let expected = [
        12.0, 9.0, 6.0, 3.0, 8.0, 5.0, 2.0, 7.0, 4.0, 1.0, 10.0, 11.0, 0.0, 13.0, 14.0, 15.0,
    ];
    assert_close!("time", out, expected, vec![4, 4]);
}

fn int_tensor_shaped<'a>(name: &'a str, dims: &[i64], data: &[i64]) -> TensorProto<'a> {
    TensorProto {
        dims: dims.to_vec(),
        data_type: 7,
        int64_data: data.to_vec(),
        name,
        ..TensorProto::default()
    }
}

fn gather_nd_case(
    (data_dims, data): (&[i64], &[ConstantLiteral]),
    (index_dims, indices): (&[i64], &[i64]),
    batch_dims: i64,
) -> (Vec<ConstantLiteral>, Vec<u64>) {
    let attribute = vec![int_attribute("batch_dims", batch_dims)];
    let nodes = vec![node("GatherND", &["x", "indices"], &["y"], attribute)];
    let initializers = vec![
        float_tensor("x", data_dims, data),
        int_tensor_shaped("indices", index_dims, indices),
    ];
    run(nodes, initializers, &["y"]).remove(0)
}

#[test]
fn gather_nd_full_tuples_pick_single_elements() {
    let data = (&[2, 2][..], &[0.0, 1.0, 2.0, 3.0][..]);
    let out = gather_nd_case(data, (&[2, 2], &[0, 0, 1, 1]), 0);
    assert_close!("elements", out, [0.0, 3.0], vec![2]);
}

#[test]
fn gather_nd_short_tuples_pick_whole_rows() {
    let data = (&[2, 2][..], &[0.0, 1.0, 2.0, 3.0][..]);
    let out = gather_nd_case(data, (&[2, 1], &[1, 0]), 0);
    assert_close!("rows", out, [2.0, 3.0, 0.0, 1.0], vec![2, 2]);
}

#[test]
fn gather_nd_batch_dims_one_shares_the_leading_axis() {
    let data = (
        &[2, 2, 2][..],
        &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0][..],
    );
    let out = gather_nd_case(data, (&[2, 1], &[1, 0]), 1);
    assert_close!("batched", out, [2.0, 3.0, 4.0, 5.0], vec![2, 2]);
}

#[test]
fn gather_nd_negative_index_wraps_by_the_axis_extent() {
    let data = (&[2, 2][..], &[0.0, 1.0, 2.0, 3.0][..]);
    let out = gather_nd_case(data, (&[1, 1], &[-1]), 0);
    assert_close!("negative", out, [2.0, 3.0], vec![1, 2]);
}

fn ints_attribute<'a>(name: &'a str, values: &'a [i64]) -> AttributeProto<'a> {
    AttributeProto {
        name,
        ints: values.to_vec(),
        ..AttributeProto::default()
    }
}

// the node tests' numpy slices: per axis (source start, destination start, copied length), zeros elsewhere
fn windowed(
    (input, output): ([u64; 3], [u64; 3]),
    window: [(u64, u64, u64); 3],
) -> Vec<ConstantLiteral> {
    let source = |at: [u64; 3]| {
        let inside = |axis: usize| {
            let (from, to, length) = window[axis];
            (to..to + length)
                .contains(&at[axis])
                .then(|| at[axis] - to + from)
        };
        let picked: Option<Vec<u64>> = (0..3).map(inside).collect();
        picked.map(|index| (index[0] * input[1] + index[1]) * input[2] + index[2])
    };
    let cells = (0..output[0]).flat_map(|row| {
        (0..output[1]).flat_map(move |column| (0..output[2]).map(move |depth| [row, column, depth]))
    });
    cells
        .map(|at| source(at).map_or(0.0, |flat| flat as ConstantLiteral))
        .collect()
}

fn centre_case(
    dims: [i64; 3],
    target: &[i64],
    axes: Option<&[i64]>,
) -> (Vec<ConstantLiteral>, Vec<u64>) {
    let attribute = axes.map(|named| ints_attribute("axes", named));
    let nodes = vec![node(
        "CenterCropPad",
        &["x", "shape"],
        &["y"],
        attribute.into_iter().collect(),
    )];
    let count: i64 = dims.iter().product();
    let data: Vec<ConstantLiteral> = (0..count).map(|at| at as ConstantLiteral).collect();
    let x = float_tensor("x", &dims, &data);
    run(nodes, vec![x, int_tensor("shape", target)], &["y"]).remove(0)
}

#[test]
fn center_crop_pad_crop_takes_the_centre_with_the_odd_element_at_the_tail() {
    let out = centre_case([20, 10, 3], &[10, 7, 3], None);
    let expected = windowed(
        ([20, 10, 3], [10, 7, 3]),
        [(5, 0, 10), (1, 0, 7), (0, 0, 3)],
    );
    assert_close!("crop", out, expected, vec![10, 7, 3]);
}

#[test]
fn center_crop_pad_pad_centres_the_input_in_zeros() {
    let out = centre_case([10, 7, 3], &[20, 10, 3], None);
    let expected = windowed(
        ([10, 7, 3], [20, 10, 3]),
        [(0, 5, 10), (0, 1, 7), (0, 0, 3)],
    );
    assert_close!("pad", out, expected, vec![20, 10, 3]);
}

#[test]
fn center_crop_pad_crop_and_pad_does_each_axis_its_own_way() {
    let out = centre_case([20, 8, 3], &[10, 10, 3], None);
    let expected = windowed(
        ([20, 8, 3], [10, 10, 3]),
        [(5, 0, 10), (0, 1, 8), (0, 0, 3)],
    );
    assert_close!("both", out, expected, vec![10, 10, 3]);
}

#[test]
fn center_crop_pad_axes_hwc_leaves_the_channel_axis_alone() {
    let out = centre_case([20, 8, 3], &[10, 9], Some(&[0, 1]));
    let expected = windowed(([20, 8, 3], [10, 9, 3]), [(5, 0, 10), (0, 0, 8), (0, 0, 3)]);
    assert_close!("hwc", out, expected, vec![10, 9, 3]);
}

#[test]
fn center_crop_pad_axes_chw_names_the_trailing_axes() {
    let out = centre_case([3, 20, 8], &[10, 9], Some(&[1, 2]));
    let expected = windowed(([3, 20, 8], [3, 10, 9]), [(0, 0, 3), (5, 0, 10), (0, 0, 8)]);
    assert_close!("chw", out, expected, vec![3, 10, 9]);
}

#[test]
fn center_crop_pad_negative_axes_count_from_the_end() {
    let out = centre_case([20, 8, 3], &[10, 9], Some(&[-3, -2]));
    let expected = windowed(([20, 8, 3], [10, 9, 3]), [(5, 0, 10), (0, 0, 8), (0, 0, 3)]);
    assert_close!("negative", out, expected, vec![10, 9, 3]);
}

const CAST_LIKE_DATA: [ConstantLiteral; 6] = [0.479, 0.480, 0.500, 0.819, 0.470, 0.816];

fn cast_like_graph(like_type: i32) -> (Vec<NodeProto<'static>>, Vec<TensorProto<'static>>) {
    let nodes = vec![node("CastLike", &["x", "like"], &["y"], Vec::new())];
    let like = match like_type {
        1 => float_tensor("like", &[1], &[0.0]),
        _ => TensorProto {
            data_type: like_type,
            int32_data: vec![0],
            ..float_tensor("like", &[1], &[])
        },
    };
    (
        nodes,
        vec![float_tensor("x", &[2, 3], &CAST_LIKE_DATA), like],
    )
}

#[test]
fn cast_like_float_target_keeps_the_values_of_the_input() {
    let (nodes, initializers) = cast_like_graph(1);
    let out = run(nodes, initializers, &["y"]).remove(0);
    assert_close!("cast_like", out, CAST_LIKE_DATA, vec![2, 3]);
}

fn cast_back_to_word(
    mut nodes: Vec<NodeProto<'static>>,
    from: &'static str,
) -> Vec<NodeProto<'static>> {
    nodes.push(node("Cast", &[from], &["z"], vec![int_attribute("to", 1)]));
    nodes
}

fn rounded_through(data_type: i32, values: &[ConstantLiteral]) -> Vec<ConstantLiteral> {
    let format = element_format(data_type).expect("the element type maps");
    values
        .iter()
        .map(|&value| {
            narrow_to_format(value, &format, Rounding::NearestTiesEven, Overflow::Format)
                .expect("the format narrows")
        })
        .collect()
}

#[test]
fn cast_like_to_a_narrower_float_rounds_each_value_to_that_format() {
    let (nodes, initializers) = cast_like_graph(10);
    let out = run(cast_back_to_word(nodes, "y"), initializers, &["z"]).remove(0);
    let expected = rounded_through(10, &CAST_LIKE_DATA);
    assert_ne!(
        out.0,
        CAST_LIKE_DATA.to_vec(),
        "rounding must change the values"
    );
    assert_close!("cast_like_narrow", out, expected, vec![2, 3]);
}

#[test]
fn cast_like_reads_the_element_type_of_a_like_that_is_another_cast_like() {
    let mut nodes = vec![node("CastLike", &["x", "like"], &["narrow"], Vec::new())];
    nodes.push(node("CastLike", &["x", "narrow"], &["y"], Vec::new()));
    let (_, initializers) = cast_like_graph(10);
    let out = run(cast_back_to_word(nodes, "y"), initializers, &["z"]).remove(0);
    let expected = rounded_through(10, &CAST_LIKE_DATA);
    assert_close!("cast_like_chain", out, expected, vec![2, 3]);
}

#[test]
fn cast_to_a_narrower_float_rounds_each_value_to_that_format() {
    let nodes = vec![node("Cast", &["x"], &["y"], vec![int_attribute("to", 10)])];
    let initializers = vec![float_tensor("x", &[2, 3], &CAST_LIKE_DATA)];
    let out = run(cast_back_to_word(nodes, "y"), initializers, &["z"]).remove(0);
    let expected = rounded_through(10, &CAST_LIKE_DATA);
    assert_ne!(
        out.0,
        CAST_LIKE_DATA.to_vec(),
        "rounding must change the values"
    );
    assert_close!("cast_narrow", out, expected, vec![2, 3]);
}

#[test]
fn cast_float_to_integer_truncates_toward_zero() {
    let data = [-1.7, 2.9, 0.5, -0.5, 3.0, -4.2];
    let nodes = vec![node("Cast", &["x"], &["y"], vec![int_attribute("to", 6)])];
    let initializers = vec![float_tensor("x", &[2, 3], &data)];
    let out = run(cast_back_to_word(nodes, "y"), initializers, &["z"]).remove(0);
    assert_ne!(out.0, vec![-2.0, 3.0, 1.0, -1.0, 3.0, -4.0]);
    assert_close!(
        "cast_trunc",
        out,
        [-1.0, 2.0, 0.0, 0.0, 3.0, -4.0],
        vec![2, 3]
    );
}

#[test]
fn cast_to_int4_stores_the_truncated_value_through_the_layout_row() {
    let data = [-8.9, 7.9, 3.5, -0.5, 1.0, 2.2];
    let nodes = vec![node("Cast", &["x"], &["y"], vec![int_attribute("to", 22)])];
    let initializers = vec![float_tensor("x", &[2, 3], &data)];
    let out = run(cast_back_to_word(nodes, "y"), initializers, &["z"]).remove(0);
    assert_ne!(out.0, vec![-9.0, 8.0, 4.0, -1.0, 1.0, 2.0]);
    assert_close!(
        "cast_int4",
        out,
        [-8.0, 7.0, 3.0, 0.0, 1.0, 2.0],
        vec![2, 3]
    );
}

#[test]
fn cast_to_int4_of_a_value_past_its_range_is_refused_naming_the_node() {
    let data = [0.0, 1.0, 2.0, 3.0, 4.0, 8.0];
    let nodes = vec![node("Cast", &["x"], &["y"], vec![int_attribute("to", 22)])];
    let initializers = vec![float_tensor("x", &[2, 3], &data)];
    let graph = graph_of(cast_back_to_word(nodes, "y"), initializers, &["z"]);
    let lowered = lower_graph(&graph).expect("the cast lowers");
    let named = named_initializers(&lowered.initializers);
    let ids: Vec<_> = lowered.graph_outputs.iter().map(|out| out.1).collect();
    let refused = evaluate_named(&lowered.program, &[], &named, &ids)
        .expect_err("8 is past the int4 range and must not store")
        .to_string();
    assert!(refused.contains("does not represent"), "{refused}");
    assert!(!refused.contains("SIMD kernels"), "control: {refused}");
}

#[test]
fn cast_like_with_an_unknown_like_names_the_operand() {
    let nodes = vec![node("CastLike", &["x", "missing"], &["y"], Vec::new())];
    let graph = graph_of(
        nodes,
        vec![float_tensor("x", &[2, 3], &CAST_LIKE_DATA)],
        &["y"],
    );
    let message = lower_graph(&graph)
        .expect_err("an operand that exists nowhere must not lower")
        .to_string();
    assert!(message.contains("missing"), "{message}");
}

macro_rules! node_values {
    ($name:literal, $file:literal) => {{
        let bytes: &[u8] =
            include_bytes!(concat!("fixtures/node_tensors/", $name, ".", $file, ".pb"));
        let tensor = decode_tensor(bytes).expect("fixture is a TensorProto");
        let values = decode_numeric_tensor(&tensor).expect("fixture decodes");
        (tensor.dims.clone(), values)
    }};
}

fn integers(values: &[ConstantLiteral]) -> Vec<i64> {
    values.iter().map(|&value| value as i64).collect()
}

fn slice_graph(
    data: TensorProto<'static>,
    (starts, ends, axes, steps): (&[i64], &[i64], &[i64], &[i64]),
) -> (Vec<ConstantLiteral>, Vec<u64>) {
    let names = ["x", "starts", "ends", "axes", "steps"];
    let nodes = vec![node("Slice", &names, &["y"], Vec::new())];
    let initializer = vec![
        data,
        int_tensor("starts", starts),
        int_tensor("ends", ends),
        int_tensor("axes", axes),
        int_tensor("steps", steps),
    ];
    run(nodes, initializer, &["y"]).remove(0)
}

#[test]
fn slice_with_negative_steps_matches_the_node_suite_output() {
    let (dims, data) = node_values!("test_slice_neg_steps", "input_0");
    let starts = node_values!("test_slice_neg_steps", "input_1").1;
    let ends = node_values!("test_slice_neg_steps", "input_2").1;
    let axes = node_values!("test_slice_neg_steps", "input_3").1;
    let steps = node_values!("test_slice_neg_steps", "input_4").1;
    let expected = node_values!("test_slice_neg_steps", "output_0");
    let bounds = (
        integers(&starts),
        integers(&ends),
        integers(&axes),
        integers(&steps),
    );
    let out = slice_graph(
        float_tensor("x", &dims, &data),
        (&bounds.0, &bounds.1, &bounds.2, &bounds.3),
    );
    let shape: Vec<u64> = expected.0.iter().map(|&dim| dim as u64).collect();
    assert_close!("slice neg steps", out, expected.1, shape);
}

#[test]
fn slice_with_step_two_reads_every_other_lane() {
    let lanes: Vec<ConstantLiteral> = (0..8).map(|lane| lane as ConstantLiteral).collect();
    let out = slice_graph(float_tensor("x", &[8], &lanes), (&[1], &[8], &[0], &[2]));
    assert_close!("slice step 2", out, [1.0, 3.0, 5.0, 7.0], vec![4]);
}

#[test]
fn slice_with_negative_step_from_the_last_lane_reverses_every_other_lane() {
    let lanes: Vec<ConstantLiteral> = (0..8).map(|lane| lane as ConstantLiteral).collect();
    let out = slice_graph(float_tensor("x", &[8], &lanes), (&[7], &[-9], &[0], &[-2]));
    assert_close!("slice step -2", out, [7.0, 5.0, 3.0, 1.0], vec![4]);
}

#[test]
fn slice_with_a_zero_step_is_a_named_refusal() {
    let lanes: Vec<ConstantLiteral> = (0..8).map(|lane| lane as ConstantLiteral).collect();
    let nodes = vec![node(
        "Slice",
        &["x", "starts", "ends", "axes", "steps"],
        &["y"],
        Vec::new(),
    )];
    let initializer = vec![
        float_tensor("x", &[8], &lanes),
        int_tensor("starts", &[0]),
        int_tensor("ends", &[8]),
        int_tensor("axes", &[0]),
        int_tensor("steps", &[0]),
    ];
    let message = lower_graph(&graph_of(nodes, initializer, &["y"]))
        .expect_err("a zero step must not lower")
        .to_string();
    assert!(message.contains("step must not be 0"), "{message}");
}
