//! `TensorScatter` lowered as a `ScatterElements` over computed indices and
//! evaluated on the CPU backend, on the ONNX node-test tensors:
//! `test_tensorscatter` (`write_indices` `[1, 2]`, linear), `test_tensorscatter_3d`
//! (`write_indices` `[1, 2, 0]`, rank 3, mode left at its default) and
//! `test_tensorscatter_circular` (`write_indices` `[1, 3]`, a two-row update that
//! wraps past the end of a four-row cache). Each check goes through the shared
//! `assert_close!`, whose control alters the expectation and must fail.

// the harness asserts on a successful lowering and evaluation, so a failure there is the test failure
#![allow(clippy::expect_used)]

use proxima_onnx::lower::lower_graph;
use proxima_onnx::messages::{
    AttributeProto, Dimension, DimensionValue, GraphProto, NodeProto, TensorShapeProto, TypeProto,
    TypeProtoTensor, TypeValue, ValueInfoProto,
};
use proxima_onnx::{decode_numeric_tensor, decode_tensor};
use proxima_tensor::cpu::evaluate_named;
use proxima_tensor::op::ConstantLiteral;

#[macro_use]
#[path = "support/compare.rs"]
mod compare;

type Fixture = (Vec<i64>, Vec<ConstantLiteral>);

const FLOAT_ELEMENT: i32 = 1;
const INT64_ELEMENT: i32 = 7;

macro_rules! node_values {
    ($name:literal, $file:literal) => {{
        let bytes: &[u8] =
            include_bytes!(concat!("fixtures/node_tensors/", $name, ".", $file, ".pb"));
        let tensor = decode_tensor(bytes).expect("fixture is a TensorProto");
        let values = decode_numeric_tensor(&tensor).expect("fixture decodes");
        (tensor.dims.clone(), values)
    }};
}

fn live<'a>(name: &'a str, fixture: &Fixture, element: i32) -> ValueInfoProto<'a> {
    ValueInfoProto {
        name,
        r#type: Some(TypeProto {
            value: Some(TypeValue::Tensor(TypeProtoTensor {
                elem_type: element,
                shape: Some(TensorShapeProto {
                    dim: fixture
                        .0
                        .iter()
                        .map(|&extent| Dimension {
                            value: Some(DimensionValue::Value(extent)),
                            ..Dimension::default()
                        })
                        .collect(),
                }),
            })),
            ..TypeProto::default()
        }),
        ..ValueInfoProto::default()
    }
}

fn mode(value: &'static [u8]) -> AttributeProto<'static> {
    AttributeProto {
        name: "mode",
        s: value,
        ..AttributeProto::default()
    }
}

fn run(
    inputs: (&Fixture, &Fixture, &Fixture),
    attribute: Vec<AttributeProto<'static>>,
) -> Vec<ConstantLiteral> {
    let (cache, update, write) = inputs;
    let node = NodeProto {
        input: vec!["past_cache", "update", "write_indices"],
        output: vec!["present_cache"],
        op_type: "TensorScatter",
        name: "tensor_scatter",
        attribute,
        ..NodeProto::default()
    };
    let graph = GraphProto {
        node: vec![node],
        name: "tensor_scatter_graph",
        input: vec![
            live("past_cache", cache, FLOAT_ELEMENT),
            live("update", update, FLOAT_ELEMENT),
            live("write_indices", write, INT64_ELEMENT),
        ],
        output: vec![ValueInfoProto {
            name: "present_cache",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    };
    let lowered = lower_graph(&graph).expect("the node lowers");
    let named: Vec<(&str, &[ConstantLiteral])> = lowered
        .initializers
        .iter()
        .map(|(name, data)| (name.as_str(), data.as_slice()))
        .chain([
            ("past_cache", cache.1.as_slice()),
            ("update", update.1.as_slice()),
            ("write_indices", write.1.as_slice()),
        ])
        .collect();
    let id = lowered.graph_outputs[0].1;
    let evaluated = evaluate_named(&lowered.program, &[], &named, &[id])
        .expect("the lowered program evaluates on the cpu backend");
    let (buffer, _) = evaluated.get_typed(id).expect("the output is present");
    buffer.to_words().expect("the output holds numeric words")
}

#[test]
fn a_one_row_update_lands_at_each_batch_rows_write_index() {
    let cache = node_values!("test_tensorscatter", "input_0");
    let update = node_values!("test_tensorscatter", "input_1");
    let write = node_values!("test_tensorscatter", "input_2");
    let out = run((&cache, &update, &write), vec![mode(b"linear")]);
    let expected = node_values!("test_tensorscatter", "output_0");
    assert_close!("present_cache", out, expected.1);
}

#[test]
fn a_rank_three_cache_scatters_along_the_default_axis() {
    let cache = node_values!("test_tensorscatter_3d", "input_0");
    let update = node_values!("test_tensorscatter_3d", "input_1");
    let write = node_values!("test_tensorscatter_3d", "input_2");
    let out = run((&cache, &update, &write), Vec::new());
    let expected = node_values!("test_tensorscatter_3d", "output_0");
    assert_close!("present_cache", out, expected.1);
}

#[test]
fn circular_mode_wraps_positions_past_the_cache_length() {
    let cache = node_values!("test_tensorscatter_circular", "input_0");
    let update = node_values!("test_tensorscatter_circular", "input_1");
    let write = node_values!("test_tensorscatter_circular", "input_2");
    let out = run((&cache, &update, &write), vec![mode(b"circular")]);
    let expected = node_values!("test_tensorscatter_circular", "output_0");
    assert_close!("present_cache", out, expected.1);
}
