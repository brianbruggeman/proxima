//! `TopK` lowered through its pairwise-rank body and evaluated on the CPU
//! backend, on the ONNX node-test tensors: `test_top_k` (float, largest) and
//! `test_top_k_same_values_2d` (int64, every row a tie). Each check goes
//! through the shared `assert_close!`, whose control alters the expectation
//! and must fail.

// the harness asserts on a successful lowering and evaluation, so a failure there is the test failure
#![allow(clippy::expect_used)]

use proxima_onnx::lower::lower_graph;
use proxima_onnx::messages::{
    AttributeProto, Dimension, DimensionValue, GraphProto, NodeProto, TensorProto,
    TensorShapeProto, TypeProto, TypeProtoTensor, TypeValue, ValueInfoProto,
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

fn tensor<'a>(name: &'a str, fixture: &Fixture, element: i32) -> TensorProto<'a> {
    TensorProto {
        dims: fixture.0.clone(),
        data_type: element,
        name,
        int64_data: fixture.1.iter().map(|&value| value as i64).collect(),
        ..TensorProto::default()
    }
}

fn run(
    input: (&Fixture, i32),
    count: &Fixture,
    attribute: Vec<AttributeProto<'static>>,
) -> Vec<Vec<ConstantLiteral>> {
    let node = NodeProto {
        input: vec!["x", "k"],
        output: vec!["values", "indices"],
        op_type: "TopK",
        name: "top_k",
        attribute,
        ..NodeProto::default()
    };
    let output = |name| ValueInfoProto {
        name,
        ..ValueInfoProto::default()
    };
    let live = ValueInfoProto {
        name: "x",
        r#type: Some(TypeProto {
            value: Some(TypeValue::Tensor(TypeProtoTensor {
                elem_type: input.1,
                shape: Some(TensorShapeProto {
                    dim: input
                        .0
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
    };
    let graph = GraphProto {
        node: vec![node],
        name: "top_k_graph",
        initializer: vec![tensor("k", count, INT64_ELEMENT)],
        input: vec![live],
        output: vec![output("values"), output("indices")],
        ..GraphProto::default()
    };
    let lowered = lower_graph(&graph).expect("the node lowers");
    let named: Vec<(&str, &[ConstantLiteral])> = lowered
        .initializers
        .iter()
        .map(|(name, data)| (name.as_str(), data.as_slice()))
        .chain([("x", input.0.1.as_slice())])
        .collect();
    let ids = [lowered.graph_outputs[0].1, lowered.graph_outputs[1].1];
    let evaluated = evaluate_named(&lowered.program, &[], &named, &ids)
        .expect("the lowered program evaluates on the cpu backend");
    ids.iter()
        .map(|output_id| {
            let (buffer, _) = evaluated
                .get_typed(*output_id)
                .expect("the output is present");
            buffer.to_words().expect("the output holds numeric words")
        })
        .collect()
}

fn axis(value: i64) -> AttributeProto<'static> {
    AttributeProto {
        name: "axis",
        i: value,
        ..AttributeProto::default()
    }
}

#[test]
fn largest_three_of_each_row_match_the_node_suite_outputs() {
    let input = node_values!("test_top_k", "input_0");
    let count = node_values!("test_top_k", "input_1");
    let mut out = run((&input, FLOAT_ELEMENT), &count, vec![axis(1)]);
    let indices = out.remove(1);
    let values = out.remove(0);
    assert_close!("values", values, node_values!("test_top_k", "output_0").1);
    assert_close!("indices", indices, node_values!("test_top_k", "output_1").1);
}

#[test]
fn equal_values_rank_by_lower_index_first() {
    let input = node_values!("test_top_k_same_values_2d", "input_0");
    let count = node_values!("test_top_k_same_values_2d", "input_1");
    let mut out = run((&input, INT64_ELEMENT), &count, vec![axis(1)]);
    let indices = out.remove(1);
    let values = out.remove(0);
    assert_close!(
        "values",
        values,
        node_values!("test_top_k_same_values_2d", "output_0").1
    );
    assert_close!(
        "indices",
        indices,
        node_values!("test_top_k_same_values_2d", "output_1").1
    );
}
