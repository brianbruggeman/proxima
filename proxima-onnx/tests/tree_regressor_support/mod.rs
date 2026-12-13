//! Graph builders shared by the `TreeEnsembleRegressor` test binaries: the legacy attribute layout
//! of `op_tree_ensemble_helper.py`, one-node graphs, and evaluation on the CPU reference.

// the lowering and evaluation harness fails the test itself, and each test binary uses a subset
#![allow(clippy::expect_used, dead_code)]

use proxima_onnx::lower::{Lowered, lower_graph};
use proxima_onnx::messages::{
    AttributeProto, Dimension, DimensionValue, GraphProto, NodeProto, TensorProto,
    TensorShapeProto, TypeProto, TypeProtoTensor, TypeValue, ValueInfoProto,
};
use proxima_tensor::cpu::evaluate_named;
use proxima_tensor::op::ConstantLiteral;

pub const FLOAT_ELEMENT: i32 = 1;
pub const INT32_ELEMENT: i32 = 6;
pub const INT64_ELEMENT: i32 = 7;
// the wide element id that `_as_tensor` fallbacks must refuse
const WIDE_ELEMENT: i32 = 11;
pub const LEAF: &[u8] = b"LEAF";
pub const NAN: ConstantLiteral = ConstantLiteral::NAN;
pub const R1_ROWS: [ConstantLiteral; 6] = [0.5, 3.0, 9.0, 2.0, 1.0, 9.0];
static WIDE_BYTES: [u8; 48] = [0; 48];

pub type Attributes = Vec<AttributeProto<'static>>;

pub fn value_info<'a>(name: &'a str, element: i32, dims: &[i64]) -> ValueInfoProto<'a> {
    let dim = dims
        .iter()
        .map(|extent| Dimension {
            value: Some(DimensionValue::Value(*extent)),
            denotation: "",
        })
        .collect();
    ValueInfoProto {
        name,
        r#type: Some(TypeProto {
            value: Some(TypeValue::Tensor(TypeProtoTensor {
                elem_type: element,
                shape: Some(TensorShapeProto { dim }),
            })),
            ..TypeProto::default()
        }),
        ..ValueInfoProto::default()
    }
}

pub fn ints(name: &'static str, values: &[i64]) -> AttributeProto<'static> {
    AttributeProto {
        name,
        ints: values.to_vec(),
        ..AttributeProto::default()
    }
}

pub fn floats(name: &'static str, values: &[ConstantLiteral]) -> AttributeProto<'static> {
    AttributeProto {
        name,
        floats: values.to_vec(),
        ..AttributeProto::default()
    }
}

pub fn names(name: &'static str, values: &[&'static [u8]]) -> AttributeProto<'static> {
    AttributeProto {
        name,
        strings: values.to_vec(),
        ..AttributeProto::default()
    }
}

pub fn text(name: &'static str, value: &'static [u8]) -> AttributeProto<'static> {
    AttributeProto {
        name,
        s: value,
        ..AttributeProto::default()
    }
}

fn count(name: &'static str, value: i64) -> AttributeProto<'static> {
    AttributeProto {
        name,
        i: value,
        ..AttributeProto::default()
    }
}

pub fn float_tensor(name: &'static str, values: &[ConstantLiteral]) -> AttributeProto<'static> {
    AttributeProto {
        name,
        t: Some(TensorProto {
            dims: vec![values.len() as i64],
            data_type: FLOAT_ELEMENT,
            float_data: values.to_vec(),
            ..TensorProto::default()
        }),
        ..AttributeProto::default()
    }
}

pub fn wide_tensor(name: &'static str, entries: i64) -> AttributeProto<'static> {
    AttributeProto {
        name,
        t: Some(TensorProto {
            dims: vec![entries],
            data_type: WIDE_ELEMENT,
            raw_data: Some(&WIDE_BYTES[..]),
            ..TensorProto::default()
        }),
        ..AttributeProto::default()
    }
}

pub fn without(attribute: &mut Attributes, prefix: &str) {
    attribute.retain(|held| !held.name.starts_with(prefix));
}

// tree 7 listed before tree 3: array order is 7, 3 and sorted order is 3, 7
pub fn layout() -> Attributes {
    vec![
        ints("nodes_treeids", &[7, 7, 7, 3, 3, 3]),
        ints("nodes_nodeids", &[0, 1, 2, 0, 1, 2]),
        ints("nodes_featureids", &[0, 0, 0, 1, 0, 0]),
        names(
            "nodes_modes",
            &[b"BRANCH_LEQ", LEAF, LEAF, b"BRANCH_LT", LEAF, LEAF],
        ),
        floats("nodes_values", &[1.0, 0.0, 0.0, 2.0, 0.0, 0.0]),
        ints("nodes_truenodeids", &[1, 0, 0, 1, 0, 0]),
        ints("nodes_falsenodeids", &[2, 0, 0, 2, 0, 0]),
    ]
}

pub fn entries(
    trees: &[i64],
    nodes: &[i64],
    ids: &[i64],
    weights: &[ConstantLiteral],
) -> Attributes {
    vec![
        ints("target_treeids", trees),
        ints("target_nodeids", nodes),
        ints("target_ids", ids),
        floats("target_weights", weights),
    ]
}

// leaf (7,2) carries two target entries
pub fn two_target_entries() -> Attributes {
    entries(
        &[7, 7, 7, 3, 3],
        &[1, 2, 2, 1, 2],
        &[0, 0, 1, 1, 0],
        &[1.5, 2.0, 0.25, 4.0, -0.5],
    )
}

pub fn regressor(aggregate: &'static [u8], targets: i64, parts: &[Attributes]) -> Attributes {
    let mut attribute = vec![
        text("aggregate_function", aggregate),
        count("n_targets", targets),
    ];
    attribute.extend(parts.iter().flatten().cloned());
    attribute
}

pub fn r1(aggregate: &'static [u8], bases: &[ConstantLiteral]) -> Attributes {
    let parts = [
        layout(),
        two_target_entries(),
        vec![floats("base_values", bases)],
    ];
    regressor(aggregate, 2, &parts)
}

// three single-leaf trees listed 9, 5, 2 with weights 1, 1, 2^24
pub fn leaf_trees(aggregate: &'static [u8]) -> Attributes {
    let nodes = vec![
        ints("nodes_treeids", &[9, 5, 2]),
        ints("nodes_nodeids", &[0, 0, 0]),
        ints("nodes_featureids", &[0, 0, 0]),
        names("nodes_modes", &[LEAF, LEAF, LEAF]),
        floats("nodes_values", &[0.0, 0.0, 0.0]),
        ints("nodes_truenodeids", &[0, 0, 0]),
        ints("nodes_falsenodeids", &[0, 0, 0]),
    ];
    let weights = entries(
        &[9, 5, 2],
        &[0, 0, 0],
        &[0, 0, 0],
        &[1.0, 1.0, 16_777_216.0],
    );
    regressor(aggregate, 1, &[nodes, weights])
}

// leaf (0,1) weighs 1.0 and leaf (0,2) weighs 2.0
pub fn stump(mode: &'static [u8], tracks: i64) -> Attributes {
    let nodes = vec![
        ints("nodes_treeids", &[0, 0, 0]),
        ints("nodes_nodeids", &[0, 1, 2]),
        ints("nodes_featureids", &[0, 0, 0]),
        names("nodes_modes", &[mode, LEAF, LEAF]),
        floats("nodes_values", &[1.0, 0.0, 0.0]),
        ints("nodes_truenodeids", &[1, 0, 0]),
        ints("nodes_falsenodeids", &[2, 0, 0]),
        ints("nodes_missing_value_tracks_true", &[tracks, 0, 0]),
    ];
    regressor(
        b"SUM",
        1,
        &[nodes, entries(&[0, 0], &[1, 2], &[0, 0], &[1.0, 2.0])],
    )
}

fn node(attribute: &[AttributeProto<'static>]) -> NodeProto<'static> {
    NodeProto {
        input: vec!["x"],
        output: vec!["y"],
        op_type: "TreeEnsembleRegressor",
        name: "regressor",
        domain: "ai.onnx.ml",
        attribute: attribute.to_vec(),
        ..NodeProto::default()
    }
}

fn graph<'a>(
    node: NodeProto<'a>,
    input: &'a ValueInfoProto<'a>,
    targets: i64,
    rows: i64,
) -> GraphProto<'a> {
    GraphProto {
        node: vec![node],
        name: "regressor_graph",
        input: vec![input.clone()],
        output: vec![value_info("y", FLOAT_ELEMENT, &[rows, targets])],
        ..GraphProto::default()
    }
}

fn evaluate(lowered: &Lowered, data: &[ConstantLiteral]) -> Vec<ConstantLiteral> {
    let mut named: Vec<(&str, &[ConstantLiteral])> = lowered
        .initializers
        .iter()
        .map(|(name, words)| (name.as_str(), words.as_slice()))
        .collect();
    named.push(("x", data));
    let outputs: Vec<_> = lowered
        .graph_outputs
        .iter()
        .map(|(_, output)| *output)
        .collect();
    let evaluated =
        evaluate_named(&lowered.program, &[], &named, &outputs).expect("the program evaluates");
    let (typed, _) = evaluated.get_typed(outputs[0]).expect("output present");
    typed.to_words().expect("the output has a word view")
}

pub fn run(
    attribute: &[AttributeProto<'static>],
    data: &[ConstantLiteral],
    shape: (i64, i64),
) -> Vec<ConstantLiteral> {
    let (features, targets) = shape;
    let rows = data.len() as i64 / features;
    let input = value_info("x", FLOAT_ELEMENT, &[rows, features]);
    let lowered =
        lower_graph(&graph(node(attribute), &input, targets, rows)).expect("the regressor lowers");
    evaluate(&lowered, data)
}

pub fn bits(words: &[ConstantLiteral]) -> Vec<u32> {
    words.iter().map(|word| word.to_bits()).collect()
}

pub fn word(pattern: u32) -> ConstantLiteral {
    ConstantLiteral::from_bits(pattern)
}

pub fn assert_words(
    attribute: &[AttributeProto<'static>],
    data: &[ConstantLiteral],
    shape: (i64, i64),
    expected: &[ConstantLiteral],
) {
    let words = run(attribute, data, shape);
    assert_eq!(bits(&words), bits(expected));
    let mut altered = expected.to_vec();
    altered[0] = word(altered[0].to_bits() ^ 1);
    assert_ne!(
        bits(&words),
        bits(&altered),
        "an altered word must not match"
    );
}

pub fn refusal(attribute: &[AttributeProto<'static>], element: i32) -> String {
    let input = value_info("x", element, &[1, 3]);
    lower_graph(&graph(node(attribute), &input, 2, 1))
        .expect_err("the regressor is refused")
        .to_string()
}
