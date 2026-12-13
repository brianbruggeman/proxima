//! `Adagrad`, `Momentum` and `Adam` lowered through
//! [`proxima_onnx::lower::lower_graph`] and evaluated on the CPU backend, on
//! the ONNX node tests' own values: one and multiple tensor groups for each
//! optimizer, the nesterov mode for `Momentum`, and a `T > 0` step that
//! exercises `Momentum`'s `beta` branch and `Adam`'s bias correction. Each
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

fn float_attribute(name: &str, value: ConstantLiteral) -> AttributeProto<'_> {
    AttributeProto {
        name,
        f: value,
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

// every graph output as (name, data, shape), in graph-output order
fn run(
    op_type: &str,
    inputs: &[&str],
    outputs: &[&str],
    attribute: Vec<AttributeProto<'_>>,
    initializer: Vec<TensorProto<'_>>,
) -> Vec<(String, Vec<ConstantLiteral>, Vec<u64>)> {
    let node = NodeProto {
        input: inputs.to_vec(),
        output: outputs.to_vec(),
        op_type,
        name: "optimizer",
        attribute,
        ..NodeProto::default()
    };
    let graph = GraphProto {
        node: vec![node],
        name: "optimizer_graph",
        initializer,
        output: outputs
            .iter()
            .map(|name| ValueInfoProto {
                name,
                ..ValueInfoProto::default()
            })
            .collect(),
        ..GraphProto::default()
    };
    let lowered = lower_graph(&graph).expect("the node lowers");
    let named: Vec<(&str, &[ConstantLiteral])> = lowered
        .initializers
        .iter()
        .map(|(name, data)| (name.as_str(), data.as_slice()))
        .collect();
    let ids: Vec<_> = lowered
        .graph_outputs
        .iter()
        .map(|(_, output_id)| *output_id)
        .collect();
    let evaluated =
        evaluate_named(&lowered.program, &[], &named, &ids).expect("the lowered program evaluates");
    lowered
        .graph_outputs
        .iter()
        .enumerate()
        .map(|(index, (name, id))| {
            let data = evaluated
                .get(*id)
                .expect("the output is present")
                .0
                .to_vec();
            let shape = lowered.graph_output_shapes[index].1.clone();
            (name.clone(), data, shape)
        })
        .collect()
}

fn scalar(name: &'static str, value: ConstantLiteral) -> TensorProto<'static> {
    float_tensor(name, &[], &[value])
}

fn group(prefix: &'static str, values: &[ConstantLiteral]) -> TensorProto<'static> {
    let dims = vec![values.len() as i64];
    float_tensor(prefix, &dims, values)
}

#[test]
fn adagrad_matches_the_node_test_single_group() {
    let initializer = vec![
        scalar("R", 0.1),
        scalar("T", 0.0),
        group("X", &[1.0]),
        group("G", &[-1.0]),
        group("H", &[2.0]),
    ];
    let attribute = vec![
        float_attribute("norm_coefficient", 0.001),
        float_attribute("epsilon", 1e-5),
        float_attribute("decay_factor", 0.1),
    ];
    let mut outputs = run(
        "Adagrad",
        &["R", "T", "X", "G", "H"],
        &["X_new", "H_new"],
        attribute,
        initializer,
    );
    assert_eq!(outputs.len(), 2);
    let (name, data, shape) = outputs.remove(0);
    assert_eq!(name, "X_new");
    assert_close!("adagrad X_new", (data, shape), [1.057_696], vec![1]);
    let (name, data, shape) = outputs.remove(0);
    assert_eq!(name, "H_new");
    assert_close!("adagrad H_new", (data, shape), [2.998_001], vec![1]);
}

#[test]
fn adagrad_matches_the_node_test_multiple_groups() {
    let initializer = vec![
        scalar("R", 0.1),
        scalar("T", 0.0),
        group("X1", &[1.0]),
        group("X2", &[1.0, 2.0]),
        group("G1", &[-1.0]),
        group("G2", &[-1.0, -3.0]),
        group("H1", &[2.0]),
        group("H2", &[4.0, 1.0]),
    ];
    let attribute = vec![
        float_attribute("norm_coefficient", 0.001),
        float_attribute("epsilon", 1e-5),
        float_attribute("decay_factor", 0.1),
    ];
    let mut outputs = run(
        "Adagrad",
        &["R", "T", "X1", "X2", "G1", "G2", "H1", "H2"],
        &["X1_new", "X2_new", "H1_new", "H2_new"],
        attribute,
        initializer,
    );
    assert_eq!(outputs.len(), 4);
    let (name, data, shape) = outputs.remove(0);
    assert_eq!(name, "X1_new");
    assert_close!("adagrad X1_new", (data, shape), [1.057_696], vec![1]);
    let (name, data, shape) = outputs.remove(0);
    assert_eq!(name, "X2_new");
    assert_close!(
        "adagrad X2_new",
        (data, shape),
        [1.044_685, 2.094_862],
        vec![2]
    );
    let (name, data, shape) = outputs.remove(0);
    assert_eq!(name, "H1_new");
    assert_close!("adagrad H1_new", (data, shape), [2.998_001], vec![1]);
    let (name, data, shape) = outputs.remove(0);
    assert_eq!(name, "H2_new");
    assert_close!(
        "adagrad H2_new",
        (data, shape),
        [4.998_001, 9.988_004],
        vec![2]
    );
}

#[test]
fn momentum_matches_the_node_test_single_group() {
    let initializer = vec![
        scalar("R", 0.1),
        scalar("T", 0.0),
        group("X", &[1.2, 2.8]),
        group("G", &[-0.94, -2.5]),
        group("V", &[1.7, 3.6]),
    ];
    let attribute = vec![
        float_attribute("norm_coefficient", 0.001),
        float_attribute("alpha", 0.95),
        float_attribute("beta", 0.1),
        str_attribute("mode", b"standard"),
    ];
    let mut outputs = run(
        "Momentum",
        &["R", "T", "X", "G", "V"],
        &["X_new", "V_new"],
        attribute,
        initializer,
    );
    assert_eq!(outputs.len(), 2);
    let (name, data, shape) = outputs.remove(0);
    assert_eq!(name, "X_new");
    assert_close!(
        "momentum X_new",
        (data, shape),
        [1.132_38, 2.707_72],
        vec![2]
    );
    let (name, data, shape) = outputs.remove(0);
    assert_eq!(name, "V_new");
    assert_close!("momentum V_new", (data, shape), [0.676_2, 0.922_8], vec![2]);
}

#[test]
fn momentum_matches_the_node_test_multiple_groups() {
    let initializer = vec![
        scalar("R", 0.1),
        scalar("T", 0.0),
        group("X1", &[1.0]),
        group("X2", &[1.0, 2.0]),
        group("G1", &[-1.0]),
        group("G2", &[-1.0, -3.0]),
        group("V1", &[2.0]),
        group("V2", &[4.0, 1.0]),
    ];
    let attribute = vec![
        float_attribute("norm_coefficient", 0.001),
        float_attribute("alpha", 0.95),
        float_attribute("beta", 0.85),
        str_attribute("mode", b"standard"),
    ];
    let mut outputs = run(
        "Momentum",
        &["R", "T", "X1", "X2", "G1", "G2", "V1", "V2"],
        &["X1_new", "X2_new", "V1_new", "V2_new"],
        attribute,
        initializer,
    );
    assert_eq!(outputs.len(), 4);
    let (name, data, shape) = outputs.remove(0);
    assert_eq!(name, "X1_new");
    assert_close!("momentum X1_new", (data, shape), [0.909_9], vec![1]);
    let (name, data, shape) = outputs.remove(0);
    assert_eq!(name, "X2_new");
    assert_close!(
        "momentum X2_new",
        (data, shape),
        [0.719_9, 2.204_8],
        vec![2]
    );
    let (name, data, shape) = outputs.remove(0);
    assert_eq!(name, "V1_new");
    assert_close!("momentum V1_new", (data, shape), [0.901], vec![1]);
    let (name, data, shape) = outputs.remove(0);
    assert_eq!(name, "V2_new");
    assert_close!("momentum V2_new", (data, shape), [2.801, -2.048], vec![2]);
}

#[test]
fn nesterov_momentum_matches_the_node_test() {
    let initializer = vec![
        scalar("R", 0.1),
        scalar("T", 0.0),
        group("X", &[1.2, 2.8]),
        group("G", &[-0.94, -2.5]),
        group("V", &[1.7, 3.6]),
    ];
    let attribute = vec![
        float_attribute("norm_coefficient", 0.01),
        float_attribute("alpha", 0.95),
        float_attribute("beta", 1.0),
        str_attribute("mode", b"nesterov"),
    ];
    let mut outputs = run(
        "Momentum",
        &["R", "T", "X", "G", "V"],
        &["X_new", "V_new"],
        attribute,
        initializer,
    );
    assert_eq!(outputs.len(), 2);
    let (name, data, shape) = outputs.remove(0);
    assert_eq!(name, "X_new");
    assert_close!(
        "nesterov X_new",
        (data, shape),
        [1.227_535, 2.957_14],
        vec![2]
    );
    let (name, data, shape) = outputs.remove(0);
    assert_eq!(name, "V_new");
    assert_close!("nesterov V_new", (data, shape), [0.687, 0.948], vec![2]);
}

#[test]
fn momentum_applies_beta_only_after_the_first_step() {
    let initializer = vec![
        scalar("R", 0.1),
        scalar("T", 1.0),
        group("X", &[1.2, 2.8]),
        group("G", &[-0.94, -2.5]),
        group("V", &[1.7, 3.6]),
    ];
    let attribute = vec![
        float_attribute("norm_coefficient", 0.001),
        float_attribute("alpha", 0.95),
        float_attribute("beta", 0.1),
        str_attribute("mode", b"standard"),
    ];
    let mut outputs = run(
        "Momentum",
        &["R", "T", "X", "G", "V"],
        &["X_new", "V_new"],
        attribute,
        initializer,
    );
    assert_eq!(outputs.len(), 2);
    let (name, data, shape) = outputs.remove(0);
    assert_eq!(name, "X_new");
    assert_close!(
        "momentum t1 X_new",
        (data, shape),
        [1.047_888, 2.482_972],
        vec![2]
    );
    let (name, data, shape) = outputs.remove(0);
    assert_eq!(name, "V_new");
    assert_close!(
        "momentum t1 V_new",
        (data, shape),
        [1.521_12, 3.170_28],
        vec![2]
    );
}

#[test]
fn adam_matches_the_node_test_single_group() {
    let initializer = vec![
        scalar("R", 0.1),
        scalar("T", 0.0),
        group("X", &[1.2, 2.8]),
        group("G", &[-0.94, -2.5]),
        group("V", &[1.7, 3.6]),
        group("H", &[0.1, 0.1]),
    ];
    let attribute = vec![
        float_attribute("norm_coefficient", 0.001),
        float_attribute("alpha", 0.95),
        float_attribute("beta", 0.1),
        float_attribute("epsilon", 1e-7),
    ];
    let mut outputs = run(
        "Adam",
        &["R", "T", "X", "G", "V", "H"],
        &["X_new", "V_new", "H_new"],
        attribute,
        initializer,
    );
    assert_eq!(outputs.len(), 3);
    let (name, data, shape) = outputs.remove(0);
    assert_eq!(name, "X_new");
    assert_close!("adam X_new", (data, shape), [1.025_036, 2.661_033], vec![2]);
    let (name, data, shape) = outputs.remove(0);
    assert_eq!(name, "V_new");
    assert_close!("adam V_new", (data, shape), [1.568_06, 3.295_14], vec![2]);
    let (name, data, shape) = outputs.remove(0);
    assert_eq!(name, "H_new");
    assert_close!("adam H_new", (data, shape), [0.803_211, 5.622_407], vec![2]);
}

#[test]
fn adam_matches_the_node_test_multiple_groups() {
    let initializer = vec![
        scalar("R", 0.1),
        scalar("T", 0.0),
        group("X1", &[1.0]),
        group("X2", &[1.0, 2.0]),
        group("G1", &[-1.0]),
        group("G2", &[-1.0, -3.0]),
        group("V1", &[2.0]),
        group("V2", &[4.0, 1.0]),
        group("H1", &[0.5]),
        group("H2", &[1.0, 10.0]),
    ];
    let attribute = vec![
        float_attribute("norm_coefficient", 0.001),
        float_attribute("alpha", 0.95),
        float_attribute("beta", 0.85),
        float_attribute("epsilon", 1e-2),
    ];
    let mut outputs = run(
        "Adam",
        &["R", "T", "X1", "X2", "G1", "G2", "V1", "V2", "H1", "H2"],
        &["X1_new", "X2_new", "V1_new", "V2_new", "H1_new", "H2_new"],
        attribute,
        initializer,
    );
    assert_eq!(outputs.len(), 6);
    let (name, data, shape) = outputs.remove(0);
    assert_eq!(name, "X1_new");
    assert_close!("adam X1_new", (data, shape), [0.759_136], vec![1]);
    let (name, data, shape) = outputs.remove(0);
    assert_eq!(name, "X2_new");
    assert_close!(
        "adam X2_new",
        (data, shape),
        [0.628_653, 1.974_585],
        vec![2]
    );
    let (name, data, shape) = outputs.remove(0);
    assert_eq!(name, "V1_new");
    assert_close!("adam V1_new", (data, shape), [1.850_05], vec![1]);
    let (name, data, shape) = outputs.remove(0);
    assert_eq!(name, "V2_new");
    assert_close!("adam V2_new", (data, shape), [3.750_05, 0.800_1], vec![2]);
    let (name, data, shape) = outputs.remove(0);
    assert_eq!(name, "H1_new");
    assert_close!("adam H1_new", (data, shape), [0.574_7], vec![1]);
    let (name, data, shape) = outputs.remove(0);
    assert_eq!(name, "H2_new");
    assert_close!("adam H2_new", (data, shape), [0.999_7, 9.848_201], vec![2]);
}

#[test]
fn adam_applies_bias_correction_after_the_first_step() {
    let initializer = vec![
        scalar("R", 0.1),
        scalar("T", 1.0),
        group("X", &[1.2, 2.8]),
        group("G", &[-0.94, -2.5]),
        group("V", &[1.7, 3.6]),
        group("H", &[0.1, 0.1]),
    ];
    let attribute = vec![
        float_attribute("norm_coefficient", 0.001),
        float_attribute("alpha", 0.95),
        float_attribute("beta", 0.1),
        float_attribute("epsilon", 1e-7),
    ];
    let mut outputs = run(
        "Adam",
        &["R", "T", "X", "G", "V", "H"],
        &["X_new", "V_new", "H_new"],
        attribute,
        initializer,
    );
    assert_eq!(outputs.len(), 3);
    let (name, data, shape) = outputs.remove(0);
    assert_eq!(name, "X_new");
    assert_close!(
        "adam t1 X_new",
        (data, shape),
        [-2.119_702, 0.163_28],
        vec![2]
    );
    let (name, data, shape) = outputs.remove(0);
    assert_eq!(name, "V_new");
    assert_close!(
        "adam t1 V_new",
        (data, shape),
        [1.568_06, 3.295_14],
        vec![2]
    );
    let (name, data, shape) = outputs.remove(0);
    assert_eq!(name, "H_new");
    assert_close!(
        "adam t1 H_new",
        (data, shape),
        [0.803_211, 5.622_407],
        vec![2]
    );
}
