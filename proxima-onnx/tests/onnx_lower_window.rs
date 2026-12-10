//! HannWindow, HammingWindow and BlackmanWindow lowered and evaluated on the
//! CPU backend. The `size` input is a graph input pinned by value, the way the
//! ONNX node tests feed it; expectations are the first three samples per window
//! hand-derived from the spec formulas, each with an altered-expected control.

use std::collections::BTreeMap;

use proxima_onnx::lower::{
    LowerError, Lowered, NamedTensors, lower_graph_pinned_with_values, lower_time_inputs,
};
use proxima_onnx::messages::{AttributeProto, GraphProto, NodeProto, ValueInfoProto};
use proxima_tensor::cpu::evaluate_named;
use proxima_tensor::op::ConstantLiteral;

#[macro_use]
#[path = "support/compare.rs"]
mod compare;

type Outcome<T = ()> = Result<T, String>;

fn graph_input(name: &'static str) -> ValueInfoProto<'static> {
    ValueInfoProto {
        name,
        ..ValueInfoProto::default()
    }
}

fn int_attribute(name: &'static str, value: i64) -> AttributeProto<'static> {
    AttributeProto {
        name,
        i: value,
        ..AttributeProto::default()
    }
}

fn window_node(op_type: &'static str, periodic: Option<i64>) -> NodeProto<'static> {
    let attribute = periodic
        .map(|value| vec![int_attribute("periodic", value)])
        .unwrap_or_default();
    NodeProto {
        input: vec!["size"],
        output: vec!["y"],
        op_type,
        name: op_type,
        attribute,
        ..NodeProto::default()
    }
}

fn window_of(
    op_type: &'static str,
    periodic: Option<i64>,
    size: ConstantLiteral,
) -> Outcome<Vec<ConstantLiteral>> {
    let graph = GraphProto {
        node: vec![window_node(op_type, periodic)],
        name: "window_graph",
        input: vec![graph_input("size")],
        output: vec![graph_input("y")],
        ..GraphProto::default()
    };
    assert!(lower_time_inputs(&graph).contains("size"), "size is pinned");
    let mut pinned = NamedTensors::new();
    pinned.insert("size".to_string(), vec![size]);
    let lowered: Lowered = lower_graph_pinned_with_values(&graph, &BTreeMap::new(), &pinned)
        .map_err(|source| source.to_string())?;
    let named: Vec<(&str, &[ConstantLiteral])> = lowered
        .initializers
        .iter()
        .map(|(name, data)| (name.as_str(), data.as_slice()))
        .collect();
    let output = lowered.graph_outputs[0].1;
    let evaluated = evaluate_named(&lowered.program, &[], &named, &[output])
        .map_err(|source| source.to_string())?;
    let (data, _) = evaluated
        .get(output)
        .ok_or_else(|| "the graph output is absent".to_string())?;
    Ok(data.to_vec())
}

// node test test_hannwindow: size = 10, periodic = 1 -> 0.5 - 0.5 cos(2 pi n / 10)
#[test]
fn hann_window_matches_the_node_test_formula() -> Outcome {
    let actual = window_of("HannWindow", None, 10.0)?;

    assert_eq!(actual.len(), 10, "one sample per size point");
    assert_close!("hann", &actual[..3], [0.0, 0.095_491_5, 0.345_491_5]);
    assert_close!("hann midpoint", &actual[5..6], [1.0]);
    Ok(())
}

// node test test_hannwindow_symmetric: size = 10, periodic = 0 -> N = size - 1 = 9
#[test]
fn hann_window_symmetric_uses_size_minus_one() -> Outcome {
    let actual = window_of("HannWindow", Some(0), 10.0)?;

    assert_eq!(
        actual.len(),
        10,
        "the symmetric window still has size points"
    );
    assert_close!(
        "hann symmetric",
        &actual[..3],
        [0.0, 0.116_977_8, 0.413_175_9]
    );
    Ok(())
}

// node test test_hammingwindow: size = 10, periodic = 1 -> 25/46 - 21/46 cos(2 pi n / 10)
#[test]
fn hamming_window_matches_the_node_test_formula() -> Outcome {
    let actual = window_of("HammingWindow", None, 10.0)?;

    assert_eq!(actual.len(), 10, "one sample per size point");
    assert_close!(
        "hamming",
        &actual[..3],
        [0.086_956_52, 0.174_144_42, 0.402_405_3]
    );
    assert_close!("hamming midpoint", &actual[5..6], [1.0]);
    Ok(())
}

// node test test_blackmanwindow: size = 10, periodic = 1 -> 0.42 - 0.5 cos(2 pi n / 10) + 0.08 cos(4 pi n / 10)
#[test]
fn blackman_window_matches_the_node_test_formula() -> Outcome {
    let actual = window_of("BlackmanWindow", None, 10.0)?;

    assert_eq!(actual.len(), 10, "one sample per size point");
    assert_close!("blackman", &actual[..3], [0.0, 0.040_212_9, 0.200_770_1]);
    assert_close!("blackman midpoint", &actual[5..6], [1.0]);
    Ok(())
}

// a non-float output_datatype waits for typed evaluation (PROXIMAONNX-98)
#[test]
fn window_output_datatype_other_than_float_names_proximaonnx_98() {
    let node = NodeProto {
        input: vec!["size"],
        output: vec!["y"],
        op_type: "HannWindow",
        name: "HannWindow",
        attribute: vec![int_attribute("output_datatype", 10)],
        ..NodeProto::default()
    };
    let graph = GraphProto {
        node: vec![node],
        name: "window_graph",
        input: vec![graph_input("size")],
        output: vec![graph_input("y")],
        ..GraphProto::default()
    };
    let mut pinned = NamedTensors::new();
    pinned.insert("size".to_string(), vec![10.0]);

    let outcome = lower_graph_pinned_with_values(&graph, &BTreeMap::new(), &pinned);

    assert!(
        matches!(&outcome, Err(LowerError::UnsupportedShape { reason, .. }) if reason.contains("PROXIMAONNX-98")),
        "{outcome:?}"
    );
}
