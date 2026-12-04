//! Graph inputs the lowering reads only at lower time (a `Reshape` shape,
//! `Slice` bounds, a reduction's axes) pinned by value through
//! [`proxima_onnx::lower::lower_graph_pinned_with_values`] and evaluated on
//! the CPU backend. Expectations are hand-derived literals; each case has a
//! control that alters the expected value and must fail.

use std::collections::BTreeMap;

use proxima_onnx::lower::{
    LowerError, Lowered, NamedTensors, lower_graph_pinned_with_values, lower_time_inputs,
};
use proxima_onnx::messages::{AttributeProto, GraphProto, NodeProto, TensorProto, ValueInfoProto};
use proxima_tensor::cpu::evaluate_named;
use proxima_tensor::op::ConstantLiteral;

const TOLERANCE: ConstantLiteral = 1e-5;
const ALTERATION: ConstantLiteral = 1e-3;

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

fn node(
    op_type: &'static str,
    input: &[&'static str],
    output: &'static str,
    attribute: Vec<AttributeProto<'static>>,
) -> NodeProto<'static> {
    NodeProto {
        input: input.to_vec(),
        output: vec![output],
        op_type,
        name: op_type,
        attribute,
        ..NodeProto::default()
    }
}

fn keepdims_off() -> Vec<AttributeProto<'static>> {
    vec![AttributeProto {
        name: "keepdims",
        i: 0,
        ..AttributeProto::default()
    }]
}

fn graph_input(name: &'static str) -> ValueInfoProto<'static> {
    ValueInfoProto {
        name,
        ..ValueInfoProto::default()
    }
}

fn graph_of(
    nodes: Vec<NodeProto<'static>>,
    initializer: Vec<TensorProto<'static>>,
    inputs: &[&'static str],
) -> GraphProto<'static> {
    GraphProto {
        node: nodes,
        name: "pinned_graph",
        initializer,
        input: inputs.iter().map(|&name| graph_input(name)).collect(),
        output: vec![graph_input("y")],
        ..GraphProto::default()
    }
}

fn pinned(entries: &[(&str, &[ConstantLiteral])]) -> NamedTensors {
    entries
        .iter()
        .map(|&(name, data)| (name.to_string(), data.to_vec()))
        .collect()
}

type Outcome<T = ()> = Result<T, String>;

fn evaluate(lowered: &Lowered) -> Outcome<Vec<ConstantLiteral>> {
    let named: Vec<(&str, &[ConstantLiteral])> = lowered
        .initializers
        .iter()
        .map(|(name, data)| (name.as_str(), data.as_slice()))
        .collect();
    let (_, output) = lowered.graph_outputs.first().ok_or("no graph output")?;
    let evaluated = evaluate_named(&lowered.program, &[], &named, &[*output])
        .map_err(|source| source.to_string())?;
    let (data, _shape) = evaluated.get(*output).ok_or("the graph output is absent")?;
    Ok(data.to_vec())
}

fn run(graph: &GraphProto<'static>, values: &NamedTensors) -> Outcome<Vec<ConstantLiteral>> {
    let lowered = lower_graph_pinned_with_values(graph, &BTreeMap::new(), values)
        .map_err(|source| source.to_string())?;
    if !lowered.graph_inputs.is_empty() {
        return Err(format!(
            "a pinned input holds a live leaf: {:?}",
            lowered.graph_inputs
        ));
    }
    evaluate(&lowered)
}

fn max_abs_difference(actual: &[ConstantLiteral], expected: &[ConstantLiteral]) -> ConstantLiteral {
    assert_eq!(actual.len(), expected.len(), "element counts differ");
    actual
        .iter()
        .zip(expected)
        .map(|(left, right)| (left - right).abs())
        .fold(0.0, ConstantLiteral::max)
}

fn assert_matches_and_control(actual: &[ConstantLiteral], expected: &[ConstantLiteral]) {
    assert!(
        max_abs_difference(actual, expected) <= TOLERANCE,
        "{actual:?} != {expected:?}"
    );
    let altered: Vec<ConstantLiteral> = expected.iter().map(|value| value + ALTERATION).collect();
    assert!(max_abs_difference(actual, &altered) > TOLERANCE);
}

fn six() -> TensorProto<'static> {
    let data = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let dims = [2, 3];
    float_tensor("x", &dims, &data)
}

#[test]
fn reshape_shape_as_a_graph_input_reshapes_by_the_pinned_value() -> Outcome {
    let nodes = vec![
        node("Reshape", &["x", "shp"], "r", vec![]),
        node("Add", &["r", "bias"], "y", vec![]),
    ];
    let bias = float_tensor("bias", &[1], &[10.0]);
    let graph = graph_of(nodes, vec![six(), bias], &["shp"]);

    let actual = run(&graph, &pinned(&[("shp", &[2.0, 3.0, 1.0])]))?;

    assert_matches_and_control(&actual, &[11.0, 12.0, 13.0, 14.0, 15.0, 16.0]);
    Ok(())
}

#[test]
fn slice_starts_and_ends_as_graph_inputs_cut_by_the_pinned_values() -> Outcome {
    let nodes = vec![node("Slice", &["x", "starts", "ends"], "y", vec![])];
    let table = float_tensor("x", &[6], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let graph = graph_of(nodes, vec![table], &["starts", "ends"]);

    let actual = run(&graph, &pinned(&[("starts", &[1.0]), ("ends", &[4.0])]))?;

    assert_matches_and_control(&actual, &[2.0, 3.0, 4.0]);
    Ok(())
}

#[test]
fn reduce_sum_axes_as_a_graph_input_reduces_over_the_pinned_axis() -> Outcome {
    let nodes = vec![node("ReduceSum", &["x", "axes"], "y", keepdims_off())];
    let graph = graph_of(nodes, vec![six()], &["axes"]);

    let actual = run(&graph, &pinned(&[("axes", &[1.0])]))?;

    assert_matches_and_control(&actual, &[6.0, 15.0]);
    Ok(())
}

#[test]
fn an_input_read_as_a_slot_and_as_data_stays_a_live_input() -> Outcome {
    let nodes = vec![
        node("Reshape", &["x", "both"], "r", vec![]),
        node("Add", &["both", "bias"], "y", vec![]),
    ];
    let bias = float_tensor("bias", &[2], &[10.0, 20.0]);
    let shared = graph_of(nodes, vec![six(), bias], &["both"]);
    let slot_only = graph_of(
        vec![node("Reshape", &["x", "both"], "y", vec![])],
        vec![six()],
        &["both"],
    );

    assert!(lower_time_inputs(&shared).is_empty());
    assert!(lower_time_inputs(&slot_only).contains("both"));
    Ok(())
}

fn lowering_failure_without_pinned_values() -> Outcome<LowerError> {
    let nodes = vec![node("Reshape", &["x", "shp"], "y", vec![])];
    let graph = graph_of(nodes, vec![six()], &["shp"]);
    match lower_graph_pinned_with_values(&graph, &BTreeMap::new(), &BTreeMap::new()) {
        Err(failure) => Ok(failure),
        Ok(_) => Err("a lower-time input with no pinned value must be an error".to_string()),
    }
}

#[test]
fn a_missing_pinned_value_names_the_input_and_its_slot() -> Outcome {
    let failure = lowering_failure_without_pinned_values()?;

    let message = failure.to_string();
    assert!(
        matches!(failure, LowerError::UnsupportedShape { .. }),
        "{message}"
    );
    assert!(
        message.contains("\"shp\"") && message.contains("slot 1"),
        "{message}"
    );
    assert!(!message.contains("\"other\""), "{message}");
    Ok(())
}
