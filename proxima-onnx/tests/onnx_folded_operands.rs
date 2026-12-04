//! A value folded at lower time (a `Shape` output, a non-uniform `Constant`)
//! read by a later node as a data operand: `Cast`, `Div`, `Gather` and `Add`
//! lowered through [`proxima_onnx::lower::lower_graph`] and evaluated on the
//! CPU backend. Expectations are hand-derived literals; each case has a
//! control that alters the expected value and must fail.

use std::error::Error;

use proxima_onnx::lower::{LowerError, Lowered, lower_graph};
use proxima_onnx::messages::{AttributeProto, GraphProto, NodeProto, TensorProto, ValueInfoProto};
use proxima_tensor::Op;
use proxima_tensor::cpu::evaluate_named;
use proxima_tensor::op::ConstantLiteral;

const TOLERANCE: ConstantLiteral = 1e-5;
const ALTERATION: ConstantLiteral = 1e-3;

type TestResult = Result<(), Box<dyn Error>>;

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

fn cast_to_float() -> Vec<AttributeProto<'static>> {
    vec![AttributeProto {
        name: "to",
        i: 1,
        ..AttributeProto::default()
    }]
}

fn graph_of(
    nodes: Vec<NodeProto<'static>>,
    initializer: Vec<TensorProto<'static>>,
) -> GraphProto<'static> {
    GraphProto {
        node: nodes,
        name: "folded_graph",
        initializer,
        output: vec![ValueInfoProto {
            name: "y",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    }
}

fn evaluate(lowered: &Lowered) -> Result<Vec<ConstantLiteral>, Box<dyn Error>> {
    let named: Vec<(&str, &[ConstantLiteral])> = lowered
        .initializers
        .iter()
        .map(|(name, data)| (name.as_str(), data.as_slice()))
        .collect();
    let output = lowered.graph_outputs[0].1;
    let evaluated = evaluate_named(&lowered.program, &[], &named, &[output])?;
    let (data, _shape) = evaluated.get(output).ok_or("the graph output is absent")?;
    Ok(data.to_vec())
}

fn run(
    nodes: Vec<NodeProto<'static>>,
    initializer: Vec<TensorProto<'static>>,
) -> Result<Vec<ConstantLiteral>, Box<dyn Error>> {
    let lowered = lower_graph(&graph_of(nodes, initializer))?;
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

fn altered(expected: &[ConstantLiteral]) -> Vec<ConstantLiteral> {
    let mut copy = expected.to_vec();
    copy[0] += ALTERATION;
    copy
}

fn assert_matches_and_control(actual: &[ConstantLiteral], expected: &[ConstantLiteral]) {
    assert!(
        max_abs_difference(actual, expected) <= TOLERANCE,
        "{actual:?} != {expected:?}"
    );
    assert!(max_abs_difference(actual, &altered(expected)) > TOLERANCE);
}

fn image() -> TensorProto<'static> {
    float_tensor("x", &[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
}

#[test]
fn shape_output_feeds_cast_as_a_data_operand() -> TestResult {
    let nodes = vec![
        node("Shape", &["x"], "s", vec![]),
        node("Cast", &["s"], "y", cast_to_float()),
    ];

    let actual = run(nodes, vec![image()])?;

    assert_matches_and_control(&actual, &[2.0, 3.0]);
    Ok(())
}

#[test]
fn shape_output_feeds_div_as_a_data_operand() -> TestResult {
    let nodes = vec![
        node("Shape", &["x"], "s", vec![]),
        node("Div", &["s", "d"], "y", vec![]),
    ];
    let divisor = float_tensor("d", &[2], &[2.0, 2.0]);

    let actual = run(nodes, vec![image(), divisor])?;

    assert_matches_and_control(&actual, &[1.0, 1.5]);
    Ok(())
}

#[test]
fn shape_output_feeds_gather_as_the_indices() -> TestResult {
    let nodes = vec![
        node("Shape", &["x"], "s", vec![]),
        node("Gather", &["table", "s"], "y", vec![]),
    ];
    let table = float_tensor("table", &[4], &[10.0, 20.0, 30.0, 40.0]);

    let actual = run(nodes, vec![image(), table])?;

    assert_matches_and_control(&actual, &[30.0, 40.0]);
    Ok(())
}

#[test]
fn constant_array_feeds_add_as_a_data_operand() -> TestResult {
    let value = AttributeProto {
        name: "value",
        t: Some(float_tensor("", &[3], &[1.0, 2.0, 3.0])),
        ..AttributeProto::default()
    };
    let nodes = vec![
        node("Constant", &[], "c", vec![value]),
        node("Add", &["c", "w"], "y", vec![]),
    ];
    let weights = float_tensor("w", &[3], &[10.0, 20.0, 30.0]);

    let actual = run(nodes, vec![weights])?;

    assert_matches_and_control(&actual, &[11.0, 22.0, 33.0]);
    Ok(())
}

fn named_leaf_count(lowered: &Lowered, name: &str) -> usize {
    lowered
        .program
        .iter()
        .filter(|op| matches!(op, Op::Input { name: Some(leaf), .. } if leaf == name))
        .count()
}

fn shared_shape_graph() -> GraphProto<'static> {
    let nodes = vec![
        node("Shape", &["x"], "s", vec![]),
        node("Add", &["s", "a"], "p", vec![]),
        node("Mul", &["s", "b"], "q", vec![]),
        node("Add", &["p", "q"], "y", vec![]),
    ];
    let square = float_tensor("x", &[3, 3], &[0.0; 9]);
    let addend = float_tensor("a", &[2], &[1.0, 2.0]);
    let factor = float_tensor("b", &[2], &[2.0, 2.0]);
    graph_of(nodes, vec![square, addend, factor])
}

#[test]
fn two_consumers_of_one_folded_value_share_one_named_leaf() -> TestResult {
    let lowered = lower_graph(&shared_shape_graph())?;

    let leaves = named_leaf_count(&lowered, "s");

    assert_eq!(leaves, 1);
    assert!(
        leaves != 2,
        "control: two leaves would mean the second consumer re-materialized"
    );
    assert_matches_and_control(&evaluate(&lowered)?, &[10.0, 11.0]);
    Ok(())
}

#[test]
fn an_input_no_fold_entry_names_is_still_an_unknown_value() -> TestResult {
    let nodes = vec![node("Add", &["missing", "w"], "y", vec![])];
    let weights = float_tensor("w", &[3], &[10.0, 20.0, 30.0]);

    let error = lower_graph(&graph_of(nodes, vec![weights]))
        .err()
        .ok_or("an undefined input must be declined")?;

    assert!(
        matches!(error, LowerError::UnknownValue { .. }),
        "{error:?}"
    );
    assert!(
        !matches!(error, LowerError::MissingInput { .. }),
        "control: a different variant must not match"
    );
    Ok(())
}
