//! `If` over folded values: a condition that resolves through the fold
//! (a folded `Equal` of two folded shapes) and branch outputs that exist only
//! as folded `Constant` data, lowered through
//! [`proxima_onnx::lower::lower_graph`] and evaluated on the CPU backend.
//! Expectations are hand-derived literals; each case has a control that
//! alters the expected value and must fail.

use std::error::Error;

use proxima_onnx::lower::{Lowered, lower_graph};
use proxima_onnx::messages::{AttributeProto, GraphProto, NodeProto, TensorProto, ValueInfoProto};
use proxima_onnx::{decode_numeric_tensor, decode_tensor};
use proxima_tensor::cpu::evaluate_named;
use proxima_tensor::op::ConstantLiteral;

#[macro_use]
#[path = "support/compare.rs"]
mod compare;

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

fn int_attribute(name: &'static str, value: i64) -> AttributeProto<'static> {
    AttributeProto {
        name,
        i: value,
        ..AttributeProto::default()
    }
}

fn graph_attribute(name: &'static str, subgraph: GraphProto<'static>) -> AttributeProto<'static> {
    AttributeProto {
        name,
        g: Some(subgraph),
        ..AttributeProto::default()
    }
}

fn constant_branch(output: &'static str, data: &[ConstantLiteral]) -> GraphProto<'static> {
    let value = AttributeProto {
        name: "value",
        t: Some(float_tensor("", &[data.len() as i64], data)),
        ..AttributeProto::default()
    };
    branch(node("Constant", &[], output, vec![value]), output)
}

fn branch(body: NodeProto<'static>, output: &'static str) -> GraphProto<'static> {
    GraphProto {
        node: vec![body],
        name: "branch",
        output: vec![ValueInfoProto {
            name: output,
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    }
}

fn if_node(
    then_branch: GraphProto<'static>,
    else_branch: GraphProto<'static>,
) -> NodeProto<'static> {
    node(
        "If",
        &["cond"],
        "z",
        vec![
            graph_attribute("then_branch", then_branch),
            graph_attribute("else_branch", else_branch),
        ],
    )
}

fn graph_of(
    nodes: Vec<NodeProto<'static>>,
    initializer: Vec<TensorProto<'static>>,
) -> GraphProto<'static> {
    GraphProto {
        node: nodes,
        name: "folded_branch_graph",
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

fn first_extent_shape(output: &'static str, source: &'static str) -> NodeProto<'static> {
    node(
        "Shape",
        &[source],
        output,
        vec![int_attribute("start", 0), int_attribute("end", 1)],
    )
}

fn folded_condition_run(second_rows: i64) -> Result<Vec<ConstantLiteral>, Box<dyn Error>> {
    let nodes = vec![
        first_extent_shape("sa", "a"),
        first_extent_shape("sb", "b"),
        node("Equal", &["sa", "sb"], "cond", vec![]),
        if_node(
            constant_branch("then_out", &[1.0, 2.0, 3.0]),
            constant_branch("else_out", &[4.0, 5.0, 6.0]),
        ),
        node("Add", &["z", "w"], "y", vec![]),
    ];
    let rows = second_rows as usize;
    let initializer = vec![
        float_tensor("a", &[2, 1], &[0.0, 0.0]),
        float_tensor("b", &[second_rows, 1], &vec![0.0; rows]),
        float_tensor("w", &[3], &[10.0, 20.0, 30.0]),
    ];
    let lowered = lower_graph(&graph_of(nodes, initializer))?;
    evaluate(&lowered)
}

#[test]
fn if_with_a_folded_true_condition_carries_the_then_constant() -> TestResult {
    let actual = folded_condition_run(2)?;

    assert_close!("folded", actual, [11.0, 22.0, 33.0]);
    Ok(())
}

#[test]
fn if_with_a_folded_false_condition_carries_the_else_constant() -> TestResult {
    let actual = folded_condition_run(3)?;

    assert_close!("folded", actual, [14.0, 25.0, 36.0]);
    Ok(())
}

#[test]
fn if_branch_constant_control_differs_between_condition_values() -> TestResult {
    let then_side = folded_condition_run(2)?;
    let else_side = folded_condition_run(3)?;

    assert_ne!(then_side, else_side, "control: the branches must differ");
    assert_ne!(then_side, vec![14.0, 25.0, 36.0]);
    Ok(())
}

fn data_dependent_run(input: ConstantLiteral) -> Result<Vec<ConstantLiteral>, Box<dyn Error>> {
    let nodes = vec![
        node("Greater", &["x", "zero"], "cond", vec![]),
        if_node(
            constant_branch("then_out", &[7.0]),
            branch(node("Neg", &["x"], "else_out", vec![]), "else_out"),
        ),
        node("Identity", &["z"], "y", vec![]),
    ];
    let initializer = vec![
        float_tensor("x", &[1], &[input]),
        float_tensor("zero", &[1], &[0.0]),
    ];
    let lowered = lower_graph(&graph_of(nodes, initializer))?;
    evaluate(&lowered)
}

#[test]
fn data_dependent_if_selects_a_folded_branch_output() -> TestResult {
    let actual = data_dependent_run(3.0)?;

    assert_close!("folded", actual, [7.0]);
    Ok(())
}

#[test]
fn data_dependent_if_selects_the_live_branch_when_the_condition_is_false() -> TestResult {
    let actual = data_dependent_run(-3.0)?;

    assert_close!("folded", actual.clone(), [3.0]);
    assert_ne!(actual, vec![7.0], "control: the folded side was not taken");
    Ok(())
}

fn shape_window(start: i64, end: i64) -> Result<Lowered, Box<dyn Error>> {
    let window = vec![int_attribute("start", start), int_attribute("end", end)];
    let nodes = vec![node("Shape", &["x"], "y", window)];
    let cube = float_tensor("x", &[2, 3, 4], &[0.0; 24]);
    Ok(lower_graph(&graph_of(nodes, vec![cube]))?)
}

#[test]
fn shape_with_start_past_end_is_an_empty_output() -> TestResult {
    let lowered = shape_window(2, 1)?;

    let (_, shape) = lowered.graph_output_shapes[0].clone();

    assert_eq!(shape, vec![0]);
    assert_ne!(shape, vec![1], "control: a one-element window is not empty");
    assert!(evaluate(&lowered)?.is_empty());
    Ok(())
}

fn reshape_empty(target: &[ConstantLiteral]) -> Result<Lowered, Box<dyn Error>> {
    let allow = vec![int_attribute("allowzero", 1)];
    let nodes = vec![node("Reshape", &["x", "target"], "y", allow)];
    let empty = float_tensor("x", &[0, 3, 4], &[]);
    let shape = float_tensor("target", &[3], target);
    Ok(lower_graph(&graph_of(nodes, vec![empty, shape]))?)
}

#[test]
fn reshape_between_zero_element_shapes_takes_the_target_shape() -> TestResult {
    let lowered = reshape_empty(&[3.0, 4.0, 0.0])?;

    let (_, shape) = lowered.graph_output_shapes[0].clone();

    assert_eq!(shape, vec![3, 4, 0]);
    assert_ne!(shape, vec![0, 3, 4], "control: the input shape is not kept");
    Ok(())
}

const SIZE_BYTES: &[u8] =
    include_bytes!("fixtures/node_tensors/test_affine_grid_2d_expanded.input_1.pb");

fn split_branch(source: &'static str, outputs: [&'static str; 4]) -> GraphProto<'static> {
    let body = NodeProto {
        input: vec![source],
        output: outputs.to_vec(),
        op_type: "Split",
        name: "Split",
        attribute: vec![int_attribute("num_outputs", 4)],
        ..NodeProto::default()
    };
    GraphProto {
        node: vec![body],
        name: "branch",
        output: outputs
            .iter()
            .map(|name| ValueInfoProto {
                name,
                ..ValueInfoProto::default()
            })
            .collect(),
        ..GraphProto::default()
    }
}

fn split_concat_run(
    compared_count: ConstantLiteral,
) -> Result<Vec<ConstantLiteral>, Box<dyn Error>> {
    let fixture = decode_tensor(SIZE_BYTES)?;
    let values = decode_numeric_tensor(&fixture)?;
    let count = fixture.dims.iter().product::<i64>();
    let size = float_tensor("size", &fixture.dims, &values);
    let nodes = vec![
        node("Size", &["size"], "element_count", vec![]),
        node("Equal", &["element_count", "four"], "cond", vec![]),
        NodeProto {
            input: vec!["cond"],
            output: vec!["n", "c", "h", "w"],
            op_type: "If",
            name: "If",
            attribute: vec![
                graph_attribute(
                    "then_branch",
                    split_branch("size", ["tn", "tc", "th", "tw"]),
                ),
                graph_attribute(
                    "else_branch",
                    split_branch("bias", ["en", "ec", "eh", "ew"]),
                ),
            ],
            ..NodeProto::default()
        },
        node(
            "Concat",
            &["n", "c", "h", "w"],
            "joined",
            vec![int_attribute("axis", -1)],
        ),
        node("Add", &["joined", "bias"], "y", vec![]),
    ];
    let initializer = vec![
        size,
        float_tensor("four", &[], &[compared_count]),
        float_tensor("bias", &[count], &[10.0, 20.0, 30.0, 40.0]),
    ];
    let lowered = lower_graph(&graph_of(nodes, initializer))?;
    evaluate(&lowered)
}

#[test]
fn if_split_outputs_reach_a_negative_axis_concat() -> TestResult {
    let actual = split_concat_run(4.0)?;

    assert_close!("folded", actual, [12.0, 23.0, 35.0, 46.0]);
    Ok(())
}

#[test]
fn if_split_concat_control_takes_the_else_branch_when_the_count_differs() -> TestResult {
    let then_side = split_concat_run(4.0)?;
    let else_side = split_concat_run(5.0)?;

    assert_close!("folded", else_side.clone(), [20.0, 40.0, 60.0, 80.0]);
    assert_ne!(then_side, else_side, "control: the branch picked changes y");
    Ok(())
}
