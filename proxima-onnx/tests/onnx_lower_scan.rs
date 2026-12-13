//! `Scan` with N state variables, M scan inputs and K scan outputs, lowered
//! through [`proxima_onnx::lower::lower_graph`] and evaluated on the CPU
//! backend. The node-suite cases (`test_scan9_sum`, `test_scan9_scalar`,
//! `test_scan9_multi_state`, `test_scan_sum`) carry the values decoded from
//! `onnx/backend/test/data/node/<case>/test_data_set_0/*.pb`; the direction
//! and axis cases are derived by hand from the `Scan` entry of Operators.md.
//! Each check also asserts that an altered expectation fails.

use proxima_onnx::lower::lower_graph;
use proxima_onnx::messages::{AttributeProto, GraphProto, NodeProto, TensorProto, ValueInfoProto};
use proxima_tensor::cpu::evaluate_named;
use proxima_tensor::op::ConstantLiteral;

type Output = (Vec<ConstantLiteral>, Vec<usize>);

macro_rules! evaluate_graph {
    ($graph:expr) => {{
        let lowered = lower_graph(&$graph).map_err(|error| format!("{error:?}"))?;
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
        let evaluated = evaluate_named(&lowered.program, &[], &named, &ids)
            .map_err(|error| format!("{error:?}"))?;
        ids.iter()
            .map(|&id| {
                let (data, shape) = evaluated
                    .get(id)
                    .ok_or_else(|| "a graph output is missing".to_string())?;
                Ok::<Output, String>((
                    data.to_vec(),
                    shape.iter().map(|&dim| dim as usize).collect(),
                ))
            })
            .collect()
    }};
}

fn close(actual: &[ConstantLiteral], expected: &[ConstantLiteral]) -> bool {
    actual.len() == expected.len()
        && actual
            .iter()
            .zip(expected)
            .all(|(one, other)| (one - other).abs() <= 1e-5)
}

fn check_values(
    label: &str,
    actual: &[ConstantLiteral],
    expected: &[ConstantLiteral],
) -> Result<(), String> {
    if !close(actual, expected) {
        return Err(format!("{label}: got {actual:?}, expected {expected:?}"));
    }
    let mut altered = expected.to_vec();
    altered[0] += 1e-3;
    if close(actual, &altered) {
        return Err(format!("{label}: the altered expectation must fail"));
    }
    Ok(())
}

fn check(
    label: &str,
    actual: &Output,
    shape: &[usize],
    expected: &[ConstantLiteral],
) -> Result<(), String> {
    if actual.1 != shape {
        return Err(format!("{label}: shape {:?}, expected {shape:?}", actual.1));
    }
    check_values(label, &actual.0, expected)
}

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

fn ints_attribute(name: &'static str, ints: &[i64]) -> AttributeProto<'static> {
    AttributeProto {
        name,
        ints: ints.to_vec(),
        ..AttributeProto::default()
    }
}

fn value_infos(names: &[&'static str]) -> Vec<ValueInfoProto<'static>> {
    names
        .iter()
        .map(|&name| ValueInfoProto {
            name,
            ..ValueInfoProto::default()
        })
        .collect()
}

fn body_node(op: &'static str, input: &[&'static str], output: &'static str) -> NodeProto<'static> {
    NodeProto {
        input: input.to_vec(),
        output: vec![output],
        op_type: op,
        name: output,
        ..NodeProto::default()
    }
}

// the body test_scan9_sum and test_scan_sum decode to: sum_out = Add(sum_in, next), scan_out = Identity(sum_out)
fn sum_body() -> GraphProto<'static> {
    GraphProto {
        node: vec![
            body_node("Add", &["sum_in", "next"], "sum_out"),
            body_node("Identity", &["sum_out"], "scan_out"),
        ],
        name: "scan_body",
        input: value_infos(&["sum_in", "next"]),
        output: value_infos(&["sum_out", "scan_out"]),
        ..GraphProto::default()
    }
}

// the body test_scan9_multi_state decodes to: a sum state, a product state and the sum as scan output
fn multi_state_body() -> GraphProto<'static> {
    GraphProto {
        node: vec![
            body_node("Add", &["sum_in", "next"], "sum_out"),
            body_node("Mul", &["prod_in", "next"], "prod_out"),
            body_node("Identity", &["sum_out"], "scan_out"),
        ],
        name: "scan_body",
        input: value_infos(&["sum_in", "prod_in", "next"]),
        output: value_infos(&["sum_out", "prod_out", "scan_out"]),
        ..GraphProto::default()
    }
}

fn int_attribute(name: &'static str, value: i64) -> AttributeProto<'static> {
    AttributeProto {
        name,
        i: value,
        ..AttributeProto::default()
    }
}

fn body_attribute(body: GraphProto<'static>) -> AttributeProto<'static> {
    AttributeProto {
        name: "body",
        g: Some(body),
        ..AttributeProto::default()
    }
}

fn scan_node(
    input: &[&'static str],
    output: &[&'static str],
    mut attribute: Vec<AttributeProto<'static>>,
    body: GraphProto<'static>,
) -> NodeProto<'static> {
    attribute.push(int_attribute("num_scan_inputs", 1));
    attribute.push(body_attribute(body));
    NodeProto {
        input: input.to_vec(),
        output: output.to_vec(),
        op_type: "Scan",
        name: "scan",
        attribute,
        ..NodeProto::default()
    }
}

fn run_scan(
    initializer: Vec<TensorProto<'static>>,
    scan: NodeProto<'static>,
) -> Result<Vec<Output>, String> {
    let graph = GraphProto {
        output: value_infos(&scan.output),
        node: vec![scan],
        name: "scan_graph",
        initializer,
        ..GraphProto::default()
    };
    evaluate_graph!(graph)
}

fn sum_scan(
    initial: TensorProto<'static>,
    sequence: TensorProto<'static>,
    attribute: Vec<AttributeProto<'static>>,
) -> Result<Vec<Output>, String> {
    let scan = scan_node(&["initial", "x"], &["y", "z"], attribute, sum_body());
    run_scan(vec![initial, sequence], scan)
}

fn scalar_series() -> (TensorProto<'static>, TensorProto<'static>) {
    (
        float_tensor("initial", &[], &[0.0]),
        float_tensor("x", &[5], &[1.0, 2.0, 3.0, 4.0, 5.0]),
    )
}

fn matrix_series(dims: &[i64]) -> (TensorProto<'static>, TensorProto<'static>) {
    (
        float_tensor("initial", &[2], &[0.0, 0.0]),
        float_tensor("x", dims, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
    )
}

// test_scan9_sum: initial [2] = 0 0, x [3, 2] = 1..6, y [2] = 9 12, z [3, 2] = 1 2 4 6 9 12
#[test]
fn onnx_scan9_sum_keeps_one_state_and_stacks_one_scan_output() -> Result<(), String> {
    let (initial, sequence) = matrix_series(&[3, 2]);
    let outputs = sum_scan(initial, sequence, vec![])?;

    check("y", &outputs[0], &[2], &[9.0, 12.0])?;
    check("z", &outputs[1], &[3, 2], &[1.0, 2.0, 4.0, 6.0, 9.0, 12.0])
}

// test_scan9_scalar: initial [] = 0, x [5] = 1..5, y [] = 15, z [5] = 1 3 6 10 15
#[test]
fn onnx_scan9_scalar_state_accumulates_a_vector_of_scalars() -> Result<(), String> {
    let (initial, sequence) = scalar_series();
    let outputs = sum_scan(initial, sequence, vec![])?;

    check("y", &outputs[0], &[], &[15.0])?;
    check("z", &outputs[1], &[5], &[1.0, 3.0, 6.0, 10.0, 15.0])
}

// test_scan9_multi_state: initial_sum = 0 0, initial_prod = 1 1, x [3, 2] = 1..6,
// y_sum = 9 12, y_prod = 15 48, z [3, 2] = 1 2 4 6 9 12
#[test]
fn onnx_scan9_multi_state_carries_two_states_through_the_body() -> Result<(), String> {
    let initial_sum = float_tensor("initial_sum", &[2], &[0.0, 0.0]);
    let initial_prod = float_tensor("initial_prod", &[2], &[1.0, 1.0]);
    let sequence = float_tensor("x", &[3, 2], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let inputs = ["initial_sum", "initial_prod", "x"];
    let scan = scan_node(
        &inputs,
        &["y_sum", "y_prod", "z"],
        vec![],
        multi_state_body(),
    );
    let outputs = run_scan(vec![initial_sum, initial_prod, sequence], scan)?;

    check("y_sum", &outputs[0], &[2], &[9.0, 12.0])?;
    check("y_prod", &outputs[1], &[2], &[15.0, 48.0])?;
    check("z", &outputs[2], &[3, 2], &[1.0, 2.0, 4.0, 6.0, 9.0, 12.0])
}

// test_scan_sum (opset 8): sequence_lens is "", initial [1, 2] = 0 0, x [1, 3, 2] = 1..6,
// y [1, 2] = 9 12, z [1, 3, 2] = 1 2 4 6 9 12
#[test]
fn onnx_scan_sum_batch_axis_form_unrolls_per_batch_row() -> Result<(), String> {
    let initial = float_tensor("initial", &[1, 2], &[0.0, 0.0]);
    let sequence = float_tensor("x", &[1, 3, 2], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let scan = scan_node(&["", "initial", "x"], &["y", "z"], vec![], sum_body());
    let outputs = run_scan(vec![initial, sequence], scan)?;

    check("y", &outputs[0], &[1, 2], &[9.0, 12.0])?;
    check(
        "z",
        &outputs[1],
        &[1, 3, 2],
        &[1.0, 2.0, 4.0, 6.0, 9.0, 12.0],
    )
}

// by hand from Operators.md: reading x = 1..5 backwards gives running sums 5 9 12 14 15
#[test]
fn onnx_scan9_input_direction_one_reads_the_sequence_backwards() -> Result<(), String> {
    let (initial, sequence) = scalar_series();
    let outputs = sum_scan(
        initial,
        sequence,
        vec![ints_attribute("scan_input_directions", &[1])],
    )?;

    check("y", &outputs[0], &[], &[15.0])?;
    check("z", &outputs[1], &[5], &[5.0, 9.0, 12.0, 14.0, 15.0])
}

// by hand from Operators.md: scan_output_directions = 1 stores iteration 0 last
#[test]
fn onnx_scan9_output_direction_one_stores_the_first_iteration_last() -> Result<(), String> {
    let (initial, sequence) = scalar_series();
    let reversed = vec![ints_attribute("scan_output_directions", &[1])];
    let outputs = sum_scan(initial, sequence, reversed)?;

    check("z", &outputs[1], &[5], &[15.0, 10.0, 6.0, 3.0, 1.0])
}

// by hand from Operators.md: x [2, 3] scanned along axis 1 yields slices [1, 4] [2, 5] [3, 6],
// running sums [1, 4] [3, 9] [6, 15], stacked on output axis 0 as [3, 2]
#[test]
fn onnx_scan9_input_axis_one_scans_the_columns() -> Result<(), String> {
    let (initial, sequence) = matrix_series(&[2, 3]);
    let outputs = sum_scan(
        initial,
        sequence,
        vec![ints_attribute("scan_input_axes", &[1])],
    )?;

    check("y", &outputs[0], &[2], &[6.0, 15.0])?;
    check("z", &outputs[1], &[3, 2], &[1.0, 4.0, 3.0, 9.0, 6.0, 15.0])
}

// by hand from Operators.md: the same running sums stacked on output axis 1 give [2, 3]
#[test]
fn onnx_scan9_output_axis_one_stacks_after_the_state_axis() -> Result<(), String> {
    let (initial, sequence) = matrix_series(&[2, 3]);
    let axes = vec![
        ints_attribute("scan_input_axes", &[-1]),
        ints_attribute("scan_output_axes", &[1]),
    ];
    let outputs = sum_scan(initial, sequence, axes)?;

    check("z", &outputs[1], &[2, 3], &[1.0, 3.0, 6.0, 4.0, 9.0, 15.0])
}
