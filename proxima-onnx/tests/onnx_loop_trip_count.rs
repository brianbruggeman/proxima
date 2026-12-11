//! A `Loop` trip count and initial condition that are graph inputs are
//! lower-time constants: pinned by value they unroll the body, with the
//! values of the ONNX `test_loop11` node test (trip count 5, `y` = -2 and
//! `x` = 1..5, final `y` = 13). `assert_close!` carries the control that
//! alters the expected value and must fail.

use std::collections::BTreeMap;

use proxima_onnx::lower::{
    Lowered, NamedTensors, lower_graph_pinned_with_values, lower_time_inputs,
};
use proxima_onnx::messages::{
    AttributeProto, GraphProto, NodeProto, TensorProto, TensorShapeProto, TypeProto,
    TypeProtoTensor, TypeValue, ValueInfoProto,
};
use proxima_tensor::cpu::evaluate_named;
use proxima_tensor::op::ConstantLiteral;

#[macro_use]
#[path = "support/compare.rs"]
mod compare;

type Outcome<T = ()> = Result<T, String>;

fn tensor(
    name: &'static str,
    data_type: i32,
    dims: &[i64],
    data: &[ConstantLiteral],
) -> TensorProto<'static> {
    TensorProto {
        dims: dims.to_vec(),
        data_type,
        float_data: if data_type == 1 {
            data.to_vec()
        } else {
            vec![]
        },
        int64_data: if data_type == 7 {
            data.iter().map(|&value| value as i64).collect()
        } else {
            vec![]
        },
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
        name: output,
        attribute,
        ..NodeProto::default()
    }
}

fn constant(value: TensorProto<'static>) -> NodeProto<'static> {
    let output = value.name;
    node(
        "Constant",
        &[],
        output,
        vec![AttributeProto {
            name: "value",
            t: Some(value),
            ..AttributeProto::default()
        }],
    )
}

fn info(name: &'static str) -> ValueInfoProto<'static> {
    ValueInfoProto {
        name,
        ..ValueInfoProto::default()
    }
}

fn scalar_int64(name: &'static str) -> ValueInfoProto<'static> {
    ValueInfoProto {
        name,
        r#type: Some(TypeProto {
            value: Some(TypeValue::Tensor(TypeProtoTensor {
                elem_type: 7,
                shape: Some(TensorShapeProto { dim: vec![] }),
            })),
            denotation: "",
        }),
        doc_string: "",
    }
}

fn body() -> GraphProto<'static> {
    GraphProto {
        node: vec![
            constant(tensor("x", 1, &[5], &[1.0, 2.0, 3.0, 4.0, 5.0])),
            constant(tensor("one", 7, &[], &[1.0])),
            constant(tensor("axes_zero", 7, &[1], &[0.0])),
            node("Identity", &["cond_in"], "cond_out", vec![]),
            node("Add", &["iter_count", "one"], "end", vec![]),
            node(
                "Unsqueeze",
                &["iter_count", "axes_zero"],
                "slice_start",
                vec![],
            ),
            node("Unsqueeze", &["end", "axes_zero"], "slice_end", vec![]),
            node(
                "Slice",
                &["x", "slice_start", "slice_end"],
                "slice_out",
                vec![],
            ),
            node("Add", &["y_in", "slice_out"], "y_out", vec![]),
            node("Identity", &["y_out"], "scan_out", vec![]),
        ],
        name: "loop_body",
        input: vec![info("iter_count"), info("cond_in"), info("y_in")],
        output: vec![info("cond_out"), info("y_out"), info("scan_out")],
        ..GraphProto::default()
    }
}

fn loop_graph() -> GraphProto<'static> {
    let body_attribute = AttributeProto {
        name: "body",
        g: Some(body()),
        ..AttributeProto::default()
    };
    GraphProto {
        node: vec![NodeProto {
            output: vec!["res_y", "res_scan"],
            ..node(
                "Loop",
                &["trip_count", "cond", "y"],
                "res_y",
                vec![body_attribute],
            )
        }],
        name: "loop11",
        initializer: vec![tensor("y", 1, &[1], &[-2.0])],
        input: vec![scalar_int64("trip_count"), info("cond")],
        output: vec![info("res_y"), info("res_scan")],
        ..GraphProto::default()
    }
}

fn pinned(trip_count: ConstantLiteral) -> NamedTensors {
    [
        ("trip_count".to_string(), vec![trip_count]),
        ("cond".to_string(), vec![1.0]),
    ]
    .into_iter()
    .collect()
}

fn evaluate(lowered: &Lowered, which: usize) -> Outcome<Vec<ConstantLiteral>> {
    let (_, output) = lowered.graph_outputs.get(which).ok_or("no graph output")?;
    let named: Vec<(&str, &[ConstantLiteral])> = lowered
        .initializers
        .iter()
        .map(|(name, data)| (name.as_str(), data.as_slice()))
        .collect();
    let evaluated = evaluate_named(&lowered.program, &[], &named, &[*output])
        .map_err(|source| source.to_string())?;
    let (data, _shape) = evaluated.get(*output).ok_or("the graph output is absent")?;
    Ok(data.to_vec())
}

fn run(trip_count: ConstantLiteral, which: usize) -> Outcome<Vec<ConstantLiteral>> {
    let graph = loop_graph();
    let lowered = lower_graph_pinned_with_values(&graph, &BTreeMap::new(), &pinned(trip_count))
        .map_err(|source| source.to_string())?;
    evaluate(&lowered, which)
}

#[test]
fn trip_count_and_cond_graph_inputs_are_lower_time_inputs() {
    let graph = loop_graph();

    let pinned_names = lower_time_inputs(&graph);

    assert_eq!(
        pinned_names.into_iter().collect::<Vec<_>>(),
        ["cond", "trip_count"]
    );
}

#[test]
fn a_pinned_trip_count_of_five_unrolls_loop11_to_thirteen() -> Outcome {
    let actual = run(5.0, 0)?;

    assert_close!("loop11 res_y", actual, [13.0]);
    Ok(())
}

#[test]
fn the_scan_output_stacks_each_iterations_state_along_a_new_axis() -> Outcome {
    let actual = run(5.0, 1)?;

    assert_close!("loop11 res_scan", actual, [-1.0, 1.0, 4.0, 8.0, 13.0]);
    Ok(())
}

#[test]
fn a_pinned_trip_count_of_three_stops_after_three_steps() -> Outcome {
    let actual = run(3.0, 0)?;

    assert_close!("three steps", actual, [4.0]);
    Ok(())
}
