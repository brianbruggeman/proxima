//! A `Loop` whose loop-carried state input is a pinned graph input binds that
//! input as a tensor read and unrolls: a trip count `start - 3` unrolls two
//! bodies for a pinned start of 5 and three for 6. The control alters the
//! expected value and must differ.

use std::collections::BTreeMap;
use std::error::Error;

use proxima_onnx::lower::{NamedTensors, lower_graph_pinned_with_values, lower_time_inputs};
use proxima_onnx::messages::{
    AttributeProto, GraphProto, NodeProto, TensorProto, TensorShapeProto, TypeProto,
    TypeProtoTensor, TypeValue, ValueInfoProto,
};
use proxima_tensor::op::ConstantLiteral;

type TestResult = Result<(), Box<dyn Error>>;

const INT64: i32 = 7;
const BOOL: i32 = 9;

fn node(op_type: &'static str, input: &[&'static str], output: &'static str) -> NodeProto<'static> {
    NodeProto {
        input: input.to_vec(),
        output: vec![output],
        op_type,
        name: output,
        ..NodeProto::default()
    }
}

fn scalar_info(name: &'static str, elem_type: i32) -> ValueInfoProto<'static> {
    ValueInfoProto {
        name,
        r#type: Some(TypeProto {
            value: Some(TypeValue::Tensor(TypeProtoTensor {
                elem_type,
                shape: Some(TensorShapeProto { dim: vec![] }),
            })),
            denotation: "",
        }),
        doc_string: "",
    }
}

fn scalar_int64(name: &'static str, value: i64) -> TensorProto<'static> {
    TensorProto {
        dims: vec![],
        data_type: INT64,
        int64_data: vec![value],
        name,
        ..TensorProto::default()
    }
}

fn counting_body() -> GraphProto<'static> {
    GraphProto {
        node: vec![
            node("Identity", &["go"], "go_out"),
            node("Add", &["total_in", "one"], "total_out"),
        ],
        name: "counting_body",
        input: vec![
            scalar_info("iteration", INT64),
            scalar_info("go", BOOL),
            scalar_info("total_in", INT64),
        ],
        output: vec![scalar_info("go_out", BOOL), scalar_info("total_out", INT64)],
        ..GraphProto::default()
    }
}

fn pinned_state_graph() -> GraphProto<'static> {
    let body = AttributeProto {
        name: "body",
        g: Some(counting_body()),
        ..AttributeProto::default()
    };
    let mut looped = node("Loop", &["trips", "", "start"], "total");
    looped.attribute = vec![body];
    GraphProto {
        node: vec![node("Sub", &["start", "three"], "trips"), looped],
        name: "pinned_state",
        initializer: vec![scalar_int64("three", 3), scalar_int64("one", 1)],
        input: vec![scalar_info("start", INT64)],
        output: vec![scalar_info("total", INT64)],
        ..GraphProto::default()
    }
}

// the lowered program's length and the value the pinned state input bound to
fn lowered_from(start: ConstantLiteral) -> Result<(usize, Vec<ConstantLiteral>), Box<dyn Error>> {
    let graph = pinned_state_graph();
    assert_eq!(
        lower_time_inputs(&graph).into_iter().collect::<Vec<_>>(),
        ["start"],
        "the start feeding the trip count is a lower-time input"
    );
    let values = NamedTensors::from([("start".to_string(), vec![start])]);
    let lowered = lower_graph_pinned_with_values(&graph, &BTreeMap::new(), &values)?;
    let bound = lowered
        .initializers
        .iter()
        .find(|(name, _)| name == "start")
        .ok_or("the pinned state input is not bound as a tensor")?;
    Ok((lowered.program.len(), bound.1.clone()))
}

#[test]
fn a_loop_state_input_pinned_by_value_binds_and_unrolls() -> TestResult {
    let (two_trips, bound) = lowered_from(5.0)?;
    let (three_trips, _) = lowered_from(6.0)?;

    assert_eq!(bound, [5.0]);
    assert_ne!(bound, [6.0], "control: the bound value is the pinned one");
    assert!(
        three_trips > two_trips,
        "one more trip unrolls one more body: {three_trips} vs {two_trips}"
    );
    Ok(())
}
