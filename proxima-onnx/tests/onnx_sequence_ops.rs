//! Sequence and optional ops lowered over lower-time structure: no op emits
//! an `Op`, a sequence is its element values held in the fold state and a
//! sequence output expands to `<output>[i]` entries. Each case has a control
//! that alters the expectation; a position or length known only at run time
//! is refused by name.

use std::collections::BTreeMap;

use proxima_onnx::lower::{
    InputStructure, LowerError, Lowered, NamedStructures, NamedTensors, decode_initializers,
    lower_graph_pinned_structured,
};
use proxima_onnx::messages::{
    Dimension, DimensionValue, GraphProto, NodeProto, TensorProto, TensorShapeProto, TypeProto,
    TypeProtoTensor, TypeValue, ValueInfoProto,
};

const ELEMENT_ID: i32 = 1;
const INDEX_ID: i32 = 7;

fn with_position(mut model: GraphProto<'static>, value: i64) -> GraphProto<'static> {
    model.initializer.push(TensorProto {
        data_type: INDEX_ID,
        int64_data: vec![value],
        name: "position",
        ..TensorProto::default()
    });
    model
}

fn sequence_of(shapes: &[&[u64]]) -> NamedStructures {
    let shapes = shapes.iter().map(|shape| shape.to_vec()).collect();
    let mut structures = NamedStructures::new();
    structures.insert("s".to_string(), InputStructure::Sequence(shapes));
    structures
}

fn insert_graph() -> GraphProto<'static> {
    graph(
        node("SequenceInsert", &["s", "t", "position"], "r"),
        vec![sequence_info("s"), tensor_info("t", &[3])],
        sequence_info("r"),
    )
}

fn tensor_type(dims: &[i64]) -> TypeProto<'static> {
    let dim = dims
        .iter()
        .map(|&extent| Dimension {
            value: Some(DimensionValue::Value(extent)),
            denotation: "",
        })
        .collect();
    TypeProto {
        value: Some(TypeValue::Tensor(TypeProtoTensor {
            elem_type: ELEMENT_ID,
            shape: Some(TensorShapeProto { dim }),
        })),
        denotation: "",
    }
}

fn tensor_info(name: &'static str, dims: &[i64]) -> ValueInfoProto<'static> {
    ValueInfoProto {
        name,
        r#type: Some(tensor_type(dims)),
        ..ValueInfoProto::default()
    }
}

fn sequence_info(name: &'static str) -> ValueInfoProto<'static> {
    ValueInfoProto {
        name,
        r#type: Some(TypeProto {
            value: Some(TypeValue::Sequence(Box::new(tensor_type(&[])))),
            denotation: "",
        }),
        ..ValueInfoProto::default()
    }
}

fn node(op_type: &'static str, input: &[&'static str], output: &'static str) -> NodeProto<'static> {
    NodeProto {
        input: input.to_vec(),
        output: vec![output],
        op_type,
        name: op_type,
        ..NodeProto::default()
    }
}

fn graph(
    node: NodeProto<'static>,
    input: Vec<ValueInfoProto<'static>>,
    output: ValueInfoProto<'static>,
) -> GraphProto<'static> {
    GraphProto {
        node: vec![node],
        input,
        output: vec![output],
        ..GraphProto::default()
    }
}

fn lower(graph: &GraphProto<'_>, structures: &NamedStructures) -> Result<Lowered, LowerError> {
    let decoded = decode_initializers(graph)?;
    let pinned = NamedTensors::new();
    lower_graph_pinned_structured(graph, &BTreeMap::new(), &decoded, (&pinned, structures))
}

fn output_shapes(lowered: &Lowered) -> Vec<Vec<u64>> {
    lowered
        .graph_output_shapes
        .iter()
        .map(|(_, shape)| shape.clone())
        .collect()
}

#[test]
fn sequence_construct_keeps_each_input_as_an_element_in_order() {
    let inputs = vec![tensor_info("a", &[2]), tensor_info("b", &[3])];
    let model = graph(
        node("SequenceConstruct", &["a", "b"], "s"),
        inputs,
        sequence_info("s"),
    );

    let lowered = lower(&model, &NamedStructures::new()).expect("construct lowers");

    assert_eq!(lowered.graph_inputs, vec!["a", "b"]);
    let names: Vec<_> = lowered
        .graph_outputs
        .iter()
        .map(|(name, _)| name.as_str())
        .collect();
    assert_eq!(names, vec!["s[0]", "s[1]"]);
    assert_eq!(output_shapes(&lowered), vec![vec![2], vec![3]]);
    assert_ne!(output_shapes(&lowered), vec![vec![3], vec![2]]);
}

#[test]
fn sequence_construct_without_inputs_is_refused_by_name() {
    let model = graph(
        node("SequenceConstruct", &[], "s"),
        vec![],
        sequence_info("s"),
    );

    let refusal = lower(&model, &NamedStructures::new()).expect_err("no elements");

    assert!(
        refusal.to_string().contains("SequenceConstruct"),
        "{refusal}"
    );
}

fn inserted_shapes(position: i64) -> Result<Vec<Vec<u64>>, LowerError> {
    let model = with_position(insert_graph(), position);
    lower(&model, &sequence_of(&[&[2], &[4]])).map(|lowered| output_shapes(&lowered))
}

#[test]
fn sequence_insert_at_front_puts_the_tensor_first() {
    let shapes = inserted_shapes(0).expect("front insert lowers");

    assert_eq!(shapes, vec![vec![3], vec![2], vec![4]]);
    assert_ne!(shapes, vec![vec![2], vec![4], vec![3]]);
}

#[test]
fn sequence_insert_with_a_negative_position_counts_from_the_back() {
    let shapes = inserted_shapes(-1).expect("negative insert lowers");

    assert_eq!(shapes, vec![vec![2], vec![3], vec![4]]);
    assert_ne!(shapes, inserted_shapes(0).expect("front insert lowers"));
}

#[test]
fn sequence_insert_without_a_position_appends() {
    let model = graph(
        node("SequenceInsert", &["s", "t"], "r"),
        vec![sequence_info("s"), tensor_info("t", &[3])],
        sequence_info("r"),
    );

    let lowered = lower(&model, &sequence_of(&[&[2], &[4]])).expect("append lowers");

    assert_eq!(output_shapes(&lowered), vec![vec![2], vec![4], vec![3]]);
}

#[test]
fn sequence_insert_past_the_end_is_refused_with_both_numbers() {
    let refusal = inserted_shapes(3).expect_err("position 3 is past two elements");

    let message = refusal.to_string();
    assert!(
        message.contains('3') && message.contains("2 elements"),
        "{message}"
    );
}

#[test]
fn sequence_insert_at_a_runtime_position_is_refused_by_name() {
    let model = graph(
        node("SequenceInsert", &["s", "t", "runtime_position"], "r"),
        vec![
            sequence_info("s"),
            tensor_info("t", &[3]),
            tensor_info("runtime_position", &[]),
        ],
        sequence_info("r"),
    );

    let refusal = lower(&model, &sequence_of(&[&[2]])).expect_err("position is not pinned");

    assert!(
        refusal.to_string().contains("runtime_position"),
        "{refusal}"
    );
}
