//! Sequence and optional ops lowered over lower-time structure: no op emits
//! an `Op`, a sequence is its element values held in the fold state and a
//! sequence output expands to `<output>[i]` entries. Each case has a control
//! that alters the expectation; a position or length known only at run time
//! is refused by name.

use std::collections::BTreeMap;

use proxima_onnx::lower::{
    LowerError, Lowered, NamedStructures, NamedTensors, decode_initializers,
    lower_graph_pinned_structured,
};
use proxima_onnx::messages::{
    Dimension, DimensionValue, GraphProto, NodeProto, TensorShapeProto, TypeProto, TypeProtoTensor,
    TypeValue, ValueInfoProto,
};

const ELEMENT_ID: i32 = 1;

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
