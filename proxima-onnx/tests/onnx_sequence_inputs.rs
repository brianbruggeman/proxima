//! Sequence and optional graph inputs: the structure of one test data set
//! (lengths, element shapes, presence) is pinned through
//! [`proxima_onnx::lower::lower_graph_pinned_structured`], each element
//! becomes a live leaf named `<input>[i]`, `Identity` forwards the whole
//! sequence, and a sequence output expands to one `<output>[i]` entry per
//! element. Each case has a control that alters the expectation.

use std::collections::BTreeMap;

use proxima_onnx::lower::{
    InputStructure, LowerError, Lowered, NamedStructures, NamedTensors, decode_initializers,
    lower_graph_pinned_structured,
};
use proxima_onnx::messages::{
    GraphProto, NodeProto, TypeProto, TypeProtoTensor, TypeValue, ValueInfoProto,
};

const ELEMENT_ID: i32 = 1;

fn tensor_type() -> TypeProto<'static> {
    TypeProto {
        value: Some(TypeValue::Tensor(TypeProtoTensor {
            elem_type: ELEMENT_ID,
            shape: None,
        })),
        denotation: "",
    }
}

fn sequence_info(name: &'static str) -> ValueInfoProto<'static> {
    ValueInfoProto {
        name,
        r#type: Some(TypeProto {
            value: Some(TypeValue::Sequence(Box::new(tensor_type()))),
            denotation: "",
        }),
        ..ValueInfoProto::default()
    }
}

fn optional_info(name: &'static str) -> ValueInfoProto<'static> {
    ValueInfoProto {
        name,
        r#type: Some(TypeProto {
            value: Some(TypeValue::Optional(Box::new(tensor_type()))),
            denotation: "",
        }),
        ..ValueInfoProto::default()
    }
}

fn identity_graph(
    input: ValueInfoProto<'static>,
    output: ValueInfoProto<'static>,
) -> GraphProto<'static> {
    let node = NodeProto {
        input: vec![input.name],
        output: vec![output.name],
        op_type: "Identity",
        name: "forward",
        ..NodeProto::default()
    };
    GraphProto {
        node: vec![node],
        input: vec![input],
        output: vec![output],
        ..GraphProto::default()
    }
}

fn lower(graph: &GraphProto<'_>, structures: &NamedStructures) -> Result<Lowered, LowerError> {
    let decoded = decode_initializers(graph)?;
    let pinned = NamedTensors::new();
    lower_graph_pinned_structured(graph, &BTreeMap::new(), &decoded, (&pinned, structures))
}

fn structures_of(name: &str, structure: InputStructure) -> NamedStructures {
    let mut structures = NamedStructures::new();
    structures.insert(name.to_string(), structure);
    structures
}

fn output_names(lowered: &Lowered) -> Vec<&str> {
    lowered
        .graph_outputs
        .iter()
        .map(|(name, _)| name.as_str())
        .collect()
}

#[test]
fn a_two_element_sequence_input_becomes_two_named_leaves_and_two_outputs() {
    let graph = identity_graph(sequence_info("x"), sequence_info("y"));
    let structures = structures_of("x", InputStructure::Sequence(vec![vec![2], vec![3]]));

    let lowered = lower(&graph, &structures).expect("sequence identity lowers");

    assert_eq!(lowered.graph_inputs, vec!["x[0]", "x[1]"]);
    assert_eq!(output_names(&lowered), vec!["y[0]", "y[1]"]);
    assert_eq!(
        lowered.graph_output_shapes,
        vec![("y[0]".to_string(), vec![2]), ("y[1]".to_string(), vec![3])]
    );
}

#[test]
fn a_sequence_of_another_length_changes_the_output_count() {
    let graph = identity_graph(sequence_info("x"), sequence_info("y"));
    let structures = structures_of("x", InputStructure::Sequence(vec![vec![2]]));

    let lowered = lower(&graph, &structures).expect("one element sequence lowers");

    assert_ne!(output_names(&lowered), vec!["y[0]", "y[1]"]);
    assert_eq!(output_names(&lowered), vec!["y[0]"]);
}

#[test]
fn an_absent_optional_has_no_live_input_and_no_output_entry() {
    let graph = identity_graph(optional_info("o"), optional_info("p"));
    let structures = structures_of("o", InputStructure::Optional(None));

    let lowered = lower(&graph, &structures).expect("absent optional lowers");

    assert!(lowered.graph_inputs.is_empty());
    assert!(lowered.graph_outputs.is_empty());
}

#[test]
fn a_present_optional_is_its_payload_under_its_own_name() {
    let graph = identity_graph(optional_info("o"), optional_info("p"));
    let payload = InputStructure::Tensor(vec![2]);
    let structures = structures_of("o", InputStructure::Optional(Some(Box::new(payload))));

    let lowered = lower(&graph, &structures).expect("present optional lowers");

    assert_eq!(lowered.graph_inputs, vec!["o"]);
    assert_eq!(output_names(&lowered), vec!["p"]);
}

#[test]
fn a_sequence_input_without_a_pinned_structure_is_refused_by_name() {
    let graph = identity_graph(sequence_info("x"), sequence_info("y"));

    let refusal = lower(&graph, &NamedStructures::new()).expect_err("no structure is pinned");

    assert!(refusal.to_string().contains("\"x\""), "{refusal}");
    assert!(!refusal.to_string().contains("\"y\""), "{refusal}");
}
