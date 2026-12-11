//! Sequence and optional ops lowered over lower-time structure: no op emits
//! an `Op`, a sequence is its element values held in the fold state and a
//! sequence output expands to `<output>[i]` entries. Each case has a control
//! that alters the expectation; a position or length known only at run time
//! is refused by name.

use std::collections::BTreeMap;

use proxima_onnx::lower::{
    InputStructure, LowerError, Lowered, NamedStructures, NamedTensors, decode_initializers,
    lower_graph_pinned_structured, lower_time_inputs,
};
use proxima_onnx::messages::{
    AttributeProto, Dimension, DimensionValue, GraphProto, NodeProto, TensorProto,
    TensorShapeProto, TypeProto, TypeProtoTensor, TypeValue, ValueInfoProto,
};
use proxima_tensor::Op;
use proxima_tensor::op::ConstantLiteral;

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
fn a_live_sequence_input_leaf_is_read_at_the_pipeline_width_and_retagged_on_output() {
    let model = graph(
        node("SequenceErase", &["s"], "r"),
        vec![element_typed_sequence_info("s", INDEX_ID)],
        element_typed_sequence_info("r", INDEX_ID),
    );

    let lowered = lower(&model, &sequence_of(&[&[2], &[3]])).expect("erase lowers");

    let (_, output) = lowered.graph_outputs.first().expect("one element");
    let produced = &lowered.program[output.0 as usize];
    assert!(matches!(produced, Op::Elementwise { .. }), "{produced:?}");
    assert!(!matches!(produced, Op::Input { .. }));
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

const BOOL_ID: i32 = 9;

fn optional_info(name: &'static str) -> ValueInfoProto<'static> {
    ValueInfoProto {
        name,
        r#type: Some(TypeProto {
            value: Some(TypeValue::Optional(Box::new(tensor_type(&[2])))),
            denotation: "",
        }),
        ..ValueInfoProto::default()
    }
}

fn bool_scalar_info(name: &'static str) -> ValueInfoProto<'static> {
    let mut info = tensor_info(name, &[]);
    if let Some(TypeValue::Tensor(tensor)) = info.r#type.as_mut().and_then(|t| t.value.as_mut()) {
        tensor.elem_type = BOOL_ID;
    }
    info
}

fn has_element(input: &'static str, structure: InputStructure) -> Option<ConstantLiteral> {
    let model = graph(
        node("OptionalHasElement", &[input], "h"),
        vec![optional_info("o")],
        bool_scalar_info("h"),
    );
    let mut structures = NamedStructures::new();
    structures.insert("o".to_string(), structure);
    let lowered = lower(&model, &structures).ok()?;
    let (_, data) = lowered.initializers.iter().find(|(name, _)| name == "h")?;
    data.first().copied()
}

#[test]
fn optional_has_element_is_false_for_an_absent_optional() {
    let absent = has_element("o", InputStructure::Optional(None));

    assert_eq!(absent, Some(0.0));
}

#[test]
fn optional_has_element_is_true_for_a_present_optional() {
    let payload = InputStructure::Tensor(vec![2]);
    let present = has_element("o", InputStructure::Optional(Some(Box::new(payload))));

    assert_eq!(present, Some(1.0));
    assert_ne!(present, has_element("o", InputStructure::Optional(None)));
}

#[test]
fn optional_has_element_is_false_for_an_omitted_input() {
    let payload = InputStructure::Tensor(vec![2]);
    let present = InputStructure::Optional(Some(Box::new(payload)));

    assert_eq!(has_element("", present), Some(0.0));
}

fn optional_sequence_info(name: &'static str) -> ValueInfoProto<'static> {
    let sequence = TypeProto {
        value: Some(TypeValue::Sequence(Box::new(tensor_type(&[])))),
        denotation: "",
    };
    ValueInfoProto {
        name,
        r#type: Some(TypeProto {
            value: Some(TypeValue::Optional(Box::new(sequence))),
            denotation: "",
        }),
        ..ValueInfoProto::default()
    }
}

fn get_element(
    input: ValueInfoProto<'static>,
    output: ValueInfoProto<'static>,
    pinned: InputStructure,
) -> Result<Lowered, LowerError> {
    let model = graph(node("OptionalGetElement", &["o"], "g"), vec![input], output);
    let mut structures = NamedStructures::new();
    structures.insert("o".to_string(), pinned);
    lower(&model, &structures)
}

#[test]
fn optional_get_element_of_a_present_tensor_is_that_tensor() {
    let payload = InputStructure::Tensor(vec![2]);
    let pinned = InputStructure::Optional(Some(Box::new(payload)));

    let lowered = get_element(optional_info("o"), tensor_info("g", &[2]), pinned)
        .expect("get element lowers");

    assert_eq!(lowered.graph_inputs, vec!["o"]);
    assert_eq!(output_shapes(&lowered), vec![vec![2]]);
    assert_ne!(output_shapes(&lowered), vec![vec![3]]);
}

#[test]
fn optional_get_element_of_a_present_sequence_is_that_sequence() {
    let payload = InputStructure::Sequence(vec![vec![2], vec![5]]);
    let pinned = InputStructure::Optional(Some(Box::new(payload)));

    let lowered = get_element(optional_sequence_info("o"), sequence_info("g"), pinned)
        .expect("get element lowers");

    assert_eq!(output_shapes(&lowered), vec![vec![2], vec![5]]);
}

#[test]
fn optional_get_element_of_an_absent_optional_is_refused_by_name() {
    let refusal = get_element(
        optional_info("o"),
        tensor_info("g", &[2]),
        InputStructure::Optional(None),
    )
    .expect_err("an absent optional has no element");

    assert!(refusal.to_string().contains("\"o\""), "{refusal}");
}

#[test]
fn optional_wrapping_a_tensor_binds_that_tensor_under_its_own_name() {
    let model = graph(
        node("Optional", &["t"], "p"),
        vec![tensor_info("t", &[2])],
        optional_info("p"),
    );

    let lowered = lower(&model, &NamedStructures::new()).expect("optional lowers");

    assert_eq!(lowered.graph_inputs, vec!["t"]);
    assert_eq!(output_shapes(&lowered), vec![vec![2]]);
    assert_ne!(output_shapes(&lowered), Vec::<Vec<u64>>::new());
}

#[test]
fn optional_wrapping_a_sequence_keeps_its_elements() {
    let model = graph(
        node("Optional", &["s"], "p"),
        vec![sequence_info("s")],
        optional_sequence_info("p"),
    );

    let lowered = lower(&model, &sequence_of(&[&[2], &[5]])).expect("optional lowers");

    assert_eq!(output_shapes(&lowered), vec![vec![2], vec![5]]);
}

#[test]
fn optional_without_an_input_is_absent_and_emits_no_output() {
    let model = graph(node("Optional", &[""], "p"), vec![], optional_info("p"));

    let lowered = lower(&model, &NamedStructures::new()).expect("empty optional lowers");

    assert!(lowered.graph_outputs.is_empty());
}

#[test]
fn sequence_empty_has_no_elements_and_so_no_output_entries() {
    let model = graph(node("SequenceEmpty", &[], "e"), vec![], sequence_info("e"));

    let lowered = lower(&model, &NamedStructures::new()).expect("empty sequence lowers");

    assert!(lowered.graph_outputs.is_empty());
}

#[test]
fn inserting_into_an_empty_sequence_gives_a_one_element_sequence() {
    let inputs = vec![tensor_info("t", &[3])];
    let first = node("SequenceEmpty", &[], "e");
    let second = node("SequenceInsert", &["e", "t"], "r");
    let model = GraphProto {
        node: vec![first, second],
        input: inputs,
        output: vec![sequence_info("r")],
        ..GraphProto::default()
    };

    let lowered = lower(&model, &NamedStructures::new()).expect("insert into empty lowers");

    assert_eq!(output_shapes(&lowered), vec![vec![3]]);
    assert_ne!(output_shapes(&lowered), Vec::<Vec<u64>>::new());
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

fn int_attribute(name: &'static str, value: i64) -> AttributeProto<'static> {
    AttributeProto {
        name,
        i: value,
        ..AttributeProto::default()
    }
}

fn split_model(
    attributes: Vec<AttributeProto<'static>>,
    split: Option<(Vec<i64>, Vec<i64>)>,
) -> GraphProto<'static> {
    let mut splitter = node("SplitToSequence", &["data", "split"], "seq");
    splitter.attribute = attributes;
    let mut model = graph(
        splitter,
        vec![tensor_info("data", &[3, 6])],
        sequence_info("seq"),
    );
    match split {
        Some((dims, entries)) => model.initializer.push(TensorProto {
            data_type: INDEX_ID,
            dims,
            int64_data: entries,
            name: "split",
            ..TensorProto::default()
        }),
        None => model.node[0].input.truncate(1),
    }
    model
}

fn split_shapes(model: &GraphProto<'static>) -> Result<Vec<Vec<u64>>, LowerError> {
    lower(model, &NamedStructures::new()).map(|lowered| output_shapes(&lowered))
}

// test_split_to_sequence_1: data (3,6), scalar split 2, axis 1
#[test]
fn split_to_sequence_with_a_scalar_split_cuts_equal_chunks() {
    let model = split_model(vec![int_attribute("axis", 1)], Some((vec![], vec![2])));

    let shapes = split_shapes(&model).expect("scalar split lowers");

    assert_eq!(shapes, vec![vec![3, 2]; 3]);
    assert_ne!(shapes, vec![vec![3, 2]; 2]);
}

// test_split_to_sequence_2: data (3,6), split [2,1], axis 0
#[test]
fn split_to_sequence_with_a_vector_split_cuts_listed_lengths() {
    let model = split_model(vec![int_attribute("axis", 0)], Some((vec![2], vec![2, 1])));

    let shapes = split_shapes(&model).expect("vector split lowers");

    assert_eq!(shapes, vec![vec![2, 6], vec![1, 6]]);
    assert_ne!(shapes, vec![vec![1, 6], vec![2, 6]]);
}

// test_split_to_sequence_nokeepdims: data (3,6), no split, axis 1, keepdims 0
#[test]
fn split_to_sequence_without_keepdims_drops_the_axis_of_each_slice() {
    let attributes = vec![int_attribute("axis", 1), int_attribute("keepdims", 0)];
    let model = split_model(attributes, None);

    let shapes = split_shapes(&model).expect("keepdims 0 lowers");

    assert_eq!(shapes, vec![vec![3]; 6]);
    assert_ne!(shapes, vec![vec![3, 1]; 6]);
}

#[test]
fn split_to_sequence_keeps_unit_axes_by_default() {
    let model = split_model(vec![int_attribute("axis", 0)], None);

    let shapes = split_shapes(&model).expect("default split lowers");

    assert_eq!(shapes, vec![vec![1, 6]; 3]);
}

#[test]
fn split_to_sequence_lengths_that_miss_the_axis_are_refused_with_both_numbers() {
    let model = split_model(vec![int_attribute("axis", 0)], Some((vec![2], vec![2, 2])));

    let refusal = split_shapes(&model).expect_err("4 does not cover 3");

    let message = refusal.to_string();
    assert!(message.contains('4') && message.contains('3'), "{message}");
}

#[test]
fn split_to_sequence_at_a_runtime_split_is_refused_by_name() {
    let mut model = split_model(vec![], None);
    model.node[0].input = vec!["data", "runtime_split"];
    model.input.push(tensor_info("runtime_split", &[]));

    let refusal = lower(&model, &NamedStructures::new()).expect_err("split not pinned");

    assert!(refusal.to_string().contains("runtime_split"), "{refusal}");
}

fn sequence_length(shapes: &[&[u64]]) -> Option<ConstantLiteral> {
    let model = graph(
        node("SequenceLength", &["s"], "n"),
        vec![sequence_info("s")],
        tensor_info("n", &[]),
    );
    let lowered = lower(&model, &sequence_of(shapes)).ok()?;
    let (_, data) = lowered.initializers.iter().find(|(name, _)| name == "n")?;
    data.first().copied()
}

#[test]
fn sequence_length_folds_to_the_element_count() {
    let counted = sequence_length(&[&[2], &[5], &[2]]);

    assert_eq!(counted, Some(3.0));
    assert_ne!(counted, sequence_length(&[&[2], &[5]]));
}

fn counted_loop_shapes(shapes: &[&[u64]]) -> Result<Vec<Vec<u64>>, LowerError> {
    let body = GraphProto {
        node: vec![
            node("Identity", &["cond"], "cond_out"),
            node("Add", &["iter", "offset"], "step"),
        ],
        input: vec![tensor_info("iter", &[]), tensor_info("cond", &[])],
        output: vec![tensor_info("cond_out", &[]), tensor_info("step", &[])],
        ..GraphProto::default()
    };
    let mut looper = node("Loop", &["n", ""], "steps");
    looper.attribute = vec![AttributeProto {
        name: "body",
        g: Some(body),
        ..AttributeProto::default()
    }];
    let model = GraphProto {
        node: vec![node("SequenceLength", &["s"], "n"), looper],
        input: vec![sequence_info("s"), tensor_info("offset", &[])],
        output: vec![tensor_info("steps", &[])],
        ..GraphProto::default()
    };
    lower(&model, &sequence_of(shapes)).map(|lowered| output_shapes(&lowered))
}

#[test]
fn sequence_length_sets_the_trip_count_of_a_loop() {
    let counted = counted_loop_shapes(&[&[2], &[5], &[2]]).expect("loop lowers");

    assert_eq!(counted, vec![vec![3]]);
    assert_ne!(counted, vec![vec![2]]);
}

fn grown_loop_length(initial: &[&[u64]], trips: i64) -> Result<usize, LowerError> {
    let body = GraphProto {
        node: vec![
            node("Identity", &["cond"], "cond_out"),
            node("SequenceInsert", &["carried", "t"], "grown"),
        ],
        input: vec![
            tensor_info("iter", &[]),
            tensor_info("cond", &[]),
            sequence_info("carried"),
        ],
        output: vec![tensor_info("cond_out", &[]), sequence_info("grown")],
        ..GraphProto::default()
    };
    let mut looper = node("Loop", &["trips", "", "s"], "final");
    looper.attribute = vec![AttributeProto {
        name: "body",
        g: Some(body),
        ..AttributeProto::default()
    }];
    let mut model = graph(
        looper,
        vec![sequence_info("s"), tensor_info("t", &[3])],
        sequence_info("final"),
    );
    model.initializer.push(TensorProto {
        data_type: INDEX_ID,
        int64_data: vec![trips],
        name: "trips",
        ..TensorProto::default()
    });
    let lowered = lower(&model, &sequence_of(initial))?;
    Ok(lowered.graph_outputs.len())
}

#[test]
fn loop_carries_a_sequence_through_every_iteration() {
    let grown = grown_loop_length(&[&[2], &[5]], 3).expect("loop lowers");

    assert_eq!(grown, 5);
    assert_ne!(grown, 2);
}

fn branch_of(node_def: NodeProto<'static>, output: &'static str) -> AttributeProto<'static> {
    let branch = GraphProto {
        node: vec![node_def],
        output: vec![sequence_info(output)],
        ..GraphProto::default()
    };
    AttributeProto {
        name: if output == "then_out" {
            "then_branch"
        } else {
            "else_branch"
        },
        g: Some(branch),
        ..AttributeProto::default()
    }
}

fn chosen_sequence_length(cond: i32) -> Result<usize, LowerError> {
    let mut chooser = node("If", &["cond"], "chosen");
    chooser.attribute = vec![
        branch_of(node("SequenceConstruct", &["t"], "then_out"), "then_out"),
        branch_of(
            node("SequenceConstruct", &["t", "t"], "else_out"),
            "else_out",
        ),
    ];
    let mut model = graph(
        chooser,
        vec![tensor_info("t", &[3])],
        sequence_info("chosen"),
    );
    model.initializer.push(TensorProto {
        data_type: BOOL_ID,
        int32_data: vec![cond],
        name: "cond",
        ..TensorProto::default()
    });
    let lowered = lower(&model, &NamedStructures::new())?;
    Ok(lowered.graph_outputs.len())
}

#[test]
fn if_with_a_constant_condition_yields_the_chosen_branch_sequence() {
    let taken = chosen_sequence_length(1).expect("then lowers");
    let skipped = chosen_sequence_length(0).expect("else lowers");

    assert_eq!(taken, 1);
    assert_eq!(skipped, 2);
    assert_ne!(taken, skipped);
}

fn absence_flag(structure: InputStructure) -> Option<ConstantLiteral> {
    let model = GraphProto {
        node: vec![
            node("OptionalHasElement", &["o"], "h"),
            node("Not", &["h"], "n"),
        ],
        input: vec![optional_info("o")],
        output: vec![bool_scalar_info("n")],
        ..GraphProto::default()
    };
    let mut structures = NamedStructures::new();
    structures.insert("o".to_string(), structure);
    let lowered = lower(&model, &structures).ok()?;
    let (_, data) = lowered.initializers.iter().find(|(name, _)| name == "n")?;
    data.first().copied()
}

#[test]
fn not_over_a_folded_has_element_folds_to_the_absence_flag() {
    let absent = absence_flag(InputStructure::Optional(None));
    let payload = InputStructure::Tensor(vec![2]);
    let present = absence_flag(InputStructure::Optional(Some(Box::new(payload))));

    assert_eq!(absent, Some(1.0));
    assert_eq!(present, Some(0.0));
}

fn absent_loop_outputs(trips: i64) -> Result<usize, LowerError> {
    let body = GraphProto {
        node: vec![node("Identity", &["cond"], "cond_out")],
        input: vec![
            tensor_info("iter", &[]),
            tensor_info("cond", &[]),
            optional_sequence_info("carried"),
        ],
        output: vec![
            tensor_info("cond_out", &[]),
            optional_sequence_info("carried"),
        ],
        ..GraphProto::default()
    };
    let mut looper = node("Loop", &["trips", "", "o"], "final");
    looper.attribute = vec![AttributeProto {
        name: "body",
        g: Some(body),
        ..AttributeProto::default()
    }];
    let mut model = graph(
        looper,
        vec![optional_sequence_info("o")],
        optional_sequence_info("final"),
    );
    model.initializer.push(TensorProto {
        data_type: INDEX_ID,
        int64_data: vec![trips],
        name: "trips",
        ..TensorProto::default()
    });
    let mut structures = NamedStructures::new();
    structures.insert("o".to_string(), InputStructure::Optional(None));
    Ok(lower(&model, &structures)?.graph_outputs.len())
}

#[test]
fn loop_carries_an_absent_optional_and_yields_no_output_entry() {
    let absent = absent_loop_outputs(2).expect("loop lowers");

    assert_eq!(absent, 0);
    assert_ne!(absent, 1);
}

fn if_graph_over_input_cond(structured: bool) -> GraphProto<'static> {
    let branch = |name: &'static str, output: ValueInfoProto<'static>| AttributeProto {
        name,
        g: Some(GraphProto {
            node: vec![node("Identity", &["t"], output.name)],
            output: vec![output],
            ..GraphProto::default()
        }),
        ..AttributeProto::default()
    };
    let result = |name: &'static str| match structured {
        true => sequence_info(name),
        false => tensor_info(name, &[3]),
    };
    let mut chooser = node("If", &["cond"], "chosen");
    chooser.attribute = vec![
        branch("then_branch", result("then_out")),
        branch("else_branch", result("else_out")),
    ];
    graph(
        chooser,
        vec![bool_scalar_info("cond"), tensor_info("t", &[3])],
        result("chosen"),
    )
}

#[test]
fn an_if_choosing_sequences_reads_its_condition_at_lower_time() {
    let structured = lower_time_inputs(&if_graph_over_input_cond(true));
    let tensors = lower_time_inputs(&if_graph_over_input_cond(false));

    assert!(structured.contains("cond"), "{structured:?}");
    assert!(!tensors.contains("cond"), "{tensors:?}");
}

fn sequence_at_shapes(position: i64) -> Result<Vec<Vec<u64>>, LowerError> {
    let model = with_position(
        graph(
            node("SequenceAt", &["s", "position"], "r"),
            vec![sequence_info("s")],
            tensor_info("r", &[]),
        ),
        position,
    );
    let structures = sequence_of(&[&[2], &[5], &[7]]);
    lower(&model, &structures).map(|lowered| output_shapes(&lowered))
}

#[test]
fn sequence_at_picks_the_element_and_wraps_a_negative_position() {
    let front = sequence_at_shapes(0).expect("front lowers");
    let wrapped = sequence_at_shapes(-2).expect("negative lowers");

    assert_eq!(front, vec![vec![2]]);
    assert_eq!(wrapped, vec![vec![5]]);
    assert_ne!(wrapped, vec![vec![7]]);
}

fn sequence_erase_shapes(position: Option<i64>) -> Result<Vec<Vec<u64>>, LowerError> {
    let inputs = if position.is_some() {
        vec!["s", "position"]
    } else {
        vec!["s"]
    };
    let mut model = graph(
        node("SequenceErase", &inputs, "r"),
        vec![sequence_info("s")],
        sequence_info("r"),
    );
    if let Some(value) = position {
        model = with_position(model, value);
    }
    let structures = sequence_of(&[&[2], &[5], &[7]]);
    lower(&model, &structures).map(|lowered| output_shapes(&lowered))
}

#[test]
fn sequence_erase_drops_the_position_and_defaults_to_the_end() {
    let middle = sequence_erase_shapes(Some(1)).expect("position lowers");
    let last = sequence_erase_shapes(None).expect("default lowers");
    let wrapped = sequence_erase_shapes(Some(-3)).expect("negative lowers");

    assert_eq!(middle, vec![vec![2], vec![7]]);
    assert_eq!(last, vec![vec![2], vec![5]]);
    assert_eq!(wrapped, vec![vec![5], vec![7]]);
    assert_ne!(middle, last);
}

#[test]
fn sequence_erase_past_the_end_is_refused_with_the_length() {
    let refusal = sequence_erase_shapes(Some(3)).expect_err("3 is out of range");

    assert!(refusal.to_string().contains("3 elements"), "{refusal}");
}

fn concat_from_shapes(
    shapes: &[&[u64]],
    axis: i64,
    new_axis: i64,
) -> Result<Vec<Vec<u64>>, LowerError> {
    let mut joiner = node("ConcatFromSequence", &["s"], "r");
    joiner.attribute = vec![
        int_attribute("axis", axis),
        int_attribute("new_axis", new_axis),
    ];
    let model = graph(joiner, vec![sequence_info("s")], tensor_info("r", &[]));
    lower(&model, &sequence_of(shapes)).map(|lowered| output_shapes(&lowered))
}

#[test]
fn concat_from_sequence_joins_along_the_axis() {
    let joined = concat_from_shapes(&[&[2, 3], &[2, 5]], 1, 0).expect("concat lowers");
    let negative = concat_from_shapes(&[&[2, 3], &[2, 5]], -1, 0).expect("negative lowers");

    assert_eq!(joined, vec![vec![2, 8]]);
    assert_eq!(negative, joined);
    assert_ne!(joined, vec![vec![4, 3]]);
}

#[test]
fn concat_from_sequence_with_a_new_axis_stacks_the_elements() {
    let stacked = concat_from_shapes(&[&[2, 3], &[2, 3], &[2, 3]], 0, 1).expect("stack lowers");
    let inner = concat_from_shapes(&[&[2, 3], &[2, 3]], -1, 1).expect("negative stack lowers");

    assert_eq!(stacked, vec![vec![3, 2, 3]]);
    assert_eq!(inner, vec![vec![2, 3, 2]]);
    assert_ne!(stacked, vec![vec![2, 2, 3]]);
}

#[test]
fn concat_from_sequence_of_nothing_is_refused_by_name() {
    let refusal = concat_from_shapes(&[], 0, 0).expect_err("empty sequence");

    assert!(
        refusal.to_string().contains("ConcatFromSequence"),
        "{refusal}"
    );
}

fn add_body() -> AttributeProto<'static> {
    let body = GraphProto {
        node: vec![node("Add", &["left", "right"], "total")],
        input: vec![tensor_info("left", &[]), tensor_info("right", &[])],
        output: vec![tensor_info("total", &[])],
        ..GraphProto::default()
    };
    AttributeProto {
        name: "body",
        g: Some(body),
        ..AttributeProto::default()
    }
}

fn map_add_shapes(
    sequence: &[&[u64]],
    other: Option<&[&[u64]]>,
) -> Result<Vec<Vec<u64>>, LowerError> {
    let second = if other.is_some() { "t" } else { "x" };
    let mut mapper = node("SequenceMap", &["s", second], "r");
    mapper.attribute = vec![add_body()];
    let mut inputs = vec![sequence_info("s")];
    let mut structures = sequence_of(sequence);
    match other {
        Some(shapes) => {
            inputs.push(sequence_info("t"));
            let shapes = shapes.iter().map(|shape| shape.to_vec()).collect();
            structures.insert("t".to_string(), InputStructure::Sequence(shapes));
        }
        None => inputs.push(tensor_info("x", &[2])),
    }
    let model = graph(mapper, inputs, sequence_info("r"));
    lower(&model, &structures).map(|lowered| output_shapes(&lowered))
}

#[test]
fn sequence_map_lowers_its_body_once_per_element_of_two_sequences() {
    let added = map_add_shapes(&[&[2], &[3]], Some(&[&[2], &[3]])).expect("map lowers");

    assert_eq!(added, vec![vec![2], vec![3]]);
    assert_ne!(added, vec![vec![2]]);
}

fn element_typed_sequence_info(name: &'static str, element: i32) -> ValueInfoProto<'static> {
    let mut info = tensor_info(name, &[]);
    if let Some(TypeValue::Tensor(tensor)) = info.r#type.as_mut().and_then(|t| t.value.as_mut()) {
        tensor.elem_type = element;
    }
    ValueInfoProto {
        name,
        r#type: Some(TypeProto {
            value: Some(TypeValue::Sequence(Box::new(
                info.r#type.take().unwrap_or_default(),
            ))),
            denotation: "",
        }),
        ..ValueInfoProto::default()
    }
}

fn shape_map_model(output: ValueInfoProto<'static>) -> GraphProto<'static> {
    let body = GraphProto {
        node: vec![node("Shape", &["left"], "dims")],
        input: vec![tensor_info("left", &[])],
        output: vec![tensor_info("dims", &[])],
        ..GraphProto::default()
    };
    let mut mapper = node("SequenceMap", &["s"], "r");
    mapper.attribute = vec![AttributeProto {
        name: "body",
        g: Some(body),
        ..AttributeProto::default()
    }];
    graph(mapper, vec![sequence_info("s")], output)
}

fn mapped_shape_data() -> Result<Vec<Vec<ConstantLiteral>>, LowerError> {
    let model = shape_map_model(sequence_info("r"));
    let lowered = lower(&model, &sequence_of(&[&[2, 3], &[4]]))?;
    Ok(lowered
        .initializers
        .iter()
        .filter(|(name, _)| name.starts_with("dims"))
        .map(|(_, data)| data.clone())
        .collect())
}

#[test]
fn sequence_map_gives_each_element_the_shape_of_its_own_input() {
    let data = mapped_shape_data().expect("map lowers");

    assert_eq!(data, vec![vec![2.0, 3.0], vec![4.0]]);
    assert_ne!(data[0], data[1]);
}

fn mapped_shape_element_dtype(element: i32) -> Option<String> {
    let model = shape_map_model(element_typed_sequence_info("r", element));
    let lowered = lower(&model, &sequence_of(&[&[2, 3], &[4]])).ok()?;
    let (_, output) = lowered.graph_outputs.first()?;
    Some(format!("{:?}", lowered.program[output.0 as usize].dtype()))
}

#[test]
fn sequence_elements_take_the_element_type_the_output_declares() {
    let declared_index = mapped_shape_element_dtype(INDEX_ID).expect("index sequence lowers");
    let declared_input = mapped_shape_element_dtype(ELEMENT_ID).expect("input sequence lowers");

    assert_ne!(declared_index, declared_input);
}

#[test]
fn sequence_map_passes_a_tensor_input_to_every_iteration() {
    let added = map_add_shapes(&[&[2], &[2], &[2]], None).expect("map lowers");

    assert_eq!(added, vec![vec![2]; 3]);
    assert_ne!(added.len(), 2);
}

#[test]
fn sequence_map_over_sequences_of_unequal_length_is_refused_with_both_lengths() {
    let refusal = map_add_shapes(&[&[2], &[3]], Some(&[&[2]])).expect_err("2 against 1");

    let message = refusal.to_string();
    assert!(message.contains("2 then 1"), "{message}");
}

#[test]
fn sequence_at_past_the_end_is_refused_with_the_length() {
    let refusal = sequence_at_shapes(3).expect_err("3 is out of range");

    assert!(refusal.to_string().contains("3 elements"), "{refusal}");
}
