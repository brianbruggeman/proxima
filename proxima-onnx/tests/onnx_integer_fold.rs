//! Integer elementwise ops over lower-time constants fold at lower time: the
//! `Shape`-derived arithmetic a `CenterCropPad` function body computes its
//! pads and crop bounds with. Values are int64, the type those graphs use;
//! each case has a control that alters the expected value and must differ.

use std::collections::BTreeMap;
use std::error::Error;

use proxima_onnx::lower::{
    NamedTensors, lower_graph, lower_graph_pinned_with_values, lower_time_inputs,
};
use proxima_onnx::messages::{
    AttributeProto, GraphProto, NodeProto, TensorProto, TypeProto, TypeProtoTensor, TypeValue,
    ValueInfoProto,
};
use proxima_tensor::cpu::evaluate_named;
use proxima_tensor::op::ConstantLiteral;

type TestResult = Result<(), Box<dyn Error>>;

fn int64_tensor(name: &'static str, data: &[i64]) -> TensorProto<'static> {
    TensorProto {
        dims: vec![data.len() as i64],
        data_type: 7,
        int64_data: data.to_vec(),
        name,
        ..TensorProto::default()
    }
}

fn fold_ints(
    op_type: &'static str,
    operands: &[(&'static str, &[i64])],
) -> Result<Vec<ConstantLiteral>, Box<dyn Error>> {
    fold_ints_attributed(op_type, operands, vec![])
}

fn fold_ints_attributed(
    op_type: &'static str,
    operands: &[(&'static str, &[i64])],
    attribute: Vec<AttributeProto<'static>>,
) -> Result<Vec<ConstantLiteral>, Box<dyn Error>> {
    let node = NodeProto {
        input: operands.iter().map(|(name, _)| *name).collect(),
        output: vec!["y"],
        op_type,
        name: op_type,
        attribute,
        ..NodeProto::default()
    };
    let graph = GraphProto {
        node: vec![node],
        name: "integer_fold",
        initializer: operands
            .iter()
            .map(|(name, data)| int64_tensor(name, data))
            .collect(),
        output: vec![ValueInfoProto {
            name: "y",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    };
    let lowered = lower_graph(&graph)?;
    let found = lowered.initializers.iter().find(|(name, _)| name == "y");
    let (_, data) =
        found.ok_or("the folded output is not materialized as the graph output leaf")?;
    Ok(data.clone())
}

fn fold_of(
    op_type: &'static str,
    operands: [(&'static str, &[i64]); 2],
) -> Result<Vec<ConstantLiteral>, Box<dyn Error>> {
    fold_of_attributed(op_type, operands, vec![])
}

fn fold_of_attributed(
    op_type: &'static str,
    operands: [(&'static str, &[i64]); 2],
    attribute: Vec<AttributeProto<'static>>,
) -> Result<Vec<ConstantLiteral>, Box<dyn Error>> {
    let node = NodeProto {
        input: vec![operands[0].0, operands[1].0],
        output: vec!["y"],
        op_type,
        name: op_type,
        attribute,
        ..NodeProto::default()
    };
    let graph = GraphProto {
        node: vec![node],
        name: "integer_fold",
        initializer: operands
            .iter()
            .map(|(name, data)| int64_tensor(name, data))
            .collect(),
        output: vec![ValueInfoProto {
            name: "y",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    };
    let lowered = lower_graph(&graph)?;
    let found = lowered.initializers.iter().find(|(name, _)| name == "y");
    let (_, data) =
        found.ok_or("the folded output is not materialized as the graph output leaf")?;
    Ok(data.clone())
}

#[test]
fn sub_folds_a_padded_shape_minus_the_input_shape() -> TestResult {
    let folded = fold_of("Sub", [("padded", &[8, 6]), ("shape", &[5, 6])])?;

    assert_eq!(folded, [3.0, 0.0]);
    assert_ne!(
        folded,
        [3.0, 1.0],
        "control: an altered expectation differs"
    );
    Ok(())
}

#[test]
fn sub_folds_to_a_negative_crop_amount() -> TestResult {
    let folded = fold_of("Sub", [("target", &[2, 4]), ("shape", &[7, 4])])?;

    assert_eq!(folded, [-5.0, 0.0]);
    assert_ne!(folded, [5.0, 0.0], "control: the sign is kept");
    Ok(())
}

#[test]
fn div_folds_the_even_split_of_a_pad_amount() -> TestResult {
    let folded = fold_of("Div", [("pad_amount", &[4, 2]), ("two", &[2])])?;

    assert_eq!(folded, [2.0, 1.0]);
    assert_ne!(
        folded,
        [2.0, 2.0],
        "control: an altered expectation differs"
    );
    Ok(())
}

#[test]
fn div_truncates_toward_zero_for_negative_operands() -> TestResult {
    let folded = fold_of("Div", [("amount", &[-5, 5, -4]), ("two", &[2])])?;

    assert_eq!(folded, [-2.0, 2.0, -2.0]);
    assert_ne!(
        folded,
        [-3.0, 2.0, -2.0],
        "control: floor division would give -3"
    );
    Ok(())
}

#[test]
fn div_by_zero_is_a_lowering_error_not_a_fold() {
    let error = fold_of("Div", [("amount", &[4]), ("zero", &[0])]);

    assert!(error.is_err(), "a zero divisor has no integer result");
}

fn fmod_attribute(value: i64) -> AttributeProto<'static> {
    AttributeProto {
        name: "fmod",
        i: value,
        ..AttributeProto::default()
    }
}

fn to_attribute(value: i64) -> AttributeProto<'static> {
    AttributeProto {
        name: "to",
        i: value,
        ..AttributeProto::default()
    }
}

#[test]
fn mod_fmod_zero_takes_the_divisors_sign() -> TestResult {
    let folded = fold_of_attributed(
        "Mod",
        [
            ("x", &[-4, 7, 5, 4, -7, 8]),
            ("divisor", &[2, -3, 8, -2, 3, 5]),
        ],
        vec![fmod_attribute(0)],
    )?;

    assert_eq!(folded, [0.0, -2.0, 5.0, 0.0, 2.0, 3.0]);
    assert_ne!(
        folded,
        [0.0, 1.0, 5.0, 0.0, -1.0, 3.0],
        "control: fmod=1 would take the dividend's sign"
    );
    Ok(())
}

#[test]
fn mod_fmod_one_takes_the_dividends_sign() -> TestResult {
    let folded = fold_of_attributed(
        "Mod",
        [
            ("x", &[-4, 7, 5, 4, -7, 8]),
            ("divisor", &[2, -3, 8, -2, 3, 5]),
        ],
        vec![fmod_attribute(1)],
    )?;

    assert_eq!(folded, [0.0, 1.0, 5.0, 0.0, -1.0, 3.0]);
    assert_ne!(
        folded,
        [0.0, -2.0, 5.0, 0.0, 2.0, 3.0],
        "control: fmod=0 would take the divisor's sign"
    );
    Ok(())
}

#[test]
fn mod_by_zero_is_a_lowering_error_not_a_fold() {
    let error = fold_of_attributed(
        "Mod",
        [("amount", &[4]), ("zero", &[0])],
        vec![fmod_attribute(0)],
    );

    assert!(error.is_err(), "a zero divisor has no integer result");
}

#[test]
fn equal_folds_matching_shape_extents_to_one_and_mismatch_to_zero() -> TestResult {
    let folded = fold_of("Equal", [("lhs", &[3, 4, 5]), ("rhs", &[3, 7, 5])])?;

    assert_eq!(folded, [1.0, 0.0, 1.0]);
    assert_ne!(
        folded,
        [0.0, 1.0, 0.0],
        "control: an inverted expectation differs"
    );
    Ok(())
}

#[test]
fn less_folds_a_shape_extent_comparison_elementwise() -> TestResult {
    let folded = fold_of("Less", [("lhs", &[1, 5, 3]), ("rhs", &[4, 5, 2])])?;

    assert_eq!(folded, [1.0, 0.0, 0.0]);
    assert_ne!(
        folded,
        [0.0, 1.0, 1.0],
        "control: an altered expectation differs"
    );
    Ok(())
}

#[test]
fn greater_folds_to_the_strict_comparison_not_equality() -> TestResult {
    let folded = fold_of("Greater", [("lhs", &[1, 5, 3]), ("rhs", &[4, 5, 2])])?;

    assert_eq!(folded, [0.0, 0.0, 1.0]);
    assert_ne!(folded, [0.0, 1.0, 1.0], "control: equal is not greater");
    Ok(())
}

#[test]
fn not_flips_a_zero_one_constant() -> TestResult {
    let folded = fold_ints("Not", &[("flag", &[1, 0])])?;

    assert_eq!(folded, [0.0, 1.0]);
    assert_ne!(folded, [1.0, 0.0], "control: the input itself differs");
    Ok(())
}

#[test]
fn neg_folds_an_axis_into_the_reduced_axis_count() -> TestResult {
    let folded = fold_ints("Neg", &[("axis", &[-1, 2, 0])])?;

    assert_eq!(folded, [1.0, -2.0, 0.0]);
    assert_ne!(
        folded,
        [-1.0, 2.0, 0.0],
        "control: the input itself differs"
    );
    Ok(())
}

#[test]
fn neg_of_the_smallest_integer_does_not_fold() {
    let live = fold_ints("Neg", &[("axis", &[i64::MIN])]);

    assert!(
        live.is_err(),
        "negating the minimum overflows, so it stays live"
    );
    let folded = fold_ints("Neg", &[("axis", &[i64::MIN / 2])]);
    assert!(folded.is_ok(), "control: a value in range folds");
}

#[test]
fn and_folds_two_zero_one_constants_elementwise() -> TestResult {
    let folded = fold_ints("And", &[("lhs", &[1, 0, 1]), ("rhs", &[1, 1, 0])])?;

    assert_eq!(folded, [1.0, 0.0, 0.0]);
    assert_ne!(
        folded,
        [1.0, 1.0, 0.0],
        "control: or would give the other value"
    );
    Ok(())
}

#[test]
fn or_folds_two_zero_one_constants_elementwise() -> TestResult {
    let folded = fold_ints("Or", &[("lhs", &[1, 0, 1]), ("rhs", &[1, 1, 0])])?;

    assert_eq!(folded, [1.0, 1.0, 1.0]);
    assert_ne!(
        folded,
        [1.0, 0.0, 0.0],
        "control: and would give the other value"
    );
    Ok(())
}

#[test]
fn not_of_a_non_zero_one_value_does_not_fold() {
    let live = fold_ints("Not", &[("flag", &[2])]);

    assert!(live.is_err(), "Not only folds 0/1 operands");
    let folded = fold_ints("Not", &[("flag", &[0])]);
    assert!(folded.is_ok(), "control: a 0 operand folds");
}

#[test]
fn a_comparison_result_feeds_logic_as_zero_one() -> TestResult {
    let nodes = vec![
        chain_node("Equal", &["lhs", "rhs"], "same", vec![]),
        chain_node("And", &["same", "other"], "y", vec![]),
    ];
    let graph = GraphProto {
        node: nodes,
        name: "comparison_logic",
        initializer: vec![
            int64_tensor("lhs", &[3, 5]),
            int64_tensor("rhs", &[3, 7]),
            int64_tensor("other", &[1, 1]),
        ],
        output: vec![ValueInfoProto {
            name: "y",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    };

    let lowered = lower_graph(&graph)?;

    let found = lowered.initializers.iter().find(|(name, _)| name == "y");
    let (_, data) = found.ok_or("Equal then And did not fold")?;
    assert_eq!(data, &[1.0, 0.0]);
    assert_ne!(
        data,
        &[1.0, 1.0],
        "control: the Equal mismatch must reach And"
    );
    Ok(())
}

#[test]
fn where_selects_x_or_y_per_element_by_a_zero_one_condition() -> TestResult {
    let folded = fold_ints(
        "Where",
        &[("cond", &[1, 0, 1]), ("x", &[5, 6, 7]), ("z", &[8, 9, 10])],
    )?;

    assert_eq!(folded, [5.0, 9.0, 7.0]);
    assert_ne!(folded, [8.0, 6.0, 10.0], "control: the branches swapped");
    Ok(())
}

#[test]
fn comparison_logic_and_where_fold_one_attention_gqa_shape_chain() -> TestResult {
    // heads != kv_heads and heads % kv_heads == 0 pick heads / kv_heads, else 1
    let nodes = vec![
        chain_node("Equal", &["heads", "kv_heads"], "same", vec![]),
        chain_node("Not", &["same"], "gqa1", vec![]),
        chain_node("Div", &["heads", "kv_heads"], "divided", vec![]),
        chain_node("Mod", &["heads", "kv_heads"], "remainder", vec![]),
        chain_node("Equal", &["remainder", "zero"], "gqa2", vec![]),
        chain_node("And", &["gqa1", "gqa2"], "gqa", vec![]),
        chain_node("Where", &["gqa", "divided", "one"], "interleave", vec![]),
    ];
    let graph = GraphProto {
        node: nodes,
        name: "attention_gqa_shape",
        initializer: vec![
            int64_tensor("heads", &[4]),
            int64_tensor("kv_heads", &[2]),
            int64_tensor("zero", &[0]),
            int64_tensor("one", &[1]),
        ],
        output: vec![ValueInfoProto {
            name: "interleave",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    };

    let lowered = lower_graph(&graph)?;

    let found = lowered
        .initializers
        .iter()
        .find(|(name, _)| name == "interleave");
    let (_, data) = found.ok_or("the GQA shape chain did not fold")?;
    assert_eq!(data, &[2.0]);
    assert_ne!(
        data,
        &[1.0],
        "control: evenly dividing heads pick the quotient, not one"
    );
    Ok(())
}

#[test]
fn cast_folds_an_integer_constant_to_another_integer_type() -> TestResult {
    let folded = fold_ints_attributed("Cast", &[("value", &[4, 5])], vec![to_attribute(7)])?;

    assert_eq!(folded, [4.0, 5.0]);
    assert_ne!(folded, [0.0, 5.0], "control: the values are kept");
    Ok(())
}

#[test]
fn a_cast_folds_only_where_its_identity_read_is_exact() {
    let live = fold_ints_attributed("Cast", &[("value", &[4, 5])], vec![to_attribute(10)]);

    assert!(
        live.is_err(),
        "a cast whose target cannot hold the fold store's values exactly does not fold"
    );
    let folded = fold_ints_attributed("Cast", &[("value", &[4, 5])], vec![to_attribute(7)]);
    assert!(folded.is_ok(), "control: an integer target folds");
    let native = fold_ints_attributed("Cast", &[("value", &[4, 5])], vec![to_attribute(1)]);
    assert!(native.is_ok(), "control: the fold store's own target folds");
}

#[test]
fn the_attention_gqa_chain_folds_with_the_div_cast_in_place() -> TestResult {
    let nodes = vec![
        chain_node("Equal", &["heads", "kv_heads"], "same", vec![]),
        chain_node("Not", &["same"], "gqa1", vec![]),
        chain_node("Div", &["heads", "kv_heads"], "divided", vec![]),
        chain_node("Cast", &["divided"], "idiv", vec![to_attribute(7)]),
        chain_node("Mod", &["heads", "kv_heads"], "remainder", vec![]),
        chain_node("Equal", &["remainder", "zero"], "gqa2", vec![]),
        chain_node("And", &["gqa1", "gqa2"], "gqa", vec![]),
        chain_node("Where", &["gqa", "idiv", "one"], "interleave", vec![]),
    ];
    let graph = GraphProto {
        node: nodes,
        name: "attention_gqa_cast_shape",
        initializer: vec![
            int64_tensor("heads", &[4]),
            int64_tensor("kv_heads", &[2]),
            int64_tensor("zero", &[0]),
            int64_tensor("one", &[1]),
        ],
        output: vec![ValueInfoProto {
            name: "interleave",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    };

    let lowered = lower_graph(&graph)?;

    let found = lowered
        .initializers
        .iter()
        .find(|(name, _)| name == "interleave");
    let (_, data) = found.ok_or("the GQA cast chain did not fold")?;
    assert_eq!(data, &[2.0]);
    assert_ne!(data, &[1.0], "control: the cast keeps the quotient");
    Ok(())
}

#[test]
fn max_folds_elementwise_to_the_larger_extent_per_axis() -> TestResult {
    let folded = fold_of("Max", [("target", &[3, 6, 2]), ("shape", &[5, 4, 2])])?;

    assert_eq!(folded, [5.0, 6.0, 2.0]);
    assert_ne!(
        folded,
        [5.0, 4.0, 2.0],
        "control: the second operand alone differs"
    );
    Ok(())
}

#[test]
fn max_keeps_a_negative_value_over_a_smaller_one() -> TestResult {
    let folded = fold_of("Max", [("lhs", &[-7, -1]), ("rhs", &[-9, -3])])?;

    assert_eq!(folded, [-7.0, -1.0]);
    assert_ne!(
        folded,
        [-9.0, -3.0],
        "control: min would give the other operand"
    );
    Ok(())
}

#[test]
fn add_folds_a_crop_start_and_its_extent_into_an_end() -> TestResult {
    let folded = fold_of("Add", [("start", &[1, 2]), ("extent", &[4, 3])])?;

    assert_eq!(folded, [5.0, 5.0]);
    assert_ne!(
        folded,
        [5.0, 6.0],
        "control: an altered expectation differs"
    );
    Ok(())
}

#[test]
fn add_folds_across_a_negative_operand() -> TestResult {
    let folded = fold_of("Add", [("lhs", &[-3, 4]), ("rhs", &[1])])?;

    assert_eq!(folded, [-2.0, 5.0]);
    assert_ne!(
        folded,
        [-4.0, 5.0],
        "control: the single element broadcasts with its sign"
    );
    Ok(())
}

fn chain_node(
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

fn constant_node(output: &'static str, data: &[i64]) -> NodeProto<'static> {
    NodeProto {
        input: Vec::new(),
        output: vec![output],
        op_type: "Constant",
        name: "Constant",
        attribute: vec![AttributeProto {
            name: "value",
            t: Some(int64_tensor("", data)),
            ..AttributeProto::default()
        }],
        ..NodeProto::default()
    }
}

fn image() -> TensorProto<'static> {
    TensorProto {
        dims: vec![3],
        data_type: 1,
        float_data: vec![1.0, 2.0, 3.0],
        name: "x",
        ..TensorProto::default()
    }
}

// the pads chain a CenterCropPad function body computes: pad = max(target, shape(x)) - shape(x), split in two
fn centre_pad_graph() -> GraphProto<'static> {
    let axis = AttributeProto {
        name: "axis",
        i: 0,
        ..AttributeProto::default()
    };
    let value_info = |name, elem_type| ValueInfoProto {
        name,
        r#type: Some(TypeProto {
            value: Some(TypeValue::Tensor(TypeProtoTensor {
                elem_type,
                shape: None,
            })),
            ..TypeProto::default()
        }),
        ..ValueInfoProto::default()
    };
    GraphProto {
        node: vec![
            chain_node("Shape", &["x"], "x_shape", vec![]),
            chain_node("Max", &["target", "x_shape"], "padded", vec![]),
            chain_node("Sub", &["padded", "x_shape"], "amount", vec![]),
            chain_node("Div", &["amount", "two"], "head", vec![]),
            chain_node("Sub", &["amount", "head"], "tail", vec![]),
            chain_node("Concat", &["head", "tail"], "pads", vec![axis]),
            chain_node("Pad", &["x", "pads"], "y", vec![]),
        ],
        name: "centre_pad",
        initializer: vec![int64_tensor("two", &[2]), image()],
        input: vec![value_info("target", 7)],
        output: vec![value_info("y", image().data_type)],
        ..GraphProto::default()
    }
}

#[test]
fn a_graph_input_feeding_only_a_fold_chain_into_pads_is_pinned_by_value() -> TestResult {
    let graph = centre_pad_graph();

    let pinned = lower_time_inputs(&graph);

    assert_eq!(pinned.into_iter().collect::<Vec<_>>(), ["target"]);
    Ok(())
}

// the window `_expanded` body: `size` cast to float, then read by `Range`'s limit
fn window_cast_graph() -> GraphProto<'static> {
    let to_float = AttributeProto {
        name: "to",
        i: 1,
        ..AttributeProto::default()
    };
    let to_float_type = to_float.i as i32;
    let float_constant = |name: &'static str, value: ConstantLiteral| NodeProto {
        output: vec![name],
        op_type: "Constant",
        name,
        attribute: vec![AttributeProto {
            name: "value",
            t: Some(TensorProto {
                data_type: 1,
                float_data: vec![value],
                name,
                ..TensorProto::default()
            }),
            ..AttributeProto::default()
        }],
        ..NodeProto::default()
    };
    let value_info = |name, elem_type| ValueInfoProto {
        name,
        r#type: Some(TypeProto {
            value: Some(TypeValue::Tensor(TypeProtoTensor {
                elem_type,
                shape: None,
            })),
            ..TypeProto::default()
        }),
        ..ValueInfoProto::default()
    };
    GraphProto {
        node: vec![
            float_constant("zero", 0.0),
            float_constant("one", 1.0),
            chain_node("Cast", &["size"], "fp", vec![to_float]),
            chain_node("Range", &["zero", "fp", "one"], "y", vec![]),
        ],
        name: "window_cast",
        input: vec![value_info("size", 7)],
        output: vec![value_info("y", to_float_type)],
        ..GraphProto::default()
    }
}

#[test]
fn a_size_casted_to_float_for_a_range_is_pinned_and_folds() -> TestResult {
    let graph = window_cast_graph();

    let pinned = lower_time_inputs(&graph);
    assert_eq!(
        pinned.into_iter().collect::<Vec<_>>(),
        ["size"],
        "the casted size feeding a Range limit is a lower-time input"
    );

    let pinned = NamedTensors::from([("size".to_string(), vec![4.0])]);
    let lowered = lower_graph_pinned_with_values(&graph, &BTreeMap::new(), &pinned)?;
    let named: Vec<(&str, &[ConstantLiteral])> = lowered
        .initializers
        .iter()
        .map(|(name, data)| (name.as_str(), data.as_slice()))
        .collect();
    let output = lowered.graph_outputs[0].1;
    let evaluated = evaluate_named(&lowered.program, &[], &named, &[output])?;

    let (data, _shape) = evaluated.get(output).ok_or("the range output is absent")?;
    assert_eq!(data, [0.0, 1.0, 2.0, 3.0]);
    assert_ne!(data, [0.0, 1.0, 2.0, 4.0], "control: the last step differs");
    Ok(())
}

#[test]
fn pad_amounts_computed_from_shape_arithmetic_pad_the_input_evenly() -> TestResult {
    let graph = centre_pad_graph();
    let pinned = NamedTensors::from([("target".to_string(), vec![6.0])]);

    let lowered = lower_graph_pinned_with_values(&graph, &BTreeMap::new(), &pinned)?;
    let named: Vec<(&str, &[ConstantLiteral])> = lowered
        .initializers
        .iter()
        .map(|(name, data)| (name.as_str(), data.as_slice()))
        .collect();
    let output = lowered.graph_outputs[0].1;
    let evaluated = evaluate_named(&lowered.program, &[], &named, &[output])?;

    let (data, _shape) = evaluated.get(output).ok_or("the padded output is absent")?;
    assert_eq!(data, [0.0, 1.0, 2.0, 3.0, 0.0, 0.0]);
    assert_ne!(
        data,
        [0.0, 0.0, 1.0, 2.0, 3.0, 0.0],
        "control: the odd element goes to the tail"
    );
    Ok(())
}

#[test]
fn a_gathered_shape_keeps_its_integer_type_so_arithmetic_on_it_folds() -> TestResult {
    let nodes = vec![
        chain_node("Shape", &["x"], "extents", vec![]),
        chain_node("Gather", &["extents", "axes"], "picked", vec![]),
        chain_node("Sub", &["picked", "one"], "y", vec![]),
    ];
    let cube = TensorProto {
        dims: vec![2, 3, 4],
        data_type: 1,
        float_data: vec![0.0; 24],
        name: "x",
        ..TensorProto::default()
    };
    let graph = GraphProto {
        node: nodes,
        name: "gathered_shape",
        initializer: vec![
            cube,
            int64_tensor("axes", &[1, 2]),
            int64_tensor("one", &[1]),
        ],
        output: vec![ValueInfoProto {
            name: "y",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    };

    let lowered = lower_graph(&graph)?;

    let found = lowered.initializers.iter().find(|(name, _)| name == "y");
    let (_, data) = found.ok_or("Sub over the gathered shape did not fold")?;
    assert_eq!(data, &[2.0, 3.0]);
    assert_ne!(data, &[3.0, 4.0], "control: the subtraction is applied");
    Ok(())
}

const LAST_EXACT: i64 = 16_777_216;

#[test]
fn add_folds_a_result_the_literal_holds_exactly() -> TestResult {
    let folded = fold_of("Add", [("lhs", &[LAST_EXACT - 1]), ("rhs", &[1])])?;

    assert_eq!(folded.len(), 1);
    assert_eq!(folded, [LAST_EXACT as ConstantLiteral]);
    assert_ne!(
        folded,
        [(LAST_EXACT - 1) as ConstantLiteral],
        "control: the sum is applied"
    );
    Ok(())
}

#[test]
fn add_refuses_a_result_the_literal_would_round() {
    let live = fold_of("Add", [("lhs", &[LAST_EXACT]), ("rhs", &[1])]);

    let message = live.expect_err("2^24 + 1 is not representable, so the node is not folded");
    assert!(
        message.to_string().contains("not materialized"),
        "{message}"
    );
    let exact = fold_of("Add", [("lhs", &[LAST_EXACT - 1]), ("rhs", &[1])]);
    assert!(exact.is_ok(), "control: the neighbouring sum folds");
}

fn reshaped_by_concat_of_constants(head: i64, tail: i64) -> Result<Vec<u64>, Box<dyn Error>> {
    let axis = AttributeProto {
        name: "axis",
        i: 0,
        ..AttributeProto::default()
    };
    let six_elements = TensorProto {
        dims: vec![6],
        data_type: 1,
        float_data: vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        name: "x",
        ..TensorProto::default()
    };
    let graph = GraphProto {
        node: vec![
            constant_node("head", &[head]),
            constant_node("tail", &[tail]),
            chain_node("Concat", &["head", "tail"], "dims", vec![axis]),
            chain_node("Reshape", &["x", "dims"], "y", vec![]),
        ],
        name: "concat_constants_reshape",
        initializer: vec![six_elements],
        output: vec![ValueInfoProto {
            name: "y",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    };
    let lowered = lower_graph(&graph)?;
    let named: Vec<(&str, &[ConstantLiteral])> = lowered
        .initializers
        .iter()
        .map(|(name, data)| (name.as_str(), data.as_slice()))
        .collect();
    let output = lowered.graph_outputs[0].1;
    let evaluated = evaluate_named(&lowered.program, &[], &named, &[output])?;
    let (_, shape) = evaluated
        .get(output)
        .ok_or("the reshaped output is absent")?;
    Ok(shape.to_vec())
}

#[test]
fn a_concat_of_uniform_constants_supplies_the_target_shape_of_a_reshape() -> TestResult {
    let shape = reshaped_by_concat_of_constants(2, 3)?;

    assert_eq!(shape, [2, 3]);
    assert_ne!(shape, [3, 2], "control: the operand order is kept");
    assert_eq!(reshaped_by_concat_of_constants(3, 2)?, [3, 2]);
    Ok(())
}

fn reshaped_by_sliced_shape(window: (i64, i64), tail: i64) -> Result<Vec<u64>, Box<dyn Error>> {
    let axis = AttributeProto {
        name: "axis",
        i: 0,
        ..AttributeProto::default()
    };
    let matrix = TensorProto {
        dims: vec![2, 3],
        data_type: 1,
        float_data: vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        name: "matrix",
        ..TensorProto::default()
    };
    let flat = TensorProto {
        dims: vec![6],
        data_type: 1,
        float_data: vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        name: "flat",
        ..TensorProto::default()
    };
    let graph = GraphProto {
        node: vec![
            chain_node("Shape", &["matrix"], "extents", vec![]),
            chain_node("Size", &["extents"], "rank", vec![]),
            constant_node("from", &[window.0]),
            constant_node("upto", &[window.1]),
            chain_node("Slice", &["extents", "from", "upto"], "head", vec![]),
            constant_node("tail", &[tail]),
            chain_node("Concat", &["head", "tail"], "dims", vec![axis]),
            chain_node("Reshape", &["flat", "dims"], "y", vec![]),
        ],
        name: "sliced_shape_reshape",
        initializer: vec![matrix, flat],
        output: vec![ValueInfoProto {
            name: "y",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    };
    let lowered = lower_graph(&graph)?;
    let named: Vec<(&str, &[ConstantLiteral])> = lowered
        .initializers
        .iter()
        .map(|(name, data)| (name.as_str(), data.as_slice()))
        .collect();
    let output = lowered.graph_outputs[0].1;
    let evaluated = evaluate_named(&lowered.program, &[], &named, &[output])?;
    let (_, shape) = evaluated
        .get(output)
        .ok_or("the reshaped output is absent")?;
    Ok(shape.to_vec())
}

#[test]
fn a_sliced_shape_concatenated_with_a_constant_supplies_the_target_shape_of_a_reshape() -> TestResult
{
    let leading = reshaped_by_sliced_shape((0, 1), 3)?;
    let trailing = reshaped_by_sliced_shape((1, 2), 2)?;

    assert_eq!(leading, [2, 3]);
    assert_ne!(leading, [3, 2], "control: the leading extent is kept");
    assert_eq!(trailing, [3, 2]);
    Ok(())
}

fn size_of_shape_less_one(extents: &[u64]) -> Result<Vec<ConstantLiteral>, Box<dyn Error>> {
    let cube = TensorProto {
        dims: extents.iter().map(|&extent| extent as i64).collect(),
        data_type: 1,
        float_data: vec![0.0; extents.iter().product::<u64>() as usize],
        name: "x",
        ..TensorProto::default()
    };
    let graph = GraphProto {
        node: vec![
            chain_node("Shape", &["x"], "extents", vec![]),
            chain_node("Size", &["extents"], "rank", vec![]),
            chain_node("Sub", &["rank", "one"], "y", vec![]),
        ],
        name: "size_of_shape",
        initializer: vec![cube, int64_tensor("one", &[1])],
        output: vec![ValueInfoProto {
            name: "y",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    };
    let lowered = lower_graph(&graph)?;
    let found = lowered.initializers.iter().find(|(name, _)| name == "y");
    let (_, data) = found.ok_or("Sub over the folded Size did not fold")?;
    Ok(data.clone())
}

#[test]
fn a_size_keeps_its_integer_type_so_arithmetic_on_it_folds() -> TestResult {
    let folded = size_of_shape_less_one(&[2, 3, 4])?;

    assert_eq!(folded, [2.0]);
    assert_ne!(folded, [3.0], "control: the subtraction is applied");
    assert_eq!(size_of_shape_less_one(&[5, 6, 7, 8])?, [3.0]);
    Ok(())
}

fn identity_then_sub(axis: i64) -> Result<Vec<ConstantLiteral>, Box<dyn Error>> {
    let graph = GraphProto {
        node: vec![
            constant_node("axis", &[axis]),
            constant_node("rank", &[4]),
            chain_node("Identity", &["axis"], "pos_axis", vec![]),
            chain_node("Sub", &["rank", "pos_axis"], "y", vec![]),
        ],
        name: "identity_then_sub",
        output: vec![ValueInfoProto {
            name: "y",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    };
    let lowered = lower_graph(&graph)?;
    let found = lowered.initializers.iter().find(|(name, _)| name == "y");
    let (_, data) = found.ok_or("Sub over the identity did not fold")?;
    Ok(data.clone())
}

#[test]
fn an_identity_over_a_folded_constant_keeps_its_integer_type_so_arithmetic_folds() -> TestResult {
    let folded = identity_then_sub(1)?;

    assert_eq!(folded, [3.0]);
    assert_ne!(folded, [5.0], "control: the subtraction is applied");
    assert_eq!(identity_then_sub(3)?, [1.0]);
    Ok(())
}

fn filled_integer_shape(count: i64, fill: i64) -> Result<Vec<ConstantLiteral>, Box<dyn Error>> {
    let value = AttributeProto {
        name: "value",
        t: Some(int64_tensor("value", &[fill])),
        ..AttributeProto::default()
    };
    let graph = GraphProto {
        node: vec![
            constant_node("count", &[count]),
            chain_node("ConstantOfShape", &["count"], "ones", vec![value]),
            constant_node("two", &[2]),
            chain_node("Add", &["ones", "two"], "y", vec![]),
        ],
        name: "constant_of_shape_ints",
        output: vec![ValueInfoProto {
            name: "y",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    };
    let lowered = lower_graph(&graph)?;
    let found = lowered.initializers.iter().find(|(name, _)| name == "y");
    let (_, data) = found.ok_or("Add over the filled shape did not fold")?;
    Ok(data.clone())
}

#[test]
fn a_constant_of_shape_filling_integers_folds_so_arithmetic_on_it_folds() -> TestResult {
    let folded = filled_integer_shape(3, 1)?;

    assert_eq!(folded, [3.0, 3.0, 3.0]);
    assert_ne!(folded, [1.0, 1.0, 1.0], "control: the addition is applied");
    assert_eq!(filled_integer_shape(2, 5)?, [7.0, 7.0]);
    Ok(())
}

fn reshaped_by_range(start: i64, limit: i64, delta: i64) -> Result<Vec<u64>, Box<dyn Error>> {
    let six_elements = TensorProto {
        dims: vec![6],
        data_type: 1,
        float_data: vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        name: "x",
        ..TensorProto::default()
    };
    let graph = GraphProto {
        node: vec![
            constant_node("start", &[start]),
            constant_node("limit", &[limit]),
            constant_node("delta", &[delta]),
            chain_node("Range", &["start", "limit", "delta"], "dims", vec![]),
            chain_node("Reshape", &["x", "dims"], "y", vec![]),
        ],
        name: "range_reshape",
        initializer: vec![six_elements],
        output: vec![ValueInfoProto {
            name: "y",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    };
    let lowered = lower_graph(&graph)?;
    let named: Vec<(&str, &[ConstantLiteral])> = lowered
        .initializers
        .iter()
        .map(|(name, data)| (name.as_str(), data.as_slice()))
        .collect();
    let output = lowered.graph_outputs[0].1;
    let evaluated = evaluate_named(&lowered.program, &[], &named, &[output])?;
    let (_, shape) = evaluated
        .get(output)
        .ok_or("the reshaped output is absent")?;
    Ok(shape.to_vec())
}

#[test]
fn a_range_over_integer_bounds_supplies_the_target_shape_of_a_reshape() -> TestResult {
    let ascending = reshaped_by_range(2, 4, 1)?;
    let descending = reshaped_by_range(3, 1, -1)?;

    assert_eq!(ascending, [2, 3]);
    assert_eq!(descending, [3, 2]);
    assert_ne!(ascending, [3, 2], "control: the sequence order is kept");
    assert_eq!(reshaped_by_range(6, 7, 1)?, [6]);
    Ok(())
}

fn filled_shape_of_extent(
    count: TensorProto<'static>,
) -> Result<Vec<ConstantLiteral>, Box<dyn Error>> {
    let value = AttributeProto {
        name: "value",
        t: Some(int64_tensor("value", &[1])),
        ..AttributeProto::default()
    };
    let graph = GraphProto {
        node: vec![
            chain_node("ConstantOfShape", &["count"], "ones", vec![value]),
            constant_node("two", &[2]),
            chain_node("Add", &["ones", "two"], "y", vec![]),
        ],
        name: "constant_of_shape_extent",
        initializer: vec![count],
        output: vec![ValueInfoProto {
            name: "y",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    };
    let lowered = lower_graph(&graph)?;
    let found = lowered.initializers.iter().find(|(name, _)| name == "y");
    let (_, data) = found.ok_or("Add over the filled shape did not fold")?;
    Ok(data.clone())
}

#[test]
fn a_constant_of_shape_over_a_non_integer_extent_records_no_fold() {
    let fractional = TensorProto {
        dims: vec![1],
        data_type: 1,
        float_data: vec![2.5],
        name: "count",
        ..TensorProto::default()
    };
    let whole = TensorProto {
        float_data: vec![2.0],
        ..fractional.clone()
    };
    let live = filled_shape_of_extent(fractional);

    assert!(
        live.is_err(),
        "an extent of 2.5 is not truncated to 2 and folded"
    );
    let folded = filled_shape_of_extent(whole).expect("control: an integer extent folds");
    assert_eq!(folded, [3.0, 3.0]);
    assert_ne!(
        folded,
        [3.0, 3.0, 3.0],
        "control: the extent sets the length"
    );
}
