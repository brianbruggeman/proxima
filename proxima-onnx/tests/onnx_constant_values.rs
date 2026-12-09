//! `Constant` nodes carrying `value_float`, `value_floats`, `value_int` and
//! `value_ints` (the forms the node suite's `*_expanded` function bodies use,
//! e.g. test_leakyrelu_example_expanded's `value_float` 0x3dcccccd = 0.1 and
//! test_affine_grid_2d_expanded's `value_int` 2 and `value_ints` [1]), lowered
//! through [`proxima_onnx::lower::lower_graph`] and evaluated on the CPU
//! backend, plus the refused forms. Expectations are hand-derived literals;
//! each numeric case has a control that alters the expected value and must
//! fail.

// the harness asserts on a successful lowering and evaluation, so a failure there is the test failure
#![allow(clippy::expect_used)]

use proxima_onnx::lower::{LowerError, lower_graph};
use proxima_onnx::messages::{
    AttributeProto, GraphProto, NodeProto, SparseTensorProto, TensorProto, ValueInfoProto,
};
use proxima_tensor::cpu::evaluate_named;
use proxima_tensor::op::ConstantLiteral;

#[macro_use]
#[path = "support/compare.rs"]
mod compare;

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
    name: &'static str,
    input: &[&'static str],
    output: &'static str,
    attribute: Vec<AttributeProto<'static>>,
) -> NodeProto<'static> {
    NodeProto {
        input: input.to_vec(),
        output: vec![output],
        op_type,
        name,
        attribute,
        ..NodeProto::default()
    }
}

fn constant(output: &'static str, attribute: Vec<AttributeProto<'static>>) -> NodeProto<'static> {
    node("Constant", "constant_node", &[], output, attribute)
}

fn float_attribute(value: ConstantLiteral) -> AttributeProto<'static> {
    AttributeProto {
        name: "value_float",
        f: value,
        ..AttributeProto::default()
    }
}

fn floats_attribute(values: &[ConstantLiteral]) -> AttributeProto<'static> {
    AttributeProto {
        name: "value_floats",
        floats: values.to_vec(),
        ..AttributeProto::default()
    }
}

fn int_attribute(value: i64) -> AttributeProto<'static> {
    AttributeProto {
        name: "value_int",
        i: value,
        ..AttributeProto::default()
    }
}

fn ints_attribute(values: &[i64]) -> AttributeProto<'static> {
    AttributeProto {
        name: "value_ints",
        ints: values.to_vec(),
        ..AttributeProto::default()
    }
}

fn named_attribute(name: &'static str) -> AttributeProto<'static> {
    AttributeProto {
        name,
        ..AttributeProto::default()
    }
}

type Check = Result<(), Box<dyn std::error::Error>>;

fn graph_of(
    nodes: Vec<NodeProto<'static>>,
    initializer: Vec<TensorProto<'static>>,
) -> GraphProto<'static> {
    GraphProto {
        node: nodes,
        name: "constant_graph",
        initializer,
        output: vec![ValueInfoProto {
            name: "y",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    }
}

fn run(
    nodes: Vec<NodeProto<'static>>,
    initializer: Vec<TensorProto<'static>>,
) -> Result<(Vec<ConstantLiteral>, Vec<u64>), LowerError> {
    let lowered = lower_graph(&graph_of(nodes, initializer))?;
    let named: Vec<(&str, &[ConstantLiteral])> = lowered
        .initializers
        .iter()
        .map(|(name, data)| (name.as_str(), data.as_slice()))
        .collect();
    let output = lowered.graph_outputs[0].1;
    let evaluated = evaluate_named(&lowered.program, &[], &named, &[output])
        .expect("the lowered program evaluates on the cpu backend");
    let (data, shape) = evaluated.get(output).expect("the graph output is present");
    Ok((data.to_vec(), shape.to_vec()))
}

// y = x + constant, the way a function body reads its Constant operands
fn added_to_three(
    attribute: Vec<AttributeProto<'static>>,
) -> Result<Vec<ConstantLiteral>, LowerError> {
    run(
        vec![
            constant("c", attribute),
            node("Add", "add_node", &["x", "c"], "y", Vec::new()),
        ],
        vec![float_tensor("x", &[3], &[1.0, 2.0, 3.0])],
    )
    .map(|(data, _)| data)
}

fn refusal(
    attribute: Vec<AttributeProto<'static>>,
) -> Result<(String, String), Box<dyn std::error::Error>> {
    match run(vec![constant("y", attribute)], Vec::new()) {
        Err(LowerError::UnsupportedShape {
            name,
            op_type,
            reason,
        }) if op_type == "Constant" => Ok((name, reason)),
        other => Err(format!("expected an unsupported-shape refusal, got {other:?}").into()),
    }
}

// test_leakyrelu_example_expanded: the Alpha node's value_float is 0x3dcccccd
#[test]
fn onnx_constant_values_value_float_is_a_rank_zero_scalar() -> Check {
    let actual = added_to_three(vec![float_attribute(0.1)])?;

    assert_close!("value_float", actual, [1.1, 2.1, 3.1]);
    Ok(())
}

#[test]
fn onnx_constant_values_value_floats_uniform_is_a_rank_one_constant() -> Check {
    let actual = added_to_three(vec![floats_attribute(&[2.0, 2.0, 2.0])])?;

    assert_close!("value_floats", actual, [3.0, 4.0, 5.0]);
    Ok(())
}

// test_affine_grid_2d_expanded: the "two" node is value_int 2
#[test]
fn onnx_constant_values_value_int_is_a_rank_zero_scalar() -> Check {
    let actual = added_to_three(vec![int_attribute(2)])?;

    assert_close!("value_int", actual, [3.0, 4.0, 5.0]);
    Ok(())
}

// the same function body's "minus_one" node: wire value 18446744073709551615
#[test]
fn onnx_constant_values_value_int_keeps_its_sign() -> Check {
    let actual = added_to_three(vec![int_attribute(-1)])?;

    assert_close!("value_int -1", actual, [0.0, 1.0, 2.0]);
    Ok(())
}

// a non-uniform value_ints is no live node; the fold state still serves it as a lower-time operand
#[test]
fn onnx_constant_values_value_ints_feeds_a_reshape_shape() -> Check {
    let (data, shape) = run(
        vec![
            constant("target", vec![ints_attribute(&[3, 2])]),
            node("Reshape", "reshape_node", &["x", "target"], "y", Vec::new()),
        ],
        vec![float_tensor("x", &[6], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])],
    )?;

    assert_eq!(shape, [3, 2]);
    assert_ne!(shape, [2, 3]);
    assert_close!("value_ints", data, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    Ok(())
}

// test_affine_grid_2d_expanded's one_1d node is value_ints [1]
#[test]
fn onnx_constant_values_value_ints_of_one_element_is_a_rank_one_constant() -> Check {
    let actual = added_to_three(vec![ints_attribute(&[1])])?;

    assert_close!("value_ints [1]", actual, [2.0, 3.0, 4.0]);
    Ok(())
}

#[test]
fn onnx_constant_values_value_tensor_still_lowers() -> Check {
    let tensor = AttributeProto {
        name: "value",
        t: Some(float_tensor("", &[3], &[0.5, 0.5, 0.5])),
        ..AttributeProto::default()
    };
    let actual = added_to_three(vec![tensor])?;

    assert_close!("value", actual, [1.5, 2.5, 3.5]);
    Ok(())
}

#[test]
fn onnx_constant_values_value_string_is_refused_by_name() -> Check {
    let (_, reason) = refusal(vec![named_attribute("value_string")])?;

    assert!(reason.contains("value_string"), "{reason}");
    assert!(reason.contains("PROXIMAONNX-33"), "{reason}");
    assert!(!reason.contains("value_strings"), "{reason}");
    Ok(())
}

#[test]
fn onnx_constant_values_value_strings_is_refused_by_name() -> Check {
    let (_, reason) = refusal(vec![named_attribute("value_strings")])?;

    assert!(reason.contains("value_strings"), "{reason}");
    assert!(reason.contains("PROXIMAONNX-33"), "{reason}");
    Ok(())
}

#[test]
fn onnx_constant_values_sparse_value_is_refused_by_name() -> Check {
    let (_, reason) = refusal(vec![named_attribute("sparse_value")])?;

    assert!(reason.contains("sparse_value"), "{reason}");
    assert!(!reason.contains("PROXIMAONNX-33"), "{reason}");
    Ok(())
}

#[test]
fn onnx_constant_values_two_value_attributes_name_the_node() -> Check {
    let (name, reason) = refusal(vec![float_attribute(1.0), int_attribute(1)])?;

    assert_eq!(name, "constant_node");
    assert!(reason.contains("exactly one"), "{reason}");
    assert!(
        reason.contains("value_float") && reason.contains("value_int"),
        "{reason}"
    );
    Ok(())
}

#[test]
fn onnx_constant_values_no_value_attribute_names_the_node() -> Check {
    let (name, reason) = refusal(vec![named_attribute("unrelated")])?;

    assert_eq!(name, "constant_node");
    assert!(reason.contains("exactly one"), "{reason}");
    assert_ne!(name, "other_node");
    Ok(())
}

fn index_tensor(dims: &[i64], values: &[i64]) -> TensorProto<'static> {
    TensorProto {
        dims: dims.to_vec(),
        data_type: 7,
        int64_data: values.to_vec(),
        ..TensorProto::default()
    }
}

fn sparse_attribute(
    dense_dims: &[i64],
    values: &[ConstantLiteral],
    indices: TensorProto<'static>,
) -> AttributeProto<'static> {
    let sparse = SparseTensorProto {
        values: Some(float_tensor("", &[values.len() as i64], values)),
        indices: Some(indices),
        dims: dense_dims.to_vec(),
    };
    AttributeProto {
        name: "sparse_value",
        sparse_tensor: Some(sparse),
        ..AttributeProto::default()
    }
}

// SparseTensorProto spec: indices [NNZ] are flat positions into the row-major dense tensor
#[test]
fn onnx_constant_values_sparse_value_with_flat_indices_scatters_dense() -> Check {
    let attribute = sparse_attribute(&[2, 3], &[5.0, 7.0], index_tensor(&[2], &[1, 4]));
    let actual = run(vec![constant("y", vec![attribute])], Vec::new())?;

    assert_ne!(actual.1, vec![3, 2]);
    assert_close!(
        "flat sparse_value",
        actual,
        [0.0, 5.0, 0.0, 0.0, 7.0, 0.0],
        vec![2, 3]
    );
    Ok(())
}

// indices [NNZ, rank] are coordinate rows: (0, 2) and (1, 1) of a [2, 3] tensor
#[test]
fn onnx_constant_values_sparse_value_with_coordinate_indices_scatters_dense() -> Check {
    let attribute = sparse_attribute(&[2, 3], &[5.0, 7.0], index_tensor(&[2, 2], &[0, 2, 1, 1]));
    let actual = run(vec![constant("y", vec![attribute])], Vec::new())?;

    assert_close!(
        "coordinate sparse_value",
        actual,
        [0.0, 0.0, 5.0, 0.0, 7.0, 0.0],
        vec![2, 3]
    );
    Ok(())
}

// position 6 of a six-element tensor is out of range; position 5, the last, lowers
#[test]
fn onnx_constant_values_sparse_value_index_out_of_range_is_refused() -> Check {
    let inside = sparse_attribute(&[2, 3], &[5.0], index_tensor(&[1], &[5]));
    let outside = sparse_attribute(&[2, 3], &[5.0], index_tensor(&[1], &[6]));

    run(vec![constant("y", vec![inside])], Vec::new())?;
    let (_, reason) = refusal(vec![outside])?;
    assert!(reason.contains("sparse_value"), "{reason}");
    Ok(())
}
