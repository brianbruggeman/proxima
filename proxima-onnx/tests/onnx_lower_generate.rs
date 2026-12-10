//! `CumSum` and `ConstantOfShape` lowered through [`proxima_onnx::lower::lower_graph`] and
//! evaluated on the CPU backend. Expected values are the node tests'
//! (`test_cumsum_*`, decoded from their .pb files) written as literals; every
//! comparison goes through the shared `assert_close!`, which also asserts that
//! an altered expectation does not match. Element types come from inference,
//! so the cases spell no scalar type.

// the harness asserts on a successful lowering and evaluation, so a failure there is the test failure
#![allow(clippy::expect_used)]

use proxima_onnx::lower::{LowerError, lower_graph};
use proxima_onnx::messages::{AttributeProto, GraphProto, NodeProto, TensorProto, ValueInfoProto};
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

fn integer_tensor(name: &'static str, dims: &[i64], data: &[i64]) -> TensorProto<'static> {
    TensorProto {
        dims: dims.to_vec(),
        data_type: 7,
        int64_data: data.to_vec(),
        name,
        ..TensorProto::default()
    }
}

fn node(
    op_type: &'static str,
    input: &[&'static str],
    attribute: Vec<AttributeProto<'static>>,
) -> NodeProto<'static> {
    NodeProto {
        input: input.to_vec(),
        output: vec!["y"],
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

fn run(
    nodes: Vec<NodeProto<'static>>,
    initializer: Vec<TensorProto<'static>>,
) -> Result<(Vec<ConstantLiteral>, Vec<u64>), LowerError> {
    let graph = GraphProto {
        node: nodes,
        name: "generate_graph",
        initializer,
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
    let evaluated = evaluate_named(&lowered.program, &[], &named, &[output])
        .expect("the lowered program evaluates on the cpu backend");
    let (data, _) = evaluated.get(output).expect("the graph output is present");
    Ok((data.to_vec(), lowered.graph_output_shapes[0].1.clone()))
}

fn shape_of<const RANK: usize>(dims: [i64; RANK]) -> Vec<u64> {
    dims.iter().map(|&extent| extent as u64).collect()
}

macro_rules! cumulative_case {
    ($name:ident, $op:expr, $dims:expr, $data:expr, $axis:expr, $attributes:expr, $expected:expr) => {
        #[test]
        fn $name() {
            let actual = run(
                vec![node($op, &["x", "axis"], $attributes)],
                vec![
                    float_tensor("x", &$dims, &$data),
                    integer_tensor("axis", &[], &[$axis]),
                ],
            )
            .expect("the cumulative node lowers");
            assert_close!($op, actual, $expected, shape_of($dims));
        }
    };
}

macro_rules! one_to_five {
    () => {
        [1.0, 2.0, 3.0, 4.0, 5.0]
    };
}

macro_rules! two_by_three {
    () => {
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    };
}

cumulative_case!(
    cumsum_1d_inclusive_forward,
    "CumSum",
    [5],
    one_to_five!(),
    0,
    vec![],
    [1.0, 3.0, 6.0, 10.0, 15.0]
);
cumulative_case!(
    cumsum_1d_exclusive_forward,
    "CumSum",
    [5],
    one_to_five!(),
    0,
    vec![int_attribute("exclusive", 1)],
    [0.0, 1.0, 3.0, 6.0, 10.0]
);
cumulative_case!(
    cumsum_1d_inclusive_reverse,
    "CumSum",
    [5],
    one_to_five!(),
    0,
    vec![int_attribute("reverse", 1)],
    [15.0, 14.0, 12.0, 9.0, 5.0]
);
cumulative_case!(
    cumsum_1d_exclusive_reverse,
    "CumSum",
    [5],
    one_to_five!(),
    0,
    vec![int_attribute("exclusive", 1), int_attribute("reverse", 1)],
    [14.0, 12.0, 9.0, 5.0, 0.0]
);
cumulative_case!(
    cumsum_2d_axis_0,
    "CumSum",
    [2, 3],
    two_by_three!(),
    0,
    vec![],
    [1.0, 2.0, 3.0, 5.0, 7.0, 9.0]
);
cumulative_case!(
    cumsum_2d_axis_1,
    "CumSum",
    [2, 3],
    two_by_three!(),
    1,
    vec![],
    [1.0, 3.0, 6.0, 4.0, 9.0, 15.0]
);
cumulative_case!(
    cumsum_2d_negative_axis,
    "CumSum",
    [2, 3],
    two_by_three!(),
    -1,
    vec![],
    [1.0, 3.0, 6.0, 4.0, 9.0, 15.0]
);
cumulative_case!(
    cumsum_2d_axis_0_exclusive_reverse,
    "CumSum",
    [2, 3],
    two_by_three!(),
    0,
    vec![int_attribute("exclusive", 1), int_attribute("reverse", 1)],
    [4.0, 5.0, 6.0, 0.0, 0.0, 0.0]
);

#[test]
fn cumsum_without_a_lower_time_axis_names_the_input() {
    let error = run(
        vec![node("CumSum", &["x", "axis"], vec![])],
        vec![float_tensor("x", &[3], &[1.0, 2.0, 3.0])],
    )
    .expect_err("axis is not a lower-time constant");
    assert!(error.to_string().contains("CumSum"), "{error}");
}

fn value_attribute(data: &[ConstantLiteral], data_type: i64) -> AttributeProto<'static> {
    AttributeProto {
        name: "value",
        t: Some(TensorProto {
            dims: vec![1],
            data_type: data_type
                .try_into()
                .expect("an onnx element type fits the field"),
            float_data: data.to_vec(),
            ..TensorProto::default()
        }),
        ..AttributeProto::default()
    }
}

fn constant_of_shape(
    attribute: Vec<AttributeProto<'static>>,
    extents: &[i64],
) -> Result<(Vec<ConstantLiteral>, Vec<u64>), LowerError> {
    run(
        vec![node("ConstantOfShape", &["shape"], attribute)],
        vec![integer_tensor("shape", &[extents.len() as i64], extents)],
    )
}

#[test]
fn constant_of_shape_ones_fills_the_node_test_shape() {
    let actual = constant_of_shape(vec![value_attribute(&[1.0], 1)], &[4, 3, 2])
        .expect("a real value lowers");
    assert_close!("ConstantOfShape", actual, [1.0; 24], vec![4, 3, 2]);
}

#[test]
fn constant_of_shape_without_a_value_attribute_is_zero() {
    let actual = constant_of_shape(vec![], &[2, 3]).expect("the default value lowers");
    assert_close!(
        "ConstantOfShape",
        actual,
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        vec![2, 3]
    );
}

#[test]
fn constant_of_shape_with_an_integer_value_names_proximaonnx_5() {
    let error = constant_of_shape(vec![value_attribute(&[0.0], 6)], &[10, 6])
        .expect_err("an integer value waits for ticket 5");
    assert!(error.to_string().contains("PROXIMAONNX-5"), "{error}");
    assert!(constant_of_shape(vec![value_attribute(&[0.0], 1)], &[10, 6]).is_ok());
}

#[test]
fn constant_of_shape_rejects_a_negative_extent() {
    let error = constant_of_shape(vec![], &[2, -1]).expect_err("a negative extent is not a shape");
    assert!(error.to_string().contains("negative extent -1"), "{error}");
}
